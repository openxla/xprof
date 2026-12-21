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
"""Unit tests for the multi-modal Side-by-Side (SxS) A/B diff engine."""

import contextlib
import dataclasses
import enum
import hashlib
import io
import json
import os
import pathlib
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

from PIL import Image
from PIL import ImageDraw

# pylint: disable=g-import-not-at-top
if __package__ in (None, ""):
  sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

try:
  from tests.ui import sxs_diff_engine
  from tests.ui import sxs_report_generator
except ModuleNotFoundError as err2:
  if not (err2.name or "").startswith("tests"):
    raise
  import sxs_diff_engine
  import sxs_report_generator

approve_waypoint = sxs_diff_engine.approve_waypoint
get_default_manifest_path = sxs_diff_engine.get_default_manifest_path
sxs_main = sxs_diff_engine.main
DomDiff = sxs_diff_engine.DomDiff
NetworkDiff = sxs_diff_engine.NetworkDiff
StyleTokenDiff = sxs_diff_engine.StyleTokenDiff
SxsDiffEngine = sxs_diff_engine.SxsDiffEngine
VisualDiff = sxs_diff_engine.VisualDiff
WaypointDiff = sxs_diff_engine.WaypointDiff
generate_sxs_html_report = sxs_report_generator.generate_sxs_html_report
publish_report_artifact = sxs_report_generator.publish_report_artifact


@dataclasses.dataclass(frozen=True)
class _FakeStep:
  action: str
  target: str
  expected_selector: str


@dataclasses.dataclass(frozen=True)
class _FakeScenario:
  id: str
  fixture: str
  initial_tool: str
  steps: tuple[_FakeStep, ...]


def _encode_png(img: Image.Image) -> bytes:
  """Encodes a PIL Image into in-memory PNG bytes."""
  buf = io.BytesIO()
  img.save(buf, format="PNG")
  return buf.getvalue()


def _create_test_image(
    color: tuple[int, int, int] | tuple[int, int, int, int],
    size: tuple[int, int] = (50, 50),
) -> bytes:
  """Creates in-memory PNG bytes of a solid color, RGBA when alpha is given."""
  img = Image.new("RGBA" if len(color) == 4 else "RGB", size, color=color)
  return _encode_png(img)


def _evaluate(
    engine: SxsDiffEngine,
    img_a: bytes,
    img_b: bytes | None = None,
    *,
    html_a: str = "<div>Same</div>",
    html_b: str | None = None,
    requests_a: list[dict[str, object]] | None = None,
    requests_b: list[dict[str, object]] | None = None,
    journey: str = "triage",
    waypoint: str = "overview",
) -> WaypointDiff:
  """Evaluates a waypoint whose B side defaults to A and requests to none."""
  return engine.evaluate_waypoint(
      journey_name=journey,
      waypoint_name=waypoint,
      img_a=img_a,
      img_b=img_a if img_b is None else img_b,
      html_a=html_a,
      html_b=html_a if html_b is None else html_b,
      requests_a=[] if requests_a is None else requests_a,
      requests_b=[] if requests_b is None else requests_b,
  )


def _render_report(
    diffs: list[WaypointDiff],
    template_dir: pathlib.Path | None = None,
) -> str:
  """Renders the report into a temporary file and returns its HTML."""
  with tempfile.TemporaryDirectory() as tmpdir:
    path = generate_sxs_html_report(
        diffs,
        os.path.join(tmpdir, "report.html"),
        template_dir=template_dir,
    )
    return pathlib.Path(path).read_text(encoding="utf-8")


class SxsDiffEngineTest(unittest.TestCase):
  """Tests for SxS Diff Engine and HTML report generation."""

  def test_visual_diff_identical_and_divergent(self):
    """Verifies visual diff measures pixel differences and flags size deltas."""
    engine = SxsDiffEngine()
    img_white = _create_test_image((255, 255, 255))
    img_black = _create_test_image((0, 0, 0))

    # Identical images
    diff_same = engine.compute_visual_diff(img_white, img_white)
    self.assertEqual(diff_same.diff_ratio, 0.0)
    self.assertEqual(diff_same.diff_pixels, 0)
    self.assertIsNotNone(diff_same.heatmap_png_bytes)
    self.assertIsNone(diff_same.dimension_mismatch)

    # Completely divergent images
    diff_different = engine.compute_visual_diff(img_white, img_black)
    self.assertEqual(diff_different.diff_ratio, 1.0)
    self.assertEqual(diff_different.diff_pixels, 2500)
    self.assertEqual(diff_different.total_pixels, 2500)
    self.assertIsNotNone(diff_different.heatmap_png_bytes)
    self.assertIsNone(diff_different.dimension_mismatch)

    # The heatmap is the candidate alone. The card already shows the baseline
    # and the candidate, so a wider strip would inline them a second time.
    heatmap = Image.open(io.BytesIO(diff_different.heatmap_png_bytes))
    self.assertEqual(heatmap.size, (50, 50))

    # Dimension mismatch (no silent resize)
    img_tall = _create_test_image((255, 255, 255), size=(50, 80))
    diff_mismatch = engine.compute_visual_diff(img_white, img_tall)
    self.assertIsNotNone(diff_mismatch.dimension_mismatch)
    self.assertIn("50, 50", diff_mismatch.dimension_mismatch)

  def test_visual_diff_alpha_channel_transparency(self):
    """Verifies alpha compositing prevents false divergence."""
    engine = SxsDiffEngine()
    img_trans_red = _create_test_image((255, 0, 0, 0))
    img_trans_black = _create_test_image((0, 0, 0, 0))

    # Transparent red vs transparent black (both invisible, no divergence)
    diff_trans = engine.compute_visual_diff(img_trans_red, img_trans_black)
    self.assertEqual(diff_trans.diff_pixels, 0)
    self.assertEqual(diff_trans.diff_ratio, 0.0)
    self.assertIsNone(diff_trans.dimension_mismatch)

    # Transparent red vs opaque red (element appearance/disappearance)
    img_opaque_red = _create_test_image((255, 0, 0, 255))
    diff_alpha_change = engine.compute_visual_diff(
        img_trans_red, img_opaque_red
    )
    self.assertEqual(diff_alpha_change.diff_pixels, 2500)
    self.assertEqual(diff_alpha_change.diff_ratio, 1.0)
    self.assertIsNone(diff_alpha_change.dimension_mismatch)

  def test_visual_diff_custom_background_color(self):
    """Verifies transparent pixels flatten onto background color."""
    engine = SxsDiffEngine()
    dark_bg = (32, 33, 36, 255)
    img_transparent = _create_test_image((255, 0, 0, 0))
    img_opaque_dark = _create_test_image(dark_bg)

    diff_on_dark = engine.compute_visual_diff(
        img_transparent, img_opaque_dark, background_color=dark_bg
    )
    diff_on_default_white = engine.compute_visual_diff(
        img_transparent, img_opaque_dark
    )

    # Unpainted pixels adopt the background, so the transparent capture matches
    # a dark-theme render only when the dark canvas is the one supplied.
    self.assertEqual(diff_on_dark.diff_pixels, 0)
    self.assertEqual(diff_on_dark.diff_ratio, 0.0)
    self.assertEqual(diff_on_default_white.diff_pixels, 2500)
    self.assertEqual(diff_on_default_white.diff_ratio, 1.0)

  def test_visual_diff_heatmap_paints_red_overlay_on_diverging_pixels(self):
    """Verifies visual diff heatmap paints red overlay on diverging pixels."""
    engine = SxsDiffEngine()
    img_white = _create_test_image((255, 255, 255, 255))
    img_black = _create_test_image((0, 0, 0, 255))

    diff = engine.compute_visual_diff(img_white, img_black)
    self.assertIsNotNone(diff.heatmap_png_bytes)

    heatmap_img = Image.open(io.BytesIO(diff.heatmap_png_bytes)).convert("RGBA")
    pixel: Any = heatmap_img.getpixel((0, 0))
    r, g, b, _ = pixel
    self.assertGreater(r, 200)
    self.assertLess(g, 100)
    self.assertLess(b, 100)

  def test_visual_diff_noise_floor_is_per_channel(self):
    """Verifies a blue-only delta is not attenuated by luminance weighting."""
    engine = SxsDiffEngine()
    img_black = _create_test_image((0, 0, 0))
    # 80/255 is a third of the channel range and far above the noise floor,
    # but luminance weights blue at 0.114, which scores it a 9.
    img_blue_shifted = _create_test_image((0, 0, 80))

    diff = engine.compute_visual_diff(img_black, img_blue_shifted)

    self.assertEqual(diff.diff_pixels, 2500)
    self.assertEqual(diff.diff_ratio, 1.0)

  def test_visual_diff_ignores_sub_threshold_noise(self):
    """Verifies deltas at or below the noise floor stay unreported."""
    engine = SxsDiffEngine()
    img_grey = _create_test_image((128, 128, 128))
    img_hinting_noise = _create_test_image((138, 138, 138))

    diff = engine.compute_visual_diff(img_grey, img_hinting_noise)

    self.assertEqual(diff.diff_pixels, 0)
    self.assertEqual(diff.diff_ratio, 0.0)

  def test_visual_diff_corrupt_and_empty_bytes_handled_gracefully(self):
    """Verifies corrupt or empty bytes return error status without crash."""
    engine = SxsDiffEngine()
    valid_img = _create_test_image((255, 255, 255), size=(50, 50))

    # Both empty image bytes agree on no screenshot (fast path)
    diff_both_empty = engine.compute_visual_diff(b"", b"")
    self.assertIsNone(diff_both_empty.dimension_mismatch)
    self.assertEqual(diff_both_empty.diff_ratio, 0.0)

    # One empty image vs valid image returns error status
    diff_one_empty = engine.compute_visual_diff(b"", valid_img)
    self.assertIsNotNone(diff_one_empty.dimension_mismatch)
    self.assertEqual(diff_one_empty.diff_ratio, 1.0)

    # Corrupted non-image bytes vs valid image
    diff_corrupt = engine.compute_visual_diff(
        b"not_a_valid_png_payload", valid_img
    )
    self.assertIsNotNone(diff_corrupt.dimension_mismatch)
    self.assertEqual(diff_corrupt.diff_ratio, 1.0)

    # Truncated PNG header bytes vs valid image
    diff_truncated = engine.compute_visual_diff(
        b"\x89PNG\r\n\x1a\n\x00\x00", valid_img
    )
    self.assertIsNotNone(diff_truncated.dimension_mismatch)
    self.assertEqual(diff_truncated.diff_ratio, 1.0)

  def test_visual_diff_geometry_mismatch_reports_measured_divergence(self):
    """Verifies a geometry change is measured, not reported as every pixel."""
    engine = SxsDiffEngine()
    img_portrait = _create_test_image((255, 0, 0), size=(100, 200))
    img_landscape = _create_test_image((255, 0, 0), size=(200, 100))

    diff = engine.compute_visual_diff(img_portrait, img_landscape)

    self.assertIsNotNone(diff.dimension_mismatch)
    self.assertIn("100, 200", diff.dimension_mismatch)
    self.assertIn("200, 100", diff.dimension_mismatch)
    # Both are composited onto the 200x200 union over a white background. They
    # agree on the 100x100 corner they both cover and on the 100x100 corner
    # neither covers, and disagree on the other two quadrants.
    self.assertEqual(diff.total_pixels, 40000)
    self.assertEqual(diff.diff_pixels, 20000)
    self.assertEqual(diff.diff_ratio, 0.5)

  def test_dom_diff_structural_delta(self):
    """Verifies unified diff generation between DOM snapshots."""
    engine = SxsDiffEngine()
    dom_a = '<html>\n<body>\n<div id="header">Stable</div>\n</body>\n</html>'
    dom_b = (
        '<html>\n<body>\n<div id="header">Modified</div>\n<span>New'
        " Element</span>\n</body>\n</html>"
    )

    diff = engine.compute_dom_diff(dom_a, dom_b)
    self.assertTrue(diff.has_changes)
    self.assertGreater(diff.added_lines, 0)
    self.assertGreater(diff.deleted_lines, 0)
    self.assertIn(
        '\n-<div id="header">Stable</div>\n+<div id="header">Modified</div>\n',
        diff.unified_diff,
    )

  def test_sanitize_dom_strips_angular_and_cdk_dynamic_ids(self):
    """Verifies DOM sanitizer strips dynamic Angular and Material IDs."""
    engine = SxsDiffEngine()
    dirty_dom = (
        '<div _ngcontent-c12="" _nghost-c14="" id="mat-tab-label-0-1"'
        ' id="mat-select-4" id="cdk-describedby-message-12"'
        ' id="mat-mdc-select-5"'
        ' aria-controls="mat-tab-content-0-1" aria-owns="mat-select-4-panel">'
        "<span>Stable Content</span></div>"
    )
    clean_dom = engine.sanitize_dom(dirty_dom)
    self.assertNotIn("_ngcontent", clean_dom)
    self.assertNotIn("_nghost", clean_dom)
    self.assertNotIn("mat-tab-label", clean_dom)
    self.assertNotIn("mat-select-4", clean_dom)
    self.assertNotIn("mat-mdc-select-5", clean_dom)
    self.assertNotIn("cdk-describedby", clean_dom)
    self.assertNotIn("aria-controls", clean_dom)
    self.assertNotIn("aria-owns", clean_dom)
    self.assertIn("Stable Content", clean_dom)

  def test_sanitize_dom_renumbers_google_charts_renderer_ids(self):
    """Verifies renderer ids normalize to appearance order, refs intact."""
    engine = SxsDiffEngine()
    # One chart's two clip paths, numbered off a counter that is global to the
    # page load: drawn early on one walk and after other charts on the next.
    # The early walk deliberately reuses 0, the number renumbering assigns
    # first, so a rewrite that rescans its own output would collapse the two
    # ids onto each other.
    early = (
        '<svg><defs><clipPath id="_ABSTRACT_RENDERER_ID_5"></clipPath>'
        '<clipPath id="_ABSTRACT_RENDERER_ID_0"></clipPath></defs>'
        '<g clip-path="url(#_ABSTRACT_RENDERER_ID_0)"></g>'
        '<g clip-path="url(#_ABSTRACT_RENDERER_ID_5)"></g></svg>'
    )
    late = (
        '<svg><defs><clipPath id="_ABSTRACT_RENDERER_ID_16"></clipPath>'
        '<clipPath id="_ABSTRACT_RENDERER_ID_17"></clipPath></defs>'
        '<g clip-path="url(#_ABSTRACT_RENDERER_ID_17)"></g>'
        '<g clip-path="url(#_ABSTRACT_RENDERER_ID_16)"></g></svg>'
    )

    normalized = engine.sanitize_dom(early)

    self.assertEqual(normalized, engine.sanitize_dom(late))
    self.assertFalse(engine.compute_dom_diff(early, late).has_changes)
    self.assertIn('<clipPath id="_ABSTRACT_RENDERER_ID_0">', normalized)
    self.assertIn('<clipPath id="_ABSTRACT_RENDERER_ID_1">', normalized)
    self.assertIn('clip-path="url(#_ABSTRACT_RENDERER_ID_0)"', normalized)
    self.assertIn('clip-path="url(#_ABSTRACT_RENDERER_ID_1)"', normalized)

  def test_sanitize_dom_keeps_distinct_renderer_ids_distinct(self):
    """Verifies renumbering never merges two charts' ids into one."""
    engine = SxsDiffEngine()
    two_charts = (
        '<svg id="_ABSTRACT_RENDERER_ID_9"></svg>'
        '<svg id="_ABSTRACT_RENDERER_ID_4"></svg>'
    )

    normalized = engine.sanitize_dom(two_charts)

    self.assertEqual(
        normalized,
        '<svg id="_ABSTRACT_RENDERER_ID_0"></svg>'
        '<svg id="_ABSTRACT_RENDERER_ID_1"></svg>',
    )

  def test_sanitize_dom_strips_styles_and_ng_attributes(self):
    """Verifies sanitizer removes styles, stylesheets, and ng attributes."""
    engine = SxsDiffEngine()
    dom = (
        '<head><style type="text/css">.foo { color: red; }</style>'
        '<link rel="stylesheet" href="styles.css"></head>'
        "<body ng-version='17.2.0'>"
        "<div class='mat-form-field-animations-enabled' ng-reflect-name='test'"
        " ng-transition='active'>"
        "Visible Content</div>"
        "<svg><filter id='blur'>"
        "<feGaussianBlur stdDeviation='2'/></filter></svg>"
        "</body>"
    )
    clean = engine.sanitize_dom(dom)
    self.assertNotIn("color: red", clean)
    self.assertNotIn("styles.css", clean)
    self.assertNotIn("ng-version", clean)
    self.assertNotIn("ng-reflect", clean)
    self.assertNotIn("ng-transition", clean)
    self.assertNotIn("mat-form-field-animations-enabled", clean)
    self.assertNotIn("<filter", clean)
    self.assertIn("Visible Content", clean)

  def test_sanitize_dom_purges_hidden_containers_and_a11y_tables(self):
    """Verifies nested hidden containers and chart a11y tables are purged."""
    engine = SxsDiffEngine()
    dom = (
        "<div>Before</div>\n"
        "<div ng-transition='active' style='display: none'"
        " aria-hidden='true'>\n"
        "<div><span>Deeply nested hidden</span></div>\n"
        "</div>\n"
        "<div style='display: none' aria-hidden='true' />\n"
        '<div ARIA-HIDDEN="TRUE"'
        ' STYLE="display: none; font-family: \'Roboto\', sans-serif;">'
        "Quoted font hidden</div>\n"
        '<div style="display: none; position: absolute;">'
        "Chart hidden helper</div>\n"
        "<div><svg><rect></rect></svg>"
        '<div aria-label="A tabular representation of the data in the chart."'
        ' style="position: absolute; left: -10000px;">'
        "<table><tr><td><div>Nested a11y</div></td></tr></table></div></div>\n"
        "<div>After</div>"
    )
    clean = engine.sanitize_dom(dom)
    self.assertNotIn("Deeply nested hidden", clean)
    self.assertNotIn("Quoted font hidden", clean)
    self.assertNotIn("Chart hidden helper", clean)
    self.assertNotIn("display: none", clean)
    self.assertNotIn("tabular representation", clean)
    self.assertNotIn("Nested a11y", clean)
    self.assertNotIn("</table>", clean)
    self.assertIn("<div>Before</div>", clean)
    self.assertIn("<div>After</div>", clean)
    self.assertIn("<svg><rect></rect></svg>", clean)

  def test_sanitize_dom_keeps_partially_hidden_divs(self):
    """Verifies one hiding signal keeps a div while empty CDK overlays go."""
    engine = SxsDiffEngine()
    clean = engine.sanitize_dom(
        '<div aria-hidden="true">aria-only</div>\n'
        '<div style="display: none">style-only</div>\n'
        '<div style="position: absolute">chart-wrapper</div>\n'
        '<div class="cdk-overlay-pane" style="left: 5px;">outside-pane</div>\n'
        '<div class="cdk-focused">outside-focused</div>\n'
        "<div hidden />\n"
        '<div class="cdk-overlay-container">overlay</div>'
    )
    self.assertIn("aria-only", clean)
    self.assertIn("style-only", clean)
    self.assertIn("chart-wrapper", clean)
    self.assertIn('<div class="cdk-overlay-pane" style="left: 5px;">', clean)
    self.assertIn('<div class="cdk-focused">outside-focused</div>', clean)
    self.assertIn("<div hidden />", clean)
    self.assertNotIn(">overlay<", clean)
    self.assertNotIn("cdk-overlay-container", clean)

  def test_sanitize_dom_handles_unclosed_and_orphan_div_tags(self):
    """Verifies malformed orphan closing and unclosed div tails stay safe."""
    engine = SxsDiffEngine()
    clean = engine.sanitize_dom(
        "</div>\n"
        "<div><span>Unclosed visible tail</span>\n"
        '<div aria-hidden="true" style="display: none;">Unclosed hidden tail'
    )
    self.assertEqual(clean, "</div>\n<div><span>Unclosed visible tail</span>")

  def test_sanitize_dom_strips_inactive_cdk_overlays_without_churn(self):
    """Verifies empty, hidden, and tooltip CDK overlays produce zero diff."""
    engine = SxsDiffEngine()
    base = "<body>\n<main>Overview Page</main>\n</body>"
    inactive_overlays = (
        f'{base}\n<div class="cdk-overlay-container"></div>',
        f'{base}\n<div class="cdk-overlay-container" />',
        (
            f'{base}\n<div class="cdk-overlay-container">\n'
            '<div class="cdk-overlay-backdrop cdk-overlay-dark-backdrop"></div>'
            '\n<div class="cdk-global-overlay-wrapper" style="top: 0px;">\n'
            '<div id="cdk-overlay-0" class="cdk-overlay-pane">'
            " <!--container--> "
            '<div class="cdk-visually-hidden cdk-focus-trap-anchor"'
            ' aria-hidden="true"></div></div>\n</div>\n</div>'
        ),
        (
            f'{base}\n<div class="cdk-overlay-container">\n'
            '<div id="cdk-overlay-1" class="cdk-overlay-pane"'
            ' style="display: none;"><mat-dialog-container>Hidden'
            "</mat-dialog-container></div>\n"
            '<div id="cdk-overlay-2" class="cdk-overlay-pane"'
            ' style="visibility: hidden;"><div>Invisible</div></div>\n'
            '<div id="cdk-overlay-3" class="cdk-overlay-pane"'
            ' style="opacity: 0;"><div>Transparent</div></div>\n'
            '<div id="cdk-overlay-4" class="cdk-overlay-pane" hidden>'
            "<div>Hidden attr</div></div>\n"
            '<div id="cdk-overlay-5" class="cdk-overlay-pane"'
            ' aria-hidden="true"><div>Aria hidden</div></div>\n</div>'
        ),
        (
            f'{base}\n<div class="cdk-overlay-container">\n'
            '<div class="cdk-overlay-connected-position-bounding-box"'
            ' style="top: 32px; left: 64px;">\n'
            '<div id="cdk-overlay-6" class="cdk-overlay-pane'
            ' mat-mdc-tooltip-panel"><mat-tooltip-component>Tooltip text'
            "</mat-tooltip-component></div>\n"
            '<div id="cdk-overlay-7" class="cdk-overlay-pane">'
            "<mat-tooltip-component>Standalone tooltip</mat-tooltip-component>"
            "</div>\n"
            '<div id="cdk-overlay-8" class="cdk-overlay-pane"'
            ' style="display: none; font-family: \'Roboto\', sans-serif;">'
            "<div>Font-quoted hidden pane</div></div>\n"
            "</div>\n"
            '<div class="cdk-global-overlay-wrapper">'
            '<span data-class="cdk-overlay-pane"></span></div>\n</div>'
        ),
    )
    for cand in inactive_overlays:
      self.assertNotIn("cdk-overlay-container", engine.sanitize_dom(cand))
      self.assertFalse(engine.compute_dom_diff(base, cand).has_changes)

  def test_sanitize_dom_preserves_active_dialog_and_normalizes_cdk_ids(self):
    """Verifies active dialogs inside .cdk-overlay-pane normalize cleanly."""
    engine = SxsDiffEngine()
    dialog_a = (
        "<body>\n<main>Trace Viewer</main>\n"
        '<div class="cdk-overlay-container">\n'
        '<div class="cdk-overlay-backdrop cdk-overlay-dark-backdrop"></div>\n'
        '<div class="cdk-overlay-connected-position-bounding-box"'
        ' style="top: 12px;">\n'
        '<div id="cdk-overlay-9" class="cdk-overlay-pane'
        ' mat-mdc-tooltip-panel"><mat-tooltip-component>Hover tip'
        "</mat-tooltip-component></div>\n</div>\n"
        '<div class="cdk-global-overlay-wrapper"'
        ' style="justify-content: center; align-items: center;">\n'
        '<div data-style="compact" data-aria-hidden="true" id="cdk-overlay-0"'
        ' class="cdk-overlay-pane mat-mdc-dialog-panel"'
        ' style="width: 760px; top: 40.5px; overflow: hidden auto;'
        " font-family: 'Roboto', sans-serif;\">\n"
        '<div class="cdk-visually-hidden cdk-focus-trap-anchor"'
        ' aria-hidden="true"></div>\n'
        '<mat-dialog-container data-test-id="cdk-overlay-0"'
        ' id="mat-mdc-dialog-0"'
        ' aria-labelledby="mat-mdc-dialog-title-0"'
        ' aria-describedby="mat-mdc-dialog-content-0" role="dialog">\n'
        '<h2 id="mat-mdc-dialog-title-0">Trace Viewer Settings</h2>\n'
        '<div id="mat-mdc-dialog-content-0"'
        ' aria-label="Show hidden threads" title="Hidden columns"'
        ' style="color: blue;">\n'
        '<div role="tab">Color Palette</div>\n'
        '<div class="divider" />\n'
        "<div hidden />\n"
        "<div hidden>Hidden dialog banner</div>\n"
        '<span class=mdc-chip>Tag</span>\n'
        '<span class="cdk-focused">Icon</span>\n'
        "<span class=cdk-mouse-focused>Badge</span>\n"
        '<span class="">EmptyClass</span>\n'
        '<input type="radio" name="mat-radio-group-0">\n'
        "</div>\n"
        '<div style="display: none;">Hidden dialog footer</div>\n'
        '<button data-class="cdk-focused"'
        ' class="mdc-button mat-mdc-button cdk-focused cdk-program-focused">'
        "Close</button>\n"
        '<button id="cancel-btn"'
        "class='mdc-button cdk-keyboard-focused'>Cancel</button>\n"
        "</mat-dialog-container>\n</div>\n</div>\n</div>\n"
        '<div style="display: none;">Post-overlay style-only</div>\n</body>'
    )
    dialog_b = (
        "<body>\n<main>Trace Viewer</main>\n"
        '<div class="cdk-overlay-container">\n'
        '<div class="cdk-global-overlay-wrapper"'
        ' style="justify-content: center;">\n'
        '<div data-style="compact" data-aria-hidden="true" id="cdk-overlay-4"'
        ' class="cdk-overlay-pane mat-mdc-dialog-panel"'
        " style='width: 760px; top: 41.0px; overflow: hidden;'>\n"
        '<mat-dialog-container data-test-id="cdk-overlay-0"'
        ' id="mat-mdc-dialog-2"'
        ' aria-labelledby="mat-mdc-dialog-title-2"'
        ' aria-describedby="mat-mdc-dialog-content-2" role="dialog">\n'
        '<h2 id="mat-mdc-dialog-title-2">Trace Viewer Settings</h2>\n'
        '<div id="mat-mdc-dialog-content-2"'
        ' aria-label="Show hidden threads" title="Hidden columns"'
        ' style="color: blue;">\n'
        '<div role="tab">Color Palette</div>\n'
        '<div class="divider" />\n'
        "<span class=mdc-chip>Tag</span>\n"
        "<span>Icon</span>\n"
        "<span>Badge</span>\n"
        "<span>EmptyClass</span>\n"
        '<input type="radio" name="mat-radio-group-3">\n'
        "</div>\n"
        '<button data-class="cdk-focused" class="mdc-button mat-mdc-button">'
        "Close</button>\n"
        '<button id="cancel-btn"'
        "class='mdc-button'>Cancel</button>\n"
        "</mat-dialog-container>\n</div>\n</div>\n</div>\n"
        '<div style="display: none;">Post-overlay style-only</div>\n</body>'
    )
    clean_a = engine.sanitize_dom(dialog_a)
    clean_b = engine.sanitize_dom(dialog_b)
    self.assertEqual(clean_a, clean_b)
    self.assertFalse(engine.compute_dom_diff(dialog_a, dialog_b).has_changes)
    self.assertIn('<div class="cdk-overlay-container">', clean_a)
    self.assertIn('data-style="compact"', clean_a)
    self.assertIn('data-aria-hidden="true"', clean_a)
    self.assertIn('data-test-id="cdk-overlay-0"', clean_a)
    self.assertIn('data-class="cdk-focused"', clean_a)
    self.assertIn('aria-label="Show hidden threads"', clean_a)
    self.assertIn('style="color: blue;"', clean_a)
    self.assertIn('<div class="divider" />', clean_a)
    self.assertIn("<span class=mdc-chip>Tag</span>", clean_a)
    self.assertIn("<span>Icon</span>", clean_a)
    self.assertIn("<span>Badge</span>", clean_a)
    self.assertIn('id="cancel-btn"class=\'mdc-button\'', clean_a)
    self.assertIn('id="cdk-overlay-N"', clean_a)
    self.assertIn('id="mat-mdc-dialog-N"', clean_a)
    self.assertIn('aria-labelledby="mat-mdc-dialog-title-N"', clean_a)
    self.assertIn('aria-describedby="mat-mdc-dialog-content-N"', clean_a)
    self.assertIn('name="mat-radio-group-N"', clean_a)
    self.assertIn("Trace Viewer Settings", clean_a)
    self.assertIn("Post-overlay style-only", clean_a)
    self.assertNotIn("cdk-overlay-backdrop", clean_a)
    self.assertNotIn("cdk-overlay-connected-position-bounding-box", clean_a)
    self.assertNotIn("cdk-focus-trap-anchor", clean_a)
    self.assertNotIn("Hidden dialog banner", clean_a)
    self.assertNotIn("Hidden dialog footer", clean_a)
    self.assertNotIn("cdk-program-focused", clean_a)
    self.assertNotIn("40.5px", clean_a)
    self.assertNotIn("overflow: hidden", clean_a)
    self.assertNotIn("Roboto", clean_a)

  def test_compute_dom_diff_detects_dialog_title_and_tab_changes(self):
    """Verifies dialog title or tab mutations inside active overlays diff."""
    engine = SxsDiffEngine()
    base_dialog = (
        "<body>\n"
        '<div class="cdk-overlay-container">\n'
        '<div class="cdk-global-overlay-wrapper">\n'
        '<div id="cdk-overlay-0" class="cdk-overlay-pane">\n'
        '<mat-dialog-container id="mat-mdc-dialog-0"'
        ' aria-labelledby="mat-mdc-dialog-title-0">\n'
        '<h2 id="mat-mdc-dialog-title-0">Trace Viewer Help</h2>\n'
        '<div role="tab">Navigation Shortcuts</div>\n'
        "</mat-dialog-container>\n</div>\n</div>\n</div>\n</body>"
    )
    changed_title = base_dialog.replace(
        "Trace Viewer Help", "Profiler Help Dialog"
    )
    changed_tab = base_dialog.replace(
        "Navigation Shortcuts", "Mouse Mode Controls"
    )

    title_diff = engine.compute_dom_diff(base_dialog, changed_title)
    self.assertTrue(title_diff.has_changes)
    self.assertIn("Trace Viewer Help", title_diff.unified_diff)
    self.assertIn("Profiler Help Dialog", title_diff.unified_diff)

    tab_diff = engine.compute_dom_diff(base_dialog, changed_tab)
    self.assertTrue(tab_diff.has_changes)
    self.assertIn("Navigation Shortcuts", tab_diff.unified_diff)
    self.assertIn("Mouse Mode Controls", tab_diff.unified_diff)

  def test_normalize_generated_attr_ids_handles_dialogs_and_tab_indices(self):
    """Verifies exported normalize_generated_attr_ids is idempotent."""
    cases = {
        "cdk-overlay-4": "cdk-overlay-N",
        "mat-mdc-dialog-2": "mat-mdc-dialog-N",
        "mat-mdc-dialog-title-2": "mat-mdc-dialog-title-N",
        "mat-mdc-dialog-title-2 custom-subtitle": (
            "mat-mdc-dialog-title-N custom-subtitle"
        ),
        "mat-radio-group-3": "mat-radio-group-N",
        "mat-mdc-checkbox-5-input": "mat-mdc-checkbox-N-input",
        "mat-select-4": "mat-select-N",
        "mat-select-4-panel": "mat-select-N-panel",
        "mat-tab-label-0-1": "mat-tab-label-N-1",
        "mat-tab-label-0-2": "mat-tab-label-N-2",
        "mat-mdc-tab-label-0-1": "mat-mdc-tab-label-N-1",
        "mat-tab-content-0-1": "mat-tab-content-N-1",
        "mat-tab-group-0-label-1": "mat-tab-group-N-label-1",
        "mat-tab-group-2-content-0": "mat-tab-group-N-content-0",
        "cdk-stepper-0-label-2": "cdk-stepper-N-label-2",
        "cdk-stepper-0-content-1": "cdk-stepper-N-content-1",
        "cdk-describedby-message-ng-1-14": "cdk-describedby-message-ng-N",
        "cdk-describedby-message-ng-5-999": "cdk-describedby-message-ng-N",
        "google-visualization-errors-all-7": (
            "google-visualization-errors-all-N"
        ),
    }
    for raw, expected in cases.items():
      once = sxs_diff_engine.normalize_generated_attr_ids(raw)
      self.assertEqual(once, expected)
      self.assertEqual(
          sxs_diff_engine.normalize_generated_attr_ids(once), expected
      )

  def test_compute_dom_diff_separates_changed_final_line(self):
    """Verifies a changed final DOM line renders as separate -/+ lines."""
    engine = SxsDiffEngine()
    diff = engine.compute_dom_diff(
        "<p>head</p>\n<div>A</div>", "<p>head</p>\n<div>B</div>"
    )
    self.assertIn("-<div>A</div>\n+<div>B</div>\n", diff.unified_diff)

  def test_sanitize_dom_filter_regex_does_not_cross_filter_tags(self):
    """Verifies <filter> regex removes blur filters without crossing tags."""
    engine = SxsDiffEngine()
    dom = (
        "<svg><filter id='f1'><feOffset dx='1' dy='1'/></filter>"
        "<filter id='f2'><feGaussianBlur stdDeviation='2'/></filter></svg>"
    )
    cleaned = engine.sanitize_dom(dom)
    self.assertIn("<filter id='f1'><feOffset dx='1' dy='1'/></filter>", cleaned)
    self.assertNotIn("feGaussianBlur", cleaned)
    self.assertNotIn("f2", cleaned)

  def test_sanitize_dom_quote_aware_tag_attributes(self):
    """Verifies element removal handles tag attributes with > in quotes."""
    engine = SxsDiffEngine()
    dom = (
        '<div data-condition="count > 5" style="display: none"'
        ' aria-hidden="true"><span>Hidden Item</span></div>'
        '<div data-condition="count > 5"><span>Visible Item</span></div>'
    )
    cleaned = engine.sanitize_dom(dom)
    self.assertNotIn("Hidden Item", cleaned)
    self.assertIn("Visible Item", cleaned)
    self.assertIn('data-condition="count > 5"', cleaned)

  def test_sanitize_dom_preserves_unmatched_closing_tag_with_matching_attrs(
      self,
  ):
    """Verifies unmatched closing tags with filter attrs are not stripped."""
    engine = SxsDiffEngine()
    dom = (
        '</script src="https://www.gstatic.com/charts/loader.js">'
        "<div>keep me</div>"
    )
    cleaned = engine.sanitize_dom(dom)
    self.assertIn("<div>keep me</div>", cleaned)

  def test_compute_network_diff_normalizes_query_params(self):
    """Verifies query parameters are normalized order-independently."""
    engine = SxsDiffEngine()
    reqs_a: list[dict[str, object]] = [
        {"method": "GET", "url": "/data?run=foo&tag=overview", "status": 200}
    ]
    reqs_b: list[dict[str, object]] = [
        {"method": "GET", "url": "/data?tag=overview&run=foo", "status": 200}
    ]
    diff = engine.compute_network_diff(reqs_a, reqs_b)
    self.assertFalse(diff.has_changes)
    self.assertEqual(diff.status_mismatches, [])

    # A blank value is still part of the request, so it is not dropped.
    diff_blank = engine.compute_network_diff(
        [{"method": "GET", "url": "/data?host=&run=foo", "status": 200}],
        [{"method": "GET", "url": "/data?run=foo", "status": 200}],
    )
    self.assertTrue(diff_blank.has_changes)

  def test_compute_network_diff_flags_unparseable_status(self):
    """Verifies a non-numeric status never compares equal to a real HTTP 200."""
    engine = SxsDiffEngine()
    reqs_a: list[dict[str, object]] = [
        {"method": "GET", "url": "/data", "status": 200}
    ]
    reqs_b: list[dict[str, object]] = [
        {"method": "GET", "url": "/data", "status": "ERR_CONNECTION_RESET"}
    ]

    diff = engine.compute_network_diff(reqs_a, reqs_b)

    self.assertTrue(diff.has_changes)
    self.assertIn("ERR_CONNECTION_RESET", "\n".join(diff.status_mismatches))

  def test_evaluate_waypoint_and_manifest_approval(self):
    """Verifies waypoint evaluation and verdict calculation."""
    engine = SxsDiffEngine()
    img_a = _create_test_image((200, 200, 200))
    img_b = _create_test_image((200, 200, 200))
    dom = "<html><body><div>Hello</div></body></html>"

    # Identical waypoint -> SAME
    waypoint_diff = _evaluate(
        engine,
        img_a,
        img_b,
        html_a=dom,
        requests_a=[{"method": "GET", "url": "/data", "status": 200}],
        requests_b=[{"method": "GET", "url": "/data", "status": 200}],
        journey="journey_1",
        waypoint="waypoint_1",
    )
    self.assertEqual(waypoint_diff.visual.diff_pixels, 0)
    self.assertFalse(waypoint_diff.dom.has_changes)
    self.assertFalse(waypoint_diff.network.has_changes)
    self.assertIsNotNone(waypoint_diff.diff_hash)
    self.assertEqual(waypoint_diff.verdict, "SAME")

    # Network status mismatch (200 -> 500) -> CHANGED
    waypoint_net_diff = _evaluate(
        engine,
        img_a,
        img_b,
        html_a=dom,
        requests_a=[{"method": "GET", "url": "/data", "status": 200}],
        requests_b=[{"method": "GET", "url": "/data", "status": 500}],
        journey="journey_1",
        waypoint="waypoint_1",
    )
    self.assertTrue(waypoint_net_diff.network.has_changes)
    self.assertEqual(waypoint_net_diff.verdict, "CHANGED")

    # Out-of-order network requests -> SAME
    waypoint_reordered_net = _evaluate(
        engine,
        img_a,
        img_b,
        html_a=dom,
        requests_a=[
            {"method": "GET", "url": "/endpoint_1", "status": "200"},
            {"method": "GET", "url": "/endpoint_2", "status": 200},
        ],
        requests_b=[
            {"method": "GET", "url": "/endpoint_2", "status": 200},
            {"method": "GET", "url": "/endpoint_1", "status": 200},
        ],
        journey="journey_1",
        waypoint="waypoint_1",
    )
    self.assertFalse(waypoint_reordered_net.network.has_changes)
    self.assertEqual(waypoint_reordered_net.verdict, "SAME")

  def test_diff_hash_covers_dom_changes_past_the_display_cap(self):
    """Verifies the approval hash binds DOM lines the report never shows."""
    engine = SxsDiffEngine()
    img = _create_test_image((200, 200, 200))
    baseline = "\n".join(f"<div>base {i}</div>" for i in range(200))
    candidate = "\n".join(f"<div>cand {i}</div>" for i in range(200))
    late_regression = candidate.replace(
        "<div>cand 199</div>", "<div>regressed</div>"
    )

    def evaluate(html_b: str):
      return _evaluate(engine, img, html_a=baseline, html_b=html_b)

    clean = evaluate(candidate)
    regressed = evaluate(late_regression)

    # The rendered diff is capped at 100 lines, so both waypoints display the
    # same delta. An approval recorded for one must not carry over to the
    # other regardless.
    self.assertEqual(clean.dom.unified_diff, regressed.dom.unified_diff)
    self.assertNotEqual(clean.diff_hash, regressed.diff_hash)

  def test_diff_hash_distinguishes_geometry_regressions(self):
    """Verifies equal-area geometry regressions get distinct approval hashes."""
    engine = SxsDiffEngine()
    baseline = _create_test_image((255, 0, 0), size=(50, 50))
    # Each candidate adds 30x50 of new area against the baseline, so the
    # measured pixel counts are equal and the extents are the only thing that
    # can tell a page that grew taller from one that grew wider.
    taller = _create_test_image((255, 0, 0), size=(50, 80))
    wider = _create_test_image((255, 0, 0), size=(80, 50))

    def evaluate(candidate: bytes):
      return _evaluate(engine, baseline, candidate, html_a="<div>Stable</div>")

    grew_taller = evaluate(taller)
    grew_wider = evaluate(wider)

    self.assertEqual(
        grew_taller.visual.diff_pixels, grew_wider.visual.diff_pixels
    )
    self.assertNotEqual(grew_taller.diff_hash, grew_wider.diff_hash)

    # Even when added area matches background color (diff_pixels == 0),
    # dimension_mismatch must still hash to distinct digests.
    base_white = _create_test_image((255, 255, 255), size=(50, 50))
    taller_white = _create_test_image((255, 255, 255), size=(50, 80))
    wider_white = _create_test_image((255, 255, 255), size=(80, 50))
    w_taller = _evaluate(engine, base_white, taller_white, html_a="<p>S</p>")
    w_wider = _evaluate(engine, base_white, wider_white, html_a="<p>S</p>")
    self.assertEqual(w_taller.visual.diff_pixels, 0)
    self.assertEqual(w_wider.visual.diff_pixels, 0)
    self.assertNotEqual(w_taller.diff_hash, w_wider.diff_hash)

  def test_manifest_file_loading_and_verdict(self):
    """Verifies SxsDiffEngine loads and enforces approved_manifest.json."""
    img_a = _create_test_image((100, 100, 100))
    img_b = _create_test_image((200, 200, 200))
    dom_a = "<div>Before</div>"
    dom_b = "<div>After</div>"

    unapproved_engine = SxsDiffEngine()
    diff = _evaluate(
        unapproved_engine,
        img_a,
        img_b,
        html_a=dom_a,
        html_b=dom_b,
        journey="test_j",
        waypoint="test_w",
    )
    self.assertEqual(diff.verdict, "CHANGED")
    self.assertFalse(diff.is_approved)

    with tempfile.TemporaryDirectory() as tmpdir:
      manifest_path = os.path.join(tmpdir, "approved_manifest.json")
      manifest_data = {
          "approved_diffs": {
              "test_j:test_w": {
                  "diff_hash": diff.diff_hash,
                  "rationale": "Intentional UI redesign",
              }
          }
      }
      pathlib.Path(manifest_path).write_text(
          json.dumps(manifest_data), encoding="utf-8"
      )

      approved_engine = SxsDiffEngine(approved_manifest_path=manifest_path)
      approved_diff = _evaluate(
          approved_engine,
          img_a,
          img_b,
          html_a=dom_a,
          html_b=dom_b,
          journey="test_j",
          waypoint="test_w",
      )
      self.assertEqual(approved_diff.verdict, "APPROVED")
      self.assertTrue(approved_diff.is_approved)
      self.assertEqual(
          approved_diff.approval_rationale, "Intentional UI redesign"
      )

  def test_sxs_report_generation(self):
    """Verifies self-contained HTML certification report generation."""
    engine = SxsDiffEngine()
    img_a = _create_test_image((128, 128, 128))
    img_b = _create_test_image((255, 0, 0))
    dom_a = "<div>Benchmark Original</div>\n<footer></footer>"
    dom_b = "<div>Benchmark Candidate</div>\n<footer></footer>"

    diff_same = _evaluate(engine, img_a, html_a=dom_a)
    diff_changed = _evaluate(
        engine,
        img_a,
        img_b,
        html_a=dom_a,
        html_b=dom_b,
        requests_a=[{"method": "GET", "url": "/hlo", "status": 200}],
        requests_b=[{"method": "GET", "url": "/hlo", "status": 500}],
        waypoint="hlo_stats",
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      out_path = os.path.join(tmpdir, "report.html")
      report_path = generate_sxs_html_report(
          [diff_same, diff_changed], out_path
      )
      self.assertEqual(report_path, out_path)
      content = pathlib.Path(report_path).read_text(encoding="utf-8")
      self.assertIn("<!DOCTYPE html>", content)
      self.assertIn(
          "OpenXLA XProf A/B User Journey Certification Report", content
      )
      self.assertIn("triage — overview", content)
      self.assertIn("triage — hlo_stats", content)
      self.assertIn("PASS (Identical)", content)
      self.assertIn("DIFF DETECTED", content)
      self.assertIn("Author Action Required", content)
      self.assertIn("Author UI Diff Approval Portal", content)
      self.assertNotIn("Reviewer Certification", content)
      self.assertIn("data:image/png;base64,", content)
      self.assertIn("DOM Structure Divergence (+1 / -1)", content)
      self.assertIn(
          '<span class="diff-added">+&lt;div&gt;Benchmark Candidate'
          "&lt;/div&gt;</span>",
          content,
      )
      self.assertIn(
          '<span class="diff-deleted">-&lt;div&gt;Benchmark Original'
          "&lt;/div&gt;</span>",
          content,
      )
      # The +++/--- file headers are context, not changes.
      self.assertNotIn('<span class="diff-added">+++', content)
      self.assertNotIn('<span class="diff-deleted">---', content)
      self.assertIn(
          '<li class="network-item network-item-mismatch">Endpoint divergence'
          " &#x27;GET /hlo&#x27; (Status 500)",
          content,
      )

  def test_sxs_report_namespaces_element_ids_per_waypoint(self):
    """Verifies each waypoint card gets a distinct element id namespace."""
    engine = SxsDiffEngine()
    img_a = _create_test_image((128, 128, 128))
    img_b = _create_test_image((255, 0, 0))
    diffs = [
        _evaluate(
            engine,
            img_a,
            img_b,
            html_a="<div>Baseline</div>",
            html_b="<div>Candidate</div>",
            waypoint=name,
        )
        for name in ("overview", "hlo_stats")
    ]

    content = _render_report(diffs)

    # Both cards render the slider controls, so a shared id namespace would
    # make the second card's handle drag the first card's images.
    self.assertIn('id="slider-handle-wp_0"', content)
    self.assertIn('id="slider-handle-wp_1"', content)
    self.assertIn("setVisualMode('wp_0', 'slider')", content)
    self.assertIn("setVisualMode('wp_1', 'slider')", content)

  def test_sxs_report_renders_tab_per_waypoint(self):
    """Verifies the tab strip lists waypoints and marks first active."""
    engine = SxsDiffEngine()
    img = _create_test_image((128, 128, 128))
    dom = "<div>Stable</div>"
    same = _evaluate(engine, img, html_a=dom)
    changed = _evaluate(
        engine,
        img,
        _create_test_image((255, 0, 0)),
        html_a=dom,
        html_b="<div>Shifted</div>",
        waypoint="hlo_stats",
    )

    content = _render_report([same, changed])

    self.assertIn(
        '<button type="button" class="tab active" onclick="switchWaypoint(0)">',
        content,
    )
    self.assertIn(
        '<button type="button" class="tab" onclick="switchWaypoint(1)">',
        content,
    )
    # The class names alone also appear in the inlined CSS.
    self.assertIn(
        '<span class="tab-status-pass"></span> triage: overview\n', content
    )
    self.assertIn(
        '<span class="tab-status-diff"></span> triage: hlo_stats (CHANGED)\n',
        content,
    )

  def test_sxs_report_renders_dimension_mismatch_banner(self):
    """Verifies the layout-shift banner renders alongside the diff heatmap."""
    engine = SxsDiffEngine()
    diff = _evaluate(
        engine,
        _create_test_image((255, 255, 255), size=(50, 50)),
        _create_test_image((255, 255, 255), size=(50, 80)),
        html_a="<div>Stable</div>",
    )
    self.assertIsNotNone(diff.visual.dimension_mismatch)
    self.assertIsNotNone(diff.visual.heatmap_png_bytes)

    content = _render_report([diff])

    # The banner and the heatmap are complementary, not mutually exclusive:
    # the banner names the geometry delta, the heatmap shows where it landed.
    self.assertIn("Viewport Layout Shift Detected", content)
    self.assertIn("(50, 50) vs (50, 80)", content)
    self.assertIn("Visual Divergence", content)

  def test_sxs_report_omits_screenshots_for_identical_waypoints(self):
    """Verifies a byte-identical waypoint inlines no screenshots."""
    engine = SxsDiffEngine()
    img = _create_test_image((128, 128, 128))
    dom = "<div>Stable</div>"
    same = _evaluate(engine, img, html_a=dom)
    changed = _evaluate(
        engine,
        img,
        _create_test_image((255, 0, 0)),
        html_a=dom,
        waypoint="hlo_stats",
    )

    same_only = _render_report([same])
    with_change = _render_report([same, changed])

    # The engine builds a heatmap unconditionally, so gating on its presence
    # inlined five screenshots per waypoint even where the two walks agreed.
    self.assertNotIn("data:image/png;base64,", same_only)
    self.assertIn("PASS (Identical)", same_only)
    self.assertIn("data:image/png;base64,", with_change)

  def test_sxs_report_shows_rendered_pages_without_pixel_delta(self):
    """Verifies a DOM/network-only divergence shows both rendered pages."""
    engine = SxsDiffEngine()
    img = _create_test_image((128, 128, 128))
    diff = _evaluate(
        engine,
        img,
        html_a="<div>Baseline</div>",
        html_b="<div>Candidate</div>",
        requests_b=[{"method": "GET", "url": "/data", "status": 200}],
    )
    self.assertEqual(diff.verdict, "CHANGED")
    self.assertLessEqual(
        diff.visual.diff_ratio, sxs_diff_engine.MAX_VISUAL_DIFF_RATIO
    )

    content = _render_report([diff])

    # A reviewer asked to approve this waypoint has to be able to see it, so
    # both pages are rendered even though no pixel moved beyond the budget.
    # The heading says why the pixel-delta views are absent.
    self.assertIn(
        "Rendered Pages (DOM changed; network changed; pixels within noise"
        " budget)",
        content,
    )
    self.assertIn("Baseline Golden", content)
    self.assertIn("Candidate Run", content)
    self.assertEqual(content.count("data:image/png;base64,"), 2)
    # The pixel-delta views stay gated: no swipe slider and no heatmap. The
    # report shell builds the same ID prefixes in JavaScript, so this checks
    # for the rendered elements rather than the prefixes.
    self.assertIn('id="context-sec-wp_0"', content)
    self.assertNotIn('id="view-slider-wp_0"', content)
    self.assertNotIn('id="view-heatmap-wp_0"', content)

  def test_sxs_report_survives_missing_section_templates(self):
    """Verifies an unreadable section template cannot destroy the report."""
    engine = SxsDiffEngine()
    diff = _evaluate(
        engine,
        _create_test_image((128, 128, 128)),
        _create_test_image((255, 0, 0)),
        html_a="<div>Baseline</div>",
        html_b="<div>Candidate</div>",
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      templates = pathlib.Path(tmpdir) / "templates"
      templates.mkdir()
      (templates / "sxs_report_template.html").write_text(
          "<html>$styles|$summary_text|$badge_class|$badge_text|$tabs_html|"
          "$cards_html|$approval_portal_html|$unapproved_json</html>",
          encoding="utf-8",
      )
      (templates / "report_styles.css").write_text("", encoding="utf-8")
      content = _render_report([diff], template_dir=templates)

    self.assertIn("DIFF DETECTED", content)
    self.assertIn(diff.diff_hash, content)
    self.assertIn("Section unavailable", content)

  def test_sxs_report_approval_portal_makes_no_unearned_claims(self):
    """Verifies the portal does not certify the run it reports on."""
    engine = SxsDiffEngine()
    diff = _evaluate(
        engine,
        _create_test_image((128, 128, 128)),
        _create_test_image((255, 0, 0)),
        html_a="<div>Baseline</div>",
        html_b="<div>Candidate</div>",
    )

    content = _render_report([diff])

    # Approving in the portal writes nothing and submits nothing, so the page
    # must not repaint its own badge green.
    self.assertIn('class="badge badge-fail"', content)
    self.assertNotIn("ALL JOURNEYS CERTIFIED", content)

  def test_sxs_report_builds_on_existing_approvals(self):
    """Verifies the report embeds the approvals the gate read."""
    diff = _evaluate(
        SxsDiffEngine(approved_manifest_path=""),
        _create_test_image((128, 128, 128)),
        _create_test_image((255, 0, 0)),
    )
    existing = {
        "diff_hash": "0123456789abcdef",
        "decision": "INTENTIONAL",
        "rationale": "allow </script>&",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
      manifest = os.path.join(tmpdir, "approved_manifest.json")
      pathlib.Path(manifest).write_text(
          json.dumps({"approved_diffs": {"triage:hlo_stats": existing}}),
          encoding="utf-8",
      )
      path = generate_sxs_html_report(
          [diff], os.path.join(tmpdir, "report.html"), manifest_path=manifest
      )
      content = pathlib.Path(path).read_text(encoding="utf-8")

    # The page's Approve button merges into this object, so replacing
    # approved_manifest.json with its output keeps the earlier approval.
    embedded = content.split("const currentApprovedDiffs = ", 1)[1]
    embedded = embedded.split(";\n", 1)[0]
    self.assertNotIn("</script>&", embedded)
    self.assertEqual(json.loads(embedded), {"triage:hlo_stats": existing})

  def test_sxs_report_renders_pixel_delta_views(self):
    """Verifies a real pixel delta earns the slider and heatmap views."""
    engine = SxsDiffEngine()
    diff = _evaluate(
        engine,
        _create_test_image((128, 128, 128)),
        _create_test_image((255, 0, 0)),
    )
    self.assertGreater(
        diff.visual.diff_ratio, sxs_diff_engine.MAX_VISUAL_DIFF_RATIO
    )

    content = _render_report([diff])

    # The DOM-only test asserts these same IDs are absent. Pinning them here
    # keeps that assertion honest: if the ID scheme is ever renamed, this
    # fails rather than letting the absence check pass against nothing.
    self.assertIn('id="view-slider-wp_0"', content)
    self.assertIn('id="view-heatmap-wp_0"', content)
    self.assertNotIn('id="context-sec-wp_0"', content)

  def test_sxs_report_side_labels_do_not_overlap_screenshots(self):
    """Verifies side-label headers sit above screenshots without overlapping."""
    engine = SxsDiffEngine()
    diff = _evaluate(
        engine,
        _create_test_image((128, 128, 128)),
        _create_test_image((255, 0, 0)),
    )
    content = _render_report([diff])

    side_label_rule = content.split(".side-label {", 1)[1].split("}", 1)[0]
    self.assertNotIn("position: absolute", side_label_rule)
    self.assertIn("display: flex", side_label_rule)

    self.assertIn('class="slider-header"', content)
    self.assertIn('id="slider-stage-wp_0"', content)
    slider_stage_block = content.split('id="slider-stage-wp_0"', 1)[1].split(
        "<!-- Diff Heatmap View -->", 1
    )[0]
    self.assertNotIn("side-label", slider_stage_block)

  def test_publish_report_artifact_writes_to_undeclared_outputs(self):
    """Verifies the report is copied into the Bazel undeclared outputs dir."""
    with tempfile.TemporaryDirectory() as tmpdir:
      source = pathlib.Path(tmpdir) / "report.html"
      source.write_text("<html></html>", encoding="utf-8")
      outputs_dir = pathlib.Path(tmpdir) / "outputs"
      outputs_dir.mkdir()

      published = publish_report_artifact(str(source), str(outputs_dir))

      destination = outputs_dir / "sxs_report.html"
      self.assertEqual(published, str(destination))
      self.assertEqual(destination.read_text(encoding="utf-8"), "<html></html>")
      self.assertEqual(
          publish_report_artifact(str(destination), str(outputs_dir)),
          str(destination),
      )

  def test_publish_report_artifact_skips_unusable_outputs_dir(self):
    """Verifies publication is skipped when no outputs directory is usable."""
    with tempfile.TemporaryDirectory() as tmpdir:
      source = pathlib.Path(tmpdir) / "report.html"
      source.write_text("<html></html>", encoding="utf-8")

      self.assertIsNone(publish_report_artifact(str(source), None))
      self.assertIsNone(publish_report_artifact(str(source), ""))

  def test_spatial_diff_hash_uniqueness(self):
    """Verifies equal-count pixel changes at different positions differ."""
    engine = SxsDiffEngine()
    base_img = Image.new("RGB", (20, 20), color=(0, 0, 0))
    buf_base = io.BytesIO()
    base_img.save(buf_base, format="PNG")
    base_bytes = buf_base.getvalue()

    img_top_left = base_img.copy()
    img_top_left.putpixel((0, 0), (255, 0, 0))
    buf_tl = io.BytesIO()
    img_top_left.save(buf_tl, format="PNG")

    img_bottom_right = base_img.copy()
    img_bottom_right.putpixel((19, 19), (255, 0, 0))
    buf_br = io.BytesIO()
    img_bottom_right.save(buf_br, format="PNG")

    wp_tl = _evaluate(
        engine,
        base_bytes,
        buf_tl.getvalue(),
        html_a="<p>A</p>",
        journey="j",
        waypoint="w",
    )
    wp_br = _evaluate(
        engine,
        base_bytes,
        buf_br.getvalue(),
        html_a="<p>A</p>",
        journey="j",
        waypoint="w",
    )
    self.assertEqual(wp_tl.visual.diff_pixels, 1)
    self.assertEqual(wp_br.visual.diff_pixels, 1)
    self.assertNotEqual(wp_tl.diff_hash, wp_br.diff_hash)

    # Sub-threshold candidate noise away from the change keeps the approval.
    img_noisy = img_top_left.copy()
    img_noisy.putpixel((10, 10), (8, 8, 8))
    buf_nz = io.BytesIO()
    img_noisy.save(buf_nz, format="PNG")
    wp_noisy = _evaluate(
        engine,
        base_bytes,
        buf_nz.getvalue(),
        html_a="<p>A</p>",
        journey="j",
        waypoint="w",
    )
    self.assertEqual(wp_noisy.diff_hash, wp_tl.diff_hash)

  def test_network_diff_canonical_sig_edge_cases(self):
    """Verifies canonical_sig handles boolean status, NaN, and None fields."""
    engine = SxsDiffEngine()
    reqs_a: list[dict[str, object]] = [
        {"method": None, "url": None, "status": True},
        {"method": "POST", "url": "/api?b=1&a=2", "status": float("nan")},
    ]
    reqs_b: list[dict[str, object]] = [
        {"method": "GET", "url": "", "status": 1},
        {"method": "POST", "url": "/api?a=2&b=1", "status": "nan"},
    ]
    diff = engine.compute_network_diff(reqs_a, reqs_b)
    # True (bool) must not coerce to 1 (int); float("nan") must render as "nan"
    self.assertTrue(diff.has_changes)
    self.assertEqual(len(diff.status_mismatches), 2)
    has_status_match = any(
        "Status True" in m or "Status 1" in m for m in diff.status_mismatches
    )
    self.assertTrue(has_status_match)

    # None method/url defaults to GET and empty string
    diff_defaults = engine.compute_network_diff(
        [{"method": None, "url": None, "status": 200}],
        [{"method": "GET", "url": "", "status": 200}],
    )
    self.assertFalse(diff_defaults.has_changes)

    # Distinct URL paths are preserved and detected
    diff_paths = engine.compute_network_diff(
        [{"method": "GET", "url": "/a", "status": 200}],
        [{"method": "GET", "url": "/b", "status": 200}],
    )
    self.assertTrue(diff_paths.has_changes)

    # Distinct HTTP methods with identical URL/status are detected and formatted
    diff_methods = engine.compute_network_diff(
        [{"method": None, "url": "/a", "status": 200}],
        [{"method": "POST", "url": "/a", "status": 200}],
    )
    self.assertTrue(diff_methods.has_changes)
    self.assertIn(
        "Endpoint divergence 'GET /a' (Status 200): 1 in Baseline vs 0 in"
        " Candidate",
        diff_methods.status_mismatches,
    )
    self.assertIn(
        "Endpoint divergence 'POST /a' (Status 200): 0 in Baseline vs 1 in"
        " Candidate",
        diff_methods.status_mismatches,
    )

  def test_approve_waypoint_lifecycle(self):
    """Verifies approve_waypoint creates, merges, and updates entries."""
    with tempfile.TemporaryDirectory() as tmpdir:
      manifest_path = os.path.join(tmpdir, "manifest.json")

      # 1. Create new manifest
      approve_waypoint(
          "triage",
          "overview",
          "hash_111",
          manifest_path=manifest_path,
          rationale="Initial spec",
      )
      data = json.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
      entry = data["approved_diffs"]["triage:overview"]
      self.assertEqual(entry["diff_hash"], "hash_111")
      self.assertEqual(entry["decision"], "INTENTIONAL")
      self.assertEqual(entry["rationale"], "Initial spec")
      self.assertIn("timestamp", entry)
      # Sorted keys keep re-approval diffs of the checked-in manifest minimal.
      self.assertEqual(list(entry), sorted(entry))

      # 2. Merge additional entry without clobbering existing
      approve_waypoint(
          "triage", "hlo_stats", "hash_222", manifest_path=manifest_path
      )
      data = json.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
      self.assertEqual(len(data["approved_diffs"]), 2)
      self.assertEqual(
          data["approved_diffs"]["triage:overview"]["diff_hash"], "hash_111"
      )
      self.assertEqual(
          data["approved_diffs"]["triage:hlo_stats"]["diff_hash"], "hash_222"
      )

      # 3. Update existing entry with new hash and rationale
      approve_waypoint(
          "triage",
          "overview",
          "hash_333",
          manifest_path=manifest_path,
          rationale="Updated spec",
      )
      data = json.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
      self.assertEqual(len(data["approved_diffs"]), 2)
      self.assertEqual(
          data["approved_diffs"]["triage:overview"]["diff_hash"], "hash_333"
      )
      self.assertEqual(
          data["approved_diffs"]["triage:overview"]["rationale"], "Updated spec"
      )

  def test_approve_waypoint_validation_and_recovery(self):
    """Verifies input validation and recovery on empty or corrupted files."""
    with tempfile.TemporaryDirectory() as tmpdir:
      manifest_path = os.path.join(tmpdir, "manifest.json")

      # Rejects blank and whitespace-only inputs
      for j, w, h in [
          ("", "w", "h"),
          ("j", "", "h"),
          ("j", "w", ""),
          (" ", "w", "h"),
          ("j", " ", "h"),
          ("j", "w", " "),
      ]:
        with self.assertRaises(ValueError):
          approve_waypoint(j, w, h, manifest_path=manifest_path)

      # Rejects corrupted JSON
      pathlib.Path(manifest_path).write_text("{bad: json", encoding="utf-8")
      with self.assertRaises(ValueError):
        approve_waypoint("j", "w", "h", manifest_path=manifest_path)

      # Recovers gracefully from empty file
      pathlib.Path(manifest_path).write_text("", encoding="utf-8")
      approve_waypoint("j", "w", "h", manifest_path=manifest_path)
      data = json.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
      self.assertEqual(data["approved_diffs"]["j:w"]["diff_hash"], "h")

      # Recovers gracefully from corrupted non-dict entry
      pathlib.Path(manifest_path).write_text(
          json.dumps({"approved_diffs": {"j:w": "corrupted_string"}}),
          encoding="utf-8",
      )
      approve_waypoint("j", "w", "new_hash", manifest_path=manifest_path)
      data = json.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
      self.assertEqual(data["approved_diffs"]["j:w"]["diff_hash"], "new_hash")

      # Cleans up temporary file when os.replace fails
      with mock.patch(
          "os.replace", side_effect=OSError("Simulated replace failure")
      ):
        with self.assertRaises(OSError):
          approve_waypoint("j", "w", "fail_hash", manifest_path=manifest_path)
      self.assertEqual(list(pathlib.Path(tmpdir).glob(".*.tmp.*")), [])

  def test_get_default_manifest_path_resolves(self):
    """Verifies default manifest path points to approved_manifest.json."""
    self.assertEqual(get_default_manifest_path().name, "approved_manifest.json")

  def test_cli_approve(self):
    """Verifies CLI approve updates manifest or fails on missing args."""
    with tempfile.TemporaryDirectory() as tmpdir:
      manifest_path = os.path.join(tmpdir, "cli_manifest.json")
      buf = io.StringIO()
      with contextlib.redirect_stdout(buf):
        exit_code = sxs_main([
            "approve",
            "--journey",
            "cli_journey",
            "--waypoint",
            "cli_wp",
            "--hash",
            "deadbeef12345678",
            "--manifest",
            manifest_path,
            "--rationale",
            "Approved in terminal",
        ])
      self.assertEqual(exit_code, 0)
      self.assertIn("Successfully approved cli_journey:cli_wp", buf.getvalue())
      data = json.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
      entry = data["approved_diffs"]["cli_journey:cli_wp"]
      self.assertEqual(entry["diff_hash"], "deadbeef12345678")
      self.assertEqual(entry["rationale"], "Approved in terminal")

    for missing_args in (
        [],
        ["approve", "--waypoint", "cli_wp", "--hash", "deadbeef12345678"],
        ["approve", "--journey", "cli_journey", "--hash", "deadbeef12345678"],
        ["approve", "--journey", "cli_journey", "--waypoint", "cli_wp"],
    ):
      with contextlib.redirect_stderr(io.StringIO()):
        with self.assertRaises(SystemExit):
          sxs_main(missing_args)

  def test_sxs_report_3_state_summary_banner(self):
    """Verifies report summary banner supports identical, approved, and diff."""
    engine = SxsDiffEngine()
    img_a = _create_test_image((128, 128, 128))
    img_b = _create_test_image((255, 0, 0))

    diff_same = _evaluate(engine, img_a)

    with tempfile.TemporaryDirectory() as tmpdir:
      content_identical = _render_report([diff_same])
      self.assertIn("ALL WAYPOINTS IDENTICAL", content_identical)
      self.assertIn("badge badge-pass", content_identical)
      self.assertIn("100% Identical to Baseline", content_identical)
      self.assertNotIn('id="approval-card"', content_identical)
      self.assertNotIn('id="reviewer-guidance-card"', content_identical)
      manifest_path = os.path.join(tmpdir, "approved_manifest.json")
      diff_changed = _evaluate(
          engine,
          img_a,
          img_b,
          html_a="<div>Base</div>",
          html_b="<div>Cand</div>",
          waypoint="hlo_stats",
      )
      approve_waypoint(
          "triage",
          "hlo_stats",
          diff_changed.diff_hash,
          manifest_path=manifest_path,
          rationale="Approved update",
      )
      approved_engine = SxsDiffEngine(approved_manifest_path=manifest_path)
      diff_approved = _evaluate(
          approved_engine,
          img_a,
          img_b,
          html_a="<div>Base</div>",
          html_b="<div>Cand</div>",
          waypoint="hlo_stats",
      )
      content_approved = _render_report([diff_same, diff_approved])
      self.assertIn("AUTHOR APPROVED — PENDING REVIEW", content_approved)
      self.assertIn("badge badge-approved", content_approved)
      self.assertIn(
          "Author Approved in Manifest — Code Reviewer: Inspect APPROVED Tabs"
          " Below",
          content_approved,
      )
      self.assertIn('id="reviewer-guidance-card"', content_approved)
      self.assertIn("No button click or manifest edit", content_approved)
      self.assertNotIn('id="approval-card"', content_approved)
      self.assertIn(
          '<span class="tab-status-approved"></span>'
          " triage: hlo_stats (APPROVED)",
          content_approved,
      )
      self.assertIn(
          '<span class="status-approved">APPROVED (Approved update)</span>',
          content_approved,
      )
      content_diff = _render_report([diff_same, diff_approved, diff_changed])
      self.assertIn("DIFF DETECTED", content_diff)
      self.assertIn("badge badge-fail", content_diff)
      self.assertIn("Author Action Required", content_diff)
      self.assertIn('id="approval-card"', content_diff)
      self.assertNotIn('id="reviewer-guidance-card"', content_diff)

  def test_sxs_report_embeds_escaped_report_url_for_tag_copy(self):
    """Verifies XPROF_SXS_REPORT_URL is embedded safely for tag copy."""
    engine = SxsDiffEngine()
    diff = _evaluate(
        engine,
        _create_test_image((0, 0, 0)),
        _create_test_image((255, 255, 255)),
        html_a="<div>A</div>",
        html_b="<div>B</div>",
    )
    sample_url = (
        "https://artifacts.example.test/runs/42/sxs_report.html?a=1&b=<x>"
    )
    with mock.patch.dict(
        os.environ, {"XPROF_SXS_REPORT_URL": sample_url}, clear=False
    ):
      content = _render_report([diff])

    embedded = content.split("const reportUrl = ", 1)[1].split(";\n", 1)[0]
    self.assertNotIn("<x>", embedded)
    self.assertEqual(json.loads(embedded), sample_url)
    self.assertIn('id="report-tag-section"', content)
    self.assertIn("Copy UI_SXS_REPORT Tag to Clipboard", content)

  def test_sxs_report_unapproved_json_escapes_script_tags(self):
    """Verifies <script> JSON payload escapes <, >, and & characters."""
    engine = SxsDiffEngine()
    diff = _evaluate(
        engine,
        _create_test_image((0, 0, 0)),
        _create_test_image((255, 255, 255)),
        html_a="<div>A</div>",
        html_b="<div>B</div>",
        journey="<script>alert(1)</script>",
        waypoint="tag&test",
    )
    content = _render_report([diff])
    self.assertNotIn("<script>alert", content.split("<script>")[1])
    self.assertIn(r"\u003cscript\u003ealert(1)\u003c/script\u003e", content)
    self.assertIn(r"\u0026", content)

  def test_sub_budget_visual_noise_does_not_alter_diff_hash_or_bloat_report(
      self,
  ):
    """Verifies sub-budget pixel noise keeps diff_hash stable and skips PNGs."""
    engine = SxsDiffEngine()
    base_img = Image.new("RGB", (100, 100), (120, 120, 120))
    noisy_img = base_img.copy()
    # 1 pixel out of 10,000 = 0.0001 <= 0.001 (_MAX_VISUAL_DIFF_RATIO).
    noisy_img.putpixel((50, 50), (250, 250, 250))

    buf_a = io.BytesIO()
    base_img.save(buf_a, format="PNG")
    buf_b = io.BytesIO()
    noisy_img.save(buf_b, format="PNG")

    diff_clean = _evaluate(
        engine,
        buf_a.getvalue(),
        html_a="<div>Old</div>",
        html_b="<div>New</div>",
        journey="j",
        waypoint="w",
    )
    diff_noisy = _evaluate(
        engine,
        buf_a.getvalue(),
        buf_b.getvalue(),
        html_a="<div>Old</div>",
        html_b="<div>New</div>",
        journey="j",
        waypoint="w",
    )
    self.assertEqual(diff_clean.diff_hash, diff_noisy.diff_hash)

    same_noisy = _evaluate(
        engine,
        buf_a.getvalue(),
        buf_b.getvalue(),
        journey="j",
        waypoint="w_same",
    )
    self.assertEqual(same_noisy.verdict, "SAME")
    content = _render_report([same_noisy])
    self.assertNotIn("data:image/png;base64,", content)

  def test_evaluate_waypoint_allows_small_visual_pixel_budget(self):
    """Verifies verdicts allow <=0.1% pixel noise without DOM/net diffs."""
    engine = SxsDiffEngine()
    base_img = Image.new("RGB", (100, 10), (255, 255, 255))
    buf_base = io.BytesIO()
    base_img.save(buf_base, format="PNG")

    # 1 differing pixel out of 1000 (0.001 == _MAX_VISUAL_DIFF_RATIO) -> SAME
    within_budget_img = base_img.copy()
    within_budget_img.putpixel((0, 0), (0, 0, 0))
    buf_within = io.BytesIO()
    within_budget_img.save(buf_within, format="PNG")

    verdict_within = _evaluate(
        engine, buf_base.getvalue(), buf_within.getvalue()
    )
    self.assertEqual(verdict_within.visual.diff_pixels, 1)
    self.assertEqual(verdict_within.visual.diff_ratio, 0.001)
    self.assertEqual(verdict_within.verdict, "SAME")

    # Within visual budget but with DOM or network delta -> CHANGED
    verdict_dom_changed = _evaluate(
        engine,
        buf_base.getvalue(),
        buf_within.getvalue(),
        html_b="<div>Changed</div>",
    )
    self.assertEqual(verdict_dom_changed.verdict, "CHANGED")

    verdict_net_changed = _evaluate(
        engine,
        buf_base.getvalue(),
        buf_within.getvalue(),
        requests_b=[{"url": "http://localhost/data", "status": 500}],
    )
    self.assertEqual(verdict_net_changed.verdict, "CHANGED")

    # 2 differing pixels out of 1000 (0.002 > _MAX_VISUAL_DIFF_RATIO) -> CHANGED
    over_budget_img = within_budget_img.copy()
    over_budget_img.putpixel((1, 0), (0, 0, 0))
    buf_over = io.BytesIO()
    over_budget_img.save(buf_over, format="PNG")

    verdict_over = _evaluate(engine, buf_base.getvalue(), buf_over.getvalue())
    self.assertEqual(verdict_over.visual.diff_pixels, 2)
    self.assertEqual(verdict_over.visual.diff_ratio, 0.002)
    self.assertEqual(verdict_over.verdict, "CHANGED")

  def test_evaluate_waypoint_enforces_absolute_pixel_budget_on_1280x900(self):
    """Verifies >50px diffs fail on 1280x900 even when ratio stays <=0.1%."""
    self.assertEqual(sxs_diff_engine.MAX_VISUAL_DIFF_PIXELS, 50)
    self.assertEqual(sxs_diff_engine.MAX_VISUAL_DIFF_RATIO, 0.001)

    engine = SxsDiffEngine(approved_manifest_path="")
    base_img = Image.new("RGB", (1280, 900), (255, 255, 255))
    base_bytes = _encode_png(base_img)

    # 50 differing pixels on 1280x900 (ratio ~0.000043 <= 0.001) -> SAME.
    at_cap_img = base_img.copy()
    ImageDraw.Draw(at_cap_img).line([(0, 0), (49, 0)], fill=(0, 0, 0))
    at_cap_bytes = _encode_png(at_cap_img)

    verdict_at_cap = _evaluate(engine, base_bytes, at_cap_bytes)
    self.assertEqual(verdict_at_cap.visual.diff_pixels, 50)
    self.assertLess(
        verdict_at_cap.visual.diff_ratio, sxs_diff_engine.MAX_VISUAL_DIFF_RATIO
    )
    self.assertEqual(verdict_at_cap.verdict, "SAME")

    # Sub-budget (50px) noise must not perturb diff_hash for a DOM-only diff.
    dom_only = _evaluate(
        engine, base_bytes, html_a="<div>A</div>", html_b="<div>B</div>"
    )
    dom_with_50px = _evaluate(
        engine,
        base_bytes,
        at_cap_bytes,
        html_a="<div>A</div>",
        html_b="<div>B</div>",
    )
    self.assertEqual(dom_only.diff_hash, dom_with_50px.diff_hash)

    # 51 differing pixels on 1280x900 (ratio ~0.000044 < 0.001) -> CHANGED.
    over_cap_img = base_img.copy()
    ImageDraw.Draw(over_cap_img).line([(0, 0), (50, 0)], fill=(0, 0, 0))
    over_cap_bytes = _encode_png(over_cap_img)

    verdict_over_cap = _evaluate(engine, base_bytes, over_cap_bytes)
    self.assertEqual(verdict_over_cap.visual.diff_pixels, 51)
    self.assertLess(
        verdict_over_cap.visual.diff_ratio,
        sxs_diff_engine.MAX_VISUAL_DIFF_RATIO,
    )
    self.assertEqual(verdict_over_cap.verdict, "CHANGED")

    # Distinct 51px regressions must hash differently so approving one never
    # covers another, and the HTML report must render the slider and heatmap.
    shifted_img = base_img.copy()
    ImageDraw.Draw(shifted_img).line([(0, 10), (50, 10)], fill=(0, 0, 0))
    verdict_shifted = _evaluate(engine, base_bytes, _encode_png(shifted_img))
    self.assertEqual(verdict_shifted.visual.diff_pixels, 51)
    self.assertNotEqual(verdict_over_cap.diff_hash, verdict_shifted.diff_hash)

    report_html = _render_report([verdict_over_cap])
    self.assertIn('id="view-slider-wp_0"', report_html)
    self.assertIn('id="view-heatmap-wp_0"', report_html)
    self.assertNotIn('id="context-sec-wp_0"', report_html)

  def test_mat_chip_1px_border_color_regression_detected_on_1280x900(self):
    """Verifies a 1px <mat-chip> border shift fails while AA noise passes."""
    engine = SxsDiffEngine(approved_manifest_path="")
    # 64x28 <mat-chip> bounding box has perimeter 2*64 + 2*(28-2) = 180 px,
    # which is 0.0156% of 1280x900 (well below 0.1% ratio, above 50px cap).
    chip_box = (100, 100, 163, 127)
    chip_fill = (248, 249, 250)
    base_border = (116, 119, 117)  # GM3 --mat-sys-outline (#747775)

    base_img = Image.new("RGB", (1280, 900), (255, 255, 255))
    ImageDraw.Draw(base_img).rectangle(
        chip_box, fill=chip_fill, outline=base_border, width=1
    )
    base_bytes = _encode_png(base_img)

    # Anti-aliasing jitter within _MIN_CHANNEL_DELTA (delta 9 and delta 10)
    # across all 180 perimeter pixels stays ignored.
    for delta in (9, 10):
      aa_border = (
          base_border[0] + delta,
          base_border[1] + delta,
          base_border[2] + delta,
      )
      aa_img = base_img.copy()
      ImageDraw.Draw(aa_img).rectangle(
          chip_box, fill=chip_fill, outline=aa_border, width=1
      )
      with self.subTest(channel_delta=delta):
        aa_diff = _evaluate(engine, base_bytes, _encode_png(aa_img))
        self.assertEqual(aa_diff.visual.diff_pixels, 0)
        self.assertEqual(aa_diff.verdict, "SAME")

    # Minimal above-floor delta (11 > _MIN_CHANNEL_DELTA) and a realistic GM3
    # outline-variant shift (#c4c7c5, delta 80) both flag CHANGED.
    for label, cand_border in (
        ("above_floor_delta_11", (127, 119, 117)),
        ("gm3_outline_variant", (196, 199, 197)),
    ):
      regressed_img = base_img.copy()
      ImageDraw.Draw(regressed_img).rectangle(
          chip_box, fill=chip_fill, outline=cand_border, width=1
      )
      with self.subTest(case=label):
        regressed_diff = _evaluate(
            engine, base_bytes, _encode_png(regressed_img)
        )
        self.assertEqual(regressed_diff.visual.diff_pixels, 180)
        self.assertLess(
            regressed_diff.visual.diff_ratio,
            sxs_diff_engine.MAX_VISUAL_DIFF_RATIO,
        )
        self.assertEqual(regressed_diff.verdict, "CHANGED")

  def test_resolve_scenario_runs_maps_fixture_goto_and_hosts(self):
    """Verifies run and host resolution across logdir layouts."""
    with tempfile.TemporaryDirectory() as tmp:
      run_dir = pathlib.Path(tmp) / "plugins" / "profile" / "tpu_training"
      run_dir.mkdir(parents=True)
      (run_dir / "tpu_training.xplane.pb").write_bytes(b"")

      resolver = sxs_diff_engine.make_run_resolver(tmp)
      self.assertEqual(resolver("tpu-training"), "tpu_training")
      self.assertEqual(resolver("v6e-4-training"), "tpu_training")

      scenario = _FakeScenario(
          id="compiler",
          fixture="tpu-training",
          initial_tool="overview_page",
          steps=(
              _FakeStep(
                  action="switch_tool",
                  target="overview_page",
                  expected_selector="overview-page",
              ),
              _FakeStep(
                  action="goto",
                  target="v6e-4-training/hlo_stats",
                  expected_selector="hlo-stats",
              ),
              _FakeStep(
                  action="select_host",
                  target="t1v-n-9bfa07b4-w-0",
                  expected_selector="overview-page",
              ),
          ),
      )

      resolved = sxs_diff_engine.resolve_scenario_runs(
          scenario, resolver, logdir=tmp
      )
      self.assertEqual(resolved.fixture, "tpu_training")
      self.assertEqual(resolved.steps[0].target, "overview_page")
      self.assertEqual(resolved.steps[1].target, "tpu_training/hlo_stats")
      self.assertEqual(resolved.steps[2].target, "tpu_training")

      # A declared host that is present is kept, even if it does not sort first.
      for host in ("t1v-n-0000-w-0", "t1v-n-9bfa07b4-w-0"):
        (run_dir / f"{host}.xplane.pb").write_bytes(b"")
      resolved = sxs_diff_engine.resolve_scenario_runs(
          scenario, resolver, logdir=tmp
      )
      self.assertEqual(resolved.steps[2].target, "t1v-n-9bfa07b4-w-0")

      # Verify symmetrical separator normalization when multiple runs exist
      # (including hyphenated directory on disk queried with underscores) and
      # goto steps without a slash.
      hyphen_dir = pathlib.Path(tmp) / "plugins" / "profile" / "gpu-profile"
      hyphen_dir.mkdir(parents=True)
      multi_resolver = sxs_diff_engine.make_run_resolver(tmp)
      self.assertEqual(multi_resolver("gpu_profile"), "gpu-profile")
      self.assertEqual(multi_resolver("tpu-training"), "tpu_training")

      slashless = _FakeScenario(
          id="slashless",
          fixture="gpu_profile",
          initial_tool="overview_page",
          steps=(
              _FakeStep(
                  action="goto",
                  target="overview_page",
                  expected_selector="overview-page",
              ),
          ),
      )
      resolved_slashless = sxs_diff_engine.resolve_scenario_runs(
          slashless, multi_resolver, logdir=tmp
      )
      self.assertEqual(resolved_slashless.fixture, "gpu-profile")
      self.assertEqual(resolved_slashless.steps[0].target, "overview_page")

      # Verify `<run>?<query>` targets (with or without `/<tag>`, and with `/`
      # inside query values) resolve the run and update current_run for hosts.
      (hyphen_dir / "gpu-host-0.xplane.pb").write_bytes(b"")
      query_goto = _FakeScenario(
          id="query_goto",
          fixture="gpu_profile",
          initial_tool="overview_page",
          steps=(
              _FakeStep(
                  action="goto",
                  target="tpu-training?use_trace_viewer_v2=true",
                  expected_selector="overview-page",
              ),
              _FakeStep(
                  action="select_host",
                  target="missing-host",
                  expected_selector="overview-page",
              ),
              _FakeStep(
                  action="goto",
                  target="gpu_profile?path=a/b",
                  expected_selector="overview-page",
              ),
              _FakeStep(
                  action="select_host",
                  target="missing-host",
                  expected_selector="overview-page",
              ),
              _FakeStep(
                  action="goto",
                  target=(
                      "tpu-training/trace_viewer?use_trace_viewer_v2=true"
                      "&path=a/b"
                  ),
                  expected_selector="trace-viewer",
              ),
          ),
      )
      resolved_query = sxs_diff_engine.resolve_scenario_runs(
          query_goto, multi_resolver, logdir=tmp
      )
      self.assertEqual(
          resolved_query.steps[0].target,
          "tpu_training?use_trace_viewer_v2=true",
      )
      self.assertEqual(resolved_query.steps[1].target, "t1v-n-0000-w-0")
      self.assertEqual(resolved_query.steps[2].target, "gpu-profile?path=a/b")
      self.assertEqual(resolved_query.steps[3].target, "gpu-host-0")
      self.assertEqual(
          resolved_query.steps[4].target,
          "tpu_training/trace_viewer?use_trace_viewer_v2=true&path=a/b",
      )

  def test_resolve_scenario_runs_supports_kernel_viewer_alongside_tpu_runs(
      self,
  ):
    """Verifies kernel-viewer resolves cleanly alongside TPU training runs."""
    with tempfile.TemporaryDirectory() as tmp:
      profile_root = pathlib.Path(tmp) / "plugins" / "profile"
      for run_name, host_name in (
          ("tpu-training", "tpu-worker-0"),
          ("v6e-4-training", "v6e-worker-0"),
          ("kernel-viewer", "kernel-node-0"),
      ):
        run_dir = profile_root / run_name
        run_dir.mkdir(parents=True)
        (run_dir / f"{host_name}.xplane.pb").write_bytes(b"")

      resolver = sxs_diff_engine.make_run_resolver(tmp)
      self.assertEqual(resolver("kernel-viewer"), "kernel-viewer")
      self.assertEqual(resolver("kernel_viewer"), "kernel-viewer")
      self.assertEqual(resolver("tpu-training"), "tpu-training")
      self.assertEqual(resolver("v6e-4-training"), "v6e-4-training")

      scenario = _FakeScenario(
          id="kernel.static_kernel_viewer_workflow",
          fixture="kernel_viewer",
          initial_tool="kernel_viewer",
          steps=(
              _FakeStep(
                  action="select_host",
                  target="fallback-host",
                  expected_selector="static-kernel-viewer",
              ),
              _FakeStep(
                  action="goto",
                  target="tpu-training/overview_page",
                  expected_selector="overview-page",
              ),
              _FakeStep(
                  action="goto",
                  target="kernel-viewer/kernel_viewer",
                  expected_selector="static-kernel-viewer",
              ),
              _FakeStep(
                  action="select_host",
                  target="kernel-node-0",
                  expected_selector="static-kernel-viewer",
              ),
          ),
      )
      resolved = sxs_diff_engine.resolve_scenario_runs(
          scenario, resolver, logdir=tmp
      )
      self.assertEqual(resolved.fixture, "kernel-viewer")
      self.assertEqual(
          [step.target for step in resolved.steps],
          [
              "kernel-node-0",
              "tpu-training/overview_page",
              "kernel-viewer/kernel_viewer",
              "kernel-node-0",
          ],
      )

  def test_waypoint_names_are_identical_across_environments(self):
    """Waypoint names must not vary with the runs present in the logdir."""

    class _Action(enum.Enum):
      GOTO = "goto"
      SELECT_HOST = "select_host"
      SWITCH_TOOL = "switch_tool"

    @dataclasses.dataclass(frozen=True)
    class _Step:
      action: _Action
      target: str

    @dataclasses.dataclass(frozen=True)
    class _Scenario:
      id: str
      fixture: str
      initial_tool: str
      steps: tuple[_Step, ...]

    scenario = _Scenario(
        id="compiler.graph_and_multihost_scale",
        fixture="tpu-training",
        initial_tool="overview_page",
        steps=(
            _Step(action=_Action.SWITCH_TOOL, target="HLO Op Stats"),
            _Step(action=_Action.GOTO, target="v6e-4-training/overview_page"),
            _Step(action=_Action.SELECT_HOST, target="t1v-n-9bfa07b4-w-0"),
        ),
    )
    expected = [
        "00_overview_page",
        "01_switch_tool_HLO Op Stats",
        "02_goto_v6e-4-training/overview_page",
        "03_select_host_t1v-n-9bfa07b4-w-0",
    ]
    self.assertEqual(sxs_diff_engine.waypoint_names(scenario), expected)

    def _resolve_in_env(
        runs: tuple[str, ...], hosts: tuple[str, ...]
    ) -> _Scenario:
      """Resolves the journey against a logdir holding exactly these runs."""
      with tempfile.TemporaryDirectory() as tmp:
        for run in runs:
          run_dir = pathlib.Path(tmp) / "plugins" / "profile" / run
          run_dir.mkdir(parents=True)
          for host in hosts:
            (run_dir / f"{host}.xplane.pb").write_bytes(b"")
        return sxs_diff_engine.resolve_scenario_runs(
            scenario, sxs_diff_engine.make_run_resolver(tmp), logdir=tmp
        )

    # CI carries a single `tpu_training` run; a workstation additionally
    # carries `v6e-4-training` and a second host, so the same journey resolves
    # to different targets in the two environments.
    ci_resolved = _resolve_in_env(("tpu_training",), ("tpu_training",))
    workstation_resolved = _resolve_in_env(
        ("tpu_training", "v6e-4-training"),
        ("t1v-n-9bfa07b4-w-0", "t1v-n-9bfa07b4-w-1"),
    )

    # `_walk_journey` labels its captures from the declared scenario, so the
    # approval keys are `expected` above in both environments. The assertions
    # below show that is a real property and not a tautology: naming from the
    # resolved scenario, which is what this replaced, genuinely diverges.
    self.assertNotEqual(
        sxs_diff_engine.waypoint_names(ci_resolved),
        sxs_diff_engine.waypoint_names(workstation_resolved),
    )
    self.assertEqual(
        sxs_diff_engine.waypoint_names(ci_resolved)[2],
        "02_goto_tpu_training/overview_page",
    )
    self.assertEqual(
        sxs_diff_engine.waypoint_names(workstation_resolved)[2],
        "02_goto_v6e-4-training/overview_page",
    )

  def test_waypoint_names_and_resolve_runs_for_trace_viewer_actions(self):
    """Verifies Trace Viewer actions, GOTO query params, and empty targets."""

    class _Action(enum.Enum):
      GOTO = "goto"
      SEARCH_TRACE_VIEWER = "search_trace_viewer"
      ADD_TRACE_VIEWER_FILTER = "add_trace_viewer_filter"
      SELECT_TRACE_VIEWER_EVENT = "select_trace_viewer_event"
      OPEN_TRACE_VIEWER_SETTINGS_TAB = "open_trace_viewer_settings_tab"
      OPEN_TRACE_VIEWER_V2_DIALOG = "open_trace_viewer_v2_dialog"
      CLOSE_TRACE_VIEWER_DIALOG = "close_trace_viewer_dialog"

    @dataclasses.dataclass(frozen=True)
    class _Step:
      action: _Action
      target: str

    @dataclasses.dataclass(frozen=True)
    class _Scenario:
      id: str
      fixture: str
      initial_tool: str
      steps: tuple[_Step, ...]

    scenario = _Scenario(
        id="trace_viewer.chrome_and_dialogs",
        fixture="tpu-training",
        initial_tool="overview_page",
        steps=(
            _Step(
                action=_Action.GOTO,
                target="tpu-training/trace_viewer?use_trace_viewer_v2=true",
            ),
            _Step(action=_Action.SEARCH_TRACE_VIEWER, target="fusion"),
            _Step(
                action=_Action.ADD_TRACE_VIEWER_FILTER,
                target="event_name:~fusion",
            ),
            _Step(action=_Action.SELECT_TRACE_VIEWER_EVENT, target="fusion"),
            _Step(
                action=_Action.OPEN_TRACE_VIEWER_SETTINGS_TAB, target="Color"
            ),
            _Step(action=_Action.CLOSE_TRACE_VIEWER_DIALOG, target="settings"),
            _Step(action=_Action.OPEN_TRACE_VIEWER_V2_DIALOG, target="help"),
            _Step(action=_Action.CLOSE_TRACE_VIEWER_DIALOG, target=""),
        ),
    )

    self.assertEqual(
        sxs_diff_engine.waypoint_names(scenario),
        [
            "00_overview_page",
            "01_goto_tpu-training/trace_viewer?use_trace_viewer_v2=true",
            "02_search_trace_viewer_fusion",
            "03_add_trace_viewer_filter_event_name:~fusion",
            "04_select_trace_viewer_event_fusion",
            "05_open_trace_viewer_settings_tab_Color",
            "06_close_trace_viewer_dialog_settings",
            "07_open_trace_viewer_v2_dialog_help",
            "08_close_trace_viewer_dialog",
        ],
    )

    resolved = sxs_diff_engine.resolve_scenario_runs(
        scenario, lambda run: run.replace("-", "_")
    )
    self.assertEqual(resolved.fixture, "tpu_training")
    self.assertEqual(
        resolved.steps[0].target,
        "tpu_training/trace_viewer?use_trace_viewer_v2=true",
    )
    self.assertEqual(
        [step.target for step in resolved.steps[1:]],
        [step.target for step in scenario.steps[1:]],
    )

  def test_empty_session_fixture_and_query_param_resolution(self):
    """Verifies empty-session fixtures bypass run errors and keep queries."""

    @dataclasses.dataclass(frozen=True)
    class _Step:
      action: str
      target: str
      expected_selector: str

    @dataclasses.dataclass(frozen=True)
    class _Scenario:
      id: str
      fixture: str
      initial_tool: str
      steps: tuple[_Step, ...]

    for alias in ("empty-session", "empty_session", " EMPTY-SESSION "):
      self.assertTrue(sxs_diff_engine.is_empty_session_fixture(alias))
    for non_alias in (
        "",
        " ",
        "empty",
        " EMPTY ",
        "tpu-training",
        "empty-memory",
        "multi-host",
    ):
      self.assertFalse(sxs_diff_engine.is_empty_session_fixture(non_alias))

    self.assertEqual(
        sxs_diff_engine.split_goto_target(
            "tpu-training/overview_page?host=worker-0"
        ),
        ("tpu-training", "overview_page", "host=worker-0"),
    )
    self.assertEqual(
        sxs_diff_engine.split_goto_target("empty-session/overview_page"),
        ("empty-session", "overview_page", ""),
    )
    self.assertEqual(
        sxs_diff_engine.split_goto_target("empty-session?new_nav=true"),
        ("empty-session", None, "new_nav=true"),
    )
    self.assertEqual(
        sxs_diff_engine.split_goto_target("tpu-training/"),
        ("tpu-training", "", ""),
    )
    self.assertEqual(
        sxs_diff_engine.split_goto_target("tpu-training"),
        ("tpu-training", None, ""),
    )

    with tempfile.TemporaryDirectory() as tmp:
      single_root = pathlib.Path(tmp) / "single"
      single_run = single_root / "plugins" / "profile" / "tpu_training"
      single_run.mkdir(parents=True)
      (single_run / "worker-0.xplane.pb").write_bytes(b"")
      single_resolver = sxs_diff_engine.make_run_resolver(str(single_root))
      # Single-run fallback must not rewrite empty-session onto tpu_training.
      self.assertEqual(single_resolver("empty-session"), "empty-session")
      self.assertEqual(single_resolver("empty_session"), "empty_session")

      multi_root = pathlib.Path(tmp) / "multi"
      for run in ("tpu_training", "gpu_profile", "empty"):
        (multi_root / "plugins" / "profile" / run).mkdir(parents=True)
      multi_resolver = sxs_diff_engine.make_run_resolver(str(multi_root))
      self.assertEqual(multi_resolver("empty-session"), "empty-session")
      # A real run directory named "empty" must stay reachable, while blank
      # fixtures fail rather than turning into an empty-session sentinel.
      self.assertEqual(multi_resolver("empty"), "empty")
      with self.assertRaisesRegex(FileNotFoundError, "Run ''"):
        multi_resolver("")
      with self.assertRaisesRegex(FileNotFoundError, "missing_run"):
        multi_resolver("missing_run")

      empty_root = pathlib.Path(tmp) / "empty_logdir"
      empty_root.mkdir()
      empty_resolver = sxs_diff_engine.make_run_resolver(str(empty_root))
      self.assertEqual(empty_resolver("empty-session"), "empty-session")
      for missing in ("", "empty", "tpu-training"):
        with self.assertRaises(FileNotFoundError):
          empty_resolver(missing)

      missing_root = pathlib.Path(tmp) / "does_not_exist"
      missing_resolver = sxs_diff_engine.make_run_resolver(str(missing_root))
      self.assertEqual(missing_resolver("empty-session"), "empty-session")
      with self.assertRaisesRegex(FileNotFoundError, "tpu-training"):
        missing_resolver("tpu-training")

      empty_scenario = _Scenario(
          id="empty.shell",
          fixture="empty-session",
          initial_tool="overview_page",
          steps=(
              _Step(
                  action="open_new_nav",
                  target="tpu-training/overview_page?host=worker-0",
                  expected_selector="overview-page",
              ),
              _Step(
                  action="goto",
                  target="tpu-training/hlo_stats?new_nav=true",
                  expected_selector="hlo-stats",
              ),
              _Step(
                  action="goto",
                  target="empty-session/overview_page?new_nav=true",
                  expected_selector="empty-page",
              ),
              _Step(
                  action="open_empty_session",
                  target="",
                  expected_selector="empty-page",
              ),
              _Step(
                  action="select_host",
                  target="declared-host",
                  expected_selector="empty-page",
              ),
              _Step(
                  action="open_new_nav",
                  target="tpu-training?host=worker-0",
                  expected_selector="overview-page",
              ),
              _Step(
                  action="select_host",
                  target="stale-host",
                  expected_selector="overview-page",
              ),
              _Step(
                  action="goto",
                  target="empty-session?new_nav=true",
                  expected_selector="empty-page",
              ),
              _Step(
                  action="select_host",
                  target="declared-host",
                  expected_selector="empty-page",
              ),
          ),
      )
      resolved = sxs_diff_engine.resolve_scenario_runs(
          empty_scenario, single_resolver, logdir=str(single_root)
      )
      self.assertEqual(resolved.fixture, "empty-session")
      self.assertEqual(
          resolved.steps[0].target, "tpu_training/overview_page?host=worker-0"
      )
      self.assertEqual(
          resolved.steps[1].target, "tpu_training/hlo_stats?new_nav=true"
      )
      self.assertEqual(
          resolved.steps[2].target, "empty-session/overview_page?new_nav=true"
      )
      self.assertEqual(resolved.steps[3].target, "")
      self.assertEqual(resolved.steps[4].target, "declared-host")
      self.assertEqual(resolved.steps[5].target, "tpu_training?host=worker-0")
      self.assertEqual(resolved.steps[6].target, "worker-0")
      self.assertEqual(resolved.steps[7].target, "empty-session?new_nav=true")
      self.assertEqual(resolved.steps[8].target, "declared-host")

  def test_waypoint_names_omits_trailing_underscore_for_empty_target(self):
    """Verifies steps with empty targets omit a trailing underscore."""

    class _Action(enum.Enum):
      OPEN_EMPTY_SESSION = "open_empty_session"
      TOGGLE_NEW_NAV_DRAWER = "toggle_new_nav_drawer"

    @dataclasses.dataclass(frozen=True)
    class _Step:
      action: _Action
      target: str

    @dataclasses.dataclass(frozen=True)
    class _Scenario:
      id: str
      fixture: str
      initial_tool: str
      steps: tuple[_Step, ...]

    scenario = _Scenario(
        id="nav_and_empty",
        fixture="empty-session",
        initial_tool="overview_page",
        steps=(
            _Step(action=_Action.OPEN_EMPTY_SESSION, target=""),
            _Step(action=_Action.TOGGLE_NEW_NAV_DRAWER, target="collapsed"),
            _Step(action=_Action.TOGGLE_NEW_NAV_DRAWER, target=""),
        ),
    )
    self.assertEqual(
        sxs_diff_engine.waypoint_names(scenario),
        [
            "00_overview_page",
            "01_open_empty_session",
            "02_toggle_new_nav_drawer_collapsed",
            "03_toggle_new_nav_drawer",
        ],
    )

  def test_sanitize_dom_drops_external_scripts_but_keeps_app_bundles(self):
    """External loader scripts are timing noise; app bundles are not."""
    engine = SxsDiffEngine(approved_manifest_path="")

    # What the two walks actually serialize when the gstatic fail-over lands
    # differently: one still holds the primary loader, the other has failed
    # over to the backup host.
    primary = (
        "<body><app></app>"
        '<script src="https://www.gstatic.com/charts/loader.js"></script>'
        '<script src="runtime.js"></script>'
        '<script src="bundle.js"></script>'
        "</body>"
    )
    failed_over = (
        "<body><app></app>"
        '<script src="https://www.gstatic.cn/charts/loader.js"></script>'
        '<script src="runtime.js"></script>'
        '<script src="bundle.js"></script>'
        "</body>"
    )
    self.assertEqual(
        engine.sanitize_dom(primary), engine.sanitize_dom(failed_over)
    )

    # The application's own bundles are relative, belong to the build under
    # test, and must survive so that dropping or renaming one is still caught.
    sanitized = engine.sanitize_dom(primary)
    self.assertIn('src="runtime.js"', sanitized)
    self.assertIn('src="bundle.js"', sanitized)
    self.assertNotIn("gstatic", sanitized)

    # A genuine change to the app's own script wiring must still diff.
    without_bundle = primary.replace('<script src="bundle.js"></script>', "")
    self.assertNotEqual(
        engine.sanitize_dom(primary), engine.sanitize_dom(without_bundle)
    )

  def test_visual_diff_mask_boxes_excludes_region_and_guards_broad_mask(self):
    """Verifies mask_boxes excludes pixels, keeps text visible, and caps 50%."""
    engine = SxsDiffEngine(approved_manifest_path="")
    base_img = Image.new("RGB", (40, 40), (240, 240, 240))
    cand_img = base_img.copy()
    for x in range(5, 15):
      for y in range(5, 15):
        base_img.putpixel((x, y), (20, 20, 20))
        cand_img.putpixel((x, y), (0, 180, 0))
    buf_a, buf_b = io.BytesIO(), io.BytesIO()
    base_img.save(buf_a, format="PNG")
    cand_img.save(buf_b, format="PNG")

    wp_masked = engine.evaluate_waypoint(
        journey_name="j",
        waypoint_name="w",
        img_a=buf_a.getvalue(),
        img_b=buf_b.getvalue(),
        html_a="<div>S</div>",
        html_b="<div>S</div>",
        requests_a=[],
        requests_b=[],
        mask_boxes_a=((5, 5, 15, 15),),
        mask_boxes_b=((5, 5, 15, 15),),
    )
    self.assertEqual(wp_masked.visual.diff_pixels, 0)
    self.assertEqual(wp_masked.verdict, "SAME")
    # Underlying pixels remain distinct in the annotated screenshots (no solid
    # opaque #ff00ff block erasing both renders), yet the translucent overlay
    # visibly tints inside the masked box while leaving exterior pixels intact.
    ann_a = Image.open(io.BytesIO(wp_masked.visual.base_png_bytes or b""))
    ann_b = Image.open(io.BytesIO(wp_masked.visual.candidate_png_bytes or b""))
    self.assertNotEqual(ann_a.getpixel((8, 8)), ann_b.getpixel((8, 8)))
    self.assertNotEqual(ann_a.getpixel((8, 8)), (20, 20, 20, 255))
    self.assertNotEqual(ann_a.getpixel((5, 5)), (20, 20, 20, 255))
    self.assertEqual(ann_a.getpixel((0, 0)), (240, 240, 240, 255))

    # Candidate-only mask boxes (empty mask_boxes_a) must also be honored.
    wp_cand_masked = engine.evaluate_waypoint(
        journey_name="j",
        waypoint_name="w",
        img_a=buf_a.getvalue(),
        img_b=buf_b.getvalue(),
        html_a="<div>S</div>",
        html_b="<div>S</div>",
        requests_a=[],
        requests_b=[],
        mask_boxes_a=(),
        mask_boxes_b=((5, 5, 15, 15),),
    )
    self.assertEqual(wp_cand_masked.visual.diff_pixels, 0)
    self.assertEqual(wp_cand_masked.verdict, "SAME")

    # Exactly 50% coverage (800/1600 px) is still permitted.
    wp_half = engine.evaluate_waypoint(
        journey_name="j",
        waypoint_name="w",
        img_a=buf_a.getvalue(),
        img_b=buf_b.getvalue(),
        html_a="<div>S</div>",
        html_b="<div>S</div>",
        requests_a=[],
        requests_b=[],
        mask_boxes_a=((0, 0, 40, 20),),
        mask_boxes_b=(),
    )
    self.assertIsNone(wp_half.visual.mask_error)
    self.assertEqual(wp_half.visual.diff_pixels, 0)
    self.assertEqual(wp_half.verdict, "SAME")

    # A selector masking >50% of the page must fail with mask_error on either
    # side (including candidate-only masks when mask_boxes_a is empty).
    for boxes_a, boxes_b in (
        (((0, 0, 40, 30),), ()),
        ((), ((0, 0, 40, 30),)),
    ):
      wp_broad = engine.evaluate_waypoint(
          journey_name="j",
          waypoint_name="w",
          img_a=buf_a.getvalue(),
          img_b=buf_b.getvalue(),
          html_a="<div>S</div>",
          html_b="<div>S</div>",
          requests_a=[],
          requests_b=[],
          mask_boxes_a=boxes_a,
          mask_boxes_b=boxes_b,
      )
      self.assertEqual(wp_broad.verdict, "CHANGED")
      self.assertGreater(wp_broad.visual.diff_pixels, 0)
      self.assertIsNone(wp_broad.visual.dimension_mismatch)
      self.assertIn(
          "Mask covers >50% of page", wp_broad.visual.mask_error or ""
      )
      self.assertIn(
          "Visual Divergence (Mask covers &gt;50% of page",
          _render_report([wp_broad]),
      )

  def test_broad_mask_error_is_not_covered_by_prior_approval(self):
    """Verifies an approval minted without a mask error does not cover one."""
    img = _create_test_image((120, 120, 120))

    def _evaluate_masked(
        engine: SxsDiffEngine,
        mask_boxes_b: tuple[tuple[int, int, int, int], ...],
    ) -> WaypointDiff:
      return engine.evaluate_waypoint(
          journey_name="j",
          waypoint_name="w",
          img_a=img,
          img_b=img,
          html_a="<div>A</div>",
          html_b="<div>B</div>",
          requests_a=[],
          requests_b=[],
          mask_boxes_b=mask_boxes_b,
      )

    with tempfile.TemporaryDirectory() as tmpdir:
      manifest_path = os.path.join(tmpdir, "approved_manifest.json")
      unmasked = _evaluate_masked(SxsDiffEngine(approved_manifest_path=""), ())
      approve_waypoint(
          "j", "w", unmasked.diff_hash, manifest_path=manifest_path
      )
      engine = SxsDiffEngine(approved_manifest_path=manifest_path)
      self.assertEqual(_evaluate_masked(engine, ()).verdict, "APPROVED")
      broad = _evaluate_masked(engine, ((0, 0, 50, 50),))
    self.assertIn("Mask covers >50% of page", broad.visual.mask_error or "")
    self.assertFalse(broad.is_approved)
    self.assertEqual(broad.verdict, "CHANGED")

  def test_visual_diff_corrupt_payload_renders_fallback_and_rethrows_bugs(self):
    """Verifies corrupt bytes render fallback HTML while TypeErrors surface."""
    engine = SxsDiffEngine(approved_manifest_path="")
    valid = _create_test_image((120, 120, 120))
    wp_bad = _evaluate(engine, b"corrupt_png", valid)
    wp_bad_repeat = _evaluate(engine, b"corrupt_png", valid)
    self.assertIsNotNone(wp_bad.visual.decode_error)
    self.assertNotIn("0x", wp_bad.visual.decode_error or "")
    self.assertEqual(wp_bad.diff_hash, wp_bad_repeat.diff_hash)
    self.assertIsNone(wp_bad.visual.base_png_bytes)
    self.assertEqual(wp_bad.visual.candidate_png_bytes, valid)
    self.assertEqual(wp_bad.visual.diff_ratio, 1.0)
    self.assertEqual(wp_bad.visual.total_pixels, len(valid))
    self.assertEqual(wp_bad.visual.diff_pixels, len(valid))
    self.assertEqual(wp_bad.verdict, "CHANGED")

    wp_bad_cand = _evaluate(engine, valid, b"corrupt_png")
    self.assertIsNotNone(wp_bad_cand.visual.decode_error)
    self.assertIn(
        wp_bad_cand.visual.decode_error or "",
        wp_bad_cand.visual.dimension_mismatch or "",
    )
    self.assertEqual(wp_bad_cand.visual.base_png_bytes, valid)
    self.assertIsNone(wp_bad_cand.visual.candidate_png_bytes)
    self.assertEqual(wp_bad_cand.visual.total_pixels, len(valid))
    self.assertEqual(wp_bad_cand.verdict, "CHANGED")

    content = _render_report([wp_bad])
    self.assertIn("Visual Divergence (Corrupt Image Payload)", content)
    self.assertIn('class="img-fallback"', content)
    self.assertNotIn('src="data:image/png;base64,"', content)

    with self.assertRaises(TypeError):
      engine.compute_visual_diff(None, valid)  # type: ignore[arg-type]

  def test_sxs_report_renders_escaped_dom_diff_context_lines(self):
    """Verifies unchanged DOM diff context lines render escaped in HTML."""
    engine = SxsDiffEngine(approved_manifest_path="")
    valid = _create_test_image((120, 120, 120))
    wp = engine.evaluate_waypoint(
        journey_name="j",
        waypoint_name="w",
        img_a=valid,
        img_b=valid,
        html_a="<div>keep &amp; context</div>\n<p>before</p>\n",
        html_b="<div>keep &amp; context</div>\n<p>after</p>\n",
        requests_a=[],
        requests_b=[],
    )
    rendered = _render_report([wp])
    self.assertIn(
        '<span class="diff-context"> &lt;div&gt;keep &amp;amp; context'
        "&lt;/div&gt;</span>",
        rendered,
    )
    self.assertIn('<span class="diff-context">--- Master</span>', rendered)
    self.assertIn('<span class="diff-context">+++ Candidate</span>', rendered)

  def test_sxs_report_single_server_and_empty_states(self):
    """Verifies single-server mode hides approval portal and empty run fails."""
    engine = SxsDiffEngine(approved_manifest_path="")
    diff = _evaluate(
        engine,
        _create_test_image((10, 10, 10)),
        _create_test_image((250, 0, 0)),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      single_path = generate_sxs_html_report(
          [diff],
          os.path.join(tmpdir, "single.html"),
          is_ab_comparison=False,
      )
      single_html = pathlib.Path(single_path).read_text(encoding="utf-8")
      self.assertIn("Single-Server Reproducibility Drift", single_html)
      self.assertNotIn('id="approval-card"', single_html)

      empty_path = generate_sxs_html_report(
          [], os.path.join(tmpdir, "empty.html"), is_ab_comparison=False
      )
      empty_html = pathlib.Path(empty_path).read_text(encoding="utf-8")
      self.assertIn("NO WAYPOINTS EVALUATED", empty_html)
      self.assertIn("badge badge-fail", empty_html)

  def test_include_report_images_false_fast_path_and_edge_cases(self):
    """Verifies opt-in fast-path skips unused PNGs while preserving edge cases."""
    engine = SxsDiffEngine(approved_manifest_path="")
    img_grey = _create_test_image((128, 128, 128), size=(40, 40))
    img_red = _create_test_image((250, 0, 0), size=(40, 40))

    # Byte-identical valid PNGs skip heatmap encoding while keeping metrics.
    fast_same = engine.compute_visual_diff(
        img_grey, img_grey, include_report_images=False
    )
    full_same = engine.compute_visual_diff(
        img_grey, img_grey, include_report_images=True
    )
    self.assertEqual(fast_same.diff_ratio, 0.0)
    self.assertEqual(fast_same.total_pixels, full_same.total_pixels)
    self.assertIsNone(fast_same.heatmap_png_bytes)
    self.assertEqual(fast_same.base_png_bytes, img_grey)
    self.assertEqual(fast_same.candidate_png_bytes, img_grey)
    self.assertIsNotNone(full_same.heatmap_png_bytes)

    # Empty-bytes guard must remain ahead of byte-identical handling.
    fast_empty = engine.compute_visual_diff(
        b"", b"", include_report_images=False
    )
    self.assertEqual(fast_empty.total_pixels, 0)
    self.assertEqual(fast_empty.diff_ratio, 0.0)
    self.assertIsNone(fast_empty.dimension_mismatch)
    self.assertIsNone(fast_empty.decode_error)

    # Identical corrupt bytes must still report decode_error.
    fast_corrupt = engine.compute_visual_diff(
        b"not_a_png", b"not_a_png", include_report_images=False
    )
    self.assertIsNotNone(fast_corrupt.decode_error)
    self.assertEqual(fast_corrupt.diff_ratio, 1.0)

    # Real visual divergence falls through and renders heatmap + exact hash.
    wp_fast_diff = engine.evaluate_waypoint(
        journey_name="j",
        waypoint_name="w",
        img_a=img_grey,
        img_b=img_red,
        html_a="<div>A</div>",
        html_b="<div>A</div>",
        requests_a=[],
        requests_b=[],
        include_report_images=False,
    )
    wp_full_diff = engine.evaluate_waypoint(
        journey_name="j",
        waypoint_name="w",
        img_a=img_grey,
        img_b=img_red,
        html_a="<div>A</div>",
        html_b="<div>A</div>",
        requests_a=[],
        requests_b=[],
        include_report_images=True,
    )
    self.assertEqual(wp_fast_diff.diff_hash, wp_full_diff.diff_hash)
    self.assertIsNotNone(wp_fast_diff.visual.heatmap_png_bytes)

    # mask_error (>50% masked) must fall through and render heatmap even when
    # baseline and candidate PNG bytes are identical.
    fast_mask_err = engine.compute_visual_diff(
        img_grey,
        img_grey,
        mask_boxes_a=((0, 0, 40, 30),),
        include_report_images=False,
    )
    self.assertIn("Mask covers >50% of page", fast_mask_err.mask_error or "")
    self.assertIsNotNone(fast_mask_err.heatmap_png_bytes)

    # DOM-only divergence with masks produces annotated screenshots in one pass.
    with mock.patch.object(
        engine, "compute_visual_diff", wraps=engine.compute_visual_diff
    ) as spy_visual:
      wp_dom_masked = engine.evaluate_waypoint(
          journey_name="j",
          waypoint_name="w",
          img_a=img_grey,
          img_b=img_grey,
          html_a="<div>before</div>",
          html_b="<div>after</div>",
          requests_a=[],
          requests_b=[],
          mask_boxes_a=((5, 5, 15, 15),),
          include_report_images=False,
      )
    spy_visual.assert_called_once()
    self.assertEqual(wp_dom_masked.verdict, "CHANGED")
    self.assertNotEqual(wp_dom_masked.visual.base_png_bytes, img_grey)

    # Identical HTML fast-path matches empty SHA-256 without sanitize_dom.
    with mock.patch.object(
        engine, "sanitize_dom", side_effect=AssertionError("should skip")
    ):
      dom_fast = engine.compute_dom_diff("<div>same</div>", "<div>same</div>")
    self.assertFalse(dom_fast.has_changes)
    self.assertEqual(
        dom_fast.diff_digest, hashlib.sha256(b"").hexdigest()
    )

  def test_shard_merge_orders_canonically_drops_same_pngs_and_fails_closed(
      self,
  ):
    """Verifies shard serialization, canonical merge, skips, and INCOMPLETE."""
    engine = SxsDiffEngine(approved_manifest_path="")
    img_a = _create_test_image((20, 20, 20), size=(30, 30))
    img_b = _create_test_image((240, 10, 10), size=(30, 30))
    wp_same = engine.evaluate_waypoint(
        journey_name="j_same",
        waypoint_name="00_overview",
        img_a=img_a,
        img_b=img_a,
        html_a="<div>same</div>",
        html_b="<div>same</div>",
        requests_a=[],
        requests_b=[],
    )
    wp_diff = engine.evaluate_waypoint(
        journey_name="j_diff",
        waypoint_name="00_overview",
        img_a=img_a,
        img_b=img_b,
        html_a="<div>a</div>",
        html_b="<div>b</div>",
        requests_a=[],
        requests_b=[],
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      shard_dir = pathlib.Path(tmpdir) / "shards"
      sxs_report_generator.write_expected_journeys(
          shard_dir, ["j_same", "j_skip", "j_diff"]
      )
      # Write out of order to verify canonical ordering in merged HTML.
      diff_shard = sxs_report_generator.write_journey_shard(
          shard_dir, "j_diff", [wp_diff], is_ab_comparison=True
      )
      same_shard = sxs_report_generator.write_journey_shard(
          shard_dir, "j_same", [wp_same], is_ab_comparison=True
      )
      sxs_report_generator.write_journey_shard(
          shard_dir,
          "j_skip",
          (),
          is_ab_comparison=True,
          status="skipped",
          skip_reason="fixture absent",
      )

      same_json = json.loads(same_shard.read_text(encoding="utf-8"))
      self.assertIsNone(same_json["waypoints"][0]["visual"]["base_png_bytes"])
      self.assertIsNone(
          same_json["waypoints"][0]["visual"]["heatmap_png_bytes"]
      )
      diff_json = json.loads(diff_shard.read_text(encoding="utf-8"))
      self.assertIsInstance(
          diff_json["waypoints"][0]["visual"]["base_png_bytes"], str
      )
      self.assertIsInstance(
          diff_json["waypoints"][0]["visual"]["heatmap_png_bytes"], str
      )

      out_html = str(pathlib.Path(tmpdir) / "merged.html")
      rc = sxs_report_generator.main(
          ["--merge-shards", str(shard_dir), "--output", out_html]
      )
      self.assertEqual(rc, 0)
      rendered = pathlib.Path(out_html).read_text(encoding="utf-8")
      self.assertIn("DIFF DETECTED", rendered)
      self.assertLess(rendered.index("j_same:"), rendered.index("j_diff:"))
      self.assertNotIn("INCOMPLETE", rendered)

      # Delete one expected shard (simulating a worker crash) -> fail closed.
      diff_shard.unlink()
      incomplete_html = str(pathlib.Path(tmpdir) / "incomplete.html")
      with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as err:
        rc_fail = sxs_report_generator.main(
            ["--merge-shards", str(shard_dir), "--output", incomplete_html]
        )
      self.assertEqual(rc_fail, 1)
      self.assertIn("j_diff", err.getvalue())
      incomplete_rendered = pathlib.Path(incomplete_html).read_text(
          encoding="utf-8"
      )
      self.assertIn("badge badge-fail", incomplete_rendered)
      self.assertIn("INCOMPLETE", incomplete_rendered)
      self.assertIn("j_diff", incomplete_rendered)

      # Completed shard with empty waypoints -> fail closed as INCOMPLETE.
      sxs_report_generator.write_journey_shard(
          shard_dir, "j_diff", (), is_ab_comparison=True, status="completed"
      )
      empty_wp_html = str(pathlib.Path(tmpdir) / "empty_wp.html")
      with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as err:
        rc_empty_wp = sxs_report_generator.main(
            ["--merge-shards", str(shard_dir), "--output", empty_wp_html]
        )
      self.assertEqual(rc_empty_wp, 1)
      self.assertIn("j_diff (empty shard)", err.getvalue())

      # Corrupt non-base64 PNG payload -> fail closed as INCOMPLETE.
      diff_json["waypoints"][0]["visual"]["base_png_bytes"] = "!!!!"
      diff_shard.write_text(json.dumps(diff_json), encoding="utf-8")
      corrupt_b64_html = str(pathlib.Path(tmpdir) / "corrupt_b64.html")
      with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as err:
        rc_corrupt_b64 = sxs_report_generator.main(
            ["--merge-shards", str(shard_dir), "--output", corrupt_b64_html]
        )
      self.assertEqual(rc_corrupt_b64, 1)
      self.assertIn("j_diff (corrupt shard)", err.getvalue())

      # Missing expected_journeys.json -> fail closed even if shards exist.
      (shard_dir / sxs_report_generator.EXPECTED_JOURNEYS_FILENAME).unlink()
      missing_exp_html = str(pathlib.Path(tmpdir) / "missing_expected.html")
      with mock.patch.object(sys, "stderr", new_callable=io.StringIO):
        rc_missing = sxs_report_generator.main(
            ["--merge-shards", str(shard_dir), "--output", missing_exp_html]
        )
      self.assertEqual(rc_missing, 1)
      self.assertIn(
          "INCOMPLETE",
          pathlib.Path(missing_exp_html).read_text(encoding="utf-8"),
      )

  def test_shard_merge_missing_is_approved_defaults_false_and_publishes(self):
    """Verifies omitted is_approved defaults False and artifact publishes."""
    engine = SxsDiffEngine(approved_manifest_path="")
    img_a = _create_test_image((20, 20, 20), size=(30, 30))
    img_b = _create_test_image((240, 10, 10), size=(30, 30))
    wp_diff = engine.evaluate_waypoint(
        journey_name="j_diff",
        waypoint_name="00_overview",
        img_a=img_a,
        img_b=img_b,
        html_a="<div>a</div>",
        html_b="<div>b</div>",
        requests_a=[],
        requests_b=[],
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      shard_dir = pathlib.Path(tmpdir) / "shards"
      artifacts_dir = pathlib.Path(tmpdir) / "undeclared_outputs"
      artifacts_dir.mkdir()
      sxs_report_generator.write_expected_journeys(shard_dir, ["j_diff"])
      diff_shard = sxs_report_generator.write_journey_shard(
          shard_dir, "j_diff", [wp_diff], is_ab_comparison=True
      )
      payload = json.loads(diff_shard.read_text(encoding="utf-8"))
      payload["waypoints"][0].pop("is_approved")
      diff_shard.write_text(json.dumps(payload), encoding="utf-8")

      # pylint: disable=protected-access
      restored = sxs_report_generator._waypoint_from_dict(
          payload["waypoints"][0]
      )
      # pylint: enable=protected-access
      self.assertIs(restored.is_approved, False)

      out_html = str(pathlib.Path(tmpdir) / "merged_out.html")
      with mock.patch.dict(
          os.environ, {"TEST_UNDECLARED_OUTPUTS_DIR": str(artifacts_dir)}
      ):
        report_path, failures = sxs_report_generator.merge_sxs_shards(
            shard_dir, out_html
        )
      self.assertEqual(failures, [])
      rendered = pathlib.Path(report_path).read_text(encoding="utf-8")
      self.assertIn("DIFF DETECTED", rendered)
      self.assertNotIn("AUTHOR APPROVED", rendered)
      published = artifacts_dir / "merged_out.html"
      self.assertTrue(published.is_file())
      self.assertEqual(published.read_text(encoding="utf-8"), rendered)

  def test_shard_merge_cleans_stale_shards_and_rejects_mismatched_run_id(self):
    """Verifies stale shard cleanup and run_id nonce enforcement on merge."""
    engine = SxsDiffEngine(approved_manifest_path="")
    img_a = _create_test_image((20, 20, 20), size=(30, 30))
    wp_same = engine.evaluate_waypoint(
        journey_name="j_same",
        waypoint_name="00_overview",
        img_a=img_a,
        img_b=img_a,
        html_a="<div>same</div>",
        html_b="<div>same</div>",
        requests_a=[],
        requests_b=[],
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      shard_dir = pathlib.Path(tmpdir) / "shards"
      stale_path = sxs_report_generator.write_journey_shard(
          shard_dir, "j_same", [wp_same], is_ab_comparison=True, run_id="old-1"
      )
      self.assertTrue(stale_path.is_file())

      # Writing expected journeys removes pre-existing shard_*.json files.
      sxs_report_generator.write_expected_journeys(
          shard_dir, ["j_same"], run_id="run-new"
      )
      self.assertFalse(stale_path.exists())
      cleaned_html = str(pathlib.Path(tmpdir) / "cleaned.html")
      with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as err:
        rc_cleaned = sxs_report_generator.main(
            ["--merge-shards", str(shard_dir), "--output", cleaned_html]
        )
      self.assertEqual(rc_cleaned, 1)
      self.assertIn("j_same", err.getvalue())
      self.assertIn(
          "INCOMPLETE", pathlib.Path(cleaned_html).read_text(encoding="utf-8")
      )

      # Stale shard with mismatched run_id planted after collection is rejected.
      sxs_report_generator.write_journey_shard(
          shard_dir, "j_same", [wp_same], is_ab_comparison=True, run_id="old-2"
      )
      mismatch_html = str(pathlib.Path(tmpdir) / "mismatch.html")
      with mock.patch.object(sys, "stderr", new_callable=io.StringIO):
        rc_mismatch = sxs_report_generator.main(
            ["--merge-shards", str(shard_dir), "--output", mismatch_html]
        )
      self.assertEqual(rc_mismatch, 1)
      self.assertIn(
          "INCOMPLETE", pathlib.Path(mismatch_html).read_text(encoding="utf-8")
      )

      # Shard omitting run_id entirely is also rejected when run_id is expected.
      shard_file = next(shard_dir.glob("shard_*.json"))
      data = json.loads(shard_file.read_text(encoding="utf-8"))
      data.pop("run_id", None)
      shard_file.write_text(json.dumps(data), encoding="utf-8")
      missing_nonce_html = str(pathlib.Path(tmpdir) / "missing_nonce.html")
      with mock.patch.object(sys, "stderr", new_callable=io.StringIO):
        rc_missing_nonce = sxs_report_generator.main(
            ["--merge-shards", str(shard_dir), "--output", missing_nonce_html]
        )
      self.assertEqual(rc_missing_nonce, 1)
      self.assertIn(
          "INCOMPLETE",
          pathlib.Path(missing_nonce_html).read_text(encoding="utf-8"),
      )

  def test_shard_merge_fails_closed_on_duplicate_journey_ids_and_shards(self):
    """Verifies duplicate expected journey IDs and duplicate shards fail."""
    engine = SxsDiffEngine(approved_manifest_path="")
    img_a = _create_test_image((20, 20, 20), size=(30, 30))
    wp_same = engine.evaluate_waypoint(
        journey_name="j_same",
        waypoint_name="00_overview",
        img_a=img_a,
        img_b=img_a,
        html_a="<div>same</div>",
        html_b="<div>same</div>",
        requests_a=[],
        requests_b=[],
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      shard_dir = pathlib.Path(tmpdir) / "shards"
      sxs_report_generator.write_expected_journeys(
          shard_dir, ["j_same", "j_same"], run_id="dup-run"
      )
      shard_file = sxs_report_generator.write_journey_shard(
          shard_dir, "j_same", [wp_same], is_ab_comparison=True
      )
      dup_id_html = str(pathlib.Path(tmpdir) / "dup_id.html")
      with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as err:
        rc_dup_id = sxs_report_generator.main(
            ["--merge-shards", str(shard_dir), "--output", dup_id_html]
        )
      self.assertEqual(rc_dup_id, 1)
      self.assertIn("j_same (duplicate journey id)", err.getvalue())
      dup_rendered = pathlib.Path(dup_id_html).read_text(encoding="utf-8")
      self.assertIn("INCOMPLETE", dup_rendered)
      self.assertIn("1 Waypoints Evaluated", dup_rendered)

      # Two distinct shard files claiming the same journey_id fail closed.
      sxs_report_generator.write_expected_journeys(
          shard_dir, ["j_same"], run_id="dup-shard-run"
      )
      shard_file = sxs_report_generator.write_journey_shard(
          shard_dir, "j_same", [wp_same], is_ab_comparison=True
      )
      (shard_dir / "shard_extra_copy.json").write_text(
          shard_file.read_text(encoding="utf-8"), encoding="utf-8"
      )
      dup_shard_html = str(pathlib.Path(tmpdir) / "dup_shard.html")
      with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as err:
        rc_dup_shard = sxs_report_generator.main(
            ["--merge-shards", str(shard_dir), "--output", dup_shard_html]
        )
      self.assertEqual(rc_dup_shard, 1)
      self.assertIn("j_same (duplicate shard)", err.getvalue())
      self.assertIn(
          "INCOMPLETE", pathlib.Path(dup_shard_html).read_text(encoding="utf-8")
      )

  def test_shard_merge_all_skipped_exits_nonzero_with_no_waypoints_badge(self):
    """Verifies all-skipped runs render NO WAYPOINTS EVALUATED and exit 1."""
    with tempfile.TemporaryDirectory() as tmpdir:
      shard_dir = pathlib.Path(tmpdir) / "shards"
      sxs_report_generator.write_expected_journeys(
          shard_dir, ["j_skip_1", "j_skip_2"]
      )
      for jid in ("j_skip_1", "j_skip_2"):
        sxs_report_generator.write_journey_shard(
            shard_dir,
            jid,
            (),
            is_ab_comparison=True,
            status="skipped",
            skip_reason="fixture absent",
        )
      skipped_html = str(pathlib.Path(tmpdir) / "all_skipped.html")
      with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as err:
        rc = sxs_report_generator.main(
            ["--merge-shards", str(shard_dir), "--output", skipped_html]
        )
      self.assertEqual(rc, 1)
      self.assertIn("ERROR: SxS shard merge failed:", err.getvalue())
      self.assertIn("0 waypoints evaluated", err.getvalue())
      rendered = pathlib.Path(skipped_html).read_text(encoding="utf-8")
      self.assertIn("badge badge-fail", rendered)
      self.assertIn("NO WAYPOINTS EVALUATED", rendered)

  def test_style_tokens_identical_is_same_and_preserves_diff_hash(self):
    """Verifies identical tokens report SAME and keep existing diff_hash."""
    engine = SxsDiffEngine(approved_manifest_path="")
    img = _create_test_image((120, 120, 120))
    wp_omitted = engine.evaluate_waypoint(
        journey_name="triage",
        waypoint_name="00_overview",
        img_a=img,
        img_b=img,
        html_a="<div>A</div>",
        html_b="<div>A</div>",
        requests_a=[],
        requests_b=[],
    )
    wp_same = engine.evaluate_waypoint(
        journey_name="triage",
        waypoint_name="00_overview",
        img_a=img,
        img_b=img,
        html_a="<div>A</div>",
        html_b="<div>A</div>",
        requests_a=[],
        requests_b=[],
        style_tokens_a={
            "--mat-sys-primary": "#0b57d0",
            "--mat-sys-surface": "#fff",
            "--mat-sys-empty": "  ",
        },
        style_tokens_b={
            "--mat-sys-surface": " #fff ",
            "--mat-sys-primary": "#0b57d0",
        },
    )

    self.assertEqual(wp_same.verdict, "SAME")
    self.assertEqual(wp_same.style_tokens, StyleTokenDiff())
    self.assertEqual(wp_same.diff_hash, wp_omitted.diff_hash)
    self.assertNotIn("GM3 Style Token Divergence", _render_report([wp_same]))

  def test_style_tokens_hex_shift_marks_changed_and_invalidates_approval(self):
    """Verifies a single --mat-sys-* hex shift updates diff_hash and verdict."""
    img = _create_test_image((120, 120, 120))
    base_tokens = {
        "--mat-sys-primary": "#0b57d0",
        "--mat-sys-surface": "#fff",
    }
    shifted_tokens = {
        "--mat-sys-primary": "#1a73e8",
        "--mat-sys-surface": "#fff",
    }
    shifted_again_tokens = {
        "--mat-sys-primary": "#174ea6",
        "--mat-sys-surface": "#fff",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
      manifest_path = os.path.join(tmpdir, "approved_manifest.json")
      unapproved_engine = SxsDiffEngine(approved_manifest_path="")

      # Approve a DOM-only diff minted when style tokens matched.
      prior_wp = unapproved_engine.evaluate_waypoint(
          journey_name="triage",
          waypoint_name="00_overview",
          img_a=img,
          img_b=img,
          html_a="<div>A</div>",
          html_b="<div>B</div>",
          requests_a=[],
          requests_b=[],
          style_tokens_a=base_tokens,
          style_tokens_b=base_tokens,
      )
      approve_waypoint(
          "triage",
          "00_overview",
          prior_wp.diff_hash,
          manifest_path=manifest_path,
      )

      # A single --mat-sys-* hex shift changes diff_hash and invalidates the
      # prior approval even when pixels, DOM, and network stay identical.
      engine = SxsDiffEngine(approved_manifest_path=manifest_path)
      shifted_wp = engine.evaluate_waypoint(
          journey_name="triage",
          waypoint_name="00_overview",
          img_a=img,
          img_b=img,
          html_a="<div>A</div>",
          html_b="<div>B</div>",
          requests_a=[],
          requests_b=[],
          style_tokens_a=base_tokens,
          style_tokens_b=shifted_tokens,
      )
      self.assertEqual(shifted_wp.verdict, "CHANGED")
      self.assertFalse(shifted_wp.is_approved)
      self.assertTrue(shifted_wp.style_tokens.has_changes)
      self.assertEqual(
          shifted_wp.style_tokens.changed,
          {"--mat-sys-primary": ("#0b57d0", "#1a73e8")},
      )
      self.assertNotEqual(shifted_wp.style_tokens.diff_digest, "")
      self.assertNotEqual(shifted_wp.diff_hash, prior_wp.diff_hash)

      # Approving the shifted diff_hash marks that exact token shift APPROVED,
      # while a further hex shift invalidates it again.
      approve_waypoint(
          "triage",
          "00_overview",
          shifted_wp.diff_hash,
          manifest_path=manifest_path,
      )
      approved_engine = SxsDiffEngine(approved_manifest_path=manifest_path)
      approved_wp = approved_engine.evaluate_waypoint(
          journey_name="triage",
          waypoint_name="00_overview",
          img_a=img,
          img_b=img,
          html_a="<div>A</div>",
          html_b="<div>B</div>",
          requests_a=[],
          requests_b=[],
          style_tokens_a=base_tokens,
          style_tokens_b=shifted_tokens,
      )
      self.assertEqual(approved_wp.verdict, "APPROVED")
      self.assertTrue(approved_wp.is_approved)

      regressed_wp = approved_engine.evaluate_waypoint(
          journey_name="triage",
          waypoint_name="00_overview",
          img_a=img,
          img_b=img,
          html_a="<div>A</div>",
          html_b="<div>B</div>",
          requests_a=[],
          requests_b=[],
          style_tokens_a=base_tokens,
          style_tokens_b=shifted_again_tokens,
      )
      self.assertEqual(regressed_wp.verdict, "CHANGED")
      self.assertNotEqual(regressed_wp.diff_hash, shifted_wp.diff_hash)

  def test_style_tokens_added_and_removed_detected_deterministically(self):
    """Verifies added and removed tokens produce deterministic diffs/hashes."""
    engine = SxsDiffEngine(approved_manifest_path="")
    img = _create_test_image((120, 120, 120))
    wp_first = engine.evaluate_waypoint(
        journey_name="triage",
        waypoint_name="00_overview",
        img_a=img,
        img_b=img,
        html_a="<div>A</div>",
        html_b="<div>A</div>",
        requests_a=[],
        requests_b=[],
        style_tokens_a={
            "--mat-sys-outline": "#747775",
            "--mat-sys-surface": "#fff",
        },
        style_tokens_b={
            "--mat-sys-surface": "#fff",
            "--mat-sys-outline": "",
            "--mat-sys-tertiary": "#146c2e",
        },
    )
    wp_repeat = engine.evaluate_waypoint(
        journey_name="triage",
        waypoint_name="00_overview",
        img_a=img,
        img_b=img,
        html_a="<div>A</div>",
        html_b="<div>A</div>",
        requests_a=[],
        requests_b=[],
        style_tokens_a={
            "--mat-sys-surface": "#fff",
            "--mat-sys-outline": "#747775",
        },
        style_tokens_b={
            "--mat-sys-tertiary": "#146c2e",
            "--mat-sys-surface": "#fff",
        },
    )

    self.assertEqual(wp_first.verdict, "CHANGED")
    self.assertEqual(
        wp_first.style_tokens.added, {"--mat-sys-tertiary": "#146c2e"}
    )
    self.assertEqual(
        wp_first.style_tokens.removed, {"--mat-sys-outline": "#747775"}
    )
    self.assertEqual(wp_first.style_tokens.changed, {})
    self.assertEqual(wp_first.diff_hash, wp_repeat.diff_hash)
    self.assertEqual(
        wp_first.style_tokens.diff_digest, wp_repeat.style_tokens.diff_digest
    )

  def test_sxs_report_renders_style_token_diff_table_and_escapes_html(self):
    """Verifies changed, added, and removed tokens render safely in HTML."""
    engine = SxsDiffEngine(approved_manifest_path="")
    img = _create_test_image((120, 120, 120))
    wp = engine.evaluate_waypoint(
        journey_name="triage",
        waypoint_name="00_overview",
        img_a=img,
        img_b=img,
        html_a="<div>Same</div>",
        html_b="<div>Same</div>",
        requests_a=[],
        requests_b=[],
        style_tokens_a={
            "--mat-sys-primary": "#0b57d0",
            "--mat-sys-outline": "#747775",
            "--mat-sys-plain-font": "Roboto, sans-serif",
            "--mat-sys-scrim": "rgba(0, 0, 0, 0.32)",
            "--mat-sys-accent": "rgb(11 87 208 / 50%)",
        },
        style_tokens_b={
            "--mat-sys-primary": "#1a73e8",
            "--mat-sys-plain-font": "<script>alert(1)</script>",
            "--mat-sys-scrim": "rgba(0, 0, 0, 0.5); background: url(x)",
            "--mat-sys-accent": "rgb(26, 115, 232)",
            "--mat-sys-tertiary": "#146c2e",
        },
    )
    rendered = _render_report([wp])

    self.assertIn(
        "GM3 Style Token Divergence (4 changed, 1 added, 1 removed)", rendered
    )
    self.assertIn("<code>--mat-sys-primary</code>", rendered)
    self.assertIn(
        '<span class="token-swatch" style="background-color: #0b57d0;"></span>'
        "<code>#0b57d0</code>",
        rendered,
    )
    self.assertIn(
        '<span class="token-swatch" style="background-color: #1a73e8;"></span>'
        "<code>#1a73e8</code>",
        rendered,
    )
    self.assertIn(
        '<span class="token-swatch"'
        ' style="background-color: rgba(0, 0, 0, 0.32);"></span>'
        "<code>rgba(0, 0, 0, 0.32)</code>",
        rendered,
    )
    self.assertIn(
        '<span class="token-swatch"'
        ' style="background-color: rgb(11 87 208 / 50%);"></span>'
        "<code>rgb(11 87 208 / 50%)</code>",
        rendered,
    )
    self.assertIn(
        '<span class="token-swatch"'
        ' style="background-color: rgb(26, 115, 232);"></span>'
        "<code>rgb(26, 115, 232)</code>",
        rendered,
    )
    # Malformed or injectable CSS color strings must never receive a swatch.
    self.assertIn(
        "<td><code>rgba(0, 0, 0, 0.5); background: url(x)</code></td>",
        rendered,
    )
    self.assertIn("<code>--mat-sys-tertiary</code>", rendered)
    self.assertIn("<code>--mat-sys-outline</code>", rendered)
    self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
    self.assertNotIn("<script>alert(1)</script>", rendered)
    self.assertEqual(
        wp.style_tokens.summary, "4 changed, 1 added, 1 removed"
    )
    self.assertEqual(StyleTokenDiff().summary, "")
    self.assertEqual(
        StyleTokenDiff(
            has_changes=True,
            changed={"--mat-sys-primary": ("#0b57d0", "#1a73e8")},
            diff_digest="d",
        ).summary,
        "1 changed",
    )
    self.assertEqual(
        StyleTokenDiff(
            has_changes=True,
            added={"--mat-sys-tertiary": "#146c2e"},
            removed={"--mat-sys-outline": "#747775"},
            diff_digest="d",
        ).summary,
        "1 added, 1 removed",
    )
    self.assertIn(
        '<span class="token-badge token-badge-changed">Changed</span>',
        rendered,
    )
    self.assertIn(
        '<span class="token-badge token-badge-added">Added</span>',
        rendered,
    )
    self.assertIn(
        '<span class="token-badge token-badge-removed">Removed</span>',
        rendered,
    )
    self.assertIn(
        "Rendered Pages (style tokens changed; pixels within noise budget)",
        rendered,
    )
    self.assertIn(
        "visual, DOM, style token, or network deltas",
        rendered,
    )

  def test_render_token_row_rejects_invalid_kind(self):
    """Verifies _render_token_row rejects unknown token change kinds."""
    bad_kind: Any = 'changed"><script>alert(1)</script>'
    with self.assertRaisesRegex(ValueError, "Unsupported style token kind"):
      sxs_report_generator._render_token_row(  # pylint: disable=protected-access
          "--mat-sys-primary", bad_kind, "#000000", "#ffffff"
      )


if __name__ == "__main__":
  unittest.main()
