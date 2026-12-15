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
"""Unit tests for journey_capture stabilization and recording."""

from collections.abc import Sequence
import dataclasses
import pathlib
import re
import sys
import unittest
from unittest import mock

# pylint: disable=g-import-not-at-top
if __package__ in (None, ""):
  sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

try:
  from tests.ui import journey_capture
  from tests.ui import sxs_diff_engine
except ImportError:
  import journey_capture
  import sxs_diff_engine


@dataclasses.dataclass(frozen=True)
class _FakeRequest:
  method: str
  url: str


@dataclasses.dataclass(frozen=True)
class _FakeResponse:
  request: _FakeRequest
  url: str
  status: int


class _FakePage:
  """Minimal Playwright Page double for hermetic unit testing."""

  def __init__(
      self,
      evaluate_results: Sequence[object] | None = None,
      default_result: object = "drift",
  ):
    self.handlers: dict[str, list[object]] = {}
    self._evaluate_results = list(evaluate_results or [])
    self._default_result = default_result
    self.waits: list[int] = []
    self.evaluate_calls: list[tuple[str, object]] = []

  def on(self, event: str, handler: object) -> None:
    self.handlers.setdefault(event, []).append(handler)

  def emit(self, event: str, payload: object) -> None:
    for handler in self.handlers.get(event, []):
      if callable(handler):
        handler(payload)

  def evaluate(self, script: str, arg: object = None) -> object:
    self.evaluate_calls.append((script, arg))
    if not self._evaluate_results:
      if self._default_result == "drift":
        return f"<html>drift-{len(self.waits)}</html>"
      return self._default_result
    result = self._evaluate_results.pop(0)
    if isinstance(result, Exception):
      raise result
    return result

  def wait_for_timeout(self, ms: int) -> None:
    self.waits.append(ms)


class _FakeLocator:
  """Minimal Playwright Locator double returning no matching charts."""

  def all(self) -> list[object]:
    return []


class _CapturePage(_FakePage):
  """Page double recording screenshot kwargs, font wait order, and boxes."""

  def __init__(
      self,
      mask_boxes: Sequence[Sequence[int]] = (),
      style_results: Sequence[object] | None = None,
      *,
      fonts_result: bool = True,
      include_blur: bool = True,
  ):
    results: list[object] = [
        True,
        True,  # angular stable
        [0, True],
        [0, True],
        [0, True],  # chart loader
        [1, 0],  # charts render
        None,  # raf SVG settle
        fonts_result,  # fonts.ready
        "<html>settled</html>",
        "<html>settled</html>",
        "<html>settled</html>",  # dom quiescence
        list(mask_boxes),  # mask_boxes
        *([{}] if style_results is None else style_results),
    ]
    if include_blur:
      results.insert(0, None)  # blur
    super().__init__(
        evaluate_results=results,
        default_result="<html>settled</html>",
    )
    self.mouse = mock.MagicMock()
    self.screenshot_calls: list[dict[str, object]] = []
    self.events: list[str] = []
    self.scripts: list[str] = []

  def evaluate(self, script: str, arg: object = None) -> object:
    self.scripts.append(script)
    if script == journey_capture._FONTS_READY_JS:  # pylint: disable=protected-access
      self.events.append("fonts_ready")
    return super().evaluate(script, arg)

  def wait_for_load_state(self, state: str, timeout: int) -> None:
    del state, timeout

  def locator(self, selector: str) -> _FakeLocator:
    del selector
    return _FakeLocator()

  def screenshot(self, **kwargs: object) -> bytes:
    self.screenshot_calls.append(kwargs)
    self.events.append("screenshot")
    return b"\x89PNG\r\n\x1a\nfake"


# pylint: disable=protected-access
class JourneyCaptureTest(unittest.TestCase):
  """Verifies URL masking, API network recording, and DOM quiescence."""

  def test_relative_url_strips_origin_and_masks_session_path(self):
    """Verifies scheme/port removal and session_path query masking."""
    raw = (
        "http://localhost:40397/data/plugin/profile/data"
        "?run=tpu_training&session_path=%2Ftmp%2Frun_123&tag=overview_page"
    )
    self.assertEqual(
        journey_capture._relative_url(raw),
        "/data/plugin/profile/data"
        "?run=tpu_training&session_path=<masked>&tag=overview_page",
    )

  def test_network_recorder_filters_non_api_and_deduplicates_gets(self):
    """Verifies static assets are ignored and duplicate GET polls collapse."""
    page = _FakePage()
    recorder = journey_capture.NetworkRecorder(page)

    # Static bundle should be ignored.
    page.emit(
        "response",
        _FakeResponse(
            request=_FakeRequest("GET", "http://localhost:8791/zone.js"),
            url="http://localhost:8791/zone.js",
            status=200,
        ),
    )
    # Duplicate GET /data/plugin/profile/config should collapse to one entry.
    for _ in range(2):
      page.emit(
          "response",
          _FakeResponse(
              request=_FakeRequest(
                  "GET", "http://localhost:8791/data/plugin/profile/config"
              ),
              url="http://localhost:8791/data/plugin/profile/config",
              status=200,
          ),
      )

    drained = recorder.drain()
    self.assertEqual(
        drained,
        [{
            "method": "GET",
            "url": "/data/plugin/profile/config",
            "status": 200,
        }],
    )

  def test_wait_for_dom_quiescence_reports_settled_and_timeout(self):
    """Verifies (html, True) on matching polls and (html, False) on drift."""
    settled_page = _FakePage([
        journey_capture._PlaywrightError("Execution context destroyed"),
        "<html>A</html>",
        journey_capture._PlaywrightError("Frame navigated mid-poll"),
        "<html>B</html>",
        "<html>B</html>",
        "<html>B</html>",
    ])
    html, settled = journey_capture._wait_for_dom_quiescence(settled_page)
    self.assertTrue(settled)
    self.assertEqual(html, "<html>B</html>")

    drifting_samples = [f"<html>{i}</html>" for i in range(100)]
    drifting_page = _FakePage(drifting_samples)
    orig_timeout = journey_capture._QUIESCENCE_TIMEOUT_MS
    journey_capture._QUIESCENCE_TIMEOUT_MS = 10
    try:
      _, settled_timeout = journey_capture._wait_for_dom_quiescence(
          drifting_page
      )
      self.assertFalse(settled_timeout)
    finally:
      journey_capture._QUIESCENCE_TIMEOUT_MS = orig_timeout

  def test_normalized_html_js_id_regexes_match_python(self):
    """Verifies in-page JS regexes mirror sxs_diff_engine canonical rules."""
    js = journey_capture._NORMALIZED_HTML_JS
    # .cdk-overlay-container must never be removed unconditionally inside the
    # shared ignored-node pruning selector.
    ignored_block = js[
        js.index("const IGNORED_NODE_SELECTOR =") : js.index(
            "const SHADOW_DIALOG_HOST_SELECTOR ="
        )
    ]
    self.assertIn("[hidden]", ignored_block)
    self.assertNotIn(".cdk-overlay-container", ignored_block)
    attr_block = js[js.index("for (const attr of [") : js.index("const val =")]
    self.assertEqual(
        tuple(re.findall(r"'([a-z-]+)'", attr_block)),
        sxs_diff_engine.GENERATED_ID_ATTRS,
    )
    block = js[js.index("const norm = val") : js.index("if (norm !== val)")]
    self.assertEqual(
        re.findall(r"\.replace\(\s*/(.+?)/g,", block, re.DOTALL),
        [
            sxs_diff_engine.GVIS_ID_RE.pattern,
            sxs_diff_engine.MAT_TWO_COUNTER_ID_RE.pattern,
            sxs_diff_engine.MAT_SINGLE_COUNTER_ID_RE.pattern,
        ],
    )

  def test_normalized_html_masks_origin_and_session_path(self):
    """Verifies _normalized_html masks localhost origin and session_path."""
    raw = (
        '<a href="http://127.0.0.1:8791/?run=tpu&session_path=/tmp/abc&tag=op">'
        "Link</a>"
    )
    self.assertEqual(
        journey_capture._normalized_html(_FakePage([raw])),
        '<a href="/?run=tpu&session_path=<masked>&tag=op">Link</a>',
    )

  def test_wait_for_angular_stable_handles_bootstrap_errors_and_timeouts(self):
    """Verifies <app> bootstrap polling, non-Angular exit, and timeout."""
    # 1. Instant settle after two consecutive True samples.
    instant_page = _FakePage([True, True])
    self.assertTrue(journey_capture._wait_for_angular_stable(instant_page))

    # 2. Unbootstrapped <app> host page (False -> False -> True -> True) polls
    # under the main stability deadline until Angular testabilities settle.
    bootstrap_page = _FakePage([False, False, True, True])
    self.assertTrue(journey_capture._wait_for_angular_stable(bootstrap_page))
    self.assertGreaterEqual(len(bootstrap_page.waits), 3)
    self.assertIn(
        "document.querySelector('app') !== null ? false : null",
        journey_capture._ANGULAR_IS_STABLE_JS,
    )

    # 3. Transient _PlaywrightError during navigation is retried until settled.
    retry_page = _FakePage(
        [
            journey_capture._PlaywrightError("context destroyed"),
            False,
            True,
            True,
        ]
    )
    self.assertTrue(journey_capture._wait_for_angular_stable(retry_page))

    # 4. Non-Angular page (None when <app> is absent) returns True immediately.
    non_ng_page = _FakePage([None])
    self.assertTrue(journey_capture._wait_for_angular_stable(non_ng_page))
    self.assertEqual(len(non_ng_page.waits), 0)

    # 5. Unstable or unbootstrapped <app> page past _ANGULAR_STABLE_TIMEOUT_MS
    # returns False so "angular_stable_timeout" is recorded. A clock advanced
    # only by the page's own waits pins the budget exactly: 1000ms polled 100ms
    # at a time is ten samples, so a deadline armed too early or too late
    # changes the count, which a bare assertFalse cannot see.
    hung_page = _FakePage(default_result=False)
    with (
        mock.patch.object(
            journey_capture.time,
            "monotonic",
            lambda: sum(hung_page.waits) / 1000,
        ),
        mock.patch.object(journey_capture, "_ANGULAR_STABLE_TIMEOUT_MS", 1000),
        mock.patch.object(journey_capture, "_ANGULAR_STABLE_POLL_MS", 100),
    ):
      self.assertFalse(journey_capture._wait_for_angular_stable(hung_page))
    self.assertEqual(len(hung_page.waits), 10)

    # 6. Placeholder about:blank iframes are excluded from iframe bypass.
    self.assertIn("about:blank", journey_capture._ANGULAR_IS_STABLE_JS)
    # 7. Trace Viewer v2 waits for WASM trace ingestion and clear overlays
    # rather than hanging on periodic component timers.
    self.assertIn(
        journey_capture.TRACE_VIEWER_V2_CANVAS_SELECTOR,
        journey_capture._ANGULAR_IS_STABLE_JS,
    )
    self.assertIn(
        journey_capture.TRACE_VIEWER_V2_LOADING_SELECTOR,
        journey_capture._ANGULAR_IS_STABLE_JS,
    )
    self.assertIn(
        journey_capture.TRACE_VIEWER_V2_LOADED_JS_EXPR,
        journey_capture._ANGULAR_IS_STABLE_JS,
    )
    # 8. Hidden spinners (e.g., CAPTURE PROFILE's visibility: hidden
    # mat-spinner) must not keep Angular stability polling until timeout.
    self.assertIn(
        "window.getComputedStyle", journey_capture._ANGULAR_IS_STABLE_JS
    )
    self.assertIn(
        "cs.visibility === 'hidden'", journey_capture._ANGULAR_IS_STABLE_JS
    )
    self.assertIn(
        "cs.visibility === 'collapse'", journey_capture._ANGULAR_IS_STABLE_JS
    )
    self.assertIn(
        "cs.display === 'none'", journey_capture._ANGULAR_IS_STABLE_JS
    )
    self.assertNotIn(
        f"document.querySelector('{journey_capture._HOST_SPINNER_SELECTOR}')",
        journey_capture._ANGULAR_IS_STABLE_JS,
    )

  def test_nested_doc_is_painted_rejects_empty_body_and_about_blank(self):
    """Verifies empty body children and about:blank are rejected."""
    self.assertFalse(
        journey_capture._nested_doc_is_painted(
            needs_canvas=False, state="complete|0||0"
        )
    )
    self.assertFalse(
        journey_capture._nested_doc_is_painted(
            needs_canvas=False, state="complete|2||10", frame_url="about:blank"
        )
    )
    self.assertTrue(
        journey_capture._nested_doc_is_painted(
            needs_canvas=False,
            state="complete|2||10",
            frame_url="http://localhost:8791/graph_viewer",
        )
    )
    self.assertFalse(
        journey_capture._nested_doc_is_painted(
            needs_canvas=True,
            state="complete|2||10",
            frame_url="http://localhost:8791/trace_viewer",
        )
    )
    self.assertTrue(
        journey_capture._nested_doc_is_painted(
            needs_canvas=True,
            state="complete|2|800x600|10",
            frame_url="http://localhost:8791/trace_viewer",
        )
    )

  def test_wait_for_nested_documents_skips_idle_iframe_and_settles_active_trace(
      self,
  ):
    """Verifies idle frame skip, active frame settle, and error recovery."""

    class _FakeFrame:
      """Fake Playwright child frame returning scripted nested-doc states."""

      def __init__(
          self,
          states: list[tuple[str, str | Exception]],
      ):
        self.parent_frame = object()
        self._states = list(states)
        self.url = states[0][0] if states else "about:blank"

      def evaluate(self, script: str) -> str:
        del script
        if len(self._states) > 1:
          self.url, state = self._states.pop(0)
        else:
          self.url, state = self._states[0]
        if isinstance(state, Exception):
          raise state
        return state

    class _FakeNestedPage:
      """Fake Playwright page with an active iframe count and child frame."""

      def __init__(
          self,
          active_count: int | list[int | Exception],
          frame: _FakeFrame,
      ):
        self.url = "http://localhost:8791/#profile/graph_viewer"
        self.frames = [frame]
        self._active_counts = (
            list(active_count)
            if isinstance(active_count, list)
            else [active_count]
        )
        self.waits: list[int] = []

      def evaluate(self, script: str) -> int:
        del script
        if len(self._active_counts) > 1:
          val = self._active_counts.pop(0)
        else:
          val = self._active_counts[0]
        if isinstance(val, Exception):
          raise val
        return val

      def wait_for_timeout(self, ms: int) -> None:
        self.waits.append(ms)

    # 1. Idle unplotted Graph Viewer iframe (active_count == 0) returns True
    # immediately even though its child frame is at about:blank.
    idle_frame = _FakeFrame([("about:blank", "complete|0||0")])
    idle_page = _FakeNestedPage(active_count=0, frame=idle_frame)
    self.assertTrue(journey_capture._wait_for_nested_documents(idle_page))
    self.assertEqual(idle_page.waits, [])

    # 2. Active Trace Viewer iframe transitions from about:blank to painted
    # canvas and settles across consecutive samples.
    active_frame = _FakeFrame([
        ("about:blank", "complete|0||0"),
        ("http://localhost:8791/trace_viewer", "complete|2|800x600|42"),
    ])
    active_page = _FakeNestedPage(active_count=1, frame=active_frame)
    active_page.url = "http://localhost:8791/#profile/trace_viewer"
    self.assertTrue(journey_capture._wait_for_nested_documents(active_page))
    self.assertGreaterEqual(
        len(active_page.waits), journey_capture._NESTED_DOC_STABLE_SAMPLES
    )

    # 3. Transient _PlaywrightError on first evaluate call recovers and settles.
    error_frame = _FakeFrame([
        (
            "http://localhost:8791/trace_viewer",
            journey_capture._PlaywrightError("Frame detached mid-sample"),
        ),
        ("http://localhost:8791/trace_viewer", "complete|2|800x600|42"),
    ])
    error_page = _FakeNestedPage(active_count=1, frame=error_frame)
    error_page.url = "http://localhost:8791/#profile/trace_viewer"
    self.assertTrue(journey_capture._wait_for_nested_documents(error_page))
    self.assertEqual(
        len(error_page.waits), journey_capture._NESTED_DOC_STABLE_SAMPLES + 1
    )

    # 4. Mid-sequence error invalidates prior matching samples and resets
    # previous and stable_count.
    flaky_frame = _FakeFrame([
        ("http://localhost:8791/trace_viewer", "complete|2|800x600|42"),
        ("http://localhost:8791/trace_viewer", "complete|2|800x600|42"),
        (
            "http://localhost:8791/trace_viewer",
            journey_capture._PlaywrightError("Frame detached mid-sample"),
        ),
        ("http://localhost:8791/trace_viewer", "complete|2|800x600|42"),
    ])
    flaky_page = _FakeNestedPage(active_count=1, frame=flaky_frame)
    flaky_page.url = "http://localhost:8791/#profile/trace_viewer"
    self.assertTrue(journey_capture._wait_for_nested_documents(flaky_page))
    self.assertEqual(
        len(flaky_page.waits), journey_capture._NESTED_DOC_STABLE_SAMPLES + 3
    )

    # 5. Page evaluate error (e.g. navigation destroying context) recovers
    # cleanly.
    page_error_frame = _FakeFrame([
        ("http://localhost:8791/trace_viewer", "complete|2|800x600|42"),
    ])
    page_error_page = _FakeNestedPage(
        active_count=[
            journey_capture._PlaywrightError("Context destroyed"),
            1,
        ],
        frame=page_error_frame,
    )
    page_error_page.url = "http://localhost:8791/#profile/trace_viewer"
    self.assertTrue(journey_capture._wait_for_nested_documents(page_error_page))
    self.assertEqual(
        len(page_error_page.waits),
        journey_capture._NESTED_DOC_STABLE_SAMPLES + 1,
    )

    # 6. Page without frames attribute returns True immediately.
    self.assertTrue(journey_capture._wait_for_nested_documents(object()))

  def test_wait_for_charts_to_render_settles_when_drawn_and_pending_stabilize(
      self,
  ):
    """Verifies chart wait holds on [0, pending] and settles once drawn."""

    page = _FakePage([[0, 3]], default_result=[2, 1])
    self.assertTrue(journey_capture._wait_for_charts_to_render(page))
    self.assertGreaterEqual(len(page.waits), 2)

    zero_data_page = _FakePage(default_result=[0, 2])
    self.assertTrue(journey_capture._wait_for_charts_to_render(zero_data_page))
    self.assertGreaterEqual(len(zero_data_page.waits), 4)
    js = journey_capture._CHART_COUNTS_JS
    self.assertIn("max-heap-chart", js)
    self.assertNotIn("defineProperty", js)
    self.assertNotIn("emit(", js)

  def test_wait_for_chart_loader_settled_waits_out_the_failover_chain(self):
    """Verifies loader wait holds until gstatic reaches a terminal state."""

    settle_polls = max(
        1,
        journey_capture._CHART_LOADER_SETTLE_MS
        // journey_capture._CHART_LOADER_POLL_MS,
    )

    # The primary host is still attached and unresolved for three polls, then
    # the fail-over detaches it and the fallback publishes window.google.charts.
    failover = _FakePage([[1, False]] * 3, default_result=[0, True])
    self.assertTrue(journey_capture._wait_for_chart_loader_settled(failover))
    # Three polls spent unresolved, then `settle_polls` consecutive terminal
    # samples with a sleep between them but not after the last.
    self.assertEqual(len(failover.waits), 3 + settle_polls - 1)

    # Every host failed, so no loader script remains. That is terminal too.
    exhausted = _FakePage(default_result=[0, False])
    self.assertTrue(journey_capture._wait_for_chart_loader_settled(exhausted))

    # The usual success: the loader published window.google.charts while its
    # <script> is still attached. That is terminal even though a node remains.
    loaded = _FakePage(default_result=[1, True])
    self.assertTrue(journey_capture._wait_for_chart_loader_settled(loaded))
    self.assertEqual(len(loaded.waits), settle_polls - 1)

  def test_wait_for_chart_loader_settled_bounds_polls_and_resets_on_flicker(
      self,
  ):
    """Verifies loader wait stops at deadline and needs consecutive samples."""

    # A loader stuck mid-chain must spend exactly its budget: 1000ms polled
    # 125ms at a time is eight samples. Both values are exact in binary, so the
    # count is not decided by float drift. Pinning it catches a deadline armed
    # too early or too late, neither of which a bare assertFalse can see.
    stuck = _FakePage(default_result=[1, False])
    with (
        mock.patch.object(
            journey_capture.time,
            "monotonic",
            lambda: sum(stuck.waits) / 1000,
        ),
        mock.patch.object(journey_capture, "_CHART_LOADER_TIMEOUT_MS", 1000),
        mock.patch.object(journey_capture, "_CHART_LOADER_POLL_MS", 125),
        mock.patch.object(journey_capture, "_CHART_LOADER_SETTLE_MS", 375),
    ):
      self.assertFalse(journey_capture._wait_for_chart_loader_settled(stuck))
    self.assertEqual(len(stuck.waits), 8)

    # Only consecutive terminal samples may count. A loader that briefly
    # flickers back to pending has not settled, so the counter must restart;
    # otherwise the wait would declare the page settled one sample early and
    # capture a DOM that is still mutating.
    flicker = _FakePage(
        [[0, True], [1, False], [0, True], [0, True]], default_result=[0, True]
    )
    with (
        mock.patch.object(
            journey_capture.time,
            "monotonic",
            lambda: sum(flicker.waits) / 1000,
        ),
        mock.patch.object(journey_capture, "_CHART_LOADER_TIMEOUT_MS", 10000),
        mock.patch.object(journey_capture, "_CHART_LOADER_POLL_MS", 125),
        mock.patch.object(journey_capture, "_CHART_LOADER_SETTLE_MS", 375),
    ):
      self.assertTrue(journey_capture._wait_for_chart_loader_settled(flicker))
    # One terminal sample, one flicker that restarts the count, then three more
    # terminal samples: four sleeps, none after the confirming sample.
    self.assertEqual(len(flicker.waits), 4)

  def test_settled_tool_url_pattern_rejects_mismatched_pathname_and_tag(self):
    """Verifies settled_tool_url_pattern rejects premature history URLs."""
    mem_pattern = journey_capture.settled_tool_url_pattern("Memory Profile")
    self.assertIsNone(
        mem_pattern.search(
            "http://localhost:8791/overview_page?run=r1&tag=memory_profile"
        )
    )
    self.assertIsNone(
        mem_pattern.search(
            "http://localhost:8791/memory_profile?run=r1&tag=overview_page"
        )
    )
    self.assertIsNotNone(
        mem_pattern.search(
            "http://localhost:8791/memory_profile?run=r1&tag=memory_profile"
        )
    )
    self.assertIsNotNone(
        mem_pattern.search(
            "http://localhost:8791/memory_profile?tag=memory_profile&run=r1"
        )
    )
    inp_pattern = journey_capture.settled_tool_url_pattern(
        "Input Pipeline Analysis"
    )
    self.assertIsNotNone(
        inp_pattern.search(
            "http://localhost:8791/input_pipeline_analyzer?run=r1&tag=input_pipeline_analyzer@"
        )
    )
    for alias in (
        "Utilization Viewer",
        "Kernel Utilization",
        "kernel_utilization",
    ):
      util_pattern = journey_capture.settled_tool_url_pattern(alias)
      base = "http://localhost:8791"
      self.assertIsNotNone(
          util_pattern.search(
              f"{base}/utilization_viewer?run=r1&tag=utilization_viewer"
          )
      )
      self.assertIsNotNone(
          util_pattern.search(
              f"{base}/kernel_utilization?run=r1&tag=utilization_viewer"
          )
      )
      self.assertIsNotNone(
          util_pattern.search(
              f"{base}/utilization_viewer?run=r1&tag=kernel_utilization"
          )
      )
      self.assertIsNotNone(
          util_pattern.search(
              f"{base}/kernel_utilization?tag=utilization_viewer"
          )
      )
      self.assertIsNone(
          util_pattern.search(
              f"{base}/overview_page?run=r1&tag=utilization_viewer"
          )
      )
      self.assertIsNone(
          util_pattern.search(
              f"{base}/utilization_viewer?run=r1&tag=overview_page"
          )
      )

  def test_capture_waypoint_records_mask_boxes_and_single_unmasked_screenshot(
      self,
  ):
    """Verifies capture_waypoint takes one unmasked PNG and respects hover."""
    page = _CapturePage(
        mask_boxes=[[10, 20, 110, 44], [0, 860, 120, 890]],
        style_results=[{
            "--mat-sys-surface": " #ffffff ",
            "--mat-sys-primary": "#0b57d0",
            "--mdc-unrelated": "#000000",
        }],
        include_blur=True,
    )
    recorder = journey_capture.NetworkRecorder(page)
    order: list[str] = []
    orig_network_wait = recorder.wait_for_quiescence
    orig_dom_wait = journey_capture._wait_for_dom_quiescence

    def _track_network(p: object) -> bool:
      order.append("network")
      return orig_network_wait(p)

    def _track_dom(p: object) -> tuple[str, bool]:
      order.append("dom")
      return orig_dom_wait(p)

    with (
        mock.patch.object(journey_capture, "sync_api", None),
        mock.patch.object(
            recorder, "wait_for_quiescence", side_effect=_track_network
        ),
        mock.patch.object(
            journey_capture, "_wait_for_dom_quiescence", side_effect=_track_dom
        ),
    ):
      wp = journey_capture.capture_waypoint(page, recorder, "00_overview_page")

    self.assertEqual(order, ["network", "dom"])
    self.assertEqual(len(page.screenshot_calls), 1)
    self.assertNotIn("mask", page.screenshot_calls[0])
    self.assertNotIn("mask_color", page.screenshot_calls[0])
    self.assertTrue(wp.stabilized)
    self.assertEqual(wp.mask_boxes, ((10, 20, 110, 44), (0, 860, 120, 890)))
    self.assertEqual(
        wp.style_tokens,
        {
            "--mat-sys-primary": "#0b57d0",
            "--mat-sys-surface": "#ffffff",
        },
    )
    self.assertEqual(
        list(wp.style_tokens.keys()),
        ["--mat-sys-primary", "--mat-sys-surface"],
    )
    self.assertEqual(
        page.mouse.move.call_args_list, [mock.call(0, 0), mock.call(0, 0)]
    )
    self.assertTrue(any("blur()" in script for script in page.scripts))

    hover_page = _CapturePage(
        mask_boxes=[[10, 20, 110, 44], [0, 860, 120, 890]],
        include_blur=False,
    )
    hover_recorder = journey_capture.NetworkRecorder(hover_page)
    with mock.patch.object(journey_capture, "sync_api", None):
      hover_wp = journey_capture.capture_waypoint(
          hover_page,
          hover_recorder,
          "01_hover_kernel_event_auto",
          reset_pointer=False,
      )

    self.assertTrue(hover_wp.stabilized)
    self.assertEqual(
        hover_wp.mask_boxes, ((10, 20, 110, 44), (0, 860, 120, 890))
    )
    hover_page.mouse.move.assert_not_called()
    self.assertFalse(any("blur()" in script for script in hover_page.scripts))
    self.assertTrue(
        any("requestAnimationFrame" in script for script in hover_page.scripts)
    )

  def test_capture_waypoint_records_network_quiescence_timeout(self):
    """Verifies capture_waypoint marks unsettled when API quiescence times out."""
    page = _CapturePage()
    recorder = journey_capture.NetworkRecorder(page)
    with (
        mock.patch.object(journey_capture, "sync_api", None),
        mock.patch.object(recorder, "wait_for_quiescence", return_value=False),
    ):
      wp = journey_capture.capture_waypoint(page, recorder, "01_event_details")

    self.assertFalse(wp.stabilized)
    self.assertIn("network_quiescence_timeout", wp.unsettled_reasons)

  def test_waypoint_capture_defaults_style_tokens_to_empty_dict(self):
    """Verifies WaypointCapture remains backward-compatible without tokens."""
    wp = journey_capture.WaypointCapture(
        name="00_overview_page",
        png_bytes=b"",
        html="<html/>",
        requests=[],
    )
    self.assertEqual(wp.style_tokens, {})

  def test_capture_style_tokens_filters_sorts_and_passes_prefix(self):
    """Verifies capture_style_tokens passes prefix, trims, filters, and sorts."""
    page = _FakePage(
        evaluate_results=[
            {
                " --mat-sys-surface ": "  #fff  ",
                "--mat-sys-outline": "#747775",
                "--mat-sys-empty": "   ",
                "--other-token": "#123456",
                "--mat-sys-non-str": 42,
            },
        ]
    )

    tokens = journey_capture.capture_style_tokens(page)
    self.assertEqual(
        tokens,
        {
            "--mat-sys-outline": "#747775",
            "--mat-sys-surface": "#fff",
        },
    )
    self.assertEqual(
        list(tokens.keys()),
        ["--mat-sys-outline", "--mat-sys-surface"],
    )
    self.assertEqual(
        page.evaluate_calls,
        [(
            journey_capture._STYLE_TOKENS_JS,
            journey_capture._STYLE_TOKEN_PREFIX,
        )],
    )
    self.assertEqual(page.waits, [])

  def test_capture_style_tokens_retries_transient_playwright_error(self):
    """Verifies transient _PlaywrightError retries before succeeding."""
    page = _FakePage(
        evaluate_results=[
            journey_capture._PlaywrightError("context destroyed"),
            journey_capture._PlaywrightError("navigating"),
            {"--mat-sys-primary": "#0b57d0"},
        ]
    )

    tokens, ok = journey_capture._capture_style_tokens_with_status(page)
    self.assertTrue(ok)
    self.assertEqual(tokens, {"--mat-sys-primary": "#0b57d0"})
    self.assertEqual(
        page.waits,
        [
            journey_capture._STYLE_TOKEN_RETRY_DELAY_MS,
            journey_capture._STYLE_TOKEN_RETRY_DELAY_MS,
        ],
    )

  def test_capture_style_tokens_warns_and_signals_failure(self):
    """Verifies exhausted retries and non-mapping payloads warn and fail."""
    failing_page = _FakePage(
        evaluate_results=[
            journey_capture._PlaywrightError("context destroyed"),
            journey_capture._PlaywrightError("context destroyed"),
            journey_capture._PlaywrightError("context destroyed"),
        ]
    )
    with self.assertLogs(level="WARNING") as err_logs:
      tokens, ok = journey_capture._capture_style_tokens_with_status(
          failing_page
      )
    self.assertFalse(ok)
    self.assertEqual(tokens, {})
    self.assertEqual(
        failing_page.waits,
        [
            journey_capture._STYLE_TOKEN_RETRY_DELAY_MS,
            journey_capture._STYLE_TOKEN_RETRY_DELAY_MS,
        ],
    )
    self.assertIn("after 3 attempts", "\n".join(err_logs.output))

    non_mapping_page = _FakePage(evaluate_results=["not-a-mapping"])
    with self.assertLogs(level="WARNING") as type_logs:
      tokens, ok = journey_capture._capture_style_tokens_with_status(
          non_mapping_page
      )
    self.assertFalse(ok)
    self.assertEqual(tokens, {})
    self.assertEqual(non_mapping_page.waits, [])
    self.assertIn("expected Mapping", "\n".join(type_logs.output))

  def test_capture_waypoint_marks_unsettled_when_style_tokens_fail(self):
    """Verifies capture_waypoint marks unsettled when token capture fails."""
    err_page = _CapturePage(
        style_results=[
            journey_capture._PlaywrightError("boom"),
            journey_capture._PlaywrightError("boom"),
            journey_capture._PlaywrightError("boom"),
        ]
    )
    with mock.patch.object(journey_capture, "sync_api", None):
      with self.assertLogs(level="WARNING"):
        wp_err = journey_capture.capture_waypoint(
            err_page, journey_capture.NetworkRecorder(err_page), "00_overview"
        )
    self.assertFalse(wp_err.stabilized)
    self.assertEqual(wp_err.unsettled_reasons, ("style_tokens_capture_failed",))
    self.assertEqual(wp_err.style_tokens, {})

    bad_type_page = _CapturePage(style_results=["not-a-mapping"])
    with mock.patch.object(journey_capture, "sync_api", None):
      with self.assertLogs(level="WARNING"):
        wp_bad_type = journey_capture.capture_waypoint(
            bad_type_page,
            journey_capture.NetworkRecorder(bad_type_page),
            "00_overview",
        )
    self.assertFalse(wp_bad_type.stabilized)
    self.assertEqual(
        wp_bad_type.unsettled_reasons, ("style_tokens_capture_failed",)
    )
    self.assertEqual(wp_bad_type.style_tokens, {})

  def test_wait_for_fonts_ready_handles_settle_timeout_and_errors(self):
    """Verifies bounded document.fonts.ready settle, timeout, and retry."""
    self.assertIn("document.fonts.ready", journey_capture._FONTS_READY_JS)
    self.assertIn("setTimeout", journey_capture._FONTS_READY_JS)
    self.assertIn("clearTimeout", journey_capture._FONTS_READY_JS)

    settled_page = _FakePage([True])
    self.assertTrue(
        journey_capture._wait_for_fonts_ready(settled_page, timeout_ms=2500)
    )
    self.assertEqual(len(settled_page.evaluate_calls), 1)
    script, arg = settled_page.evaluate_calls[0]
    self.assertEqual(script, journey_capture._FONTS_READY_JS)
    self.assertIsInstance(arg, int)
    self.assertGreater(arg, 0)
    self.assertLessEqual(arg, 2500)

    timed_out_page = _FakePage([False])
    with self.assertLogs(level="WARNING") as timeout_logs:
      self.assertFalse(
          journey_capture._wait_for_fonts_ready(timed_out_page, timeout_ms=1500)
      )
    self.assertEqual(len(timed_out_page.evaluate_calls), 1)
    self.assertIn(
        "document.fonts.ready did not settle within 1500ms",
        "\n".join(timeout_logs.output),
    )

    retry_page = _FakePage([
        journey_capture._PlaywrightError("Execution context destroyed"),
        True,
    ])
    self.assertTrue(journey_capture._wait_for_fonts_ready(retry_page))
    self.assertEqual(len(retry_page.evaluate_calls), 2)
    self.assertEqual(retry_page.waits, [journey_capture._FONTS_READY_POLL_MS])

    always_failing_page = _FakePage(
        [journey_capture._PlaywrightError("context closed")] * 20
    )
    with (
        mock.patch.object(
            journey_capture.time,
            "monotonic",
            lambda: sum(always_failing_page.waits) / 1000,
        ),
        mock.patch.object(journey_capture, "_FONTS_READY_POLL_MS", 100),
        self.assertLogs(level="WARNING") as failing_logs,
    ):
      self.assertFalse(
          journey_capture._wait_for_fonts_ready(
              always_failing_page, timeout_ms=300
          )
      )
    self.assertEqual(always_failing_page.waits, [100, 100, 100])
    self.assertIn("context closed", "\n".join(failing_logs.output))

  def test_capture_waypoint_awaits_fonts_ready_before_screenshot(self):
    """Verifies capture_waypoint awaits fonts before screenshot and logs cap."""
    for fonts_ready_result, expected_stabilized, expected_reasons in (
        (True, True, ()),
        (False, False, ("fonts_ready_timeout",)),
    ):
      with self.subTest(fonts_ready_result=fonts_ready_result):
        page = _CapturePage(fonts_result=fonts_ready_result)
        recorder = journey_capture.NetworkRecorder(page)
        with mock.patch.object(journey_capture, "sync_api", None):
          if not fonts_ready_result:
            with self.assertLogs(level="WARNING"):
              wp = journey_capture.capture_waypoint(
                  page, recorder, "00_overview_page"
              )
          else:
            wp = journey_capture.capture_waypoint(
                page, recorder, "00_overview_page"
            )

        self.assertEqual(page.events, ["fonts_ready", "screenshot"])
        self.assertEqual(wp.stabilized, expected_stabilized)
        self.assertEqual(wp.unsettled_reasons, expected_reasons)

  def test_block_external_fonts_matches_google_fonts_and_fulfills_cleanly(self):
    """Verifies external Google Fonts URLs are fulfilled with empty 200 CSS."""
    matched_urls = (
        "https://fonts.googleapis.com/css2?family=Roboto",
        "http://fonts.googleapis.com/icon?family=Material+Icons",
        "https://fonts.gstatic.com/s/roboto/v30/font.woff2",
        "http://fonts.gstatic.com/s/googlesans/v1/font.woff2",
        "HTTPS://FONTS.GOOGLEAPIS.COM:443/css?family=Roboto",
        "https://fonts.googleapis.com",
    )
    unmatched_urls = (
        "https://www.gstatic.com/charts/loader.js",
        "http://127.0.0.1:8000/data/plugin/profile/index.html",
        "https://fonts.googleapis.com.example.com/css2?family=Roboto",
        "http://127.0.0.1:8000/api?next=https://fonts.googleapis.com/css2",
    )
    for url in matched_urls:
      with self.subTest(matched_url=url):
        self.assertIsNotNone(
            journey_capture.EXTERNAL_FONTS_ROUTE_RE.search(url)
        )
    for url in unmatched_urls:
      with self.subTest(unmatched_url=url):
        self.assertIsNone(journey_capture.EXTERNAL_FONTS_ROUTE_RE.search(url))

    class _FakeRouteTarget:
      """Minimal Playwright context/page double recording route calls."""

      def __init__(self):
        self.routes: list[tuple[object, object]] = []

      def route(self, pattern: object, handler: object) -> None:
        self.routes.append((pattern, handler))

    class _FakeRoute:
      """Minimal Playwright Route double recording fulfill/abort calls."""

      def __init__(self):
        self.fulfilled: list[dict[str, object]] = []
        self.aborted = False

      def fulfill(self, **kwargs: object) -> None:
        self.fulfilled.append(kwargs)

      def abort(self) -> None:
        self.aborted = True

    target = _FakeRouteTarget()
    handler = journey_capture.block_external_fonts(target)
    self.assertEqual(
        target.routes, [(journey_capture.EXTERNAL_FONTS_ROUTE_RE, handler)]
    )

    fake_route = _FakeRoute()
    handler(fake_route)
    self.assertFalse(fake_route.aborted)
    self.assertEqual(
        fake_route.fulfilled,
        [{
            "status": 200,
            "content_type": "text/css; charset=utf-8",
            "headers": {"Access-Control-Allow-Origin": "*"},
            "body": "",
        }],
    )


if __name__ == "__main__":
  unittest.main()
