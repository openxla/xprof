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
except ImportError:
  import journey_capture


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


class _FakeMouse:
  """Minimal Playwright Mouse double."""

  def move(self, x: float, y: float) -> None:
    del x, y


class _FakeLocator:
  """Minimal Playwright Locator double recording its CSS selector."""

  def __init__(self, selector: str):
    self.selector = selector

  def all(self) -> list[object]:
    return []


class _FakeExpectation:
  """Minimal Playwright expect() assertion double."""

  def __init__(
      self,
      locator: _FakeLocator,
      calls: list[tuple[str, int, int]],
      error: Exception | None = None,
  ):
    self._locator = locator
    self._calls = calls
    self._error = error

  def to_have_count(self, count: int, timeout: int) -> None:
    self._calls.append((self._locator.selector, count, timeout))
    if self._error is not None:
      raise self._error


class _FakeSyncApi:
  """Minimal playwright.sync_api double recording expect() calls."""

  def __init__(self, error: Exception | None = None):
    self.calls: list[tuple[str, int, int]] = []
    self._error = error

  def expect(self, locator: _FakeLocator) -> _FakeExpectation:
    return _FakeExpectation(locator, self.calls, self._error)


class _FakeCapturePage(_FakePage):
  """Page double for capture_waypoint tests."""

  def __init__(self):
    super().__init__(
        evaluate_results=[
            None,  # blur
            True,
            True,  # angular stable
            [0, True],
            [0, True],
            [0, True],  # chart loader
            [1, 0],  # charts render
            None,  # raf SVG settle
            "ready",  # fonts.ready
            "<html>settled</html>",
            "<html>settled</html>",
            "<html>settled</html>",  # dom quiescence
            [[10, 20, 110, 44], [0, 860, 120, 890]],  # mask_boxes
        ],
        default_result="<html>settled</html>",
    )
    self.mouse = _FakeMouse()
    self.screenshot_calls: list[dict[str, object]] = []

  def wait_for_load_state(self, state: str, timeout: int) -> None:
    del state, timeout

  def locator(self, selector: str) -> _FakeLocator:
    return _FakeLocator(selector)

  def screenshot(self, **kwargs: object) -> bytes:
    self.screenshot_calls.append(kwargs)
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

  def test_relative_url_masks_encoded_session_path(self):
    """Verifies percent-encoded session_path query values are masked."""
    base = "http://localhost:40397/data/plugin/profile/trace_viewer_index.html"
    cases = (
        (
            "after_encoded_question_stops_at_encoded_amp",
            (
                f"{base}?trace_data_url=%2Fdata%3Fsession_path%3D"
                "%2Ftmp%2Fxprof_logdir_abc12345%26run%3Dr1&llo_debug=false"
            ),
            (
                "/data/plugin/profile/trace_viewer_index.html"
                "?trace_data_url=%2Fdata%3Fsession_path%3D"
                "%3Cmasked%3E%26run%3Dr1&llo_debug=false"
            ),
        ),
        (
            "after_encoded_amp_stops_at_outer_amp",
            (
                f"{base}?trace_data_url=%2Fdata%3Frun%3Dr1%26session_path%3D"
                "%2Ftmp%2Fxprof_logdir_abc12345&llo_debug=false"
            ),
            (
                "/data/plugin/profile/trace_viewer_index.html"
                "?trace_data_url=%2Fdata%3Frun%3Dr1%26session_path%3D"
                "%3Cmasked%3E&llo_debug=false"
            ),
        ),
        (
            "lowercase_percent_encoding",
            (
                f"{base}?trace_data_url=%2Fdata%3fsession_path%3d"
                "%2Ftmp%2Frun_1%26tag%3Dt"
            ),
            (
                "/data/plugin/profile/trace_viewer_index.html"
                "?trace_data_url=%2Fdata%3fsession_path%3d"
                "%3Cmasked%3E%26tag%3Dt"
            ),
        ),
        (
            "unencoded_kept_literal_alongside_encoded",
            (
                f"{base}?session_path=%2Ftmp%2Fa&next=%2Fdata%3Fsession_path%3D"
                "%2Ftmp%2Fb%26run%3Dr1"
            ),
            (
                "/data/plugin/profile/trace_viewer_index.html"
                "?session_path=<masked>&next=%2Fdata%3Fsession_path%3D"
                "%3Cmasked%3E%26run%3Dr1"
            ),
        ),
        (
            "non_matching_prefix_untouched",
            f"{base}?trace_data_url=%2Fdata%3Fmy_session_path%3D%2Ftmp%2Fa",
            (
                "/data/plugin/profile/trace_viewer_index.html"
                "?trace_data_url=%2Fdata%3Fmy_session_path%3D%2Ftmp%2Fa"
            ),
        ),
        (
            "already_masked_idempotent",
            (
                f"{base}?trace_data_url=%2Fdata%3Fsession_path%3D%3Cmasked%3E"
                "%26run%3Dr1"
            ),
            (
                "/data/plugin/profile/trace_viewer_index.html"
                "?trace_data_url=%2Fdata%3Fsession_path%3D"
                "%3Cmasked%3E%26run%3Dr1"
            ),
        ),
    )
    for name, raw, expected in cases:
      with self.subTest(name=name):
        self.assertEqual(journey_capture._relative_url(raw), expected)

  def test_normalized_html_masks_encoded_session_path_in_iframe_src(self):
    """Verifies iframe src encoded session_path masking is idempotent."""
    raw_html = (
        '<iframe src="http://127.0.0.1:41234/data/plugin/profile/'
        "trace_viewer_index.html?is_oss=true&amp;trace_data_url=%2Fdata"
        "%3Fsession_path%3D%2Ftmp%2Fxprof_logdir_6tt86uoo%2Fdemo%26run%3Dr1"
        '&amp;llo_debug=false"></iframe>'
    )
    expected = (
        '<iframe src="/data/plugin/profile/'
        "trace_viewer_index.html?is_oss=true&amp;trace_data_url=%2Fdata"
        "%3Fsession_path%3D%3Cmasked%3E%26run%3Dr1"
        '&amp;llo_debug=false"></iframe>'
    )
    first = journey_capture._normalized_html(_FakePage([raw_html]))
    self.assertEqual(first, expected)
    second = journey_capture._normalized_html(_FakePage([first]))
    self.assertEqual(second, expected)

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
        "ready",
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

    drifting_samples = ["ready"] + [f"<html>{i}</html>" for i in range(100)]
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

  def test_normalize_generated_attr_ids_preserves_semantic_tab_index(self):
    """Verifies Material tab IDs keep tab index while CDK IDs collapse."""
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids("mat-tab-label-0-1"),
        "mat-tab-label-N-1",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids("mat-tab-label-0-2"),
        "mat-tab-label-N-2",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids(
            "mat-tab-group-0-label-1"
        ),
        "mat-tab-group-N-label-1",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids(
            "mat-tab-group-2-content-0"
        ),
        "mat-tab-group-N-content-0",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids("cdk-stepper-0-label-2"),
        "cdk-stepper-N-label-2",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids(
            "cdk-describedby-message-ng-1-14"
        ),
        "cdk-describedby-message-ng-N",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids(
            "mat-mdc-tab-label-0-1"
        ),
        "mat-mdc-tab-label-N-1",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids(
            "mat-tab-content-0-1"
        ),
        "mat-tab-content-N-1",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids(
            "cdk-stepper-0-content-1"
        ),
        "cdk-stepper-N-content-1",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids(
            "cdk-describedby-message-ng-5-999"
        ),
        "cdk-describedby-message-ng-N",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids("mat-select-4"),
        "mat-select-N",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids("mat-select-4-panel"),
        "mat-select-N-panel",
    )
    self.assertEqual(
        journey_capture.normalize_generated_attr_ids(
            "google-visualization-errors-all-7"
        ),
        "google-visualization-errors-all-N",
    )

  def test_normalized_html_js_id_regexes_match_python(self):
    """Verifies the in-page ID regexes mirror normalize_generated_attr_ids."""
    js = journey_capture._NORMALIZED_HTML_JS
    self.assertIn("[hidden]", js)
    block = js[js.index("const norm = val") : js.index("if (norm !== val)")]
    self.assertEqual(
        re.findall(r"\.replace\(\s*/(.+?)/g,", block, re.DOTALL),
        [
            journey_capture._GVIS_ID_RE.pattern,
            journey_capture._MAT_TWO_COUNTER_ID_RE.pattern,
            journey_capture._MAT_SINGLE_COUNTER_ID_RE.pattern,
        ],
    )

  def test_normalized_html_js_attr_cleaning_regexes_match_python(self):
    """Verifies in-page attribute cleaning regexes mirror Python constants."""
    js = journey_capture._NORMALIZED_HTML_JS
    block = js[
        js.index("const cleanedVal = value") : js.index(
            "el.setAttribute(name, cleanedVal)"
        )
    ]
    extracted = [
        (pattern.replace(r"\/", "/"), replacement)
        for pattern, replacement in re.findall(
            r"\.replace\(\s*/(.+?)/g,\s*'([^']*)'\s*\)", block, re.DOTALL
        )
    ]
    expected = [
        (journey_capture._LOCALHOST_ORIGIN_RE.pattern, ""),
        (
            journey_capture._SESSION_PATH_RE.pattern.replace(r"\"", '"'),
            "<masked>",
        ),
        (
            journey_capture._ENCODED_SESSION_PATH_RE.pattern.replace(
                r"\"", '"'
            ),
            "$1%3Cmasked%3E",
        ),
    ]
    self.assertEqual(extracted, expected)

  def test_wait_for_angular_stable_handles_bootstrap_errors_and_timeouts(self):
    """Verifies <app> bootstrap polling, non-Angular exit, and timeout."""
    # 1. Instant settle after two consecutive True samples.
    instant_page = _FakePage([True, True])
    self.assertTrue(journey_capture._wait_for_angular_stable(instant_page))
    self.assertEqual(
        instant_page.evaluate_calls,
        [
            (
                journey_capture._ANGULAR_IS_STABLE_JS,
                journey_capture._HOST_SPINNER_SELECTOR,
            ),
            (
                journey_capture._ANGULAR_IS_STABLE_JS,
                journey_capture._HOST_SPINNER_SELECTOR,
            ),
        ],
    )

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
    # 7. Hidden spinners (e.g., a visibility: hidden mat-spinner kept mounted
    # in the header) must not keep Angular stability polling until timeout.
    self.assertTrue(
        journey_capture._ANGULAR_IS_STABLE_JS.startswith("(spinnerSelector) =>")
    )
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
    self.assertIn(
        "const hasActiveSpinner = hasVisibleMatch(spinnerSelector);",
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
    """Verifies capture_waypoint takes one unmasked PNG and records boxes."""
    page = _FakeCapturePage()
    recorder = journey_capture.NetworkRecorder(page)
    with mock.patch.object(journey_capture, "sync_api", None):
      wp = journey_capture.capture_waypoint(page, recorder, "00_overview_page")

    self.assertEqual(len(page.screenshot_calls), 1)
    self.assertNotIn("mask", page.screenshot_calls[0])
    self.assertNotIn("mask_color", page.screenshot_calls[0])
    self.assertTrue(wp.stabilized)
    self.assertEqual(wp.mask_boxes, ((10, 20, 110, 44), (0, 860, 120, 890)))

  def test_capture_waypoint_waits_for_visible_host_spinners_to_clear(self):
    page = _FakeCapturePage()
    recorder = journey_capture.NetworkRecorder(page)
    fake_sync_api = _FakeSyncApi()
    with mock.patch.object(journey_capture, "sync_api", fake_sync_api):
      wp = journey_capture.capture_waypoint(page, recorder, "00_overview_page")

    self.assertTrue(wp.stabilized)
    self.assertEqual(wp.unsettled_reasons, ())
    self.assertEqual(
        fake_sync_api.calls,
        [(f":is({journey_capture._HOST_SPINNER_SELECTOR}):visible", 0, 15000)],
    )

  def test_capture_waypoint_records_timeout_when_spinner_persists(self):
    page = _FakeCapturePage()
    recorder = journey_capture.NetworkRecorder(page)
    fake_sync_api = _FakeSyncApi(error=AssertionError("spinner still visible"))
    with mock.patch.object(journey_capture, "sync_api", fake_sync_api):
      wp = journey_capture.capture_waypoint(page, recorder, "00_overview_page")

    self.assertFalse(wp.stabilized)
    self.assertEqual(wp.unsettled_reasons, ("loading_indicators_timeout",))
    self.assertEqual(
        fake_sync_api.calls,
        [(f":is({journey_capture._HOST_SPINNER_SELECTOR}):visible", 0, 15000)],
    )


if __name__ == "__main__":
  unittest.main()
