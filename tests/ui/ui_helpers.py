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
"""Shared Playwright UI interaction helpers for XProf frontend tests."""

import atexit
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import functools
import gzip
import http
import importlib
import itertools
import json
import logging
import os
import pathlib
import re
import shutil
import tempfile
import types
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import zlib

# pylint: disable=g-import-not-at-top
try:
  from tests.ui import invariants
  from tests.ui import journey_capture
except ImportError:
  import invariants
  import journey_capture
# pylint: enable=g-import-not-at-top

# invariants owns the optional Playwright import and its hermetic stub.
sync_api = invariants.sync_api

# How long a navigation assertion waits for the router to publish the new tool
# in the address bar. XProf loads the tool's data before the router updates the
# query string, so the address bar lags the click by however long the tool
# takes to respond -- for the heavier tools, well past Playwright's 5s default
# on a loaded machine. The assertion is about which tool the app navigated to,
# not about how quickly it got there, so the bound only needs to be long enough
# to distinguish a slow load from a navigation that never happened.
URL_SETTLE_TIMEOUT_MS = 30000
NEW_NAV_DRAWER_EXPANDED_WIDTH_PX = 240
NEW_NAV_DRAWER_COLLAPSED_WIDTH_PX = 64
_DRAWER_COLLAPSED_CLASS_RE = re.compile(r"\bcollapsed\b")
NEW_NAV_TRUTHY_VALUES = frozenset({"true", "1"})
_NEW_NAV_URL_RE = re.compile(
    rf"[?&]new_nav=(?:{'|'.join(sorted(NEW_NAV_TRUTHY_VALUES))})(?:[&#]|$)"
)
_ANY_ATTR_RE = re.compile(r".*")
_NEW_NAV_DRAWER_STATES = frozenset({"", "toggle", "collapsed", "expanded"})
_RUN_TOOLS_TIMEOUT_SECONDS = 10
RUN_TOOLS_ROUTE_RE = re.compile(
    r"^[^?#]*/data/plugin/profile/run_tools(?:[?#]|$)"
)

# Genuine rendered visualization and data-bearing elements inside XProf tools.
# Deliberately excludes wrappers that exist before anything is drawn (e.g.
# :scope > *, div, the <chart> host) and the decorative svgs Angular Material
# marks focusable="false" or aria-hidden="true" (select arrows, icons,
# spinners, switches), so child geometry checks cannot pass on page chrome.
# An iframe counts once it is visible; its document is not inspected, so an
# iframe that has not drawn anything yet (Graph Viewer's graph) still counts.
# The host and memory-id selector tables are sidenav chrome, not tool content.
VISUALIZATION_SELECTOR = (
    "svg:not([focusable='false'], [aria-hidden='true']), canvas,"
    " table:not(#host-id-selector table, #memory-id-selector table),"
    " mat-card, .mat-mdc-card, iframe, op-table-entry .row,"
    " graph-viewer mat-chip-option"
)


def _read_bounding_box(locator: sync_api.Locator) -> dict[str, float] | None:
  """Reads `locator.bounding_box()`, retrying across transient DOM swaps.

  Args:
    locator: Playwright locator to measure.

  Returns:
    The bounding box dictionary, or None if unavailable after retries.
  """
  bbox: dict[str, float] | None = None
  for attempt in range(3):
    timeout_ms = 20000 if attempt == 0 else 5000
    sync_api.expect(locator).to_be_visible(timeout=timeout_ms)
    try:
      bbox = locator.bounding_box()
    except invariants.PlaywrightError:
      bbox = None
    if bbox is not None:
      return bbox
  return bbox


def assert_component_geometry(
    page: sync_api.Page,
    selector: str,
    context: str = "",
) -> None:
  """Asserts that a component and its visualization have positive geometry."""
  ctx = f" at {context}" if context else ""
  comp = page.locator(f":is({selector}):visible").first
  bbox = _read_bounding_box(comp)
  assert (
      bbox is not None and bbox["width"] > 0 and bbox["height"] > 0
  ), f"Component {selector!r} collapsed{ctx}: {bbox}"

  vis_selector = (
      f":is({selector}):is({VISUALIZATION_SELECTOR}):visible, "
      f":is({selector}) :is({VISUALIZATION_SELECTOR}):visible"
  )
  child = page.locator(vis_selector).first
  child_bbox = _read_bounding_box(child)
  assert (
      child_bbox is not None
      and child_bbox["width"] > 0
      and child_bbox["height"] > 0
  ), f"Component {selector!r} child visualization collapsed{ctx}: {child_bbox}"


def assert_healthy(
    page: sync_api.Page,
    browser_errors: object = None,
    context: str = "",
    allowed_overflow_selectors: Sequence[str] | None = None,
    check_light_theme_tokens: bool = True,
) -> None:
  """Asserts a non-empty body, clean page invariants and clean browser logs."""
  ctx = f" at {context}" if context else ""
  body = page.locator("body")
  sync_api.expect(body).to_contain_text(re.compile(r"\S"), timeout=20000)
  text = body.inner_text()
  assert text.strip(), f"Empty page body rendered{ctx}"
  violations = invariants.run_content_invariants(text)
  assert not violations, f"Poison tokens detected{ctx}: {violations}"
  if page.locator("main-page mat-sidenav-content, empty-page").count() > 0:
    sync_api.expect(
        page.locator(
            "main-page mat-sidenav-content > div.full-height, empty-page"
        ).first
    ).to_be_visible(timeout=20000)
  invariants.assert_page_invariants(
      page, allowed_overflow_selectors=allowed_overflow_selectors
  )
  if check_light_theme_tokens:
    invariants.assert_gm3_light_tokens(page)
  if browser_errors is not None and hasattr(browser_errors, "assert_clean"):
    browser_errors.assert_clean(context)


BUILD_TOOL_URL_RESERVED_PARAMS = frozenset({
    "server_url",
    "session_path",
    "run",
    "tag",
})


def build_tool_url(
    server_url: str,
    session_path: str,
    run: str,
    tag: str,
    **extra_params: str,
) -> str:
  """Constructs a normalized, URL-encoded XProf tool URL."""
  base = server_url.rstrip("/")
  params = {
      "session_path": pathlib.Path(session_path).as_posix(),
      "run": run,
      "tag": tag,
      **extra_params,
  }
  return f"{base}/?{urllib.parse.urlencode(params)}"


def ensure_sidenav_open(page: sync_api.Page) -> None:
  """Ensures the navigation drawer is open and ready for user interactions."""
  drawer = page.locator("mat-sidenav:has(sidenav)")
  sync_api.expect(drawer).to_be_attached(timeout=10000)
  drawer_classes = drawer.get_attribute("class") or ""
  if "mat-drawer-opened" not in drawer_classes:
    toggle_btn = page.locator("button.sidenav-toggle-button")
    toggle_btn.click()
  sync_api.expect(
      page.locator("mat-sidenav.mat-drawer-opened:has(sidenav)")
  ).to_be_visible(timeout=5000)


@functools.cache
def _default_empty_session_dir() -> str:
  """Returns a process-scoped empty directory outside profile logdirs."""
  temp_dir = tempfile.TemporaryDirectory(prefix="xprof_empty_session_")
  atexit.register(temp_dir.cleanup)
  return temp_dir.name


def assert_new_nav_drawer_state(
    page: sync_api.Page,
    *,
    collapsed: bool,
    expect_groups: bool = True,
) -> None:
  """Asserts `?new_nav=true` drawer class, width, and group-header visibility.

  Args:
    page: Playwright page showing XProf with `?new_nav=true`.
    collapsed: Expected collapsed state (`True` for 64px rail, `False` for
      240px expanded drawer).
    expect_groups: Whether the drawer is expected to render at least one
      `rack-navigation-group` (True for populated sessions; False for empty
      sessions with zero tool groups).
  """
  drawer = page.locator("rack-navigation-drawer")
  sidenav = page.locator("mat-sidenav.new-nav-sidenav")
  group_header = drawer.locator(
      "rack-navigation-group button.group-header"
  ).first
  expected_width = (
      f"{NEW_NAV_DRAWER_COLLAPSED_WIDTH_PX}px"
      if collapsed
      else f"{NEW_NAV_DRAWER_EXPANDED_WIDTH_PX}px"
  )
  sync_api.expect(drawer).to_be_visible(timeout=20000)
  if collapsed:
    sync_api.expect(drawer).to_have_class(
        _DRAWER_COLLAPSED_CLASS_RE, timeout=5000
    )
    sync_api.expect(drawer).to_have_attribute(
        "collapsed", _ANY_ATTR_RE, timeout=5000
    )
    sync_api.expect(drawer).to_have_css("width", expected_width, timeout=5000)
    sync_api.expect(sidenav).to_have_css("width", expected_width, timeout=5000)
    sync_api.expect(group_header).to_be_hidden(timeout=5000)
  else:
    sync_api.expect(drawer).not_to_have_class(
        _DRAWER_COLLAPSED_CLASS_RE, timeout=5000
    )
    sync_api.expect(drawer).not_to_have_attribute(
        "collapsed", _ANY_ATTR_RE, timeout=5000
    )
    sync_api.expect(drawer).to_have_css("width", expected_width, timeout=5000)
    sync_api.expect(sidenav).to_have_css("width", expected_width, timeout=5000)
    if expect_groups:
      sync_api.expect(group_header).to_be_visible(timeout=5000)


def open_tool_with_new_nav(
    page: sync_api.Page,
    server_url: str,
    session_path: str,
    run: str,
    tag: str = "overview_page",
    **extra_params: str,
) -> None:
  """Navigates to an XProf tool with `?new_nav=true` and verifies the drawer.

  Args:
    page: Playwright page to navigate.
    server_url: Base URL of the XProf server.
    session_path: Path to the profile session directory.
    run: Profile run name.
    tag: XProf tool tag to open.
    **extra_params: Additional query parameters merged into the URL. Any
      explicit `new_nav` value must be in `NEW_NAV_TRUTHY_VALUES` and is
      preserved verbatim; otherwise `new_nav="true"` is added.

  Raises:
    ValueError: If `extra_params` supplies a non-truthy `new_nav` value.
  """
  if "new_nav" in extra_params and (
      extra_params["new_nav"] not in NEW_NAV_TRUTHY_VALUES
  ):
    raise ValueError(
        f"Contradictory new_nav={extra_params['new_nav']!r} for"
        " open_tool_with_new_nav"
    )
  params = {"new_nav": "true", **extra_params}
  dest_url = build_tool_url(server_url, session_path, run, tag, **params)
  page.goto(dest_url, wait_until="domcontentloaded")
  sync_api.expect(page).to_have_url(
      journey_capture.settled_tool_url_pattern(tag),
      timeout=URL_SETTLE_TIMEOUT_MS,
  )
  sync_api.expect(page).to_have_url(
      _NEW_NAV_URL_RE, timeout=URL_SETTLE_TIMEOUT_MS
  )
  drawer = page.locator("rack-navigation-drawer")
  sync_api.expect(drawer.locator("rack-navigation-group").first).to_be_visible(
      timeout=20000
  )
  assert_new_nav_drawer_state(page, collapsed=False)


def toggle_new_nav_drawer(
    page: sync_api.Page,
    target_state: str = "toggle",
    *,
    expect_groups: bool = True,
) -> None:
  """Toggles the `?new_nav=true` drawer to `collapsed`, `expanded`, or flips it.

  Args:
    page: Playwright page showing XProf with `?new_nav=true`.
    target_state: Desired state (`"collapsed"`, `"expanded"`, `"toggle"`, or
      `""`).
    expect_groups: Forwarded to `assert_new_nav_drawer_state`.

  Raises:
    ValueError: If `target_state` is not a supported drawer state.
  """
  normalized = target_state.strip().lower()
  if normalized not in _NEW_NAV_DRAWER_STATES:
    raise ValueError(
        f"Unsupported new nav drawer target state: {target_state!r}."
        " Expected 'collapsed', 'expanded', or 'toggle'."
    )
  drawer = page.locator("rack-navigation-drawer")
  sync_api.expect(drawer).to_be_visible(timeout=20000)
  drawer_classes = drawer.get_attribute("class") or ""
  is_collapsed = bool(_DRAWER_COLLAPSED_CLASS_RE.search(drawer_classes))
  if normalized in ("", "toggle"):
    want_collapsed = not is_collapsed
  else:
    want_collapsed = normalized == "collapsed"
  if want_collapsed != is_collapsed:
    toggle_btn = page.locator("button.sidenav-toggle-button")
    sync_api.expect(toggle_btn).to_be_visible(timeout=5000)
    toggle_btn.click()
    try:
      page.mouse.move(0, 0)
    except invariants.PlaywrightError as err:
      logging.debug("Ignored mouse reset error after drawer toggle: %s", err)
  assert_new_nav_drawer_state(
      page, collapsed=want_collapsed, expect_groups=expect_groups
  )


def open_empty_session(
    page: sync_api.Page,
    server_url: str,
    empty_dir: str | pathlib.Path | None = None,
    *,
    new_nav: bool = False,
) -> str:
  """Navigates to an empty session directory and asserts `empty-page` renders.

  Args:
    page: Playwright page to navigate.
    server_url: Base URL of the XProf server.
    empty_dir: Optional empty directory path. When omitted, uses a reusable
      process-scoped temporary directory outside profile logdirs.
    new_nav: Whether to include `new_nav=true` in the navigation URL.

  Returns:
    The empty session directory path used for navigation.
  """
  session_dir = (
      _default_empty_session_dir()
      if empty_dir is None
      else str(pathlib.Path(empty_dir))
  )
  extra_params = {"new_nav": "true"} if new_nav else {}
  dest_url = build_tool_url(
      server_url, session_dir, "empty", "overview_page", **extra_params
  )
  page.goto(dest_url, wait_until="domcontentloaded")
  empty_page = page.locator("empty-page")
  sync_api.expect(empty_page).to_be_visible(timeout=URL_SETTLE_TIMEOUT_MS)
  sync_api.expect(empty_page).to_contain_text(
      "No profile data was found.", timeout=10000
  )
  sync_api.expect(
      empty_page.locator("button:has-text('CAPTURE PROFILE')").first
  ).to_be_visible(timeout=10000)
  sync_api.expect(page.locator("mat-progress-bar")).to_have_count(
      0, timeout=10000
  )
  return session_dir


def _select_option(
    page: sync_api.Page, dropdown: sync_api.Locator, *labels: str
) -> None:
  """Picks the option of a mat-select whose text is one of `labels`.

  An option may end in a parenthesized number, such as an HLO module's program
  id, which differs between profiles.

  Args:
    page: Page holding the dropdown.
    dropdown: The mat-select to open.
    *labels: Accepted option texts.
  """
  pattern = re.compile(
      rf"^\s*(?:{'|'.join(re.escape(label) for label in labels)})"
      r"(?:\(\d+\))?\s*$"
  )
  sync_api.expect(dropdown).to_be_visible(timeout=10000)
  dropdown.click()
  option = page.locator("mat-option").filter(has_text=pattern).first
  sync_api.expect(option).to_be_visible(timeout=5000)
  option.click()
  try:
    page.mouse.move(0, 0)
  except invariants.PlaywrightError as err:
    logging.debug("Ignored mouse reset error after dropdown close: %s", err)
  sync_api.expect(page.locator("mat-option")).to_have_count(0, timeout=5000)
  sync_api.expect(dropdown).to_have_text(pattern, timeout=5000)


def _select_sidenav_dropdown_option(
    page: sync_api.Page, label: str, option_text: str
) -> None:
  """Opens sidenav and clicks an option within the specified dropdown."""
  ensure_sidenav_open(page)
  aliases = [option_text]
  if option_text in ("Op Profile", "HLO Op Profile"):
    aliases = ["Op Profile", "HLO Op Profile"]
  elif option_text in ("Utilization Viewer", "Kernel Utilization"):
    aliases = ["Utilization Viewer", "Kernel Utilization"]
  _select_option(
      page,
      page.locator(f"sidenav .item-container:has-text('{label}') mat-select"),
      *aliases,
  )


def select_session(page: sync_api.Page, session_name: str) -> None:
  """Opens the navigation drawer and selects a profile run from dropdown."""
  _select_sidenav_dropdown_option(page, "Sessions", session_name)
  encoded = urllib.parse.quote(session_name, safe="")
  sync_api.expect(page).to_have_url(
      re.compile(
          rf"[?&]run=(?:{re.escape(session_name)}|{re.escape(encoded)})"
          r"(?:[&#]|$)"
      ),
      timeout=URL_SETTLE_TIMEOUT_MS,
  )


def switch_tool(page: sync_api.Page, tool_name: str) -> None:
  """Opens the navigation drawer and switches tools via dropdown."""
  _select_sidenav_dropdown_option(page, "Tools", tool_name)
  sync_api.expect(page).to_have_url(
      journey_capture.settled_tool_url_pattern(tool_name),
      timeout=URL_SETTLE_TIMEOUT_MS,
  )


def select_host(page: sync_api.Page, host_name: str) -> None:
  """Opens the navigation drawer and selects a worker host from dropdown."""
  _select_sidenav_dropdown_option(page, "Hosts", host_name)
  encoded = urllib.parse.quote(host_name, safe="")
  sync_api.expect(page).to_have_url(
      re.compile(
          rf"[?&]host=(?:{re.escape(host_name)}|{re.escape(encoded)})"
          r"(?:[&#]|$)"
      ),
      timeout=URL_SETTLE_TIMEOUT_MS,
  )


def select_hosts(page: sync_api.Page, *host_names: str) -> None:
  """Selects one or more hosts in Trace Viewer's multi-host dropdown."""
  assert host_names, "select_hosts requires at least one host name"
  ensure_sidenav_open(page)
  dropdown = page.locator(
      "sidenav .item-container:has-text('Hosts') mat-select[multiple]"
  )
  sync_api.expect(dropdown).to_be_visible(timeout=10000)
  dropdown.click()
  options_locator = page.locator("mat-option")
  sync_api.expect(options_locator.first).to_be_visible(timeout=5000)
  target_set = set(host_names)
  seen_labels: set[str] = set()
  for option in options_locator.all():
    label = option.inner_text().strip()
    seen_labels.add(label)
    is_checked = option.get_attribute("aria-selected") == "true"
    if (label in target_set) != is_checked:
      option.click()
  missing = sorted(target_set - seen_labels)
  assert (
      not missing
  ), f"Hosts {missing} not found in dropdown options {sorted(seen_labels)}"
  apply_btn = page.locator("button:has-text('Apply Host Selection')")
  sync_api.expect(apply_btn).to_be_enabled(timeout=5000)
  apply_btn.click()
  sync_api.expect(options_locator).to_have_count(0, timeout=5000)
  sync_api.expect(
      page.locator("sidenav .item-container:has-text('Hosts')")
  ).to_contain_text(f"Hosts ({len(target_set)})", timeout=5000)
  for host_name in host_names:
    encoded = urllib.parse.quote(host_name, safe="")
    sync_api.expect(page).to_have_url(
        re.compile(
            rf"[?&]hosts=(?:[^&#]*(?:,|%2[Cc]))?"
            rf"(?:{re.escape(host_name)}|{re.escape(encoded)})"
            r"(?:,|%2[Cc]|[&#]|$)"
        ),
        timeout=URL_SETTLE_TIMEOUT_MS,
    )


def select_module(page: sync_api.Page, module_name: str) -> None:
  """Opens the navigation drawer and selects an HLO module from dropdown."""
  _select_sidenav_dropdown_option(page, "Hlo Modules", module_name)
  encoded = urllib.parse.quote(module_name, safe="")
  sync_api.expect(page).to_have_url(
      re.compile(
          rf"[?&]moduleName=(?:{re.escape(module_name)}|{re.escape(encoded)})"
          r"(?:%28|\(|[&#]|$)"
      ),
      timeout=URL_SETTLE_TIMEOUT_MS,
  )


def step_history(
    page: sync_api.Page, tool_name: str, forward: bool = False
) -> None:
  """Steps browser history back, or forward, until `tool_name` is shown.

  A tool switch can push an intermediate history entry, so a single step may
  stop between two tools. Stepping ends once the URL settles on `tool_name` or
  stops changing.

  Args:
    page: Page whose history is stepped.
    tool_name: Display name of the tool the step has to reach.
    forward: Steps forward instead of back.
  """
  tag_pattern = journey_capture.settled_tool_url_pattern(tool_name)
  for _ in range(5):
    prev_url = page.url
    if forward:
      page.go_forward(wait_until="domcontentloaded")
    else:
      page.go_back(wait_until="domcontentloaded")
    try:
      page.wait_for_function(
          "prev => window.location.href !== prev", arg=prev_url, timeout=3000
      )
    except invariants.PlaywrightError:
      pass
    if tag_pattern.search(page.url) or page.url == prev_url:
      break
  sync_api.expect(page).to_have_url(tag_pattern, timeout=URL_SETTLE_TIMEOUT_MS)
  if page.locator("main-page mat-sidenav-content").count() > 0:
    sync_api.expect(
        page.locator("main-page mat-sidenav-content > div.full-height")
    ).to_be_visible(timeout=20000)


@contextlib.contextmanager
def enabling_run_tool(page: sync_api.Page, tool_name: str) -> Iterator[None]:
  """Appends `tool_name` to `/run_tools` and drains to `about:blank` on exit."""

  def _handle_run_tools(route: Any) -> None:
    resp = route.fetch()
    tools = resp.json()
    if isinstance(tools, list) and tool_name not in tools:
      tools = [*tools, tool_name]
    route.fulfill(
        status=resp.status,
        content_type="application/json",
        body=json.dumps(tools),
    )

  page.route(RUN_TOOLS_ROUTE_RE, _handle_run_tools)
  try:
    yield
  finally:
    try:
      page.goto("about:blank")
      sync_api.expect(page).to_have_url("about:blank")
    except invariants.PlaywrightError:
      pass
    page.unroute(RUN_TOOLS_ROUTE_RE, _handle_run_tools)


def select_op_profile_group_by(page: sync_api.Page, group_by: str) -> None:
  """Selects an Op Profile grouping: Program, Category or Provenance."""
  _select_option(
      page,
      page.locator(
          "op-profile-base mat-form-field:has(mat-label:text-is('Group by'))"
          " mat-select"
      ),
      group_by,
  )


def expand_op_profile_row(page: sync_api.Page, row_text: str) -> None:
  """Expands the first Op Profile row containing `row_text` and selects it."""
  row = (
      page.locator("op-table-entry .row:visible")
      .filter(has_text=row_text)
      .first
  )
  sync_api.expect(row).to_be_visible(timeout=10000)
  row.click()
  page.mouse.move(0, 0)
  # Both triangles stay in the DOM; only the rendered one is the state.
  sync_api.expect(row.locator(".disclosure")).to_have_text(
      "\u25bc", use_inner_text=True, timeout=5000
  )
  sync_api.expect(
      page.locator("op-details .info-header-title")
  ).to_contain_text(row_text, timeout=10000)


def plot_graph_node(page: sync_api.Page, node_text: str) -> None:
  """Clicks a Graph Viewer quick-option chip to plot its HLO graph."""
  chip = (
      page.locator("graph-viewer mat-chip-option:visible")
      .filter(has_text=node_text)
      .first
  )
  sync_api.expect(chip).to_be_visible(timeout=15000)
  chip.click()
  sync_api.expect(page).to_have_url(
      re.compile(
          rf"(?=.*[?&]run=[^&#]+).*[?&]node_name=[^&#]*{re.escape(node_text)}"
      ),
      timeout=20000,
  )
  graph_node = (
      page.frame_locator("iframe#graph-html").locator("svg g.node").first
  )
  sync_api.expect(graph_node).to_be_visible(timeout=20000)
  page.mouse.move(0, 0)


def select_memory_id(page: sync_api.Page, memory_id: str) -> None:
  """Selects a memory ID once Memory Profile has loaded its data."""
  sync_api.expect(page.locator("memory-breakdown-table")).to_be_visible(
      timeout=20000
  )
  _select_option(
      page, page.locator("#memory-id-selector mat-select"), memory_id
  )


def select_category_filter(page: sync_api.Page, category: str) -> None:
  """Selects an operation category in HLO Op Stats or Roofline Model."""
  _select_option(
      page,
      page.locator(
          "category-filter:has(mat-label:has-text('Category')) mat-select"
      ),
      category,
  )


def filter_table_rows(page: sync_api.Page, text: str) -> None:
  """Filters the tool's op table by `text` and checks that only matches stay.

  The table must first show a row without `text`, so a filter that has
  nothing to hide cannot pass.

  Args:
    page: Page showing HLO Op Stats, Framework Op Stats or Memory Profile.
    text: Text to filter by, matched case-insensitively.
  """
  table = page.locator(
      "hlo-stats:visible, stats-table:visible, memory-breakdown-table:visible"
  ).first
  rows = table.locator(".google-visualization-table-table tbody tr")
  others = rows.filter(has_not_text=re.compile(re.escape(text), re.IGNORECASE))
  sync_api.expect(others.first).to_be_visible(timeout=20000)
  filter_input = table.locator(
      "string-filter[column='hlo_op_expression'] input,"
      " mat-form-field:has(mat-label:text-is('Operation Type')) input,"
      " input[placeholder='Operation']"
  )
  filter_input.fill(text)
  # Blurring commits the value where the table filters on change, not input.
  filter_input.blur()
  sync_api.expect(others).to_have_count(0, timeout=10000)
  sync_api.expect(rows.first).to_be_visible()
  page.mouse.move(0, 0)


def sort_table_column(page: sync_api.Page, column_name: str) -> None:
  """Clicks a Google Visualization table header to sort by `column_name`."""
  header = (
      page.locator(".google-visualization-table-table thead th:visible")
      .filter(has_text=column_name)
      .first
  )
  sorted_class = re.compile(r"\bsort-(?:ascending|descending)\b")
  sync_api.expect(header).to_be_visible(timeout=10000)
  sync_api.expect(header).not_to_have_class(sorted_class)
  header.click()
  sync_api.expect(header).to_have_class(sorted_class, timeout=5000)
  page.mouse.move(0, 0)


_TRACE_FILTER_CHIP_MAX_LEN = 15
_TRACE_FILTER_EXPR_RE = re.compile(
    r"^\s*([^:\s]+)\s*:\s*(<=|>=|=|<|>|~)\s*(\S.*?)\s*$"
)
_TRACE_FILTER_FIELD_ALIASES = types.MappingProxyType({
    "host": ("host", "host"),
    "process": ("process", "process"),
    "thread": ("thread", "thread"),
    "event": ("event_name", "event"),
    "event_name": ("event_name", "event"),
    "start(ms)": ("start_time_ms", "start(ms)"),
    "start_time_ms": ("start_time_ms", "start(ms)"),
    "end(ms)": ("end_time_ms", "end(ms)"),
    "end_time_ms": ("end_time_ms", "end(ms)"),
    "event_duration(ms)": ("event_duration", "event_duration(ms)"),
    "event_duration": ("event_duration", "event_duration(ms)"),
})
_TRACE_SEARCH_RESULT_RE = re.compile(
    r"\b[1-9]\d*\s+(?:results?|of\s+[1-9]\d*)\b"
)
_TRACE_SEARCH_INDEXED_RE = re.compile(r"\b[1-9]\d*\s+of\s+[1-9]\d*\b")
_ACTIVE_CLASS_RE = re.compile(r"\bactive\b")
_CANCEL_TEXT_RE = re.compile(r"^\s*Cancel\s*$")
_CLOSE_TEXT_RE = re.compile(r"^\s*Close\s*$")
_GOT_IT_TEXT_RE = re.compile(r"^\s*Got it\s*$")
_TRACE_SEARCH_INPUT_SELECTOR = (
    "trace-viewer-container input[aria-label='Search trace events']:visible"
)
_TRACE_SEARCH_RESULT_COUNT_SELECTOR = (
    "trace-viewer-container .search-result-count"
)
_TRACE_SEARCH_NEXT_BUTTON_SELECTOR = (
    "trace-viewer-container button[aria-label='Next search result']:visible"
)
_TRACE_COACH_MARK_SELECTOR = ".coach-mark-bubble:visible"
_TRACE_SETTINGS_DIALOG_SELECTOR = ".settings-dialog-container"
_TRACE_SETTINGS_DIALOG_VISIBLE_SELECTOR = ".settings-dialog-container:visible"
_TRACE_HELP_DIALOG_SELECTOR = (
    "trace-viewer-help-dialog md-dialog[aria-label='Keyboard Shortcuts']"
)
_TRACE_CUSTOMIZATION_PANEL_SELECTOR = (
    "trace-viewer-container trace-viewer-customization-panel"
)
_TRACE_CUSTOMIZATION_DIALOG_SELECTOR = "md-dialog[aria-label='Preferences']"
_TRACE_SETTINGS_TABS = types.MappingProxyType({
    "general": ("General", "Navigation Speed"),
    "color": ("Color settings", "Select Color Palette"),
    "color settings": ("Color settings", "Select Color Palette"),
    "feature flags": ("Feature flags", "Experimental Feature Flags"),
    "flags": ("Feature flags", "Experimental Feature Flags"),
})
_TRACE_V2_DIALOG_ALIASES = types.MappingProxyType({
    "help": "help",
    "shortcuts": "help",
    "keyboard shortcuts": "help",
    "customization": "customization",
    "customization panel": "customization",
    "preferences": "customization",
})
_CUSTOMIZATION_FLAG_NAME = "enable_customization"
_CUSTOMIZATION_FLAG_STORAGE_KEY = f"xprof_ff_{_CUSTOMIZATION_FLAG_NAME}"
_ENABLE_CUSTOMIZATION_FLAG_JS = """
(el, flagKey) => {
  if (!Object.prototype.hasOwnProperty.call(
      el, '__xprofPrevCustomizationFlag')) {
    el.__xprofPrevCustomizationFlag = window.localStorage.getItem(flagKey);
  }
  window.localStorage.setItem(flagKey, 'true');
  el.setAttribute('enabled', '');
  // OSS bundles compiled without useDefineForClassFields: false emit native
  // class field `enabled = false`, shadowing Lit's @property setter on the
  // element prototype so setAttribute alone does not trigger a re-render.
  if (typeof el.requestUpdate === 'function') {
    el.requestUpdate();
  }
}
"""
_SHOW_DIALOG_JS = """
async (dlg) => {
  if (typeof dlg.show === 'function') {
    await dlg.show();
  } else {
    dlg.setAttribute('open', '');
  }
}
"""
_RESTORE_CUSTOMIZATION_FLAG_JS = """
(el, {flagKey, flagName}) => {
  if (!Object.prototype.hasOwnProperty.call(
      el, '__xprofPrevCustomizationFlag')) {
    return;
  }
  const prev = el.__xprofPrevCustomizationFlag;
  delete el.__xprofPrevCustomizationFlag;
  if (prev === null) {
    window.localStorage.removeItem(flagKey);
  } else {
    window.localStorage.setItem(flagKey, prev);
  }
  const enabled = typeof window.getFeatureFlag === 'function'
    ? Boolean(window.getFeatureFlag(flagName))
    : prev === 'true';
  if (enabled) {
    el.setAttribute('enabled', '');
  } else {
    el.removeAttribute('enabled');
  }
  if (typeof el.requestUpdate === 'function') {
    el.requestUpdate();
  }
}
"""


def _reset_mouse(page: sync_api.Page, context: str) -> None:
  """Moves the pointer away from interactive controls to clear hover states."""
  try:
    page.mouse.move(0, 0)
  except invariants.PlaywrightError as err:
    logging.debug("Ignored mouse reset error %s: %s", context, err)


def _dismiss_trace_viewer_coach_mark(page: sync_api.Page) -> None:
  """Dismisses the Trace Viewer color onboarding coach mark when visible."""
  coach_mark = page.locator(_TRACE_COACH_MARK_SELECTOR)
  if coach_mark.count() == 0:
    return
  got_it_btn = (
      coach_mark.locator("button.coach-mark-button")
      .filter(has_text=_GOT_IT_TEXT_RE)
      .first
  )
  sync_api.expect(got_it_btn).to_be_visible(timeout=5000)
  got_it_btn.click()
  sync_api.expect(coach_mark).to_have_count(0, timeout=5000)


def _trace_search_result_count(page: sync_api.Page) -> sync_api.Locator:
  """Returns the Trace Viewer search result count locator."""
  return page.locator(_TRACE_SEARCH_RESULT_COUNT_SELECTOR).first


def _trace_search_next_button(page: sync_api.Page) -> sync_api.Locator:
  """Returns the visible Trace Viewer Next search result button locator."""
  return page.locator(_TRACE_SEARCH_NEXT_BUTTON_SELECTOR).first


def _help_dialog(page: sync_api.Page) -> sync_api.Locator:
  """Returns Trace Viewer v2's Help / Keyboard Shortcuts dialog locator."""
  return page.locator(_TRACE_HELP_DIALOG_SELECTOR).first


def _customization_panel_and_dialog(
    page: sync_api.Page,
) -> tuple[sync_api.Locator, sync_api.Locator]:
  """Returns Trace Viewer v2's customization panel and Preferences dialog."""
  panel = page.locator(_TRACE_CUSTOMIZATION_PANEL_SELECTOR).first
  dialog = panel.locator(_TRACE_CUSTOMIZATION_DIALOG_SELECTOR).first
  return panel, dialog


def _restore_customization_flag(panel: sync_api.Locator) -> None:
  """Restores the customization feature flag in localStorage."""
  panel.evaluate(
      _RESTORE_CUSTOMIZATION_FLAG_JS,
      {
          "flagKey": _CUSTOMIZATION_FLAG_STORAGE_KEY,
          "flagName": _CUSTOMIZATION_FLAG_NAME,
      },
  )


def _restore_customization_flag_safely(panel: sync_api.Locator) -> None:
  """Best-effort customization flag restore used during exception cleanup."""
  try:
    _restore_customization_flag(panel)
  except invariants.PlaywrightError as restore_err:
    logging.debug(
        "Ignored customization flag restore error during cleanup: %s",
        restore_err,
    )


def _parse_trace_viewer_filter(filter_expression: str) -> tuple[str, str]:
  """Parses `<field>:<op><value>` into canonical input and expected chip text.

  Args:
    filter_expression: Filter expression such as `event_name:~fusion` or
      `process:~TPU`.

  Returns:
    A `(canonical_input, expected_chip_text)` tuple matching `FilterInput` and
    `FilterChips.getFilterShortenString`.

  Raises:
    ValueError: If `filter_expression` is missing a field, operator, or value.
  """
  match = _TRACE_FILTER_EXPR_RE.match(filter_expression)
  if match is None:
    raise ValueError(
        f"Invalid Trace Viewer filter expression {filter_expression!r};"
        " expected '<field>:<op><value>' (e.g. 'event_name:~fusion')."
    )
  raw_field, operator, value = match.groups()
  field_key, display_name = _TRACE_FILTER_FIELD_ALIASES.get(
      raw_field.lower(), (raw_field, raw_field)
  )
  canonical_input = f"{field_key}:{operator}{value}"
  full_label = f"{display_name}{operator}{value}"
  if len(full_label) > _TRACE_FILTER_CHIP_MAX_LEN:
    expected_chip_text = f"{full_label[:_TRACE_FILTER_CHIP_MAX_LEN]}..."
  else:
    expected_chip_text = full_label
  return canonical_input, expected_chip_text


# Pre-seeds first-run Trace Viewer onboarding keys so delayed coach marks and
# timing prompts do not pop up mid-journey over toolbar controls or screenshots.
TRACE_VIEWER_SUPPRESS_ONBOARDING_JS = """(() => {
  try {
    window.localStorage.setItem('trace_viewer_palette_prompted', 'true');
    window.localStorage.setItem('trace_viewer_timing_prompted_v2', 'true');
  } catch (e) {}
})();"""


_TRACE_VIEWER_V2_SCRIPT_PATH = "/data/plugin/profile/trace_viewer_v2.js"


def server_serves_trace_viewer_v2(
    page: sync_api.Page,
    base_url: str,
) -> bool:
  """Returns whether `base_url` serves the Trace Viewer v2 script bundle."""
  normalized = base_url.strip().rstrip("/")
  if not normalized:
    return False
  return bool(
      page.request.get(f"{normalized}{_TRACE_VIEWER_V2_SCRIPT_PATH}").ok
  )


def probe_trace_viewer_v2_unavailable_reason(
    page: sync_api.Page,
    server_urls: Sequence[str],
) -> str | None:
  """Returns a skip reason when Trace Viewer v2 or WebGPU is unavailable.

  Checks every unique server URL for `/data/plugin/profile/trace_viewer_v2.js`
  and evaluates `navigator.gpu?.requestAdapter()` on a secure-context page
  before loading the app so skipping leaves no console errors.

  Args:
    page: Playwright page used to run the HTTP and WebGPU probes.
    server_urls: One or more XProf server base URLs that must serve v2.

  Returns:
    Human-readable skip reason when unsupported, or None when supported.
  """
  unique_urls = list(
      dict.fromkeys(url.strip().rstrip("/") for url in server_urls if url)
  )
  if not unique_urls:
    return "no server URL configured for Trace Viewer V2"
  first_v2_script = f"{unique_urls[0]}{_TRACE_VIEWER_V2_SCRIPT_PATH}"
  for base_url in unique_urls:
    if not server_serves_trace_viewer_v2(page, base_url):
      return f"server {base_url} does not serve Trace Viewer V2"
  page.goto(first_v2_script)
  sync_api.expect(page).to_have_url(first_v2_script)
  if not page.evaluate(
      "async () => !!(await navigator.gpu?.requestAdapter())"
  ):
    return "browser has no WebGPU adapter for Trace Viewer V2"
  return None


_TRACE_VIEWER_V2_READY_JS = f"""() => {{
  if (document.querySelector(
      '{journey_capture.TRACE_VIEWER_V2_LOADING_SELECTOR}'
  )) {{
    return false;
  }}
  const v2Canvas = document.querySelector(
      '{journey_capture.TRACE_VIEWER_V2_CANVAS_SELECTOR}'
  );
  if (!v2Canvas || v2Canvas.offsetParent === null) {{
    return true;
  }}
  return {journey_capture.TRACE_VIEWER_V2_LOADED_JS_EXPR};
}}"""


def _wait_for_trace_viewer_idle(page: sync_api.Page) -> None:
  """Waits for Trace Viewer v2 loading and streaming overlays to clear."""
  sync_api.expect(
      page.locator(journey_capture.TRACE_VIEWER_V2_LOADING_SELECTOR)
  ).to_have_count(0, timeout=20000)


def _wait_for_trace_viewer_v2_ready(page: sync_api.Page) -> None:
  """Waits until Trace Viewer v2 has finished initial WASM load and data ingest."""
  _wait_for_trace_viewer_idle(page)
  page.wait_for_function(_TRACE_VIEWER_V2_READY_JS, timeout=30000)


def _matches_search_prefix_response(response: Any, query: str) -> bool:
  """Returns whether `response` is an OK backend `search_prefix` reply."""
  if not response.ok:
    return False
  params = urllib.parse.parse_qs(urllib.parse.urlsplit(response.url).query)
  return params.get("search_prefix") == [query]


def search_trace_viewer_events(page: sync_api.Page, query: str) -> None:
  """Searches Trace Viewer events and verifies positive match results.

  Args:
    page: Playwright page showing Trace Viewer v2.
    query: Non-empty search text matching at least one event in the trace.

  Raises:
    ValueError: If `query` is blank.
  """
  normalized_query = query.strip()
  if not normalized_query:
    raise ValueError("Trace Viewer search query must be non-empty.")
  search_input = page.locator(_TRACE_SEARCH_INPUT_SELECTOR).first
  sync_api.expect(search_input).to_be_visible(timeout=20000)
  _wait_for_trace_viewer_v2_ready(page)
  attached_result_count = page.locator(_TRACE_SEARCH_RESULT_COUNT_SELECTOR)
  if attached_result_count.count() > 0:
    # Flush an empty query past TraceViewerContainer.search$'s 300ms debounce so
    # stale matches clear, then past TraceViewer.searchQuery's downstream 300ms
    # debounce so distinctUntilChanged() accepts re-running the same query
    # (emitting "" triggers no HTTP request or DOM change to observe directly).
    search_input.fill("")
    sync_api.expect(attached_result_count).to_have_count(0, timeout=5000)
    page.wait_for_timeout(500)
  # Wait for the backend search_prefix response (matching
  # test_tools_rendering.py) so callers and SxS captures observe the merged
  # match count rather than the transient local-WASM subset.
  with page.expect_response(
      lambda response: _matches_search_prefix_response(
          response, normalized_query
      ),
      timeout=15000,
  ) as response_info:
    search_input.fill(normalized_query)
  response_info.value.finished()
  sync_api.expect(search_input).to_have_value(normalized_query, timeout=5000)
  result_count = _trace_search_result_count(page)
  # .search-result-count sits inside Angular Material's
  # .mat-mdc-form-field-icon-suffix (line-height: 0) without an explicit height
  # or line-height, so its flex-item rect has height 0 even though the text
  # overflows visibly. Playwright's to_be_visible() treats 0px height as
  # hidden; assert attachment and text instead (matching
  # test_tools_rendering.py).
  sync_api.expect(result_count).to_be_attached(timeout=10000)
  sync_api.expect(result_count).to_have_text(
      _TRACE_SEARCH_RESULT_RE, timeout=10000
  )
  sync_api.expect(_trace_search_next_button(page)).to_be_enabled(timeout=5000)
  _reset_mouse(page, "after Trace Viewer search")


def add_trace_viewer_filter(
    page: sync_api.Page, filter_expression: str
) -> None:
  """Applies a Trace Viewer filter bar entry and verifies its active chip.

  Args:
    page: Playwright page showing Trace Viewer.
    filter_expression: Filter expression in `<field>:<op><value>` syntax (for
      example `event_name:~fusion` or `process:~TPU`).

  Raises:
    ValueError: If `filter_expression` cannot be parsed.
  """
  canonical_input, expected_chip_text = _parse_trace_viewer_filter(
      filter_expression
  )
  filter_bar = page.locator("#filter-bar:visible").first
  sync_api.expect(filter_bar).to_be_visible(timeout=20000)
  _wait_for_trace_viewer_v2_ready(page)
  matching_chips = filter_bar.locator(
      "filter-chips mat-chip-row.filter-chip:visible"
  ).filter(has_text=expected_chip_text)
  prior_count = matching_chips.count()
  add_btn = filter_bar.locator("button.add-filter-button")
  sync_api.expect(add_btn).to_be_visible(timeout=10000)
  add_btn.click()
  filter_input = filter_bar.locator(
      "input.filter-input[aria-label='Add filter']"
  )
  sync_api.expect(filter_input).to_be_visible(timeout=5000)
  filter_input.fill(canonical_input)
  filter_input.press("Enter")
  sync_api.expect(matching_chips).to_have_count(
      prior_count + 1, timeout=10000
  )
  sync_api.expect(matching_chips.last).to_be_visible(timeout=10000)
  sync_api.expect(add_btn).to_be_visible(timeout=5000)
  sync_api.expect(page.locator("mat-option")).to_have_count(0, timeout=5000)
  _wait_for_trace_viewer_idle(page)
  _reset_mouse(page, "after Trace Viewer filter add")


def select_trace_viewer_event(page: sync_api.Page, event_query: str) -> None:
  """Selects a matching Trace Viewer event and verifies the details drawer.

  Uses Trace Viewer's event search and next-match navigation so event selection
  is deterministic without depending on canvas pixel coordinates.

  Args:
    page: Playwright page showing Trace Viewer v2.
    event_query: Non-empty search text identifying the target event.

  Raises:
    ValueError: If `event_query` is blank.
  """
  normalized_query = event_query.strip()
  search_trace_viewer_events(page, normalized_query)
  _trace_search_next_button(page).click()
  sync_api.expect(_trace_search_result_count(page)).to_have_text(
      _TRACE_SEARCH_INDEXED_RE, timeout=10000
  )
  drawer = page.locator("trace-viewer-container .drawer:visible").first
  sync_api.expect(drawer).to_be_visible(timeout=10000)
  sync_api.expect(
      drawer.locator(".event-detail-table-container")
  ).to_contain_text(
      re.compile(re.escape(normalized_query), re.IGNORECASE), timeout=10000
  )
  _reset_mouse(page, "after Trace Viewer event selection")


def open_trace_viewer_settings_tab(
    page: sync_api.Page, tab_name: str = "General"
) -> None:
  """Opens Trace Viewer Settings (if closed) and activates `tab_name`.

  Args:
    page: Playwright page showing Trace Viewer v2.
    tab_name: Target settings tab (`General`, `Color`, `Color settings`,
      `Feature Flags`, or `Flags`, matched case-insensitively).

  Raises:
    ValueError: If `tab_name` is not a supported Settings tab.
  """
  tab_entry = _TRACE_SETTINGS_TABS.get(tab_name.strip().lower())
  if tab_entry is None:
    raise ValueError(
        f"Unsupported Trace Viewer settings tab {tab_name!r}; expected one of:"
        " General, Color, Feature Flags."
    )
  nav_label, section_title = tab_entry
  dialog = page.locator(_TRACE_SETTINGS_DIALOG_VISIBLE_SELECTOR).first
  if dialog.count() == 0:
    settings_btn = page.locator("button[aria-label='Settings']:visible").first
    sync_api.expect(settings_btn).to_be_visible(timeout=20000)
    settings_btn.click()
  sync_api.expect(dialog).to_be_visible(timeout=5000)
  tab_btn = dialog.locator(
      ".settings-sidebar button.settings-nav-item"
      f":has(.settings-nav-label:text-is('{nav_label}'))"
  ).first
  sync_api.expect(tab_btn).to_be_visible(timeout=5000)
  tab_btn.click()
  sync_api.expect(tab_btn).to_have_class(_ACTIVE_CLASS_RE, timeout=5000)
  sync_api.expect(
      dialog.locator(".settings-tab-pane .settings-section-title")
  ).to_contain_text(section_title, timeout=5000)
  _reset_mouse(page, "after Trace Viewer settings tab switch")


def close_trace_viewer_settings(page: sync_api.Page) -> None:
  """Closes the open Trace Viewer Settings dialog and verifies dismissal."""
  dialog = page.locator(_TRACE_SETTINGS_DIALOG_VISIBLE_SELECTOR).first
  sync_api.expect(dialog).to_be_visible(timeout=5000)
  cancel_btn = (
      dialog.locator(".settings-dialog-footer .settings-actions button")
      .filter(has_text=_CANCEL_TEXT_RE)
      .first
  )
  sync_api.expect(cancel_btn).to_be_visible(timeout=5000)
  cancel_btn.click()
  sync_api.expect(page.locator(_TRACE_SETTINGS_DIALOG_SELECTOR)).to_have_count(
      0, timeout=5000
  )
  _reset_mouse(page, "after Trace Viewer settings close")


def open_trace_viewer_help_dialog(page: sync_api.Page) -> None:
  """Opens Trace Viewer v2's Help / Keyboard Shortcuts dialog."""
  dialog = _help_dialog(page)
  sync_api.expect(dialog).not_to_be_visible(timeout=5000)
  _dismiss_trace_viewer_coach_mark(page)
  trigger_btn = page.locator(
      "trace-viewer-container button[aria-label='Keyboard shortcuts']:visible,"
      " trace-viewer-container button[aria-label='Help']:visible"
  ).first
  sync_api.expect(trigger_btn).to_be_visible(timeout=20000)
  trigger_btn.click()
  sync_api.expect(dialog).to_be_visible(timeout=5000)
  sync_api.expect(dialog.locator(".dialog-title")).to_contain_text(
      "Keyboard shortcuts", timeout=5000
  )
  sync_api.expect(
      dialog.locator("table.shortcuts-table tbody tr").first
  ).to_be_visible(timeout=5000)
  _reset_mouse(page, "after Trace Viewer help dialog open")


def close_trace_viewer_help_dialog(page: sync_api.Page) -> None:
  """Closes Trace Viewer v2's Help / Keyboard Shortcuts dialog."""
  dialog = _help_dialog(page)
  sync_api.expect(dialog).to_be_visible(timeout=5000)
  close_btn = dialog.locator("md-icon-button[aria-label='Close dialog']").first
  sync_api.expect(close_btn).to_be_visible(timeout=5000)
  close_btn.click()
  sync_api.expect(dialog).not_to_be_visible(timeout=5000)
  _reset_mouse(page, "after Trace Viewer help dialog close")


def open_trace_viewer_customization_panel(page: sync_api.Page) -> None:
  """Opens Trace Viewer v2's customization panel and verifies its dialog."""
  panel, dialog = _customization_panel_and_dialog(page)
  sync_api.expect(panel).to_be_attached(timeout=20000)
  sync_api.expect(dialog).not_to_be_visible(timeout=5000)
  # Enable the feature flag in localStorage and via the `enabled` attribute
  # rather than calling unexported `el.openDialog()`, which Closure Compiler
  # renames in Closure-compiled bundles.
  panel.evaluate(
      _ENABLE_CUSTOMIZATION_FLAG_JS, _CUSTOMIZATION_FLAG_STORAGE_KEY
  )
  try:
    sync_api.expect(dialog).to_be_attached(timeout=5000)
    dialog.evaluate(_SHOW_DIALOG_JS)
    sync_api.expect(dialog).to_be_visible(timeout=5000)
    sync_api.expect(dialog.locator(".section-title")).to_contain_text(
        "Navigation Speed", timeout=5000
    )
  except Exception:
    _restore_customization_flag_safely(panel)
    raise
  _reset_mouse(page, "after Trace Viewer customization panel open")


def close_trace_viewer_customization_panel(page: sync_api.Page) -> None:
  """Closes Trace Viewer v2's customization panel and verifies dismissal."""
  panel, dialog = _customization_panel_and_dialog(page)
  succeeded = False
  try:
    sync_api.expect(dialog).to_be_visible(timeout=5000)
    close_btn = (
        dialog.locator("md-filled-button").filter(has_text=_CLOSE_TEXT_RE).first
    )
    sync_api.expect(close_btn).to_be_visible(timeout=5000)
    close_btn.click()
    sync_api.expect(dialog).not_to_be_visible(timeout=5000)
    succeeded = True
  finally:
    if succeeded:
      _restore_customization_flag(panel)
    else:
      _restore_customization_flag_safely(panel)
  _reset_mouse(page, "after Trace Viewer customization panel close")


_TRACE_V2_DIALOG_HANDLERS = types.MappingProxyType({
    "help": (open_trace_viewer_help_dialog, close_trace_viewer_help_dialog),
    "customization": (
        open_trace_viewer_customization_panel,
        close_trace_viewer_customization_panel,
    ),
})


def open_trace_viewer_v2_dialog(page: sync_api.Page, dialog_name: str) -> None:
  """Opens a Trace Viewer v2 dialog (`help` or `customization`).

  Args:
    page: Playwright page showing Trace Viewer v2.
    dialog_name: Dialog identifier (`help`, `shortcuts`, `keyboard shortcuts`,
      `customization`, `customization panel`, or `preferences`).

  Raises:
    ValueError: If `dialog_name` is unrecognized.
  """
  canonical = _TRACE_V2_DIALOG_ALIASES.get(dialog_name.strip().lower())
  handlers = _TRACE_V2_DIALOG_HANDLERS.get(canonical or "")
  if handlers is None:
    raise ValueError(
        f"Unsupported Trace Viewer v2 dialog {dialog_name!r}; expected 'help'"
        " or 'customization'."
    )
  handlers[0](page)


def close_trace_viewer_dialog(page: sync_api.Page, dialog_name: str) -> None:
  """Closes a Trace Viewer dialog (`settings`, `help`, or `customization`).

  Args:
    page: Playwright page showing an open Trace Viewer dialog.
    dialog_name: Dialog identifier (`settings`, `help`, `shortcuts`,
      `keyboard shortcuts`, `customization`, `customization panel`, or
      `preferences`).

  Raises:
    ValueError: If `dialog_name` is unrecognized.
  """
  normalized = dialog_name.strip().lower()
  if normalized == "settings":
    close_trace_viewer_settings(page)
    return
  canonical = _TRACE_V2_DIALOG_ALIASES.get(normalized)
  handlers = _TRACE_V2_DIALOG_HANDLERS.get(canonical or "")
  if handlers is None:
    raise ValueError(
        f"Unsupported Trace Viewer dialog {dialog_name!r}; expected"
        " 'settings', 'help', or 'customization'."
    )
  handlers[1](page)


_SKV_ROOT_SELECTOR = "static-kernel-viewer"
_KERNEL_RAIL_SELECTOR = f"{_SKV_ROOT_SELECTOR} nav.kernel-rail"
_KERNEL_TOUR_ROOT_SELECTOR = (
    f"{_SKV_ROOT_SELECTOR} kernel-viewer-tour .tour-root"
)
_TOUR_ACTION_BUTTON_CLASSES: Mapping[str, str] = types.MappingProxyType({
    "close": "close-button",
    "next": "tour-primary",
    "back": "back-button",
})
_NON_WHITESPACE_RE = re.compile(r"\S")
_COORDINATE_PAIR_RE = re.compile(r"^\s*[+-]?[\d.]+\s*,\s*[+-]?[\d.]+\s*$")
_SKV_TRACE_LOADED_SELECTOR = (
    f"{_SKV_ROOT_SELECTOR} trace-viewer-container.trace-loaded"
)
_KERNEL_CANVAS_SELECTOR = f"{_SKV_TRACE_LOADED_SELECTOR} canvas#canvas:visible"
_KERNEL_MINIMAP_SELECTOR = (
    f"{_SKV_TRACE_LOADED_SELECTOR} kernel-minimap .minimap-bar"
)
_TIMELINE_PROBE_POINTS = tuple(
    itertools.product((0.2, 0.35, 0.5, 0.65, 0.8), (0.35, 0.5, 0.65, 0.8))
)
_MINIMAP_EDGE_TOLERANCE_PX = 4.0


def _tour_step_pattern(
    current: int | str = r"(\d+)", total: int | str = r"(\d+)"
) -> re.Pattern[str]:
  """Builds a regex matching Static Kernel Viewer's `'N of M'` step text."""
  return re.compile(rf"^\s*{current}\s+of\s+{total}\s*$")


_TOUR_STEP_COUNT_RE = _tour_step_pattern()
_TOUR_FIRST_STEP_RE = _tour_step_pattern(1, r"\d+")


def _css_class_pattern(class_name: str) -> re.Pattern[str]:
  return re.compile(rf"(?:^|\s){re.escape(class_name)}(?:\s|$)")


def _require_non_empty_arg(value: str, helper_name: str) -> str:
  cleaned = value.strip()
  if not cleaned:
    raise ValueError(f"{helper_name} requires a non-empty value.")
  return cleaned


def _click_and_reset_pointer(
    page: sync_api.Page,
    locator: sync_api.Locator,
    *,
    timeout_ms: int = 5000,
    wait_visible: bool = True,
) -> None:
  if wait_visible:
    sync_api.expect(locator).to_be_visible(timeout=timeout_ms)
  locator.click()
  page.mouse.move(0, 0)


def wait_for_kernel_trace_loaded(
    page: sync_api.Page, *, timeout_ms: int = 15000
) -> None:
  """Waits until Static Kernel Viewer's active kernel trace finishes loading."""
  sync_api.expect(
      page.locator(f"{_SKV_ROOT_SELECTOR} trace-viewer-container")
  ).to_have_class(_css_class_pattern("trace-loaded"), timeout=timeout_ms)


def _wait_for_tour_closed(tour_root: sync_api.Locator) -> None:
  """Waits for the guided tour root to finish closing."""
  sync_api.expect(tour_root).not_to_have_class(
      _css_class_pattern("open"), timeout=5000
  )
  sync_api.expect(tour_root).not_to_have_class(
      _css_class_pattern("closing"), timeout=5000
  )


def _dismiss_open_kernel_tour(page: sync_api.Page) -> None:
  """Waits for trace load and dismisses any open or closing guided tour."""
  wait_for_kernel_trace_loaded(page)
  tour_root = page.locator(_KERNEL_TOUR_ROOT_SELECTOR)
  root_classes = (tour_root.get_attribute("class") or "").split()
  if "open" in root_classes and "closing" not in root_classes:
    _click_and_reset_pointer(
        page, tour_root.locator(".tour-card button.close-button")
    )
    _wait_for_tour_closed(tour_root)
  elif "closing" in root_classes:
    _wait_for_tour_closed(tour_root)


def _set_kernel_rail_pinned(
    page: sync_api.Page, *, pinned: bool
) -> sync_api.Locator:
  """Ensures Static Kernel Viewer's HLO Ops rail is pinned or unpinned."""
  _dismiss_open_kernel_tour(page)
  rail = page.locator(_KERNEL_RAIL_SELECTOR)
  pin_button = rail.locator("button.pin-button")
  sync_api.expect(rail).to_be_visible(timeout=15000)
  is_pinned = "pinned" in (rail.get_attribute("class") or "").split()
  if is_pinned != pinned:
    _click_and_reset_pointer(page, pin_button)
  sync_api.expect(pin_button).to_have_attribute(
      "aria-pressed", str(pinned).lower(), timeout=5000
  )
  if pinned:
    sync_api.expect(rail).to_have_class(
        _css_class_pattern("pinned"), timeout=5000
    )
    sync_api.expect(rail).to_have_class(
        _css_class_pattern("expanded"), timeout=5000
    )
  else:
    sync_api.expect(rail).not_to_have_class(
        _css_class_pattern("pinned"), timeout=5000
    )
  return rail


def _ensure_kernel_rail_expanded(page: sync_api.Page) -> sync_api.Locator:
  """Ensures Static Kernel Viewer's HLO Ops rail is visible and pinned open."""
  return _set_kernel_rail_pinned(page, pinned=True)


def _toggle_kernel_rail_disclosure(
    page: sync_api.Page, rail: sync_api.Locator, target: str
) -> None:
  """Toggles the rail filters panel or a named group section."""
  is_filters = target.lower() == "filters"
  if is_filters:
    toggle_button = rail.locator("button.filter-button")
  else:
    toggle_button = (
        rail.locator("button.group-header:visible")
        .filter(has=page.locator(".group-name").filter(has_text=target))
        .first
    )
  sync_api.expect(toggle_button).to_be_visible(timeout=10000)
  was_expanded = toggle_button.get_attribute("aria-expanded") == "true"
  _click_and_reset_pointer(page, toggle_button, wait_visible=False)
  expected_expanded = str(not was_expanded).lower()
  sync_api.expect(toggle_button).to_have_attribute(
      "aria-expanded", expected_expanded, timeout=5000
  )
  if is_filters:
    filter_panel = rail.locator("#skv-filter-panel")
    if was_expanded:
      sync_api.expect(filter_panel).to_have_count(0, timeout=5000)
    else:
      sync_api.expect(filter_panel).to_be_visible(timeout=5000)
  elif was_expanded:
    sync_api.expect(toggle_button).to_have_class(
        _css_class_pattern("collapsed"), timeout=5000
    )
  else:
    sync_api.expect(toggle_button).not_to_have_class(
        _css_class_pattern("collapsed"), timeout=5000
    )


def toggle_kernel_rail(page: sync_api.Page, target: str) -> None:
  """Toggles Static Kernel Viewer's rail pin, filters panel, or group section.

  Args:
    page: Page showing Static Kernel Viewer.
    target: One of `'pin'`, `'unpin'`, `'filters'`, or a rail group header
      label such as `'Compute'`.

  Raises:
    ValueError: If `target` is blank.
  """
  cleaned = _require_non_empty_arg(target, "toggle_kernel_rail")
  lowered = cleaned.lower()
  if lowered in ("pin", "unpin"):
    _set_kernel_rail_pinned(page, pinned=lowered == "pin")
    return
  rail = _ensure_kernel_rail_expanded(page)
  _toggle_kernel_rail_disclosure(page, rail, cleaned)


def select_kernel_rail_item(page: sync_api.Page, kernel_name: str) -> None:
  """Selects an HLO op row in Static Kernel Viewer's rail and checks its tab.

  Args:
    page: Page showing Static Kernel Viewer.
    kernel_name: Substring matching the target kernel row and active tab name.

  Raises:
    ValueError: If `kernel_name` is blank.
  """
  cleaned = _require_non_empty_arg(kernel_name, "select_kernel_rail_item")
  rail = _ensure_kernel_rail_expanded(page)
  kernel_row = (
      rail.locator("button.kernel-row:visible")
      .filter(has=page.locator(".kernel-name").filter(has_text=cleaned))
      .first
  )
  _click_and_reset_pointer(page, kernel_row, timeout_ms=10000)
  sync_api.expect(kernel_row).to_have_attribute(
      "aria-current", "true", timeout=10000
  )
  active_tab_name = page.locator(
      f"{_SKV_ROOT_SELECTOR} .kernel-tab.active .tab-name"
  )
  sync_api.expect(active_tab_name).to_contain_text(cleaned, timeout=15000)
  wait_for_kernel_trace_loaded(page)


def _parse_tour_step_count(step_text: str) -> tuple[int, int] | None:
  """Parses `'N of M'` tour step counter text into `(current, total)`.

  Args:
    step_text: Raw step counter text from the tour card.

  Returns:
    A `(current, total)` tuple of integers, or `None` if `step_text` does not
    match the `'N of M'` format.
  """
  match = _TOUR_STEP_COUNT_RE.match(step_text)
  if match is None:
    return None
  return int(match.group(1)), int(match.group(2))


def _start_kernel_viewer_tour(
    page: sync_api.Page,
    tour_root: sync_api.Locator,
    tour_card: sync_api.Locator,
    step_count: sync_api.Locator,
) -> None:
  """Opens or restarts the guided tour and waits for step 1."""
  tour_button = page.locator(f"{_SKV_ROOT_SELECTOR} button.tour-button")
  root_classes = (tour_root.get_attribute("class") or "").split()
  should_click = "open" not in root_classes or "closing" in root_classes
  if "closing" in root_classes:
    _wait_for_tour_closed(tour_root)
  elif "open" in root_classes:
    if not _TOUR_FIRST_STEP_RE.match(step_count.inner_text().strip()):
      _click_and_reset_pointer(page, tour_card.locator("button.close-button"))
      _wait_for_tour_closed(tour_root)
      should_click = True
  if should_click:
    _click_and_reset_pointer(page, tour_button, timeout_ms=15000)
  sync_api.expect(tour_root).to_have_class(
      _css_class_pattern("open"), timeout=10000
  )
  sync_api.expect(tour_root).not_to_have_class(
      _css_class_pattern("closing"), timeout=10000
  )
  sync_api.expect(tour_card).to_be_visible(timeout=10000)
  sync_api.expect(step_count).to_have_text(_TOUR_FIRST_STEP_RE, timeout=5000)


def control_kernel_viewer_tour(page: sync_api.Page, action: str) -> None:
  """Launches, steps through, or closes the Static Kernel Viewer guided tour.

  Args:
    page: Page showing Static Kernel Viewer.
    action: One of `'start'`, `'next'`, `'back'`, or `'close'`.

  Raises:
    ValueError: If `action` is unsupported or `'back'` is requested at step 1.
  """
  cleaned = action.strip().lower()
  if cleaned != "start" and cleaned not in _TOUR_ACTION_BUTTON_CLASSES:
    raise ValueError(f"Unsupported tour action {action!r}.")

  wait_for_kernel_trace_loaded(page)
  tour_root = page.locator(_KERNEL_TOUR_ROOT_SELECTOR)
  tour_card = tour_root.locator(".tour-card")
  step_count = tour_card.locator(".step-count")

  if cleaned == "start":
    _start_kernel_viewer_tour(page, tour_root, tour_card, step_count)
    return

  sync_api.expect(tour_root).to_have_class(
      _css_class_pattern("open"), timeout=10000
  )
  sync_api.expect(tour_card).to_be_visible(timeout=10000)
  step_before = "" if cleaned == "close" else step_count.inner_text().strip()
  step_info = _parse_tour_step_count(step_before) if step_before else None
  if cleaned == "back" and step_info is not None and step_info[0] <= 1:
    raise ValueError("Cannot step back from the first tour step.")

  button_class = _TOUR_ACTION_BUTTON_CLASSES[cleaned]
  _click_and_reset_pointer(page, tour_card.locator(f"button.{button_class}"))

  is_final_step = (
      cleaned == "next"
      and step_info is not None
      and step_info[0] >= step_info[1]
  )
  if cleaned == "close" or is_final_step:
    _wait_for_tour_closed(tour_root)
    return

  if step_info is not None:
    current_step, total_steps = step_info
    next_step = current_step + 1 if cleaned == "next" else current_step - 1
    sync_api.expect(step_count).to_have_text(
        _tour_step_pattern(next_step, total_steps), timeout=5000
    )
    return
  sync_api.expect(step_count).not_to_have_text(step_before, timeout=5000)


def _require_bounding_box(
    locator: sync_api.Locator, label: str
) -> Mapping[str, float]:
  """Returns a positive-area bounding box for `locator` or raises."""
  bbox = _read_bounding_box(locator)
  if bbox is None or bbox["width"] <= 0 or bbox["height"] <= 0:
    raise AssertionError(f"{label} bounding box unavailable/collapsed: {bbox}")
  return bbox


def _parse_float_pair(
    spec: str, separator: str, *, unit_interval: bool = False
) -> tuple[float, float]:
  """Parses `'first<separator>second'` into floats, checking `(0, 1)` bounds."""
  parts = spec.split(separator)
  if len(parts) != 2:
    raise ValueError(f"Expected 'a{separator}b', got {spec!r}")
  try:
    first = float(parts[0].strip())
    second = float(parts[1].strip())
  except ValueError as err:
    raise ValueError(f"Invalid numbers in {spec!r}") from err
  if unit_interval and not (0.0 < first < 1.0 and 0.0 < second < 1.0):
    raise ValueError(f"Coordinates must satisfy 0 < x, y < 1: {spec!r}")
  return first, second


def _point_in_box(
    bbox: Mapping[str, float], x_fraction: float, y_fraction: float
) -> tuple[float, float]:
  return (
      bbox["x"] + bbox["width"] * x_fraction,
      bbox["y"] + bbox["height"] * y_fraction,
  )


def _wait_two_animation_frames(page: sync_api.Page) -> None:
  """Waits two browser animation frames so WASM input redraws settle."""
  page.evaluate(
      "() => new Promise((resolve) =>"
      " requestAnimationFrame(() => requestAnimationFrame(resolve)))"
  )


def _probe_hovered_event_name(page: sync_api.Page) -> str | None:
  """Waits two animation frames and reads the visible tooltip event name.

  Args:
    page: Page showing Static Kernel Viewer.

  Returns:
    The trimmed tooltip event name string, or `None` if no visible tooltip with
    a non-empty `.name` element is rendered.
  """
  return page.evaluate(
      """(selector) => new Promise((resolve) => {
        requestAnimationFrame(() => requestAnimationFrame(() => {
          const host = document.querySelector(selector);
          if (!host || !host.classList.contains('visible')) {
            resolve(null);
            return;
          }
          const nameEl = host.querySelector('.tooltip-card .name');
          const text = nameEl ? (nameEl.textContent || '').trim() : '';
          resolve(text || null);
        }));
      })""",
      f"{_SKV_ROOT_SELECTOR} kernel-event-tooltip",
  )


def brush_kernel_minimap(page: sync_api.Page, range_spec: str) -> None:
  """Zooms Static Kernel Viewer's minimap lens or resets zoom to full range.

  Args:
    page: Page showing Static Kernel Viewer.
    range_spec: Either `'reset'` / `'fit'` or a normalized `'start:end'` range
      satisfying `0.0 <= start < end <= 1.0` and `end - start < 0.98`.

  Raises:
    ValueError: If `range_spec` is blank or specifies an invalid range.
    AssertionError: If the minimap track, lens, or handle box is collapsed or
      the brushed lens edges do not settle near the requested range.
  """
  cleaned = _require_non_empty_arg(range_spec, "brush_kernel_minimap")
  target_range: tuple[float, float] | None = None
  if cleaned.lower() not in ("reset", "fit"):
    start_fraction, end_fraction = _parse_float_pair(cleaned, ":")
    if not (
        0.0 <= start_fraction < end_fraction <= 1.0
        and end_fraction - start_fraction < 0.98
    ):
      raise ValueError(f"Invalid minimap range: {cleaned!r}")
    target_range = (start_fraction, end_fraction)
  _dismiss_open_kernel_tour(page)
  minimap = page.locator(_KERNEL_MINIMAP_SELECTOR)
  sync_api.expect(minimap).to_be_visible(timeout=15000)
  lens = minimap.locator(".minimap-lens")
  fit_button = minimap.locator("button.fit-button")
  if target_range is None:
    _click_and_reset_pointer(page, fit_button)
    sync_api.expect(fit_button).to_have_count(0, timeout=5000)
    sync_api.expect(lens).to_have_class(
        _css_class_pattern("at-start"), timeout=5000
    )
    sync_api.expect(lens).to_have_class(
        _css_class_pattern("at-end"), timeout=5000
    )
    return

  start_fraction, end_fraction = target_range

  track_box = _require_bounding_box(
      minimap.locator(".minimap-track"), "minimap track"
  )
  lens_box = _require_bounding_box(lens, "minimap lens")
  left_handle = lens.locator(".lens-handle.left-handle")
  right_handle = lens.locator(".lens-handle.right-handle")
  lens_left_x = lens_box["x"]
  lens_right_x = lens_box["x"] + lens_box["width"]
  target_left_x = track_box["x"] + track_box["width"] * start_fraction
  target_right_x = track_box["x"] + track_box["width"] * end_fraction
  drag_plan = [
      (left_handle, target_left_x - lens_left_x, "left"),
      (right_handle, target_right_x - lens_right_x, "right"),
  ]
  if target_right_x > lens_right_x:
    drag_plan.reverse()
  for handle, delta_x, side in drag_plan:
    handle_box = _require_bounding_box(handle, f"minimap {side} handle")
    start_x = handle_box["x"] + handle_box["width"] * 0.5
    center_y = handle_box["y"] + handle_box["height"] * 0.5
    page.mouse.move(start_x, center_y)
    page.mouse.down()
    page.mouse.move(start_x + delta_x, center_y)
    page.mouse.up()
  page.mouse.move(0, 0)
  sync_api.expect(fit_button).to_be_visible(timeout=5000)
  sync_api.expect(minimap.locator(".visible-bundles")).to_contain_text(
      _NON_WHITESPACE_RE, timeout=5000
  )
  _wait_two_animation_frames(page)
  updated_lens_box = _require_bounding_box(lens, "minimap lens")
  actual_left_x = updated_lens_box["x"]
  actual_right_x = updated_lens_box["x"] + updated_lens_box["width"]
  if (
      abs(actual_left_x - target_left_x) > _MINIMAP_EDGE_TOLERANCE_PX
      or abs(actual_right_x - target_right_x) > _MINIMAP_EDGE_TOLERANCE_PX
  ):
    raise AssertionError(
        f"Minimap lens edges [{actual_left_x:.1f}, {actual_right_x:.1f}]"
        f" did not settle within {_MINIMAP_EDGE_TOLERANCE_PX:.1f}px of"
        f" target [{target_left_x:.1f}, {target_right_x:.1f}] for range"
        f" {cleaned!r}."
    )


def hover_kernel_event(page: sync_api.Page, target: str) -> None:
  """Hovers a timeline event or rail row so its tooltip/card stays visible.

  Args:
    page: Page showing Static Kernel Viewer.
    target: One of `'rail:<kernel>'`, normalized canvas coordinates `'x,y'`,
      `'auto'` / `'any'` to probe the timeline canvas, or an event name
      substring to probe for.

  Raises:
    ValueError: If `target` is blank or contains out-of-range coordinates.
    AssertionError: If the timeline canvas bounding box is collapsed.
  """
  cleaned = _require_non_empty_arg(target, "hover_kernel_event")
  if cleaned.lower().startswith("rail:"):
    kernel_name = _require_non_empty_arg(
        cleaned[5:], "hover_kernel_event rail target"
    )
    rail = _ensure_kernel_rail_expanded(page)
    kernel_row = (
        rail.locator("button.kernel-row:visible")
        .filter(has=page.locator(".kernel-name").filter(has_text=kernel_name))
        .first
    )
    sync_api.expect(kernel_row).to_be_visible(timeout=10000)
    kernel_row.hover()
    rail_card = page.locator(f"{_SKV_ROOT_SELECTOR} .kernel-card.from-rail")
    sync_api.expect(rail_card).to_be_visible(timeout=5000)
    sync_api.expect(rail_card.locator(".card-kernel")).to_contain_text(
        kernel_name, timeout=5000
    )
    return

  coords = (
      _parse_float_pair(cleaned, ",", unit_interval=True)
      if _COORDINATE_PAIR_RE.match(cleaned)
      else None
  )
  _dismiss_open_kernel_tour(page)
  canvas_box = _require_bounding_box(
      page.locator(_KERNEL_CANVAS_SELECTOR).first, "kernel canvas"
  )
  tooltip = page.locator(f"{_SKV_ROOT_SELECTOR} kernel-event-tooltip")
  tooltip_card = tooltip.locator(".tooltip-card")
  event_name = tooltip_card.locator(".name")
  if coords is not None:
    page.mouse.move(*_point_in_box(canvas_box, *coords))
    _wait_two_animation_frames(page)
    expected_name: str | re.Pattern[str] = _NON_WHITESPACE_RE
  else:
    match_any = cleaned.lower() in ("auto", "any")
    for y_fraction, x_fraction in _TIMELINE_PROBE_POINTS:
      page.mouse.move(*_point_in_box(canvas_box, x_fraction, y_fraction))
      hovered_name = _probe_hovered_event_name(page)
      if hovered_name and (
          match_any or cleaned.lower() in hovered_name.lower()
      ):
        break
    expected_name = (
        _NON_WHITESPACE_RE
        if match_any
        else re.compile(re.escape(cleaned), re.IGNORECASE)
    )
  sync_api.expect(tooltip).to_have_class(
      _css_class_pattern("visible"), timeout=10000
  )
  sync_api.expect(tooltip_card).to_be_visible(timeout=10000)
  sync_api.expect(event_name).to_contain_text(expected_name, timeout=5000)


def select_kernel_event(page: sync_api.Page, target: str) -> None:
  """Selects a kernel event into the selection panel, or closes the panel.

  Args:
    page: Page showing Static Kernel Viewer.
    target: One of `'close'`, `'canvas:x,y'`, `'first'`, or a region name
      substring (matched against both the minimap region marker `aria-label`
      and the selection panel `.event-name`).

  Raises:
    ValueError: If `target` is blank or contains invalid canvas coordinates.
    AssertionError: If the timeline canvas bounding box is collapsed.
  """
  cleaned = _require_non_empty_arg(target, "select_kernel_event")
  panel = page.locator(
      f"{_SKV_ROOT_SELECTOR} kernel-selection-panel .selection-panel"
  )
  lowered = cleaned.lower()
  if lowered == "close":
    sync_api.expect(panel).to_be_visible(timeout=10000)
    _click_and_reset_pointer(page, panel.locator("button.close-btn"))
    sync_api.expect(panel).to_have_count(0, timeout=5000)
    return

  if lowered.startswith("canvas:"):
    coords = _parse_float_pair(cleaned[7:], ",", unit_interval=True)
    _dismiss_open_kernel_tour(page)
    canvas_box = _require_bounding_box(
        page.locator(_KERNEL_CANVAS_SELECTOR).first, "kernel canvas"
    )
    page.mouse.click(*_point_in_box(canvas_box, *coords))
    _wait_two_animation_frames(page)
    expected_name: str | re.Pattern[str] = _NON_WHITESPACE_RE
  else:
    _dismiss_open_kernel_tour(page)
    minimap = page.locator(_KERNEL_MINIMAP_SELECTOR)
    sync_api.expect(minimap).to_be_visible(timeout=15000)
    if lowered == "first":
      marker_selector = "button.region-marker:visible"
      expected_name = _NON_WHITESPACE_RE
    else:
      escaped_label = cleaned.replace("\\", "\\\\").replace('"', '\\"')
      marker_selector = (
          f'button.region-marker[aria-label*="{escaped_label}"]:visible'
      )
      expected_name = cleaned
    marker = minimap.locator(marker_selector).first
    sync_api.expect(marker).to_be_visible(timeout=10000)
    # Dispatch DOM click because .minimap-lens (z-index 4) overlays markers (2).
    marker.dispatch_event("click")
  page.mouse.move(0, 0)
  sync_api.expect(panel).to_be_visible(timeout=10000)
  sync_api.expect(panel.locator(".event-name")).to_contain_text(
      expected_name, timeout=5000
  )


_XPLANE_FILE_DESCRIPTOR_TEXTPROTO = """
name: "xplane.proto"
package: "tensorflow.profiler"
syntax: "proto3"
message_type {
  name: "XSpace"
  field {
    name: "planes"
    number: 1
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".tensorflow.profiler.XPlane"
  }
}
message_type {
  name: "XPlane"
  field { name: "id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field { name: "name" number: 2 label: LABEL_OPTIONAL type: TYPE_STRING }
  field {
    name: "lines"
    number: 3
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".tensorflow.profiler.XLine"
  }
  field {
    name: "event_metadata"
    number: 4
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".tensorflow.profiler.XPlane.EventMetadataEntry"
  }
  field {
    name: "stat_metadata"
    number: 5
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".tensorflow.profiler.XPlane.StatMetadataEntry"
  }
  field {
    name: "stats"
    number: 6
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".tensorflow.profiler.XStat"
  }
  nested_type {
    name: "EventMetadataEntry"
    field { name: "key" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
    field {
      name: "value"
      number: 2
      label: LABEL_OPTIONAL
      type: TYPE_MESSAGE
      type_name: ".tensorflow.profiler.XEventMetadata"
    }
    options { map_entry: true }
  }
  nested_type {
    name: "StatMetadataEntry"
    field { name: "key" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
    field {
      name: "value"
      number: 2
      label: LABEL_OPTIONAL
      type: TYPE_MESSAGE
      type_name: ".tensorflow.profiler.XStatMetadata"
    }
    options { map_entry: true }
  }
}
message_type {
  name: "XLine"
  field { name: "id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field { name: "name" number: 2 label: LABEL_OPTIONAL type: TYPE_STRING }
  field {
    name: "timestamp_ns"
    number: 3
    label: LABEL_OPTIONAL
    type: TYPE_INT64
  }
  field {
    name: "events"
    number: 4
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".tensorflow.profiler.XEvent"
  }
}
message_type {
  name: "XEvent"
  field { name: "metadata_id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field { name: "offset_ps" number: 2 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field { name: "duration_ps" number: 3 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field {
    name: "stats"
    number: 4
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".tensorflow.profiler.XStat"
  }
}
message_type {
  name: "XEventMetadata"
  field { name: "id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field { name: "name" number: 2 label: LABEL_OPTIONAL type: TYPE_STRING }
  field {
    name: "display_name"
    number: 4
    label: LABEL_OPTIONAL
    type: TYPE_STRING
  }
  field {
    name: "stats"
    number: 5
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".tensorflow.profiler.XStat"
  }
}
message_type {
  name: "XStatMetadata"
  field { name: "id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field { name: "name" number: 2 label: LABEL_OPTIONAL type: TYPE_STRING }
}
message_type {
  name: "XStat"
  field { name: "metadata_id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field {
    name: "double_value"
    number: 2
    label: LABEL_OPTIONAL
    type: TYPE_DOUBLE
  }
  field {
    name: "uint64_value"
    number: 3
    label: LABEL_OPTIONAL
    type: TYPE_UINT64
  }
  field { name: "int64_value" number: 4 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field { name: "str_value" number: 5 label: LABEL_OPTIONAL type: TYPE_STRING }
  field { name: "bytes_value" number: 6 label: LABEL_OPTIONAL type: TYPE_BYTES }
}
"""

_INFERENCE_SERVING_XSPACE_TEXTPROTO = """
planes {
  id: 1
  name: "/host:CPU"
  lines {
    id: 1
    name: "RequestThread"
    events {
      metadata_id: 1
      offset_ps: 100
      duration_ps: 20000
      stats { metadata_id: 1 int64_value: 1 }
      stats { metadata_id: 2 str_value: "/models/ranking_model:1" }
    }
    events {
      metadata_id: 2
      offset_ps: 200
      duration_ps: 200
      stats { metadata_id: 3 int64_value: 4 }
      stats { metadata_id: 4 int64_value: 1 }
      stats { metadata_id: 5 int64_value: 8 }
    }
  }
  lines {
    id: 2
    name: "BatchThread"
    events {
      metadata_id: 3
      offset_ps: 500
      duration_ps: 15000
      stats { metadata_id: 6 int64_value: 4 }
      stats { metadata_id: 7 int64_value: 1 }
      stats { metadata_id: 1 int64_value: 2 }
      stats { metadata_id: 3 int64_value: 12 }
      stats { metadata_id: 4 int64_value: 42 }
    }
    events {
      metadata_id: 4
      offset_ps: 600
      duration_ps: 100
      stats { metadata_id: 8 int64_value: 0 }
      stats { metadata_id: 9 int64_value: 8 }
    }
  }
  event_metadata { key: 1 value { id: 1 name: "SessionRun" } }
  event_metadata { key: 2 value { id: 2 name: "ScheduleWithoutSplit" } }
  event_metadata { key: 3 value { id: 3 name: "ProcessBatch" } }
  event_metadata { key: 4 value { id: 4 name: "ConcatInputTensors" } }
  stat_metadata { key: 1 value { id: 1 name: "_r" } }
  stat_metadata { key: 2 value { id: 2 name: "model_id" } }
  stat_metadata { key: 3 value { id: 3 name: "_pt" } }
  stat_metadata { key: 4 value { id: 4 name: "_p" } }
  stat_metadata { key: 5 value { id: 5 name: "batching_input_task_size" } }
  stat_metadata { key: 6 value { id: 6 name: "_ct" } }
  stat_metadata { key: 7 value { id: 7 name: "_c" } }
  stat_metadata { key: 8 value { id: 8 name: "padding_amount" } }
  stat_metadata { key: 9 value { id: 9 name: "batch_size_after_padding" } }
}
planes {
  id: 2
  name: "/device:TPU:0"
  lines {
    id: 1
    name: "XLA Modules"
    events {
      metadata_id: 1
      offset_ps: 1000
      duration_ps: 10000
      stats { metadata_id: 4 int64_value: 12 }
      stats { metadata_id: 5 int64_value: 42 }
    }
  }
  lines {
    id: 2
    name: "XLA Ops"
    events {
      metadata_id: 2
      offset_ps: 2000
      duration_ps: 8000
    }
  }
  event_metadata {
    key: 1
    value { id: 1 name: "jit_serve(5621224425449793704)" }
  }
  event_metadata {
    key: 2
    value {
      id: 2
      name: "fusion.1"
      stats { metadata_id: 6 int64_value: 5621224425449793704 }
      stats { metadata_id: 7 int64_value: 1 }
      stats { metadata_id: 8 str_value: "fusion" }
      stats { metadata_id: 9 int64_value: 1000000 }
      stats { metadata_id: 10 int64_value: 100000 }
    }
  }
  stat_metadata { key: 1 value { id: 1 name: "peak_teraflops_per_second" } }
  stat_metadata {
    key: 2
    value { id: 2 name: "peak_hbm_bw_gigabytes_per_second" }
  }
  stat_metadata { key: 3 value { id: 3 name: "device_type_string" } }
  stat_metadata { key: 4 value { id: 4 name: "_ct" } }
  stat_metadata { key: 5 value { id: 5 name: "_c" } }
  stat_metadata { key: 6 value { id: 6 name: "program_id" } }
  stat_metadata { key: 7 value { id: 7 name: "symbol_id" } }
  stat_metadata { key: 8 value { id: 8 name: "hlo_category" } }
  stat_metadata { key: 9 value { id: 9 name: "flops" } }
  stat_metadata { key: 10 value { id: 10 name: "bytes_accessed" } }
  stats { metadata_id: 1 double_value: 275.0 }
  stats { metadata_id: 2 double_value: 1200.0 }
  stats { metadata_id: 3 str_value: "TPU v4" }
}
"""


_PERF_UTILIZATION_XSPACE_TEMPLATE = """
planes {{
  id: 1
  name: "/host:CPU"
  lines {{
    id: 1
    name: "MainThread"
    events {{
      metadata_id: 1
      offset_ps: 0
      duration_ps: 2000000
    }}
  }}
  event_metadata {{ key: 1 value {{ id: 1 name: "TrainStep" }} }}
}}
planes {{
  id: 2
  name: "/device:TPU:0"
  stats {{ metadata_id: 1 int64_value: 0 }}
  stats {{ metadata_id: 2 str_value: "{device_type}" }}
  lines {{
    id: 1
    name: "XLA Ops"
    events {{
      metadata_id: 10
      offset_ps: 1000
      duration_ps: 1000000000
    }}
  }}
  lines {{
    id: 2
    name: "counters_test_matmul"
    events {{
      metadata_id: 101
      offset_ps: 1000
      duration_ps: 1000000000
      stats {{ metadata_id: 3 uint64_value: 3257466888 }}
      stats {{ metadata_id: 4 uint64_value: 1750000 }}
      stats {{ metadata_id: 5 str_value: "TC unprivileged cycles" }}
      stats {{ metadata_id: 6 str_value: "TC" }}
    }}
    events {{
      metadata_id: 102
      offset_ps: 1000
      duration_ps: 1000000000
      stats {{ metadata_id: 3 uint64_value: 3257467408 }}
      stats {{ metadata_id: 4 uint64_value: 875000 }}
      stats {{ metadata_id: 5 str_value: "MXU 1-core busy cycles" }}
      stats {{ metadata_id: 6 str_value: "MXU TC" }}
    }}
    events {{
      metadata_id: 103
      offset_ps: 1000
      duration_ps: 1000000000
      stats {{ metadata_id: 3 uint64_value: 3257467352 }}
      stats {{ metadata_id: 4 uint64_value: 400000 }}
      stats {{ metadata_id: 5 str_value: "MXU 0 BF16 LMR" }}
      stats {{ metadata_id: 6 str_value: "MXU TC" }}
    }}
    events {{
      metadata_id: 104
      offset_ps: 1000
      duration_ps: 1000000000
      stats {{ metadata_id: 3 uint64_value: 3257467136 }}
      stats {{ metadata_id: 4 uint64_value: 250000 }}
      stats {{ metadata_id: 5 str_value: "Vector ALU 0 ops" }}
      stats {{ metadata_id: 6 str_value: "VPU TC" }}
    }}
    events {{
      metadata_id: 105
      offset_ps: 1000
      duration_ps: 1000000000
      stats {{ metadata_id: 3 uint64_value: 3257466968 }}
      stats {{ metadata_id: 4 uint64_value: 100000 }}
      stats {{ metadata_id: 5 str_value: "Scalar ALU 0 ops" }}
      stats {{ metadata_id: 6 str_value: "Scalar TC" }}
    }}
    events {{
      metadata_id: 106
      offset_ps: 1000
      duration_ps: 1000000000
      stats {{ metadata_id: 3 uint64_value: 3257467536 }}
      stats {{ metadata_id: 4 uint64_value: 0 }}
      stats {{ metadata_id: 5 str_value: "XLU 0 busy zero test" }}
      stats {{ metadata_id: 6 str_value: "XLU TC" }}
    }}
  }}
  event_metadata {{ key: 10 value {{ id: 10 name: "test_matmul" }} }}
  event_metadata {{ key: 101 value {{ id: 101 name: "tcs_count_cycles" }} }}
  event_metadata {{ key: 102 value {{ id: 102 name: "mxu_busy_1" }} }}
  event_metadata {{
    key: 103
    value {{ id: 103 name: "matmul_lmr_bf16_mxu_0" }}
  }}
  event_metadata {{ key: 104 value {{ id: 104 name: "vector_alu_0" }} }}
  event_metadata {{ key: 105 value {{ id: 105 name: "scalar_alu_0" }} }}
  event_metadata {{ key: 106 value {{ id: 106 name: "xlu_busy_0" }} }}
  stat_metadata {{ key: 1 value {{ id: 1 name: "device_id" }} }}
  stat_metadata {{ key: 2 value {{ id: 2 name: "device_type_string" }} }}
  stat_metadata {{ key: 3 value {{ id: 3 name: "performance_counter_id" }} }}
  stat_metadata {{ key: 4 value {{ id: 4 name: "counter_value" }} }}
  stat_metadata {{
    key: 5
    value {{ id: 5 name: "performance_counter_description" }}
  }}
  stat_metadata {{ key: 6 value {{ id: 6 name: "performance_counter_sets" }} }}
}}
"""

_EMPTY_MEMORY_XSPACE_TEXTPROTO = """
planes {
  id: 1
  name: "/device:TPU:0"
  lines {
    id: 1
    name: "XLA Ops"
    events { metadata_id: 1 offset_ps: 1000 duration_ps: 5000 }
  }
  event_metadata { key: 1 value { id: 1 name: "noop" } }
  stat_metadata { key: 1 value { id: 1 name: "device_id" } }
  stat_metadata { key: 2 value { id: 2 name: "device_type_string" } }
  stats { metadata_id: 1 int64_value: 0 }
  stats { metadata_id: 2 str_value: "TPU v6 Lite" }
}
planes {
  id: 2
  name: "/host:CPU"
  lines {
    id: 1
    name: "MainThread"
    events { metadata_id: 1 offset_ps: 0 duration_ps: 5000 }
  }
  event_metadata { key: 1 value { id: 1 name: "TrainStep" } }
}
"""

_PERF_COUNTERS_XSPACE_TEXTPROTO = """
planes {
  id: 1
  name: "/device:TPU:0"
  lines {
    id: 1
    name: "XLA Ops"
    events { metadata_id: 1 offset_ps: 1000 duration_ps: 5000 }
  }
  lines {
    id: 2
    name: "_counters_"
    events {
      metadata_id: 2
      offset_ps: 1000
      stats { metadata_id: 3 double_value: 42.5 }
    }
    events {
      metadata_id: 2
      offset_ps: 3000
      stats { metadata_id: 3 double_value: 43.0 }
    }
  }
  event_metadata { key: 1 value { id: 1 name: "noop" } }
  event_metadata { key: 2 value { id: 2 name: "Power Meter(W)" } }
  stat_metadata { key: 1 value { id: 1 name: "device_id" } }
  stat_metadata { key: 2 value { id: 2 name: "device_type_string" } }
  stat_metadata { key: 3 value { id: 3 name: "power" } }
  stats { metadata_id: 1 int64_value: 0 }
  stats { metadata_id: 2 str_value: "TPU v6 Lite" }
}
planes {
  id: 2
  name: "/host:CPU"
  lines {
    id: 1
    name: "MainThread"
    events { metadata_id: 1 offset_ps: 0 duration_ps: 5000 }
  }
  event_metadata { key: 1 value { id: 1 name: "TrainStep" } }
}
"""

_DCN_COLLECTIVE_INFO_DESCRIPTOR_TEXTPROTO = """
name: "dcn_collective_info.proto"
package: "tensorflow.profiler"
syntax: "proto3"
message_type {
  name: "DcnCollectiveInfoProto"
  field {
    name: "transfer_type"
    number: 1
    label: LABEL_OPTIONAL
    type: TYPE_INT32
  }
  field {
    name: "endpoint_groups"
    number: 2
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".tensorflow.profiler.DcnCollectiveInfoProto.EndpointGroup"
  }
  nested_type {
    name: "Endpoint"
    field { name: "slice_id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT32 }
    field { name: "device_id" number: 2 label: LABEL_OPTIONAL type: TYPE_INT32 }
  }
  nested_type {
    name: "EndpointGroup"
    field {
      name: "endpoints"
      number: 1
      label: LABEL_REPEATED
      type: TYPE_MESSAGE
      type_name: ".tensorflow.profiler.DcnCollectiveInfoProto.Endpoint"
    }
  }
}
"""

_DEFAULT_DCN_COLLECTIVE_INFO_TEXTPROTO = """
transfer_type: 5
endpoint_groups {
  endpoints { slice_id: 0 device_id: 0 }
  endpoints { slice_id: 1 device_id: 0 }
  endpoints { slice_id: 2 device_id: 0 }
  endpoints { slice_id: 3 device_id: 0 }
}
"""

_MINIMAL_HLO_FILE_DESCRIPTOR_TEXTPROTO = """
name: "minimal_hlo.proto"
package: "xla"
syntax: "proto3"
message_type {
  name: "LayoutProto"
  field {
    name: "minor_to_major"
    number: 1
    label: LABEL_REPEATED
    type: TYPE_INT64
  }
}
message_type {
  name: "ShapeProto"
  field {
    name: "element_type"
    number: 2
    label: LABEL_OPTIONAL
    type: TYPE_INT32
  }
  field {
    name: "dimensions"
    number: 3
    label: LABEL_REPEATED
    type: TYPE_INT64
  }
  field {
    name: "tuple_shapes"
    number: 4
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".xla.ShapeProto"
  }
  field {
    name: "layout"
    number: 5
    label: LABEL_OPTIONAL
    type: TYPE_MESSAGE
    type_name: ".xla.LayoutProto"
  }
}
message_type {
  name: "ProgramShapeProto"
  field {
    name: "parameters"
    number: 1
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".xla.ShapeProto"
  }
  field {
    name: "result"
    number: 2
    label: LABEL_OPTIONAL
    type: TYPE_MESSAGE
    type_name: ".xla.ShapeProto"
  }
  field {
    name: "parameter_names"
    number: 3
    label: LABEL_REPEATED
    type: TYPE_STRING
  }
}
message_type {
  name: "FrontendAttributes"
  field {
    name: "map"
    number: 1
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".xla.FrontendAttributes.MapEntry"
  }
  nested_type {
    name: "MapEntry"
    field { name: "key" number: 1 label: LABEL_OPTIONAL type: TYPE_STRING }
    field { name: "value" number: 2 label: LABEL_OPTIONAL type: TYPE_STRING }
    options { map_entry: true }
  }
}
message_type {
  name: "HloInstructionProto"
  field { name: "name" number: 1 label: LABEL_OPTIONAL type: TYPE_STRING }
  field { name: "opcode" number: 2 label: LABEL_OPTIONAL type: TYPE_STRING }
  field {
    name: "shape"
    number: 3
    label: LABEL_OPTIONAL
    type: TYPE_MESSAGE
    type_name: ".xla.ShapeProto"
  }
  field {
    name: "parameter_number"
    number: 9
    label: LABEL_OPTIONAL
    type: TYPE_INT64
  }
  field {
    name: "channel_id"
    number: 26
    label: LABEL_OPTIONAL
    type: TYPE_INT64
  }
  field { name: "id" number: 35 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field {
    name: "operand_ids"
    number: 36
    label: LABEL_REPEATED
    type: TYPE_INT64
  }
  field {
    name: "is_host_transfer"
    number: 47
    label: LABEL_OPTIONAL
    type: TYPE_BOOL
  }
  field {
    name: "frontend_attributes"
    number: 68
    label: LABEL_OPTIONAL
    type: TYPE_MESSAGE
    type_name: ".xla.FrontendAttributes"
  }
}
message_type {
  name: "HloComputationProto"
  field { name: "name" number: 1 label: LABEL_OPTIONAL type: TYPE_STRING }
  field {
    name: "instructions"
    number: 2
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".xla.HloInstructionProto"
  }
  field {
    name: "program_shape"
    number: 4
    label: LABEL_OPTIONAL
    type: TYPE_MESSAGE
    type_name: ".xla.ProgramShapeProto"
  }
  field { name: "id" number: 5 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field { name: "root_id" number: 6 label: LABEL_OPTIONAL type: TYPE_INT64 }
}
message_type {
  name: "HloModuleProto"
  field { name: "name" number: 1 label: LABEL_OPTIONAL type: TYPE_STRING }
  field {
    name: "entry_computation_name"
    number: 2
    label: LABEL_OPTIONAL
    type: TYPE_STRING
  }
  field {
    name: "computations"
    number: 3
    label: LABEL_REPEATED
    type: TYPE_MESSAGE
    type_name: ".xla.HloComputationProto"
  }
  field {
    name: "host_program_shape"
    number: 4
    label: LABEL_OPTIONAL
    type: TYPE_MESSAGE
    type_name: ".xla.ProgramShapeProto"
  }
  field { name: "id" number: 5 label: LABEL_OPTIONAL type: TYPE_INT64 }
  field {
    name: "entry_computation_id"
    number: 6
    label: LABEL_OPTIONAL
    type: TYPE_INT64
  }
}
message_type {
  name: "HloProto"
  field {
    name: "hlo_module"
    number: 1
    label: LABEL_OPTIONAL
    type: TYPE_MESSAGE
    type_name: ".xla.HloModuleProto"
  }
}
"""

_MEGASCALE_HLO_TEXTPROTO = """
hlo_module {
  name: "megascale_dcn_module"
  entry_computation_name: "main"
  entry_computation_id: 1
  id: 9001
  host_program_shape {
    parameters {
      element_type: 11
      dimensions: 1024
      layout { minor_to_major: 0 }
    }
    parameter_names: "p0"
    result {
      element_type: 13
      tuple_shapes {
        element_type: 11
        dimensions: 1024
        layout { minor_to_major: 0 }
      }
      tuple_shapes { element_type: 17 }
    }
  }
  computations {
    name: "main"
    id: 1
    root_id: 6
    program_shape {
      parameters {
        element_type: 11
        dimensions: 1024
        layout { minor_to_major: 0 }
      }
      parameter_names: "p0"
      result {
        element_type: 13
        tuple_shapes {
          element_type: 11
          dimensions: 1024
          layout { minor_to_major: 0 }
        }
        tuple_shapes { element_type: 17 }
      }
    }
    instructions {
      id: 1
      name: "p0"
      opcode: "parameter"
      parameter_number: 0
      shape {
        element_type: 11
        dimensions: 1024
        layout { minor_to_major: 0 }
      }
    }
    instructions {
      id: 2
      name: "tok0"
      opcode: "after-all"
      shape { element_type: 17 }
    }
    instructions {
      id: 3
      name: "send.1"
      opcode: "send"
      operand_ids: 1
      operand_ids: 2
      channel_id: 1
      is_host_transfer: true
      shape {
        element_type: 13
        tuple_shapes {
          element_type: 11
          dimensions: 1024
          layout { minor_to_major: 0 }
        }
        tuple_shapes { element_type: 8 layout {} }
        tuple_shapes { element_type: 17 }
      }
      frontend_attributes {
        map { key: "_xla_host_transfer_rendezvous" value: "all_reduce_dcn_0" }
        map { key: "_xla_megascale_transfer_type" value: "ALL_REDUCE" }
      }
    }
    instructions {
      id: 4
      name: "send-done.1"
      opcode: "send-done"
      operand_ids: 3
      channel_id: 1
      is_host_transfer: true
      shape { element_type: 17 }
    }
    instructions {
      id: 5
      name: "recv.1"
      opcode: "recv"
      operand_ids: 4
      channel_id: 2
      is_host_transfer: true
      shape {
        element_type: 13
        tuple_shapes {
          element_type: 11
          dimensions: 1024
          layout { minor_to_major: 0 }
        }
        tuple_shapes { element_type: 8 layout {} }
        tuple_shapes { element_type: 17 }
      }
      frontend_attributes {
        map { key: "_xla_host_transfer_rendezvous" value: "all_reduce_dcn_0" }
      }
    }
    instructions {
      id: 6
      name: "recv-done.1"
      opcode: "recv-done"
      operand_ids: 5
      channel_id: 2
      is_host_transfer: true
      shape {
        element_type: 13
        tuple_shapes {
          element_type: 11
          dimensions: 1024
          layout { minor_to_major: 0 }
        }
        tuple_shapes { element_type: 17 }
      }
    }
  }
}
"""

_KERNEL_VIEWER_XSPACE_TEXTPROTO = """
planes {
  id: 1 name: "/host:CPU"
  lines {
    id: 1 name: "MainThread" timestamp_ns: 1000
    events { metadata_id: 1 offset_ps: 0 duration_ps: 2000000 }
  }
  event_metadata { key: 1 value { id: 1 name: "TrainStep" } }
}
planes {
  id: 2 name: "/device:TPU:0"
  lines {
    id: 1 name: "XLA Modules" timestamp_ns: 1000
    events { metadata_id: 1 offset_ps: 1000 duration_ps: 1000000 }
    events { metadata_id: 2 offset_ps: 1100000 duration_ps: 600000 }
  }
  lines {
    id: 2 name: "XLA Ops" timestamp_ns: 1000
    events { metadata_id: 3 offset_ps: 2000 duration_ps: 600000 }
    events { metadata_id: 4 offset_ps: 650000 duration_ps: 300000 }
    events { metadata_id: 5 offset_ps: 1150000 duration_ps: 500000 }
  }
  event_metadata { key: 1 value { id: 1 name: "jit_train_step(101)" } }
  event_metadata { key: 2 value { id: 2 name: "jit_eval_step(102)" } }
  event_metadata { key: 3 value { id: 3 name: "flash_attention_fwd" } }
  event_metadata { key: 4 value { id: 4 name: "layernorm_fusion.1" } }
  event_metadata { key: 5 value { id: 5 name: "ragged_dot_kernel" } }
  stat_metadata { key: 1 value { id: 1 name: "device_id" } }
  stat_metadata { key: 2 value { id: 2 name: "device_type_string" } }
  stats { metadata_id: 1 int64_value: 0 }
  stats { metadata_id: 2 str_value: "TPU v6 Lite" }
}
"""

SYNTHESIZED_RUNS: frozenset[str] = frozenset({
    "empty-memory",
    "gpu-training",
    "kernel-viewer",
    "megascale-1host",
    "megascale-2host",
    "multi-host",
    "perf-utilization",
    "perf-v4",
    "tpu-serving",
})


@functools.cache
def _build_proto_parser(
    descriptor_textproto: str, message_name: str
) -> tuple[Any, Any]:
  """Builds and caches a runtime protobuf message class for `message_name`.

  Args:
    descriptor_textproto: Text-format `FileDescriptorProto` schema.
    message_name: Fully-qualified protobuf message name to look up.

  Returns:
    Tuple of `(message_class, text_format_module)`.
  """
  descriptor_pb2 = importlib.import_module("google.protobuf.descriptor_pb2")
  descriptor_pool = importlib.import_module("google.protobuf.descriptor_pool")
  message_factory = importlib.import_module("google.protobuf.message_factory")
  text_format = importlib.import_module("google.protobuf.text_format")
  pool = descriptor_pool.DescriptorPool()
  pool.Add(
      text_format.Parse(
          descriptor_textproto, descriptor_pb2.FileDescriptorProto()
      )
  )
  msg_cls = message_factory.GetMessageClass(
      pool.FindMessageTypeByName(message_name)
  )
  return msg_cls, text_format


def _build_xspace_parser() -> tuple[Any, Any]:
  """Builds a runtime protobuf parser for `tensorflow.profiler.XSpace`.

  Returns:
    Tuple of `(xspace_class, text_format_module)`.
  """
  return _build_proto_parser(
      _XPLANE_FILE_DESCRIPTOR_TEXTPROTO, "tensorflow.profiler.XSpace"
  )


def _write_xspace_textproto(path: pathlib.Path, textproto: str) -> None:
  """Serializes `textproto` as an `XSpace` binary proto to `path`.

  Args:
    path: Destination `.xplane.pb` file path.
    textproto: Text-format `XSpace` proto payload.
  """
  xspace_cls, text_format = _build_xspace_parser()
  msg = text_format.Parse(textproto, xspace_cls())
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(msg.SerializeToString())


def write_inference_serving_trace(path: pathlib.Path) -> None:
  """Writes a minimal TPU inference serving `.xplane.pb` trace to `path`.

  Args:
    path: Destination `.xplane.pb` file path.
  """
  _write_xspace_textproto(path, _INFERENCE_SERVING_XSPACE_TEXTPROTO)


def write_perf_utilization_trace(
    path: pathlib.Path, device_type: str = "TPU v6 Lite"
) -> None:
  """Writes a TPU performance-counter and utilization trace to `path`.

  Args:
    path: Destination `.xplane.pb` file path.
    device_type: Target TPU device string recorded on the device plane.
  """
  _write_xspace_textproto(
      path, _PERF_UTILIZATION_XSPACE_TEMPLATE.format(device_type=device_type)
  )


def write_empty_memory_trace(path: pathlib.Path) -> None:
  """Writes a minimal TPU trace with zero host memory allocators to `path`.

  Args:
    path: Destination `.xplane.pb` file path.
  """
  _write_xspace_textproto(path, _EMPTY_MEMORY_XSPACE_TEXTPROTO)


def write_perf_counters_trace(path: pathlib.Path) -> None:
  """Writes a minimal TPU trace with performance counter samples to `path`.

  Args:
    path: Destination `.xplane.pb` file path.
  """
  _write_xspace_textproto(path, _PERF_COUNTERS_XSPACE_TEXTPROTO)


@functools.cache
def _serialize_megascale_hlo_and_dcn_info() -> tuple[bytes, bytes]:
  """Serializes the cached `HloProto` and `DcnCollectiveInfoProto` payloads.

  Returns:
    Tuple of serialized `(hlo_proto_bytes, dcn_collective_info_bytes)`.
  """
  hlo_cls, text_format = _build_proto_parser(
      _MINIMAL_HLO_FILE_DESCRIPTOR_TEXTPROTO, "xla.HloProto"
  )
  dcn_info_cls, _ = _build_proto_parser(
      _DCN_COLLECTIVE_INFO_DESCRIPTOR_TEXTPROTO,
      "tensorflow.profiler.DcnCollectiveInfoProto",
  )
  hlo_bytes = text_format.Parse(
      _MEGASCALE_HLO_TEXTPROTO, hlo_cls()
  ).SerializeToString()
  dcn_info_bytes = text_format.Parse(
      _DEFAULT_DCN_COLLECTIVE_INFO_TEXTPROTO, dcn_info_cls()
  ).SerializeToString()
  return hlo_bytes, dcn_info_bytes


def _get_or_create_stat_metadata_id(plane: Any, stat_name: str) -> int:
  """Returns the stat metadata ID for `stat_name`, creating one if absent.

  Args:
    plane: Mutable `XPlane` protobuf object.
    stat_name: Metadata entry name to find or add.

  Returns:
    Integer stat metadata ID on `plane`.
  """
  for stat_id, meta in plane.stat_metadata.items():
    if meta.name == stat_name:
      return stat_id
  next_id = max(plane.stat_metadata.keys(), default=0) + 1
  meta = plane.stat_metadata[next_id]
  meta.id = next_id
  meta.name = stat_name
  return next_id


def _get_or_create_line(
    plane: Any, line_name: str, timestamp_ns: int | None = None
) -> Any:
  """Gets or creates an `XLine` named `line_name` on `plane`.

  Args:
    plane: Mutable `XPlane` protobuf object.
    line_name: Name of the line to locate or create.
    timestamp_ns: Optional start timestamp in nanoseconds. When omitted (`None`)
      and `line_name` is created, inherits the earliest non-zero sibling line
      timestamp on `plane` (or `1000` when `plane` has no timestamped lines).

  Returns:
    Existing or newly created `XLine` message.
  """
  for line in plane.lines:
    if line.name == line_name:
      return line
  next_id = max((line.id for line in plane.lines), default=0) + 1
  if timestamp_ns is None:
    timestamp_ns = min(
        (line.timestamp_ns for line in plane.lines if line.timestamp_ns),
        default=1000,
    )
  return plane.lines.add(id=next_id, name=line_name, timestamp_ns=timestamp_ns)


def write_megascale_trace(
    path: pathlib.Path, base_trace_path: pathlib.Path | None = None
) -> None:
  """Writes an `.xplane.pb` with MegaScale DCN ops and HloProto.

  Args:
    path: Destination `.xplane.pb` file path.
    base_trace_path: Optional base `.xplane.pb` trace to augment. When `None`
      or not an existing file, starts from the built-in TPU serving fixture.
  """
  xspace_cls, text_format = _build_xspace_parser()
  if base_trace_path is not None and base_trace_path.is_file():
    mega_space = xspace_cls.FromString(base_trace_path.read_bytes())
  else:
    mega_space = text_format.Parse(
        _INFERENCE_SERVING_XSPACE_TEXTPROTO, xspace_cls()
    )

  cpu_plane = next(
      (p for p in mega_space.planes if p.name == "/host:CPU"), None
  )
  if cpu_plane is None:
    next_plane_id = max((p.id for p in mega_space.planes), default=0) + 1
    cpu_plane = mega_space.planes.add(id=next_plane_id, name="/host:CPU")

  tpu_planes = [
      p for p in mega_space.planes if p.name.startswith("/device:TPU:")
  ]
  if not tpu_planes:
    next_plane_id = max((p.id for p in mega_space.planes), default=0) + 1
    tpu_plane = mega_space.planes.add(id=next_plane_id, name="/device:TPU:0")
    dev_id_stat = _get_or_create_stat_metadata_id(tpu_plane, "device_id")
    dev_type_stat = _get_or_create_stat_metadata_id(
        tpu_plane, "device_type_string"
    )
    tpu_plane.stats.add(metadata_id=dev_id_stat, int64_value=0)
    tpu_plane.stats.add(metadata_id=dev_type_stat, str_value="TPU v4")
    tpu_planes = [tpu_plane]

  for plane in [cpu_plane, *tpu_planes]:
    mega_em_id = max(plane.event_metadata.keys(), default=999998) + 1
    em = plane.event_metadata[mega_em_id]
    em.id = mega_em_id
    em.name = "MegaScale:send_dcn"
    mega_line = _get_or_create_line(plane, "MegaScale")
    mega_line.events.add(
        metadata_id=mega_em_id, offset_ps=1000, duration_ps=50000
    )

  hlo_bytes, dcn_info_bytes = _serialize_megascale_hlo_and_dcn_info()
  meta_plane = next(
      (p for p in mega_space.planes if p.name == "/host:metadata"), None
  )
  if meta_plane is None:
    next_plane_id = max((p.id for p in mega_space.planes), default=0) + 1
    meta_plane = mega_space.planes.add(id=next_plane_id, name="/host:metadata")
  hlo_stat_id = _get_or_create_stat_metadata_id(meta_plane, "Hlo Proto")
  prog_stat_id = _get_or_create_stat_metadata_id(meta_plane, "program_id")
  hlo_em_id = max(meta_plane.event_metadata.keys(), default=9000) + 1
  hlo_em = meta_plane.event_metadata[hlo_em_id]
  hlo_em.id = hlo_em_id
  hlo_em.name = "megascale_dcn_module(9001)"
  del hlo_em.stats[:]
  hlo_em.stats.add(metadata_id=hlo_stat_id, bytes_value=hlo_bytes)
  hlo_em.stats.add(metadata_id=prog_stat_id, int64_value=9001)

  tpu0 = next(
      (p for p in tpu_planes if p.name == "/device:TPU:0"), tpu_planes[0]
  )
  cat_stat_id = _get_or_create_stat_metadata_id(tpu0, "hlo_category")
  dcn_stat_id = _get_or_create_stat_metadata_id(tpu0, "dcn_collective_info")
  mod_line = _get_or_create_line(tpu0, "XLA Modules")
  ops_line = _get_or_create_line(tpu0, "XLA Ops")
  max_end_ps = 0
  for ln in (mod_line, ops_line):
    for ev in ln.events:
      max_end_ps = max(max_end_ps, ev.offset_ps + ev.duration_ps)
  base_ps = max_end_ps + 10_000_000

  next_em_id = max(tpu0.event_metadata.keys(), default=1000) + 1
  mod_em = tpu0.event_metadata[next_em_id]
  mod_em.id = next_em_id
  mod_em.name = "megascale_dcn_module(9001)"
  mod_line.events.add(
      metadata_id=next_em_id, offset_ps=base_ps, duration_ps=20_000_000
  )

  dcn_ops = (
      ("send.1", "host send", 2_000_000, 2_000_000, dcn_info_bytes),
      ("send-done.1", "host send", 4_000_000, 1_000_000, b""),
      ("recv.1", "host recv", 8_000_000, 1_000_000, b""),
      ("recv-done.1", "host recv", 9_000_000, 3_000_000, b""),
  )
  for idx, (op_name, category, rel_start, dur, info_payload) in enumerate(
      dcn_ops, start=1
  ):
    em_id = next_em_id + idx
    op_em = tpu0.event_metadata[em_id]
    op_em.id = em_id
    op_em.name = op_name
    op_em.display_name = op_name
    op_em.stats.add(metadata_id=cat_stat_id, str_value=category)
    if info_payload:
      op_em.stats.add(metadata_id=dcn_stat_id, bytes_value=info_payload)
    ops_line.events.add(
        metadata_id=em_id, offset_ps=base_ps + rel_start, duration_ps=dur
    )

  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(mega_space.SerializeToString())


def write_kernel_viewer_trace(path: pathlib.Path) -> None:
  """Writes a compact TPU `.xplane.pb` trace for Kernel Viewer fixtures.

  Args:
    path: Destination `.xplane.pb` file path.
  """
  xspace_cls, text_format = _build_xspace_parser()
  kernel_space = text_format.Parse(
      _KERNEL_VIEWER_XSPACE_TEXTPROTO, xspace_cls()
  )
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(kernel_space.SerializeToString())


_CONTAINER_GPU_TRACE = pathlib.Path(
    "/tmp/convert_test_xplanes/gpu_training_2.xplane.pb"
)


def link_or_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
  """Hard-links `src` to `dst`, falling back to copying on `OSError`.

  Prefers hard links so `realpath()` stays inside the staged directory
  (satisfying the worker server's allowed-root check), falling back to
  `shutil.copy2` across filesystems (`EXDEV`) or under container hardlink
  restrictions.

  Args:
    src: Resolved source file path.
    dst: Destination file path inside the staged directory.
  """
  try:
    os.link(src, dst)
  except OSError:
    shutil.copy2(src, dst)


def stage_synthesized_runs(
    staged_dir: pathlib.Path, repo_root: pathlib.Path | None = None
) -> None:
  """Populates multi-tool and edge-case runs inside a writable `staged_dir`.

  Args:
    staged_dir: Writable profile logdir directory to populate.
    repo_root: Optional repository root for locating `gpu_training_2.xplane.pb`.
      When `None`, only `/tmp/convert_test_xplanes` is checked for GPU traces.
  """
  base_tpu_trace = next(
      iter(
          sorted(staged_dir.glob("tpu[-_]training/*.xplane.pb"))
          or [
              p
              for p in sorted(staged_dir.glob("*/*.xplane.pb"))
              if p.parent.name != "gpu-training"
          ]
      ),
      None,
  )

  gpu_candidates: list[pathlib.Path] = [_CONTAINER_GPU_TRACE]
  if repo_root is not None:
    gpu_candidates.append(
        repo_root / "convert" / "test_xplanes" / "gpu_training_2.xplane.pb"
    )
    gpu_candidates.append(
        repo_root
        / "xprof"
        / "convert"
        / "test_xplanes"
        / "gpu_training_2.xplane.pb"
    )
  for gpu_trace in gpu_candidates:
    if gpu_trace.is_file() and not (staged_dir / "gpu-training").exists():
      (staged_dir / "gpu-training").mkdir(parents=True, exist_ok=True)
      dst_gpu = staged_dir / "gpu-training" / "gpu-node-1.xplane.pb"
      link_or_copy(gpu_trace.resolve(), dst_gpu)
      break

  if not (staged_dir / "tpu-serving").exists():
    write_inference_serving_trace(
        staged_dir / "tpu-serving" / "serving-node-1.xplane.pb"
    )

  if base_tpu_trace is not None and not (staged_dir / "multi-host").exists():
    mh_dir = staged_dir / "multi-host"
    mh_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base_tpu_trace, mh_dir / "worker-0.xplane.pb")
    shutil.copy2(base_tpu_trace, mh_dir / "worker-1.xplane.pb")

  if not (staged_dir / "perf-utilization").exists():
    write_perf_utilization_trace(
        staged_dir / "perf-utilization" / "perf-node-1.xplane.pb",
        device_type="TPU v6 Lite",
    )
  if not (staged_dir / "perf-v4").exists():
    write_perf_utilization_trace(
        staged_dir / "perf-v4" / "perf-v4-node-1.xplane.pb",
        device_type="TPU v4",
    )
  if not (staged_dir / "megascale-1host").exists():
    write_megascale_trace(
        staged_dir / "megascale-1host" / "mega-node-0.xplane.pb",
        base_tpu_trace,
    )
  if not (staged_dir / "megascale-2host").exists():
    write_megascale_trace(
        staged_dir / "megascale-2host" / "mega-node-0.xplane.pb",
        base_tpu_trace,
    )
    shutil.copy2(
        staged_dir / "megascale-2host" / "mega-node-0.xplane.pb",
        staged_dir / "megascale-2host" / "mega-node-1.xplane.pb",
    )
  if not (staged_dir / "empty-memory").exists():
    write_empty_memory_trace(
        staged_dir / "empty-memory" / "empty-mem-0.xplane.pb"
    )
  if not (staged_dir / "kernel-viewer").exists():
    write_kernel_viewer_trace(
        staged_dir / "kernel-viewer" / "kernel-node-0.xplane.pb"
    )


def resolve_server_logdir(profile_logdir: str) -> str:
  """Returns the TensorBoard root logdir for a `.../plugins/profile` path.

  Args:
    profile_logdir: Profile plugin directory or standalone run directory.

  Returns:
    Parent root logdir when `profile_logdir` ends in `plugins/profile`,
    otherwise `profile_logdir` unchanged.
  """
  path = pathlib.Path(profile_logdir)
  if path.parts[-2:] == ("plugins", "profile"):
    return str(path.parent.parent)
  return profile_logdir


def fetch_plugin_json(url: str, *, timeout: float) -> Any:
  """Fetches `url` and parses its JSON body, decompressing gzip if needed.

  Args:
    url: Full HTTP URL returning a JSON payload.
    timeout: Socket timeout in seconds passed to `urllib.request.urlopen`.

  Returns:
    The parsed JSON payload, or `None` when the HTTP status is not 200 OK.
  """
  with urllib.request.urlopen(url, timeout=timeout) as resp:
    if resp.status != http.HTTPStatus.OK:
      return None
    payload = resp.read()
    content_encoding = (
        resp.headers.get("Content-Encoding", "") if resp.headers else ""
    )
    if payload.startswith(b"\x1f\x8b") or content_encoding.lower() == "gzip":
      payload = gzip.decompress(payload)
    return json.loads(payload.decode("utf-8"))


def is_server_ready(
    url: str,
    expected_runs: set[str] | None = None,
    profile_logdir: str | None = None,
) -> bool:
  """Polls the HTTP server until its profile plugin responds with runs.

  Args:
    url: Base HTTP URL of the XProf server.
    expected_runs: Optional run names to check in `/runs`. When `None` or empty,
      checks only that the root URL responds with status below 500.
    profile_logdir: Optional profile logdir passed via `run_path` when polling a
      flat directory (`None` or `.../plugins/profile` omits `run_path`).

  Returns:
    True once the server responds and at least one of `expected_runs` (if
    given) is present.
  """
  try:
    if expected_runs:
      runs_url = f"{url.rstrip('/')}/data/plugin/profile/runs"
      if (
          profile_logdir
          and pathlib.Path(profile_logdir).parts[-2:] != ("plugins", "profile")
      ):
        query = urllib.parse.urlencode({"run_path": profile_logdir})
        runs_url = f"{runs_url}?{query}"
      runs = fetch_plugin_json(runs_url, timeout=0.5)
      return isinstance(runs, list) and bool(expected_runs.intersection(runs))
    with urllib.request.urlopen(url, timeout=0.5) as resp:
      return resp.status < http.HTTPStatus.INTERNAL_SERVER_ERROR
  except urllib.error.HTTPError as e:
    return (
        not expected_runs
        and e.code < http.HTTPStatus.INTERNAL_SERVER_ERROR
    )
  except (urllib.error.URLError, OSError, ValueError, zlib.error):
    return False


def server_exposes_tool(
    server_url: str,
    run: str,
    session_path: str,
    tool: str,
) -> bool:
  """Returns whether `server_url` advertises `tool` for `run`."""
  query = urllib.parse.urlencode({
      "run": run,
      "session_path": pathlib.Path(session_path).as_posix(),
  })
  url = f"{server_url.rstrip('/')}/data/plugin/profile/run_tools?{query}"
  payload = fetch_plugin_json(url, timeout=_RUN_TOOLS_TIMEOUT_SECONDS)
  return isinstance(payload, list) and tool in payload


def browser_has_webgpu(page: sync_api.Page, server_url: str) -> bool:
  """Probes whether the browser context exposes a usable WebGPU adapter."""
  probe_url = f"{server_url.rstrip('/')}/data/plugin/profile/runs"
  page.goto(probe_url)
  sync_api.expect(page).to_have_url(probe_url)
  return bool(
      page.evaluate("async () => !!(await navigator.gpu?.requestAdapter())")
  )


def resolve_artifacts_dir(
    env: Mapping[str, str] | None = None,
) -> str | None:
  """Resolves the output directory for Playwright failure diagnostic artifacts.

  Args:
    env: Environment mapping to inspect (`None` defaults to `os.environ`).

  Returns:
    Resolved directory path string, or `None` when no artifact env var is set.
  """
  environ = os.environ if env is None else env
  if out_dir := environ.get("XPROF_UI_ARTIFACTS_DIR"):
    return out_dir
  if undeclared_dir := environ.get("TEST_UNDECLARED_OUTPUTS_DIR"):
    return undeclared_dir
  if kokoro_dir := environ.get("KOKORO_ARTIFACTS_DIR"):
    return os.path.join(kokoro_dir, "ui_failure_artifacts")
  return None


def ensure_inference_serving_run(
    logdir: str, fallback_dir: pathlib.Path
) -> pathlib.Path:
  """Returns the staged `tpu-serving` run path or writes one in `fallback_dir`.

  Args:
    logdir: Primary profile logdir to check for an existing `tpu-serving` run.
    fallback_dir: Writable directory used if `tpu-serving` is absent.

  Returns:
    Path to the ready `tpu-serving` directory.
  """
  staged_dir = pathlib.Path(logdir) / "tpu-serving"
  if staged_dir.is_dir():
    return staged_dir
  serving_dir = fallback_dir / "tpu-serving"
  write_inference_serving_trace(serving_dir / "serving-node-1.xplane.pb")
  return serving_dir
