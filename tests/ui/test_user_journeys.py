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
"""Declarative User Journey State Machine Test Engine for OpenXLA XProf."""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import enum
import json
import os
import pathlib
import re
import urllib.parse

from playwright.sync_api import Browser
from playwright.sync_api import expect
from playwright.sync_api import Page
import pytest

from tests.ui.conftest import BrowserErrors
from tests.ui.invariants import KNOWN_UNWRAPPED_ROW_SELECTORS
from tests.ui.journey_capture import settled_tool_url_pattern
from tests.ui.sxs_diff_engine import is_empty_session_fixture
from tests.ui.sxs_diff_engine import make_run_resolver
from tests.ui.sxs_diff_engine import resolve_scenario_runs
from tests.ui.sxs_diff_engine import split_goto_target
from tests.ui.ui_helpers import add_trace_viewer_filter
from tests.ui.ui_helpers import assert_component_geometry
from tests.ui.ui_helpers import assert_healthy
from tests.ui.ui_helpers import browser_has_webgpu
from tests.ui.ui_helpers import brush_kernel_minimap
from tests.ui.ui_helpers import build_tool_url
from tests.ui.ui_helpers import BUILD_TOOL_URL_RESERVED_PARAMS
from tests.ui.ui_helpers import close_trace_viewer_dialog
from tests.ui.ui_helpers import control_kernel_viewer_tour
from tests.ui.ui_helpers import expand_op_profile_row
from tests.ui.ui_helpers import filter_table_rows
from tests.ui.ui_helpers import hover_kernel_event
from tests.ui.ui_helpers import NEW_NAV_TRUTHY_VALUES
from tests.ui.ui_helpers import open_empty_session
from tests.ui.ui_helpers import open_tool_with_new_nav
from tests.ui.ui_helpers import open_trace_viewer_settings_tab
from tests.ui.ui_helpers import open_trace_viewer_v2_dialog
from tests.ui.ui_helpers import plot_graph_node
from tests.ui.ui_helpers import probe_trace_viewer_v2_unavailable_reason
from tests.ui.ui_helpers import search_trace_viewer_events
from tests.ui.ui_helpers import select_category_filter
from tests.ui.ui_helpers import select_host
from tests.ui.ui_helpers import select_kernel_event
from tests.ui.ui_helpers import select_kernel_rail_item
from tests.ui.ui_helpers import select_memory_id
from tests.ui.ui_helpers import select_module
from tests.ui.ui_helpers import select_op_profile_group_by
from tests.ui.ui_helpers import select_session
from tests.ui.ui_helpers import select_trace_viewer_event
from tests.ui.ui_helpers import server_exposes_tool
from tests.ui.ui_helpers import sort_table_column
from tests.ui.ui_helpers import step_history
from tests.ui.ui_helpers import switch_tool
from tests.ui.ui_helpers import toggle_kernel_rail
from tests.ui.ui_helpers import toggle_new_nav_drawer
from tests.ui.ui_helpers import TRACE_VIEWER_SUPPRESS_ONBOARDING_JS
from tests.ui.ui_helpers import URL_SETTLE_TIMEOUT_MS
from tests.ui.ui_helpers import wait_for_kernel_trace_loaded


class ActionType(str, enum.Enum):
  """Permitted declarative state transition action types."""

  GOTO = "goto"
  OPEN_NEW_NAV = "open_new_nav"
  TOGGLE_NEW_NAV_DRAWER = "toggle_new_nav_drawer"
  OPEN_EMPTY_SESSION = "open_empty_session"
  SWITCH_TOOL = "switch_tool"
  SELECT_SESSION = "select_session"
  SELECT_HOST = "select_host"
  SELECT_MODULE = "select_module"
  SELECT_OP_PROFILE_GROUP_BY = "select_op_profile_group_by"
  EXPAND_OP_PROFILE_ROW = "expand_op_profile_row"
  PLOT_GRAPH_NODE = "plot_graph_node"
  SELECT_MEMORY_ID = "select_memory_id"
  SELECT_CATEGORY_FILTER = "select_category_filter"
  FILTER_TABLE_ROWS = "filter_table_rows"
  SORT_TABLE_COLUMN = "sort_table_column"
  SEARCH_TRACE_VIEWER = "search_trace_viewer"
  ADD_TRACE_VIEWER_FILTER = "add_trace_viewer_filter"
  SELECT_TRACE_VIEWER_EVENT = "select_trace_viewer_event"
  OPEN_TRACE_VIEWER_SETTINGS_TAB = "open_trace_viewer_settings_tab"
  OPEN_TRACE_VIEWER_V2_DIALOG = "open_trace_viewer_v2_dialog"
  CLOSE_TRACE_VIEWER_DIALOG = "close_trace_viewer_dialog"
  TOGGLE_KERNEL_RAIL = "toggle_kernel_rail"
  SELECT_KERNEL_RAIL_ITEM = "select_kernel_rail_item"
  BRUSH_KERNEL_MINIMAP = "brush_kernel_minimap"
  HOVER_KERNEL_EVENT = "hover_kernel_event"
  SELECT_KERNEL_EVENT = "select_kernel_event"
  CONTROL_KERNEL_VIEWER_TOUR = "control_kernel_viewer_tour"
  GO_BACK = "go_back"
  GO_FORWARD = "go_forward"


# Prefer `absolute()` over `resolve()` so Bazel runfiles keep their symlinked
# `journeys/` data dependency path; fall back to `resolve()` for installed
# wheels and plain pytest runs executed from the source tree.
def _default_catalog_dir() -> pathlib.Path:
  """Resolves the journeys catalog directory, preserving runfiles symlinks."""
  local_dir = pathlib.Path(__file__).absolute().parent / "journeys"
  if local_dir.is_dir():
    return local_dir
  return pathlib.Path(__file__).resolve().parent / "journeys"


DEFAULT_CATALOG_DIR = _default_catalog_dir()
DEFAULT_CATALOG_FILE = "diagnostic_journeys.json"
KERNEL_VIEWER_TOOL_NAMES = frozenset({"kernel_viewer", "Kernel Viewer"})
_DEFAULT_GOTO_TOOL = "overview_page"
_KERNEL_VIEWER_ACTIONS = frozenset({
    ActionType.TOGGLE_KERNEL_RAIL,
    ActionType.SELECT_KERNEL_RAIL_ITEM,
    ActionType.BRUSH_KERNEL_MINIMAP,
    ActionType.HOVER_KERNEL_EVENT,
    ActionType.SELECT_KERNEL_EVENT,
    ActionType.CONTROL_KERNEL_VIEWER_TOUR,
})
_DEFAULT_GOTO_TAG = "overview_page"
_RESERVED_TOOL_QUERY_PARAMS = (
    frozenset({"session_path", "run", "tag"}) | BUILD_TOOL_URL_RESERVED_PARAMS
)


@dataclasses.dataclass(frozen=True)
class JourneyStep:
  """Single state-transition step within a user journey."""

  action: ActionType
  target: str
  expected_selector: str
  expected_url_substring: str = ""


@dataclasses.dataclass(frozen=True)
class JourneyScenario:
  """Declarative definition of an end-to-end user diagnostic journey."""

  id: str
  fixture: str
  initial_tool: str
  steps: tuple[JourneyStep, ...]


_TRACE_VIEWER_V2_ACTIONS = frozenset({
    ActionType.SEARCH_TRACE_VIEWER,
    ActionType.SELECT_TRACE_VIEWER_EVENT,
    ActionType.OPEN_TRACE_VIEWER_SETTINGS_TAB,
    ActionType.OPEN_TRACE_VIEWER_V2_DIALOG,
    ActionType.CLOSE_TRACE_VIEWER_DIALOG,
})
_USE_TRACE_VIEWER_V2_PARAM_RE = re.compile(
    r"(?:^|[?&])use_trace_viewer_v2=true(?:$|[&#])", re.IGNORECASE
)


def _has_trace_viewer_v2_query_param(url_or_query: str) -> bool:
  """Returns whether a URL or query fragment enables Trace Viewer v2."""
  return bool(_USE_TRACE_VIEWER_V2_PARAM_RE.search(url_or_query))


def scenario_requires_trace_viewer_v2(scenario: JourneyScenario) -> bool:
  """Returns whether any step in `scenario` requires Trace Viewer v2."""
  for step in scenario.steps:
    if step.action in _TRACE_VIEWER_V2_ACTIONS:
      return True
    if step.action == ActionType.GOTO:
      _, _, query_string = step.target.partition("?")
      if _has_trace_viewer_v2_query_param(query_string):
        return True
    if _has_trace_viewer_v2_query_param(step.expected_url_substring):
      return True
  return False


def load_journey_scenarios(
    catalog_dir: pathlib.Path | None = None,
    filename: str = DEFAULT_CATALOG_FILE,
) -> list[JourneyScenario]:
  """Loads journey scenarios from the canonical JSON catalog file.

  Args:
    catalog_dir: Optional directory containing catalog files.
    filename: Name of the JSON catalog file.

  Returns:
    A list of validated JourneyScenario instances.

  Raises:
    FileNotFoundError: If the catalog file does not exist.
    ValueError: If the catalog is empty or malformed.
  """
  dir_path = catalog_dir or DEFAULT_CATALOG_DIR
  catalog_file = dir_path / os.environ.get("XPROF_JOURNEY_CATALOG", filename)

  if not catalog_file.is_file():
    raise FileNotFoundError(f"Journey catalog file not found: {catalog_file}")

  try:
    data = json.loads(catalog_file.read_text(encoding="utf-8"))
  except (json.JSONDecodeError, OSError) as err:
    raise ValueError(f"Failed to read catalog {catalog_file}: {err}") from err

  if not isinstance(data, list) or not data:
    raise ValueError(f"Catalog {catalog_file} must contain a non-empty list.")

  scenarios: list[JourneyScenario] = []
  for item in data:
    steps = tuple(
        JourneyStep(
            action=ActionType(step["action"]),
            target=step["target"],
            expected_selector=step["expected_selector"],
            expected_url_substring=step.get("expected_url_substring", ""),
        )
        for step in item.get("steps", [])
    )
    scenarios.append(
        JourneyScenario(
            id=item["id"],
            fixture=item["fixture"],
            initial_tool=item["initial_tool"],
            steps=steps,
        )
    )

  return scenarios


JOURNEY_SCENARIOS: list[JourneyScenario] = load_journey_scenarios()


def _resolve_run_name(logdir: str | None, run_name: str) -> str:
  """Maps a run name onto one in `logdir`, keeping it when none matches."""
  if logdir is None:
    return run_name
  try:
    return make_run_resolver(logdir)(run_name)
  except OSError:
    return run_name


def _split_goto_target(target: str) -> tuple[str, str]:
  """Splits a `goto` target (`run[/tool][?query]`) into `(run, tool)`."""
  run, tool, _ = split_goto_target(target)
  return run, (tool if tool is not None else _DEFAULT_GOTO_TOOL)


def kernel_viewer_runs(
    scenario: JourneyScenario,
    logdir: str | None = None,
) -> tuple[str, ...]:
  """Returns the deduplicated run names exercised with Static Kernel Viewer."""
  current_run = scenario.fixture
  current_tool = scenario.initial_tool
  runs: list[str] = []
  if current_tool in KERNEL_VIEWER_TOOL_NAMES:
    runs.append(current_run)
  for step in scenario.steps:
    match step.action:
      case ActionType.SELECT_SESSION:
        current_run = _resolve_run_name(logdir, step.target)
      case ActionType.SWITCH_TOOL | ActionType.GO_BACK | ActionType.GO_FORWARD:
        current_tool = step.target
      case ActionType.GOTO:
        raw_run, current_tool = _split_goto_target(step.target)
        current_run = _resolve_run_name(logdir, raw_run)
      case _ if step.action in _KERNEL_VIEWER_ACTIONS:
        runs.append(current_run)
        continue
      case _:
        continue
    if current_tool in KERNEL_VIEWER_TOOL_NAMES:
      runs.append(current_run)
  return tuple(dict.fromkeys(runs))


def skip_if_kernel_viewer_unavailable(
    server_urls: Sequence[str],
    scenario: JourneyScenario,
    logdir: str,
    *,
    page: Page | None = None,
    browser: Browser | None = None,
    viewport: Mapping[str, int] | None = None,
    webgpu_server_url: str | None = None,
    before_probe: Callable[[], None] | None = None,
) -> None:
  """Skips the test when Static Kernel Viewer or WebGPU is unavailable.

  Returns without probing when `scenario` never enters Static Kernel Viewer.
  Provide exactly one of `page` or `browser`. When `browser` is supplied, a
  probe context is opened and closed lazily only after all `server_urls`
  advertise `kernel_viewer` for every matching run in `scenario`.

  Args:
    server_urls: Candidate server base URLs to verify expose `kernel_viewer`.
    scenario: Resolved journey scenario whose runs are checked for
      `kernel_viewer`.
    logdir: Root profile log directory containing the scenario's run folders.
    page: Existing Playwright page used to probe WebGPU availability.
    browser: Playwright browser used to open a temporary WebGPU probe context.
    viewport: Optional viewport size passed when creating a context on
      `browser`.
    webgpu_server_url: Server base URL to open when probing WebGPU; defaults to
      the first non-empty entry in `server_urls`.
    before_probe: Optional callback invoked before probing each deduplicated
      server URL (for example, to clear shared on-disk tool caches in A/B runs).
  """
  if (page is None) == (browser is None):
    raise ValueError("Provide exactly one of `page` or `browser`.")
  urls = list(dict.fromkeys(u.rstrip("/") for u in server_urls if u))
  if not urls:
    return
  kv_runs = kernel_viewer_runs(scenario, logdir=logdir)
  if not kv_runs:
    return
  run_sessions = [(run, os.path.join(logdir, run)) for run in kv_runs]
  for url in urls:
    if before_probe is not None:
      before_probe()
    for run, session_path in run_sessions:
      if not server_exposes_tool(url, run, session_path, "kernel_viewer"):
        pytest.skip(
            f"Tool 'kernel_viewer' not available for run '{run}' on {url}"
        )
  probe_url = webgpu_server_url or urls[0]
  if page is not None:
    has_webgpu = browser_has_webgpu(page, probe_url)
  else:
    assert browser is not None
    probe_context = browser.new_context(viewport=viewport)
    try:
      has_webgpu = browser_has_webgpu(probe_context.new_page(), probe_url)
    finally:
      probe_context.close()
  if not has_webgpu:
    pytest.skip("WebGPU adapter unavailable for Static Kernel Viewer journey")


def _wait_for_tool_data(page: Page, tool: str) -> None:
  """Waits until the router shows `tool` and the app stops loading its data.

  Leaving a tool before its data arrives can leave the app-wide loading flag
  set, and the main page then keeps every later tool collapsed. The URL check
  comes first because the flag only goes up once the router mounts the tool.

  Args:
    page: Page that was just pointed at `tool`.
    tool: Tag or display name of the tool.
  """
  expect(page).to_have_url(
      settled_tool_url_pattern(tool), timeout=URL_SETTLE_TIMEOUT_MS
  )
  expect(
      page.locator(
          "main-page > mat-sidenav-container > mat-sidenav-content"
          " > div.full-height"
      )
  ).to_be_attached(timeout=URL_SETTLE_TIMEOUT_MS)
  if tool in KERNEL_VIEWER_TOOL_NAMES:
    wait_for_kernel_trace_loaded(page, timeout_ms=URL_SETTLE_TIMEOUT_MS)


def _parse_query_params(query: str) -> dict[str, str]:
  """Parses a query string into a mapping, rejecting reserved tool keys."""
  params = dict(urllib.parse.parse_qsl(query, keep_blank_values=True))
  reserved = sorted(_RESERVED_TOOL_QUERY_PARAMS.intersection(params))
  if reserved:
    raise ValueError(
        f"Reserved query parameter(s) not allowed in target: {reserved}"
    )
  return params


def _is_new_nav_enabled(params: Mapping[str, str]) -> bool:
  """Returns whether `params` enables the new navigation drawer."""
  return params.get("new_nav") in NEW_NAV_TRUTHY_VALUES


def _validate_empty_session_params(
    tag: str,
    params: Mapping[str, str],
    *,
    action_name: str,
    require_new_nav: bool = False,
) -> bool:
  """Validates empty-session tool/params and returns whether `new_nav` is on."""
  if tag != _DEFAULT_GOTO_TAG:
    raise ValueError(
        f"Unsupported tool for empty-session {action_name}: {tag!r}."
        " Only 'overview_page' is supported."
    )
  unknown = sorted(set(params) - {"new_nav"})
  if unknown:
    raise ValueError(
        f"Unsupported query parameter(s) for {action_name}: {unknown}"
    )
  if require_new_nav:
    if "new_nav" in params and not _is_new_nav_enabled(params):
      raise ValueError(
          f"Contradictory new_nav={params['new_nav']!r} for empty-session"
          f" {action_name}"
      )
    return True
  return _is_new_nav_enabled(params)


def _parse_goto_target(target: str) -> tuple[str, str, dict[str, str]]:
  """Parses a `goto` / `open_new_nav` target (`<run>[/<tag>][?<query>]`)."""
  raw_run, raw_tool, query_part = split_goto_target(target)
  extra_params = _parse_query_params(query_part) if query_part else {}
  tag = raw_tool or _DEFAULT_GOTO_TAG
  return raw_run, tag, extra_params


def _parse_empty_session_target(target: str) -> bool:
  """Returns whether an `open_empty_session` target enables `new_nav`.

  Accepts `""`, `"empty-session"`, `"empty_session"`, or `[fixture]?<query>`
  where only the `new_nav` query parameter is permitted.

  Args:
    target: Declarative `open_empty_session` step target string.
  """
  run_part, tool, query_part = split_goto_target(target.strip())
  if tool is not None or (
      run_part and not is_empty_session_fixture(run_part)
  ):
    raise ValueError(f"Unsupported empty-session target: {target!r}")
  params = _parse_query_params(query_part) if query_part else {}
  return _validate_empty_session_params(
      _DEFAULT_GOTO_TAG, params, action_name="open_empty_session"
  )


def _is_empty_session_step(step: JourneyStep) -> bool:
  """Returns whether `step` navigates to an empty-session view."""
  if step.action == ActionType.OPEN_EMPTY_SESSION:
    return True
  if step.action in (ActionType.GOTO, ActionType.OPEN_NEW_NAV):
    run_part, _, _ = split_goto_target(step.target)
    return is_empty_session_fixture(run_part)
  return False


def dispatch_action(
    page: Page, server_url: str, logdir: str, step: JourneyStep
) -> None:
  """Dispatches the UI navigation action corresponding to the journey step."""
  match step.action:
    case ActionType.SWITCH_TOOL:
      switch_tool(page, step.target)
      _wait_for_tool_data(page, step.target)
    case ActionType.SELECT_SESSION:
      run_name = _resolve_run_name(logdir, step.target)
      select_session(page, run_name)
    case ActionType.SELECT_HOST:
      select_host(page, step.target)
    case ActionType.SELECT_MODULE:
      select_module(page, step.target)
    case ActionType.SELECT_OP_PROFILE_GROUP_BY:
      select_op_profile_group_by(page, step.target)
    case ActionType.EXPAND_OP_PROFILE_ROW:
      expand_op_profile_row(page, step.target)
    case ActionType.PLOT_GRAPH_NODE:
      plot_graph_node(page, step.target)
    case ActionType.SELECT_MEMORY_ID:
      select_memory_id(page, step.target)
    case ActionType.SELECT_CATEGORY_FILTER:
      select_category_filter(page, step.target)
    case ActionType.FILTER_TABLE_ROWS:
      filter_table_rows(page, step.target)
    case ActionType.SORT_TABLE_COLUMN:
      sort_table_column(page, step.target)
    case ActionType.SEARCH_TRACE_VIEWER:
      search_trace_viewer_events(page, step.target)
    case ActionType.ADD_TRACE_VIEWER_FILTER:
      add_trace_viewer_filter(page, step.target)
    case ActionType.SELECT_TRACE_VIEWER_EVENT:
      select_trace_viewer_event(page, step.target)
    case ActionType.OPEN_TRACE_VIEWER_SETTINGS_TAB:
      open_trace_viewer_settings_tab(page, step.target)
    case ActionType.OPEN_TRACE_VIEWER_V2_DIALOG:
      open_trace_viewer_v2_dialog(page, step.target)
    case ActionType.CLOSE_TRACE_VIEWER_DIALOG:
      close_trace_viewer_dialog(page, step.target)
    case ActionType.TOGGLE_KERNEL_RAIL:
      toggle_kernel_rail(page, step.target)
    case ActionType.SELECT_KERNEL_RAIL_ITEM:
      select_kernel_rail_item(page, step.target)
    case ActionType.BRUSH_KERNEL_MINIMAP:
      brush_kernel_minimap(page, step.target)
    case ActionType.HOVER_KERNEL_EVENT:
      hover_kernel_event(page, step.target)
    case ActionType.SELECT_KERNEL_EVENT:
      select_kernel_event(page, step.target)
    case ActionType.CONTROL_KERNEL_VIEWER_TOUR:
      control_kernel_viewer_tour(page, step.target)
    case ActionType.GO_BACK | ActionType.GO_FORWARD:
      step_history(page, step.target, step.action == ActionType.GO_FORWARD)
      _wait_for_tool_data(page, step.target)
    case ActionType.GOTO | ActionType.OPEN_NEW_NAV:
      require_new_nav = step.action == ActionType.OPEN_NEW_NAV
      raw_run, tag, extra_params = _parse_goto_target(step.target)
      run_name = _resolve_run_name(logdir, raw_run)
      if is_empty_session_fixture(run_name):
        new_nav = _validate_empty_session_params(
            tag,
            extra_params,
            action_name=step.action.value,
            require_new_nav=require_new_nav,
        )
        open_empty_session(page, server_url, new_nav=new_nav)
      else:
        if (
            require_new_nav
            and "new_nav" in extra_params
            and not _is_new_nav_enabled(extra_params)
        ):
          raise ValueError(
              f"Contradictory new_nav={extra_params['new_nav']!r} for"
              f" {step.action.value}"
          )
        dest_path = os.path.join(logdir, run_name)
        if require_new_nav or _is_new_nav_enabled(extra_params):
          open_tool_with_new_nav(
              page, server_url, dest_path, run_name, tag, **extra_params
          )
        else:
          dest_url = build_tool_url(
              server_url, dest_path, run_name, tag, **extra_params
          )
          page.goto(dest_url, wait_until="domcontentloaded")
        _wait_for_tool_data(page, tag)
    case ActionType.TOGGLE_NEW_NAV_DRAWER:
      toggle_new_nav_drawer(page, step.target or "toggle")
    case ActionType.OPEN_EMPTY_SESSION:
      open_empty_session(
          page, server_url, new_nav=_parse_empty_session_target(step.target)
      )
    case _:
      raise ValueError(f"Unsupported journey action type: {step.action}")


@pytest.mark.parametrize("scenario", JOURNEY_SCENARIOS, ids=lambda s: s.id)
def test_user_journey_state_machine(
    page: Page,
    server_url: str,
    synthesized_logdir: str,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
    scenario: JourneyScenario,
) -> None:
  """Executes declarative user journeys with invariant sweeps."""
  if scenario_requires_trace_viewer_v2(scenario):
    if reason := probe_trace_viewer_v2_unavailable_reason(page, (server_url,)):
      pytest.skip(reason)
  # 1. Mount initial starting waypoint
  page.add_init_script(TRACE_VIEWER_SUPPRESS_ONBOARDING_JS)
  scenario = resolve_scenario_runs(
      scenario,
      make_run_resolver(synthesized_logdir),
      logdir=synthesized_logdir,
  )
  if is_empty_session_fixture(scenario.fixture):
    open_empty_session(page, server_url)
  else:
    skip_if_kernel_viewer_unavailable(
        (server_url,), scenario, synthesized_logdir, page=page
    )
    open_tool(scenario.fixture, scenario.initial_tool)
    _wait_for_tool_data(page, scenario.initial_tool)
  expect(page.locator("body")).to_be_visible()
  assert_healthy(page, context=f"initial load of {scenario.id}")

  # 2. Iterate through declarative state machine steps
  for idx, step in enumerate(scenario.steps, start=1):
    step_context = (
        f"step {idx}/{len(scenario.steps)} ({step.action} -> {step.target})"
    )
    dispatch_action(page, server_url, synthesized_logdir, step)
    if step.expected_url_substring:
      expect(page).to_have_url(
          re.compile(re.escape(step.expected_url_substring)),
          timeout=URL_SETTLE_TIMEOUT_MS,
      )
    if _is_empty_session_step(step):
      expect(
          page.locator(f":is({step.expected_selector}):visible").first
      ).to_be_visible(timeout=20000)
    else:
      assert_component_geometry(page, step.expected_selector, f"step {step}")
    overflow_allow = None
    if step.action == ActionType.GO_BACK and step.target == "Overview Page":
      # Upstream race: after popstate from a tool that closed the sidenav,
      # step-time-graph can draw before the sidenav reopens and never re-fits.
      overflow_allow = (
          *KNOWN_UNWRAPPED_ROW_SELECTORS,
          "overview-page step-time-graph",
      )
    assert_healthy(
        page,
        context=step_context,
        allowed_overflow_selectors=overflow_allow,
    )

  # 3. Verify clean console log state
  browser_errors.assert_clean(f"Scenario {scenario.id}")
