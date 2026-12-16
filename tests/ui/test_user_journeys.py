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
import dataclasses
import enum
import json
import os
import pathlib
import re
import urllib.parse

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
from tests.ui.ui_helpers import assert_component_geometry
from tests.ui.ui_helpers import assert_healthy
from tests.ui.ui_helpers import assert_new_nav_drawer_state
from tests.ui.ui_helpers import build_tool_url
from tests.ui.ui_helpers import expand_op_profile_row
from tests.ui.ui_helpers import filter_table_rows
from tests.ui.ui_helpers import NEW_NAV_TRUTHY_VALUES
from tests.ui.ui_helpers import open_empty_session
from tests.ui.ui_helpers import open_tool_with_new_nav
from tests.ui.ui_helpers import plot_graph_node
from tests.ui.ui_helpers import select_category_filter
from tests.ui.ui_helpers import select_host
from tests.ui.ui_helpers import select_memory_id
from tests.ui.ui_helpers import select_module
from tests.ui.ui_helpers import select_op_profile_group_by
from tests.ui.ui_helpers import select_session
from tests.ui.ui_helpers import sort_table_column
from tests.ui.ui_helpers import step_history
from tests.ui.ui_helpers import switch_tool
from tests.ui.ui_helpers import toggle_new_nav_drawer
from tests.ui.ui_helpers import URL_SETTLE_TIMEOUT_MS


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
  GO_BACK = "go_back"
  GO_FORWARD = "go_forward"


def _default_catalog_dir() -> pathlib.Path:
  """Resolves the journeys catalog directory, preserving runfiles symlinks."""
  local_dir = pathlib.Path(__file__).absolute().parent / "journeys"
  if local_dir.is_dir():
    return local_dir
  return pathlib.Path(__file__).resolve().parent / "journeys"


DEFAULT_CATALOG_DIR = _default_catalog_dir()
DEFAULT_CATALOG_FILE = "diagnostic_journeys.json"
_RESERVED_TOOL_QUERY_PARAMS = frozenset({"session_path", "run", "tag"})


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


def _resolve_run_name(logdir: str, run_name: str) -> str:
  """Maps a run name onto one in the logdir, keeping it when none matches."""
  try:
    return make_run_resolver(logdir)(run_name)
  except OSError:
    return run_name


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
  if tag != "overview_page":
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


def _parse_goto_target(
    logdir: str, target: str
) -> tuple[str, str, dict[str, str]]:
  """Parses a `goto` / `open_new_nav` target into `(run, tag, extra_params)`."""
  raw_run, raw_tool, query_part = split_goto_target(target)
  extra_params = _parse_query_params(query_part) if query_part else {}
  run_name = _resolve_run_name(logdir, raw_run)
  tag = raw_tool or "overview_page"
  return run_name, tag, extra_params


def _parse_empty_session_target(target: str) -> bool:
  """Returns whether an `open_empty_session` target enables `new_nav`."""
  stripped = target.strip()
  if not stripped:
    return False
  if "?" in stripped:
    prefix, _, query_part = stripped.partition("?")
    if prefix and not is_empty_session_fixture(prefix):
      raise ValueError(f"Unsupported empty-session target: {target!r}")
  elif "=" in stripped:
    query_part = stripped
  elif is_empty_session_fixture(stripped):
    return False
  else:
    raise ValueError(f"Unsupported empty-session target: {target!r}")
  params = _parse_query_params(query_part)
  return _validate_empty_session_params(
      "overview_page", params, action_name="open_empty_session"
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
    case ActionType.GO_BACK | ActionType.GO_FORWARD:
      step_history(page, step.target, step.action == ActionType.GO_FORWARD)
      _wait_for_tool_data(page, step.target)
    case ActionType.OPEN_NEW_NAV:
      run_name, tag, extra_params = _parse_goto_target(logdir, step.target)
      if is_empty_session_fixture(run_name):
        new_nav = _validate_empty_session_params(
            tag, extra_params, action_name="open_new_nav", require_new_nav=True
        )
        open_empty_session(page, server_url, new_nav=new_nav)
      else:
        dest_path = os.path.join(logdir, run_name)
        open_tool_with_new_nav(
            page, server_url, dest_path, run_name, tag, **extra_params
        )
        _wait_for_tool_data(page, tag)
    case ActionType.TOGGLE_NEW_NAV_DRAWER:
      toggle_new_nav_drawer(page, step.target or "toggle")
    case ActionType.OPEN_EMPTY_SESSION:
      open_empty_session(
          page, server_url, new_nav=_parse_empty_session_target(step.target)
      )
    case ActionType.GOTO:
      run_name, tag, extra_params = _parse_goto_target(logdir, step.target)
      if is_empty_session_fixture(run_name):
        new_nav = _validate_empty_session_params(
            tag, extra_params, action_name="goto"
        )
        open_empty_session(page, server_url, new_nav=new_nav)
      else:
        dest_path = os.path.join(logdir, run_name)
        dest_url = build_tool_url(
            server_url, dest_path, run_name, tag, **extra_params
        )
        page.goto(dest_url, wait_until="domcontentloaded")
        _wait_for_tool_data(page, tag)
        if _is_new_nav_enabled(extra_params):
          assert_new_nav_drawer_state(page, collapsed=False)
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
  # 1. Mount initial starting waypoint
  scenario = resolve_scenario_runs(
      scenario,
      make_run_resolver(synthesized_logdir),
      logdir=synthesized_logdir,
  )
  if is_empty_session_fixture(scenario.fixture):
    open_empty_session(page, server_url)
  else:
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
