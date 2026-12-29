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
"""Tests for server HTTP protocol, packaging integrity, and cleanliness."""

from collections.abc import Callable
import email.message
import gzip
import importlib.util
import io
import json
import os
import pathlib
import re
import struct
import sys
import tempfile
import threading
import traceback
import types
from typing import Any
import unittest
from unittest import mock
import urllib.error
import urllib.parse
import urllib.request
from wsgiref import simple_server
import zlib

# pylint: disable=g-import-not-at-top,g-importing-member
try:
  from absl.testing import absltest
except ImportError:
  absltest: Any = None

if __package__ in (None, ""):
  # Appended so an installed xprof wheel wins over the source tree's package.
  sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))

try:
  from xprof import profile_plugin
  from xprof import profile_plugin_loader
  from xprof import server
  from xprof.standalone import base_plugin
  from xprof.standalone import plugin_event_multiplexer
except ImportError:
  profile_plugin = None
  profile_plugin_loader = None
  server = None
  base_plugin = None
  plugin_event_multiplexer = None
try:
  from tests.ui import invariants
  from tests.ui import journey_capture
  from tests.ui import sxs_diff_engine
  from tests.ui import ui_helpers
except ImportError:
  import invariants
  import journey_capture
  import sxs_diff_engine
  import ui_helpers
# pylint: enable=g-import-not-at-top,g-importing-member


def _find_repo_root() -> pathlib.Path | None:
  """Locates the repository root, or returns None if unavailable."""
  if env_root := os.environ.get("XPROF_REPO_ROOT"):
    candidate = pathlib.Path(env_root).resolve()
    if (candidate / "demo").is_dir():
      return candidate
  if test_srcdir := os.environ.get("TEST_SRCDIR"):
    test_ws = os.environ.get("TEST_WORKSPACE", "")
    base = pathlib.Path(test_srcdir)
    roots = [base / test_ws / "third_party/xprof", base / test_ws]
    for candidate in roots:
      if (candidate / "frontend" / "app").is_dir() and (
          candidate / "demo"
      ).is_dir():
        return candidate

  search_candidates = [pathlib.Path.cwd().resolve()]
  if "__file__" in globals():
    search_candidates.insert(0, pathlib.Path(__file__).resolve())
  for p in search_candidates:
    for parent in [p, *p.parents]:
      if (parent / "demo").is_dir() and (parent / "frontend" / "app").is_dir():
        return parent

  return None


class _PluginFlags(dict[str, object]):
  """Flags container supporting both dict and attribute access.

  TensorBoard plugin loaders access flags via item lookup (`flags[...]`),
  while internal xprof helpers expect attribute access (`flags.foo`).
  """

  def __init__(self) -> None:
    super().__init__()
    self["master_tpu_unsecure_channel"] = ""
    self.master_tpu_unsecure_channel = ""


class ServerAndPackagingContractTest(unittest.TestCase):
  """Tests for server HTTP protocol, packaging integrity, and cleanliness."""

  server_url: str | None = None
  _httpd: simple_server.WSGIServer | None = None
  _server_thread: threading.Thread | None = None
  _managed_static_dir: bool = False
  # Why the server could not be started, surfaced in the failure message so a
  # startup problem is not reported as a bare missing URL.
  _setup_error: str | None = None

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    existing_url = os.environ.get("XPROF_SERVER_URL")
    if existing_url:
      cls.server_url = existing_url
      return

    if server is None or profile_plugin is None or base_plugin is None:
      cls._setup_error = (
          "xprof server modules did not import under either the source-tree or"
          " the installed-package module path."
      )
      return

    try:
      if "XPROF_STATIC_DIR" not in os.environ:
        static_candidate = (
            pathlib.Path(profile_plugin.__file__).resolve().parent / "static"
        )
        if (static_candidate / "runtime.js").is_file():
          os.environ["XPROF_STATIC_DIR"] = str(static_candidate)
          cls._managed_static_dir = True
        else:
          repo_root = _find_repo_root()
          if repo_root is not None:
            static_dir = (
                repo_root / "plugin" / "tensorboard_plugin_profile" / "static"
            )
            if (static_dir / "runtime.js").is_file():
              os.environ["XPROF_STATIC_DIR"] = str(static_dir)
              cls._managed_static_dir = True

      flags = _PluginFlags()
      dp: Any = (
          plugin_event_multiplexer.DataProvider("")
          if plugin_event_multiplexer is not None
          else None
      )
      context = base_plugin.TBContext(
          logdir="",
          data_provider=dp,
          flags=flags,
      )
      plugin = None
      if profile_plugin_loader is not None:
        loader = profile_plugin_loader.ProfilePluginLoader()
        plugin = loader.load(context)
      if plugin is None:
        plugin = profile_plugin.ProfilePlugin(context)

      if plugin is not None:
        wsgi_app = server.make_wsgi_app(plugin)
        cls._httpd = simple_server.make_server("127.0.0.1", 0, wsgi_app)
        host, port = cls._httpd.server_address[:2]
        cls.server_url = f"http://{host}:{port}"
        cls._server_thread = threading.Thread(
            target=cls._httpd.serve_forever, daemon=True
        )
        cls._server_thread.start()
    except Exception:  # pylint: disable=broad-except
      if cls._httpd is not None:
        cls._httpd.server_close()
        cls._httpd = None
      cls._setup_error = traceback.format_exc()
      cls.server_url = None

  @classmethod
  def tearDownClass(cls) -> None:
    if cls._managed_static_dir:
      os.environ.pop("XPROF_STATIC_DIR", None)
      cls._managed_static_dir = False
    if cls._httpd is not None:
      if cls._server_thread is not None and cls._server_thread.is_alive():
        cls._httpd.shutdown()
    if cls._server_thread is not None:
      cls._server_thread.join(timeout=2.0)
      cls._server_thread = None
    if cls._httpd is not None:
      cls._httpd.server_close()
      cls._httpd = None
    super().tearDownClass()

  def _fetch_json(self, endpoint: str, **params: str) -> Any:
    """Returns the decoded JSON response of a profile plugin `endpoint`."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    query = urllib.parse.urlencode(params)
    base = self.server_url.rstrip("/")
    url = f"{base}/data/plugin/profile/{endpoint}?{query}"
    with urllib.request.urlopen(url, timeout=10.0) as resp:
      raw = resp.read()
      if (
          raw.startswith(b"\x1f\x8b")
          or resp.headers.get("Content-Encoding") == "gzip"
      ):
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))

  def test_runtime_js_serves_javascript_mime(self) -> None:
    """Verifies that runtime.js is served with javascript MIME type."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    url = f"{self.server_url.rstrip('/')}/data/plugin/profile/runtime.js"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
      status = resp.status
      content_type = resp.headers.get("Content-Type", "")
    self.assertEqual(status, 200)
    self.assertIn("javascript", content_type.lower())

  def test_index_html_declares_default_base_href(self) -> None:
    """Verifies packaged index.html declares the default <base href>."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    url = f"{self.server_url.rstrip('/')}/data/plugin/profile/index.html"
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=5.0) as response:
      self.assertEqual(response.status, 200)
      raw = response.read()
      if (
          raw.startswith(b"\x1f\x8b")
          or response.headers.get("Content-Encoding") == "gzip"
      ):
        raw = gzip.decompress(raw)
      html = raw.decode("utf-8")

    self.assertIn('<base href="/data/plugin/profile/">', html)

  def test_nonexistent_route_returns_404(self) -> None:
    """Verifies that unmapped static routes return HTTP 404 rather than 200."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    url = (
        f"{self.server_url.rstrip('/')}/data/plugin/profile/"
        "nonexistent_route_abc.json"
    )
    req = urllib.request.Request(url, method="GET")
    status = 0
    try:
      with urllib.request.urlopen(req, timeout=5.0) as resp:
        status = resp.status
    except urllib.error.HTTPError as err:
      status = err.code
      err.close()
    self.assertEqual(status, 404)

  def test_disallowed_host_header_returns_403(self) -> None:
    """Verifies non-loopback Host headers are rejected on loopback binds."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    url = f"{self.server_url.rstrip('/')}/data/plugin/profile/index.html"
    disallowed_hosts = ["evil.example:8791", "localhost..:8791"]
    if self._httpd is not None:
      disallowed_hosts.append("10.0.0.5:8791")
    for host_header in disallowed_hosts:
      with self.subTest(host_header=host_header):
        req = urllib.request.Request(
            url, method="GET", headers={"Host": host_header}
        )
        status = 0
        try:
          with urllib.request.urlopen(req, timeout=5.0) as resp:
            status = resp.status
        except urllib.error.HTTPError as err:
          status = err.code
          err.close()
        self.assertEqual(status, 403)

    if server is not None:
      fake_plugin = mock.Mock()
      fake_plugin.get_plugin_apps.return_value = {
          "/runs": lambda _env, sr: (sr("200 OK", []), [b"runs"])[1]
      }
      fake_plugin.default_handler = lambda _env, sr: (
          sr("200 OK", []),
          [b"index"],
      )[1]
      for bind_host, http_host, expected in (
          ("0.0.0.0", "0.0.0.0:8791", "403 Forbidden"),
          ("0.0.0.0", "10.0.0.5:8791", "200 OK"),
          ("0.0.0.0", "[::1]:8791", "200 OK"),
          ("mybox.internal", "mybox.internal:8791", "200 OK"),
          ("mybox.internal", "evil.example:8791", "403 Forbidden"),
      ):
        with self.subTest(bind_host=bind_host, http_host=http_host):
          statuses: list[str] = []
          app = server.make_wsgi_app(fake_plugin, host=bind_host)
          app(
              {
                  "PATH_INFO": "/data/plugin/profile/runs",
                  "HTTP_HOST": http_host,
              },
              lambda status, _headers, s=statuses: s.append(status),
          )
          self.assertEqual(statuses, [expected])

  def test_dotted_run_spa_routes_return_200(self) -> None:
    """Verifies parameterized SPA routes with dots in run names serve index."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    base = self.server_url.rstrip("/")
    for route in (
        "/data/plugin/profile/kernel_viewer/run_v1.0",
        "/data/plugin/profile/megascale_perfetto/run_v1.0",
        "/data/plugin/profile/roofline_model/train/run_v1.0",
        "/data/plugin/profile/roofline_model/.",
        "/data/plugin/profile/stack_trace_page/run_v1.0",
        "/stack_trace_page/run_v1.0",
    ):
      req = urllib.request.Request(f"{base}{route}", method="GET")
      with urllib.request.urlopen(req, timeout=5.0) as resp:
        self.assertEqual(resp.status, 200, f"Unexpected status for {route}")

  def test_flat_logdir_readiness_and_megascale_conversion(self) -> None:
    """Tests flat-logdir readiness polling and self-contained MegaScale data."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    with tempfile.TemporaryDirectory() as tmp:
      flat_logdir = pathlib.Path(tmp) / "custom_runs"
      flat_logdir.mkdir()
      ui_helpers.stage_synthesized_runs(flat_logdir)

      self.assertTrue(
          ui_helpers.is_server_ready(
              self.server_url, {"megascale-1host"}, str(flat_logdir)
          )
      )
      self.assertFalse(
          ui_helpers.is_server_ready(
              self.server_url, {"nonexistent-run"}, str(flat_logdir)
          )
      )

      mega_dir = flat_logdir / "megascale-2host"
      self.assertEqual(list(mega_dir.glob("*.dcn_collective_stats.pb")), [])
      self.assertFalse((mega_dir / "cache_version.txt").exists())

      fetch_json = self._fetch_json

      tools = fetch_json(
          "run_tools", run="megascale-2host", session_path=str(mega_dir)
      )
      self.assertIn("megascale_stats", tools)

      for host in ("ALL_HOSTS", "mega-node-0"):
        payload = fetch_json(
            "data",
            run="megascale-2host",
            tag="megascale_stats",
            host=host,
            session_path=str(mega_dir),
        )
        self.assertIn("all_reduce_dcn_0", json.dumps(payload))

      mem_all_hosts = fetch_json(
          "data",
          run="megascale-2host",
          tag="memory_profile",
          host="ALL_HOSTS",
          session_path=str(mega_dir),
      )
      self.assertIsInstance(mem_all_hosts, dict)
      mem_no_host = fetch_json(
          "data",
          run="megascale-2host",
          tag="memory_profile",
          session_path=str(mega_dir),
      )
      self.assertIsInstance(mem_no_host, dict)

      for ov_host in ("stale-host", "mega-node-0"):
        ov_payload = fetch_json(
            "data",
            run="megascale-2host",
            tag="overview_page",
            host=ov_host,
            session_path=str(mega_dir),
        )
        self.assertIsInstance(ov_payload, list)
        run_env_tbl = next(
            tbl
            for tbl in ov_payload
            if isinstance(tbl, dict)
            and "device_core_count" in (tbl.get("p") or {})
        )
        self.assertEqual(run_env_tbl["p"]["device_core_count"], "2")
        self.assertTrue(run_env_tbl["p"]["task_count"].startswith("2"))

      # Verify that multi-host OpStats tools (like op_profile) on a cold 2-host
      # directory aggregate across all hosts when host is ALL_HOSTS or omitted,
      # rather than writing 1-host OpStats into ALL_HOSTS.op_stats_v2.pb.
      for op_profile_params in ({"host": "ALL_HOSTS"}, {}):
        with self.subTest(op_profile_params=op_profile_params):
          for child in mega_dir.iterdir():
            if child.is_file() and not child.name.endswith(".xplane.pb"):
              child.unlink()
          op_payload = fetch_json(
              "data",
              run="megascale-2host",
              tag="op_profile",
              session_path=str(mega_dir),
              **op_profile_params,
          )
          self.assertIsInstance(op_payload, dict)
          self.assertTrue((mega_dir / "ALL_HOSTS.op_stats_v2.pb").is_file())
          ov_after_op = fetch_json(
              "data",
              run="megascale-2host",
              tag="overview_page",
              host="ALL_HOSTS",
              session_path=str(mega_dir),
          )
          self.assertIsInstance(ov_after_op, list)
          run_env_after_op = next(
              (
                  tbl
                  for tbl in ov_after_op
                  if isinstance(tbl, dict)
                  and "device_core_count" in (tbl.get("p") or {})
              ),
              None,
          )
          self.assertIsNotNone(run_env_after_op)
          self.assertEqual(run_env_after_op["p"]["device_core_count"], "2")
          self.assertTrue(run_env_after_op["p"]["task_count"].startswith("2"))

      # Simulate SxS cache clearing (deleting everything except *.xplane.pb)
      # and verify cold recomputation still yields non-empty DcnSlackSummary.
      for child in mega_dir.iterdir():
        if child.is_file() and not child.name.endswith(".xplane.pb"):
          child.unlink()
      recomputed = fetch_json(
          "data",
          run="megascale-2host",
          tag="megascale_stats",
          host="ALL_HOSTS",
          session_path=str(mega_dir),
      )
      self.assertIn("all_reduce_dcn_0", json.dumps(recomputed))

      # Verify a base trace without /host:CPU still produces /host:CPU and rows.
      tpu_only_base = flat_logdir / "tpu_only_base.xplane.pb"
      ui_helpers.write_perf_utilization_trace(tpu_only_base)
      tpu_only_mega_dir = flat_logdir / "megascale-tpu-base"
      ui_helpers.write_megascale_trace(
          tpu_only_mega_dir / "mega-node-0.xplane.pb", tpu_only_base
      )
      tpu_base_tools = fetch_json(
          "run_tools",
          run="megascale-tpu-base",
          session_path=str(tpu_only_mega_dir),
      )
      self.assertIn("megascale_stats", tpu_base_tools)
      tpu_base_data = fetch_json(
          "data",
          run="megascale-tpu-base",
          tag="megascale_stats",
          host="mega-node-0",
          session_path=str(tpu_only_mega_dir),
      )
      self.assertIn("all_reduce_dcn_0", json.dumps(tpu_base_data))

      serving_dir = flat_logdir / "tpu-serving"
      serving_data = fetch_json(
          "data",
          run="tpu-serving",
          tag="inference_profile",
          host="serving-node-1",
          session_path=str(serving_dir),
      )
      self.assertIsInstance(serving_data, list)
      self.assertEqual(len(serving_data), 3)
      self.assertEqual(serving_data[0].get("p", {}).get("hasBatching"), "true")
      self.assertEqual(
          invariants.check_poison_tokens(json.dumps(serving_data)), []
      )

  def test_events_db_exports_perf_counters_of_synthesized_trace(self) -> None:
    """Verifies the synthesized counter trace yields both Parquet tables."""
    with tempfile.TemporaryDirectory() as tmp:
      run_dir = pathlib.Path(tmp) / "perf-counters"
      ui_helpers.write_perf_counters_trace(run_dir / "host-0.xplane.pb")

      session = self._fetch_json(
          "data",
          run=run_dir.name,
          tag="events_db",
          session_path=str(run_dir),
      )

      self.assertEqual(
          (session["session_path"], session["perf_counter_session_path"]),
          (
              os.path.join(session["session_root"], "*.events.parquet"),
              os.path.join(session["session_root"], "*.perf_counters.parquet"),
          ),
      )
      self.assertEqual(
          sorted(p.name for p in run_dir.glob("*.parquet")),
          ["host-0.events.parquet", "host-0.perf_counters.parquet"],
      )

  def test_events_db_exports_hlo_ops_of_synthesized_trace(self) -> None:
    """Verifies the synthesized HLO trace yields events and HLO ops tables."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      run_dir = pathlib.Path(tmp_dir) / "hlo-ops"
      ui_helpers.write_hlo_ops_trace(run_dir / "host-0.xplane.pb")

      session = self._fetch_json(
          "data",
          run=run_dir.name,
          tag="events_db",
          session_path=str(run_dir),
      )

      self.assertEqual(
          (session["session_path"], session["hlo_ops_session_path"]),
          (
              os.path.join(session["session_root"], "*.events.parquet"),
              os.path.join(
                  session["session_root"], "all-hosts.hlo_ops.parquet"
              ),
          ),
      )
      self.assertNotIn("perf_counter_session_path", session)
      self.assertEqual(
          sorted(
              parquet_file.name for parquet_file in run_dir.glob("*.parquet")
          ),
          ["all-hosts.hlo_ops.parquet", "host-0.events.parquet"],
      )
      metadata_path = run_dir / "all-hosts.hlo_ops.meta.json"
      self.assertTrue(metadata_path.is_file())
      metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
      self.assertGreater(metadata["record_count"], 0)

  def test_no_server_cache_files_checked_into_demo_traces(self) -> None:
    """Verifies no server cache artifact is checked into the demo corpus.

    The server writes `.cached_tools.json` beside the traces it reads. Those
    files are machine-specific and must never be committed, but they are easy
    to pick up accidentally after running the server against the demo data.
    This inspects the staged `demo_traces` filegroup under hermetic test runs,
    or verifies tracked files when running directly in a working tree.
    """
    repo_root = _find_repo_root()
    self.assertIsNotNone(
        repo_root, "Repository root not found in current execution environment."
    )
    demo_profile_dir = repo_root / "demo" / "plugins" / "profile"
    self.assertTrue(
        demo_profile_dir.is_dir(),
        f"Demo profile directory not present at {demo_profile_dir}",
    )
    staged_files = [p for p in demo_profile_dir.rglob("*") if p.is_file()]
    # Guards against the filegroup silently going empty, which would make the
    # assertion below pass without inspecting anything.
    self.assertTrue(
        staged_files, f"No demo trace files staged under {demo_profile_dir}"
    )
    cache_suffixes = (
        ".cached_tools.json",
        ".SSTABLE",
        ".hlo_proto.pb",
        ".op_stats.pb",
    )
    polluting_files = [
        p.relative_to(repo_root).as_posix()
        for p in staged_files
        if p.name == "cache_version.txt" or p.name.endswith(cache_suffixes)
    ]
    self.assertEqual(
        polluting_files,
        [],
        "Server cache files are checked into the demo trace corpus:"
        f" {polluting_files}",
    )

  def test_proto_interfaces_contract(self) -> None:
    """Verifies .d.ts.gz files are valid archives declared in BUILD(.oss)."""
    repo_root = _find_repo_root()
    self.assertIsNotNone(
        repo_root, "Repository root not found in current execution environment."
    )
    interfaces_dir = repo_root / "frontend" / "app" / "common" / "interfaces"
    self.assertTrue(
        interfaces_dir.is_dir(),
        f"Interfaces directory not present at {interfaces_dir}",
    )

    # Copybara renames BUILD.oss to BUILD in OSS checkouts.
    build_file = interfaces_dir / "BUILD.oss"
    if not build_file.is_file():
      build_file = interfaces_dir / "BUILD"
    self.assertTrue(
        build_file.is_file(),
        f"Missing BUILD.oss or BUILD in {interfaces_dir}",
    )
    build_text = build_file.read_text(encoding="utf-8")

    gz_files = sorted(interfaces_dir.glob("*.d.ts.gz"))
    self.assertTrue(gz_files, f"No .d.ts.gz archives found in {interfaces_dir}")

    missing_declarations = []
    empty_archives = []
    for gz_file in gz_files:
      with gzip.open(gz_file, "rb") as f:
        content = f.read()
        if not content:
          empty_archives.append(gz_file.name)
      if not re.search(
          rf'["\x27/:]{re.escape(gz_file.name)}["\x27]', build_text
      ):
        missing_declarations.append(gz_file.name)

    self.assertEqual(
        empty_archives,
        [],
        f"Compressed interfaces are empty: {empty_archives}",
    )
    self.assertEqual(
        missing_declarations,
        [],
        f"Interfaces are not declared in {build_file}: {missing_declarations}",
    )

  def test_empty_session_dir_returns_empty_runs_and_config(self) -> None:
    """Verifies empty session dirs return [] on /runs and 200 on /config."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    assert self.server_url is not None
    base = self.server_url.rstrip("/")

    def _fetch_json(url: str) -> tuple[int, Any]:
      with urllib.request.urlopen(url, timeout=5.0) as resp:
        raw = resp.read()
        if (
            raw.startswith(b"\x1f\x8b")
            or resp.headers.get("Content-Encoding") == "gzip"
        ):
          raw = gzip.decompress(raw)
        return resp.status, json.loads(raw.decode("utf-8"))

    with (
        tempfile.TemporaryDirectory(prefix="xprof_empty_a_") as empty_dir_a,
        tempfile.TemporaryDirectory(prefix="xprof_empty_b_") as empty_dir_b,
    ):
      for empty_dir in (empty_dir_a, empty_dir_b):
        query = urllib.parse.urlencode({"session_path": empty_dir})
        status, runs_payload = _fetch_json(
            f"{base}/data/plugin/profile/runs?{query}"
        )
        self.assertEqual(status, 200)
        self.assertEqual(runs_payload, [])
        self.assertEqual(list(pathlib.Path(empty_dir).iterdir()), [])

      config_status, config_payload = _fetch_json(
          f"{base}/data/plugin/profile/config"
      )
      self.assertEqual(config_status, 200)
      self.assertIsInstance(config_payload, dict)
      self.assertIn("hideCaptureProfileButton", config_payload)

      shell_url = ui_helpers.build_tool_url(
          self.server_url, empty_dir_a, "empty", "overview_page"
      )
      with urllib.request.urlopen(shell_url, timeout=5.0) as resp:
        self.assertEqual(resp.status, 200)


class InvariantsTest(unittest.TestCase):
  """Tests for generic UI invariants."""

  def test_durations_and_percentages_parsing(self) -> None:
    """Verifies scientific notation and negative lookbehinds in invariants."""
    self.assertEqual(invariants.check_durations_non_negative("1.23e-4 s"), [])
    self.assertEqual(invariants.check_durations_non_negative("worker-1s"), [])
    self.assertEqual(invariants.check_durations_non_negative("step_10ms"), [])
    self.assertEqual(
        invariants.check_durations_non_negative("-1.23e-4 s"),
        ["Negative duration -1.23e-4"],
    )
    self.assertEqual(
        invariants.check_durations_non_negative("Elapsed: -5.0ms"),
        ["Negative duration -5.0"],
    )

    self.assertEqual(invariants.check_percentages("10-20%"), [])
    self.assertEqual(invariants.check_percentages("worker-1%"), [])
    self.assertEqual(invariants.check_percentages("Accuracy: 98.5%"), [])
    self.assertEqual(
        invariants.check_percentages("1.5e2 %"),
        ["Percentage 1.5e2% outside [0.0, 100.0]"],
    )
    self.assertEqual(
        invariants.check_percentages("Over: 150%"),
        ["Percentage 150% outside [0.0, 100.0]"],
    )
    self.assertEqual(
        invariants.check_percentages("Under: -5%"),
        ["Percentage -5% outside [0.0, 100.0]"],
    )

  # pylint: disable=protected-access
  def test_diff_header_matching_whole_tokens(self) -> None:
    """Verifies diff header regex ignores words with substrings like vs."""
    self.assertIsNone(invariants._DIFF_HEADER_RE.search("Recvs"))
    self.assertIsNone(invariants._DIFF_HEADER_RE.search("Convs"))
    self.assertIsNone(invariants._DIFF_HEADER_RE.search("Devs"))
    self.assertIsNone(invariants._DIFF_HEADER_RE.search("Exchange"))
    self.assertIsNone(invariants._DIFF_HEADER_RE.search("Device"))

    self.assertIsNotNone(invariants._DIFF_HEADER_RE.search("Diff"))
    self.assertIsNotNone(invariants._DIFF_HEADER_RE.search("Diff (%)"))
    self.assertIsNotNone(invariants._DIFF_HEADER_RE.search("diff_percent"))
    self.assertIsNotNone(invariants._DIFF_HEADER_RE.search("pct_change"))
    self.assertIsNotNone(invariants._DIFF_HEADER_RE.search("Delta"))
    self.assertIsNotNone(
        invariants._DIFF_HEADER_RE.search("Baseline vs Candidate")
    )
    self.assertIsNotNone(
        invariants._DIFF_HEADER_RE.search("Baseline vs. Candidate")
    )
    self.assertIsNotNone(invariants._DIFF_HEADER_RE.search("Latency Change"))
    self.assertIsNotNone(
        invariants._DIFF_HEADER_RE.search("Speedup / Improvement")
    )

  def test_poison_tokens(self) -> None:
    """Verifies poison token detector surfaces invalid/NaN/undefined values."""
    self.assertEqual(invariants.check_poison_tokens("Clean text 123"), [])
    self.assertTrue(bool(invariants.check_poison_tokens("Cost: NaN ms")))
    self.assertTrue(bool(invariants.check_poison_tokens("Status: undefined")))
    self.assertTrue(bool(invariants.check_poison_tokens("[object Object]")))
    self.assertTrue(bool(invariants.check_poison_tokens("Result: null")))
    self.assertTrue(bool(invariants.check_poison_tokens("Error (null)")))
    self.assertTrue(bool(invariants.check_poison_tokens("Value: INVALID")))

  def test_positive_rendered_content_and_dom_invariants(self) -> None:
    """Verifies each DOM invariant detects its failure state."""

    class _FakeEl:
      """Minimal element double for DOM invariant tests."""

      def __init__(self, box=None, text=""):
        self._box = box
        self._text = text

      def bounding_box(self) -> dict[str, int] | None:
        return self._box

      def inner_text(self) -> str:
        return self._text

      def evaluate(self, script: str) -> str:
        del script
        return "visible"

      def count(self) -> int:
        return 1

      def locator(self, sel: str) -> "_FakeEl":
        del sel
        return self

    class _FakePage:
      """Minimal page double for DOM invariant tests."""

      def __init__(self, charts, cards, tables):
        self._charts = charts
        self._cards = cards
        self._tables = tables

      def locator(self, selector):
        if "svg" in selector or "canvas" in selector:
          return type("_L", (), {"all": lambda s: self._charts})()
        if "card" in selector:
          return type("_L", (), {"all": lambda s: self._cards})()
        if "table" in selector:
          return type("_L", (), {"all": lambda s: self._tables})()
        return type("_L", (), {"all": lambda s: []})()

      def evaluate(self, script: str, arg: object = None) -> list[str]:
        del script, arg
        return []

    healthy_page = _FakePage(
        charts=[_FakeEl(box={"width": 100, "height": 100})],
        cards=[_FakeEl(text="Performance Card")],
        tables=[_FakeEl()],
    )
    self.assertEqual(
        invariants.check_positive_rendered_content(healthy_page), []
    )
    self.assertEqual(invariants.run_dom_invariants(healthy_page), [])

    collapsed_page = _FakePage(
        charts=[_FakeEl(box={"width": 0, "height": 50})],
        cards=[_FakeEl(text="  ")],
        tables=[],
    )
    violations = invariants.check_positive_rendered_content(collapsed_page)
    self.assertEqual(len(violations), 2)
    self.assertIn("collapsed geometry: 0x50", violations[0])
    self.assertIn("unexpectedly empty", violations[1])

    class _BannerAndLockPage:
      """Page double exposing visible error banners and stuck loading locks."""

      def locator(self, selector: str):
        if "snack-bar" in selector:
          return type(
              "_L", (), {"all": lambda s: [_FakeEl(text="Data fetch failed")]}
          )()
        if "hidden-content" in selector:
          return type("_L", (), {"all": lambda s: [_FakeEl()]})()
        return type("_L", (), {"all": lambda s: []})()

    banner_page = _BannerAndLockPage()
    self.assertEqual(
        invariants.check_no_error_banners(banner_page),
        ["Visible error banner[0]: 'Data fetch failed'"],
    )
    self.assertEqual(
        invariants.check_no_stuck_loading_lock(banner_page),
        [
            "Main page router-outlet is locked inside div.hidden-content (0px"
            " height)"
        ],
    )

  def test_visualization_selector_and_component_geometry(self) -> None:
    """Verifies VISUALIZATION_SELECTOR skips wrappers and enforces geometry."""
    self.assertNotIn(":scope > *", ui_helpers.VISUALIZATION_SELECTOR)
    self.assertIn("op-table-entry .row", ui_helpers.VISUALIZATION_SELECTOR)
    self.assertIn("svg", ui_helpers.VISUALIZATION_SELECTOR)
    self.assertIn("iframe", ui_helpers.VISUALIZATION_SELECTOR)

    class _BoxLocator:
      """Locator double returning scripted bounding boxes or errors."""

      def __init__(self, box_or_seq):
        if isinstance(box_or_seq, list):
          self._seq = iter(box_or_seq)
        else:
          self._seq = None
        self._box = box_or_seq

      @property
      def first(self):
        return self

      def bounding_box(self):
        if self._seq is None:
          return self._box
        val = next(self._seq, None)
        if isinstance(val, Exception):
          raise val
        return val

    class _GeometryPage:
      """Page double dispatching outer and child visualization locators."""

      def __init__(self, comp_box, child_box):
        self._comp_loc = _BoxLocator(comp_box)
        self._child_loc = _BoxLocator(child_box)

      def locator(self, selector):
        if ui_helpers.VISUALIZATION_SELECTOR in selector:
          return self._child_loc
        return self._comp_loc

    with mock.patch.object(
        ui_helpers.sync_api, "expect", create=True
    ):
      ui_helpers.assert_component_geometry(
          _GeometryPage(
              {"width": 800, "height": 600},
              {"width": 400, "height": 300},
          ),
          "input-pipeline",
          "healthy step",
      )
      # Transient None / detach during Angular DOM swap recovers on retry.
      ui_helpers.assert_component_geometry(
          _GeometryPage(
              {"width": 800, "height": 600},
              [
                  None,
                  invariants.PlaywrightError("detached"),
                  {"width": 120, "height": 32},
              ],
          ),
          "graph-viewer mat-chip-option",
          "re-render recovery",
      )
      with self.assertRaisesRegex(
          AssertionError, "child visualization collapsed"
      ):
        ui_helpers.assert_component_geometry(
            _GeometryPage(
                {"width": 800, "height": 600},
                [None, None, None],
            ),
            "graph-viewer mat-chip-option",
            "persistent None",
        )
      with self.assertRaisesRegex(
          AssertionError, "child visualization collapsed"
      ):
        ui_helpers.assert_component_geometry(
            _GeometryPage(
                {"width": 800, "height": 600},
                {"width": 0, "height": 300},
            ),
            "input-pipeline",
            "collapsed child step",
        )

      class _BodyLocator:
        """Locator double returning fixed body text."""

        def __init__(self, text: str):
          self._text = text

        def inner_text(self) -> str:
          return self._text

        def count(self) -> int:
          return 0

        def all(self) -> list[object]:
          return []

      class _HealthyPage:
        """Page double for assert_healthy tests."""

        url = "about:blank"
        frames = ()

        def __init__(self, text: str, cells: list[str] | None = None):
          self._text = text
          self._cells = cells or []

        def inner_text(self, selector: str) -> str:
          del selector
          return self._text

        def evaluate(self, script: str, arg: object = None) -> list[str]:
          del arg
          return self._cells if "diffRe" in script else []

        def locator(self, selector: str) -> _BodyLocator:
          del selector
          return _BodyLocator(self._text)

      ui_helpers.assert_healthy(
          _HealthyPage("Overview Page Metrics", ["12.5 ms", "85.0%"]),
          None,
          "ok",
      )
      with self.assertRaisesRegex(AssertionError, "Empty page body rendered"):
        ui_helpers.assert_healthy(_HealthyPage("   "), None, "blank")
      with self.assertRaisesRegex(AssertionError, "Poison tokens detected"):
        ui_helpers.assert_healthy(_HealthyPage("Value: NaN ms"), None, "nan")
      with self.assertRaisesRegex(AssertionError, "Negative duration -4.2"):
        ui_helpers.assert_healthy(
            _HealthyPage("Overview Page Metrics", ["-4.2 ms"]), None, "cell"
        )

    # Verify assert_page_invariants runs DOM invariants (kills mutant dropping
    # run_dom_invariants) and forwards check_content_pane=True + allowlist.
    recorded_args: list[object] = []

    class _DomCheckPage:
      """Page double capturing overflow evaluate args and returning locks."""

      url = "http://localhost:8791/overview_page"
      frames = ()

      def __init__(self, *, stuck_lock: bool = False):
        self._stuck_lock = stuck_lock

      def inner_text(self, selector: str) -> str:
        del selector
        return "Overview Page Metrics"

      def locator(self, selector: str) -> Any:
        items = (
            [object()]
            if (self._stuck_lock and "hidden-content" in selector)
            else []
        )
        return type("_L", (), {"all": lambda self, i=items: i})()

      def evaluate(self, script: str, arg: object = None) -> list[str]:
        if "checkContentPane" in script:
          recorded_args.append(arg)
        return []

    invariants.assert_page_invariants(
        _DomCheckPage(), allowed_overflow_selectors=("custom-row .row",)
    )
    self.assertEqual(len(recorded_args), 1)
    self.assertEqual(
        recorded_args[0],
        [
            16,
            True,
            "table, mat-table, .google-visualization-table, custom-row .row",
        ],
    )
    with self.assertRaisesRegex(AssertionError, "div.hidden-content"):
      invariants.assert_page_invariants(_DomCheckPage(stuck_lock=True))

  def test_layout_overlap_and_overflow_invariants(self) -> None:
    """Verifies layout invariants pass on clean pages and flag defects."""

    class _EvalPage:
      """Page double returning scripted JS evaluation outputs."""

      def __init__(
          self,
          response: list[str],
          wait_fn: Callable[..., None] | None = None,
      ):
        self._response = response
        self._wait_fn = wait_fn
        self.last_arg: object = None
        self.wait_arg: object = None

      def wait_for_function(
          self, script: str, *, arg: object = None, timeout: int = 600
      ) -> None:
        self.wait_arg = arg
        if self._wait_fn is None:
          raise invariants.PlaywrightError("Timeout waiting for function")
        self._wait_fn(script, timeout=timeout)

      def evaluate(self, script: str, arg: object = None) -> list[str]:
        del script
        self.last_arg = arg
        return self._response

    self.assertEqual(invariants.check_no_sidenav_overlap(_EvalPage([])), [])
    self.assertEqual(
        invariants.check_no_sidenav_overlap(
            _EvalPage([
                "Open side drawer overlaps mat-sidenav-content by 300px"
            ])
        ),
        ["Open side drawer overlaps mat-sidenav-content by 300px"],
    )
    self.assertEqual(
        invariants.check_no_sidenav_overlap(
            _EvalPage(
                ["Open side drawer overlaps mat-sidenav-content by 12px"],
                wait_fn=lambda script, timeout=600: None,
            )
        ),
        [],
    )

    clean_overflow_page = _EvalPage([])
    self.assertEqual(
        invariants.check_no_horizontal_overflow(
            clean_overflow_page, max_overflow_px=12, check_content_pane=True
        ),
        [],
    )
    self.assertEqual(
        clean_overflow_page.last_arg,
        [12, True, "table, mat-table, .google-visualization-table"],
    )
    self.assertEqual(
        invariants.check_no_horizontal_overflow(
            _EvalPage(["Document horizontal overflow: 120px > 16px"])
        ),
        ["Document horizontal overflow: 120px > 16px"],
    )
    settling_overflow_page = _EvalPage(
        ["Document horizontal overflow: 24px > 16px"],
        wait_fn=lambda script, timeout=600: None,
    )
    self.assertEqual(
        invariants.check_no_horizontal_overflow(settling_overflow_page), []
    )
    # The settle wait must re-run the check with the same arguments.
    self.assertEqual(
        settling_overflow_page.wait_arg,
        [16, True, "table, mat-table, .google-visualization-table"],
    )

  def test_synthetic_trace_generators_and_staging(self) -> None:
    """Verifies synthesized traces serialize valid XSpace protos."""
    xspace_cls, _ = ui_helpers._build_xspace_parser()
    with tempfile.TemporaryDirectory() as tmp:
      staged = pathlib.Path(tmp)
      ui_helpers.stage_synthesized_runs(staged)
      expected_runs = (
          "tpu-serving",
          "perf-utilization",
          "perf-v4",
          "megascale-1host",
          "megascale-2host",
          "empty-memory",
      )
      for run_name in expected_runs:
        traces = sorted((staged / run_name).glob("*.xplane.pb"))
        self.assertTrue(traces, f"Missing synthesized trace for {run_name}")
        for trace_file in traces:
          self.assertGreater(trace_file.stat().st_size, 0)
          parsed = xspace_cls.FromString(trace_file.read_bytes())
          self.assertGreater(
              len(parsed.planes), 0, f"Empty XSpace in {run_name}"
          )
      empty_mem_space = xspace_cls.FromString(
          (staged / "empty-memory" / "empty-mem-0.xplane.pb").read_bytes()
      )
      self.assertIn(
          "/host:CPU", {plane.name for plane in empty_mem_space.planes}
      )
      self.assertEqual(
          len(list((staged / "megascale-2host").glob("*.xplane.pb"))), 2
      )
      self.assertEqual(
          list((staged / "megascale-2host").glob("*.dcn_collective_stats.pb")),
          [],
      )
      self.assertFalse(
          (staged / "megascale-2host" / "cache_version.txt").exists()
      )
      mega_space = xspace_cls.FromString(
          (staged / "megascale-2host" / "mega-node-0.xplane.pb").read_bytes()
      )
      mega_planes = {plane.name for plane in mega_space.planes}
      self.assertIn("/host:CPU", mega_planes)
      self.assertIn("/host:metadata", mega_planes)

      fake_repo = staged / "fake_repo"
      gpu_src = (
          fake_repo
          / "xprof"
          / "convert"
          / "test_xplanes"
          / "gpu_training_2.xplane.pb"
      )
      ui_helpers.write_empty_memory_trace(gpu_src)
      empty_staged = staged / "empty_staged"
      empty_staged.mkdir()
      ui_helpers.stage_synthesized_runs(empty_staged, repo_root=fake_repo)
      self.assertTrue((empty_staged / "gpu-training").is_dir())
      self.assertFalse((empty_staged / "multi-host").exists())


_LogEntry = tuple[str, Any, tuple[Any, ...], dict[str, Any]]


class _LoggedAssertions:
  """Logs the assertions made on one `expect` target."""

  def __init__(self, log: list[_LogEntry], target: Any):
    self._log = log
    self._target = target

  def __getattr__(self, name: str) -> Callable[..., None]:
    return lambda *args, **kwargs: self._log.append(
        (name, self._target, args, kwargs)
    )


class _LoggingLocator:
  """Locator double that logs the actions taken on it."""

  def __init__(
      self,
      log: list[_LogEntry],
      selector: str,
      attributes: dict[tuple[str, str], str] | None = None,
  ):
    self.log = log
    self.selector = selector
    self.first = self
    self._attributes = attributes or {}

  def locator(self, selector: str) -> "_LoggingLocator":
    return _LoggingLocator(
        self.log, f"{self.selector} {selector}", self._attributes
    )

  def filter(self, **kwargs: Any) -> "_LoggingLocator":
    matches = _LoggingLocator(self.log, self.selector, self._attributes)
    self.log.append(("filter", matches, (self,), kwargs))
    return matches

  def get_attribute(self, name: str) -> str:
    return self._attributes.get((self.selector, name), "mat-drawer-opened")

  def click(self) -> None:
    self.log.append(("click", self, (), {}))

  def fill(self, value: str) -> None:
    self.log.append(("fill", self, (value,), {}))

  def blur(self) -> None:
    self.log.append(("blur", self, (), {}))


class _LoggingPage:
  """Page double whose locators and mouse write to one log."""

  def __init__(
      self,
      log: list[_LogEntry],
      attributes: dict[tuple[str, str], str] | None = None,
  ):
    self.log = log
    self._attributes = attributes or {}
    self.mouse = mock.Mock()
    self.mouse.move.side_effect = lambda *xy: log.append(("move", None, xy, {}))

  def goto(self, url: str, **kwargs: Any) -> None:
    self.log.append(("goto", self, (url,), kwargs))

  def locator(self, selector: str) -> _LoggingLocator:
    return _LoggingLocator(self.log, selector, self._attributes)

  frame_locator = locator


class UiHelpersTest(unittest.TestCase):
  """Tests that the interaction helpers check the page around each action."""

  def setUp(self) -> None:
    super().setUp()
    self.log: list[_LogEntry] = []
    self.page = _LoggingPage(self.log)
    patcher = mock.patch.object(
        ui_helpers.sync_api,
        "expect",
        create=True,
        side_effect=lambda target: _LoggedAssertions(self.log, target),
    )
    patcher.start()
    self.addCleanup(patcher.stop)

  def _calls(self, name: str) -> list[_LogEntry]:
    return [entry for entry in self.log if entry[0] == name]

  def _actions(self) -> list[str]:
    return [entry[0] for entry in self.log if entry[0] != "filter"]

  def test_dropdowns_pick_and_show_whole_option_texts(self) -> None:
    """Verifies dropdown helpers pick whole option texts and verify URLs."""
    ui_helpers.select_session(self.page, "tpu-training")
    ui_helpers.select_module(self.page, "jit_train_step")
    ui_helpers.select_memory_id(self.page, "1")
    ui_helpers.switch_tool(self.page, "Op Profile")
    ui_helpers.select_op_profile_group_by(self.page, "Category")
    ui_helpers.select_host(self.page, "host/0")

    patterns = [entry[3]["has_text"] for entry in self._calls("filter")]
    session, module, memory_id, tool, _, host = patterns
    self.assertRegex(" tpu-training ", session)
    self.assertNotRegex("tpu-training-2", session)
    self.assertRegex(" jit_train_step(4869159985936022652) ", module)
    self.assertNotRegex("jit_train_step_2", module)
    self.assertNotRegex("prefix_jit_train_step", module)
    self.assertRegex(" 1 ", memory_id)
    self.assertNotRegex("10", memory_id)
    self.assertRegex("HLO Op Profile", tool)
    self.assertRegex("Op Profile", tool)
    self.assertRegex(" host/0 ", host)
    shown = [entry[2] for entry in self._calls("to_have_text")]
    self.assertEqual(shown, [(pattern,) for pattern in patterns])

    url_checks = [entry[2][0] for entry in self._calls("to_have_url")]
    self.assertEqual(len(url_checks), 4)
    session_re, module_re, tool_re, host_re = url_checks
    self.assertRegex("?run=tpu-training&tag=overview_page", session_re)
    self.assertNotRegex("?run=tpu-training-2", session_re)
    self.assertRegex("?moduleName=jit_train_step(123)&run=r", module_re)
    self.assertRegex("?moduleName=jit_train_step%28123%29", module_re)
    self.assertNotRegex("?moduleName=jit_train_step_other", module_re)
    self.assertRegex(
        "http://localhost:8791/op_profile?run=r&tag=op_profile", tool_re
    )
    self.assertNotRegex(
        "http://localhost:8791/overview_page?run=r&tag=op_profile", tool_re
    )
    self.assertRegex("?host=host/0&run=r", host_re)
    self.assertRegex("?host=host%2F0", host_re)
    self.assertNotRegex("?host=host/00", host_re)

  def test_select_hosts_toggles_mismatched_options_and_checks_url(
      self,
  ) -> None:
    """Verifies select_hosts toggles only mismatched options and checks URL."""
    clicked: list[str] = []

    class _FakeOption:
      """Fake mat-option supporting inner_text, aria-selected, and click."""

      def __init__(self, label: str, selected: bool):
        self._label = label
        self._selected = selected

      def inner_text(self) -> str:
        return f" {self._label} "

      def get_attribute(self, name: str) -> str:
        return "true" if name == "aria-selected" and self._selected else "false"

      def click(self) -> None:
        clicked.append(self._label)

    options = [
        _FakeOption("worker-0", selected=True),
        _FakeOption("worker-1", selected=True),
        _FakeOption("worker-2", selected=False),
        _FakeOption("worker/3", selected=False),
    ]

    class _MultiHostPage(_LoggingPage):
      """Page double returning scripted mat-option elements."""

      def locator(self, selector: str) -> _LoggingLocator:
        loc = super().locator(selector)
        if selector == "mat-option":
          loc.all = lambda: options  # type: ignore[method-assign]
        return loc

    page = _MultiHostPage(self.log)
    ui_helpers.select_hosts(page, "worker-0", "worker-2", "worker/3")

    self.assertEqual(clicked, ["worker-1", "worker-2", "worker/3"])
    visible_selectors = [
        entry[1].selector for entry in self._calls("to_be_visible")
    ]
    self.assertIn("mat-option", visible_selectors)
    clicks = [entry[1].selector for entry in self._calls("click")]
    self.assertIn(
        "sidenav .item-container:has-text('Hosts') mat-select[multiple]",
        clicks,
    )
    self.assertIn("button:has-text('Apply Host Selection')", clicks)
    (count_check,) = self._calls("to_have_count")
    self.assertEqual(
        (count_check[1].selector, count_check[2]), ("mat-option", (0,))
    )
    (contain_check,) = self._calls("to_contain_text")
    self.assertEqual(contain_check[2], ("Hosts (3)",))
    url_patterns = [entry[2][0] for entry in self._calls("to_have_url")]
    self.assertEqual(len(url_patterns), 3)
    for pat in url_patterns[:2]:
      self.assertRegex("?hosts=worker-0,worker-2&run=r", pat)
      self.assertRegex("?hosts=worker-0%2Cworker-2", pat)
    self.assertNotRegex("?hosts=worker-00,worker-2", url_patterns[0])
    self.assertNotRegex("?hosts=worker-0,worker-20", url_patterns[1])
    self.assertRegex("?hosts=worker-0,worker/3&run=r", url_patterns[2])
    self.assertRegex("?hosts=worker-0%2Cworker%2F3", url_patterns[2])

    with self.assertRaisesRegex(AssertionError, "at least one host"):
      ui_helpers.select_hosts(page)
    with self.assertRaisesRegex(AssertionError, "not found in dropdown"):
      ui_helpers.select_hosts(page, "worker-0", "worker-missing")

  def test_dropdown_ignores_a_failed_mouse_reset(self) -> None:
    """Verifies a mouse reset error after the dropdown closes is ignored."""
    self.page.mouse.move.side_effect = invariants.PlaywrightError("detached")
    ui_helpers.select_category_filter(self.page, "convolution fusion")

    self.assertEqual(
        self._actions(),
        [
            "to_be_visible",
            "click",
            "to_be_visible",
            "click",
            "to_have_count",
            "to_have_text",
        ],
    )
    (closed,) = self._calls("to_have_count")
    self.assertEqual((closed[1].selector, closed[2]), ("mat-option", (0,)))
    self.page.mouse.move.assert_called_once_with(0, 0)

  def test_expand_op_profile_row_checks_the_rendered_triangle(self) -> None:
    """Verifies a row counts as expanded only by its rendered triangle."""
    ui_helpers.expand_op_profile_row(self.page, "convolution fusion")

    self.assertEqual(
        self._actions(),
        ["to_be_visible", "click", "move", "to_have_text", "to_contain_text"],
    )
    (triangle,) = self._calls("to_have_text")
    self.assertEqual(triangle[2], ("\u25bc",))
    self.assertTrue(triangle[3]["use_inner_text"])
    (details,) = self._calls("to_contain_text")
    self.assertEqual(details[2], ("convolution fusion",))

  def test_plot_graph_node_waits_for_the_url_and_the_graph(self) -> None:
    """Verifies plotting waits for the node in the URL and a drawn node."""
    ui_helpers.plot_graph_node(self.page, "fusion.")

    self.assertEqual(
        self._actions(),
        ["to_be_visible", "click", "to_have_url", "to_be_visible", "move"],
    )
    (url_check,) = self._calls("to_have_url")
    url = url_check[2][0]
    self.assertRegex("/?run=r&node_name=fusion.12&module_name=m", url)
    self.assertNotRegex("/?node_name=fusion.12&module_name=m", url)
    self.assertNotRegex("/?run=r&node_name=add.3&module_name=fusion.12", url)

  def test_filter_table_rows_must_hide_rows_and_keep_matches(self) -> None:
    """Verifies the filter must hide shown rows and keep a matching one."""
    ui_helpers.filter_table_rows(self.page, "all-gather")

    self.assertEqual(
        self._actions(),
        [
            "to_be_visible",
            "fill",
            "blur",
            "to_have_count",
            "to_be_visible",
            "move",
        ],
    )
    (filtering,) = self._calls("filter")
    others, rows = filtering[1], filtering[2][0]
    self.assertRegex("%ALL-GATHER.3", filtering[3]["has_not_text"])
    before, after = self._calls("to_be_visible")
    self.assertIs(before[1], others)
    self.assertIs(after[1], rows)
    (hidden,) = self._calls("to_have_count")
    self.assertIs(hidden[1], others)
    self.assertEqual(hidden[2], (0,))
    (fill,) = self._calls("fill")
    self.assertEqual(fill[2], ("all-gather",))

  def test_sort_table_column_needs_an_unsorted_header(self) -> None:
    """Verifies sorting starts from an unsorted header and ends sorted."""
    ui_helpers.sort_table_column(self.page, "#Occurrences")

    self.assertEqual(
        self._actions(),
        [
            "to_be_visible",
            "not_to_have_class",
            "click",
            "to_have_class",
            "move",
        ],
    )
    (before,) = self._calls("not_to_have_class")
    (after,) = self._calls("to_have_class")
    self.assertEqual(before[2], after[2])
    sorted_class = after[2][0]
    self.assertRegex("header-cell sort-ascending", sorted_class)
    self.assertRegex("header-cell sort-descending", sorted_class)
    self.assertNotRegex("header-cell", sorted_class)

  def test_resolve_server_logdir_strips_plugins_profile_suffix(self) -> None:
    """Verifies server logdir resolves to the parent of plugins/profile."""
    self.assertEqual(
        ui_helpers.resolve_server_logdir("/tmp/xprof/demo/plugins/profile"),
        str(pathlib.Path("/tmp/xprof/demo")),
    )
    self.assertEqual(
        ui_helpers.resolve_server_logdir("/tmp/custom_runs"),
        "/tmp/custom_runs",
    )
    self.assertEqual(
        ui_helpers.resolve_server_logdir(
            "/tmp/xprof/demo/plugins/profile/tpu_training"
        ),
        "/tmp/xprof/demo/plugins/profile/tpu_training",
    )

  def test_resolve_artifacts_dir_falls_back_to_kokoro_artifacts_dir(
      self,
  ) -> None:
    """Verifies failure artifact dir resolution across CI and test env vars."""
    self.assertIsNone(ui_helpers.resolve_artifacts_dir({}))
    self.assertEqual(
        ui_helpers.resolve_artifacts_dir(
            {"KOKORO_ARTIFACTS_DIR": "/kokoro/out"}
        ),
        os.path.join("/kokoro/out", "ui_failure_artifacts"),
    )
    self.assertEqual(
        ui_helpers.resolve_artifacts_dir({
            "TEST_UNDECLARED_OUTPUTS_DIR": "/ci/undeclared",
            "KOKORO_ARTIFACTS_DIR": "/kokoro/out",
        }),
        "/ci/undeclared",
    )
    self.assertEqual(
        ui_helpers.resolve_artifacts_dir({
            "XPROF_UI_ARTIFACTS_DIR": "/explicit/ui_artifacts",
            "TEST_UNDECLARED_OUTPUTS_DIR": "/ci/undeclared",
            "KOKORO_ARTIFACTS_DIR": "/kokoro/out",
        }),
        "/explicit/ui_artifacts",
    )

  def test_open_tool_with_new_nav_checks_url_and_expanded_drawer(self) -> None:
    """Verifies open_tool_with_new_nav navigates with new_nav and checks DOM."""
    ui_helpers.open_tool_with_new_nav(
        self.page,
        "http://127.0.0.1:8791/",
        "/tmp/logdir/tpu_training",
        "tpu_training",
        "overview_page",
        host="worker-0",
    )

    (goto_call,) = self._calls("goto")
    parsed = urllib.parse.urlsplit(goto_call[2][0])
    self.assertEqual(
        urllib.parse.parse_qs(parsed.query),
        {
            "session_path": ["/tmp/logdir/tpu_training"],
            "run": ["tpu_training"],
            "tag": ["overview_page"],
            "host": ["worker-0"],
            "new_nav": ["true"],
        },
    )
    self.assertEqual(goto_call[3]["wait_until"], "domcontentloaded")

    tool_url_re, new_nav_re = [
        entry[2][0] for entry in self._calls("to_have_url")
    ]
    self.assertRegex(
        "http://127.0.0.1:8791/overview_page"
        "?run=tpu_training&tag=overview_page&new_nav=true",
        tool_url_re,
    )
    self.assertRegex("?run=r&new_nav=true", new_nav_re)
    self.assertRegex("?new_nav=1&run=r", new_nav_re)
    self.assertNotRegex("?new_nav=false", new_nav_re)
    self.assertNotRegex("?other_new_nav=true", new_nav_re)

    visible_selectors = [
        entry[1].selector for entry in self._calls("to_be_visible")
    ]
    self.assertIn(
        "rack-navigation-drawer rack-navigation-group", visible_selectors
    )
    self.assertIn("rack-navigation-drawer", visible_selectors)
    self.assertIn(
        "rack-navigation-drawer rack-navigation-group button.group-header",
        visible_selectors,
    )
    (not_collapsed_cls,) = self._calls("not_to_have_class")
    self.assertEqual(not_collapsed_cls[1].selector, "rack-navigation-drawer")
    self.assertRegex("foo collapsed bar", not_collapsed_cls[2][0])
    self.assertNotRegex("uncollapsed", not_collapsed_cls[2][0])
    (not_collapsed_attr,) = self._calls("not_to_have_attribute")
    self.assertEqual(not_collapsed_attr[1].selector, "rack-navigation-drawer")
    self.assertEqual(not_collapsed_attr[2][0], "collapsed")
    self.assertEqual(
        [(entry[1].selector, entry[2]) for entry in self._calls("to_have_css")],
        [
            ("rack-navigation-drawer", ("width", "240px")),
            ("mat-sidenav.new-nav-sidenav", ("width", "240px")),
        ],
    )
    (aria_check,) = self._calls("to_have_attribute")
    self.assertEqual(
        aria_check[1].selector,
        "rack-navigation-drawer rack-navigation-group button.group-header",
    )
    self.assertEqual(aria_check[2], ("aria-expanded", "true"))

  def test_toggle_new_nav_drawer_switches_and_verifies_states(self) -> None:
    """Verifies toggling new_nav drawer clicks only on state change."""
    expanded_page = _LoggingPage(
        self.log, attributes={("rack-navigation-drawer", "class"): ""}
    )
    ui_helpers.toggle_new_nav_drawer(expanded_page, "collapsed")
    self.assertEqual(
        [entry[1].selector for entry in self._calls("click")],
        ["button.sidenav-toggle-button"],
    )
    self.assertEqual(len(self._calls("move")), 1)
    self.assertEqual(
        [(entry[1].selector, entry[2]) for entry in self._calls("to_have_css")],
        [
            ("rack-navigation-drawer", ("width", "64px")),
            ("mat-sidenav.new-nav-sidenav", ("width", "64px")),
        ],
    )
    (collapsed_cls,) = self._calls("to_have_class")
    self.assertEqual(collapsed_cls[1].selector, "rack-navigation-drawer")
    (collapsed_attr,) = self._calls("to_have_attribute")
    self.assertEqual(collapsed_attr[2][0], "collapsed")
    (hidden_header,) = self._calls("to_be_hidden")
    self.assertEqual(
        hidden_header[1].selector,
        "rack-navigation-drawer rack-navigation-group button.group-header",
    )

    # Idempotent: requesting collapsed when already collapsed does not click.
    self.log.clear()
    collapsed_page = _LoggingPage(
        self.log, attributes={("rack-navigation-drawer", "class"): "collapsed"}
    )
    ui_helpers.toggle_new_nav_drawer(collapsed_page, "collapsed")
    self.assertEqual(self._calls("click"), [])
    self.assertEqual(
        [(entry[1].selector, entry[2]) for entry in self._calls("to_have_css")],
        [
            ("rack-navigation-drawer", ("width", "64px")),
            ("mat-sidenav.new-nav-sidenav", ("width", "64px")),
        ],
    )

    # Expanding from collapsed clicks once and ignores mouse reset errors.
    self.log.clear()
    collapsed_page.mouse.move.side_effect = invariants.PlaywrightError(
        "detached"
    )
    ui_helpers.toggle_new_nav_drawer(collapsed_page, "expanded")
    self.assertEqual(
        [entry[1].selector for entry in self._calls("click")],
        ["button.sidenav-toggle-button"],
    )
    self.assertEqual(
        [(entry[1].selector, entry[2]) for entry in self._calls("to_have_css")],
        [
            ("rack-navigation-drawer", ("width", "240px")),
            ("mat-sidenav.new-nav-sidenav", ("width", "240px")),
        ],
    )
    (aria_check,) = self._calls("to_have_attribute")
    self.assertEqual(aria_check[2], ("aria-expanded", "true"))

    # Empty string and "toggle" flip the current state.
    self.log.clear()
    ui_helpers.toggle_new_nav_drawer(expanded_page, "")
    self.assertEqual(
        self._calls("to_have_css")[0][2], ("width", "64px")
    )
    self.log.clear()
    ui_helpers.toggle_new_nav_drawer(collapsed_page, "toggle")
    self.assertEqual(
        self._calls("to_have_css")[0][2], ("width", "240px")
    )

    with self.assertRaisesRegex(
        ValueError, "Unsupported new nav drawer target state"
    ):
      ui_helpers.toggle_new_nav_drawer(expanded_page, "minimized")

  def test_open_empty_session_renders_empty_page_cleanly(self) -> None:
    """Verifies open_empty_session navigates to an empty dir and checks DOM."""
    with tempfile.TemporaryDirectory() as tmp:
      returned = ui_helpers.open_empty_session(
          self.page, "http://127.0.0.1:8791/", empty_dir=tmp, new_nav=True
      )
    self.assertEqual(returned, tmp)
    (goto_call,) = self._calls("goto")
    parsed = urllib.parse.urlsplit(goto_call[2][0])
    self.assertEqual(
        urllib.parse.parse_qs(parsed.query),
        {
            "session_path": [pathlib.Path(tmp).as_posix()],
            "run": ["empty"],
            "tag": ["overview_page"],
            "new_nav": ["true"],
        },
    )
    self.assertEqual(
        [entry[1].selector for entry in self._calls("to_be_visible")],
        ["empty-page", "empty-page button:has-text('CAPTURE PROFILE')"],
    )
    (contain_text,) = self._calls("to_contain_text")
    self.assertEqual(
        (contain_text[1].selector, contain_text[2]),
        ("empty-page", ("No profile data was found.",)),
    )
    (progress_count,) = self._calls("to_have_count")
    self.assertEqual(
        (progress_count[1].selector, progress_count[2]),
        ("mat-progress-bar", (0,)),
    )

    # Default empty_dir allocates a reusable empty directory without new_nav.
    self.log.clear()
    default_dir = ui_helpers.open_empty_session(
        self.page, "http://127.0.0.1:8791"
    )
    self.assertTrue(pathlib.Path(default_dir).is_dir())
    self.assertEqual(list(pathlib.Path(default_dir).iterdir()), [])
    self.assertEqual(
        ui_helpers.open_empty_session(self.page, "http://127.0.0.1:8791"),
        default_dir,
    )
    parsed_default = urllib.parse.urlsplit(self._calls("goto")[0][2][0])
    self.assertNotIn("new_nav", urllib.parse.parse_qs(parsed_default.query))


class HarnessInvariantsAndConftestTest(unittest.TestCase):
  """Hermetic unit tests for readiness polling, invariants, and conftest."""

  def _mock_http_response(
      self,
      status: int,
      body: bytes,
      headers: dict[str, str] | None = None,
  ) -> mock.MagicMock:
    """Returns a context-manager mock for `urllib.request.urlopen`."""
    resp = mock.MagicMock()
    resp.status = status
    resp.read.return_value = body
    msg = email.message.Message()
    for key, value in (headers or {}).items():
      msg[key] = value
    resp.headers = msg
    cm = mock.MagicMock()
    cm.__enter__.return_value = resp
    cm.__exit__.return_value = False
    return cm

  def test_is_server_ready_edge_cases(self) -> None:
    """Tests readiness polling across HTTP statuses, gzip, and errors."""
    with mock.patch.object(
        urllib.request,
        "urlopen",
        return_value=self._mock_http_response(200, b"ok"),
    ):
      self.assertTrue(ui_helpers.is_server_ready("http://127.0.0.1:9999"))

    http_404 = urllib.error.HTTPError(
        "http://127.0.0.1:9999", 404, "Not Found", email.message.Message(), None
    )
    self.addCleanup(http_404.close)
    with mock.patch.object(urllib.request, "urlopen", side_effect=http_404):
      self.assertTrue(ui_helpers.is_server_ready("http://127.0.0.1:9999"))
      self.assertFalse(
          ui_helpers.is_server_ready(
              "http://127.0.0.1:9999", expected_runs={"run_a"}
          )
      )

    http_500 = urllib.error.HTTPError(
        "http://127.0.0.1:9999",
        500,
        "Server Error",
        email.message.Message(),
        None,
    )
    self.addCleanup(http_500.close)
    with mock.patch.object(urllib.request, "urlopen", side_effect=http_500):
      self.assertFalse(ui_helpers.is_server_ready("http://127.0.0.1:9999"))

    gz_runs = gzip.compress(b'["run_a", "run_b"]')
    with mock.patch.object(
        urllib.request,
        "urlopen",
        return_value=self._mock_http_response(
            200, gz_runs, {"Content-Encoding": "gzip"}
        ),
    ) as mock_open:
      self.assertTrue(
          ui_helpers.is_server_ready(
              "http://127.0.0.1:9999/",
              expected_runs={"run_a"},
              profile_logdir="/tmp/flat",
          )
      )
      called_url = mock_open.call_args.args[0]
      self.assertIn("run_path=%2Ftmp%2Fflat", called_url)

    for bad_side_effect in (
        self._mock_http_response(202, b'["run_a"]'),
        self._mock_http_response(200, b"\x1f\x8bnot-valid-gzip"),
        self._mock_http_response(200, b"{not-json"),
        urllib.error.URLError("connection refused"),
    ):
      with mock.patch.object(
          urllib.request, "urlopen", side_effect=[bad_side_effect]
      ):
        self.assertFalse(
            ui_helpers.is_server_ready(
                "http://127.0.0.1:9999", expected_runs={"run_a"}
            )
        )

  def test_write_megascale_trace_synthesizes_tpu_plane_and_inherits_timestamp(
      self,
  ) -> None:
    """Verifies MegaScale writer synthesizes TPU plane and keeps timestamps."""
    # pylint: disable=protected-access
    xspace_cls, _ = ui_helpers._build_xspace_parser()
    # pylint: enable=protected-access
    base_space = xspace_cls()
    cpu = base_space.planes.add(id=1, name="/host:CPU")
    cpu.lines.add(id=1, name="Main", timestamp_ns=42000)

    with tempfile.TemporaryDirectory() as tmp:
      tmp_dir = pathlib.Path(tmp)
      base_path = tmp_dir / "base.xplane.pb"
      base_path.write_bytes(base_space.SerializeToString())
      out_path = tmp_dir / "mega.xplane.pb"

      ui_helpers.write_megascale_trace(out_path, base_path)
      result = xspace_cls.FromString(out_path.read_bytes())

    planes = {plane.name: plane for plane in result.planes}
    self.assertIn("/host:CPU", planes)
    self.assertIn("/device:TPU:0", planes)
    self.assertIn("/host:metadata", planes)
    cpu_mega = next(
        line for line in planes["/host:CPU"].lines if line.name == "MegaScale"
    )
    self.assertEqual(cpu_mega.timestamp_ns, 42000)
    tpu_lines = {line.name for line in planes["/device:TPU:0"].lines}
    self.assertEqual(tpu_lines, {"MegaScale", "XLA Modules", "XLA Ops"})

  def test_invariants_playwright_error_handling(self) -> None:
    """Verifies navigation errors are ignored while target crashes raise."""
    for msg in (
        "Execution context was destroyed, most likely because of a navigation",
        "Frame was detached",
        "Navigating frame was detached",
    ):
      nav_page = mock.MagicMock()
      nav_page.evaluate.side_effect = invariants.PlaywrightError(msg)
      self.assertEqual(invariants.check_no_sidenav_overlap(nav_page), [])
      self.assertEqual(invariants.check_no_horizontal_overflow(nav_page), [])

    retrying_page = mock.MagicMock()
    retrying_page.evaluate.return_value = ["overlap"]
    retrying_page.wait_for_function.return_value = None
    self.assertEqual(invariants.check_no_sidenav_overlap(retrying_page), [])

    for err_msg in (
        "Target page, context or browser has been closed",
        "Target closed",
    ):
      crash_page = mock.MagicMock()
      crash_page.evaluate.side_effect = invariants.PlaywrightError(err_msg)
      with self.assertRaises(invariants.PlaywrightError):
        invariants.check_no_sidenav_overlap(crash_page)
      with self.assertRaises(invariants.PlaywrightError):
        invariants.check_no_horizontal_overflow(crash_page)

  def _load_isolated_ui_module(
      self,
      filename: str,
      conftest_mod: types.ModuleType | None = None,
  ) -> types.ModuleType:
    """Loads a sibling Playwright UI module hermetically with stubbed deps."""
    module_path = pathlib.Path(__file__).with_name(filename)
    fake_playwright: Any = types.ModuleType("playwright")
    fake_sync_api: Any = types.ModuleType("playwright.sync_api")

    class _StubPage:
      pass

    class _StubCallInfo:

      def __class_getitem__(cls, _: Any) -> type["_StubCallInfo"]:
        return cls

    class _StubPlaywrightError(Exception):
      pass

    def _passthrough(*args: Any, **kwargs: Any) -> Any:
      if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
      return lambda fn: fn

    fake_sync_api.Browser = object
    fake_sync_api.Error = _StubPlaywrightError
    fake_sync_api.Locator = object
    fake_sync_api.Page = _StubPage
    fake_sync_api.Route = object
    fake_sync_api.expect = mock.MagicMock()
    fake_playwright.sync_api = fake_sync_api

    fake_pytest: Any = types.ModuleType("pytest")
    fake_pytest.fixture = _passthrough
    fake_pytest.hookimpl = _passthrough
    fake_pytest.mark = types.SimpleNamespace(
        parametrize=_passthrough,
        xfail=_passthrough,
        xdist_group=_passthrough,
    )
    fake_pytest.param = lambda *args, **kwargs: args
    fake_pytest.skip = mock.MagicMock()
    fake_pytest.Item = object
    fake_pytest.CallInfo = _StubCallInfo
    fake_pytest.FixtureRequest = object

    fake_report_mod: Any = types.ModuleType("tests.ui.sxs_report_generator")
    fake_report_mod.generate_sxs_html_report = mock.MagicMock()
    fake_report_mod.publish_report_artifact = mock.MagicMock()
    fake_journeys_mod: Any = types.ModuleType("tests.ui.test_user_journeys")
    fake_journeys_mod.dispatch_action = mock.MagicMock()
    fake_journeys_mod.JOURNEY_SCENARIOS = ()
    fake_journeys_mod.JourneyScenario = object

    fake_tests_pkg: Any = types.ModuleType("tests")
    fake_tests_pkg.__path__ = []
    fake_tests_ui_pkg: Any = types.ModuleType("tests.ui")
    fake_tests_ui_pkg.__path__ = [str(module_path.parent)]
    fake_tests_ui_pkg.invariants = invariants
    fake_tests_ui_pkg.journey_capture = journey_capture
    fake_tests_ui_pkg.sxs_diff_engine = sxs_diff_engine
    fake_tests_ui_pkg.sxs_report_generator = fake_report_mod
    fake_tests_ui_pkg.test_user_journeys = fake_journeys_mod
    fake_tests_ui_pkg.ui_helpers = ui_helpers
    fake_tests_pkg.ui = fake_tests_ui_pkg
    patched_modules: dict[str, types.ModuleType] = {
        "playwright": fake_playwright,
        "playwright.sync_api": fake_sync_api,
        "pytest": fake_pytest,
        "tests": fake_tests_pkg,
        "tests.ui": fake_tests_ui_pkg,
        "tests.ui.invariants": invariants,
        "tests.ui.journey_capture": journey_capture,
        "tests.ui.sxs_diff_engine": sxs_diff_engine,
        "tests.ui.sxs_report_generator": fake_report_mod,
        "tests.ui.test_user_journeys": fake_journeys_mod,
        "tests.ui.ui_helpers": ui_helpers,
    }
    if conftest_mod is not None:
      fake_tests_ui_pkg.conftest = conftest_mod
      patched_modules["tests.ui.conftest"] = conftest_mod

    spec = importlib.util.spec_from_file_location(
        f"_xprof_isolated_{module_path.stem}", module_path
    )
    if spec is None or spec.loader is None:
      self.fail(f"Could not create ModuleSpec for {module_path}")
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, patched_modules):
      spec.loader.exec_module(mod)
    return mod

  def _load_isolated_conftest(self) -> types.ModuleType:
    """Loads sibling `conftest.py` hermetically with stubbed pytest."""
    return self._load_isolated_ui_module("conftest.py")

  def test_conftest_browser_errors_artifacts_and_run_resolution(self) -> None:
    """Tests BrowserErrors, failure artifact dumps, and run resolution."""
    conftest_mod = self._load_isolated_conftest()

    tracker = conftest_mod.BrowserErrors(
        page_errors=["[UNHANDLED] boom"],
        http_errors=["[HTTP 500] GET /data/plugin/profile/data?run=r1"],
    )
    with self.assertRaisesRegex(AssertionError, r"HTTP 500"):
      tracker.assert_clean("tool_render")

    # Verify URL-scoped KNOWN_UPSTREAM_BUGS and BrowserErrors.ignoring().
    listeners: dict[str, Callable[[Any], None]] = {}
    scoped_page = types.SimpleNamespace(
        url="http://127.0.0.1:8000/?tag=overview_page",
        on=listeners.__setitem__,
    )
    url_tracker = conftest_mod.BrowserErrors()
    url_tracker.attach(scoped_page)
    listeners["console"](
        types.SimpleNamespace(
            type="error",
            text="Failed to load resource: net::ERR_FAILED",
            location={"url": "https://www.gstatic.com/charts/loader.js"},
        )
    )
    listeners["console"](
        types.SimpleNamespace(
            type="error",
            text=(
                "WARNING: All log messages before absl::InitializeLog() is"
                " called are written to STDERR"
            ),
            location={
                "url": (
                    "http://127.0.0.1:8000/data/plugin/profile/"
                    "trace_viewer_v2.js"
                )
            },
        )
    )
    url_tracker.assert_clean("gstatic_and_oss_absl_allowed")
    with mock.patch.object(conftest_mod.sys, "platform", "linux"):
      linux_args = conftest_mod.browser_type_launch_args({"args": ["--foo"]})
    self.assertIn("--foo", linux_args["args"])
    for flag in (
        "--enable-unsafe-webgpu",
        "--enable-unsafe-swiftshader",
        "--use-vulkan=swiftshader",
        "--disable-vulkan-surface",
        "--disable-gpu-watchdog",
        "--ignore-gpu-blocklist",
    ):
      self.assertIn(flag, linux_args["args"])
    with mock.patch.object(conftest_mod.sys, "platform", "darwin"):
      mac_args = conftest_mod.browser_type_launch_args({"args": ["--foo"]})
    self.assertEqual(mac_args, {"args": ["--foo"]})
    listeners["console"](
        types.SimpleNamespace(
            type="error",
            text="Failed to load resource: net::ERR_FAILED",
            location={"url": "http://127.0.0.1:8000/main.js"},
        )
    )
    with self.assertRaisesRegex(AssertionError, "Failed to load resource"):
      url_tracker.assert_clean("same_origin_blocked")
    data_url = "http://127.0.0.1:8000/data/plugin/profile/data"

    def _respond_503(run: str) -> None:
      listeners["response"](
          types.SimpleNamespace(
              status=503,
              url=f"{data_url}?run={run}",
              request=types.SimpleNamespace(method="GET"),
          )
      )

    with url_tracker.ignoring("HTTP 503", url_pattern="/data/plugin/profile"):
      _respond_503("r1")
    _respond_503("r2")
    self.assertEqual(
        url_tracker.unhandled_errors(),
        [
            "[ERROR] Failed to load resource: net::ERR_FAILED",
            f"[HTTP 503] GET {data_url}?run=r2",
        ],
    )

    with tempfile.TemporaryDirectory() as tmp:
      tmp_dir = pathlib.Path(tmp)
      art_dir = tmp_dir / "artifacts"
      page = mock.MagicMock()
      page.content.return_value = "<html><body>failed</body></html>"
      item = types.SimpleNamespace(
          nodeid="tests/ui/test_tools.py::test_case[param]",
          funcargs={"page": page, "browser_errors": tracker},
      )
      outcome = types.SimpleNamespace(
          get_result=lambda: types.SimpleNamespace(failed=True, when="call")
      )
      with (
          mock.patch.dict(os.environ, {"XPROF_UI_ARTIFACTS_DIR": str(art_dir)}),
          mock.patch.object(sys, "stderr", new_callable=io.StringIO),
      ):
        for _ in range(2):
          hook_gen = conftest_mod.pytest_runtest_makereport(item, None)
          next(hook_gen)
          with self.assertRaises(StopIteration):
            hook_gen.send(outcome)
      page.screenshot.assert_called_once()
      self.assertEqual(len(list(art_dir.glob("*.html"))), 1)
      console_files = list(art_dir.glob("*.console.log"))
      self.assertEqual(len(console_files), 1)
      self.assertIn("HTTP 500", console_files[0].read_text(encoding="utf-8"))

      src_dir = tmp_dir / "src_runs"
      trace_file = src_dir / "demo_run" / "host.xplane.pb"
      ui_helpers.write_empty_memory_trace(trace_file)

      synth_gen = conftest_mod.synthesized_logdir(str(src_dir))
      self.addCleanup(synth_gen.close)
      staged_dir = pathlib.Path(next(synth_gen))
      linked = staged_dir / "demo_run" / "host.xplane.pb"
      self.assertTrue(linked.is_symlink())
      self.assertEqual(linked.resolve(), trace_file.resolve())
      self.assertTrue((staged_dir / "multi-host").is_dir())
      resolver = conftest_mod.resolve_run_dir(
          str(src_dir), str(staged_dir), lambda name: f"resolved_{name}"
      )
      self.assertEqual(
          resolver("perf-v4"), ("perf-v4", str(staged_dir / "perf-v4"))
      )
      self.assertEqual(
          resolver("demo_run"),
          ("resolved_demo_run", str(src_dir / "resolved_demo_run")),
      )
      synth_gen.close()

      env_repo = tmp_dir / "custom_repo_root"
      env_repo.mkdir()
      rel_env_repo = os.path.relpath(env_repo, pathlib.Path.cwd())
      with mock.patch.dict(os.environ, {"XPROF_REPO_ROOT": rel_env_repo}):
        # pylint: disable=protected-access
        self.assertEqual(conftest_mod._find_repo_root(), env_repo.resolve())
        # pylint: enable=protected-access

      missing_repo = tmp_dir / "missing_repo_root"
      with mock.patch.dict(os.environ, {"XPROF_REPO_ROOT": str(missing_repo)}):
        # pylint: disable=protected-access
        self.assertNotEqual(
            conftest_mod._find_repo_root(), missing_repo.resolve()
        )
        # pylint: enable=protected-access

      fallback_root = tmp_dir / "fallback_srcdir"
      fallback_demo = fallback_root / "xprof" / "demo" / "plugins" / "profile"
      fallback_demo.mkdir(parents=True)
      with (
          mock.patch.object(
              conftest_mod, "__file__", str(tmp_dir / "conftest.py")
          ),
          mock.patch.dict(
              os.environ,
              {
                  "XPROF_LOGDIR": "",
                  "XPROF_REPO_ROOT": str(env_repo),
                  "TEST_SRCDIR": str(fallback_root),
              },
          ),
      ):
        # pylint: disable=protected-access
        self.assertEqual(
            conftest_mod._source_logdir(), str(fallback_demo.resolve())
        )
        # pylint: enable=protected-access

  def test_ui_suite_op_profile_visibility_and_run_tools_route_matching(
      self,
  ) -> None:
    """Verifies Op Profile visible row selector and run_tools slash matching."""
    conftest_mod = self._load_isolated_conftest()
    sweep_mod = self._load_isolated_ui_module(
        "test_tool_sweep.py", conftest_mod
    )
    self.assertEqual(
        sweep_mod.TOOL_CONTENT_SELECTORS["op_profile"],
        "op-table-entry .row:visible",
    )

    route_re = ui_helpers.RUN_TOOLS_ROUTE_RE
    slash_query_url = (
        "http://127.0.0.1:45983/data/plugin/profile/run_tools"
        "?session_path=/tmp/xprof_logdir/demo/plugins/profile/tpu-serving"
        "&run=tpu-serving"
    )
    self.assertIsNotNone(route_re.search(slash_query_url))
    self.assertIsNotNone(
        route_re.search("http://127.0.0.1:45983/data/plugin/profile/run_tools")
    )
    self.assertIsNotNone(
        route_re.search(
            "http://127.0.0.1:45983/tb/data/plugin/profile/run_tools#frag"
        )
    )
    self.assertIsNone(
        route_re.search(
            "http://127.0.0.1:45983/data/plugin/profile/run_tools_extra"
        )
    )
    self.assertIsNone(
        route_re.search(
            "http://127.0.0.1:45983/data/plugin/profile/hosts"
            "?session_path=/tmp/data/plugin/profile/run_tools"
        )
    )

    fake_page = mock.MagicMock()
    with mock.patch.object(ui_helpers.sync_api, "expect", create=True):
      with self.assertRaisesRegex(RuntimeError, "boom"):
        with ui_helpers.enabling_run_tool(fake_page, "inference_profile"):
          raise RuntimeError("boom")
    fake_page.route.assert_called_once()
    registered_re, enable_fn = fake_page.route.call_args.args
    self.assertIs(registered_re, route_re)
    fake_page.goto.assert_called_once_with("about:blank")
    fake_page.unroute.assert_called_once_with(route_re, enable_fn)

    fake_route = mock.MagicMock()
    fake_route.fetch.return_value = types.SimpleNamespace(
        status=200, json=lambda: ["overview_page", "op_profile"]
    )
    enable_fn(fake_route)
    fake_route.fulfill.assert_called_once_with(
        status=200,
        content_type="application/json",
        body=json.dumps(["overview_page", "op_profile", "inference_profile"]),
    )

    idempotent_route = mock.MagicMock()
    idempotent_route.fetch.return_value = types.SimpleNamespace(
        status=200, json=lambda: ["overview_page", "inference_profile"]
    )
    enable_fn(idempotent_route)
    idempotent_route.fulfill.assert_called_once_with(
        status=200,
        content_type="application/json",
        body=json.dumps(["overview_page", "inference_profile"]),
    )

    error_route = mock.MagicMock()
    error_route.fetch.return_value = types.SimpleNamespace(
        status=503, json=lambda: {"error": "unavailable"}
    )
    enable_fn(error_route)
    error_route.fulfill.assert_called_once_with(
        status=503,
        content_type="application/json",
        body=json.dumps({"error": "unavailable"}),
    )

    sxs_mod = self._load_isolated_ui_module("test_journey_sxs.py", conftest_mod)
    empty_dom = sxs_diff_engine.DomDiff(
        has_changes=False, unified_diff="", added_lines=0, deleted_lines=0
    )
    empty_net = sxs_diff_engine.NetworkDiff(
        has_changes=False, request_count_a=0, request_count_b=0
    )
    mask_wp = sxs_diff_engine.WaypointDiff(
        journey_name="j",
        waypoint_name="00_overview",
        visual=sxs_diff_engine.VisualDiff(
            diff_ratio=0.0,
            total_pixels=100,
            diff_pixels=0,
            mask_error="Mask covers >50% of page (60/100 px)",
        ),
        dom=empty_dom,
        network=empty_net,
        diff_hash="h",
    )
    decode_wp = sxs_diff_engine.WaypointDiff(
        journey_name="j",
        waypoint_name="00_overview",
        visual=sxs_diff_engine.VisualDiff(
            diff_ratio=1.0,
            total_pixels=10,
            diff_pixels=0,
            decode_error="cannot identify image file",
        ),
        dom=empty_dom,
        network=empty_net,
        diff_hash="h",
    )
    # pylint: disable=protected-access
    self.assertIn(
        "mask: Mask covers >50% of page", sxs_mod._describe_divergence(mask_wp)
    )
    self.assertIn(
        "decode: cannot identify image file",
        sxs_mod._describe_divergence(decode_wp),
    )
    # pylint: enable=protected-access

  def test_new_nav_multihost_memory_profile_and_overview_host_resolution(
      self,
  ) -> None:
    """Tests the new_nav multi-host memory_profile and overview UI test."""
    conftest_mod = self._load_isolated_conftest()
    ui_mod = self._load_isolated_ui_module(
        "test_data_consistency_and_edge_cases.py", conftest_mod
    )
    nav_page = mock.MagicMock()
    nav_page.request.get.side_effect = [
        types.SimpleNamespace(
            status=200,
            body=lambda: b'[{"p": {"host_count": "2"}}]',
            json=lambda: [{"p": {"host_count": "2"}}],
        ),
        types.SimpleNamespace(
            status=200,
            body=lambda: b'{"memoryProfileSnapshots": []}',
            json=lambda: {"memoryProfileSnapshots": []},
        ),
    ]
    opened_tools: list[tuple[str, str, dict[str, Any]]] = []

    def _record_open_tool(run_name: str, tool: str, **kwargs: Any) -> str:
      opened_tools.append((run_name, tool, kwargs))
      return run_name

    browser_errors = conftest_mod.BrowserErrors()
    with mock.patch.object(
        ui_mod, "assert_healthy", autospec=True
    ) as mock_healthy:
      ui_mod.test_new_nav_multihost_memory_profile_and_overview_host_resolution(
          nav_page,
          "http://127.0.0.1:45983",
          lambda run_name: (run_name, "/tmp/multi"),
          _record_open_tool,
          browser_errors,
      )
    self.assertEqual(
        opened_tools,
        [("multi-host", "overview_page", {"new_nav": "true"})],
    )
    self.assertEqual(
        mock_healthy.call_args_list,
        [
            mock.call(
                nav_page, browser_errors, "new_nav_multihost_memory_profile"
            ),
            mock.call(
                nav_page, browser_errors, "new_nav_multihost_return_overview"
            ),
        ],
    )
    request_queries = [
        urllib.parse.parse_qs(urllib.parse.urlsplit(call.args[0]).query)
        for call in nav_page.request.get.call_args_list
    ]
    self.assertEqual(
        request_queries,
        [
            {
                "run": ["multi-host"],
                "tag": ["overview_page"],
                "host": ["stale-host"],
                "session_path": ["/tmp/multi"],
            },
            {
                "run": ["multi-host"],
                "tag": ["memory_profile"],
                "host": ["ALL_HOSTS"],
                "session_path": ["/tmp/multi"],
            },
        ],
    )

    with mock.patch.object(conftest_mod.sys, "platform", "linux"):
      chromium_opts = conftest_mod.browser_type_launch_args(
          {
              "headless": True,
              "args": ["--existing-flag", "--enable-unsafe-webgpu"],
          },
          "chromium",
      )
      firefox_opts = conftest_mod.browser_type_launch_args(
          {"headless": True}, "firefox"
      )
    self.assertTrue(chromium_opts["headless"])
    self.assertIn("--existing-flag", chromium_opts["args"])
    self.assertEqual(chromium_opts["args"].count("--enable-unsafe-webgpu"), 1)
    for flag in conftest_mod.CHROMIUM_WEBGPU_ARGS:
      self.assertIn(flag, chromium_opts["args"])
    self.assertEqual(firefox_opts, {"headless": True})
    self.assertIn(
        ("ImGui_ImplWGPU_", "trace_viewer_v2.js"),
        conftest_mod.KNOWN_UPSTREAM_BUGS,
    )

    rendering_mod = self._load_isolated_ui_module(
        "test_tools_rendering.py", conftest_mod
    )
    # pylint: disable=protected-access
    self.assertIn(
        "dataset.offscreen = 'true'",
        rendering_mod._TRACE_VIEWER_V2_OFFSCREEN_INIT_SCRIPT,
    )
    self.assertIn("getImageData", rendering_mod._CANVAS_DISTINCT_COLORS_JS)
    self.assertIn(
        "requestAnimationFrame", rendering_mod._WAIT_FOR_WEBGPU_QUIET_JS
    )
    for golden_name in (
        "trace_viewer_v2_default.png",
        "trace_viewer_v2_search.png",
    ):
      golden_path = rendering_mod._GOLDENS_DIR / golden_name
      self.assertTrue(golden_path.is_file())
      fake_page = mock.MagicMock()
      fake_page.locator.return_value.first.screenshot.return_value = (
          golden_path.read_bytes()
      )
      rendering_mod._assert_matches_golden(fake_page, golden_name)
    # pylint: enable=protected-access

  def _load_isolated_user_journeys(
      self,
  ) -> tuple[types.ModuleType, types.ModuleType]:
    """Loads sibling `conftest.py` and `test_user_journeys.py` hermetically."""
    conftest_mod = self._load_isolated_conftest()
    journeys_mod = self._load_isolated_ui_module(
        "test_user_journeys.py", conftest_mod
    )
    return conftest_mod, journeys_mod

  def test_dispatch_open_new_nav_and_toggle_drawer(self) -> None:
    """Verifies OPEN_NEW_NAV and TOGGLE_NEW_NAV_DRAWER ActionType dispatch."""
    _, journeys_mod = self._load_isolated_user_journeys()
    action_type = journeys_mod.ActionType
    journey_step = journeys_mod.JourneyStep

    self.assertEqual(action_type.OPEN_NEW_NAV.value, "open_new_nav")
    self.assertEqual(
        action_type.TOGGLE_NEW_NAV_DRAWER.value, "toggle_new_nav_drawer"
    )

    with tempfile.TemporaryDirectory() as tmp:
      (pathlib.Path(tmp) / "tpu_training").mkdir()
      page = mock.MagicMock()

      with (
          mock.patch.object(
              journeys_mod, "open_tool_with_new_nav", autospec=True
          ) as m_nav,
          mock.patch.object(
              journeys_mod, "toggle_new_nav_drawer", autospec=True
          ) as m_toggle,
          mock.patch.object(
              journeys_mod, "open_empty_session", autospec=True
          ) as m_empty,
          mock.patch.object(
              journeys_mod, "_wait_for_tool_data", autospec=True
          ) as m_wait,
      ):
        journeys_mod.dispatch_action(
            page,
            "http://127.0.0.1:8791",
            tmp,
            journey_step(
                action=action_type.OPEN_NEW_NAV,
                target="tpu-training/overview_page?host=worker-0",
                expected_selector="overview-page",
            ),
        )
        m_nav.assert_called_once_with(
            page,
            "http://127.0.0.1:8791",
            os.path.join(tmp, "tpu_training"),
            "tpu_training",
            "overview_page",
            host="worker-0",
        )
        m_wait.assert_called_once_with(page, "overview_page")

        journeys_mod.dispatch_action(
            page,
            "http://127.0.0.1:8791",
            tmp,
            journey_step(
                action=action_type.OPEN_NEW_NAV,
                target="empty-session/overview_page",
                expected_selector="empty-page",
            ),
        )
        m_empty.assert_called_once_with(
            page, "http://127.0.0.1:8791", new_nav=True
        )

        for bad_target, pattern in (
            ("empty-session/hlo_stats", "Unsupported tool"),
            (
                "empty-session/overview_page?host=worker-0",
                "Unsupported query parameter",
            ),
            (
                "empty-session/overview_page?new_nav=false",
                "Contradictory new_nav",
            ),
        ):
          with self.subTest(bad_open_new_nav_target=bad_target):
            with self.assertRaisesRegex(ValueError, pattern):
              journeys_mod.dispatch_action(
                  page,
                  "http://127.0.0.1:8791",
                  tmp,
                  journey_step(
                      action=action_type.OPEN_NEW_NAV,
                      target=bad_target,
                      expected_selector="empty-page",
                  ),
              )

        for target, expected_state in (
            ("collapsed", "collapsed"),
            ("", "toggle"),
        ):
          with self.subTest(target=target):
            journeys_mod.dispatch_action(
                page,
                "http://127.0.0.1:8791",
                tmp,
                journey_step(
                    action=action_type.TOGGLE_NEW_NAV_DRAWER,
                    target=target,
                    expected_selector="overview-page",
                ),
            )
            self.assertEqual(
                m_toggle.call_args, mock.call(page, expected_state)
            )

  def test_dispatch_open_empty_session_parsing_and_validation(self) -> None:
    """Verifies OPEN_EMPTY_SESSION target parsing and validation."""
    _, journeys_mod = self._load_isolated_user_journeys()
    action_type = journeys_mod.ActionType
    journey_step = journeys_mod.JourneyStep

    self.assertEqual(action_type.OPEN_EMPTY_SESSION.value, "open_empty_session")
    page = mock.MagicMock()

    with tempfile.TemporaryDirectory() as tmp:
      for target, expected_new_nav in (
          ("", False),
          ("empty-session", False),
          ("?new_nav=true", True),
          ("empty-session?new_nav=1", True),
      ):
        with self.subTest(target=target):
          with mock.patch.object(
              journeys_mod, "open_empty_session", autospec=True
          ) as m_empty:
            journeys_mod.dispatch_action(
                page,
                "http://127.0.0.1:8791",
                tmp,
                journey_step(
                    action=action_type.OPEN_EMPTY_SESSION,
                    target=target,
                    expected_selector="empty-page",
                ),
            )
            m_empty.assert_called_once_with(
                page, "http://127.0.0.1:8791", new_nav=expected_new_nav
            )

      for bad_empty_target, pattern in (
          ("tpu-training", "Unsupported empty-session target"),
          ("?run=evil", "Reserved query parameter"),
          ("?foo=bar", "Unsupported query parameter"),
      ):
        with self.subTest(bad_target=bad_empty_target):
          with self.assertRaisesRegex(ValueError, pattern):
            journeys_mod.dispatch_action(
                page,
                "http://127.0.0.1:8791",
                tmp,
                journey_step(
                    action=action_type.OPEN_EMPTY_SESSION,
                    target=bad_empty_target,
                    expected_selector="empty-page",
                ),
            )

  def test_dispatch_goto_query_params_and_empty_session(self) -> None:
    """Verifies GOTO query parameters, empty-session routing, and validation."""
    _, journeys_mod = self._load_isolated_user_journeys()
    action_type = journeys_mod.ActionType
    journey_step = journeys_mod.JourneyStep

    with tempfile.TemporaryDirectory() as tmp:
      (pathlib.Path(tmp) / "tpu_training").mkdir()
      page = mock.MagicMock()

      with (
          mock.patch.object(
              journeys_mod, "open_empty_session", autospec=True
          ) as m_empty,
          mock.patch.object(
              journeys_mod, "assert_new_nav_drawer_state", autospec=True
          ) as m_drawer_state,
          mock.patch.object(
              journeys_mod, "_wait_for_tool_data", autospec=True
          ) as m_wait,
      ):
        journeys_mod.dispatch_action(
            page,
            "http://127.0.0.1:8791",
            tmp,
            journey_step(
                action=action_type.GOTO,
                target="tpu-training/overview_page?new_nav=true",
                expected_selector="overview-page",
            ),
        )
        page.goto.assert_called_once()
        goto_qs = urllib.parse.parse_qs(
            urllib.parse.urlsplit(page.goto.call_args.args[0]).query
        )
        self.assertEqual(goto_qs["new_nav"], ["true"])
        self.assertEqual(goto_qs["run"], ["tpu_training"])
        m_wait.assert_called_once_with(page, "overview_page")
        m_drawer_state.assert_called_once_with(page, collapsed=False)

        journeys_mod.dispatch_action(
            page,
            "http://127.0.0.1:8791",
            tmp,
            journey_step(
                action=action_type.GOTO,
                target="empty-session/overview_page",
                expected_selector="empty-page",
            ),
        )
        m_empty.assert_called_once_with(
            page, "http://127.0.0.1:8791", new_nav=False
        )

        journeys_mod.dispatch_action(
            page,
            "http://127.0.0.1:8791",
            tmp,
            journey_step(
                action=action_type.GOTO,
                target="empty-session/overview_page?new_nav=1",
                expected_selector="empty-page",
            ),
        )
        self.assertEqual(
            m_empty.call_args,
            mock.call(page, "http://127.0.0.1:8791", new_nav=True),
        )

        for bad_goto_target, pattern in (
            ("tpu-training/overview_page?run=evil", "Reserved query parameter"),
            ("empty-session/hlo_stats", "Unsupported tool"),
            (
                "empty-session/overview_page?host=worker-0",
                "Unsupported query parameter",
            ),
            ("empty-session/hlo_stats?host=worker-0", "Unsupported tool"),
        ):
          with self.subTest(bad_goto_target=bad_goto_target):
            with self.assertRaisesRegex(ValueError, pattern):
              journeys_mod.dispatch_action(
                  page,
                  "http://127.0.0.1:8791",
                  tmp,
                  journey_step(
                      action=action_type.GOTO,
                      target=bad_goto_target,
                      expected_selector="overview-page",
                  ),
              )

  def test_user_journey_state_machine_handles_empty_session_fixture(
      self,
  ) -> None:
    """Verifies state machine mounts empty fixtures and skips chart geometry."""
    conftest_mod, journeys_mod = self._load_isolated_user_journeys()
    action_type = journeys_mod.ActionType
    journey_step = journeys_mod.JourneyStep
    journey_scenario = journeys_mod.JourneyScenario

    empty_scenario = journey_scenario(
        id="resilience.empty_and_new_nav",
        fixture="empty-session",
        initial_tool="overview_page",
        steps=(
            journey_step(
                action=action_type.OPEN_EMPTY_SESSION,
                target="",
                expected_selector="empty-page",
            ),
            journey_step(
                action=action_type.OPEN_NEW_NAV,
                target="tpu-training/overview_page",
                expected_selector="overview-page",
                expected_url_substring="new_nav=true",
            ),
        ),
    )

    with tempfile.TemporaryDirectory() as tmp:
      (pathlib.Path(tmp) / "tpu_training").mkdir()
      page = mock.MagicMock()
      open_tool = mock.MagicMock()
      browser_errors = mock.create_autospec(
          conftest_mod.BrowserErrors, instance=True
      )
      with (
          mock.patch.object(
              journeys_mod, "open_empty_session", autospec=True
          ) as m_empty,
          mock.patch.object(
              journeys_mod, "open_tool_with_new_nav", autospec=True
          ) as m_nav,
          mock.patch.object(
              journeys_mod, "_wait_for_tool_data", autospec=True
          ) as m_wait,
          mock.patch.object(
              journeys_mod, "assert_component_geometry", autospec=True
          ) as m_geo,
          mock.patch.object(
              journeys_mod, "assert_healthy", autospec=True
          ) as m_healthy,
      ):
        journeys_mod.test_user_journey_state_machine(
            page,
            "http://127.0.0.1:8791",
            tmp,
            open_tool,
            browser_errors,
            empty_scenario,
        )
      open_tool.assert_not_called()
      self.assertEqual(
          m_empty.call_args_list,
          [
              mock.call(page, "http://127.0.0.1:8791"),
              mock.call(page, "http://127.0.0.1:8791", new_nav=False),
          ],
      )
      m_nav.assert_called_once_with(
          page,
          "http://127.0.0.1:8791",
          os.path.join(tmp, "tpu_training"),
          "tpu_training",
          "overview_page",
      )
      m_wait.assert_called_once_with(page, "overview_page")
      resolved_nav_step = journey_step(
          action=action_type.OPEN_NEW_NAV,
          target="tpu_training/overview_page",
          expected_selector="overview-page",
          expected_url_substring="new_nav=true",
      )
      m_geo.assert_called_once_with(
          page, "overview-page", f"step {resolved_nav_step}"
      )
      self.assertEqual(
          m_healthy.call_args_list,
          [
              mock.call(
                  page, context="initial load of resilience.empty_and_new_nav"
              ),
              mock.call(
                  page,
                  context=f"step 1/2 ({action_type.OPEN_EMPTY_SESSION} -> )",
                  allowed_overflow_selectors=None,
              ),
              mock.call(
                  page,
                  context=(
                      f"step 2/2 ({action_type.OPEN_NEW_NAV} ->"
                      " tpu_training/overview_page)"
                  ),
                  allowed_overflow_selectors=None,
              ),
          ],
      )
      browser_errors.assert_clean.assert_called_once_with(
          "Scenario resilience.empty_and_new_nav"
      )

  def test_journey_sxs_handles_empty_session_fixture(self) -> None:
    """Verifies SxS runner mounts empty-session fixtures without skipping."""
    conftest_mod, journeys_mod = self._load_isolated_user_journeys()
    sxs_mod = self._load_isolated_ui_module("test_journey_sxs.py", conftest_mod)
    empty_scenario = journeys_mod.JourneyScenario(
        id="resilience.empty_shell",
        fixture="empty-session",
        initial_tool="overview_page",
        steps=(),
    )

    fake_page = mock.MagicMock()
    fake_context = mock.MagicMock()
    fake_context.new_page.return_value = fake_page
    fake_browser = mock.MagicMock()
    fake_browser.new_context.return_value = fake_context
    fake_capture = journey_capture.WaypointCapture(
        name="00_overview_page",
        png_bytes=b"",
        html="<div>empty</div>",
        requests=[],
    )

    with tempfile.TemporaryDirectory() as tmp:
      with (
          mock.patch.object(
              sxs_mod, "open_empty_session", autospec=True
          ) as m_empty,
          mock.patch.object(
              sxs_mod,
              "capture_waypoint",
              autospec=True,
              return_value=fake_capture,
          ) as m_capture,
      ):
        # pylint: disable=protected-access
        captures = sxs_mod._walk_journey(
            fake_browser,
            "http://127.0.0.1:8791",
            tmp,
            empty_scenario,
            ["00_overview_page"],
        )
        # pylint: enable=protected-access
      m_empty.assert_called_once_with(fake_page, "http://127.0.0.1:8791")
      fake_page.goto.assert_not_called()
      self.assertEqual(captures, [fake_capture])
      m_capture.assert_called_once()

      collector: list[sxs_diff_engine.WaypointDiff] = []
      with (
          mock.patch.object(
              sxs_mod,
              "_walk_journey",
              autospec=True,
              return_value=[fake_capture],
          ) as m_walk,
          mock.patch.object(sxs_mod.pytest, "skip") as m_skip,
      ):
        sxs_mod.test_journey_capture_is_reproducible(
            fake_browser,
            "http://127.0.0.1:8791",
            "http://127.0.0.1:8791",
            tmp,
            collector,
            empty_scenario,
        )
      m_skip.assert_not_called()
      self.assertEqual(
          m_walk.call_args_list,
          [
              mock.call(
                  fake_browser,
                  "http://127.0.0.1:8791",
                  tmp,
                  empty_scenario,
                  ["00_overview_page"],
                  assert_browser_clean=True,
                  artifact_label="baseline",
              ),
              mock.call(
                  fake_browser,
                  "http://127.0.0.1:8791",
                  tmp,
                  empty_scenario,
                  ["00_overview_page"],
                  assert_browser_clean=True,
                  artifact_label="candidate",
              ),
          ],
      )
      self.assertEqual(len(collector), 1)
      self.assertEqual(collector[0].verdict, "SAME")

      missing_scenario = journeys_mod.JourneyScenario(
          id="missing.fixture",
          fixture="missing-run",
          initial_tool="overview_page",
          steps=(),
      )
      with (
          mock.patch.object(
              sxs_mod,
              "make_run_resolver",
              autospec=True,
              return_value=lambda name: name,
          ),
          mock.patch.object(
              sxs_mod.pytest, "skip", side_effect=RuntimeError("skipped")
          ) as m_skip_missing,
      ):
        with self.assertRaisesRegex(RuntimeError, "skipped"):
          sxs_mod.test_journey_capture_is_reproducible(
              fake_browser,
              "http://127.0.0.1:8791",
              "http://127.0.0.1:8791",
              tmp,
              [],
              missing_scenario,
          )
      m_skip_missing.assert_called_once()

  def test_diagnostic_journeys_includes_empty_session_shell(self) -> None:
    """Verifies empty-session SxS journey loads and resolves cleanly."""
    _, journeys_mod = self._load_isolated_user_journeys()
    by_id = {s.id: s for s in journeys_mod.JOURNEY_SCENARIOS}
    self.assertIn("resilience.empty_session_shell", by_id)

    scenario = by_id["resilience.empty_session_shell"]
    self.assertEqual(scenario.fixture, "empty-session")
    self.assertEqual(scenario.initial_tool, "overview_page")
    self.assertEqual(scenario.steps, ())
    self.assertEqual(
        sxs_diff_engine.waypoint_names(scenario), ["00_overview_page"]
    )

    with tempfile.TemporaryDirectory() as tmp:
      resolved = sxs_diff_engine.resolve_scenario_runs(
          scenario, sxs_diff_engine.make_run_resolver(tmp), logdir=tmp
      )
    self.assertEqual(resolved.fixture, "empty-session")
    self.assertEqual(resolved.initial_tool, "overview_page")
    self.assertEqual(resolved.steps, ())

  def test_empty_session_sxs_masks_distinct_temp_paths_with_zero_diffs(
      self,
  ) -> None:
    """Verifies distinct temporary empty-logdir paths produce 0 SxS diffs."""
    self.assertIn("sidenav .session-path", journey_capture.MASK_SELECTORS)
    self.assertIn(".version-label", journey_capture.MASK_SELECTORS)

    def _make_png(
        width: int,
        height: int,
        bg_rgba: tuple[int, int, int, int],
        *,
        patch_box: tuple[int, int, int, int] | None = None,
        patch_rgba: tuple[int, int, int, int] = (10, 20, 30, 255),
    ) -> bytes:
      def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

      ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
      rows: list[bytes] = []
      for y in range(height):
        row = bytearray([0])
        for x in range(width):
          in_patch = (
              patch_box is not None
              and patch_box[0] <= x < patch_box[2]
              and patch_box[1] <= y < patch_box[3]
          )
          row.extend(patch_rgba if in_patch else bg_rgba)
        rows.append(bytes(row))
      return (
          b"\x89PNG\r\n\x1a\n"
          + _chunk(b"IHDR", ihdr)
          + _chunk(b"IDAT", zlib.compress(b"".join(rows)))
          + _chunk(b"IEND", b"")
      )

    class _FakeEmptySessionPage:
      """Minimal Page double capturing NetworkRecorder and HTML sanitization."""

      def __init__(self, origin: str, session_dir: str) -> None:
        self._origin = origin
        self._session_dir = session_dir
        self._handlers: dict[str, list[Callable[[Any], None]]] = {}
        self.mask_selectors_seen: list[str] | None = None

      def on(self, event: str, handler: Callable[[Any], None]) -> None:
        self._handlers.setdefault(event, []).append(handler)

      def emit_response(self, path_and_query: str, status: int = 200) -> None:
        url = f"{self._origin}{path_and_query}"
        resp = types.SimpleNamespace(
            request=types.SimpleNamespace(method="GET", url=url),
            url=url,
            status=status,
        )
        for handler in self._handlers.get("response", []):
          handler(resp)

      def evaluate(self, script: str, arg: Any = None) -> str:
        del script
        if isinstance(arg, list):
          self.mask_selectors_seen = list(arg)
        encoded = urllib.parse.quote(self._session_dir, safe="")
        return (
            f'<html><body><app data-origin="{self._origin}"'
            f' data-url="{self._origin}/?session_path={encoded}&run=empty">'
            "<empty-page><h3>No profile data was found.</h3>"
            "<capture-profile><button>CAPTURE PROFILE</button>"
            "</capture-profile></empty-page></app></body></html>"
        )

    def _capture_side(
        origin: str, session_dir: str, png_bytes: bytes
    ) -> tuple[journey_capture.WaypointCapture, _FakeEmptySessionPage]:
      page = _FakeEmptySessionPage(origin, session_dir)
      recorder = journey_capture.NetworkRecorder(page)
      encoded = urllib.parse.quote(session_dir, safe="")
      page.emit_response(f"/data/plugin/profile/runs?session_path={encoded}")
      page.emit_response("/data/plugin/profile/config")
      # pylint: disable=protected-access
      html = journey_capture._normalized_html(page)
      # pylint: enable=protected-access
      return (
          journey_capture.WaypointCapture(
              name="00_overview_page",
              png_bytes=png_bytes,
              html=html,
              requests=recorder.drain(),
          ),
          page,
      )

    img_bytes = _make_png(8, 8, (255, 255, 255, 255))
    baseline, base_page = _capture_side(
        "http://127.0.0.1:18791",
        "/tmp/xprof_empty_session_baseline_1111",
        img_bytes,
    )
    candidate, cand_page = _capture_side(
        "http://127.0.0.1:28791",
        "/tmp/xprof_empty_session_candidate_2222",
        img_bytes,
    )

    self.assertEqual(
        base_page.mask_selectors_seen, list(journey_capture.MASK_SELECTORS)
    )
    self.assertEqual(
        cand_page.mask_selectors_seen, list(journey_capture.MASK_SELECTORS)
    )
    self.assertNotIn("baseline_1111", baseline.html)
    self.assertNotIn("candidate_2222", candidate.html)
    self.assertIn("session_path=<masked>", baseline.html)
    self.assertEqual(
        baseline.requests,
        [
            {
                "method": "GET",
                "url": "/data/plugin/profile/runs?session_path=<masked>",
                "status": 200,
            },
            {
                "method": "GET",
                "url": "/data/plugin/profile/config",
                "status": 200,
            },
        ],
    )
    self.assertEqual(baseline.requests, candidate.requests)

    engine = sxs_diff_engine.SxsDiffEngine(approved_manifest_path="")
    diff = engine.evaluate_waypoint(
        journey_name="resilience.empty_session_shell",
        waypoint_name=baseline.name,
        img_a=baseline.png_bytes,
        img_b=candidate.png_bytes,
        html_a=baseline.html,
        html_b=candidate.html,
        requests_a=baseline.requests,
        requests_b=candidate.requests,
        mask_boxes_a=baseline.mask_boxes,
        mask_boxes_b=candidate.mask_boxes,
    )
    self.assertEqual(diff.verdict, "SAME")
    self.assertEqual(diff.visual.diff_pixels, 0)
    self.assertIsNone(diff.visual.decode_error)
    self.assertIsNone(diff.visual.mask_error)
    self.assertFalse(diff.dom.has_changes)
    self.assertFalse(diff.network.has_changes)

    # Confirm a localized pixel delta is flagged when unmasked and excluded when
    # covered by a mask box (within SxsDiffEngine's <=50% mask-area limit).
    patch_box = (0, 0, 2, 2)
    patched_img_bytes = _make_png(
        8, 8, (255, 255, 255, 255), patch_box=patch_box
    )
    unmasked_diff = engine.evaluate_waypoint(
        journey_name="resilience.empty_session_shell",
        waypoint_name=baseline.name,
        img_a=img_bytes,
        img_b=patched_img_bytes,
        html_a=baseline.html,
        html_b=candidate.html,
        requests_a=baseline.requests,
        requests_b=candidate.requests,
    )
    self.assertEqual(unmasked_diff.verdict, "CHANGED")
    self.assertEqual(unmasked_diff.visual.diff_pixels, 4)

    masked_diff = engine.evaluate_waypoint(
        journey_name="resilience.empty_session_shell",
        waypoint_name=baseline.name,
        img_a=img_bytes,
        img_b=patched_img_bytes,
        html_a=baseline.html,
        html_b=candidate.html,
        requests_a=baseline.requests,
        requests_b=candidate.requests,
        mask_boxes_a=(patch_box,),
        mask_boxes_b=(patch_box,),
    )
    self.assertEqual(masked_diff.verdict, "SAME")
    self.assertEqual(masked_diff.visual.diff_pixels, 0)
    self.assertIsNone(masked_diff.visual.mask_error)


if __name__ == "__main__":
  if absltest is not None:
    absltest.main()
  else:
    unittest.main()
