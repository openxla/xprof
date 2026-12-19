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


def _clear_server_caches(run_dir: pathlib.Path) -> None:
  """Removes derived XProf server cache files while keeping `*.xplane.pb`."""
  for child in run_dir.iterdir():
    if child.is_file() and not child.name.endswith(".xplane.pb"):
      child.unlink()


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

  def _fetch_profile_json(self, endpoint: str, **params: str) -> Any:
    """Fetches JSON from a profile endpoint and asserts HTTP 200."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    assert self.server_url is not None
    url = (
        f"{self.server_url.rstrip('/')}/data/plugin/profile/{endpoint}"
        f"?{urllib.parse.urlencode(params)}"
    )
    with urllib.request.urlopen(url, timeout=10.0) as resp:
      self.assertEqual(resp.status, 200)
      raw = resp.read()
      if (
          raw.startswith(b"\x1f\x8b")
          or resp.headers.get("Content-Encoding") == "gzip"
      ):
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))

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

      tools = self._fetch_profile_json(
          "run_tools", run="megascale-2host", session_path=str(mega_dir)
      )
      self.assertIn("megascale_stats", tools)

      for host in ("ALL_HOSTS", "mega-node-0"):
        payload = self._fetch_profile_json(
            "data",
            run="megascale-2host",
            tag="megascale_stats",
            host=host,
            session_path=str(mega_dir),
        )
        self.assertIn("all_reduce_dcn_0", json.dumps(payload))

      mem_all_hosts = self._fetch_profile_json(
          "data",
          run="megascale-2host",
          tag="memory_profile",
          host="ALL_HOSTS",
          session_path=str(mega_dir),
      )
      self.assertIsInstance(mem_all_hosts, dict)
      mem_no_host = self._fetch_profile_json(
          "data",
          run="megascale-2host",
          tag="memory_profile",
          session_path=str(mega_dir),
      )
      self.assertIsInstance(mem_no_host, dict)

      for ov_host in ("stale-host", "mega-node-0"):
        ov_payload = self._fetch_profile_json(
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
          _clear_server_caches(mega_dir)
          op_payload = self._fetch_profile_json(
              "data",
              run="megascale-2host",
              tag="op_profile",
              session_path=str(mega_dir),
              **op_profile_params,
          )
          self.assertIsInstance(op_payload, dict)
          self.assertTrue((mega_dir / "ALL_HOSTS.op_stats_v2.pb").is_file())
          ov_after_op = self._fetch_profile_json(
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
      _clear_server_caches(mega_dir)
      recomputed = self._fetch_profile_json(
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
      tpu_base_tools = self._fetch_profile_json(
          "run_tools",
          run="megascale-tpu-base",
          session_path=str(tpu_only_mega_dir),
      )
      self.assertIn("megascale_stats", tpu_base_tools)
      tpu_base_data = self._fetch_profile_json(
          "data",
          run="megascale-tpu-base",
          tag="megascale_stats",
          host="mega-node-0",
          session_path=str(tpu_only_mega_dir),
      )
      self.assertIn("all_reduce_dcn_0", json.dumps(tpu_base_data))

      serving_dir = flat_logdir / "tpu-serving"
      serving_data = self._fetch_profile_json(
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

  def test_kernel_viewer_fixture_serves_http_200_list_and_trace(self) -> None:
    """Verifies WSGI server serves HTTP 200 responses for kernel-viewer runs."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    with tempfile.TemporaryDirectory() as tmp:
      flat_logdir = pathlib.Path(tmp) / "kernel_runs"
      flat_logdir.mkdir()
      ui_helpers.stage_synthesized_runs(flat_logdir)
      self.assertTrue(
          ui_helpers.is_server_ready(
              self.server_url, {"kernel-viewer"}, str(flat_logdir)
          )
      )
      kernel_dir = flat_logdir / "kernel-viewer"

      tools = self._fetch_profile_json(
          "run_tools", run="kernel-viewer", session_path=str(kernel_dir)
      )
      overview_payload = self._fetch_profile_json(
          "data",
          run="kernel-viewer",
          tag="overview_page",
          host="kernel-node-0",
          session_path=str(kernel_dir),
      )
      self.assertIsInstance(overview_payload, list)

      kernel_trace = kernel_dir / "kernel-node-0.xplane.pb"
      # pylint: disable=protected-access
      xspace_cls, _ = ui_helpers._build_xspace_parser()
      # pylint: enable=protected-access
      has_metadata_plane = any(
          plane.name == "/host:metadata"
          for plane in xspace_cls.FromString(kernel_trace.read_bytes()).planes
      )

      if not has_metadata_plane:
        self.assertNotIn("kernel_viewer", tools)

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
          "kernel-viewer",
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

  def test_write_kernel_viewer_trace_creates_compact_fixture(self) -> None:
    """Verifies write_kernel_viewer_trace writes a compact TPU XSpace trace."""
    xspace_cls, _ = ui_helpers._build_xspace_parser()
    with tempfile.TemporaryDirectory() as tmp:
      kernel_trace = pathlib.Path(tmp) / "kernel-viewer" / "node-0.xplane.pb"
      ui_helpers.write_kernel_viewer_trace(kernel_trace)
      # Calling again when the parent directory already exists must succeed.
      ui_helpers.write_kernel_viewer_trace(kernel_trace)
      raw_bytes = kernel_trace.read_bytes()
      self.assertGreater(len(raw_bytes), 0)
      self.assertLess(len(raw_bytes), 32 * 1024)

      kernel_space = xspace_cls.FromString(raw_bytes)
      kernel_planes = {plane.name: plane for plane in kernel_space.planes}
      self.assertTrue(
          {"/host:CPU", "/device:TPU:0"}.issubset(kernel_planes)
      )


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

  def __init__(self, log: list[_LogEntry], selector: str):
    self.log = log
    self.selector = selector
    self.first = self

  def locator(self, selector: str) -> "_LoggingLocator":
    return _LoggingLocator(self.log, f"{self.selector} {selector}")

  def filter(self, **kwargs: Any) -> "_LoggingLocator":
    matches = _LoggingLocator(self.log, self.selector)
    self.log.append(("filter", matches, (self,), kwargs))
    return matches

  def get_attribute(self, name: str) -> str | None:
    del name
    return "mat-drawer-opened"

  def click(self) -> None:
    self.log.append(("click", self, (), {}))

  def fill(self, value: str) -> None:
    self.log.append(("fill", self, (value,), {}))

  def blur(self) -> None:
    self.log.append(("blur", self, (), {}))


class _LoggingPage:
  """Page double whose locators and mouse write to one log."""

  def __init__(self, log: list[_LogEntry]):
    self.log = log
    self.mouse = mock.Mock()
    self.mouse.move.side_effect = lambda *xy: log.append(("move", None, xy, {}))

  def locator(self, selector: str) -> _LoggingLocator:
    return _LoggingLocator(self.log, selector)

  frame_locator = locator


class _KernelLocator(_LoggingLocator):
  """Locator double with configurable attributes, boxes, and text."""

  def __init__(
      self,
      log: list[_LogEntry],
      selector: str,
      page: "_KernelPage",
  ):
    super().__init__(log, selector)
    self._page = page

  def locator(self, selector: str) -> "_KernelLocator":
    return _KernelLocator(self.log, f"{self.selector} {selector}", self._page)

  def filter(self, **kwargs: Any) -> "_KernelLocator":
    matches = _KernelLocator(self.log, self.selector, self._page)
    self.log.append(("filter", matches, (self,), kwargs))
    return matches

  def get_attribute(self, name: str) -> str | None:
    return self._page.lookup("attrs", (self.selector, name), None)

  def bounding_box(self) -> dict[str, float] | None:
    return self._page.lookup("bboxes", self.selector, None)

  def inner_text(self) -> str:
    return self._page.lookup("texts", self.selector, "")

  def hover(self) -> None:
    self.log.append(("hover", self, (), {}))

  def dispatch_event(self, event_type: str) -> None:
    self.log.append(("dispatch_event", self, (event_type,), {}))


class _KernelPage(_LoggingPage):
  """Page double backed by per-selector lookup tables for kernel viewer."""

  def __init__(self, log: list[_LogEntry], **tables: dict[Any, Any]):
    super().__init__(log)
    self._tables = tables
    self.mouse.down.side_effect = lambda: log.append(("down", None, (), {}))
    self.mouse.up.side_effect = lambda: log.append(("up", None, (), {}))
    self.mouse.click.side_effect = lambda *xy: log.append(
        ("mclick", None, xy, {})
    )

  def locator(self, selector: str) -> _KernelLocator:
    return _KernelLocator(self.log, selector, self)

  def evaluate(self, expression: str, arg: Any = None) -> Any:
    self.log.append(("evaluate", None, (expression, arg), {}))
    return self.lookup("evals", arg, None)

  def lookup(self, table: str, key: Any, default: Any) -> Any:
    value = self._tables.get(table, {}).get(key, default)
    return value() if callable(value) else value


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

  def _run_kernel_helper(
      self, helper: Callable[..., None], target: str, **tables: Any
  ) -> list[str]:
    self.log.clear()
    helper(_KernelPage(self.log, **tables), target)
    return [entry[1].selector for entry in self._calls("click")]

  def _assert_waited_for_kernel_trace_loaded(self, call: _LogEntry) -> None:
    self.assertEqual(
        call[1].selector, "static-kernel-viewer trace-viewer-container"
    )
    self.assertEqual(call[3]["timeout"], 15000)
    self.assertRegex("trace-loaded", call[2][0])
    self.assertNotRegex("not-trace-loaded", call[2][0])

  def _assert_tour_button_clicked(
      self, clicks: list[str], expected_button: str
  ) -> None:
    """Asserts trace/tour open waits, button click, and pointer reset."""
    tour_root = "static-kernel-viewer kernel-viewer-tour .tour-root"
    tour_card = f"{tour_root} .tour-card"
    self.assertEqual(clicks, [expected_button])
    vis_calls = self._calls("to_be_visible")
    self.assertEqual(
        [entry[1].selector for entry in vis_calls],
        [tour_card, expected_button],
    )
    self.assertEqual(vis_calls[0][3]["timeout"], 10000)
    self.assertEqual([entry[2] for entry in self._calls("move")], [(0, 0)])
    class_calls = self._calls("to_have_class")
    self.assertEqual(len(class_calls), 2)
    self._assert_waited_for_kernel_trace_loaded(class_calls[0])
    self.assertEqual(class_calls[1][1].selector, tour_root)
    self.assertEqual(class_calls[1][3]["timeout"], 10000)
    self.assertRegex("open", class_calls[1][2][0])
    self.assertNotRegex("not-open", class_calls[1][2][0])

  def test_toggle_kernel_rail_pins_filters_and_groups(self) -> None:
    """Verifies rail pin, filters panel, and group header state checks."""
    rail = "static-kernel-viewer nav.kernel-rail"
    pin_button = f"{rail} button.pin-button"
    filter_button = f"{rail} button.filter-button"
    filter_panel = f"{rail} #skv-filter-panel"
    group_header = f"{rail} button.group-header:visible"
    pinned_attrs = {(rail, "class"): "expanded pinned"}

    def _check(
        case: str,
        target: str,
        attrs: dict[tuple[str, str], str],
        expected_clicks: list[str],
        expected_attribute: tuple[str, str],
        visible_selectors: tuple[str, ...],
        *,
        expected_classes: tuple[str, ...] = ("pinned", "expanded"),
        excluded_classes: tuple[str, ...] = (),
        expected_count: tuple[str, int] | None = None,
    ) -> None:
      with self.subTest(case=case):
        clicks = self._run_kernel_helper(
            ui_helpers.toggle_kernel_rail, target, attrs=attrs
        )
        self.assertEqual(clicks, expected_clicks)
        self.assertEqual(
            self._calls("to_have_attribute")[-1][2], expected_attribute
        )
        self.assertEqual(
            [entry[1].selector for entry in self._calls("to_be_visible")],
            list(visible_selectors),
        )
        self.assertEqual(
            [entry[2] for entry in self._calls("move")],
            [(0, 0)] * len(expected_clicks),
        )
        class_calls = self._calls("to_have_class")
        self._assert_waited_for_kernel_trace_loaded(class_calls[0])
        for patterns, tokens in (
            ([entry[2][0] for entry in class_calls[1:]], expected_classes),
            (
                [entry[2][0] for entry in self._calls("not_to_have_class")],
                excluded_classes,
            ),
        ):
          self.assertEqual(len(patterns), len(tokens))
          for token, pattern in zip(tokens, patterns, strict=True):
            self.assertRegex(f"a {token} b", pattern)
            self.assertNotRegex(f"rail-{token}", pattern)
        if expected_count is not None:
          count_call = self._calls("to_have_count")[-1]
          self.assertEqual(
              (count_call[1].selector, count_call[2][0]), expected_count
          )

    _check(
        "pin",
        "pin",
        {(rail, "class"): "kernel-rail"},
        [pin_button],
        ("aria-pressed", "true"),
        (rail, pin_button),
    )
    _check(
        "pin_noop",
        "pin",
        pinned_attrs,
        [],
        ("aria-pressed", "true"),
        (rail,),
    )
    _check(
        "unpin",
        "unpin",
        pinned_attrs,
        [pin_button],
        ("aria-pressed", "false"),
        (rail, pin_button),
        expected_classes=(),
        excluded_classes=("pinned",),
    )
    _check(
        "unpin_noop",
        "unpin",
        {(rail, "class"): "kernel-rail"},
        [],
        ("aria-pressed", "false"),
        (rail,),
        expected_classes=(),
        excluded_classes=("pinned",),
    )
    _check(
        "open_filters_pins_peeking_rail",
        "filters",
        {
            (rail, "class"): "expanded",
            (filter_button, "aria-expanded"): "false",
        },
        [pin_button, filter_button],
        ("aria-expanded", "true"),
        (rail, pin_button, filter_button, filter_panel),
    )
    _check(
        "close_filters_when_pinned",
        "filters",
        {**pinned_attrs, (filter_button, "aria-expanded"): "true"},
        [filter_button],
        ("aria-expanded", "false"),
        (rail, filter_button),
        expected_count=(filter_panel, 0),
    )
    _check(
        "collapse_group",
        "Compute",
        {**pinned_attrs, (group_header, "aria-expanded"): "true"},
        [group_header],
        ("aria-expanded", "false"),
        (rail, group_header),
        expected_classes=("pinned", "expanded", "collapsed"),
    )
    filters = self._calls("filter")
    self.assertEqual(filters[0][1].selector, ".group-name")
    self.assertEqual(filters[0][3]["has_text"], "Compute")
    self.assertEqual(filters[1][3]["has"].selector, ".group-name")
    _check(
        "expand_group",
        "Compute",
        {**pinned_attrs, (group_header, "aria-expanded"): "false"},
        [group_header],
        ("aria-expanded", "true"),
        (rail, group_header),
        excluded_classes=("collapsed",),
    )

  def test_kernel_rail_dismisses_auto_opened_tour_before_clicking(self) -> None:
    """Verifies rail helpers wait for trace load and dismiss an open tour."""
    trace_viewer = "static-kernel-viewer trace-viewer-container"
    tour_root = "static-kernel-viewer kernel-viewer-tour .tour-root"
    close_button = f"{tour_root} .tour-card button.close-button"
    rail = "static-kernel-viewer nav.kernel-rail"
    pin_button = f"{rail} button.pin-button"
    kernel_row = f"{rail} button.kernel-row:visible"

    def _read_tour_class(raw_classes: str) -> Callable[[], str]:
      def _reader() -> str:
        self.assertTrue(
            any(
                entry[0] == "to_have_class"
                and entry[1].selector == trace_viewer
                for entry in self.log
            ),
            "Expected trace-loaded wait before reading tour_root class.",
        )
        return raw_classes

      return _reader

    for helper, target, tour_classes, expected_clicks in (
        (
            ui_helpers.toggle_kernel_rail,
            "pin",
            "tour-root open",
            [close_button, pin_button],
        ),
        (
            ui_helpers.toggle_kernel_rail,
            "pin",
            "tour-root open closing",
            [pin_button],
        ),
        (
            ui_helpers.select_kernel_rail_item,
            "flash_attn",
            "tour-root open",
            [close_button, pin_button, kernel_row],
        ),
    ):
      with self.subTest(helper=helper.__name__, tour_classes=tour_classes):
        clicks = self._run_kernel_helper(
            helper,
            target,
            attrs={(tour_root, "class"): _read_tour_class(tour_classes)},
        )
        self.assertEqual(clicks, expected_clicks)
        self._assert_waited_for_kernel_trace_loaded(
            self._calls("to_have_class")[0]
        )
        closed_calls = self._calls("not_to_have_class")
        self.assertEqual(
            [entry[1].selector for entry in closed_calls],
            [tour_root, tour_root],
        )
        self.assertRegex("open", closed_calls[0][2][0])
        self.assertRegex("closing", closed_calls[1][2][0])
        self.assertLess(
            self.log.index(closed_calls[-1]),
            next(
                i
                for i, entry in enumerate(self.log)
                if entry[0] == "click" and entry[1].selector == pin_button
            ),
        )

  def test_select_kernel_rail_item_expands_rail_and_verifies_tab(self) -> None:
    """Verifies rail item selection pins rail, scopes name, and checks tab."""
    rail = "static-kernel-viewer nav.kernel-rail"
    pin_button = f"{rail} button.pin-button"
    kernel_row = f"{rail} button.kernel-row:visible"
    clicks = self._run_kernel_helper(
        ui_helpers.select_kernel_rail_item, "flash_attn"
    )
    self.assertEqual(clicks, [pin_button, kernel_row])
    self.assertEqual(
        [entry[1].selector for entry in self._calls("to_be_visible")],
        [rail, pin_button, kernel_row],
    )
    self.assertEqual(
        [entry[2] for entry in self._calls("move")], [(0, 0), (0, 0)]
    )
    filters = self._calls("filter")
    self.assertEqual(filters[0][1].selector, ".kernel-name")
    self.assertEqual(filters[0][3]["has_text"], "flash_attn")
    self.assertEqual(filters[1][3]["has"].selector, ".kernel-name")
    self.assertEqual(
        self._calls("to_have_attribute")[-1][2], ("aria-current", "true")
    )
    self.assertEqual(
        self._calls("to_contain_text")[-1][2], ("flash_attn",)
    )
    class_calls = self._calls("to_have_class")
    self._assert_waited_for_kernel_trace_loaded(class_calls[0])
    self._assert_waited_for_kernel_trace_loaded(class_calls[-1])
    self.assertEqual(self.log[-1], class_calls[-1])

  def test_control_kernel_viewer_tour_start(self) -> None:
    """Verifies guided tour start, idempotent step-1 check, and restart."""
    trace_viewer = "static-kernel-viewer trace-viewer-container"
    tour_root = "static-kernel-viewer kernel-viewer-tour .tour-root"
    tour_card = f"{tour_root} .tour-card"
    tour_button = "static-kernel-viewer button.tour-button"
    step_count = f"{tour_card} .step-count"
    close_button = f"{tour_card} button.close-button"

    for (
        classes,
        current_step,
        expected_clicks,
        expected_visible,
        expected_excluded,
    ) in (
        (None, None, [tour_button], [tour_button, tour_card], ("closing",)),
        ("tour-root open", "1 of 4", [], [tour_card], ("closing",)),
        (
            "tour-root open",
            "2 of 4",
            [close_button, tour_button],
            [close_button, tour_button, tour_card],
            ("open", "closing", "closing"),
        ),
        (
            "tour-root open closing",
            None,
            [tour_button],
            [tour_button, tour_card],
            ("open", "closing", "closing"),
        ),
    ):
      with self.subTest(start_classes=classes, current_step=current_step):
        def _read_tour_root_class(
            raw_classes: str | None = classes,
        ) -> str | None:
          self.assertTrue(
              any(
                  entry[0] == "to_have_class"
                  and entry[1].selector == trace_viewer
                  for entry in self.log
              ),
              "Expected trace-loaded wait before reading tour_root class.",
          )
          return raw_classes

        attrs = {(tour_root, "class"): _read_tour_root_class}
        texts = {} if current_step is None else {step_count: current_step}
        clicks = self._run_kernel_helper(
            ui_helpers.control_kernel_viewer_tour,
            "start",
            attrs=attrs,
            texts=texts,
        )
        self.assertEqual(clicks, expected_clicks)
        self.assertEqual(
            [entry[1].selector for entry in self._calls("to_be_visible")],
            expected_visible,
        )
        self.assertEqual(
            [entry[2] for entry in self._calls("move")],
            [(0, 0)] * len(expected_clicks),
        )
        class_calls = self._calls("to_have_class")
        self.assertEqual(len(class_calls), 2)
        self._assert_waited_for_kernel_trace_loaded(class_calls[0])
        self.assertEqual(class_calls[1][1].selector, tour_root)
        self.assertRegex("open", class_calls[1][2][0])
        self.assertNotRegex("not-open", class_calls[1][2][0])
        not_class_patterns = [
            entry[2][0] for entry in self._calls("not_to_have_class")
        ]
        self.assertEqual(len(not_class_patterns), len(expected_excluded))
        for token, pattern in zip(
            expected_excluded, not_class_patterns, strict=True
        ):
          self.assertRegex(token, pattern)
          self.assertNotRegex(f"not-{token}", pattern)
        start_text = self._calls("to_have_text")[-1]
        self.assertRegex("1 of 4", start_text[2][0])
        self.assertNotRegex("2 of 4", start_text[2][0])
        self.assertEqual(start_text[3]["timeout"], 5000)

  def test_control_kernel_viewer_tour_steps(self) -> None:
    """Verifies guided tour next/back stepping updates the step counter."""
    tour_card = "static-kernel-viewer kernel-viewer-tour .tour-root .tour-card"
    step_count = f"{tour_card} .step-count"
    for action, button_class, current_text, expected_text in (
        ("next", "tour-primary", "1 of 4", "2 of 4"),
        ("back", "back-button", "3 of 4", "2 of 4"),
    ):
      with self.subTest(action=action, current_text=current_text):
        clicks = self._run_kernel_helper(
            ui_helpers.control_kernel_viewer_tour,
            action,
            texts={step_count: current_text},
        )
        self._assert_tour_button_clicked(
            clicks, f"{tour_card} button.{button_class}"
        )
        text_call = self._calls("to_have_text")[-1]
        self.assertRegex(expected_text, text_call[2][0])
        self.assertEqual(text_call[3]["timeout"], 5000)

  def test_control_kernel_viewer_tour_step_text_fallback(self) -> None:
    """Verifies non-numeric step counter text falls back to inequality check."""
    tour_card = "static-kernel-viewer kernel-viewer-tour .tour-root .tour-card"
    step_count = f"{tour_card} .step-count"
    clicks = self._run_kernel_helper(
        ui_helpers.control_kernel_viewer_tour,
        "next",
        texts={step_count: "Welcome"},
    )
    self._assert_tour_button_clicked(clicks, f"{tour_card} button.tour-primary")
    self.assertEqual(self._calls("not_to_have_text")[-1][2], ("Welcome",))

  def test_control_kernel_viewer_tour_close(self) -> None:
    """Verifies closing the tour via final next step or close button."""
    tour_card = "static-kernel-viewer kernel-viewer-tour .tour-root .tour-card"
    step_count = f"{tour_card} .step-count"
    for action, button_class, texts in (
        ("next", "tour-primary", {step_count: "4 of 4"}),
        ("close", "close-button", {}),
    ):
      with self.subTest(closing_action=action):
        clicks = self._run_kernel_helper(
            ui_helpers.control_kernel_viewer_tour, action, texts=texts
        )
        self._assert_tour_button_clicked(
            clicks, f"{tour_card} button.{button_class}"
        )
        closed_patterns = [
            entry[2][0] for entry in self._calls("not_to_have_class")
        ]
        self.assertEqual(len(closed_patterns), 2)
        self.assertRegex("open", closed_patterns[0])
        self.assertRegex("closing", closed_patterns[1])

  def test_kernel_rail_and_tour_invalid_inputs_and_timeouts(self) -> None:
    """Verifies rail and tour helpers reject bad args and propagate timeouts."""
    tour_root = "static-kernel-viewer kernel-viewer-tour .tour-root"
    step_count = f"{tour_root} .tour-card .step-count"
    page = _KernelPage(self.log, texts={step_count: "1 of 4"})
    for helper, invalid_arg, pattern in (
        (ui_helpers.toggle_kernel_rail, "", "non-empty"),
        (ui_helpers.select_kernel_rail_item, " ", "non-empty"),
        (ui_helpers.control_kernel_viewer_tour, "skip", "Unsupported tour"),
        (ui_helpers.control_kernel_viewer_tour, "back", "first tour step"),
    ):
      with self.subTest(helper=helper.__name__, invalid_arg=invalid_arg):
        with self.assertRaisesRegex(ValueError, pattern):
          helper(page, invalid_arg)

    timeout_error = AssertionError("Timed out")
    with mock.patch.object(
        ui_helpers.sync_api, "expect", create=True, side_effect=timeout_error
    ):
      with self.assertRaisesRegex(AssertionError, "Timed out"):
        ui_helpers.control_kernel_viewer_tour(page, "close")

  def test_brush_kernel_minimap_drags_non_crossing_and_resets(self) -> None:
    """Verifies lens-edge delta drags, rightward ordering, and zoom reset."""
    minimap_bar = (
        "static-kernel-viewer trace-viewer-container.trace-loaded"
        " kernel-minimap .minimap-bar"
    )
    lens = f"{minimap_bar} .minimap-lens"
    track = f"{minimap_bar} .minimap-track"
    left_handle = f"{lens} .lens-handle.left-handle"
    right_handle = f"{lens} .lens-handle.right-handle"
    fit_button = f"{minimap_bar} button.fit-button"

    # Inset handles on initial unzoomed lens [100, 600]: drags by lens-edge
    # deltas (+100, -200) rather than absolute track coords, then checks that
    # the lens edges settled near [200, 400].
    unzoomed_lens_boxes = iter((
        {"x": 100.0, "y": 10.0, "width": 500.0, "height": 20.0},
        {"x": 200.0, "y": 10.0, "width": 200.0, "height": 20.0},
    ))
    unzoomed_boxes = {
        track: {"x": 100.0, "y": 10.0, "width": 500.0, "height": 20.0},
        lens: lambda: next(unzoomed_lens_boxes),
        left_handle: {"x": 98.5, "y": 10.0, "width": 16.0, "height": 20.0},
        right_handle: {"x": 585.5, "y": 10.0, "width": 16.0, "height": 20.0},
    }
    self._run_kernel_helper(
        ui_helpers.brush_kernel_minimap, "0.2:0.6", bboxes=unzoomed_boxes
    )
    self.assertEqual(
        [entry[2] for entry in self._calls("move")],
        [(106.5, 20.0), (206.5, 20.0), (593.5, 20.0), (393.5, 20.0), (0, 0)],
    )
    self.assertEqual(
        (len(self._calls("down")), len(self._calls("up"))), (2, 2)
    )
    self.assertEqual(
        [entry[1].selector for entry in self._calls("to_be_visible")],
        [minimap_bar, track, lens, left_handle, right_handle, fit_button, lens],
    )
    brush_evals = self._calls("evaluate")
    self.assertEqual(len(brush_evals), 1)
    self.assertIn("requestAnimationFrame", brush_evals[0][2][0])
    bundles = self._calls("to_contain_text")[-1]
    self.assertEqual(bundles[1].selector, f"{minimap_bar} .visible-bundles")
    self.assertRegex("120 bundles", bundles[2][0])
    self.assertNotRegex("   ", bundles[2][0])
    self.assertEqual(self._calls("not_to_have_attribute"), [])

    # Overlapping rightward shift [0.0, 0.5] -> [0.49, 0.9]: target_right (550)
    # exceeds lens_right (350), so right handle moves before left. Also accepts
    # edges at the 4px tolerance boundary.
    shifted_lens_boxes = iter((
        {"x": 100.0, "y": 10.0, "width": 250.0, "height": 20.0},
        {"x": 349.0, "y": 10.0, "width": 197.0, "height": 20.0},
    ))
    shifted_boxes = {
        track: {"x": 100.0, "y": 10.0, "width": 500.0, "height": 20.0},
        lens: lambda: next(shifted_lens_boxes),
        left_handle: {"x": 98.5, "y": 10.0, "width": 16.0, "height": 20.0},
        right_handle: {"x": 342.0, "y": 10.0, "width": 16.0, "height": 20.0},
    }
    self._run_kernel_helper(
        ui_helpers.brush_kernel_minimap,
        "0.49:0.9",
        bboxes=shifted_boxes,
        attrs={(lens, "aria-valuetext"): "0"},
    )
    self.assertEqual(
        [entry[2] for entry in self._calls("move")][:4],
        [(350.0, 20.0), (550.0, 20.0), (106.5, 20.0), (351.5, 20.0)],
    )
    self.assertEqual(self._calls("not_to_have_attribute"), [])

    # Dismissing an auto-opened tour before brushing keeps raw drags unblocked.
    tour_root = "static-kernel-viewer kernel-viewer-tour .tour-root"
    tour_close = f"{tour_root} .tour-card button.close-button"
    idempotent_boxes = {
        **unzoomed_boxes,
        lens: {"x": 200.0, "y": 10.0, "width": 200.0, "height": 20.0},
    }
    self.assertEqual(
        self._run_kernel_helper(
            ui_helpers.brush_kernel_minimap,
            "0.2:0.6",
            bboxes=idempotent_boxes,
            attrs={
                (tour_root, "class"): "tour-root open",
                (lens, "aria-valuetext"): "20-60 of 100 bundles",
            },
        ),
        [tour_close],
    )
    self.assertEqual(self._calls("not_to_have_attribute"), [])

    for case, settled_lens in (
        (
            "left_drag_swallowed",
            {"x": 100.0, "y": 10.0, "width": 300.0, "height": 20.0},
        ),
        (
            "right_drag_swallowed",
            {"x": 200.0, "y": 10.0, "width": 400.0, "height": 20.0},
        ),
        (
            "left_edge_past_tolerance",
            {"x": 204.5, "y": 10.0, "width": 195.5, "height": 20.0},
        ),
        (
            "right_edge_past_tolerance",
            {"x": 200.0, "y": 10.0, "width": 204.5, "height": 20.0},
        ),
    ):
      with self.subTest(partial_drag=case):
        partial_boxes = iter((
            {"x": 100.0, "y": 10.0, "width": 500.0, "height": 20.0},
            settled_lens,
        ))
        with self.assertRaisesRegex(AssertionError, "Minimap lens edges"):
          self._run_kernel_helper(
              ui_helpers.brush_kernel_minimap,
              "0.2:0.6",
              bboxes={
                  **unzoomed_boxes,
                  lens: lambda boxes=partial_boxes: next(boxes),
              },
          )

    self.assertEqual(
        self._run_kernel_helper(ui_helpers.brush_kernel_minimap, "reset"),
        [fit_button],
    )
    self.assertEqual(
        [entry[1].selector for entry in self._calls("to_be_visible")],
        [minimap_bar, fit_button],
    )
    count = self._calls("to_have_count")[0]
    self.assertEqual((count[1].selector, count[2][0]), (fit_button, 0))
    class_calls = self._calls("to_have_class")
    self.assertEqual(len(class_calls), 3)
    self._assert_waited_for_kernel_trace_loaded(class_calls[0])
    class_patterns = [entry[2][0] for entry in class_calls[1:]]
    self.assertRegex("minimap-lens at-start at-end", class_patterns[0])
    self.assertNotRegex("not-at-start", class_patterns[0])
    self.assertRegex("minimap-lens at-start at-end", class_patterns[1])
    self.assertNotRegex("not-at-end", class_patterns[1])

  def test_hover_kernel_event_coords_probe_and_rail_card(self) -> None:
    """Verifies canvas coords, rAF probing, case-insensitivity, and rail."""
    canvas = (
        "static-kernel-viewer trace-viewer-container.trace-loaded"
        " canvas#canvas:visible"
    )
    tooltip = "static-kernel-viewer kernel-event-tooltip"
    canvas_boxes = {
        canvas: {"x": 100.0, "y": 50.0, "width": 400.0, "height": 200.0}
    }
    self._run_kernel_helper(
        ui_helpers.hover_kernel_event, "0.5,0.4", bboxes=canvas_boxes
    )
    self.assertEqual(
        [entry[2] for entry in self._calls("move")], [(300.0, 130.0)]
    )
    coord_evals = self._calls("evaluate")
    self.assertEqual(len(coord_evals), 1)
    self.assertIn("requestAnimationFrame", coord_evals[0][2][0])
    coord_ops = [entry[0] for entry in self.log]
    tooltip_class = self._calls("to_have_class")[-1]
    self._assert_waited_for_kernel_trace_loaded(self._calls("to_have_class")[0])
    self.assertLess(coord_ops.index("move"), coord_ops.index("evaluate"))
    self.assertLess(coord_ops.index("evaluate"), self.log.index(tooltip_class))
    self.assertEqual(tooltip_class[1].selector, tooltip)
    self.assertRegex("visible", tooltip_class[2][0])
    self.assertNotRegex("not-visible", tooltip_class[2][0])
    self.assertEqual(
        [entry[1].selector for entry in self._calls("to_be_visible")],
        [canvas, f"{tooltip} .tooltip-card"],
    )
    self.assertEqual(
        self._calls("to_contain_text")[-1][1].selector,
        f"{tooltip} .tooltip-card .name",
    )

    auto_results = iter((None, "vadd.f32"))
    self._run_kernel_helper(
        ui_helpers.hover_kernel_event,
        "auto",
        bboxes=canvas_boxes,
        evals={tooltip: lambda: next(auto_results, None)},
    )
    self.assertEqual(len(self._calls("move")), 2)
    self.assertEqual(len(self._calls("evaluate")), 2)
    self.assertIn("requestAnimationFrame", self._calls("evaluate")[0][2][0])

    named_results = iter(("vadd.f32", "MatMul.f32"))
    self._run_kernel_helper(
        ui_helpers.hover_kernel_event,
        "matmul",
        bboxes=canvas_boxes,
        evals={tooltip: lambda: next(named_results, None)},
    )
    self.assertEqual(len(self._calls("move")), 2)
    self.assertRegex("MatMul.f32", self._calls("to_contain_text")[-1][2][0])

    rail = "static-kernel-viewer nav.kernel-rail"
    rail_card = "static-kernel-viewer .kernel-card.from-rail"
    self._run_kernel_helper(
        ui_helpers.hover_kernel_event,
        "rail:flash_attn",
        attrs={(rail, "class"): "expanded pinned"},
    )
    self.assertEqual(len(self._calls("hover")), 1)
    self.assertEqual(self._calls("move"), [])
    self.assertEqual(self._calls("filter")[0][1].selector, ".kernel-name")
    self.assertEqual(
        [entry[1].selector for entry in self._calls("to_be_visible")],
        [rail, f"{rail} button.kernel-row:visible", rail_card],
    )
    self.assertEqual(self._calls("to_contain_text")[-1][2], ("flash_attn",))

  def test_select_kernel_event_marker_canvas_and_close(self) -> None:
    """Verifies event selection via region markers, canvas click, and close."""
    canvas = (
        "static-kernel-viewer trace-viewer-container.trace-loaded"
        " canvas#canvas:visible"
    )
    minimap = (
        "static-kernel-viewer trace-viewer-container.trace-loaded"
        " kernel-minimap .minimap-bar"
    )
    panel = "static-kernel-viewer kernel-selection-panel .selection-panel"
    marker = (
        f'{minimap} button.region-marker[aria-label*="loop.matmul"]:visible'
    )
    canvas_boxes = {
        canvas: {"x": 100.0, "y": 50.0, "width": 400.0, "height": 200.0}
    }

    def _visible() -> list[str]:
      return [entry[1].selector for entry in self._calls("to_be_visible")]

    self.assertEqual(
        self._run_kernel_helper(ui_helpers.select_kernel_event, "loop.matmul"),
        [],
    )
    self.assertEqual(self._calls("dispatch_event")[0][2], ("click",))
    self.assertEqual(self._calls("evaluate"), [])
    self.assertEqual([entry[2] for entry in self._calls("move")], [(0, 0)])
    self.assertEqual(_visible(), [minimap, marker, panel])
    self.assertEqual(self._calls("to_contain_text")[-1][2], ("loop.matmul",))

    self._run_kernel_helper(ui_helpers.select_kernel_event, "first")
    first_dispatch = self._calls("dispatch_event")[0]
    self.assertIn("button.region-marker:visible", first_dispatch[1].selector)
    self.assertRegex("any_event", self._calls("to_contain_text")[-1][2][0])

    self._run_kernel_helper(
        ui_helpers.select_kernel_event, "canvas:0.5,0.5", bboxes=canvas_boxes
    )
    self.assertEqual(
        [entry[2] for entry in self._calls("mclick")], [(300.0, 150.0)]
    )
    canvas_evals = self._calls("evaluate")
    self.assertEqual(len(canvas_evals), 1)
    self.assertIn("requestAnimationFrame", canvas_evals[0][2][0])
    canvas_ops = [entry[0] for entry in self.log]
    self.assertLess(canvas_ops.index("mclick"), canvas_ops.index("evaluate"))
    self.assertLess(canvas_ops.index("evaluate"), canvas_ops.index("move"))
    self.assertEqual(_visible(), [canvas, panel])

    close_clicks = self._run_kernel_helper(
        ui_helpers.select_kernel_event, "close"
    )
    self.assertEqual(close_clicks, [f"{panel} button.close-btn"])
    self.assertEqual(self._calls("evaluate"), [])
    self.assertEqual(_visible(), [panel, f"{panel} button.close-btn"])
    self.assertEqual([entry[2] for entry in self._calls("move")], [(0, 0)])
    self.assertEqual(self._calls("to_have_count")[0][2], (0,))

  def test_kernel_minimap_and_event_invalid_inputs_and_collapsed_boxes(
      self,
  ) -> None:
    """Verifies minimap/event helpers reject bad args and collapsed boxes."""
    page = _KernelPage(self.log)
    for helper, invalid_arg, pattern in (
        (ui_helpers.brush_kernel_minimap, "0.5:0.5", "Invalid minimap range"),
        (ui_helpers.brush_kernel_minimap, "0.0:1.0", "Invalid minimap range"),
        (ui_helpers.hover_kernel_event, "rail:", "non-empty"),
        (ui_helpers.hover_kernel_event, "1.5,0.5", "Coordinates"),
        (ui_helpers.select_kernel_event, "canvas:1.5,0.5", "Coordinates"),
    ):
      with self.subTest(helper=helper.__name__, invalid_arg=invalid_arg):
        with self.assertRaisesRegex(ValueError, pattern):
          helper(page, invalid_arg)

    with self.assertRaisesRegex(AssertionError, "bounding box"):
      ui_helpers.brush_kernel_minimap(page, "0.2:0.6")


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
      journeys_mod: types.ModuleType | None = None,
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
    fake_journeys_mod.ActionType = types.SimpleNamespace(
        HOVER_KERNEL_EVENT="hover_kernel_event",
        TOGGLE_KERNEL_RAIL="toggle_kernel_rail",
    )
    fake_journeys_mod.dispatch_action = mock.MagicMock()
    fake_journeys_mod.JOURNEY_SCENARIOS = ()
    fake_journeys_mod.JourneyScenario = object
    fake_journeys_mod.KERNEL_VIEWER_TOOL_NAMES = frozenset(
        {"kernel_viewer", "Kernel Viewer"}
    )
    fake_journeys_mod.skip_if_kernel_viewer_unavailable = mock.MagicMock()
    resolved_journeys_mod = (
        journeys_mod if journeys_mod is not None else fake_journeys_mod
    )

    fake_tests_pkg: Any = types.ModuleType("tests")
    fake_tests_pkg.__path__ = []
    fake_tests_ui_pkg: Any = types.ModuleType("tests.ui")
    fake_tests_ui_pkg.__path__ = [str(module_path.parent)]
    fake_tests_ui_pkg.invariants = invariants
    fake_tests_ui_pkg.journey_capture = journey_capture
    fake_tests_ui_pkg.sxs_diff_engine = sxs_diff_engine
    fake_tests_ui_pkg.sxs_report_generator = fake_report_mod
    fake_tests_ui_pkg.test_user_journeys = resolved_journeys_mod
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
        "tests.ui.test_user_journeys": resolved_journeys_mod,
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

  def _load_isolated_journeys_module(
      self,
  ) -> tuple[types.ModuleType, types.ModuleType]:
    """Loads sibling `conftest.py` and `test_user_journeys.py` with catalog."""
    conftest_mod = self._load_isolated_conftest()
    catalog_path = (
        pathlib.Path(__file__).parent / "journeys/diagnostic_journeys.json"
    )
    with mock.patch.dict(
        os.environ, {"XPROF_JOURNEY_CATALOG": str(catalog_path)}
    ):
      journeys_mod = self._load_isolated_ui_module(
          "test_user_journeys.py", conftest_mod
      )
    return conftest_mod, journeys_mod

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
      self.assertTrue(
          (staged_dir / "kernel-viewer" / "kernel-node-0.xplane.pb").is_file()
      )
      resolver = conftest_mod.resolve_run_dir(
          str(src_dir), str(staged_dir), lambda name: f"resolved_{name}"
      )
      self.assertEqual(
          resolver("perf-v4"), ("perf-v4", str(staged_dir / "perf-v4"))
      )
      self.assertEqual(
          resolver("kernel-viewer"),
          ("kernel-viewer", str(staged_dir / "kernel-viewer")),
      )
      self.assertEqual(
          resolver("demo_run"),
          ("resolved_demo_run", str(src_dir / "resolved_demo_run")),
      )
      synth_gen.close()

      fake_repo = tmp_dir / "repo_for_logdir"
      ui_helpers.write_empty_memory_trace(
          fake_repo / "convert" / "test_xplanes" / "gpu_training_2.xplane.pb"
      )
      stage_env = {
          "XPROF_LOGDIR": str(src_dir),
          "XPROF_REPO_ROOT": str(fake_repo),
          "XPROF_STAGE_SYNTHETIC_RUNS": "1",
      }
      with mock.patch.dict(os.environ, stage_env):
        logdir_gen = conftest_mod.logdir()
        self.addCleanup(logdir_gen.close)
        staged_logdir = pathlib.Path(next(logdir_gen))
        self.assertTrue(
            (staged_logdir / "kernel-viewer" / "kernel-node-0.xplane.pb")
            .is_file()
        )
        logdir_gen.close()

      with (
          mock.patch.dict(os.environ, stage_env),
          mock.patch.object(
              ui_helpers,
              "stage_synthesized_runs",
              autospec=True,
              side_effect=lambda staged, repo_root=None: (
                  staged / "gpu-training"
              ).mkdir(parents=True, exist_ok=True),
          ),
      ):
        missing_kernel_gen = conftest_mod.logdir()
        self.addCleanup(missing_kernel_gen.close)
        with self.assertRaisesRegex(RuntimeError, "kernel-viewer"):
          next(missing_kernel_gen)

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

  def test_kernel_viewer_action_types_dispatch_and_waypoint_names(self) -> None:
    """Verifies Static Kernel Viewer ActionTypes dispatch and waypoints."""
    conftest_mod, journeys_mod = self._load_isolated_journeys_module()
    page = object()
    server_url = "http://127.0.0.1:8000"
    action_cases = (
        ("toggle_kernel_rail", "pin"),
        ("select_kernel_rail_item", "flash_attn"),
        ("control_kernel_viewer_tour", "start"),
        ("brush_kernel_minimap", "0.2:0.6"),
        ("hover_kernel_event", "0.5,0.4"),
        ("select_kernel_event", "loop.matmul"),
    )
    steps = []
    for action_name, target in action_cases:
      step = journeys_mod.JourneyStep(
          journeys_mod.ActionType(action_name), target, "static-kernel-viewer"
      )
      steps.append(step)
      with mock.patch.object(
          journeys_mod, action_name, autospec=True
      ) as mock_helper:
        journeys_mod.dispatch_action(page, server_url, "/logdir", step)
      mock_helper.assert_called_once_with(page, target)

    scenario = journeys_mod.JourneyScenario(
        "kernel_viewer.workflow",
        "kernel-fixture",
        "kernel_viewer",
        tuple(steps),
    )
    expected_waypoints = ["00_kernel_viewer"] + [
        f"{index:02d}_{action}_{target}"
        for index, (action, target) in enumerate(action_cases, start=1)
    ]
    self.assertEqual(
        sxs_diff_engine.waypoint_names(scenario), expected_waypoints
    )

    unknown_step = journeys_mod.JourneyStep(
        "unknown_action", "target", "static-kernel-viewer"
    )
    with self.assertRaisesRegex(ValueError, "Unsupported journey action type"):
      journeys_mod.dispatch_action(page, server_url, "/logdir", unknown_step)

    sxs_mod = self._load_isolated_ui_module("test_journey_sxs.py", conftest_mod)
    sxs_scenario = journeys_mod.JourneyScenario(
        "kernel_viewer.hover_preserve",
        "kernel-fixture",
        "kernel_viewer",
        (
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.HOVER_KERNEL_EVENT,
                "0.5,0.4",
                "kernel-event-tooltip",
            ),
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.TOGGLE_KERNEL_RAIL,
                "pin",
                "nav.kernel-rail",
            ),
        ),
    )
    sxs_names = sxs_diff_engine.waypoint_names(sxs_scenario)
    fake_browser = mock.MagicMock()
    fake_sxs_page = fake_browser.new_context.return_value.new_page.return_value
    with (
        mock.patch.object(
            sxs_mod, "wait_for_kernel_trace_loaded", autospec=True
        ),
        mock.patch.object(
            sxs_mod, "capture_waypoint", autospec=True
        ) as mock_capture,
        mock.patch.object(sys, "stdout", new_callable=io.StringIO),
    ):
      # pylint: disable=protected-access
      sxs_mod._walk_journey(
          fake_browser, server_url, "/logdir", sxs_scenario, sxs_names
      )
      # pylint: enable=protected-access
    self.assertEqual(
        mock_capture.call_args_list,
        [
            mock.call(fake_sxs_page, mock.ANY, sxs_names[0]),
            mock.call(
                fake_sxs_page, mock.ANY, sxs_names[1], reset_pointer=False
            ),
            mock.call(
                fake_sxs_page, mock.ANY, sxs_names[2], reset_pointer=True
            ),
        ],
    )

  def test_static_kernel_viewer_journey_catalog_entry(self) -> None:
    """Verifies the Static Kernel Viewer journey in diagnostic_journeys.json."""
    _, journeys_mod = self._load_isolated_journeys_module()

    matching = [
        scenario
        for scenario in journeys_mod.JOURNEY_SCENARIOS
        if scenario.id == "kernel.static_kernel_viewer_workflow"
    ]
    self.assertEqual(len(matching), 1)
    scenario = matching[0]
    self.assertEqual(scenario.fixture, "kernel-viewer")
    self.assertIn(scenario.fixture, ui_helpers.SYNTHESIZED_RUNS)
    self.assertEqual(scenario.initial_tool, "kernel_viewer")
    self.assertEqual(
        journeys_mod.kernel_viewer_runs(scenario), ("kernel-viewer",)
    )
    self.assertIsNotNone(
        journey_capture.settled_tool_url_pattern(scenario.initial_tool).search(
            "http://127.0.0.1:8000/kernel_viewer"
            "?run=kernel-viewer&tag=kernel_viewer"
        )
    )

    expected_actions = {
        "control_kernel_viewer_tour",
        "toggle_kernel_rail",
        "select_kernel_rail_item",
        "brush_kernel_minimap",
        "hover_kernel_event",
        "select_kernel_event",
    }
    actual_actions = {step.action.value for step in scenario.steps}
    self.assertEqual(actual_actions, expected_actions)

    # Minimap reset must occur while zoomed and before region selection
    # re-expands the viewport.
    step_pairs = [(step.action.value, step.target) for step in scenario.steps]
    self.assertLess(
        step_pairs.index(("brush_kernel_minimap", "0.25:0.75")),
        step_pairs.index(("brush_kernel_minimap", "reset")),
    )
    self.assertLess(
        step_pairs.index(("brush_kernel_minimap", "reset")),
        step_pairs.index(("select_kernel_event", "qk_loop.body")),
    )

    page = object()
    for step in scenario.steps:
      self.assertIn("static-kernel-viewer", step.expected_selector)
      action_name = step.action.value
      with mock.patch.object(
          journeys_mod, action_name, autospec=True
      ) as mock_helper:
        journeys_mod.dispatch_action(
            page, "http://127.0.0.1:8000", "/logdir", step
        )
      mock_helper.assert_called_once_with(page, step.target)

    names = sxs_diff_engine.waypoint_names(scenario)
    self.assertEqual(names[0], "00_kernel_viewer")
    self.assertEqual(len(names), len(scenario.steps) + 1)
    self.assertEqual(len(names), len(set(names)))

    with tempfile.TemporaryDirectory() as tmp:
      staged = pathlib.Path(tmp) / "plugins" / "profile"
      staged.mkdir(parents=True)
      ui_helpers.stage_synthesized_runs(staged)
      resolved = sxs_diff_engine.resolve_scenario_runs(
          scenario, sxs_diff_engine.make_run_resolver(tmp), logdir=tmp
      )
      self.assertEqual(resolved.fixture, "kernel-viewer")

  def _make_kernel_viewer_scenario(self, journeys_mod: Any) -> Any:
    """Builds a minimal Static Kernel Viewer scenario for harness unit tests."""
    return journeys_mod.JourneyScenario(
        id="kernel.test",
        fixture="kernel-viewer",
        initial_tool="kernel_viewer",
        steps=(
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.TOGGLE_KERNEL_RAIL,
                "pin",
                "static-kernel-viewer trace-viewer-container.trace-loaded",
            ),
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.HOVER_KERNEL_EVENT,
                "auto",
                "static-kernel-viewer trace-viewer-container.trace-loaded",
            ),
        ),
    )

  def test_kernel_viewer_journey_sxs_walk_sets_reduced_motion_and_waits(
      self,
  ) -> None:
    """Verifies SxS reduced motion, trace-load wait, and hover capture."""
    conftest_mod, journeys_mod = self._load_isolated_journeys_module()
    sxs_mod = self._load_isolated_ui_module(
        "test_journey_sxs.py", conftest_mod, journeys_mod=journeys_mod
    )
    scenario = self._make_kernel_viewer_scenario(journeys_mod)
    names = sxs_diff_engine.waypoint_names(scenario)

    fake_browser = mock.MagicMock()
    fake_context = mock.MagicMock()
    fake_page = mock.MagicMock()
    fake_browser.new_context.return_value = fake_context
    fake_context.new_page.return_value = fake_page

    capture_calls: list[tuple[str, bool]] = []

    def _fake_capture(
        page: Any,
        recorder: Any,
        name: str,
        *,
        reset_pointer: bool = True,
    ) -> journey_capture.WaypointCapture:
      del page, recorder
      capture_calls.append((name, reset_pointer))
      return journey_capture.WaypointCapture(
          name=name,
          png_bytes=b"",
          html="",
          requests=[],
          stabilized=True,
          unsettled_reasons=(),
      )

    with (
        mock.patch.object(sxs_mod, "dispatch_action", autospec=True),
        mock.patch.object(
            sxs_mod, "wait_for_kernel_trace_loaded", autospec=True
        ) as mock_ready,
        mock.patch.object(
            sxs_mod, "capture_waypoint", side_effect=_fake_capture
        ),
    ):
      # pylint: disable=protected-access
      sxs_mod._walk_journey(
          fake_browser,
          "http://127.0.0.1:8000",
          "/logdir",
          scenario,
          names,
          assert_browser_clean=False,
      )
      # pylint: enable=protected-access

    fake_browser.new_context.assert_called_once_with(
        viewport={"width": 1280, "height": 900},
        reduced_motion="reduce",
    )
    mock_ready.assert_called_once_with(
        fake_page, timeout_ms=ui_helpers.URL_SETTLE_TIMEOUT_MS
    )
    self.assertEqual(
        capture_calls,
        [
            ("00_kernel_viewer", True),
            ("01_toggle_kernel_rail_pin", True),
            ("02_hover_kernel_event_auto", False),
        ],
    )

  def test_server_exposes_tool_handles_gzip_and_query_encoding(self) -> None:
    """Verifies `server_exposes_tool` decodes gzip, checks status, encodes."""
    requested_urls: list[str] = []

    def _fake_urlopen(url: str, timeout: int = 0) -> mock.MagicMock:
      del timeout
      requested_urls.append(url)
      if len(requested_urls) == 1:
        return self._mock_http_response(
            200,
            gzip.compress(b'["overview_page", "kernel_viewer"]'),
            headers={"Content-Encoding": "gzip"},
        )
      if len(requested_urls) == 2:
        return self._mock_http_response(
            200, b'["overview_page", "kernel_viewer"]'
        )
      return self._mock_http_response(
          202, b'["overview_page", "kernel_viewer"]'
      )

    with mock.patch.object(
        urllib.request, "urlopen", side_effect=_fake_urlopen
    ):
      self.assertTrue(
          ui_helpers.server_exposes_tool(
              "http://127.0.0.1:8000/",
              "kernel-viewer",
              "/tmp/staged/kernel-viewer",
              "kernel_viewer",
          )
      )
      self.assertFalse(
          ui_helpers.server_exposes_tool(
              "http://127.0.0.1:8000",
              "kernel-viewer",
              "/tmp/staged/kernel-viewer",
              "missing_tool",
          )
      )
      self.assertFalse(
          ui_helpers.server_exposes_tool(
              "http://127.0.0.1:8000",
              "kernel-viewer",
              "/tmp/staged/kernel-viewer",
              "kernel_viewer",
          )
      )
    parsed = urllib.parse.urlsplit(requested_urls[0])
    self.assertEqual(parsed.path, "/data/plugin/profile/run_tools")
    self.assertEqual(
        urllib.parse.parse_qs(parsed.query),
        {
            "run": ["kernel-viewer"],
            "session_path": ["/tmp/staged/kernel-viewer"],
        },
    )

  def test_kernel_viewer_skip_guards_handle_missing_tool_and_webgpu(
      self,
  ) -> None:
    """Verifies shared skip guards for unavailable tool, WebGPU, and args."""
    conftest_mod, journeys_mod = self._load_isolated_journeys_module()
    sxs_mod = self._load_isolated_ui_module(
        "test_journey_sxs.py", conftest_mod, journeys_mod=journeys_mod
    )
    scenario = self._make_kernel_viewer_scenario(journeys_mod)
    fake_page = mock.MagicMock()

    with self.assertRaisesRegex(ValueError, "exactly one"):
      journeys_mod.skip_if_kernel_viewer_unavailable(
          ("http://127.0.0.1:8000",), scenario, "/tmp"
      )
    with self.assertRaisesRegex(ValueError, "exactly one"):
      journeys_mod.skip_if_kernel_viewer_unavailable(
          ("http://127.0.0.1:8000",),
          scenario,
          "/tmp",
          page=fake_page,
          browser=mock.MagicMock(),
      )

    class _SkipError(Exception):
      """Sentinel raised by the stubbed pytest.skip() in unit tests."""

    def _raise_skip(reason: str) -> None:
      raise _SkipError(reason)

    with tempfile.TemporaryDirectory() as tmp:
      (pathlib.Path(tmp) / "kernel-viewer").mkdir()

      idle_browser = mock.MagicMock()
      with (
          mock.patch.object(
              journeys_mod.pytest, "skip", side_effect=_raise_skip
          ),
          mock.patch.object(
              journeys_mod, "server_exposes_tool", return_value=False
          ),
      ):
        with self.assertRaisesRegex(_SkipError, "kernel_viewer"):
          sxs_mod.test_journey_capture_is_reproducible(
              idle_browser,
              "http://127.0.0.1:8000",
              "http://127.0.0.1:8000",
              tmp,
              [],
              scenario,
          )
      idle_browser.new_context.assert_not_called()

      with (
          mock.patch.object(
              journeys_mod.pytest, "skip", side_effect=_raise_skip
          ),
          mock.patch.object(
              journeys_mod, "server_exposes_tool", return_value=True
          ),
          mock.patch.object(
              journeys_mod, "browser_has_webgpu", return_value=False
          ) as mock_page_webgpu,
      ):
        with self.assertRaisesRegex(_SkipError, "WebGPU"):
          journeys_mod.test_user_journey_state_machine(
              fake_page,
              "http://127.0.0.1:8000",
              tmp,
              mock.MagicMock(),
              conftest_mod.BrowserErrors(),
              scenario,
          )
      mock_page_webgpu.assert_called_once_with(
          fake_page, "http://127.0.0.1:8000"
      )

      with (
          mock.patch.object(
              journeys_mod, "server_exposes_tool", return_value=True
          ),
          mock.patch.object(
              journeys_mod, "browser_has_webgpu", return_value=True
          ) as mock_filtered_webgpu,
      ):
        journeys_mod.skip_if_kernel_viewer_unavailable(
            ("", "http://127.0.0.1:8000/"),
            scenario,
            tmp,
            page=fake_page,
        )
      mock_filtered_webgpu.assert_called_once_with(
          fake_page, "http://127.0.0.1:8000"
      )

  def test_kernel_viewer_skip_guard_clears_cache_and_tracks_target_runs(
      self,
  ) -> None:
    """Verifies A/B cache clearing per probe and cross-run target tracking."""
    conftest_mod, journeys_mod = self._load_isolated_journeys_module()
    sxs_mod = self._load_isolated_ui_module(
        "test_journey_sxs.py", conftest_mod, journeys_mod=journeys_mod
    )

    class _SkipError(Exception):
      """Sentinel raised by the stubbed pytest.skip() in unit tests."""

    def _raise_skip(reason: str) -> None:
      raise _SkipError(reason)

    cross_run_goto = journeys_mod.JourneyScenario(
        id="kernel.cross_run_goto",
        fixture="tpu-training",
        initial_tool="overview_page",
        steps=(
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.GOTO,
                "kernel-viewer/kernel_viewer",
                "static-kernel-viewer",
            ),
        ),
    )
    select_session_scenario = journeys_mod.JourneyScenario(
        id="kernel.select_session",
        fixture="tpu-training",
        initial_tool="overview_page",
        steps=(
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.SELECT_SESSION,
                "kernel-viewer",
                "overview-page",
            ),
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.SWITCH_TOOL,
                "kernel_viewer",
                "static-kernel-viewer",
            ),
        ),
    )
    history_navigation = journeys_mod.JourneyScenario(
        id="kernel.history_navigation",
        fixture="kernel-viewer",
        initial_tool="kernel_viewer",
        steps=(
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.GO_BACK,
                "overview_page",
                "overview-page",
            ),
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.SELECT_SESSION,
                "tpu-training",
                "overview-page",
            ),
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.SELECT_SESSION,
                "kv-second",
                "overview-page",
            ),
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.GO_FORWARD,
                "kernel_viewer",
                "static-kernel-viewer",
            ),
        ),
    )
    go_back_enter = journeys_mod.JourneyScenario(
        id="kernel.go_back_enter",
        fixture="tpu-training",
        initial_tool="overview_page",
        steps=(
            journeys_mod.JourneyStep(
                journeys_mod.ActionType.GO_BACK,
                "kernel_viewer",
                "static-kernel-viewer",
            ),
        ),
    )
    self.assertEqual(
        journeys_mod.kernel_viewer_runs(cross_run_goto), ("kernel-viewer",)
    )
    self.assertEqual(
        journeys_mod.kernel_viewer_runs(select_session_scenario),
        ("kernel-viewer",),
    )
    self.assertEqual(
        journeys_mod.kernel_viewer_runs(history_navigation),
        ("kernel-viewer", "kv-second"),
    )
    self.assertEqual(
        journeys_mod.kernel_viewer_runs(go_back_enter), ("tpu-training",)
    )

    events: list[str] = []

    def _record_clear(logdir: str) -> None:
      del logdir
      events.append("clear")

    def _record_probe(
        server_url: str, run: str, session_path: str, tool: str
    ) -> bool:
      del session_path, tool
      events.append(f"probe:{server_url}:{run}")
      return True

    with tempfile.TemporaryDirectory() as tmp:
      (pathlib.Path(tmp) / "tpu-training").mkdir()
      (pathlib.Path(tmp) / "kernel-viewer").mkdir()
      (pathlib.Path(tmp) / "kernel_alt").mkdir()
      bare_goto = journeys_mod.JourneyScenario(
          id="kernel.bare_goto",
          fixture="tpu-training",
          initial_tool="overview_page",
          steps=(
              journeys_mod.JourneyStep(
                  journeys_mod.ActionType.GOTO,
                  "kernel-alt",
                  "overview-page",
              ),
              journeys_mod.JourneyStep(
                  journeys_mod.ActionType.SWITCH_TOOL,
                  "kernel_viewer",
                  "static-kernel-viewer",
              ),
          ),
      )
      self.assertEqual(
          journeys_mod.kernel_viewer_runs(bare_goto, logdir=tmp),
          ("kernel_alt",),
      )
      overview_only = journeys_mod.JourneyScenario(
          id="overview.only",
          fixture="tpu-training",
          initial_tool="overview_page",
          steps=(),
      )
      mock_before_probe = mock.MagicMock()
      with mock.patch.object(
          journeys_mod, "server_exposes_tool"
      ) as mock_probe:
        journeys_mod.skip_if_kernel_viewer_unavailable(
            ("http://127.0.0.1:8000",),
            overview_only,
            tmp,
            page=mock.MagicMock(),
            before_probe=mock_before_probe,
        )
      mock_before_probe.assert_not_called()
      mock_probe.assert_not_called()
      probe_context = mock.MagicMock()
      probe_page = mock.MagicMock()
      probe_context.new_page.return_value = probe_page
      probe_browser = mock.MagicMock()
      probe_browser.new_context.return_value = probe_context
      with (
          mock.patch.object(
              journeys_mod.pytest, "skip", side_effect=_raise_skip
          ),
          mock.patch.object(
              sxs_mod, "_clear_tools_cache", side_effect=_record_clear
          ),
          mock.patch.object(
              journeys_mod, "server_exposes_tool", side_effect=_record_probe
          ),
          mock.patch.object(
              journeys_mod, "browser_has_webgpu", return_value=False
          ) as mock_webgpu,
      ):
        with self.assertRaisesRegex(_SkipError, "WebGPU"):
          sxs_mod.test_journey_capture_is_reproducible(
              probe_browser,
              "http://127.0.0.1:8000",
              "http://127.0.0.1:8001",
              tmp,
              [],
              cross_run_goto,
          )
      self.assertEqual(
          events,
          [
              "clear",
              "probe:http://127.0.0.1:8001:kernel-viewer",
              "clear",
              "probe:http://127.0.0.1:8000:kernel-viewer",
          ],
      )
      probe_browser.new_context.assert_called_once_with(
          viewport={"width": 1280, "height": 900}
      )
      mock_webgpu.assert_called_once_with(probe_page, "http://127.0.0.1:8000")
      probe_context.close.assert_called_once_with()


if __name__ == "__main__":
  if absltest is not None:
    absltest.main()
  else:
    unittest.main()
