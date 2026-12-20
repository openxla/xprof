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
import contextlib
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

  def test_bundled_icon_fonts_served_as_woff2(self) -> None:
    """Verifies bundled icon fonts are served locally with WOFF2 headers."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    for font_file in (
        "materialicons.woff2",
        "material_symbols_outlined.woff2",
    ):
      with self.subTest(font_file=font_file):
        url = f"{self.server_url.rstrip('/')}/data/plugin/profile/{font_file}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
          status = resp.status
          content_type = resp.headers.get("Content-Type", "")
          raw = resp.read()
          if (
              raw.startswith(b"\x1f\x8b")
              or resp.headers.get("Content-Encoding") == "gzip"
          ):
            raw = gzip.decompress(raw)
        self.assertEqual(status, 200)
        self.assertTrue(
            content_type.lower().startswith("font/woff2"),
            f"Expected font/woff2 for {font_file}, got {content_type!r}",
        )
        self.assertGreater(len(raw), 4)
        self.assertEqual(raw[:4], b"wOF2")

  def test_styles_css_references_bundled_icon_fonts(self) -> None:
    """Verifies compiled styles.css declares both bundled icon fonts."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    url = f"{self.server_url.rstrip('/')}/data/plugin/profile/styles.css"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
      self.assertEqual(resp.status, 200)
      raw = resp.read()
      if (
          raw.startswith(b"\x1f\x8b")
          or resp.headers.get("Content-Encoding") == "gzip"
      ):
        raw = gzip.decompress(raw)
      css = raw.decode("utf-8")
    self.assertIn("materialicons.woff2", css)
    self.assertIn("material_symbols_outlined.woff2", css)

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

  def test_styles_css_defines_all_gm3_light_mode_tokens(self) -> None:
    """Verifies compiled styles.css declares all GM3 Light Mode tokens."""
    self.assertIsNotNone(
        self.server_url,
        f"XProf server URL must be available for testing: {self._setup_error}",
    )
    assert self.server_url is not None
    url = f"{self.server_url.rstrip('/')}/data/plugin/profile/styles.css"
    with urllib.request.urlopen(url, timeout=5.0) as resp:
      self.assertEqual(resp.status, 200)
      raw = resp.read()
      if (
          raw.startswith(b"\x1f\x8b")
          or resp.headers.get("Content-Encoding") == "gzip"
      ):
        raw = gzip.decompress(raw)
      css = raw.decode("utf-8")

    root_tokens: dict[str, str] = {}
    for block in re.finditer(r":root\s*\{([^}]*)\}", css):
      for name, val in re.findall(
          r"(--mat-sys-[a-z0-9-]+)\s*:\s*([^;]+)", block.group(1)
      ):
        root_tokens[name.strip()] = val.strip()

    self.assertTrue(
        root_tokens, "Compiled styles.css has no :root --mat-sys-* tokens"
    )
    for token, expected_hex in invariants.GM3_LIGHT_MODE_TOKENS.items():
      with self.subTest(token=token):
        self.assertIn(token, root_tokens)
        self.assertEqual(
            invariants.normalize_css_color_to_hex(root_tokens[token]),
            expected_hex,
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

        def __init__(
            self,
            text: str,
            cells: list[str] | None = None,
            token_overrides: dict[str, Any] | None = None,
        ):
          self._text = text
          self._cells = cells or []
          self._token_overrides = token_overrides or {}

        def inner_text(self, selector: str) -> str:
          del selector
          return self._text

        def evaluate(self, script: str, arg: object = None) -> Any:
          """Evaluates scripted page invariants and GM3 token lookups."""
          if "getPropertyValue" in script and isinstance(arg, list):
            tokens = {
                token: {
                    "raw": invariants.GM3_LIGHT_MODE_TOKENS[token],
                    "resolved": invariants.GM3_LIGHT_MODE_TOKENS[token],
                    "valid": True,
                }
                for token in arg
                if token in invariants.GM3_LIGHT_MODE_TOKENS
            }
            tokens.update(self._token_overrides)
            return tokens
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
      broken_token_page = _HealthyPage(
          "Overview Page Metrics",
          token_overrides={
              "--mat-sys-primary": {"raw": "", "resolved": "", "valid": False}
          },
      )
      with self.assertRaisesRegex(AssertionError, "--mat-sys-primary"):
        ui_helpers.assert_healthy(broken_token_page, None, "missing_token")
      ui_helpers.assert_healthy(
          broken_token_page,
          None,
          "skip_light_tokens",
          check_light_theme_tokens=False,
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

  def test_normalize_css_color_to_hex(self) -> None:
    """Verifies opaque hex and RGB(A) color normalization and rejections."""
    valid_cases = (
        ("#fff", "#ffffff"),
        ("#000", "#000000"),
        ("#0B57D0", "#0b57d0"),
        ("  #f8fafd  ", "#f8fafd"),
        ("#ffff", "#ffffff"),
        ("#0b57d0ff", "#0b57d0"),
        ("rgb(11, 87, 208)", "#0b57d0"),
        ("rgba(255, 255, 255, 1)", "#ffffff"),
        ("rgba(0, 0, 0, 1.0)", "#000000"),
        ("rgb(31 31 31)", "#1f1f1f"),
        ("rgb(179 38 30 / 100%)", "#b3261e"),
    )
    for raw_color, expected_hex in valid_cases:
      with self.subTest(raw_color=raw_color):
        self.assertEqual(
            invariants.normalize_css_color_to_hex(raw_color), expected_hex
        )

    invalid_cases = (
        "",
        "   ",
        "transparent",
        "var(--missing)",
        "#12345",
        "#fff8",
        "#0b57d080",
        "rgba(11, 87, 208, 0.5)",
        "rgb(11 87 208 / 50%)",
        "rgb(256, 0, 0)",
        "rgb(11, 87 208)",
    )
    for raw_color in invalid_cases:
      with self.subTest(invalid_color=raw_color):
        self.assertIsNone(invariants.normalize_css_color_to_hex(raw_color))

  def test_gm3_light_tokens_invariant_and_negative_cases(self) -> None:
    """Verifies GM3 Light Mode token catalog, resolution, and failure modes."""
    self.assertEqual(len(invariants.GM3_LIGHT_MODE_TOKENS), 48)
    with self.assertRaises(TypeError):
      invariants.GM3_LIGHT_MODE_TOKENS["--mat-sys-primary"] = "#000000"  # type: ignore[index]

    core_tokens = (
        "--mat-sys-surface",
        "--mat-sys-on-surface",
        "--mat-sys-primary",
        "--mat-sys-on-primary",
        "--mat-sys-outline",
        "--mat-sys-outline-variant",
        "--mat-sys-surface-container-lowest",
        "--mat-sys-surface-container-low",
        "--mat-sys-surface-container",
        "--mat-sys-surface-container-high",
        "--mat-sys-surface-container-highest",
        "--mat-sys-error",
    )
    for token in core_tokens:
      self.assertIn(token, invariants.GM3_LIGHT_MODE_TOKENS)
    for token, hex_val in invariants.GM3_LIGHT_MODE_TOKENS.items():
      self.assertEqual(invariants.normalize_css_color_to_hex(hex_val), hex_val)
      self.assertTrue(token.startswith("--mat-sys-"))

    class _TokenPage:
      """Page double returning scripted getComputedStyle token results."""

      url = "http://127.0.0.1:8791/?tag=overview_page"

      def __init__(self, payload: Any):
        self._payload = payload
        self.requested_tokens: list[str] | None = None

      def evaluate(self, script: str, arg: object = None) -> Any:
        """Returns scripted getComputedStyle token results."""
        del script
        if isinstance(arg, list):
          self.requested_tokens = list(arg)
        return self._payload

    def _baseline_payload() -> dict[str, dict[str, Any]]:
      return {
          token: {"raw": hex_val, "resolved": hex_val, "valid": True}
          for token, hex_val in invariants.GM3_LIGHT_MODE_TOKENS.items()
      }

    # Positive: mixed shorthand hex, rgb(), and 6-digit hex all pass.
    healthy_payload = _baseline_payload()
    healthy_payload["--mat-sys-surface"] = {
        "raw": "#fff",
        "resolved": "rgb(255, 255, 255)",
        "valid": True,
    }
    healthy_payload["--mat-sys-primary"] = {
        "raw": "#0b57d0",
        "resolved": "rgb(11, 87, 208)",
        "valid": True,
    }
    healthy_page = _TokenPage(healthy_payload)
    self.assertEqual(invariants.check_gm3_light_tokens(healthy_page), [])
    self.assertEqual(
        healthy_page.requested_tokens, list(invariants.GM3_LIGHT_MODE_TOKENS)
    )
    invariants.assert_gm3_light_tokens(healthy_page)

    # Negative 1: missing / empty token.
    missing_payload = _baseline_payload()
    missing_payload["--mat-sys-primary"] = {
        "raw": "",
        "resolved": "",
        "valid": False,
    }
    missing_violations = invariants.check_gm3_light_tokens(
        _TokenPage(missing_payload)
    )
    self.assertEqual(len(missing_violations), 1)
    self.assertIn("--mat-sys-primary", missing_violations[0])
    self.assertIn("missing", missing_violations[0])
    with self.assertRaisesRegex(AssertionError, "--mat-sys-primary"):
      invariants.assert_gm3_light_tokens(_TokenPage(missing_payload))

    # Negative 2: CSS-wide keyword fallback (`initial`) is rejected.
    keyword_payload = _baseline_payload()
    keyword_payload["--mat-sys-shadow"] = {
        "raw": "initial",
        "resolved": "rgb(0, 0, 0)",
        "valid": True,
    }
    keyword_violations = invariants.check_gm3_light_tokens(
        _TokenPage(keyword_payload)
    )
    self.assertEqual(len(keyword_violations), 1)
    self.assertIn("--mat-sys-shadow", keyword_violations[0])
    self.assertIn("keyword fallback", keyword_violations[0])

    # Negative 3: wrong hex value.
    wrong_payload = _baseline_payload()
    wrong_payload["--mat-sys-surface"] = {
        "raw": "#131314",
        "resolved": "rgb(19, 19, 20)",
        "valid": True,
    }
    wrong_violations = invariants.check_gm3_light_tokens(
        _TokenPage(wrong_payload)
    )
    self.assertEqual(len(wrong_violations), 1)
    self.assertIn("--mat-sys-surface", wrong_violations[0])
    self.assertIn("#131314", wrong_violations[0])
    self.assertIn("#ffffff", wrong_violations[0])
    with self.assertRaisesRegex(AssertionError, "#131314"):
      invariants.assert_gm3_light_tokens(_TokenPage(wrong_payload))

    # Negative 4: unresolved var() reference (`valid=False`).
    unresolved_payload = _baseline_payload()
    unresolved_payload["--mat-sys-outline"] = {
        "raw": "var(--missing-var)",
        "resolved": "",
        "valid": False,
    }
    unresolved_violations = invariants.check_gm3_light_tokens(
        _TokenPage(unresolved_payload)
    )
    self.assertEqual(len(unresolved_violations), 1)
    self.assertIn("--mat-sys-outline", unresolved_violations[0])
    self.assertIn("failed to resolve", unresolved_violations[0])
    with self.assertRaisesRegex(AssertionError, "--mat-sys-outline"):
      invariants.assert_gm3_light_tokens(_TokenPage(unresolved_payload))

    # Defensive checks: invalid caller expected hex and non-mapping JS output.
    with self.assertRaisesRegex(ValueError, "Invalid expected hex"):
      invariants.check_gm3_light_tokens(
          healthy_page, expected_tokens={"--mat-sys-primary": "not-a-color"}
      )
    with self.assertRaisesRegex(TypeError, "Expected mapping"):
      invariants.check_gm3_light_tokens(_TokenPage([]))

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

  def __init__(
      self,
      log: list[_LogEntry],
      selector: str,
      attributes: dict[tuple[str, str], str] | None = None,
      *,
      counts: dict[str, int] | None = None,
  ):
    self.log = log
    self.selector = selector
    self._counts = counts or {}
    self.first = self
    self.last = self
    self._attributes = attributes or {}

  def locator(self, selector: str) -> "_LoggingLocator":
    return _LoggingLocator(
        self.log,
        f"{self.selector} {selector}",
        attributes=self._attributes,
        counts=self._counts,
    )

  def filter(self, **kwargs: Any) -> "_LoggingLocator":
    matches = _LoggingLocator(
        self.log,
        self.selector,
        attributes=self._attributes,
        counts=self._counts,
    )
    self.log.append(("filter", matches, (self,), kwargs))
    return matches

  def get_attribute(self, name: str) -> str | None:
    return self._attributes.get((self.selector, name), "mat-drawer-opened")

  def count(self) -> int:
    return self._counts.get(self.selector, 0)

  def click(self) -> None:
    self.log.append(("click", self, (), {}))

  def fill(self, value: str) -> None:
    self.log.append(("fill", self, (value,), {}))

  def press(self, key: str) -> None:
    self.log.append(("press", self, (key,), {}))

  def blur(self) -> None:
    self.log.append(("blur", self, (), {}))

  def evaluate(self, expression: str, *args: Any) -> None:
    self.log.append(("evaluate", self, (expression, *args), {}))


class _LoggingPage:
  """Page double whose locators and mouse write to one log."""

  def __init__(
      self,
      log: list[_LogEntry],
      attributes: dict[tuple[str, str], str] | None = None,
      *,
      counts: dict[str, int] | None = None,
  ):
    self.log = log
    self._counts = counts or {}
    self._attributes = attributes or {}
    self.mouse = mock.Mock()
    self.mouse.move.side_effect = lambda *xy: log.append(("move", None, xy, {}))

  def goto(self, url: str, **kwargs: Any) -> None:
    self.log.append(("goto", self, (url,), kwargs))

  def locator(self, selector: str) -> _LoggingLocator:
    return _LoggingLocator(
        self.log, selector, attributes=self._attributes, counts=self._counts
    )

  def wait_for_function(self, expression: str, **kwargs: Any) -> None:
    self.log.append(("wait_for_function", None, (expression,), kwargs))

  def wait_for_timeout(self, timeout_ms: float) -> None:
    self.log.append(("wait_for_timeout", None, (timeout_ms,), {}))

  def expect_response(
      self, predicate: Any, **kwargs: Any
  ) -> contextlib.AbstractContextManager[Any]:
    self.log.append(("expect_response", None, (predicate,), kwargs))
    return contextlib.nullcontext(
        types.SimpleNamespace(
            value=types.SimpleNamespace(finished=lambda: None)
        )
    )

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

  def test_search_trace_viewer_events_checks_positive_matches(self) -> None:
    """Verifies Trace Viewer search requires non-zero results and next btn."""
    ui_helpers.search_trace_viewer_events(self.page, "  fusion  ")

    self.assertEqual(
        self._actions(),
        [
            "to_be_visible",
            "to_have_count",
            "wait_for_function",
            "expect_response",
            "fill",
            "to_have_value",
            "to_be_attached",
            "to_have_text",
            "to_be_enabled",
            "move",
        ],
    )
    (loading_clear,) = self._calls("to_have_count")
    expected_loading_selector = (
        "trace-viewer-container .loading-overlay,"
        " trace-viewer-container .incremental-loading"
    )
    self.assertEqual(
        (loading_clear[1].selector, loading_clear[2]),
        (expected_loading_selector, (0,)),
    )
    (ready_wait,) = self._calls("wait_for_function")
    self.assertIn("traceProcessEnd", ready_wait[2][0])
    self.assertIn("wasmMemoryBytes", ready_wait[2][0])
    (response_wait,) = self._calls("expect_response")
    predicate = response_wait[2][0]
    self.assertTrue(
        predicate(
            types.SimpleNamespace(
                ok=True, url="http://localhost/data?search_prefix=fusion"
            )
        )
    )
    self.assertFalse(
        predicate(
            types.SimpleNamespace(
                ok=False, url="http://localhost/data?search_prefix=fusion"
            )
        )
    )
    self.assertFalse(
        predicate(
            types.SimpleNamespace(
                ok=True, url="http://localhost/data?search_prefix=other"
            )
        )
    )
    (fill_call,) = self._calls("fill")
    self.assertEqual(
        fill_call[1].selector,
        "trace-viewer-container"
        " input[aria-label='Search trace events']:visible",
    )
    self.assertEqual(fill_call[2], ("fusion",))
    (value_check,) = self._calls("to_have_value")
    self.assertEqual(value_check[2], ("fusion",))
    (count_check,) = self._calls("to_have_text")
    self.assertEqual(
        count_check[1].selector,
        "trace-viewer-container .search-result-count",
    )
    count_pattern = count_check[2][0]
    self.assertRegex("1 result", count_pattern)
    self.assertRegex("7 results", count_pattern)
    self.assertRegex("1 of 1", count_pattern)
    self.assertRegex("128 of 128", count_pattern)
    self.assertNotRegex("", count_pattern)
    self.assertNotRegex("No results", count_pattern)
    self.assertNotRegex("0 results", count_pattern)
    self.assertNotRegex("0 of 0", count_pattern)
    (next_enabled,) = self._calls("to_be_enabled")
    self.assertEqual(
        next_enabled[1].selector,
        "trace-viewer-container"
        " button[aria-label='Next search result']:visible",
    )

    # Prior active search state must be flushed with "" before refilling so
    # stale badges clear and distinctUntilChanged() resets.
    self.log.clear()
    active_search_page = _LoggingPage(
        self.log, counts={"trace-viewer-container .search-result-count": 1}
    )
    ui_helpers.search_trace_viewer_events(active_search_page, "fusion")
    self.assertEqual(
        [entry[2] for entry in self._calls("fill")],
        [("",), ("fusion",)],
    )
    self.assertIn(
        ("trace-viewer-container .search-result-count", (0,)),
        [(e[1].selector, e[2]) for e in self._calls("to_have_count")],
    )
    self.assertEqual(
        [entry[2] for entry in self._calls("wait_for_timeout")], [(500,)]
    )
    with self.assertRaisesRegex(ValueError, "non-empty"):
      ui_helpers.search_trace_viewer_events(self.page, "   ")

  def test_add_trace_viewer_filter_canonicalizes_and_checks_chip(self) -> None:
    """Verifies filter entry submission, chip shortening, and panel reset."""
    ui_helpers.add_trace_viewer_filter(self.page, "event:~fusion")

    self.assertEqual(
        self._actions(),
        [
            "to_be_visible",
            "to_have_count",
            "wait_for_function",
            "to_be_visible",
            "click",
            "to_be_visible",
            "fill",
            "press",
            "to_have_count",
            "to_be_visible",
            "to_be_visible",
            "to_have_count",
            "to_have_count",
            "move",
        ],
    )
    (ready_wait,) = self._calls("wait_for_function")
    self.assertIn("trace-viewer-container canvas#canvas", ready_wait[2][0])
    self.assertIn("traceProcessEnd", ready_wait[2][0])
    (fill_call,) = self._calls("fill")
    self.assertEqual(fill_call[2], ("event_name:~fusion",))
    (press_call,) = self._calls("press")
    self.assertEqual(press_call[2], ("Enter",))
    (chip_filter,) = self._calls("filter")
    self.assertEqual(chip_filter[3], {"has_text": "event~fusion"})
    chip_selector = (
        "#filter-bar:visible filter-chips mat-chip-row.filter-chip:visible"
    )
    expected_loading_selector = (
        "trace-viewer-container .loading-overlay,"
        " trace-viewer-container .incremental-loading"
    )
    self.assertEqual(
        [(e[1].selector, e[2]) for e in self._calls("to_have_count")],
        [
            (expected_loading_selector, (0,)),
            (chip_selector, (1,)),
            ("mat-option", (0,)),
            (expected_loading_selector, (0,)),
        ],
    )

    for expr, expected_fill, expected_chip in (
        (
            "event_name:~convolution_fusion",
            "event_name:~convolution_fusion",
            "event~convoluti...",
        ),
        (
            "event_duration(ms):>=1.5",
            "event_duration:>=1.5",
            "event_duration(...",
        ),
        ("host:~foo::bar", "host:~foo::bar", "host~foo::bar"),
    ):
      with self.subTest(expr=expr):
        self.log.clear()
        ui_helpers.add_trace_viewer_filter(self.page, expr)
        (fill_entry,) = self._calls("fill")
        self.assertEqual(fill_entry[2], (expected_fill,))
        (chip_entry,) = self._calls("filter")
        self.assertEqual(chip_entry[3], {"has_text": expected_chip})

    # Adding another truncated/prefix-matching chip requires count = prior + 1.
    self.log.clear()
    existing_chip_page = _LoggingPage(self.log, counts={chip_selector: 2})
    ui_helpers.add_trace_viewer_filter(
        existing_chip_page, "event_duration(ms):>=2.0"
    )
    self.assertEqual(self._calls("to_have_count")[1][2], (3,))

    for bad_expr in ("", "event", "event:", "event:~   ", ":~fusion"):
      with self.subTest(bad_expr=bad_expr):
        with self.assertRaisesRegex(ValueError, "Invalid Trace Viewer filter"):
          ui_helpers.add_trace_viewer_filter(self.page, bad_expr)

  def test_select_trace_viewer_event_advances_and_verifies_drawer(self) -> None:
    """Verifies selecting an event navigates to a match and opens the drawer."""
    ui_helpers.select_trace_viewer_event(self.page, "convolution")

    clicks = [entry[1].selector for entry in self._calls("click")]
    self.assertEqual(
        clicks,
        [(
            "trace-viewer-container"
            " button[aria-label='Next search result']:visible"
        )],
    )
    text_checks = self._calls("to_have_text")
    self.assertEqual(len(text_checks), 2)
    indexed_pattern = text_checks[1][2][0]
    self.assertRegex("1 of 3", indexed_pattern)
    self.assertNotRegex("3 results", indexed_pattern)
    self.assertNotRegex("No results", indexed_pattern)
    visible_selectors = [
        entry[1].selector for entry in self._calls("to_be_visible")
    ]
    self.assertIn("trace-viewer-container .drawer:visible", visible_selectors)
    (drawer_text,) = self._calls("to_contain_text")
    self.assertEqual(
        drawer_text[1].selector,
        "trace-viewer-container .drawer:visible .event-detail-table-container",
    )
    self.assertRegex("CONVOLUTION_FUSION", drawer_text[2][0])
    self.assertEqual(len(self._calls("move")), 2)
    self.assertEqual(self._actions()[-1], "move")

  def test_trace_viewer_settings_opens_switches_tabs_and_closes(self) -> None:
    """Verifies Settings dialog opens when closed, switches tabs, and closes."""
    ui_helpers.open_trace_viewer_settings_tab(self.page, "General")
    self.assertEqual(
        self._actions(),
        [
            "to_be_visible",
            "click",
            "to_be_visible",
            "to_be_visible",
            "click",
            "to_have_class",
            "to_contain_text",
            "move",
        ],
    )
    self.assertEqual(
        [entry[1].selector for entry in self._calls("to_be_visible")],
        [
            "button[aria-label='Settings']:visible",
            ".settings-dialog-container:visible",
            (
                ".settings-dialog-container:visible .settings-sidebar"
                " button.settings-nav-item"
                ":has(.settings-nav-label:text-is('General'))"
            ),
        ],
    )
    self.assertEqual(
        [entry[1].selector for entry in self._calls("click")],
        [
            "button[aria-label='Settings']:visible",
            (
                ".settings-dialog-container:visible .settings-sidebar"
                " button.settings-nav-item"
                ":has(.settings-nav-label:text-is('General'))"
            ),
        ],
    )
    (active_check,) = self._calls("to_have_class")
    self.assertRegex("settings-nav-item active", active_check[2][0])
    self.assertNotRegex("settings-nav-item inactive", active_check[2][0])
    (section_check,) = self._calls("to_contain_text")
    self.assertEqual(section_check[2], ("Navigation Speed",))

    open_page = _LoggingPage(
        self.log, counts={".settings-dialog-container:visible": 1}
    )
    for tab_arg, expected_label, expected_section in (
        ("Color", "Color settings", "Select Color Palette"),
        ("Feature Flags", "Feature flags", "Experimental Feature Flags"),
    ):
      with self.subTest(tab_arg=tab_arg):
        self.log.clear()
        ui_helpers.open_trace_viewer_settings_tab(open_page, tab_arg)
        self.assertEqual(
            [entry[1].selector for entry in self._calls("click")],
            [(
                ".settings-dialog-container:visible .settings-sidebar"
                " button.settings-nav-item"
                f":has(.settings-nav-label:text-is('{expected_label}'))"
            )],
        )
        (title_check,) = self._calls("to_contain_text")
        self.assertEqual(title_check[2], (expected_section,))

    self.log.clear()
    ui_helpers.close_trace_viewer_settings(self.page)
    self.assertEqual(
        self._actions(),
        [
            "to_be_visible",
            "to_be_visible",
            "click",
            "to_have_count",
            "move",
        ],
    )
    (cancel_filter,) = self._calls("filter")
    cancel_re = cancel_filter[3]["has_text"]
    self.assertRegex(" Cancel ", cancel_re)
    self.assertNotRegex("Cancel all", cancel_re)
    (dismissed,) = self._calls("to_have_count")
    self.assertEqual(
        (dismissed[1].selector, dismissed[2]),
        (".settings-dialog-container", (0,)),
    )

    with self.assertRaisesRegex(ValueError, "Unsupported Trace Viewer"):
      ui_helpers.open_trace_viewer_settings_tab(self.page, "Unknown")

  def test_trace_viewer_v2_dialogs_open_and_close(self) -> None:
    """Verifies Help and Customization v2 dialogs check visibility transitions."""
    ui_helpers.open_trace_viewer_v2_dialog(self.page, "help")
    self.assertEqual(
        self._actions(),
        [
            "not_to_be_visible",
            "to_be_visible",
            "click",
            "to_be_visible",
            "to_contain_text",
            "to_be_visible",
            "move",
        ],
    )
    (help_title,) = self._calls("to_contain_text")
    self.assertEqual(help_title[2], ("Keyboard shortcuts",))

    # Visible color onboarding coach mark is dismissed before clicking Help.
    self.log.clear()
    coach_page = _LoggingPage(
        self.log, counts={".coach-mark-bubble:visible": 1}
    )
    ui_helpers.open_trace_viewer_v2_dialog(coach_page, "help")
    self.assertEqual(
        [entry[1].selector for entry in self._calls("click")],
        [
            ".coach-mark-bubble:visible button.coach-mark-button",
            (
                "trace-viewer-container"
                " button[aria-label='Keyboard shortcuts']:visible,"
                " trace-viewer-container button[aria-label='Help']:visible"
            ),
        ],
    )
    (coach_filter,) = self._calls("filter")
    self.assertRegex(" Got it ", coach_filter[3]["has_text"])
    self.assertNotRegex("Got it now", coach_filter[3]["has_text"])
    (coach_dismissed,) = self._calls("to_have_count")
    self.assertEqual(
        (coach_dismissed[1].selector, coach_dismissed[2]),
        (".coach-mark-bubble:visible", (0,)),
    )

    self.log.clear()
    ui_helpers.close_trace_viewer_dialog(self.page, "help")
    self.assertEqual(
        self._actions(),
        [
            "to_be_visible",
            "to_be_visible",
            "click",
            "not_to_be_visible",
            "move",
        ],
    )
    (help_close_click,) = self._calls("click")
    self.assertIn(
        "md-icon-button[aria-label='Close dialog']",
        help_close_click[1].selector,
    )

    self.log.clear()
    ui_helpers.open_trace_viewer_v2_dialog(self.page, "customization")
    self.assertEqual(
        self._actions(),
        [
            "to_be_attached",
            "not_to_be_visible",
            "evaluate",
            "to_be_attached",
            "evaluate",
            "to_be_visible",
            "to_contain_text",
            "move",
        ],
    )
    enable_call, show_call = self._calls("evaluate")
    self.assertIn("localStorage.setItem", enable_call[2][0])
    self.assertIn("setAttribute('enabled'", enable_call[2][0])
    self.assertIn("requestUpdate()", enable_call[2][0])
    self.assertNotIn("openDialog", enable_call[2][0])
    self.assertEqual(enable_call[2][1], "xprof_ff_enable_customization")
    self.assertEqual(
        show_call[1].selector,
        "trace-viewer-container trace-viewer-customization-panel"
        " md-dialog[aria-label='Preferences']",
    )
    self.assertIn("setAttribute('open'", show_call[2][0])
    (pref_title,) = self._calls("to_contain_text")
    self.assertEqual(pref_title[2], ("Navigation Speed",))

    # Flag restoration must still run if post-enable assertions fail.
    self.log.clear()
    with mock.patch.object(
        _LoggedAssertions,
        "to_be_visible",
        create=True,
        side_effect=AssertionError("dialog did not open"),
    ):
      with self.assertRaisesRegex(AssertionError, "dialog did not open"):
        ui_helpers.open_trace_viewer_customization_panel(self.page)
    self.assertIn("localStorage.removeItem", self._calls("evaluate")[-1][2][0])

    self.log.clear()
    ui_helpers.close_trace_viewer_dialog(self.page, "customization")
    self.assertEqual(
        self._actions(),
        [
            "to_be_visible",
            "to_be_visible",
            "click",
            "not_to_be_visible",
            "evaluate",
            "move",
        ],
    )
    (close_filter,) = self._calls("filter")
    self.assertRegex(" Close ", close_filter[3]["has_text"])
    self.assertNotRegex("Close all", close_filter[3]["has_text"])
    (restore_call,) = self._calls("evaluate")
    self.assertEqual(
        restore_call[1].selector,
        "trace-viewer-container trace-viewer-customization-panel",
    )
    self.assertIn("localStorage.removeItem", restore_call[2][0])
    self.assertIn("removeAttribute('enabled')", restore_call[2][0])
    self.assertIn("requestUpdate()", restore_call[2][0])
    self.assertEqual(
        restore_call[2][1],
        {
            "flagKey": "xprof_ff_enable_customization",
            "flagName": "enable_customization",
        },
    )

    # Flag restoration must still run in finally if closing fails mid-way.
    self.log.clear()
    with mock.patch.object(
        _LoggedAssertions,
        "to_be_visible",
        create=True,
        side_effect=AssertionError("dialog not visible"),
    ):
      with self.assertRaisesRegex(AssertionError, "dialog not visible"):
        ui_helpers.close_trace_viewer_customization_panel(self.page)
    self.assertIn("localStorage.removeItem", self._calls("evaluate")[-1][2][0])

    self.log.clear()
    ui_helpers.close_trace_viewer_dialog(self.page, "settings")
    (settings_dismissed,) = self._calls("to_have_count")
    self.assertEqual(
        (settings_dismissed[1].selector, settings_dismissed[2]),
        (".settings-dialog-container", (0,)),
    )

    with self.assertRaisesRegex(ValueError, "Unsupported Trace Viewer v2"):
      ui_helpers.open_trace_viewer_v2_dialog(self.page, "invalid")
    with self.assertRaisesRegex(ValueError, "Unsupported Trace Viewer dialog"):
      ui_helpers.close_trace_viewer_dialog(self.page, "invalid")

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
    self.assertEqual(self._calls("to_have_attribute"), [])

    # Preserves an explicit truthy new_nav value such as "1".
    self.log.clear()
    ui_helpers.open_tool_with_new_nav(
        self.page,
        "http://127.0.0.1:8791/",
        "/tmp/logdir/tpu_training",
        "tpu_training",
        "overview_page",
        new_nav="1",
    )
    (goto_one,) = self._calls("goto")
    self.assertEqual(
        urllib.parse.parse_qs(urllib.parse.urlsplit(goto_one[2][0]).query)[
            "new_nav"
        ],
        ["1"],
    )

    with self.assertRaisesRegex(ValueError, "Contradictory new_nav"):
      ui_helpers.open_tool_with_new_nav(
          self.page,
          "http://127.0.0.1:8791/",
          "/tmp/logdir/tpu_training",
          "tpu_training",
          "overview_page",
          new_nav="false",
      )

    # Empty-session new_nav drawers with zero tool groups skip group-header
    # visibility checks when expect_groups=False.
    self.log.clear()
    ui_helpers.assert_new_nav_drawer_state(
        self.page, collapsed=False, expect_groups=False
    )
    self.assertEqual(
        [entry[1].selector for entry in self._calls("to_be_visible")],
        ["rack-navigation-drawer"],
    )
    self.assertEqual(self._calls("to_have_attribute"), [])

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
    self.assertEqual(self._calls("to_have_attribute"), [])
    self.assertIn(
        "rack-navigation-drawer rack-navigation-group button.group-header",
        [entry[1].selector for entry in self._calls("to_be_visible")],
    )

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


class _FakeSkippedError(Exception):
  """Sentinel exception raised by stubbed pytest.skip in isolated tests."""


class _FakeFailedError(Exception):
  """Sentinel exception raised by stubbed pytest.fail in isolated tests."""


def _make_probe_page(
    ok_by_url: dict[str, bool], has_gpu: bool
) -> mock.MagicMock:
  """Returns a Playwright page double for Trace Viewer v2 capability probes."""
  probe_page = mock.MagicMock()
  probe_page.request.get.side_effect = lambda u: types.SimpleNamespace(
      ok=ok_by_url.get(u, False)
  )
  probe_page.evaluate.return_value = has_gpu
  return probe_page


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
    fake_pytest.fail = mock.MagicMock()
    fake_pytest.Item = object
    fake_pytest.CallInfo = _StubCallInfo
    fake_pytest.FixtureRequest = object
    fake_pytest.Config = object
    fake_pytest.Session = object

    fake_report_mod: Any = types.ModuleType("tests.ui.sxs_report_generator")
    fake_report_mod.SHARD_DIR_ENV = "XPROF_SXS_SHARD_DIR"
    fake_report_mod.generate_sxs_html_report = mock.MagicMock()
    fake_report_mod.publish_report_artifact = mock.MagicMock()
    fake_report_mod.write_expected_journeys = mock.MagicMock()
    fake_report_mod.write_journey_shard = mock.MagicMock()
    bound_journeys_mod: Any
    if journeys_mod is not None:
      bound_journeys_mod = journeys_mod
    else:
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
      fake_journeys_mod.scenario_requires_trace_viewer_v2 = mock.MagicMock(
          return_value=False
      )
      fake_journeys_mod.skip_if_kernel_viewer_unavailable = mock.MagicMock()
      bound_journeys_mod = fake_journeys_mod

    fake_tests_pkg: Any = types.ModuleType("tests")
    fake_tests_pkg.__path__ = []
    fake_tests_ui_pkg: Any = types.ModuleType("tests.ui")
    fake_tests_ui_pkg.__path__ = [str(module_path.parent)]
    fake_tests_ui_pkg.invariants = invariants
    fake_tests_ui_pkg.journey_capture = journey_capture
    fake_tests_ui_pkg.sxs_diff_engine = sxs_diff_engine
    fake_tests_ui_pkg.sxs_report_generator = fake_report_mod
    fake_tests_ui_pkg.test_user_journeys = bound_journeys_mod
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
        "tests.ui.test_user_journeys": bound_journeys_mod,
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
      self.assertFalse(linked.is_symlink())
      self.assertTrue(linked.is_file())
      self.assertTrue(os.path.samefile(linked, trace_file))
      self.assertEqual(linked.read_bytes(), trace_file.read_bytes())
      self.assertTrue((staged_dir / "multi-host").is_dir())
      self.assertTrue(
          (staged_dir / "kernel-viewer" / "kernel-node-0.xplane.pb").is_file()
      )

      # Verify OSError (e.g. EXDEV or Docker EPERM) falls back to shutil.copy2.
      fallback_dst = tmp_dir / "fallback_copy_dst"
      fallback_dst.mkdir()
      with mock.patch.object(
          ui_helpers.os,
          "link",
          side_effect=PermissionError("hardlinks disallowed"),
      ):
        # pylint: disable=protected-access
        conftest_mod._stage_traces(src_dir, fallback_dst)
        # pylint: enable=protected-access
      copied = fallback_dst / "demo_run" / "host.xplane.pb"
      self.assertFalse(copied.is_symlink())
      self.assertTrue(copied.is_file())
      self.assertFalse(os.path.samefile(copied, trace_file))
      self.assertEqual(copied.read_bytes(), trace_file.read_bytes())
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
    style_wp = sxs_diff_engine.WaypointDiff(
        journey_name="j",
        waypoint_name="00_overview",
        visual=sxs_diff_engine.VisualDiff(
            diff_ratio=0.0,
            total_pixels=100,
            diff_pixels=0,
        ),
        dom=empty_dom,
        network=empty_net,
        diff_hash="h",
        style_tokens=sxs_diff_engine.StyleTokenDiff(
            has_changes=True,
            changed={"--mat-sys-primary": ("#0b57d0", "#1a73e8")},
            diff_digest="abc",
        ),
    )
    # pylint: disable=protected-access
    self.assertIn(
        "mask: Mask covers >50% of page", sxs_mod._describe_divergence(mask_wp)
    )
    self.assertIn(
        "decode: cannot identify image file",
        sxs_mod._describe_divergence(decode_wp),
    )
    self.assertIn(
        "style_tokens: 1 changed (--mat-sys-primary)",
        sxs_mod._describe_divergence(style_wp),
    )
    ab_banner = sxs_mod._format_failure_banner(
        "j", ["00_overview -> style_tokens: 1 changed"], is_ab_comparison=True
    )
    self.assertIn(
        "VISUAL / DOM / STYLE TOKEN / NETWORK DIFF DETECTED", ab_banner
    )
    self.assertIn("style token table", ab_banner)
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

  def test_conftest_dev_shm_lpt_scheduler_and_sxs_sharding(self) -> None:
    """Tests /dev/shm Chromium flag, LPT bucketing, and SxS shard hooks."""
    conftest_mod = self._load_isolated_conftest()
    sxs_mod = self._load_isolated_ui_module("test_journey_sxs.py", conftest_mod)

    # /dev/shm < 512 MiB adds --disable-dev-shm-usage; >= 512 MiB omits it.
    small_shm = types.SimpleNamespace(f_frsize=4096, f_blocks=16384)  # 64 MiB
    large_shm = types.SimpleNamespace(f_frsize=4096, f_blocks=524288)  # 2 GiB
    with (
        mock.patch.object(conftest_mod.sys, "platform", "linux"),
        mock.patch.object(
            conftest_mod.os, "statvfs", return_value=small_shm
        ),
    ):
      small_args = conftest_mod.browser_type_launch_args({"args": []})
    self.assertIn("--disable-dev-shm-usage", small_args["args"])

    with (
        mock.patch.object(conftest_mod.sys, "platform", "linux"),
        mock.patch.object(
            conftest_mod.os, "statvfs", return_value=large_shm
        ),
    ):
      large_args = conftest_mod.browser_type_launch_args({"args": []})
    self.assertNotIn("--disable-dev-shm-usage", large_args["args"])

    # LPT packing handles Playwright browser prefixes (chromium-/firefox-/
    # webkit-) and @sxs suffixes, balancing 7 journeys across 4 & 6 workers.
    journey_ids = [
        "triage.pipeline_and_hardware_bounds",
        "memory.cross_hardware_tpu_to_v6e",
        "compiler.graph_and_multihost_scale",
        "compute.op_profile_and_stats",
        "routing.popstate_resilience_loop",
        "distributed.host_retention_and_trace",
        "full_spectrum.multimodal_endurance",
    ]
    nodeids = [
        "tests/ui/test_journey_sxs.py::"
        f"test_journey_capture_is_reproducible[chromium-{jid}]@sxs"
        for jid in journey_ids
    ]
    # pylint: disable=protected-access
    self.assertEqual(
        conftest_mod._extract_sxs_journey_id(
            "tests/ui/test_journey_sxs.py::"
            "test_journey_capture_is_reproducible[chromium-j.one]@sxs"
        ),
        "j.one",
    )
    self.assertEqual(
        conftest_mod._extract_sxs_journey_id(
            "tests/ui/test_journey_sxs.py::"
            "test_journey_capture_is_reproducible[firefox-j.two]"
        ),
        "j.two",
    )
    self.assertEqual(
        conftest_mod._extract_sxs_journey_id(
            "tests/ui/test_journey_sxs.py::"
            "test_journey_capture_is_reproducible[webkit-j.three]@sxs"
        ),
        "j.three",
    )
    self.assertEqual(
        conftest_mod._extract_sxs_journey_id(
            "tests/ui/test_journey_sxs.py::"
            "test_journey_capture_is_reproducible[j.four]@sxs"
        ),
        "j.four",
    )
    self.assertIsNone(
        conftest_mod._extract_sxs_journey_id(
            "tests/ui/test_user_journeys.py::test_journey[chromium-j.one]"
        )
    )
    buckets_4w = conftest_mod._pack_lpt_buckets(nodeids, 4)
    self.assertEqual(len(buckets_4w), 4)
    flattened_4w: list[int] = []
    for bucket in buckets_4w:
      flattened_4w.extend(bucket)
    self.assertCountEqual(flattened_4w, list(range(len(nodeids))))
    weights = conftest_mod._SXS_JOURNEY_WEIGHTS
    loads_4w = [
        sum(weights[journey_ids[idx]] for idx in bucket)
        for bucket in buckets_4w
    ]
    self.assertAlmostEqual(max(loads_4w), 205.8, places=1)
    # Heaviest journeys must not collide in the same worker bucket.
    full_idx = journey_ids.index("full_spectrum.multimodal_endurance")
    compute_idx = journey_ids.index("compute.op_profile_and_stats")
    self.assertTrue(
        all(not (full_idx in b and compute_idx in b) for b in buckets_4w)
    )

    buckets_6w = conftest_mod._pack_lpt_buckets(nodeids, 6)
    loads_6w = [
        sum(weights[journey_ids[idx]] for idx in bucket)
        for bucket in buckets_6w
    ]
    self.assertAlmostEqual(max(loads_6w), 150.3, places=1)
    self.assertEqual(conftest_mod._pack_lpt_buckets(nodeids, 0), [])
    # pylint: enable=protected-access

    # Scheduler hook stays inactive when XPROF_SXS_SHARD_DIR is unset.
    with mock.patch.dict(os.environ, {}, clear=False):
      os.environ.pop("XPROF_SXS_SHARD_DIR", None)
      self.assertIsNone(conftest_mod.pytest_xdist_make_scheduler(None, None))

    # Exercise _LptSxsScheduler.schedule() with stubbed xdist LoadScheduling.
    class _FakeLoadScheduling:
      """Minimal stub matching xdist.scheduler.load.LoadScheduling."""

      def __init__(self, config: Any, log: Any) -> None:
        self.config = config
        self.log = log
        self.collection_is_completed = True
        self.collection: list[str] | None = None
        self.pending: list[int] = []
        self.node2collection: dict[Any, list[str]] = {}
        self.node2pending: dict[Any, list[int]] = {}
        self.rescheduled = False

      @property
      def nodes(self) -> list[Any]:
        return list(self.node2pending.keys())

      def _check_nodes_have_same_collection(self) -> bool:
        return True

      def schedule(self) -> None:
        self.rescheduled = True

    fake_xdist_load: Any = types.ModuleType("xdist.scheduler.load")
    fake_xdist_load.LoadScheduling = _FakeLoadScheduling
    fake_xdist_sched: Any = types.ModuleType("xdist.scheduler")
    fake_xdist_sched.load = fake_xdist_load
    fake_xdist: Any = types.ModuleType("xdist")
    fake_xdist.scheduler = fake_xdist_sched

    with (
        mock.patch.dict(
            sys.modules,
            {
                "xdist": fake_xdist,
                "xdist.scheduler": fake_xdist_sched,
                "xdist.scheduler.load": fake_xdist_load,
            },
        ),
        mock.patch.dict(os.environ, {"XPROF_SXS_SHARD_DIR": "/tmp/sxs"}),
    ):
      sched = conftest_mod.pytest_xdist_make_scheduler(
          object(), mock.MagicMock()
      )
      self.assertIsNotNone(sched)
      workers = [mock.MagicMock() for _ in range(4)]
      for worker in workers:
        sched.node2pending[worker] = []
        sched.node2collection[worker] = list(nodeids)
      sched.schedule()
      for worker, expected_bucket in zip(workers, buckets_4w, strict=True):
        worker.send_runtest_some.assert_called_once_with(expected_bucket)
        worker.shutdown.assert_called_once()
      # Second schedule() call delegates to super().schedule().
      sched.schedule()
      self.assertTrue(sched.rescheduled)

      # Empty collection still shuts down every active worker without hanging.
      empty_sched = conftest_mod.pytest_xdist_make_scheduler(
          object(), mock.MagicMock()
      )
      empty_workers = [mock.MagicMock() for _ in range(2)]
      for worker in empty_workers:
        empty_sched.node2pending[worker] = []
        empty_sched.node2collection[worker] = []
      empty_sched.schedule()
      for worker in empty_workers:
        worker.send_runtest_some.assert_not_called()
        worker.shutdown.assert_called_once()

    # Both collection hooks record expected journeys on controller / -n 0 only.
    with tempfile.TemporaryDirectory() as tmp:
      shard_dir = os.path.join(tmp, "shards")
      with mock.patch.dict(
          os.environ, {"XPROF_SXS_SHARD_DIR": shard_dir}, clear=False
      ):
        os.environ.pop("PYTEST_XDIST_WORKER", None)
        conftest_mod.sxs_report_generator.write_expected_journeys.reset_mock()
        conftest_mod.pytest_xdist_node_collection_finished(None, nodeids)
        conftest_mod.sxs_report_generator.write_expected_journeys.assert_called_once_with(
            shard_dir, journey_ids
        )

        # Multiple workers sharing one controller config write once only, and
        # multi-browser duplicate IDs are preserved for fail-closed merge.
        conftest_mod.sxs_report_generator.write_expected_journeys.reset_mock()
        shared_config = types.SimpleNamespace()
        node_gw0 = types.SimpleNamespace(config=shared_config)
        node_gw1 = types.SimpleNamespace(config=shared_config)
        dup_nodeids = [
            "tests/ui/test_journey_sxs.py::test_x[chromium-j_dup]",
            "tests/ui/test_journey_sxs.py::test_x[firefox-j_dup]",
        ]
        conftest_mod.pytest_xdist_node_collection_finished(
            node_gw0, dup_nodeids
        )
        conftest_mod.pytest_xdist_node_collection_finished(
            node_gw1, dup_nodeids
        )
        conftest_mod.sxs_report_generator.write_expected_journeys.assert_called_once_with(
            shard_dir, ["j_dup", "j_dup"]
        )

        conftest_mod.sxs_report_generator.write_expected_journeys.reset_mock()
        fake_session = types.SimpleNamespace(
            items=[types.SimpleNamespace(nodeid=n) for n in nodeids]
        )
        conftest_mod.pytest_collection_finish(fake_session)
        conftest_mod.sxs_report_generator.write_expected_journeys.assert_called_once_with(
            shard_dir, journey_ids
        )

      def _fake_config(dist_mode: str) -> Any:
        return types.SimpleNamespace(
            getoption=lambda name, default=None: (
                dist_mode if name == "dist" else default
            )
        )

      # sxs_collector in -n 0 mode (no worker, no shard dir) writes report.
      with mock.patch.dict(
          os.environ, {"XPROF_SXS_REPORT_DIR": tmp}, clear=False
      ):
        os.environ.pop("XPROF_SXS_SHARD_DIR", None)
        os.environ.pop("PYTEST_XDIST_WORKER", None)
        sxs_mod.generate_sxs_html_report.reset_mock()
        gen_serial = sxs_mod.sxs_collector(
            _fake_config("no"),
            tmp,
            "http://127.0.0.1:8001",
            "http://127.0.0.1:8000",
        )
        next(gen_serial)
        with self.assertRaises(StopIteration):
          next(gen_serial)
        sxs_mod.generate_sxs_html_report.assert_called_once()

      # sxs_collector under --dist=loadgroup (pytest.ini default) writes report.
      with mock.patch.dict(
          os.environ,
          {"PYTEST_XDIST_WORKER": "gw0", "XPROF_SXS_REPORT_DIR": tmp},
          clear=False,
      ):
        os.environ.pop("XPROF_SXS_SHARD_DIR", None)
        sxs_mod.generate_sxs_html_report.reset_mock()
        gen_loadgroup = sxs_mod.sxs_collector(
            _fake_config("loadgroup"),
            tmp,
            "http://127.0.0.1:8001",
            "http://127.0.0.1:8000",
        )
        next(gen_loadgroup)
        with self.assertRaises(StopIteration):
          next(gen_loadgroup)
        sxs_mod.generate_sxs_html_report.assert_called_once()

      # sxs_collector under --dist=load without shard dir fails fast.
      with mock.patch.dict(
          os.environ,
          {"PYTEST_XDIST_WORKER": "gw0", "XPROF_SXS_REPORT_DIR": tmp},
          clear=False,
      ):
        os.environ.pop("XPROF_SXS_SHARD_DIR", None)
        sxs_mod.generate_sxs_html_report.reset_mock()
        gen_unsafe = sxs_mod.sxs_collector(
            _fake_config("load"),
            tmp,
            "http://127.0.0.1:8001",
            "http://127.0.0.1:8000",
        )
        with self.assertRaisesRegex(RuntimeError, "XPROF_SXS_SHARD_DIR"):
          next(gen_unsafe)
        sxs_mod.generate_sxs_html_report.assert_not_called()

      # Worker process must NOT write expected_journeys.json.
      with mock.patch.dict(
          os.environ,
          {"XPROF_SXS_SHARD_DIR": shard_dir, "PYTEST_XDIST_WORKER": "gw0"},
          clear=False,
      ):
        conftest_mod.sxs_report_generator.write_expected_journeys.reset_mock()
        conftest_mod.pytest_collection_finish(fake_session)
        conftest_mod.sxs_report_generator.write_expected_journeys.assert_not_called()

        # sxs_collector must skip HTML report write in shard mode.
        sxs_mod.generate_sxs_html_report.reset_mock()
        collector_gen = sxs_mod.sxs_collector(
            _fake_config("load"),
            tmp,
            "http://127.0.0.1:8001",
            "http://127.0.0.1:8000",
        )
        next(collector_gen)
        with self.assertRaises(StopIteration):
          next(collector_gen)
        sxs_mod.generate_sxs_html_report.assert_not_called()

        # Missing fixture writes a "skipped" shard before invoking pytest.skip.
        run_dir = pathlib.Path(tmp) / "present_run"
        run_dir.mkdir()
        sxs_mod.write_journey_shard.reset_mock()
        sxs_mod.pytest.skip.side_effect = RuntimeError("skipped_marker")
        missing_scenario = types.SimpleNamespace(
            id="missing.fixture",
            fixture="present_run",
            initial_tool="overview_page",
            steps=(),
        )
        with (
            mock.patch.object(
                sxs_mod,
                "resolve_scenario_runs",
                return_value=types.SimpleNamespace(
                    id="missing.fixture",
                    fixture="absent_run",
                    initial_tool="overview_page",
                    steps=(),
                ),
            ),
            self.assertRaisesRegex(RuntimeError, "skipped_marker"),
        ):
          sxs_mod.test_journey_capture_is_reproducible(
              mock.MagicMock(),
              "http://127.0.0.1:8001",
              "http://127.0.0.1:8000",
              tmp,
              [],
              missing_scenario,
          )
        sxs_mod.write_journey_shard.assert_called_once()
        self.assertEqual(
            sxs_mod.write_journey_shard.call_args.kwargs["status"], "skipped"
        )

        # Divergent journey writes shard before raising AssertionError and uses
        # include_report_images=False.
        sxs_mod.write_journey_shard.reset_mock()
        present_scenario = types.SimpleNamespace(
            id="divergent.journey",
            fixture="present_run",
            initial_tool="overview_page",
            steps=(),
        )
        base_cap = journey_capture.WaypointCapture(
            name="00_overview_page",
            png_bytes=b"",
            html="<div>before</div>",
            requests=[],
            stabilized=True,
        )
        cand_cap = journey_capture.WaypointCapture(
            name="00_overview_page",
            png_bytes=b"",
            html="<div>after</div>",
            requests=[],
            stabilized=True,
        )
        eval_calls: list[dict[str, Any]] = []
        orig_eval = sxs_diff_engine.SxsDiffEngine.evaluate_waypoint

        def _spy_eval(
            engine_self: Any, *args: Any, **kwargs: Any
        ) -> sxs_diff_engine.WaypointDiff:
          eval_calls.append(kwargs)
          return orig_eval(engine_self, *args, **kwargs)

        with (
            mock.patch.object(
                sxs_mod,
                "resolve_scenario_runs",
                return_value=present_scenario,
            ),
            mock.patch.object(
                sxs_mod,
                "_walk_journey",
                side_effect=[[base_cap], [cand_cap]],
            ),
            mock.patch.object(
                sxs_diff_engine.SxsDiffEngine,
                "evaluate_waypoint",
                autospec=True,
                side_effect=_spy_eval,
            ),
            self.assertRaisesRegex(AssertionError, "DIFF DETECTED"),
        ):
          sxs_mod.test_journey_capture_is_reproducible(
              mock.MagicMock(),
              "http://127.0.0.1:8001",
              "http://127.0.0.1:8000",
              tmp,
              [],
              present_scenario,
          )
        self.assertEqual(len(eval_calls), 1)
        self.assertFalse(eval_calls[0]["include_report_images"])
        sxs_mod.write_journey_shard.assert_called_once()
        self.assertEqual(
            sxs_mod.write_journey_shard.call_args.args[1], "divergent.journey"
        )

  def test_stage_synthesized_runs_gpu_trace_link_and_copy_fallback(self):
    """Verifies stage_synthesized_runs hard-links or copies GPU trace."""
    with tempfile.TemporaryDirectory() as tmpdir:
      root = pathlib.Path(tmpdir)
      repo_root = root / "repo"
      gpu_src = (
          repo_root / "convert" / "test_xplanes" / "gpu_training_2.xplane.pb"
      )
      gpu_src.parent.mkdir(parents=True)
      gpu_bytes = b"fake-gpu-xplane-payload"
      gpu_src.write_bytes(gpu_bytes)

      with mock.patch.object(
          ui_helpers,
          "_CONTAINER_GPU_TRACE",
          root / "absent_container_gpu.xplane.pb",
      ):
        staged_link = root / "staged_link"
        staged_link.mkdir()
        ui_helpers.stage_synthesized_runs(staged_link, repo_root)
        linked_gpu = staged_link / "gpu-training" / "gpu-node-1.xplane.pb"
        self.assertTrue(linked_gpu.is_file())
        self.assertFalse(linked_gpu.is_symlink())
        self.assertTrue(os.path.samefile(linked_gpu, gpu_src))
        self.assertEqual(linked_gpu.read_bytes(), gpu_bytes)

        staged_copy = root / "staged_copy"
        staged_copy.mkdir()
        with mock.patch.object(
            ui_helpers.os, "link", side_effect=OSError("cross-device link")
        ):
          ui_helpers.stage_synthesized_runs(staged_copy, repo_root)
        copied_gpu = staged_copy / "gpu-training" / "gpu-node-1.xplane.pb"
        self.assertTrue(copied_gpu.is_file())
        self.assertFalse(copied_gpu.is_symlink())
        self.assertFalse(os.path.samefile(copied_gpu, gpu_src))
        self.assertEqual(copied_gpu.read_bytes(), gpu_bytes)

  def test_user_journeys_dispatch_action_trace_viewer_and_goto_params(
      self,
  ) -> None:
    """Verifies Trace Viewer ActionType dispatch and GOTO query parameters."""
    conftest_mod = self._load_isolated_conftest()
    journeys_mod = self._load_isolated_ui_module(
        "test_user_journeys.py", conftest_mod
    )
    action_type = journeys_mod.ActionType
    journey_step = journeys_mod.JourneyStep
    fake_page = mock.MagicMock()

    dispatch_cases = (
        (
            action_type.SEARCH_TRACE_VIEWER,
            "fusion",
            "search_trace_viewer_events",
        ),
        (
            action_type.ADD_TRACE_VIEWER_FILTER,
            "event_name:~fusion",
            "add_trace_viewer_filter",
        ),
        (
            action_type.SELECT_TRACE_VIEWER_EVENT,
            "fusion",
            "select_trace_viewer_event",
        ),
        (
            action_type.OPEN_TRACE_VIEWER_SETTINGS_TAB,
            "Color",
            "open_trace_viewer_settings_tab",
        ),
        (
            action_type.OPEN_TRACE_VIEWER_V2_DIALOG,
            "help",
            "open_trace_viewer_v2_dialog",
        ),
        (
            action_type.CLOSE_TRACE_VIEWER_DIALOG,
            "settings",
            "close_trace_viewer_dialog",
        ),
    )
    for action, target, helper_name in dispatch_cases:
      with self.subTest(action=action.value, target=target):
        with mock.patch.object(
            journeys_mod, helper_name, autospec=True
        ) as mock_helper:
          step = journey_step(
              action=action, target=target, expected_selector="trace-viewer"
          )
          journeys_mod.dispatch_action(
              fake_page, "http://127.0.0.1:8791", "/tmp/logdir", step
          )
        mock_helper.assert_called_once_with(fake_page, target)

    goto_step = journey_step(
        action=action_type.GOTO,
        target="tpu-training/trace_viewer?use_trace_viewer_v2=true",
        expected_selector="trace-viewer-container canvas#canvas",
    )
    with (
        mock.patch.object(
            journeys_mod,
            "_resolve_run_name",
            autospec=True,
            return_value="tpu-training",
        ),
        mock.patch.object(
            journeys_mod, "_wait_for_tool_data", autospec=True
        ) as mock_wait,
    ):
      journeys_mod.dispatch_action(
          fake_page, "http://127.0.0.1:8791", "/tmp/logdir", goto_step
      )
    fake_page.goto.assert_called_once()
    goto_url = fake_page.goto.call_args.args[0]
    parsed_query = urllib.parse.parse_qs(urllib.parse.urlsplit(goto_url).query)
    self.assertEqual(
        parsed_query,
        {
            "session_path": ["/tmp/logdir/tpu-training"],
            "run": ["tpu-training"],
            "tag": ["trace_viewer"],
            "use_trace_viewer_v2": ["true"],
        },
    )
    mock_wait.assert_called_once_with(fake_page, "trace_viewer")

    self.assertEqual(
        journeys_mod._parse_goto_target(  # pylint: disable=protected-access
            "tpu-training?use_trace_viewer_v2=true&path=a/b&blank="
        ),
        (
            "tpu-training",
            "overview_page",
            {"use_trace_viewer_v2": "true", "path": "a/b", "blank": ""},
        ),
    )

    for bad_target in (
        "tpu-training/trace_viewer?tag=overview_page",
        "tpu-training/trace_viewer?tag=",
        "tpu-training/trace_viewer?server_url=http://other",
        "tpu-training?session_path=/other",
    ):
      with self.subTest(bad_target=bad_target):
        bad_goto_step = journey_step(
            action=action_type.GOTO,
            target=bad_target,
            expected_selector="trace-viewer",
        )
        with mock.patch.object(
            journeys_mod, "_resolve_run_name", autospec=True
        ) as mock_resolve:
          with self.assertRaisesRegex(ValueError, "Reserved query parameter"):
            journeys_mod.dispatch_action(
                fake_page, "http://127.0.0.1:8791", "/tmp/logdir", bad_goto_step
            )
        mock_resolve.assert_not_called()

    unknown_step = journey_step(
        action="unknown_action",  # type: ignore[arg-type]
        target="x",
        expected_selector="body",
    )
    with self.assertRaisesRegex(ValueError, "Unsupported journey action"):
      journeys_mod.dispatch_action(
          fake_page, "http://127.0.0.1:8791", "/tmp/logdir", unknown_step
      )

  def test_diagnostic_journeys_includes_trace_viewer_angular_chrome_workflow(
      self,
  ) -> None:
    """Verifies the Trace Viewer Angular chrome workflow catalog definition."""
    conftest_mod = self._load_isolated_conftest()
    journeys_mod = self._load_isolated_ui_module(
        "test_user_journeys.py", conftest_mod
    )
    action_type = journeys_mod.ActionType

    scenarios = journeys_mod.load_journey_scenarios()
    by_id = {scenario.id: scenario for scenario in scenarios}
    self.assertIn("trace_viewer.angular_chrome_workflow", by_id)
    scenario = by_id["trace_viewer.angular_chrome_workflow"]
    self.assertEqual(scenario.fixture, "tpu-training")
    self.assertEqual(scenario.initial_tool, "overview_page")
    self.assertEqual(
        [(step.action, step.target) for step in scenario.steps],
        [
            (
                action_type.GOTO,
                "tpu-training/trace_viewer?use_trace_viewer_v2=true",
            ),
            (action_type.ADD_TRACE_VIEWER_FILTER, "event_name:~fusion"),
            (action_type.SEARCH_TRACE_VIEWER, "fusion"),
            (action_type.SELECT_TRACE_VIEWER_EVENT, "fusion"),
        ],
    )
    for step in scenario.steps:
      self.assertEqual(
          step.expected_selector, "trace-viewer-container canvas#canvas"
      )
      self.assertEqual(step.expected_url_substring, "use_trace_viewer_v2=true")

    self.assertEqual(
        sxs_diff_engine.waypoint_names(scenario),
        [
            "00_overview_page",
            "01_goto_tpu-training/trace_viewer?use_trace_viewer_v2=true",
            "02_add_trace_viewer_filter_event_name:~fusion",
            "03_search_trace_viewer_fusion",
            "04_select_trace_viewer_event_fusion",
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

  def test_diagnostic_journeys_includes_trace_viewer_dialogs_and_overlays(
      self,
  ) -> None:
    """Verifies the Trace Viewer dialogs and overlays catalog definition."""
    conftest_mod = self._load_isolated_conftest()
    journeys_mod = self._load_isolated_ui_module(
        "test_user_journeys.py", conftest_mod
    )
    action_type = journeys_mod.ActionType

    scenarios = journeys_mod.load_journey_scenarios()
    by_id = {scenario.id: scenario for scenario in scenarios}
    self.assertIn("trace_viewer.dialogs_and_overlays", by_id)
    scenario = by_id["trace_viewer.dialogs_and_overlays"]
    self.assertEqual(scenario.fixture, "tpu-training")
    self.assertEqual(scenario.initial_tool, "overview_page")
    self.assertEqual(
        [(step.action, step.target) for step in scenario.steps],
        [
            (
                action_type.GOTO,
                "tpu-training/trace_viewer?use_trace_viewer_v2=true",
            ),
            (action_type.OPEN_TRACE_VIEWER_SETTINGS_TAB, "General"),
            (action_type.OPEN_TRACE_VIEWER_SETTINGS_TAB, "Color"),
            (action_type.OPEN_TRACE_VIEWER_SETTINGS_TAB, "Feature Flags"),
            (action_type.CLOSE_TRACE_VIEWER_DIALOG, "settings"),
            (action_type.OPEN_TRACE_VIEWER_V2_DIALOG, "help"),
            (action_type.CLOSE_TRACE_VIEWER_DIALOG, "help"),
            (action_type.OPEN_TRACE_VIEWER_V2_DIALOG, "customization"),
            (action_type.CLOSE_TRACE_VIEWER_DIALOG, "customization"),
        ],
    )
    for step in scenario.steps:
      self.assertEqual(
          step.expected_selector, "trace-viewer-container canvas#canvas"
      )
      self.assertEqual(step.expected_url_substring, "use_trace_viewer_v2=true")

    self.assertEqual(
        sxs_diff_engine.waypoint_names(scenario),
        [
            "00_overview_page",
            "01_goto_tpu-training/trace_viewer?use_trace_viewer_v2=true",
            "02_open_trace_viewer_settings_tab_General",
            "03_open_trace_viewer_settings_tab_Color",
            "04_open_trace_viewer_settings_tab_Feature Flags",
            "05_close_trace_viewer_dialog_settings",
            "06_open_trace_viewer_v2_dialog_help",
            "07_close_trace_viewer_dialog_help",
            "08_open_trace_viewer_v2_dialog_customization",
            "09_close_trace_viewer_dialog_customization",
        ],
    )

  def test_sxs_walk_journey_sets_reduced_motion_and_suppresses_onboarding(
      self,
  ) -> None:
    """Verifies SxS _walk_journey enables reduced motion and onboarding keys."""
    conftest_mod = self._load_isolated_conftest()
    journeys_mod = self._load_isolated_ui_module(
        "test_user_journeys.py", conftest_mod
    )
    sxs_mod = self._load_isolated_ui_module(
        "test_journey_sxs.py", conftest_mod, journeys_mod=journeys_mod
    )

    fake_context = mock.MagicMock()
    fake_page = mock.MagicMock()
    fake_context.new_page.return_value = fake_page
    fake_browser = mock.MagicMock()
    fake_browser.new_context.return_value = fake_context
    empty_scenario = journeys_mod.JourneyScenario(
        id="trace_viewer.init_check",
        fixture="tpu-training",
        initial_tool="overview_page",
        steps=(),
    )
    with (
        mock.patch.object(sxs_mod, "expect"),
        mock.patch.object(
            sxs_mod,
            "capture_waypoint",
            autospec=True,
            return_value=journey_capture.WaypointCapture(
                name="00_overview_page", png_bytes=b"", html="", requests=[]
            ),
        ),
    ):
      # pylint: disable=protected-access
      sxs_mod._walk_journey(
          fake_browser,
          "http://127.0.0.1:8791",
          "/tmp/logdir",
          empty_scenario,
          ["00_overview_page"],
      )
      # pylint: enable=protected-access
    fake_browser.new_context.assert_called_once()
    self.assertEqual(
        fake_browser.new_context.call_args.kwargs.get("reduced_motion"),
        "reduce",
    )
    fake_context.add_init_script.assert_called_once()
    init_script = fake_context.add_init_script.call_args.args[0]
    self.assertIn("trace_viewer_palette_prompted", init_script)
    self.assertIn("trace_viewer_timing_prompted_v2", init_script)

  def test_trace_viewer_v2_ready_js_uses_shared_journey_capture_constants(
      self,
  ) -> None:
    """Verifies ui_helpers embeds shared v2 readiness constants."""
    # pylint: disable=protected-access
    self.assertIn(
        journey_capture.TRACE_VIEWER_V2_CANVAS_SELECTOR,
        ui_helpers._TRACE_VIEWER_V2_READY_JS,
    )
    self.assertIn(
        journey_capture.TRACE_VIEWER_V2_LOADING_SELECTOR,
        ui_helpers._TRACE_VIEWER_V2_READY_JS,
    )
    self.assertIn(
        journey_capture.TRACE_VIEWER_V2_LOADED_JS_EXPR,
        ui_helpers._TRACE_VIEWER_V2_READY_JS,
    )
    # pylint: enable=protected-access

  def test_scenario_requires_trace_viewer_v2_detection(self) -> None:
    """Verifies Trace Viewer v2 scenario detection on catalog and cases."""
    conftest_mod = self._load_isolated_conftest()
    journeys_mod = self._load_isolated_ui_module(
        "test_user_journeys.py", conftest_mod
    )
    action_type = journeys_mod.ActionType
    step_cls = journeys_mod.JourneyStep
    scenario_cls = journeys_mod.JourneyScenario

    scenarios = journeys_mod.load_journey_scenarios()
    v2_ids = [
        s.id
        for s in scenarios
        if journeys_mod.scenario_requires_trace_viewer_v2(s)
    ]
    self.assertEqual(
        v2_ids,
        [
            "trace_viewer.angular_chrome_workflow",
            "trace_viewer.dialogs_and_overlays",
        ],
    )

    cases = (
        (
            "goto_v2_param",
            action_type.GOTO,
            "tpu-training/trace_viewer?use_trace_viewer_v2=true",
            "",
            True,
        ),
        (
            "expected_url_v2_param",
            action_type.ADD_TRACE_VIEWER_FILTER,
            "event_name:~fusion",
            "use_trace_viewer_v2=true",
            True,
        ),
        (
            "v2_only_dialog_action",
            action_type.OPEN_TRACE_VIEWER_V2_DIALOG,
            "help",
            "",
            True,
        ),
        (
            "v2_only_settings_tab_action",
            action_type.OPEN_TRACE_VIEWER_SETTINGS_TAB,
            "General",
            "",
            True,
        ),
        (
            "v2_only_close_dialog_action",
            action_type.CLOSE_TRACE_VIEWER_DIALOG,
            "settings",
            "",
            True,
        ),
        (
            "v2_only_search_action",
            action_type.SEARCH_TRACE_VIEWER,
            "fusion",
            "",
            True,
        ),
        (
            "v1_legacy_goto_false",
            action_type.GOTO,
            "tpu-training/trace_viewer?use_trace_viewer_v2=false",
            "",
            False,
        ),
        (
            "v1_filter_only",
            action_type.ADD_TRACE_VIEWER_FILTER,
            "event_name:~fusion",
            "",
            False,
        ),
    )
    for case_name, action, target, expected_url, expected in cases:
      with self.subTest(case=case_name):
        scenario = scenario_cls(
            id=f"case.{case_name}",
            fixture="tpu-training",
            initial_tool="overview_page",
            steps=(
                step_cls(
                    action=action,
                    target=target,
                    expected_selector="canvas",
                    expected_url_substring=expected_url,
                ),
            ),
        )
        self.assertEqual(
            journeys_mod.scenario_requires_trace_viewer_v2(scenario),
            expected,
        )

  def test_probe_trace_viewer_v2_unavailable_reason(self) -> None:
    """Verifies HTTP script probe, URL dedup, and WebGPU adapter checks."""
    with mock.patch.object(ui_helpers, "sync_api", mock.MagicMock()):
      with self.subTest(case="empty_urls"):
        self.assertIsNotNone(
            ui_helpers.probe_trace_viewer_v2_unavailable_reason(
                mock.MagicMock(), ()
            )
        )

      with self.subTest(case="missing_candidate_script"):
        missing_candidate = _make_probe_page(
            {
                "http://srv-a:1/data/plugin/profile/trace_viewer_v2.js": True,
                "http://cand:2/data/plugin/profile/trace_viewer_v2.js": False,
            },
            has_gpu=True,
        )
        reason = ui_helpers.probe_trace_viewer_v2_unavailable_reason(
            missing_candidate, ("http://srv-a:1/", "http://cand:2")
        )
        self.assertIn("http://cand:2", reason or "")
        missing_candidate.goto.assert_not_called()
        missing_candidate.evaluate.assert_not_called()

      with self.subTest(case="missing_webgpu_deduplicates_urls"):
        no_gpu = _make_probe_page(
            {"http://srv:1/data/plugin/profile/trace_viewer_v2.js": True},
            has_gpu=False,
        )
        reason = ui_helpers.probe_trace_viewer_v2_unavailable_reason(
            no_gpu, ("http://srv:1", "http://srv:1/")
        )
        self.assertIn("WebGPU", reason or "")
        self.assertEqual(no_gpu.request.get.call_count, 1)
        no_gpu.goto.assert_called_once_with(
            "http://srv:1/data/plugin/profile/trace_viewer_v2.js"
        )

      with self.subTest(case="supported"):
        ready = _make_probe_page(
            {"http://srv:1/data/plugin/profile/trace_viewer_v2.js": True},
            has_gpu=True,
        )
        self.assertIsNone(
            ui_helpers.probe_trace_viewer_v2_unavailable_reason(
                ready, ("http://srv:1",)
            )
        )

      with self.subTest(case="server_serves_trace_viewer_v2"):
        page = _make_probe_page(
            {"http://srv:1/data/plugin/profile/trace_viewer_v2.js": True},
            has_gpu=True,
        )
        self.assertFalse(ui_helpers.server_serves_trace_viewer_v2(page, "  "))
        self.assertTrue(
            ui_helpers.server_serves_trace_viewer_v2(page, "http://srv:1/")
        )
        self.assertFalse(
            ui_helpers.server_serves_trace_viewer_v2(page, "http://missing:2")
        )

  def test_user_journey_state_machine_gates_on_trace_viewer_v2_probe(
      self,
  ) -> None:
    """Verifies user journey skips unsupported v2 and skips probing non-v2."""
    conftest_mod = self._load_isolated_conftest()
    journeys_mod = self._load_isolated_ui_module(
        "test_user_journeys.py", conftest_mod
    )
    scenarios = journeys_mod.load_journey_scenarios()
    v2_scenario = next(
        s for s in scenarios if s.id == "trace_viewer.angular_chrome_workflow"
    )
    non_v2_scenario = journeys_mod.JourneyScenario(
        id="non_v2.simple",
        fixture="tpu-training",
        initial_tool="overview_page",
        steps=(),
    )

    fake_page = mock.MagicMock()
    fake_open_tool = mock.MagicMock()
    fake_errors = mock.MagicMock(spec=conftest_mod.BrowserErrors)
    with (
        mock.patch.object(
            journeys_mod,
            "probe_trace_viewer_v2_unavailable_reason",
            autospec=True,
            return_value="browser has no WebGPU adapter for Trace Viewer V2",
        ) as mock_probe,
        mock.patch.object(
            journeys_mod.pytest, "skip", side_effect=_FakeSkippedError
        ) as mock_skip,
    ):
      with self.assertRaises(_FakeSkippedError):
        journeys_mod.test_user_journey_state_machine(
            fake_page,
            "http://127.0.0.1:8791",
            "/tmp/logdir",
            fake_open_tool,
            fake_errors,
            v2_scenario,
        )
    mock_probe.assert_called_once_with(fake_page, ("http://127.0.0.1:8791",))
    mock_skip.assert_called_once_with(
        "browser has no WebGPU adapter for Trace Viewer V2"
    )
    fake_open_tool.assert_not_called()
    fake_page.add_init_script.assert_not_called()

    with (
        mock.patch.object(
            journeys_mod,
            "probe_trace_viewer_v2_unavailable_reason",
            autospec=True,
        ) as mock_probe_non_v2,
        mock.patch.object(
            journeys_mod,
            "resolve_scenario_runs",
            autospec=True,
            return_value=non_v2_scenario,
        ),
        mock.patch.object(journeys_mod, "make_run_resolver", autospec=True),
        mock.patch.object(journeys_mod, "_wait_for_tool_data", autospec=True),
        mock.patch.object(journeys_mod, "assert_healthy", autospec=True),
        mock.patch.object(journeys_mod, "expect"),
    ):
      journeys_mod.test_user_journey_state_machine(
          fake_page,
          "http://127.0.0.1:8791",
          "/tmp/logdir",
          fake_open_tool,
          fake_errors,
          non_v2_scenario,
      )
    mock_probe_non_v2.assert_not_called()
    fake_open_tool.assert_called_once_with("tpu-training", "overview_page")

  def test_journey_sxs_gates_on_trace_viewer_v2_probe(self) -> None:
    """Verifies SxS skips on baseline/WebGPU gaps and fails on candidate loss."""
    conftest_mod = self._load_isolated_conftest()
    journeys_mod = self._load_isolated_ui_module(
        "test_user_journeys.py", conftest_mod
    )
    sxs_mod = self._load_isolated_ui_module(
        "test_journey_sxs.py", conftest_mod, journeys_mod=journeys_mod
    )
    v2_scenario = next(
        s
        for s in journeys_mod.load_journey_scenarios()
        if s.id == "trace_viewer.angular_chrome_workflow"
    )

    with tempfile.TemporaryDirectory() as tmp_logdir:
      os.makedirs(os.path.join(tmp_logdir, "tpu-training"))
      probe_context = mock.MagicMock()
      probe_page = mock.MagicMock()
      probe_context.new_page.return_value = probe_page
      fake_browser = mock.MagicMock()
      fake_browser.new_context.return_value = probe_context
      missing_v2_reason = "server http://srv-a:1 does not serve Trace Viewer V2"
      with (
          mock.patch.object(
              sxs_mod,
              "probe_trace_viewer_v2_unavailable_reason",
              autospec=True,
              return_value=missing_v2_reason,
          ) as mock_sxs_probe,
          mock.patch.object(
              sxs_mod,
              "server_serves_trace_viewer_v2",
              autospec=True,
          ) as mock_candidate_probe,
          mock.patch.object(
              sxs_mod.pytest, "skip", side_effect=_FakeSkippedError
          ) as mock_sxs_skip,
          mock.patch.object(
              sxs_mod, "_walk_journey", autospec=True
          ) as mock_walk,
      ):
        with self.assertRaises(_FakeSkippedError):
          sxs_mod.test_journey_capture_is_reproducible(
              fake_browser,
              "http://cand:2",
              "http://srv-a:1",
              tmp_logdir,
              [],
              v2_scenario,
          )
      mock_sxs_probe.assert_called_once_with(probe_page, ("http://srv-a:1",))
      mock_candidate_probe.assert_not_called()
      probe_context.close.assert_called_once()
      mock_sxs_skip.assert_called_once_with(missing_v2_reason)
      mock_walk.assert_not_called()

      probe_context.reset_mock()
      with (
          mock.patch.object(
              sxs_mod,
              "probe_trace_viewer_v2_unavailable_reason",
              autospec=True,
              return_value=None,
          ) as mock_sxs_probe_regressed,
          mock.patch.object(
              sxs_mod,
              "server_serves_trace_viewer_v2",
              autospec=True,
              return_value=False,
          ) as mock_candidate_regressed,
          mock.patch.object(
              sxs_mod.pytest, "skip", side_effect=_FakeSkippedError
          ) as mock_sxs_skip_regressed,
          mock.patch.object(
              sxs_mod.pytest, "fail", side_effect=_FakeFailedError
          ) as mock_sxs_fail,
          mock.patch.object(
              sxs_mod, "_walk_journey", autospec=True
          ) as mock_walk_regressed,
      ):
        with self.assertRaises(_FakeFailedError):
          sxs_mod.test_journey_capture_is_reproducible(
              fake_browser,
              "http://cand:2",
              "http://srv-a:1",
              tmp_logdir,
              [],
              v2_scenario,
          )
      mock_sxs_probe_regressed.assert_called_once_with(
          probe_page, ("http://srv-a:1",)
      )
      mock_candidate_regressed.assert_called_once_with(
          probe_page, "http://cand:2"
      )
      probe_context.close.assert_called_once()
      mock_sxs_skip_regressed.assert_not_called()
      mock_sxs_fail.assert_called_once()
      self.assertIn("http://cand:2", mock_sxs_fail.call_args.args[0])
      self.assertIn("http://srv-a:1", mock_sxs_fail.call_args.args[0])
      mock_walk_regressed.assert_not_called()

      probe_context.reset_mock()
      fake_capture = journey_capture.WaypointCapture(
          name="00_overview_page", png_bytes=b"", html="<html/>", requests=[]
      )
      with (
          mock.patch.object(
              sxs_mod,
              "probe_trace_viewer_v2_unavailable_reason",
              autospec=True,
              return_value=None,
          ) as mock_sxs_probe_ok,
          mock.patch.object(
              sxs_mod,
              "server_serves_trace_viewer_v2",
              autospec=True,
              return_value=True,
          ) as mock_candidate_ok,
          mock.patch.object(sxs_mod, "_clear_tools_cache", autospec=True),
          mock.patch.object(
              sxs_mod,
              "_walk_journey",
              autospec=True,
              return_value=[fake_capture],
          ) as mock_walk_ok,
          mock.patch.object(
              sxs_mod, "SxsDiffEngine", autospec=True
          ) as mock_engine_cls,
      ):
        mock_engine_cls.return_value.evaluate_waypoint.return_value = (
            types.SimpleNamespace(verdict="SAME")
        )
        sxs_mod.test_journey_capture_is_reproducible(
            fake_browser,
            "http://cand:2",
            "http://srv-a:1",
            tmp_logdir,
            [],
            v2_scenario,
        )
      mock_sxs_probe_ok.assert_called_once_with(probe_page, ("http://srv-a:1",))
      mock_candidate_ok.assert_called_once_with(probe_page, "http://cand:2")
      probe_context.close.assert_called_once()
      self.assertEqual(mock_walk_ok.call_count, 2)

      probe_context.reset_mock()
      with (
          mock.patch.object(
              sxs_mod,
              "probe_trace_viewer_v2_unavailable_reason",
              autospec=True,
              return_value=None,
          ) as mock_sxs_probe_single,
          mock.patch.object(
              sxs_mod,
              "server_serves_trace_viewer_v2",
              autospec=True,
          ) as mock_candidate_single,
          mock.patch.object(sxs_mod, "_clear_tools_cache", autospec=True),
          mock.patch.object(
              sxs_mod,
              "_walk_journey",
              autospec=True,
              return_value=[fake_capture],
          ) as mock_walk_single,
          mock.patch.object(
              sxs_mod, "SxsDiffEngine", autospec=True
          ) as mock_engine_single_cls,
      ):
        mock_engine_single_cls.return_value.evaluate_waypoint.return_value = (
            types.SimpleNamespace(verdict="SAME")
        )
        sxs_mod.test_journey_capture_is_reproducible(
            fake_browser,
            "http://srv-a:1/",
            "http://srv-a:1",
            tmp_logdir,
            [],
            v2_scenario,
        )
      mock_sxs_probe_single.assert_called_once_with(
          probe_page, ("http://srv-a:1",)
      )
      mock_candidate_single.assert_not_called()
      probe_context.close.assert_called_once()
      self.assertEqual(mock_walk_single.call_count, 2)

  def test_conftest_context_blocks_external_fonts(self) -> None:
    """Verifies conftest.context registers the shared Google Fonts blocker."""
    conftest_mod = self._load_isolated_conftest()
    routes: list[tuple[Any, Any]] = []
    fixture_ctx = types.SimpleNamespace(
        route=lambda pattern, handler: routes.append((pattern, handler)),
    )

    self.assertIs(conftest_mod.context(fixture_ctx), fixture_ctx)
    self.assertEqual(len(routes), 1)
    pattern, handler = routes[0]
    self.assertIs(pattern, journey_capture.EXTERNAL_FONTS_ROUTE_RE)
    # pylint: disable=protected-access
    self.assertIs(handler, journey_capture._fulfill_external_font_route)
    # pylint: enable=protected-access

  def test_walk_journey_blocks_external_fonts(self) -> None:
    """Verifies _walk_journey blocks fonts and no longer ignores font errors."""
    conftest_mod = self._load_isolated_conftest()
    sxs_mod = self._load_isolated_ui_module("test_journey_sxs.py", conftest_mod)

    class _FakeContext:
      """Minimal Playwright BrowserContext double for _walk_journey tests."""

      def __init__(self) -> None:
        self.routes: list[tuple[Any, Any]] = []
        self.init_scripts: list[str] = []
        self.listeners: dict[str, list[Callable[[Any], None]]] = {}
        self.closed = False
        self.page = mock.MagicMock()
        self.page.url = "http://127.0.0.1:8000/?tag=overview_page"
        self.page.on.side_effect = (
            lambda event, cb: self.listeners.setdefault(event, []).append(cb)
        )

      def route(self, pattern: Any, handler: Any) -> None:
        self.routes.append((pattern, handler))

      def add_init_script(self, script: str) -> None:
        self.init_scripts.append(script)

      def new_page(self) -> Any:
        return self.page

      def close(self) -> None:
        self.closed = True

    scenario = types.SimpleNamespace(
        id="smoke",
        fixture="run1",
        initial_tool="overview_page",
        steps=(),
    )
    fake_capture = journey_capture.WaypointCapture(
        name="00_overview_page",
        png_bytes=b"\x89PNG",
        html="<html></html>",
        requests=[],
        stabilized=True,
    )

    sxs_ctx = _FakeContext()
    fake_browser = types.SimpleNamespace(
        new_context=lambda viewport, **_kwargs: sxs_ctx,
    )
    with mock.patch.object(
        sxs_mod, "capture_waypoint", autospec=True, return_value=fake_capture
    ):
      # pylint: disable=protected-access
      captures = sxs_mod._walk_journey(
          fake_browser,
          "http://127.0.0.1:8000",
          "/tmp/logdir",
          scenario,
          ["00_overview_page"],
      )
      # pylint: enable=protected-access
    self.assertEqual(captures, [fake_capture])
    self.assertTrue(sxs_ctx.closed)
    self.assertEqual(len(sxs_ctx.routes), 1)
    sxs_pattern, sxs_handler = sxs_ctx.routes[0]
    self.assertIs(sxs_pattern, journey_capture.EXTERNAL_FONTS_ROUTE_RE)
    # pylint: disable=protected-access
    self.assertIs(sxs_handler, journey_capture._fulfill_external_font_route)
    # pylint: enable=protected-access

    # Verify _walk_journey no longer suppresses font net::ERR_FAILED console
    # errors now that tracker.ignoring(..., url_pattern="fonts.g") is gone.
    err_ctx = _FakeContext()
    err_browser = types.SimpleNamespace(
        new_context=lambda viewport, **_kwargs: err_ctx,
    )

    def _emit_font_console_error(*args: Any, **kwargs: Any) -> Any:
      del args, kwargs
      for cb in err_ctx.listeners.get("console", ()):
        cb(
            types.SimpleNamespace(
                type="error",
                text="Failed to load resource: net::ERR_FAILED",
                location={
                    "url": "https://fonts.googleapis.com/css2?family=Roboto"
                },
            )
        )
      return fake_capture

    with (
        mock.patch.object(
            sxs_mod,
            "capture_waypoint",
            autospec=True,
            side_effect=_emit_font_console_error,
        ),
        mock.patch.object(
            sxs_mod, "dump_failure_artifacts_for_page", autospec=True
        ),
    ):
      with self.assertRaisesRegex(AssertionError, r"net::ERR_FAILED"):
        # pylint: disable=protected-access
        sxs_mod._walk_journey(
            err_browser,
            "http://127.0.0.1:8000",
            "/tmp/logdir",
            scenario,
            ["00_overview_page"],
        )
        # pylint: enable=protected-access
    self.assertTrue(err_ctx.closed)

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
            (
                "tpu-training/overview_page?new_nav=false",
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
          ("new_nav=true", "Unsupported empty-session target"),
          ("empty-session/overview_page", "Unsupported empty-session target"),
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

      for new_nav_val in ("true", "1"):
        with self.subTest(goto_new_nav=new_nav_val):
          with (
              mock.patch.object(
                  journeys_mod, "open_tool_with_new_nav", autospec=True
              ) as m_nav,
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
                    target=f"tpu-training/overview_page?new_nav={new_nav_val}",
                    expected_selector="overview-page",
                ),
            )
            m_nav.assert_called_once_with(
                page,
                "http://127.0.0.1:8791",
                os.path.join(tmp, "tpu_training"),
                "tpu_training",
                "overview_page",
                new_nav=new_nav_val,
            )
            m_wait.assert_called_once_with(page, "overview_page")
      page.goto.assert_not_called()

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
      ):
        journeys_mod.dispatch_action(
            page,
            "http://127.0.0.1:8791",
            tmp,
            journey_step(
                action=action_type.GOTO,
                target="tpu-training/overview_page?host=worker-0",
                expected_selector="overview-page",
            ),
        )
        m_nav.assert_not_called()
        page.goto.assert_called_once()
        goto_qs = urllib.parse.parse_qs(
            urllib.parse.urlsplit(page.goto.call_args.args[0]).query
        )
        self.assertEqual(goto_qs["host"], ["worker-0"])
        self.assertEqual(goto_qs["run"], ["tpu_training"])
        m_wait.assert_called_once_with(page, "overview_page")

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

  def test_diagnostic_journeys_includes_new_nav_drawer_states(self) -> None:
    """Verifies new_nav expanded/collapsed journey loads and resolves."""
    _, journeys_mod = self._load_isolated_user_journeys()
    action_type = journeys_mod.ActionType
    by_id = {s.id: s for s in journeys_mod.JOURNEY_SCENARIOS}
    self.assertIn("navigation.new_nav_drawer_states", by_id)

    scenario = by_id["navigation.new_nav_drawer_states"]
    self.assertEqual(scenario.fixture, "tpu-training")
    self.assertEqual(scenario.initial_tool, "overview_page")
    self.assertEqual(
        [(step.action, step.target) for step in scenario.steps],
        [
            (action_type.OPEN_NEW_NAV, "tpu-training/overview_page"),
            (action_type.TOGGLE_NEW_NAV_DRAWER, "collapsed"),
        ],
    )
    for step in scenario.steps:
      self.assertEqual(step.expected_url_substring, "new_nav=true")
      self.assertEqual(
          step.expected_selector, "overview-page, overview-viewer"
      )

    self.assertEqual(
        sxs_diff_engine.waypoint_names(scenario),
        [
            "00_overview_page",
            "01_open_new_nav_tpu-training/overview_page",
            "02_toggle_new_nav_drawer_collapsed",
        ],
    )

    with tempfile.TemporaryDirectory() as tmp:
      (pathlib.Path(tmp) / "plugins" / "profile" / "tpu_training").mkdir(
          parents=True
      )
      resolved = sxs_diff_engine.resolve_scenario_runs(
          scenario, sxs_diff_engine.make_run_resolver(tmp), logdir=tmp
      )
    self.assertEqual(resolved.fixture, "tpu_training")
    self.assertEqual(resolved.steps[0].target, "tpu_training/overview_page")
    self.assertEqual(resolved.steps[1].target, "collapsed")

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
