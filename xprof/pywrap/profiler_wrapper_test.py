# Copyright 2020 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for profiler_wrapper.cc pybind methods."""

from concurrent import futures
import ctypes
import json
import os
import socket
import subprocess
import sys
import tempfile
from unittest import mock

from absl import app
from absl.testing import absltest
from absl.testing import parameterized
# pylint: disable=g-direct-tensorflow-import
from tensorflow.tsl.profiler.protobuf import xplane_pb2

# pylint: enable=g-direct-tensorflow-import
llo_lite_pb2 = None
from xprof.convert import _pywrap_profiler_plugin as profiler_wrapper_plugin

_INIT_STUBS_SUBPROCESS_ENV = "XPROF_TEST_INIT_STUBS_SUBPROCESS"
_START_GRPC_SUBPROCESS_ENV = "XPROF_TEST_START_GRPC_SUBPROCESS"


def _create_multi_module_llo_xspace_bytes() -> bytes:
  space = xplane_pb2.XSpace()
  plane = space.planes.add(name="/host:metadata")
  plane.stat_metadata[1].name = "llo_proto"

  for ev_id, kernel_name, hlo_name, opcode, src_path, line in (
      (
          10,
          "jit_kernel_a",
          "custom-call.a",
          llo_lite_pb2.OPCODE_VECTOR_MATMUL,
          "kernel_a.py",
          10,
      ),
      (
          20,
          "jit_kernel_b",
          "custom-call.b",
          llo_lite_pb2.OPCODE_VECTOR_ADD_F32,
          "kernel_b.py",
          20,
      ),
  ):
    ev_meta = plane.event_metadata[ev_id]
    ev_meta.name = kernel_name
    module = llo_lite_pb2.LloModuleProto(hlo_instruction_name=hlo_name)
    inst = module.top_region.members.add().instruction
    inst.ordinal = 0
    inst.opcode = opcode
    module.source_map.strings.append(src_path)
    loc = module.source_map.locations.add()
    frame = loc.frames.add()
    frame.path = 0
    frame.line_start = line
    loc.ordinals.append(0)
    stat = ev_meta.stats.add()
    stat.metadata_id = 1
    stat.bytes_value = module.SerializeToString()

  return space.SerializeToString()


def _call_xspace_to_tools_data_invalid():
  return profiler_wrapper_plugin._lib.XSpaceToToolsData(
      None,
      0,
      b"trace_viewer",
      None,
      None,
      None,
      None,
      None,
      1,
      None,
      None,
      None,
  )


class ProfilerSessionTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("default_options", "trace_viewer", None),
      ("with_list_options", "trace_viewer@", {"hosts": ["host1", "host2"]}),
      ("utilization_viewer", "utilization_viewer", None),
      ("empty_tool_name", "", None),
  )
  def test_xspace_to_tools_data(self, tool_name, options):
    res, success = profiler_wrapper_plugin.xspace_to_tools_data(
        xspace_paths=[], tool_name=tool_name, options=options
    )
    self.assertEmpty(res)
    self.assertFalse(success)

  def test_xspace_to_tools_data_from_byte_string_empty_tool_name(self):
    res, success = (
        profiler_wrapper_plugin.xspace_to_tools_data_from_byte_string(
            xspace_strings=[], filenames_list=[], tool_name=""
        )
    )
    self.assertEmpty(res)
    self.assertFalse(success)

  def test_empty_and_none_string_marshaling_passes_empty_bytes(self):
    with mock.patch.object(
        profiler_wrapper_plugin, "_lib", autospec=True
    ) as mock_lib:
      mock_lib.Trace.return_value = None
      mock_lib.Monitor.return_value = None
      mock_lib.StartContinuousProfiling.return_value = None
      mock_lib.StopContinuousProfiling.return_value = None
      mock_lib.GetSnapshot.return_value = None
      mock_lib.XSpaceToToolsDataWithStatus.return_value = None
      mock_lib.XSpaceToToolsDataFromByteStringWithStatus.return_value = None

      profiler_wrapper_plugin.trace(
          "localhost:8466", "/tmp/logdir", "", False, 100, 1
      )
      self.assertEqual(
          mock_lib.Trace.call_args.args[:3],
          (b"localhost:8466", b"/tmp/logdir", b""),
      )

      profiler_wrapper_plugin.trace(
          "localhost:8466", "/tmp/logdir", None, False, 100, 1
      )
      self.assertEqual(
          mock_lib.Trace.call_args.args[:3],
          (b"localhost:8466", b"/tmp/logdir", b""),
      )

      profiler_wrapper_plugin.trace("", "", "", False, 100, 1)
      self.assertEqual(mock_lib.Trace.call_args.args[:3], (b"", b"", b""))

      self.assertEqual(profiler_wrapper_plugin.monitor("", 100, 1, False), "")
      self.assertEqual(mock_lib.Monitor.call_args.args[0], b"")

      profiler_wrapper_plugin.start_continuous_profiling("")
      self.assertEqual(mock_lib.StartContinuousProfiling.call_args.args[0], b"")

      profiler_wrapper_plugin.stop_continuous_profiling("")
      self.assertEqual(mock_lib.StopContinuousProfiling.call_args.args[0], b"")

      profiler_wrapper_plugin.get_snapshot("", "")
      self.assertEqual(mock_lib.GetSnapshot.call_args.args, (b"", b""))

      profiler_wrapper_plugin.xspace_to_tools_data([], "")
      self.assertEqual(
          mock_lib.XSpaceToToolsDataWithStatus.call_args.args[2], b""
      )

      profiler_wrapper_plugin.xspace_to_tools_data_from_byte_string([], [], "")
      self.assertEqual(
          mock_lib.XSpaceToToolsDataFromByteStringWithStatus.call_args.args[4],
          b"",
      )

      profiler_wrapper_plugin.initialize_stubs("")
      mock_lib.InitializeStubs.assert_called_once_with(b"")

      profiler_wrapper_plugin.start_grpc_server(50051, 2)
      mock_lib.StartGrpcServer.assert_called_with(50051, 2, None)
      profiler_wrapper_plugin.start_grpc_server(50051, 2, "")
      mock_lib.StartGrpcServer.assert_called_with(50051, 2, b"")
      profiler_wrapper_plugin.start_grpc_server(50051, 2, "/tmp/logdir")
      mock_lib.StartGrpcServer.assert_called_with(50051, 2, b"/tmp/logdir")

  def test_c_api_null_pointer_guards_return_invalid_argument(self):
    lib = profiler_wrapper_plugin._lib
    error_ptrs = [
        lib.Trace(
            None, b"/tmp", b"", False, 1, 1, None, None, None, None, None, 0
        ),
        lib.Trace(
            b"localhost:8466",
            None,
            b"",
            False,
            1,
            1,
            None,
            None,
            None,
            None,
            None,
            0,
        ),
        lib.Trace(
            b"", b"/tmp", None, False, 1, 1, None, None, None, None, None, 0
        ),
        lib.Monitor(None, 1, 1, False, None),
        lib.StartContinuousProfiling(None, None, None, None, None, None, 0),
        lib.StopContinuousProfiling(None),
        lib.GetSnapshot(None, b"/tmp"),
        lib.GetSnapshot(b"localhost:8466", None),
        lib.XSpaceToToolsData(
            None, 0, None, None, None, None, None, None, 0, None, None, None
        ),
        lib.XSpaceToToolsDataFromByteString(
            None,
            None,
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            None,
            None,
            None,
        ),
    ]
    for err_ptr in error_ptrs:
      self.assertIsNotNone(err_ptr)
      with self.assertRaisesRegex(RuntimeError, r"^INVALID_ARGUMENT"):
        profiler_wrapper_plugin._check_error(err_ptr)

    if profiler_wrapper_plugin.built_with_embedded():
      self.assertIsNone(lib.CreateLloAnalysis(None))

  def test_initialize_stubs_empty_and_null_in_subprocess(self):
    env = dict(os.environ)
    env[_INIT_STUBS_SUBPROCESS_ENV] = "1"
    proc = subprocess.run(
        [sys.argv[0]],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    self.assertEqual(proc.returncode, 0, msg=proc.stderr)

  def test_start_grpc_server_and_dynamic_root_registration_in_subprocess(self):
    for mode in ("null_logdir_dynamic", "invalid_logdir_fails_closed"):
      env = dict(os.environ)
      env.pop("XPROF_WORKER_HOST", None)
      env.pop("XPROF_WORKER_LOGDIR", None)
      env[_START_GRPC_SUBPROCESS_ENV] = mode
      proc = subprocess.run(
          [sys.argv[0]],
          env=env,
          capture_output=True,
          text=True,
          check=False,
          timeout=60,
      )
      self.assertEqual(
          proc.returncode, 0, msg=f"mode={mode} stderr={proc.stderr}"
      )

  def test_xspace_to_tools_data_invalid_options_c_api(self):
    err = _call_xspace_to_tools_data_invalid()
    self.assertIsNotNone(err)
    self.addCleanup(profiler_wrapper_plugin._lib.FreeString, err)

  def test_check_error_raises_runtime_error(self):
    err = _call_xspace_to_tools_data_invalid()
    with self.assertRaisesRegex(RuntimeError, r"^INVALID_ARGUMENT"):
      profiler_wrapper_plugin._check_error(err)

  def test_analyze_llo(self):
    if not profiler_wrapper_plugin.built_with_embedded():
      self.skipTest("analyze_llo is not supported in this build")

    test_file = self.create_tempfile().full_path
    result = profiler_wrapper_plugin.analyze_llo(test_file)
    self.assertFalse(result["success"])

  def test_analyze_llo_source_map_by_kernel_and_filter_isolation(self):
    if not profiler_wrapper_plugin.built_with_embedded():
      self.skipTest("analyze_llo is not supported in this build")
    if llo_lite_pb2 is None:
      self.skipTest("The LLO proto module is not available in this build")

    test_file = self.create_tempfile(
        content=_create_multi_module_llo_xspace_bytes()
    ).full_path

    # Unfiltered multi-module profile: source_map_by_kernel preserves all
    # colliding ordinals without loss; ambiguous flat source_map is omitted.
    all_res = profiler_wrapper_plugin.analyze_llo(test_file)
    self.assertTrue(all_res["success"])
    self.assertEqual(
        all_res["source_map_by_kernel"],
        {
            "jit_kernel_a": {"0": "kernel_a.py:10"},
            "jit_kernel_b": {"0": "kernel_b.py:20"},
        },
    )
    self.assertNotIn("source_map", all_res)

    # Filtered to a single kernel: both source_map_by_kernel and unambiguous
    # flat source_map are populated for that kernel only.
    filtered_a = profiler_wrapper_plugin.analyze_llo(
        test_file, kernel="kernel_a"
    )
    self.assertTrue(filtered_a["success"])
    self.assertEqual(filtered_a["source_map"], {"0": "kernel_a.py:10"})
    self.assertEqual(
        filtered_a["source_map_by_kernel"],
        {"jit_kernel_a": {"0": "kernel_a.py:10"}},
    )

    # Non-matching kernel filter: returns {"success": False} with no leaked
    # source data from other modules.
    no_match = profiler_wrapper_plugin.analyze_llo(
        test_file, kernel="no_such_kernel"
    )
    self.assertEqual(no_match, {"success": False})
    self.assertNotIn("source_map", no_match)
    self.assertNotIn("source_map_by_kernel", no_match)

  def test_llo_static_analysis_unavailable_envelope(self):
    res = json.loads(
        profiler_wrapper_plugin._llo_static_analysis_unavailable("region_tree")
    )
    self.assertEqual(res["status"], "UNAVAILABLE")
    self.assertEqual(res["mode"], "region_tree")
    self.assertEqual(res["semantics"], "static_modelled_schedule")
    self.assertEqual(res["reason"], "LLO_STATIC_ANALYSIS_UNSUPPORTED_IN_BUILD")
    self.assertNotIn("data", res)

  def test_get_llo_static_analysis_json_unavailable_without_embedded(self):
    if profiler_wrapper_plugin.built_with_embedded():
      self.skipTest("LLO static analysis is supported in this build")

    res = json.loads(
        profiler_wrapper_plugin.get_llo_static_analysis_json(
            self.create_tempfile().full_path, mode="bdi_stalls"
        )
    )
    self.assertEqual(res["status"], "UNAVAILABLE")
    self.assertEqual(res["mode"], "bdi_stalls")

  def test_llo_wrappers_handle_none_xspace_filename(self):
    if not profiler_wrapper_plugin.built_with_embedded():
      self.skipTest("LLO analysis is not supported in this build")

    static_res = json.loads(
        profiler_wrapper_plugin.get_llo_static_analysis_json(None)
    )
    self.assertEqual(static_res["status"], "ERROR")
    self.assertEqual(profiler_wrapper_plugin.get_llo_debug_string(None), "")

  def test_utilization_viewer_conversion(self):
    """Tests that utilization_viewer is supported via fallback."""
    xspace = xplane_pb2.XSpace()
    res, success = (
        profiler_wrapper_plugin.xspace_to_tools_data_from_byte_string(
            xspace_strings=[xspace.SerializeToString()],
            filenames_list=["test_host.xplane.pb"],
            tool_name="utilization_viewer",
        )
    )
    self.assertTrue(success)
    self.assertIn(b"rows", res)

  def test_concurrent_uncached_xspace_to_tools_data_does_not_race(self):
    """Verifies concurrent use_saved_result=False calls serialize cache resets."""
    session_dir = self.create_tempdir().full_path
    xspace = xplane_pb2.XSpace()
    xspace.planes.add(name="/host:CPU")
    payload = xspace.SerializeToString()
    paths = []
    for host in ("host0", "host1"):
      path = os.path.join(session_dir, f"{host}.xplane.pb")
      with open(path, "wb") as f:
        f.write(payload)
      paths.append(path)

    def _convert(idx: int) -> tuple[bytes, bool]:
      tool = "overview_page" if idx % 2 == 0 else "trace_viewer@"
      return profiler_wrapper_plugin.xspace_to_tools_data(
          xspace_paths=paths,
          tool_name=tool,
          options={"use_saved_result": False},
      )

    with futures.ThreadPoolExecutor(max_workers=6) as pool:
      results = list(pool.map(_convert, range(12)))

    for data, success in results:
      self.assertTrue(success)
      self.assertNotEmpty(data)

    entries = os.listdir(session_dir)
    self.assertEqual([f for f in entries if ".tmp." in f], [])
    self.assertNotIn(".cache_cleared", entries)
    self.assertTrue(any(f.endswith(".op_stats_v2.pb") for f in entries))
    self.assertTrue(any(f.endswith(".SSTABLE") for f in entries))

    # Once the concurrent wave completes, a subsequent use_saved_result=False
    # request must still clear stale cache files instead of being suppressed.
    stale_cache = os.path.join(session_dir, "stale.smart_suggestion.pb")
    with open(stale_cache, "wb") as f:
      f.write(b"stale")
    refreshed, refreshed_ok = profiler_wrapper_plugin.xspace_to_tools_data(
        xspace_paths=paths,
        tool_name="overview_page",
        options={"use_saved_result": False},
    )
    self.assertTrue(refreshed_ok)
    self.assertNotEmpty(refreshed)
    self.assertFalse(os.path.exists(stale_cache))

  def test_uncached_xspace_to_tools_data_on_readonly_dir(self):
    """Verifies use_saved_result=False succeeds on read-only directories."""
    session_dir = self.create_tempdir().full_path
    xspace = xplane_pb2.XSpace()
    xspace.planes.add(name="/host:CPU")
    path = os.path.join(session_dir, "host0.xplane.pb")
    with open(path, "wb") as f:
      f.write(xspace.SerializeToString())

    os.chmod(session_dir, 0o555)
    self.addCleanup(os.chmod, session_dir, 0o755)

    data, success = profiler_wrapper_plugin.xspace_to_tools_data(
        xspace_paths=[path],
        tool_name="overview_page",
        options={"use_saved_result": False},
    )
    self.assertTrue(success)
    self.assertNotEmpty(data)

  @parameterized.named_parameters(
      ("xplane_pb", "xplane.pb"),
      ("dot_xplane_pb", ".xplane.pb"),
  )
  def test_megascale_stats_default_host_sentinel_on_hostless_xplane(
      self, filename
  ):
    session_dir = self.create_tempdir().full_path
    xspace = xplane_pb2.XSpace()
    plane = xspace.planes.add(name="/host:CPU")
    plane.event_metadata[1].name = "MegaScale:test"
    path = os.path.join(session_dir, filename)
    with open(path, "wb") as f:
      f.write(xspace.SerializeToString())

    perfetto_data, perfetto_ok = profiler_wrapper_plugin.xspace_to_tools_data(
        xspace_paths=[path],
        tool_name="megascale_stats",
        options={"host_name": "default", "perfetto": True},
    )
    self.assertTrue(perfetto_ok, msg=perfetto_data)
    self.assertNotEmpty(perfetto_data)

    json_data, json_ok = profiler_wrapper_plugin.xspace_to_tools_data(
        xspace_paths=[path],
        tool_name="megascale_stats",
        options={"host_name": "default"},
    )
    self.assertTrue(json_ok, msg=json_data)
    self.assertNotEmpty(json_data)

  def test_megascale_stats_prefers_literal_default_host(self):
    session_dir = self.create_tempdir().full_path
    hostless_path = os.path.join(session_dir, ".xplane.pb")
    with open(hostless_path, "wb") as f:
      f.write(b"\xff\xff\xff\xff")
    alpha_path = os.path.join(session_dir, "alpha.xplane.pb")
    with open(alpha_path, "wb") as f:
      f.write(b"\xff\xff\xff\xff")
    default_path = os.path.join(session_dir, "default.xplane.pb")
    xspace = xplane_pb2.XSpace()
    xspace.planes.add(name="/host:CPU")
    with open(default_path, "wb") as f:
      f.write(xspace.SerializeToString())

    perfetto_data, perfetto_ok = profiler_wrapper_plugin.xspace_to_tools_data(
        xspace_paths=[hostless_path, alpha_path, default_path],
        tool_name="megascale_stats",
        options={"host_name": "default", "perfetto": True},
    )
    self.assertTrue(perfetto_ok, msg=perfetto_data)
    self.assertNotEmpty(perfetto_data)

  def test_get_dlopen_mode_excludes_rtld_deepbind(self):
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(os, "RTLD_DEEPBIND", 0x8, create=True),
    ):
      mode = profiler_wrapper_plugin._get_dlopen_mode()
      self.assertEqual(mode, getattr(os, "RTLD_LAZY", 1) | ctypes.RTLD_LOCAL)
      self.assertEqual(mode & getattr(ctypes, "RTLD_GLOBAL", 0), 0)
      self.assertEqual(mode & os.RTLD_DEEPBIND, 0)

  def test_xspace_to_tools_data_with_status_propagates_status_codes(self):
    res, success, status_code = (
        profiler_wrapper_plugin.xspace_to_tools_data_with_status(
            xspace_paths=[], tool_name="trace_viewer@"
        )
    )
    self.assertEmpty(res)
    self.assertFalse(success)
    self.assertEqual(
        status_code, profiler_wrapper_plugin.StatusCode.INVALID_ARGUMENT
    )

    # Legacy 2-tuple contract remains intact.
    self.assertEqual(
        profiler_wrapper_plugin.xspace_to_tools_data([], ""), (b"", False)
    )

    session_dir = self.create_tempdir().full_path
    xspace = xplane_pb2.XSpace()
    xspace.planes.add(name="/host:CPU")
    xspace_path = os.path.join(session_dir, "host0.xplane.pb")
    with open(xspace_path, "wb") as f:
      f.write(xspace.SerializeToString())

    ok_data, ok_success, ok_code = (
        profiler_wrapper_plugin.xspace_to_tools_data_with_status(
            xspace_paths=[xspace_path], tool_name="overview_page"
        )
    )
    self.assertTrue(ok_success)
    self.assertNotEmpty(ok_data)
    self.assertEqual(ok_code, profiler_wrapper_plugin.StatusCode.OK)

    bad_data, bad_success, bad_code = (
        profiler_wrapper_plugin.xspace_to_tools_data_with_status(
            xspace_paths=[xspace_path],
            tool_name="trace_viewer@",
            options={"resolution": "abc"},
        )
    )
    self.assertFalse(bad_success)
    self.assertIn(b"resolution must be a number", bad_data)
    self.assertEqual(
        bad_code, profiler_wrapper_plugin.StatusCode.INVALID_ARGUMENT
    )

    missing_dir = self.create_tempdir().full_path
    missing_path = os.path.join(missing_dir, "missing.xplane.pb")
    _, missing_success, missing_code = (
        profiler_wrapper_plugin.xspace_to_tools_data_with_status(
            xspace_paths=[missing_path],
            tool_name="overview_page",
        )
    )
    self.assertFalse(missing_success)
    self.assertEqual(missing_code, profiler_wrapper_plugin.StatusCode.NOT_FOUND)

  def test_xspace_to_tools_data_from_byte_string_with_status(self):
    xspace = xplane_pb2.XSpace()
    res, success, status_code = (
        profiler_wrapper_plugin.xspace_to_tools_data_from_byte_string_with_status(
            xspace_strings=[xspace.SerializeToString()],
            filenames_list=["test_host.xplane.pb"],
            tool_name="utilization_viewer",
        )
    )
    self.assertTrue(success)
    self.assertIn(b"rows", res)
    self.assertEqual(status_code, profiler_wrapper_plugin.StatusCode.OK)

    bad_res, bad_success, bad_code = (
        profiler_wrapper_plugin.xspace_to_tools_data_from_byte_string_with_status(
            xspace_strings=[b"\xff\xff\xff\xff"],
            filenames_list=["test_host.xplane.pb"],
            tool_name="overview_page",
        )
    )
    self.assertEmpty(bad_res)
    self.assertFalse(bad_success)
    self.assertEqual(
        bad_code, profiler_wrapper_plugin.StatusCode.INVALID_ARGUMENT
    )

  def test_with_status_c_api_null_pointer_guards_set_status_code(self):
    with self.assertRaisesRegex(
        profiler_wrapper_plugin.ToolDataError, r"tool_name must be non-NULL"
    ) as ctx:
      profiler_wrapper_plugin.xspace_to_tools_data_with_status([], None)
    self.assertIsInstance(ctx.exception, RuntimeError)
    self.assertEqual(
        ctx.exception.status_code,
        profiler_wrapper_plugin.StatusCode.INVALID_ARGUMENT,
    )

    with self.assertRaisesRegex(
        profiler_wrapper_plugin.ToolDataError, r"tool_name must be non-NULL"
    ) as ctx_bytes:
      profiler_wrapper_plugin.xspace_to_tools_data_from_byte_string_with_status(
          [], [], None
      )
    self.assertIsInstance(ctx_bytes.exception, RuntimeError)
    self.assertEqual(
        ctx_bytes.exception.status_code,
        profiler_wrapper_plugin.StatusCode.INVALID_ARGUMENT,
    )

    # Legacy 2-tuple wrappers still raise RuntimeError on C API error strings.
    with self.assertRaisesRegex(RuntimeError, r"tool_name must be non-NULL"):
      profiler_wrapper_plugin.xspace_to_tools_data([], None)
    with self.assertRaisesRegex(RuntimeError, r"tool_name must be non-NULL"):
      profiler_wrapper_plugin.xspace_to_tools_data_from_byte_string(
          [], [], None
      )

  def test_check_error_frees_string_on_non_utf8_bytes(self):
    raw_buf = ctypes.create_string_buffer(b"bad bytes: \xff\xfe")
    err_ptr = ctypes.addressof(raw_buf)
    with mock.patch.object(
        profiler_wrapper_plugin._lib, "FreeString"
    ) as mock_free:
      with self.assertRaises(profiler_wrapper_plugin.ToolDataError) as ctx:
        profiler_wrapper_plugin._check_error(
            err_ptr, profiler_wrapper_plugin.StatusCode.INVALID_ARGUMENT
        )
    mock_free.assert_called_once_with(err_ptr)
    self.assertEqual(
        ctx.exception.status_code,
        profiler_wrapper_plugin.StatusCode.INVALID_ARGUMENT,
    )
    self.assertIn("bad bytes: \ufffd\ufffd", str(ctx.exception))


def _run_start_grpc_subprocess(mode: str) -> None:
  """Exercises real C API StartGrpcServer + worker RPC path confinement."""
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

  with tempfile.TemporaryDirectory() as session_dir:
    xspace = xplane_pb2.XSpace()
    xspace.planes.add(name="/host:CPU")
    payload = xspace.SerializeToString()
    paths = []
    for host in ("host0", "host1"):
      path = os.path.join(session_dir, f"{host}.xplane.pb")
      with open(path, "wb") as f:
        f.write(payload)
      paths.append(path)

    if mode == "null_logdir_dynamic":
      # Direct C API call with NULL logdir must not crash and must allow
      # SessionSnapshotToToolsData to register the dynamic session root.
      profiler_wrapper_plugin._lib.StartGrpcServer(port, 1, None)
      profiler_wrapper_plugin.initialize_stubs(f"127.0.0.1:{port}")
      data, success = profiler_wrapper_plugin.xspace_to_tools_data(
          xspace_paths=paths, tool_name="overview_page"
      )
      if not success or not data:
        raise AssertionError(
            f"Expected multi-host worker RPC to succeed, got success={success}"
            f" data={data!r}"
        )
    elif mode == "invalid_logdir_fails_closed":
      # Invalid startup logdir ("/") must fail closed even after
      # SessionSnapshotToToolsData registers the session root globally.
      profiler_wrapper_plugin.start_grpc_server(port, 1, "/")
      profiler_wrapper_plugin.initialize_stubs(f"127.0.0.1:{port}")
      data, success = profiler_wrapper_plugin.xspace_to_tools_data(
          xspace_paths=paths, tool_name="overview_page"
      )
      if success or b"outside the allowed root directory" not in data:
        raise AssertionError(
            "Expected PERMISSION_DENIED for invalid startup logdir, got"
            f" success={success} data={data!r}"
        )
    else:
      raise ValueError(f"Unknown subprocess mode: {mode}")


if __name__ == "__main__":
  if os.environ.get(_INIT_STUBS_SUBPROCESS_ENV) == "1":
    profiler_wrapper_plugin.initialize_stubs("")
    profiler_wrapper_plugin._lib.InitializeStubs(None)
    sys.exit(0)
  elif _START_GRPC_SUBPROCESS_ENV in os.environ:
    app.run(
        lambda _: _run_start_grpc_subprocess(
            os.environ[_START_GRPC_SUBPROCESS_ENV]
        )
    )
  else:
    absltest.main()
