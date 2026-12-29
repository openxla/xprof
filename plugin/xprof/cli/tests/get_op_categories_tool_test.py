"""Unit tests for get_op_categories_tool."""

import json
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from xprof.cli.internal import decorators
from xprof.cli.internal import op_category
from xprof.cli.internal.oss import xplane_proto
from xprof.cli.internal.oss import xprof_client
try:
  from xprof.cli.tests import op_category_test_utils as test_utils
except ImportError:  # A wheel install: pytest puts tests/ on sys.path.
  import op_category_test_utils as test_utils
from xprof.cli.tools import get_op_categories_tool


def _make_mock_client() -> Any:
  return mock.create_autospec(xprof_client.LocalXprofClient, instance=True)


class _FakeRpcError(Exception):
  pass


_FakeRpcError.__name__ = "RPCException"


def _make_dot_space_bytes(host_name: str, duration_ps: int) -> bytes:
  space = test_utils.new_space(host_name)
  dev = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
  ops = dev.line("XLA Ops")
  dev.event(ops, "%d = f32[] dot(%a, %b)", duration_ps=duration_ps)
  return space.SerializeToString()


def _make_embedded_norm_space_bytes(
    host_name: str, *, include_hlo: bool = True
) -> bytes:
  space = test_utils.new_space(host_name)
  dev = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
  ops = dev.line("XLA Ops")
  dev.event(
      ops,
      "%f.1 = f32[] fusion(%a)",
      display_name="f.1",
      duration_ps=1_000_000,
      stats={"program_id": 42},
  )
  if include_hlo:
    hlo = test_utils.new_hlo("jit_step", module_id=42)
    comp = hlo.hlo_module.computations.add(id=1, name="main")
    inst = comp.instructions.add(id=1, name="f.1", opcode="fusion")
    inst.metadata.op_name = "jit(f)/rms_norm"
    meta_plane = test_utils.PlaneBuilder(
        space.planes.add(name="/host:metadata")
    )
    entry = meta_plane.plane.event_metadata[1]
    entry.id = 1
    entry.name = "jit_step(42)"
    meta_plane.set_stat(entry.stats, "Hlo Proto", hlo.SerializeToString())
  return space.SerializeToString()


class GetOpCategoriesToolTest(parameterized.TestCase):

  def _run(
      self, session_id: str, *, host: str = "", bypass_cache: bool = False
  ) -> dict[str, Any]:
    cache = mock.create_autospec(decorators.Cache, instance=True)
    cache.get.return_value = decorators.Cache.UNKNOWN
    with mock.patch.object(
        decorators, "get_cache", autospec=True, return_value=cache
    ):
      return json.loads(
          get_op_categories_tool.get_op_categories(
              session_id, host=host, bypass_cache=bypass_cache
          )
      )

  def test_local_directory_with_no_module_sidecar(self):
    run_dir = self.create_tempdir()
    space = test_utils.new_space("gpu0")
    gpu = test_utils.PlaneBuilder(space.planes.add(name="/device:GPU:0"))
    stream = gpu.line("Stream #1(Compute)")
    gpu.event(
        stream,
        "ampere_sgemm_128",
        offset_ps=0,
        duration_ps=1_000_000,
        stats={"hlo_op": "fusion.1", "tf_op": "XlaModule:"},
    )
    run_dir.create_file(
        "gpu0.xplane.pb", content=space.SerializeToString(), mode="wb"
    )
    run_dir.create_file("NO_MODULE.hlo_proto.pb", content=b"", mode="wb")

    result = self._run(run_dir.full_path)

    self.assertEqual(run_dir.full_path, result["session_id"])
    self.assertFalse(result["has_hlo_proto"])
    self.assertAlmostEqual(0.001, result["total_self_time_ms"], places=12)
    self.assertEqual("matmul_conv", result["by_category"][0]["category"])

  def test_local_multihost_and_host_filter(self):
    run_dir = self.create_tempdir()
    for host_name in ("host_a", "host_b"):
      space = test_utils.new_space(host_name)
      dev = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
      ops = dev.line("XLA Ops")
      dev.event(ops, "%d = f32[] dot(%a, %b)", duration_ps=2_000_000)
      run_dir.create_file(
          f"{host_name}.xplane.pb",
          content=space.SerializeToString(),
          mode="wb",
      )

    both = self._run(run_dir.full_path)
    self.assertEqual(
        ["host_a//device:TPU:0", "host_b//device:TPU:0"],
        list(both["per_core_ms"].keys()),
    )
    self.assertAlmostEqual(0.004, both["total_self_time_ms"], places=12)

    single = self._run(run_dir.full_path, host="host_a")
    self.assertEqual(["/device:TPU:0"], list(single["per_core_ms"].keys()))
    self.assertAlmostEqual(0.002, single["total_self_time_ms"], places=12)

  def test_corrupt_xspace_returns_error(self):
    bad = self.create_tempfile(
        "bad.xplane.pb", content=b"\xff\xff\xff", mode="wb"
    )
    result = self._run(bad.full_path)
    self.assertEqual("ERROR", result["status"])
    self.assertEqual("invalid_trace_file", result["null_reason"])

  def test_missing_descriptor_set_raises_file_not_found(self):
    with mock.patch.object(
        xplane_proto,
        "xspace_class",
        autospec=True,
        side_effect=FileNotFoundError("Missing xplane_descriptor_set.pb"),
    ):
      with self.assertRaisesRegex(
          FileNotFoundError, "Missing xplane_descriptor_set.pb"
      ):
        self._run("missing_session")

  def test_remote_rpc_error_returns_error_payload(self):
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_hosts.return_value = ["h0"]
    client.get_serialized_xspace.side_effect = _FakeRpcError("unavailable")
    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=client
    ):
      result = self._run("remote-123")
    self.assertEqual("ERROR", result["status"])
    self.assertEqual("session_fetch_failed", result["null_reason"])

  def test_remote_get_hosts_rpc_error_returns_error_payload(self):
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_hosts.side_effect = _FakeRpcError("hosts unavailable")
    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=client
    ):
      result = self._run("remote-hosts-err")
    self.assertEqual("ERROR", result["status"])
    self.assertEqual("session_fetch_failed", result["null_reason"])
    client.get_serialized_xspace.assert_not_called()

  def test_remote_multihost_sorts_hosts_and_forwards_bypass_cache(self):
    payloads = {
        "host_a": _make_dot_space_bytes("host_a", 2_000_000),
        "host_b": _make_dot_space_bytes("host_b", 3_000_000),
    }
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_hosts.return_value = ["host_b", "host_a"]
    client.get_serialized_xspace.side_effect = lambda sid, host="", **kw: (
        payloads[host]
    )
    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=client
    ):
      result = self._run("remote-multi", bypass_cache=True)

    self.assertEqual(
        ["host_a//device:TPU:0", "host_b//device:TPU:0"],
        list(result["per_core_ms"].keys()),
    )
    self.assertAlmostEqual(0.005, result["total_self_time_ms"], places=12)
    self.assertEqual(
        [
            mock.call(
                "remote-multi",
                host="host_a",
                bypass_cache=True,
                include_hlo="true",
            ),
            mock.call(
                "remote-multi",
                host="host_b",
                bypass_cache=True,
                include_hlo="true",
            ),
            mock.call(
                "remote-multi",
                host="host_a",
                bypass_cache=True,
                include_hlo="false",
            ),
            mock.call(
                "remote-multi",
                host="host_b",
                bypass_cache=True,
                include_hlo="false",
            ),
        ],
        client.get_serialized_xspace.call_args_list,
    )

  def test_remote_multihost_cross_host_embedded_hlo(self):
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_hosts.return_value = ["host_a", "host_b"]

    def fetch_xspace(session_id: str, host: str = "", **kwargs: Any) -> bytes:
      del session_id
      embed = host == "host_b" and kwargs.get("include_hlo") == "true"
      return _make_embedded_norm_space_bytes(host, include_hlo=embed)

    client.get_serialized_xspace.side_effect = fetch_xspace
    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=client
    ):
      result = self._run("remote-cross-hlo")

    self.assertTrue(result["has_hlo_proto"])
    self.assertLen(result["by_category"], 1)
    self.assertEqual("norm", result["by_category"][0]["category"])
    self.assertEqual(2, result["by_category"][0]["event_count"])
    self.assertAlmostEqual(0.002, result["total_self_time_ms"], places=12)

  def test_remote_multihost_pass1_corrupt_xspace_returns_error(self):
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_hosts.return_value = ["host_a", "host_b"]
    client.get_serialized_xspace.side_effect = [
        b"\xff\xff\xff",
        _make_dot_space_bytes("host_b", 1_000_000),
    ]
    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=client
    ):
      result = self._run("remote-bad-pass1")

    self.assertEqual("ERROR", result["status"])
    self.assertEqual("invalid_trace_file", result["null_reason"])
    self.assertEqual(1, client.get_serialized_xspace.call_count)

  @parameterized.named_parameters(
      dict(testcase_name="os_error", error=OSError("stream dropped")),
      dict(testcase_name="value_error", error=ValueError("bad stream")),
      dict(testcase_name="rpc_error", error=_FakeRpcError("unavailable")),
  )
  def test_remote_multihost_pass2_fetch_error_returns_error_payload(
      self, error: Exception
  ):
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_hosts.return_value = ["host_a", "host_b"]
    client.get_serialized_xspace.side_effect = [
        _make_dot_space_bytes("host_a", 1_000_000),
        _make_dot_space_bytes("host_b", 1_000_000),
        _make_dot_space_bytes("host_a", 1_000_000),
        error,
    ]
    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=client
    ):
      result = self._run("remote-bad-pass2")

    self.assertEqual("ERROR", result["status"])
    self.assertEqual("session_fetch_failed", result["null_reason"])
    self.assertEqual(4, client.get_serialized_xspace.call_count)

  @parameterized.named_parameters(
      dict(testcase_name="value_error", error_cls=ValueError),
      dict(testcase_name="os_error", error_cls=OSError),
  )
  def test_classifier_error_propagates(self, error_cls: type[Exception]):
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_hosts.return_value = ["host_a"]
    client.get_serialized_xspace.return_value = _make_dot_space_bytes(
        "host_a", 1_000_000
    )
    with (
        mock.patch.object(
            xprof_client, "get_client", autospec=True, return_value=client
        ),
        mock.patch.object(
            op_category,
            "classify_event",
            autospec=True,
            side_effect=error_cls("classifier bug"),
        ),
    ):
      with self.assertRaisesRegex(error_cls, "classifier bug"):
        self._run("remote-classifier-err")

  def test_remote_empty_hosts_falls_back_and_reads_embedded_hlo(self):
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_hosts.return_value = []
    client.get_serialized_xspace.return_value = _make_embedded_norm_space_bytes(
        "h0"
    )
    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=client
    ):
      result = self._run("remote-empty-hosts")

    self.assertTrue(result["has_hlo_proto"])
    self.assertEqual("norm", result["by_category"][0]["category"])
    client.get_serialized_xspace.assert_called_once_with(
        "remote-empty-hosts",
        host="",
        bypass_cache=False,
        include_hlo="true",
    )

  def test_remote_explicit_host_skips_get_hosts(self):
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_serialized_xspace.return_value = _make_dot_space_bytes(
        "host_b", 2_000_000
    )
    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=client
    ):
      result = self._run("remote-one", host="host_b")

    self.assertAlmostEqual(0.002, result["total_self_time_ms"], places=12)
    client.get_hosts.assert_not_called()
    client.get_serialized_xspace.assert_called_once_with(
        "remote-one",
        host="host_b",
        bypass_cache=False,
        include_hlo="true",
    )


if __name__ == "__main__":
  absltest.main()
