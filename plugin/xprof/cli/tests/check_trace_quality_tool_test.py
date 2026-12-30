"""Unit tests for check_trace_quality_tool."""

from collections.abc import Iterator
import dataclasses
import gc
import json
from typing import Any
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import parameterized

from xprof.cli.internal import decorators
from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import op_category
from xprof.cli.internal.oss import xplane_proto
from xprof.cli.internal.oss import xprof_client
try:
  from xprof.cli.tests import op_category_test_utils as test_utils
except ImportError:  # A wheel install: pytest puts tests/ on sys.path.
  import op_category_test_utils as test_utils
from xprof.cli.tools import check_trace_quality_tool


def _make_mock_client() -> Any:
  return mock.create_autospec(xprof_client.LocalXprofClient, instance=True)


class _FakeRpcError(Exception):
  pass


@dataclasses.dataclass(frozen=True, kw_only=True)
class _WeakSpace:
  """Weak-referenceable XSpace view for streaming lifetime tests."""

  hostnames: Any
  planes: Any


def _make_wrapped_space(host_name: str) -> _WeakSpace:
  raw = test_utils.new_space(host_name)
  dev = test_utils.PlaneBuilder(raw.planes.add(name="/device:TPU:0"))
  mods = dev.line("XLA Modules")
  dev.event(mods, "jit_step(1)", offset_ps=0, duration_ps=2_000_000)
  dev.event(mods, "jit_step(1)", offset_ps=10_000_000, duration_ps=2_000_000)
  ops = dev.line("XLA Ops")
  dev.event(ops, "%d = f32[] dot(%a, %b)", duration_ps=2_000_000)
  return _WeakSpace(hostnames=raw.hostnames, planes=raw.planes)


_FakeRpcError.__name__ = "RPCException"


class CheckTraceQualityToolTest(parameterized.TestCase):

  def _invoke_tool(
      self, session_id: str, *, host: str = "", bypass_cache: bool = False
  ) -> dict[str, Any]:
    cache = mock.create_autospec(decorators.Cache, instance=True)
    cache.get.return_value = decorators.Cache.UNKNOWN
    with mock.patch.object(
        decorators, "get_cache", autospec=True, return_value=cache
    ):
      return json.loads(
          check_trace_quality_tool.check_trace_quality(
              session_id, host=host, bypass_cache=bypass_cache
          )
      )

  def test_local_gpu_directory_with_no_module_sidecar_and_launch_corr(self):
    run_dir = self.create_tempdir()
    space = test_utils.new_space("gpu0")
    host = test_utils.PlaneBuilder(space.planes.add(name="/host:CPU"))
    host_line = host.line("thread0")
    host.event(
        host_line,
        "cuLaunchKernel",
        duration_ps=100,
        stats={"device_id": 0, "correlation_id": 7},
    )
    gpu = test_utils.PlaneBuilder(space.planes.add(name="/device:GPU:0"))
    stream = gpu.line("Stream #1(Compute)")
    gpu.event(
        stream,
        "ampere_sgemm_128",
        offset_ps=0,
        duration_ps=1_000_000,
        stats={
            "hlo_op": "fusion.1",
            "tf_op": "XlaModule:",
            "correlation_id": 7,
        },
    )
    run_dir.create_file(
        "gpu0.xplane.pb", content=space.SerializeToString(), mode="wb"
    )
    run_dir.create_file("NO_MODULE.hlo_proto.pb", content=b"", mode="wb")

    result = self._invoke_tool(run_dir.full_path)

    self.assertEqual(run_dir.full_path, result["session_id"])
    self.assertFalse(result["has_hlo_proto"])
    self.assertAlmostEqual(0.001, result["total_self_time_ms"], places=12)
    self.assertAlmostEqual(1.0, result["hlo_name_coverage"], places=12)
    self.assertAlmostEqual(0.0, result["op_name_coverage"], places=12)
    self.assertAlmostEqual(0.0, result["shape_coverage"], places=12)
    self.assertEqual("flag", result["metadata_status"])
    self.assertAlmostEqual(0.0, result["unclassified_fraction"], places=12)
    self.assertAlmostEqual(
        1.0, result["launch_correlation_coverage"], places=12
    )
    self.assertAlmostEqual(
        1.0, result["correlation_id_present_coverage"], places=12
    )

  def test_local_multihost_and_host_filter(self):
    run_dir = self.create_tempdir()
    for host_name in ("host_a", "host_b"):
      space = test_utils.new_space(host_name)
      dev = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
      mods = dev.line("XLA Modules")
      dev.event(mods, "jit_step(1)", offset_ps=0, duration_ps=2_000_000)
      dev.event(
          mods, "jit_step(1)", offset_ps=10_000_000, duration_ps=2_000_000
      )
      ops = dev.line("XLA Ops")
      dev.event(ops, "%d = f32[] dot(%a, %b)", duration_ps=2_000_000)
      run_dir.create_file(
          f"{host_name}.xplane.pb",
          content=space.SerializeToString(),
          mode="wb",
      )

    both = self._invoke_tool(run_dir.full_path)
    self.assertAlmostEqual(0.004, both["total_self_time_ms"], places=12)
    self.assertEqual("host_a//device:TPU:0", both["step_core"])
    self.assertEqual(1, both["step_count"])
    self.assertIsNone(both["launch_correlation_coverage"])

    single = self._invoke_tool(run_dir.full_path, host="host_a")
    self.assertAlmostEqual(0.002, single["total_self_time_ms"], places=12)
    self.assertEqual("/device:TPU:0", single["step_core"])

  def test_corrupt_xspace_returns_error(self):
    bad = self.create_tempfile(
        "bad.xplane.pb", content=b"\xff\xff\xff", mode="wb"
    )
    result = self._invoke_tool(bad.full_path)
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
        self._invoke_tool("missing_session")

  @parameterized.named_parameters(
      dict(testcase_name="rpc_error", error=_FakeRpcError("unavailable")),
      dict(testcase_name="os_error", error=OSError("network down")),
  )
  def test_remote_fetch_error_returns_error_payload(self, error: Exception):
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_hosts.return_value = ["h0"]
    client.get_serialized_xspace.side_effect = error
    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=client
    ):
      result = self._invoke_tool("remote-123")
    self.assertEqual("ERROR", result["status"])
    self.assertEqual("session_fetch_failed", result["null_reason"])

  @parameterized.named_parameters(
      dict(
          testcase_name="rpc_error",
          error=_FakeRpcError("stream dropped"),
          expected_reason="session_fetch_failed",
      ),
      dict(
          testcase_name="os_error",
          error=OSError("disk read failed"),
          expected_reason="session_fetch_failed",
      ),
      dict(
          testcase_name="invalid_trace",
          error=hlo_op_loader.InvalidTraceError("bad second host"),
          expected_reason="invalid_trace_file",
      ),
  )
  def test_mid_stream_error_returns_error_payload(
      self, error: Exception, expected_reason: str
  ):
    def stream() -> Iterator[tuple[str, Any]]:
      yield "host_a.xplane.pb", test_utils.new_space("host_a")
      raise error

    with mock.patch.object(
        hlo_op_loader,
        "open_session_stream",
        autospec=True,
        return_value=({}, stream()),
    ):
      result = self._invoke_tool("remote-mid-err")
    self.assertEqual("ERROR", result["status"])
    self.assertEqual(expected_reason, result["null_reason"])

  @parameterized.named_parameters(
      dict(testcase_name="value_error", error_cls=ValueError),
      dict(testcase_name="os_error", error_cls=OSError),
  )
  def test_compute_error_propagates(self, error_cls: type[Exception]):
    space = test_utils.new_space("host_a")
    dev = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
    ops = dev.line("XLA Ops")
    dev.event(ops, "%d = f32[] dot(%a, %b)", duration_ps=1_000_000)
    with (
        mock.patch.object(
            hlo_op_loader,
            "open_session_stream",
            autospec=True,
            return_value=({}, iter([("host_a.xplane.pb", space)])),
        ),
        mock.patch.object(
            op_category,
            "classify_op",
            autospec=True,
            side_effect=error_cls("classifier bug"),
        ),
    ):
      with self.assertRaisesRegex(error_cls, "classifier bug"):
        self._invoke_tool("remote-compute-err")

  def test_streams_one_trace_at_a_time_and_resolves_step_core(self):
    released_before_second: list[bool] = []

    def stream() -> Iterator[tuple[str, Any]]:
      first = _make_wrapped_space("host_a")
      first_ref = weakref.ref(first)
      yield "host_a.xplane.pb", first
      del first
      gc.collect()
      released_before_second.append(first_ref() is None)
      yield "host_b.xplane.pb", _make_wrapped_space("host_b")

    with mock.patch.object(
        hlo_op_loader,
        "open_session_stream",
        autospec=True,
        return_value=({}, stream()),
    ):
      result = self._invoke_tool("remote-stream")

    self.assertEqual([True], released_before_second)
    self.assertAlmostEqual(0.004, result["total_self_time_ms"], places=12)
    self.assertEqual("host_a//device:TPU:0", result["step_core"])
    self.assertEqual(1, result["step_count"])


if __name__ == "__main__":
  absltest.main()
