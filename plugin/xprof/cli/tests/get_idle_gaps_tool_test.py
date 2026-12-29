"""Unit tests for get_idle_gaps_tool."""

import json
import os
import pathlib
from typing import Any
from unittest import mock

from absl.testing import absltest

from xprof.cli.internal import decorators
from xprof.cli.internal import trace_selection
from xprof.cli.internal.oss import xprof_client
try:
  from xprof.cli.tests import gap_labels_test_utils as test_utils
except ImportError:  # A wheel install: pytest puts tests/ on sys.path.
  import gap_labels_test_utils as test_utils
from xprof.cli.tools import get_idle_gaps_tool
_CLIENT_CLASS = xprof_client.LocalXprofClient

_MS_PER_US = 1e-3


class GetIdleGapsToolTest(absltest.TestCase):

  def assertMs(self, actual: float, expected_us: float) -> None:
    self.assertAlmostEqual(actual, expected_us * _MS_PER_US, places=9)

  def test_tool_reads_a_trace_file(self):
    xspace, host, device = test_utils.space()
    test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
    host.line("main")
    path = self.create_tempfile(
        "host0.xplane.pb", content=xspace.SerializeToString(), mode="wb"
    ).full_path
    cache = mock.create_autospec(decorators.Cache, instance=True)
    cache.get.return_value = decorators.Cache.UNKNOWN

    with mock.patch.object(decorators, "get_cache", return_value=cache):
      result = json.loads(get_idle_gaps_tool.get_idle_gaps(path))

    self.assertEqual(result["session_id"], path)
    self.assertMs(result["totals"]["idle_ms_by_label"]["unattributed"], 200)

  def _run_tool(self, session_id: str) -> dict[str, Any]:
    cache = mock.create_autospec(decorators.Cache, instance=True)
    cache.get.return_value = decorators.Cache.UNKNOWN
    with mock.patch.object(decorators, "get_cache", return_value=cache):
      return json.loads(get_idle_gaps_tool.get_idle_gaps(session_id))

  def test_local_multi_host_directory_keeps_hosts_apart(self):
    run_dir = self.create_tempdir()
    for host_name in ("host_a", "host_b"):
      xspace, host, device = test_utils.space()
      xspace.hostnames.append(host_name)
      test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
      host.line("main")
      run_dir.create_file(
          f"{host_name}.xplane.pb",
          content=xspace.SerializeToString(),
          mode="wb",
      )

    result = self._run_tool(run_dir.full_path)

    self.assertCountEqual(
        result["per_core"],
        ["host_a//device:TPU:0", "host_b//device:TPU:0"],
    )
    self.assertMs(result["totals"]["idle_ms_by_label"]["unattributed"], 400)

  def test_same_file_name_in_two_directories_keeps_every_core(self):
    run_dir = self.create_tempdir()
    for rank in ("rank0", "rank1"):
      xspace, host, device = test_utils.space()
      xspace.hostnames.append("h")
      test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
      host.line("main")
      run_dir.create_file(
          f"{rank}/host.xplane.pb",
          content=xspace.SerializeToString(),
          mode="wb",
      )

    result = self._run_tool(run_dir.full_path)

    self.assertCountEqual(
        result["per_core"],
        [
            "rank0/host.xplane.pb//device:TPU:0",
            "rank1/host.xplane.pb//device:TPU:0",
        ],
    )
    self.assertMs(result["totals"]["idle_ms_by_label"]["unattributed"], 400)

  def test_same_file_name_without_host_plane_counts_every_file(self):
    run_dir = self.create_tempdir()
    for rank in ("rank0", "rank1"):
      xspace = test_utils.new_space()
      device = test_utils.PlaneBuilder(xspace.planes.add(name="/device:TPU:0"))
      test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
      run_dir.create_file(
          f"{rank}/host.xplane.pb",
          content=xspace.SerializeToString(),
          mode="wb",
      )

    result = self._run_tool(run_dir.full_path)

    self.assertEqual(result["null_reason"], "no_host_cpu_plane")
    self.assertCountEqual(
        result["missing_events"],
        ["rank0/host.xplane.pb", "rank1/host.xplane.pb"],
    )

  def test_several_traces_are_not_reported_as_merged(self):
    # Each trace keeps its own per_core keys, so the capture block does not
    # say that the values are merged across hosts.
    self.assertEqual(
        trace_selection.traits_for("get_idle_gaps").combine, "none"
    )

  def test_home_relative_path_is_expanded(self):
    home = self.create_tempdir()
    xspace, host, device = test_utils.space()
    test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
    host.line("main")
    home.create_file(
        "host0.xplane.pb", content=xspace.SerializeToString(), mode="wb"
    )

    with mock.patch.dict(os.environ, {"HOME": home.full_path}):
      result = self._run_tool("~/host0.xplane.pb")

    self.assertTrue(result["available"])
    self.assertMs(result["totals"]["idle_ms_by_label"]["unattributed"], 200)

  def test_corrupt_trace_file_is_reported_not_raised(self):
    path = self.create_tempfile(
        "host0.xplane.pb", content=b"\xff\xff\xff", mode="wb"
    ).full_path

    result = self._run_tool(path)

    self.assertFalse(result["available"])
    self.assertEqual(result["null_reason"], "invalid_trace_file")
    self.assertEqual(result["status"], "ERROR")
    self.assertIn("not a valid XSpace", result["note"])
    self.assertEqual(result["core_count"], 0)
    self.assertFalse(result["per_core_truncated"])

  def test_missing_descriptor_set_raises(self):
    path = self.create_tempfile("host0.xplane.pb", content=b"", mode="wb")

    with mock.patch.object(
        get_idle_gaps_tool.xplane_proto,
        "xspace_class",
        side_effect=FileNotFoundError("xplane_descriptor_set.pb"),
    ):
      with self.assertRaises(FileNotFoundError):
        get_idle_gaps_tool.get_idle_gaps(path.full_path, bypass_cache=True)

  def test_remote_session_fetch_failure_is_reported_and_not_cached(self):
    client = mock.create_autospec(_CLIENT_CLASS, instance=True)
    client.is_local_session.return_value = False
    client.get_hosts.return_value = []
    client.get_serialized_xspace.side_effect = ValueError("fetch failed")
    cache = decorators.Cache(pathlib.Path(self.create_tempdir().full_path))

    with mock.patch.object(
        get_idle_gaps_tool.xprof_client, "get_client", return_value=client
    ), mock.patch.object(decorators, "get_cache", return_value=cache):
      get_idle_gaps_tool.get_idle_gaps("remote_session_42")
      # The failure is not cached: the second call fetches again.
      result = json.loads(get_idle_gaps_tool.get_idle_gaps("remote_session_42"))

    self.assertFalse(result["available"])
    self.assertEqual(result["null_reason"], "session_fetch_failed")
    self.assertEqual(result["status"], "ERROR")
    self.assertIn("fetch failed", result["note"])
    self.assertEqual(
        client.get_serialized_xspace.call_args_list,
        [mock.call("remote_session_42", host="", bypass_cache=False)] * 2,
    )

  def test_remote_multi_host_session_fetches_every_host(self):
    # The server gives only its first host for an empty host, so the tool
    # fetches each host of the session on its own.
    spaces = {}
    for host_name in ("host_a", "host_b"):
      xspace, host, device = test_utils.space()
      xspace.hostnames.append(host_name)
      test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
      host.line("main")
      spaces[host_name] = xspace.SerializeToString()
    client = mock.create_autospec(_CLIENT_CLASS, instance=True)
    client.is_local_session.return_value = False
    client.get_hosts.return_value = ["host_b", "host_a"]
    client.get_serialized_xspace.side_effect = (
        lambda session_id, host, bypass_cache: spaces[host]
    )
    cache = mock.create_autospec(decorators.Cache, instance=True)
    cache.get.return_value = decorators.Cache.UNKNOWN

    with mock.patch.object(
        get_idle_gaps_tool.xprof_client, "get_client", return_value=client
    ), mock.patch.object(decorators, "get_cache", return_value=cache):
      result = json.loads(
          get_idle_gaps_tool.get_idle_gaps(
              "remote_session_7", bypass_cache=True
          )
      )

    self.assertEqual(
        client.get_serialized_xspace.call_args_list,
        [
            mock.call("remote_session_7", host="host_a", bypass_cache=True),
            mock.call("remote_session_7", host="host_b", bypass_cache=True),
        ],
    )
    self.assertCountEqual(
        result["per_core"],
        ["host_a//device:TPU:0", "host_b//device:TPU:0"],
    )
    self.assertMs(result["totals"]["idle_ms_by_label"]["unattributed"], 400)

  def _write_cores(
      self, run_dir: Any, host_name: str, gaps_us: list[float]
  ) -> None:
    """Writes a trace of `host_name` with one TPU core per gap length."""
    xspace, host, device = test_utils.space()
    xspace.hostnames.append(host_name)
    host.line("main")
    for index, gap in enumerate(gaps_us):
      if index:
        device = test_utils.PlaneBuilder(
            xspace.planes.add(name=f"/device:TPU:{index}")
        )
      # Two gaps of gap / 2 us between three runs of 100 us.
      half = gap / 2
      test_utils.tpu_runs(
          device,
          [
              (0, 100, 1),
              (100 + half, 200 + half, 2),
              (200 + gap, 300 + gap, 3),
          ],
      )
    run_dir.create_file(
        f"{host_name}.xplane.pb", content=xspace.SerializeToString(), mode="wb"
    )

  def test_per_core_keeps_the_eight_cores_with_most_idle_time(self):
    run_dir = self.create_tempdir()
    self._write_cores(run_dir, "h", [30, 90, 80, 70, 60, 50, 40, 35, 100, 20])

    result = self._run_tool(run_dir.full_path)

    # The cores with 30 us and 20 us are left out, and the order is the
    # core order of the session.
    self.assertEqual(
        list(result["per_core"]),
        [f"/device:TPU:{i}" for i in range(1, 9)],
    )
    self.assertEqual(result["core_count"], 10)
    self.assertTrue(result["per_core_truncated"])
    # The totals count every core.
    self.assertMs(result["totals"]["idle_ms_by_label"]["unattributed"], 575)

  def test_per_core_limit_zero_keeps_every_core(self):
    run_dir = self.create_tempdir()
    self._write_cores(run_dir, "h", [30, 90, 80, 70, 60, 50, 40, 35, 100, 20])
    cache = mock.create_autospec(decorators.Cache, instance=True)
    cache.get.return_value = decorators.Cache.UNKNOWN

    with mock.patch.object(decorators, "get_cache", return_value=cache):
      result = json.loads(
          get_idle_gaps_tool.get_idle_gaps(run_dir.full_path, per_core_limit=0)
      )

    self.assertLen(result["per_core"], 10)
    self.assertEqual(result["core_count"], 10)
    self.assertFalse(result["per_core_truncated"])

  def test_per_core_limit_keeps_cores_of_both_hosts(self):
    # As on a two-host run with a straggler: the cores with the most idle
    # time can be on either host.
    run_dir = self.create_tempdir()
    self._write_cores(run_dir, "host_a", [100, 400])
    self._write_cores(run_dir, "host_b", [200, 100])
    cache = mock.create_autospec(decorators.Cache, instance=True)
    cache.get.return_value = decorators.Cache.UNKNOWN

    with mock.patch.object(decorators, "get_cache", return_value=cache):
      result = json.loads(
          get_idle_gaps_tool.get_idle_gaps(run_dir.full_path, per_core_limit=2)
      )

    self.assertEqual(
        list(result["per_core"]),
        ["host_a//device:TPU:1", "host_b//device:TPU:0"],
    )
    self.assertEqual(result["core_count"], 4)
    self.assertTrue(result["per_core_truncated"])
    self.assertMs(result["totals"]["idle_ms_by_label"]["unattributed"], 800)

  def test_cap_per_core_tie_keeps_the_earlier_core(self):
    result = {
        "available": True,
        "per_core": {
            "c": {"inter_program_gap_ms": 1.0},
            "a": {"inter_program_gap_ms": 2.0},
            "b": {"inter_program_gap_ms": 1.0},
        },
        "totals": {"inter_program_gap_ms": 4.0},
    }

    capped = get_idle_gaps_tool.cap_per_core(result, 2)

    self.assertEqual(
        capped,
        {
            "available": True,
            "per_core": {
                "c": {"inter_program_gap_ms": 1.0},
                "a": {"inter_program_gap_ms": 2.0},
            },
            "core_count": 3,
            "per_core_truncated": True,
            "totals": {"inter_program_gap_ms": 4.0},
        },
    )
    self.assertEqual(
        list(capped),
        ["available", "per_core", "core_count", "per_core_truncated", "totals"],
    )

  def test_cap_per_core_at_the_core_count_is_not_truncated(self):
    result = {"per_core": {"a": {"inter_program_gap_ms": 1.0}}}

    capped = get_idle_gaps_tool.cap_per_core(result, 1)

    self.assertEqual(capped["per_core"], result["per_core"])
    self.assertEqual(capped["core_count"], 1)
    self.assertFalse(capped["per_core_truncated"])

  def _run_remote(self, spaces: dict[str, bytes]) -> dict[str, Any]:
    """get_idle_gaps on a remote session whose hosts serve `spaces`."""
    client = mock.create_autospec(_CLIENT_CLASS, instance=True)
    client.is_local_session.return_value = False
    client.get_hosts.return_value = list(spaces)
    client.get_serialized_xspace.side_effect = (
        lambda session_id, host, bypass_cache: spaces[host]
    )
    cache = mock.create_autospec(decorators.Cache, instance=True)
    cache.get.return_value = decorators.Cache.UNKNOWN
    with mock.patch.object(
        get_idle_gaps_tool.xprof_client, "get_client", return_value=client
    ), mock.patch.object(decorators, "get_cache", return_value=cache):
      return json.loads(
          get_idle_gaps_tool.get_idle_gaps(
              "remote_session_9", bypass_cache=True
          )
      )

  def test_remote_hosts_with_the_same_sanitized_name_keep_their_cores(self):
    # "a/b" and "a_b" are the same name when "/" becomes "_". The XSpaces
    # have no host names, so the cores keep apart only by the host names
    # that the server gives.
    spaces = {}
    for host_name in ("a/b", "a_b"):
      xspace, host, device = test_utils.space()
      test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
      host.line("main")
      spaces[host_name] = xspace.SerializeToString()

    result = self._run_remote(spaces)

    self.assertCountEqual(
        result["per_core"], ["a/b//device:TPU:0", "a_b//device:TPU:0"]
    )
    self.assertEqual(result["core_count"], 2)
    self.assertFalse(result["per_core_truncated"])
    self.assertMs(result["totals"]["idle_ms_by_label"]["unattributed"], 400)

  def test_remote_host_name_is_the_trace_label(self):
    xspace = test_utils.new_space()
    device = test_utils.PlaneBuilder(xspace.planes.add(name="/device:TPU:0"))
    test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])

    result = self._run_remote({"solo": xspace.SerializeToString()})

    self.assertEqual(result["null_reason"], "no_host_cpu_plane")
    self.assertEqual(list(result["missing_events"]), ["solo"])

  def test_negative_per_core_limit_raises(self):
    with self.assertRaisesRegex(ValueError, "per_core_limit"):
      get_idle_gaps_tool.get_idle_gaps("any_session", per_core_limit=-1)


if __name__ == "__main__":
  absltest.main()
