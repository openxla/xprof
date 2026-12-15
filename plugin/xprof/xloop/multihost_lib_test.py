# Copyright 2026 The XProf Authors. All Rights Reserved.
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
"""Tests for multihost_lib, with local CPU processes standing in for hosts.

No test machine has several TPU hosts, so local processes stand in for them:

  * Several copies of `multihost_test_worker` run as "hosts" against one
    rendezvous service on 127.0.0.1: group lease, port agreement, trace
    publication and the merge on rank 0.
  * Two copies join one JAX run with `jax.distributed.initialize` on CPU, 4
    devices each. They build a hybrid mesh whose DCN axis spans the two
    processes, place a sharded input, run a collective over both axes and
    gather the output to the host.
  * Per-host traces are synthetic XSpaces, in the layout of the device planes
    of a real TPU trace.
"""

from collections.abc import Mapping, Sequence
import errno
import functools
import hashlib
import hmac
import io
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
from typing import Any, BinaryIO, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from xprof import profile_io
from xprof.protobuf import xloop_item_pb2
from xprof.xloop import multihost_lib
from xprof.xloop import multihost_test_util

_SEPARATOR = multihost_test_util.SEPARATOR
_ROLE_MODULE = multihost_test_util.ROLE_MODULE
_INPUT_MOVE = multihost_test_util.INPUT_MOVE
_write_host_trace = multihost_test_util.write_host_trace
_windows = multihost_test_util.windows
_BusyError = multihost_test_util.BusyError
_FakeLease = multihost_test_util.FakeLease


# --- Worker processes --------------------------------------------------------


def _free_port() -> int:
  with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    return probe.getsockname()[1]


def _worker_binary() -> str:
  """Returns the path of the worker binary, a data dependency of this test.

  It sits beside this file in the runfiles tree, whatever the workspace is
  called.
  """
  return os.path.join(os.path.dirname(__file__), "multihost_test_worker")


def _worker_env(mode: str, args: Mapping[str, Any]) -> dict[str, str]:
  """Returns the environment of a worker: CPU devices and gloo collectives."""
  env = {
      name: value
      for name, value in os.environ.items()
      if not name.startswith(
          ("JAX_", "TPU_", "MEGASCALE_", "XML_OUTPUT_FILE", "GTEST_")
      )
  }
  env.update({
      multihost_test_util.WORKER_MODE_ENV: mode,
      multihost_test_util.WORKER_ARGS_ENV: json.dumps(args),
      "JAX_PLATFORMS": "cpu",
      "JAX_CPU_COLLECTIVES_IMPLEMENTATION": "gloo",
      "XLA_FLAGS": "--xla_force_host_platform_device_count=4",
  })
  return env


def _run_workers(
    test: absltest.TestCase,
    mode: str,
    per_rank_args: Sequence[Mapping[str, Any]],
    timeout_sec: float = 240,
) -> list[dict[str, Any]]:
  """Runs one worker per rank and returns the result each one printed.

  All ranks share one deadline. If a rank does not finish in time, every rank
  is stopped and the test fails with the output of every rank, so that a hung
  worker fails this test instead of the whole target timing out.

  Args:
    test: The running test.
    mode: The worker mode.
    per_rank_args: The arguments of each rank.
    timeout_sec: How long all ranks together may take.

  Returns:
    The result of each rank.
  """
  binary = _worker_binary()
  if not os.path.exists(binary):
    test.skipTest("the worker binary is not in the runfiles")
  procs = []
  outputs: list[str] = []
  timed_out = []
  try:
    for args in per_rank_args:
      procs.append(
          subprocess.Popen(
              [binary],
              env=_worker_env(mode, args),
              stdout=subprocess.PIPE,
              stderr=subprocess.STDOUT,
              text=True,
          )
      )
    deadline = time.monotonic() + timeout_sec
    for rank, proc in enumerate(procs):
      try:
        remaining = max(deadline - time.monotonic(), 0.1)
        outputs.append(proc.communicate(timeout=remaining)[0])
      except subprocess.TimeoutExpired:
        timed_out.append(rank)
        proc.kill()
        outputs.append(proc.communicate()[0])
  finally:
    for proc in procs:
      if proc.poll() is None:
        proc.kill()
        proc.wait()
  if timed_out:
    # Collect what the ranks after the first late one printed.
    for proc in procs[len(outputs) :]:
      outputs.append(proc.communicate()[0])
    test.fail(
        f"ranks {timed_out} did not finish within {timeout_sec:g}s:\n"
        + "\n".join(
            f"--- rank {rank} ---\n{output}"
            for rank, output in enumerate(outputs)
        )
    )
  results = []
  for rank, (proc, output) in enumerate(zip(procs, outputs, strict=True)):
    test.assertEqual(proc.returncode, 0, f"rank {rank} failed:\n{output}")
    lines = [
        line.removeprefix(multihost_test_util.RESULT_PREFIX)
        for line in output.splitlines()
        if line.startswith(multihost_test_util.RESULT_PREFIX)
    ]
    test.assertLen(lines, 1, f"rank {rank} printed no result:\n{output}")
    results.append(json.loads(lines[0]))
  return results


# --- Tests -------------------------------------------------------------------


def _metadata(values: Mapping[str, str]) -> multihost_lib.MetadataReader:
  return values.get


def _short_dir(test: absltest.TestCase) -> str:
  """Returns a new directory with a short path, for Unix sockets.

  The test temporary directory may be too long for a socket path.

  Args:
    test: The running test, which removes the directory at its end.
  """
  directory = tempfile.mkdtemp(prefix="x", dir="/tmp")
  test.addCleanup(shutil.rmtree, directory, ignore_errors=True)
  return directory


def _tcp_listening_inodes() -> set[str]:
  """Returns the inodes of the TCP sockets that this process listens on.

  Reads the Linux /proc file system.
  """
  owned = set()
  for fd in os.listdir("/proc/self/fd"):
    try:
      target = os.readlink(os.path.join("/proc/self/fd", fd))
    except OSError:
      continue  # The descriptor closed while the loop ran.
    if target.startswith("socket:["):
      owned.add(target[len("socket:[") : -1])
  listening = set()
  for table in ("/proc/net/tcp", "/proc/net/tcp6"):
    if not os.path.exists(table):
      continue
    with open(table) as f:
      next(f)  # The header.
      for line in f:
        fields = line.split()
        # Field 3 is the state, where 0A is LISTEN. Field 9 is the inode.
        if fields[3] == "0A" and fields[9] in owned:
          listening.add(fields[9])
  return listening


class ResolveClusterTest(parameterized.TestCase):

  @parameterized.parameters(
      ("10.1.1.1:9999", "10.1.1.1", 9999),
      ("w-0.svc", "w-0.svc", 8483),
      ("[2001:db8::1]:9999", "2001:db8::1", 9999),
      ("[2001:db8::1]", "2001:db8::1", 8483),
      ("2001:db8::1", "2001:db8::1", 8483),
      ("::1", "::1", 8483),
  )
  def test_coordinator_address_forms(self, address, host, port):
    cluster = multihost_lib.resolve_cluster(
        {},
        coordinator_address=address,
        process_id=0,
        num_processes=2,
        metadata=_metadata({}),
    )
    self.assertEqual(cluster.coordinator_host, host)
    self.assertEqual(multihost_lib.control_port_from_env({}, address), port)

  def test_an_ipv6_coordinator_gets_brackets_in_child_addresses(self):
    env = multihost_lib.jax_child_env(
        multihost_lib.Cluster(1, 2, "2001:db8::1"), 9000
    )
    self.assertEqual(env[multihost_lib.COORDINATOR_ENV], "[2001:db8::1]:9000")

  def test_reads_gke_worker_env(self):
    cluster = multihost_lib.resolve_cluster(
        {
            "TPU_WORKER_ID": "2",
            "TPU_WORKER_HOSTNAMES": "w-0.svc,w-1.svc,w-2.svc,w-3.svc",
        },
        metadata=_metadata({}),
    )
    self.assertEqual(cluster.process_id, 2)
    self.assertEqual(cluster.num_processes, 4)
    self.assertEqual(cluster.coordinator_host, "w-0.svc")
    self.assertFalse(cluster.is_coordinator)

  def test_reads_tpu_vm_metadata(self):
    cluster = multihost_lib.resolve_cluster(
        {},
        metadata=_metadata({
            "agent-worker-number": "1",
            "worker-network-endpoints": (
                "a:0:10.0.0.2,b:1:10.0.0.3,c:2:10.0.0.4,d:3:10.0.0.5"
            ),
        }),
    )
    self.assertEqual(cluster.process_id, 1)
    self.assertEqual(cluster.num_processes, 4)
    self.assertEqual(cluster.coordinator_host, "10.0.0.2")
    self.assertEqual(cluster.source, "metadata")

  def test_reads_tpu_vm_metadata_with_unknown_names_and_ids(self):
    # A Cloud TPU VM slice can give `unknown` for the name and the id of every
    # endpoint, and no TPU_WORKER_HOSTNAMES in tpu-env.
    cluster = multihost_lib.resolve_cluster(
        {},
        metadata=_metadata({
            "agent-worker-number": "1",
            "worker-network-endpoints": (
                "unknown:unknown:10.0.1.10,unknown:unknown:10.0.1.11,"
                "unknown:unknown:10.0.1.12,unknown:unknown:10.0.1.13"
            ),
        }),
    )
    self.assertEqual(cluster.process_id, 1)
    self.assertEqual(cluster.num_processes, 4)
    self.assertEqual(cluster.coordinator_host, "10.0.1.10")
    self.assertEqual(
        cluster.hostnames,
        ("10.0.1.10", "10.0.1.11", "10.0.1.12", "10.0.1.13"),
    )

  def test_reads_megascale_for_several_slices(self):
    cluster = multihost_lib.resolve_cluster(
        {
            "TPU_WORKER_ID": "1",
            "TPU_WORKER_HOSTNAMES": "s1-0,s1-1",
            "MEGASCALE_NUM_SLICES": "2",
            "MEGASCALE_SLICE_ID": "1",
            "MEGASCALE_COORDINATOR_ADDRESS": "s0-0:8080",
        },
        metadata=_metadata({}),
    )
    self.assertEqual(cluster.process_id, 3)
    self.assertEqual(cluster.num_processes, 4)
    self.assertEqual(cluster.num_slices, 2)
    self.assertEqual(cluster.hosts_per_slice, 2)
    self.assertEqual(cluster.coordinator_host, "s0-0")

  def test_reads_megascale_from_tpu_env_metadata(self):
    cluster = multihost_lib.resolve_cluster(
        {"TPU_WORKER_ID": "0", "TPU_WORKER_HOSTNAMES": "h0,h1"},
        metadata=_metadata({
            "tpu-env": (
                "MEGASCALE_NUM_SLICES: '2'\nMEGASCALE_SLICE_ID: '1'\n"
                "MEGASCALE_COORDINATOR_ADDRESS: 'c0'\n"
            )
        }),
    )
    self.assertEqual(cluster.process_id, 2)
    self.assertEqual(cluster.coordinator_host, "c0")

  def test_explicit_values_win(self):
    cluster = multihost_lib.resolve_cluster(
        {"TPU_WORKER_ID": "3", "TPU_WORKER_HOSTNAMES": "a,b,c,d"},
        coordinator_address="10.1.1.1:9999",
        process_id=0,
        num_processes=2,
        metadata=_metadata({}),
    )
    self.assertEqual(
        (cluster.process_id, cluster.num_processes, cluster.coordinator_host),
        (0, 2, "10.1.1.1"),
    )
    self.assertEqual(
        multihost_lib.control_port_from_env({}, "10.1.1.1:9999"), 9999
    )

  def test_job_completion_index_is_a_worker_id(self):
    cluster = multihost_lib.resolve_cluster(
        {"JOB_COMPLETION_INDEX": "1", "TPU_WORKER_HOSTNAMES": "a,b"},
        metadata=_metadata({}),
    )
    self.assertEqual(cluster.process_id, 1)

  @parameterized.named_parameters(
      ("no_hosts", {"TPU_WORKER_ID": "0"}, "hosts of the slice"),
      ("no_rank", {"TPU_WORKER_HOSTNAMES": "a,b"}, "rank of this host"),
      (
          "rank_too_large",
          {"TPU_WORKER_ID": "5", "TPU_WORKER_HOSTNAMES": "a,b"},
          "outside",
      ),
      (
          "bad_integer",
          {"TPU_WORKER_ID": "x", "TPU_WORKER_HOSTNAMES": "a"},
          "not an integer",
      ),
  )
  def test_rejects_an_incomplete_cluster(self, environ, message):
    with self.assertRaisesRegex(multihost_lib.MultihostError, message):
      multihost_lib.resolve_cluster(environ, metadata=_metadata({}))

  def test_skip_mds_query_turns_off_metadata(self):
    reader = multihost_lib.gce_metadata_reader({"TPU_SKIP_MDS_QUERY": "true"})
    self.assertIsNone(reader("agent-worker-number"))

  def test_metadata_requests_skip_proxies_and_bad_hosts(self):
    opened = []

    class _Opener:

      def open(self, request, data=None, timeout=None):
        del data  # The metadata requests send no body.
        opened.append((request.full_url, timeout))
        if request.full_url.endswith("/big"):
          return io.BytesIO(b"x" * (2 << 20))
        return io.BytesIO(b"3")

    with mock.patch.object(
        multihost_lib.urllib.request,
        "build_opener",
        autospec=True,
        return_value=_Opener(),
    ) as build_opener:
      reader = multihost_lib.gce_metadata_reader(
          {"GCE_METADATA_IP": "10.0.0.1"}
      )
      self.assertEqual(reader("agent-worker-number"), "3")
      # A reply larger than any attribute is refused.
      self.assertIsNone(reader("big"))
      for bad in ("evil/path?x=", "a b", "h@x", "[::1]x"):
        with self.subTest(host=bad):
          bad_reader = multihost_lib.gce_metadata_reader(
              {"GCE_METADATA_IP": bad}
          )
          self.assertIsNone(bad_reader("agent-worker-number"))
    # The opener has an empty proxy table, so no proxy sees the requests.
    [handler] = build_opener.call_args.args
    self.assertIsInstance(handler, multihost_lib.urllib.request.ProxyHandler)
    self.assertEqual(getattr(handler, "proxies"), {})
    self.assertEqual(
        opened[0][0],
        "http://10.0.0.1/computeMetadata/v1/instance/attributes/"
        "agent-worker-number",
    )

  def test_host_lists_keep_ipv6_addresses(self):
    self.assertEqual(
        multihost_lib._split_hosts(
            "::1,[::1],[fe80::1]:8476,2001:1:2::3,w0:0:10.0.0.1,w1:1:fe80::2,"
            "h:8476,h2"
        ),
        ("::1", "::1", "fe80::1", "2001:1:2::3", "10.0.0.1", "fe80::2", "h",
         "h2"),
    )  # pyformat: disable

  def test_endpoint_lists_take_the_address_whatever_the_id(self):
    self.assertEqual(
        multihost_lib._split_hosts(
            "unknown:unknown:10.0.1.10,w:x:fe80::2,a:0:10.0.0.1"
        ),
        ("10.0.1.10", "fe80::2", "10.0.0.1"),
    )

  def test_the_default_control_port(self):
    self.assertEqual(
        multihost_lib.control_port_from_env({}),
        multihost_lib.DEFAULT_CONTROL_PORT,
    )
    self.assertEqual(
        multihost_lib.control_port_from_env({"XLOOP_CONTROL_PORT": "7000"}),
        7000,
    )


class ControlServiceTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.server = multihost_lib.ControlServer(3, bind_host="127.0.0.1")
    self.server.start()
    self.addCleanup(self.server.close)

  def _client(self, rank: int, token: str = "") -> multihost_lib.ControlClient:
    return multihost_lib.ControlClient(
        "127.0.0.1", self.server.port, rank, 3, token
    )

  def _gather_in_threads(self, ranks, key, timeout_sec):
    results = {}

    def run(rank):
      try:
        results[rank] = self._client(rank).gather(key, rank * 10, timeout_sec)
      except multihost_lib.MultihostError as e:
        results[rank] = e

    threads = [threading.Thread(target=run, args=(rank,)) for rank in ranks]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()
    return results

  def test_gather_returns_every_value_by_rank(self):
    results = self._gather_in_threads(range(3), "k", 10.0)
    self.assertEqual(results, {0: [0, 10, 20], 1: [0, 10, 20], 2: [0, 10, 20]})

  def test_a_missing_rank_times_out_with_its_rank(self):
    results = self._gather_in_threads([0, 2], "k2", 0.5)
    for rank in (0, 2):
      self.assertIsInstance(results[rank], multihost_lib.ControlTimeoutError)
      self.assertEqual(results[rank].missing, (1,))

  def test_a_client_waits_for_the_server_to_start(self):
    port = _free_port()
    client = multihost_lib.ControlClient("127.0.0.1", port, 0, 1)
    started = []

    def start_late():
      server = multihost_lib.ControlServer(1, port=port, bind_host="127.0.0.1")
      server.start()
      started.append(server)

    timer = threading.Timer(0.5, start_late)
    timer.start()
    self.assertEqual(client.gather("late", "v", 10.0), ["v"])
    timer.join()
    started[0].close()

  def test_an_unreachable_coordinator_times_out(self):
    client = multihost_lib.ControlClient("127.0.0.1", _free_port(), 0, 1)
    with self.assertRaisesRegex(
        multihost_lib.ControlTimeoutError, "cannot reach"
    ):
      client.gather("x", 1, 0.5)

  def test_a_wrong_token_is_refused(self):
    server = multihost_lib.ControlServer(1, bind_host="127.0.0.1", token="s3")
    server.start()
    self.addCleanup(server.close)
    client = multihost_lib.ControlClient("127.0.0.1", server.port, 0, 1, "bad")
    with self.assertRaisesRegex(multihost_lib.MultihostError, "wrong token"):
      client.gather("x", 1, 5.0)

  def test_a_stalled_peer_does_not_hold_close(self):
    server = multihost_lib.ControlServer(1, bind_host="127.0.0.1")
    server.start()
    # Connects and sends nothing.
    stalled = socket.create_connection(("127.0.0.1", server.port))
    self.addCleanup(stalled.close)
    deadline = time.monotonic() + 10.0
    while server._in_flight == 0 and time.monotonic() < deadline:
      time.sleep(0.01)
    self.assertEqual(server._in_flight, 1)
    start = time.monotonic()
    server.close(drain_timeout_sec=30.0)
    # The service gives up on the read after 5 seconds, far below the drain
    # timeout.
    self.assertLess(time.monotonic() - start, 15.0)

  def _wait_for_in_flight(
      self, server: multihost_lib.ControlServer, count: int, timeout_sec: float
  ) -> float:
    """Waits until `server` has `count` requests in flight.

    Args:
      server: The service.
      count: The number of requests in flight to wait for.
      timeout_sec: How long to wait.

    Returns:
      The `time.monotonic` value when the count was reached.
    """
    deadline = time.monotonic() + timeout_sec
    while server._in_flight != count:
      if time.monotonic() > deadline:
        self.fail(f"{server._in_flight} requests in flight, not {count}")
      time.sleep(0.01)
    return time.monotonic()

  def test_a_peer_that_sends_slowly_is_cut_off_at_the_read_deadline(self):
    self.enter_context(
        mock.patch.object(multihost_lib, "_READ_TIMEOUT_SEC", 1.0)
    )
    server = multihost_lib.ControlServer(1, bind_host="127.0.0.1")
    server.start()
    self.addCleanup(server.close)
    slow = socket.create_connection(("127.0.0.1", server.port))
    self.addCleanup(slow.close)
    stop = threading.Event()

    def send_slowly():
      # One byte every 0.2 seconds, never a newline: each read gets data
      # well within a per-read timeout of 1 second.
      while not stop.wait(0.2):
        try:
          slow.sendall(b" ")
        except OSError:
          return

    sender = threading.Thread(target=send_slowly)
    sender.start()
    self.addCleanup(sender.join)
    self.addCleanup(stop.set)
    start = self._wait_for_in_flight(server, 1, 10.0)
    end = self._wait_for_in_flight(server, 0, 10.0)
    self.assertLess(end - start, 4.0)

  def test_a_request_that_keeps_coming_is_served(self):
    # A slow link: the request takes longer than the idle timeout in total,
    # but bytes keep coming.
    server = multihost_lib.ControlServer(1, bind_host="127.0.0.1")
    server.start()
    self.addCleanup(server.close)
    payload = json.dumps(
        {"key": "k", "rank": 0, "value": 7, "timeout_sec": 30.0}
    ).encode()
    chunks = [payload[i : i + 4] for i in range(0, len(payload), 4)]
    # 6.5 seconds in total: longer than the idle timeout of 5 seconds, which
    # was once the limit for the whole request.
    gap_sec = 6.5 / len(chunks)
    with socket.create_connection(("127.0.0.1", server.port)) as peer:
      peer.settimeout(30.0)
      start = time.monotonic()
      for chunk in chunks:
        peer.sendall(chunk)
        time.sleep(gap_sec)
      peer.sendall(b"\n")
      self.assertGreater(time.monotonic() - start, 6.0)
      answer = json.loads(peer.makefile("rb").readline())
    self.assertEqual(answer, {"ok": True, "values": [7]})

  def test_a_peer_that_does_not_read_its_answer_is_dropped(self):
    self.enter_context(
        mock.patch.object(multihost_lib, "_WRITE_TIMEOUT_SEC", 1.0)
    )
    server = multihost_lib.ControlServer(1, bind_host="127.0.0.1")
    server.start()
    self.addCleanup(server.close)
    # The answer holds the 8 MB value, far more than the small receive
    # buffer of this peer, which never reads.
    peer = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    self.addCleanup(peer.close)
    peer.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    peer.connect(("127.0.0.1", server.port))
    request = {"key": "k", "rank": 0, "value": "x" * (8 << 20)}
    peer.sendall(json.dumps({**request, "timeout_sec": 1.0}).encode() + b"\n")
    self._wait_for_in_flight(server, 0, 20.0)

  def test_read_line_bounds_the_whole_line(self):
    left, right = socket.socketpair()
    self.addCleanup(left.close)
    self.addCleanup(right.close)
    with self.subTest("split line"):
      right.sendall(b'{"a":')
      right.sendall(b" 1}\nignored")
      self.assertEqual(
          multihost_lib._read_line(left, time.monotonic() + 5.0, 100),
          b'{"a": 1}\n',
      )
    with self.subTest("too long"):
      right.sendall(b"y" * 20)
      self.assertLen(
          multihost_lib._read_line(left, time.monotonic() + 5.0, 10), 11
      )
    with self.subTest("deadline"):
      with self.assertRaisesRegex(TimeoutError, "timed out|deadline"):
        multihost_lib._read_line(left, time.monotonic() + 0.2, 100)
    with self.subTest("idle"):
      right.sendall(b"part")
      start = time.monotonic()
      with self.assertRaisesRegex(TimeoutError, "timed out|deadline"):
        multihost_lib._read_line(
            left, time.monotonic() + 30.0, 100, idle_timeout_sec=0.2
        )
      self.assertLess(time.monotonic() - start, 5.0)
    with self.subTest("closed"):
      right.sendall(b"partial")
      right.close()
      self.assertEqual(
          multihost_lib._read_line(left, time.monotonic() + 5.0, 100),
          b"partial",
      )

  def test_a_stale_unix_socket_is_replaced_and_a_live_one_is_kept(self):
    path = os.path.join(_short_dir(self), "c.sock")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
      stale.bind(path)  # The file stays after the socket closes.
    server = multihost_lib.ControlServer(1, port=7, unix_path=path)
    server.start()
    self.assertEqual(server.port, 7)
    self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
    client = multihost_lib.ControlClient("", 7, 0, 1, unix_path=path)
    self.assertEqual(client.gather("k", "v", 10.0), ["v"])
    with self.assertRaisesRegex(OSError, "another service answers"):
      multihost_lib.ControlServer(1, unix_path=path)
    server.close()
    self.assertFalse(os.path.exists(path))

  def test_a_file_that_is_not_a_socket_is_kept(self):
    path = os.path.join(_short_dir(self), "c.sock")
    with open(path, "w") as f:
      f.write("data")
    with self.assertRaisesRegex(OSError, "not a socket"):
      multihost_lib.ControlServer(1, unix_path=path)
    self.assertTrue(os.path.exists(path))

  def test_the_token_is_compared_in_constant_time(self):
    server = multihost_lib.ControlServer(1, bind_host="127.0.0.1", token="s3")
    self.addCleanup(server.close)
    request = {"key": "x", "rank": 0, "value": 1, "timeout_sec": 1.0}
    with mock.patch.object(
        hmac, "compare_digest", autospec=True, wraps=hmac.compare_digest
    ) as compare:
      self.assertEqual(
          server.serve({**request, "token": "s4"}),
          {"ok": False, "error": "wrong token"},
      )
      compare.assert_called_once_with(b"s4", b"s3")
      # A token that is not text is refused without a comparison.
      compare.reset_mock()
      self.assertEqual(
          server.serve({**request, "token": ["s3"]}),
          {"ok": False, "error": "wrong token"},
      )
      compare.assert_not_called()

  def test_a_rank_that_times_out_fails_the_gather_for_late_ranks(self):
    # Rank 0 gives up first. Rank 2 then arrives while rank 1 still waits.
    # Neither may see the gather succeed, since rank 0 already reported a
    # failure.
    results = {}

    def run(rank, timeout_sec):
      try:
        results[rank] = self._client(rank).gather("split", rank, timeout_sec)
      except multihost_lib.MultihostError as e:
        results[rank] = e

    early = threading.Thread(target=run, args=(0, 0.3))
    patient = threading.Thread(target=run, args=(1, 10.0))
    early.start()
    patient.start()
    early.join()
    run(2, 10.0)
    patient.join()
    for rank in range(3):
      self.assertIsInstance(results[rank], multihost_lib.ControlTimeoutError)
      self.assertEqual(results[rank].missing, (2,), f"rank {rank}")

  def test_a_rank_that_comes_after_the_coordinator_closed_fails_at_once(self):
    # Three hosts: rank 1 fails and stops the run, rank 0 stops and closes the
    # service, and only then does rank 2 reach its next rendezvous.
    for transport in ("tcp", "unix"):
      with self.subTest(transport=transport):
        if transport == "tcp":
          server = self.server
          clients = [self._client(rank) for rank in range(3)]
        else:
          path = os.path.join(_short_dir(self), "c.sock")
          server = multihost_lib.ControlServer(3, unix_path=path)
          server.start()
          self.addCleanup(server.close)
          clients = [
              multihost_lib.ControlClient("", 0, rank, 3, unix_path=path)
              for rank in range(3)
          ]
        # Every rank reaches the service once.
        started = {}

        def start(client, started):
          started[client.rank] = client.gather("start", client.rank, 30.0)

        threads = [
            threading.Thread(target=start, args=(client, started))
            for client in clients
        ]
        for thread in threads:
          thread.start()
        for thread in threads:
          thread.join()
        self.assertEqual(started, {r: [0, 1, 2] for r in range(3)})
        self.assertTrue(clients[1].abort("the device crashed"))
        with self.assertRaisesRegex(
            multihost_lib.RunAbortedError, "the device crashed"
        ):
          clients[0].gather("next", 0, 30.0)
        server.close()
        start_time = time.monotonic()
        with self.assertRaisesRegex(multihost_lib.MultihostError, "is gone"):
          clients[2].gather("next", 2, 15.0)
        # Far below the 15 seconds that rank 2 would wait without the check.
        self.assertLess(time.monotonic() - start_time, 5.0)

  def test_a_client_that_never_reached_the_service_keeps_trying(self):
    # At start-up a refused connection means that rank 0 is not up yet.
    client = multihost_lib.ControlClient("127.0.0.1", _free_port(), 1, 2)
    with self.assertRaisesRegex(
        multihost_lib.ControlTimeoutError, "cannot reach the coordinator"
    ):
      client.gather("k", 1, 1.0)

  def test_an_abort_stops_the_waiting_ranks_at_once(self):
    results = {}

    def wait(rank):
      try:
        results[rank] = self._client(rank).gather("long", rank, 60.0)
      except multihost_lib.MultihostError as e:
        results[rank] = e

    waiting = [threading.Thread(target=wait, args=(rank,)) for rank in (0, 1)]
    start = time.monotonic()
    for thread in waiting:
      thread.start()
    deadline = time.monotonic() + 10.0
    while self.server._in_flight < 2 and time.monotonic() < deadline:
      time.sleep(0.01)
    self.assertTrue(self._client(2).abort("the device crashed"))
    for thread in waiting:
      thread.join()
    # Far below the 60 seconds that the ranks would wait without the abort.
    self.assertLess(time.monotonic() - start, 20.0)
    for rank in (0, 1):
      self.assertIsInstance(results[rank], multihost_lib.RunAbortedError)
      self.assertEqual(results[rank].rank, 2)
      self.assertIn("the device crashed", str(results[rank]))
    # A later rendezvous fails at once too.
    with self.assertRaisesRegex(multihost_lib.RunAbortedError, "rank 2"):
      self._client(0).gather("later", 0, 60.0)

  def test_the_first_abort_is_kept_and_its_reason_is_cut(self):
    server = multihost_lib.ControlServer(2, bind_host="127.0.0.1")
    self.addCleanup(server.close)
    abort = {"op": "abort", "rank": 1, "reason": "x" * 5000}
    self.assertEqual(server.serve(abort), {"ok": True})
    self.assertEqual(
        server.serve({**abort, "rank": 0, "reason": "later"}), {"ok": True}
    )
    answer = server.serve(
        {"key": "k", "rank": 0, "value": 1, "timeout_sec": 1.0}
    )
    self.assertFalse(answer["ok"])
    self.assertEqual(answer["aborted_by"], 1)
    self.assertNotIn("later", answer["error"])
    self.assertLess(len(answer["error"]), 1100)

  def test_an_abort_needs_the_token_and_a_valid_rank(self):
    server = multihost_lib.ControlServer(1, bind_host="127.0.0.1", token="s3")
    self.addCleanup(server.close)
    for request, error in (
        ({"rank": 0, "token": "bad"}, "wrong token"),
        ({"rank": 5, "token": "s3"}, "an abort needs a rank"),
        ({"rank": True, "token": "s3"}, "an abort needs a rank"),
    ):
      with self.subTest(request=request):
        answer = server.serve({"op": "abort", "reason": "r", **request})
        self.assertFalse(answer["ok"])
        self.assertIn(error, answer["error"])
    # No abort was recorded, so a gather still completes.
    self.assertEqual(
        server.serve(
            {"key": "k", "rank": 0, "value": 7, "timeout_sec": 1.0,
             "token": "s3"}
        ),
        {"ok": True, "values": [7]},
    )  # pyformat: disable

  def test_an_unparsed_host_list_entry_fails_at_once(self):
    # On a Cloud TPU VM slice, an endpoint entry that was not parsed made the
    # other hosts wait for the whole rendezvous timeout.
    client = multihost_lib.ControlClient(
        "unknown:unknown:10.0.1.10", 8483, 1, 4
    )
    self.enter_context(
        mock.patch.object(
            multihost_lib.socket,
            "create_connection",
            autospec=True,
            side_effect=socket.gaierror(-2, "Name or service not known"),
        )
    )
    start = time.monotonic()
    with self.assertRaisesRegex(
        multihost_lib.MultihostError,
        "cannot resolve the coordinator host 'unknown:unknown:10.0.1.10'",
    ):
      client.barrier("xloop/barrier/join", 30.0)
    self.assertLess(time.monotonic() - start, 5.0)

  def test_a_host_name_that_resolves_late_is_retried(self):
    # The DNS name of a headless service can resolve only once its pod runs.
    client = multihost_lib.ControlClient("w-0.svc", 8483, 1, 4)
    self.enter_context(
        mock.patch.object(multihost_lib, "_CONNECT_RETRY_SEC", 0.01)
    )
    connect = self.enter_context(
        mock.patch.object(
            multihost_lib.socket,
            "create_connection",
            autospec=True,
            side_effect=socket.gaierror(-2, "Name or service not known"),
        )
    )
    with self.assertRaisesRegex(
        multihost_lib.ControlTimeoutError,
        "within 0.3s: .*Name or service not known.*TPU_WORKER_HOSTNAMES",
    ):
      client.barrier("xloop/barrier/join", 0.3)
    self.assertGreater(connect.call_count, 2)

  def test_the_join_waits_as_long_as_the_first_lease(self):
    self.assertEqual(multihost_lib.join_timeout_sec(1800.0), 1830.0)
    self.assertEqual(multihost_lib.join_timeout_sec(10.0), 600.0)

  def test_an_abort_without_a_coordinator_only_logs(self):
    client = multihost_lib.ControlClient("127.0.0.1", _free_port(), 1, 2)
    with self.assertLogs(level="WARNING") as logs:
      self.assertFalse(client.abort("stopping"))
    self.assertIn("cannot tell the other hosts to stop", logs.output[0])

  def _raw_request(
      self, server: multihost_lib.ControlServer, payload: bytes
  ) -> dict[str, Any]:
    """Sends one raw line to a service and returns its parsed answer."""
    with socket.create_connection(("127.0.0.1", server.port), 5.0) as conn:
      conn.sendall(payload + b"\n")
      with conn.makefile("rb") as reader:
        line = reader.readline()
    self.assertTrue(line, "the service sent no answer")
    return json.loads(line)

  def test_a_bad_timeout_gets_an_error_and_the_service_keeps_serving(self):
    server = multihost_lib.ControlServer(2, bind_host="127.0.0.1")
    server.start()
    self.addCleanup(server.close)
    for timeout in ('"soon"', "-1", "NaN", "Infinity", "true", "null"):
      with self.subTest(timeout=timeout):
        answer = self._raw_request(
            server,
            b'{"key": "k", "rank": 0, "value": 1, "timeout_sec": '
            + timeout.encode()
            + b"}",
        )
        self.assertFalse(answer["ok"])
        self.assertIn("timeout_sec", answer["error"])
    for payload in (b"[1, 2]", b'"text"', b"\xff\xfe"):
      with self.subTest(payload=payload):
        answer = self._raw_request(server, payload)
        self.assertEqual(answer, {"ok": False, "error": "malformed request"})
    results = {}

    def run(rank):
      client = multihost_lib.ControlClient("127.0.0.1", server.port, rank, 2)
      results[rank] = client.gather("after", rank, 10.0)

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(2)]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()
    self.assertEqual(results, {0: [0, 1], 1: [0, 1]})

  def test_a_later_post_cannot_replace_a_rank_value(self):
    server = multihost_lib.ControlServer(2, bind_host="127.0.0.1")
    self.addCleanup(server.close)
    first = {}

    def post_first():
      first.update(
          server.serve(
              {"key": "agree", "rank": 0, "value": "real", "timeout_sec": 10}
          )
      )

    thread = threading.Thread(target=post_first)
    thread.start()
    deadline = time.monotonic() + 10.0
    # pylint: disable-next=protected-access
    while "agree" not in server._gathers and time.monotonic() < deadline:
      time.sleep(0.01)
    forged = server.serve(
        {"key": "agree", "rank": 0, "value": "forged", "timeout_sec": 10}
    )
    self.assertFalse(forged["ok"])
    self.assertIn("already posted another value", forged["error"])
    last = server.serve(
        {"key": "agree", "rank": 1, "value": "one", "timeout_sec": 10}
    )
    thread.join()
    self.assertEqual(last, {"ok": True, "values": ["real", "one"]})
    self.assertEqual(first, last)

  def test_finished_gathers_are_forgotten_past_a_bound(self):
    self.enter_context(
        mock.patch.object(multihost_lib, "_FINISHED_GATHERS_KEPT", 2)
    )
    server = multihost_lib.ControlServer(1, bind_host="127.0.0.1")
    server.start()
    self.addCleanup(server.close)
    client = multihost_lib.ControlClient("127.0.0.1", server.port, 0, 1)
    for index in range(5):
      self.assertEqual(client.gather(f"k{index}", index, 5.0), [index])
    # pylint: disable=protected-access
    self.assertEmpty(server._gathers)
    self.assertEqual(list(server._finished), ["k3", "k4"])
    # pylint: enable=protected-access
    # A request sent again after its gather finished gets the same answer.
    self.assertEqual(client.gather("k4", "again", 5.0), [4])


class _ReusingSocket:
  """A socket whose system hands out the lowest port that no socket holds.

  Real systems may give a port again as soon as its probe socket closes. This
  stand-in always does, so a test can show that a picker keeps probes open.
  """

  held: set[int] = set()

  def __init__(self, *args: Any) -> None:
    del args  # Unused.
    self._port = 0

  def bind(self, address: tuple[str, int]) -> None:
    del address  # Unused.
    self._port = min(set(range(40000, 40100)) - _ReusingSocket.held)
    _ReusingSocket.held.add(self._port)

  def setsockopt(self, *args: Any) -> None:
    del args  # Unused.

  def getsockname(self) -> tuple[str, int]:
    return ("0.0.0.0", self._port)

  def close(self) -> None:
    _ReusingSocket.held.discard(self._port)

  def __enter__(self) -> "_ReusingSocket":
    return self

  def __exit__(self, *args: Any) -> None:
    self.close()


class PortTest(absltest.TestCase):

  def test_free_ports_are_distinct_even_if_the_system_reuses_ports(self):
    _ReusingSocket.held = set()
    with mock.patch.object(multihost_lib.socket, "socket", _ReusingSocket):
      ports = multihost_lib.pick_free_ports(5)
      single = multihost_lib.pick_free_port()
    self.assertEqual(ports, [40000, 40001, 40002, 40003, 40004])
    self.assertEqual(single, 40000)

  def test_free_ports_are_distinct_on_this_host(self):
    ports = multihost_lib.pick_free_ports(16)
    self.assertLen(set(ports), 16)
    self.assertGreater(multihost_lib.pick_free_port(), 0)

  def test_free_ports_fall_back_to_ipv4(self):
    real_socket = socket.socket

    def ipv4_only(family, *args):
      if family == socket.AF_INET6:
        raise OSError(errno.EAFNOSUPPORT, "no IPv6")
      return real_socket(family, *args)

    with mock.patch.object(
        multihost_lib.socket, "has_ipv6", True
    ), mock.patch.object(multihost_lib.socket, "socket", ipv4_only):
      ports = multihost_lib.pick_free_ports(4)
    self.assertLen(set(ports), 4)


def _ipv6_loopback_works() -> bool:
  """Whether this host can bind the IPv6 loopback address."""
  if not socket.has_ipv6:
    return False
  try:
    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
      probe.bind(("::1", 0))
  except OSError:
    return False
  return True


class AddressFamilyTest(absltest.TestCase):
  """The rendezvous service and the route probe work over IPv6 too."""

  def _session(self, cluster, bind_host):
    session = multihost_lib.MultihostSession(
        cluster, 0, self.create_tempdir().full_path, bind_host=bind_host
    )
    self.addCleanup(session.close)
    return session

  def test_service_binds_the_ipv6_loopback(self):
    if not _ipv6_loopback_works():
      self.skipTest("this host has no IPv6 loopback")
    server = multihost_lib.ControlServer(2, bind_host="::1")
    server.start()
    self.addCleanup(server.close)
    self.assertEqual(server.local_host, "::1")
    answers = {}

    def post(rank):
      client = multihost_lib.ControlClient("::1", server.port, rank, 2)
      answers[rank] = client.gather("key", rank * 10, 10.0)

    threads = [threading.Thread(target=post, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join(30)
    self.assertEqual(answers, {0: [0, 10], 1: [0, 10]})

  def test_rank_0_reaches_its_ipv6_loopback_service(self):
    if not _ipv6_loopback_works():
      self.skipTest("this host has no IPv6 loopback")
    session = self._session(multihost_lib.Cluster(0, 1, "::1"), "::1")
    self.assertEqual(session.client.host, "::1")
    self.assertEqual(session.client.gather("key", 7, 10.0), [7])

  def test_falls_back_to_ipv4_when_the_ipv6_bind_fails(self):
    real_server = multihost_lib._ThreadingControlServer
    families = []

    def ipv4_only(address, family, dual_stack):
      families.append(family)
      if family == socket.AF_INET6:
        raise OSError(errno.EAFNOSUPPORT, "no IPv6")
      return real_server(address, family, dual_stack)

    with mock.patch.object(
        multihost_lib.socket, "has_ipv6", True
    ), mock.patch.object(
        multihost_lib, "_ThreadingControlServer", side_effect=ipv4_only
    ):
      session = self._session(multihost_lib.Cluster(0, 1, "127.0.0.1"), "")
    self.assertEqual(families, [socket.AF_INET6, socket.AF_INET])
    self.assertEqual(session.client.host, "127.0.0.1")
    self.assertEqual(session.client.gather("key", 7, 10.0), [7])

  def test_port_in_use_is_not_retried_in_ipv4(self):
    families = []

    def port_in_use(address, family, dual_stack):
      del address, dual_stack  # Unused.
      families.append(family)
      raise OSError(errno.EADDRINUSE, "in use")

    with mock.patch.object(
        multihost_lib.socket, "has_ipv6", True
    ), mock.patch.object(
        multihost_lib, "_ThreadingControlServer", side_effect=port_in_use
    ):
      with self.assertRaises(OSError):
        multihost_lib.ControlServer(1, port=9, bind_host="")
    self.assertEqual(families, [socket.AF_INET6])

  def test_loopback_bind_host_follows_the_coordinator_family(self):
    self.assertEqual(multihost_lib._loopback_bind_host("::1"), "::1")
    self.assertEqual(multihost_lib._loopback_bind_host("[::1]"), "::1")
    self.assertEqual(
        multihost_lib._loopback_bind_host("127.0.0.1"), "127.0.0.1"
    )
    self.assertEqual(
        multihost_lib._loopback_bind_host("localhost"), "127.0.0.1"
    )

  def test_own_address_probes_in_the_family_of_the_coordinator(self):
    route = (
        socket.AF_INET6,
        socket.SOCK_DGRAM,
        17,
        "",
        ("2001:db8::1", 9000, 0, 0),
    )

    class _Probe:

      def __init__(self, family, *args):
        del args  # Unused.
        if family != socket.AF_INET6:
          raise OSError(errno.EAFNOSUPPORT, "IPv4 cannot reach the coordinator")

      def connect(self, address):
        del address  # Unused.

      def getsockname(self):
        return ("2001:db8::2", 5555, 0, 0)

      def __enter__(self):
        return self

      def __exit__(self, *args):
        del args  # Unused.

    with mock.patch.object(
        multihost_lib.socket, "getaddrinfo", return_value=[route]
    ), mock.patch.object(multihost_lib.socket, "socket", _Probe):
      address = multihost_lib._own_address(
          multihost_lib.Cluster(1, 2, "2001:db8::1")
      )
    self.assertEqual(address, "2001:db8::2")

  def test_own_address_prefers_an_ipv4_route(self):
    routes = [
        (
            socket.AF_INET6,
            socket.SOCK_DGRAM,
            17,
            "",
            ("2001:db8::1", 9000, 0, 0),
        ),
        (socket.AF_INET, socket.SOCK_DGRAM, 17, "", ("10.0.0.1", 9000)),
    ]

    class _Probe:

      def __init__(self, family, *args):
        del args  # Unused.
        self._family = family

      def connect(self, address):
        del address  # Unused.

      def getsockname(self):
        if self._family == socket.AF_INET:
          return ("10.0.0.2", 5555)
        return ("2001:db8::2", 5555, 0, 0)

      def __enter__(self):
        return self

      def __exit__(self, *args):
        del args  # Unused.

    with mock.patch.object(
        multihost_lib.socket, "getaddrinfo", return_value=routes
    ), mock.patch.object(multihost_lib.socket, "socket", _Probe):
      address = multihost_lib._own_address(
          multihost_lib.Cluster(1, 2, "coordinator")
      )
    self.assertEqual(address, "10.0.0.2")


class GroupLeaseTest(absltest.TestCase):

  def _run(self, busy_ranks=(), absent_ranks=(), world=3):
    server = multihost_lib.ControlServer(world, bind_host="127.0.0.1")
    server.start()
    self.addCleanup(server.close)
    leases = {rank: _FakeLease() for rank in range(world)}
    outcomes = {}

    def run(rank):
      client = multihost_lib.ControlClient(
          "127.0.0.1", server.port, rank, world
      )

      def acquire(timeout_sec):
        del timeout_sec
        if rank in busy_ranks:
          raise _BusyError("all chips are in use")
        return leases[rank]

      try:
        with multihost_lib.group_lease(
            client,
            acquire,
            0.2,
            busy_errors=(_BusyError,),
            report_margin_sec=0.5,
        ) as lease:
          self.assertIs(lease, leases[rank])
          outcomes[rank] = ("ran", leases[rank].released)
      except multihost_lib.GroupBusyError as e:
        outcomes[rank] = ("busy", e)

    threads = [
        threading.Thread(target=run, args=(rank,))
        for rank in range(world)
        if rank not in absent_ranks
    ]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()
    return leases, outcomes

  def test_every_host_runs_when_every_host_leases(self):
    leases, outcomes = self._run()
    self.assertEqual(outcomes, {r: ("ran", False) for r in range(3)})
    self.assertTrue(all(lease.released for lease in leases.values()))

  def test_one_busy_host_makes_every_host_busy(self):
    leases, outcomes = self._run(busy_ranks=(1,))
    for rank in range(3):
      kind, error = outcomes[rank]
      self.assertEqual(kind, "busy")
      self.assertEqual(error.busy_ranks, (1,))
    self.assertTrue(leases[0].released)
    self.assertTrue(leases[2].released)

  def test_a_host_that_never_reports_makes_every_host_busy(self):
    leases, outcomes = self._run(absent_ranks=(2,))
    for rank in (0, 1):
      kind, error = outcomes[rank]
      self.assertEqual(kind, "busy")
      self.assertEqual(error.missing_ranks, (2,))
      self.assertTrue(leases[rank].released)
    self.assertIn("missing_ranks", outcomes[0][1].to_dict())

  def test_a_failing_acquire_tells_the_other_hosts_at_once(self):
    world = 3
    server = multihost_lib.ControlServer(world, bind_host="127.0.0.1")
    server.start()
    self.addCleanup(server.close)
    leases = {rank: _FakeLease() for rank in range(world)}
    outcomes = {}

    def run(rank):
      client = multihost_lib.ControlClient(
          "127.0.0.1", server.port, rank, world
      )

      def acquire(timeout_sec):
        del timeout_sec
        if rank == 1:
          raise RuntimeError("the chip driver is broken")
        return leases[rank]

      try:
        with multihost_lib.group_lease(
            client,
            acquire,
            0.2,
            busy_errors=(_BusyError,),
            report_margin_sec=20.0,
        ):
          outcomes[rank] = "ran"
      except (multihost_lib.GroupBusyError, RuntimeError) as e:
        outcomes[rank] = e

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    started = time.monotonic()
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()
    # The other hosts learn of the error at once, not after the 20 s margin.
    self.assertLess(time.monotonic() - started, 10.0)
    self.assertIsInstance(outcomes[1], RuntimeError)
    for rank in (0, 2):
      self.assertIsInstance(outcomes[rank], multihost_lib.GroupBusyError)
      self.assertEqual(outcomes[rank].busy_ranks, (1,))
      self.assertIn("the chip driver is broken", str(outcomes[rank]))
      self.assertTrue(leases[rank].released)


class EnvTest(parameterized.TestCase):

  def test_lease_env_keeps_selection_and_drops_single_box_keys(self):
    selection = {
        "TPU_VISIBLE_DEVICE_PATHS": "/dev/vfio/0,/dev/vfio/1",
        "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
        "TPU_VISIBLE_CHIPS": None,
    }
    single_box = {
        "TPU_PROCESS_BOUNDS": "1,1,1",
        "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,2,1",
        "TPU_HOST_BOUNDS": "1,1,1",
        "TPU_WORKER_ID": "0",
        "TPU_WORKER_HOSTNAMES": "localhost",
        "TPU_SKIP_MDS_QUERY": "true",
        "MEGASCALE_NUM_SLICES": None,
    }
    self.assertEqual(
        multihost_lib.multihost_lease_env(selection | single_box), selection
    )

  @parameterized.named_parameters(
      ("no_mesh_v6e", 1, 1, 4, False, 1, 1),
      ("whole_host_v6e4", 4, 1, 4, False, 1, 4),
      ("two_core_chip_tpu7x", 2, 2, 4, False, 1, 1),
      ("whole_host_tpu7x", 8, 2, 4, False, 1, 4),
      ("multihost_all_chips", 16, 1, 4, True, 4, 4),
      ("multihost_no_mesh", 1, 1, 4, True, 4, 4),
  )
  def test_chips_to_lease(
      self, devices, per_chip, local, multihost, hosts, expected
  ):
    self.assertEqual(
        multihost_lib.chips_to_lease(
            devices, per_chip, local, multihost, hosts
        ),
        expected,
    )

  @parameterized.named_parameters(
      ("too_many_chips", 8, 1, 4, False, 1, "has 4"),
      ("half_a_chip", 3, 2, 4, False, 1, "whole"),
      ("sub_host_v6e", 2, 1, 4, False, 1, "leases the whole host"),
      ("sub_host_v6e8", 4, 1, 8, False, 1, "has 8"),
      ("multihost_subset", 8, 1, 4, True, 4, "every device"),
  )
  def test_chips_to_lease_rejects(
      self, devices, per_chip, local, multihost, hosts, message
  ):
    with self.assertRaisesRegex(ValueError, message):
      multihost_lib.chips_to_lease(devices, per_chip, local, multihost, hosts)

  def test_sub_host_leases_need_an_opt_in(self):
    self.assertEqual(
        multihost_lib.chips_to_lease(4, 1, 8, False, allow_sub_host=True), 4
    )

  def test_whole_host_env_leaves_bounds_to_the_platform(self):
    lease_env = {
        "TPU_VISIBLE_DEVICE_PATHS": "/dev/vfio/0,/dev/vfio/1",
        "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
        "TPU_PROCESS_BOUNDS": "1,1,1",
        "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,2,1",
        "TPU_HOST_BOUNDS": "1,1,1",
        "TPU_WORKER_ID": "0",
    }
    env = multihost_lib.whole_host_lease_env(lease_env)
    self.assertNotIn("TPU_PROCESS_BOUNDS", env)
    self.assertNotIn("TPU_CHIPS_PER_PROCESS_BOUNDS", env)
    self.assertEqual(env["TPU_HOST_BOUNDS"], "1,1,1")
    self.assertEqual(env["TPU_VISIBLE_DEVICE_PATHS"], "/dev/vfio/0,/dev/vfio/1")

  def test_mesh_device_count(self):
    spec = xloop_item_pb2.MeshSpec()
    spec.axes.add(name="data", size=4, dcn_size=2)
    spec.axes.add(name="model", size=2)
    self.assertEqual(multihost_lib.mesh_device_count(spec), 8)
    self.assertEqual(multihost_lib.mesh_device_count(None), 1)

  def test_torch_env_on_one_host(self):
    envs = multihost_lib.torch_launch_env(
        None,
        2,
        29501,
        slicebuilder_ports=(9001, 9002),
        topology="1,2,1",
        visible_devices=("2", "3"),
    )
    self.assertLen(envs, 2)
    self.assertEqual(envs[1]["WORLD_SIZE"], "2")
    self.assertEqual(envs[1]["RANK"], "1")
    self.assertEqual(envs[1]["LOCAL_RANK"], "1")
    self.assertEqual(envs[1]["NNODES"], "1")
    self.assertEqual(envs[1]["MASTER_ADDR"], "localhost")
    self.assertEqual(
        envs[0]["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
        "localhost:9001,localhost:9002",
    )
    self.assertEqual(envs[0]["TORCH_TPU_TOPOLOGY"], "1,2,1")
    self.assertEqual(envs[1]["TPU_VISIBLE_DEVICES"], "3")
    # A path pin would outrank the per-rank index in libtpu.
    self.assertIsNone(envs[1]["TPU_VISIBLE_DEVICE_PATHS"])
    self.assertIsNone(envs[1]["TPU_VISIBLE_CHIPS"])

  def test_torch_env_needs_one_device_per_rank(self):
    with self.assertRaisesRegex(ValueError, "visible devices"):
      multihost_lib.torch_launch_env(
          None, 2, 1, slicebuilder_ports=(1, 2), visible_devices=("0",)
      )

  def test_torch_env_on_several_hosts(self):
    cluster = multihost_lib.Cluster(
        process_id=1,
        num_processes=2,
        coordinator_host="h0",
        hostnames=("h0", "h1"),
    )
    envs = multihost_lib.torch_launch_env(cluster, 4, 29600, topology="2,4,1")
    self.assertEqual(envs[2]["WORLD_SIZE"], "8")
    self.assertEqual(envs[2]["RANK"], "6")
    self.assertEqual(envs[2]["NODE_RANK"], "1")
    self.assertEqual(envs[2]["NNODES"], "2")
    self.assertEqual(envs[2]["MASTER_ADDR"], "h0")
    self.assertEqual(envs[2]["MASTER_PORT"], "29600")
    self.assertEqual(
        envs[0]["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
        "h0:8070,h0:8071,h0:8072,h0:8073,h1:8070,h1:8071,h1:8072,h1:8073",
    )

  def test_torch_env_needs_a_port_per_rank_on_one_host(self):
    with self.assertRaisesRegex(ValueError, "slice-builder"):
      multihost_lib.torch_launch_env(None, 2, 1, slicebuilder_ports=(1,))

  def test_torch_env_on_several_hosts_without_a_host_list(self):
    # Explicit --coordinator_address, --process_id and --num_processes give
    # a cluster without host names.
    cluster = multihost_lib.Cluster(
        process_id=1, num_processes=2, coordinator_host="10.0.0.1"
    )
    envs = multihost_lib.torch_launch_env(
        cluster, 2, 29600, host_addresses=("10.0.0.1", "10.0.0.2")
    )
    for env in envs:
      self.assertEqual(
          env["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
          "10.0.0.1:8070,10.0.0.1:8071,10.0.0.2:8070,10.0.0.2:8071",
      )
    self.assertEqual(envs[1]["RANK"], "3")

  def test_torch_env_on_several_hosts_needs_every_host_address(self):
    cluster = multihost_lib.Cluster(
        process_id=0, num_processes=2, coordinator_host="10.0.0.1"
    )
    with self.assertRaisesRegex(ValueError, "2 hosts need 2 host addresses"):
      multihost_lib.torch_launch_env(cluster, 2, 29600)


def _no_launcher(environ: Mapping[str, str]) -> str | None:
  del environ  # Unused.
  raise AssertionError("torch_tpu must not be asked")


class TorchTopologyTest(absltest.TestCase):

  def test_an_explicit_topology_wins(self):
    self.assertEqual(
        multihost_lib.torch_topology(
            {"TORCH_TPU_TOPOLOGY": "4,4,1"},
            8,
            num_hosts=2,
            metadata=_metadata({"tpu-env": "TOPOLOGY: '2x4'"}),
            launcher=_no_launcher,
        ),
        ("4,4,1", "environment"),
    )

  def test_several_hosts_use_the_slice_topology_from_tpu_env(self):
    tpu_env = (
        "TOPOLOGY: '4x4'\nHOST_BOUNDS: '2,2,1'\n"
        "CHIPS_PER_HOST_BOUNDS: '2,2,1'\n"
    )
    self.assertEqual(
        multihost_lib.torch_topology(
            {},
            4,
            num_hosts=4,
            metadata=_metadata({"tpu-env": tpu_env}),
            launcher=_no_launcher,
        ),
        ("4,4,1", "slice topology"),
    )

  def test_several_hosts_of_dual_device_chips_add_the_device_count(self):
    self.assertEqual(
        multihost_lib.torch_topology(
            {"TPU_TOPOLOGY": "2x2x4"},
            8,
            num_hosts=4,
            devices_per_chip=2,
            metadata=_metadata({}),
            launcher=_no_launcher,
        ),
        ("2,2,4,2", "slice topology"),
    )

  def test_several_hosts_fall_back_to_host_bounds(self):
    self.assertEqual(
        multihost_lib.torch_topology(
            {"TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1", "TPU_HOST_BOUNDS": "2,2,1"},
            4,
            num_hosts=4,
            metadata=_metadata({}),
            launcher=_no_launcher,
        ),
        ("4,4,1", "host bounds"),
    )

  def test_several_slices_use_the_host_bounds_of_one_slice(self):
    # 2 slices of 4 hosts: the host bounds describe one slice of 4 hosts.
    self.assertEqual(
        multihost_lib.torch_topology(
            {"TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1", "TPU_HOST_BOUNDS": "2,2,1"},
            4,
            num_hosts=8,
            num_slices=2,
            metadata=_metadata({}),
            launcher=_no_launcher,
        ),
        ("4,4,1", "host bounds"),
    )

  def test_several_slices_exchange_host_addresses(self):
    # The platform lists the 2 hosts of this slice, of 4 hosts in all.
    session = multihost_lib.MultihostSession.__new__(
        multihost_lib.MultihostSession
    )
    session.cluster = multihost_lib.Cluster(
        1, 4, "h0", hostnames=("h0", "h1"), num_slices=2
    )
    session._host_addresses = None
    gathered = ["10.0.0.1", "10.0.0.2", "10.0.1.1", "10.0.1.2"]
    with mock.patch.object(
        session, "allgather", autospec=True, return_value=gathered
    ) as allgather, mock.patch.object(
        multihost_lib, "_own_address", autospec=True, return_value="10.0.0.2"
    ):
      self.assertEqual(session._torch_host_addresses(5.0), tuple(gathered))
    allgather.assert_called_once()
    # One slice whose list names every host needs no exchange.
    session.cluster = multihost_lib.Cluster(1, 2, "h0", hostnames=("h0", "h1"))
    session._host_addresses = None
    self.assertEqual(session._torch_host_addresses(5.0), ())

  def test_several_hosts_without_a_slice_shape_give_nothing(self):
    self.assertEqual(
        multihost_lib.torch_topology(
            {}, 4, num_hosts=4, metadata=_metadata({}), launcher=_no_launcher
        ),
        ("", ""),
    )

  def test_one_host_asks_torch_tpu(self):
    seen = []

    def launcher(environ: Mapping[str, str]) -> str | None:
      seen.append(dict(environ))
      return (
          'TORCH_TPU_TOPOLOGY="2,4,1"\n'
          'TORCH_TPU_SLICEBUILDER_ADDRESSES="localhost:1"\nWORLD_SIZE=8\n'
      )

    self.assertEqual(
        multihost_lib.torch_topology({"A": "b"}, 8, launcher=launcher),
        ("2,4,1", "torch_tpu launcher"),
    )
    self.assertEqual(seen, [{"A": "b"}])

  def test_one_host_falls_back_to_the_chip_layout(self):
    self.assertEqual(
        multihost_lib.torch_topology({}, 8, launcher=lambda environ: None),
        ("2,4,1", "host chip layout"),
    )
    self.assertEqual(
        multihost_lib.torch_topology(
            {}, 8, devices_per_chip=2, launcher=lambda environ: None
        ),
        ("2,2,1,2", "host chip layout"),
    )

  def _fake_python(self, body: str) -> str:
    """Writes a stand-in for `python` that answers `-m torch.tpu.distributed`."""
    script = self.create_tempfile(
        "python",
        "#!/bin/sh\n"
        '[ "$1" = "-m" ] && [ "$2" = "torch.tpu.distributed" ] || exit 9\n'
        + body,
    )
    os.chmod(script.full_path, 0o755)
    return script.full_path

  def test_the_launcher_runs_torch_tpus_module_in_a_child(self):
    python = self._fake_python(
        'echo "TORCH_TPU_TOPOLOGY=\\"$FAKE_SHAPE\\""\necho WORLD_SIZE=4\n'
    )
    environ = {"FAKE_SHAPE": "2,2,1", "PATH": os.environ.get("PATH", "")}
    self.assertEqual(
        multihost_lib.torch_topology(
            environ,
            4,
            launcher=functools.partial(
                multihost_lib.run_torch_launcher, python=python
            ),
        ),
        ("2,2,1", "torch_tpu launcher"),
    )

  def test_a_failing_launcher_gives_none(self):
    python = self._fake_python("exit 3\n")
    self.assertIsNone(multihost_lib.run_torch_launcher({}, python=python))
    self.assertIsNone(
        multihost_lib.run_torch_launcher({}, python=python + ".missing")
    )


class _FakeBlob:
  """A blob of `_FakeBucket` that copies files instead of uploading them."""

  def __init__(self, store: dict[str, bytes], name: str) -> None:
    self._store = store
    self.name = name

  def upload_from_file(self, file_obj: BinaryIO) -> None:
    self._store[self.name] = file_obj.read()

  def upload_from_filename(self, path: str) -> None:
    # Like the client library: opens the path, following a symlink.
    with open(path, "rb") as f:
      self.upload_from_file(f)

  def download_to_filename(self, path: str) -> None:
    with open(path, "wb") as f:
      f.write(self._store[self.name])

  def delete(self) -> None:
    del self._store[self.name]


class _FakeBucket:
  """A bucket that keeps its blobs in a dictionary."""

  def __init__(self, store: dict[str, bytes]) -> None:
    self._store = store

  def blob(self, name: str) -> _FakeBlob:
    return _FakeBlob(self._store, name)


class _FakeStorageClient:
  """Stands in for `google.cloud.storage.Client` with one in-memory store.

  Attributes:
    store: Blob contents keyed by `<bucket>/<name>`, for checks in tests.
  """

  def __init__(self) -> None:
    self.store: dict[str, dict[str, bytes]] = {}

  def bucket(self, name: str) -> _FakeBucket:
    return _FakeBucket(self.store.setdefault(name, {}))

  def list_blobs(self, bucket: str, prefix: str | None) -> list[_FakeBlob]:
    blobs = self.store.get(bucket, {})
    return [
        _FakeBlob(blobs, name)
        for name in blobs
        if name.startswith(prefix or "")
    ]


class StorageTest(absltest.TestCase):

  def test_trace_uri_layout(self):
    self.assertEqual(
        multihost_lib.host_trace_uri("gs://b/x/", "run", "custom", 1, 3),
        "gs://b/x/run/custom/block1/host3",
    )

  def test_shared_path_round_trip(self):
    local = self.create_tempdir()
    local.create_file("plugins/profile/r/h.xplane.pb", content="trace")
    shared = os.path.join(self.create_tempdir().full_path, "a", "b")
    multihost_lib.upload_dir(local.full_path, shared)
    self.assertEqual(multihost_lib.download_dir(shared, "/unused"), shared)
    with open(os.path.join(shared, "plugins/profile/r/h.xplane.pb")) as f:
      self.assertEqual(f.read(), "trace")

  def test_gcs_round_trip(self):
    client = _FakeStorageClient()
    self.enter_context(
        mock.patch.object(
            multihost_lib, "_gcs_client", autospec=True, return_value=client
        )
    )
    local = self.create_tempdir()
    local.create_file("plugins/profile/r/h.xplane.pb", content="trace")
    multihost_lib.upload_dir(local.full_path, "gs://bucket/run/host0/")
    self.assertEqual(
        list(client.store["bucket"]),
        ["run/host0/plugins/profile/r/h.xplane.pb"],
    )
    target = self.create_tempdir().full_path
    self.assertEqual(
        multihost_lib.download_dir("gs://bucket/run/host0", target), target
    )
    with open(os.path.join(target, "plugins/profile/r/h.xplane.pb")) as f:
      self.assertEqual(f.read(), "trace")

  def _fake_gcs(self, names: list[str]) -> _FakeStorageClient:
    client = _FakeStorageClient()
    client.store["bucket"] = {name: b"x" for name in names}
    self.enter_context(
        mock.patch.object(
            multihost_lib, "_gcs_client", autospec=True, return_value=client
        )
    )
    return client

  def test_gcs_directory_markers_are_skipped(self):
    self._fake_gcs(["run/host0/", "run/host0/plugins/", "run/host0/plugins/a"])
    target = self.create_tempdir().full_path
    multihost_lib.download_dir("gs://bucket/run/host0", target)
    self.assertEqual(os.listdir(target), ["plugins"])
    self.assertEqual(os.listdir(os.path.join(target, "plugins")), ["a"])

  def test_gcs_blob_names_that_leave_the_target_are_refused(self):
    client = self._fake_gcs([])
    for name in (
        "run/host0/../escape",
        "run/host0//abs",
        "run/host0/a/../../b",
    ):
      with self.subTest(name=name):
        client.store["bucket"] = {name: b"x"}
        parent = self.create_tempdir().full_path
        target = os.path.join(parent, "target")
        with self.assertRaisesRegex(multihost_lib.MultihostError, "outside"):
          multihost_lib.download_dir("gs://bucket/run/host0", target)
        self.assertEqual(os.listdir(parent), [])

  def test_gcs_blob_under_a_symlink_out_of_the_target_is_refused(self):
    self._fake_gcs(["run/host0/link/file"])
    outside = self.create_tempdir().full_path
    target = self.create_tempdir().full_path
    os.symlink(outside, os.path.join(target, "link"))
    with self.assertRaisesRegex(multihost_lib.MultihostError, "outside"):
      multihost_lib.download_dir("gs://bucket/run/host0", target)
    self.assertEmpty(os.listdir(outside))

  def test_gcs_bucket_root_has_no_leading_slash(self):
    client = self._fake_gcs([])
    local = self.create_tempdir()
    local.create_file("plugins/h.xplane.pb", content="trace")
    for uri in ("gs://bucket", "gs://bucket/"):
      with self.subTest(uri=uri):
        client.store["bucket"] = {"other/kept": b"k"}
        multihost_lib.upload_dir(local.full_path, uri)
        # An upload to the root of a bucket adds files and removes none.
        self.assertCountEqual(
            client.store["bucket"], ["other/kept", "plugins/h.xplane.pb"]
        )
        target = self.create_tempdir().full_path
        multihost_lib.download_dir(uri, target)
        with open(os.path.join(target, "plugins/h.xplane.pb")) as f:
          self.assertEqual(f.read(), "trace")
        with open(os.path.join(target, "other/kept")) as f:
          self.assertEqual(f.read(), "k")

  def test_gcs_upload_replaces_files_left_under_the_prefix(self):
    client = self._fake_gcs(["run/host0/old.xplane.pb", "run/host1/peer"])
    local = self.create_tempdir()
    local.create_file("new.xplane.pb", content="new")
    multihost_lib.upload_dir(local.full_path, "gs://bucket/run/host0")
    self.assertCountEqual(
        client.store["bucket"], ["run/host0/new.xplane.pb", "run/host1/peer"]
    )
    target = self.create_tempdir().full_path
    multihost_lib.download_dir("gs://bucket/run/host0", target)
    self.assertEqual(os.listdir(target), ["new.xplane.pb"])

  def test_shared_path_upload_replaces_files_left_there(self):
    shared = os.path.join(self.create_tempdir().full_path, "run", "host0")
    first = self.create_tempdir()
    first.create_file("old.xplane.pb", content="old")
    multihost_lib.upload_dir(first.full_path, shared)
    second = self.create_tempdir()
    second.create_file("new.xplane.pb", content="new")
    multihost_lib.upload_dir(second.full_path, shared)
    self.assertEqual(os.listdir(shared), ["new.xplane.pb"])

  def _local_with_links(self) -> tuple[str, str]:
    """Returns a trace dir with a linked file and dir, and the link target."""
    outside = self.create_tempdir()
    outside.create_file("secret", content="secret")
    local = self.create_tempdir()
    local.create_file("plugins/h.xplane.pb", content="trace")
    os.symlink(
        os.path.join(outside.full_path, "secret"),
        os.path.join(local.full_path, "plugins", "linked.xplane.pb"),
    )
    os.symlink(outside.full_path, os.path.join(local.full_path, "linked_dir"))
    return local.full_path, outside.full_path

  def test_shared_path_upload_leaves_out_symbolic_links(self):
    local, _ = self._local_with_links()
    shared = os.path.join(self.create_tempdir().full_path, "run", "host0")
    multihost_lib.upload_dir(local, shared)
    self.assertEqual(os.listdir(shared), ["plugins"])
    self.assertEqual(
        os.listdir(os.path.join(shared, "plugins")), ["h.xplane.pb"]
    )

  def test_gcs_upload_leaves_out_symbolic_links(self):
    client = self._fake_gcs([])
    local, _ = self._local_with_links()
    multihost_lib.upload_dir(local, "gs://bucket/run/host0")
    self.assertEqual(
        list(client.store["bucket"]), ["run/host0/plugins/h.xplane.pb"]
    )

  def test_gcs_upload_leaves_out_a_file_that_becomes_a_link(self):
    client = self._fake_gcs([])
    local, _ = self._local_with_links()
    # The link check misses the linked file, as if it changed into a link
    # after the check.
    real_islink = os.path.islink
    self.enter_context(
        mock.patch.object(
            os.path,
            "islink",
            autospec=True,
            side_effect=lambda p: (
                not p.endswith("linked.xplane.pb") and real_islink(p)
            ),
        )
    )
    multihost_lib.upload_dir(local, "gs://bucket/run/host0")
    self.assertEqual(
        list(client.store["bucket"]), ["run/host0/plugins/h.xplane.pb"]
    )

  def test_shared_path_upload_leaves_out_entries_that_become_links(self):
    local, _ = self._local_with_links()
    # The link checks miss both links, as if they changed into links after
    # the checks.
    real_islink = os.path.islink
    self.enter_context(
        mock.patch.object(
            os.path,
            "islink",
            autospec=True,
            side_effect=lambda p: (
                not p.endswith(("linked.xplane.pb", "linked_dir"))
                and real_islink(p)
            ),
        )
    )
    shared = os.path.join(self.create_tempdir().full_path, "run", "host0")
    multihost_lib.upload_dir(local, shared)
    self.assertEqual(os.listdir(shared), ["plugins"])
    self.assertEqual(
        os.listdir(os.path.join(shared, "plugins")), ["h.xplane.pb"]
    )

  def _local_with_a_pipe(self) -> str:
    """Returns a trace dir with one regular file and one named pipe."""
    local = self.create_tempdir()
    local.create_file("plugins/h.xplane.pb", content="trace")
    os.mkfifo(os.path.join(local.full_path, "plugins", "pipe.xplane.pb"))
    return local.full_path

  def _upload_within(self, local: str, uri: str, timeout_sec: float) -> None:
    """Runs `upload_dir`, and fails the test if it blocks or raises."""
    errors: list[Exception] = []

    def upload() -> None:
      try:
        multihost_lib.upload_dir(local, uri)
      # Any error is raised again in the test thread below.
      except Exception as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    # A daemon thread: an upload that blocks on the pipe must not keep the
    # test process alive.
    thread = threading.Thread(target=upload, daemon=True)
    thread.start()
    thread.join(timeout_sec)
    self.assertFalse(thread.is_alive(), "the upload blocked")
    if errors:
      raise errors[0]

  def test_shared_path_upload_leaves_out_a_named_pipe(self):
    local = self._local_with_a_pipe()
    shared = os.path.join(self.create_tempdir().full_path, "run", "host0")
    self._upload_within(local, shared, timeout_sec=30)
    self.assertEqual(
        os.listdir(os.path.join(shared, "plugins")), ["h.xplane.pb"]
    )

  def test_gcs_upload_leaves_out_a_named_pipe_without_blocking(self):
    client = self._fake_gcs([])
    local = self._local_with_a_pipe()
    self._upload_within(local, "gs://bucket/run/host0", timeout_sec=30)
    self.assertEqual(
        list(client.store["bucket"]), ["run/host0/plugins/h.xplane.pb"]
    )

  def test_upload_of_a_linked_directory_is_refused(self):
    local, _ = self._local_with_links()
    link = os.path.join(self.create_tempdir().full_path, "link")
    os.symlink(local, link)
    shared = os.path.join(self.create_tempdir().full_path, "host0")
    with self.assertRaisesRegex(multihost_lib.MultihostError, "symbolic"):
      multihost_lib.upload_dir(link, shared)
    self.assertFalse(os.path.exists(shared))

  def test_a_linked_shared_destination_is_replaced_not_followed(self):
    target = self.create_tempdir()
    target.create_file("kept", content="kept")
    shared = os.path.join(self.create_tempdir().full_path, "host0")
    os.symlink(target.full_path, shared)
    local = self.create_tempdir()
    local.create_file("new.xplane.pb", content="new")
    multihost_lib.upload_dir(local.full_path, shared)
    self.assertFalse(os.path.islink(shared))
    self.assertEqual(os.listdir(shared), ["new.xplane.pb"])
    self.assertEqual(os.listdir(target.full_path), ["kept"])

  def test_shared_path_upload_into_its_own_parent_is_refused(self):
    parent = self.create_tempdir()
    local = parent.mkdir("trace")
    local.create_file("h.xplane.pb", content="trace")
    with self.assertRaisesRegex(multihost_lib.MultihostError, "into itself"):
      multihost_lib.upload_dir(local.full_path, parent.full_path)
    self.assertTrue(
        os.path.exists(os.path.join(local.full_path, "h.xplane.pb"))
    )

  def test_gcs_blob_names_with_dot_segments_are_refused(self):
    client = self._fake_gcs([])
    for name in ("run/host0/.", "run/host0/a/./b", "run/host0/a//b"):
      with self.subTest(name=name):
        client.store["bucket"] = {name: b"x"}
        parent = self.create_tempdir().full_path
        target = os.path.join(parent, "target")
        with self.assertRaisesRegex(
            multihost_lib.MultihostError, "path segment"
        ):
          multihost_lib.download_dir("gs://bucket/run/host0", target)
        self.assertEqual(os.listdir(parent), [])

  def test_gcs_download_leaves_no_partial_file(self):
    client = self._fake_gcs(["run/host0/a.xplane.pb"])

    def fail_halfway(path: str) -> None:
      with open(path, "wb") as f:
        f.write(b"half")
      raise ConnectionError("connection reset")

    blob = mock.create_autospec(_FakeBlob, instance=True)
    blob.name = "run/host0/a.xplane.pb"
    blob.download_to_filename.side_effect = fail_halfway
    self.enter_context(
        mock.patch.object(client, "list_blobs", return_value=[blob])
    )
    target = self.create_tempdir().full_path
    with self.assertRaisesRegex(
        multihost_lib.MultihostError, "connection reset"
    ):
      multihost_lib.download_dir("gs://bucket/run/host0", target)
    self.assertEqual(os.listdir(target), [])

  def test_gcs_client_errors_become_multihost_errors(self):
    client = self._fake_gcs([])
    local = self.create_tempdir()
    local.create_file("a", content="x")
    self.enter_context(
        mock.patch.object(
            _FakeBlob,
            "upload_from_file",
            autospec=True,
            side_effect=TimeoutError("write timed out"),
        )
    )
    with self.assertRaisesRegex(
        multihost_lib.MultihostError, "cannot upload .* write timed out"
    ):
      multihost_lib.upload_dir(local.full_path, "gs://bucket/run/host0")
    # A failed call of the client library (`google.api_core`).
    api_exceptions = types.ModuleType("google.api_core.exceptions")

    class GoogleAPIError(Exception):
      pass

    setattr(api_exceptions, "GoogleAPIError", GoogleAPIError)
    self.enter_context(
        mock.patch.dict(
            sys.modules, {"google.api_core.exceptions": api_exceptions}
        )
    )
    self.enter_context(
        mock.patch.object(
            client,
            "list_blobs",
            side_effect=GoogleAPIError("403 Forbidden"),
        )
    )
    with self.assertRaisesRegex(
        multihost_lib.MultihostError, "cannot list .* 403 Forbidden"
    ):
      multihost_lib.download_dir(
          "gs://bucket/run/host0", self.create_tempdir().full_path
      )


class GcsClientTest(parameterized.TestCase):

  def test_uses_the_profile_plugin_client(self):
    client = object()
    get_client = self.enter_context(
        mock.patch.object(
            profile_io, "get_storage_client", autospec=True, return_value=client
        )
    )
    self.assertIs(multihost_lib._gcs_client(), client)
    get_client.assert_called_once_with()

  @parameterized.named_parameters(
      # `profile_io` raises this RuntimeError when it has no `storage`.
      (
          "no_library",
          None,
          RuntimeError("Google Cloud Storage libraries not found."),
          "google-cloud-storage",
      ),
      (
          "other_runtime_error",
          object(),
          RuntimeError("event loop is closed"),
          "cannot make a Cloud Storage client: event loop is closed",
      ),
      (
          "network",
          object(),
          OSError("unreachable"),
          "cannot make a Cloud Storage client",
      ),
  )
  def test_errors_become_multihost_errors(self, storage, error, message):
    self.enter_context(mock.patch.object(profile_io, "storage", storage))
    self.enter_context(
        mock.patch.object(
            profile_io, "get_storage_client", autospec=True, side_effect=error
        )
    )
    with self.assertRaisesRegex(multihost_lib.MultihostError, message):
      multihost_lib._gcs_client()


class WindowTimingTest(absltest.TestCase):

  def test_merge_takes_the_slowest_device_over_all_hosts(self):
    dirs = {}
    for host, scale in ((0, 1.0), (1, 2.0)):
      directory = self.create_tempdir().full_path
      _write_host_trace(
          directory,
          {
              "0": _windows(10.0 * scale, 30.0),
              "1": _windows(12.0 * scale, 25.0),
          },
      )
      dirs[host] = directory
    timing = multihost_lib.read_window_timing_multi(
        dirs,
        2,
        _SEPARATOR,
        {_ROLE_MODULE},
        (_INPUT_MOVE,),
        expected_device_count=4,
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [24e-6, 30e-6])
    self.assertEqual(timing.timing_device, "host0/0")
    self.assertCountEqual(
        timing.per_device_sec, ["host0/0", "host0/1", "host1/0", "host1/1"]
    )

  def test_merge_fails_when_a_host_lacks_a_device(self):
    dirs = {}
    for host, devices in ((0, ("0", "1")), (1, ("0",))):
      directory = self.create_tempdir().full_path
      _write_host_trace(directory, {d: _windows(1.0, 2.0) for d in devices})
      dirs[host] = directory
    timing = multihost_lib.read_window_timing_multi(
        dirs,
        2,
        _SEPARATOR,
        engine_module_prefixes=(_INPUT_MOVE,),
        expected_device_count=4,
    )
    self.assertIn("3 devices but the mesh has 4", timing.failure_reason)
    self.assertEmpty(timing.samples_sec)

  def test_merge_fails_when_a_device_has_an_extra_window(self):
    directory = self.create_tempdir().full_path
    _write_host_trace(
        directory,
        {"0": _windows(1.0, 2.0), "1": _windows(1.0, 2.0)},
        extra_separator="1",
    )
    timing = multihost_lib.read_window_timing_multi(
        {0: directory},
        2,
        _SEPARATOR,
        engine_module_prefixes=(_INPUT_MOVE,),
        expected_device_count=2,
    )
    self.assertIn("host 0: device 1 holds 4 separators", timing.failure_reason)

  def test_merge_fails_without_a_trace(self):
    timing = multihost_lib.read_window_timing_multi(
        {0: self.create_tempdir().full_path},
        2,
        _SEPARATOR,
        expected_device_count=1,
    )
    self.assertIn("no .xplane.pb file", timing.failure_reason)

  def _skewed_hosts(self) -> dict[int, str]:
    """Two hosts of one device each, with different clocks and launch times.

    After each separator, host 0's device starts the role's work at once and
    waits 30us inside it for host 1, whose device starts 30us later. Both end
    together, so the work of a sample takes 20us. Host 1's clock is 5ms
    ahead of host 0's.

    Returns:
      The trace directory of each host.
    """
    dirs = {}
    for host, (prefix, kernel_us, clock_ns) in enumerate(
        ((None, 50.0, 1_000), (29.0, 20.0, 5_001_000))
    ):
      windows = []
      for _ in range(2):
        window = [(_ROLE_MODULE, kernel_us)]
        if prefix is not None:
          window.insert(0, (_INPUT_MOVE, prefix))
        windows.append(window)
      directory = self.create_tempdir().full_path
      _write_host_trace(directory, {"0": windows}, timestamp_ns=clock_ns)
      dirs[host] = directory
    return dirs

  def test_merge_over_hosts_keeps_the_launch_skew_by_default(self):
    timing = multihost_lib.read_window_timing_multi(
        self._skewed_hosts(),
        2,
        _SEPARATOR,
        {_ROLE_MODULE},
        (_INPUT_MOVE,),
        expected_device_count=2,
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [50e-6, 50e-6])
    self.assertFalse(timing.synchronized)

  def test_synchronized_merge_over_hosts_ignores_skew_and_clock_offset(self):
    timing = multihost_lib.read_window_timing_multi(
        self._skewed_hosts(),
        2,
        _SEPARATOR,
        {_ROLE_MODULE},
        (_INPUT_MOVE,),
        expected_device_count=2,
        synchronized_start=True,
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertTrue(timing.synchronized)
    # Host 0's work starts 1us after its separator ends and host 1's 31us
    # after (a 1us gap, the 29us input move and a 1us gap). Both end 51us
    # after it: 20us of work. The 5ms clock offset between the hosts does not
    # enter.
    self.assertSequenceAlmostEqual(timing.samples_sec, [20e-6, 20e-6])
    self.assertSequenceAlmostEqual(
        timing.slowest_device_samples_sec, [50e-6, 50e-6]
    )
    self.assertIn("over all hosts", " ".join(timing.notes))

  def test_synchronized_merge_names_the_device_that_set_the_samples(self):
    # Host 0 starts early and waits, so its module time is the longest. Host
    # 1's work sets the synchronized samples.
    dirs = self._skewed_hosts()
    host_timing = multihost_lib.read_window_timing_multi(
        dirs,
        2,
        _SEPARATOR,
        {_ROLE_MODULE},
        (_INPUT_MOVE,),
        expected_device_count=2,
        synchronized_start=True,
    )
    block_timing = multihost_lib.merge_block_timings(
        [dirs, dirs],
        [2, 2],
        _SEPARATOR,
        2,
        role_modules={_ROLE_MODULE},
        engine_module_prefixes=(_INPUT_MOVE,),
        synchronized_start=True,
    )
    for timing in (host_timing, block_timing):
      with self.subTest(samples=len(timing.samples_sec)):
        self.assertTrue(timing.synchronized)
        self.assertEqual(timing.timing_device, "host1/0")
        self.assertEqual(
            timing.sample_devices, ("host1/0",) * len(timing.samples_sec)
        )

  def test_synchronized_merge_of_blocks_joins_the_synchronized_samples(self):
    dirs = self._skewed_hosts()
    timing = multihost_lib.merge_block_timings(
        [dirs, dirs],
        [2, 2],
        _SEPARATOR,
        2,
        role_modules={_ROLE_MODULE},
        engine_module_prefixes=(_INPUT_MOVE,),
        synchronized_start=True,
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertTrue(timing.synchronized)
    self.assertSequenceAlmostEqual(timing.samples_sec, [20e-6] * 4)
    self.assertSequenceAlmostEqual(
        timing.slowest_device_samples_sec, [50e-6] * 4
    )

  def test_synchronized_merge_of_ranks_with_three_modules_per_sample(self):
    # A PyTorch role split around a collective: three modules per sample on
    # each of two ranks. Rank 1 starts 30us late; rank 0 waits in the middle
    # module (the collective) and both end together.
    dirs = {}
    for rank, (lead, middle) in enumerate(((None, 80.0), (29.0, 50.0))):
      windows = []
      for _ in range(2):
        window = [
            (_ROLE_MODULE + "_submod_0", 10.0),
            (_ROLE_MODULE + "_submod_1", middle),
            (_ROLE_MODULE + "_submod_2", 5.0),
        ]
        if lead is not None:
          window.insert(0, (_INPUT_MOVE, lead))
        windows.append(window)
      directory = self.create_tempdir().full_path
      _write_host_trace(
          directory, {"0": windows}, timestamp_ns=1_000 + 7_000_000 * rank
      )
      dirs[rank] = directory
    timing = multihost_lib.merge_block_timings(
        [dirs],
        [2],
        _SEPARATOR,
        2,
        role_modules={_ROLE_MODULE},
        engine_module_prefixes=(_INPUT_MOVE,),
        synchronized_start=True,
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertTrue(timing.synchronized)
    # Rank 1's work runs from 31us to 98us after its separator (three modules
    # and two 1us gaps), as rank 0's ends: 67us. The slowest device's module
    # time is rank 0's 95us.
    self.assertSequenceAlmostEqual(timing.samples_sec, [67e-6, 67e-6])
    self.assertSequenceAlmostEqual(
        timing.slowest_device_samples_sec, [95e-6, 95e-6]
    )

  def test_synchronized_merge_falls_back_when_hosts_run_other_modules(self):
    dirs = self._skewed_hosts()
    other = self.create_tempdir().full_path
    _write_host_trace(other, {"0": [[("jit_other", 20.0)]] * 2})
    dirs[1] = other
    timing = multihost_lib.read_window_timing_multi(
        dirs,
        2,
        _SEPARATOR,
        engine_module_prefixes=(_INPUT_MOVE,),
        expected_device_count=2,
        synchronized_start=True,
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertFalse(timing.synchronized)
    self.assertSequenceAlmostEqual(timing.samples_sec, [50e-6, 50e-6])
    self.assertIn("ran different modules", " ".join(timing.notes))

  def test_merge_adapts_a_library_reader(self):
    class _Timing:
      per_device_sec = {"0": [1.0, 2.0]}
      failure_reason = ""
      notes = ("ok",)

    calls = []

    def reader(*args):
      calls.append(args)
      return _Timing()

    timing = multihost_lib.read_window_timing_multi(
        {0: "a", 1: "b"}, 2, _SEPARATOR, expected_device_count=2, reader=reader
    )
    self.assertEqual(timing.samples_sec, [1.0, 2.0])
    self.assertEqual(timing.notes, ("host 0: ok", "host 1: ok"))
    self.assertEqual(calls[0], ("a", 2, _SEPARATOR, None, (), None))

  def test_merge_of_blocks_groups_the_cores_of_a_megacore_device(self):
    class _Timing:
      per_device_sec = {"0": [1.0]}
      failure_reason = ""
      notes = ()

    calls = []

    def reader(*args, **kwargs):
      del args  # Unused.
      calls.append(kwargs)
      return _Timing()

    timing = multihost_lib.merge_block_timings(
        [{0: "a", 1: "b"}],
        [1],
        _SEPARATOR,
        2,
        reader=reader,
        cores_per_device=2,
    )

    self.assertEqual(timing.failure_reason, "")
    # Each host's reader groups the planes of a device's TensorCores.
    self.assertEqual(calls, [{"cores_per_device": 2}] * 2)

  def test_merge_of_blocks_fails_when_the_blocks_have_other_devices(self):
    devices_by_dir = {
        "a": {"0": [1.0], "1": [2.0]},
        "b": {"0": [1.0], "2": [3.0]},
    }

    class _Timing:

      def __init__(self, per_device_sec):
        self.per_device_sec = per_device_sec
        self.failure_reason = ""
        self.notes = ()

    def reader(trace_dir, *args):
      del args  # Unused.
      return _Timing(devices_by_dir[trace_dir])

    timing = multihost_lib.merge_block_timings(
        [{0: "a"}, {0: "b"}], [1, 1], _SEPARATOR, 2, reader=reader
    )
    self.assertIn("block 1 has devices", timing.failure_reason)
    self.assertIn("host0/2", timing.failure_reason)
    self.assertEmpty(timing.samples_sec)


def _bounds_host(
    start_us: float, end_us: float, module_us: float
) -> multihost_lib.HostWindowTiming:
  """Returns one host of one device and one sample.

  Args:
    start_us: The latest start of the role's work after the separator.
    end_us: The latest end of the role's work after the separator.
    module_us: The module time of the host's device in the sample.
  """
  return multihost_lib.HostWindowTiming(
      per_device_sec={"0": [module_us * 1e-6]},
      sample_bounds_sec=((start_us * 1e-6, end_us * 1e-6),),
      modules=(_ROLE_MODULE,),
  )


class SynchronizedRuleTest(parameterized.TestCase):
  """The synchronized sample time over hosts, from each host's bounds.

  Each host is (latest start, latest end, module time) in us.
  """

  @parameterized.named_parameters(
      # Host 0 works alone for 999 us. Host 1 starts late and runs 50 us.
      # The ends differ by 50 us, so the slowest device's module time counts.
      dict(
          testcase_name="straggler_uses_the_slowest_module_time",
          hosts=((1.0, 1000.0, 999.0), (900.0, 950.0, 50.0)),
          expected_us=999.0,
          fallback=True,
      ),
      # A collective: host 1 starts 3 us late, host 0 waits for it, and both
      # end within 1.5 us (the tolerance is 1% of 190.5 us). Each host counts
      # from the latest start: min(189, 192) and min(190.5, 190.5).
      dict(
          testcase_name="collective_counts_from_the_latest_start",
          hosts=((110.0, 302.0, 192.0), (113.0, 303.5, 190.5)),
          expected_us=190.5,
          fallback=False,
      ),
      # The tolerance is 1% of 191.5 us, 1.915 us. The ends differ by 1.5 us.
      dict(
          testcase_name="ends_just_inside_the_tolerance",
          hosts=((0.0, 201.5, 201.5), (10.0, 200.0, 190.0)),
          expected_us=191.5,
          fallback=False,
      ),
      # The tolerance is 1% of 192.5 us, 1.925 us. The ends differ by 2.5 us,
      # so the slowest device's module time counts.
      dict(
          testcase_name="ends_just_outside_the_tolerance",
          hosts=((0.0, 202.5, 202.5), (10.0, 200.0, 190.0)),
          expected_us=202.5,
          fallback=True,
      ),
      # Short work: the absolute tolerance of 1 us applies (1% would be
      # 0.108 us). The ends differ by 0.8 us.
      dict(
          testcase_name="short_work_uses_the_absolute_tolerance",
          hosts=((0.0, 20.8, 20.8), (10.0, 20.0, 10.0)),
          expected_us=10.8,
          fallback=False,
      ),
      # Gaps between modules are not work: host 0 runs 70 us of modules
      # within the 80 us after the latest start, so it counts 70, not 80.
      dict(
          testcase_name="gaps_after_the_latest_start_are_not_counted",
          hosts=((0.0, 100.0, 70.0), (20.0, 100.0, 50.0)),
          expected_us=70.0,
          fallback=False,
      ),
  )
  def test_rule(self, hosts, expected_us, fallback):
    timing = multihost_lib.merge_host_timings(
        {rank: _bounds_host(*host) for rank, host in enumerate(hosts)},
        expected_samples=1,
        expected_device_count=len(hosts),
        synchronized_start=True,
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertTrue(timing.synchronized)
    self.assertLen(timing.samples_sec, 1)
    self.assertAlmostEqual(timing.samples_sec[0], expected_us * 1e-6, places=12)
    self.assertEqual("did not end together" in " ".join(timing.notes), fallback)


class SessionTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.runtime_dir = _short_dir(self)

  def _one_machine_environ(self, rank: int, token: str = "") -> dict[str, str]:
    environ = {
        "TPU_WORKER_ID": str(rank),
        "TPU_WORKER_HOSTNAMES": "localhost,localhost",
        "TPU_SKIP_MDS_QUERY": "true",
        "XLOOP_CONTROL_PORT": "0",
        "XDG_RUNTIME_DIR": self.runtime_dir,
    }
    if token:
      environ[multihost_lib.TOKEN_ENV] = token
    return environ

  def test_from_options_reads_the_platform(self):
    session = multihost_lib.MultihostSession.from_options(
        self.create_tempdir().full_path,
        environ={
            "TPU_WORKER_ID": "1",
            "TPU_WORKER_HOSTNAMES": "h0,h1",
            "TPU_SKIP_MDS_QUERY": "true",
            "XLOOP_CONTROL_PORT": "7123",
            multihost_lib.TOKEN_ENV: "secret",
        },
        run_id="exp",
    )
    # Rank 1 starts no service, so this needs no free port.
    self.addCleanup(session.close)
    self.assertEqual(session.cluster.process_id, 1)
    self.assertEqual(session.cluster.num_processes, 2)
    self.assertEqual(session.client.host, "h0")
    self.assertEqual(session.client.port, 7123)
    self.assertEqual(session.client.rank, 1)
    self.assertEqual(session.run_id, "exp")

  def test_from_options_needs_a_token_for_several_hosts(self):
    with self.assertRaisesRegex(
        multihost_lib.MultihostError, multihost_lib.TOKEN_ENV
    ):
      multihost_lib.MultihostSession.from_options(
          self.create_tempdir().full_path,
          environ={
              "TPU_WORKER_ID": "1",
              "TPU_WORKER_HOSTNAMES": "h0,h1",
              "TPU_SKIP_MDS_QUERY": "true",
          },
      )

  def test_from_options_needs_no_token_on_one_machine(self):
    for host in ("127.0.0.1", "localhost"):
      with self.subTest(host=host):
        session = multihost_lib.MultihostSession.from_options(
            self.create_tempdir().full_path,
            environ={
                "TPU_WORKER_ID": "1",
                "TPU_WORKER_HOSTNAMES": f"{host},{host}",
                "TPU_SKIP_MDS_QUERY": "true",
                "XLOOP_CONTROL_PORT": "7123",
            },
        )
        self.addCleanup(session.close)
        self.assertEqual(session.cluster.num_processes, 2)

  def test_with_a_token_the_service_listens_on_every_interface(self):
    # IPv6 with IPv4 too, or IPv4 alone on a host without IPv6.
    session = multihost_lib.MultihostSession.from_options(
        self.create_tempdir().full_path,
        environ=self._one_machine_environ(0, token="s3"),
    )
    self.addCleanup(session.close)
    server = session._server
    if server is None:
      self.fail("rank 0 started no rendezvous service")
    host, _ = cast(tuple[str, int], server._server.server_address)[:2]
    self.assertIn(host, {"::", "0.0.0.0"})
    self.assertEqual(session.client.unix_path, "")

  def test_without_a_token_one_machine_opens_no_tcp_port(self):
    # Every local user can connect to a TCP port on loopback. Only this user
    # can enter the directory of the private socket.
    if not os.path.isdir("/proc/self/fd"):
      self.skipTest("needs the Linux /proc file system")
    before = _tcp_listening_inodes()
    session = multihost_lib.MultihostSession.from_options(
        self.create_tempdir().full_path,
        environ={
            "TPU_WORKER_ID": "0",
            "TPU_WORKER_HOSTNAMES": "localhost,localhost",
            "TPU_SKIP_MDS_QUERY": "true",
            "XLOOP_CONTROL_PORT": "0",
            "XDG_RUNTIME_DIR": _short_dir(self),
        },
    )
    self.addCleanup(session.close)
    self.assertEmpty(_tcp_listening_inodes() - before)

  def test_without_a_token_one_machine_uses_a_private_unix_socket(self):
    output_uri = self.create_tempdir().full_path
    sessions = [
        multihost_lib.MultihostSession.from_options(
            output_uri, environ=self._one_machine_environ(rank)
        )
        for rank in range(2)
    ]
    for session in sessions:
      self.addCleanup(session.close)
    path = sessions[0].client.unix_path
    self.assertEqual(sessions[1].client.unix_path, path)
    self.assertTrue(path.startswith(self.runtime_dir))
    self.assertEqual(
        stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode), 0o700
    )
    self.assertTrue(stat.S_ISSOCK(os.stat(path).st_mode))
    gathered = {}

    def run(rank):
      gathered[rank] = sessions[rank].allgather("hello", rank, 30.0)

    threads = [threading.Thread(target=run, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()
    self.assertEqual(gathered, {0: [0, 1], 1: [0, 1]})

  def test_a_socket_directory_that_others_can_enter_is_refused(self):
    shared = os.path.join(self.runtime_dir, f"xloop-{os.getuid()}")
    os.mkdir(shared)
    os.chmod(shared, 0o755)
    with self.assertRaisesRegex(
        multihost_lib.MultihostError, "no other user can enter"
    ):
      multihost_lib.MultihostSession.from_options(
          self.create_tempdir().full_path, environ=self._one_machine_environ(1)
      )

  def test_a_long_runtime_dir_falls_back_to_a_short_one(self):
    fallback = _short_dir(self)
    self.enter_context(
        mock.patch.object(multihost_lib, "_UNIX_FALLBACK_DIR", fallback)
    )
    path = multihost_lib._private_socket_path(
        "run/one", 8483, {"XDG_RUNTIME_DIR": "/" + "d" * 200}
    )
    digest = hashlib.sha256(b"run/one").hexdigest()[:8]
    self.assertEqual(
        path,
        os.path.join(
            fallback, f"xloop-{os.getuid()}", f"run_one-{digest}-8483.sock"
        ),
    )

  def test_runs_whose_long_names_share_a_prefix_get_their_own_sockets(self):
    environ = {"XDG_RUNTIME_DIR": _short_dir(self)}
    prefix = "r" * 60
    self.assertNotEqual(
        multihost_lib._private_socket_path(prefix + "a", 0, environ),
        multihost_lib._private_socket_path(prefix + "b", 0, environ),
    )

  def test_from_options_needs_an_output_uri(self):
    with self.assertRaisesRegex(multihost_lib.MultihostError, "--output_uri"):
      multihost_lib.MultihostSession.from_options(
          "", environ={"TPU_SKIP_MDS_QUERY": "true"}
      )

  def test_torch_children_without_a_host_list_exchange_addresses(self):
    # Explicit options only: the cluster knows the coordinator but no host
    # list, so the hosts tell each other their addresses.
    output_uri = self.create_tempdir().full_path
    coordinator = multihost_lib.MultihostSession(
        multihost_lib.Cluster(0, 2, "127.0.0.1"),
        0,
        output_uri,
        bind_host="127.0.0.1",
    )
    self.addCleanup(coordinator.close)
    peer = multihost_lib.MultihostSession(
        multihost_lib.Cluster(1, 2, "127.0.0.1"),
        coordinator.client.port,
        output_uri,
    )
    envs = {}

    def run(rank, session):
      envs[rank] = session.torch_child_envs(
          "task", "reference", 0, 2, timeout_sec=30.0
      )

    threads = [
        threading.Thread(target=run, args=(rank, session))
        for rank, session in enumerate((coordinator, peer))
    ]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()
    for rank in range(2):
      for env in envs[rank]:
        self.assertEqual(
            env["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
            "127.0.0.1:8070,127.0.0.1:8071,127.0.0.1:8070,127.0.0.1:8071",
        )
    self.assertEqual(envs[0][0]["MASTER_PORT"], envs[1][0]["MASTER_PORT"])
    self.assertEqual([env["RANK"] for env in envs[1]], ["2", "3"])

  def _coordinator_and_peer(
      self,
  ) -> tuple[multihost_lib.MultihostSession, multihost_lib.MultihostSession]:
    """Returns rank 0 and rank 1 of a two-host run on 127.0.0.1."""
    output_uri = self.create_tempdir().full_path
    coordinator = multihost_lib.MultihostSession(
        multihost_lib.Cluster(0, 2, "127.0.0.1"),
        0,
        output_uri,
        bind_host="127.0.0.1",
    )
    self.addCleanup(coordinator.close)
    peer = multihost_lib.MultihostSession(
        multihost_lib.Cluster(1, 2, "127.0.0.1"),
        coordinator.client.port,
        output_uri,
    )
    return coordinator, peer

  def test_every_host_joins(self):
    coordinator, peer = self._coordinator_and_peer()
    joined = threading.Thread(target=peer.join, args=(30.0,))
    joined.start()
    coordinator.join(30.0)
    joined.join()

  def test_rank_0_names_the_hosts_that_never_joined(self):
    coordinator, _ = self._coordinator_and_peer()
    start = time.monotonic()
    with self.assertRaisesRegex(
        multihost_lib.ControlTimeoutError,
        r"hosts \[1\] did not join the run within 0.5s",
    ) as raised:
      coordinator.join(0.5)
    self.assertEqual(raised.exception.missing, (1,))
    self.assertLess(time.monotonic() - start, 10.0)

  def test_an_abort_after_a_failed_join_reaches_a_late_host(self):
    coordinator, peer = self._coordinator_and_peer()
    with self.assertRaises(multihost_lib.ControlTimeoutError):
      coordinator.join(0.2)
    coordinator.abort("ControlTimeoutError: hosts [1] did not join")
    start = time.monotonic()
    with self.assertRaisesRegex(
        multihost_lib.RunAbortedError, "rank 0 stopped the run"
    ):
      peer.join(30.0)
    self.assertLess(time.monotonic() - start, 10.0)

  def test_a_timed_out_run_frees_the_control_port(self):
    coordinator, _ = self._coordinator_and_peer()
    port = coordinator.client.port
    with self.assertRaises(multihost_lib.ControlTimeoutError):
      coordinator.barrier("run_end", 0.2)
    coordinator.abort("ControlTimeoutError: run_end")
    coordinator.close()
    self.assertTrue(_nothing_listens_on(port))

  def test_sigterm_frees_the_control_port(self):
    # A real process with a real service: the kernel must release the port
    # when the process ends by SIGTERM, so that the next run can bind it.
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
      # The child only serves: it never returns to the test runner. The test
      # runner's own SIGTERM handler aborts, so the default action is restored,
      # as in a plain `xloop run` process.
      signal.signal(signal.SIGTERM, signal.SIG_DFL)
      os.close(read_end)
      server = multihost_lib.ControlServer(2, bind_host="127.0.0.1")
      server.start()
      os.write(write_end, str(server.port).encode("ascii"))
      os.close(write_end)
      time.sleep(600)
      os._exit(0)
    os.close(write_end)
    self.addCleanup(_kill_quietly, pid)
    with os.fdopen(read_end, "rb") as pipe:
      port = int(pipe.read())
    self.assertFalse(_nothing_listens_on(port))
    os.kill(pid, signal.SIGTERM)
    _, status = os.waitpid(pid, 0)
    self.assertEqual(os.WTERMSIG(status), signal.SIGTERM)
    self.assertTrue(_nothing_listens_on(port))


def _kill_quietly(pid: int) -> None:
  """Kills and reaps a child process that may have ended already."""
  try:
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
  except (ProcessLookupError, ChildProcessError):
    pass


def _nothing_listens_on(port: int) -> bool:
  """Whether no socket listens on `port` of 127.0.0.1.

  `SO_REUSEADDR` lets the probe bind over connections that wait in
  `TIME_WAIT`, but not over a socket that listens.

  Args:
    port: The port.

  Returns:
    True if the probe could bind and listen on the port.
  """
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
      probe.bind(("127.0.0.1", port))
      probe.listen()
    except OSError:
      return False
  return True


class MultiProcessTest(absltest.TestCase):

  def test_four_hosts_lease_publish_and_merge(self):
    output_uri = self.create_tempdir().full_path
    control_port = _free_port()
    results = _run_workers(
        self,
        "session",
        [
            {
                "rank": rank,
                "world": 4,
                "control_port": control_port,
                "output_uri": output_uri,
                "busy_ranks": [],
            }
            for rank in range(4)
        ],
    )
    for rank, result in enumerate(results):
      self.assertEqual(result["gathered"], [{"rank": r} for r in range(4)])
      self.assertTrue(result["leased"])
      self.assertTrue(result["released"])
      self.assertEqual(
          result["uri"],
          os.path.join(output_uri, f"exp/task0/reference/block0/host{rank}"),
      )
    # Every host got the same coordinator port for the child.
    self.assertLen(
        {r["child_env"][multihost_lib.COORDINATOR_ENV] for r in results}, 1
    )
    self.assertEqual(
        [r["child_env"][multihost_lib.PROCESS_ID_ENV] for r in results],
        ["0", "1", "2", "3"],
    )
    # The torch child of every host gets the same rendezvous port, and its
    # ranks are numbered over all hosts.
    self.assertLen({r["torch_envs"][0]["MASTER_PORT"] for r in results}, 1)
    self.assertEqual(
        [env["RANK"] for env in results[3]["torch_envs"]], ["6", "7"]
    )
    self.assertEqual(results[3]["torch_envs"][0]["WORLD_SIZE"], "8")
    self.assertEqual(results[3]["torch_envs"][0]["TORCH_TPU_TOPOLOGY"], "2,2,1")
    merged = results[0]
    self.assertEqual(merged["failure_reason"], "")
    # Host 3 is 4 times slower: 10 * 4 on device 0 vs 11 * 4 on device 1, and
    # 20 * 4 vs 19 * 4. The input move in window 0 is not counted.
    self.assertSequenceAlmostEqual(merged["samples_sec"], [44e-6, 80e-6])
    self.assertLen(merged["devices"], 8)
    for result in results[1:]:
      self.assertNotIn("samples_sec", result)

  def test_one_busy_host_makes_all_hosts_report_busy(self):
    control_port = _free_port()
    output_uri = self.create_tempdir().full_path
    results = _run_workers(
        self,
        "session",
        [
            {
                "rank": rank,
                "world": 3,
                "control_port": control_port,
                "output_uri": output_uri,
                "busy_ranks": [2],
            }
            for rank in range(3)
        ],
    )
    for result in results:
      self.assertEqual(result["busy"]["busy_ranks"], [2])
      self.assertNotIn("leased", result)
    # The hosts that got chips gave them back. Host 2 never had any.
    self.assertEqual([r["released"] for r in results], [True, True, False])

  def test_two_processes_share_a_hybrid_mesh(self):
    port = _free_port()
    results = _run_workers(
        self, "jax", [{"rank": r, "world": 2, "port": port} for r in range(2)]
    )
    for rank, result in enumerate(results):
      self.assertTrue(result["joined"])
      self.assertEqual(result["process_count"], 2)
      self.assertEqual(result["device_count"], 8)
      self.assertEqual(result["mesh_shape"], {"data": 4, "model": 2})
      # Along the DCN axis "data", the first half is process 0.
      self.assertEqual(result["processes"], [[0, 0], [0, 0], [1, 1], [1, 1]])
      self.assertEqual(result["x_sharded_over"], 8)
      self.assertEqual(result["x_shape"], [8, 6])
      self.assertTrue(result["total_ok"], f"rank {rank}")
      self.assertEqual(
          result["statuses"],
          [{"rank": 0, "sha": "s0"}, {"rank": 1, "sha": "s1"}],
      )


_ENGINE_REFERENCE = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.tanh(x) * 2.0

  return f
"""

_ENGINE_INPUTS = """
import jax


def get_input_generator():
  def generate(key):
    return (jax.random.normal(key, (16, 4)),), {}

  return generate


def get_mesh_axes():
  return {"x": MESH_SIZE}


def get_input_shardings():
  return {0: ("x", None)}
"""


def _engine_item(path: str, mesh_size: int, dcn_size: int = 1) -> None:
  """Writes one item whose mesh spans `mesh_size` devices over the hosts."""
  item = xloop_item_pb2.XLoopItem(name="mh", id="mh")
  item.reference_code = _ENGINE_REFERENCE
  item.custom_code = _ENGINE_REFERENCE
  config = item.input_generation_configs["default"]
  config.input_generation_code = _ENGINE_INPUTS.replace(
      "MESH_SIZE", str(mesh_size)
  )
  config.mesh.axes.add(name="x", size=mesh_size, dcn_size=dcn_size)
  with open(path, "wb") as f:
    f.write(xloop_item_pb2.XLoopItems(items=[item]).SerializeToString())


class EngineMultiHostTest(parameterized.TestCase):
  """`xloop_lib` with `multihost`: 2 local "hosts" of 4 CPU devices each.

  With `dcn_size=2`, each process stands in for a slice, and the mesh is a
  hybrid mesh whose axis spans both.
  """

  def _run_engine(
      self, mesh_size: int, dcn_size: int = 1
  ) -> list[dict[str, Any]]:
    worker_cmd = os.path.join(os.path.dirname(__file__), "xloop_worker")
    if not os.path.exists(worker_cmd):
      self.skipTest("the engine worker binary is not in the runfiles")
    item_path = self.create_tempfile().full_path
    _engine_item(item_path, mesh_size, dcn_size)
    output_uri = self.create_tempdir().full_path
    control_port = _free_port()
    return _run_workers(
        self,
        "engine",
        [
            {
                "rank": rank,
                "world": 2,
                "control_port": control_port,
                "output_uri": output_uri,
                "output_dir": self.create_tempdir().full_path,
                "item_path": item_path,
                "lease_timeout_sec": 60.0,
                "run_id": "exp-test",
                "lease_dir": self.create_tempdir().full_path,
                "worker_cmd": worker_cmd,
            }
            for rank in range(2)
        ],
        timeout_sec=600,
    )

  @parameterized.named_parameters(
      dict(testcase_name="one_slice", dcn_size=1),
      dict(testcase_name="two_slices", dcn_size=2),
  )
  def test_two_hosts_run_one_item_on_a_global_mesh(self, dcn_size: int):
    results = self._run_engine(mesh_size=8, dcn_size=dcn_size)
    self.assertLen(results, 2)
    process_0, process_1 = results[0], results[1]
    self.assertEqual(
        process_0["status"], "EXECUTE_SUCCESS", process_0["error_message"]
    )
    results = process_0["results"]
    self.assertTrue(results["custom_outputs_match_reference"])
    self.assertEqual(results["multihost"]["num_processes"], 2)
    for role in ("reference", "custom"):
      self.assertEqual(results[f"{role}_timing_mode"], "window")
      self.assertIn(
          "window mode selected: multi-host run",
          results[f"{role}_timing_notes"],
      )
      self.assertEqual(results[f"{role}_mesh_device_count"], 8)
      # Process 0 merged the traces of both hosts. CPU traces have no TPU
      # device plane, so the merge reports why it has no times; on TPU it
      # gives the slowest device over both hosts (WindowTimingTest).
      self.assertIn(
          "across hosts", " ".join(results["timing_integrity_failures"][role])
      )
    # Both hosts generated the same inputs and agreed on the separators.
    self.assertEqual(
        results["reference_input_sha256"], results["custom_input_sha256"]
    )
    # Every host leased all 4 of its chips.
    self.assertEqual(process_0["leased_chips"], 4)
    # Process 1 ran its children and left the report to process 0.
    self.assertEqual(process_1["status"], "EXECUTE_SUCCESS")
    self.assertIn("process 0 reports", process_1["error_message"])
    self.assertTrue(process_1["results"]["results_on_process_0"])

  def test_a_mesh_of_one_host_fails_on_every_host(self):
    for result in self._run_engine(mesh_size=4):
      self.assertEqual(result["status"], "EXECUTE_ERROR")
      self.assertStartsWith(result["error_message"], "USER_ERROR:")


if __name__ == "__main__":
  absltest.main()
