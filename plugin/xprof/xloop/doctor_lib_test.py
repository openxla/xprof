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
from collections.abc import Iterator, Sequence
import contextlib
import functools
import http.server
import io
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import threading
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from xprof.xloop import chip_broker
from xprof.xloop import doctor_lib

_V6E_DEVICE_ID = "0x006f"
_TOKEN = "s3cret-multihost-token"


class _MetadataHandler(http.server.BaseHTTPRequestHandler):
  """Answers like the metadata server: `body` for every path."""

  body = b"vm1"
  flavors: list[str | None] = []

  def do_GET(self):  # pylint: disable=invalid-name
    type(self).flavors.append(self.headers.get("Metadata-Flavor"))
    self.send_response(200)
    self.send_header("Content-Length", str(len(self.body)))
    self.end_headers()
    self.wfile.write(self.body)

  def log_message(self, format: str, *args: Any) -> None:  # pylint: disable=redefined-builtin
    del format, args  # Keeps test logs quiet.


class _FakeTensor:
  """A tensor of `_FakeTorch` that records its device operations."""

  def __init__(self, events: list[str]):
    self._events = events

  def __mul__(self, other: Any) -> "_FakeTensor":
    del other
    self._events.append("op")
    return self

  def sum(self) -> "_FakeTensor":
    self._events.append("op")
    return self

  def cpu(self) -> "_FakeTensor":
    self._events.append("to_host")
    return self


class _FakeTorch(types.SimpleNamespace):
  """The parts of torch and torch_tpu that the torch smoke uses.

  Attributes:
    events: What the smoke did, in order.
    activities: The profiler activities of the capture.
    run_dirs: The capture directory of each capture.
    cache_dirs: The compile cache directory at each compile.
  """

  def __init__(self, tpu_activity: bool, accelerator: bool = True):
    activity = {"CPU": "cpu", "PrivateUse1": "private_use"}
    if tpu_activity:
      activity["TPU"] = "tpu"
    tpu = types.SimpleNamespace(
        profiler=types.SimpleNamespace(TpuProfilerConfig=dict)
    )
    super().__init__(
        profiler=types.SimpleNamespace(
            ProfilerActivity=types.SimpleNamespace(**activity),
            profile=self._profile,
        ),
        tpu=tpu,
        compile=self._compile,
        inference_mode=contextlib.nullcontext,
        arange=self._arange,
    )
    if accelerator:
      self.accelerator = types.SimpleNamespace(synchronize=self._synchronize)
    else:
      # An older torch: only the device module syncs.
      tpu.synchronize = self._synchronize
    self.events: list[str] = []
    self.activities: list[str] = []
    self.run_dirs: list[str] = []
    self.cache_dirs: list[str] = []

  def _arange(self, end: float, device: str) -> _FakeTensor:
    del end
    self.events.append("device_op" if device == "tpu" else "host_op")
    return _FakeTensor(self.events)

  def _synchronize(self) -> None:
    self.events.append("synchronize")

  def _compile(self, fn: Any, backend: str, fullgraph: bool) -> Any:
    del fullgraph
    self.cache_dirs.append(os.environ.get("TORCHINDUCTOR_CACHE_DIR", ""))

    def compiled(*args: Any) -> Any:
      self.events.append("compiled_call" if backend == "tpu" else "eager")
      return fn(*args)

    return compiled

  @contextlib.contextmanager
  def _profile(
      self, activities: list[str], experimental_config: dict[str, Any]
  ) -> Iterator[None]:
    self.activities = list(activities)
    self.run_dirs.append(experimental_config["run_dir"])
    self.events.append("capture_start")
    yield
    self.events.append("capture_stop")
    run_dir = pathlib.Path(experimental_config["run_dir"])
    trace = run_dir / "plugins" / "profile" / "run0" / "host.xplane.pb"
    trace.parent.mkdir(parents=True)
    trace.write_bytes(b"")


class _FakeHost:
  """A fake sysfs, /dev, /proc and DMI tree under one temporary directory."""

  def __init__(self, root: str):
    """Initializes the fake host tree under `root`."""
    self.root = pathlib.Path(root)
    for sub in ("pci", "dev", "accel", "proc/self", "proc/1", "dmi", "fs"):
      (self.root / sub).mkdir(parents=True, exist_ok=True)
    self.metadata: dict[str, str] = {}
    self.versions: dict[str, str] = {}

  def add_chip(
      self,
      slot: str,
      group: str,
      with_node: bool = True,
      numa_node: int | None = None,
      char_node: bool = True,
  ) -> None:
    """Adds a chip, and its vfio node unless `with_node` is False.

    Args:
      slot: The PCI slot.
      group: The IOMMU group, which names the vfio node.
      with_node: Whether `/dev/vfio/<group>` exists.
      numa_node: The NUMA node that sysfs reports, if any.
      char_node: Whether the node is a usable character device (a link to
        `/dev/null`) rather than a regular file.
    """
    function = self.root / "pci" / f"{slot}.0"
    function.mkdir()
    (function / "vendor").write_text("0x1ae0\n")
    (function / "device").write_text(f"{_V6E_DEVICE_ID}\n")
    if numa_node is not None:
      (function / "numa_node").write_text(f"{numa_node}\n")
    groups = self.root / "groups" / group
    groups.mkdir(parents=True, exist_ok=True)
    (function / "iommu_group").symlink_to(groups)
    if with_node:
      (self.root / "dev" / "vfio").mkdir(exist_ok=True)
      node = self.root / "dev" / "vfio" / group
      if char_node:
        node.symlink_to("/dev/null")
      else:
        node.write_text("")

  def add_gpu(self, address: str, minor: int, with_node: bool = True) -> None:
    """Adds an NVIDIA GPU, its driver entry and, if `with_node`, its node."""
    function = self.root / "pci" / address
    function.mkdir()
    (function / "vendor").write_text("0x10de\n")
    (function / "device").write_text("0x2330\n")
    (function / "class").write_text("0x030200\n")
    entry = self.root / "proc" / "driver" / "nvidia" / "gpus" / address
    entry.mkdir(parents=True)
    (entry / "information").write_text(f"Device Minor: \t {minor}\n")
    if with_node:
      (self.root / "dev" / f"nvidia{minor}").symlink_to("/dev/null")

  def set_gce(self) -> None:
    (self.root / "dmi" / "product_name").write_text("Google Compute Engine\n")

  def set_mounts(self, lines: list[str]) -> None:
    (self.root / "proc" / "self" / "mountinfo").write_text(
        "\n".join(lines) + "\n"
    )

  def _package_version(self, names: Sequence[str]) -> str | None:
    """Returns the fake version of the first installed name, else None."""
    for name in names:
      if name in self.versions:
        return self.versions[name]
    return None

  def view(
      self, environ: dict[str, str] | None = None, **kwargs: Any
  ) -> doctor_lib.HostView:
    """Returns a view of the fake host; `kwargs` override its fields."""

    defaults = dict(
        environ=environ or {},
        pci_root=str(self.root / "pci"),
        dev_root=str(self.root / "dev"),
        accel_class_root=str(self.root / "accel"),
        proc_root=str(self.root / "proc"),
        dmi_root=str(self.root / "dmi"),
        fs_root=str(self.root / "fs"),
        fetch_metadata=self.metadata.get,
        package_version=self._package_version,
        python_version=(3, 12, 1),
    )
    defaults.update(kwargs)
    return doctor_lib.HostView(**defaults)


def _version(text: str) -> doctor_lib.Version:
  """Parses a version that must be valid."""
  version = doctor_lib.parse_version(text)
  assert version is not None, text
  return version


def _timeable(trace_dir: str) -> tuple[int, str]:
  """Stands for the trace reader: every trace holds one timed execution."""
  del trace_dir
  return 1, ""


def _failing_child(
    case: str, argv: list[str], **kwargs: Any
) -> subprocess.CompletedProcess[str]:
  """Stands in for `subprocess.run` on a profiler child that fails.

  Args:
    case: `no_trace` (exits 0 but writes no trace), `crashed` (exits 1) or
      `timed_out`.
    argv: The child's command line.
    **kwargs: The other `subprocess.run` arguments.

  Returns:
    The completed child.

  Raises:
    subprocess.TimeoutExpired: For `timed_out`.
  """
  if case == "timed_out":
    raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
  if case == "crashed":
    return subprocess.CompletedProcess(argv, 1, "", "Traceback\nboom")
  payload = {"backend": "cpu", "xplane_files": 0}
  return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")


class DoctorTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.host = _FakeHost(self.create_tempdir().full_path)
    self.enter_context(mock.patch.dict(os.environ, clear=False))
    os.environ.pop("XLOOP_NUM_CHIPS", None)
    os.environ.pop("TPU_VISIBLE_DEVICE_PATHS", None)
    os.environ.pop("TPU_VISIBLE_CHIPS", None)
    os.environ.pop("TPU_VISIBLE_DEVICES", None)

  def test_parse_version(self):
    version = _version
    self.assertEqual(version("0.0.50.dev2026").release, (0, 0, 50))
    self.assertEqual(version("0.0.50.dev2026").dev, 2026)
    self.assertEqual(version("2.13.0+cpu").release, (2, 13, 0))
    self.assertEqual(version("2.13.0+cpu").local, "cpu")
    self.assertEqual(version("0.11.2rc1").release, (0, 11, 2))
    self.assertIsNone(doctor_lib.parse_version(None))
    self.assertIsNone(doctor_lib.parse_version("not a version"))

  def test_dev_builds_sort_below_their_release(self):
    version = _version
    self.assertLess(version("0.0.50.dev20261201"), version("0.0.50"))
    self.assertGreater(version("0.0.50.dev20261201"), version("0.0.49"))

  def test_versions_follow_pep_440_order(self):
    ordered = [
        "1.0.dev1",
        "1.0a1.dev1",
        "1.0a1",
        "1.0b2",
        "1.0rc1",
        "1.0",
        "1.0.post1.dev1",
        "1.0.post1",
        "1.0.1",
        "1!0.1",
    ]
    parsed = [_version(text) for text in ordered]
    self.assertEqual(sorted(parsed), parsed)
    self.assertEqual(
        doctor_lib.parse_version("1.0"), doctor_lib.parse_version("1.0.0")
    )
    self.assertEqual(
        doctor_lib.parse_version("1.0-1"),
        doctor_lib.parse_version("1.0.post1"),
    )

  def test_overall_status_is_the_worst(self):
    checks = [
        doctor_lib.Check("a", doctor_lib.STATUS_OK, ""),
        doctor_lib.Check("b", doctor_lib.STATUS_WARN, ""),
        doctor_lib.Check("c", doctor_lib.STATUS_SKIP, ""),
    ]
    self.assertEqual(doctor_lib.overall_status(checks), "WARN")
    self.assertEqual(doctor_lib.overall_status(checks[2:]), "OK")

  def test_chips_without_device_nodes_fail(self):
    self.host.add_chip("0000:00:04", "11", with_node=False)
    self.host.add_chip("0000:00:05", "12", with_node=False)
    check = doctor_lib.check_chips(self.host.view())
    self.assertEqual(check.status, "FAIL")
    self.assertEqual(check.data["sysfs_chips"], 2)
    self.assertIn("--device /dev/vfio", check.fix)

  def test_chip_fix_uses_the_documented_docker_flags(self):
    self.host.add_chip("0000:00:04", "11", with_node=False)
    check = doctor_lib.check_chips(self.host.view())
    self.assertIn("--device /dev/vfio --ulimit memlock=-1:-1", check.fix)
    self.assertNotIn("68719476736", check.fix)

  def test_chips_report_their_numa_nodes(self):
    self.host.add_chip("0000:00:04", "11", numa_node=0)
    self.host.add_chip("0000:00:05", "12", numa_node=1)
    check = doctor_lib.check_chips(self.host.view())
    self.assertEqual(check.data["usable_numa_nodes"], [0, 1])
    self.assertEndsWith(check.detail, ", on NUMA node(s) 0, 1")

  def test_chips_are_read_with_the_view_environment(self):
    self.host.add_chip("0000:00:04", "11")
    self.host.add_chip("0000:00:05", "12")
    check = doctor_lib.check_chips(self.host.view({"XLOOP_NUM_CHIPS": "1"}))
    self.assertEqual(check.data["usable_chips"], 1)

  def test_container_with_a_subset_of_chips(self):
    self.host.add_chip("0000:00:04", "11")
    self.host.add_chip("0000:00:05", "12", with_node=False)
    check = doctor_lib.check_chips(self.host.view())
    self.assertEqual(check.status, "OK")
    self.assertEqual(check.data["usable_device_paths"], ["/dev/vfio/11"])
    self.assertEqual(check.detail, "1 of 2 TPU chip(s) usable by this process")

  def test_cpu_host_warns(self):
    self.assertEqual(doctor_lib.check_chips(self.host.view()).status, "WARN")

  def test_synthetic_chips_without_sysfs_are_not_reported_as_n_of_0(self):
    check = doctor_lib.check_chips(self.host.view({"XLOOP_NUM_CHIPS": "2"}))

    self.assertEqual(check.status, "WARN")
    self.assertNotIn("of 0", check.detail)
    self.assertIn("2 synthetic chip(s)", check.detail)
    self.assertEqual(check.data["usable_chips"], 2)

  def test_gpu_host_reports_its_gpus(self):
    self.host.add_gpu("0000:04:00.0", minor=0)
    check = doctor_lib.check_chips(self.host.view())
    self.assertEqual(check.status, "OK")
    self.assertEqual(
        check.detail, "1 of 1 NVIDIA GPU(s) usable by this process"
    )
    self.assertEqual(check.data["usable_device_paths"], ["/dev/nvidia0"])

  def test_gpus_without_usable_nodes_fail(self):
    self.host.add_gpu("0000:04:00.0", minor=0, with_node=False)
    check = doctor_lib.check_chips(self.host.view())
    self.assertEqual(check.status, "FAIL")
    self.assertIn(doctor_lib.DOCKER_GPU_FLAG, check.fix)

  def test_environment_lists_the_gpu_variables(self):
    check = doctor_lib.check_environment(
        self.host.view({
            "CUDA_VISIBLE_DEVICES": "0",
            "NVIDIA_VISIBLE_DEVICES": "all",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        })
    )
    self.assertLen(check.data["variables"], 3)

  def test_environment_lists_only_relevant_variables(self):
    check = doctor_lib.check_environment(
        self.host.view({"TPU_WORKER_ID": "0", "HOME": "/h", "XLA_FLAGS": "-x"})
    )
    self.assertEqual(
        check.data["variables"], {"TPU_WORKER_ID": "0", "XLA_FLAGS": "-x"}
    )

  def test_environment_redacts_secret_values(self):
    check = doctor_lib.check_environment(
        self.host.view({
            "XLOOP_MULTIHOST_TOKEN": _TOKEN,
            "TPU_API_KEY": "k1",
            "XLOOP_client_secret": "c1",
            "XLOOP_LEASE_DIR": "/leases",
        })
    )
    self.assertEqual(
        check.data["variables"],
        {
            "TPU_API_KEY": "<redacted>",
            "XLOOP_LEASE_DIR": "/leases",
            "XLOOP_MULTIHOST_TOKEN": "<redacted>",
            "XLOOP_client_secret": "<redacted>",
        },
    )

  def test_report_holds_no_secret_value(self):
    self.host.versions["jax"] = "0.11.2"
    view = self.host.view(
        {"XLOOP_MULTIHOST_TOKEN": _TOKEN, "XLOOP_LEASE_DIR": "/leases"}
    )

    def leaky_child(argv, **kwargs):
      token = kwargs["env"]["XLOOP_MULTIHOST_TOKEN"]
      stderr = f"Traceback\nRuntimeError: token {token}"
      return subprocess.CompletedProcess(argv, 1, "", stderr)

    checks = doctor_lib.host_checks(view, want_torch=False)
    checks += doctor_lib.profiler_checks(
        view,
        want_torch=False,
        python="/py",
        lease_timeout_sec=1,
        run=leaky_child,
    )
    text = json.dumps(doctor_lib.report(checks))
    self.assertNotIn(_TOKEN, text)
    self.assertIn("token <redacted>", text)

  def test_report_redacts_values_under_secret_keys(self):
    check = doctor_lib.Check(
        "a", "OK", "x", data={"variables": {"MY_TOKEN": "abc", "B": "b"}}
    )
    report = doctor_lib.report([check])
    self.assertEqual(
        report["checks"][0]["data"]["variables"],
        {"MY_TOKEN": "<redacted>", "B": "b"},
    )

  def test_redact_check_covers_password_and_auth_names(self):
    environ = {
        "XLOOP_DB_PASSWORD": "pw-0123456789",
        "TPU_AUTH_HEADER": "hdr-9876543210",
        "XLOOP_LEASE_DIR": "/leases",
    }
    variables = doctor_lib.check_environment(self.host.view(environ)).data[
        "variables"
    ]
    check = doctor_lib.redact_check(
        doctor_lib.Check(
            "a", "FAIL", "child said pw-0123456789 and hdr-9876543210"
        ),
        environ,
    )

    self.assertEqual(
        variables,
        {
            "TPU_AUTH_HEADER": "<redacted>",
            "XLOOP_DB_PASSWORD": "<redacted>",
            "XLOOP_LEASE_DIR": "/leases",
        },
    )
    self.assertEqual(check.detail, "child said <redacted> and <redacted>")

  def test_redact_check_removes_inline_credentials(self):
    check = doctor_lib.redact_check(
        doctor_lib.Check(
            "a",
            "FAIL",
            "stderr: Authorization: Bearer abcdef.123456 to"
            " https://user:pass@host/x",
            data={"stderr": ["--api_key=hunter2"]},
        ),
        {},
    )

    self.assertEqual(
        check.detail,
        "stderr: Authorization: Bearer <redacted> to https://<redacted>@host/x",
    )
    self.assertEqual(check.data, {"stderr": ["--api_key=<redacted>"]})

  def test_gce_without_tpu_metadata_prints_the_fix(self):
    self.host.set_gce()
    self.host.metadata.update({
        "instance/name": "vm1",
        "instance/zone": "projects/1/zones/us-central1-c",
        "instance/machine-type": "projects/1/machineTypes/tpu7x-standard-1t",
        "instance/network-interfaces/0/ip": "10.0.0.7",
    })
    check = doctor_lib.check_gce_metadata(self.host.view(), 1)
    self.assertEqual(check.status, "FAIL")
    self.assertIn("accelerator-type, tpu-env", check.detail)
    self.assertIn("gcloud compute instances add-metadata vm1", check.fix)
    self.assertIn("--zone=us-central1-c", check.fix)
    self.assertIn("accelerator-type=tpu7x-2,agent-worker-number=0", check.fix)
    self.assertIn("TOPOLOGY: '1x1x1'", check.fix)
    self.assertIn("printf 'unknown:unknown:%s' 10.0.0.7 >", check.fix)
    self.assertIn("gcloud compute instances reset vm1", check.fix)

  def test_metadata_fix_quotes_values_for_the_shell(self):
    fix = doctor_lib.metadata_fix(
        "vm 1;reboot", "us-central1-c", "10.0.0.7$(id)", "tpu7x-standard-1t"
    )
    lines = fix.splitlines()
    (printf,) = [line for line in lines if line.startswith("printf")]
    self.assertEqual(
        shlex.split(printf),
        ["printf", "unknown:unknown:%s", "10.0.0.7$(id)", ">", "endpoints.txt"],
    )
    (reset,) = [line for line in lines if "instances reset" in line]
    self.assertEqual(
        shlex.split(reset),
        [
            "gcloud", "compute", "instances", "reset", "vm 1;reboot",
            "--zone=us-central1-c",
        ],
    )  # pyformat: disable

  def test_metadata_fix_leaves_placeholders_for_the_user(self):
    fix = doctor_lib.metadata_fix("vm1", "<zone>", "<ip>", "n1-standard-1")
    self.assertIn("--zone=<zone>", fix)
    self.assertIn("%s' <ip> >", fix)
    self.assertIn("accelerator-type=<accelerator-type>", fix)

  @parameterized.named_parameters(
      dict(testcase_name="1t", chips=1, topology="1x1x1", bounds="1,1,1"),
      dict(testcase_name="4t", chips=4, topology="2x2x1", bounds="2,2,1"),
  )
  def test_metadata_fix_writes_the_full_tpu_env(self, chips, topology, bounds):
    fix = doctor_lib.metadata_fix(
        "vm1", "z1", "10.0.0.7", f"tpu7x-standard-{chips}t", project="p1"
    )
    tpu_env = fix.split("<<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0]
    self.assertEqual(
        tpu_env + "\n",
        doctor_lib.tpu_env_yaml(
            project="p1", zone="z1", topology=topology,
            chips_per_host_bounds=bounds,
        ),
    )  # pyformat: disable
    self.assertLen(tpu_env.splitlines(), 15)
    self.assertIn("CONSUMER_PROJECT_ID: 'p1'", tpu_env)
    self.assertIn(f"accelerator-type=tpu7x-{2 * chips},", fix)

  def test_gce_metadata_fix_names_the_project(self):
    self.host.set_gce()
    self.host.metadata.update({
        "instance/name": "vm1",
        "instance/machine-type": "projects/1/machineTypes/tpu7x-standard-1t",
        "project/project-id": "my-project",
    })
    check = doctor_lib.check_gce_metadata(self.host.view(), 1)
    self.assertIn("CONSUMER_PROJECT_ID: 'my-project'", check.fix)

  def _start_metadata_server(self) -> str:
    """Starts a fake metadata server and returns its `v1/` URL."""
    server = http.server.HTTPServer(("127.0.0.1", 0), _MetadataHandler)
    self.addCleanup(server.server_close)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    self.addCleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}/computeMetadata/v1/"

  def test_fetch_gce_metadata_bypasses_proxies(self):
    base_url = self._start_metadata_server()
    self.enter_context(mock.patch.object(_MetadataHandler, "flavors", []))
    # A proxy that refuses every connection: port 1 on loopback.
    for name in ("no_proxy", "NO_PROXY"):
      os.environ.pop(name, None)
    os.environ["http_proxy"] = os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"

    value = doctor_lib.fetch_gce_metadata("instance/name", base_url=base_url)

    self.assertEqual(value, "vm1")
    self.assertEqual(_MetadataHandler.flavors, ["Google"])

  def test_fetch_gce_metadata_rejects_a_large_reply(self):
    base_url = self._start_metadata_server()
    self.enter_context(
        mock.patch.object(_MetadataHandler, "body", b"x" * (1 << 20))
    )

    value = doctor_lib.fetch_gce_metadata("instance/name", base_url=base_url)

    self.assertIsNone(value)

  def test_gce_with_tpu_metadata_passes(self):
    self.host.set_gce()
    self.host.metadata.update({
        "instance/name": "vm1",
        "instance/attributes/accelerator-type": "v6e-4",
        "instance/attributes/tpu-env": "TOPOLOGY: '2x2'",
        "instance/attributes/worker-network-endpoints": "a,b",
    })
    check = doctor_lib.check_gce_metadata(self.host.view(), 4)
    self.assertEqual(check.status, "OK")
    self.assertEqual(check.data["num_workers"], 2)

  def test_gce_metadata_skipped_off_gce_and_when_disabled(self):
    view = self.host.view()
    self.assertEqual(doctor_lib.check_gce_metadata(view, 1).status, "SKIP")
    self.host.set_gce()
    view = self.host.view({"TPU_SKIP_MDS_QUERY": "true"})
    self.assertEqual(doctor_lib.check_gce_metadata(view, 1).status, "SKIP")

  def test_torch_stack_reports_each_problem(self):
    self.host.versions.update(
        {"torch": "2.14.0", "torch_tpu": "0.3.0", "libtpu": "0.0.17"}
    )
    checks = doctor_lib.check_versions(
        self.host.view(python_version=(3, 10, 12)), want_torch=True
    )
    torch = [c for c in checks if c.name == "torch_stack"][0]
    self.assertEqual(torch.status, "FAIL")
    self.assertIn("older than 3.11", torch.detail)
    self.assertIn("libtpu 0.0.17 is older than 0.0.50", torch.detail)
    self.assertIn("torch 2.14.0 has no torch_tpu build", torch.detail)

  def test_torch_stack_rejects_a_dev_build_of_the_minimum_libtpu(self):
    self.host.versions.update({
        "torch": "2.13.1",
        "torch_tpu": "0.3.0",
        "libtpu": "0.0.50.dev20261201",
    })
    checks = doctor_lib.check_versions(self.host.view(), want_torch=True)
    torch = [c for c in checks if c.name == "torch_stack"][0]
    self.assertEqual(torch.status, "FAIL")
    self.assertIn(
        "libtpu 0.0.50.dev20261201 is older than 0.0.50", torch.detail
    )

  def test_torch_stack_says_when_libtpu_is_missing(self):
    self.host.versions.update({"torch": "2.13.1", "torch_tpu": "0.3.0"})
    checks = doctor_lib.check_versions(self.host.view(), want_torch=True)
    torch = [c for c in checks if c.name == "torch_stack"][0]
    self.assertEqual(torch.status, "FAIL")
    self.assertIn("libtpu is not installed", torch.detail)
    self.assertNotIn("None", torch.detail)

  def test_torch_stack_ok(self):
    self.host.versions.update({
        "torch": "2.13.1",
        "torch_tpu": "0.3.0",
        "libtpu": "0.0.53.1",
        "jax": "0.11.2",
        "jaxlib": "0.11.2",
    })
    checks = doctor_lib.check_versions(self.host.view(), want_torch=True)
    self.assertEqual([c.status for c in checks], ["OK", "OK"])
    self.assertEqual(checks[0].data["torch_tpu"], "0.3.0")

  def test_torch_stack_skipped_for_jax_only_installs(self):
    checks = doctor_lib.check_versions(self.host.view(), want_torch=False)
    self.assertEqual(checks[-1].status, "SKIP")

  def test_jax_jaxlib_mismatch_warns(self):
    self.host.versions.update({"jax": "0.11.2", "jaxlib": "0.6.2"})
    checks = doctor_lib.check_versions(self.host.view(), want_torch=False)
    self.assertIn("jax_jaxlib", [c.name for c in checks])

  def test_container_detection(self):
    (self.host.root / "fs" / ".dockerenv").write_text("")
    self.host.set_mounts([
        "1 0 8:1 / / rw - overlay overlay rw",
        "2 1 0:5 /vfio /dev/vfio rw - devtmpfs udev rw",
    ])
    self.host.add_chip("0000:00:04", "11", char_node=False)
    view = self.host.view()
    self.assertEqual(doctor_lib.container_runtime(view), "docker")
    check = doctor_lib.check_container(view)
    self.assertTrue(check.data["vfio_bind_mounted"])
    # The fake /dev/vfio/11 is a regular file, not a device node.
    self.assertEqual(check.status, "FAIL")

  def test_kubernetes_detected_from_cgroup(self):
    (self.host.root / "proc" / "1" / "cgroup").write_text(
        "0::/kubepods/besteffort/pod1\n"
    )
    self.assertEqual(
        doctor_lib.container_runtime(self.host.view()), "kubernetes"
    )

  def test_lease_dir_in_container_root_warns(self):
    (self.host.root / "fs" / ".dockerenv").write_text("")
    self.host.set_mounts(["1 0 8:1 / / rw - overlay overlay rw"])
    lease_dir = self.create_tempdir().full_path
    check = doctor_lib.check_lease_dir(
        self.host.view({"XLOOP_LEASE_DIR": lease_dir})
    )
    self.assertEqual(check.status, "WARN")
    self.assertIn("XLOOP_LEASE_DIR=/xloop_chips", check.fix)
    self.assertIn("-v /tmp/xloop_chips:/xloop_chips", check.fix)

  def test_lease_dir_on_a_shared_mount_passes(self):
    lease_dir = self.create_tempdir().full_path
    os.chmod(lease_dir, 0o1777)
    (self.host.root / "fs" / ".dockerenv").write_text("")
    self.host.set_mounts([
        "1 0 8:1 / / rw - overlay overlay rw",
        f"2 1 8:1 /tmp/x {lease_dir} rw - ext4 /dev/sda1 rw",
    ])
    check = doctor_lib.check_lease_dir(
        self.host.view({"XLOOP_LEASE_DIR": lease_dir})
    )
    self.assertEqual(check.status, "OK", check.detail)
    self.assertTrue(check.data["from_env"])

  def test_lease_dir_symlink_fails(self):
    target = self.create_tempdir().full_path
    link = os.path.join(self.create_tempdir().full_path, "leases")
    os.symlink(target, link)
    check = doctor_lib.check_lease_dir(
        self.host.view({"XLOOP_LEASE_DIR": link})
    )
    self.assertEqual(check.status, "FAIL")

  def test_multihost_variables(self):
    ok = doctor_lib.check_multihost(
        self.host.view(
            {"TPU_WORKER_HOSTNAMES": "a,b,c,d", "TPU_WORKER_ID": "2"}
        )
    )
    self.assertEqual(ok.status, "OK")
    self.assertStartsWith(ok.detail, "multi-host: worker 2 of 4 (from the env")
    self.assertIn("--multihost", ok.detail)
    bad = doctor_lib.check_multihost(
        self.host.view({"TPU_WORKER_HOSTNAMES": "a,b", "TPU_WORKER_ID": "5"})
    )
    self.assertEqual(bad.status, "FAIL")
    slices = doctor_lib.check_multihost(
        self.host.view({"MEGASCALE_NUM_SLICES": "2", "MEGASCALE_SLICE_ID": "1"})
    )
    self.assertEqual(slices.status, "FAIL")
    self.assertIn("MEGASCALE_COORDINATOR_ADDRESS", slices.detail)
    self.assertEqual(
        doctor_lib.check_multihost(self.host.view()).detail, "single host"
    )

  def test_multihost_reads_a_slice_host_from_tpu_vm_metadata(self):
    self.host.set_gce()
    self.host.metadata.update({
        "instance/attributes/agent-worker-number": "3",
        "instance/attributes/worker-network-endpoints": (
            "a:0:10.0.0.2,b:1:10.0.0.3,c:2:10.0.0.4,d:3:10.0.0.5"
        ),
    })
    check = doctor_lib.check_multihost(self.host.view())
    self.assertEqual(check.status, "OK")
    self.assertStartsWith(check.detail, "multi-host: worker 3 of 4")
    self.assertIn("from the metadata", check.detail)
    self.assertIn("--multihost", check.detail)
    self.assertEqual(check.data["source"], "metadata")

  def test_multihost_reads_slices_from_tpu_env_metadata(self):
    self.host.set_gce()
    self.host.metadata["instance/attributes/tpu-env"] = (
        "TPU_WORKER_ID: '1'\nTPU_WORKER_HOSTNAMES: 'h0,h1'\n"
        "MEGASCALE_NUM_SLICES: '2'\nMEGASCALE_SLICE_ID: '0'\n"
        "MEGASCALE_COORDINATOR_ADDRESS: 'h0'\n"
    )
    check = doctor_lib.check_multihost(self.host.view())
    self.assertEqual(check.status, "OK")
    self.assertStartsWith(check.detail, "multi-slice: slice 0 of 2")

  def test_multihost_single_host_vm_stays_single_host(self):
    self.host.set_gce()
    self.host.metadata.update({
        "instance/attributes/agent-worker-number": "0",
        "instance/attributes/worker-network-endpoints": "a:0:10.0.0.2",
    })
    check = doctor_lib.check_multihost(self.host.view())
    self.assertEqual(check.detail, "single host")

  def test_profiler_smoke_parses_the_child_result(self):
    def fake_run(argv, **kwargs):
      self.assertEqual(kwargs["env"], {"TPU_VISIBLE_DEVICE_PATHS": "/dev/x"})
      payload = {"backend": "tpu", "xplane_files": 1, "num_devices": 1}
      return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    check = doctor_lib.run_profiler_smoke(
        "jax", {"TPU_VISIBLE_DEVICE_PATHS": "/dev/x"}, "/py", run=fake_run
    )
    self.assertEqual(check.status, "OK")
    self.assertEqual(check.detail, "1 trace file(s) on tpu")

  @parameterized.named_parameters(
      dict(testcase_name="no_trace", case="no_trace", detail="no .xplane.pb"),
      dict(testcase_name="crashed", case="crashed", detail="boom"),
      dict(testcase_name="timed_out", case="timed_out", detail="timed out"),
  )
  def test_profiler_smoke_failures(self, case: str, detail: str):
    check = doctor_lib.run_profiler_smoke(
        "torch", {}, "/py", run=functools.partial(_failing_child, case)
    )
    self.assertEqual(check.status, "FAIL")
    self.assertIn(detail, check.detail)

  def test_profiler_smoke_rejects_a_cpu_fallback(self):
    def on_cpu(argv, **kwargs):
      del kwargs
      payload = {"backend": "cpu", "xplane_files": 1}
      return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    check = doctor_lib.run_profiler_smoke(
        "jax", {}, "/py", expect_backend="tpu", run=on_cpu
    )
    self.assertEqual(check.status, "FAIL")
    self.assertIn("not on the TPU", check.detail)

  def test_profiler_smoke_fails_on_a_trace_the_engine_cannot_time(self):
    def on_gpu(argv, **kwargs):
      del kwargs
      payload = {"backend": "gpu", "xplane_files": 1, "trace_dir": "/t"}
      return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    traces = []

    def untimeable(trace_dir: str) -> tuple[int, str]:
      traces.append(trace_dir)
      return 0, "no TPU or GPU device of the trace holds a module execution"

    check = doctor_lib.run_profiler_smoke(
        "jax",
        {},
        "/py",
        expect_backend="gpu",
        run=on_gpu,
        count_modules=untimeable,
    )
    kept = check.detail.rpartition("The trace is kept in ")[2].rstrip(".")
    self.addCleanup(shutil.rmtree, kept, ignore_errors=True)
    self.assertEqual(check.status, "FAIL")
    self.assertIn("cannot time the trace", check.detail)
    self.assertStartsWith(os.path.basename(kept), "xloop_doctor_")
    self.assertEqual(traces, ["/t"])

  @parameterized.named_parameters(
      dict(testcase_name="ok", case="ok"),
      dict(testcase_name="no_trace", case="no_trace"),
      dict(testcase_name="crashed", case="crashed"),
      dict(testcase_name="timed_out", case="timed_out"),
  )
  def test_profiler_smoke_removes_its_trace_dir(self, case: str):
    trace_dirs = []

    def child(argv: list[str], **kwargs: Any) -> Any:
      # The trace directory is the child's last argument. The child writes
      # its trace there.
      trace_dirs.append(argv[-1])
      (pathlib.Path(argv[-1]) / "plugins").mkdir()
      (pathlib.Path(argv[-1]) / "plugins" / "t.xplane.pb").write_bytes(b"x")
      if case == "ok":
        payload = {"backend": "gpu", "xplane_files": 1, "trace_dir": argv[-1]}
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")
      return _failing_child(case, argv, **kwargs)

    check = doctor_lib.run_profiler_smoke(
        "jax",
        {},
        "/py",
        expect_backend="gpu",
        run=child,
        count_modules=_timeable,
    )
    self.assertEqual(check.status, "OK" if case == "ok" else "FAIL")
    self.assertLen(trace_dirs, 1)
    self.assertStartsWith(os.path.basename(trace_dirs[0]), "xloop_doctor_")
    self.assertFalse(os.path.exists(trace_dirs[0]))

  @parameterized.named_parameters(
      dict(testcase_name="child_start", failing="run"),
      dict(testcase_name="module_count", failing="count_modules"),
  )
  def test_profiler_smoke_removes_its_trace_dir_on_an_exception(
      self, failing: str
  ):
    trace_dirs = []

    def child(argv: list[str], **kwargs: Any) -> Any:
      del kwargs
      trace_dirs.append(argv[-1])
      if failing == "run":
        raise OSError("no such interpreter")
      payload = {"backend": "gpu", "xplane_files": 1, "trace_dir": argv[-1]}
      return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    def broken_count(trace_dir: str) -> tuple[int, str]:
      del trace_dir
      raise ValueError("unreadable trace")

    with self.assertRaises((OSError, ValueError)):
      doctor_lib.run_profiler_smoke(
          "jax",
          {},
          "/py",
          expect_backend="gpu",
          run=child,
          count_modules=broken_count,
      )
    self.assertLen(trace_dirs, 1)
    self.assertStartsWith(os.path.basename(trace_dirs[0]), "xloop_doctor_")
    self.assertFalse(os.path.exists(trace_dirs[0]))

  def test_profiler_smoke_fails_when_it_cannot_create_its_trace_dir(self):
    run = mock.Mock()
    with mock.patch.object(
        doctor_lib.tempfile,
        "mkdtemp",
        autospec=True,
        side_effect=PermissionError("read-only file system"),
    ):
      check = doctor_lib.run_profiler_smoke("jax", {}, "/py", run=run)
    self.assertEqual(check.status, "FAIL")
    self.assertIn("cannot create a temporary trace directory", check.detail)
    self.assertIn("read-only file system", check.detail)
    run.assert_not_called()

  def test_profiler_smoke_keeps_a_trace_the_engine_cannot_time(self):
    trace_dirs = []

    def child(argv: list[str], **kwargs: Any) -> Any:
      del kwargs
      trace_dirs.append(argv[-1])
      payload = {"backend": "gpu", "xplane_files": 1, "trace_dir": argv[-1]}
      return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    check = doctor_lib.run_profiler_smoke(
        "jax",
        {},
        "/py",
        expect_backend="gpu",
        run=child,
        count_modules=lambda _: (0, "no module execution"),
    )
    self.assertLen(trace_dirs, 1)
    self.addCleanup(shutil.rmtree, trace_dirs[0], ignore_errors=True)
    self.assertEqual(check.status, "FAIL")
    self.assertIn(f"The trace is kept in {trace_dirs[0]}.", check.detail)
    self.assertTrue(os.path.isdir(trace_dirs[0]))

  def test_profiler_smoke_counts_the_timed_executions(self):
    def on_gpu(argv, **kwargs):
      del kwargs
      payload = {"backend": "gpu", "xplane_files": 1, "trace_dir": "/t"}
      return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    check = doctor_lib.run_profiler_smoke(
        "jax",
        {},
        "/py",
        expect_backend="gpu",
        run=on_gpu,
        count_modules=lambda _: (3, ""),
    )
    self.assertEqual(check.status, "OK")
    self.assertEqual(
        check.detail, "1 trace file(s) on gpu, 3 timed module execution(s)"
    )

  @parameterized.named_parameters(
      dict(testcase_name="tpu_activity", tpu_activity=True),
      dict(testcase_name="private_use_activity", tpu_activity=False),
  )
  def test_torch_smoke_starts_the_device_before_the_capture(
      self, tpu_activity: bool
  ):
    trace_dir = self.create_tempdir().full_path
    torch = _FakeTorch(tpu_activity=tpu_activity)
    stdout = io.StringIO()
    with (
        mock.patch.dict(
            sys.modules, {"torch": torch, "torch_tpu": types.SimpleNamespace()}
        ),
        mock.patch.object(sys, "argv", ["-c", trace_dir]),
        mock.patch.dict(os.environ, {}, clear=True),
        contextlib.redirect_stdout(stdout),
    ):
      exec(doctor_lib._TORCH_PROFILER_SMOKE, {})  # pylint: disable=exec-used,protected-access

    start = torch.events.index("capture_start")
    stop = torch.events.index("capture_stop")
    # The device starts, and the op is compiled and run, before the capture.
    self.assertIn("device_op", torch.events[:start])
    self.assertIn("compiled_call", torch.events[:start])
    self.assertIn("synchronize", torch.events[:start])
    # Inside the capture, the compiled op runs, then the device is synced.
    self.assertIn("compiled_call", torch.events[start:stop])
    self.assertEqual(torch.events[stop - 1], "synchronize")
    self.assertEqual(
        torch.activities, ["cpu", "tpu" if tpu_activity else "private_use"]
    )
    self.assertEqual(torch.run_dirs, [trace_dir])
    self.assertLen(torch.cache_dirs, 1)
    self.assertStartsWith(torch.cache_dirs[0], trace_dir + os.sep)
    result = json.loads(stdout.getvalue().strip().splitlines()[-1])
    self.assertEqual(result["xplane_files"], 1)
    self.assertEqual(result["trace_dir"], trace_dir)

  def test_torch_smoke_syncs_with_the_device_module_without_accelerator(self):
    trace_dir = self.create_tempdir().full_path
    torch = _FakeTorch(tpu_activity=True, accelerator=False)
    with (
        mock.patch.dict(
            sys.modules, {"torch": torch, "torch_tpu": types.SimpleNamespace()}
        ),
        mock.patch.object(sys, "argv", ["-c", trace_dir]),
        mock.patch.dict(os.environ, {}, clear=True),
        contextlib.redirect_stdout(io.StringIO()),
    ):
      exec(doctor_lib._TORCH_PROFILER_SMOKE, {})  # pylint: disable=exec-used,protected-access

    start = torch.events.index("capture_start")
    stop = torch.events.index("capture_stop")
    self.assertIn("synchronize", torch.events[:start])
    self.assertEqual(torch.events[stop - 1], "synchronize")

  def test_profiler_checks_on_a_gpu_lease(self):
    self.host.add_gpu("0000:04:00.0", minor=0)
    self.host.versions.update({"jax": "0.12.1", "torch_tpu": "0.3.0"})
    gpu = chip_broker.Chip(
        index=0,
        pci_slot="0000:04:00",
        device_path="/dev/nvidia0",
        device_indices=(0,),
        platform=chip_broker.GPU_PLATFORM,
    )
    lock_dir = self.create_tempdir().full_path
    envs = []

    def fake_run(argv, **kwargs):
      envs.append(kwargs["env"])
      payload = {"backend": "gpu", "xplane_files": 1, "trace_dir": "/t"}
      return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    checks = doctor_lib.profiler_checks(
        self.host.view({"CUDA_VISIBLE_DEVICES": "0"}),
        want_torch=False,
        python="/py",
        lease_timeout_sec=5,
        make_broker=lambda: chip_broker.ChipBroker(
            lease_dir=lock_dir, chips=[gpu]
        ),
        run=fake_run,
        count_modules=_timeable,
    )
    self.assertEqual(
        [(c.name, c.status) for c in checks],
        [("profiler_jax", "OK"), ("profiler_torch", "SKIP")],
    )
    self.assertLen(envs, 1)
    self.assertEqual(envs[0]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
    self.assertNotIn("TPU_VISIBLE_DEVICE_PATHS", envs[0])

  def test_profiler_checks_pin_each_child_to_a_leased_chip(self):
    self.host.add_chip("0000:00:04", "11")
    self.host.versions.update({"jax": "0.11.2", "torch_tpu": "0.3.0"})
    lock_dir = self.create_tempdir().full_path
    chip = chip_broker.Chip(
        index=0, pci_slot="0000:00:04", device_path="/dev/vfio/11"
    )
    envs = []

    def fake_run(argv, **kwargs):
      envs.append(kwargs["env"])
      payload = {"backend": "tpu", "xplane_files": 2}
      return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    checks = doctor_lib.profiler_checks(
        # The platform names the chip. The lease must replace the variable.
        self.host.view({"TPU_VISIBLE_CHIPS": "0"}),
        want_torch=False,
        python="/py",
        lease_timeout_sec=5,
        make_broker=lambda: chip_broker.ChipBroker(
            lease_dir=lock_dir, chips=[chip]
        ),
        run=fake_run,
        count_modules=_timeable,
    )
    self.assertEqual(
        [c.name for c in checks], ["profiler_jax", "profiler_torch"]
    )
    self.assertEqual([c.status for c in checks], ["OK", "OK"])
    for env in envs:
      self.assertEqual(env["TPU_VISIBLE_DEVICE_PATHS"], "/dev/vfio/11")
      self.assertNotIn("TPU_VISIBLE_CHIPS", env)

  def test_profiler_checks_pass_the_lease_descriptors_to_the_child(self):
    self.host.versions["jax"] = "0.11.2"
    chip = chip_broker.Chip(
        index=0, pci_slot="0000:00:04", device_path="/dev/vfio/11"
    )
    lock_dir = self.create_tempdir().full_path
    calls = []

    def fake_run(argv, **kwargs):
      inherited = chip_broker.inherited_lease_fds(kwargs["env"])
      calls.append((tuple(kwargs["pass_fds"]), inherited))
      payload = {"backend": "tpu", "xplane_files": 1}
      return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    # No chip on the fake host: the view's own XLOOP_NUM_CHIPS gives one.
    checks = doctor_lib.profiler_checks(
        self.host.view({"XLOOP_NUM_CHIPS": "1"}),
        want_torch=False,
        python="/py",
        lease_timeout_sec=5,
        make_broker=lambda: chip_broker.ChipBroker(
            lease_dir=lock_dir, chips=[chip]
        ),
        run=fake_run,
        count_modules=_timeable,
    )

    self.assertEqual([c.status for c in checks], ["OK"])
    self.assertLen(calls, 1)
    pass_fds, inherited = calls[0]
    self.assertNotEmpty(pass_fds)
    self.assertEqual(pass_fds, inherited)

  def test_profiler_checks_without_frameworks_skip(self):
    checks = doctor_lib.profiler_checks(
        self.host.view(), want_torch=False, python="/py", lease_timeout_sec=1
    )
    self.assertEqual([c.status for c in checks], ["SKIP"])

  def test_report_counts(self):
    report = doctor_lib.report([
        doctor_lib.Check("a", "OK", "x"),
        doctor_lib.Check("b", "FAIL", "y", fix="z"),
    ])
    self.assertEqual(report["status"], "FAIL")
    self.assertEqual(report["counts"]["FAIL"], 1)
    self.assertEqual(report["checks"][1]["fix"], "z")

  def test_host_checks_run_on_a_fake_host(self):
    self.host.add_chip("0000:00:04", "11")
    lease_dir = self.create_tempdir().full_path
    checks = doctor_lib.host_checks(
        self.host.view({"XLOOP_LEASE_DIR": lease_dir}), want_torch=False
    )
    names = [c.name for c in checks]
    self.assertEqual(
        names,
        [
            "chips",
            "environment",
            "gce_metadata",
            "versions",
            "torch_stack",
            "container",
            "lease_dir",
            "multihost",
        ],
    )
    json.dumps(doctor_lib.report(checks))


if __name__ == "__main__":
  absltest.main()
