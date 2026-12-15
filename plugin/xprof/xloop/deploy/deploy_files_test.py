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
"""Checks the example deploy files: manifest structure and script behavior.

The scripts run against a fake `gcloud` on `PATH` that records its arguments,
so the tests need bash but no cloud access. Every `xloop` flag that a deploy
file uses is checked against the parameters of the CLI's subcommands, read
from `xloop_cli.py` without importing it.
"""

import ast
import math
import os
import pathlib
import re
import shlex
import stat
import subprocess
import tempfile
import textwrap
import types
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized

from xprof.xloop import doctor_lib

# The open-source build has no PyYAML in its lock file, so the checks that
# parse YAML skip there when it is not installed.
try:
  import yaml  # pylint: disable=g-import-not-at-top
  _yaml: types.ModuleType | None = yaml
except ImportError:
  _yaml = None

_NO_YAML_REASON = "PyYAML is not installed"

_DEPLOY_DIR = pathlib.Path(__file__).parent
# The CLI module, next to this directory in the source tree and in runfiles.
_CLI_PATH = _DEPLOY_DIR.parent / "xloop_cli.py"

_MANIFESTS = (
    "gke_job_single_host.yaml",
    "gke_jobset_multihost.yaml",
    "gke_jobset_multislice.yaml",
    "gke_tpu7x_two_container_pod.yaml",
)
_SCRIPTS = (
    "gce_tpu7x_metadata.sh",
    "queued_multislice.sh",
    "tpu_vm_multihost.sh",
)
_TPU_RESOURCE = "google.com/tpu"
_ACCELERATOR_LABEL = "cloud.google.com/gke-tpu-accelerator"
_TOPOLOGY_LABEL = "cloud.google.com/gke-tpu-topology"
_MULTIHOST_MANIFESTS = (
    "gke_jobset_multihost.yaml",
    "gke_jobset_multislice.yaml",
)
# TCP port of the engine's multi-host rendezvous service on the first host.
_CONTROL_PORT = 8483
# Every deploy file that can hold an `xloop` command line.
_FILES_WITH_COMMANDS = (
    *_MANIFESTS,
    *_SCRIPTS,
    "Dockerfile",
    "docker_shared_lease.md",
)
# The start of an `xloop` command line in a deploy file, and its subcommand:
# `xloop run`, an image `xloop:VERSION run`, `"${XLOOP_BIN}" run`, or a launch
# script, which passes its extra flags to `xloop run`. `-n xloop` is the
# Kubernetes namespace, not the command.
_XLOOP_COMMAND_RE = re.compile(
    r"(?:(?<![-\w/.])(?<!-n )xloop(?::[\w.-]+)?|\$\{XLOOP_BIN\}\"?)[ \t]+"
    r"(?P<subcommand>[a-z]+)\b"
    r"|\b(?:tpu_vm_multihost\.sh|queued_multislice\.sh run)\b"
)
# Ends one shell command inside a logical line.
_COMMAND_END_RE = re.compile(r"&&|\|\||;|\||`|\n")
_FLAG_RE = re.compile(r"(?<![\w-])--(?P<name>[A-Za-z][\w-]*)")

# A mapping parsed from a YAML manifest.
_YamlObject = dict[str, Any]

# Records every call as one argument per line, then a separator line. Writes
# each file passed in `--metadata-from-file`, and each local file that `scp`
# copies with its mode, to a second log, because the script deletes the files
# when it exits.
_FAKE_GCLOUD = textwrap.dedent(r"""
    #!/bin/bash
    log="${FAKE_GCLOUD_LOG:?}"
    printf '%s\n' "$@" >> "${log}"
    echo '--- end of call' >> "${log}"
    for arg in "$@"; do
      if [[ "${arg}" == --metadata-from-file=* ]]; then
        IFS=',' read -ra pairs <<< "${arg#--metadata-from-file=}"
        for pair in "${pairs[@]}"; do
          {
            echo "--- file ${pair%%=*}"
            cat "${pair#*=}"
            echo
            echo '--- end of file'
          } >> "${log}.files"
        done
      elif [[ " $* " == *" scp "* && -f "${arg}" ]]; then
        {
          echo "--- scp $(stat -c %a "${arg}")"
          cat "${arg}"
          echo '--- end of file'
        } >> "${log}.files"
      fi
    done
    case "$*" in
      *"instances describe"*)
        [[ -n "${FAKE_GCLOUD_NO_IP:-}" ]] || echo "10.1.2.3" ;;
      *"config get-value project"*)
        [[ -n "${FAKE_GCLOUD_NO_PROJECT:-}" ]] || echo "my-project" ;;
    esac
    """).lstrip()


def _cli_flags() -> dict[str, dict[str, bool]]:
  """Returns each `xloop` subcommand's flags, read from `xloop_cli.py`.

  Parses the module instead of importing it, so that the test needs neither
  JAX nor the CLI's other dependencies.

  Returns:
    For each subcommand in `_SUBCOMMANDS`, its parameter names, each mapped to
    whether the parameter is a `bool` (only those take a `--no` prefix).
  """
  tree = ast.parse(_CLI_PATH.read_text())
  functions = {
      node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
  }
  (table,) = [
      node.value
      for node in tree.body
      if isinstance(node, ast.Assign)
      and any(
          isinstance(t, ast.Name) and t.id == "_SUBCOMMANDS"
          for t in node.targets
      )
  ]
  (mapping,) = [n for n in ast.walk(table) if isinstance(n, ast.Dict)]
  flags = {}
  for key, value in zip(mapping.keys, mapping.values):
    assert isinstance(key, ast.Constant) and isinstance(value, ast.Name)
    arguments = functions[value.id].args
    flags[key.value] = {
        arg.arg: (
            arg.annotation is not None and ast.unparse(arg.annotation) == "bool"
        )
        for arg in (*arguments.args, *arguments.kwonlyargs)
    }
  return flags


def _xloop_commands(text: str) -> list[tuple[str, list[str]]]:
  """Finds the `xloop` command lines in a deploy file.

  Args:
    text: The file's text.

  Returns:
    One `(subcommand, flag names)` pair per command line. Lines continued with
    a backslash count as one line. A launch script's own command line counts
    as `run`, because the script passes its extra flags to `xloop run`.
  """
  logical = re.sub(r"\\\n\s*(?:#\s*)?", " ", text)
  commands = []
  for match in _XLOOP_COMMAND_RE.finditer(logical):
    subcommand = match.group("subcommand") or "run"
    rest = logical[match.end() :]
    end = _COMMAND_END_RE.search(rest)
    rest = rest[: end.start()] if end else rest
    commands.append(
        (subcommand, [m.group("name") for m in _FLAG_RE.finditer(rest)])
    )
  return commands


def _load_documents(name: str) -> list[_YamlObject]:
  """Returns the non-empty YAML documents of manifest `name`, in file order."""
  if _yaml is None:
    raise absltest.SkipTest(_NO_YAML_REASON)
  with open(_DEPLOY_DIR / name, "rt") as f:
    return [d for d in _yaml.safe_load_all(f) if d is not None]


def _load_manifest(name: str) -> _YamlObject:
  """Returns the workload object of a manifest: its one Pod, Job or JobSet."""
  workloads = [
      d for d in _load_documents(name) if d["kind"] in ("Pod", "Job", "JobSet")
  ]
  if len(workloads) != 1:
    raise AssertionError(f"{name}: want 1 workload, got {len(workloads)}")
  return workloads[0]


def _load_service(name: str) -> _YamlObject:
  (service,) = [d for d in _load_documents(name) if d["kind"] == "Service"]
  return service


def _pod_spec_and_hosts(manifest: _YamlObject) -> tuple[_YamlObject, int]:
  """Returns the pod spec and the number of pods per slice."""
  match manifest["kind"]:
    case "Pod":
      return manifest["spec"], 1
    case "Job":
      return manifest["spec"]["template"]["spec"], 1
    case "JobSet":
      (replicated_job,) = manifest["spec"]["replicatedJobs"]
      job_spec = replicated_job["template"]["spec"]
      return job_spec["template"]["spec"], job_spec["parallelism"]
    case kind:
      raise AssertionError(f"unexpected kind {kind}")


def _chips_in_topology(topology: str) -> int:
  return math.prod(int(n) for n in topology.split("x"))


def _container_chips(container: _YamlObject) -> int:
  resources = container["resources"]
  requested = int(resources["requests"][_TPU_RESOURCE])
  limit = int(resources["limits"][_TPU_RESOURCE])
  if requested != limit:
    raise AssertionError(
        f"{container['name']}: TPU request {requested} != limit {limit}"
    )
  return limit


def _container_script(container: _YamlObject) -> str:
  command = container["command"]
  if command[:2] != ["bash", "-c"]:
    raise AssertionError(f"{container['name']}: command is not `bash -c`")
  return command[2]


@absltest.skipIf(_yaml is None, _NO_YAML_REASON)
class ManifestTest(parameterized.TestCase):

  @parameterized.parameters(*_MANIFESTS)
  def test_manifest_has_kind_and_name(self, name):
    manifest = _load_manifest(name)

    self.assertIn(manifest["kind"], ("Pod", "Job", "JobSet"))
    self.assertTrue(manifest["apiVersion"])
    self.assertTrue(manifest["metadata"]["name"])

  @parameterized.parameters(*_MANIFESTS)
  def test_pods_select_a_tpu_node_pool(self, name):
    pod_spec, _ = _pod_spec_and_hosts(_load_manifest(name))

    self.assertCountEqual(
        pod_spec["nodeSelector"], (_ACCELERATOR_LABEL, _TOPOLOGY_LABEL)
    )
    self.assertEqual(pod_spec["restartPolicy"], "Never")

  @parameterized.parameters(*_MANIFESTS)
  def test_containers_request_every_chip_of_the_slice(self, name):
    pod_spec, hosts = _pod_spec_and_hosts(_load_manifest(name))
    topology = pod_spec["nodeSelector"][_TOPOLOGY_LABEL]

    chips_per_pod = sum(_container_chips(c) for c in pod_spec["containers"])

    self.assertEqual(chips_per_pod * hosts, _chips_in_topology(topology))

  @parameterized.parameters(*_MANIFESTS)
  def test_containers_run_doctor_then_xloop(self, name):
    pod_spec, _ = _pod_spec_and_hosts(_load_manifest(name))

    for container in pod_spec["containers"]:
      script = _container_script(container)
      self.assertIn("set -euo pipefail", script)
      self.assertLess(script.index("xloop doctor"), script.index("xloop run"))
      self.assertIn("--output_uri=", script)
      subprocess.run(["bash", "-n", "-c", script], check=True)

  @parameterized.parameters(*_MANIFESTS)
  def test_env_from_field_refs_name_existing_variables(self, name):
    pod_spec, _ = _pod_spec_and_hosts(_load_manifest(name))

    for container in pod_spec["containers"]:
      env_names = {e["name"] for e in container.get("env", ())}
      used = set(re.findall(r"\$\{(\w+)\}", _container_script(container)))
      self.assertLessEqual(used, env_names)

  @parameterized.parameters(*_MANIFESTS)
  def test_objects_are_in_their_own_namespace(self, name):
    for document in _load_documents(name):
      self.assertEqual(document["metadata"]["namespace"], "xloop")

  @parameterized.parameters(*_MANIFESTS)
  def test_pods_run_restricted(self, name):
    pod_spec, _ = _pod_spec_and_hosts(_load_manifest(name))

    pod_context = pod_spec["securityContext"]
    self.assertTrue(pod_context["runAsNonRoot"])
    self.assertNotEqual(pod_context["runAsUser"], 0)
    self.assertEqual(pod_context["seccompProfile"]["type"], "RuntimeDefault")
    volumes = {v["name"]: v for v in pod_spec["volumes"]}
    for container in pod_spec["containers"]:
      context = container["securityContext"]
      self.assertIs(context["allowPrivilegeEscalation"], False)
      self.assertIs(context["readOnlyRootFilesystem"], True)
      self.assertEqual(context["capabilities"]["drop"], ["ALL"])
      self.assertNotIn("privileged", context)
      self.assertRegex(container["image"], r"@sha256:[0-9a-f]{64}$")
      # The root file system is read-only, so /tmp must be a volume.
      mounts = {m["mountPath"]: m["name"] for m in container["volumeMounts"]}
      self.assertIn("emptyDir", volumes[mounts["/tmp"]])
      self.assertIn({"name": "HOME", "value": "/tmp"}, container.get("env", ()))

  @parameterized.parameters(*_MANIFESTS)
  def test_placeholder_digest_says_to_replace_it(self, name):
    lines = (_DEPLOY_DIR / name).read_text().splitlines()
    image_lines = [i for i, line in enumerate(lines) if "image:" in line]

    self.assertNotEmpty(image_lines)
    for i in image_lines:
      self.assertRegex(lines[i], r"@sha256:[0-9a-f]{64}$")
      self.assertEqual(
          lines[i - 1].strip(),
          "# Replace with the digest of the image you built.",
      )

  def test_single_host_job_runs_one_pod(self):
    manifest = _load_manifest("gke_job_single_host.yaml")

    self.assertEqual(manifest["spec"]["backoffLimit"], 0)
    self.assertNotIn("--multihost", str(manifest))

  @parameterized.parameters(*_MULTIHOST_MANIFESTS)
  def test_jobset_runs_one_pod_per_host_in_multihost_mode(self, name):
    manifest = _load_manifest(name)
    (replicated_job,) = manifest["spec"]["replicatedJobs"]
    job_spec = replicated_job["template"]["spec"]
    pod_spec, _ = _pod_spec_and_hosts(manifest)

    self.assertEqual(job_spec["parallelism"], job_spec["completions"])
    self.assertEqual(job_spec["backoffLimit"], 0)
    self.assertEqual(
        manifest["metadata"]["annotations"][
            "alpha.jobset.sigs.k8s.io/exclusive-topology"
        ],
        "cloud.google.com/gke-nodepool",
    )
    for container in pod_spec["containers"]:
      self.assertIn("--multihost", _container_script(container))

  @parameterized.parameters(*_MULTIHOST_MANIFESTS)
  def test_headless_service_exposes_the_control_port(self, name):
    manifest = _load_manifest(name)
    service = _load_service(name)
    pod_spec, _ = _pod_spec_and_hosts(manifest)
    jobset_name = manifest["metadata"]["name"]

    self.assertEqual(service["metadata"]["name"], jobset_name)
    self.assertEqual(manifest["spec"]["network"]["subdomain"], jobset_name)
    self.assertEqual(service["spec"]["clusterIP"], "None")
    self.assertEqual(
        service["spec"]["selector"],
        {"jobset.sigs.k8s.io/jobset-name": jobset_name},
    )
    self.assertIn(_CONTROL_PORT, [p["port"] for p in service["spec"]["ports"]])
    for container in pod_spec["containers"]:
      self.assertIn(
          _CONTROL_PORT, [p["containerPort"] for p in container["ports"]]
      )

  def test_multihost_jobset_is_one_slice(self):
    manifest = _load_manifest("gke_jobset_multihost.yaml")

    (replicated_job,) = manifest["spec"]["replicatedJobs"]
    self.assertEqual(replicated_job["replicas"], 1)

  @parameterized.parameters(*_MULTIHOST_MANIFESTS)
  def test_multihost_pods_read_the_rendezvous_secret(self, name):
    pod_spec, _ = _pod_spec_and_hosts(_load_manifest(name))

    for container in pod_spec["containers"]:
      env = {e["name"]: e for e in container.get("env", ())}
      self.assertEqual(
          env["XLOOP_MULTIHOST_TOKEN"]["valueFrom"]["secretKeyRef"],
          {"name": "xloop-multihost-token", "key": "token"},
      )

  def test_multislice_jobset_has_slices_and_host_network(self):
    manifest = _load_manifest("gke_jobset_multislice.yaml")
    (replicated_job,) = manifest["spec"]["replicatedJobs"]
    pod_spec, _ = _pod_spec_and_hosts(manifest)

    self.assertGreaterEqual(replicated_job["replicas"], 2)
    self.assertTrue(pod_spec["hostNetwork"])
    self.assertEqual(pod_spec["dnsPolicy"], "ClusterFirstWithHostNet")

  def test_tpu7x_pod_has_two_containers_of_two_chips(self):
    pod_spec, _ = _pod_spec_and_hosts(
        _load_manifest("gke_tpu7x_two_container_pod.yaml")
    )

    self.assertEqual(pod_spec["nodeSelector"][_ACCELERATOR_LABEL], "tpu7x")
    self.assertEqual(
        [_container_chips(c) for c in pod_spec["containers"]], [2, 2]
    )
    output_uris = [
        re.findall(r"--output_uri=\S+", _container_script(c))
        for c in pod_spec["containers"]
    ]
    self.assertLen(output_uris[0], 1)
    self.assertNotEqual(output_uris[0], output_uris[1])

  def test_tpu7x_containers_get_guaranteed_qos(self):
    pod_spec, _ = _pod_spec_and_hosts(
        _load_manifest("gke_tpu7x_two_container_pod.yaml")
    )

    for container in pod_spec["containers"]:
      resources = container["resources"]
      self.assertEqual(resources["requests"], resources["limits"])
      self.assertContainsSubset(("cpu", "memory"), resources["limits"])
      # The static CPU manager gives whole cores only for whole CPUs.
      self.assertRegex(str(resources["limits"]["cpu"]), r"^[1-9]\d*$")

  def test_tpu7x_memory_volumes_have_a_size_limit(self):
    pod_spec, _ = _pod_spec_and_hosts(
        _load_manifest("gke_tpu7x_two_container_pod.yaml")
    )
    memory_volumes = [
        v
        for v in pod_spec["volumes"]
        if v.get("emptyDir", {}).get("medium") == "Memory"
    ]

    self.assertNotEmpty(memory_volumes)
    for volume in memory_volumes:
      self.assertIn("sizeLimit", volume["emptyDir"], volume["name"])

  @parameterized.parameters(*_MANIFESTS)
  def test_containers_read_the_item_files_of_the_config_map(self, name):
    text = (_DEPLOY_DIR / name).read_text()
    header = (
        text
        if "--from-file=" in text
        else (_DEPLOY_DIR / "gke_job_single_host.yaml").read_text()
    )
    config_map_files = set(re.findall(r"--from-file=(\S+)", header))
    pod_spec, _ = _pod_spec_and_hosts(_load_manifest(name))

    for container in pod_spec["containers"]:
      read = set(
          re.findall(r"/items/(\S+\.json)", _container_script(container))
      )
      self.assertNotEmpty(read)
      self.assertLessEqual(read, config_map_files)

  @parameterized.parameters(*_MULTIHOST_MANIFESTS)
  def test_privileged_mode_is_not_explained_by_port_binds(self, name):
    text = (_DEPLOY_DIR / name).read_text()

    self.assertNotIn("binds host ports", text)
    self.assertIn("does not need privileged mode", text)


class DockerfileTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.text = (_DEPLOY_DIR / "Dockerfile").read_text()
    self.args = dict(re.findall(r'^ARG (\w+)="([^"]*)"$', self.text, re.M))

  def test_installs_the_xloop_extra_on_python_312(self):
    instructions = [
        line.split(maxsplit=1)
        for line in self.text.splitlines()
        if line.strip() and not line.startswith(("#", " "))
    ]

    self.assertEqual(instructions[0][0], "FROM")
    self.assertStartsWith(instructions[0][1], "python:3.12")
    self.assertEqual(self.args["XPROF_SPEC"], "xprof[xloop]==${XPROF_VERSION}")
    self.assertEqual(self.args["JAX_SPEC"], "jax[tpu]==${JAX_VERSION}")
    self.assertIn('--extra-index-url "${TORCH_INDEX_URL}"', self.text)
    self.assertIn('"${XPROF_SPEC}" "${JAX_SPEC}"', self.text)
    self.assertNotIn("COPY", [i[0] for i in instructions])
    self.assertNotIn("xloop:latest", self.text)
    self.assertIn(["ENTRYPOINT", '["xloop"]'], instructions)

  def test_base_image_is_pinned_by_digest(self):
    lines = self.text.splitlines()
    (index,) = [i for i, line in enumerate(lines) if line.startswith("FROM ")]

    self.assertRegex(lines[index], r"@sha256:[0-9a-f]{64}$")
    self.assertIn("# Replace with the digest", "\n".join(lines[:index]))

  def test_every_installed_package_is_pinned(self):
    run = self.text[self.text.index("RUN ") :]
    run = run[: run.index("\n\n")].replace("\\\n", " ")
    specs = []
    for command in run.split("&&"):
      words = shlex.split(command)
      if words[:4] == ["python", "-m", "pip", "install"]:
        values = iter(words[4:])
        for word in values:
          if word == "--extra-index-url":
            next(values)
          elif not word.startswith("-"):
            specs.append(word)

    self.assertLen(specs, 5)
    for spec in specs:
      # Expand the build arguments, as `docker build` does with the defaults.
      while match := re.search(r"\$\{(\w+)\}", spec):
        spec = spec.replace(match.group(), self.args[match.group(1)])
      self.assertRegex(spec, r"^[\w.\[\]-]+==\d+(\.\d+)+$")


class DockerSharedLeaseDocTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    text = (_DEPLOY_DIR / "docker_shared_lease.md").read_text()
    self.text = text
    (self.shell_block,) = re.findall(r"```shell\n(.*?)```", text, re.DOTALL)

  def test_docker_command_shares_the_lease_dir(self):
    subprocess.run(["bash", "-n", "-c", self.shell_block], check=True)
    for flag in (
        "--device /dev/vfio",
        "--ulimit memlock=-1:-1",
        "-e XLOOP_LEASE_DIR=/xloop_chips",
    ):
      with self.subTest(flag=flag):
        self.assertIn(flag, self.shell_block)

  def test_doc_matches_the_doctor_fixes(self):
    for flag in (
        *doctor_lib.DOCKER_DEVICE_FLAGS,
        f"-v {doctor_lib.HOST_LEASE_DIR}:{doctor_lib.CONTAINER_LEASE_DIR}",
        f"-e XLOOP_LEASE_DIR={doctor_lib.CONTAINER_LEASE_DIR}",
        f"install -d -m 1777 {doctor_lib.HOST_LEASE_DIR}",
    ):
      with self.subTest(flag=flag):
        self.assertIn(flag, self.shell_block)

  def test_doc_does_not_ask_for_the_host_pid_namespace(self):
    self.assertNotIn("--pid=host", self.shell_block)
    self.assertNotIn("`--pid=host`  ", self.text)


class ScriptTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._tmp = pathlib.Path(self.create_tempdir().full_path)
    fake = self._tmp / "bin" / "gcloud"
    fake.parent.mkdir()
    fake.write_text(_FAKE_GCLOUD)
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    self._log = self._tmp / "gcloud.log"
    self._env = dict(
        os.environ,
        PATH=(
            f"{fake.parent}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}"
        ),
        FAKE_GCLOUD_LOG=str(self._log),
        TMPDIR=tempfile.gettempdir(),
        XLOOP_MULTIHOST_TOKEN="t0k",
    )

  def _run(self, script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(_DEPLOY_DIR / script), *args],
        env=self._env,
        capture_output=True,
        text=True,
        check=False,
    )

  def _gcloud_calls(self) -> list[list[str]]:
    if not self._log.exists():
      return []
    calls, current = [], []
    for line in self._log.read_text().splitlines():
      if line == "--- end of call":
        calls.append(current)
        current = []
      else:
        current.append(line)
    return calls

  def _copied_files(self) -> list[tuple[str, str]]:
    """Returns the mode and the text of each local file that `scp` copied."""
    log = self._log.with_name(self._log.name + ".files")
    if not log.exists():
      return []
    return re.findall(
        r"--- scp (\d+)\n(.*?)--- end of file\n", log.read_text(), re.DOTALL
    )

  @parameterized.parameters(*_SCRIPTS)
  def test_script_parses_and_is_strict(self, script):
    text = (_DEPLOY_DIR / script).read_text()

    subprocess.run(["bash", "-n", str(_DEPLOY_DIR / script)], check=True)
    self.assertStartsWith(text, "#!/bin/bash\n")
    self.assertIn("\nset -euo pipefail\n", text)

  @parameterized.parameters(*_SCRIPTS)
  def test_script_without_arguments_prints_usage(self, script):
    result = self._run(script)

    self.assertEqual(result.returncode, 2)
    self.assertIn("Usage", result.stderr)
    self.assertEmpty(self._gcloud_calls())

  def test_tpu_vm_multihost_runs_on_every_worker(self):
    result = self._run(
        "tpu_vm_multihost.sh",
        "my-tpu",
        "us-east1-d",
        "items.json",
        "gs://bucket/run 1",
        "--num_executions=20",
    )

    self.assertEqual(result.returncode, 0, result.stderr)
    copy, cleanup, token_copy, ssh = self._gcloud_calls()
    self.assertEqual(
        copy,
        [
            "compute", "tpus", "tpu-vm", "scp", "items.json",
            "my-tpu:xloop_items.json", "--zone=us-east1-d", "--worker=all",
        ],
    )  # pyformat: disable
    # A token file left by an earlier run is removed before the copy.
    self.assertEqual(cleanup[:7], [
        "compute", "tpus", "tpu-vm", "ssh", "my-tpu", "--zone=us-east1-d",
        "--worker=all",
    ])  # pyformat: disable
    self.assertEqual(
        _remote_words(cleanup), ["rm", "-f", "--", "xloop_token.env"]
    )
    self.assertEqual(token_copy[:4], ["compute", "tpus", "tpu-vm", "scp"])
    self.assertEqual(
        token_copy[5:],
        [
            "my-tpu:xloop_token.env",
            "--zone=us-east1-d",
            "--worker=all",
            "--scp-flag=-p",
        ],
    )
    self.assertFalse(os.path.exists(token_copy[4]))
    self.assertEqual(
        self._copied_files(),
        [(
            "600",
            "XLOOP_MULTIHOST_TOKEN='t0k' \nexport XLOOP_MULTIHOST_TOKEN\n",
        )],
    )
    self.assertEqual(ssh[:7], [
        "compute", "tpus", "tpu-vm", "ssh", "my-tpu", "--zone=us-east1-d",
        "--worker=all",
    ])  # pyformat: disable
    self.assertNotIn("t0k", ssh[-1])
    self.assertEqual(
        _remote_words(ssh),
        [
            *_PRIVATE_RUN_DIR_WORDS,
            ".", "./xloop_token.env", "&&",
            "rm", "-f", "--", "xloop_token.env", "&&",
            "exec", "xloop", "run",
            "xloop_items.json", "$d", "--multihost",
            "--output_uri=gs://bucket/run 1", "--num_executions=20",
        ],
    )  # pyformat: disable

  @parameterized.parameters(
      ("tpu_vm_multihost.sh", "my-tpu", "us-east1-d"),
      ("queued_multislice.sh", "run", "my-qr", "us-east1-d"),
  )
  def test_each_run_gets_a_new_rendezvous_secret(self, script, *args):
    del self._env["XLOOP_MULTIHOST_TOKEN"]
    for _ in range(2):
      result = self._run(script, *args, "items.json", "gs://b/r")
      self.assertEqual(result.returncode, 0, result.stderr)
    tokens = []
    for mode, text in self._copied_files():
      self.assertEqual(mode, "600")
      found = re.findall(
          r"\AXLOOP_MULTIHOST_TOKEN='([0-9a-f]{64})' \n"
          r"export XLOOP_MULTIHOST_TOKEN\n\Z",
          text,
      )
      self.assertLen(found, 1, text)
      tokens.extend(found)
    self.assertLen(tokens, 2)
    self.assertNotEqual(tokens[0], tokens[1])
    # The secret is on no command line.
    for call in self._gcloud_calls():
      for token in tokens:
        self.assertNotIn(token, "\n".join(call))

  @parameterized.parameters(
      ("tpu_vm_multihost.sh", "my-tpu", "us-east1-d"),
      ("queued_multislice.sh", "run", "my-qr", "us-east1-d"),
  )
  def test_token_file_is_removed_under_any_tmpdir(self, script, *args):
    # The exit trap must quote the path of the token file, which `mktemp`
    # makes in `TMPDIR`.
    tmpdir = self._tmp / "it's $(echo injected >&2) dir"
    tmpdir.mkdir()
    self._env["TMPDIR"] = str(tmpdir)

    result = self._run(script, *args, "items.json", "gs://b/r")

    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertNotIn("injected", result.stderr)
    self.assertEmpty(list(tmpdir.iterdir()))

  @parameterized.parameters(
      ("tpu_vm_multihost.sh", "my-tpu", "us-east1-d"),
      ("queued_multislice.sh", "run", "my-qr", "us-east1-d"),
  )
  def test_remote_command_is_posix_quoted(self, script, *args):
    # A tab makes `printf %q` print bash-only `$'...'` quoting. The fake gcloud
    # logs one argument per line, so the flag holds no newline.
    odd_flag = "--role_path=it's $(id)\tnext"
    result = self._run(script, *args, "items.json", "gs://b/r", odd_flag)

    self.assertEqual(result.returncode, 0, result.stderr)
    ssh = self._gcloud_calls()[-1]
    command = ssh[-1].removeprefix("--command=")
    self.assertNotIn("$'", command)
    words = _remote_words(ssh)
    self.assertEqual(words[:5], _PRIVATE_RUN_DIR_WORDS)
    self.assertEqual(words[-1], odd_flag)
    # A POSIX `sh` reads the command back into the same words. A shell
    # function stands in for `rm`, and a script on the PATH for `xloop`, since
    # `exec` needs a program. Both print the arguments they get. `xloop` first
    # prints the secret that the token file exported.
    run_dir = pathlib.Path(self.create_tempdir().full_path)
    [(_, token_text)] = self._copied_files()
    (run_dir / "xloop_token.env").write_text(token_text)
    printer = 'printf "%s\\0" "$@"'
    xloop = run_dir / "bin" / "xloop"
    xloop.parent.mkdir()
    xloop.write_text(
        f'#!/bin/sh\nprintf "%s\\0" "${{XLOOP_MULTIHOST_TOKEN}}"\n{printer}\n'
    )
    xloop.chmod(0o755)
    remote_env = {
        key: value
        for key, value in self._env.items()
        if key != "XLOOP_MULTIHOST_TOKEN"
    }
    remote_env["PATH"] = f"{xloop.parent}{os.pathsep}/usr/bin:/bin"
    printed = subprocess.run(
        ["sh", "-c", f"rm() {{ {printer}; }}; {command}"],
        capture_output=True,
        text=True,
        check=True,
        cwd=run_dir,
        env=remote_env,
    ).stdout
    printed_words = printed.split("\0")[:-1]
    # `rm` prints its arguments, and `xloop` the secret and then its own.
    self.assertEqual(printed_words[:6], words[9:12] + ["t0k"] + words[15:17])
    self.assertEqual(printed_words[7:], words[18:])
    # The run directory is new and private to this user.
    remote_run_dir = printed_words[6]
    self.assertStartsWith(
        remote_run_dir, os.path.join(remote_env["TMPDIR"], "xloop_run.")
    )
    self.assertEqual(stat.S_IMODE(os.stat(remote_run_dir).st_mode), 0o700)

  def test_queued_multislice_create_asks_for_two_nodes(self):
    result = self._run(
        "queued_multislice.sh",
        "create",
        "my-qr",
        "us-east1-d",
        "v6e-4",
        "v2-alpha-tpuv6e",
        "--spot",
    )

    self.assertEqual(result.returncode, 0, result.stderr)
    (create,) = self._gcloud_calls()
    self.assertEqual(create[:5], [
        "compute", "tpus", "queued-resources", "create", "my-qr",
    ])  # pyformat: disable
    self.assertContainsSubset(
        ["--node-count=2", "--node-prefix=my-qr", "--spot"], create
    )

  def test_queued_multislice_run_reaches_all_hosts_at_once(self):
    result = self._run(
        "queued_multislice.sh",
        "run",
        "my-qr",
        "us-east1-d",
        "items.json",
        "gs://bucket/run",
    )

    self.assertEqual(result.returncode, 0, result.stderr)
    copy, cleanup, token_copy, ssh = self._gcloud_calls()
    self.assertContainsSubset(["--node=all", "--worker=all"], copy)
    self.assertContainsSubset(
        ["--node=all", "--worker=all", "--scp-flag=-p"], token_copy
    )
    self.assertContainsSubset(["ssh", "--node=all", "--worker=all"], cleanup)
    self.assertEqual(
        _remote_words(cleanup), ["rm", "-f", "--", "xloop_token.env"]
    )
    self.assertIn("my-qr:xloop_token.env", token_copy)
    self.assertContainsSubset(
        ["--node=all", "--worker=all", "--batch-size=all"], ssh
    )
    self.assertIn("--multihost", _remote_words(ssh))
    self.assertEqual(_remote_words(ssh)[:5], _PRIVATE_RUN_DIR_WORDS)

  @parameterized.parameters(
      ("tpu_vm_multihost.sh", "my-tpu", "us-east1-d"),
      ("queued_multislice.sh", "run", "my-qr", "us-east1-d"),
  )
  def test_remote_item_file_keeps_the_extension(self, script, *args):
    # The engine picks the item loader by the file extension.
    target = args[-2]
    for item_path, remote_name in (
        ("items.json", "xloop_items.json"),
        ("items.jsonl", "xloop_items.jsonl"),
        ("some.dir/items.txtpb", "xloop_items.txtpb"),
        ("/tmp/x.pb", "xloop_items.pb"),
        ("items.textproto", "xloop_items.textproto"),
        # No extension: the JSON loader, as before.
        ("items", "xloop_items.json"),
        ("some.dir/items", "xloop_items.json"),
    ):
      with self.subTest(item_path=item_path):
        self._log.unlink(missing_ok=True)
        result = self._run(script, *args, item_path, "gs://b/r")

        self.assertEqual(result.returncode, 0, result.stderr)
        copy, *_, ssh = self._gcloud_calls()
        self.assertEqual(copy[4:6], [item_path, f"{target}:{remote_name}"])
        words = _remote_words(ssh)
        self.assertEqual(
            words[words.index("run") + 1 : words.index("run") + 3],
            [remote_name, "$d"],
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="1t",
          shape="1t",
          accelerator_type="tpu7x-2",
          topology="1x1x1",
          bounds="1,1,1",
      ),
      dict(
          testcase_name="4t",
          shape="4t",
          accelerator_type="tpu7x-8",
          topology="2x2x1",
          bounds="2,2,1",
      ),
  )
  def test_gce_tpu7x_metadata_adds_tpu_env_and_resets(
      self, shape, accelerator_type, topology, bounds
  ):
    result = self._run("gce_tpu7x_metadata.sh", "vm-1", "us-central1-c", shape)

    self.assertEqual(result.returncode, 0, result.stderr)
    calls = self._gcloud_calls()
    self.assertEqual([c[:3] for c in calls], [
        ["config", "get-value", "project"],
        ["compute", "instances", "describe"],
        ["compute", "instances", "add-metadata"],
        ["compute", "instances", "reset"],
    ])  # pyformat: disable
    self.assertIn(
        f"--metadata=accelerator-type={accelerator_type},agent-worker-number=0",
        calls[2],
    )
    log = self._log.with_name(self._log.name + ".files").read_text()
    files = dict(
        re.findall(r"--- file (\S+)\n(.*?)\n--- end of file", log, re.DOTALL)
    )
    self.assertEqual(
        files["worker-network-endpoints"], "unknown:unknown:10.1.2.3"
    )
    if _yaml is None:
      self.skipTest(f"{_NO_YAML_REASON}: the tpu-env check needs it")
    tpu_env = _yaml.safe_load(files["tpu-env"])
    self.assertEqual(tpu_env["TOPOLOGY"], topology)
    self.assertEqual(tpu_env["CHIPS_PER_HOST_BOUNDS"], bounds)
    self.assertEqual(tpu_env["HOST_BOUNDS"], "1,1,1")
    self.assertEqual(tpu_env["CONSUMER_PROJECT_ID"], "my-project")
    self.assertEqual(tpu_env["ZONE"], "us-central1-c")
    # `xloop doctor` prints the same metadata as its fix.
    doctor_fix = doctor_lib.metadata_fix(
        "vm-1",
        "us-central1-c",
        "10.1.2.3",
        f"tpu7x-standard-{shape}",
        project="my-project",
    )
    doctor_env = doctor_fix.split("<<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0]
    self.assertEqual(list(_yaml.safe_load(doctor_env).items()),
                     list(tpu_env.items()))  # pyformat: disable
    self.assertIn(f"accelerator-type={accelerator_type},", doctor_fix)

  @parameterized.named_parameters(
      dict(testcase_name="no_ip", variable="FAKE_GCLOUD_NO_IP"),
      dict(testcase_name="no_project", variable="FAKE_GCLOUD_NO_PROJECT"),
  )
  def test_gce_tpu7x_metadata_stops_on_empty_gcloud_output(self, variable):
    self._env[variable] = "1"

    result = self._run("gce_tpu7x_metadata.sh", "vm-1", "us-central1-c", "1t")

    self.assertEqual(result.returncode, 1)
    self.assertIn("Error:", result.stderr)
    self.assertEqual([c[:3] for c in self._gcloud_calls()], [
        ["config", "get-value", "project"],
        ["compute", "instances", "describe"],
    ])  # pyformat: disable

  def test_gce_tpu7x_metadata_rejects_unknown_shape(self):
    result = self._run("gce_tpu7x_metadata.sh", "vm-1", "us-central1-c", "8t")

    self.assertEqual(result.returncode, 2)
    self.assertEmpty(self._gcloud_calls())


# The start of each remote run command: a new private run directory in `$d`.
_PRIVATE_RUN_DIR_WORDS = [
    "umask", "077", "&&",
    "d=$(mktemp -d ${TMPDIR:-/tmp}/xloop_run.XXXXXX)", "&&",
]  # pyformat: disable


def _remote_words(ssh: list[str]) -> list[str]:
  """Splits the `--command` of a recorded `gcloud ... ssh` call into words."""
  return shlex.split(ssh[-1].removeprefix("--command="))


class CliFlagTest(parameterized.TestCase):

  def test_cli_flags_are_read_from_the_source(self):
    flags = _cli_flags()

    self.assertContainsSubset(("run", "doctor"), flags)
    self.assertTrue(flags["run"]["multihost"])
    self.assertFalse(flags["run"]["output_uri"])
    self.assertTrue(flags["doctor"]["smoke"])

  @parameterized.parameters(*_FILES_WITH_COMMANDS)
  def test_xloop_flags_exist_in_the_cli(self, name):
    flags = _cli_flags()

    for subcommand, used in _xloop_commands((_DEPLOY_DIR / name).read_text()):
      self.assertIn(subcommand, flags, f"{name}: `xloop {subcommand}`")
      known = flags[subcommand]
      for flag in used:
        flag = flag.replace("-", "_")
        negated = flag.startswith("no") and known.get(flag[2:], False)
        with self.subTest(file=name, flag=flag):
          self.assertTrue(
              flag in known or negated or flag == "help",
              f"{name}: `xloop {subcommand}` has no flag --{flag}",
          )

  def test_the_commands_of_every_kind_of_file_are_found(self):
    found = set()
    for name in _FILES_WITH_COMMANDS:
      for subcommand, flags in _xloop_commands(
          (_DEPLOY_DIR / name).read_text()
      ):
        found.update((subcommand, flag) for flag in flags)

    self.assertContainsSubset(
        {
            ("run", "multihost"),
            ("run", "output_uri"),
            ("run", "num_executions"),
            ("doctor", "nosmoke"),
        },
        found,
    )

  def test_an_unknown_flag_is_found(self):
    commands = _xloop_commands(
        "kubectl -n xloop delete -f x\nxloop run a b \\\n  --no_such_flag=1\n"
    )

    self.assertEqual(commands, [("run", ["no_such_flag"])])


if __name__ == "__main__":
  absltest.main()
