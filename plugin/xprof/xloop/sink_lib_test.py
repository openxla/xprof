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
import os
import re
import stat
import subprocess
import threading
from typing import Any, BinaryIO
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from xprof import profile_io
from xprof.xloop import sink_lib


class _FakeBlob:

  def __init__(
      self,
      uploads: dict[str, str],
      name: str,
      errors: list[BaseException],
  ):
    """Initializes the blob.

    Args:
      uploads: Gets each upload under `name`.
      name: The object name.
      errors: Errors to raise, one per upload call, before uploads succeed.
    """
    self._uploads = uploads
    self._name = name
    self._errors = errors

  def upload_from_file(self, file_obj: BinaryIO) -> None:
    if self._errors:
      raise self._errors.pop(0)
    self._uploads[self._name] = file_obj.read().decode("utf-8")

  def upload_from_filename(self, path: str) -> None:
    # Like the client library: opens the path, following a symlink.
    with open(path, "rb") as f:
      self.upload_from_file(f)


class _FakeBucket:

  def __init__(self, uploads: dict[str, str], errors: list[BaseException]):
    """Initializes the bucket. Uploads go into `uploads`."""
    self._uploads = uploads
    self._errors = errors

  def blob(self, name: str) -> _FakeBlob:
    return _FakeBlob(self._uploads, name, self._errors)


class _FakeStorage:
  """Stands in for the `google.cloud.storage` module."""

  def __init__(
      self,
      client_error: BaseException | None = None,
      upload_errors: list[BaseException] | None = None,
  ):
    """Initializes an empty fake store.

    Args:
      client_error: Raised by `Client()`, if set.
      upload_errors: Raised by the first uploads, one each.
    """
    self.uploads: dict[str, str] = {}
    self.buckets: list[str] = []
    self._client_error = client_error
    self._upload_errors = list(upload_errors or [])

  def Client(self) -> "_FakeStorage":  # pylint: disable=invalid-name
    if self._client_error is not None:
      raise self._client_error
    return self

  def bucket(self, name: str) -> _FakeBucket:
    self.buckets.append(name)
    return _FakeBucket(self.uploads, self._upload_errors)


class _DefaultCredentialsError(Exception):
  """Stands in for the client's missing-credentials error."""


class _ApiError(Exception):
  """Stands in for a client API error, which has an HTTP status code."""

  def __init__(self, code: int, message: str):
    """Initializes the error with an HTTP status code."""
    super().__init__(message)
    self.code = code


# What `setUp`'s run makes the copy commands skip: the manifests, the
# `kernel_result.json` of every item, and the symlink `link`.
_EXCLUDE_MANIFESTS_AND_LINK = (
    r"^(?:items\.json|results\.json|status\.json|xloop_run\.json"
    r"|kernel_result\.json|.+/kernel_result\.json|link)$"
)


class SinkTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.run_dir = os.path.join(self.create_tempdir().full_path, "run1")
    os.makedirs(os.path.join(self.run_dir, "item", "cfg"))
    for relative, text in (("items.json", "{}"), ("item/cfg/a.pb", "trace")):
      with open(os.path.join(self.run_dir, relative), "w") as f:
        f.write(text)
    os.symlink("/etc/passwd", os.path.join(self.run_dir, "link"))

  def test_split_gcs_uri(self):
    self.assertEqual(sink_lib.split_gcs_uri("gs://b/x/y/"), ("b", "x/y"))
    self.assertEqual(sink_lib.split_gcs_uri("gs://b"), ("b", ""))
    with self.assertRaisesRegex(ValueError, "names no bucket"):
      sink_lib.split_gcs_uri("gs:///x")
    with self.assertRaisesRegex(ValueError, "not a Cloud Storage URI"):
      sink_lib.split_gcs_uri("/local")

  def test_local_copy_keeps_the_run_name_and_skips_symlinks(self):
    dest_root = self.create_tempdir().full_path
    result = sink_lib.upload_run(self.run_dir, dest_root)
    self.assertEqual(result.method, "local")
    self.assertEqual(result.num_files, 2)
    self.assertEqual(result.destination, os.path.join(dest_root, "run1"))
    with open(os.path.join(dest_root, "run1", "item", "cfg", "a.pb")) as f:
      self.assertEqual(f.read(), "trace")
    self.assertFalse(os.path.lexists(os.path.join(dest_root, "run1", "link")))

  def test_local_copy_into_the_run_dir_is_refused(self):
    with self.assertRaisesRegex(sink_lib.SinkError, "inside the run"):
      sink_lib.upload_run(self.run_dir, self.run_dir)

  def test_gcs_upload_uses_the_client_library(self):
    storage = _FakeStorage()
    result = sink_lib.upload_run(
        self.run_dir, "gs://bkt/pre/", storage_module=storage
    )
    self.assertEqual(result.method, "gcs_client")
    self.assertEqual(result.destination, "gs://bkt/pre/run1")
    self.assertEqual(storage.buckets, ["bkt"])
    self.assertEqual(
        storage.uploads,
        {"pre/run1/items.json": "{}", "pre/run1/item/cfg/a.pb": "trace"},
    )
    self.assertEqual(result.num_files, 2)

  def test_gcs_upload_falls_back_to_gsutil(self):
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> Any:
      del kwargs
      calls.append(argv)
      return subprocess.CompletedProcess(argv, 0, "", "")

    result = sink_lib.upload_run(
        self.run_dir,
        "gs://bkt",
        use_client=False,
        which=lambda name: "/bin/gsutil" if name == "gsutil" else None,
        run=fake_run,
    )
    self.assertEqual(result.method, "gsutil")
    self.assertEqual(result.num_files, 2)
    # The tree is synced without symlinks and without the manifest, which is
    # copied last.
    self.assertEqual(
        calls,
        [
            [
                "gsutil",
                "-m",
                "rsync",
                "-r",
                "-e",
                "-x",
                _EXCLUDE_MANIFESTS_AND_LINK,
                self.run_dir,
                "gs://bkt/run1",
            ],
            [
                "gsutil",
                "cp",
                os.path.join(self.run_dir, "items.json"),
                "gs://bkt/run1/items.json",
            ],
        ],
    )

  def test_gcloud_upload_skips_symlinks_and_copies_manifests_last(self):
    with open(os.path.join(self.run_dir, "results.json"), "w") as f:
      f.write("{}")
    run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
    result = sink_lib.upload_run(
        self.run_dir,
        "gs://bkt/pre",
        use_client=False,
        which=lambda name: f"/bin/{name}",
        run=run,
    )
    self.assertEqual(result.method, "gcloud")
    self.assertEqual(result.num_files, 3)
    self.assertEqual(
        [c.args[0] for c in run.call_args_list],
        [
            [
                "gcloud",
                "storage",
                "rsync",
                "--recursive",
                "--ignore-symlinks",
                f"--exclude={_EXCLUDE_MANIFESTS_AND_LINK}",
                self.run_dir,
                "gs://bkt/pre/run1",
            ],
            [
                "gcloud",
                "storage",
                "cp",
                os.path.join(self.run_dir, "items.json"),
                "gs://bkt/pre/run1/items.json",
            ],
            [
                "gcloud",
                "storage",
                "cp",
                os.path.join(self.run_dir, "results.json"),
                "gs://bkt/pre/run1/results.json",
            ],
        ],
    )
    for call in run.call_args_list:
      self.assertEqual(
          call.kwargs["timeout"], sink_lib.DEFAULT_COMMAND_TIMEOUT_S
      )

  def test_a_run_dir_that_looks_like_an_option_is_passed_as_a_path(self):
    parent = self.create_tempdir().full_path
    os.makedirs(os.path.join(parent, "-r"))
    with open(os.path.join(parent, "-r", "a.pb"), "w") as f:
      f.write("x")
    previous = os.getcwd()
    os.chdir(parent)
    self.addCleanup(os.chdir, previous)
    run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
    sink_lib.upload_run(
        "-r",
        "gs://bkt",
        use_client=False,
        which=lambda name: f"/bin/{name}",
        run=run,
    )
    argv = run.call_args.args[0]
    self.assertEqual(
        argv[-2:], [os.path.join(os.getcwd(), "-r"), "gs://bkt/-r"]
    )

  def test_directory_symlinks_are_excluded_from_the_cli_sync(self):
    os.symlink("/etc", os.path.join(self.run_dir, "item", "etc,dir"))
    run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
    sink_lib.upload_run(
        self.run_dir,
        "gs://bkt",
        use_client=False,
        which=lambda name: f"/bin/{name}",
        run=run,
    )
    exclude = run.call_args_list[0].args[0][5]
    self.assertStartsWith(exclude, "--exclude=")
    pattern = re.compile(exclude[len("--exclude=") :])
    self.assertNotIn(",", pattern.pattern)
    self.assertTrue(pattern.match("item/etc,dir"))
    self.assertTrue(pattern.match("item/etc,dir/passwd"))
    self.assertTrue(pattern.match("link"))
    self.assertTrue(pattern.match("items.json"))
    self.assertFalse(pattern.match("item/cfg/a.pb"))
    self.assertFalse(pattern.match("item/items.json"))

  def test_a_failing_command_is_reported(self):
    run = mock.Mock(
        return_value=subprocess.CompletedProcess([], 1, "", "denied")
    )
    sleeps: list[float] = []
    with self.assertRaisesRegex(sink_lib.SinkError, "exited 1: denied"):
      sink_lib.upload_run(
          self.run_dir,
          "gs://bkt",
          use_client=False,
          which=lambda name: f"/bin/{name}",
          run=run,
          sleep=sleeps.append,
      )
    # Each tool's first command is tried `DEFAULT_ATTEMPTS` times.
    tools = [c.args[0][0] for c in run.call_args_list]
    self.assertEqual(tools, ["gcloud"] * 3 + ["gsutil"] * 3)
    self.assertEqual(sleeps, [1.0, 2.0, 1.0, 2.0])

  def test_a_failing_command_is_retried_with_backoff(self):
    run = mock.Mock(
        side_effect=[
            subprocess.CompletedProcess([], 1, "", "503"),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "", ""),
        ]
    )
    sleeps: list[float] = []
    result = sink_lib.upload_run(
        self.run_dir,
        "gs://bkt",
        use_client=False,
        which=lambda name: f"/bin/{name}",
        run=run,
        backoff_s=0.5,
        sleep=sleeps.append,
    )
    self.assertEqual(result.method, "gcloud")
    self.assertEqual(sleeps, [0.5])
    self.assertLen(run.call_args_list, 3)

  def test_a_command_timeout_is_a_sink_error(self):
    run = mock.Mock(side_effect=subprocess.TimeoutExpired(["gcloud"], 5.0))
    with self.assertRaisesRegex(sink_lib.SinkError, "timed out after 5 s"):
      sink_lib.upload_run(
          self.run_dir,
          "gs://bkt",
          use_client=False,
          which=lambda name: f"/bin/{name}",
          run=run,
          command_timeout_s=5.0,
      )
    run.assert_called_once()

  def test_an_empty_run_dir_uploads_nothing(self):
    empty = os.path.join(self.create_tempdir().full_path, "empty_run")
    os.makedirs(empty)
    os.symlink("/etc/passwd", os.path.join(empty, "only_a_link"))
    run = mock.Mock()
    storage = _FakeStorage()
    result = sink_lib.upload_run(
        empty,
        "gs://bkt",
        use_client=False,
        which=lambda name: f"/bin/{name}",
        run=run,
    )
    self.assertEqual((result.method, result.num_files), ("none", 0))
    run.assert_not_called()
    result = sink_lib.upload_run(empty, "gs://bkt", storage_module=storage)
    self.assertEqual((result.method, result.num_files), ("none", 0))
    self.assertEqual(storage.buckets, [])

  def test_an_empty_run_dir_copies_nothing_locally(self):
    empty = os.path.join(self.create_tempdir().full_path, "empty_run")
    os.makedirs(empty)
    dest_root = self.create_tempdir().full_path
    result = sink_lib.upload_run(empty, dest_root)
    self.assertEqual(result.num_files, 0)
    self.assertEmpty(os.listdir(os.path.join(dest_root, "empty_run")))

  @parameterized.named_parameters(
      ("leaf", "items.json"),
      ("directory", "item"),
      ("run_dir", ""),
  )
  def test_local_copy_refuses_destination_symlinks(self, relative):
    dest_root = self.create_tempdir().full_path
    outside = self.create_tempdir().full_path
    victim = os.path.join(outside, "victim")
    with open(victim, "w") as f:
      f.write("keep")
    run_dest = os.path.join(dest_root, "run1")
    if relative:
      os.makedirs(run_dest)
      target = victim if relative == "items.json" else outside
      os.symlink(target, os.path.join(run_dest, relative))
    else:
      os.symlink(outside, run_dest)
    with self.assertRaisesRegex(sink_lib.SinkError, "through the symlink"):
      sink_lib.upload_run(self.run_dir, dest_root)
    with open(victim) as f:
      self.assertEqual(f.read(), "keep")
    self.assertEqual(os.listdir(outside), ["victim"])

  @parameterized.named_parameters(("local", False), ("client", True))
  def test_a_source_that_becomes_a_symlink_is_not_read(self, use_client):
    secret = os.path.join(self.create_tempdir().full_path, "secret")
    with open(secret, "w") as f:
      f.write("host secret")
    real_plan = sink_lib._plan_upload

    def plan_then_swap(root: str) -> Any:
      plan = real_plan(root)
      source = os.path.join(self.run_dir, "item", "cfg", "a.pb")
      os.remove(source)
      os.symlink(secret, source)
      return plan

    storage = _FakeStorage()
    dest_root = self.create_tempdir().full_path
    with (
        mock.patch.object(sink_lib, "_plan_upload", plan_then_swap),
        self.assertRaisesRegex(sink_lib.SinkError, "through the symlink"),
    ):
      sink_lib.upload_run(
          self.run_dir,
          "gs://bkt" if use_client else dest_root,
          storage_module=storage,
      )
    self.assertNotIn("host secret", storage.uploads.values())
    for directory, _, files in os.walk(dest_root):
      for name in files:
        with open(os.path.join(directory, name)) as f:
          self.assertNotEqual(f.read(), "host secret")

  def _upload_with_deadline(
      self, use_client: bool, dest_root: str
  ) -> tuple[Any, _FakeStorage]:
    """Uploads `self.run_dir` in a thread and returns what it raised.

    A copy that blocks on a named pipe would hang the test, so the upload
    runs in a daemon thread with a deadline.

    Args:
      use_client: Whether to upload with the fake client, else copy locally.
      dest_root: The local destination.

    Returns:
      The exception that the upload raised, or None, and the fake client.
    """
    outcome: list[Any] = []
    storage = _FakeStorage()

    def upload() -> None:
      try:
        sink_lib.upload_run(
            self.run_dir,
            "gs://bkt" if use_client else dest_root,
            storage_module=storage,
        )
        outcome.append(None)
      except Exception as e:  # pylint: disable=broad-exception-caught
        outcome.append(e)

    thread = threading.Thread(target=upload, daemon=True)
    thread.start()
    thread.join(timeout=30)
    self.assertFalse(thread.is_alive(), "the upload blocks on a special file")
    return outcome[0], storage

  @parameterized.named_parameters(("local", False), ("client", True))
  def test_a_source_that_becomes_a_named_pipe_is_not_read(self, use_client):
    source = os.path.join(self.run_dir, "item", "cfg", "a.pb")
    real_plan = sink_lib._plan_upload

    def free_a_blocked_reader() -> None:
      # Opening the pipe for writing frees a reader that is blocked on it.
      # With no reader, the open fails, and there is nothing to free.
      try:
        os.close(os.open(source, os.O_WRONLY | os.O_NONBLOCK))
      except OSError:
        pass

    def plan_then_swap(root: str) -> Any:
      plan = real_plan(root)
      os.remove(source)
      os.mkfifo(source)
      self.addCleanup(free_a_blocked_reader)
      return plan

    with mock.patch.object(sink_lib, "_plan_upload", plan_then_swap):
      error, _ = self._upload_with_deadline(
          use_client, self.create_tempdir().full_path
      )
    self.assertIsInstance(error, sink_lib.SinkError)
    self.assertIn("not a regular file", str(error))

  @parameterized.named_parameters(("local", False), ("client", True))
  def test_a_directory_that_becomes_a_symlink_is_not_read(self, use_client):
    outside = self.create_tempdir().full_path
    os.makedirs(os.path.join(outside, "cfg"))
    with open(os.path.join(outside, "cfg", "a.pb"), "w") as f:
      f.write("host secret")
    real_plan = sink_lib._plan_upload

    def plan_then_swap(root: str) -> Any:
      plan = real_plan(root)
      item = os.path.join(self.run_dir, "item")
      os.rename(item, os.path.join(self.create_tempdir().full_path, "moved"))
      os.symlink(outside, item)
      return plan

    dest_root = self.create_tempdir().full_path
    with mock.patch.object(sink_lib, "_plan_upload", plan_then_swap):
      error, storage = self._upload_with_deadline(use_client, dest_root)
    self.assertIsInstance(error, sink_lib.SinkError)
    self.assertIn("through the symlink", str(error))
    self.assertNotIn("host secret", storage.uploads.values())
    for directory, _, files in os.walk(dest_root):
      for name in files:
        with open(os.path.join(directory, name)) as f:
          self.assertNotEqual(f.read(), "host secret")

  @parameterized.named_parameters(("local", False), ("client", True))
  def test_a_run_dir_given_as_a_symlink_is_copied(self, use_client):
    link = os.path.join(self.create_tempdir().full_path, "run1")
    os.symlink(self.run_dir, link)
    self.run_dir = link
    dest_root = self.create_tempdir().full_path
    error, storage = self._upload_with_deadline(use_client, dest_root)
    self.assertIsNone(error)
    if use_client:
      self.assertEqual(
          storage.uploads,
          {"run1/items.json": "{}", "run1/item/cfg/a.pb": "trace"},
      )
    else:
      with open(os.path.join(dest_root, "run1", "item", "cfg", "a.pb")) as f:
        self.assertEqual(f.read(), "trace")

  def test_local_copy_keeps_the_mode_and_times_of_the_file_read(self):
    source = os.path.join(self.run_dir, "item", "cfg", "a.pb")
    os.chmod(source, 0o640)
    os.utime(source, ns=(1_000_000_000, 2_000_000_000))
    dest_root = self.create_tempdir().full_path
    sink_lib.upload_run(self.run_dir, dest_root)
    copied = os.stat(os.path.join(dest_root, "run1", "item", "cfg", "a.pb"))
    self.assertEqual(stat.S_IMODE(copied.st_mode), 0o640)
    self.assertEqual(copied.st_mtime_ns, 2_000_000_000)

  def test_local_copy_writes_manifests_last(self):
    with open(os.path.join(self.run_dir, "zz.txt"), "w") as f:
      f.write("z")
    written: list[str] = []
    real_open = os.open

    def recording_open(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
      if flags & os.O_WRONLY:
        written.append(os.path.basename(path))
      return real_open(path, flags, *args, **kwargs)

    dest_root = self.create_tempdir().full_path
    with mock.patch.object(os, "open", side_effect=recording_open):
      sink_lib.upload_run(self.run_dir, dest_root)
    self.assertEqual(written, ["a.pb", "zz.txt", "items.json"])

  @parameterized.parameters(
      "s3://bkt/x", "http://host/x", "file:///tmp/x", "GS://bkt", "gcs://bkt"
  )
  def test_unsupported_schemes_are_rejected(self, uri):
    cwd = self.create_tempdir().full_path
    with mock.patch.object(os, "getcwd", return_value=cwd):
      with self.assertRaisesRegex(sink_lib.SinkError, "unsupported output_uri"):
        sink_lib.upload_run(self.run_dir, uri)
      with self.assertRaisesRegex(sink_lib.SinkError, "unsupported output_uri"):
        sink_lib.validate_output_uri(uri)
    self.assertEmpty(os.listdir(cwd))

  def test_validate_output_uri_accepts_gcs_and_local_paths(self):
    sink_lib.validate_output_uri("gs://bkt/pre")
    sink_lib.validate_output_uri("/mnt/out")
    sink_lib.validate_output_uri("relative/dir")
    with self.assertRaisesRegex(ValueError, "names no bucket"):
      sink_lib.validate_output_uri("gs:///x")
    with self.assertRaisesRegex(ValueError, "empty"):
      sink_lib.validate_output_uri("")

  def test_gcs_upload_with_the_client_copies_manifests_last(self):
    for relative in ("results.json", "z_trace/t.pb", "a/b.pb"):
      path = os.path.join(self.run_dir, relative)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, "w") as f:
        f.write("x")
    storage = _FakeStorage()
    result = sink_lib.upload_run(
        self.run_dir, "gs://bkt", storage_module=storage
    )
    self.assertEqual(
        list(storage.uploads),
        [
            "run1/a/b.pb",
            "run1/item/cfg/a.pb",
            "run1/z_trace/t.pb",
            "run1/items.json",
            "run1/results.json",
        ],
    )
    self.assertEqual(result.num_files, 5)

  def test_kernel_result_and_run_record_are_copied_last(self):
    for relative in (
        "kernel_result.json",
        "xloop_run.json",
        "results.json",
        "item/kernel_result.json",
        "item/zz.pb",
        "zz_trace/t.pb",
    ):
      path = os.path.join(self.run_dir, relative)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, "w") as f:
        f.write("x")
    storage = _FakeStorage()
    sink_lib.upload_run(self.run_dir, "gs://bkt", storage_module=storage)
    self.assertEqual(
        list(storage.uploads),
        [
            "run1/item/cfg/a.pb",
            "run1/item/zz.pb",
            "run1/zz_trace/t.pb",
            "run1/item/kernel_result.json",
            "run1/items.json",
            "run1/results.json",
            "run1/xloop_run.json",
            "run1/kernel_result.json",
        ],
    )

  def test_gcs_upload_uses_the_shared_storage_client(self):
    client = _FakeStorage()
    self.enter_context(
        mock.patch.object(
            sink_lib,
            "_gcs_client_module",
            autospec=True,
            return_value=mock.sentinel.storage_module,
        )
    )
    get_client = self.enter_context(
        mock.patch.object(
            profile_io, "get_storage_client", autospec=True, return_value=client
        )
    )
    result = sink_lib.upload_run(self.run_dir, "gs://bkt")
    get_client.assert_called_once_with()
    self.assertEqual(result.method, "gcs_client")
    self.assertEqual(client.buckets, ["bkt"])
    self.assertEqual(
        list(client.uploads), ["run1/item/cfg/a.pb", "run1/items.json"]
    )

  @parameterized.named_parameters(
      ("credentials", _DefaultCredentialsError("no credentials"), "client"),
      ("forbidden", _ApiError(403, "Forbidden"), "upload"),
      ("not_found", _ApiError(404, "NotFound"), "upload"),
      ("other", RuntimeError("boom"), "upload"),
  )
  def test_client_errors_become_sink_errors(self, error, where):
    storage = _FakeStorage(
        client_error=error if where == "client" else None,
        upload_errors=[error] if where == "upload" else None,
    )
    with self.assertRaisesRegex(sink_lib.SinkError, type(error).__name__):
      sink_lib.upload_run(
          self.run_dir,
          "gs://bkt",
          storage_module=storage,
          sleep=lambda seconds: None,
      )

  def test_a_transient_client_error_is_retried(self):
    storage = _FakeStorage(upload_errors=[_ApiError(503, "ServiceUnavailable")])
    sleeps: list[float] = []
    result = sink_lib.upload_run(
        self.run_dir, "gs://bkt", storage_module=storage, sleep=sleeps.append
    )
    self.assertEqual(result.num_files, 2)
    self.assertLen(storage.uploads, 2)
    self.assertEqual(sleeps, [1.0])

  def test_a_lasting_transient_client_error_gives_up(self):
    storage = _FakeStorage(upload_errors=[ConnectionResetError("reset")] * 3)
    sleeps: list[float] = []
    with self.assertRaisesRegex(sink_lib.SinkError, "ConnectionResetError"):
      sink_lib.upload_run(
          self.run_dir, "gs://bkt", storage_module=storage, sleep=sleeps.append
      )
    self.assertEqual(sleeps, [1.0, 2.0])
    self.assertEmpty(storage.uploads)

  def test_a_local_read_error_is_not_wrapped(self):
    storage = _FakeStorage(upload_errors=[PermissionError("unreadable")])
    with self.assertRaises(PermissionError):
      sink_lib.upload_run(self.run_dir, "gs://bkt", storage_module=storage)

  def test_attempts_must_be_positive(self):
    with self.assertRaisesRegex(ValueError, "attempts"):
      sink_lib.upload_run(self.run_dir, "gs://bkt", attempts=0)

  def test_no_method_available_is_an_error(self):
    with self.assertRaisesRegex(sink_lib.SinkError, "install google-cloud"):
      sink_lib.upload_run(
          self.run_dir, "gs://bkt", use_client=False, which=lambda name: None
      )

  def test_missing_run_dir_is_an_error(self):
    with self.assertRaisesRegex(sink_lib.SinkError, "does not exist"):
      sink_lib.upload_run("/nonexistent/run", "/tmp")


if __name__ == "__main__":
  absltest.main()
