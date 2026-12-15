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
"""Copies a finished run's outputs to a durable location.

Pods, batch jobs and spot VMs often lose their local disk when the job ends,
and a pod log has a size limit that a trace exceeds. So `xloop run
--output_uri=...` copies the run directory to a Cloud Storage prefix or to a
mounted path after the run.

Cloud Storage uploads use the `google-cloud-storage` client library when it is
importable, else the `gcloud storage` or `gsutil` command, in that order.

Every method copies only the regular files under the run directory. Symlinks
and special files are skipped, so a link in the run directory cannot copy
files from outside it. The manifests at the run root (`items.json`,
`results.json`, `status.json`) are copied last, so a reader that sees a
manifest also sees the files that it names.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import functools
import importlib
import logging
import os
import re
import shutil
import stat
import subprocess
import time
from typing import Any, BinaryIO, TypeVar

_Callable = collections.abc.Callable
_Sequence = collections.abc.Sequence
_T = TypeVar("_T")

GCS_SCHEME = "gs://"

# Any `scheme://` prefix. Only `gs://` is supported. Without this check, a URI
# such as `s3://bucket` would be taken for the relative directory `s3:/bucket`.
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")

# Files at the run root that are written when the run ends. They are copied
# after every other file, in this order. The `kernel_result.json` of each item
# in a run of several items (`<item>/kernel_result.json`) is copied after the
# other files too, just before these.
MANIFEST_NAMES = (
    "items.json",
    "results.json",
    "status.json",
    "xloop_run.json",
    "kernel_result.json",
)
# The KernelResult file. Also a manifest. An item directory of a run can hold
# one too.
_KERNEL_RESULT_NAME = "kernel_result.json"

# Defaults for `upload_run`.
DEFAULT_ATTEMPTS = 3
DEFAULT_BACKOFF_S = 1.0
DEFAULT_COMMAND_TIMEOUT_S = 3600.0

# HTTP status codes of client library errors that a retry can fix.
_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})

# The longest part of a failed command's error output that is reported.
_MAX_STDERR_CHARS = 2000

# Flags of the opens that read a planned file. Platforms without one of
# these flags have no flag value to pass.
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _CLOEXEC
_SOURCE_FLAGS = (
    os.O_RDONLY | _NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | _CLOEXEC
)


@dataclasses.dataclass(frozen=True)
class _CopyTool:
  """A copy command to use when the client library is not available.

  Attributes:
    name: The command's name on PATH.
    sync: The argv prefix that copies a directory tree. It skips symlinks.
    exclude: The option that takes a regular expression of relative paths to
      skip, as `<exclude><regex>` if it ends in `=`, else as two arguments.
    copy: The argv prefix that copies one file.
  """

  name: str
  sync: tuple[str, ...]
  exclude: str
  copy: tuple[str, ...]


# Copy commands to try, in order. Both `rsync` commands take paths relative to
# the source root in their exclude pattern. `gcloud storage rsync` skips file
# symlinks by default, and `gsutil rsync -e` skips all symlinks. Excluded
# symlinks are also listed in the pattern, so a directory symlink is never
# followed either.
_CLI_TOOLS = (
    _CopyTool(
        name="gcloud",
        sync=("gcloud", "storage", "rsync", "--recursive", "--ignore-symlinks"),
        exclude="--exclude=",
        copy=("gcloud", "storage", "cp"),
    ),
    _CopyTool(
        name="gsutil",
        sync=("gsutil", "-m", "rsync", "-r", "-e"),
        exclude="-x",
        copy=("gsutil", "cp"),
    ),
)


class SinkError(RuntimeError):
  """A run's outputs could not be copied to the requested location."""


@dataclasses.dataclass(frozen=True)
class UploadResult:
  """What one upload did.

  Attributes:
    destination: The URI or path that now holds the run's outputs.
    method: How the files were copied: `local`, `gcs_client`, the name of the
      command that was used (`gcloud` or `gsutil`), or `none` if the run
      directory holds no regular file.
    num_files: Number of files copied.
  """

  destination: str
  method: str
  num_files: int

  def to_dict(self) -> dict[str, Any]:
    """Returns the result as a JSON-serializable dictionary."""
    return dataclasses.asdict(self)


def is_gcs_uri(uri: str) -> bool:
  """Whether `uri` names a Cloud Storage location."""
  return uri.startswith(GCS_SCHEME)


def split_gcs_uri(uri: str) -> tuple[str, str]:
  """Splits `gs://bucket/prefix` into the bucket and the prefix.

  Args:
    uri: A Cloud Storage URI.

  Returns:
    The bucket name and the object prefix, without leading or trailing
    slashes. The prefix is empty for a bare bucket.

  Raises:
    ValueError: If `uri` is not a `gs://` URI or names no bucket.
  """
  if not is_gcs_uri(uri):
    raise ValueError(f"not a Cloud Storage URI: {uri!r}")
  bucket, _, prefix = uri[len(GCS_SCHEME) :].partition("/")
  if not bucket:
    raise ValueError(f"Cloud Storage URI names no bucket: {uri!r}")
  return bucket, prefix.strip("/")


def validate_output_uri(output_uri: str) -> None:
  """Checks that `upload_run` can copy to `output_uri`.

  Args:
    output_uri: A `gs://bucket/prefix` URI, or a local or mounted directory.

  Raises:
    SinkError: If `output_uri` has a scheme other than `gs://`, such as
      `s3://`, `file://`, `gcs://` or `GS://`.
    ValueError: If `output_uri` is empty, or is a `gs://` URI that names no
      bucket.
  """
  if not output_uri:
    raise ValueError("output_uri is empty")
  if is_gcs_uri(output_uri):
    split_gcs_uri(output_uri)
  elif _SCHEME_RE.match(output_uri):
    raise SinkError(
        f"unsupported output_uri {output_uri!r}: use a {GCS_SCHEME} URI or a"
        " local path"
    )


def destination_for(output_uri: str, run_dir: str) -> str:
  """Returns where a run directory goes under `output_uri`.

  The run directory's base name is kept, so several runs can share one
  prefix.

  Args:
    output_uri: A `gs://` prefix or a local directory.
    run_dir: The run's output directory.

  Returns:
    The destination URI or path.
  """
  name = os.path.basename(os.path.normpath(os.path.abspath(run_dir)))
  if is_gcs_uri(output_uri):
    return output_uri.rstrip("/") + "/" + name
  return os.path.join(os.path.abspath(output_uri), name)


@dataclasses.dataclass(frozen=True)
class _UploadPlan:
  """What to copy from a run directory, and in which order.

  Attributes:
    files: Regular files to copy, relative to the run directory, with `/` as the
      separator. The manifests come last.
    manifests: The manifests among `files`.
    skipped: Symlinks and special files that are not copied, relative to the run
      directory. Directory symlinks end in `/`.
  """

  files: tuple[str, ...]
  manifests: tuple[str, ...]
  skipped: tuple[str, ...]


def _plan_upload(root: str) -> _UploadPlan:
  """Lists what to copy from `root` without following any symlink."""
  regular: list[str] = []
  skipped: list[str] = []
  for directory, dir_names, names in os.walk(root, followlinks=False):
    relative_dir = os.path.relpath(directory, root)
    prefix = "" if relative_dir == os.curdir else relative_dir + os.sep
    for name in dir_names:
      if os.path.islink(os.path.join(directory, name)):
        skipped.append(_posix(prefix + name) + "/")
    for name in names:
      mode = os.lstat(os.path.join(directory, name)).st_mode
      relative = _posix(prefix + name)
      if stat.S_ISREG(mode):
        regular.append(relative)
      else:
        skipped.append(relative)
  manifests = tuple(name for name in MANIFEST_NAMES if name in regular)
  item_results = sorted(
      name
      for name in regular
      if "/" in name and name.rsplit("/", 1)[1] == _KERNEL_RESULT_NAME
  )
  manifests = (*item_results, *manifests)
  others = sorted(name for name in regular if name not in manifests)
  return _UploadPlan(
      files=(*others, *manifests),
      manifests=manifests,
      skipped=tuple(sorted(skipped)),
  )


def _posix(relative: str) -> str:
  """Returns a relative path with `/` as the separator."""
  return relative.replace(os.sep, "/")


def _copy_local(run_dir: str, destination: str, plan: _UploadPlan) -> int:
  """Copies the run directory to a local or mounted path.

  Args:
    run_dir: The run's output directory.
    destination: The directory to copy to.
    plan: What to copy.

  Returns:
    The number of files copied.

  Raises:
    SinkError: If `destination` is inside the run directory, or a symlink is
      in the way of a file to write.
  """
  source = os.path.realpath(run_dir)
  target = os.path.realpath(destination)
  if target == source or target.startswith(source + os.sep):
    raise SinkError(
        f"output_uri {destination!r} is inside the run directory {run_dir!r}"
    )
  _make_dir_without_symlinks(destination)
  for relative in plan.files:
    parts = relative.split("/")
    directory = destination
    for part in parts[:-1]:
      directory = os.path.join(directory, part)
      _make_dir_without_symlinks(directory)
    _copy_file_without_symlinks(
        run_dir, relative, os.path.join(directory, parts[-1])
    )
  return len(plan.files)


def _make_dir_without_symlinks(path: str) -> None:
  """Creates the directory `path` unless it exists, refusing a symlink."""
  if os.path.islink(path):
    raise SinkError(f"refusing to write through the symlink {path!r}")
  os.makedirs(path, exist_ok=True)


def _open_source_without_symlinks(run_dir: str, relative: str) -> BinaryIO:
  """Opens a planned file for reading, through no symlink under `run_dir`.

  The plan skips symlinks and special files, but role code can swap a file
  or a directory for one after the plan is made. So each directory under
  `run_dir` is opened relative to its parent with O_NOFOLLOW, and the file
  is opened relative to its directory with O_NOFOLLOW and O_NONBLOCK and
  kept only if it is a regular file. A named pipe with no writer then cannot
  block the copy, and the copy never reads a file outside the run directory.
  `run_dir` itself can be a symlink: the user chose it.

  Args:
    run_dir: The run's output directory.
    relative: The planned file, relative to `run_dir`, with `/` separators.

  Returns:
    The open file, in binary mode.

  Raises:
    SinkError: If a directory or the file under `run_dir` is a symlink, or
      the file is not a regular file.
    OSError: If the file cannot be opened for another reason.
  """
  path = os.path.join(run_dir, *relative.split("/"))
  *parents, name = relative.split("/")
  dir_fd = os.open(run_dir, _DIRECTORY_FLAGS)
  try:
    for part in parents:
      try:
        next_fd = os.open(part, _DIRECTORY_FLAGS | _NOFOLLOW, dir_fd=dir_fd)
      except OSError as e:
        _raise_if_not_plain(part, dir_fd, path, e)
        raise
      os.close(dir_fd)
      dir_fd = next_fd
    try:
      fd = os.open(name, _SOURCE_FLAGS, dir_fd=dir_fd)
    except OSError as e:
      _raise_if_not_plain(name, dir_fd, path, e)
      raise
  finally:
    os.close(dir_fd)
  if not stat.S_ISREG(os.fstat(fd).st_mode):
    os.close(fd)
    raise SinkError(f"refusing to read {path!r}: not a regular file")
  return os.fdopen(fd, "rb")


def _raise_if_not_plain(
    name: str, dir_fd: int, path: str, error: OSError
) -> None:
  """Raises a `SinkError` if `name` in `dir_fd` is a symlink or special file.

  Args:
    name: The entry that could not be opened.
    dir_fd: Its directory.
    path: The planned file, for the message.
    error: The error of the open.

  Raises:
    SinkError: If `name` is a symlink, or neither a directory nor a regular
      file.
  """
  try:
    mode = os.lstat(name, dir_fd=dir_fd).st_mode
  except OSError:
    return
  if stat.S_ISLNK(mode):
    raise SinkError(f"refusing to read through the symlink {path!r}") from error
  if not stat.S_ISDIR(mode) and not stat.S_ISREG(mode):
    raise SinkError(f"refusing to read {path!r}: not a regular file") from error


def _copy_file_without_symlinks(
    run_dir: str, relative: str, target: str
) -> None:
  """Copies a planned file with its mode and times, through no symlink.

  Args:
    run_dir: The run's output directory.
    relative: The planned file, relative to `run_dir`, with `/` separators.
    target: The file to write.

  Raises:
    SinkError: If the source is not a regular file reached without a symlink
      (`_open_source_without_symlinks`), or `target` is a symlink.
  """
  if os.path.islink(target):
    raise SinkError(f"refusing to write through the symlink {target!r}")
  # O_NOFOLLOW also refuses a symlink created after the check above.
  flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _NOFOLLOW
  with _open_source_without_symlinks(run_dir, relative) as src:
    try:
      fd = os.open(target, flags, 0o666)
    except OSError as e:
      if os.path.islink(target):
        raise SinkError(
            f"refusing to write through the symlink {target!r}"
        ) from e
      raise
    with os.fdopen(fd, "wb") as dst:
      shutil.copyfileobj(src, dst)
      dst.flush()
      # The mode and times of the file that was read, not of whatever is at
      # its path now.
      source_stat = os.fstat(src.fileno())
      os.chmod(dst.fileno(), stat.S_IMODE(source_stat.st_mode))
      os.utime(
          dst.fileno(), ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns)
      )


def _gcs_client_module() -> Any:
  """Returns the Cloud Storage client module, or None if not installed.

  Looked up by name at run time: the client library is optional, so the
  engine has no build or install dependency on it.
  """
  try:
    return importlib.import_module("google.cloud.storage")
  except ImportError:
    return None


@dataclasses.dataclass(frozen=True)
class _Retry:
  """How often to try a step that can fail for a transient reason.

  Attributes:
    attempts: Number of tries, at least 1.
    backoff_s: Wait before the second try. The wait doubles for each later try.
    sleep: Waits for a number of seconds.
  """

  attempts: int
  backoff_s: float
  sleep: _Callable[[float], None]

  def wait(self, attempt: int) -> None:
    """Waits after the failed try number `attempt`, counted from 0."""
    self.sleep(self.backoff_s * 2**attempt)


def _is_transient(error: BaseException) -> bool:
  """Whether a client library error can go away on a retry."""
  if isinstance(error, (ConnectionError, TimeoutError)):
    return True
  # The client library's API errors carry the HTTP status in `code`. Its
  # exception classes are not imported, because the library is optional.
  return getattr(error, "code", None) in _TRANSIENT_HTTP_CODES


def _call_client(what: str, call: _Callable[[], _T], retry: _Retry) -> _T:
  """Calls the client library, retrying transient errors.

  Args:
    what: What the call does, for error messages.
    call: The call to make.
    retry: How often to try.

  Returns:
    What `call` returns.

  Raises:
    SinkError: If the call fails with an error that is not an `OSError`, such
      as a credentials, permission or API error, or with a transient error on
      the last try.
    OSError: If the call fails with an `OSError` that a retry cannot fix, such
      as a local file that cannot be read.
  """
  for attempt in range(retry.attempts):
    try:
      return call()
    # The library raises its own exception types (credentials, permission and
    # API errors), which this module cannot name.
    except Exception as e:  # pylint: disable=broad-exception-caught
      transient = _is_transient(e)
      if transient and attempt + 1 < retry.attempts:
        logging.warning("%s failed, retrying: %s", what, e)
        retry.wait(attempt)
        continue
      if isinstance(e, OSError) and not transient:
        raise
      raise SinkError(f"{what} failed: {type(e).__name__}: {e}") from e
  raise AssertionError("retry.attempts must be at least 1")


def _upload_file(blob: Any, run_dir: str, relative: str) -> None:
  """Uploads one planned file to `blob`, through no symlink.

  The file is opened again on each try, so a retry sends it from the start.

  Args:
    blob: A `google.cloud.storage.Blob`.
    run_dir: The run's output directory.
    relative: The planned file, relative to `run_dir`, with `/` separators.
  """
  with _open_source_without_symlinks(run_dir, relative) as f:
    blob.upload_from_file(f)


def _shared_storage_client() -> Any:
  """Returns the Cloud Storage client that the profile plugin also uses.

  `profile_io` gives the client an authorized session without mutual TLS,
  because pyOpenSSL does not work with urllib3 2.7 or newer.
  """
  # Imported here: `profile_io` logs a warning on import when the client
  # library is missing, and most runs do not upload.
  from xprof import profile_io  # pylint: disable=g-import-not-at-top

  return profile_io.get_storage_client()


def _upload_with_client(
    make_client: _Callable[[], Any],
    run_dir: str,
    destination: str,
    plan: _UploadPlan,
    retry: _Retry,
) -> int:
  """Uploads the planned files with the client library, in order.

  Args:
    make_client: Returns a `google.cloud.storage.Client`.
    run_dir: The run's output directory.
    destination: The `gs://` URI to upload to.
    plan: What to upload.
    retry: How often to try each call.

  Returns:
    The number of files uploaded.
  """
  bucket_name, prefix = split_gcs_uri(destination)
  bucket = _call_client(
      "connecting to Cloud Storage",
      lambda: make_client().bucket(bucket_name),
      retry,
  )
  uploaded = 0
  for relative in plan.files:
    name = f"{prefix}/{relative}" if prefix else relative
    path = os.path.join(run_dir, *relative.split("/"))
    blob = bucket.blob(name)
    _call_client(
        f"uploading {path!r} to {GCS_SCHEME}{bucket_name}/{name}",
        functools.partial(_upload_file, blob, run_dir, relative),
        retry,
    )
    uploaded += 1
  return uploaded


class _CommandError(Exception):
  """A copy command failed on every try."""


def _exclude_pattern(plan: _UploadPlan) -> str:
  """Returns a regular expression of the relative paths `rsync` must skip.

  It matches the manifests, which are copied one by one afterwards, and every
  skipped symlink or special file. A skipped directory symlink also matches
  every path below it.

  Args:
    plan: The upload plan.
  """
  alternatives = [re.escape(name) for name in MANIFEST_NAMES]
  # The `kernel_result.json` of an item, at any depth.
  alternatives.append(".+/" + re.escape(_KERNEL_RESULT_NAME))
  for relative in plan.skipped:
    if relative.endswith("/"):
      alternatives.append(re.escape(relative[:-1]) + "(?:/.*)?")
    else:
      alternatives.append(re.escape(relative))
  pattern = "^(?:" + "|".join(alternatives) + ")$"
  # `gcloud storage rsync --exclude` splits its value on commas.
  return pattern.replace(",", r"\x2c")


def _cli_commands(
    tool: _CopyTool, run_dir: str, destination: str, plan: _UploadPlan
) -> list[list[str]]:
  """Returns the commands that upload the plan with `tool`, in order.

  Paths are absolute, so no path can be read as an option.

  Args:
    tool: The copy command to use.
    run_dir: The run's output directory.
    destination: The `gs://` URI to upload to.
    plan: What to upload.
  """
  source = os.path.abspath(run_dir)
  commands: list[list[str]] = []
  if len(plan.files) > len(plan.manifests):
    pattern = _exclude_pattern(plan)
    if tool.exclude.endswith("="):
      exclude = [tool.exclude + pattern]
    else:
      exclude = [tool.exclude, pattern]
    commands.append([*tool.sync, *exclude, source, destination])
  for name in plan.manifests:
    commands.append(
        [*tool.copy, os.path.join(source, name), f"{destination}/{name}"]
    )
  return commands


def _run_command(
    argv: _Sequence[str],
    run: _Callable[..., Any],
    retry: _Retry,
    timeout_s: float,
) -> None:
  """Runs a copy command, retrying when it exits with an error.

  Args:
    argv: The command.
    run: Runs a command, with the `subprocess.run` signature.
    retry: How often to try.
    timeout_s: Time limit for each try.

  Raises:
    SinkError: If the command times out. A slow upload is not retried.
    _CommandError: If the command exits with an error on every try.
  """
  command = " ".join(argv)
  error = ""
  for attempt in range(retry.attempts):
    try:
      completed = run(
          list(argv),
          capture_output=True,
          text=True,
          check=False,
          timeout=timeout_s,
      )
    except subprocess.TimeoutExpired as e:
      raise SinkError(f"{command} timed out after {timeout_s:g} s") from e
    if completed.returncode == 0:
      return
    stderr = (completed.stderr or "").strip()[-_MAX_STDERR_CHARS:]
    error = f"{command} exited {completed.returncode}: {stderr}"
    if attempt + 1 < retry.attempts:
      logging.warning("Upload command failed, retrying: %s", error)
      retry.wait(attempt)
  raise _CommandError(error)


def _upload_with_cli(
    run_dir: str,
    destination: str,
    plan: _UploadPlan,
    which: _Callable[[str], str | None],
    run: _Callable[..., Any],
    retry: _Retry,
    timeout_s: float,
) -> str:
  """Uploads with the first copy command that works and returns its name.

  Args:
    run_dir: The run's output directory.
    destination: The `gs://` URI to upload to.
    plan: What to upload. Not empty.
    which: Looks up a command on PATH.
    run: Runs a command, with the `subprocess.run` signature.
    retry: How often to try each command.
    timeout_s: Time limit for each command.

  Returns:
    The name of the command that uploaded the files, `gcloud` or `gsutil`.

  Raises:
    SinkError: If no copy command is installed or none works.
  """
  errors: list[str] = []
  for tool in _CLI_TOOLS:
    if which(tool.name) is None:
      continue
    try:
      for argv in _cli_commands(tool, run_dir, destination, plan):
        _run_command(argv, run, retry, timeout_s)
    except _CommandError as e:
      errors.append(str(e))
      continue
    return tool.name
  if errors:
    raise SinkError("upload failed: " + "; ".join(errors))
  raise SinkError(
      "cannot upload to Cloud Storage: install google-cloud-storage, or put"
      " `gcloud` or `gsutil` on PATH"
  )


def upload_run(
    run_dir: str,
    output_uri: str,
    *,
    storage_module: Any = None,
    use_client: bool = True,
    which: _Callable[[str], str | None] = shutil.which,
    run: _Callable[..., Any] = subprocess.run,
    attempts: int = DEFAULT_ATTEMPTS,
    backoff_s: float = DEFAULT_BACKOFF_S,
    sleep: _Callable[[float], None] = time.sleep,
    command_timeout_s: float = DEFAULT_COMMAND_TIMEOUT_S,
) -> UploadResult:
  """Copies a finished run directory to `output_uri`.

  Only regular files are copied: symlinks and special files are skipped. The
  manifests at the run root are copied last.

  Args:
    run_dir: The run's output directory.
    output_uri: A `gs://bucket/prefix` URI, or a local or mounted directory. The
      run directory's base name is appended.
    storage_module: The `google.cloud.storage` module to use. For tests; `None`
      imports it.
    use_client: Try the client library before the copy commands.
    which: Looks up a command on PATH. For tests.
    run: Runs a command, with the `subprocess.run` signature. For tests.
    attempts: Number of tries for each Cloud Storage call or copy command. The
      client library is retried only for transient errors. A copy command is
      retried whenever it exits with an error, but not when it times out.
    backoff_s: Wait before the second try. The wait doubles for each later try.
    sleep: Waits for a number of seconds. For tests.
    command_timeout_s: Time limit for each copy command.

  Returns:
    What was copied and how.

  Raises:
    SinkError: If the run directory is missing, `output_uri` has an unsupported
      scheme, a symlink is in the way of a local copy, or no copy method works.
      Cloud Storage client errors other than `OSError` are raised as this
      error.
    ValueError: If `output_uri` is empty or names no bucket, or `attempts` is
      less than 1.
    OSError: If a local file cannot be read or written.
  """
  validate_output_uri(output_uri)
  if attempts < 1:
    raise ValueError(f"attempts must be at least 1, got {attempts}")
  if not os.path.isdir(run_dir):
    raise SinkError(f"run directory {run_dir!r} does not exist")
  destination = destination_for(output_uri, run_dir)
  plan = _plan_upload(run_dir)
  if plan.skipped:
    logging.info(
        "Not copying %d symlinks or special files from %s",
        len(plan.skipped),
        run_dir,
    )

  if not is_gcs_uri(output_uri):
    count = _copy_local(run_dir, destination, plan)
    return UploadResult(destination, "local", count)

  split_gcs_uri(destination)  # Validates the bucket name.
  if not plan.files:
    return UploadResult(destination, "none", 0)
  retry = _Retry(attempts=attempts, backoff_s=backoff_s, sleep=sleep)
  if use_client:
    storage = storage_module or _gcs_client_module()
    if storage is not None:
      # A module that a test passes in makes its own client.
      make_client = storage.Client if storage_module else _shared_storage_client
      count = _upload_with_client(
          make_client, run_dir, destination, plan, retry
      )
      return UploadResult(destination, "gcs_client", count)
  method = _upload_with_cli(
      run_dir, destination, plan, which, run, retry, command_timeout_s
  )
  return UploadResult(destination, method, len(plan.files))
