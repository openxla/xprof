"""Copies remote trace inputs (gs:// paths) to a local cache for the CLI.

The local trace client reads traces with local file APIs, so it cannot read a
`gs://` path. `stage_inputs` copies the trace files that a CLI call needs to a
local cache directory and returns local paths that the client can read.
"""

from collections.abc import Callable
import dataclasses
import getpass
import os
import pathlib
import shutil
import stat
import tempfile
import time
from typing import Any

from etils import epath

# Path prefixes that `stage_inputs` copies to the local cache.
_REMOTE_PREFIXES = ("gs://",)

# File name suffixes of XSpace trace files.
_TRACE_SUFFIXES = (".xplane.pb", ".xspace.pb")

# File name suffixes that the CLI reads from a trace directory: XSpace traces
# and the HLO protos that some HLO tools read next to them.
_STAGED_SUFFIXES = (*_TRACE_SUFFIXES, ".hlo_proto.pb")

# Directory levels below the given path that are searched for trace files. A
# TensorBoard log directory keeps traces at `plugins/profile/<run>/<file>`.
_MAX_SEARCH_DEPTH = 4

# Local copies older than this are deleted when the CLI next stages a remote
# path.
_CACHE_MAX_AGE_SECONDS = 7 * 24 * 60 * 60

# Opens a path string (such as "gs://bucket/dir") as an `epath.Path`.
PathFactory = Callable[[str], epath.Path]


@dataclasses.dataclass(frozen=True, kw_only=True)
class StagedInputs:
  """Local replacements for the `--logdir` and session values of a call.

  Attributes:
    logdir: The local log directory, or None if the call had no `--logdir`.
    session: The local session path, or the session value unchanged if it was
      not a remote path.
  """

  logdir: str | None
  session: Any


def is_remote_path(path: Any) -> bool:
  """Returns True if `path` is a string with a remote prefix such as gs://."""
  return isinstance(path, str) and path.startswith(_REMOTE_PREFIXES)


def _default_cache_root() -> pathlib.Path:
  """Returns the per-user directory that holds copies of remote traces."""
  return (
      pathlib.Path(tempfile.gettempdir())
      / f"xprof_cli_remote_{getpass.getuser()}"
  )


def _ensure_private_dir(path: pathlib.Path) -> None:
  """Creates `path` with mode 0o700 and checks that the current user owns it.

  The cache root is in the shared temporary directory, so another local user
  could create it first or put a symlink there.

  Args:
    path: The directory to create or check.

  Raises:
    PermissionError: If `path` is a symlink, is not a directory, or (on POSIX)
      belongs to another user.
  """
  path.mkdir(mode=0o700, parents=True, exist_ok=True)
  info = os.lstat(path)
  if not stat.S_ISDIR(info.st_mode):
    raise PermissionError(f"Remote trace cache '{path}' is not a directory.")
  if hasattr(os, "getuid") and info.st_uid != os.getuid():
    raise PermissionError(
        f"Remote trace cache '{path}' belongs to another user."
    )
  if stat.S_IMODE(info.st_mode) & 0o077:
    os.chmod(path, 0o700)


def _local_path(uri: str, cache_root: pathlib.Path) -> pathlib.Path:
  """Returns the local copy path of a remote path.

  The cache mirrors the remote layout (`gs://bucket/a/b` becomes
  `<cache_root>/bucket/a/b`), so all forms of a call that name the same remote
  files share one copy, and a trace directory keeps its own name.

  Args:
    uri: The remote path.
    cache_root: The local cache root.

  Raises:
    FileNotFoundError: If the path is empty, has a `..` part, or does not
      point below the cache root.
  """
  relative = uri.split("://", 1)[1].strip("/")
  local = cache_root / relative
  resolved_local = local.resolve()
  resolved_root = cache_root.resolve()
  if (
      not relative
      or ".." in relative.split("/")
      or not resolved_local.is_relative_to(resolved_root)
      or resolved_local == resolved_root
  ):
    raise FileNotFoundError(f"Invalid remote trace path '{uri}'.")
  return local


def _remove_stale_files(cache_root: pathlib.Path, now: float) -> None:
  """Deletes cached files older than `_CACHE_MAX_AGE_SECONDS`.

  Args:
    cache_root: The local cache root.
    now: The current time, in seconds since the epoch.
  """
  for directory, _, file_names in os.walk(cache_root):
    for file_name in file_names:
      path = pathlib.Path(directory) / file_name
      try:
        info = path.lstat()
        if now - info.st_mtime > _CACHE_MAX_AGE_SECONDS:
          path.unlink()
      except OSError:
        continue


def _list_trace_files(root: epath.Path) -> list[tuple[str, epath.Path]]:
  """Finds the trace files below a remote directory.

  Args:
    root: The remote directory.

  Returns:
    Pairs of a `/`-separated path relative to `root` and the remote file.
  """
  found: list[tuple[str, epath.Path]] = []
  pending: list[tuple[epath.Path, tuple[str, ...]]] = [(root, ())]
  while pending:
    directory, parts = pending.pop()
    for child in directory.iterdir():
      if child.name.endswith(_STAGED_SUFFIXES):
        found.append(("/".join((*parts, child.name)), child))
      elif len(parts) < _MAX_SEARCH_DEPTH and child.is_dir():
        pending.append((child, (*parts, child.name)))
  return sorted(found, key=lambda item: item[0])


def _copy_file(source: epath.Path, destination: pathlib.Path) -> None:
  """Copies one remote file to a local path, unless a same-size copy exists.

  Args:
    source: The remote file.
    destination: The local file to write.
  """
  size = source.stat().length
  try:
    info = destination.stat()
    if stat.S_ISREG(info.st_mode) and info.st_size == size:
      # Mark the copy as used, so that stale-file cleanup in another process
      # does not delete it while this call reads it.
      os.utime(destination, None)
      return
  except FileNotFoundError:
    # No copy yet, or cleanup in another process deleted it: copy it again.
    pass
  destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
  # Each call writes its own temporary file, so two processes that copy the
  # same file do not write to the same partial file.
  writer = tempfile.NamedTemporaryFile(
      dir=destination.parent,
      prefix=f"{destination.name}.",
      suffix=".partial",
      delete=False,
  )
  partial = pathlib.Path(writer.name)
  try:
    with writer, source.open("rb") as reader:
      shutil.copyfileobj(reader, writer)
    os.replace(partial, destination)
  except BaseException:
    partial.unlink(missing_ok=True)
    raise


def _stage_directory(
    remote: epath.Path, uri: str, local_dir: pathlib.Path
) -> pathlib.Path:
  """Copies the trace files below a remote directory.

  Args:
    remote: The remote directory.
    uri: The remote directory as a string, for error messages.
    local_dir: The local directory that receives the copies.

  Returns:
    `local_dir`.

  Raises:
    FileNotFoundError: If the directory has no trace files.
  """
  staged_files = _list_trace_files(remote)
  if not any(
      relative_path.endswith(_TRACE_SUFFIXES)
      for relative_path, _ in staged_files
  ):
    raise FileNotFoundError(
        f"No .xplane.pb or .xspace.pb files found in directory '{uri}'"
        " (DATA_ABSENT)."
    )
  for relative_path, remote_file in staged_files:
    _copy_file(remote_file, local_dir / relative_path)
  return local_dir


def _stage_tree(
    uri: str, cache_root: pathlib.Path, path_factory: PathFactory
) -> pathlib.Path:
  """Copies a remote trace file, or the trace files below a remote directory.

  Args:
    uri: The remote file or directory.
    cache_root: The local cache root.
    path_factory: Opens `uri` as an `epath.Path`.

  Returns:
    The local copy of the file or directory.

  Raises:
    FileNotFoundError: If `uri` does not exist or a directory has no trace
      files.
  """
  local = _local_path(uri, cache_root)
  remote = path_factory(uri)
  if remote.is_dir():
    return _stage_directory(remote, uri, local)
  if not remote.exists():
    raise FileNotFoundError(f"Trace path '{uri}' does not exist.")
  _copy_file(remote, local)
  return local


def _stage_run(
    logdir_uri: str,
    run: str,
    cache_root: pathlib.Path,
    path_factory: PathFactory,
) -> pathlib.Path:
  """Copies one run of a remote log directory and returns the local logdir.

  The run keeps its path relative to the log directory, so the local client
  finds it from the returned log directory and the unchanged run name.

  Args:
    logdir_uri: The remote log directory.
    run: The run name (session) inside the log directory.
    cache_root: The local cache root.
    path_factory: Opens a path as an `epath.Path`.

  Returns:
    The local log directory.

  Raises:
    FileNotFoundError: If no run directory with that name exists.
  """
  local_logdir = _local_path(logdir_uri, cache_root)
  base = logdir_uri.rstrip("/")
  for relative_run in (f"plugins/profile/{run}", run):
    run_uri = f"{base}/{relative_run}"
    local_run = local_logdir / relative_run
    if not local_run.resolve().is_relative_to(local_logdir.resolve()):
      raise FileNotFoundError(f"Invalid run name {run!r} for {logdir_uri}")
    remote_run = path_factory(run_uri)
    if remote_run.is_dir():
      _stage_directory(remote_run, run_uri, local_run)
      return local_logdir
  raise FileNotFoundError(
      f"Run directory not found for session {run!r} in {logdir_uri}"
  )


def _is_run_name(session: Any) -> bool:
  """Returns True if `session` names a run rather than a path."""
  return (
      isinstance(session, str)
      and session not in ("", ".", "..")
      and not any(sep in session for sep in ("/", "\\"))
  )


def stage_inputs(
    logdir: str | None,
    session: Any,
    *,
    cache_root: pathlib.Path | None = None,
    path_factory: PathFactory | None = None,
) -> StagedInputs:
  """Replaces remote `--logdir` and session values with local copies.

  A remote session path is copied and replaced with its local copy. A remote
  log directory with a run name as the session is copied for that run only.
  A remote log directory without a run name is copied whole (trace files
  only, up to 4 directory levels deep). When the session is a remote path,
  only the session is copied, and the returned log directory is None, because
  the local session path is complete. The cache mirrors the remote layout,
  so a trace directory keeps its name and the three forms share copies. Files
  that already have a same-size local copy are not copied again, and copies
  older than 7 days are deleted.

  Args:
    logdir: The `--logdir` value, or None.
    session: The session value of the call (a run name, a path, or None).
    cache_root: The local cache root. None uses a per-user directory in the
      system temporary directory.
    path_factory: Opens a path as an `epath.Path`. None uses `epath.Path`
      itself, which reads gs:// paths through gcsfs.

  Returns:
    The local values. Values that are not remote are returned unchanged.

  Raises:
    FileNotFoundError: If a remote path or run does not exist, or has no trace
      files.
  """
  if not is_remote_path(session) and not is_remote_path(logdir):
    return StagedInputs(logdir=logdir, session=session)
  root = cache_root if cache_root is not None else _default_cache_root()
  _ensure_private_dir(root)
  _remove_stale_files(root, time.time())
  factory = path_factory if path_factory is not None else epath.Path
  if is_remote_path(session):
    # The local copy of the session is a complete trace path, so the log
    # directory is not needed and is not copied.
    session = str(_stage_tree(session, root, factory))
    if is_remote_path(logdir):
      logdir = None
  elif logdir is not None and is_remote_path(logdir):
    if _is_run_name(session):
      logdir = str(_stage_run(logdir, session, root, factory))
    else:
      logdir = str(_stage_tree(logdir, root, factory))
  return StagedInputs(logdir=logdir, session=session)
