"""Decorators for caching."""

import atexit
import collections
from collections.abc import Callable, Collection, Sequence
import contextlib
import copy
import functools
import getpass
import hashlib
import json
import pathlib
import random
import sqlite3
import sys
import tempfile
import textwrap
import threading
import time
from typing import Any, TypeVar

from absl import logging

from xprof import profile_io

_T = TypeVar("_T")

_UNKNOWN = object()

_CUSTOM_CALL_TUNE_DOC: str = (
    "https://openxla.org/xprof/custom_call_profiling#how-to-tune"
)

# Flags a re-capture needs when LLO data is absent. Exposed as structured
# fields in LLO_DATA_ABSENT responses so callers do not have to parse the
# remediation prose to tell the required flag from the optional one.
LLO_DATA_ABSENT_REQUIRED_FLAGS: tuple[str, ...] = (
    "--xla_xprof_register_llo_debug_info=true",
)
# Optional: adds fine-grained runtime LLO detail but bloats traces and can
# overflow the trace buffer (see docs/custom_call_profiling.md).
LLO_DATA_ABSENT_OPTIONAL_FLAGS: tuple[str, ...] = (
    "--xla_xprof_enable_custom_call_tracing=true",
)

LLO_DATA_ABSENT_REMEDIATION: str = (
    "To enable LLO tracing, ensure the workload is executed with"
    f' LIBTPU_INIT_ARGS="{" ".join(LLO_DATA_ABSENT_REQUIRED_FLAGS)}"'
    " exported strictly BEFORE 'import jax'. Adding"
    f" {' '.join(LLO_DATA_ABSENT_OPTIONAL_FLAGS)} captures fine-grained"
    " runtime LLO details and increases trace size; if trace buffer overflow"
    " drops events, tune the vtrace frequency flag"
    " (trace_best_effort_frequency / trace_guaranteed_frequency in"
    f" xla_tpu_bundle_instrumentation_options; see {_CUSTOM_CALL_TUNE_DOC})."
    " Prerequisites: Python 3.11+ (Python 3.12 recommended via uv),"
    " JAX >= 0.11.0 (default Cloud TPU VM images running Python 3.10 cap JAX"
    " at 0.6.2 and lack LLO flag support), and xprof >= 2.24.0"
    " ('pip install -U xprof')."
)


def llo_data_absent_response(error: str) -> dict[str, Any]:
  """Builds the UNAVAILABLE / LLO_DATA_ABSENT response payload.

  Args:
    error: Tool-specific description of what failed.

  Returns:
    A dict with `status`, `reason`, `error`, the prose `remediation`, and the
    machine-readable `required_flags` / `optional_flags` lists. A re-capture
    needs exactly `required_flags`; `optional_flags` trade trace size for
    extra runtime detail.
  """
  return dict(
      status="UNAVAILABLE",
      reason="LLO_DATA_ABSENT",
      error=error,
      remediation=LLO_DATA_ABSENT_REMEDIATION,
      required_flags=list(LLO_DATA_ABSENT_REQUIRED_FLAGS),
      optional_flags=list(LLO_DATA_ABSENT_OPTIONAL_FLAGS),
  )


_STDERR_NOTES = threading.local()


def emit_stderr_note(note: str) -> None:
  """Writes a side-channel note to stderr and records it for cache replay."""
  sys.stderr.write(note)
  notes = getattr(_STDERR_NOTES, "notes", None)
  if isinstance(notes, list):
    notes.append(note)


def build_truncation_fields(
    *,
    total_records: int,
    returned_records: int,
    truncated: bool | None = None,
    top_level_records: int | None = None,
    total_field: str | None = None,
    total_value: float | None = None,
    ndigits: int = 4,
) -> dict[str, Any]:
  """Builds standardized truncation and un-sliced total fields for CLI tables."""
  fields: dict[str, Any] = {
      "truncated": (
          returned_records < total_records
          if truncated is None
          else bool(truncated)
      ),
      "total_records": total_records,
      "returned_records": returned_records,
  }
  if top_level_records is not None:
    fields["top_level_records"] = top_level_records
  if total_field is not None:
    fields[total_field] = (
        round(float(total_value), ndigits) if total_value is not None else None
    )
  return fields


def is_rpc_exception(exception: BaseException) -> bool:
  """Returns True if `exception` is an RPCException."""
  return exception.__class__.__name__ == "RPCException"


_FINGERPRINT_CACHE_MAXSIZE = 1024
_FINGERPRINT_MEM_CACHE: collections.OrderedDict[Any, str] = (
    collections.OrderedDict()
)


class Cache:
  """A minimal, persistent, SQLite-backed cache.

  Attributes:
    directory: The directory where the database file is stored.
    db_path: The full path to the SQLite database file.
  """

  UNKNOWN = _UNKNOWN

  def __init__(self, directory: pathlib.Path, **kwargs):
    """Initializes the instance.

    Args:
      directory: The directory where the database file will be stored.
      **kwargs: Unused parameters absorbed for compatibility.
    """
    self._size_limit = kwargs.get("size_limit")
    self.directory = directory
    self.db_path = directory / "cache.db"
    self._lock = threading.RLock()
    self._mem_cache: dict[str, tuple[Any, float | None, float]] = {}
    self._conn: sqlite3.Connection | None = None
    self._init_db()

  def _init_db(self):
    """Initializes the SQLite database and table, pruning expired entries."""
    with self._lock:
      self._mem_cache.clear()
      _FINGERPRINT_MEM_CACHE.clear()
      if self._conn is not None:
        try:
          self._conn.close()
        except sqlite3.Error:
          pass
        self._conn = None
      self.directory.mkdir(parents=True, exist_ok=True)
      with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(textwrap.dedent("""
          CREATE TABLE IF NOT EXISTS cache (
            key TEXT PRIMARY KEY,
            value TEXT,
            expire REAL,
            set_time REAL
          )
        """))
        # Prune expired entries on startup. This is best effort, like every
        # other cache write: another process may hold the write lock.
        try:
          conn.execute(
              "DELETE FROM cache WHERE expire IS NOT NULL AND expire < ?",
              (time.time(),),
          )
          conn.commit()
        except sqlite3.OperationalError:
          pass

  def _get_conn(self):
    """Returns a SQLite connection configured with WAL mode."""
    conn = sqlite3.connect(self.db_path)
    try:
      conn.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.Error:
      pass
    return conn

  def _get_persistent_conn(self) -> sqlite3.Connection:
    """Returns a reusable persistent connection for fast reads/writes."""
    with self._lock:
      if self._conn is None or not self.db_path.exists():
        if not self.db_path.exists():
          self._init_db()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        try:
          self._conn.execute("PRAGMA journal_mode=WAL")
          self._conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.Error:
          pass
      return self._conn

  def flush(self) -> None:
    """No-op retained for backwards compatibility (writes are immediate)."""
    return

  def get(self, key: str, default: Any = _UNKNOWN) -> Any:
    """Retrieves a value from the cache."""
    res, _ = self.get_with_metadata(key, default=default)
    return res

  def get_with_metadata(
      self, key: str, default: Any = _UNKNOWN
  ) -> tuple[Any, float | None]:
    """Retrieves value and set_time metadata from the cache."""
    with self._lock:
      mem_entry = self._mem_cache.get(key)
      if mem_entry is not None:
        val, expire, set_time = mem_entry
        if expire is not None and expire < time.time():
          self._mem_cache.pop(key, None)
        elif self.db_path.exists():
          return copy.deepcopy(val), set_time
        else:
          self._mem_cache.clear()

      try:
        conn = self._get_persistent_conn()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT value, expire, set_time FROM cache WHERE key = ?", (key,)
        )
        row = cursor.fetchone()
        if row is None:
          return default, None
        value_str, expire, set_time = row
        if expire is not None and expire < time.time():
          self.delete(key)
          return default, None
        if value_str is None:
          return default, None
        try:
          parsed = json.loads(value_str)
          self._mem_cache[key] = (parsed, expire, set_time)
          return copy.deepcopy(parsed), set_time
        except json.JSONDecodeError:
          self.delete(key)
          return default, None
      except sqlite3.Error:
        return default, None

  def set(self, key: str, value: Any, expire: float | None = None, **kwargs):
    """Stores a value in the cache."""
    del kwargs  # Unused absorbed for compatibility.
    if _is_error_payload(value):
      return

    # This will raise a TypeError if the value is bytes (not JSON serializable).
    val_str = json.dumps(value)
    canonical_val = json.loads(val_str)
    now = time.time()
    expire_time = now + expire if expire is not None else None
    with self._lock:
      self._mem_cache[key] = (canonical_val, expire_time, now)
      try:
        conn = self._get_persistent_conn()
        conn.execute(
            "INSERT OR REPLACE INTO cache (key, value, expire, set_time)"
            " VALUES (?, ?, ?, ?)",
            (key, val_str, expire_time, now),
        )
        conn.commit()
      except sqlite3.Error:
        pass

  def delete(self, key: str):
    """Deletes a key from the cache."""
    with self._lock:
      self._mem_cache.pop(key, None)
      try:
        conn = self._get_persistent_conn()
        conn.execute("DELETE FROM cache WHERE key = ?", (key,))
        conn.commit()
      except sqlite3.Error:
        pass

  @contextlib.contextmanager
  def transact(self):
    """Acquires a transaction lock on the database.

    Yields:
      The connection that holds the lock. Reads and writes that belong to the
      transaction must use it: `get` and `set` use another connection, whose
      writes wait for this lock until they time out.
    """
    with self._lock:
      conn = self._get_conn()
      try:
        conn.execute("BEGIN IMMEDIATE")
        try:
          yield conn
          conn.commit()
        except Exception:
          if conn.in_transaction:
            conn.rollback()
          raise
      finally:
        conn.close()

  def close(self) -> None:
    """Closes the persistent cache connection."""
    with self._lock:
      if self._conn is not None:
        try:
          self._conn.close()
        except sqlite3.Error:
          pass
        self._conn = None


def _is_error_payload(value: Any) -> bool:
  """Checks if a payload represents an error that should not be cached."""
  if isinstance(value, dict):
    return "error" in value or value.get("status") in (
        "ERROR",
        "INTERNAL_ERROR",
    )
  if isinstance(value, str):
    val_strip = value.strip()
    if val_strip.startswith("{") and val_strip.endswith("}"):
      try:
        data = json.loads(val_strip)
        if isinstance(data, dict):
          return "error" in data or data.get("status") in (
              "ERROR",
              "INTERNAL_ERROR",
          )
      except (json.JSONDecodeError, TypeError):
        pass
  return False


@functools.lru_cache(maxsize=1)
def _get_xprof_version() -> str:
  """Retrieves the xprof version string for cache key versioning."""
  try:
    import importlib.metadata  # pylint: disable=g-import-not-at-top

    return importlib.metadata.version("xprof")
  except Exception:  # pylint: disable=broad-except
    pass
  try:
    for mod_name in (
        "google3.third_party.xprof.plugin.xprof.version",
        "xprof.version",
    ):
      if mod_name in sys.modules:
        mod = sys.modules[mod_name]
        return getattr(mod, "__version__", "unknown")
    import importlib  # pylint: disable=g-import-not-at-top

    for mod_name in (
        "google3.third_party.xprof.plugin.xprof.version",
        "xprof.version",
    ):
      try:
        mod = importlib.import_module(mod_name)
        return getattr(mod, "__version__", "unknown")
      except Exception:  # pylint: disable=broad-except
        pass
  except Exception:  # pylint: disable=broad-except
    pass
  return "unknown"


_RESOLUTION_CACHE_MAXSIZE = 256
_RESOLUTION_MEM_CACHE: collections.OrderedDict[
    tuple[str, str], pathlib.Path | str | None
] = collections.OrderedDict()
_PATH_PARAM_NAMES: frozenset[str] = frozenset({
    "session_id",
    "path",
    "run_dir",
    "trace_path",
    "input_path",
    "source",
    "logdir",
    "paths",
    "file_path",
    "dir_path",
})


def _looks_like_path_or_uri(val: Any) -> bool:
  """Returns True if `val` looks like a local filesystem path or GCS URI."""
  if isinstance(val, pathlib.Path):
    return True
  if not isinstance(val, str) or not val:
    return False
  if val.startswith(("/", "./", "../", "~/", "gs://")):
    return True
  if val.endswith((".pb", ".json", ".json.gz", ".parquet")):
    return True
  return _safe_path_exists(val)


def _resolved_path_still_exists(resolved: pathlib.Path | str) -> bool:
  """Returns True if a previously resolved local or GCS path still exists."""
  if isinstance(resolved, str) and resolved.startswith("gs://"):
    try:
      if resolved.rstrip("/").endswith(profile_io.TRACE_SUFFIXES):
        return profile_io.gcs_blob_exists(resolved)
      return profile_io.gcs_prefix_exists(resolved)
    except Exception:  # pylint: disable=broad-except
      return False
  try:
    return pathlib.Path(resolved).exists()
  except (OSError, RuntimeError, ValueError):
    return False


def _get_active_client_logdir() -> Any:
  """Returns the active client's `_logdir` if an xprof client is loaded."""
  mod_names = ("xprof.cli.internal.oss.xprof_client",)
  for mod_name in mod_names:
    mod = sys.modules.get(mod_name)
    if mod is None:
      continue
    get_client_fn = getattr(mod, "get_client", None)
    if callable(get_client_fn):
      try:
        client = get_client_fn()
        logdir = getattr(client, "_logdir", None)
        if logdir:
          return logdir
      except Exception:  # pylint: disable=broad-except
        pass
  return None


def _resolve_session_path_via_client(val: str) -> pathlib.Path | str | None:
  """Dynamically resolves a session ID against the active xprof client if present."""
  mod_names = ("xprof.cli.internal.oss.xprof_client",)
  for mod_name in mod_names:
    client = None
    try:
      if mod_name in sys.modules:
        mod = sys.modules[mod_name]
      else:
        import importlib  # pylint: disable=g-import-not-at-top

        mod = importlib.import_module(mod_name)
      get_client_fn = getattr(mod, "get_client", None)
      if callable(get_client_fn):
        client = get_client_fn()
    except Exception:  # pylint: disable=broad-except
      client = None

    logdir = getattr(client, "_logdir", None) if client else None
    if client and logdir and hasattr(client, "get_run_dir"):
      # Do not cache empty/logdir-root queries ("latest run" can change).
      cacheable = bool(val) and str(val).rstrip("/") != str(logdir).rstrip("/")
      cache_key = (str(logdir), val)
      if cacheable and cache_key in _RESOLUTION_MEM_CACHE:
        cached_entry = _RESOLUTION_MEM_CACHE[cache_key]
        if cached_entry is not None and _resolved_path_still_exists(
            cached_entry
        ):
          _RESOLUTION_MEM_CACHE.move_to_end(cache_key)
          return cached_entry
        _RESOLUTION_MEM_CACHE.pop(cache_key, None)
      try:
        resolved = client.get_run_dir(val)
        result: pathlib.Path | str | None = None
        if isinstance(resolved, str) and resolved.startswith("gs://"):
          result = resolved
        elif resolved and pathlib.Path(resolved).exists():
          result = pathlib.Path(resolved)
        if cacheable and result is not None:
          _RESOLUTION_MEM_CACHE[cache_key] = result
          _RESOLUTION_MEM_CACHE.move_to_end(cache_key)
          while len(_RESOLUTION_MEM_CACHE) > _RESOLUTION_CACHE_MAXSIZE:
            _RESOLUTION_MEM_CACHE.popitem(last=False)
        return result
      except Exception:  # pylint: disable=broad-except
        pass
  return None


def _hash_local_file(hasher: "hashlib._Hash", path_obj: pathlib.Path) -> bool:
  """Updates `hasher` with local file size and boundary bytes."""
  try:
    if not path_obj.is_file():
      return False
    st = path_obj.stat()
    hasher.update(f"{path_obj.name}:{st.st_size}:".encode("utf-8"))
    with open(path_obj, "rb") as fp:
      hasher.update(fp.read(64 * 1024))
      if st.st_size > 128 * 1024:
        fp.seek(-64 * 1024, 2)
        hasher.update(fp.read(64 * 1024))
    return True
  except (OSError, ValueError):
    return False


def _hash_gcs_blob(hasher: "hashlib._Hash", blob: Any) -> None:
  """Updates `hasher` with stable GCS blob metadata."""
  hasher.update(
      f"{blob.name}:{blob.size}:{blob.generation}:{blob.md5_hash}:".encode(
          "utf-8"
      )
  )


def _compute_gcs_fingerprint(
    val: Any, xspace_paths: Sequence[str] | None = None
) -> str:
  """Computes a fingerprint for `gs://` trace paths using blob metadata."""
  if profile_io.storage is None:
    logging.warning(
        "Skipping GCS fingerprint for %s: google-cloud-storage is not"
        " installed.",
        val,
    )
    return "NO_TRACE_INPUTS" if xspace_paths else "NONEXISTENT"
  try:
    storage_client = profile_io.get_storage_client()
  except Exception as e:  # pylint: disable=broad-except
    logging.warning(
        "Failed to initialize GCS storage client for %s: %s", val, e
    )
    return "NO_TRACE_INPUTS" if xspace_paths else "NONEXISTENT"

  hasher = hashlib.sha256()
  matched = 0
  try:
    if xspace_paths:
      for p in sorted(str(x) for x in xspace_paths):
        if not profile_io.is_gcs_path(p):
          if _hash_local_file(hasher, pathlib.Path(p)):
            matched += 1
          continue
        bucket_name, blob_path = profile_io.parse_gcs_path(p)
        if not bucket_name or not blob_path:
          continue
        blob = storage_client.bucket(bucket_name).get_blob(blob_path)
        if blob is None:
          continue
        _hash_gcs_blob(hasher, blob)
        matched += 1
      return f"gcs:{hasher.hexdigest()[:16]}" if matched else "NO_TRACE_INPUTS"

    gcs_val = str(val).rstrip("/")
    bucket_name, blob_path = profile_io.parse_gcs_path(gcs_val)
    if not bucket_name:
      return "NONEXISTENT"

    if gcs_val.endswith(profile_io.TRACE_SUFFIXES):
      if not blob_path:
        return "NONEXISTENT"
      blob = storage_client.bucket(bucket_name).get_blob(blob_path)
      if blob is None:
        return "NONEXISTENT"
      _hash_gcs_blob(hasher, blob)
      return f"f:{hasher.hexdigest()[:16]}"

    run_dir = profile_io.gcs_resolve_latest_run_dir(
        gcs_val, storage_client=storage_client
    )
    blobs = profile_io.gcs_find_trace_blobs(
        run_dir, storage_client=storage_client
    )
    if not blobs:
      return "NO_TRACE_INPUTS"
    for blob in blobs:
      _hash_gcs_blob(hasher, blob)
    return f"gcs:{hasher.hexdigest()[:16]}"
  except Exception as e:  # pylint: disable=broad-except
    logging.warning(
        "Failed to compute GCS fingerprint for %s: %s", val, e, exc_info=True
    )
    return "NO_TRACE_INPUTS" if xspace_paths else "NONEXISTENT"


def _safe_path_exists(val: str) -> bool:
  """Safely checks whether a string refers to an existing local path."""
  if not val or len(val) > 1024 or "\n" in val or "\x00" in val:
    return False
  try:
    return pathlib.Path(val).expanduser().exists()
  except (OSError, RuntimeError, ValueError):
    return False


def _compute_path_fingerprint(
    val: Any, xspace_paths: Sequence[str] | None = None
) -> str:
  """Computes a content-addressable SHA-256 fingerprint covering raw trace inputs."""
  if not isinstance(val, (str, pathlib.Path)) and not xspace_paths:
    return "NO_TRACE_INPUTS"

  if (
      not xspace_paths
      and isinstance(val, str)
      and bool(val)
      and not profile_io.is_gcs_path(val)
      and not _safe_path_exists(val)
  ):
    if len(val) <= 1024 and "\n" not in val and "\x00" not in val:
      resolved_p = _resolve_session_path_via_client(val)
      if resolved_p is not None:
        _FINGERPRINT_MEM_CACHE.pop(val, None)
        return _compute_path_fingerprint_uncached(resolved_p, xspace_paths)
    cached_fp = _FINGERPRINT_MEM_CACHE.get(val)
    if cached_fp is not None:
      _FINGERPRINT_MEM_CACHE.move_to_end(val)
      return cached_fp

    res = _compute_path_fingerprint_uncached(val, xspace_paths)
    if res in ("NONEXISTENT", "NO_TRACE_INPUTS") and not profile_io.is_gcs_path(
        val
    ):
      _FINGERPRINT_MEM_CACHE[val] = res
      _FINGERPRINT_MEM_CACHE.move_to_end(val)
      while len(_FINGERPRINT_MEM_CACHE) > _FINGERPRINT_CACHE_MAXSIZE:
        _FINGERPRINT_MEM_CACHE.popitem(last=False)
    return res

  return _compute_path_fingerprint_uncached(val, xspace_paths)


def _compute_path_fingerprint_uncached(
    val: Any, xspace_paths: Sequence[str] | None = None
) -> str:
  """Computes a fingerprint string for a session path or xspace file list."""
  if (
      xspace_paths and any(str(p).startswith("gs://") for p in xspace_paths)
  ) or (isinstance(val, str) and val.startswith("gs://")):
    return _compute_gcs_fingerprint(val, xspace_paths)

  files: list[pathlib.Path] = []
  if xspace_paths:
    for p in xspace_paths:
      try:
        path_obj = pathlib.Path(p)
        if path_obj.is_file():
          files.append(path_obj)
      except (OSError, ValueError):
        continue
  else:
    if not val:
      return "NO_TRACE_INPUTS"
    if isinstance(val, str) and (
        len(val) > 1024 or "\n" in val or "\x00" in val
    ):
      return "NONEXISTENT"
    try:
      p = pathlib.Path(val).expanduser()
      if not p.exists():
        resolved_p = _resolve_session_path_via_client(str(val))
        if isinstance(resolved_p, str) and resolved_p.startswith("gs://"):
          return _compute_gcs_fingerprint(resolved_p, xspace_paths)
        if isinstance(resolved_p, pathlib.Path):
          p = resolved_p
      if not p.exists():
        return "NONEXISTENT"
      if p.is_file():
        st = p.stat()
        hasher = hashlib.sha256()
        hasher.update(f"{p.name}:{st.st_size}:".encode("utf-8"))
        try:
          with open(p, "rb") as fp:
            hasher.update(fp.read(64 * 1024))
            if st.st_size > 128 * 1024:
              fp.seek(-64 * 1024, 2)
              hasher.update(fp.read(64 * 1024))
        except (OSError, ValueError):
          pass
        return f"f:{hasher.hexdigest()[:16]}"
    except (OSError, RuntimeError, ValueError):
      return "NONEXISTENT"

    # Recursive trace discovery matching get_xspace_paths
    try:
      files = sorted(p.glob("**/*.xplane.pb")) + sorted(
          p.glob("**/*.xspace.pb")
      )
      if not files:
        # Fallback for generic naming, excluding generated artifacts
        files = [
            f
            for f in sorted(p.glob("**/*.pb"))
            if not f.name.endswith(".op_stats_v2.pb")
            and not f.name.endswith(".op_stats.pb")
            and "op_stats" not in f.name
            and "hlo_proto" not in f.name
            and not f.name.startswith(".")
        ] or [
            f
            for f in sorted(p.glob("**/*.json.gz")) + sorted(
                p.glob("**/*.json")
            )
            if not f.name.startswith(".")
        ]
    except (OSError, ValueError):
      files = []

  if not files:
    return "NO_TRACE_INPUTS"

  hasher = hashlib.sha256()
  for f in files:
    try:
      if f.is_file():
        st = f.stat()
        hasher.update(f"{f.name}:{st.st_size}:".encode("utf-8"))
        with open(f, "rb") as fp:
          hasher.update(fp.read(64 * 1024))
          if st.st_size > 128 * 1024:
            fp.seek(-64 * 1024, 2)
            hasher.update(fp.read(64 * 1024))
    except (OSError, ValueError):
      continue

  return hasher.hexdigest()[:16]


def _add_cache_indicator(value: Any, set_time: float | None = None) -> Any:
  """Adds cache indicators to the value if it's a dict or JSON string."""
  if isinstance(value, dict):
    res = {**value, "__cached__": True}
    if set_time is not None:
      res["__cache_age_s__"] = round(time.time() - set_time, 2)
    return res
  if isinstance(value, str):
    try:
      data = json.loads(value)
      if isinstance(data, dict):
        data["__cached__"] = True
        if set_time is not None:
          data["__cache_age_s__"] = round(time.time() - set_time, 2)
        indent = 2 if "\n" in value else None
        return json.dumps(data, indent=indent)
    except json.JSONDecodeError:
      pass
  return value


def _get_cache_dir() -> pathlib.Path:
  """Returns a user-specific temporary directory for the cache."""
  user = getpass.getuser()
  cache_dir = pathlib.Path(tempfile.gettempdir()) / f"xprof_cli_cache_{user}"
  cache_dir.mkdir(mode=0o700, exist_ok=True)
  return cache_dir


get_cache_dir = _get_cache_dir
compute_path_fingerprint = _compute_path_fingerprint


_GLOBAL_CACHE: Cache | None = None


def get_cache() -> Cache:
  """Returns the global Cache instance, initializing it lazily."""
  global _GLOBAL_CACHE
  if _GLOBAL_CACHE is None:
    # We use a size limit of 1GB and a default expiration of 1 hour.
    # This is a global resource that lives for the lifetime of the CLI process.
    # We register an atexit handler to ensure the underlying database connection
    # is closed.
    _GLOBAL_CACHE = Cache(
        _get_cache_dir(),
        size_limit=1024 * 1024 * 1024,
    )
    atexit.register(_GLOBAL_CACHE.close)
  return _GLOBAL_CACHE


def _extract_bypass_cache(
    args: tuple[Any, ...],
    kwargs_call: dict[str, Any],
    bypass_cache_idx: int | None,
) -> tuple[bool, tuple[Any, ...]]:
  """Extracts bypass_cache and returns (bypass_cache, args_for_cache_key)."""
  if bypass_cache_idx is None:
    return bool(kwargs_call.pop("bypass_cache", False)), args
  if "bypass_cache" in kwargs_call:
    return bool(kwargs_call["bypass_cache"]), args
  if len(args) > bypass_cache_idx:
    return bool(args[bypass_cache_idx]), (
        args[:bypass_cache_idx] + args[bypass_cache_idx + 1 :]
    )
  return False, args


def cached(
    *,
    cache: Cache | None = None,
    expire: float | None = 3600,
    ignore: Collection[str] = (),
    **kwargs,
) -> Callable[[Callable[..., _T]], Callable[..., _T]]:
  """Caches the result of a function call to disk.

  Args:
    cache: Optional cache instance. If not provided, uses the global cache.
    expire: Time in seconds before the cache entry expires. Defaults to 1 hour.
    ignore: Tuple of kwarg names to ignore for the cache key.
    **kwargs: Additional arguments passed to Cache.set.

  Returns:
    The decorated function.
  """

  def decorator(func: Callable[..., _T]) -> Callable[..., _T]:
    try:
      import inspect  # pylint: disable=g-import-not-at-top

      func_sig = inspect.signature(func)
      params = list(func_sig.parameters.keys())
      bypass_cache_idx = (
          params.index("bypass_cache") if "bypass_cache" in params else None
      )
    except Exception:  # pylint: disable=broad-except
      func_sig = None
      bypass_cache_idx = None

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs_call: Any) -> _T:
      bypass_cache, args_for_key = _extract_bypass_cache(
          args, kwargs_call, bypass_cache_idx
      )

      # 1. Compute a stable key with path and content signature normalization.
      key_kwargs = {
          k: v
          for k, v in kwargs_call.items()
          if k not in ignore and k != "bypass_cache"
      }

      pos_param_names = (
          [p for p in params if p != "bypass_cache"]
          if func_sig is not None
          else None
      )
      normalized_args = []
      fingerprints = []
      gcs_fp_failed = False
      active_logdir_is_gcs = profile_io.is_gcs_path(_get_active_client_logdir())
      for idx, arg in enumerate(args_for_key):
        param_name = (
            pos_param_names[idx]
            if pos_param_names and idx < len(pos_param_names)
            else None
        )
        should_fp = (
            param_name is None
            or param_name in _PATH_PARAM_NAMES
            or _looks_like_path_or_uri(arg)
        )
        fp = _compute_path_fingerprint(arg) if should_fp else ""
        if fp:
          fingerprints.append(fp)
        if fp in ("NO_TRACE_INPUTS", "NONEXISTENT") and (
            profile_io.is_gcs_path(arg)
            or (active_logdir_is_gcs and isinstance(arg, str) and arg)
        ):
          gcs_fp_failed = True
        if fp and fp not in ("NO_TRACE_INPUTS", "NONEXISTENT"):
          normalized_args.append(f"trace_sig:{fp}")
        else:
          normalized_args.append(arg)

      normalized_kwargs = {}
      for k, v in key_kwargs.items():
        should_fp = (
            func_sig is None
            or k in _PATH_PARAM_NAMES
            or _looks_like_path_or_uri(v)
        )
        fp = _compute_path_fingerprint(v) if should_fp else ""
        if fp:
          fingerprints.append(fp)
        if fp in ("NO_TRACE_INPUTS", "NONEXISTENT") and (
            profile_io.is_gcs_path(v)
            or (active_logdir_is_gcs and isinstance(v, str) and v)
        ):
          gcs_fp_failed = True
        if fp and fp not in ("NO_TRACE_INPUTS", "NONEXISTENT"):
          normalized_kwargs[k] = f"trace_sig:{fp}"
        else:
          normalized_kwargs[k] = v

      fingerprint_str = ";".join(fingerprints)
      try:
        # Sort items to ensure order stability for JSON dict kwargs.
        key_kwargs_sorted = sorted(normalized_kwargs.items())
        key = json.dumps(
            [
                getattr(func, "__module__", ""),
                getattr(func, "__qualname__", ""),
                _get_xprof_version(),
                normalized_args,
                key_kwargs_sorted,
                fingerprint_str,
            ],
            sort_keys=True,
        )
      except Exception:  # pylint: disable=broad-except
        # Caching is a best-effort optimization. If we fail to serialize the
        # arguments to create a cache key (e.g. non-serializable objects),
        # it is safe to just execute the function directly.
        logging.warning(
            "Failed to create cache key, calling function directly",
            exc_info=True,
        )
        return func(*args, **kwargs_call)

      cache_instance = cache if cache is not None else get_cache()
      if not bypass_cache and not gcs_fp_failed:
        # 2. Check the cache.
        value = _UNKNOWN
        set_time = None
        if hasattr(cache_instance, "get_with_metadata"):
          try:
            res = cache_instance.get_with_metadata(key, default=_UNKNOWN)
            if (
                isinstance(res, tuple)
                and len(res) == 2
                and "Mock" not in type(res).__name__
            ):
              value, set_time = res
            else:
              value = cache_instance.get(key, default=_UNKNOWN)
          except Exception:  # pylint: disable=broad-except
            value = cache_instance.get(key, default=_UNKNOWN)
        else:
          value = cache_instance.get(key, default=_UNKNOWN)

        if value is not _UNKNOWN:
          logging.debug("Cache hit for %s", getattr(func, "__name__", ""))
          try:
            stderr_note = cache_instance.get(f"{key}:stderr", default=_UNKNOWN)
            if isinstance(stderr_note, str) and stderr_note:
              emit_stderr_note(stderr_note)
          except Exception:  # pylint: disable=broad-except
            pass
          return _add_cache_indicator(value, set_time=set_time)

      # 3. MISS or BYPASS.
      logging.debug("Cache miss for %s", getattr(func, "__name__", ""))
      prev_notes = getattr(_STDERR_NOTES, "notes", None)
      current_notes: list[str] = []
      _STDERR_NOTES.notes = current_notes
      try:
        result = func(*args, **kwargs_call)
      finally:
        _STDERR_NOTES.notes = prev_notes
        if isinstance(prev_notes, list) and current_notes:
          prev_notes.extend(current_notes)

      # 4. Store in cache.
      if not gcs_fp_failed:
        try:
          cache_instance.set(key, result, expire=expire, **kwargs)
          if current_notes:
            cache_instance.set(
                f"{key}:stderr", "".join(current_notes), expire=expire, **kwargs
            )
          elif not _is_error_payload(result) and hasattr(
              cache_instance, "delete"
          ):
            cache_instance.delete(f"{key}:stderr")
        except Exception:  # pylint: disable=broad-except
          logging.warning("Failed to store in cache", exc_info=True)

      return result

    # Add bypass_cache to the signature if not present.
    if func_sig is not None and bypass_cache_idx is None:
      try:
        import inspect  # pylint: disable=g-import-not-at-top

        params = list(func_sig.parameters.values())
        new_param = inspect.Parameter(
            "bypass_cache",
            inspect.Parameter.KEYWORD_ONLY,
            default=False,
            annotation=bool,
        )
        params.append(new_param)
        new_sig = func_sig.replace(parameters=params)
        wrapper.__signature__ = new_sig  # pyrefly: ignore[missing-attribute]
      except Exception:  # pylint: disable=broad-except
        pass

    return wrapper

  return decorator


class _SharedRateLimiter:
  """Process-safe token bucket rate limiter backed by Cache."""

  def __init__(self, cache_instance: Cache, key: str, rate: float, burst: int):
    self._cache = cache_instance
    self._key = f"ratelimit:{key}"
    self._rate = rate
    self._burst = burst

  def sleep_and_advance(self) -> None:
    """Blocks until a token is available."""
    while True:
      try:
        with self._cache.transact() as conn:
          now = time.time()
          row = conn.execute(
              "SELECT value FROM cache WHERE key = ?", (self._key,)
          ).fetchone()
          tokens, last_update = (
              json.loads(row[0]) if row and row[0] else (self._burst, now)
          )
          elapsed = now - last_update
          tokens = min(self._burst, tokens + elapsed * self._rate)

          if tokens >= 1.0:
            conn.execute(
                "INSERT OR REPLACE INTO cache (key, value, expire, set_time)"
                " VALUES (?, ?, ?, ?)",
                (self._key, json.dumps((tokens - 1.0, now)), None, now),
            )
            return

          wait_time = (1.0 - tokens) / self._rate
      except sqlite3.OperationalError:
        # Handle lock contention with a short randomized jitter before retry.
        time.sleep(random.uniform(0.01, 0.05))
        continue
      except (sqlite3.Error, TypeError, ValueError):
        # Fallback best effort if database schema/cache is degraded.
        return

      if wait_time > 5.0:
        logging.info(
            "Rate limit reached for %s. Waiting %.2f seconds before"
            " retrying...",
            self._key,
            wait_time,
        )
      # Add jitter to prevent concurrent thundering herd wakeups.
      time.sleep(max(0.01, wait_time) * random.uniform(0.95, 1.05))


def rate_limited(
    rate: float = 1.0, burst: int = 1
) -> Callable[[Callable[..., _T]], Callable[..., _T]]:
  """Rate limits function calls across processes.

  Args:
    rate: The rate limit in calls per second.
    burst: The maximum number of calls that can be made in a burst.

  Returns:
    The decorated function.
  """

  def decorator(func: Callable[..., _T]) -> Callable[..., _T]:
    key = (
        f"{getattr(func, '__module__', '')}.{getattr(func, '__qualname__', '')}"
    )

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> _T:
      limiter = _SharedRateLimiter(get_cache(), key, rate, burst)
      limiter.sleep_and_advance()
      return func(*args, **kwargs)

    return wrapper

  return decorator
