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
"""Structured records of failed XLoop tasks and runs.

A run writes `failure.json` in the output directory of each task that fails,
and `xloop_run.json` in its own output directory when it ends. Tools read
these files instead of the console summary, which is written for people and
cuts log tails short.

A record says what the engine knew when the task failed: the phase, the
exception chain, and how a worker process ended. It does not say who caused
the failure. That is for the reader to decide.

Records never hold environment values. Before a record is written, text that
looks like a credential is replaced with a placeholder, and so are the values
of environment variables whose names look secret. Writes are atomic. A write
that fails is logged and never raised, because a record must not end the run
that it describes or hide the error that it records.
"""

from __future__ import annotations

import collections.abc
import datetime
import json
import logging
import os
import re
import secrets
import signal
import time
import traceback
import types
from typing import Any

_Mapping = collections.abc.Mapping
_Sequence = collections.abc.Sequence

logger = logging.getLogger(__name__)

# Names the engine build in records. Bump it when the timing method or the
# format of results or records changes.
ENGINE_VERSION = "1"

# The version of the record format.
RECORD_VERSION = 1

# In the output directory of each task that failed.
TASK_FAILURE_FILE = "failure.json"
# In the output directory of the run.
RUN_RECORD_FILE = "xloop_run.json"

# The status of a failed task. Run statuses come from the caller, and a task
# summary whose "status" is this value counts as failed in the run record.
STATUS_FAILED = "failed"

# Bounds that keep a record small enough to read whole. The outermost frames
# name the engine's functions and the innermost ones the raise site, so frames
# are cut from the middle. A long chain also loses its middle, and keeps the
# root cause and the exception that ended the task.
_MAX_MESSAGE_CHARS = 2000
_MAX_PATH_CHARS = 500
_EDGE_FRAMES = 12
_EDGE_EXCEPTIONS = 2

_REDACTED = "<redacted>"
# Names of environment variables and JSON keys whose values are secrets. The
# doctor uses the same rule for its output.
_SECRET_NAME = re.compile(
    r"TOKEN|SECRET|PASSW|CREDENTIAL|KEY|AUTH",
    re.IGNORECASE,
)
# Values shorter than this are not searched for, because they match too much
# ordinary text.
_MIN_SECRET_CHARS = 8
# Credentials written inline, e.g. "Authorization: Bearer abc",
# "{'Authorization': 'Basic abc'}" or "https://user:pass@host". Group 1 is
# kept and the rest of the match is replaced. Each pattern starts at a fixed
# word or at the start of a run of characters, so that a long text costs
# linear time: candidate text can be long, and it must not stall the engine.
_INLINE_SECRETS = (
    re.compile(r"(\bbearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
    re.compile(
        r"(\bauthorization['\"]?\s*[=:]\s*['\"]?\s*basic\s+)"
        r"[A-Za-z0-9._~+/=-]+",
        re.IGNORECASE,
    ),
    # The user and password in a URL. The scheme and the host stay.
    re.compile(
        r"((?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://)[^\s/?#@]+(?=@)"
    ),
)
# A name before "=" or ":", e.g. "--api_key" in "--api_key=abc" or
# "password" in "{'password': 'abc'}". The value that follows is a credential
# if the name holds a word of `_SECRET_IN_ASSIGNED_NAME`.
_ASSIGNED_NAME = re.compile(r"(?<![\w.-])[\w.-]+(?=['\"]?\s*[=:])")
_SECRET_IN_ASSIGNED_NAME = re.compile(
    r"token|secret|passw(?:or)?d|api[_-]?key|access[_-]?key|credentials?",
    re.IGNORECASE,
)
# The "=" or ":" after an assigned name, with optional quotes around it, and
# the value (group 1).
_ASSIGNED_VALUE = re.compile(r"['\"]?\s*[=:]\s*['\"]?([^\s,;&\"']+)")


def signal_to_name(signum: int) -> str:
  """Returns the name of a signal, e.g. "SIGKILL" for 9."""
  try:
    return signal.Signals(signum).name
  except ValueError:
    return f"signal {signum}"


def is_secret_name(name: str) -> bool:
  """Whether the value of the variable or key `name` is a secret."""
  return _SECRET_NAME.search(name) is not None


def secret_values(
    environ: _Mapping[str, str], *, min_chars: int = _MIN_SECRET_CHARS
) -> tuple[str, ...]:
  """Returns the values of the secret-named variables in `environ`.

  Args:
    environ: The environment to read.
    min_chars: Values shorter than this are left out, because they match
      ordinary text.

  Returns:
    The distinct values, longest first. `redact` and `redact_value` remove
    every occurrence of all of them at once, so overlapping secrets leave no
    part of either in the text.
  """
  values = {
      value
      for name, value in environ.items()
      if len(value) >= min_chars and is_secret_name(name)
  }
  return tuple(sorted(values, key=len, reverse=True))


def _replace_values(text: str, values: _Sequence[str]) -> str:
  """Replaces every occurrence of every value in `text` by the placeholder.

  The spans of all occurrences are found in the original text and merged
  first. So two secrets that overlap, or a secret inside another one, leave
  no part of either in the text.

  Args:
    text: The text to clean.
    values: The secret values. Empty values are skipped: they would match at
      every position.

  Returns:
    The text with each merged span replaced once.
  """
  spans = []
  for value in values:
    if not value:
      continue
    start = text.find(value)
    while start >= 0:
      spans.append((start, start + len(value)))
      start = text.find(value, start + 1)
  if not spans:
    return text
  spans.sort()
  parts = []
  position = 0
  span_start, span_end = spans[0]
  for start, end in spans[1:]:
    if start <= span_end:
      span_end = max(span_end, end)
      continue
    parts += [text[position:span_start], _REDACTED]
    position = span_end
    span_start, span_end = start, end
  parts += [text[position:span_start], _REDACTED, text[span_end:]]
  return "".join(parts)


def _redact_assignments(text: str) -> str:
  """Replaces the value of each secret-named assignment, e.g. "--token=abc"."""
  parts = []
  position = 0
  search_from = 0
  while name := _ASSIGNED_NAME.search(text, search_from):
    search_from = name.end()
    if not _SECRET_IN_ASSIGNED_NAME.search(name.group()):
      continue
    value = _ASSIGNED_VALUE.match(text, name.end())
    if value is None:
      continue
    parts += [text[position : value.start(1)], _REDACTED]
    position = search_from = value.end(1)
  parts.append(text[position:])
  return "".join(parts)


def _redact_text(text: str, values: _Sequence[str]) -> str:
  """Returns `text` without `values` and without inline credentials."""
  text = _replace_values(text, values)
  for pattern in _INLINE_SECRETS:
    text = pattern.sub(rf"\g<1>{_REDACTED}", text)
  return _redact_assignments(text)


def redact(text: str, environ: _Mapping[str, str] | None = None) -> str:
  """Returns `text` with credentials replaced by a placeholder.

  Args:
    text: The text to clean.
    environ: The environment whose secret-named values are removed from the
      text. None for os.environ.
  """
  environ = os.environ if environ is None else environ
  return _redact_text(text, secret_values(environ))


def _redact_tree(value: Any, values: _Sequence[str]) -> Any:
  """See `redact_value`; `values` are the secret values to remove."""
  if isinstance(value, str):
    return _redact_text(value, values)
  if isinstance(value, _Mapping):
    return {
        _redact_text(str(k), values): (
            _REDACTED if is_secret_name(str(k)) else _redact_tree(v, values)
        )
        for k, v in value.items()
    }
  if isinstance(value, (list, tuple)):
    return [_redact_tree(v, values) for v in value]
  if value is None or isinstance(value, (bool, int, float)):
    return value
  return _redact_text(str(value), values)


def redact_value(
    value: Any,
    environ: _Mapping[str, str] | None = None,
    *,
    min_chars: int = _MIN_SECRET_CHARS,
) -> Any:
  """Returns a JSON-like value with its credentials replaced.

  Every string in it is cleaned as `redact` cleans text. The value under a
  key that names a secret (see `is_secret_name`) becomes the placeholder, at
  any depth. Keys become strings, tuples become lists, and a value of another
  type becomes its cleaned text.

  Args:
    value: A string, number, bool, None, mapping, list or tuple.
    environ: The environment whose secret-named values are removed. None for
      os.environ.
    min_chars: Secret values shorter than this are not searched for in text.

  Returns:
    A cleaned copy of `value`.
  """
  environ = os.environ if environ is None else environ
  return _redact_tree(value, secret_values(environ, min_chars=min_chars))


def _redact_json(value: Any) -> Any:
  """Returns a JSON value with every string in it redacted.

  Args:
    value: A JSON value: a string, number, bool, None, mapping or list.
  """
  return redact_value(value)


def _cut(text: str, limit: int, *, keep_end: bool = False) -> str:
  """Returns `text`, or its start (or end, with keep_end) if it is too long."""
  if len(text) <= limit:
    return text
  if keep_end:
    return f"... {text[-limit:]}"
  return f"{text[:limit]} ..."


def _type_name(cls: type[BaseException]) -> str:
  """Returns the type name that a printed traceback shows."""
  if cls.__module__ in ("builtins", "__main__"):
    return cls.__qualname__
  return f"{cls.__module__}.{cls.__qualname__}"


def _message(error: BaseException) -> str:
  try:
    return str(error)
  except Exception:  # pylint: disable=broad-exception-caught
    # A broken __str__ must not stop the record of the error it belongs to.
    return "<str() of the exception failed>"


def _function_name(code: types.CodeType) -> str:
  # co_qualname is new in Python 3.11.
  return getattr(code, "co_qualname", code.co_name)


def _chained(error: BaseException) -> list[BaseException]:
  """Returns `error` and the exceptions it chains to, root cause first."""
  chain = []
  seen = set()
  current = error
  while current is not None and id(current) not in seen:
    seen.add(id(current))
    chain.append(current)
    if current.__cause__ is not None:
      current = current.__cause__
    elif not current.__suppress_context__:
      current = current.__context__
    else:
      current = None
  chain.reverse()
  return chain


def _exception_json(error: BaseException) -> dict[str, Any]:
  """Returns a record of `error` alone, without the exceptions it chains to."""
  frames = [
      {
          "file": _cut(
              frame.f_code.co_filename, _MAX_PATH_CHARS, keep_end=True
          ),
          "line": line,
          "function": _function_name(frame.f_code),
      }
      for frame, line in traceback.walk_tb(error.__traceback__)
  ]
  omitted = max(0, len(frames) - 2 * _EDGE_FRAMES)
  if omitted:
    frames = frames[:_EDGE_FRAMES] + frames[-_EDGE_FRAMES:]
  return {
      "type": _type_name(type(error)),
      "message": _cut(redact(_message(error)), _MAX_MESSAGE_CHARS),
      "frames": frames,
      "frames_omitted": omitted,
  }


def exception_chain(error: BaseException) -> list[dict[str, Any]]:
  """Returns JSON records of `error` and its chain, root cause first.

  A long chain loses exceptions from its middle.

  Args:
    error: The exception that ended the task.
  """
  chain = _chained(error)
  if len(chain) > 2 * _EDGE_EXCEPTIONS:
    chain = chain[:_EDGE_EXCEPTIONS] + chain[-_EDGE_EXCEPTIONS:]
  return [_exception_json(e) for e in chain]


def _utc(timestamp: float) -> str:
  return datetime.datetime.fromtimestamp(
      timestamp, tz=datetime.timezone.utc
  ).isoformat()


def _write_json(output_dir: str, file_name: str, record: Any) -> str:
  """Writes `record` to `output_dir/file_name` atomically.

  The record goes to a new temporary file that is renamed over the target, so
  readers see the old file or the new one, never a part. Neither name is
  followed if it is a symlink.

  Args:
    output_dir: The directory to write in. It is created if needed.
    file_name: The name of the record file.
    record: The JSON value to write.

  Returns:
    The path of the record, or "" if it could not be written.
  """
  path = os.path.join(output_dir, file_name)
  temp_name = f".{file_name}.{secrets.token_hex(8)}.tmp"
  dir_fd = -1
  try:
    data = json.dumps(record, indent=2, sort_keys=True, default=str) + "\n"
    os.makedirs(output_dir, exist_ok=True)
    dir_fd = os.open(
        output_dir,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
    )
    fd = os.open(
        temp_name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o644,
        dir_fd=dir_fd,
    )
    try:
      with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(data)
      os.replace(temp_name, file_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
      try:
        os.unlink(temp_name, dir_fd=dir_fd)
      except OSError:
        pass  # The error that got here matters more than the leftover file.
      raise
  except Exception as e:  # pylint: disable=broad-exception-caught
    # A record must never end the run it describes.
    logger.warning("Could not write the record %s: %s", path, e)
    return ""
  finally:
    if dir_fd >= 0:
      os.close(dir_fd)
  return path


def task_failure_record(
    *,
    task: str,
    phase: str,
    error: BaseException | str,
    role: str = "",
    block: int | None = None,
    exit_code: int | None = None,
    signal_name: str = "",
    log_path: str = "",
    now: float | None = None,
) -> dict[str, Any]:
  """Returns the JSON record of a failed task. See write_task_failure."""
  now = time.time() if now is None else now
  if isinstance(error, BaseException):
    error_class = _type_name(type(error))
    message = _message(error)
    exceptions = exception_chain(error)
  else:
    error_class = ""
    message = error
    exceptions = []
  if not signal_name and exit_code is not None and exit_code < 0:
    # subprocess reports death by signal N as return code -N.
    signal_name = signal_to_name(-exit_code)
  return {
      "version": RECORD_VERSION,
      "engine_version": ENGINE_VERSION,
      "status": STATUS_FAILED,
      "task": redact(task),
      "role": redact(role),
      "block": block,
      "phase": redact(phase),
      "error_class": error_class,
      "message": _cut(redact(message), _MAX_MESSAGE_CHARS),
      "exceptions": exceptions,
      "exit_code": exit_code,
      "signal": signal_name,
      "log_path": log_path,
      "time": now,
      "time_utc": _utc(now),
  }


def write_task_failure(
    output_dir: str,
    *,
    task: str,
    phase: str,
    error: BaseException | str,
    role: str = "",
    block: int | None = None,
    exit_code: int | None = None,
    signal_name: str = "",
    log_path: str = "",
) -> str:
  """Writes the record of a failed task to `output_dir/failure.json`.

  Args:
    output_dir: The output directory of the task.
    task: The label of the task, e.g. the item and config it ran.
    phase: What the task was doing when it failed, e.g. "compile".
    error: The exception that ended the task, or a description of the failure
      when there is no exception, e.g. for a worker that exited nonzero.
    role: Which code the task ran, e.g. "reference" or "candidate". Empty if
      unknown.
    block: The index of the block or shard the task ran. None if unknown.
    exit_code: The exit status of the worker process. A negative value -N means
      death by signal N, as in `subprocess`, and sets the signal name when
      `signal_name` is empty. None if no process exited.
    signal_name: The name of the signal that killed the worker, e.g. "SIGKILL".
      Empty if none.
    log_path: The path of the file that holds the tail of the task's log. Empty
      if none.

  Returns:
    The path of the record, or "" if it could not be written.
  """
  try:
    record = task_failure_record(
        task=task,
        phase=phase,
        error=error,
        role=role,
        block=block,
        exit_code=exit_code,
        signal_name=signal_name,
        log_path=log_path,
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    # A record must never end the run it describes.
    logger.warning("Could not build the failure record of %s: %s", task, e)
    return ""
  return _write_json(output_dir, TASK_FAILURE_FILE, record)


def run_record(
    *,
    status: str,
    tasks: _Sequence[_Mapping[str, Any]],
    started: float,
    finished: float,
    argv: _Sequence[str] = (),
) -> dict[str, Any]:
  """Returns the JSON record of a run. See write_run_record."""
  task_records = [_redact_json(task) for task in tasks]
  failed = sum(
      1
      for task in task_records
      if isinstance(task, dict) and task.get("status") == STATUS_FAILED
  )
  return {
      "version": RECORD_VERSION,
      "engine_version": ENGINE_VERSION,
      "status": status,
      "started": started,
      "started_utc": _utc(started),
      "finished": finished,
      "finished_utc": _utc(finished),
      "duration_sec": finished - started,
      "num_tasks": len(task_records),
      "num_failed_tasks": failed,
      "tasks": task_records,
      "argv": [redact(arg) for arg in argv],
  }


def write_run_record(
    output_dir: str,
    *,
    status: str,
    tasks: _Sequence[_Mapping[str, Any]],
    started: float,
    finished: float,
    argv: _Sequence[str] = (),
) -> str:
  """Writes the record of a run to `output_dir/xloop_run.json`.

  Args:
    output_dir: The output directory of the run.
    status: How the run ended, e.g. "succeeded" or "failed".
    tasks: A JSON-able summary of each task, e.g. its label, status and the path
      of its failure record. A summary whose "status" is "failed" counts as a
      failed task.
    started: When the run started, in seconds since the epoch.
    finished: When the run ended, in seconds since the epoch.
    argv: The command line of the run. Credentials in it are redacted.

  Returns:
    The path of the record, or "" if it could not be written.
  """
  try:
    record = run_record(
        status=status,
        tasks=tasks,
        started=started,
        finished=finished,
        argv=argv,
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    # A record must never end the run it describes.
    logger.warning("Could not build the run record: %s", e)
    return ""
  return _write_json(output_dir, RUN_RECORD_FILE, record)
