"""Tool to check XLA trace metadata, step stability, and launch quality."""

from collections.abc import Iterable, Iterator
import contextlib
import json
from typing import Any

from xprof.cli.internal import decorators
from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import trace_quality
from xprof.cli.internal.oss import xplane_proto


class _SessionFetchError(Exception):
  """A session trace or host list could not be read."""


@contextlib.contextmanager
def _wrap_fetch_errors() -> Iterator[None]:
  """Converts session-read errors into `_SessionFetchError`."""
  try:
    yield
  except hlo_op_loader.InvalidTraceError:
    raise
  except hlo_op_loader.REMOTE_FETCH_ERRORS as e:
    raise _SessionFetchError(str(e)) from e
  except Exception as e:  # pylint: disable=broad-exception-caught
    if not decorators.is_rpc_exception(e):
      raise
    raise _SessionFetchError(str(e)) from e


def _guard_trace_stream(
    traces: Iterable[tuple[str, Any]],
) -> Iterator[tuple[str, Any]]:
  """Yields traces while wrapping only fetch errors from each stream step."""
  with _wrap_fetch_errors():
    iterator = iter(traces)
  while True:
    with _wrap_fetch_errors():
      try:
        name, xspace = next(iterator)
      except StopIteration:
        return
    yield name, xspace
    del xspace


def _error_result(reason: str, note: str) -> dict[str, Any]:
  """Builds an error payload that the cache decorator does not store."""
  return {
      "status": "ERROR",
      "null_reason": reason,
      "note": note,
  }


@decorators.cached(expire=86400)
def check_trace_quality(
    session_id: str,
    *,
    host: str = "",
    bypass_cache: bool = False,
) -> str:
  """Checks metadata coverage, step stability, and GPU launch correlation.

  Reads positive-self-time XLA Ops events across all TPU TensorCore and GPU
  device planes. Reports self-time shares with HLO name, normalized op name,
  and valid HLO proto shape, plus unclassified and custom_other shares. Also
  reports step-time population CV and the fastest 4-step steady-state window
  (strict CV < 0.15) from the first device plane with a positive iteration
  window, and GPU host-to-device correlation_id launch coverage. Runs even
  when no device plane has an XLA Ops line.

  Args:
    session_id: The XProf session ID, or a local trace file or directory.
    host: Optional host name or file stem that selects one trace file.
    bypass_cache: Whether to bypass the cache and recompute.

  Returns:
    A JSON string with metadata coverage fields, metadata_status ('flag' below
    0.40, 'warn' from 0.40 to below 0.80, 'ok' at or above 0.80),
    suitable_for_root_cause, unclassified_fraction, custom_other_fraction,
    step stability fields, GPU launch correlation fields, thresholds,
    total_self_time_ms, has_hlo_proto, session_id, and optional
    meta.null_reasons. When the trace is invalid or cannot be read, returns a
    JSON object with status='ERROR', null_reason, note, and session_id.

  Raises:
    FileNotFoundError: If the XSpace descriptor set is not installed.
  """
  xplane_proto.xspace_class()  # An install error, not a session error.
  result: dict[str, Any]
  try:
    with _wrap_fetch_errors():
      hlo_protos, traces = hlo_op_loader.open_session_stream(
          session_id, host=host, bypass_cache=bypass_cache
      )
    result = dict(
        trace_quality.compute_trace_quality(
            _guard_trace_stream(traces), hlo_protos
        )
    )
  except hlo_op_loader.InvalidTraceError as e:
    result = _error_result("invalid_trace_file", str(e))
  except _SessionFetchError as e:
    result = _error_result(
        "session_fetch_failed", f"Could not read the session: {e}"
    )
  result["session_id"] = str(session_id)
  return json.dumps(result, indent=2)
