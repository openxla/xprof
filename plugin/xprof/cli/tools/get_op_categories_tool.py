"""Tool to break down XLA device op self time into 12 semantic categories."""

from collections.abc import Iterable, Iterator
import contextlib
import json
from typing import Any

from xprof.cli.internal import decorators
from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import op_category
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
    raise _SessionFetchError(f"{e}") from e
  except Exception as e:  # pylint: disable=broad-exception-caught
    if not decorators.is_rpc_exception(e):
      raise
    raise _SessionFetchError(f"{e}") from e


def _guard_trace_stream(
    traces: Iterable[tuple[str, Any]],
) -> Iterator[tuple[str, Any]]:
  """Yields traces while wrapping only fetch errors from each stream step."""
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
def get_op_categories(
    session_id: str,
    *,
    host: str = "",
    bypass_cache: bool = False,
) -> str:
  """Groups XLA TPU and GPU op self time into 12 semantic categories.

  Reads every positive-duration XLA Ops event across all device planes (TPU
  TensorCore or GPU virtual stream view) and assigns the first matching label
  from: collective, attention, moe_grouped_matmul, matmul_conv, norm,
  reduction, gather_scatter, sort_topk, copy_transpose, elementwise,
  custom_other, and other. Self time is summed over all cores in unrounded
  milliseconds.

  Args:
    session_id: The XProf session ID, or a local trace file or directory.
    host: Optional host name or file stem that selects one trace file.
    bypass_cache: Whether to bypass the cache and recompute.

  Returns:
    A JSON string with by_category, by_coarse_category, categories,
    coarse_category_map, core_count, custom_other_fraction, custom_other_ms,
    has_hlo_proto, mean_per_core_ms, other_ms, per_core_ms, total_event_count,
    total_self_time_ms, unclassified_fraction, session_id, and optional
    meta.null_reasons. When the trace is invalid or cannot be read, returns a
    JSON object with status='ERROR', null_reason, note, and session_id.

  Raises:
    FileNotFoundError: If the XSpace descriptor set is not installed.
  """
  xplane_proto.xspace_class()  # An install error, not a session error.
  try:
    with _wrap_fetch_errors():
      hlo_protos, traces = hlo_op_loader.open_session_stream(
          session_id, host=host, bypass_cache=bypass_cache
      )
    result = op_category.compute_op_categories(
        _guard_trace_stream(traces), hlo_protos
    )
  except hlo_op_loader.InvalidTraceError as e:
    result = _error_result("invalid_trace_file", f"{e}")
  except _SessionFetchError as e:
    result = _error_result(
        "session_fetch_failed", f"Could not read the session: {e}"
    )
  result["session_id"] = str(session_id)
  return json.dumps(result, indent=2)
