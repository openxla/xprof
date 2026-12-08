# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
"""Shared pure-Python helpers for TPU kernel utilization tools."""

from collections.abc import Callable, Iterator
import functools
import json
import logging
from typing import Any

GetKernelStatsFn = Callable[..., str]
RecomputeKernelFn = Callable[[str | None, float], dict[str, Any]]
ConvertFn = Callable[..., tuple[Any, Any]]
GetClientFn = Callable[[], Any]

# Name the kernel_utilization converter gives a kernel with an empty name.
_DEFAULT_KERNEL_NAME = "default_kernel"

# Upper bound on per-kernel fallback recomputes in one call. Each recompute
# re-runs XSpace conversion or a kernel_utilization.json RPC (O(K * conversion)
# cost); past this cap, remaining untimed kernels raise the explicit
# --duration_us RuntimeError rather than triggering unbounded conversions.
_MAX_PER_KERNEL_RECOMPUTES = 16


def build_params(
    *,
    kernel_name: str | None,
    duration_us: float | None,
    force_duration: bool,
    device: int | None,
) -> dict[str, Any]:
  """Builds query parameters for kernel_utilization conversion.

  Args:
    kernel_name: Kernel name filter. None or empty adds no filter.
    duration_us: Kernel duration in microseconds that replaces zero hardware
      cycle counters. None adds no duration.
    force_duration: Whether `duration_us` also replaces nonzero hardware cycle
      counters.
    device: Device ID filter. None adds no filter.

  Returns:
    The parameters for the converter or the client fetch.
  """
  params: dict[str, Any] = {}
  if kernel_name:
    params["kernel"] = kernel_name
  if duration_us is not None:
    params["duration_us"] = str(duration_us)
  if force_duration:
    params["force_duration"] = True
  if device is not None:
    params["device_id"] = str(device)
  return params


def decode_raw_data(raw_data: Any) -> str:
  """Decodes raw utilization bytes or text into a UTF-8 string."""
  if isinstance(raw_data, bytes):
    return raw_data.decode("utf-8", errors="replace")
  return str(raw_data)


def fetch_utilization_dict(
    session_id: str,
    *,
    kernel_name: str | None,
    duration_us: float | None,
    force_duration: bool,
    device: int | None,
    raw_bytes: bytes | None,
    bypass_cache: bool,
    loaded_files: tuple[list[bytes], list[str]] | None,
    convert_fn: ConvertFn,
    get_client_fn: GetClientFn,
    file_error_label: str | None = None,
) -> dict[str, Any]:
  """Fetches or converts raw kernel utilization JSON into a parsed dict.

  The input is `raw_bytes` if set, else `loaded_files` if set, else the
  `kernel_utilization.json` data that the client fetches for `session_id`.

  Args:
    session_id: The XProf session ID for the client fetch.
    kernel_name: Kernel name filter. None or empty applies no filter.
    duration_us: Kernel duration in microseconds that replaces zero hardware
      cycle counters. None sends no duration.
    force_duration: Whether `duration_us` also replaces nonzero hardware cycle
      counters.
    device: Device ID filter. None applies no filter.
    raw_bytes: Raw XSpace bytes to convert. None selects `loaded_files` or the
      client fetch.
    bypass_cache: Whether the client fetch bypasses the cache.
    loaded_files: `(file_bytes, file_paths)` of trace files to convert. None,
      with `raw_bytes` also None, selects the client fetch.
    convert_fn: Converts XSpace bytes to tool data.
    get_client_fn: Returns the XProf client for the client fetch.
    file_error_label: The input name in the error raised when `loaded_files`
      convert to no data. None uses the first file path.

  Returns:
    The parsed kernel utilization JSON.

  Raises:
    RuntimeError: If `raw_bytes` or `loaded_files` convert to no data, or if
      the client fetch fails.
    FileNotFoundError: If the client fetch returns no data.
  """
  params = build_params(
      kernel_name=kernel_name,
      duration_us=duration_us,
      force_duration=force_duration,
      device=device,
  )
  if raw_bytes is not None:
    raw_data, _ = convert_fn(
        [raw_bytes], ["trace.pb"], "kernel_utilization", params
    )
    if not raw_data:
      raise RuntimeError(
          "Failed to compute utilization from raw bytes: no data returned."
      )
    return json.loads(decode_raw_data(raw_data))

  if loaded_files is not None:
    file_bytes_list, file_paths_list = loaded_files
    raw_data, _ = convert_fn(
        file_bytes_list, file_paths_list, "kernel_utilization", params
    )
    if not raw_data:
      label = (
          file_error_label
          if file_error_label is not None
          else file_paths_list[0]
      )
      raise RuntimeError(
          f"Failed to compute utilization from file {label!r}: no data"
          " returned."
      )
    return json.loads(decode_raw_data(raw_data))

  client = get_client_fn()
  try:
    result = client.fetch(
        tool_name="kernel_utilization.json",
        session_id=session_id,
        bypass_cache=bypass_cache,
        **params,
    )
  except Exception as e:
    logging.exception(
        "Error fetching kernel_utilization.json for session %r", session_id
    )
    raise RuntimeError(
        "Error fetching kernel_utilization.json for session"
        f" {session_id!r}: {e!r}"
    ) from e
  raw_data = (
      result[1] if isinstance(result, tuple) and len(result) == 2 else result
  )
  if not raw_data:
    raise FileNotFoundError(
        f"No utilization data returned for session {session_id!r}."
    )
  return json.loads(decode_raw_data(raw_data))


def iter_kernels(parsed: dict[str, Any]) -> Iterator[dict[str, Any]]:
  """Yields every kernel entry across all devices of `parsed`."""
  for device in parsed.get("devices", []):
    yield from device.get("kernels", [])


def kernel_needs_duration_fallback(kernel: dict[str, Any]) -> bool:
  """Returns True if a kernel reports a non-positive duration_us."""
  return "duration_us" in kernel and float(kernel["duration_us"] or 0.0) <= 0.0


def needs_duration_fallback(parsed: dict[str, Any]) -> bool:
  """Returns True if any device kernel has duration_us <= 0."""
  return any(
      kernel_needs_duration_fallback(kernel) for kernel in iter_kernels(parsed)
  )


def has_timed_kernel(parsed: dict[str, Any]) -> bool:
  """Returns True if any device kernel does not need a duration fallback."""
  return any(
      not kernel_needs_duration_fallback(kernel)
      for kernel in iter_kernels(parsed)
  )


def _is_named_kernel(name: Any) -> bool:
  """Returns True if `name` is set and is not the default kernel name."""
  return bool(name) and name != _DEFAULT_KERNEL_NAME


def zero_duration_kernel_names(parsed: dict[str, Any]) -> list[str]:
  """Returns the unique named kernels that need a duration fallback."""
  names: list[str] = []
  for kernel in iter_kernels(parsed):
    name = kernel.get("kernel_name", "")
    if (
        kernel_needs_duration_fallback(kernel)
        and _is_named_kernel(name)
        and name not in names
    ):
      names.append(name)
  return names


def _clamp_percent(value: float) -> float:
  """Clamps a percentage to [0.0, 100.0]."""
  return min(100.0, max(0.0, value))


def _read_percent(entry: Any) -> float | None:
  """Reads a clamped percentage from a number or a utilization dict.

  Args:
    entry: A number, or a dict with a `utilization_percent` value.

  Returns:
    The percentage clamped to [0.0, 100.0], or None if `entry` holds no
    numeric percentage.
  """
  if isinstance(entry, (int, float)):
    return _clamp_percent(float(entry))
  if isinstance(entry, dict) and "utilization_percent" in entry:
    try:
      return _clamp_percent(float(entry["utilization_percent"]))
    except (ValueError, TypeError):
      return None
  return None


def _set_percent(metrics: dict[str, Any], key: str, value: float) -> None:
  """Sets `metrics[key]` to `value` if it is a number or a utilization dict."""
  entry = metrics.get(key)
  if isinstance(entry, (int, float)):
    metrics[key] = value
  elif isinstance(entry, dict) and "utilization_percent" in entry:
    entry["utilization_percent"] = value


def _active_xlu_percent(metrics: dict[str, Any]) -> float:
  """Returns the XLU busy percentage from `Avg XLU Busy` or the XLU counters."""
  if "Avg XLU Busy" in metrics:
    return _read_percent(metrics["Avg XLU Busy"]) or 0.0
  xlu_1 = metrics.get("1 XLU Busy")
  xlu_2 = metrics.get("2 XLUs Busy") or metrics.get("2 XLU Busy")
  x1 = float(xlu_1) if isinstance(xlu_1, (int, float)) else 0.0
  x2 = float(xlu_2) if isinstance(xlu_2, (int, float)) else 0.0
  if x1 > 0.0 or x2 > 0.0:
    return _clamp_percent(0.5 * x1 + x2)
  return 0.0


def clamp_utilization_metrics(parsed: dict[str, Any]) -> dict[str, Any]:
  """Clamps all percentage metrics to [0.0, 100.0] and normalizes idle counters.

  Args:
    parsed: Parsed kernel utilization payload, updated in place.

  Returns:
    `parsed`.
  """
  for kernel in iter_kernels(parsed):
    active_mxu = 0.0
    if "mxu_utilization" in kernel:
      try:
        kernel["mxu_utilization"] = _clamp_percent(
            float(kernel["mxu_utilization"])
        )
        active_mxu = kernel["mxu_utilization"]
      except (ValueError, TypeError):
        # Leave non-numeric mxu_utilization values unchanged.
        pass
    other_metrics = kernel.get("other_metrics", {})
    if not isinstance(other_metrics, dict):
      continue
    avg_mxu = _read_percent(other_metrics.get("Avg MXU Busy"))
    if avg_mxu is not None:
      active_mxu = max(active_mxu, avg_mxu)
    active_xlu = _active_xlu_percent(other_metrics)
    # Both active values are in [0, 100], so the idle complements are too.
    _set_percent(other_metrics, "No MXU Busy", 100.0 - active_mxu)
    _set_percent(other_metrics, "No XLU Busy", 100.0 - active_xlu)
    for metric_name, metric_entry in other_metrics.items():
      percent = _read_percent(metric_entry)
      if percent is not None:
        _set_percent(other_metrics, metric_name, percent)
  return parsed


def _fallback_device(device: int | None) -> str | None:
  """Returns `device_to_use` ("TPU:<device>" or None for the first chip)."""
  # The utilization viewer converts the fallback duration to nominal cycles for
  # each chip, so the duration must come from one chip, not a sum over chips.
  return None if device is None else f"TPU:{device}"


def _extract_record_duration_us(record: Any) -> float:
  """Extracts single-execution duration in microseconds from a stats record."""
  if not isinstance(record, dict):
    return 0.0
  avg_duration_us = float(record.get("avg_duration_us") or 0.0)
  if avg_duration_us > 0.0:
    return avg_duration_us
  total_duration_us = float(record.get("total_duration_us") or 0.0)
  execution_count = max(1, int(record.get("execution_count") or 1))
  if total_duration_us > 0.0:
    return total_duration_us / execution_count
  return 0.0


def _fetch_kernel_stats_records(
    get_kernel_stats_fn: GetKernelStatsFn,
    source: Any,
    kernel_name: str | None,
    bypass_cache: bool,
    *,
    device_to_use: str | None = None,
) -> list[dict[str, Any]]:
  """Fetches one chip's kernel_stats records, returning [] on error."""
  try:
    stats = json.loads(
        get_kernel_stats_fn(
            source,
            kernel_name=kernel_name,
            limit=0,
            device_to_use=device_to_use,
            bypass_cache=bypass_cache,
        )
    )
  except (RuntimeError, ValueError, KeyError, OSError, TypeError):
    logging.exception(
        "Failed to look up fallback duration for %r from kernel_stats",
        kernel_name,
    )
    return []
  records = (
      stats.get("kernel_records", []) if isinstance(stats, dict) else stats
  )
  return records if isinstance(records, list) else []


def lookup_fallback_duration_us(
    get_kernel_stats_fn: GetKernelStatsFn,
    source: Any,
    kernel_name: str | None,
    bypass_cache: bool,
    *,
    device_to_use: str | None = None,
) -> float:
  """Queries kernel_stats for average single-execution kernel duration (us).

  Args:
    get_kernel_stats_fn: Callback returning kernel_stats JSON.
    source: Session ID or raw bytes used to query kernel_stats.
    kernel_name: The kernel to look up. If None or empty, the top record
      across all kernels is used.
    bypass_cache: Whether to bypass cache.
    device_to_use: Target device name (for example, `"TPU:0"`). None reads the
      first chip.

  Returns:
    The top record's average single-execution duration in microseconds, or
    0.0 if there is no record or it has no positive duration.
  """
  records = _fetch_kernel_stats_records(
      get_kernel_stats_fn,
      source,
      kernel_name or None,
      bypass_cache,
      device_to_use=device_to_use,
  )
  if records:
    return _extract_record_duration_us(records[0])
  return 0.0


def _index_records_by_name(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
  """Indexes kernel_stats records by their first `kernel_name`."""
  records_by_name: dict[str, dict[str, Any]] = {}
  for record in records:
    if isinstance(record, dict):
      rec_name = record.get("kernel_name")
      if isinstance(rec_name, str) and rec_name not in records_by_name:
        records_by_name[rec_name] = record
  return records_by_name


def _replace_kernels_by_occurrence(
    parsed: dict[str, Any], patched: Any, name: str
) -> None:
  """Copies the recomputed kernels named `name` from `patched` into `parsed`.

  The Nth entry for `(device_id, name)` in `patched` replaces the Nth entry
  for the same key in `parsed`, but only when that entry still needs a duration
  fallback. Timed entries still advance the index, and kernels with other names
  matched by the converter's substring filter keep their original values.

  Args:
    parsed: Parsed kernel utilization payload, updated in place.
    patched: Payload recomputed with a `name` filter and a forced duration.
    name: The exact kernel name to replace.
  """
  if not isinstance(patched, dict):
    return
  replacements: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
  for patched_device in patched.get("devices", []):
    for kernel in patched_device.get("kernels", []):
      if kernel.get("kernel_name") != name:
        continue
      key = (patched_device.get("device_id"), name)
      replacements.setdefault(key, []).append(kernel)
  occurrence_idx: dict[tuple[Any, Any], int] = {}
  for device_entry in parsed.get("devices", []):
    kernels = device_entry.get("kernels", [])
    for index, kernel in enumerate(kernels):
      if kernel.get("kernel_name") != name:
        continue
      key = (device_entry.get("device_id"), name)
      occ = occurrence_idx.get(key, 0)
      occurrence_idx[key] = occ + 1
      candidates = replacements.get(key, [])
      if occ < len(candidates) and kernel_needs_duration_fallback(kernel):
        kernels[index] = candidates[occ]


def patch_zero_duration_kernels(
    parsed: dict[str, Any],
    kernel_names: list[str],
    *,
    records: list[dict[str, Any]],
    recompute_fn: RecomputeKernelFn,
    max_recomputes: int = _MAX_PER_KERNEL_RECOMPUTES,
) -> None:
  """Replaces zero-duration kernels in `parsed` with per-kernel fallbacks.

  Matches each zero-duration kernel to a kernel_stats record by exact
  `kernel_name` so unrelated kernels are never borrowed as a fallback and
  timed kernels keep their measured hardware durations. Stops after
  `max_recomputes` recomputations so O(K * conversion) fallback cost stays
  bounded; any remaining zero-duration kernels trigger the caller's explicit
  `--duration_us` error.

  Args:
    parsed: Parsed kernel utilization payload, updated in place.
    kernel_names: Unique names of zero-duration kernels to recompute.
    records: Unfiltered kernel_stats records.
    recompute_fn: Callback `(kernel_name, duration_us) -> parsed_dict`.
    max_recomputes: Maximum number of per-kernel recomputes to perform.
  """
  records_by_name = _index_records_by_name(records)
  recomputed = 0
  for name in kernel_names:
    fallback_duration_us = _extract_record_duration_us(
        records_by_name.get(name)
    )
    if fallback_duration_us <= 0.0:
      continue
    if recomputed >= max_recomputes:
      break
    recomputed += 1
    _replace_kernels_by_occurrence(
        parsed, recompute_fn(name, fallback_duration_us), name
    )


def has_unnamed_zero_duration_kernel(parsed: dict[str, Any]) -> bool:
  """Returns True if any zero-duration kernel is unnamed or default_kernel."""
  for kernel in iter_kernels(parsed):
    if not kernel_needs_duration_fallback(kernel):
      continue
    if not _is_named_kernel(kernel.get("kernel_name")):
      return True
  return False


def apply_duration_fallback_and_clamp(
    parsed: dict[str, Any],
    *,
    kernel_name: str | None,
    duration_us: float | None,
    source: Any,
    bypass_cache: bool,
    get_kernel_stats_fn: GetKernelStatsFn,
    recompute_fn: RecomputeKernelFn,
    device: int | None = None,
) -> dict[str, Any]:
  """Resolves zero-duration kernels via kernel_stats and clamps metrics.

  The fallback runs only if `duration_us` is None. If no kernel is timed and
  at most one kernel needs a duration, one override recomputes the payload
  using its kernel_stats record or, if none matches by name, the unfiltered
  top record. Otherwise each named zero-duration kernel gets its own exact
  kernel_stats duration (up to `_MAX_PER_KERNEL_RECOMPUTES`) and
  `default_kernel` entries get the top record's duration, while timed kernels
  keep their measured durations.

  Args:
    parsed: Parsed kernel utilization payload.
    kernel_name: The kernel name filter of the request, or None.
    duration_us: The duration override of the request. If set, no fallback
      runs.
    source: Session ID or raw bytes used to query kernel_stats.
    bypass_cache: Whether to bypass cache.
    get_kernel_stats_fn: Callback returning kernel_stats JSON.
    recompute_fn: Callback `(kernel_name, duration_us) -> parsed_dict`.
    device: The 0-based device ID filter for the kernel_stats fallback. None
      reads the first chip.

  Returns:
    The resolved payload, with percentage metrics clamped to [0, 100].

  Raises:
    RuntimeError: If a kernel duration is still 0 after the fallback.
  """
  if needs_duration_fallback(parsed) and duration_us is None:
    device_to_use = _fallback_device(device)
    zero_names = zero_duration_kernel_names(parsed)
    has_unnamed_zero = has_unnamed_zero_duration_kernel(parsed)
    if (
        not has_timed_kernel(parsed)
        and len(zero_names) + int(has_unnamed_zero) <= 1
    ):
      # At most one kernel is in scope and none are timed, so a single override
      # is safe. Try the exact kernel_stats record first; if framework-op naming
      # differs from kernel_utilization naming (e.g., `jit(f)/...`), fall back
      # to the unfiltered top record since no other measured kernel is in scope.
      target_kernel = zero_names[0] if zero_names else None
      fallback_duration_us = lookup_fallback_duration_us(
          get_kernel_stats_fn,
          source,
          target_kernel,
          bypass_cache,
          device_to_use=device_to_use,
      )
      if fallback_duration_us <= 0.0 and target_kernel is not None:
        unfiltered_records = _fetch_kernel_stats_records(
            get_kernel_stats_fn,
            source,
            None,
            bypass_cache,
            device_to_use=device_to_use,
        )
        # A `kernel_name` filter hides other kernels from `parsed`; only borrow
        # the unfiltered top record when `kernel_stats` has at most one record.
        if unfiltered_records and (
            not kernel_name or len(unfiltered_records) == 1
        ):
          fallback_duration_us = _extract_record_duration_us(
              unfiltered_records[0]
          )
      if fallback_duration_us > 0.0:
        parsed = recompute_fn(kernel_name, fallback_duration_us)
    else:
      # A global override would rewrite every kernel's duration, so only the
      # zero-duration kernels are recomputed, one kernel at a time.
      records = _fetch_kernel_stats_records(
          get_kernel_stats_fn,
          source,
          None,
          bypass_cache,
          device_to_use=device_to_use,
      )
      patch_zero_duration_kernels(
          parsed, zero_names, records=records, recompute_fn=recompute_fn
      )
      if has_unnamed_zero and records:
        # Unnamed kernels have no kernel_stats record of their own, so they get
        # the top record's duration, as in the single-override case.
        default_duration_us = _extract_record_duration_us(records[0])
        if default_duration_us > 0.0:
          _replace_kernels_by_occurrence(
              parsed,
              recompute_fn(_DEFAULT_KERNEL_NAME, default_duration_us),
              _DEFAULT_KERNEL_NAME,
          )
  if needs_duration_fallback(parsed):
    raise RuntimeError(
        "Hardware counter duration is 0.0 us. Pass --duration_us=<us> "
        "--force_duration explicitly (obtainable via get_kernel_stats)."
    )
  return clamp_utilization_metrics(parsed)


def compute_kernel_utilization(
    session_id: str,
    *,
    kernel_name: str | None,
    duration_us: float | None,
    force_duration: bool,
    device: int | None,
    raw_bytes: bytes | None,
    bypass_cache: bool,
    loaded_files: tuple[list[bytes], list[str]] | None,
    file_error_label: str,
    convert_fn: ConvertFn,
    get_client_fn: GetClientFn,
    get_kernel_stats_fn: GetKernelStatsFn,
) -> dict[str, Any]:
  """Fetches kernel utilization, fills zero durations, and clamps metrics.

  Args:
    session_id: The XProf session ID for the client fetch and kernel_stats.
    kernel_name: Kernel name filter. None or empty applies no filter.
    duration_us: Kernel duration in microseconds that replaces zero hardware
      cycle counters. If None, zero-duration kernels are recomputed with their
      kernel_stats duration.
    force_duration: Whether `duration_us` also replaces nonzero hardware cycle
      counters.
    device: The 0-based device ID filter. None reads every chip, and the
      kernel_stats fallback then reads the first chip.
    raw_bytes: Raw XSpace bytes to convert and to query kernel_stats with.
      None selects `loaded_files` or the client fetch.
    bypass_cache: Whether to bypass the cache.
    loaded_files: `(file_bytes, file_paths)` of trace files to convert, reused
      by every recompute. None, with `raw_bytes` also None, selects the client
      fetch.
    file_error_label: The input name in the error raised when `loaded_files`
      convert to no data.
    convert_fn: Converts XSpace bytes to tool data.
    get_client_fn: Returns the XProf client for the client fetch.
    get_kernel_stats_fn: Callback returning kernel_stats JSON.

  Returns:
    The parsed kernel utilization JSON, with percentage metrics clamped to
    [0, 100].

  Raises:
    RuntimeError: If the input converts to no data, the client fetch fails, or
      a kernel duration is still 0 after the kernel_stats fallback.
    FileNotFoundError: If the client fetch returns no data.
  """
  fetch = functools.partial(
      fetch_utilization_dict,
      session_id,
      device=device,
      raw_bytes=raw_bytes,
      bypass_cache=bypass_cache,
      loaded_files=loaded_files,
      convert_fn=convert_fn,
      get_client_fn=get_client_fn,
      file_error_label=file_error_label,
  )

  def _recompute(
      target_kernel_name: str | None, fallback_duration_us: float
  ) -> dict[str, Any]:
    return fetch(
        kernel_name=target_kernel_name,
        duration_us=fallback_duration_us,
        force_duration=True,
    )

  parsed = fetch(
      kernel_name=kernel_name,
      duration_us=duration_us,
      force_duration=force_duration,
  )
  if raw_bytes is not None:
    stats_source: Any = raw_bytes
  elif loaded_files is not None and len(loaded_files[0]) == 1:
    stats_source = loaded_files[0][0]
  else:
    stats_source = session_id
  return apply_duration_fallback_and_clamp(
      parsed,
      kernel_name=kernel_name,
      duration_us=duration_us,
      source=stats_source,
      bypass_cache=bypass_cache,
      get_kernel_stats_fn=get_kernel_stats_fn,
      recompute_fn=_recompute,
      device=device,
  )
