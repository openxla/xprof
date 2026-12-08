"""Tool to fetch overview page data from XProf."""

from collections.abc import Iterable, Mapping, MutableMapping, MutableSequence
import json
import logging
import math
import os
import pathlib
import re
import statistics
import types
from typing import Any

from xprof.cli.internal import decorators
from xprof.cli.internal import trace_selection
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools import get_roofline_model_tool
from xprof.protobuf import op_stats_pb2

# Mirrors `kSparseCoreIndexStart` in
# `third_party/xprof/convert/op_stats_to_input_pipeline_analysis.cc` and
# `kMaxDevicesPerHost` in `third_party/xprof/convert/op_stats_combiner.h`.
_SPARSE_CORE_INDEX_START = 1_000_000
_MAX_DEVICES_PER_HOST = 1000

# Keys to extract from overview_page.json for performance summary.
# These keys supplement keys starting with stat_ or sc_.
PERFORMANCE_SUMMARY_KEYS = frozenset({
    "steptime_ms_average",
    "steptime_ms_standard_deviation",
    "active_steptime_ms_average",
    "tc_active_ms_average",
    "sc_active_ms_average",
    "tc_idle_ms_average",
    "tc_infeed_ms_average",
    "tc_outfeed_ms_average",
    "host_transfer_ms_average",
    "sc_step_time_ms_average",
    "sc_idle_ms_average",
    "sc_infeed_ms_average",
    "sc_outfeed_ms_average",
    "mxu_utilization_percent",
    "flop_rate_utilization_relative_to_roofline",
    "device_duty_cycle_percent",
    "memory_bw_utilization_relative_to_hw_limit",
    "program_goodput_percent",
    "host_tf_op_percent",
    "device_tf_op_percent",
    "host_op_time_eager_percent",
    "device_op_time_eager_percent",
    "device_idle_time_percent",
    "hbm_bw_utilization_percent",
    "host_idle_time_percent",
})

# Keys to extract from overview_page.json for run environment.
# These keys supplement keys starting with run_.
RUN_ENVIRONMENT_KEYS = frozenset({
    "is_training",
    "profile_start_time",
    "profile_duration_ms",
    "host_count",
    "task_count",
    "device_type",
    "device_core_count",
    "change_list",
    "build_time",
    "build_target",
})

# Values that the overview page reports when a hardware counter was not
# captured or not reduced, or when the device was nearly idle.
_ABSENT_COUNTER_VALUES = ("0.0%", "0%", "0.0", 0, 0.0)
_UNKNOWN_COUNTER_VALUE = "unknown"
# Overview property that tells if the MXU counter value is missing. The
# overview page writes it as "true" or "false" only when the producer checked
# the counters. Older sessions and other producers do not write it.
_HARDWARE_UNAVAILABLE_KEY = "hardware_utilization_unavailable"
_MXU_UNAVAILABLE_REASON = (
    "Hardware performance counters were not captured or not reduced, or the"
    " device was nearly idle, so the MXU utilization is unknown. Do not report"
    " it as a measured 0%."
)
_TPU_MXU_HINT = (
    "On TPU, run get_kernel_utilization for the measured MXU utilization. If"
    " it has no data, capture the profile again with the profiler option"
    " tpu_perf_counters=True."
)
_COMPUTE_EFFICIENCY_HINT = (
    "compute_efficiency_percent is a cost-model FLOP rate, not MXU"
    " utilization (counts VPU FLOPs, 0 FLOPs for Pallas and custom calls)."
)
# The MXU is a TPU unit, so its utilization does not apply on a GPU. Read-only,
# so that no caller can change the shared status. Callers copy it with `dict()`
# before they put it in the output.
_MXU_NOT_APPLICABLE_ON_GPU_STATUS: Mapping[str, str] = types.MappingProxyType({
    "status": "not_applicable",
    "reason": (
        "The MXU is a TPU unit. This profile is from a GPU, so the MXU"
        " utilization does not apply. It is not 0%."
    ),
    "how_to_get": (
        "Use get_kernel_stats for per-kernel GPU data."
        f" {_COMPUTE_EFFICIENCY_HINT}"
    ),
})


def is_gpu_device_type(device_type: Any) -> bool:
  """Returns True if an overview `device_type` value names a GPU.

  This uses the same check as the overview page converter, which selects the
  GPU analysis table when the device type contains "GPU".

  Args:
    device_type: The `device_type` value from the overview page run environment,
      for example "Nvidia GPU (Hopper)" or "TPU v5p".
  """
  return isinstance(device_type, str) and "GPU" in device_type


def _is_gpu_or_cpu(device_type: str | None) -> bool:
  """Returns True if `device_type` names a GPU or CPU device.

  Mirrors `ParseHardwareType` in
  `third_party/xprof/utils/hardware_type_utils.cc`. TPU device types do not
  always contain "TPU" (for example, code names), so an unknown or missing
  device type counts as a possible TPU.

  Args:
    device_type: The `device_type` value from the overview page.
  """
  return is_gpu_device_type(device_type) or device_type == "CPU"


def _mxu_unavailable_status(*, device_type: str | None) -> dict[str, str]:
  """Returns the `mxu_utilization_status` dict for missing MXU counters.

  Args:
    device_type: The `device_type` value from the overview page. The TPU hint is
      left out for GPU and CPU devices.
  """
  how_to_get = (
      _COMPUTE_EFFICIENCY_HINT
      if _is_gpu_or_cpu(device_type)
      else f"{_TPU_MXU_HINT} {_COMPUTE_EFFICIENCY_HINT}"
  )
  return {
      "status": "unavailable",
      "reason": _MXU_UNAVAILABLE_REASON,
      "how_to_get": how_to_get,
  }


def _hardware_counters_absent(*, mxu_util: Any, hbm_counter_util: Any) -> bool:
  """Returns True if the overview values show that no counters were captured.

  This is the fallback rule for overview data without the
  `hardware_utilization_unavailable` property. A measured MXU value is never
  hidden. An "unknown" HBM value counts as absent, the same as a missing or
  zero value.

  Args:
    mxu_util: The `mxu_utilization_percent` value from the overview page.
    hbm_counter_util: The `hbm_utilization_percent` value from the overview
      page. This is the hardware counter value, not the roofline estimate.
  """
  if mxu_util == _UNKNOWN_COUNTER_VALUE:
    return True
  return all(
      val is None or val in (*_ABSENT_COUNTER_VALUES, _UNKNOWN_COUNTER_VALUE)
      for val in (mxu_util, hbm_counter_util)
  )


def _parse_hardware_unavailable(value: Any) -> bool | None:
  """Returns the `hardware_utilization_unavailable` property as a bool.

  Args:
    value: The property value from the overview page, or None if the property is
      missing.

  Returns:
    True for "true", False for "false" (case-insensitive), or None for a
    missing or unrecognized value. None means that the producer did not check
    the counters.
  """
  if value is None:
    return None
  return {"true": True, "false": False}.get(str(value).strip().lower())


def _mxu_counters_unavailable(
    *, mxu_util: Any, hbm_counter_util: Any, hardware_unavailable: Any
) -> bool:
  """Returns True if the MXU counter value is missing.

  A "true" or "false" `hardware_unavailable` value decides. When the value is
  missing or unrecognized, `_hardware_counters_absent` decides.

  Args:
    mxu_util: The `mxu_utilization_percent` value from the overview page.
    hbm_counter_util: The `hbm_utilization_percent` value from the overview
      page. This is the hardware counter value, not the roofline estimate.
    hardware_unavailable: The `hardware_utilization_unavailable` value from the
      overview page, or None if the overview page does not have it.
  """
  parsed_flag = _parse_hardware_unavailable(hardware_unavailable)
  if parsed_flag is not None:
    return parsed_flag
  return _hardware_counters_absent(
      mxu_util=mxu_util, hbm_counter_util=hbm_counter_util
  )


def _mark_mxu_unavailable_if_no_counters(
    performance_summary: MutableMapping[str, Any],
    *,
    hbm_counter_util: Any,
    hardware_unavailable: Any,
    device_type: str | None,
) -> None:
  """Marks the MXU value as unavailable when no counters were captured.

  If `is_gpu_device_type(device_type)` is True, the status is
  "not_applicable". Otherwise, the `hardware_unavailable` flag decides when it
  is "true" or "false". When the flag is missing, `_hardware_counters_absent`
  decides from the MXU value in `performance_summary` and `hbm_counter_util`.
  An "unknown" MXU value is always unavailable. If the MXU value is
  unavailable, this function changes `performance_summary` in place: it sets
  `mxu_utilization_percent` to None and adds `mxu_utilization_status` (a dict
  with `status`, `reason` and `how_to_get`). Otherwise, it does not change
  `performance_summary`.

  Args:
    performance_summary: The performance summary to update. It can contain the
      `mxu_utilization_percent` value from the overview page.
    hbm_counter_util: The `hbm_utilization_percent` value from the overview
      page. This is the hardware counter value, not the roofline estimate.
    hardware_unavailable: The `hardware_utilization_unavailable` value from the
      overview page, or None if the overview page does not have it.
    device_type: The `device_type` value from the overview page. On a GPU, the
      MXU utilization does not apply, so the status is "not_applicable".
  """
  if is_gpu_device_type(device_type):
    performance_summary["mxu_utilization_percent"] = None
    performance_summary["mxu_utilization_status"] = dict(
        _MXU_NOT_APPLICABLE_ON_GPU_STATUS
    )
    return
  mxu_util = performance_summary.get("mxu_utilization_percent")
  unavailable = _mxu_counters_unavailable(
      mxu_util=mxu_util,
      hbm_counter_util=hbm_counter_util,
      hardware_unavailable=hardware_unavailable,
  )
  # An "unknown" MXU value is not a number, even if the flag is "false".
  if unavailable or mxu_util == _UNKNOWN_COUNTER_VALUE:
    performance_summary["mxu_utilization_percent"] = None
    performance_summary["mxu_utilization_status"] = _mxu_unavailable_status(
        device_type=device_type
    )


# Default per-request deadline, in seconds, for `get_overview` fetches.
DEFAULT_RPC_DEADLINE_S = 120

# Canonical DEADLINE_EXCEEDED status code.
_DEADLINE_EXCEEDED_CODE = 4

# Number of largest hosts listed in a TIMEOUT result.
_TIMEOUT_TOP_HOSTS = 5


class _FetchTimeoutError(Exception):
  """A tool fetch ran past its deadline.

  Attributes:
    tool_name: Name of the XProf tool whose fetch timed out.
    deadline_s: Deadline of the fetch, in seconds.
  """

  def __init__(self, tool_name: str, deadline_s: int):
    super().__init__(f"{tool_name!r} did not finish within {deadline_s} s")
    self.tool_name = tool_name
    self.deadline_s = deadline_s


def _is_deadline_exceeded(error: BaseException) -> bool:
  """Returns True if `error` is an RPC error with status DEADLINE_EXCEEDED."""
  if isinstance(error, TimeoutError):
    return True
  if not decorators.is_rpc_exception(error):
    return False
  codes = [getattr(error, "application_error", None)]
  status = getattr(error, "util_status", None)
  for getter_name in ("CanonicalCode", "code_int"):
    getter = getattr(status, getter_name, None)
    if callable(getter):
      try:
        codes.append(getter())
      except (AttributeError, TypeError, ValueError):
        pass
  return _DEADLINE_EXCEEDED_CODE in codes


def _fetch(
    client: xprof_client.CachedXprofClient,
    tool_name: str,
    session_id: str,
    rpc_deadline_s: int,
    **kwargs: Any,
) -> Any:
  """Fetches tool data; raises `_FetchTimeoutError` on a deadline exceeded."""
  try:
    return client.fetch(
        tool_name=tool_name,
        session_id=session_id,
        rpc_deadline_s=rpc_deadline_s,
        **kwargs,
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    if _is_deadline_exceeded(e):
      raise _FetchTimeoutError(tool_name, rpc_deadline_s) from e
    raise


def _session_size(session_id: str) -> dict[str, Any] | None:
  """Returns host count and per-host data sizes for a stored session, if known."""
  del session_id
  return None


def _timeout_result(session_id: str, error: _FetchTimeoutError) -> str:
  """Builds the JSON result returned when a fetch exceeds its deadline."""
  payload: dict[str, Any] = {
      "status": "TIMEOUT",
      "tool": error.tool_name,
      "deadline_s": error.deadline_s,
      "message": (
          f"The server did not return {error.tool_name} for session"
          f" {session_id} within {error.deadline_s} s. Large multi-host"
          " sessions can take longer than that to process."
      ),
      "hint": (
          "Try `get_hosts` to list the hosts, or `get_hlo_stats` /"
          " `get_top_hlo_ops`, which read less data. To wait longer, rerun"
          " with a larger --rpc_deadline_s."
      ),
  }
  session = _session_size(session_id)
  if session is not None:
    payload["session"] = session
  return json.dumps(payload, indent=2)


def _populate_roofline_fallback(
    client: xprof_client.CachedXprofClient,
    session_id: str,
    performance_summary: dict[str, Any],
    *,
    bypass_cache: bool = False,
    rpc_deadline_s: int = DEFAULT_RPC_DEADLINE_S,
) -> None:
  """Plumbs roofline metrics into performance_summary if missing or 0.0%."""
  flop_roofline = performance_summary.get(
      "flop_rate_utilization_relative_to_roofline"
  )
  mem_bw = performance_summary.get("memory_bw_utilization_relative_to_hw_limit")
  hbm_bw = performance_summary.get("hbm_bw_utilization_percent")

  needs_flop = not flop_roofline or flop_roofline in (
      "0.0%",
      "0%",
      "0.0",
      0,
      0.0,
  )
  needs_mem = (not mem_bw or mem_bw in ("0.0%", "0%", "0.0", 0, 0.0)) and (
      not hbm_bw or hbm_bw in ("0.0%", "0%", "0.0", 0, 0.0)
  )

  try:
    result = _fetch(
        client,
        "roofline_model.json",
        session_id,
        rpc_deadline_s,
        bypass_cache=bypass_cache,
    )
    if not result or (isinstance(result, tuple) and not result[1]):
      result = _fetch(
          client,
          "roofline_model",
          session_id,
          rpc_deadline_s,
          bypass_cache=bypass_cache,
      )
    if isinstance(result, tuple) and len(result) == 2:
      _, data = result
    else:
      data = result

    if not data:
      return

    if isinstance(data, bytes):
      data = data.decode("utf-8", errors="replace")

    roofline_data = json.loads(data)
    if not isinstance(roofline_data, list) or not roofline_data:
      return

    table_data = roofline_data[0]
    cols = [col.get("id", "") for col in table_data.get("cols", [])]
    rows = table_data.get("rows", [])
    if not rows:
      return

    def _extract_row(row: dict[str, Any]) -> dict[str, Any]:
      vals = [
          cell.get("v") if isinstance(cell, dict) else cell
          for cell in row.get("c", [])
      ]
      return dict(zip(cols, vals))

    prog_dict = _extract_row(rows[0])

    def safe_float(val: Any) -> float | None:
      if val is None:
        return None
      try:
        return float(val)
      except (ValueError, TypeError):
        return None

    roofline_eff = safe_float(prog_dict.get("roofline_efficiency"))
    compute_eff = safe_float(prog_dict.get("compute_efficiency"))
    max_mem_bw = safe_float(prog_dict.get("max_mem_bw_utilization"))
    bound_by = prog_dict.get("bound_by")
    operational_intensity = safe_float(prog_dict.get("operational_intensity"))

    if needs_flop and roofline_eff is not None:
      roofline_str = f"{roofline_eff * 100.0:.2f}%"
      performance_summary["roofline_efficiency_percent"] = roofline_str
      performance_summary["flop_rate_utilization_relative_to_roofline"] = (
          roofline_str
      )

    if compute_eff is not None:
      # The uncorrected XLA cost-model value. get_kpi_metrics uses the
      # corrected get_roofline_model value instead when custom call FLOPs are
      # derived from shapes (see its flops_provenance field).
      performance_summary["compute_efficiency_percent"] = (
          f"{compute_eff * 100.0:.2f}%"
      )

    if needs_mem and max_mem_bw is not None:
      max_mem_bw_str = f"{max_mem_bw * 100.0:.2f}%"
      performance_summary["max_mem_bw_utilization_percent"] = max_mem_bw_str
      performance_summary["memory_bw_utilization_relative_to_hw_limit"] = (
          max_mem_bw_str
      )
      performance_summary["hbm_bw_utilization_percent"] = max_mem_bw_str

    if (needs_flop or needs_mem) and bound_by:
      performance_summary["bound_by"] = bound_by
    if (needs_flop or needs_mem) and operational_intensity is not None:
      performance_summary["operational_intensity_flop_per_byte"] = round(
          operational_intensity, 4
      )

    prog_total = safe_float(prog_dict.get("total_self_time_percent"))
    custom_call_share_pct = (
        get_roofline_model_tool.compute_custom_call_share_pct(
            rows[1:],
            row_to_dict=_extract_row,
            prog_total=prog_total,
            session_id=session_id,
            client=client,
            bypass_cache=bypass_cache,
        )
    )
    if custom_call_share_pct >= 10.0:
      performance_summary["custom_call_share_pct"] = custom_call_share_pct
      performance_summary["custom_call_warning"] = (
          get_roofline_model_tool.format_custom_call_warning(
              custom_call_share_pct
          )
      )
  except (KeyError, ValueError, TypeError, json.JSONDecodeError, OSError):
    logging.exception("Failed to fetch roofline fallback")


def _accumulate_step_host_maxes(
    steps: Iterable[Iterable[tuple[int, str, float]]],
) -> dict[tuple[int, str], list[float]]:
  """Accumulates the per-step maximum duration in ms for each host across steps.

  Args:
    steps: For each step, an iterable of `(core_id, hostname, duration_ms)`
      tuples across cores.

  Returns:
    Mapping from `(src_host_id, hostname)` to the list of per-step maximum
    durations in milliseconds.
  """
  by_group: dict[tuple[int, str], list[float]] = {}
  for step_records in steps:
    per_host_step_max: dict[tuple[int, str], float] = {}
    for core_id, raw_host, dur_ms in step_records:
      if (
          core_id >= _SPARSE_CORE_INDEX_START
          or not math.isfinite(dur_ms)
          or dur_ms <= 0
      ):
        continue
      src_host_id = max(core_id, 0) // _MAX_DEVICES_PER_HOST
      group_key = (src_host_id, raw_host)
      if dur_ms > per_host_step_max.get(group_key, 0.0):
        per_host_step_max[group_key] = dur_ms
    for group_key, dur_ms in per_host_step_max.items():
      by_group.setdefault(group_key, []).append(dur_ms)
  return by_group


def _format_per_host_summaries(
    by_group: dict[tuple[int, str], list[float]],
    local_stems: list[str],
) -> dict[str, dict[str, str]]:
  """Formats per-host step-time lists into `steptime_ms_*` summary dicts."""
  groups = sorted(by_group)
  if len(groups) < 2:
    return {}

  use_local_stems = (
      bool(local_stems)
      and len({g[0] for g in groups}) == len(groups)
      and all(0 <= g[0] < len(local_stems) for g in groups)
  )
  distinct_raw_hosts = len({g[1] for g in groups if g[1]}) == len(groups)

  per_host: dict[str, dict[str, str]] = {}
  for src_host_id, raw_host in groups:
    vals = by_group[(src_host_id, raw_host)]
    if not vals:
      continue
    if use_local_stems:
      label = local_stems[src_host_id]
    elif distinct_raw_hosts:
      label = raw_host
    elif raw_host:
      label = f"{raw_host}_{src_host_id}"
    else:
      label = f"host_{src_host_id}"
    avg_ms = statistics.mean(vals)
    std_ms = statistics.stdev(vals) if len(vals) > 1 else 0.0
    per_host[label] = {
        "steptime_ms_average": f"{avg_ms:.2f}",
        "steptime_ms_standard_deviation": f"{std_ms:.2f}",
        "steptime_ms_minimum": f"{min(vals):.2f}",
        "steptime_ms_maximum": f"{max(vals):.2f}",
    }
  return per_host if len(per_host) >= 2 else {}


def _extract_per_host_from_op_stats_file(
    client: xprof_client.CachedXprofClient,
    session_id: str,
    local_paths: list[str],
    local_stems: list[str],
) -> dict[str, dict[str, str]]:
  """Reads per-host step-time summaries from an owned `ALL_HOSTS.op_stats_v2.pb`."""
  if len(local_paths) < 2 or len(local_stems) < 2:
    return {}
  try:
    raw_bytes: bytes | None = None
    read_owned_fn = getattr(client, "read_owned_op_stats_bytes", None)
    if callable(read_owned_fn):
      candidate = read_owned_fn(session_id, xspace_paths=local_paths)
      if isinstance(candidate, bytes):
        raw_bytes = candidate
    if raw_bytes is None:
      get_owned_fn = getattr(client, "get_owned_op_stats_path", None)
      if callable(get_owned_fn):
        op_stats_path = get_owned_fn(session_id, xspace_paths=local_paths)
        if isinstance(op_stats_path, (str, os.PathLike)):
          op_stats_file = pathlib.Path(op_stats_path)
          if op_stats_file.is_file():
            raw_bytes = op_stats_file.read_bytes()
    if not raw_bytes:
      return {}
    op_stats = op_stats_pb2.OpStats()
    op_stats.ParseFromString(raw_bytes)
    env_hosts = op_stats.run_environment.host_count
    if env_hosts > 0 and env_hosts != len(local_stems):
      return {}
    core_details = op_stats.core_id_to_details

    def iter_op_stats_steps() -> Iterable[Iterable[tuple[int, str, float]]]:
      for seq in op_stats.step_db.step_sequence:
        yield (
            (
                int(core_id),
                str(core_details[core_id].hostname or "").strip()
                if core_id in core_details
                else "",
                float(step_info.duration_ps) / 1e9,
            )
            for core_id, step_info in seq.step_info_per_core.items()
            if step_info.duration_ps > 0
        )

    by_group = _accumulate_step_host_maxes(iter_op_stats_steps())
    if len(by_group) != len(local_stems) or {g[0] for g in by_group} != set(
        range(len(local_stems))
    ):
      return {}
    return _format_per_host_summaries(by_group, local_stems)
  except Exception:  # pylint: disable=broad-exception-caught
    logging.exception("Failed to read ALL_HOSTS.op_stats_v2.pb")
    return {}


def _extract_per_host_step_time_ms(
    client: xprof_client.CachedXprofClient,
    session_id: str,
    local_stems: list[str],
    local_paths: list[str] | None = None,
    rpc_deadline_s: int = DEFAULT_RPC_DEADLINE_S,
) -> dict[str, dict[str, str]]:
  """Computes per-host step-time summaries from OpStats or pod_viewer records.

  Matches C++ `ComputeStepTimeSummaryInMs` in
  `op_stats_to_input_pipeline_analysis`: for each step, takes the maximum
  step duration across all non-SparseCore cores belonging to each host, then
  computes average, sample standard deviation, minimum, and maximum across
  steps.

  Args:
    client: The XProf client.
    session_id: The XProf session ID.
    local_stems: Trace stems in `SessionSnapshot` merge order for local runs.
    local_paths: Selected local trace file paths for local runs.
    rpc_deadline_s: Deadline in seconds for each fetch.

  Returns:
    Mapping from host or trace stem to per-host `steptime_ms_*` strings, or an
    empty dict when fewer than 2 hosts have step records.
  """
  if local_paths:
    from_op_stats = _extract_per_host_from_op_stats_file(
        client, session_id, local_paths, local_stems
    )
    if from_op_stats:
      return from_op_stats

  try:
    result = _fetch(client, "pod_viewer.json", session_id, rpc_deadline_s)
    if not result or (isinstance(result, tuple) and not result[1]):
      result = _fetch(client, "pod_viewer", session_id, rpc_deadline_s)
    if isinstance(result, tuple) and len(result) == 2:
      _, data = result
    else:
      data = result
    if not data:
      return {}
    if isinstance(data, bytes):
      data = data.decode("utf-8", errors="replace")
    pod_data = json.loads(data)
    if not isinstance(pod_data, dict):
      return {}
    pod_map = pod_data.get("podStatsSequence", {}).get("podStatsMap", [])
    if not isinstance(pod_map, list) or not pod_map:
      return {}

    def iter_pod_viewer_steps() -> Iterable[list[tuple[int, str, float]]]:
      for entry in pod_map:
        if not isinstance(entry, dict):
          continue
        cores = entry.get("podStatsPerCore", {})
        if not isinstance(cores, dict):
          continue
        step_records: list[tuple[int, str, float]] = []
        for core_id_str, record in cores.items():
          if not isinstance(record, dict):
            continue
          try:
            core_id = int(core_id_str)
          except (ValueError, TypeError):
            core_id = 0
          raw_host = str(
              record.get("hostName") or record.get("host_name") or ""
          ).strip()
          try:
            dur_us = float(
                record.get(
                    "totalDurationUs", record.get("total_duration_us", 0)
                )
            )
          except (ValueError, TypeError):
            continue
          step_records.append((core_id, raw_host, dur_us / 1000.0))
        yield step_records

    by_group = _accumulate_step_host_maxes(iter_pod_viewer_steps())
    return _format_per_host_summaries(by_group, local_stems)
  except _FetchTimeoutError:
    raise
  except (KeyError, ValueError, TypeError, json.JSONDecodeError, OSError):
    logging.exception("Failed to extract per-host step time from pod_viewer")
    return {}
  except Exception:  # pylint: disable=broad-exception-caught
    logging.exception("Unexpected error fetching pod_viewer for %s", session_id)
    return {}


def _populate_multi_host_step_time(
    client: xprof_client.CachedXprofClient,
    session_id: str,
    performance_summary: dict[str, Any],
    run_environment: dict[str, Any],
    rpc_deadline_s: int = DEFAULT_RPC_DEADLINE_S,
    timed_out: MutableSequence[str] | None = None,
) -> None:
  """Annotates multi-host step-time scope and per-host step-time breakdown.

  Args:
    client: The XProf client.
    session_id: The session ID.
    performance_summary: Summary dict to annotate in place.
    run_environment: Run environment of the session.
    rpc_deadline_s: Deadline in seconds for each fetch.
    timed_out: Names of requests that already ran past their deadline. If it is
      not empty, the per-host fetch is skipped; a per-host fetch that times out
      is appended to it.
  """
  try:
    host_count = int(run_environment.get("host_count", 1))
  except (ValueError, TypeError):
    host_count = 1

  is_local = False
  local_paths: list[str] = []
  local_stems: list[str] = []
  is_local_fn = getattr(client, "is_local_session", None)
  select_paths_fn = getattr(client, "select_paths", None)
  if callable(is_local_fn) and callable(select_paths_fn):
    try:
      is_local_res = is_local_fn(session_id)
      if isinstance(is_local_res, bool) and is_local_res:
        is_local = True
        raw_paths = list(select_paths_fn(session_id))
        if all(isinstance(p, (str, os.PathLike)) for p in raw_paths):
          local_paths = [str(p) for p in raw_paths]
          local_stems = [trace_selection.trace_stem(p) for p in raw_paths]
    except (OSError, ValueError, TypeError):
      local_paths = []
      local_stems = []

  if is_local:
    if len(local_stems) < 2:
      return
    num_hosts = len(local_stems)
  else:
    if host_count < 2:
      return
    num_hosts = host_count

  per_host: dict[str, dict[str, str]] = {}
  if not timed_out:
    try:
      per_host = _extract_per_host_step_time_ms(
          client,
          session_id,
          local_stems,
          local_paths=local_paths,
          rpc_deadline_s=rpc_deadline_s,
      )
    except _FetchTimeoutError as e:
      if timed_out is not None:
        timed_out.append(e.tool_name)
  if per_host:
    performance_summary["per_host_step_time_ms"] = per_host
    num_hosts = max(num_hosts, len(per_host))

  if (
      "steptime_ms_average" not in performance_summary
      and "steptime_ms_standard_deviation" not in performance_summary
      and not per_host
  ):
    return

  performance_summary["step_time_scope"] = "per_step_max_across_hosts"
  performance_summary["step_time_warning"] = (
      trace_selection.format_step_time_warning(
          trace_selection.traits_for("get_overview").step_time_fields,
          num_hosts=num_hosts,
      )
  )


@decorators.cached(expire=86400, ignore=("rpc_deadline_s",))
def get_overview(
    session_id: str,
    include_command: bool = False,
    bypass_cache: bool = False,
    *,
    rpc_deadline_s: int = DEFAULT_RPC_DEADLINE_S,
) -> str:
  """Gets a comprehensive overview of the XProf session.

  **Use this** to get a unified view of the session's performance summary,
  run environment, and normalized metrics.
  Args:
      session_id: The unique XProf session ID.
      include_command: Whether to include the full command line in the run
        environment (can be noisy).
      bypass_cache: Whether to bypass cache and recompute metrics.
      rpc_deadline_s: Deadline in seconds for each request to the server. When
        the overview request runs past it, the result has `status` `TIMEOUT` and
        hints at faster tools instead of an error. When an optional roofline or
        per-host request runs past it, the overview is returned with `status`
        `PARTIAL` and the `timed_out_requests` listed. TIMEOUT and PARTIAL
        results are not cached.

  Returns:
      A JSON-formatted string containing 'performance_summary',
      'run_environment', and 'normalized_metrics', or a `TIMEOUT` result.
  """
  session_id = str(session_id)
  client = xprof_client.get_client()
  try:
    # The server routes `overview_page` and `overview_page.json` to the same
    # processor, so one request is enough.
    result = _fetch(
        client,
        "overview_page.json",
        session_id,
        rpc_deadline_s,
        format="json",
        bypass_cache=bypass_cache,
    )
    if isinstance(result, tuple) and len(result) == 2:
      _, data = result
    else:
      data = result
    if not data:
      raise FileNotFoundError("No overview data returned for the session")
    if isinstance(data, bytes):
      data = data.decode("utf-8", errors="replace")
    overview_data = json.loads(data)
    if not isinstance(overview_data, list) or not overview_data:
      raise ValueError("Unexpected overview page data format")
    # Aggregate p_dict from all sections
    all_p_dict = {}
    for section in overview_data:
      all_p_dict.update(section.get("p", {}))
    # Look for run environment table in overview_data sections to extract
    # hostname, bns and command.
    hostname, bns, command = None, None, None
    for section in overview_data:
      if "cols" in section and "rows" in section:
        cols = section.get("cols", [])
        rows = section.get("rows", [])
        col_map = {col.get("id"): i for i, col in enumerate(cols)}
        # If host_id is in columns, assume this is run environment table
        if "host_id" in col_map and rows and rows[0].get("c"):
          row_values = [c.get("v") for c in rows[0]["c"]]
          if (index := col_map.get("host_id")) is not None:
            hostname = row_values[index]
          if (index := col_map.get("bns_address")) is not None:
            bns = row_values[index]
          if (index := col_map.get("command_line")) is not None:
            command = row_values[index]
          break
    # Extract Performance Summary
    performance_summary = {}
    for key, val in all_p_dict.items():
      if (
          key.startswith("stat_")
          or key.startswith("sc_")
          or key in PERFORMANCE_SUMMARY_KEYS
      ):
        performance_summary[key] = val

    _mark_mxu_unavailable_if_no_counters(
        performance_summary,
        hbm_counter_util=all_p_dict.get("hbm_utilization_percent"),
        hardware_unavailable=all_p_dict.get(_HARDWARE_UNAVAILABLE_KEY),
        device_type=all_p_dict.get("device_type"),
    )

    # Roofline and per-host step-time requests only fill in extra fields. If
    # one runs past the deadline, keep the overview and report what is missing
    # instead of dropping the whole result.
    timed_out: list[str] = []
    try:
      _populate_roofline_fallback(
          client,
          session_id,
          performance_summary,
          bypass_cache=bypass_cache,
          rpc_deadline_s=rpc_deadline_s,
      )
    except _FetchTimeoutError as e:
      timed_out.append(e.tool_name)

    # Extract Run Environment
    run_environment = {}
    for key, val in all_p_dict.items():
      if key.startswith("run_") or key in RUN_ENVIRONMENT_KEYS:
        if key == "run_command" and not include_command:
          continue
        run_environment[key] = val
    if hostname:
      run_environment["hostname"] = hostname
    if bns:
      run_environment["bns"] = bns
    if include_command and command and "run_command" not in run_environment:
      run_environment["run_command"] = command
    if "device_type" in all_p_dict:
      run_environment["device_type"] = all_p_dict["device_type"]
    if command:
      match = re.search(
          r"--streamz_default_root_labels=\S*xmanager:int:(\d+)", command
      )
      if match:
        run_environment["xid"] = match.group(1)

    _populate_multi_host_step_time(
        client,
        session_id,
        performance_summary,
        run_environment,
        rpc_deadline_s=rpc_deadline_s,
        timed_out=timed_out,
    )

    output: dict[str, Any] = {
        "performance_summary": performance_summary,
        "run_environment": run_environment,
    }
    if timed_out:
      output["status"] = "PARTIAL"
      output["timed_out_requests"] = timed_out
      output["deadline_s"] = rpc_deadline_s
      output["note"] = (
          f"{', '.join(repr(t) for t in timed_out)} did not finish within"
          f" {rpc_deadline_s} s,"
          " so the fields it fills in are missing and later optional requests"
          " were skipped. Rerun with a larger --rpc_deadline_s for the full"
          " overview."
      )

    return json.dumps(output, indent=2)
  except _FetchTimeoutError as e:
    logging.warning("Overview for session %s timed out: %s", session_id, e)
    return _timeout_result(session_id, e)
  except (FileNotFoundError, ValueError):
    raise
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.exception("Error fetching overview data for session %s", session_id)
    raise RuntimeError(f"Error fetching overview data: {e}") from e
