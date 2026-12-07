"""Tool to check if an XProf session is host-bound using multi-source telemetry."""

from collections.abc import Mapping
import json
import logging
import re
from typing import Any

from xprof.cli.internal import decorators
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools import get_overview_tool
from xprof.cli.tools import get_utilization_viewer_tool

# Four-condition threshold constants from canonical Lumini diagnostic pipeline
_IDLE_TIME_RATIO_HIGH_THRESHOLD_PERCENT: float = 10.0
_MXU_IDLENESS_HIGH_THRESHOLD_PERCENT: float = 70.0
_HBM_BW_LOW_THRESHOLD_PERCENT: float = 30.0
_ICI_BW_LOW_THRESHOLD_PERCENT: float = 30.0
_DUTY_CYCLE_HIGH_THRESHOLD_PERCENT: float = 50.0

# Metrics that come from TPU hardware counters or TPU-only units. They do not
# apply to GPU profiles, so the tool reports them as None on a GPU.
_TPU_ONLY_METRICS: tuple[str, ...] = (
    "tpu_duty_cycle_percent",
    "mxu_idleness_percent",
    "hbm_bandwidth_utilization_percent",
    "ici_read_utilization_percent",
    "ici_write_utilization_percent",
)

# RPC deadline for each fetch of the optional barrier-cores lookup. On large
# sessions `trace_viewer.json` can take minutes (the client's default deadline
# is 600 s). The deadline is short so that the lookup cannot dominate the
# check; when it times out the check falls back to no barrier time.
_BARRIER_CORES_RPC_DEADLINE_S: int = 30

_ICI_OP_PATTERNS: tuple[str, ...] = (
    "all-reduce",
    "all-gather",
    "all-to-all",
    "reduce-scatter",
    "collective-broadcast",
    "collective-permute",
)
_HBM_OP_PATTERNS: tuple[str, ...] = ("copy-start", "copy", "copy-done")


def _parse_json_safely(response: Any) -> dict[str, Any]:
  """Parses JSON string or object safely with robust error handling and logging."""
  if not response:
    return {}
  if isinstance(response, dict):
    return response
  if isinstance(response, list):
    if response and isinstance(response[0], dict):
      return response[0]
    return {}
  if isinstance(response, bytes):
    try:
      response = response.decode("utf-8", errors="replace")
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning("Failed to decode bytes response: %s", e)
      return {}
  if not isinstance(response, str):
    return {}
  try:
    parsed = json.loads(response)
    if isinstance(parsed, dict):
      return parsed
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
      return parsed[0]
  except json.JSONDecodeError as e:
    logging.warning(
        "Failed to decode JSON response (error: %s): %s",
        e,
        response[:200],
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.warning("Unexpected error parsing tool response: %s", e)
  return {}


def _metric_raw_time(metrics: Any) -> float:
  """Returns `rawTime` (or snake_case `raw_time`) from metrics, else 0.0."""
  if not isinstance(metrics, Mapping):
    return 0.0
  raw_time = metrics.get("rawTime")
  if raw_time is None:
    raw_time = metrics.get("raw_time")
  return float(raw_time or 0.0)


def _is_timed_idle_node(node: Any) -> bool:
  """Returns whether `node` is an `IDLE` node with positive raw time."""
  if not isinstance(node, Mapping):
    return False
  name = str(node.get("name") or "").upper()
  xla_info = node.get("xla")
  xla_cat = (
      str(xla_info.get("category") or "").upper()
      if isinstance(xla_info, Mapping)
      else ""
  )
  return (name == "IDLE" or xla_cat == "IDLE") and _metric_raw_time(
      node.get("metrics")
  ) > 0


def _has_idle_op_time(start_node: Mapping[str, Any]) -> bool:
  """Returns whether `start_node` or a direct child is a timed `IDLE` node."""
  if _is_timed_idle_node(start_node):
    return True
  children = start_node.get("children", [])
  if not isinstance(children, list):
    return False
  return any(_is_timed_idle_node(child) for child in children)


def _classify_op_time(
    node: Mapping[str, Any], metrics: Any
) -> tuple[float, float, float]:
  """Classifies one HLO op node's raw time into (compute, HBM, ICI)."""
  name = str(node.get("name") or "").lower()
  raw_xla_info = node.get("xla")
  xla_info = raw_xla_info if isinstance(raw_xla_info, Mapping) else {}
  category = str(xla_info.get("category") or "").lower()
  raw_time = _metric_raw_time(metrics)

  if any(pat in name or pat in category for pat in _ICI_OP_PATTERNS):
    return 0.0, 0.0, raw_time
  if any(pat in name or pat in category for pat in _HBM_OP_PATTERNS):
    return 0.0, raw_time, 0.0
  return raw_time, 0.0, 0.0


def _traverse_and_sum_hlo_times(
    node: Any,
) -> tuple[float, float, float]:
  """Sums compute, HBM, and ICI times in picoseconds across an op profile AST.

  Args:
    node: AST node from hlo_op_profile.json.

  Returns:
    A tuple of (compute_time_ps, hbm_time_ps, ici_time_ps).
  """
  if not isinstance(node, Mapping):
    return 0.0, 0.0, 0.0

  metrics = node.get("metrics", {})
  occurrences = (
      int(metrics.get("occurrences") or 0)
      if isinstance(metrics, Mapping)
      else 0
  )
  raw_name = str(node.get("name") or "")
  xla_info = node.get("xla")
  # Executable XLA op nodes (leaves, fusions, TensorCore ops with timed
  # SparseCore children, and IDLE nodes) carry an `xla` mapping and are not
  # deduplication wrappers. Count only the op's own raw time without descending
  # into children.
  if (
      isinstance(xla_info, Mapping)
      and xla_info
      and not raw_name.endswith(" and its duplicate(s)")
  ):
    if occurrences > 0:
      return _classify_op_time(node, metrics)
    return 0.0, 0.0, 0.0

  compute_time = 0.0
  hbm_time = 0.0
  ici_time = 0.0
  children = node.get("children", [])

  # Grouping nodes (root, categories, deduplication wrappers) and synthetic
  # test trees without `xla` recurse into children; count `node` itself only
  # when it has no timed children.
  children_raw_time = 0.0
  if isinstance(children, list):
    for child in children:
      if isinstance(child, Mapping):
        children_raw_time += _metric_raw_time(child.get("metrics"))
        c_time, m_time, i_time = _traverse_and_sum_hlo_times(child)
        compute_time += c_time
        hbm_time += m_time
        ici_time += i_time

  if (
      children_raw_time <= 0
      and (compute_time + hbm_time + ici_time) <= 0
      and occurrences > 0
  ):
    return _classify_op_time(node, metrics)

  return compute_time, hbm_time, ici_time


def _get_avg_barrier_cores_time_per_event(
    session_id: str, client: xprof_client.CachedXprofClient
) -> tuple[float, int]:
  """Calculates the average duration per barrier-cores event and total count."""
  try:
    hosts = client.get_hosts(
        session_id,
        rpc_deadline_s=_BARRIER_CORES_RPC_DEADLINE_S,
        with_metadata=True,
    )
    target_host = None
    if isinstance(hosts, list):
      for host in hosts:
        if isinstance(host, dict) and host.get("hasDeviceTrace"):
          target_host = host.get("hostname")
          break
        elif isinstance(host, str):
          target_host = host
          break
      if not target_host and hosts:
        if isinstance(hosts[0], dict):
          target_host = hosts[0].get("hostname")
        elif isinstance(hosts[0], str):
          target_host = hosts[0]

    trace_filter_config = json.dumps({"device_regexes": ["TPU:0", "GPU:0"]})
    kwargs = {}
    if target_host:
      kwargs["hosts"] = target_host

    result = client.fetch(
        tool_name="trace_viewer.json",
        session_id=session_id,
        rpc_deadline_s=_BARRIER_CORES_RPC_DEADLINE_S,
        trace_filter_config=trace_filter_config,
        **kwargs,
    )
    if isinstance(result, tuple) and len(result) == 2:
      _, output = result
    else:
      output = result

    if not output:
      return 0.0, 0

    if isinstance(output, bytes):
      output = output.decode("utf-8", errors="replace")

    xprof_trace = json.loads(output) if isinstance(output, str) else output
    trace_events = (
        xprof_trace.get("traceEvents", [])
        if isinstance(xprof_trace, dict)
        else []
    )
    if not trace_events or not isinstance(trace_events, list):
      return 0.0, 0

    total_barrier_duration_us = 0.0
    barrier_event_count = 0
    for event in trace_events:
      if isinstance(event, dict) and event.get("name") == "barrier-cores":
        total_barrier_duration_us += float(event.get("dur", 0.0) or 0.0)
        barrier_event_count += 1

    if barrier_event_count == 0:
      return 0.0, 0

    avg_barrier_duration_ms = (
        total_barrier_duration_us / barrier_event_count
    ) / 1000.0
    return avg_barrier_duration_ms, barrier_event_count
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.warning(
        "Failed to fetch barrier cores duration for session %s: %s",
        session_id,
        e,
    )
    return 0.0, 0


def _get_utilization_metrics(
    session_id: str, host_count: int, bypass_cache: bool = False
) -> dict[str, float]:
  """Fetches utilization metrics with multi-host fallback."""
  idleness_percent = 0.0
  hbm_bw_util = 0.0
  ici_read_util = 0.0
  ici_write_util = 0.0

  max_hosts = max(1, min(host_count, 32))
  for h in range(max_hosts):
    try:
      util_str = get_utilization_viewer_tool.get_utilization_viewer(
          session_id, host=h, bypass_cache=bypass_cache
      )
      util_data = _parse_json_safely(util_str)
      if not util_data:
        break
      if "error" in util_data:
        logging.warning(
            "Session-level error fetching utilization viewer for %s: %s",
            session_id,
            util_data["error"],
        )
        break
      if util_data.get("status") == "NO_DATA":
        msg = util_data.get("message", "")
        if (
            "No data returned for session" in msg
            or "No hardware performance counter events found" in msg
        ):
          break
        continue

      if "message" not in util_data:
        if util_data.get("idleness_percent") is not None:
          idleness_percent = float(util_data["idleness_percent"])
        if util_data.get("hbm_bandwidth_utilization_percent") is not None:
          hbm_bw_util = float(util_data["hbm_bandwidth_utilization_percent"])
        if util_data.get("ici_read_utilization_percent") is not None:
          ici_read_util = float(util_data["ici_read_utilization_percent"])
        if util_data.get("ici_write_utilization_percent") is not None:
          ici_write_util = float(util_data["ici_write_utilization_percent"])
        if h != 0:
          logging.info("Default Host 0 had no data. Switched to Host %d.", h)
        break
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning(
          "Failed to fetch utilization viewer for host %d: %s", h, e
      )
      break

  return {
      "idleness_percent": idleness_percent,
      "hbm_bandwidth_utilization_percent": hbm_bw_util,
      "ici_read_utilization_percent": ici_read_util,
      "ici_write_utilization_percent": ici_write_util,
  }


@decorators.cached(expire=86400)
def check_host_boundness(
    session_id: str,
    func_name: str | None = None,
    bypass_cache: bool = False,
) -> str:
  """Diagnoses if a TPU or GPU workload is host-bound using multi-source telemetry.

  Evaluates data across overview, HLO op profile, trace viewer (barrier cores),
  and utilization viewer against a 4-condition AND gate. On a GPU profile, the
  MXU, HBM and ICI conditions use TPU hardware counters that do not apply, so
  the tool uses only the idle time condition and reports the TPU-only metrics
  as None.

  Args:
      session_id: The unique XProf session ID.
      func_name: Optional name of the main step function for API compatibility.
      bypass_cache: Whether to bypass cache and recompute metrics.

  Returns:
      A JSON-formatted string containing 'status' ('HOST_BOUND',
      'NOT_HOST_BOUND', 'UNKNOWN', or 'INSUFFICIENT_DATA'), numerical 'metrics',
      'reasons', and actionable 'recommendations'.

  Raises:
      FileNotFoundError: If no overview data is returned for the session.
      ValueError: If overview data is in an unexpected format.
      RuntimeError: If fetching or processing host boundness telemetry fails.
  """
  session_id = str(session_id)
  client = xprof_client.get_client()

  try:
    # --- 1. Fetch & Parse Overview Data ---
    overview_raw = client.fetch(
        tool_name="overview_page.json",
        session_id=session_id,
        format="json",
        bypass_cache=bypass_cache,
    )
    if isinstance(overview_raw, tuple) and len(overview_raw) == 2:
      _, overview_output = overview_raw
    else:
      overview_output = overview_raw

    if not overview_output:
      raise FileNotFoundError(
          f"No overview data returned for session {session_id}"
      )

    if isinstance(overview_output, bytes):
      overview_output = overview_output.decode("utf-8", errors="replace")

    overview_json = (
        json.loads(overview_output)
        if isinstance(overview_output, str)
        else overview_output
    )

    if isinstance(overview_json, list):
      overview_p = (
          overview_json[0].get("p", {})
          if len(overview_json) > 0 and isinstance(overview_json[0], dict)
          else {}
      )
      step_time_p = (
          overview_json[1].get("p", {})
          if len(overview_json) > 1 and isinstance(overview_json[1], dict)
          else {}
      )
      run_env_p = (
          overview_json[2].get("p", {})
          if len(overview_json) > 2 and isinstance(overview_json[2], dict)
          else {}
      )
      number_of_steps = (
          len(overview_json[1].get("rows") or [])
          if len(overview_json) > 1 and isinstance(overview_json[1], dict)
          else 0
      )
    elif isinstance(overview_json, dict):
      overview_p = (
          overview_json.get("performance_summary")
          if isinstance(overview_json.get("performance_summary"), dict)
          else overview_json
      )
      run_env_p = (
          overview_json.get("run_environment")
          if isinstance(overview_json.get("run_environment"), dict)
          else overview_json
      )
      step_time_p = (
          overview_json.get("step_time")
          if isinstance(overview_json.get("step_time"), dict)
          else overview_json
      )
      rows = overview_json.get("rows") or []
      number_of_steps = int(
          overview_json.get(
              "number_of_steps", len(rows) if isinstance(rows, list) else 0
          )
          or 0
      )
    else:
      raise ValueError(
          f"Unexpected overview data format for session {session_id}"
      )

    duty_cycle_str = str(overview_p.get("device_duty_cycle_percent", "0.0%"))
    try:
      duty_cycle = float(duty_cycle_str.replace("%", "").strip())
    except (ValueError, TypeError):
      duty_cycle = 0.0

    core_count_str = str(run_env_p.get("device_core_count", "1"))
    match_core = re.search(r"\d+", core_count_str)
    core_count = max(1, int(match_core.group()) if match_core else 1)

    host_count_str = str(run_env_p.get("host_count", "1"))
    match_host = re.search(r"\d+", host_count_str)
    host_count = max(1, int(match_host.group()) if match_host else 1)

    step_time_val = (
        step_time_p.get("steptime_ms_average")
        or step_time_p.get("sc_step_time_ms_average")
        or "0.0"
    )
    match_step = re.search(r"[\d.]+", str(step_time_val))
    average_step_time_ms = float(match_step.group()) if match_step else 0.0

    total_duration_ms = average_step_time_ms * number_of_steps

    if total_duration_ms == 0.0 or number_of_steps == 0:
      return json.dumps(
          {
              "status": "INSUFFICIENT_DATA",
              "reasons": [
                  f"Session {session_id} lacks valid step timing duration"
                  " telemetry in overview_page.json."
              ],
              "recommendations": [
                  "Capture a new XProf trace with step profiling enabled to"
                  " measure host boundness."
              ],
          },
          indent=2,
      )

    # --- 2. HLO Op Profile Breakdown ---
    scaled_compute_time_ms = 0.0
    scaled_hbm_time_ms = 0.0
    scaled_ici_time_ms = 0.0
    hlo_data_available = False

    try:
      hlo_raw = client.fetch(
          tool_name="hlo_op_profile.json",
          session_id=session_id,
          group_by="category",
          bypass_cache=bypass_cache,
      )
      if isinstance(hlo_raw, tuple) and len(hlo_raw) == 2:
        _, hlo_output = hlo_raw
      else:
        hlo_output = hlo_raw

      if hlo_output:
        if isinstance(hlo_output, bytes):
          hlo_output = hlo_output.decode("utf-8", errors="replace")
        hlo_profile = (
            json.loads(hlo_output)
            if isinstance(hlo_output, str)
            else hlo_output
        )
        start_node = (
            hlo_profile.get("byCategory") or hlo_profile.get("by_category")
            if isinstance(hlo_profile, dict)
            else None
        )
        if start_node and isinstance(start_node, dict):
          compute_time_ps, hbm_time_ps, ici_time_ps = (
              _traverse_and_sum_hlo_times(start_node)
          )
          hlo_data_available = (
              compute_time_ps + hbm_time_ps + ici_time_ps
          ) > 0 or _has_idle_op_time(start_node)
          # Convert ps to ms (divide by 1e9 ps/ms) and scale across core count
          scaled_compute_time_ms = (compute_time_ps / 1e9) / core_count
          scaled_hbm_time_ms = (hbm_time_ps / 1e9) / core_count
          scaled_ici_time_ms = (ici_time_ps / 1e9) / core_count
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning(
          "Failed to compute HLO ops breakdown for session %s: %s",
          session_id,
          e,
      )

    # --- 3. Barrier Cores Telemetry ---
    # Barrier time only adjusts the HLO-based idle time, so skip the costly
    # trace viewer fetch when there is no HLO data to adjust.
    scaled_barrier_time_ms = 0.0
    if hlo_data_available:
      avg_barrier_ms_per_event, num_barrier_events = (
          _get_avg_barrier_cores_time_per_event(session_id, client)
      )
      if num_barrier_events > 0:
        scaled_barrier_time_ms = avg_barrier_ms_per_event * number_of_steps

    # --- 4. Idle Time Calculations ---
    sum_scaled_hlo_ms = (
        scaled_compute_time_ms + scaled_hbm_time_ms + scaled_ici_time_ms
    )
    if hlo_data_available:
      idle_time_ms = total_duration_ms - sum_scaled_hlo_ms
      pure_idle_time_ms = max(0.0, idle_time_ms - scaled_barrier_time_ms)

      active_compute_ms = total_duration_ms - pure_idle_time_ms
      idle_to_active_compute_ratio = (
          pure_idle_time_ms / active_compute_ms
          if active_compute_ms > 0
          else 0.0
      )

      absolute_idle_fraction = (
          min(1.0, max(0.0, pure_idle_time_ms / total_duration_ms))
          if total_duration_ms > 0
          else 0.0
      )
      idle_time_ratio_pct = absolute_idle_fraction * 100.0
      equivalent_idle_chips = core_count * absolute_idle_fraction
    else:
      idle_time_ms = 0.0
      pure_idle_time_ms = 0.0
      idle_to_active_compute_ratio = 0.0
      idle_time_ratio_pct = 0.0
      equivalent_idle_chips = 0.0

    # --- 5. Hardware Subsystem Utilization ---
    # The utilization viewer reads TPU hardware counters only, so do not
    # fetch it for a GPU profile.
    is_gpu = get_overview_tool.is_gpu_device_type(run_env_p.get("device_type"))
    if is_gpu:
      idleness_percent = 0.0
      hbm_bw_util = 0.0
      ici_read_util = 0.0
      ici_write_util = 0.0
    else:
      util_metrics = _get_utilization_metrics(
          session_id, host_count, bypass_cache=bypass_cache
      )
      idleness_percent = util_metrics["idleness_percent"]
      hbm_bw_util = util_metrics["hbm_bandwidth_utilization_percent"]
      ici_read_util = util_metrics["ici_read_utilization_percent"]
      ici_write_util = util_metrics["ici_write_utilization_percent"]

    # --- 6. Four-Condition AND Gate Decision ---
    is_pure_idle_high = (
        idle_time_ratio_pct > _IDLE_TIME_RATIO_HIGH_THRESHOLD_PERCENT
    )
    is_mxu_idle_high = idleness_percent > _MXU_IDLENESS_HIGH_THRESHOLD_PERCENT
    is_hbm_util_low = hbm_bw_util < _HBM_BW_LOW_THRESHOLD_PERCENT
    is_ici_util_low = (
        ici_read_util < _ICI_BW_LOW_THRESHOLD_PERCENT
        and ici_write_util < _ICI_BW_LOW_THRESHOLD_PERCENT
    )

    if is_gpu:
      # The MXU, HBM and ICI conditions use TPU counters. On a GPU, only the
      # idle time condition applies.
      is_host_bound = hlo_data_available and is_pure_idle_high
    else:
      is_host_bound = (
          is_pure_idle_high
          and is_mxu_idle_high
          and is_hbm_util_low
          and is_ici_util_low
      )

    reasons: list[str] = []
    recommendations: list[str] = []

    if is_host_bound:
      status = "HOST_BOUND"
      reasons.append(
          "Workload is host-bound: Idle Time Ratio exceeds"
          f" {_IDLE_TIME_RATIO_HIGH_THRESHOLD_PERCENT:.1f}% of total step time."
      )
      recommendations.append(
          f"Opportunity Size: Hardware waste = {equivalent_idle_chips:.1f} idle"
          " chips."
      )
      recommendations.append(
          "Review data pipeline for inefficiencies (e.g., tf.data"
          " transformations or PyGrain)."
      )
      if func_name:
        recommendations.append(
            "Use Lumini xprof_check_host_boundness with func_name to run"
            " automated step dispersion analysis."
        )
      else:
        recommendations.append(
            "Provide `func_name` to enable automated Dispersion Analysis and"
            " check for transient stalls."
        )
    elif is_gpu:
      if not hlo_data_available:
        status = "UNKNOWN"
        reasons.append(
            "HLO op telemetry is missing for this GPU profile. Unable to"
            " determine if workload is host-bound."
        )
      else:
        status = "NOT_HOST_BOUND"
        reasons.append(
            "Workload is not host-bound: Idle Time Ratio"
            f" ({idle_time_ratio_pct:.1f}%) is <="
            f" {_IDLE_TIME_RATIO_HIGH_THRESHOLD_PERCENT:.1f}%."
        )
    elif duty_cycle > _DUTY_CYCLE_HIGH_THRESHOLD_PERCENT and (
        not hlo_data_available or not is_pure_idle_high
    ):
      if not hlo_data_available:
        status = "UNKNOWN"
        reasons.append(
            f"TPU duty cycle is high ({duty_cycle:.1f}%), but HLO telemetry is"
            " missing. Unable to determine if workload is host-bound."
        )
      else:
        status = "NOT_HOST_BOUND"
        reasons.append(
            f"TPU duty cycle ({duty_cycle:.1f}%) is high and idle ratio is low."
        )
    elif not hlo_data_available:
      status = "UNKNOWN"
      reasons.append(
          "HLO op telemetry is missing for this TPU profile. Unable to"
          " determine if workload is host-bound."
      )
    else:
      status = "NOT_HOST_BOUND"
      reasons.append(
          "Workload is not host-bound. One or more host-bound condition"
          " thresholds were not met:"
      )
      if not is_pure_idle_high:
        reasons.append(
            f"- Idle Time Ratio ({idle_time_ratio_pct:.1f}%) is <="
            f" {_IDLE_TIME_RATIO_HIGH_THRESHOLD_PERCENT:.1f}%."
        )
      if not is_mxu_idle_high:
        reasons.append(
            f"- MXU Idleness ({idleness_percent:.1f}%) is <="
            f" {_MXU_IDLENESS_HIGH_THRESHOLD_PERCENT:.1f}%."
        )
      if not is_hbm_util_low:
        reasons.append(
            f"- HBM Bandwidth Utilization ({hbm_bw_util:.1f}%) is >="
            f" {_HBM_BW_LOW_THRESHOLD_PERCENT:.1f}%."
        )
      if not is_ici_util_low:
        reasons.append(
            "- ICI Utilization"
            f" (Read: {ici_read_util:.1f}%, Write: {ici_write_util:.1f}%) is >="
            f" {_ICI_BW_LOW_THRESHOLD_PERCENT:.1f}%."
        )

    metrics: dict[str, Any] = {
        "tpu_duty_cycle_percent": round(duty_cycle, 2),
        "idle_time_ratio_percent": round(idle_time_ratio_pct, 2),
        "idle_to_active_compute_ratio": round(idle_to_active_compute_ratio, 4),
        "equivalent_idle_chips": round(equivalent_idle_chips, 2),
        "mxu_idleness_percent": round(idleness_percent, 2),
        "hbm_bandwidth_utilization_percent": round(hbm_bw_util, 2),
        "ici_read_utilization_percent": round(ici_read_util, 2),
        "ici_write_utilization_percent": round(ici_write_util, 2),
        "scaled_compute_time_ms": round(scaled_compute_time_ms, 2),
        "scaled_hbm_time_ms": round(scaled_hbm_time_ms, 2),
        "scaled_ici_time_ms": round(scaled_ici_time_ms, 2),
        "scaled_barrier_time_ms": round(scaled_barrier_time_ms, 2),
        "pure_idle_time_ms": round(pure_idle_time_ms, 2),
        "total_duration_ms": round(total_duration_ms, 2),
        "number_of_steps": number_of_steps,
        "core_count": core_count,
    }
    output: dict[str, Any] = {"status": status, "metrics": metrics}
    if is_gpu:
      for key in _TPU_ONLY_METRICS:
        metrics[key] = None
      output["not_applicable_metrics"] = {
          "metrics": list(_TPU_ONLY_METRICS),
          "reason": (
              "These metrics come from TPU hardware counters or TPU-only"
              " units, so they do not apply to this GPU profile. They are not"
              " 0. On a GPU, scaled_ici_time_ms is the time in collective ops"
              " (for example, NCCL all-reduce), not ICI time."
          ),
      }
    output["reasons"] = reasons
    output["recommendations"] = recommendations
    return json.dumps(output, indent=2)

  except (FileNotFoundError, ValueError):
    raise
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.exception(
        "Error checking host boundness for session %s", session_id
    )
    raise RuntimeError(f"Error during host boundness check: {e}") from e
