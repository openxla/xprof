"""Computes HBM-only roofline scores, impact ranges, and above-peak flags.

Callers supply pre-classified positive-duration `XLA Ops` events and the list
of semantic category names. TPU rows use HBM-only breakdown bytes or
shape-derived costs. GPU rows use plane peak stats or public dense bf16/HBM
specs with HLO-derived FLOPs and bytes.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
import dataclasses
from typing import Any, NamedTuple

from xprof.cli.internal import roofline_gpu_bytes
from xprof.cli.internal import roofline_gpu_cost
from xprof.cli.internal import roofline_impact_types as rit
from xprof.cli.internal import roofline_shape_cost


class _OpCost(NamedTuple):
  flops: int | None = None
  flops_source: str = "none"
  hbm_bytes: int | None = None
  bytes_source: str = "none"


_EMPTY_OP_COST = _OpCost()


@dataclasses.dataclass
class _GroupedOpBucket:
  """Accumulated counts, self time, and TPU leaf costs for one grouped op."""

  program_id: str | None
  program: str
  op_key: str
  inst_name: str
  category: str
  opcode: str
  is_custom_call: bool
  inst_text: str
  is_gpu: bool
  is_async: bool = False
  count: int = 0
  leaf_count: int = 0
  self_time_ps: int = 0
  cm_flops: int = 0
  has_cm_flops: bool = False
  has_cm_bytes: bool = False
  hbm_breakdown_bytes: int = 0
  hbm_missing_count: int = 0


def _resolve_tpu_cost(
    rec: _GroupedOpBucket, entry: rit.HloCostEntry | None
) -> _OpCost:
  """Resolves TPU FLOPs and HBM-only bytes for one grouped op."""
  leaf_cnt = rec.leaf_count
  need_shape = leaf_cnt > 0 and (
      rec.is_custom_call or not rec.has_cm_flops or not rec.has_cm_bytes
  )
  if need_shape:
    shape_f, shape_b = roofline_shape_cost.derive_tpu_shape_cost(
        inst_proto=entry.inst if entry is not None else None,
        comp_map=entry.by_id if entry is not None else None,
        inst_text=rec.inst_text,
    )
  else:
    shape_f, shape_b = None, None

  if rec.is_custom_call and shape_f is not None and leaf_cnt > 0:
    flops, flops_src = shape_f * leaf_cnt, "shape_derived"
  elif rec.has_cm_flops:
    flops, flops_src = rec.cm_flops, "cost_model"
  elif shape_f is not None and leaf_cnt > 0:
    flops, flops_src = shape_f * leaf_cnt, "shape_derived"
  else:
    flops, flops_src = None, "none"

  if rec.is_custom_call and shape_b is not None and leaf_cnt > 0:
    hbm_bytes, bytes_src = shape_b * leaf_cnt, "shape_derived"
  elif rec.has_cm_bytes and rec.hbm_missing_count == 0:
    hbm_bytes, bytes_src = rec.hbm_breakdown_bytes, "hbm_breakdown"
  elif not rec.has_cm_bytes and shape_b is not None and leaf_cnt > 0:
    hbm_bytes, bytes_src = shape_b * leaf_cnt, "shape_derived"
  else:
    hbm_bytes, bytes_src = None, "none"
  return _OpCost(
      flops=flops,
      flops_source=flops_src,
      hbm_bytes=hbm_bytes,
      bytes_source=bytes_src,
  )


def _resolve_gpu_cost(
    rec: _GroupedOpBucket,
    entry: rit.HloCostEntry | None,
    hlo_protos: Mapping[str, Any],
    flop_cache: MutableMapping[str, roofline_gpu_cost.GpuFlopEstimator],
    bytes_cache: MutableMapping[str, Mapping[tuple[str, str], int]],
) -> _OpCost:
  """Resolves GPU HLO-derived FLOPs and bytes for one grouped op."""
  if entry is None or rec.leaf_count <= 0:
    return _EMPTY_OP_COST
  estimator = flop_cache.get(entry.module_key)
  if estimator is None:
    estimator = roofline_gpu_cost.GpuFlopEstimator(entry.comps)
    flop_cache[entry.module_key] = estimator
  per_flops = estimator.estimate_instruction(entry.inst, entry.by_id)
  mod_bytes = bytes_cache.get(entry.module_key)
  if mod_bytes is None:
    proto = hlo_protos.get(entry.module_key)
    if proto is not None:
      mod_bytes = roofline_gpu_bytes.estimate_module_bytes(proto.hlo_module)
      bytes_cache[entry.module_key] = mod_bytes
  per_bytes = 0
  if mod_bytes is not None:
    per_bytes = mod_bytes.get((entry.comp_name, entry.inst.name.lstrip("%")), 0)
  flops = per_flops * rec.leaf_count if per_flops > 0 else None
  hbm_bytes = per_bytes * rec.leaf_count if per_bytes > 0 else None
  return _OpCost(
      flops=flops,
      flops_source="gpu_hlo_cost" if flops is not None else "none",
      hbm_bytes=hbm_bytes,
      bytes_source="gpu_hlo_cost" if hbm_bytes is not None else "none",
  )


def _scale_band(
    base_ms: float, factors: tuple[float, float, float]
) -> tuple[float, float, float]:
  low_factor, mid_factor, high_factor = factors
  return (base_ms * low_factor, base_ms * mid_factor, base_ms * high_factor)


def _format_op_entry(
    rec: _GroupedOpBucket,
    self_ms: float,
    *,
    cost: _OpCost = _EMPTY_OP_COST,
    roofline_ms: float | None = None,
    reason: str | None = None,
) -> rit.ImpactOpEntry:
  """Builds one scored or heuristic-fallback op impact row."""
  flops, flops_src, hbm_bytes, bytes_src = cost
  if roofline_ms is None:
    efficiency, achieved_tf, achieved_gb, anomaly = None, None, None, None
    method = "heuristic"
    low, mid, high = _scale_band(self_ms, rit.FALLBACK_IMPACT_FACTORS)
  else:
    efficiency = roofline_ms / self_ms
    achieved_tf = flops / (self_ms * 1e9) if flops is not None else None
    achieved_gb = hbm_bytes / (self_ms * 1e6) if hbm_bytes is not None else None
    if efficiency > rit.PEAK_ANOMALY_RATIO:
      anomaly = rit.ABOVE_PEAK_LABEL
      method, reason = "heuristic", "above_peak_anomaly"
      low, mid, high = _scale_band(self_ms, rit.FALLBACK_IMPACT_FACTORS)
    else:
      anomaly, method, reason = None, "quantified", None
      gap = max(0.0, 1.0 - efficiency)
      low, mid, high = _scale_band(gap * self_ms, rit.MODELED_IMPACT_FACTORS)
  return {
      "achieved_hbm_gbps": achieved_gb,
      "achieved_tflops": achieved_tf,
      "anomaly": anomaly,
      "bytes_source": bytes_src,
      "category": rec.category,
      "count": rec.count,
      "efficiency": efficiency,
      "estimate_method": method,
      "flops": flops,
      "flops_source": flops_src,
      "hbm_bytes": hbm_bytes,
      "impact_ms_high": high,
      "impact_ms_low": low,
      "impact_ms_mid": mid,
      "instruction_name": rec.op_key,
      "leaf_count": rec.leaf_count,
      "opcode": rec.opcode,
      "program_id": rec.program_id,
      "roofline_time_ms": roofline_ms,
      "self_time_ms": self_ms,
      "unmodeled_reason": reason,
  }


def _score_op_bucket(
    rec: _GroupedOpBucket,
    device: rit.ImpactDeviceSummary,
    lookup_hlo: rit.HloLookup | None,
    hlo_protos: Mapping[str, Any],
    flop_cache: MutableMapping[str, roofline_gpu_cost.GpuFlopEstimator],
    bytes_cache: MutableMapping[str, Mapping[tuple[str, str], int]],
) -> rit.ImpactOpEntry:
  """Evaluates one grouped op in the seven-step roofline order."""
  self_ms = rec.self_time_ps / rit.PICOSECONDS_PER_MS
  if rec.category == "collective":
    return _format_op_entry(rec, self_ms, reason="collective_not_hbm_modeled")
  if rec.is_async:
    return _format_op_entry(rec, self_ms, reason="async_phase")
  entry = (
      lookup_hlo(rec.program_id, rec.program, rec.inst_name)
      if lookup_hlo is not None
      else None
  )
  if rec.is_gpu:
    cost = _resolve_gpu_cost(rec, entry, hlo_protos, flop_cache, bytes_cache)
  else:
    cost = _resolve_tpu_cost(rec, entry)
  ptf = device["peak_tflops"]
  phbm = device["peak_hbm_gbps"]
  if ptf is None or phbm is None:
    return _format_op_entry(rec, self_ms, cost=cost, reason="no_device_peaks")
  flops = cost.flops
  hbm_bytes = cost.hbm_bytes
  math_ms = flops / (ptf * 1e9) if (flops is not None and flops > 0) else 0.0
  mem_ms = (
      hbm_bytes / (phbm * 1e6)
      if (hbm_bytes is not None and hbm_bytes > 0)
      else 0.0
  )
  roofline_ms = max(math_ms, mem_ms)
  if roofline_ms <= 0.0:
    return _format_op_entry(rec, self_ms, cost=cost, reason="no_cost_data")
  return _format_op_entry(rec, self_ms, cost=cost, roofline_ms=roofline_ms)


def _weighted_rate(
    pairs: Iterable[tuple[int | None, float]], scale: float
) -> float | None:
  """Returns summed value over scaled time, or None when no time is present."""
  total_value = 0
  total_ms = 0.0
  for value, self_ms in pairs:
    if value is not None:
      total_value += value
      total_ms += self_ms
  return total_value / (total_ms * scale) if total_ms > 0 else None


def _summarize_category(
    name: str, rows: Sequence[rit.ImpactOpEntry]
) -> rit.ImpactCategoryEntry:
  """Aggregates roofline rates, counts, and impact bands for one category."""
  quant = [row for row in rows if row["estimate_method"] == "quantified"]
  heur = [row for row in rows if row["estimate_method"] == "heuristic"]
  anom = [row for row in rows if row["anomaly"] == rit.ABOVE_PEAK_LABEL]
  modeled_ms = sum(row["self_time_ms"] for row in quant)
  achieved_tf = _weighted_rate(
      ((row["flops"], row["self_time_ms"]) for row in quant), 1e9
  )
  achieved_gb = _weighted_rate(
      ((row["hbm_bytes"], row["self_time_ms"]) for row in quant), 1e6
  )
  weighted_eff = sum(
      (0.0 if row["efficiency"] is None else row["efficiency"])
      * row["self_time_ms"]
      for row in quant
  )
  return {
      "achieved_hbm_gbps": achieved_gb,
      "achieved_tflops": achieved_tf,
      "anomaly_count": len(anom),
      "anomaly_self_time_ms": sum(row["self_time_ms"] for row in anom),
      "category": name,
      "heuristic_impact_ms_mid": sum(row["impact_ms_mid"] for row in heur),
      "heuristic_op_count": len(heur),
      "impact_ms_high": sum(row["impact_ms_high"] for row in rows),
      "impact_ms_low": sum(row["impact_ms_low"] for row in rows),
      "impact_ms_mid": sum(row["impact_ms_mid"] for row in rows),
      "modeled_self_time_ms": modeled_ms,
      "op_count": len(rows),
      "pct_roofline": (
          100.0 * weighted_eff / modeled_ms if modeled_ms > 0 else None
      ),
      "quantified_impact_ms_mid": sum(row["impact_ms_mid"] for row in quant),
      "quantified_op_count": len(quant),
      "self_time_ms": sum(row["self_time_ms"] for row in rows),
      "unmodeled_self_time_ms": sum(row["self_time_ms"] for row in heur),
  }


def _summarize_totals(rows: Sequence[rit.ImpactOpEntry]) -> rit.ImpactTotals:
  overall = _summarize_category("all", rows)
  return {
      "anomaly_count": overall["anomaly_count"],
      "anomaly_self_time_ms": overall["anomaly_self_time_ms"],
      "evaluated_op_count": (
          overall["quantified_op_count"] + overall["anomaly_count"]
      ),
      "heuristic_impact_ms_mid": overall["heuristic_impact_ms_mid"],
      "heuristic_op_count": overall["heuristic_op_count"],
      "impact_ms_high": overall["impact_ms_high"],
      "impact_ms_low": overall["impact_ms_low"],
      "impact_ms_mid": overall["impact_ms_mid"],
      "modeled_self_time_ms": overall["modeled_self_time_ms"],
      "op_count": overall["op_count"],
      "pct_roofline": overall["pct_roofline"],
      "quantified_impact_ms_mid": overall["quantified_impact_ms_mid"],
      "quantified_op_count": overall["quantified_op_count"],
      "self_time_ms": overall["self_time_ms"],
      "unmodeled_self_time_ms": overall["unmodeled_self_time_ms"],
  }


def _null_reasons(
    device: rit.ImpactDeviceSummary,
    *,
    evaluated_count: int,
    has_quantified: bool,
    has_anomaly: bool,
) -> dict[str, str]:
  """Builds null-reason strings for absent top-level impact fields."""
  reasons: dict[str, str] = {}
  if device["peak_tflops"] is None or device["peak_hbm_gbps"] is None:
    reasons["device.peak_tflops"] = rit.NO_PEAKS_REASON
    reasons["device.peak_hbm_gbps"] = rit.NO_PEAKS_REASON
    reasons["device.critical_intensity"] = rit.NO_PEAKS_REASON
  if evaluated_count == 0:
    reasons["has_above_peak"] = rit.NO_MODELED_REASON
    reasons["top_anomaly"] = rit.NO_MODELED_REASON
    reasons["top_anomaly_efficiency"] = rit.NO_MODELED_REASON
  elif not has_anomaly:
    reasons["top_anomaly"] = rit.NO_ANOMALY_REASON
    reasons["top_anomaly_efficiency"] = rit.NO_ANOMALY_REASON
  if not has_quantified:
    reasons["totals.pct_roofline"] = rit.NO_QUANTIFIED_REASON
  return reasons


def _rank_categories(
    category_names: Sequence[str], all_ops: Sequence[rit.ImpactOpEntry]
) -> tuple[dict[str, rit.ImpactCategoryEntry], list[rit.ImpactCategoryEntry]]:
  """Returns the category map and active categories sorted by impact."""
  grouped: dict[str, list[rit.ImpactOpEntry]] = collections.defaultdict(list)
  for row in all_ops:
    grouped[row["category"]].append(row)
  categories = {
      name: _summarize_category(name, grouped[name]) for name in category_names
  }
  by_category = sorted(
      (row for row in categories.values() if row["op_count"] > 0),
      key=lambda row: (
          -row["impact_ms_mid"],
          -row["self_time_ms"],
          row["category"],
      ),
  )
  return categories, by_category


def _rank_ops_and_anomalies(
    all_ops: Sequence[rit.ImpactOpEntry],
) -> tuple[list[rit.ImpactOpEntry], list[rit.ImpactOpEntry]]:
  """Returns ops sorted by impact and anomalies sorted by efficiency."""
  ranked_ops = sorted(
      all_ops,
      key=lambda row: (
          -row["impact_ms_mid"],
          -row["self_time_ms"],
          row["instruction_name"],
          "" if row["program_id"] is None else row["program_id"],
      ),
  )
  anomalies = sorted(
      (row for row in all_ops if row["anomaly"] == rit.ABOVE_PEAK_LABEL),
      key=lambda row: (
          -(0.0 if row["efficiency"] is None else row["efficiency"]),
          -row["self_time_ms"],
          row["instruction_name"],
          "" if row["program_id"] is None else row["program_id"],
      ),
  )
  return ranked_ops, anomalies


def _build_impact_payload(
    device: rit.ImpactDeviceSummary,
    category_names: Sequence[str],
    all_ops: Sequence[rit.ImpactOpEntry],
) -> rit.RooflineImpactResult:
  """Assembles the sorted roofline impact payload and optional null reasons."""
  categories, by_category = _rank_categories(category_names, all_ops)
  ranked_ops, anomalies = _rank_ops_and_anomalies(all_ops)
  totals = _summarize_totals(all_ops)
  evaluated = totals["evaluated_op_count"]
  async_excluded = sum(
      1 for row in all_ops if row["unmodeled_reason"] == "async_phase"
  )
  result: rit.RooflineImpactResult = {
      "active_category_count": len(by_category),
      "anomalies": anomalies[: rit.MAX_ANOMALY_ROWS],
      "anomalies_truncated": len(anomalies) > rit.MAX_ANOMALY_ROWS,
      "anomaly_count": len(anomalies),
      "async_phase_excluded_count": async_excluded,
      "by_category": by_category,
      "categories": categories,
      "device": device,
      "has_above_peak": bool(anomalies) if evaluated > 0 else None,
      "ops": ranked_ops[: rit.MAX_OP_ROWS],
      "ops_truncated": len(ranked_ops) > rit.MAX_OP_ROWS,
      "top_anomaly": anomalies[0]["instruction_name"] if anomalies else None,
      "top_anomaly_efficiency": (
          anomalies[0]["efficiency"] if anomalies else None
      ),
      "totals": totals,
  }
  reasons = _null_reasons(
      device,
      evaluated_count=evaluated,
      has_quantified=totals["quantified_op_count"] > 0,
      has_anomaly=bool(anomalies),
  )
  if reasons:
    result["meta"] = {"null_reasons": reasons}
  return result


class RooflineImpactAccumulator:
  """Streams classified `XLA Ops` events and builds a roofline impact result."""

  def __init__(self):
    """Initializes an empty accumulator."""
    self._raw_ops: dict[tuple[str | None, str, str], _GroupedOpBucket] = {}
    self._async_cache: dict[tuple[str, str, str], bool] = {}

  def add_event(self, event: rit.ClassifiedOpEvent) -> None:
    """Accumulates one classified event when `duration_ps` is positive."""
    if event.duration_ps <= 0:
      return
    async_key = (event.inst_name, event.hlo_category, event.opcode)
    is_async = self._async_cache.get(async_key)
    if is_async is None:
      is_async = rit.is_async_phase(
          inst_name=event.inst_name,
          hlo_category=event.hlo_category,
          opcode=event.opcode,
      )
      self._async_cache[async_key] = is_async
    self.add_raw(
        program_id=event.program_id,
        program=event.program,
        inst_name=event.inst_name,
        op_key=event.op_key,
        category=event.category,
        opcode=event.opcode or event.hlo_category,
        is_custom_call=event.is_custom_call,
        is_async=is_async,
        inst_text=event.inst_text,
        is_gpu=event.is_gpu,
        duration_ps=event.duration_ps,
        self_time_ps=event.self_time_ps,
        is_container=event.is_container,
        flops=event.flops,
        bytes_accessed=event.bytes_accessed,
        hbm_breakdown_bytes=event.hbm_breakdown_bytes,
    )

  def add_raw(
      self,
      *,
      program_id: str | None,
      program: str,
      inst_name: str,
      op_key: str,
      category: str,
      opcode: str,
      is_custom_call: bool,
      is_async: bool,
      inst_text: str,
      is_gpu: bool,
      duration_ps: int,
      self_time_ps: int,
      is_container: bool,
      flops: int = 0,
      bytes_accessed: int = 0,
      hbm_breakdown_bytes: int | None = None,
  ) -> None:
    """Accumulates one event without allocating a `ClassifiedOpEvent`."""
    if duration_ps <= 0:
      return
    op_id = (program_id, op_key, category)
    rec = self._raw_ops.get(op_id)
    if rec is None:
      rec = _GroupedOpBucket(
          program_id=program_id,
          program=program,
          op_key=op_key,
          inst_name=inst_name,
          category=category,
          opcode=opcode,
          is_custom_call=is_custom_call,
          inst_text=inst_text,
          is_gpu=is_gpu,
      )
      self._raw_ops[op_id] = rec
    rec.count += 1
    rec.self_time_ps += self_time_ps
    rec.is_async = rec.is_async or is_async
    if is_container:
      return
    rec.leaf_count += 1
    if is_gpu:
      return
    if flops > 0:
      rec.has_cm_flops = True
      rec.cm_flops += flops
    if bytes_accessed > 0:
      rec.has_cm_bytes = True
      if hbm_breakdown_bytes is None:
        rec.hbm_missing_count += 1
      else:
        rec.hbm_breakdown_bytes += hbm_breakdown_bytes

  def build(
      self,
      *,
      device: rit.ImpactDeviceSummary,
      categories: Sequence[str],
      lookup_hlo: rit.HloLookup | None = None,
      hlo_protos: Mapping[str, Any] | None = None,
  ) -> rit.RooflineImpactResult:
    """Scores accumulated ops and returns the sorted roofline impact payload.

    Args:
      device: Resolved device platform and peaks.
      categories: Ordered semantic category names to include in `categories`.
      lookup_hlo: Callback `(program_id, program, inst_name) -> HloCostEntry`,
        or None when no HLO index is available.
      hlo_protos: Loaded `HloProto` messages by module key, or None when none
        are loaded.

    Returns:
      The assembled `RooflineImpactResult`.
    """
    protos = hlo_protos if hlo_protos is not None else {}
    flop_cache: dict[str, roofline_gpu_cost.GpuFlopEstimator] = {}
    bytes_cache: dict[str, Mapping[tuple[str, str], int]] = {}
    all_ops = [
        _score_op_bucket(
            rec, device, lookup_hlo, protos, flop_cache, bytes_cache
        )
        for rec in self._raw_ops.values()
        if rec.self_time_ps > 0
    ]
    return _build_impact_payload(device, categories, all_ops)


def compute_roofline_impact(
    *,
    device: rit.ImpactDeviceSummary,
    events: Iterable[rit.ClassifiedOpEvent],
    categories: Sequence[str],
    lookup_hlo: rit.HloLookup | None = None,
    hlo_protos: Mapping[str, Any] | None = None,
) -> rit.RooflineImpactResult:
  """Computes roofline impact from an iterable of classified events.

  Args:
    device: Resolved device platform and peaks.
    events: Pre-classified `XLA Ops` events across all device planes.
    categories: Ordered semantic category names to include in `categories`.
    lookup_hlo: Optional HLO lookup callback, or None without HLO protos.
    hlo_protos: Optional `HloProto` map by module key, or None when none are
      loaded.

  Returns:
    The assembled `RooflineImpactResult`.
  """
  accumulator = RooflineImpactAccumulator()
  for event in events:
    accumulator.add_event(event)
  return accumulator.build(
      device=device,
      categories=categories,
      lookup_hlo=lookup_hlo,
      hlo_protos=hlo_protos,
  )
