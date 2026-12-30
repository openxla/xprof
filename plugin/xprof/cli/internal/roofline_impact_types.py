"""Schema types, constants, device-peak resolution, and event flags for impact.

XPlane and HLO proto fields use `Any` because the open-source package loads
those message classes dynamically from private descriptor pools.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
import dataclasses
import math
import re
import types
from typing import Any, TypeAlias, TypedDict

from xprof.cli.internal import roofline_shape_cost

PICOSECONDS_PER_MS = 1e9
PEAK_ANOMALY_RATIO = 1.10
ABOVE_PEAK_LABEL = "above_peak"
HBM_BYTES_BASIS = "hbm_only"
MODELED_IMPACT_FACTORS = (0.75, 0.875, 1.0)
FALLBACK_IMPACT_FACTORS = (0.15, 0.30, 0.45)
MAX_OP_ROWS = 50
MAX_ANOMALY_ROWS = 50
CONTAINER_FLOW_OPCODES = frozenset({"while", "conditional", "call"})

_SYNC_COLLECTIVES = frozenset({
    "all-reduce",
    "all-gather",
    "reduce-scatter",
    "collective-permute",
    "all-to-all",
    "collective-broadcast",
    "ragged-all-to-all",
})
_ASYNC_PHASE_OPCODES = (
    frozenset({
        "async-start",
        "async-update",
        "async-done",
        "copy-start",
        "copy-done",
    })
    | frozenset({f"{op}-start" for op in _SYNC_COLLECTIVES})
    | frozenset({f"{op}-done" for op in _SYNC_COLLECTIVES})
)
_ASYNC_START_PATTERNS = (
    re.compile(r".+\.call-start(?:\.\d+)?"),
    re.compile(r".+_async_start(?:\.\d+)?"),
    re.compile(r".+-start(?:\.\d+)?"),
)
_ASYNC_DONE_PATTERNS = (
    re.compile(r".+\.call-done(?:\.\d+)?"),
    re.compile(r".+_async_done(?:\.\d+)?"),
    re.compile(r".+-done(?:\.\d+)?"),
)
_ASYNC_UPDATE_PATTERNS = (
    re.compile(r".+\.call-update(?:\.\d+)?"),
    re.compile(r".+-update(?:\.\d+)?"),
)
_ASYNC_UPDATE_SUFFIX = ".update"
_UPDATE_CATEGORY = "async-update"
_DEVICE_NAME_STAT_KEYS = frozenset({"device_type_string", "gpu_device_name"})

# Public dense per-GPU (bf16 FLOP/s, HBM bytes/s) from vendor datasheets:
# NVIDIA A100-SXM4-40GB, NVIDIA H100 SXM5 80GB HBM3, and NVIDIA GB300 NVL72.
PUBLIC_GPU_SPECS: Mapping[str, tuple[float, float]] = types.MappingProxyType({
    "nvidia a100-sxm4-40gb": (312e12, 1555e9),
    "a100-sxm4-40gb": (312e12, 1555e9),
    "nvidia h100 80gb hbm3": (989.4e12, 3.35e12),
    "h100-sxm5-80gb": (989.4e12, 3.35e12),
    "nvidia gb300": (2.5e15, 8e12),
    "gb300": (2.5e15, 8e12),
})

NO_PEAKS_REASON = (
    "no_device_peaks: no positive peak FLOP and HBM bandwidth stats or"
    " registered public GPU spec"
)
NO_MODELED_REASON = (
    "no_modeled_ops: no non-collective, non-async op had peaks and cost data"
)
NO_QUANTIFIED_REASON = (
    "no_quantified_ops: no op had a non-anomalous roofline efficiency"
)
NO_ANOMALY_REASON = "no_anomaly: no evaluated op exceeded 1.10x peak"


class ImpactDeviceSummary(TypedDict):
  """Resolved device platform and HBM-only roofline peaks."""

  bytes_basis: str
  critical_intensity: float | None
  device_type: str | None
  peak_hbm_gbps: float | None
  peak_source: str
  peak_tflops: float | None
  platform: str


class ImpactOpEntry(TypedDict):
  """Scored HBM-only roofline metrics and impact range for one grouped op."""

  achieved_hbm_gbps: float | None
  achieved_tflops: float | None
  anomaly: str | None
  bytes_source: str
  category: str
  count: int
  efficiency: float | None
  estimate_method: str
  flops: int | None
  flops_source: str
  hbm_bytes: int | None
  impact_ms_high: float
  impact_ms_low: float
  impact_ms_mid: float
  instruction_name: str
  leaf_count: int
  opcode: str
  program_id: str | None
  roofline_time_ms: float | None
  self_time_ms: float
  unmodeled_reason: str | None


class ImpactCategoryEntry(TypedDict):
  """Summed roofline rates, counts, and impact range for one category."""

  achieved_hbm_gbps: float | None
  achieved_tflops: float | None
  anomaly_count: int
  anomaly_self_time_ms: float
  category: str
  heuristic_impact_ms_mid: float
  heuristic_op_count: int
  impact_ms_high: float
  impact_ms_low: float
  impact_ms_mid: float
  modeled_self_time_ms: float
  op_count: int
  pct_roofline: float | None
  quantified_impact_ms_mid: float
  quantified_op_count: int
  self_time_ms: float
  unmodeled_self_time_ms: float


class ImpactTotals(TypedDict):
  """Session-wide roofline and impact band totals."""

  anomaly_count: int
  anomaly_self_time_ms: float
  evaluated_op_count: int
  heuristic_impact_ms_mid: float
  heuristic_op_count: int
  impact_ms_high: float
  impact_ms_low: float
  impact_ms_mid: float
  modeled_self_time_ms: float
  op_count: int
  pct_roofline: float | None
  quantified_impact_ms_mid: float
  quantified_op_count: int
  self_time_ms: float
  unmodeled_self_time_ms: float


class ImpactMeta(TypedDict):
  """Metadata explaining absent top-level roofline impact fields."""

  null_reasons: dict[str, str]


class _RooflineImpactRequired(TypedDict):
  """Required top-level fields of a roofline impact payload."""

  active_category_count: int
  anomalies: list[ImpactOpEntry]
  anomalies_truncated: bool
  anomaly_count: int
  async_phase_excluded_count: int
  by_category: list[ImpactCategoryEntry]
  categories: dict[str, ImpactCategoryEntry]
  device: ImpactDeviceSummary
  has_above_peak: bool | None
  ops: list[ImpactOpEntry]
  ops_truncated: bool
  top_anomaly: str | None
  top_anomaly_efficiency: float | None
  totals: ImpactTotals


class RooflineImpactResult(_RooflineImpactRequired, total=False):
  """Full roofline impact payload. `meta` is omitted when empty."""

  meta: ImpactMeta


@dataclasses.dataclass(frozen=True, kw_only=True)
class PlanePeakInput:
  """Peak and device-type fields extracted from one device plane.

  Attributes:
    is_gpu: Whether the plane is a GPU device plane.
    device_type: Non-empty device type name, or None when absent.
    peak_tflops: Plane `peak_teraflops_per_second` stat, or 0.0 when absent.
    peak_hbm_gbps: Plane `peak_hbm_bw_gigabytes_per_second` stat, or 0.0.
  """

  is_gpu: bool
  device_type: str | None = None
  peak_tflops: float = 0.0
  peak_hbm_gbps: float = 0.0


@dataclasses.dataclass(frozen=True, kw_only=True)
class HloCostEntry:
  """Resolved HLO instruction and its enclosing computation maps.

  Attributes:
    module_key: Key of the owning module in the session's HLO proto map.
    comp_name: Name of the enclosing HLO computation.
    inst: Parsed HLO instruction proto for the matched op.
    by_id: Instructions of the enclosing computation keyed by id.
    comps: All computations of the owning module keyed by id.
  """

  module_key: str
  comp_name: str
  inst: Any
  by_id: Mapping[int, Any]
  comps: Mapping[int, Any]


@dataclasses.dataclass(frozen=True, kw_only=True)
class ClassifiedOpEvent:
  """One pre-classified `XLA Ops` event ready for roofline accumulation.

  Attributes:
    program_id: Program identifier in base 10, or None when absent.
    program: Bare module name without a `(id)` suffix.
    inst_name: Instruction name used for async detection and HLO lookup.
    op_key: Grouping key and emitted `instruction_name`.
    category: Semantic category name.
    opcode: Parsed or HLO opcode before falling back to `hlo_category`.
    hlo_category: Event `hlo_category` string, or '' when absent.
    is_custom_call: Whether the op is a custom call.
    inst_text: Raw event-metadata name (HLO text when present).
    is_gpu: Whether the event came from a GPU plane.
    duration_ps: Event duration in picoseconds. Non-positive events are skipped.
    self_time_ps: Event self time in picoseconds.
    is_container: Whether the event encloses a child or is control flow.
    flops: TPU `flops` stat value (ignored on GPU and containers).
    bytes_accessed: TPU `bytes_accessed` stat value (ignored on GPU).
    hbm_breakdown_bytes: TPU HBM-only breakdown bytes, or None when missing or
      excluded by an identified custom-call shape cost.
  """

  program_id: str | None
  program: str
  inst_name: str
  op_key: str
  category: str
  opcode: str
  hlo_category: str
  is_custom_call: bool
  inst_text: str
  is_gpu: bool
  duration_ps: int
  self_time_ps: int
  is_container: bool
  flops: int = 0
  bytes_accessed: int = 0
  hbm_breakdown_bytes: int | None = None


HloLookup: TypeAlias = Callable[[str | None, str, str], HloCostEntry | None]


def _to_float(value: roofline_shape_cost.XStatValue) -> float:
  if value is None or isinstance(value, bool):
    return 0.0
  try:
    return float(value)
  except (ValueError, TypeError):
    return 0.0


def plane_peak_input_from_xplane(plane: Any, *, is_gpu: bool) -> PlanePeakInput:
  """Extracts device type and peak stats from one XPlane (first stat wins)."""
  stat_meta = plane.stat_metadata
  stats: dict[str, roofline_shape_cost.XStatValue] = {}
  for stat in plane.stats:
    meta = stat_meta.get(stat.metadata_id)
    if meta is None:
      continue
    if (
        meta.name.startswith("peak_") or meta.name in _DEVICE_NAME_STAT_KEYS
    ) and meta.name not in stats:
      stats[meta.name] = roofline_shape_cost.read_xstat_value(stat, stat_meta)
  device_type: str | None = None
  for key in ("device_type_string", "gpu_device_name"):
    candidate = stats.get(key)
    if isinstance(candidate, str) and candidate:
      device_type = candidate
      break
  return PlanePeakInput(
      is_gpu=is_gpu,
      device_type=device_type,
      peak_tflops=_to_float(stats.get("peak_teraflops_per_second")),
      peak_hbm_gbps=_to_float(stats.get("peak_hbm_bw_gigabytes_per_second")),
  )


def _build_device_summary(
    *,
    platform: str,
    device_type: str | None,
    peak_tflops: float | None,
    peak_hbm_gbps: float | None,
    peak_source: str,
) -> ImpactDeviceSummary:
  critical: float | None = None
  if peak_tflops is not None and peak_hbm_gbps is not None:
    critical = (peak_tflops * 1000.0) / peak_hbm_gbps
  return {
      "bytes_basis": HBM_BYTES_BASIS,
      "critical_intensity": critical,
      "device_type": device_type,
      "peak_hbm_gbps": peak_hbm_gbps,
      "peak_source": peak_source,
      "peak_tflops": peak_tflops,
      "platform": platform,
  }


def _resolve_gpu_spec(device_types: AbstractSet[str]) -> ImpactDeviceSummary:
  """Resolves GPU peaks from public specs when one device type is present."""
  if len(device_types) != 1:
    return _build_device_summary(
        platform="gpu",
        device_type=None,
        peak_tflops=None,
        peak_hbm_gbps=None,
        peak_source="none",
    )
  device_type = next(iter(device_types))
  spec = PUBLIC_GPU_SPECS.get(device_type.strip().lower())
  if spec is None:
    return _build_device_summary(
        platform="gpu",
        device_type=device_type,
        peak_tflops=None,
        peak_hbm_gbps=None,
        peak_source="none",
    )
  bf16_flops, hbm_bytes = spec
  return _build_device_summary(
      platform="gpu",
      device_type=device_type,
      peak_tflops=bf16_flops / 1e12,
      peak_hbm_gbps=hbm_bytes / 1e9,
      peak_source="device_specs_bf16",
  )


def resolve_device(planes: Sequence[PlanePeakInput]) -> ImpactDeviceSummary:
  """Resolves platform, device type, and positive peaks across device planes."""
  if not planes:
    return _build_device_summary(
        platform="none",
        device_type=None,
        peak_tflops=None,
        peak_hbm_gbps=None,
        peak_source="none",
    )
  is_gpu = any(plane.is_gpu for plane in planes)
  platform = "gpu" if is_gpu else "tpu"
  device_types: set[str] = set()
  first_type: str | None = None
  for plane in planes:
    if is_gpu and not plane.is_gpu:
      continue
    if plane.device_type:
      device_types.add(plane.device_type)
      if first_type is None:
        first_type = plane.device_type
    ptf = plane.peak_tflops
    phbm = plane.peak_hbm_gbps
    if math.isfinite(ptf) and ptf > 0.0 and math.isfinite(phbm) and phbm > 0.0:
      return _build_device_summary(
          platform=platform,
          device_type=plane.device_type or first_type,
          peak_tflops=ptf,
          peak_hbm_gbps=phbm,
          peak_source="plane_stats",
      )
  if is_gpu:
    return _resolve_gpu_spec(device_types)
  return _build_device_summary(
      platform=platform,
      device_type=first_type,
      peak_tflops=None,
      peak_hbm_gbps=None,
      peak_source="none",
  )


def _matches_any(patterns: Sequence[re.Pattern[str]], text: str) -> bool:
  return any(pattern.fullmatch(text) is not None for pattern in patterns)


def is_async_phase(*, inst_name: str, hlo_category: str, opcode: str) -> bool:
  """Returns whether an event is an async start, update, or done phase."""
  if opcode in _ASYNC_PHASE_OPCODES:
    return True
  is_update_name = (
      inst_name.endswith(_ASYNC_UPDATE_SUFFIX)
      and _matches_any(
          _ASYNC_START_PATTERNS, inst_name.removesuffix(_ASYNC_UPDATE_SUFFIX)
      )
  ) or _matches_any(_ASYNC_UPDATE_PATTERNS, inst_name)
  if is_update_name:
    return hlo_category in ("", _UPDATE_CATEGORY)
  return _matches_any(_ASYNC_START_PATTERNS, inst_name) or _matches_any(
      _ASYNC_DONE_PATTERNS, inst_name
  )


def compute_container_flags(
    spans: Sequence[tuple[int, int]], opcodes: Sequence[str]
) -> Sequence[bool]:
  """Marks events that enclose a positive-duration child or are control flow.

  Uses a suffix minimum of end times over `(start_ps, -duration_ps)` order so
  partial overlaps never hide an enclosed child and the scan stays O(N log N).

  Args:
    spans: `(start_ps, duration_ps)` pairs for one `XLA Ops` line.
    opcodes: Event opcodes aligned with `spans`.

  Returns:
    Boolean flags aligned with `spans`.

  Raises:
    ValueError: If `spans` and `opcodes` have different lengths.
  """
  if len(spans) != len(opcodes):
    raise ValueError(
        f"spans length {len(spans)} does not match opcodes length"
        f" {len(opcodes)}"
    )

  def sort_key(idx: int) -> tuple[int, int]:
    start_ps, dur_ps = spans[idx]
    return start_ps, -dur_ps

  order = sorted(range(len(spans)), key=sort_key)
  has_child = [False] * len(spans)
  min_later_end: int | None = None
  for idx in reversed(order):
    start_ps, dur_ps = spans[idx]
    end_ps = start_ps + dur_ps
    if min_later_end is not None and min_later_end <= end_ps:
      has_child[idx] = True
    if dur_ps > 0:
      if min_later_end is None or end_ps < min_later_end:
        min_later_end = end_ps
  return [
      child or opcode in CONTAINER_FLOW_OPCODES
      for child, opcode in zip(has_child, opcodes, strict=True)
  ]
