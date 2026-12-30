"""Trace metadata coverage, step stability, and GPU launch quality helpers.

Computes busy-time metadata coverage, unclassified and custom_other category
shares, step-time dispersion, the fastest steady-state window, and GPU
host-to-device launch correlation from decoded XLA Ops events and XSpace planes.
"""

from __future__ import annotations

from collections.abc import Container, Iterable, Mapping, MutableMapping, Sequence
import dataclasses
import math
from typing import Any, NamedTuple, TypedDict

from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import op_category
from xprof.cli.internal import trace_quality_steps

COVERAGE_WARN_CUTOFF = 0.80
COVERAGE_FLAG_CUTOFF = 0.40

REASON_NOT_GPU = "not_gpu: session has no GPU device plane"
REASON_NO_GPU_BUSY_TIME = (
    "no_gpu_busy_time: no GPU XLA Ops event has positive self time"
)
REASON_NO_STEPS = "no_steps: no device plane has a positive iteration window"
REASON_TOO_FEW_STEPS_FOR_CV = (
    "too_few_steps: fewer than 2 positive iteration windows for step_time_cv"
)
REASON_TOO_FEW_STEPS_FOR_WINDOW = (
    f"too_few_steps: fewer than {trace_quality_steps.STABLE_WINDOW_STEPS}"
    " positive iteration windows"
)
REASON_NO_STABLE_WINDOW = (
    f"no_steady_window: no {trace_quality_steps.STABLE_WINDOW_STEPS}-step"
    f" window has CV < {trace_quality_steps.STABLE_WINDOW_CV_LIMIT}"
)

_TUPLE_PRIMITIVE_TYPE = 13
# Known XLA PrimitiveType enum numbers (1 through 37, excluding INVALID = 0).
_KNOWN_PRIMITIVE_TYPES = frozenset(range(1, 38))
_BUSY_TIME_FIELDS = (
    "metadata_coverage",
    "hlo_name_coverage",
    "op_name_coverage",
    "shape_coverage",
    "metadata_status",
    "suitable_for_root_cause",
    "unclassified_fraction",
    "custom_other_fraction",
)
_GPU_PLANE_PREFIX = "/device:GPU:"
_XLA_OPS_LINE = "XLA Ops"
_REQUIRED_OP_STATS = op_category.CATEGORY_STATS | frozenset({"correlation_id"})


class QualityThresholds(TypedDict):
  """Fixed threshold values reported with every trace quality result."""

  metadata_flag: float
  metadata_warn: float
  min_steady_window: int
  steady_state_cv: float


class QualityMeta(TypedDict):
  """Optional metadata block carrying reasons for null top-level fields."""

  null_reasons: dict[str, str]


class _TraceQualityRequired(TypedDict):
  """Required top-level fields of a trace quality result."""

  correlation_id_present_coverage: float | None
  custom_other_fraction: float | None
  has_hlo_proto: bool
  hlo_name_coverage: float | None
  launch_correlation_coverage: float | None
  launch_correlation_event_count: int
  launch_correlation_matched_count: int
  launch_correlation_present_count: int
  lowest_window_cv: float | None
  metadata_coverage: float | None
  metadata_status: str | None
  op_name_coverage: float | None
  shape_coverage: float | None
  steady_state_window: trace_quality_steps.StableStepWindow | None
  step_core: str | None
  step_count: int
  step_source: str
  step_time_cv: float | None
  suitable_for_root_cause: bool | None
  thresholds: QualityThresholds
  total_self_time_ms: float
  unclassified_fraction: float | None


class TraceQualityResult(_TraceQualityRequired, total=False):
  """Serialized trace quality payload with optional null-reason metadata."""

  meta: QualityMeta


class _ResolvedQuality(NamedTuple):
  """Cached metadata-presence flags and category for one event signature."""

  has_hlo: bool
  has_op: bool
  has_shape: bool
  category: str


class _EventCacheKey(NamedTuple):
  """Session-wide memoization key for metadata and category lookup."""

  program_id: str | None
  program: str
  name: str
  display_name: str
  kernel: str
  hlo_category: hlo_op_loader.DecodedStat | None
  offload_type: hlo_op_loader.DecodedStat | None
  tf_op: hlo_op_loader.DecodedStat | None


class _CoverageShares(NamedTuple):
  """Derived self-time fractions, status band, and suitability flag."""

  metadata: float | None
  status: str | None
  suitable: bool | None
  hlo_name: float | None
  op_name: float | None
  shape: float | None
  unclassified: float | None
  custom_other: float | None
  corr_present: float | None
  corr_matched: float | None


class _StepSummary(NamedTuple):
  """Derived step-stability fields from the selected device plane."""

  count: int
  core: str | None
  source: str
  cv: float | None
  window: trace_quality_steps.StableStepWindow | None
  min_window_cv: float | None


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class QualityEvent:
  """Per-event inputs folded into trace quality totals.

  Attributes:
    self_ps: Event self time in picoseconds. Events with self_ps <= 0 are
      ignored when summing totals.
    event_name: Event name used to detect inline '=' HLO instruction text.
    instruction_name: Resolved HLO instruction name, or empty string.
    op_name: Normalized framework op name, or empty string.
    has_proto: Whether the event matched an HLO proto instruction.
    has_shape: Whether the matched HLO proto instruction has valid shapes.
    category: Assigned op category name (for example 'other' or 'custom_other').
    is_gpu: Whether the event came from a GPU device plane.
    gpu_ordinal: Numeric GPU device ordinal when is_gpu is True, else -1.
    correlation_id: Raw decoded correlation_id stat value, or None when absent.
  """

  self_ps: int
  event_name: str
  instruction_name: str
  op_name: str
  has_proto: bool
  has_shape: bool
  category: str
  is_gpu: bool = False
  gpu_ordinal: int = -1
  correlation_id: object = None


def _shape_has_known_leaves(root: Any) -> bool:
  """Returns whether every leaf of a ShapeProto has a known primitive type."""
  stack = [root]
  while stack:
    shape = stack.pop()
    if shape.tuple_shapes or shape.element_type == _TUPLE_PRIMITIVE_TYPE:
      stack.extend(shape.tuple_shapes)
      continue
    if shape.element_type not in _KNOWN_PRIMITIVE_TYPES:
      return False
  return True


def has_valid_instruction_shape(
    instruction: Any,
    instructions_by_id: Mapping[int, Any],
) -> bool:
  """Returns whether an HLO instruction and all its operands have known shapes.

  Args:
    instruction: HLO instruction proto to inspect.
    instructions_by_id: Instructions of the owning computation keyed by id.

  Returns:
    True when the opcode is non-empty, the result shape is set with known leaf
    types, and every operand exists in instructions_by_id with a set shape and
    known leaf types. Empty tuples count as valid.
  """
  if not instruction.opcode or not instruction.HasField("shape"):
    return False
  if not _shape_has_known_leaves(instruction.shape):
    return False
  for operand_id in instruction.operand_ids:
    operand = instructions_by_id.get(operand_id)
    if operand is None or not operand.HasField("shape"):
      return False
    if not _shape_has_known_leaves(operand.shape):
      return False
  return True


def parse_correlation_id(raw_value: object) -> int | None:
  """Parses a positive integer correlation_id from a decoded stat value.

  Args:
    raw_value: Decoded stat value, or None when absent.

  Returns:
    The truncated positive integer id, or None when raw_value is absent, a
    bool, non-numeric, non-finite, or truncates to 0 or less.
  """
  if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
    return None
  if isinstance(raw_value, float) and not math.isfinite(raw_value):
    return None
  parsed_id = int(raw_value)
  return parsed_id if parsed_id > 0 else None


def parse_gpu_ordinal(plane_name: str) -> int | None:
  """Parses the numeric ordinal of a '/device:GPU:<digits>' plane name.

  Args:
    plane_name: XPlane name to inspect.

  Returns:
    The non-negative integer ordinal, or None when plane_name is not a GPU
    device plane with an ASCII-digit suffix.
  """
  if not plane_name.startswith(_GPU_PLANE_PREFIX):
    return None
  suffix = plane_name.removeprefix(_GPU_PLANE_PREFIX)
  if not suffix.isascii() or not suffix.isdigit():
    return None
  return int(suffix)


def _apply_host_int_stats(
    stats: Iterable[Any],
    *,
    dev_ids: Container[int],
    corr_ids: Container[int],
    device_id: int | None,
    correlation_id: int | None,
) -> tuple[int | None, int | None]:
  """Updates (device_id, correlation_id) from integer stats only.

  Non-integer stats are ignored and keep any prior integer value. Zero and
  negative integer stats overwrite any prior integer value.

  Args:
    stats: Stats to scan in order.
    dev_ids: Stat metadata ids named 'device_id'.
    corr_ids: Stat metadata ids named 'correlation_id'.
    device_id: Prior device_id, or None when no integer stat was seen yet.
    correlation_id: Prior correlation_id, or None when none was seen yet.

  Returns:
    Updated (device_id, correlation_id). Each entry is None when no integer
    stat for that name was seen.
  """
  for stat in stats:
    stat_id = stat.metadata_id
    is_dev = stat_id in dev_ids
    if not is_dev and stat_id not in corr_ids:
      continue
    value_kind = stat.WhichOneof("value")
    if value_kind == "int64_value":
      value = int(stat.int64_value)
    elif value_kind == "uint64_value":
      value = int(stat.uint64_value)
    else:
      continue
    if is_dev:
      device_id = value
    else:
      correlation_id = value
  return device_id, correlation_id


def _host_launch_stat_ids(
    stat_metadata: Mapping[int, Any],
) -> tuple[set[int], set[int]]:
  """Returns (device_id, correlation_id) stat metadata id sets."""
  dev_ids: set[int] = set()
  corr_ids: set[int] = set()
  for stat_id, stat_meta in stat_metadata.items():
    if stat_meta.name == "device_id":
      dev_ids.add(stat_id)
    elif stat_meta.name == "correlation_id":
      corr_ids.add(stat_id)
  return dev_ids, corr_ids


def _resolve_host_launch_key(
    event: Any,
    *,
    event_meta: Mapping[int, Any],
    meta_cache: MutableMapping[int, tuple[int | None, int | None]],
    dev_ids: Container[int],
    corr_ids: Container[int],
) -> tuple[int, int] | None:
  """Returns a matchable (device_id, correlation_id) key for one host event.

  Args:
    event: Host CPU event to inspect.
    event_meta: Event metadata table of the /host:CPU plane.
    meta_cache: Per-metadata-id cache of decoded integer stats, updated in
      place.
    dev_ids: Stat metadata ids named 'device_id'.
    corr_ids: Stat metadata ids named 'correlation_id'.

  Returns:
    (device_id, correlation_id) when device_id >= 0 and correlation_id > 0, or
    None when either integer stat is missing or outside that range.
  """
  meta_id = event.metadata_id
  cached = meta_cache.get(meta_id)
  if cached is None:
    meta = event_meta.get(meta_id)
    cached = _apply_host_int_stats(
        meta.stats if meta is not None else (),
        dev_ids=dev_ids,
        corr_ids=corr_ids,
        device_id=None,
        correlation_id=None,
    )
    meta_cache[meta_id] = cached
  device_id, correlation_id = cached
  if event.stats:
    device_id, correlation_id = _apply_host_int_stats(
        event.stats,
        dev_ids=dev_ids,
        corr_ids=corr_ids,
        device_id=device_id,
        correlation_id=correlation_id,
    )
  if (
      device_id is not None
      and correlation_id is not None
      and device_id >= 0
      and correlation_id > 0
  ):
    return device_id, correlation_id
  return None


def collect_host_launch_keys(
    host_cpu_plane: Any,
) -> frozenset[tuple[int, int]]:
  """Collects matchable (device_id, correlation_id) keys from a /host:CPU plane.

  Scans all lines, including zero-duration events. Reads int64 and uint64 stats
  only, with event stats overriding event metadata stats.

  Args:
    host_cpu_plane: The first /host:CPU plane of an XSpace.

  Returns:
    Frozen set of (device_id, correlation_id) pairs with device_id >= 0 and
    correlation_id > 0.
  """
  dev_ids, corr_ids = _host_launch_stat_ids(host_cpu_plane.stat_metadata)
  if not dev_ids or not corr_ids:
    return frozenset()
  event_meta = host_cpu_plane.event_metadata
  meta_cache: dict[int, tuple[int | None, int | None]] = {}
  keys: set[tuple[int, int]] = set()
  for line in host_cpu_plane.lines:
    for event in line.events:
      key = _resolve_host_launch_key(
          event,
          event_meta=event_meta,
          meta_cache=meta_cache,
          dev_ids=dev_ids,
          corr_ids=corr_ids,
      )
      if key is not None:
        keys.add(key)
  return frozenset(keys)


def rate_metadata_coverage(share: float | None) -> str | None:
  """Maps a metadata coverage share to its quality status band.

  Args:
    share: Fraction of busy self time that carries HLO name, op name, and shape,
      or None when total busy self time is zero.

  Returns:
    'flag' below 0.40, 'warn' from 0.40 up to (excluding) 0.80, 'ok' at or
    above 0.80, or None when share is None.
  """
  if share is None:
    return None
  if share < COVERAGE_FLAG_CUTOFF:
    return "flag"
  if share < COVERAGE_WARN_CUTOFF:
    return "warn"
  return "ok"


@dataclasses.dataclass
class QualityAccumulator:
  """Streaming busy-time and GPU launch-correlation totals.

  Attributes:
    total_ps: Total positive XLA Ops self time in picoseconds.
    hlo_name_ps: Self time with a resolved HLO instruction name.
    op_name_ps: Self time with a non-empty normalized op name.
    shape_ps: Self time with a valid HLO proto shape.
    all_meta_ps: Self time with HLO name, op name, and shape all present.
    other_ps: Self time classified as 'other'.
    custom_other_ps: Self time classified as 'custom_other'.
    has_gpu: Whether at least one GPU device plane was observed.
    gpu_total_ps: Total positive GPU XLA Ops self time in picoseconds.
    gpu_present_ps: GPU self time carrying a positive correlation_id.
    gpu_matched_ps: GPU self time matching a host launch key.
    gpu_event_count: Count of positive-self-time GPU XLA Ops events.
    gpu_present_count: Count of GPU events with a positive correlation_id.
    gpu_matched_count: Count of GPU events matching a host launch key.
  """

  total_ps: int = 0
  hlo_name_ps: int = 0
  op_name_ps: int = 0
  shape_ps: int = 0
  all_meta_ps: int = 0
  other_ps: int = 0
  custom_other_ps: int = 0
  has_gpu: bool = False
  gpu_total_ps: int = 0
  gpu_present_ps: int = 0
  gpu_matched_ps: int = 0
  gpu_event_count: int = 0
  gpu_present_count: int = 0
  gpu_matched_count: int = 0

  def record_gpu_plane(self) -> None:
    """Marks that the session contains at least one GPU device plane."""
    self.has_gpu = True

  def add_event(
      self,
      event: QualityEvent,
      *,
      launch_keys: Container[tuple[int, int]] | None = None,
  ) -> None:
    """Folds one event into the running totals.

    Args:
      event: Event metadata, category, and optional GPU correlation fields.
      launch_keys: Host (device_id, correlation_id) keys for the event's XSpace,
        or None when no host launch keys are available.
    """
    if event.is_gpu:
      self.has_gpu = True
    self_ps = event.self_ps
    if self_ps <= 0:
      return
    resolved = _ResolvedQuality(
        has_hlo=bool(event.instruction_name)
        and (event.has_proto or "=" in event.event_name),
        has_op=bool(event.op_name),
        has_shape=event.has_shape,
        category=event.category,
    )
    _fold_resolved(self, self_ps, resolved)
    if event.is_gpu:
      _fold_gpu_launch(
          self,
          self_ps,
          gpu_ordinal=event.gpu_ordinal,
          correlation_id=event.correlation_id,
          launch_keys=launch_keys,
      )


def _fold_resolved(
    accumulator: QualityAccumulator,
    self_ps: int,
    resolved: _ResolvedQuality,
) -> None:
  """Adds one positive-self-time event's resolved flags and category."""
  accumulator.total_ps += self_ps
  if resolved.has_hlo:
    accumulator.hlo_name_ps += self_ps
  if resolved.has_op:
    accumulator.op_name_ps += self_ps
  if resolved.has_shape:
    accumulator.shape_ps += self_ps
  if resolved.has_hlo and resolved.has_op and resolved.has_shape:
    accumulator.all_meta_ps += self_ps
  if resolved.category == "other":
    accumulator.other_ps += self_ps
  elif resolved.category == "custom_other":
    accumulator.custom_other_ps += self_ps


def _fold_gpu_launch(
    accumulator: QualityAccumulator,
    self_ps: int,
    *,
    gpu_ordinal: int,
    correlation_id: object,
    launch_keys: Container[tuple[int, int]] | None,
) -> None:
  """Folds one positive-self-time GPU event into launch-correlation totals."""
  accumulator.gpu_event_count += 1
  accumulator.gpu_total_ps += self_ps
  corr = parse_correlation_id(correlation_id)
  if corr is None:
    return
  accumulator.gpu_present_count += 1
  accumulator.gpu_present_ps += self_ps
  if launch_keys is not None and (gpu_ordinal, corr) in launch_keys:
    accumulator.gpu_matched_count += 1
    accumulator.gpu_matched_ps += self_ps


def _build_thresholds() -> QualityThresholds:
  """Returns the fixed threshold block included in every quality payload."""
  return {
      "metadata_flag": COVERAGE_FLAG_CUTOFF,
      "metadata_warn": COVERAGE_WARN_CUTOFF,
      "min_steady_window": trace_quality_steps.STABLE_WINDOW_STEPS,
      "steady_state_cv": trace_quality_steps.STABLE_WINDOW_CV_LIMIT,
  }


def _compute_coverage_shares(
    accumulator: QualityAccumulator,
) -> _CoverageShares:
  """Computes self-time shares, status band, and suitability from totals."""
  total_ps = accumulator.total_ps
  gpu_denom = accumulator.gpu_total_ps if accumulator.has_gpu else 0
  metadata = hlo_op_loader.share(accumulator.all_meta_ps, total_ps)
  suitable = metadata >= COVERAGE_FLAG_CUTOFF if metadata is not None else None
  return _CoverageShares(
      metadata=metadata,
      status=rate_metadata_coverage(metadata),
      suitable=suitable,
      hlo_name=hlo_op_loader.share(accumulator.hlo_name_ps, total_ps),
      op_name=hlo_op_loader.share(accumulator.op_name_ps, total_ps),
      shape=hlo_op_loader.share(accumulator.shape_ps, total_ps),
      unclassified=hlo_op_loader.share(accumulator.other_ps, total_ps),
      custom_other=hlo_op_loader.share(accumulator.custom_other_ps, total_ps),
      corr_present=hlo_op_loader.share(accumulator.gpu_present_ps, gpu_denom),
      corr_matched=hlo_op_loader.share(accumulator.gpu_matched_ps, gpu_denom),
  )


def _summarize_steps(series: trace_quality_steps.StepSeries) -> _StepSummary:
  """Computes step count, population CV, and the fastest stable window."""
  durations = series.durations_ms
  count = len(durations)
  step_cv = (
      trace_quality_steps.compute_window_dispersion(durations).cv
      if count >= 2
      else None
  )
  window, min_window_cv = trace_quality_steps.select_fastest_stable_window(
      durations
  )
  return _StepSummary(
      count=count,
      core=series.core_key if count > 0 else None,
      source=series.source if count > 0 else "none",
      cv=step_cv,
      window=window,
      min_window_cv=min_window_cv,
  )


def _assemble_quality_payload(
    accumulator: QualityAccumulator,
    *,
    has_hlo_proto: bool,
    shares: _CoverageShares,
    steps: _StepSummary,
) -> TraceQualityResult:
  """Builds the 22 required top-level fields of a trace quality payload."""
  return {
      "correlation_id_present_coverage": shares.corr_present,
      "custom_other_fraction": shares.custom_other,
      "has_hlo_proto": has_hlo_proto,
      "hlo_name_coverage": shares.hlo_name,
      "launch_correlation_coverage": shares.corr_matched,
      "launch_correlation_event_count": accumulator.gpu_event_count,
      "launch_correlation_matched_count": accumulator.gpu_matched_count,
      "launch_correlation_present_count": accumulator.gpu_present_count,
      "lowest_window_cv": steps.min_window_cv,
      "metadata_coverage": shares.metadata,
      "metadata_status": shares.status,
      "op_name_coverage": shares.op_name,
      "shape_coverage": shares.shape,
      "steady_state_window": steps.window,
      "step_core": steps.core,
      "step_count": steps.count,
      "step_source": steps.source,
      "step_time_cv": steps.cv,
      "suitable_for_root_cause": shares.suitable,
      "thresholds": _build_thresholds(),
      "total_self_time_ms": accumulator.total_ps / hlo_op_loader.PS_PER_MS,
      "unclassified_fraction": shares.unclassified,
  }


def _build_null_reasons(
    accumulator: QualityAccumulator,
    *,
    step_count: int,
    has_stable_window: bool,
) -> dict[str, str]:
  """Builds null-reason strings for every null top-level quality field."""
  null_reasons: dict[str, str] = {}
  if accumulator.total_ps <= 0:
    for field_name in _BUSY_TIME_FIELDS:
      null_reasons[field_name] = op_category.NO_BUSY_TIME_REASON
  if step_count == 0:
    null_reasons["step_core"] = REASON_NO_STEPS
  if step_count < 2:
    null_reasons["step_time_cv"] = REASON_TOO_FEW_STEPS_FOR_CV
  if step_count < trace_quality_steps.STABLE_WINDOW_STEPS:
    null_reasons["steady_state_window"] = REASON_TOO_FEW_STEPS_FOR_WINDOW
    null_reasons["lowest_window_cv"] = REASON_TOO_FEW_STEPS_FOR_WINDOW
  elif not has_stable_window:
    null_reasons["steady_state_window"] = REASON_NO_STABLE_WINDOW
  if not accumulator.has_gpu:
    null_reasons["launch_correlation_coverage"] = REASON_NOT_GPU
    null_reasons["correlation_id_present_coverage"] = REASON_NOT_GPU
  elif accumulator.gpu_total_ps <= 0:
    null_reasons["launch_correlation_coverage"] = REASON_NO_GPU_BUSY_TIME
    null_reasons["correlation_id_present_coverage"] = REASON_NO_GPU_BUSY_TIME
  return null_reasons


def build_trace_quality_result(
    accumulator: QualityAccumulator,
    *,
    has_hlo_proto: bool,
    step_series: trace_quality_steps.StepSeries | None = None,
) -> TraceQualityResult:
  """Builds the trace quality result dictionary from accumulated totals.

  Args:
    accumulator: Folded busy-time and GPU launch-correlation totals.
    has_hlo_proto: Whether the session loaded at least one non-empty HLO proto.
    step_series: Positive iteration windows from the first plane with any, or
      None when no device plane has a positive iteration window.

  Returns:
    TraceQualityResult with 22 top-level fields, plus 'meta.null_reasons' when
    at least one top-level field is None.
  """
  series = (
      step_series
      if step_series is not None
      else trace_quality_steps.StepSeries()
  )
  shares = _compute_coverage_shares(accumulator)
  steps = _summarize_steps(series)
  payload = _assemble_quality_payload(
      accumulator,
      has_hlo_proto=has_hlo_proto,
      shares=shares,
      steps=steps,
  )
  null_reasons = _build_null_reasons(
      accumulator,
      step_count=steps.count,
      has_stable_window=steps.window is not None,
  )
  if null_reasons:
    payload["meta"] = {"null_reasons": null_reasons}
  return payload


def _resolve_event_quality(
    event: hlo_op_loader.OpEvent,
    *,
    program: str,
    program_id: str | None,
    index: hlo_op_loader.HloIndex,
) -> _ResolvedQuality:
  """Resolves metadata flags and semantic category for one XLA Ops event."""
  inst_name = hlo_op_loader.instruction_name(event)
  entry = index.lookup_entry(program_id, program, inst_name)
  info = (
      index.lookup(program_id, program, inst_name)
      if entry is not None
      else None
  )
  op_features = op_category.build_features(event, inst_name, info)
  has_shape = entry is not None and has_valid_instruction_shape(
      entry.inst, entry.by_id
  )
  return _ResolvedQuality(
      has_hlo=bool(inst_name) and (op_features.has_proto or "=" in event.name),
      has_op=bool(op_features.op_name),
      has_shape=has_shape,
      category=op_category.classify_op(op_features),
  )


def _fold_plane_events(
    events: Sequence[hlo_op_loader.OpEvent],
    module_events: Sequence[hlo_op_loader.OpEvent],
    *,
    index: hlo_op_loader.HloIndex,
    memo: MutableMapping[_EventCacheKey, _ResolvedQuality],
    gpu_ordinal: int,
    launch_keys: Container[tuple[int, int]] | None,
    accumulator: QualityAccumulator,
) -> None:
  """Folds one plane's positive-self-time XLA Ops events into `accumulator`."""
  event_self_times = hlo_op_loader.compute_self_times(events)
  finder = hlo_op_loader.ModuleFinder(module_events)
  for event, self_ps in zip(events, event_self_times, strict=True):
    if self_ps <= 0:
      continue
    program, pid_text = hlo_op_loader.resolve_event_program(event, finder)
    stats = event.stats
    memo_key = _EventCacheKey(
        program_id=pid_text,
        program=program,
        name=event.name,
        display_name=event.display_name,
        kernel=event.kernel,
        hlo_category=stats.get("hlo_category"),
        offload_type=stats.get("offload_type"),
        tf_op=stats.get("tf_op"),
    )
    resolved = memo.get(memo_key)
    if resolved is None:
      resolved = _resolve_event_quality(
          event, program=program, program_id=pid_text, index=index
      )
      memo[memo_key] = resolved
    _fold_resolved(accumulator, self_ps, resolved)
    if launch_keys is not None:
      _fold_gpu_launch(
          accumulator,
          self_ps,
          gpu_ordinal=gpu_ordinal,
          correlation_id=stats.get("correlation_id"),
          launch_keys=launch_keys,
      )


@dataclasses.dataclass
class _SpaceCaches:
  """Lazy caches shared across device planes of one XSpace."""

  launches: frozenset[tuple[int, int]] | None = None
  host_steps: Sequence[trace_quality_steps.TimeSpan] | None = None
  capture_end: int | None = None
  has_capture_end: bool = False

  def launch_keys(self, space: Any) -> frozenset[tuple[int, int]]:
    """Returns cached /host:CPU launch keys for one GPU-bearing XSpace."""
    if self.launches is not None:
      return self.launches
    host_cpu = trace_quality_steps.first_host_cpu_plane(space)
    self.launches = (
        collect_host_launch_keys(host_cpu)
        if host_cpu is not None
        else frozenset()
    )
    return self.launches

  def plane_steps(
      self,
      plane: Any,
      *,
      space: Any,
      is_gpu: bool,
      module_events: Sequence[hlo_op_loader.OpEvent],
  ) -> trace_quality_steps.StepSeries | None:
    """Extracts step windows for one plane using lazy single-trace caches."""
    has_steps_line = (
        hlo_op_loader.first_line(plane, trace_quality_steps.STEPS_LINE_NAME)
        is not None
    )
    host_steps: Sequence[trace_quality_steps.TimeSpan] | None = None
    if is_gpu and not has_steps_line:
      if self.host_steps is None:
        self.host_steps = trace_quality_steps.extract_gpu_host_steps(space)
      host_steps = self.host_steps
    capture_end: int | None = None
    if has_steps_line or host_steps:
      if not self.has_capture_end:
        self.capture_end = trace_quality_steps.space_capture_end_ps(space)
        self.has_capture_end = True
      capture_end = self.capture_end
    return trace_quality_steps.extract_plane_step_series(
        plane,
        core_key=plane.name,
        is_gpu=is_gpu,
        module_runs=module_events,
        space=space,
        host_steps=host_steps,
        capture_end_ps=capture_end,
    )


@dataclasses.dataclass(kw_only=True)
class _SessionFoldState:
  """Streaming accumulator state that retains no XSpace or XPlane objects."""

  protos: Mapping[str, Any]
  index: hlo_op_loader.HloIndex
  gpu_table: hlo_op_loader.GpuInstructionTable | None = None
  accumulator: QualityAccumulator = dataclasses.field(
      default_factory=QualityAccumulator
  )
  memo: dict[_EventCacheKey, _ResolvedQuality] = dataclasses.field(
      default_factory=dict
  )
  hosts: set[str] = dataclasses.field(default_factory=set)
  plane_infos: list[hlo_op_loader.PlaneKeyInfo] = dataclasses.field(
      default_factory=list
  )
  step_series: trace_quality_steps.StepSeries | None = None
  step_plane_index: int | None = None


def _process_device_plane(
    plane: Any,
    *,
    space: Any,
    caches: _SpaceCaches,
    state: _SessionFoldState,
) -> trace_quality_steps.StepSeries | None:
  """Folds one device plane and optionally returns its first step series."""
  events = hlo_op_loader.load_positive_op_events(
      plane, _REQUIRED_OP_STATS, gpu_table=state.gpu_table
  )
  has_ops_line = hlo_op_loader.first_line(plane, _XLA_OPS_LINE) is not None
  module_events = hlo_op_loader.load_module_events(
      plane, gpu_ops=None if has_ops_line else events
  )
  ordinal = parse_gpu_ordinal(plane.name)
  is_gpu = ordinal is not None
  step_series: trace_quality_steps.StepSeries | None = None
  if state.step_series is None:
    step_series = caches.plane_steps(
        plane, space=space, is_gpu=is_gpu, module_events=module_events
    )
  launch_keys: frozenset[tuple[int, int]] | None = None
  if ordinal is not None:
    state.accumulator.record_gpu_plane()
    launch_keys = caches.launch_keys(space)
  _fold_plane_events(
      events,
      module_events,
      index=state.index,
      memo=state.memo,
      gpu_ordinal=ordinal if ordinal is not None else -1,
      launch_keys=launch_keys,
      accumulator=state.accumulator,
  )
  return step_series


def _fold_trace(file_name: str, space: Any, state: _SessionFoldState) -> None:
  """Folds one trace so XSpace submessages and caches drop on return."""
  host = hlo_op_loader.trace_host(file_name, space)
  state.hosts.add(host)
  caches = _SpaceCaches()
  for plane in space.planes:
    if not hlo_op_loader.is_device_plane(plane):
      continue
    if state.gpu_table is None and hlo_op_loader.is_gpu_plane(plane):
      state.gpu_table = hlo_op_loader.build_gpu_instruction_table(state.protos)
    plane_index = len(state.plane_infos)
    state.plane_infos.append(
        hlo_op_loader.plane_key_info(file_name, host, plane)
    )
    found_steps = _process_device_plane(
        plane, space=space, caches=caches, state=state
    )
    if state.step_series is None and found_steps is not None:
      state.step_series = found_steps
      state.step_plane_index = plane_index


def compute_trace_quality(
    traces: Iterable[tuple[str, Any]],
    hlo_protos: Mapping[str, Any] | None = None,
) -> TraceQualityResult:
  """Computes trace quality metrics across all device planes of a session.

  Runs even when no device plane has an XLA Ops line. Scans /host:CPU launch
  keys only for XSpace files that contain a GPU device plane. Selects step
  stability windows from the first device plane with a positive window.

  Args:
    traces: Ordered iterable of (distinct file name, parsed XSpace message)
      pairs. Each trace is folded and released before reading the next pair.
    hlo_protos: Parsed HloProto messages keyed by module identifier, or None
      when the session has no HLO protos.

  Returns:
    TraceQualityResult with 22 top-level fields, plus 'meta.null_reasons' when
    at least one top-level field is None.
  """
  protos = hlo_protos if hlo_protos is not None else {}
  state = _SessionFoldState(protos=protos, index=hlo_op_loader.HloIndex(protos))
  for file_name, space in traces:
    _fold_trace(file_name, space, state)
    del space
  step_series = state.step_series
  if step_series is not None and state.step_plane_index is not None:
    keys = hlo_op_loader.resolve_core_keys(
        state.plane_infos, is_multihost=len(state.hosts) > 1
    )
    step_series = dataclasses.replace(
        step_series, core_key=keys[state.step_plane_index]
    )
  return build_trace_quality_result(
      state.accumulator,
      has_hlo_proto=state.index.has_protos,
      step_series=step_series,
  )
