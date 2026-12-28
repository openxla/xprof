"""Reusable library for comparing two kernel implementations on test suites.

Public API:
  validate_kernels: Compare a candidate kernel against a reference, optionally
    auditing the reference itself against a high-precision oracle. Pass
    `contract=CONTRACT_BITWISE` to require exact bit-pattern equality. Kernels
    may return pytrees; each leaf is validated, with optional per-leaf
    contracts via `contract_by_leaf`.
  compare_bitwise: Exact bit-pattern comparison of two arrays.
  CONTRACT_ROW_REL_L2: `contract` that gates on whole-output and per-row
    relative L2 error (see `rel_l2`) instead of ULP distance, for kernels
    whose arithmetic is intentionally lossy, such as FP8/FP4 dequantization.
  CONTRACT_SQNR: `contract` that gates on the signal-to-quantization-noise
    ratio and its anti-cheat checks (see `sqnr`). Every other contract also
    reports the SQNR metrics of each floating-point output.
  make_fwd_bwd: Wrap a JAX function so its output also carries its VJP, which
    puts the backward pass under validation.
  chunk_callable: Wrap an oracle to execute in slices along one axis, for
    shapes whose high-precision intermediates exceed device memory.
  ORACLE_AUTO: `kernel_oracle` sentinel that re-runs the reference with its
    floating-point arguments promoted to float64.
"""

import collections.abc
import dataclasses
import functools
import importlib
import inspect
import logging
import math
import os
import re
import sys
from typing import Any

import ml_dtypes
import numpy as np

from xprof.xparity import numerical_generator
from xprof.xparity import rel_l2
from xprof.xparity import sqnr
from xprof.xparity import ulp


@dataclasses.dataclass(frozen=True)
class ToleranceAudit:
  recommended_contract_ulp: int
  configured_max_ulp: int
  hard_safety_ceiling: int
  is_relaxed_override: bool
  caution_banner: str | None = None


@dataclasses.dataclass(frozen=True)
class OracleAudit:
  """Distance of each kernel from a high-precision (float64) oracle.

  `validate_kernels` otherwise measures *agreement* between two kernels, and
  two kernels that are wrong in the same way agree perfectly. This block
  answers the separate question "is the reference itself correct?", which
  matters on accelerators because the obvious reference is silently lossy:
  `jnp.dot` truncates f32 inputs to bf16 for the TPU MXU under
  `Precision.DEFAULT`, and uses TF32 (10-bit mantissa) on Ampere+ GPUs.

  `ORACLE_AUTO` detects that class of loss for a precision-following reference;
  an explicit float64 callable detects it unconditionally. See
  `validate_kernels` for the difference.

  Distances use the same units as the other ULP figures of the run. These are
  usually `dtype_str` units: the oracle result is rounded to the output dtype
  first, so `reference_max_ulp_from_oracle == 0` means the reference is the
  correctly rounded result in that dtype. Under `CONTRACT_SQNR`, the float
  outputs of an integer or bool run use the output dtype instead. So do the
  outputs of a float run whose dtype has no ULP support. If the output dtype
  has no ULP support, the distances are in float32 units (see
  `_sqnr_ulp_view`).
  """

  oracle_executed_in_float64: bool
  oracle_output_dtype: str
  reference_max_ulp_from_oracle: int
  reference_p99_9_ulp_from_oracle: float
  candidate_max_ulp_from_oracle: int
  candidate_p99_9_ulp_from_oracle: float
  reference_is_lossy: bool
  oracle_precision_verified: bool
  reference_max_abs_from_oracle: float = 0.0
  candidate_max_abs_from_oracle: float = 0.0
  oracle_banner: str | None = None
  reference_pin_inert: bool = False
  oracle_probe_diagnostic: str | None = None

  @property
  def is_downcasting(self) -> bool:
    return self.reference_is_lossy

  @property
  def max_ulp_vs_fp64(self) -> int:
    return self.reference_max_ulp_from_oracle


@dataclasses.dataclass(frozen=True)
class UlpContext:
  """Contextual statistics and reliability assessment of ULP measurements."""

  bit_identical: bool
  p50: float
  p99_9: float
  max_ulp: int
  reliable: bool
  note: str | None = None


@dataclasses.dataclass(frozen=True)
class WorstOffender:
  """Spatial coordinate and value attribution of the element with largest ULP divergence."""

  max_ulp_index: tuple[int, ...]
  ref_value: float
  cand_value: float
  abs_diff: float
  rel_diff: float
  mismatch_count: int
  mismatch_ratio: float


@dataclasses.dataclass(frozen=True)
class BitwiseComparison:
  """Exact bit-pattern comparison between a candidate and a reference.

  Unlike a 0-ULP gate, this distinguishes `-0.0` from `+0.0` and treats two
  NaNs with the same payload as equal.

  Attributes:
    equal: True when every element has the same bit pattern and dtype.
    diff_count: Number of elements whose bit patterns differ.
    diff_ratio: `diff_count` divided by the element count.
    first_diff_index: Index of the first differing element in C order.
    reference_bits: Hex bit pattern of the reference at `first_diff_index`.
    candidate_bits: Hex bit pattern of the candidate at `first_diff_index`.
    note: Explanation when the comparison could not be made element-wise, for
      example on a dtype mismatch.
  """

  equal: bool
  diff_count: int
  diff_ratio: float
  first_diff_index: tuple[int, ...] | None = None
  reference_bits: str | None = None
  candidate_bits: str | None = None
  note: str | None = None


@dataclasses.dataclass(frozen=True)
class BatchValidationResult:
  """Validation metrics and status for a single test batch.

  For kernels that return a pytree (tuple, list, dict or registered JAX
  container), each output leaf is validated on its own and stored in
  `leaf_results`, keyed by its JAX key path (for example `[0]` or `['lse']`).
  The batch-level metrics then come from the leaf named in `leaf_path`: the
  first failing leaf, or the leaf with the largest ULP distance when all pass.
  `passed` is True only when every leaf passes.
  """

  batch_name: str
  regime: str
  max_ulp_distance: int
  p99_9_ulp_distance: float
  mean_ulp_distance: float
  ulp_histogram: dict[str, int]
  has_nan_or_inf: bool
  passed: bool
  reference_ulp_from_oracle: int | None = None
  candidate_ulp_from_oracle: int | None = None
  ulp_context: UlpContext | None = None
  allclose_passed: bool = True
  nan_count: int = 0
  inf_count: int = 0
  first_non_finite_index: tuple[int, ...] | None = None
  finite_max_ulp: int | None = None
  worst_offender: WorstOffender | None = None
  bitwise: BitwiseComparison | None = None
  leaf_path: str | None = None
  leaf_results: dict[str, "BatchValidationResult"] | None = None
  # max(|candidate - reference| / (atol + rtol * |reference|)) when the caller
  # passes atol or rtol; values above 1.0 exceed that tolerance. Report only.
  tolerance_ratio: float | None = None
  # The same ratio for candidate against oracle, when an oracle ran.
  oracle_tolerance_ratio: float | None = None
  # Whole-output and per-row relative L2 check under CONTRACT_ROW_REL_L2.
  row_rel_l2: rel_l2.RowRelL2Comparison | None = None
  # SQNR report of this output, from `sqnr.SqnrLeafReport.to_dict()`. Filled
  # for floating-point outputs under every contract. Gates only under
  # CONTRACT_SQNR. None for discrete outputs and shape mismatches.
  sqnr: dict[str, Any] | None = None

  @property
  def max_ulp(self) -> int:
    return self.max_ulp_distance

  @property
  def mean_ulp(self) -> float:
    return self.mean_ulp_distance

  @property
  def p99_9_ulp(self) -> float:
    return self.p99_9_ulp_distance

  @property
  def has_nan_inf(self) -> bool:
    return self.has_nan_or_inf


@dataclasses.dataclass(frozen=True)
class KernelValidationReport:
  """Aggregated validation report across all test batches and regimes."""

  is_numerically_equivalent: bool
  overall_max_ulp: int
  failed_batches_count: int
  total_batches_count: int
  batch_results: list[BatchValidationResult]
  summary_message: str
  tolerance_audit: ToleranceAudit | None = None
  oracle_audit: OracleAudit | None = None
  correctness_basis: str = "AGREEMENT_ONLY"
  run_config: dict[str, Any] = dataclasses.field(default_factory=dict)
  ulp_context: UlpContext | None = None
  narrow_output_dtype_warning: str | None = None
  shape_mismatch: dict[str, Any] | None = None
  failure_dumps: list[str] = dataclasses.field(default_factory=list)
  coverage: dict[str, Any] = dataclasses.field(default_factory=dict)
  tolerance_headroom: dict[str, Any] = dataclasses.field(default_factory=dict)
  # Worst whole-output and per-row relative L2 error across batches and
  # leaves, filled when any output is gated by CONTRACT_ROW_REL_L2.
  rel_l2_summary: dict[str, Any] = dataclasses.field(default_factory=dict)
  # Worst SQNR metrics across batches and leaves (`sqnr.merge_reports`), plus
  # the config that produced them. When an output uses CONTRACT_SQNR, only the
  # leaves under CONTRACT_SQNR are merged. Otherwise every report is merged.
  # Empty when no merged output has a report.
  sqnr_summary: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class PrecisionProbeResult:
  """Result of accelerator precision sensitivity probing."""

  is_pinned: bool | None
  diagnostic: str | None = None


@dataclasses.dataclass(frozen=True)
class OracleVerificationResult:
  """Result of oracle precision verification."""

  verified: bool
  banner: str | None
  probe_diagnostic: str | None = None


@dataclasses.dataclass(frozen=True)
class _BatchExecutionResult:
  """Internal result of executing and validating a single batch."""

  batch_result: BatchValidationResult
  max_ulp: int
  passed: bool
  oracle_ran: bool = False
  # True if an oracle output fed the verdict (always True when `oracle_ran`).
  # Without `oracle_ran`, only an explicit oracle callable counts: in an integer
  # run ORACLE_AUTO re-runs `kernel_ref` on the same inputs, and nothing audits
  # the precision of an ORACLE_AUTO output that has NaN or Inf.
  oracle_checked: bool = False
  oracle_in_float64: bool = True
  oracle_output_dtype: str = ""
  ref_oracle_max_ulp: int = 0
  cand_oracle_max_ulp: int = 0
  ref_oracle_p99_9: float = 0.0
  cand_oracle_p99_9: float = 0.0
  ref_oracle_max_abs: float = 0.0
  cand_oracle_max_abs: float = 0.0
  narrow_warning: str | None = None


# The dtype tables and ULP arithmetic live in `ulp`, which has no package
# dependencies so that standalone benchmark scripts can carry it inline. These
# names are re-exported so that callers of this module keep working.
RECOMMENDED_CONTRACT_ULP = ulp.RECOMMENDED_CONTRACT_ULP
MAX_HARD_CEILING_ULP = ulp.MAX_HARD_CEILING_ULP
compute_ulp_distance = ulp.compute_ulp_distance
get_contract = ulp.get_contract
resolve_canonical_dtype = ulp.resolve_canonical_dtype
# Deprecated private aliases retained for in-flight callers.
_resolve_canonical_dtype = ulp.resolve_canonical_dtype
_get_finfo = ulp.get_finfo
_is_discrete_dtype = ulp.is_discrete_dtype
_INTEGER_DTYPES = ulp.INTEGER_DTYPES
_DTYPE_TOLERANCES = ulp.DTYPE_TOLERANCES
# The float dtypes that `compute_ulp_distance` measures. They are the float
# dtypes with tolerances, and a test checks that the two sets agree.
_ULP_FLOAT_DTYPES = frozenset(ulp.DTYPE_TOLERANCES)
# Used throughout this module; lives in `ulp` so inline harnesses can report it.
_tolerance_ratio = ulp.tolerance_ratio


def _as_compare_float(arr: np.ndarray) -> np.ndarray:
  """Returns `arr` in a dtype NumPy's allclose accepts, avoiding copies.

  float32 and wider are already comparable, so they are returned as-is.
  Narrow types (bfloat16, the float8 formats, float16) are widened to
  float32, which is lossless for all of them.

  Args:
    arr: Input array to convert for comparison.

  Returns:
    An array with dtype float32 or wider suitable for NumPy's allclose.
  """
  if arr.dtype in (np.float32, np.float64):
    return arr
  return arr.astype(np.float32)


@functools.lru_cache(maxsize=None)
def _rel_diff_floor(canonical: str) -> float:
  """Smallest normal magnitude for a dtype, used to guard relative division."""
  try:
    return float(_get_finfo(np.dtype(canonical)).smallest_normal)
  except (TypeError, ValueError, AttributeError) as e:
    logging.debug("No finfo for dtype %s: %s", canonical, e)
    return float(np.finfo(np.float32).smallest_normal)


def _relative_diff(abs_diff: float, ref_value: float, canonical: str) -> float:
  """Computes a relative difference guarded by the dtype's own scale.

  The previous guard added a fixed 1e-12 to the denominator. That constant is
  many orders of magnitude larger than the smallest representable value of
  every narrow dtype -- bfloat16's smallest normal is ~1.18e-38 -- so for any
  reference value near the bottom of the range the guard dominated the
  denominator and drove the reported ratio toward zero. A kernel that was
  100% wrong at a small magnitude was reported as having ~1e-26 relative
  error, which reads as a pass.

  Flooring the denominator at the dtype's own smallest normal keeps the ratio
  meaningful across the entire representable range while still preventing
  division by zero.

  Args:
    abs_diff: The absolute difference at the element of interest.
    ref_value: The reference value at that element.
    canonical: The canonical dtype name.

  Returns:
    The guarded relative difference.
  """
  denom = max(abs(ref_value), _rel_diff_floor(canonical))
  return abs_diff / denom


# Verdict contracts accepted by `validate_kernels` and `validate_arrays`.
# CONTRACT_ULP gates on ULP distance and an allclose check. CONTRACT_BITWISE
# requires every output element to have the same bit pattern as the reference.
# CONTRACT_ROW_REL_L2 gates on whole-output relative L2 error <= rel_l2_tol and
# every row (last dimension) within row_factor * rel_l2_tol; see `rel_l2`.
# CONTRACT_SQNR gates on the SQNR floor, the oracle rule and, when the config
# is strict, the anti-cheat checks of `sqnr.audit_leaf`.
CONTRACT_ULP = "ulp"
CONTRACT_BITWISE = "bitwise"
CONTRACT_ROW_REL_L2 = "row_rel_l2"
CONTRACT_SQNR = "sqnr"
_CONTRACTS = frozenset(
    {CONTRACT_ULP, CONTRACT_BITWISE, CONTRACT_ROW_REL_L2, CONTRACT_SQNR}
)

# Tiers that run only the 'normal' regime by default and the other regimes as
# triage after a failure. Every other tier gates on the full suite.
_NORMAL_FIRST_TIERS = frozenset({"fast_agent"})


def _check_contract(contract: str) -> None:
  if contract not in _CONTRACTS:
    raise ValueError(
        f"Unknown contract '{contract}'; expected one of {sorted(_CONTRACTS)}."
    )


def _hex_bits(element_bytes: np.ndarray) -> str:
  """Formats the raw bytes of one element as a fixed-width hex integer."""
  value = int.from_bytes(element_bytes.tobytes(), sys.byteorder)
  return f"0x{value:0{2 * element_bytes.size}x}"


def compare_bitwise(actual: Any, expected: Any) -> BitwiseComparison:
  """Compares two arrays for exact bit-pattern equality.

  A 0-ULP gate is not a bitwise gate: `compute_ulp_distance` maps `-0.0` and
  `+0.0` to the same index, and ULP statistics are undefined for NaN. This
  function compares raw bytes instead, so it is the check to use when a
  candidate must reproduce a reference exactly.

  Args:
    actual: The candidate tensor.
    expected: The reference tensor.

  Returns:
    A BitwiseComparison. Arrays with different dtypes are reported as unequal
    in every element, with an explanatory `note`.

  Raises:
    ValueError: If the shapes differ.
  """
  act = np.asarray(actual)
  exp = np.asarray(expected)
  if act.shape != exp.shape:
    raise ValueError(
        f"Shape mismatch in compare_bitwise: {act.shape} vs {exp.shape}"
    )
  size = int(act.size)
  if act.dtype != exp.dtype:
    return BitwiseComparison(
        equal=False,
        diff_count=size,
        diff_ratio=1.0 if size else 0.0,
        note=(
            f"dtype mismatch: candidate {act.dtype} vs reference {exp.dtype}."
            " Bitwise equality requires identical output dtypes."
        ),
    )
  if size == 0:
    return BitwiseComparison(equal=True, diff_count=0, diff_ratio=0.0)

  diff_mask = ulp.bitwise_mismatch_mask(act, exp).reshape(-1)
  diff_count = int(np.count_nonzero(diff_mask))
  if diff_count == 0:
    return BitwiseComparison(equal=True, diff_count=0, diff_ratio=0.0)

  flat_first = int(np.argmax(diff_mask))

  def _element_bytes(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr).reshape(-1)[flat_first : flat_first + 1]

  return BitwiseComparison(
      equal=False,
      diff_count=diff_count,
      diff_ratio=float(diff_count) / float(size),
      first_diff_index=tuple(
          int(x) for x in np.unravel_index(flat_first, act.shape)
      ),
      reference_bits=_hex_bits(_element_bytes(exp).view(np.uint8)),
      candidate_bits=_hex_bits(_element_bytes(act).view(np.uint8)),
  )


def _compare_bitwise_host(
    actual: np.ndarray,
    expected: np.ndarray,
    actual_dtype: str,
    expected_dtype: str,
) -> BitwiseComparison:
  """Runs `compare_bitwise` on host arrays from `rel_l2.as_host_array`.

  `as_host_array` widens PyTorch bfloat16 and float8 tensors to float32, so
  two tensors with different original dtypes can reach `compare_bitwise` with
  the same NumPy dtype. The original dtype names decide equality here.

  Args:
    actual: The candidate as a host array.
    expected: The reference as a host array.
    actual_dtype: The candidate's original dtype name.
    expected_dtype: The reference's original dtype name.

  Returns:
    A BitwiseComparison that is unequal in every element when the original
    dtypes differ.
  """
  if actual_dtype != expected_dtype:
    size = int(np.size(actual))
    return BitwiseComparison(
        equal=False,
        diff_count=size,
        diff_ratio=1.0 if size else 0.0,
        note=(
            f"dtype mismatch: candidate {actual_dtype} vs reference"
            f" {expected_dtype}. Bitwise equality requires identical output"
            " dtypes."
        ),
    )
  return compare_bitwise(actual, expected)


ORACLE_AUTO = "auto"


def _is_float_array(arr: np.ndarray) -> bool:
  """True for real floating-point arrays, every ml_dtypes float included.

  `ml_dtypes.finfo` knows each ml_dtypes float format (float8_e8m0fnu,
  float8_e4m3fnuz, float6_e2m3fn, ...), whose scalar types do not derive from
  `np.floating`. For a complex dtype it describes the component dtype, so the
  type check below excludes complex arrays.

  Args:
    arr: The array to check.

  Returns:
    True if `arr` has a real floating-point dtype.
  """
  if np.issubdtype(arr.dtype, np.floating):
    return True
  try:
    return ml_dtypes.finfo(arr.dtype).dtype.type is arr.dtype.type
  except (TypeError, ValueError):
    return False


def _promote_args_to_dtype(
    args: collections.abc.Sequence[Any],
    kwargs: dict[str, Any],
    target_dtype: Any,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Casts floating-point arguments to target_dtype, leaving others untouched.

  Integer arguments (indices, segment ids, masks) are passed through unchanged
  so that ORACLE_AUTO works on gather/routing kernels as well.

  Args:
    args: Positional argument sequence.
    kwargs: Keyword argument mapping.
    target_dtype: Target NumPy floating dtype (e.g. np.float32, np.float64).

  Returns:
    Tuple of promoted positional arguments and keyword arguments.
  """

  def _promote(value: Any) -> Any:
    arr = np.asarray(value)
    return arr.astype(target_dtype) if _is_float_array(arr) else value

  return (
      tuple(_promote(a) for a in args),
      {k: _promote(v) for k, v in kwargs.items()},
  )


def _detect_device_info() -> tuple[str, str]:
  """Detects (device_kind, backend) for provenance tracking."""
  if "jax" in sys.modules:
    try:
      jax = sys.modules["jax"]
      backend = str(getattr(jax, "default_backend", lambda: "cpu")())
      devices = getattr(jax, "devices", lambda: [])()
      if devices:
        device = devices[0]
        kind = getattr(device, "device_kind", None)
        if kind:
          return str(kind), backend
        platform = getattr(device, "platform", None)
        if platform:
          return str(platform), backend
      return backend, backend
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.debug("Failed querying loaded JAX device info: %s", e)
  else:
    try:
      jax = importlib.import_module("jax")
      backend = str(getattr(jax, "default_backend", lambda: "cpu")())
      devices = getattr(jax, "devices", lambda: [])()
      if devices:
        device = devices[0]
        kind = getattr(device, "device_kind", None)
        if kind:
          return str(kind), backend
        platform = getattr(device, "platform", None)
        if platform:
          return str(platform), backend
      return backend, backend
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.debug("Failed importing or querying JAX device info: %s", e)

  if "torch" in sys.modules:
    try:
      torch: Any = sys.modules["torch"]
      cuda: Any = getattr(torch, "cuda", None)
      if cuda and getattr(cuda, "is_available", lambda: False)():
        get_device_name = getattr(cuda, "get_device_name", None)
        device_name = get_device_name(0) if callable(get_device_name) else "0"
        return f"cuda:{device_name}", "cuda"
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.debug("Failed querying loaded PyTorch CUDA device info: %s", e)
  else:
    try:
      torch: Any = importlib.import_module("torch")
      cuda: Any = getattr(torch, "cuda", None)
      if cuda and getattr(cuda, "is_available", lambda: False)():
        get_device_name = getattr(cuda, "get_device_name", None)
        device_name = get_device_name(0) if callable(get_device_name) else "0"
        return f"cuda:{device_name}", "cuda"
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.debug("Failed importing or querying PyTorch CUDA info: %s", e)

  return "cpu", "cpu"


def _is_jax_array(val: Any) -> bool:
  """Returns True if val is a JAX array on device, False if host/NumPy."""
  if isinstance(val, (tuple, list)) and val:
    return _is_jax_array(val[0])
  if isinstance(val, np.ndarray):
    # NumPy >= 2.0 ndarrays expose `.device` (array API), so the attribute
    # probe below cannot be used to identify host arrays.
    return False
  jax = sys.modules.get("jax")
  if jax is not None and hasattr(jax, "Array") and isinstance(val, jax.Array):
    return True
  if hasattr(val, "devices"):
    return True
  return hasattr(val, "device")


def _is_oom_error(exc: BaseException) -> bool:
  """Returns True when an exception is an accelerator out-of-memory failure."""
  text = str(exc).lower()
  return "resource_exhausted" in text or "out of memory" in text


def _probe_precision(
    fn: collections.abc.Callable[..., Any],
    args: collections.abc.Sequence[Any],
    kwargs: dict[str, Any],
    baseline: str = "given",
    device_kind: str = "cpu",
) -> PrecisionProbeResult:
  """Probes callable sensitivity to accelerator matmul precision.

  Args:
    fn: Callable under test.
    args: Positional arguments for fn.
    kwargs: Keyword arguments for fn.
    baseline: 'given' evaluates if fn was already at maximum precision
      (comparing fn(*args, **kwargs) vs fn with HIGHEST precision). 'default'
      evaluates if fn ignores precision pinning on accelerators (comparing fn
      with DEFAULT vs HIGHEST precision).
    device_kind: Target device ('cpu', 'tpu', 'gpu').

  Returns:
    PrecisionProbeResult containing boolean sensitivity and diagnostic details.
  """
  is_default_baseline = baseline == "default"
  diagnostics: list[str] = []

  if is_default_baseline:
    if device_kind.lower() == "cpu":
      return PrecisionProbeResult(
          False, "CPU execution: precision pinning does not alter CPU ops"
      )
    if hasattr(fn, "precision_inert"):
      return PrecisionProbeResult(
          bool(getattr(fn, "precision_inert")),
          "Explicit precision_inert attribute found on callable",
      )

  raw_base = None
  try:
    if is_default_baseline:
      out_base = None
    else:
      raw_base = fn(*args, **kwargs)
      out_base = np.asarray(raw_base)
      if out_base.dtype == np.float64:
        return PrecisionProbeResult(True, "Callable natively returned float64")
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.debug("Baseline execution for %s failed: %s", fn, e)
    msg = f"Baseline execution failed ({type(e).__name__}: {e})"
    return PrecisionProbeResult(False if is_default_baseline else None, msg)

  # Path 2: Check explicit parameter first (what docs advise users to pin)
  sig_has_precision = False
  try:
    sig = inspect.signature(fn)
    sig_has_precision = "precision" in sig.parameters
  except (TypeError, ValueError) as e:
    logging.debug("inspect.signature failed for %s: %s", fn, e)
    diagnostics.append(f"signature check failed ({type(e).__name__}: {e})")

  if sig_has_precision:
    try:
      if is_default_baseline:
        out_base = np.asarray(fn(*args, **{**kwargs, "precision": "default"}))
      elif "precision" in kwargs:
        out_base = None

      if out_base is None and not is_default_baseline:
        out_base = np.asarray(fn(*args, **kwargs))

      if out_base is not None:
        out_high = np.asarray(fn(*args, **{**kwargs, "precision": "highest"}))
        if out_base.shape == out_high.shape and out_base.size > 0:
          match = bool(np.array_equal(out_base, out_high))
          if is_default_baseline:
            desc = "Evaluated with explicit precision='default' vs 'highest'"
          else:
            desc = "Evaluated with explicit precision='highest'"
          return PrecisionProbeResult(match, desc)
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.debug("Calling %s with explicit precision failed: %s", fn, e)
      diagnostics.append(
          f"explicit precision call failed ({type(e).__name__}: {e})"
      )

  # Path 1: Global default_matmul_precision context fallback
  if is_default_baseline or raw_base is not None:
    raw_sample = fn(*args, **kwargs) if raw_base is None else raw_base
    if not _is_jax_array(raw_sample):
      return PrecisionProbeResult(
          False if is_default_baseline else True,
          "Host NumPy execution: not subject to accelerator matmul precision",
      )

  jax = sys.modules.get("jax")
  if jax is None:
    try:
      jax = importlib.import_module("jax")
    except (ImportError, ModuleNotFoundError) as e:
      logging.debug("JAX module import failed: %s", e)
      diagnostics.append("JAX module not available in environment")
      jax = None

  if jax is not None and hasattr(jax, "default_matmul_precision"):
    try:
      if is_default_baseline:
        with jax.default_matmul_precision("default"):
          out_base = np.asarray(fn(*args, **kwargs))
      elif out_base is None:
        out_base = np.asarray(fn(*args, **kwargs))

      with jax.default_matmul_precision("highest"):
        out_high = np.asarray(fn(*args, **kwargs))

      if (
          out_base is not None
          and out_base.shape == out_high.shape
          and out_base.size > 0
      ):
        match = bool(np.array_equal(out_base, out_high))
        if is_default_baseline:
          # A callable with no `precision` parameter that is insensitive to the
          # global context is indistinguishable from one that hard-codes
          # HIGHEST internally, or that contains no matmul at all. Only a
          # *difference* is informative here; sameness is undetermined, so
          # never report inertness from this path.
          if match:
            return PrecisionProbeResult(
                False,
                "Global-context probe inconclusive: callable exposes no"
                " `precision` parameter, so hard-pinned, matmul-free and"
                " genuinely inert callables are indistinguishable",
            )
          return PrecisionProbeResult(
              False,
              "Callable output changed under"
              " jax.default_matmul_precision('default' vs 'highest');"
              " definitely not pin-inert",
          )
        desc = "Evaluated under jax.default_matmul_precision('highest')"
        return PrecisionProbeResult(match, desc)
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.debug("JAX precision context evaluation failed for %s: %s", fn, e)
      diagnostics.append(f"JAX context probe failed ({type(e).__name__}: {e})")

  if not is_default_baseline and device_kind.lower() == "cpu":
    return PrecisionProbeResult(True, "CPU execution: assumed pinned")

  diag_str = (
      "; ".join(diagnostics)
      if diagnostics
      else "No precision controls supported by callable"
  )
  return PrecisionProbeResult(False if is_default_baseline else None, diag_str)


def _probe_pin_inert(
    kernel_ref: collections.abc.Callable[..., Any],
    args: collections.abc.Sequence[Any],
    kwargs: dict[str, Any],
    device_kind: str,
) -> bool:
  """Returns True if kernel_ref ignores precision pinning on accelerators."""
  return bool(
      _probe_precision(
          kernel_ref, args, kwargs, baseline="default", device_kind=device_kind
      ).is_pinned
  )


def make_fwd_bwd(
    fn: collections.abc.Callable[..., Any],
    argnums: int | collections.abc.Sequence[int] | None = None,
    cotangent_seed: int = 0,
) -> collections.abc.Callable[..., dict[str, Any]]:
  """Wraps a JAX function so that validation covers its backward pass.

  The wrapper returns `{"out": fn(*args), "vjp": grads}`, where `grads` holds
  one vector-Jacobian product per differentiated argument. The output
  cotangent is drawn from N(0, 1) with a fixed seed and the shape and dtype of
  each output leaf, so a reference and a candidate with the same output
  structure receive the same cotangent. Wrap both kernels and pass them to
  `validate_kernels`. Each result is then validated as its own leaf (`['out']`,
  `['vjp'][0]`, ...), and `contract_by_leaf` can set a contract per leaf.

  Args:
    fn: A function that `jax.vjp` can differentiate.
    argnums: Positional arguments to differentiate. Defaults to every positional
      argument with a floating-point or complex dtype.
    cotangent_seed: Seed for the output cotangent.

  Returns:
    A callable that takes the same arguments as `fn`.
  """
  jax = importlib.import_module("jax")
  jnp = jax.numpy

  def _is_inexact(value: Any) -> bool:
    try:
      return bool(jnp.issubdtype(jnp.asarray(value).dtype, jnp.inexact))
    except TypeError:
      return False

  def _cotangent(index: int, leaf: Any) -> Any:
    if not jnp.issubdtype(leaf.dtype, jnp.inexact):
      return np.zeros(leaf.shape, dtype=jax.dtypes.float0)
    rng = np.random.default_rng(cotangent_seed + index)
    return jnp.asarray(
        rng.standard_normal(leaf.shape).astype(np.float32), dtype=leaf.dtype
    )

  @functools.wraps(fn)
  def fwd_bwd(*args: Any, **kwargs: Any) -> dict[str, Any]:
    if argnums is None:
      diff = tuple(i for i, a in enumerate(args) if _is_inexact(a))
    elif isinstance(argnums, int):
      diff = (argnums,)
    else:
      diff = tuple(argnums)
    if not diff:
      raise ValueError(
          "make_fwd_bwd found no floating-point positional argument to"
          " differentiate. Pass argnums explicitly."
      )

    def partial_fn(*diff_args: Any) -> Any:
      full = list(args)
      for i, value in zip(diff, diff_args):
        full[i] = value
      return fn(*full, **kwargs)

    out, vjp_fn = jax.vjp(partial_fn, *(jnp.asarray(args[i]) for i in diff))
    leaves, treedef = jax.tree_util.tree_flatten(out)
    cotangent = jax.tree_util.tree_unflatten(
        treedef, [_cotangent(i, leaf) for i, leaf in enumerate(leaves)]
    )
    return {"out": out, "vjp": tuple(vjp_fn(cotangent))}

  return fwd_bwd


def chunk_callable(
    fn: collections.abc.Callable[..., Any],
    chunk_arg_indices: tuple[int, ...] = (0, 1, 2),
    chunk_kwargs: tuple[str, ...] = (),
    axis: int = 1,
    chunks: int = 8,
) -> collections.abc.Callable[..., Any]:
  """Wraps a callable to chunk along an axis, preventing accelerator OOM.

  This is particularly useful for attention oracles where high-precision
  references (e.g. Precision.HIGHEST or float64) allocate large temporary
  tensors (e.g. (B, H, S, S) logits and softmax matrices) that exceed device
  HBM.

  Args:
    fn: The callable to wrap (e.g. attention reference function).
    chunk_arg_indices: Positional argument indices to slice along `axis`. For
      attention `fn(q, k, v)`, this defaults to `(0, 1, 2)`.
    chunk_kwargs: Keyword argument names to slice along `axis` (e.g. `("q", "k",
      "v")`).
    axis: The tensor axis to slice along (e.g., axis=1 for head dimension in
      `(B, H, S, D)`).
    chunks: Number of chunks to split along `axis`.

  Returns:
    A wrapped callable that slices input arguments along `axis`, executes `fn`
    sequentially on each chunk, and concatenates the outputs along `axis`.
  """

  def wrapped(*args: Any, **kwargs: Any) -> Any:
    if chunks <= 1 or (not chunk_arg_indices and not chunk_kwargs):
      return fn(*args, **kwargs)

    first_arr = None
    if chunk_arg_indices and args and chunk_arg_indices[0] < len(args):
      first_arr = np.asarray(args[chunk_arg_indices[0]])
    elif chunk_kwargs:
      for k in chunk_kwargs:
        if k in kwargs:
          first_arr = np.asarray(kwargs[k])
          break

    if first_arr is None or axis >= first_arr.ndim:
      return fn(*args, **kwargs)

    dim_size = first_arr.shape[axis]
    actual_chunks = min(chunks, dim_size)
    if actual_chunks <= 1:
      return fn(*args, **kwargs)

    chunk_size = (dim_size + actual_chunks - 1) // actual_chunks
    outputs = []

    for i in range(actual_chunks):
      start_idx = i * chunk_size
      end_idx = min(dim_size, (i + 1) * chunk_size)
      if start_idx >= end_idx:
        break

      chunked_args = list(args)
      for arg_idx in chunk_arg_indices:
        if arg_idx < len(args):
          arr = args[arg_idx]
          slice_indices = [slice(None)] * arr.ndim
          slice_indices[axis] = slice(start_idx, end_idx)
          chunked_args[arg_idx] = arr[tuple(slice_indices)]

      chunked_kwargs = dict(kwargs)
      for k in chunk_kwargs:
        if k in chunked_kwargs:
          arr = chunked_kwargs[k]
          slice_indices = [slice(None)] * arr.ndim
          slice_indices[axis] = slice(start_idx, end_idx)
          chunked_kwargs[k] = arr[tuple(slice_indices)]

      out_chunk = fn(*chunked_args, **chunked_kwargs)
      outputs.append(out_chunk)

    if not outputs:
      return fn(*args, **kwargs)

    if isinstance(outputs[0], (tuple, list)):
      reconstructed = []
      for elem_idx in range(len(outputs[0])):
        elem_chunks = [np.asarray(o[elem_idx]) for o in outputs]
        reconstructed.append(np.concatenate(elem_chunks, axis=axis))
      if isinstance(outputs[0], tuple):
        return tuple(reconstructed)
      return reconstructed
    return np.concatenate([np.asarray(o) for o in outputs], axis=axis)

  return wrapped


def _verify_oracle_precision(
    oracle_in_float64: bool,
    oracle_output_dtype: str,
    canonical_dtype: str,
    kernel_oracle: Any,
    probe_args: collections.abc.Sequence[Any],
    probe_kwargs: dict[str, Any],
    effective_device_kind: str,
    reference_is_lossy: bool,
    oracle_ref_max_ulp: int,
    oracle_cand_max_ulp: int,
    recommended_ulp: int,
    reference_is_unpinned: bool = False,
) -> OracleVerificationResult:
  """Verifies oracle precision pinning and margin, returning diagnostics."""
  if oracle_in_float64:
    verified = True
    banner = None
    probe_diag = "Native host float64 oracle: exact arithmetic verified"
  else:
    ref_finfo = _get_finfo(canonical_dtype)
    f32_eps = float(np.finfo(np.float32).eps)
    try:
      oracle_finfo = _get_finfo(oracle_output_dtype)
    except (TypeError, ValueError):
      # An integer or boolean oracle output has no float precision.
      oracle_finfo = None
    oracle_eps = float(getattr(oracle_finfo, "eps", 1.0))
    oracle_is_high_precision = oracle_eps <= f32_eps
    has_width_margin = (
        hasattr(ref_finfo, "eps") and float(ref_finfo.eps) >= 100.0 * oracle_eps
    )
    has_precision_margin = oracle_is_high_precision and (
        has_width_margin or reference_is_unpinned
    )

    if isinstance(kernel_oracle, str):
      probe_res = PrecisionProbeResult(
          True, "Oracle string specification verified"
      )
    elif kernel_oracle is not None:
      probe_res = _probe_precision(
          kernel_oracle,
          probe_args,
          probe_kwargs,
          baseline="given",
          device_kind=effective_device_kind,
      )
    else:
      probe_res = PrecisionProbeResult(None, "No oracle provided")

    is_pinned = probe_res.is_pinned
    probe_diag = probe_res.diagnostic
    diag_clause = f" (Reason: {probe_diag})" if probe_diag else ""

    if is_pinned is not None and not is_pinned:
      verified = False
      banner = (
          "⚠️ ORACLE IS NOT PRECISION-PINNED: The oracle returned"
          f" '{oracle_output_dtype}' and changes output when matmul precision"
          " is set to HIGHEST on accelerators (unpinned matmul precision"
          " drops accuracy by ~20,000x on TPU MXUs)."
          f"{diag_clause} The oracle distances below are not a correctness"
          " bound. Pin the oracle using jax.default_matmul_precision('highest')"
          " or pass precision='highest'."
      )
    elif not oracle_is_high_precision:
      verified = False
      banner = (
          "⚠️ ORACLE LACKS NUMERICAL PRECISION: The oracle returned"
          f" '{oracle_output_dtype}' (eps {oracle_eps:.2e}). An oracle must"
          " be at least float32 (or float64) to serve as a ground truth"
          " reference. Low-precision oracles cannot establish correctness."
      )
    elif not has_precision_margin:
      verified = False
      banner = (
          "⚠️ ORACLE NOT PRECISE ENOUGH: The oracle returned"
          f" '{oracle_output_dtype}' while the kernel under test emits"
          f" '{canonical_dtype}' (eps {ref_finfo.eps:.2e}), and the"
          " reference is already precision-pinned. An oracle needs a margin"
          " over the kernel it judges -- from a finer dtype, or from being"
          " pinned where the reference is not; with neither, a 0-error"
          " result is meaningless. Use a float64 oracle to validate"
          " float32 or wider kernels."
      )
    elif is_pinned:
      verified = True
      banner = None
    else:
      verified = False
      banner = (
          "⚠️ ORACLE PRECISION UNDETERMINED: The oracle returned"
          f" '{oracle_output_dtype}'. Unable to verify accelerator precision"
          f" pinning{diag_clause}. Verify oracle pinning with"
          " jax.default_matmul_precision('highest') or pass a host float64"
          " NumPy callable."
      )

  if verified and reference_is_lossy:
    banner = (
        "⚠️ REFERENCE IS NOT EXACT: kernel_ref sits"
        f" {oracle_ref_max_ulp} ULP from the oracle, above the"
        f" {recommended_ulp} ULP contract for '{canonical_dtype}'."
        " Agreement with this reference does not establish correctness --"
        " a candidate reproducing the reference's own error passes at 0"
        " ULP. On TPU, jnp.dot truncates f32 inputs to bf16 for the MXU"
        " unless precision=HIGHEST; on Ampere+ GPUs the equivalent default"
        " is TF32. Pin the reference precision and re-run. (Candidate sits"
        f" {oracle_cand_max_ulp} ULP from the oracle.)"
    )

  return OracleVerificationResult(
      verified=verified, banner=banner, probe_diagnostic=probe_diag
  )


def _flatten_output_fallback(value: Any, path: str) -> list[tuple[str, Any]]:
  """Flattens tuples, lists, namedtuples and dicts without JAX."""
  if isinstance(value, dict):
    pairs = []
    for key in sorted(value):
      pairs.extend(_flatten_output_fallback(value[key], f"{path}[{key!r}]"))
    return pairs
  if isinstance(value, tuple) and hasattr(value, "_fields"):
    pairs = []
    for field in getattr(value, "_fields"):
      pairs.extend(
          _flatten_output_fallback(getattr(value, field), f"{path}.{field}")
      )
    return pairs
  if isinstance(value, (tuple, list)):
    pairs = []
    for index, item in enumerate(value):
      pairs.extend(_flatten_output_fallback(item, f"{path}[{index}]"))
    return pairs
  if value is None:
    return []
  return [(path, value)]


def _flatten_output(value: Any) -> list[tuple[str, Any]]:
  """Flattens a kernel output into `(key_path, leaf)` pairs.

  A bare array yields one pair with an empty path. Containers use JAX key-path
  notation (`[0]`, `['lse']`, `.field`), so `contract_by_leaf` keys are the
  same whether or not JAX is loaded. When JAX is loaded, registered custom
  pytree nodes are flattened as well.

  Args:
    value: The kernel output.

  Returns:
    The leaves in deterministic order with their key paths.
  """
  jax = sys.modules.get("jax")
  if jax is not None:
    tree_util = jax.tree_util
    pairs = tree_util.tree_flatten_with_path(value)[0]
    return [(tree_util.keystr(path), leaf) for path, leaf in pairs]
  return _flatten_output_fallback(value, "")


def _is_pytree_output(leaves: list[tuple[str, Any]]) -> bool:
  return len(leaves) != 1 or bool(leaves[0][0])


def _leaf_selector(
    fn: collections.abc.Callable[..., Any],
    index: int,
    cached_args: tuple[Any, ...] | None = None,
    cached_kwargs: dict[str, Any] | None = None,
    cached_leaf: Any = None,
) -> collections.abc.Callable[..., Any]:
  """Returns a callable that yields leaf `index` of `fn`'s output.

  The call that produced `cached_leaf` is not repeated: when the arguments are
  the same objects as `cached_args`/`cached_kwargs`, the cached leaf is
  returned. Any other call (for example the float64-promoted oracle re-run)
  executes `fn` and selects the leaf.

  Args:
    fn: The kernel whose output is a pytree.
    index: Position of the leaf in `_flatten_output` order.
    cached_args: Positional arguments of the cached call, if any.
    cached_kwargs: Keyword arguments of the cached call.
    cached_leaf: The leaf returned by the cached call.
  """
  cached_kwargs = cached_kwargs or {}

  def _is_cached_call(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    if cached_args is None or len(args) != len(cached_args):
      return False
    if kwargs.keys() != cached_kwargs.keys():
      return False
    return all(a is b for a, b in zip(args, cached_args)) and all(
        kwargs[k] is cached_kwargs[k] for k in kwargs
    )

  @functools.wraps(fn)
  def select(*args: Any, **kwargs: Any) -> Any:
    if _is_cached_call(args, kwargs):
      return cached_leaf
    return _flatten_output(fn(*args, **kwargs))[index][1]

  return select


def _primary_leaf_view(
    fn: collections.abc.Callable[..., Any],
) -> collections.abc.Callable[..., Any]:
  """Returns `fn` with pytree outputs reduced to their first leaf.

  Precision probes compare one array before and after pinning. For kernels
  with several outputs the first leaf is the representative. The wrapper keeps
  the signature and attributes of `fn` so `precision` detection still works.

  Args:
    fn: A kernel that may return a pytree.
  """

  @functools.wraps(fn)
  def view(*args: Any, **kwargs: Any) -> Any:
    out = fn(*args, **kwargs)
    leaves = _flatten_output(out)
    if not _is_pytree_output(leaves):
      return out
    return leaves[0][1] if leaves else out

  return view


def _has_float_values(arr: np.ndarray) -> bool:
  """True for real float arrays (ml_dtypes included) and NumPy complex arrays.

  The ml_dtypes complex32 and bcomplex32 types are not counted, because the
  SQNR math does not support them. When both outputs have that dtype, under
  CONTRACT_SQNR the output gets no SQNR report and passes only on an exact
  match, so the check fails closed.

  Args:
    arr: The array to check.

  Returns:
    True if `arr` is a real float array (ml_dtypes included) or a NumPy complex
    array.
  """
  return np.iscomplexobj(arr) or _is_float_array(arr)


def _same_dtype(
    out_ref: np.ndarray,
    out_cand: np.ndarray,
    ref_dtype_name: str,
    cand_dtype_name: str,
) -> bool:
  """True if both outputs have the same host dtype and original dtype name."""
  return out_ref.dtype == out_cand.dtype and ref_dtype_name == cand_dtype_name


def _sqnr_applies(out_ref: np.ndarray, out_cand: np.ndarray) -> bool:
  """True if an output pair has SQNR: at least one side has float values.

  The output arrays decide this, not the run-level dtype, so an integer run
  with a float output (for example a dequantize kernel) still gets SQNR.

  Args:
    out_ref: The reference as a host array.
    out_cand: The candidate as a host array.

  Returns:
    True if the reference or the candidate has float values.
  """
  return _has_float_values(out_ref) or _has_float_values(out_cand)


def _is_discrete_array(arr: np.ndarray) -> bool:
  """True for bool and integer arrays, including ml_dtypes int2 and int4."""
  return arr.dtype == np.bool_ or ulp.is_integer_array(arr)


def _complex_parts(arr: np.ndarray) -> np.ndarray:
  """Returns `arr` as (real, imag) pairs along a new trailing axis of size 2.

  An integer or boolean array is first widened to float64, so that its pairs
  compare with the float pairs of a complex output.

  Args:
    arr: A complex, real float, integer or boolean array.

  Returns:
    The (real, imag) pairs of `arr`.
  """
  if not _has_float_values(arr):
    arr = arr.astype(np.float64)
  return np.stack([np.real(arr), np.imag(arr)], axis=-1)


def _sqnr_ulp_view(
    contract: str,
    canonical_dtype: str,
    is_discrete: bool,
    out_ref: np.ndarray,
    out_cand: np.ndarray,
    ref_dtype_name: str,
) -> tuple[str, bool] | None:
  """Returns how to measure the diagnostics of a float or complex output.

  The run dtype names the inputs. Under CONTRACT_SQNR, an integer or boolean
  run can return float outputs, and any run can return complex outputs. The
  NaN and Inf counts and the ULP figures of such an output then use the
  output's own float dtype, and complex values are read as (real, imag)
  pairs. The NaN and Inf counts of a complex output count each part, so
  complex(nan, nan) counts as 2. If `compute_ulp_distance` does not support
  the output dtype (for example float8_e8m0fnu or float8_e4m3fnuz), the ULP
  figures are in float32 units, which hold every such value exactly. The NaN
  and Inf scan still reads the output values. A float run whose dtype
  `compute_ulp_distance` does not support (for example float8_e8m0fnu) also
  uses the output dtype and the same float32 rule. Under the other contracts,
  a complex output is also read as (real, imag) pairs, with the same dtype
  rule, so that the ULP gates compare both parts. An integer or boolean output
  next to a complex output is split too, with a zero imaginary part, and the
  ULP figures use the part dtype of the complex output. The real float outputs
  of a run whose float dtype has ULP support keep the run dtype, and so do all
  real outputs under the other contracts.

  Args:
    contract: The comparison contract of the output.
    canonical_dtype: The canonical run dtype.
    is_discrete: True if the run dtype or the candidate output is discrete.
    out_ref: The reference as a host array.
    out_cand: The candidate as a host array.
    ref_dtype_name: The original dtype name of the reference.

  Returns:
    None if the run dtype applies. Otherwise (ulp_dtype, split): the dtype
    in whose units the ULP figures are measured, and True if complex values
    are split into (real, imag) pairs.
  """
  split = np.iscomplexobj(out_ref) or np.iscomplexobj(out_cand)
  if contract != CONTRACT_SQNR and not split:
    return None

  def has_values(arr: np.ndarray) -> bool:
    # Next to a complex output, an integer or boolean output is split too, so
    # that the ULP figures and the NaN and Inf scan see the imaginary part.
    return _has_float_values(arr) or (split and _is_discrete_array(arr))

  if not (has_values(out_ref) and has_values(out_cand)):
    return None
  # True for every run dtype outside _ULP_FLOAT_DTYPES: integer, bool, complex,
  # and float formats that compute_ulp_distance does not support.
  unsupported_run = canonical_dtype not in _ULP_FLOAT_DTYPES
  if not (is_discrete or split or unsupported_run):
    return None
  if not (is_discrete or unsupported_run):
    ulp_dtype = canonical_dtype
  elif np.iscomplexobj(out_ref):
    # np.finfo gives the dtype of one part of a complex dtype.
    ulp_dtype = str(np.finfo(out_ref.dtype).dtype)
  elif not _is_float_array(out_ref) and np.iscomplexobj(out_cand):
    ulp_dtype = str(np.finfo(out_cand.dtype).dtype)
  else:
    ulp_dtype = ref_dtype_name
  if resolve_canonical_dtype(ulp_dtype) not in _ULP_FLOAT_DTYPES:
    ulp_dtype = "float32"
  return ulp_dtype, split


def _byte_float_steps(
    actual: np.ndarray, expected: np.ndarray, dtype: np.dtype
) -> np.ndarray:
  """Counts the representable steps between two arrays in a one-byte float.

  `compute_ulp_distance` has no bit layout for float8_e4m3fnuz,
  float8_e8m0fnu, float6_e2m3fn and the other one-byte ml_dtypes floats. A
  one-byte format has at most 256 codes, so this ranks each value among the
  sorted finite values of the format instead. Both arrays are first rounded to
  `dtype`.

  As in `compute_ulp_distance`, an element whose two values are both below
  `ulp.NEAR_ZERO_FRACTION` of the largest finite magnitude in `expected` is
  measured in units of eps at that magnitude, at least 1 and never more than
  its step count. An element that is non-finite on one side only, or that
  becomes non-finite when rounded to `dtype`, counts as the number of finite
  values in the format. Two non-finite values with the same sign, or both NaN
  before rounding, count as 0 steps. Formats with one NaN and no infinity
  (fnuz) round overflow of both signs to that NaN, so the sign check uses the
  values before rounding. float8_e8m0fnu has no zero and no negative values,
  so they round to NaN. The check uses np.sign, so zero, negative values and
  positive overflow stay different. If an input is already in `dtype`, its NaN
  has no sign before rounding, so two values that both round to NaN count as
  0 steps.

  Args:
    actual: The first array.
    expected: The second array.
    dtype: A one-byte float dtype.

  Returns:
    An int64 array of step counts, shaped like the inputs.
  """
  codes = np.arange(256, dtype=np.uint8).view(dtype).astype(np.float64)
  grid = np.unique(codes[np.isfinite(codes)])
  act_wide = np.asarray(actual).astype(np.float64)
  exp_wide = np.asarray(expected).astype(np.float64)
  # Overflow to NaN or inf is expected here, so do not warn about it.
  with np.errstate(over="ignore", invalid="ignore"):
    act = act_wide.astype(dtype).astype(np.float64)
    exp = exp_wide.astype(dtype).astype(np.float64)
  # A NaN can round to a finite value (float6 and float4 give -0.0), and a
  # finite value can round to NaN (fnuz overflow), so check both forms.
  act_finite = np.isfinite(act_wide) & np.isfinite(act)
  exp_finite = np.isfinite(exp_wide) & np.isfinite(exp)
  finite = act_finite & exp_finite
  steps = np.abs(
      np.searchsorted(grid, np.where(finite, act, 0.0))
      - np.searchsorted(grid, np.where(finite, exp, 0.0))
  )
  scale = ulp.reference_scale(np.where(exp_finite, exp, 0.0))
  # Round the floor to `dtype`, as `compute_ulp_distance` compares indices.
  floor = float(
      np.asarray(ulp.NEAR_ZERO_FRACTION * scale)
      .astype(dtype)
      .astype(np.float64)
  )
  near_zero = (
      finite & (steps > 0) & (np.abs(act) < floor) & (np.abs(exp) < floor)
  )
  if scale > 0.0 and near_zero.any():
    eps = float(ml_dtypes.finfo(dtype).eps)
    # Only the near-zero elements are finite here, so `act - exp` cannot see
    # inf - inf.
    scaled = np.maximum(
        np.ceil(np.abs(act[near_zero] - exp[near_zero]) / (eps * scale)), 1.0
    ).astype(np.int64)
    steps = np.array(steps, dtype=np.int64)
    steps[near_zero] = np.minimum(steps[near_zero], scaled)
  both_non_finite = ~act_finite & ~exp_finite
  same_non_finite = both_non_finite & (
      (np.isnan(act_wide) & np.isnan(exp_wide))
      | (
          ~np.isnan(act_wide)
          & ~np.isnan(exp_wide)
          & (np.sign(act_wide) == np.sign(exp_wide))
      )
  )
  if np.asarray(actual).dtype == dtype or np.asarray(expected).dtype == dtype:
    same_non_finite |= both_non_finite & np.isnan(act) & np.isnan(exp)
  return np.where(
      finite, steps, np.where(same_non_finite, 0, grid.size)
  ).astype(np.int64)


def _one_byte_float_dtype(dtype_str: str) -> np.dtype | None:
  """Returns the dtype of a one-byte float format name, or None."""
  name = resolve_canonical_dtype(dtype_str)
  try:
    dtype = np.dtype(getattr(ml_dtypes, name, None) or name)
  except TypeError:
    return None
  if dtype.itemsize != 1 or not _is_float_array(np.empty(0, dtype)):
    return None
  return dtype


def _baseline_probe_ulp(
    reference: np.ndarray, oracle: np.ndarray, dtype_str: str
) -> tuple[int, str]:
  """Returns the worst ULP distance of the reference from a float64 oracle.

  The zero-ULP baseline probe measures in units of the run dtype. A one-byte
  float run dtype that `compute_ulp_distance` does not support (for example
  float8_e4m3fnuz) is measured in its own steps by `_byte_float_steps`. For any
  other unsupported run dtype, the probe uses the dtype of the reference output
  in the same way.

  Args:
    reference: The output of the reference on the run-dtype inputs.
    oracle: The float64 output of the reference on float64 inputs.
    dtype_str: The run dtype name.

  Returns:
    (max_ulp, unit_dtype): the worst ULP distance, and the dtype in whose
    units it is measured.

  Raises:
    ValueError: If no supported unit exists for the run dtype or the reference
      dtype.
  """
  ref_dtype = str(reference.dtype)
  for unit_dtype in (dtype_str, ref_dtype):
    if resolve_canonical_dtype(unit_dtype) in _ULP_FLOAT_DTYPES:
      distance = compute_ulp_distance(reference, oracle, dtype_str=unit_dtype)
      return int(np.max(distance, initial=0)), unit_dtype
    byte_dtype = _one_byte_float_dtype(unit_dtype)
    if byte_dtype is not None:
      steps = _byte_float_steps(reference, oracle, byte_dtype)
      return int(np.max(steps, initial=0)), str(byte_dtype)
  raise ValueError(
      f"No ULP unit for run dtype '{dtype_str}' with reference output"
      f" dtype '{ref_dtype}'."
  )


def _effective_sqnr_config(
    config: sqnr.SqnrConfig | None, contract: str
) -> sqnr.SqnrConfig:
  """Returns the SQNR policy that one output uses under `contract`.

  An explicit config is used as given. Without one, CONTRACT_SQNR runs the
  strict checks, and every other contract gets a report-only SQNR with the
  global and oracle metrics only, so that the report stays cheap on large
  outputs.

  Args:
    config: The caller's SQNR policy, or None.
    contract: The comparison contract of the output.
  """
  if config is not None:
    return config
  if contract == CONTRACT_SQNR:
    return sqnr.SqnrConfig()
  return sqnr.SqnrConfig(strict=False)


def _precision_spec(
    ref_dtype_name: str, cand_dtype_name: str
) -> sqnr.PrecisionSpec:
  """Returns the PrecisionSpec of an output from its dtypes.

  The candidate dtype sets the output rounding source of an AUTO threshold,
  because the candidate is the side whose rounding noise is measured. The
  inputs are not rounding sources here: the reference gets the same inputs.

  Args:
    ref_dtype_name: The reference's original dtype name.
    cand_dtype_name: The candidate's original dtype name.

  Raises:
    TypeError: If a dtype is not valid.
  """
  return sqnr.precision_from_dtypes(
      reference_dtype=ref_dtype_name, candidate_dtype=cand_dtype_name
  )


def _restore_narrow_dtype(arr: np.ndarray, dtype_name: str) -> np.ndarray:
  """Returns `arr` in its original float dtype if `as_host_array` widened it.

  `rel_l2.as_host_array` widens PyTorch bfloat16 and float8 tensors to float32.
  The SQNR checks read the rounding resolution from the array dtype, so they
  need the original dtype. The cast back is exact, because every value came
  from that dtype. Arrays that were not widened are returned unchanged.

  Args:
    arr: A host array from `rel_l2.as_host_array`.
    dtype_name: The original dtype name that `as_host_array` returned.
  """
  if str(arr.dtype) == dtype_name or not _has_float_values(arr):
    return arr
  try:
    dtype = np.dtype(dtype_name)
    ml_dtypes.finfo(dtype)
  except (TypeError, ValueError):
    return arr
  return arr.astype(dtype)


def _sqnr_report(
    out_ref: np.ndarray,
    out_cand: np.ndarray,
    ref_dtype_name: str,
    cand_dtype_name: str,
    *,
    contract: str,
    oracle: np.ndarray | None,
    config: sqnr.SqnrConfig | None,
    path: str,
    input_views: collections.abc.Sequence[collections.abc.Sequence[Any]] = (),
) -> dict[str, Any] | None:
  """Returns the SQNR report of one output as a dict, or None if discrete.

  The result is None only when both outputs have the same dtype and that dtype
  is discrete (integer or boolean). The output arrays decide this, not the
  run-level dtype, so a float output of an integer run still gets a report. A
  dtype mismatch goes through `sqnr.audit_leaf`, which reports
  `sqnr.STATUS_DTYPE_MISMATCH`.

  This function does not raise. An error in the SQNR computation gives a
  report with status `sqnr.STATUS_ERROR` and `passed` False. Only
  CONTRACT_SQNR gates on that report, so the error does not change the verdict
  of the other contracts.

  The report gets no absolute tolerance. A finite reference that is all zero
  thus passes only a candidate that is zero there. The report-only `atol` of
  `validate_kernels` does not change this verdict.

  Args:
    out_ref: The reference as a host array.
    out_cand: The candidate as a host array, with the reference shape.
    ref_dtype_name: The reference's original dtype name.
    cand_dtype_name: The candidate's original dtype name.
    contract: The comparison contract of the output. See
      `_effective_sqnr_config`.
    oracle: The oracle output, when an oracle ran.
    config: The caller's SQNR policy, or None for the contract default.
    path: Output leaf name for messages.
    input_views: Kernel inputs for the input-delta check of a strict config, as
      `_sqnr_input_views` returns them. Empty skips that check.
  """
  if _same_dtype(
      out_ref, out_cand, ref_dtype_name, cand_dtype_name
  ) and not _sqnr_applies(out_ref, out_cand):
    return None
  config = _effective_sqnr_config(config, contract)
  try:
    report = sqnr.audit_leaf(
        [(
            _restore_narrow_dtype(out_ref, ref_dtype_name),
            _restore_narrow_dtype(out_cand, cand_dtype_name),
        )],
        config=config,
        precision=_precision_spec(ref_dtype_name, cand_dtype_name),
        input_views=input_views,
        oracle_pairs=None if oracle is None else [oracle],
        path=path,
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.exception("SQNR report failed for output %r.", path or "output")
    report = sqnr.SqnrLeafReport(
        path=path,
        dtype=ref_dtype_name,
        status=sqnr.STATUS_ERROR,
        passed=False,
        threshold_db=None,
        threshold_source="",
        gate_math=config.gate_math,
        failed_reasons=(
            f"{path or 'output'}: sqnr error: {type(e).__name__}: {e}",
        ),
    )
  return report.to_dict()


def _sqnr_passed(
    report: dict[str, Any] | None,
    out_cand: np.ndarray,
    out_ref: np.ndarray,
) -> bool:
  """Returns the CONTRACT_SQNR verdict: the SQNR report, or exact equality.

  Without a report, the candidate must have the reference dtype and equal
  values. `np.array_equal` alone converts dtypes, so int32 [0, 1] would equal
  float32 [0.0, 1.0].

  Args:
    report: The SQNR report of the output, or None for a discrete output.
    out_cand: The candidate as a host array.
    out_ref: The reference as a host array.
  """
  if report is None:
    return bool(
        out_cand.dtype == out_ref.dtype and np.array_equal(out_cand, out_ref)
    )
  return bool(report["passed"])


def _compare_row_rel_l2_leaf(
    actual: Any,
    expected: Any,
    act_np: np.ndarray,
    exp_np: np.ndarray,
    row_l2_gate: tuple[float, float, float],
) -> rel_l2.RowRelL2Comparison:
  """Returns the CONTRACT_ROW_REL_L2 verdict of one output.

  A float output passes on relative L2 error alone. An integer or boolean
  output must also equal the reference, as under CONTRACT_SQNR: a small
  relative L2 error does not make a wrong index or a flipped mask correct.
  `compare_row_rel_l2` already fails a dtype mismatch.

  Args:
    actual: The candidate output as returned by the kernel. Its dtype name
      decides the dtype check, so a PyTorch bfloat16 tensor stays bfloat16.
    expected: The reference output as returned by the kernel.
    act_np: `actual` as a host array.
    exp_np: `expected` as a host array.
    row_l2_gate: (rel_l2_tol, row_factor, row_norm_floor).
  """
  tol, factor, floor = row_l2_gate
  comparison = rel_l2.compare_row_rel_l2(
      actual, expected, tol=tol, row_factor=factor, row_norm_floor=floor
  )
  discrete = _is_discrete_array(act_np) or _is_discrete_array(exp_np)
  if not comparison.passed or not discrete:
    return comparison
  mismatches = int(np.count_nonzero(act_np != exp_np))
  if not mismatches:
    return comparison
  return dataclasses.replace(
      comparison,
      passed=False,
      reason=rel_l2.REASON_DISCRETE_MISMATCH,
      message=(
          "FAILED: discrete output differs from the reference in"
          f" {mismatches} of {exp_np.size} elements (relative L2 error"
          f" {comparison.rel_l2:.3e}); integer and boolean outputs must"
          " match exactly."
      ),
  )


class _SqnrInputs:
  """The kernel inputs of one batch call, copied to the host on demand.

  The SQNR input-delta check of every strict output leaf reads the inputs
  through one instance, so each input is copied to the host at most once per
  batch call, and not at all when no leaf is strict. Nested inputs (tuples,
  lists, dicts and registered pytree nodes) are flattened to their leaves.

  The conversion fails soft: an input that cannot be copied to the host (for
  example a deleted or donated JAX buffer, an array that spans devices this
  process cannot address, or a packed PyTorch dtype) is skipped, with one log
  message per batch call.
  """

  def __init__(
      self,
      args: collections.abc.Sequence[Any],
      kwargs: collections.abc.Mapping[str, Any],
  ):
    self._args = tuple(args)
    self._kwargs = dict(kwargs)
    self._leaves: list[Any] | None = None
    self._host: dict[int, np.ndarray | None] = {}
    self._logged = False

  def arrays(self, size: int) -> list[np.ndarray]:
    """Returns the host copies of the array inputs with `size` elements.

    Inputs with another element count are not copied.

    Args:
      size: The element count of the output leaf.
    """
    if self._leaves is None:
      try:
        flat = _flatten_output((self._args, self._kwargs))
      except (TypeError, ValueError) as e:
        # For example a dict input whose keys cannot be sorted.
        logging.warning("SQNR input-delta check skipped the inputs: %s", e)
        flat = []
      self._leaves = [leaf for _, leaf in flat]
    out = []
    for index, value in enumerate(self._leaves):
      if not (hasattr(value, "shape") and hasattr(value, "dtype")):
        continue
      if index not in self._host:
        try:
          if math.prod(tuple(value.shape)) != size:
            continue
          self._host[index], _ = rel_l2.as_host_array(value)
        except (TypeError, ValueError, RuntimeError) as e:
          self._host[index] = None
          if not self._logged:
            self._logged = True
            logging.warning(
                "SQNR input-delta check skipped input %d: %s: %s",
                index,
                type(e).__name__,
                e,
            )
      raw = self._host.get(index)
      if raw is not None and raw.size == size:
        out.append(raw)
    return out


def _sqnr_input_views(
    inputs: _SqnrInputs,
    out_ref: np.ndarray,
) -> list[list[np.ndarray]]:
  """Returns the kernel inputs as views for the SQNR input-delta check.

  The check catches a candidate that returns an input (or nearly so) when the
  reference adds a small update to it. Only array inputs with the element
  count and complexness of the output are kept. Boolean inputs, and integer
  inputs of a one-element output, are skipped. An input of another shape is
  given in its swapped (last two axes) and reshaped forms. `sqnr.audit_leaf`
  adds the transpose of a square same-shape view itself.

  Args:
    inputs: The kernel inputs of the batch call.
    out_ref: The reference output as a host array.

  Returns:
    One single-shard view per kept input form.
  """
  shape = out_ref.shape
  is_complex = np.iscomplexobj(out_ref)
  views: list[list[np.ndarray]] = []
  for raw in inputs.arrays(out_ref.size):
    if np.iscomplexobj(raw) != is_complex or raw.dtype == np.bool_:
      continue
    if raw.dtype.kind in "iu" and raw.size <= 1:
      continue
    if raw.shape == shape:
      views.append([raw])
      continue
    swapped = np.swapaxes(raw, -2, -1) if raw.ndim >= 2 else None
    if swapped is not None and swapped.shape == shape:
      views.append([swapped])
    reshaped = raw.reshape(shape)
    if (
        swapped is None
        or swapped.shape != shape
        or not np.array_equal(reshaped, swapped)
    ):
      views.append([reshaped])
  return views


def _execute_pytree_batch(
    batch: dict[str, Any],
    ref_leaves: list[tuple[str, Any]],
    cand_leaves: list[tuple[str, Any]],
    kernel_ref: collections.abc.Callable[..., Any],
    kernel_candidate: collections.abc.Callable[..., Any],
    kernel_oracle: collections.abc.Callable[..., Any] | str | None,
    contract: str,
    contract_by_leaf: collections.abc.Mapping[str, str],
    **gate_kwargs: Any,
) -> _BatchExecutionResult:
  """Validates every leaf of a pytree output and merges the results."""
  name = batch.get("name")
  ref_paths = [path for path, _ in ref_leaves]
  cand_paths = [path for path, _ in cand_leaves]
  if ref_paths != cand_paths:
    raise ValueError(
        f"Output structure mismatch in batch '{name}': candidate leaves"
        f" {cand_paths} != reference leaves {ref_paths}"
    )
  if not ref_paths:
    raise ValueError(f"Kernel returned no array leaves in batch '{name}'.")
  unknown = sorted(set(contract_by_leaf) - set(ref_paths))
  if unknown:
    raise ValueError(
        f"contract_by_leaf names unknown output leaves {unknown}. Available"
        f" leaves: {ref_paths}."
    )

  args = batch.get("args", (batch.get("tensor"),))
  kwargs = batch.get("kwargs", {})
  # One host copy of the inputs serves every strict leaf.
  sqnr_inputs = _SqnrInputs(args, kwargs)
  subs: list[_BatchExecutionResult] = []
  for index, (path, ref_leaf) in enumerate(ref_leaves):
    leaf_oracle = kernel_oracle
    if callable(kernel_oracle):
      leaf_oracle = _leaf_selector(kernel_oracle, index)
    sub = _execute_single_batch(
        batch=batch,
        kernel_ref=_leaf_selector(kernel_ref, index, args, kwargs, ref_leaf),
        kernel_candidate=_leaf_selector(
            kernel_candidate, index, args, kwargs, cand_leaves[index][1]
        ),
        kernel_oracle=leaf_oracle,
        contract=contract_by_leaf.get(path, contract),
        leaf_path=path,
        sqnr_inputs=sqnr_inputs,
        **gate_kwargs,
    )
    subs.append(sub)

  leaf_results = {
      path: dataclasses.replace(sub.batch_result, leaf_path=path)
      for path, sub in zip(ref_paths, subs)
  }
  worst_index = next(
      (i for i, sub in enumerate(subs) if not sub.passed),
      max(range(len(subs)), key=lambda i: subs[i].max_ulp),
  )
  passed = all(sub.passed for sub in subs)

  def worst_ratio(field: str) -> float | None:
    ratios = [getattr(r, field) for r in leaf_results.values()]
    return max((r for r in ratios if r is not None), default=None)

  batch_res = dataclasses.replace(
      leaf_results[ref_paths[worst_index]],
      passed=passed,
      leaf_results=leaf_results,
      tolerance_ratio=worst_ratio("tolerance_ratio"),
      oracle_tolerance_ratio=worst_ratio("oracle_tolerance_ratio"),
  )
  oracle_subs = [sub for sub in subs if sub.oracle_ran]
  return _BatchExecutionResult(
      batch_result=batch_res,
      max_ulp=max(sub.max_ulp for sub in subs),
      passed=passed,
      oracle_ran=bool(oracle_subs),
      oracle_checked=any(sub.oracle_checked for sub in subs),
      oracle_in_float64=all(sub.oracle_in_float64 for sub in oracle_subs),
      oracle_output_dtype=(
          oracle_subs[0].oracle_output_dtype if oracle_subs else ""
      ),
      ref_oracle_max_ulp=max(
          (sub.ref_oracle_max_ulp for sub in oracle_subs), default=0
      ),
      cand_oracle_max_ulp=max(
          (sub.cand_oracle_max_ulp for sub in oracle_subs), default=0
      ),
      ref_oracle_p99_9=max(
          (sub.ref_oracle_p99_9 for sub in oracle_subs), default=0.0
      ),
      cand_oracle_p99_9=max(
          (sub.cand_oracle_p99_9 for sub in oracle_subs), default=0.0
      ),
      ref_oracle_max_abs=max(
          (sub.ref_oracle_max_abs for sub in oracle_subs), default=0.0
      ),
      cand_oracle_max_abs=max(
          (sub.cand_oracle_max_abs for sub in oracle_subs), default=0.0
      ),
      narrow_warning=next(
          (sub.narrow_warning for sub in subs if sub.narrow_warning), None
      ),
  )


def _execute_single_batch(
    batch: dict[str, Any],
    kernel_ref: collections.abc.Callable[..., Any],
    kernel_candidate: collections.abc.Callable[..., Any],
    canonical_dtype: str,
    dtype_str: str,
    actual_max_allowed_ulp: int,
    p99_9_allowed_ulp: int,
    recommended_ulp: int,
    kernel_oracle: collections.abc.Callable[..., Any] | str | None = None,
    contract: str = CONTRACT_ULP,
    contract_by_leaf: collections.abc.Mapping[str, str] | None = None,
    user_tolerance: tuple[float, float] | None = None,
    row_l2_gate: tuple[float, float, float] | None = None,
    sqnr_config: sqnr.SqnrConfig | None = None,
    leaf_path: str = "",
    sqnr_inputs: _SqnrInputs | None = None,
) -> _BatchExecutionResult:
  """Executes and validates a single batch between reference and candidate.

  Args:
    batch: The test batch.
    kernel_ref: Reference implementation.
    kernel_candidate: Candidate implementation.
    canonical_dtype: Canonical name of `dtype_str`.
    dtype_str: Output dtype in whose units ULP figures are reported.
    actual_max_allowed_ulp: Per-element ULP gate.
    p99_9_allowed_ulp: 99.9th-percentile ULP gate.
    recommended_ulp: Recommended ULP contract for the dtype.
    kernel_oracle: Optional oracle callable or ORACLE_AUTO.
    contract: Verdict contract for this output.
    contract_by_leaf: Per-leaf contract overrides for pytree outputs.
    user_tolerance: Optional report-only (atol, rtol).
    row_l2_gate: (rel_l2_tol, row_factor, row_norm_floor), required when this
      output is gated by CONTRACT_ROW_REL_L2.
    sqnr_config: SQNR policy. None uses the contract default (see
      `_effective_sqnr_config`).
    leaf_path: Name of this output leaf in SQNR messages.
    sqnr_inputs: The host copies of the batch inputs, shared by the leaves of a
      pytree output. None makes one for this call.

  Returns:
    The batch verdict together with the oracle and output data that
    `validate_kernels` aggregates across batches.
  """
  args = batch.get("args", (batch.get("tensor"),))
  kwargs = batch.get("kwargs", {})

  raw_ref = kernel_ref(*args, **kwargs)
  raw_cand = kernel_candidate(*args, **kwargs)
  ref_leaves = _flatten_output(raw_ref)
  cand_leaves = _flatten_output(raw_cand)
  if _is_pytree_output(ref_leaves) or _is_pytree_output(cand_leaves):
    return _execute_pytree_batch(
        batch=batch,
        ref_leaves=ref_leaves,
        cand_leaves=cand_leaves,
        kernel_ref=kernel_ref,
        kernel_candidate=kernel_candidate,
        kernel_oracle=kernel_oracle,
        contract=contract,
        contract_by_leaf=contract_by_leaf or {},
        canonical_dtype=canonical_dtype,
        dtype_str=dtype_str,
        actual_max_allowed_ulp=actual_max_allowed_ulp,
        p99_9_allowed_ulp=p99_9_allowed_ulp,
        recommended_ulp=recommended_ulp,
        user_tolerance=user_tolerance,
        row_l2_gate=row_l2_gate,
        sqnr_config=sqnr_config,
    )

  # `as_host_array` also accepts PyTorch tensors on any device.
  out_ref, ref_dtype_name = rel_l2.as_host_array(raw_ref)
  out_cand, cand_dtype_name = rel_l2.as_host_array(raw_cand)

  if out_cand.shape != out_ref.shape:
    raise ValueError(
        f"Shape mismatch in batch '{batch.get('name')}': candidate shape "
        f"{out_cand.shape} != reference shape {out_ref.shape}"
    )

  bitwise_cmp = _compare_bitwise_host(
      out_cand, out_ref, cand_dtype_name, ref_dtype_name
  )

  is_discrete = (
      dtype_str == "bool"
      or dtype_str in _INTEGER_DTYPES
      or _is_discrete_array(out_cand)
  )
  # The NaN and Inf counts and the ULP figures read `diag_ref` and
  # `diag_cand` in units of `ulp_dtype`. These are the outputs and the run
  # dtype, except for complex outputs and the CONTRACT_SQNR outputs that
  # `_sqnr_ulp_view` describes. The oracle statistics still follow the run-level
  # `is_discrete`.
  ulp_view = _sqnr_ulp_view(
      contract, canonical_dtype, is_discrete, out_ref, out_cand, ref_dtype_name
  )
  ulp_dtype, split = ulp_view or (dtype_str, False)
  diag_ref = _complex_parts(out_ref) if split else out_ref
  diag_cand = _complex_parts(out_cand) if split else out_cand
  diag_discrete = is_discrete and ulp_view is None

  narrow_warning = None
  # Checks the output dtype, not the run dtype: an integer run can return
  # narrow float outputs too. `as_host_array` widens PyTorch bfloat16 and
  # float8 outputs to float32, so check the original dtype. Only the dtype is
  # read, so restore it on an empty array instead of a copy of the output.
  narrow_ref = _restore_narrow_dtype(
      np.empty(0, dtype=out_ref.dtype), ref_dtype_name
  )
  if _is_float_array(narrow_ref):
    try:
      ref_finfo = _get_finfo(narrow_ref.dtype)
      f32_eps = float(np.finfo(np.float32).eps)
      if hasattr(ref_finfo, "eps") and ref_finfo.eps > f32_eps:
        narrow_warning = (
            f"Output dtype {narrow_ref.dtype} is narrower than float32: defects"
            f" smaller than one output ULP ({ref_finfo.eps:.2%} relative) are"
            " destroyed by output quantization and cannot be detected. Re-run"
            " with the kernel emitting float32 to validate internal"
            " precision."
        )
    except (ValueError, TypeError) as e:
      logging.debug("finfo check for narrow dtype failed: %s", e)

  nan_count = 0
  inf_count = 0
  first_non_finite_index: tuple[int, ...] | None = None
  finite_max_ulp: int | None = None

  cand_cmp: np.ndarray | None = None
  ref_cmp: np.ndarray | None = None
  if not diag_discrete:
    # As in `validate_arrays`, float64 stays float64: a cast to float32 turns
    # finite values above about 3.4e38 into Inf.
    cand_cmp = _as_compare_float(diag_cand)
    ref_cmp = _as_compare_float(diag_ref)
    cand_nan = np.isnan(cand_cmp)
    ref_nan = np.isnan(ref_cmp)
    cand_inf = np.isinf(cand_cmp)
    ref_inf = np.isinf(ref_cmp)
    nan_count = int(np.sum(cand_nan | ref_nan))
    inf_count = int(np.sum(cand_inf | ref_inf))
    has_nan_or_inf = bool(nan_count > 0 or inf_count > 0)
    if has_nan_or_inf:
      non_finite_mask = cand_nan | ref_nan | cand_inf | ref_inf
      non_finite_coords = np.argwhere(non_finite_mask)
      if non_finite_coords.size > 0:
        first_non_finite_index = tuple(int(x) for x in non_finite_coords[0])
      finite_mask = ~non_finite_mask
      if np.any(finite_mask):
        finite_ulp_arr = compute_ulp_distance(
            diag_cand[finite_mask], diag_ref[finite_mask], ulp_dtype
        )
        finite_max_ulp = int(np.max(finite_ulp_arr))
  else:
    has_nan_or_inf = False

  oracle_ran = False
  out_oracle: np.ndarray | None = None
  oracle_in_float64 = True
  oracle_output_dtype = ""
  batch_ref_oracle_ulp = None
  batch_cand_oracle_ulp = None
  ref_oracle_max_ulp = 0
  cand_oracle_max_ulp = 0
  ref_oracle_p99_9 = 0.0
  cand_oracle_p99_9 = 0.0
  ref_oracle_max_abs = 0.0
  cand_oracle_max_abs = 0.0
  oracle_tolerance_ratio: float | None = None

  # The ULP and max-abs oracle statistics need finite outputs of a float run.
  # Under CONTRACT_SQNR, the oracle also runs for every output with float
  # values, because the SQNR oracle checks gate the verdict: they catch NaN or
  # Inf that the reference and candidate share but the oracle does not have,
  # and they judge float outputs of an integer run. Other contracts keep their
  # oracle calls as before.
  oracle_stats = not is_discrete and not has_nan_or_inf
  if kernel_oracle is not None and (
      oracle_stats
      or (contract == CONTRACT_SQNR and _sqnr_applies(out_ref, out_cand))
  ):
    try:
      if isinstance(kernel_oracle, str):
        oracle_args, oracle_kwargs = _promote_args_to_dtype(
            args, kwargs, np.float64
        )
        out_oracle = np.asarray(kernel_ref(*oracle_args, **oracle_kwargs))
      else:
        out_oracle = np.asarray(kernel_oracle(*args, **kwargs))
    except Exception as e:  # pylint: disable=broad-exception-caught
      if not _is_oom_error(e):
        raise
      cost_note = (
          "A high-precision oracle allocates far larger intermediates than"
          " the kernel it judges (a float64 attention oracle at B=4 H=64"
          " S=4096 D=128 needs 69.25 GiB against 31.24 GiB of v6e HBM)."
      )
      import_note = f"from {__package__} import chunk_callable"
      if isinstance(kernel_oracle, str):
        remedy = (
            f"'{kernel_oracle}' re-runs kernel_ref with its arguments"
            " promoted to float64, so there is no oracle callable to wrap."
            " Replace it with an explicit oracle passed through"
            f" chunk_callable ({import_note}), choosing the axis your"
            " operation is independent along, or validate at a smaller shape."
        )
      else:
        remedy = (
            f"Wrap the oracle with chunk_callable ({import_note}), choosing"
            " the axis your operation is independent along, or validate at a"
            " smaller shape."
        )
      raise RuntimeError(
          "Oracle ran out of device memory at this shape."
          f" {cost_note} {remedy} Original error: {e}"
      ) from e

    if out_oracle.shape != out_ref.shape:
      raise ValueError(
          f"Oracle shape mismatch in batch '{batch.get('name')}': oracle shape"
          f" {out_oracle.shape} != reference shape {out_ref.shape}"
      )

  if out_oracle is not None and oracle_stats:
    oracle_ran = True
    oracle_output_dtype = str(out_oracle.dtype)
    diag_oracle = _complex_parts(out_oracle) if split else out_oracle
    # Check the oracle output itself: `_complex_parts` widens an integer
    # oracle output to float64.
    if out_oracle.dtype not in (np.float64, np.complex128):
      oracle_in_float64 = False

    ref_oracle_arr = compute_ulp_distance(diag_ref, diag_oracle, ulp_dtype)
    cand_oracle_arr = compute_ulp_distance(diag_cand, diag_oracle, ulp_dtype)
    batch_ref_oracle_ulp = int(np.max(ref_oracle_arr))
    batch_cand_oracle_ulp = int(np.max(cand_oracle_arr))
    ref_oracle_max_ulp = batch_ref_oracle_ulp
    cand_oracle_max_ulp = batch_cand_oracle_ulp
    ref_oracle_p99_9 = float(np.percentile(ref_oracle_arr, 99.9))
    cand_oracle_p99_9 = float(np.percentile(cand_oracle_arr, 99.9))

    out_oracle_f64 = diag_oracle.astype(np.float64)
    out_ref_f64 = diag_ref.astype(np.float64)
    out_cand_f64 = diag_cand.astype(np.float64)
    ref_oracle_max_abs = float(np.max(np.abs(out_ref_f64 - out_oracle_f64)))
    cand_oracle_max_abs = float(np.max(np.abs(out_cand_f64 - out_oracle_f64)))
    if user_tolerance is not None:
      oracle_tolerance_ratio = _tolerance_ratio(
          diag_cand, diag_oracle, *user_tolerance
      )

  worst_offender: WorstOffender | None = None
  if has_nan_or_inf:
    max_ulp = 999999
    p99_9 = 999999.0
    mean_ulp = 999999.0
    hist = {"<=1_ulp": 0, "<=2_ulp": 0, ">2_ulp": diag_cand.size}
    allclose_passed = False
    passed = False
    context_obj = UlpContext(
        bit_identical=bitwise_cmp.equal,
        p50=float("nan"),
        p99_9=float("nan"),
        max_ulp=max_ulp,
        reliable=False,
        note="NaN or Inf detected in output.",
    )
    if first_non_finite_index is not None:
      ref_v = float(
          np.asarray(diag_ref, dtype=np.float64)[first_non_finite_index]
      )
      cand_v = float(
          np.asarray(diag_cand, dtype=np.float64)[first_non_finite_index]
      )
      non_finite_total = nan_count + inf_count
      worst_offender = WorstOffender(
          max_ulp_index=first_non_finite_index,
          ref_value=ref_v,
          cand_value=cand_v,
          abs_diff=float("nan"),
          rel_diff=float("nan"),
          mismatch_count=non_finite_total,
          mismatch_ratio=(
              float(non_finite_total) / float(diag_cand.size)
              if diag_cand.size > 0
              else 0.0
          ),
      )
  else:
    ulp_arr = compute_ulp_distance(diag_cand, diag_ref, ulp_dtype)
    max_ulp = int(np.max(ulp_arr))
    finite_max_ulp = max_ulp
    p99_9 = float(np.percentile(ulp_arr, 99.9))
    mean_ulp = float(np.mean(ulp_arr))
    p50 = float(np.percentile(ulp_arr, 50.0))
    bit_identical = bitwise_cmp.equal
    hist = {
        "<=1_ulp": int(np.sum(ulp_arr <= 1)),
        "<=2_ulp": int(np.sum(ulp_arr <= 2)),
        ">2_ulp": int(np.sum(ulp_arr > 2)),
    }
    effective_max_ulp = actual_max_allowed_ulp
    effective_p99_9 = (
        0.0 if diag_discrete and p99_9_allowed_ulp == 1 else p99_9_allowed_ulp
    )
    ulp_passed = bool(max_ulp <= effective_max_ulp and p99_9 <= effective_p99_9)

    if diag_discrete:
      allclose_passed = bool(np.array_equal(out_cand, out_ref))
    else:
      tol_dtype = (
          canonical_dtype
          if ulp_view is None
          else resolve_canonical_dtype(ulp_dtype)
      )
      dtype_eps, atol_val = _DTYPE_TOLERANCES.get(tol_dtype, (1e-3, 1e-5))
      rtol_val = actual_max_allowed_ulp * dtype_eps
      assert cand_cmp is not None and ref_cmp is not None
      allclose_passed = bool(
          np.allclose(cand_cmp, ref_cmp, rtol=rtol_val, atol=atol_val)
      )

    if diag_cand.size > 0:
      flat_max_idx = int(np.argmax(ulp_arr))
      max_idx = tuple(
          int(x) for x in np.unravel_index(flat_max_idx, ulp_arr.shape)
      )
      ref_v = float(np.asarray(diag_ref, dtype=np.float64)[max_idx])
      cand_v = float(np.asarray(diag_cand, dtype=np.float64)[max_idx])
      abs_d = abs(cand_v - ref_v)
      rel_d = abs_d / (abs(ref_v) + 1e-12)
      mismatch_cnt = int(np.sum(ulp_arr > effective_max_ulp))
      worst_offender = WorstOffender(
          max_ulp_index=max_idx,
          ref_value=ref_v,
          cand_value=cand_v,
          abs_diff=abs_d,
          rel_diff=rel_d,
          mismatch_count=mismatch_cnt,
          mismatch_ratio=float(mismatch_cnt) / float(diag_cand.size),
      )

    passed = bool(ulp_passed and allclose_passed)
    batch_regime = batch.get("regime", "")
    reliable = True
    context_note = None
    if (
        batch_regime in ("boundary", "cancellation")
        and max_ulp > recommended_ulp
    ):
      reliable = False
      context_note = (
          "Ill-conditioned regime: subnormal cancellation or dynamic range"
          " boundaries can saturate ULP without mathematical defect."
      )
    elif not ulp_passed and p99_9 <= effective_p99_9 and allclose_passed:
      context_note = (
          "NEAR_ZERO_MAX_ULP_OUTLIER: max_ulp exceeded threshold on"
          " tail/near-zero elements while p99.9 ULP and relative error"
          " (allclose) passed. Inspect mean_ulp_distance and"
          " p99_9_ulp_distance for reduction reorderings."
      )
    elif ulp_passed and not allclose_passed:
      context_note = "Failed allclose dual gate check at rtol=k*eps."

    if narrow_warning:
      if context_note:
        context_note = f"{context_note} {narrow_warning}"
      else:
        context_note = narrow_warning

    context_obj = UlpContext(
        bit_identical=bit_identical,
        p50=p50,
        p99_9=p99_9,
        max_ulp=max_ulp,
        reliable=reliable,
        note=context_note,
    )

  row_cmp = None
  if contract == CONTRACT_ROW_REL_L2:
    if row_l2_gate is None:
      raise ValueError(f"Contract {CONTRACT_ROW_REL_L2!r} needs rel_l2_tol.")
    row_cmp = _compare_row_rel_l2_leaf(
        raw_cand, raw_ref, out_cand, out_ref, row_l2_gate
    )
    passed = row_cmp.passed

  # Only the strict checks read input views, so a report-only SQNR does not
  # convert the inputs. An output without float values has no input-delta
  # check. The output arrays decide this, not the run-level dtype.
  strict_sqnr = (
      _sqnr_applies(out_ref, out_cand)
      and _effective_sqnr_config(sqnr_config, contract).strict
  )
  sqnr_report = _sqnr_report(
      out_ref,
      out_cand,
      ref_dtype_name,
      cand_dtype_name,
      contract=contract,
      oracle=out_oracle,
      config=sqnr_config,
      path=leaf_path,
      input_views=(
          _sqnr_input_views(sqnr_inputs or _SqnrInputs(args, kwargs), out_ref)
          if strict_sqnr
          else ()
      ),
  )
  if contract == CONTRACT_SQNR:
    passed = _sqnr_passed(sqnr_report, out_cand, out_ref)

  if contract == CONTRACT_BITWISE:
    passed = bitwise_cmp.equal
    if bitwise_cmp.equal and has_nan_or_inf:
      # Identical bits are zero distance by definition, including NaN and Inf
      # positions that ULP statistics cannot measure.
      max_ulp = 0
      p99_9 = 0.0
      mean_ulp = 0.0
      hist = {"<=1_ulp": diag_cand.size, "<=2_ulp": diag_cand.size, ">2_ulp": 0}

  batch_res = BatchValidationResult(
      batch_name=batch["name"],
      regime=batch.get("regime", "unknown"),
      max_ulp_distance=max_ulp,
      p99_9_ulp_distance=p99_9,
      mean_ulp_distance=mean_ulp,
      ulp_histogram=hist,
      has_nan_or_inf=has_nan_or_inf,
      passed=passed,
      reference_ulp_from_oracle=batch_ref_oracle_ulp,
      candidate_ulp_from_oracle=batch_cand_oracle_ulp,
      ulp_context=context_obj,
      allclose_passed=allclose_passed,
      nan_count=nan_count,
      inf_count=inf_count,
      first_non_finite_index=first_non_finite_index,
      finite_max_ulp=finite_max_ulp,
      worst_offender=worst_offender,
      bitwise=bitwise_cmp,
      tolerance_ratio=(
          _tolerance_ratio(diag_cand, diag_ref, *user_tolerance)
          if user_tolerance is not None
          else None
      ),
      oracle_tolerance_ratio=oracle_tolerance_ratio,
      row_rel_l2=row_cmp,
      sqnr=sqnr_report,
  )

  return _BatchExecutionResult(
      batch_result=batch_res,
      max_ulp=max_ulp,
      passed=passed,
      oracle_ran=oracle_ran,
      oracle_checked=out_oracle is not None
      and (oracle_ran or not isinstance(kernel_oracle, str)),
      oracle_in_float64=oracle_in_float64,
      oracle_output_dtype=oracle_output_dtype,
      ref_oracle_max_ulp=ref_oracle_max_ulp,
      cand_oracle_max_ulp=cand_oracle_max_ulp,
      ref_oracle_p99_9=ref_oracle_p99_9,
      cand_oracle_p99_9=cand_oracle_p99_9,
      ref_oracle_max_abs=ref_oracle_max_abs,
      cand_oracle_max_abs=cand_oracle_max_abs,
      narrow_warning=narrow_warning,
  )


class _ValidationAccumulator:
  """Accumulates execution metrics across multiple validation batches."""

  def __init__(self) -> None:
    self.overall_max_ulp: int = 0
    self.failed_batches: int = 0
    self.oracle_ran: bool = False
    self.oracle_checked: bool = False
    self.oracle_in_float64: bool = True
    self.oracle_output_dtype: str = "float64"
    self.oracle_ref_max_ulp: int = 0
    self.oracle_cand_max_ulp: int = 0
    self.oracle_ref_p99_9: float = 0.0
    self.oracle_cand_p99_9: float = 0.0
    self.oracle_ref_max_abs: float = 0.0
    self.oracle_cand_max_abs: float = 0.0
    self.narrow_warning: str | None = None

  def update(self, res: _BatchExecutionResult) -> None:
    """Updates running statistics with result from a single batch."""
    self.overall_max_ulp = max(self.overall_max_ulp, res.max_ulp)
    if not res.passed:
      self.failed_batches += 1
    if res.oracle_checked:
      self.oracle_checked = True
    if res.oracle_ran:
      self.oracle_ran = True
      if not res.oracle_in_float64:
        self.oracle_in_float64 = False
      self.oracle_output_dtype = res.oracle_output_dtype
      self.oracle_ref_max_ulp = max(
          self.oracle_ref_max_ulp, res.ref_oracle_max_ulp
      )
      self.oracle_cand_max_ulp = max(
          self.oracle_cand_max_ulp, res.cand_oracle_max_ulp
      )
      self.oracle_ref_p99_9 = max(self.oracle_ref_p99_9, res.ref_oracle_p99_9)
      self.oracle_cand_p99_9 = max(
          self.oracle_cand_p99_9, res.cand_oracle_p99_9
      )
      self.oracle_ref_max_abs = max(
          self.oracle_ref_max_abs, res.ref_oracle_max_abs
      )
      self.oracle_cand_max_abs = max(
          self.oracle_cand_max_abs, res.cand_oracle_max_abs
      )
    if res.narrow_warning and self.narrow_warning is None:
      self.narrow_warning = res.narrow_warning


def _dump_failing_batches(
    failing_batches: collections.abc.Sequence[
        tuple[dict[str, Any], BatchValidationResult]
    ],
    directory: str | os.PathLike[str],
    run_info: dict[str, Any],
) -> list[str]:
  """Saves each failing batch as a one-batch suite and returns the paths."""
  dir_str = os.fspath(directory)
  os.makedirs(dir_str, exist_ok=True)
  leaf_contracts = run_info.get("contract_by_leaf")
  if leaf_contracts is not None:
    run_info = dict(run_info, contract_by_leaf=dict(leaf_contracts))
  paths = []
  for ordinal, (batch, result) in enumerate(failing_batches):
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", result.batch_name)
    path = os.path.join(dir_str, f"xparity_failure_{ordinal:03d}_{stem}.npz")
    failure = {
        "batch_name": result.batch_name,
        "regime": result.regime,
        "max_ulp": result.max_ulp_distance,
        "leaf_path": result.leaf_path,
    }
    numerical_generator.save_test_suite(
        [batch], path, extra_metadata=dict(run_info, failure=failure)
    )
    paths.append(path)
  return paths


@dataclasses.dataclass(frozen=True)
class _RowRelL2Check:
  batch_name: str
  leaf_path: str | None
  comparison: rel_l2.RowRelL2Comparison


def _summarize_row_rel_l2(
    batch_results: collections.abc.Sequence[BatchValidationResult],
    row_l2_gate: tuple[float, float, float],
) -> dict[str, Any]:
  """Returns the worst relative L2 figures across batches and output leaves."""
  checks: list[_RowRelL2Check] = []
  for batch in batch_results:
    leaves = batch.leaf_results.values() if batch.leaf_results else [batch]
    for leaf in leaves:
      if leaf.row_rel_l2 is not None:
        checks.append(
            _RowRelL2Check(batch.batch_name, leaf.leaf_path, leaf.row_rel_l2)
        )
  tol, factor, floor = row_l2_gate
  summary: dict[str, Any] = {
      "rel_l2_tol": tol,
      "row_factor": factor,
      "row_norm_floor": floor,
      "checks": len(checks),
      "failed_checks": sum(
          1 for check in checks if not check.comparison.passed
      ),
  }
  finite = [
      check
      for check in checks
      if np.isfinite(check.comparison.worst_row_rel_l2)
  ]
  if finite:
    worst = max(finite, key=lambda check: check.comparison.worst_row_rel_l2)
    summary.update(
        max_rel_l2=max(check.comparison.rel_l2 for check in finite),
        max_row_rel_l2=worst.comparison.worst_row_rel_l2,
        worst_row_batch=worst.batch_name,
        worst_row_leaf=worst.leaf_path,
        worst_row_index=list(worst.comparison.worst_row_index),
    )
  return summary


def leaf_contract(
    contract: str | None,
    contract_by_leaf: collections.abc.Mapping[str, str] | None,
    leaf_path: str | None,
) -> str | None:
  """Returns the effective contract of one output leaf.

  A leaf without an override, and an output that is not a pytree (leaf path
  None or ""), use the run contract.

  Args:
    contract: The comparison contract of the run.
    contract_by_leaf: Per-leaf contract overrides, or None.
    leaf_path: The leaf path of the output, or None for a plain array.
  """
  if not leaf_path:
    return contract
  return (contract_by_leaf or {}).get(leaf_path, contract)


def _summarize_sqnr(
    batch_results: collections.abc.Sequence[BatchValidationResult],
    config: sqnr.SqnrConfig,
    contract: str,
    contract_by_leaf: collections.abc.Mapping[str, str],
) -> dict[str, Any]:
  """Returns the worst SQNR figures across batches and output leaves.

  When an output uses CONTRACT_SQNR, only the leaves whose contract is
  CONTRACT_SQNR are merged, so the report-only SQNR of a leaf under another
  contract does not change the run-level SQNR verdict. Each leaf keeps its own
  `sqnr` report. When no output uses CONTRACT_SQNR, every report is merged.

  Args:
    batch_results: The batch results of the run.
    config: The SQNR policy of the run.
    contract: The comparison contract of the run.
    contract_by_leaf: Per-leaf contract overrides for pytree outputs.

  Returns:
    `sqnr.merge_reports` over the selected leaf reports, plus the config, the
    threshold of each leaf, the report and failure counts and the batch and
    leaf with the lowest `sqnr_db`. `threshold_db` and `threshold_source` are
    the threshold of that leaf. Empty when no selected output has a report.
  """
  sqnr_leaves_only = CONTRACT_SQNR in (contract, *contract_by_leaf.values())
  leaf_reports: list[tuple[str, str | None, dict[str, Any]]] = []
  for batch in batch_results:
    leaves = batch.leaf_results.values() if batch.leaf_results else [batch]
    for leaf in leaves:
      if leaf.sqnr is None:
        continue
      own_contract = leaf_contract(contract, contract_by_leaf, leaf.leaf_path)
      if sqnr_leaves_only and own_contract != CONTRACT_SQNR:
        continue
      leaf_reports.append((batch.batch_name, leaf.leaf_path, leaf.sqnr))
  if not leaf_reports:
    return {}
  summary = sqnr.merge_reports([report for _, _, report in leaf_reports])
  thresholds = sorted({
      (report["threshold_db"], report["threshold_source"])
      for _, _, report in leaf_reports
      if report.get("threshold_db") is not None
  })
  # `threshold_db` pairs with the worst `sqnr_db`, so both come from the same
  # leaf. Without a measured leaf that has a threshold, it is the highest
  # threshold.
  threshold = thresholds[-1] if thresholds else (None, None)
  measured = [
      entry for entry in leaf_reports if entry[2].get("sqnr_db") is not None
  ]
  if measured:
    worst_batch, worst_leaf, worst_report = min(
        measured, key=lambda entry: entry[2]["sqnr_db"]
    )
    summary.update(worst_sqnr_batch=worst_batch, worst_sqnr_leaf=worst_leaf)
    if worst_report.get("threshold_db") is not None:
      threshold = (
          worst_report["threshold_db"],
          worst_report["threshold_source"],
      )
  summary.update(
      config=dataclasses.asdict(config),
      gate_math=config.gate_math,
      threshold_db=threshold[0],
      threshold_source=threshold[1],
      thresholds=[
          {"threshold_db": db, "threshold_source": source}
          for db, source in thresholds
      ],
      reports=len(leaf_reports),
      failed_reports=sum(
          1 for _, _, report in leaf_reports if not report["passed"]
      ),
  )
  return summary


def _threshold_text(sqnr_summary: collections.abc.Mapping[str, Any]) -> str:
  """Returns the threshold of an SQNR summary for a summary message."""
  threshold_db = sqnr_summary.get("threshold_db")
  if threshold_db is None:
    return "n/a"
  return f"{threshold_db:.2f} dB ({sqnr_summary.get('threshold_source')})"


def _format_sqnr_summary(
    batch_results: collections.abc.Sequence[BatchValidationResult],
    sqnr_summary: collections.abc.Mapping[str, Any],
    config: sqnr.SqnrConfig,
    contract: str,
    contract_by_leaf: collections.abc.Mapping[str, str],
    *,
    failed_batches: int,
) -> str:
  """Returns the summary message of a run under CONTRACT_SQNR.

  Args:
    batch_results: The batch results of the run.
    sqnr_summary: The run-level SQNR summary from `_summarize_sqnr`.
    config: The SQNR policy of the run.
    contract: The comparison contract of the run.
    contract_by_leaf: Per-leaf contract overrides for pytree outputs.
    failed_batches: The number of failed batches. Zero means the run passed.
  """
  if failed_batches == 0:
    worst_db = sqnr_summary.get("sqnr_db")
    worst = f"{worst_db:.2f} dB" if worst_db is not None else "n/a"
    return (
        "PASSED: Candidate meets the SQNR contract across"
        f" {len(batch_results)} batches (worst sqnr_db {worst}, threshold"
        f" {_threshold_text(sqnr_summary)}, gate_math"
        f" {config.gate_math}) (contract: sqnr)."
    )
  first_bad = next(b for b in batch_results if not b.passed)
  leaf = f" output leaf {first_bad.leaf_path}," if first_bad.leaf_path else ""
  bad_contract = leaf_contract(contract, contract_by_leaf, first_bad.leaf_path)
  if bad_contract != CONTRACT_SQNR:
    # The report-only SQNR of a leaf under another contract does not explain
    # its failure.
    detail = f"failed its {bad_contract} contract."
  else:
    detail = _sqnr_failure_detail(first_bad)
  return (
      "FAILED: Candidate misses the SQNR contract in"
      f" {failed_batches}/{len(batch_results)} batches (contract:"
      f" sqnr). First failure: batch '{first_bad.batch_name}' (regime"
      f" '{first_bad.regime}'),{leaf} {detail}"
  )


def _sqnr_failure_detail(result: BatchValidationResult) -> str:
  """Returns why a failed output under CONTRACT_SQNR failed, for a summary."""
  reasons = (result.sqnr or {}).get("failed_reasons") or []
  if reasons:
    return "; ".join(str(r) for r in reasons[:3])
  if result.sqnr is None:
    return "discrete output differs from the reference."
  return f"SQNR status {result.sqnr.get('sqnr_status')}."


def _sqnr_leaf_failure_line(
    batch_results: collections.abc.Sequence[BatchValidationResult],
    contract: str,
    contract_by_leaf: collections.abc.Mapping[str, str],
) -> str | None:
  """Returns a summary line for the first failed CONTRACT_SQNR leaf.

  It serves a run under another contract. The summary of such a run uses the
  words of the run contract, so this line gives the SQNR reason of a leaf that
  `contract_by_leaf` moved to CONTRACT_SQNR.

  Args:
    batch_results: The batch results of the run.
    contract: The comparison contract of the run.
    contract_by_leaf: Per-leaf contract overrides for pytree outputs.

  Returns:
    A summary line, or None if no CONTRACT_SQNR leaf failed.
  """
  for batch in batch_results:
    if batch.passed or not batch.leaf_results:
      continue
    for leaf in batch.leaf_results.values():
      own_contract = leaf_contract(contract, contract_by_leaf, leaf.leaf_path)
      if leaf.passed or own_contract != CONTRACT_SQNR:
        continue
      return (
          f"SQNR failure: batch '{batch.batch_name}' (regime"
          f" '{batch.regime}'), output leaf {leaf.leaf_path} (contract:"
          f" sqnr): {_sqnr_failure_detail(leaf)}"
      )
  return None


def stored_sqnr_config(
    stored: collections.abc.Mapping[str, Any],
) -> sqnr.SqnrConfig:
  """Rebuilds the SQNR policy that a failure dump saved as a dict.

  A missing key takes the `sqnr.SqnrConfig` default, so a dump from an older
  version still loads. An unknown key is ignored.

  Args:
    stored: The `sqnr_config` entry of the dump metadata.

  Returns:
    The config.
  """
  known = {field.name for field in dataclasses.fields(sqnr.SqnrConfig)}
  return sqnr.SqnrConfig(**{k: v for k, v in stored.items() if k in known})


def replay_failure_dump(
    path: str | os.PathLike[str],
    kernel_ref: collections.abc.Callable[..., Any],
    kernel_candidate: collections.abc.Callable[..., Any],
    kernel_oracle: collections.abc.Callable[..., Any] | str | None = None,
    contract: str | None = None,
    as_jax_arrays: bool = False,
    rel_l2_tol: float | None = None,
    row_factor: float | None = None,
    row_norm_floor: float | None = None,
    sqnr_config: sqnr.SqnrConfig | None = None,
) -> KernelValidationReport:
  """Re-runs a batch saved by `validate_kernels(dump_failures_to=...)`.

  The saved inputs are used as they are, so the replay does not depend on the
  generator, the seed or the tier. Dtype, gates and per-leaf contracts come
  from the dump.

  Args:
    path: A `.npz` file listed in `KernelValidationReport.failure_dumps`.
    kernel_ref: Reference implementation.
    kernel_candidate: Candidate implementation, usually after a fix.
    kernel_oracle: Optional oracle, as in `validate_kernels`.
    contract: Overrides the contract stored in the dump.
    as_jax_arrays: If True, the inputs are passed as JAX arrays.
    rel_l2_tol: Overrides the stored CONTRACT_ROW_REL_L2 tolerance.
    row_factor: Overrides the stored per-row factor.
    row_norm_floor: Overrides the stored row-norm floor.
    sqnr_config: Overrides the stored SQNR policy. A dump without one uses the
      contract default, as in `validate_kernels`.

  Returns:
    A KernelValidationReport for the saved batch.
  """
  suite = numerical_generator.load_test_suite(path, as_jax_arrays=as_jax_arrays)
  info = numerical_generator.read_suite_metadata(path)
  if not suite or "dtype_str" not in info:
    raise ValueError(f"{os.fspath(path)} is not an Xparity failure dump.")
  shapes = [tuple(np.shape(arg)) for arg in suite[0]["args"]]

  def stored(override: float | None, key: str, default: Any) -> Any:
    if override is not None:
      return override
    value = info.get(key)
    return default if value is None else value

  if sqnr_config is None and info.get("sqnr_config"):
    sqnr_config = stored_sqnr_config(info["sqnr_config"])

  return validate_kernels(
      kernel_ref,
      kernel_candidate,
      shapes=shapes,
      dtype_str=info["dtype_str"],
      test_suite=suite,
      max_allowed_ulp=info["max_allowed_ulp"],
      p99_9_allowed_ulp=info["p99_9_allowed_ulp"],
      seed=info["seed"],
      kernel_oracle=kernel_oracle,
      contract=contract or info["contract"],
      contract_by_leaf=info.get("contract_by_leaf"),
      rel_l2_tol=stored(rel_l2_tol, "rel_l2_tol", None),
      row_factor=stored(row_factor, "row_factor", rel_l2.ROW_FACTOR),
      row_norm_floor=stored(
          row_norm_floor, "row_norm_floor", rel_l2.ROW_NORM_FLOOR
      ),
      sqnr_config=sqnr_config,
  )


def validate_kernels(
    kernel_ref: collections.abc.Callable[..., Any],
    kernel_candidate: collections.abc.Callable[..., Any],
    shapes: (
        collections.abc.Sequence[int]
        | collections.abc.Sequence[collections.abc.Sequence[int]]
    ),
    dtype_str: str = "bfloat16",
    test_suite: list[dict[str, Any]] | None = None,
    tier: str = "presubmit",
    max_allowed_ulp: int = 2,
    p99_9_allowed_ulp: int = 1,
    seed: int = 42,
    regimes: collections.abc.Sequence[str] | str | None = None,
    kernel_oracle: collections.abc.Callable[..., Any] | str | None = None,
    device_kind: str | None = None,
    contract: str = CONTRACT_ULP,
    contract_by_leaf: collections.abc.Mapping[str, str] | None = None,
    dump_failures_to: str | os.PathLike[str] | None = None,
    atol: float | None = None,
    rtol: float | None = None,
    rel_l2_tol: float | None = None,
    row_factor: float = rel_l2.ROW_FACTOR,
    row_norm_floor: float = rel_l2.ROW_NORM_FLOOR,
    sqnr_config: sqnr.SqnrConfig | None = None,
) -> KernelValidationReport:
  """Validates candidate kernel against reference implementation.

  Args:
    kernel_ref: Baseline implementation. NOTE: this is compared for *agreement*,
      not correctness -- see `kernel_oracle`.
    kernel_candidate: Optimized implementation under test.
    shapes: Shape or sequence of shapes for the generated test suite.
    dtype_str: Output dtype in whose units every ULP figure is reported.
    test_suite: Pre-generated suite; generated from `shapes` when omitted.
    tier: Suite size -- "fast_agent", "presubmit" or "deep_fuzzing". Also sets
      the default regime selection; see `regimes`.
    max_allowed_ulp: Per-element ULP gate, bounded by MAX_HARD_CEILING_ULP.
      Ignored for the verdict under CONTRACT_BITWISE.
    p99_9_allowed_ulp: 99.9th-percentile ULP gate. Ignored for the verdict under
      CONTRACT_BITWISE.
    seed: PRNG seed for suite generation.
    regimes: Optional sequence of regime names to filter batches. Pass 'all' to
      run the full suite. By default "presubmit" and "deep_fuzzing" run the full
      suite, and "fast_agent" runs 'normal' first and the other regimes only as
      triage after a failure. The full suite also runs under CONTRACT_BITWISE,
      with an oracle, for discrete dtypes and for an explicit `test_suite`. FP8
      dtypes run 'normal' only. The report's `coverage` lists the regimes that
      ran and those that did not.
    kernel_oracle: Optional high-precision reference used to report how far
      `kernel_ref` itself sits from an exact result. It populates `oracle_audit`
      for finite outputs of a float run. Under CONTRACT_ULP, CONTRACT_BITWISE
      and CONTRACT_ROW_REL_L2 it is report-only and never changes the verdict.
      Under CONTRACT_SQNR it gates the verdict: the SQNR rule measures the
      candidate against the oracle (see `sqnr.audit_leaf`), so a candidate far
      from the oracle, a reference below the floor against the oracle, or a NaN
      or Inf that the oracle does not have fails the output. Then
      `correctness_basis` is "AGREEMENT_AND_ORACLE". An explicit oracle callable
      also gives it for an integer run with float outputs or for NaN or Inf
      outputs, where `oracle_audit` stays None. ORACLE_AUTO does not give it in
      those cases. Two modes: * An explicit host float64 callable is independent
      of `kernel_ref` and catches every source of reference error, including
      accelerator default-precision truncation (TPU MXU bf16 passes, GPU TF32).
      * ORACLE_AUTO ("auto") re-runs `kernel_ref` with its floating-point
      arguments promoted to float64. It sees only the loss that the input dtype
      controls. Requires jax_enable_x64 for JAX references.
    device_kind: Device/backend identifier (e.g. "tpu", "gpu", "cpu").
      Auto-detected when omitted.
    contract: CONTRACT_ULP (default) gates on ULP distance and allclose.
      CONTRACT_BITWISE passes only when every output element of the candidate
      has the same bit pattern and dtype as the reference. Use it for refactors
      and reduction-order-controlled rewrites that must be exact.
      CONTRACT_ROW_REL_L2 ("row_rel_l2") passes when the whole-output relative
      L2 error is at most `rel_l2_tol` and every row (last dimension) is within
      `row_factor * rel_l2_tol`, rows being measured against max(row norm,
      `row_norm_floor` * mean row norm); NaN or Inf, or a dtype mismatch, fails.
      A discrete (integer or boolean) output must equal the reference, with the
      same dtype, as under CONTRACT_SQNR. Complex outputs use |z| norms, so both
      parts count. Use it for kernels whose arithmetic is intentionally lossy
      (FP8/FP4 dequantization, different accumulation order), where a few-ULP
      gate is too strict. ULP statistics are still reported but do not decide
      the verdict. CONTRACT_SQNR ("sqnr") passes when every floating-point
      output meets the SQNR floor of `sqnr_config` and, under a strict policy,
      the anti-cheat checks; see `sqnr_config`. A discrete output must equal the
      reference, with the same dtype. Use it for lossy kernels whose error is
      best stated as a noise ratio in dB. Under CONTRACT_SQNR, the NaN and Inf
      counts and the ULP figures of a float output of an integer or boolean run
      use the output dtype. If the ULP code does not support that dtype (for
      example float8_e8m0fnu), the ULP figures are in float32 units. Under every
      contract, complex outputs are read as (real, imag) pairs along a new
      trailing axis of size 2, so the ULP gates compare both parts and the
      diagnostic indexes have one more axis. The NaN and Inf counts of a complex
      output count each part, so complex(nan, nan) counts as 2.
    contract_by_leaf: For kernels that return a pytree, overrides `contract` for
      individual output leaves, keyed by JAX key path (for example `{"[1]":
      CONTRACT_ULP}` or `{"['lse']": CONTRACT_BITWISE}`). Every leaf is
      validated; leaves not named here use `contract`. Unknown paths raise
      ValueError listing the available leaves.
    dump_failures_to: Optional local directory. When set, the inputs of every
      failing batch are saved there as one `.npz` file per batch, together with
      the dtype, gates and contract of this run, and the paths are returned in
      `failure_dumps`. `replay_failure_dump` re-runs a saved batch exactly,
      without regenerating the suite.
    atol: Optional absolute tolerance of an existing test, for example the
      `atol` of an `assert_allclose` the kernel must keep passing. Report-only:
      with `rtol`, it fills `tolerance_headroom` with the worst |candidate -
      reference| / (atol + rtol * |reference|) per regime and never changes the
      verdict. Defaults to 0 when only `rtol` is set.
    rtol: Optional relative tolerance; see `atol`. Defaults to 0 when only
      `atol` is set.
    rel_l2_tol: Whole-output relative L2 tolerance for CONTRACT_ROW_REL_L2.
      Required when that contract is used for any output. Must be in (0, 1).
    row_factor: Per-row bound as a multiple of `rel_l2_tol`.
    row_norm_floor: Floor on each row's norm as a fraction of the mean row norm,
      so that near-zero rows do not inflate the per-row error.
    sqnr_config: SQNR policy (`sqnr.SqnrConfig`). None uses the defaults: an
      AUTO floor derived from the output dtype, plus the strict anti-cheat
      checks under CONTRACT_SQNR only. The other contracts then get the global
      and oracle metrics only (`strict=False`), which keeps the report cheap on
      large outputs. An explicit config is used as given under every contract.
      Every floating-point output gets an SQNR report in
      `BatchValidationResult.sqnr` and the run gets `sqnr_summary`. Only
      CONTRACT_SQNR gates on that report. An error in the SQNR computation gives
      a report with status `sqnr.STATUS_ERROR`, which fails CONTRACT_SQNR and
      does not change the verdict of the other contracts. When an oracle runs,
      the SQNR rule measures the candidate against the oracle (see
      `sqnr.audit_leaf`). Under a strict policy, the kernel inputs with the
      element count of an output go to the input-delta check of that output,
      which catches a candidate that returns an input.

  Returns:
    A KernelValidationReport. For pytree outputs each batch result carries
    per-leaf results in `leaf_results`.
  """
  _check_contract(contract)
  contract_by_leaf = dict(contract_by_leaf or {})
  for override in contract_by_leaf.values():
    _check_contract(override)
  # The recorded policy is strict when any output gates on SQNR.
  run_sqnr_config = _effective_sqnr_config(
      sqnr_config,
      CONTRACT_SQNR
      if CONTRACT_SQNR in (contract, *contract_by_leaf.values())
      else contract,
  )
  if isinstance(kernel_oracle, str) and kernel_oracle != ORACLE_AUTO:
    raise ValueError(
        f"Unknown kernel_oracle string '{kernel_oracle}'; expected"
        f" '{ORACLE_AUTO}' or a callable."
    )
  user_tolerance: tuple[float, float] | None = None
  if atol is not None or rtol is not None:
    user_tolerance = (float(atol or 0.0), float(rtol or 0.0))
    if not all(np.isfinite(t) and t >= 0 for t in user_tolerance):
      raise ValueError(
          f"atol and rtol must be finite and non-negative, got atol={atol},"
          f" rtol={rtol}."
      )
    if user_tolerance == (0.0, 0.0):
      raise ValueError("atol and rtol cannot both be 0; use CONTRACT_BITWISE.")
  uses_row_l2 = contract == CONTRACT_ROW_REL_L2 or any(
      override == CONTRACT_ROW_REL_L2 for override in contract_by_leaf.values()
  )
  row_l2_gate: tuple[float, float, float] | None = None
  if uses_row_l2:
    if rel_l2_tol is None:
      raise ValueError(
          f"Contract {CONTRACT_ROW_REL_L2!r} requires rel_l2_tol, the"
          " whole-output relative L2 tolerance (for example 2e-2)."
      )
    rel_l2.check_parameters(
        rel_l2_tol, row_factor=row_factor, row_norm_floor=row_norm_floor
    )
    row_l2_gate = (float(rel_l2_tol), float(row_factor), float(row_norm_floor))

  canonical_dtype = _resolve_canonical_dtype(dtype_str)
  recommended_ulp = RECOMMENDED_CONTRACT_ULP.get(canonical_dtype, 2)
  hard_ceiling = MAX_HARD_CEILING_ULP.get(canonical_dtype, 8)

  # If using the default floating-point tolerance (max_allowed_ulp=2) on a
  # dtype whose hard ceiling is lower (e.g. discrete integers/bool where
  # ceiling is 0), automatically adapt to the recommended contract.
  if max_allowed_ulp == 2 and hard_ceiling < 2:
    actual_max_allowed_ulp = recommended_ulp
  else:
    actual_max_allowed_ulp = max_allowed_ulp

  if actual_max_allowed_ulp > hard_ceiling:
    raise ValueError(
        f"Requested max_allowed_ulp={actual_max_allowed_ulp} exceeds immutable"
        f" safety ceiling ({hard_ceiling}) for dtype '{canonical_dtype}'."
    )

  is_relaxed = actual_max_allowed_ulp > recommended_ulp
  caution_msg = None
  if is_relaxed:
    caution_msg = (
        "⚠️ CAUTION: A relaxed tolerance threshold"
        f" (max_allowed_ulp={actual_max_allowed_ulp}) was configured. The"
        f" recommended contract is <= {recommended_ulp} ULP for"
        f" '{canonical_dtype}' to guarantee numerical correctness. Ensure this"
        " elevation is analytically justified (e.g. Split-K tree reordering)."
    )

  tolerance_audit = ToleranceAudit(
      recommended_contract_ulp=recommended_ulp,
      configured_max_ulp=actual_max_allowed_ulp,
      hard_safety_ceiling=hard_ceiling,
      is_relaxed_override=is_relaxed,
      caution_banner=caution_msg,
  )

  if test_suite is None:
    full_suite = numerical_generator.generate_test_suite(
        shapes, dtype_str=dtype_str, tier=tier, seed=seed
    )
  else:
    full_suite = test_suite

  run_triage_on_failure = False
  selection = "full_suite"
  if regimes is not None:
    selection = "requested"
    if regimes == "all" or regimes == ("all",) or regimes == ["all"]:
      batches_to_run = list(full_suite)
    else:
      allowed_regimes = {regimes} if isinstance(regimes, str) else set(regimes)
      batches_to_run = [
          b
          for b in full_suite
          if (
              b.get("regime") in allowed_regimes
              or b.get("name") in allowed_regimes
          )
      ]
      if not batches_to_run:
        available = sorted({
            str(b.get("regime")) for b in full_suite if b.get("regime")
        })
        raise ValueError(
            f"No test batches matched regimes {sorted(allowed_regimes)}."
            f" Available regimes for dtype '{canonical_dtype}': {available}."
            " Pass regimes='all' to run the full suite."
        )
  else:
    any_bitwise = contract == CONTRACT_BITWISE or any(
        c == CONTRACT_BITWISE for c in contract_by_leaf.values()
    )
    normal_batches = [
        b
        for b in full_suite
        if (b.get("regime") == "normal" or b.get("name") == "normal_batch_0")
    ]
    if test_suite is not None or any_bitwise:
      batches_to_run = list(full_suite)
    elif kernel_oracle is not None or _is_discrete_dtype(canonical_dtype):
      # Q3 error distribution and integer boundary testing require full suite.
      batches_to_run = list(full_suite)
    elif canonical_dtype.startswith("fp8") or canonical_dtype.startswith(
        "float8"
    ):
      # FP8 exponent bits absorb dynamic range natively (1.5x spread).
      batches_to_run = normal_batches or list(full_suite)
      selection = "normal_only" if normal_batches else selection
    elif tier in _NORMAL_FIRST_TIERS and normal_batches:
      # Fast agent loop: normal first, the other regimes only as triage.
      batches_to_run = normal_batches
      selection = "normal_first"
      run_triage_on_failure = True
    else:
      # Presubmit and deep fuzzing gate on every regime in the suite.
      batches_to_run = list(full_suite)

  detected_device_kind, detected_backend = _detect_device_info()
  effective_device_kind = device_kind or detected_device_kind
  effective_backend = detected_backend

  # Precision probes compare a single array; for pytree outputs they observe
  # the first leaf.
  probe_ref = _primary_leaf_view(kernel_ref)
  pin_inert_detected = False
  ref_is_unpinned = False
  if batches_to_run:
    first_b = batches_to_run[0]
    first_args = first_b.get("args", (first_b.get("tensor"),))
    first_kwargs = first_b.get("kwargs", {})
    if _probe_pin_inert(
        probe_ref, first_args, first_kwargs, effective_device_kind
    ):
      pin_inert_detected = True

    if not _is_discrete_dtype(canonical_dtype):
      ref_probe = _probe_precision(
          probe_ref,
          first_args,
          first_kwargs,
          baseline="given",
          device_kind=effective_device_kind,
      )
      if ref_probe.is_pinned is not None and not ref_probe.is_pinned:
        ref_is_unpinned = True

  acc = _ValidationAccumulator()
  batch_results: list[BatchValidationResult] = []
  executed_batch_ids: set[int] = set()
  failing_batches: list[tuple[dict[str, Any], BatchValidationResult]] = []

  def _process_batch(b: dict[str, Any]) -> None:
    res = _execute_single_batch(
        batch=b,
        kernel_ref=kernel_ref,
        kernel_candidate=kernel_candidate,
        canonical_dtype=canonical_dtype,
        dtype_str=dtype_str,
        actual_max_allowed_ulp=actual_max_allowed_ulp,
        p99_9_allowed_ulp=p99_9_allowed_ulp,
        recommended_ulp=recommended_ulp,
        kernel_oracle=kernel_oracle,
        contract=contract,
        contract_by_leaf=contract_by_leaf,
        user_tolerance=user_tolerance,
        row_l2_gate=row_l2_gate,
        sqnr_config=sqnr_config,
    )
    acc.update(res)
    batch_results.append(res.batch_result)
    executed_batch_ids.add(id(b))
    if not res.passed:
      failing_batches.append((b, res.batch_result))

  for batch in batches_to_run:
    _process_batch(batch)

  if run_triage_on_failure and acc.failed_batches > 0:
    for batch in full_suite:
      if id(batch) not in executed_batch_ids:
        _process_batch(batch)

  oracle_audit = None
  oracle_banner = None
  if acc.oracle_ran:
    reference_is_lossy = acc.oracle_ref_max_ulp > recommended_ulp
    first_b = batches_to_run[0]
    probe_args = first_b.get("args", (first_b.get("tensor"),))
    probe_kwargs = first_b.get("kwargs", {})

    oracle_ver = _verify_oracle_precision(
        oracle_in_float64=acc.oracle_in_float64,
        oracle_output_dtype=acc.oracle_output_dtype,
        canonical_dtype=canonical_dtype,
        kernel_oracle=(
            _primary_leaf_view(kernel_oracle)
            if callable(kernel_oracle)
            else kernel_oracle
        ),
        probe_args=probe_args,
        probe_kwargs=probe_kwargs,
        effective_device_kind=effective_device_kind,
        reference_is_lossy=reference_is_lossy,
        oracle_ref_max_ulp=acc.oracle_ref_max_ulp,
        oracle_cand_max_ulp=acc.oracle_cand_max_ulp,
        recommended_ulp=recommended_ulp,
        reference_is_unpinned=ref_is_unpinned,
    )
    oracle_banner = oracle_ver.banner

    oracle_audit = OracleAudit(
        oracle_executed_in_float64=acc.oracle_in_float64,
        oracle_output_dtype=acc.oracle_output_dtype,
        reference_max_ulp_from_oracle=acc.oracle_ref_max_ulp,
        reference_p99_9_ulp_from_oracle=acc.oracle_ref_p99_9,
        candidate_max_ulp_from_oracle=acc.oracle_cand_max_ulp,
        candidate_p99_9_ulp_from_oracle=acc.oracle_cand_p99_9,
        reference_is_lossy=reference_is_lossy,
        oracle_precision_verified=oracle_ver.verified,
        reference_max_abs_from_oracle=acc.oracle_ref_max_abs,
        candidate_max_abs_from_oracle=acc.oracle_cand_max_abs,
        oracle_banner=oracle_banner,
        reference_pin_inert=pin_inert_detected,
        oracle_probe_diagnostic=oracle_ver.probe_diagnostic,
    )

  pin_inert_banner = None
  if pin_inert_detected:
    pin_inert_banner = (
        "⚠️ REFERENCE IS PIN-INERT: kernel_ref ignores precision pinning."
        " It cannot serve as a high-precision reference on accelerators."
    )

  is_equivalent = acc.failed_batches == 0
  zero_ulp_banner = None
  probed_baseline_oracle_ulp = None
  zero_ulp_probe_skip_reason = None
  if (
      kernel_oracle is None
      and is_equivalent
      and acc.overall_max_ulp == 0
      and not _is_discrete_dtype(canonical_dtype)
      and batches_to_run
  ):
    try:
      first_b = batches_to_run[0]
      b0_args = first_b.get("args", (first_b.get("tensor"),))
      b0_kwargs = first_b.get("kwargs", {})
      p_args, p_kwargs = _promote_args_to_dtype(b0_args, b0_kwargs, np.float64)
      probe_out = probe_ref(*p_args, **p_kwargs)
      probe_arr = np.asarray(probe_out)
      if probe_arr.dtype != np.float64:
        zero_ulp_probe_skip_reason = (
            "kernel_ref returned dtype"
            f" '{probe_arr.dtype}' on float64 inputs, not float64."
        )
      else:
        ref_b0 = np.asarray(probe_ref(*b0_args, **b0_kwargs))
        probe_ulp, unit_dtype = _baseline_probe_ulp(
            ref_b0, probe_arr, dtype_str
        )
        if probe_ulp > recommended_ulp:
          probed_baseline_oracle_ulp = probe_ulp
          units = (
              ""
              if resolve_canonical_dtype(unit_dtype) == canonical_dtype
              else f" ({unit_dtype} units)"
          )
          zero_ulp_banner = (
              "⚠️ 0-ULP AGREEMENT WITH LOSSY BASELINE: Both kernels agree"
              f" bit-for-bit (0 ULP), but kernel_ref sits {probe_ulp} ULP"
              f"{units} from the Float64 Oracle (above the {recommended_ulp}"
              f" ULP contract for '{canonical_dtype}'). Pairwise 0 ULP is a"
              " false green. Run with kernel_oracle='auto' or an explicit"
              " oracle to audit correctness."
          )
    except Exception as e:  # pylint: disable=broad-exception-caught
      zero_ulp_probe_skip_reason = f"{type(e).__name__}: {e}"
      logging.info("Zero-ULP lossy baseline probe skipped: %s", e)

  rel_l2_summary = (
      _summarize_row_rel_l2(batch_results, row_l2_gate)
      if row_l2_gate is not None
      else {}
  )
  sqnr_summary = _summarize_sqnr(
      batch_results, run_sqnr_config, contract, contract_by_leaf
  )

  if contract == CONTRACT_SQNR:
    caution_msg = None
    summary = _format_sqnr_summary(
        batch_results,
        sqnr_summary,
        run_sqnr_config,
        contract,
        contract_by_leaf,
        failed_batches=acc.failed_batches,
    )
  elif contract == CONTRACT_ROW_REL_L2 and row_l2_gate is not None:
    caution_msg = None
    tol, factor, floor = row_l2_gate
    if is_equivalent:
      summary = (
          f"PASSED: Candidate is within relative L2 tol {tol:g} (every row"
          f" within {factor:g} x tol, row-norm floor {floor:g} x mean) across"
          f" {len(batch_results)} batches (worst relative L2"
          f" {rel_l2_summary.get('max_rel_l2', 0.0):.3e}, worst row"
          f" {rel_l2_summary.get('max_row_rel_l2', 0.0):.3e}) (contract:"
          " row_rel_l2)."
      )
    else:
      first_bad = next(batch for batch in batch_results if not batch.passed)
      leaf = (
          f" output leaf {first_bad.leaf_path}," if first_bad.leaf_path else ""
      )
      detail = (
          first_bad.row_rel_l2.message
          if first_bad.row_rel_l2 is not None
          else "failed another leaf's contract."
      )
      summary = (
          "FAILED: Candidate exceeds the relative L2 contract in"
          f" {acc.failed_batches}/{len(batch_results)} batches (contract:"
          f" row_rel_l2). First failure: batch '{first_bad.batch_name}'"
          f" (regime '{first_bad.regime}'),{leaf} {detail}"
      )
  elif contract == CONTRACT_BITWISE:
    caution_msg = None
    if is_equivalent:
      summary = (
          "PASSED: Candidate is bit-identical to the reference across"
          f" {len(batch_results)} batches (contract: bitwise)."
      )
    else:
      first_bad = next(b for b in batch_results if not b.passed)
      bw = first_bad.bitwise
      leaf = (
          f" output leaf {first_bad.leaf_path}," if first_bad.leaf_path else ""
      )
      if bw is not None and bw.first_diff_index is not None:
        where = (
            f" First difference: batch '{first_bad.batch_name}' (regime"
            f" '{first_bad.regime}'),{leaf} at index {bw.first_diff_index},"
            f" reference bits {bw.reference_bits}, candidate bits"
            f" {bw.candidate_bits}; {bw.diff_count} elements differ, max ULP"
            f" {first_bad.max_ulp_distance}."
        )
      else:
        note = bw.note if bw is not None else "no bitwise detail."
        where = f" Batch '{first_bad.batch_name}',{leaf} {note}"
      summary = (
          "FAILED: Candidate differs bitwise from the reference in"
          f" {acc.failed_batches}/{len(batch_results)} batches"
          f" (contract: bitwise).{where}"
      )
  elif is_equivalent:
    summary = (
        "PASSED: Kernels are numerically equivalent across"
        f" {len(batch_results)} batches (Max ULP: {acc.overall_max_ulp},"
        f" Configured Limit: {actual_max_allowed_ulp}, Recommended: <="
        f" {recommended_ulp})."
    )
  else:
    summary = (
        f"FAILED: Numerical divergence detected ({acc.failed_batches}/"
        f"{len(batch_results)} batches failed numerical criteria)."
    )

  if not is_equivalent and contract != CONTRACT_SQNR:
    sqnr_line = _sqnr_leaf_failure_line(
        batch_results, contract, contract_by_leaf
    )
    if sqnr_line:
      summary = f"{summary}\n{sqnr_line}"

  if pin_inert_banner:
    summary = f"{pin_inert_banner}\n{summary}"
  if zero_ulp_banner:
    summary = f"{zero_ulp_banner}\n{summary}"
  if oracle_banner:
    summary = f"{oracle_banner}\n{summary}"
  if caution_msg:
    summary = f"{caution_msg}\n{summary}"

  regimes_available = sorted(
      {str(b.get("regime", "unknown")) for b in full_suite}
  )
  regimes_run = sorted({b.regime for b in batch_results})
  regimes_not_run = [r for r in regimes_available if r not in regimes_run]
  if selection == "normal_first" and len(batch_results) > len(batches_to_run):
    selection = "normal_first_with_triage"
  coverage = {
      "selection": selection,
      "regimes_available": regimes_available,
      "regimes_run": regimes_run,
      "regimes_not_run": regimes_not_run,
      "batches_available": len(full_suite),
      "batches_run": len(batch_results),
  }
  if is_equivalent and regimes_not_run:
    summary = (
        f"{summary}\nCoverage: passed on regimes {regimes_run} only; not run:"
        f" {regimes_not_run}. Pass regimes='all' to gate on them."
    )

  tolerance_headroom: dict[str, Any] = {}
  if user_tolerance is not None:

    def ratio_by_regime(field: str) -> dict[str, float]:
      worst: dict[str, float] = {}
      for b in batch_results:
        ratio = getattr(b, field)
        if ratio is not None:
          worst[b.regime] = max(worst.get(b.regime, 0.0), ratio)
      return dict(sorted(worst.items()))

    by_regime = ratio_by_regime("tolerance_ratio")
    over = [r for r, v in by_regime.items() if v > 1.0]
    tolerance_headroom = {
        "atol": user_tolerance[0],
        "rtol": user_tolerance[1],
        "max_ratio_by_regime": by_regime,
        "oracle_max_ratio_by_regime": ratio_by_regime("oracle_tolerance_ratio"),
        "regimes_over_tolerance": over,
    }
    if over:
      worst_regime = max(over, key=lambda r: by_regime[r])
      within = [r for r in by_regime if r not in over]
      summary = (
          f"{summary}\nTolerance headroom (report only): candidate vs"
          f" reference exceeds atol={user_tolerance[0]:g},"
          f" rtol={user_tolerance[1]:g} on regimes {over} (worst"
          f" {by_regime[worst_regime]:.3g}x on '{worst_regime}'); within it on"
          f" {within}."
      )

  failure_dumps: list[str] = []
  if dump_failures_to is not None and failing_batches:
    failure_dumps = _dump_failing_batches(
        failing_batches,
        dump_failures_to,
        run_info={
            "dtype_str": dtype_str,
            "tier": tier,
            "seed": seed,
            "max_allowed_ulp": max_allowed_ulp,
            "p99_9_allowed_ulp": p99_9_allowed_ulp,
            "contract": contract,
            "contract_by_leaf": contract_by_leaf,
            "rel_l2_tol": rel_l2_tol,
            "row_factor": row_factor,
            "row_norm_floor": row_norm_floor,
            # None keeps the contract default on replay.
            "sqnr_config": (
                None if sqnr_config is None else dataclasses.asdict(sqnr_config)
            ),
        },
    )
    summary = (
        f"{summary}\nFailing inputs saved: {len(failure_dumps)} file(s) in"
        f" {os.fspath(dump_failures_to)}. Re-run one with"
        " replay_failure_dump(path, kernel_ref, kernel_candidate) or"
        " `xparity_cli replay`."
    )

  # The SQNR oracle checks of CONTRACT_SQNR also ground the verdict. When only
  # they used an explicit oracle callable (an integer run with float outputs,
  # or NaN or Inf outputs), there are no ULP oracle statistics, so
  # `oracle_audit` stays None.
  correctness_basis = (
      "AGREEMENT_AND_ORACLE" if acc.oracle_checked else "AGREEMENT_ONLY"
  )

  if ref_is_unpinned and correctness_basis == "AGREEMENT_ONLY":
    # The literal state: with kernel_oracle passed, no output was graded
    # against the oracle (for example every output was integer or
    # non-finite).
    if kernel_oracle is None:
      oracle_note = "no oracle was supplied to check it"
      remedy = ", or supply kernel_oracle"
    else:
      oracle_note = "no output was graded against kernel_oracle"
      remedy = ""
    ref_unpinned_banner = (
        "⚠️ REFERENCE PRECISION UNVERIFIED: kernel_ref responds to matmul"
        f" precision settings and {oracle_note}. On TPU"
        " an unpinned reference runs at bfloat16 MXU precision — measured"
        " 15,335x from exact in production code. Pass precision='highest'"
        f"{remedy}."
    )
    summary = f"{ref_unpinned_banner}\n{summary}"

  overall_ulp_context = None
  if batch_results:
    all_bit_identical = all(
        b.ulp_context.bit_identical
        for b in batch_results
        if b.ulp_context is not None
    )
    all_reliable = all(
        b.ulp_context.reliable
        for b in batch_results
        if b.ulp_context is not None
    )
    valid_p50s = [
        b.ulp_context.p50
        for b in batch_results
        if b.ulp_context is not None and not np.isnan(b.ulp_context.p50)
    ]
    overall_p50 = float(np.median(valid_p50s)) if valid_p50s else float("nan")
    overall_p99_9 = max(
        (b.p99_9_ulp_distance for b in batch_results), default=0.0
    )
    overall_note = acc.narrow_warning
    for b in batch_results:
      if (
          b.ulp_context is not None
          and b.ulp_context.note
          and "NEAR_ZERO_MAX_ULP_OUTLIER" in b.ulp_context.note
      ):
        if overall_note:
          overall_note = f"{overall_note} {b.ulp_context.note}"
        else:
          overall_note = b.ulp_context.note
        if "NEAR_ZERO_MAX_ULP_OUTLIER" not in summary:
          summary = f"{summary}\n{b.ulp_context.note}"
        break
    overall_ulp_context = UlpContext(
        bit_identical=all_bit_identical,
        p50=overall_p50,
        p99_9=overall_p99_9,
        max_ulp=acc.overall_max_ulp,
        reliable=all_reliable,
        note=overall_note,
    )

  run_config: dict[str, Any] = {
      "tier": tier,
      "seed": seed,
      "dtype_str": dtype_str,
      "device_kind": effective_device_kind,
      "backend": effective_backend,
      "total_batches_count": len(batch_results),
      "contract": contract,
  }
  if contract_by_leaf:
    run_config["contract_by_leaf"] = contract_by_leaf
  if row_l2_gate is not None:
    tol, factor, floor = row_l2_gate
    run_config["rel_l2_tol"] = tol
    run_config["row_factor"] = factor
    run_config["row_norm_floor"] = floor
  run_config["sqnr_config"] = dataclasses.asdict(run_sqnr_config)
  if pin_inert_detected:
    run_config["reference_pin_inert"] = True
  if ref_is_unpinned:
    run_config["reference_is_unpinned"] = True
  if probed_baseline_oracle_ulp is not None:
    run_config["probed_baseline_oracle_ulp"] = probed_baseline_oracle_ulp
  if zero_ulp_probe_skip_reason is not None:
    run_config["zero_ulp_probe_skip_reason"] = zero_ulp_probe_skip_reason

  return KernelValidationReport(
      is_numerically_equivalent=is_equivalent,
      overall_max_ulp=acc.overall_max_ulp,
      failed_batches_count=acc.failed_batches,
      total_batches_count=len(batch_results),
      batch_results=batch_results,
      summary_message=summary,
      tolerance_audit=tolerance_audit,
      oracle_audit=oracle_audit,
      correctness_basis=correctness_basis,
      run_config=run_config,
      ulp_context=overall_ulp_context,
      narrow_output_dtype_warning=acc.narrow_warning,
      failure_dumps=failure_dumps,
      coverage=coverage,
      tolerance_headroom=tolerance_headroom,
      rel_l2_summary=rel_l2_summary,
      sqnr_summary=sqnr_summary,
  )


def validate_arrays(
    actual: Any,
    expected: Any,
    dtype_str: str = "bfloat16",
    max_allowed_ulp: int | None = None,
    p99_9_allowed_ulp: float = 1.0,
    contract: str = CONTRACT_ULP,
    rel_l2_tol: float | None = None,
    row_factor: float = rel_l2.ROW_FACTOR,
    row_norm_floor: float = rel_l2.ROW_NORM_FLOOR,
    sqnr_config: sqnr.SqnrConfig | None = None,
) -> BatchValidationResult:
  """Validates bitwise ULP parity between two pre-computed arrays.

  Args:
    actual: The candidate tensor.
    expected: The reference tensor.
    dtype_str: Any spelling accepted by `resolve_canonical_dtype`.
    max_allowed_ulp: Per-element ULP gate. Defaults to the dtype's recommended
      contract; may not exceed its immutable hard safety ceiling.
    p99_9_allowed_ulp: Gate on the 99.9th percentile of the ULP distribution.
    contract: CONTRACT_ULP (default) or CONTRACT_BITWISE. Under CONTRACT_BITWISE
      `passed` is True only when both arrays have the same dtype and every
      element has the same bit pattern. Under CONTRACT_ROW_REL_L2 `passed` comes
      from `rel_l2.compare_row_rel_l2`, reported in `row_rel_l2`, and integer or
      boolean arrays must also be equal, with the same dtype. Under
      CONTRACT_SQNR `passed` comes from the SQNR report in `sqnr`. Under
      CONTRACT_SQNR, the NaN and Inf counts and the ULP figures of float arrays
      with an integer or boolean `dtype_str` use the array dtype. If the ULP
      code does not support that dtype (for example float8_e8m0fnu), the ULP
      figures are in float32 units. Under every contract, complex arrays are
      read as (real, imag) pairs along a new trailing axis of size 2, so the ULP
      gates compare both parts and the diagnostic indexes have one more axis.
      The NaN and Inf counts of a complex array count each part, so complex(nan,
      nan) counts as 2.
    rel_l2_tol: Whole-output relative L2 tolerance; required by
      CONTRACT_ROW_REL_L2. Must be in (0, 1).
    row_factor: Per-row bound as a multiple of `rel_l2_tol`.
    row_norm_floor: Row-norm floor as a fraction of the mean row norm.
    sqnr_config: SQNR policy. None uses the contract default: the AUTO floor,
      plus the strict checks under CONTRACT_SQNR only. Floating-point inputs
      always get an SQNR report in `sqnr`, report-only unless the contract is
      CONTRACT_SQNR.

  Returns:
    A BatchValidationResult. When either tensor contains non-finite values the
    result carries the structural taxonomy (`nan_count`, `inf_count`,
    `first_non_finite_index`) alongside `finite_max_ulp` computed over the
    finite subset, rather than a sentinel magnitude.
  """
  _check_contract(contract)
  act_np, act_dtype_name = rel_l2.as_host_array(actual)
  exp_np, exp_dtype_name = rel_l2.as_host_array(expected)
  row_cmp = None
  if contract == CONTRACT_ROW_REL_L2:
    if rel_l2_tol is None:
      raise ValueError(f"Contract {CONTRACT_ROW_REL_L2!r} requires rel_l2_tol.")
    row_cmp = _compare_row_rel_l2_leaf(
        actual,
        expected,
        act_np,
        exp_np,
        (rel_l2_tol, row_factor, row_norm_floor),
    )
  canonical = resolve_canonical_dtype(dtype_str)
  recommended_ulp, hard_ceiling = get_contract(canonical)

  if max_allowed_ulp is None:
    limit_ulp = recommended_ulp
  else:
    limit_ulp = int(max_allowed_ulp)

  if limit_ulp > hard_ceiling:
    raise ValueError(
        f"Requested max_allowed_ulp={limit_ulp} exceeds immutable safety"
        f" ceiling ({hard_ceiling}) for dtype '{canonical}'."
    )

  if act_np.shape != exp_np.shape:
    raise ValueError(
        f"Shape mismatch in validate_arrays: {act_np.shape} vs {exp_np.shape}"
    )

  # As in `_execute_single_batch`, a discrete candidate (for example an int4
  # output of a float run) is compared in integer steps.
  is_discrete = _is_discrete_dtype(canonical) or _is_discrete_array(act_np)
  # As in `_execute_single_batch`: `_sqnr_ulp_view` gives the dtype and the
  # arrays of the diagnostics for complex outputs and some CONTRACT_SQNR
  # outputs.
  ulp_view = _sqnr_ulp_view(
      contract, canonical, is_discrete, exp_np, act_np, exp_dtype_name
  )
  ulp_dtype, split = ulp_view or (canonical, False)
  diag_exp = _complex_parts(exp_np) if split else exp_np
  diag_act = _complex_parts(act_np) if split else act_np
  diag_discrete = is_discrete and ulp_view is None

  # Non-finite detection runs in the native dtype. ml_dtypes registers isnan
  # and isinf ufuncs for bfloat16 and the float8 formats, so upcasting to
  # float64 first -- which costs 8 bytes per element for each of the two
  # tensors -- buys nothing.
  nan_count = 0
  inf_count = 0
  first_non_finite_index = None
  non_finite_mask = None
  if not diag_discrete:
    # ml_dtypes registers no isnan or isinf for its sub-byte integer types, so
    # a discrete side (for example an int4 reference) is widened first.
    nan_act, nan_exp = (
        _as_compare_float(a) if _is_discrete_array(a) else a
        for a in (diag_act, diag_exp)
    )
    nan_mask = np.isnan(nan_act) | np.isnan(nan_exp)
    inf_mask = np.isinf(nan_act) | np.isinf(nan_exp)
    nan_count = int(np.count_nonzero(nan_mask))
    inf_count = int(np.count_nonzero(inf_mask))
    if nan_count or inf_count:
      non_finite_mask = nan_mask | inf_mask
      flat_first = int(np.argmax(non_finite_mask))
      first_non_finite_index = tuple(
          int(x) for x in np.unravel_index(flat_first, diag_act.shape)
      )

  has_nan_inf = bool(nan_count or inf_count)

  ulp_dist = compute_ulp_distance(diag_act, diag_exp, dtype_str=ulp_dtype)

  # Metrics over the finite subset so that a single NaN does not erase all
  # diagnostic signal from the rest of the tensor.
  if non_finite_mask is not None:
    finite_ulp = ulp_dist[~non_finite_mask]
  else:
    finite_ulp = ulp_dist

  if finite_ulp.size > 0:
    max_ulp = int(np.max(finite_ulp))
    mean_ulp = float(np.mean(finite_ulp))
    # A single sort serves both percentiles; two np.percentile calls sort the
    # array twice.
    p50_ulp, p99_9_ulp = (
        float(v) for v in np.percentile(finite_ulp, [50.0, 99.9])
    )
  else:
    max_ulp, mean_ulp, p50_ulp, p99_9_ulp = 0, 0.0, 0.0, 0.0

  bitwise_cmp = _compare_bitwise_host(
      act_np, exp_np, act_dtype_name, exp_dtype_name
  )
  bit_identical = bitwise_cmp.equal
  total = int(ulp_dist.size)
  le_1 = int(np.count_nonzero(ulp_dist <= 1))
  le_2 = int(np.count_nonzero(ulp_dist <= 2))
  hist = {
      "<=1_ulp": le_1,
      "<=2_ulp": le_2,
      ">2_ulp": total - le_2,
  }

  effective_p99_9 = (
      0.0
      if diag_discrete and p99_9_allowed_ulp == 1.0
      else max(float(p99_9_allowed_ulp), float(limit_ulp))
  )
  ulp_passed = bool(
      not has_nan_inf
      and max_ulp <= limit_ulp
      and p99_9_ulp <= effective_p99_9
  )

  if diag_discrete:
    allclose_passed = bool(np.array_equal(act_np, exp_np))
  else:
    tol_dtype = (
        canonical if ulp_view is None else resolve_canonical_dtype(ulp_dtype)
    )
    dtype_eps, atol_val = _DTYPE_TOLERANCES.get(tol_dtype, (1e-3, 1e-5))
    rtol_val = max(1, limit_ulp) * dtype_eps
    allclose_passed = bool(
        np.allclose(
            _as_compare_float(diag_act),
            _as_compare_float(diag_exp),
            rtol=rtol_val,
            atol=atol_val,
            equal_nan=False,
        )
    )

  worst_offender = None
  if diag_act.size > 0:
    flat_max_idx = int(np.argmax(ulp_dist))
    max_idx = tuple(
        int(x) for x in np.unravel_index(flat_max_idx, ulp_dist.shape)
    )
    # Index first, convert second. Converting the whole tensor to float64 to
    # read a single element allocates 8 bytes per element for each operand.
    ref_v = float(diag_exp[max_idx])
    cand_v = float(diag_act[max_idx])
    abs_d = abs(cand_v - ref_v)
    rel_d = _relative_diff(
        abs_d, ref_v, canonical if ulp_view is None else ulp_dtype
    )
    mismatch_cnt = int(np.count_nonzero(ulp_dist > limit_ulp))
    worst_offender = WorstOffender(
        max_ulp_index=max_idx,
        ref_value=ref_v,
        cand_value=cand_v,
        abs_diff=abs_d,
        rel_diff=rel_d,
        mismatch_count=mismatch_cnt,
        mismatch_ratio=float(mismatch_cnt) / float(diag_act.size),
    )

  passed = bool(ulp_passed and allclose_passed)
  sqnr_report = _sqnr_report(
      exp_np,
      act_np,
      exp_dtype_name,
      act_dtype_name,
      contract=contract,
      oracle=None,
      config=sqnr_config,
      path="",
  )
  if contract == CONTRACT_BITWISE:
    passed = bitwise_cmp.equal
  elif row_cmp is not None:
    passed = row_cmp.passed
  elif contract == CONTRACT_SQNR:
    passed = _sqnr_passed(sqnr_report, act_np, exp_np)
  note = None
  if has_nan_inf:
    note = (
        f"Non-finite values present: {nan_count} NaN, {inf_count} Inf."
        " Reported ULP statistics cover the finite subset only."
    )
  elif ulp_passed and not allclose_passed:
    note = "Failed allclose dual gate check at rtol=k*eps."

  context_obj = UlpContext(
      bit_identical=bit_identical,
      p50=p50_ulp,
      p99_9=p99_9_ulp,
      max_ulp=max_ulp,
      reliable=not has_nan_inf,
      note=note,
  )

  return BatchValidationResult(
      batch_name="direct_array_comparison",
      regime="direct",
      max_ulp_distance=max_ulp,
      p99_9_ulp_distance=p99_9_ulp,
      mean_ulp_distance=mean_ulp,
      ulp_histogram=hist,
      has_nan_or_inf=has_nan_inf,
      passed=passed,
      ulp_context=context_obj,
      allclose_passed=allclose_passed,
      nan_count=nan_count,
      inf_count=inf_count,
      first_non_finite_index=first_non_finite_index,
      finite_max_ulp=max_ulp,
      worst_offender=worst_offender,
      bitwise=bitwise_cmp,
      row_rel_l2=row_cmp,
      sqnr=sqnr_report,
  )


def probe_reference_precision(
    kernel_ref: collections.abc.Callable[..., Any],
    shapes: Any,
    dtype_str: str = "float32",
    seed: int = 42,
    kernel_oracle: Any = ORACLE_AUTO,
    regimes: list[str] | None = None,
) -> OracleAudit:
  """Audits a reference callable against a Float64 oracle to detect downcasting."""
  report = validate_kernels(
      kernel_ref,
      kernel_ref,
      shapes=shapes,
      dtype_str=dtype_str,
      tier="fast_agent",
      seed=seed,
      kernel_oracle=kernel_oracle,
      regimes=regimes if regimes is not None else ["normal"],
  )
  if report.oracle_audit is not None:
    return report.oracle_audit
  return OracleAudit(
      oracle_executed_in_float64=True,
      oracle_output_dtype=dtype_str,
      reference_max_ulp_from_oracle=0,
      reference_p99_9_ulp_from_oracle=0.0,
      candidate_max_ulp_from_oracle=0,
      candidate_p99_9_ulp_from_oracle=0.0,
      reference_is_lossy=False,
      oracle_precision_verified=True,
  )
