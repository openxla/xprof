"""Signal-to-quantization-noise ratio (SQNR) metrics and anti-cheat checks.

A ULP gate asks whether every element is within a few representable steps of
the reference. A kernel with deliberately lossy arithmetic (narrow operands,
block-scaled formats, a different accumulation order) fails that question and
can still be correct in aggregate. SQNR, `10*log10(sum(y**2) / sum((c-y)**2))`
in dB for a reference `y` and a candidate `c`, measures the aggregate error.
`expected_sqnr_db` turns the rounding formats of a kernel into the SQNR that
honest rounding gives, so the floor can follow from the formats.

Global SQNR alone cannot see local faults. A skipped tile, a constant or
mean-only output, a passthrough of an input, or a single spike barely moves
it. In strict mode `audit_leaf` therefore also runs local checks. Two check
families exist: "derived" (thresholds from a false-alarm rate) and
"six_gate_v1" (a fixed-constant preset).

With an oracle, the verdict uses the oracle SQNR of the candidate and of the
reference. This is a trade between false failures and false passes:
  - A reference at or above the floor cannot cause a false failure. The
    candidate passes at min(floor, reference + oracle_delta_db), so it can be
    up to 3 dB (the default) below the floor when the reference is also near
    the floor.
  - A reference below the floor fails the leaf (`reference_below_floor`),
    because it cannot vouch for the candidate. Without this rule, a candidate
    that is independently as bad as a lossy reference, or that shares its
    bug, would pass. The cost is a failure for a good candidate whose
    reference is lossy: fix the reference or lower the floor.

This module imports only the standard library, NumPy, ml_dtypes and the
xparity `sqnr_stats` module, which holds the per-tile reductions and imports
only the same three. So standalone benchmark harnesses can carry the source of
both modules inline: where the package cannot be imported, `sqnr` uses the
module that the harness loaded first as `xparity_sqnr_stats` (see
`INLINE_STATS_MODULE`). Every array access goes through a `read(x, slices)`
callback, and the strict path holds at most one tile of a leaf as float64 at a
time. Callers can thus keep large leaves on a device and copy one tile at a
time.

`audit_leaf` also takes JAX arrays directly, sharded or not. The fixed-shape
passes then run on the device of each shard through a backend module
(`sqnr_stats_jax`), which `sqnr` loads only when the arrays are JAX arrays.
Importing this module imports no array framework. Known limits of the device
path: on TPU, 64-bit floats and integers wider than 16 bits are read to the
host, and so are the 6-bit float formats on every platform. On TPU, the device
kernels count bfloat16 subnormal values as zero. This can cause a false fail or
a false pass on a leaf where subnormal values carry much of the signal or the
error, for example a zero reference with subnormal candidate values. The
derived checks whose work depends on the values also read each tile to the host
(see `sqnr_stats_jax`).

Public API:
  audit_leaf: Audits one output leaf (one or more shards) and runs the checks.
  compute_sqnr: Core SQNR metrics of one array pair, without the checks.
  merge_reports: Merges leaf or sample reports into a worst-case summary.
  expected_sqnr_db: Expected SQNR of honest rounding for a PrecisionSpec.
  precision_from_dtypes: The PrecisionSpec of a kernel from its dtypes.
  resolve_threshold: The SQNR floor and its source for a config.
  default_read: The default `read` callback for host arrays.
  as_real: Float64 view with a trailing (real[, imag]) axis.
  SqnrConfig, PrecisionSpec, SqnrLeafReport: Policy, rounding sources, result.
  BLOCK_SCALED_FORMATS: Block-scaled format names that PrecisionSpec accepts.
  STATUS_*, STATUS_ORDER: Leaf statuses, best to worst.
  METRIC_KEYS, MIN_MERGED_KEYS, MAX_MERGED_KEYS, REPORT_ONLY_KEYS: Metrics.
  AUTO, DEFAULT_*, GATE_MATH_*, THRESHOLD_SOURCE_*: Option values.
  MAX_CHAINED_ROUNDINGS: Largest PrecisionSpec.chained_roundings.
"""

import collections
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence, Set
import dataclasses
import itertools
import math
import statistics
import sys
import types
from typing import Any

import ml_dtypes
import numpy as np

# Module name under which a harness that carries this source inline loads the
# `sqnr_stats` source before this module.
INLINE_STATS_MODULE = "xparity_sqnr_stats"

if not __package__ and INLINE_STATS_MODULE in sys.modules:
  # Loaded from source by a harness: use the sqnr_stats source it loaded, also
  # where an installed xparity package could be imported, so that the two
  # sources always come from the same version.
  sqnr_stats = sys.modules[INLINE_STATS_MODULE]
else:
  try:
    # pylint: disable=g-import-not-at-top
    from xprof.xparity import sqnr_stats
  except ImportError:
    if INLINE_STATS_MODULE not in sys.modules:
      raise ImportError(
          "sqnr needs sqnr_stats. Where the xparity package cannot be"
          " imported, load the sqnr_stats source as module"
          f" {INLINE_STATS_MODULE!r} before the sqnr source."
      ) from None
    sqnr_stats = sys.modules[INLINE_STATS_MODULE]

AUTO = "auto"
# Fixed floor when no format is known (and of six_gate_v1). One round-to-
# nearest gives 55.6 dB in bfloat16 and 31.5 dB in float8_e4m3fn (see the
# format table below). 45 dB is 10.6 dB below the first and 13.5 dB above the
# second, so an honest bfloat16 kernel passes and a float8 downcast fails.
DEFAULT_MIN_SQNR_DB = 45.0
# False-alarm rate per output leaf on honest rounding noise. Each derived check
# family splits it over its own tests (a Bonferroni bound), so each family
# stays at or below alpha. z(1 - 1e-6) = 4.75. The normal score grows as
# sqrt(2 ln(1 / alpha)), so a 1000x smaller alpha widens the bounds by only
# about 25% (z = 6.0) and costs little detection power.
# The rate holds for noise that the fitted model E[e**2] = A v + B + C h of
# the derived checks describes (see the honest-noise model of the derived
# checks). Two float32 summation orders of the same bf16 matmul (K up to 4096,
# outputs up to 1048576 elements) gave 0 false failures in 620 seeds, a 95%
# upper bound of about 1 in 200 leaves.
DEFAULT_ALPHA = 1e-6
# Elements per block along the minor axis. 32 is the OCP MX scale block, so
# one block holds one shared scale. A 32-sample chi-square bound at
# z = 6.4 (alpha / n_blocks = 1e-10) is 3.5x the mean noise power (5.5 dB),
# narrow enough to see a block that is a few dB too noisy.
DEFAULT_BLOCK_SIZE = 32
# AUTO floor = expected SQNR - 6 dB (one bit, 6.02 dB). The margin covers the
# 2 dB error of the accumulator model and the 3 dB of one more rounding of the
# same size that the PrecisionSpec does not list.
DEFAULT_AUTO_MARGIN_DB = 6.0
# Largest PrecisionSpec.chained_roundings. L stages of the same rounding
# sources add L times the noise power, so AUTO lowers the floor by
# 10*log10(L) dB. The bound keeps that at 18.1 dB (three bits) or less.
MAX_CHAINED_ROUNDINGS = 64
# With an oracle, the candidate can trail the reference by 3 dB: twice the
# noise power, that is one more rounding as large as the reference error.
DEFAULT_ORACLE_DELTA_DB = -3.0
# Constants of the size-scaled six_gate_v1 preset (`six_gate_v1_scaled`). The
# floor is 1 dB below DEFAULT_MIN_SQNR_DB. The block margin grows by 2 dB per
# decade of blocks in the leaf, by at most 6 dB, because the lowest of many
# honest block SQNRs is further below the mean.
_SCALED_MIN_SQNR_DB = 44.0
_SCALED_BLOCK_MARGIN_SLOPE_DB = 2.0
_SCALED_BLOCK_MARGIN_CAP_DB = 6.0

GATE_MATH_DERIVED = "derived"
GATE_MATH_SIX_GATE_V1 = "six_gate_v1"
_GATE_MATHS = frozenset({GATE_MATH_DERIVED, GATE_MATH_SIX_GATE_V1})

THRESHOLD_SOURCE_EXPLICIT = "explicit"
THRESHOLD_SOURCE_DEFAULT = "default"
THRESHOLD_SOURCE_AUTO_PREFIX = "auto:"

STATUS_DISCRETE_EXACT = "discrete_exact"
STATUS_NO_FINITE_ELEMENTS = "no_finite_elements"
STATUS_EXACT = "exact"
STATUS_OK = "ok"
STATUS_SKIPPED_OVER_BUDGET = "skipped_over_budget"
STATUS_ZERO_SIGNAL = "zero_signal"
STATUS_NON_FINITE_MISMATCH = "non_finite_mismatch"
STATUS_DISCRETE_MISMATCH = "discrete_mismatch"
STATUS_SHAPE_MISMATCH = "shape_mismatch"
STATUS_DTYPE_MISMATCH = "dtype_mismatch"
STATUS_TREE_MISMATCH = "tree_mismatch"
STATUS_ERROR = "error"
# Best to worst. merge_reports keeps the worst status.
STATUS_ORDER = (
    STATUS_DISCRETE_EXACT,
    STATUS_NO_FINITE_ELEMENTS,
    STATUS_EXACT,
    STATUS_OK,
    STATUS_SKIPPED_OVER_BUDGET,
    STATUS_ZERO_SIGNAL,
    STATUS_NON_FINITE_MISMATCH,
    STATUS_DISCRETE_MISMATCH,
    STATUS_SHAPE_MISMATCH,
    STATUS_DTYPE_MISMATCH,
    STATUS_TREE_MISMATCH,
    STATUS_ERROR,
)

# Metric keys. merge_reports takes the minimum of MIN_MERGED_KEYS and the
# maximum of MAX_MERGED_KEYS. The first five names and peak_error_rms_ratio
# match an existing benchmark report schema, so its consumers do not change.
MIN_MERGED_KEYS = (
    "sqnr_db",
    "centered_snr_db",
    "min_block_sqnr_db",
    "min_ac_snr_db",
    "min_delta_sqnr_db",
    "oracle_sqnr_db",
    "reference_oracle_sqnr_db",
    "oracle_delta_db",
    "si_snr_db",
    "cosine_similarity",
    "isolated_error_p",
)
MAX_MERGED_KEYS = (
    "peak_error_rms_ratio",
    "max_block_noise_ratio_db",
    "max_error_ulp",
    "max_column_noise_ratio_db",
)
REPORT_ONLY_KEYS = ("best_fit_scale",)
METRIC_KEYS = MIN_MERGED_KEYS + MAX_MERGED_KEYS + REPORT_ONLY_KEYS

# Elements per tile. The strict path reads and converts one tile of a leaf at
# a time, so peak float64 memory stays bounded for any leaf size.
_TILE_ELEMENTS = 1 << 17

# Block-scaled format name -> (element dtype name, elements per scale block).
# OCP MX v1.0 (Rouhani et al., arXiv:2310.10537) uses an E8M0 scale per 32
# elements. NVFP4 uses an E4M3 scale per 16 elements.
BLOCK_SCALED_FORMATS: types.MappingProxyType[str, tuple[str, int]] = (
    types.MappingProxyType({
        "mxfp4": ("float4_e2m1fn", 32),
        "nvfp4": ("float4_e2m1fn", 16),
        "mxfp8_e4m3": ("float8_e4m3fn", 32),
        "mxfp8_e5m2": ("float8_e5m2", 32),
    })
)

# SQNR in dB of one round-to-nearest into each block-scaled format, from a
# simulation with 2**22 N(0, 1) samples, a float64 oracle and the block sizes
# above. The 6.02 p + 7.44 rule does not include the shared-scale loss.
# Simulation recipe (NumPy and ml_dtypes, seed 0, x = 2**22 N(0, 1) samples,
# reshaped to rows of one block):
#   MX: s = 2**(floor(log2(max|x_block|)) - emax), with emax 2 (float4_e2m1fn),
#     8 (float8_e4m3fn) or 15 (float8_e5m2). q = s * cast(clip(x / s, +-max)).
#   NVFP4: s = cast_e4m3(max|x_block| / 6). q = s * cast_e2m1(clip(x / s, +-6)).
#   SQNR = 10*log10(sum(x**2) / sum((q - x)**2)).
# The recipe gives 18.79, 20.44, 30.65 and 25.36 dB. The same recipe without a
# scale gives float4_e2m1fn 16.34, bfloat16 55.59, float8_e4m3fn 31.52 dB.
_BLOCK_SCALED_SQNR_DB: types.MappingProxyType[str, float] = (
    types.MappingProxyType({
        "mxfp4": 18.8,
        "nvfp4": 20.4,
        "mxfp8_e4m3": 30.7,
        "mxfp8_e5m2": 25.4,
    })
)

# Unscaled formats where the 6.02 p + 7.44 rule is wrong. float4_e2m1fn has
# only 2 exponent bits, so its scale-free region is too narrow and the rule
# overstates it by about 3 dB. The value is the same simulation as above,
# without a scale.
_UNSCALED_SQNR_DB: types.MappingProxyType[str, float] = types.MappingProxyType(
    {"float4_e2m1fn": 16.3}
)

# Widrow and Kollar, "Quantization Noise" (2008): one round-to-nearest into a
# float format with p significand bits (implicit bit included) adds noise of
# power about 0.180 * 2**(-2p) * E[x**2], that is SQNR = 6.02 p + 7.44 dB.
_DB_PER_BIT = 6.02
_DB_OFFSET = 7.44
_FLOAT32_PRECISION_BITS = 24

# Reduction length at which the accumulator term equals one rounding. With
# zero-mean independent terms the running sum s_k has E[s_k**2] = k * E[x**2].
# K roundings of s_1..s_K add noise in proportion to sum(k) = K**2 / 2, and the
# output power is K * E[x**2]. So SQNR_acc = (6.02 p + 7.44) - 10*log10(K / 2).
# This is the probabilistic sqrt(K) growth of Higham and Mary, "A New Approach
# to Probabilistic Rounding Error Analysis", SIAM J. Sci. Comput. 41(5), 2019.
# A sequential bfloat16 accumulation simulation (K = 256, 4096, 65536) agrees
# within 2 dB.
_ACCUMULATOR_K0 = 2


def _canonical_format_name(
    name: Any, field: str, allow_none: bool = True
) -> str | None:
  """Returns the canonical name of a format, or None.

  A name in BLOCK_SCALED_FORMATS is returned in lower case. Any other name
  must be the canonical name of a float, complex, integer or bool dtype, that
  is, `str(np.dtype(name)) == name`. NumPy aliases are rejected: "i8" is
  int64 in NumPy, not int8.

  Args:
    name: A dtype or format name, or None.
    field: The PrecisionSpec field that holds `name`, for the error message.
    allow_none: Whether None is a valid value of the field.

  Returns:
    The canonical name, or None.

  Raises:
    TypeError: If `name` is not a string, or is None and `allow_none` is
      False.
    ValueError: If `name` is not a block-scaled format or the canonical name
      of a float, complex, integer or bool dtype. A misspelled name would
      otherwise change the AUTO floor without an error.
  """
  if name is None and allow_none:
    return None
  if not isinstance(name, str):
    raise TypeError(
        f"PrecisionSpec.{field} takes dtype names, not {name!r}. Use"
        " precision_from_dtypes to build a spec from dtype objects."
    )
  if name.lower() in BLOCK_SCALED_FORMATS:
    return name.lower()
  try:
    dt = np.dtype(name)
  except (TypeError, ValueError):
    dt = None
  if dt is not None and _numeric_dtype(dt) and str(dt) == name:
    return name
  hint = (
      f" NumPy reads it as {str(dt)!r}, so pass that name if you mean it."
      if dt is not None and _numeric_dtype(dt)
      else ""
  )
  raise ValueError(
      f"PrecisionSpec.{field}: {name!r} is not a known format.{hint} Use a"
      " dtype name such as 'bfloat16', 'float8_e4m3fn' or 'int8', or one of"
      f" {sorted(BLOCK_SCALED_FORMATS)}."
  )


def _numeric_dtype(dt: np.dtype) -> bool:
  """True for float, complex, integer (ml_dtypes included) and bool dtypes."""
  if dt == np.bool_:
    return True
  for info in (ml_dtypes.finfo, ml_dtypes.iinfo):
    try:
      info(dt)
    except (TypeError, ValueError):
      continue
    return True
  return False


@dataclasses.dataclass(frozen=True)
class PrecisionSpec:
  """Rounding sources that `expected_sqnr_db` turns into an expected SQNR.

  The fields take dtype names (strings). A dtype object raises TypeError:
  `precision_from_dtypes` builds a spec from dtype objects. Names in
  BLOCK_SCALED_FORMATS are case-insensitive. The spec stores them in lower
  case, so "MXFP4" and "mxfp4" give the same spec. Every other name must be
  the canonical NumPy or ml_dtypes name of a float, complex, integer or bool
  dtype ("bfloat16", "float8_e4m3fn", "int8"). Other names, such as "bf16",
  "fp8_e4m3" or the NumPy alias "i8" (int64), raise ValueError, because a
  name that `expected_sqnr_db` does not know would move the AUTO floor.

  Attributes:
    operand_dtypes: Dtype names of the inputs that the kernel rounds. Names in
      BLOCK_SCALED_FORMATS are accepted too.
    output_dtype: Dtype name of the output. None adds no output rounding source.
      `audit_leaf` and `compute_sqnr` use the reference dtype only when their
      `precision` argument is None.
    reduction_length: Reduction length K of the main contraction (an int >= 1),
      or None.
    accumulator_dtype: Accumulator dtype name. None means float32.
    chained_roundings: Number L of stages that apply the rounding sources above
      one after the other, for example a stack of L layers that each round their
      output to output_dtype. An int from 1 to MAX_CHAINED_ROUNDINGS. L stages
      add L times the noise power of one stage, so the AUTO floor is 10*log10(L)
      dB lower. The local checks and the noise-fit cap keep the floor without
      this term. The harness sets L from the structure of the computation that
      it tests. Do not take L from the kernel under test: a kernel that sets its
      own L can lower its own floor.
  """

  operand_dtypes: tuple[str, ...] = ()
  output_dtype: str | None = None
  reduction_length: int | None = None
  accumulator_dtype: str | None = None
  chained_roundings: int = 1

  def __post_init__(self):
    # A bare string is iterable, and would become one name per character.
    if isinstance(self.operand_dtypes, str):
      raise TypeError(
          "PrecisionSpec.operand_dtypes takes a sequence of dtype names, not"
          f" the string {self.operand_dtypes!r}. Use"
          f" ({self.operand_dtypes!r},) for one operand."
      )
    # The dataclass is frozen, so the normalized names go in through
    # object.__setattr__.
    object.__setattr__(
        self,
        "operand_dtypes",
        tuple(
            _canonical_format_name(d, "operand_dtypes", allow_none=False)
            for d in self.operand_dtypes
        ),
    )
    object.__setattr__(
        self,
        "output_dtype",
        _canonical_format_name(self.output_dtype, "output_dtype"),
    )
    object.__setattr__(
        self,
        "accumulator_dtype",
        _canonical_format_name(self.accumulator_dtype, "accumulator_dtype"),
    )
    # A K <= 0 or a float K would be skipped silently by expected_sqnr_db.
    k = self.reduction_length
    if k is not None:
      if (
          isinstance(k, (bool, np.bool_))
          or not isinstance(k, (int, np.integer))
          or k < 1
      ):
        raise ValueError(f"reduction_length={k!r} must be None or an int >= 1.")
      object.__setattr__(self, "reduction_length", int(k))
    stages = self.chained_roundings
    if (
        isinstance(stages, (bool, np.bool_))
        or not isinstance(stages, (int, np.integer))
        or not 1 <= stages <= MAX_CHAINED_ROUNDINGS
    ):
      raise ValueError(
          f"chained_roundings={stages!r} must be an int from 1 to"
          f" {MAX_CHAINED_ROUNDINGS}."
      )
    object.__setattr__(self, "chained_roundings", int(stages))


@dataclasses.dataclass(frozen=True)
class SqnrConfig:
  """Policy for the SQNR checks. Every field has a default.

  Attributes:
    min_sqnr_db: Global SQNR floor in dB (finite and positive), or AUTO. AUTO
      derives the floor from a PrecisionSpec (expected SQNR minus
      auto_margin_db) and falls back to DEFAULT_MIN_SQNR_DB when no format is
      known.
    strict: True runs the anti-cheat checks. False reports core metrics only.
    alpha: False-alarm rate per output on honest rounding noise that the fitted
      noise model describes. The derived check thresholds come from it. See
      DEFAULT_ALPHA for a case outside the model.
    block_size: Elements per block along the minor axis. An int >= 2.
    auto_margin_db: Margin below the expected SQNR for AUTO.
    oracle_delta_db: Fail when oracle_delta_db is below this value.
    gate_math: GATE_MATH_DERIVED or GATE_MATH_SIX_GATE_V1.
    block_margin_slope_db: GATE_MATH_SIX_GATE_V1 only. The block floor is
      threshold_db - 6 dB - min(block_margin_cap_db, block_margin_slope_db *
      log10(max(n / block_size, 1))) for a leaf of n elements. 0 keeps the fixed
      6 dB margin. Finite and >= 0.
    block_margin_cap_db: GATE_MATH_SIX_GATE_V1 only. Most dB that the size term
      adds to the block margin. Finite and >= 0.
    ulp_tie_slack: GATE_MATH_SIX_GATE_V1 only. True takes 1.0001 candidate ULP
      at min(|reference|, |candidate|) off each element error before the block
      check, when the candidate format has at most 10 mantissa bits and the
      block floor is above the one-ULP SQNR, -20 log10(eps). The raw block SQNR
      must then still reach the one-ULP SQNR.
    integer_lsb_slack: GATE_MATH_SIX_GATE_V1 only. True takes 1.0001 units off
      each element error before the block check when the leaf is real and every
      finite reference and candidate value is an integer. A block with at least
      max(4, block_size // 4) changed elements keeps its raw error. An axis of n
      elements that is one short block uses max(4, ceil(n / 4)), the same
      cutoffs as the reference. Use it only where an absolute error of 1 is
      allowed. When both slacks apply, the ULP slack takes the element errors.
      Without format_aware_checks, integer_lsb_slack is then not used. With
      format_aware_checks, it also sets the integer-grid rules of that mode, and
      a block with many changed elements keeps its raw error under the ULP slack
      too, the same as the reference.
    format_aware_checks: GATE_MATH_SIX_GATE_V1 only. True replaces the fixed
      floors of the six checks with floors that follow the reference and
      candidate formats and the global floor. `_six_gate_v1_fa_checks` lists
      each rule and its constants. False keeps the fixed six_gate_v1 checks.
  """

  min_sqnr_db: float | str = AUTO
  strict: bool = True
  alpha: float = DEFAULT_ALPHA
  block_size: int = DEFAULT_BLOCK_SIZE
  auto_margin_db: float = DEFAULT_AUTO_MARGIN_DB
  oracle_delta_db: float = DEFAULT_ORACLE_DELTA_DB
  gate_math: str = GATE_MATH_DERIVED
  block_margin_slope_db: float = dataclasses.field(default=0.0, kw_only=True)
  block_margin_cap_db: float = dataclasses.field(default=0.0, kw_only=True)
  ulp_tie_slack: bool = dataclasses.field(default=False, kw_only=True)
  integer_lsb_slack: bool = dataclasses.field(default=False, kw_only=True)
  format_aware_checks: bool = dataclasses.field(default=False, kw_only=True)

  def __post_init__(self):
    th = self.min_sqnr_db
    if isinstance(th, str):
      if th != AUTO:
        raise ValueError(f"min_sqnr_db={th!r} must be a float or {AUTO!r}.")
    else:
      try:
        th_f = float(th)
      except (TypeError, ValueError) as e:
        raise ValueError(f"min_sqnr_db={th!r} must be a float.") from e
      if isinstance(th, bool) or not math.isfinite(th_f) or th_f <= 0.0:
        raise ValueError(f"min_sqnr_db={th!r} must be a positive finite float.")
    if not 0.0 < self.alpha < 1.0:
      raise ValueError(f"alpha={self.alpha!r} must be in (0, 1).")
    for name in ("auto_margin_db", "oracle_delta_db"):
      # A NaN margin makes every floor comparison False, so a failing leaf
      # would pass.
      val = getattr(self, name)
      try:
        val_f = float(val)
      except (TypeError, ValueError) as e:
        raise ValueError(f"{name}={val!r} must be a finite float.") from e
      if isinstance(val, bool) or not math.isfinite(val_f):
        raise ValueError(f"{name}={val!r} must be a finite float.")
    # A str such as "false" is truthy, so only bool values are accepted.
    if not isinstance(self.strict, bool):
      raise ValueError(f"strict={self.strict!r} must be True or False.")
    # A float block size would pass `< 2` and fail later in tile slicing.
    bs = self.block_size
    if (
        isinstance(bs, (bool, np.bool_))
        or not isinstance(bs, (int, np.integer))
        or bs < 2
    ):
      raise ValueError(f"block_size={bs!r} must be an int >= 2.")
    object.__setattr__(self, "block_size", int(bs))
    if self.gate_math not in _GATE_MATHS:
      raise ValueError(
          f"gate_math={self.gate_math!r} not in {sorted(_GATE_MATHS)}."
      )
    for name in ("block_margin_slope_db", "block_margin_cap_db"):
      val = getattr(self, name)
      # A numeric str passes float() but fails later in the block margin.
      if isinstance(val, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name}={val!r} must be a finite float >= 0.")
      try:
        val_f = float(val)
      except (TypeError, ValueError) as e:
        raise ValueError(f"{name}={val!r} must be a finite float >= 0.") from e
      if not math.isfinite(val_f) or val_f < 0.0:
        raise ValueError(f"{name}={val!r} must be a finite float >= 0.")
      object.__setattr__(self, name, val_f)
    for name in ("ulp_tie_slack", "integer_lsb_slack", "format_aware_checks"):
      if not isinstance(getattr(self, name), bool):
        raise ValueError(f"{name}={getattr(self, name)!r} must be a bool.")

  @classmethod
  def six_gate_v1(cls, **overrides: Any) -> "SqnrConfig":
    """Returns the fixed-constant six-check preset (45 dB, 6 dB margins)."""
    kwargs: dict[str, Any] = dict(
        min_sqnr_db=DEFAULT_MIN_SQNR_DB, gate_math=GATE_MATH_SIX_GATE_V1
    )
    kwargs.update(overrides)
    return cls(**kwargs)

  @classmethod
  def six_gate_v1_scaled(
      cls, *, atol: float | None = None, **overrides: Any
  ) -> "SqnrConfig":
    """Returns six_gate_v1 with a size-scaled margin and format-aware floors.

    The constants that differ from `six_gate_v1`:
      - min_sqnr_db: 44 dB.
      - Block margin: 6 + min(6, 2 log10(max(n / block_size, 1))) dB for a
        leaf of n elements. That is 6 dB up to one block, 10 dB at 3200
        elements and 12 dB from 32000 elements on (block_size 32).
      - ulp_tie_slack: True.
      - format_aware_checks: True. `_six_gate_v1_fa_checks` lists its rules
        and constants.
    integer_lsb_slack follows `atol`: True when atol is finite and >= 1. Pass
    the same atol to `audit_leaf`, which uses it for an all-zero reference.
    When the ULP slack also applies (a candidate format with at most 10
    mantissa bits), the ULP slack takes the element errors, and the
    integer-grid flip count still applies (see `integer_lsb_slack`).

    Args:
      atol: Absolute tolerance of the caller, or None.
      **overrides: Fields that replace the preset values.

    Returns:
      The config.
    """
    kwargs: dict[str, Any] = dict(
        min_sqnr_db=_SCALED_MIN_SQNR_DB,
        gate_math=GATE_MATH_SIX_GATE_V1,
        block_margin_slope_db=_SCALED_BLOCK_MARGIN_SLOPE_DB,
        block_margin_cap_db=_SCALED_BLOCK_MARGIN_CAP_DB,
        ulp_tie_slack=True,
        integer_lsb_slack=bool(
            atol is not None and math.isfinite(atol) and atol >= 1.0
        ),
        format_aware_checks=True,
    )
    kwargs.update(overrides)
    return cls(**kwargs)

  @classmethod
  def from_options(
      cls,
      *,
      min_sqnr_db: float | str | None = None,
      alpha: float = DEFAULT_ALPHA,
      strict: bool = True,
      preset: str | None = None,
  ) -> "SqnrConfig":
    """Builds a config from flat CLI or flag values.

    Args:
      min_sqnr_db: The global floor. None means not given: the default floor of
        the preset, AUTO for GATE_MATH_DERIVED and DEFAULT_MIN_SQNR_DB for
        GATE_MATH_SIX_GATE_V1. AUTO ("auto") means AUTO under every preset. A
        float or a numeric string sets that floor.
      alpha: See the class attribute.
      strict: See the class attribute.
      preset: None or GATE_MATH_DERIVED for the default math,
        GATE_MATH_SIX_GATE_V1 for the fixed-constant preset.

    Returns:
      The config.

    Raises:
      ValueError: If a value is not valid.
    """
    if isinstance(min_sqnr_db, str) and min_sqnr_db != AUTO:
      try:
        min_sqnr_db = float(min_sqnr_db)
      except ValueError as e:
        raise ValueError(
            f"min_sqnr_db={min_sqnr_db!r} must be a float or {AUTO!r}."
        ) from e
    kw: dict[str, Any] = dict(alpha=alpha, strict=strict)
    if min_sqnr_db is not None:
      kw["min_sqnr_db"] = min_sqnr_db
    if preset in (None, GATE_MATH_DERIVED):
      return cls(**kw)
    if preset == GATE_MATH_SIX_GATE_V1:
      return cls.six_gate_v1(**kw)
    raise ValueError(f"preset={preset!r} not in {sorted(_GATE_MATHS)}.")


@dataclasses.dataclass(frozen=True)
class SqnrLeafReport:
  """SQNR result for one output leaf. Metric fields are None when not measured.

  All dB values use S(a, b) = 10*log10(sum(b**2) / sum((a - b)**2)), with y the
  reference, c the candidate and o the oracle.

  Attributes:
    path: Leaf name.
    dtype: Reference dtype name.
    status: One of STATUS_ORDER.
    passed: The verdict.
    threshold_db: The global SQNR floor.
    threshold_source: THRESHOLD_SOURCE_EXPLICIT, THRESHOLD_SOURCE_DEFAULT, or
      THRESHOLD_SOURCE_AUTO_PREFIX plus the derivation.
    gate_math: The check family of the config.
    sqnr_db: S(c, y) over finite elements.
    centered_snr_db: SNR after removal of the leaf mean of y and of c - y.
    min_block_sqnr_db: Worst S over blocks.
    min_ac_snr_db: Worst high-frequency (AC) SNR.
    min_delta_sqnr_db: Worst S(c - x, y - x) over input views x.
    peak_error_rms_ratio: Peak element error over the allowed noise RMS.
    max_block_noise_ratio_db: Worst block noise ratio (derived checks).
    max_error_ulp: Largest error in ULP (derived checks).
    max_column_noise_ratio_db: Noise ratio of the worst column (derived checks).
      None when no column is tested.
    isolated_error_p: p-value of the isolated-spike test (derived checks). None
      when the test does not run.
    oracle_sqnr_db: S(c, o).
    reference_oracle_sqnr_db: S(y, o).
    oracle_delta_db: oracle_sqnr_db - reference_oracle_sqnr_db.
    best_fit_scale: <c, y> / <y, y>.
    si_snr_db: Scale-invariant SNR of c against y.
    cosine_similarity: <c, y> / (|c| |y|). Report only.
    failed_reasons: One message per failed check.
    warnings: Messages that do not change the verdict.
  """

  path: str
  dtype: str
  status: str
  passed: bool
  threshold_db: float | None
  threshold_source: str
  gate_math: str
  sqnr_db: float | None = None
  centered_snr_db: float | None = None
  min_block_sqnr_db: float | None = None
  min_ac_snr_db: float | None = None
  min_delta_sqnr_db: float | None = None
  peak_error_rms_ratio: float | None = None
  max_block_noise_ratio_db: float | None = None
  max_error_ulp: float | None = None
  max_column_noise_ratio_db: float | None = None
  isolated_error_p: float | None = None
  oracle_sqnr_db: float | None = None
  reference_oracle_sqnr_db: float | None = None
  oracle_delta_db: float | None = None
  best_fit_scale: float | None = None
  si_snr_db: float | None = None
  cosine_similarity: float | None = None
  failed_reasons: tuple[str, ...] = ()
  warnings: tuple[str, ...] = ()

  def to_dict(self) -> dict[str, Any]:
    """Returns a JSON-safe dict. The status key is named `sqnr_status`."""
    d = dataclasses.asdict(self)
    d["sqnr_status"] = d.pop("status")
    d["failed_reasons"] = list(self.failed_reasons)
    d["warnings"] = list(self.warnings)
    return d


def default_read(x: Any, sl: tuple[slice, ...]) -> np.ndarray:
  """Returns x[sl] as a host NumPy array."""
  return np.asarray(x[sl] if sl else x)


def _device_backend(arrays: Iterable[Any]) -> Any:
  """Returns the device backend module for the arrays of a leaf, or None.

  The backend follows the array types (`sqnr_stats.leaf_backend`), and this
  imports no framework. None means the NumPy path: host arrays, or device
  arrays whose backend module is not available. `default_read` reads those.

  Args:
    arrays: The reference, candidate, input view and oracle arrays.
  """
  name = sqnr_stats.leaf_backend(arrays)
  if name == sqnr_stats.BACKEND_NUMPY:
    return None
  return sqnr_stats.load_backend(name)


def _precision_bits(dtype_name: str) -> int | None:
  try:
    return int(ml_dtypes.finfo(np.dtype(dtype_name)).nmant) + 1
  except (TypeError, ValueError):
    return None


def _format_sqnr_db(name: str) -> float | None:
  """Returns the SQNR of one rounding into a named format, or None."""
  key = name.lower()
  if key in _BLOCK_SCALED_SQNR_DB:
    return _BLOCK_SCALED_SQNR_DB[key]
  p = _precision_bits(name)
  if p is None or p >= _FLOAT32_PRECISION_BITS:
    return None
  canon = str(np.dtype(name))
  if canon in _UNSCALED_SQNR_DB:
    return _UNSCALED_SQNR_DB[canon]
  return _DB_PER_BIT * p + _DB_OFFSET


def expected_sqnr_db(precision: PrecisionSpec) -> tuple[float, str] | None:
  """Returns (expected SQNR in dB, derivation), or None if no format is known.

  Each rounding source is one round-to-nearest into a format narrower than
  float32: each operand dtype, the output dtype, and the accumulator. Format
  SQNR is 6.02 p + 7.44 dB (Widrow and Kollar) for p significand bits, or the
  simulated value for block-scaled formats and float4_e2m1fn. Independent
  sources add in noise power: E = -10*log10(sum(10**(-S_i / 10))). An
  accumulator narrower than float32 with reduction length K adds the source
  S_acc - 10*log10(K / K0) with K0 = 2 (probabilistic sqrt(K) growth, Higham
  and Mary 2019). Formats wider than float32 and integer formats add no
  source.

  Args:
    precision: The rounding sources.

  Returns:
    (E, derivation). The derivation lists each term as `name:dB` joined by
    `+`, then `=E dB`. None when no source is narrower than float32.
  """
  names = list(precision.operand_dtypes)
  if precision.output_dtype:
    names.append(precision.output_dtype)
  terms: list[tuple[str, float]] = []
  for name in names:
    db = _format_sqnr_db(name)
    if db is not None:
      terms.append((name, db))
  if precision.accumulator_dtype:
    db = _format_sqnr_db(precision.accumulator_dtype)
    if db is not None:
      label = f"acc_{precision.accumulator_dtype}"
      k = precision.reduction_length
      if k is not None and k > _ACCUMULATOR_K0:
        db -= 10.0 * math.log10(k / _ACCUMULATOR_K0)
        label += f"(K={k},K0={_ACCUMULATOR_K0})"
      terms.append((label, db))
  if not terms:
    return None
  noise = sum(10.0 ** (-db / 10.0) for _, db in terms)
  e_db = -10.0 * math.log10(noise)
  derivation = "+".join(f"{n}:{db:.1f}" for n, db in terms)
  return e_db, f"{derivation}={e_db:.1f}dB"


def _narrow_integer(dt: Any) -> bool:
  """Tells if dt is an integer dtype with fewer bits than float32 precision.

  A b-bit integer resolves 1 in 2**(b - 1) of its range, so from 32 bits up it
  is as fine as float32 (24 bits). int32 and int64 inputs are then indices,
  lengths or exact accumulators, not a rounding source. bool is a mask.

  Args:
    dt: A dtype.

  Returns:
    True for int16, int8, int4, int2 and the unsigned forms.
  """
  dt = np.dtype(dt)
  if dt == np.bool_ or not _is_discrete(dt):
    return False
  return int(ml_dtypes.iinfo(dt).bits) < _FLOAT32_PRECISION_BITS


def _integer_formats(precision: PrecisionSpec | None) -> tuple[str, ...]:
  """Returns the names in precision that are narrow integer formats.

  The operand dtypes, the output dtype and the accumulator dtype are scanned,
  in that order. The rule is `_narrow_integer`, the same as in
  `precision_from_dtypes`, so a hand-built spec and a spec from dtypes give
  the same floor. int32 and int64 are exact, so they are not in the result.
  Each name is listed once.

  Args:
    precision: The rounding sources, or None.
  """
  if precision is None:
    return ()
  out = []
  for name in (
      *precision.operand_dtypes,
      precision.output_dtype,
      precision.accumulator_dtype,
  ):
    if name is None or name.lower() in BLOCK_SCALED_FORMATS:
      continue
    try:
      dt = np.dtype(name)
    except TypeError:
      continue
    if _narrow_integer(dt) and name not in out:
      out.append(name)
  return tuple(out)


def _chain_term_db(precision: PrecisionSpec) -> float:
  """Returns 10*log10(L) for L = precision.chained_roundings.

  AUTO takes this term off the floor. An explicit or a default floor does not
  use it.

  Args:
    precision: The rounding sources.
  """
  return 10.0 * math.log10(precision.chained_roundings)


def resolve_threshold(
    config: SqnrConfig, precision: PrecisionSpec | None = None
) -> tuple[float, str]:
  """Returns (threshold_db, threshold_source) for a config.

  AUTO does not model integer quantization. With a narrow integer format
  (fewer than 24 bits, for example int16, int8 or int4) as an operand, output
  or accumulator dtype, AUTO falls back to DEFAULT_MIN_SQNR_DB, and
  `audit_leaf` adds a warning that asks for an explicit min_sqnr_db.

  The AUTO floor is E - auto_margin_db - 10*log10(L), with E the expected SQNR
  (`expected_sqnr_db`) and L = precision.chained_roundings. An explicit or a
  default floor does not use L.

  Args:
    config: The policy.
    precision: Rounding sources for AUTO.

  Raises:
    ValueError: If the AUTO floor is not positive, for example from a narrow
      accumulator with a large reduction length. It is also raised for a
      discrete leaf, whose floor is not used.
  """
  if config.min_sqnr_db != AUTO:
    return float(config.min_sqnr_db), THRESHOLD_SOURCE_EXPLICIT
  if _integer_formats(precision):
    return DEFAULT_MIN_SQNR_DB, THRESHOLD_SOURCE_DEFAULT
  if precision is None or (exp := expected_sqnr_db(precision)) is None:
    return DEFAULT_MIN_SQNR_DB, THRESHOLD_SOURCE_DEFAULT
  e_db, derivation = exp
  margin = config.auto_margin_db
  margin_text = f"{margin:g}dB"
  chain_db = _chain_term_db(precision)
  if chain_db:
    margin_text += f"-chain(L={precision.chained_roundings}):{chain_db:.1f}dB"
  floor = e_db - margin - chain_db
  # The same rule as for an explicit min_sqnr_db: a floor <= 0 dB passes any
  # candidate on the global floor.
  if floor <= 0.0:
    acc_note = (
        " The accumulator term is checked up to K = 65536."
        if "acc_" in derivation
        else ""
    )
    raise ValueError(
        f"AUTO floor {floor:.1f} dB ({derivation} - {margin_text}) is not"
        f" positive.{acc_note} Pass an explicit min_sqnr_db."
    )
  return (
      floor,
      f"{THRESHOLD_SOURCE_AUTO_PREFIX}{derivation}-{margin_text}",
  )


def _dtype_name(dtype: Any) -> str:
  """Returns the canonical name of a dtype, or a format name unchanged."""
  if isinstance(dtype, str) and dtype.lower() in BLOCK_SCALED_FORMATS:
    return dtype.lower()
  return str(np.dtype(dtype))


def _numeric_format_name(dtype: Any) -> str | None:
  """`_dtype_name`, or None for a dtype that is not a numeric format.

  The dtype is not parsed again from its name: the name of a structured or
  subarray dtype is not a valid `np.dtype` argument.

  Args:
    dtype: A dtype, dtype name or block-scaled format name.

  Returns:
    The canonical name, or None for a non-numeric dtype.

  Raises:
    TypeError: If `dtype` is not a valid dtype.
  """
  if isinstance(dtype, str) and dtype.lower() in BLOCK_SCALED_FORMATS:
    return dtype.lower()
  dt = np.dtype(dtype)
  return str(dt) if _numeric_dtype(dt) else None


def _narrower_than_float32(name: str) -> bool:
  """True for block-scaled formats, narrow integers and narrow floats."""
  if name.lower() in BLOCK_SCALED_FORMATS:
    return True
  dt = np.dtype(name)
  if _is_discrete(dt):
    return _narrow_integer(dt)
  p = _precision_bits(name)
  return p is not None and p < _FLOAT32_PRECISION_BITS


def precision_from_dtypes(
    reference_dtype: Any,
    candidate_dtype: Any,
    input_dtypes: Sequence[Any] = (),
    accumulator_dtype: Any = None,
    reduction_length: int | None = None,
) -> PrecisionSpec:
  """Returns the PrecisionSpec of a kernel from its dtypes.

  Use this one rule wherever a PrecisionSpec is built, so that every caller
  gets the same AUTO floor:
    - operand_dtypes: the input dtypes narrower than float32, in order. These
      include integer formats with fewer than 24 bits (int16, int8, int4,
      int2 and the unsigned forms), so that AUTO falls back to the default
      floor with a warning. Wider inputs add no rounding source: float32,
      float64, and int32 or int64 inputs such as indices, lengths or group
      sizes. bool inputs are masks and are left out too.
    - output_dtype: the candidate dtype, which is the format that the kernel
      rounds its output to.
    - accumulator_dtype and reduction_length: as given.
  A candidate or accumulator dtype that is not a float, complex, integer or
  bool dtype (for example object, str, structured or subarray) gives None. It
  adds no rounding source, and the audit fails such a leaf on its dtype. An
  input dtype of that kind is left out of operand_dtypes for the same reason.

  Args:
    reference_dtype: Dtype of the reference output. It is not a rounding source
      of the candidate, and only its validity is checked.
    candidate_dtype: Dtype of the candidate output.
    input_dtypes: Dtypes of the kernel inputs. Names in BLOCK_SCALED_FORMATS are
      accepted too.
    accumulator_dtype: Accumulator dtype, or None for float32.
    reduction_length: Reduction length K of the main contraction, or None.

  Returns:
    The PrecisionSpec.

  Raises:
    TypeError: If a dtype is not valid.
    ValueError: If reduction_length is not None or an int >= 1.
  """
  _dtype_name(reference_dtype)
  operands = tuple(
      name
      for name in (_numeric_format_name(d) for d in input_dtypes)
      if name is not None and _narrower_than_float32(name)
  )
  return PrecisionSpec(
      operand_dtypes=operands,
      output_dtype=_numeric_format_name(candidate_dtype),
      reduction_length=reduction_length,
      accumulator_dtype=(
          None
          if accumulator_dtype is None
          else _numeric_format_name(accumulator_dtype)
      ),
  )


def contraction_energy(spec: str, *operands: Any) -> Any:
  """Returns the `input_energy` of `audit_leaf` for an einsum output.

  For out = einsum(spec, *operands), the energy is einsum(spec) of the
  squared operands: for a matmul out[m, n] = sum_k a[m, k] b[k, n], it is
  sum_k a[m, k]**2 b[k, n]**2. The rounding error of the operands and of the
  sum scales with it, also where the terms cancel. The cost is one more
  einsum.

  Host operands give a float64 NumPy array (|x|**2 for complex operands), so
  the energy of float32 operands does not overflow. JAX or PyTorch operands
  stay on their devices: the backend module of their type
  (`sqnr_stats.leaf_backend`) computes the einsum, in float32 for JAX and in
  float64 for PyTorch on the CPU and CUDA.

  Args:
    spec: The einsum subscripts of the output, for example "mk,kn->mn".
    *operands: The operands, in the order of `spec`.

  Returns:
    An array with the output shape.
  """
  if (device := _device_backend(operands)) is not None:
    return device.contraction_energy(spec, *operands)
  squares = []
  for x in operands:
    a = np.asarray(x)
    if np.iscomplexobj(a):
      a = np.abs(a.astype(np.complex128))
    else:
      a = a.astype(np.float64)
    squares.append(a * a)
  return np.asarray(np.einsum(spec, *squares, optimize=True), np.float64)


def _db(num: float, den: float) -> float:
  if den <= 0.0:
    return math.inf
  return -math.inf if num <= 0.0 else 10.0 * (math.log10(num) - math.log10(den))


def _fmt2(x: float) -> str:
  """Returns x with 2 decimals for a failed reason.

  A value that rounds to zero prints as 0.00, not -0.00. The device and host
  sums of a leaf can differ in the last bits, so a value near zero can have
  either sign. This keeps the reason text the same on both paths.

  Args:
    x: The value to print.
  """
  s = f"{x:.2f}"
  return "0.00" if s == "-0.00" else s


def _min_db(num: np.ndarray, den: np.ndarray) -> float:
  """Smallest 10 log10(num / den), with the same edge cases as `_db`."""
  with np.errstate(all="ignore"):
    v = np.where(
        den <= 0.0,
        math.inf,
        np.where(
            num <= 0.0,
            -math.inf,
            10.0 * np.log10(num) - 10.0 * np.log10(den),
        ),
    )
  return float(np.min(v))


def _window_chunks(a: np.ndarray, w: int) -> np.ndarray:
  """Splits axis 0 into windows of w. The last window overlaps the previous.

  Args:
    a: Array with the window axis first.
    w: Window length.

  Returns:
    Shape (n_windows, w) + a.shape[1:], or a[None] when a.shape[0] <= w.
  """
  n = a.shape[0]
  if n <= w:
    return a[None]
  nf = (n // w) * w
  out = a[:nf].reshape((-1, w) + a.shape[1:])
  if nf == n:
    return out
  return np.concatenate([out, a[n - w :][None]], axis=0)


def _finite_or_none(v: float | None) -> float | None:
  return float(v) if v is not None and math.isfinite(v) else None


def _is_discrete(dt: Any) -> bool:
  """True for bool and integer dtypes, including ml_dtypes int2 and int4."""
  dt = np.dtype(dt)
  if dt == np.bool_:
    return True
  try:
    ml_dtypes.iinfo(dt)
  except (TypeError, ValueError):
    return False
  return True


def _discrete_leaf(dtypes: Iterable[Any]) -> bool:
  """True if a leaf with these reference and candidate dtypes is discrete.

  A discrete leaf has a bool or integer reference or candidate dtype. It goes
  to the discrete rule in `_dtype_report` (equal dtypes and equal values).

  Args:
    dtypes: The reference and candidate dtypes of every shard.

  Returns:
    True if any dtype is bool or integer.
  """
  return any(_is_discrete(dt) for dt in dtypes)


def _is_complex(dt: Any) -> bool:
  return bool(np.issubdtype(np.dtype(dt), np.complexfloating))


def _eps_sq(dt: Any) -> float | None:
  """Returns finfo(dt).eps**2 for float and complex dtypes, else None."""
  if _is_discrete(dt):
    return None
  try:
    return float(ml_dtypes.finfo(np.dtype(dt)).eps) ** 2
  except (TypeError, ValueError):
    return None


def _shape_dtype(
    x: Any, read: Callable[..., Any]
) -> tuple[tuple[int, ...], np.dtype]:
  """Returns (shape, dtype) of x without a full read when x has metadata."""
  shape = getattr(x, "shape", None)
  dtype = getattr(x, "dtype", None)
  if shape is None or dtype is None:
    a = np.asarray(x)
    return a.shape, a.dtype
  shape = tuple(int(d) for d in shape)
  try:
    return shape, np.dtype(dtype)
  except TypeError:
    probe = tuple(slice(0, min(1, d)) for d in shape)
    return shape, np.asarray(read(x, probe)).dtype


class _Reader:
  """Wraps a `read` callback so that it also reads `sqnr_stats.TileSource`.

  A TileSource is a lazy transpose or a shard box of an array.
  """

  def __init__(self, read: Callable[[Any, tuple[slice, ...]], Any]):
    self._read = read

  def __call__(self, x: Any, sl: tuple[slice, ...]) -> np.ndarray:
    if isinstance(x, sqnr_stats.TileSource):
      return x.read(self._read, sl)
    return np.asarray(self._read(x, sl))


def _reader(
    read: Callable[[Any, tuple[slice, ...]], Any],
) -> Callable[[Any, tuple[slice, ...]], np.ndarray]:
  return read if isinstance(read, _Reader) else _Reader(read)


def _tile_slices(
    shape: tuple[int, ...], block: int
) -> tuple[list[tuple[slice, ...]], list[tuple[slice, ...]]]:
  """Returns disjoint and 1-element-overlapping tile slices for shape.

  A leaf with at most _TILE_ELEMENTS elements is one tile, given as (). Larger
  leaves are split along the leading axes first, then along the two minor
  axes (larger first), with steps rounded down to a multiple of `block`. The
  overlapping tiles extend one element back along the last two split axes, so
  neighbor checks see each tile edge. A short last tile extends back to one
  full block. The core sums and the six_gate_v1 checks use this plan, so that
  the preset keeps the tiles of the gates that it ports. The derived checks
  use `_row_tile_slices`.

  Args:
    shape: Shard shape.
    block: Block size along the minor axes.
  """
  if math.prod(shape) <= _TILE_ELEMENTS:
    return [()], [()]
  ndim = len(shape)
  steps = list(shape)
  order = list(range(max(0, ndim - 2))) + sorted(
      range(max(0, ndim - 2), ndim), key=lambda k: shape[k], reverse=True
  )
  for k in order:
    cur = math.prod(steps)
    if cur <= _TILE_ELEMENTS:
      break
    rem = cur // max(steps[k], 1)
    q = max(1, _TILE_ELEMENTS // max(rem, 1))
    if q < steps[k]:
      steps[k] = max(block, (q // block) * block) if q >= block else q
  gt1 = [i for i, s in enumerate(steps) if s > 1]
  ov_set = set(gt1[-2:])
  if len(ov_set) < 2:
    split = [i for i, (s, d) in enumerate(zip(steps, shape)) if s < d]
    if split:
      ov_set.add(split[-1])
  d_axes, o_axes = [], []
  for k, (dim, step) in enumerate(zip(shape, steps)):
    if step >= dim:
      d_axes.append((slice(None),))
      o_axes.append((slice(None),))
      continue
    ds, os_k = [], []
    for i0 in range(0, dim, step):
      i1 = min(i0 + step, dim)
      if i1 - i0 < block <= dim and step >= block:
        ov0 = dim - block
      elif k in ov_set:
        ov0 = max(0, i0 - 1)
      else:
        ov0 = i0
      ds.append(slice(i0, i1))
      os_k.append(slice(ov0, i1))
    d_axes.append(tuple(ds))
    o_axes.append(tuple(os_k))
  return list(itertools.product(*d_axes)), list(itertools.product(*o_axes))


def _row_tile_slices(
    shape: tuple[int, ...], block: int
) -> list[tuple[slice, ...]]:
  """Returns disjoint, row-contiguous tile slices for the derived checks.

  A leaf with at most _TILE_ELEMENTS elements is one tile, given as (). Larger
  leaves are split along the leading axes first, then along the rows (axis
  -2). The last axis is split only when two full rows do not fit in a tile.
  Then a tile has two rows, and its length is a multiple of `block` and of
  every BLOCK_SCALED_FORMATS block. Thus each tile reads contiguous rows, the
  scale blocks of a tile start at the same columns as in the leaf, and a tile
  has two or more rows and columns when the shard has them. A last piece of
  one row or one column joins the piece before it. When the alignment is at
  most _TILE_ELEMENTS // 2, a tile holds at most 1.5 * _TILE_ELEMENTS + 3
  elements.

  Args:
    shape: Shard shape.
    block: Block size along the last axis.
  """
  if math.prod(shape) <= _TILE_ELEMENTS:
    return [()]
  align = math.lcm(block, *(b for _, b in BLOCK_SCALED_FORMATS.values()))
  ndim = len(shape)
  steps = list(shape)
  for k in range(ndim):
    cur = math.prod(steps)
    if cur <= _TILE_ELEMENTS:
      break
    q = _TILE_ELEMENTS // (cur // steps[k])
    if k == ndim - 1:
      q = max(align, (q // align) * align)
    elif k == ndim - 2:
      q = max(2, q)
    steps[k] = min(steps[k], max(1, q))
  axes: list[tuple[slice, ...]] = []
  for k, (dim, step) in enumerate(zip(shape, steps)):
    starts = list(range(0, dim, step))
    if k >= ndim - 2 and len(starts) > 1 and dim - starts[-1] < 2:
      starts.pop()
    ends = starts[1:] + [dim]
    axes.append(tuple(slice(i0, i1) for i0, i1 in zip(starts, ends)))
  return list(itertools.product(*axes))


def _leaf_tiles(
    shapes: Sequence[tuple[int, ...]], block: int
) -> tuple[
    list[tuple[int, tuple[slice, ...]]], list[tuple[int, tuple[slice, ...]]]
]:
  """Returns (shard index, slices) disjoint and overlapping tiles of a leaf."""
  d_tiles: list[tuple[int, tuple[slice, ...]]] = []
  o_tiles: list[tuple[int, tuple[slice, ...]]] = []
  for s_i, shape in enumerate(shapes):
    ds, os_i = _tile_slices(shape, block)
    d_tiles.extend((s_i, sl) for sl in ds)
    o_tiles.extend((s_i, sl) for sl in os_i)
  return d_tiles, o_tiles


@dataclasses.dataclass(frozen=True)
class _LeafContext:
  """Data that the checks read. Built once per leaf by `_build_context`.

  Sums are float64 over elements where both reference and candidate are
  finite, after scaling by 2**-shift. Complex leaves are split into a trailing
  axis of size 2 (real, imag) by `as_real`. A "component" is one entry of that
  axis. An "element" is finite when all its components are finite.

  Attributes:
    pairs: The (reference, candidate) shards.
    read: The accessor from `audit_leaf`, wrapped so that it also reads the lazy
      transposed input views. Use it for every array access.
    disjoint_tiles: (shard index, slices) that cover each shard once.
    overlap_tiles: (shard index, slices) with a 1-element overlap on the two
      minor split axes, for checks that look at neighbors.
    row_tiles: (shard index, slices) from `_row_tile_slices` that cover each
      shard once, for the derived checks.
    input_views: Input views that pass the filter (one array per shard each,
      same shard shapes, float or discrete dtype, same complexness). For a
      single-shard leaf, a square view is followed by its lazy transpose.
    cand_dtype: Candidate dtype.
    is_complex: True for complex leaves.
    eps_sq: finfo(reference dtype).eps ** 2.
    full_n: Total element count over shards.
    shift: Power-of-two prescale exponent (frexp of the max magnitude of the
      reference and the candidate).
    sig: Sum of y**2 (y = scaled reference), over finite components.
    err: Sum of e**2 (e = scaled candidate - y), over finite components.
    n_finite: Count of finite scalar components.
    max_abs_err: Max |e| (scaled), over finite components.
    sqnr_db: 10 log10(sig / err).
    threshold_db: The resolved global floor.
    precision: The PrecisionSpec used for the threshold.
    block_size: Block size from the config. The tiles align to it.
    n_elements: Count of finite elements.
    centered_sig: Sum over components of the centered sum of squares of y over
      finite elements (n_elements * variance).
    centered_cand: The same for the scaled candidate c.
    centered_err: The same for e.
    gmsq: Mean squared element magnitude of y: the sum of y**2 over finite
      elements divided by n_elements, or sig / n_finite when no element is
      finite in all components.
    rel_eac: Centered error energy over the sum of y**2 over finite elements
      (err / sig as a fallback). With n_elements <= 1 it uses the uncentered
      error energy.
    sum_ey: Sum of e * y over finite components.
    cand_sq: Sum of c**2 (c = scaled candidate), over finite components.
    sum_cy: Sum of c * y over finite components.
    ref_max: Max |reference| over finite components (unscaled).
    cand_max: Max |candidate| over finite components (unscaled).
    runner: The `sqnr_stats.DeviceRunner` of device arrays, or None. The
      fixed-shape passes use it, and the other checks use `read`.
    local_floor_db: The floor that the local checks take their bounds from, or
      None for threshold_db. It is threshold_db without the term of
      PrecisionSpec.chained_roundings (`_chain_term_db`), so that L lowers only
      the global floor.
    input_energy: The `input_energy` of `audit_leaf`, one array per shard with
      the shard shape, or None.
  """

  pairs: Sequence[tuple[Any, Any]]
  read: Callable[[Any, tuple[slice, ...]], np.ndarray]
  disjoint_tiles: Sequence[tuple[int, tuple[slice, ...]]]
  overlap_tiles: Sequence[tuple[int, tuple[slice, ...]]]
  row_tiles: Sequence[tuple[int, tuple[slice, ...]]]
  input_views: Sequence[Sequence[Any]]
  cand_dtype: Any
  is_complex: bool
  eps_sq: float
  full_n: int
  shift: int
  sig: float
  err: float
  n_finite: int
  max_abs_err: float
  sqnr_db: float
  threshold_db: float
  precision: "PrecisionSpec"
  block_size: int = DEFAULT_BLOCK_SIZE
  n_elements: int = 0
  centered_sig: float = 0.0
  centered_cand: float = 0.0
  centered_err: float = 0.0
  gmsq: float = 0.0
  rel_eac: float = 0.0
  sum_ey: float = 0.0
  cand_sq: float = 0.0
  sum_cy: float = 0.0
  ref_max: float = 0.0
  cand_max: float = 0.0
  runner: sqnr_stats.DeviceRunner | None = None
  local_floor_db: float | None = None
  input_energy: Sequence[Any] | None = None

  @property
  def check_floor_db(self) -> float:
    """local_floor_db, or threshold_db when it is None."""
    if self.local_floor_db is None:
      return self.threshold_db
    return self.local_floor_db


@dataclasses.dataclass(frozen=True)
class _CheckOutcome:
  """What a check family returns.

  Attributes:
    metrics: Values for any of METRIC_KEYS that the family measures.
    reasons: One message per failed check, prefixed with the leaf name.
  """

  metrics: dict[str, float | None] = dataclasses.field(default_factory=dict)
  reasons: tuple[str, ...] = ()


_F64_EXP_MASK = np.uint64(0x7FF0000000000000)


def as_real(a: Any) -> np.ndarray:
  """Returns float64 data with a trailing (real[, imag]) axis."""
  with np.errstate(all="ignore"):
    if np.iscomplexobj(a):
      c = np.asarray(a, dtype=np.complex128)
      return np.stack([np.real(c), np.imag(c)], axis=-1)
    return np.asarray(a, dtype=np.float64)[..., None]


@dataclasses.dataclass(frozen=True)
class _LeafScan:
  """Result of the first pass over a leaf: finite counts and magnitudes.

  n_finite and n_non_finite count components, n_elements counts elements.
  """

  n_finite: int
  n_elements: int
  ref_max: float
  cand_max: float
  n_non_finite: int


def _scan_leaf(
    pairs: Sequence[tuple[Any, Any]],
    read: Callable[[Any, tuple[slice, ...]], np.ndarray],
    d_tiles: Sequence[tuple[int, tuple[slice, ...]]],
    runner: sqnr_stats.DeviceRunner | None = None,
) -> _LeafScan | None:
  """First pass. Returns None when the non-finite masks differ.

  NaN, +Inf and -Inf must sit at the same components in both arrays.

  Args:
    pairs: The (reference, candidate) shards.
    read: The accessor.
    d_tiles: Disjoint tiles of the leaf.
    runner: A `sqnr_stats.DeviceRunner` for device arrays, or None.

  Returns:
    The scan, or None when the non-finite masks differ.
  """
  n_f = n_el = n_nf = 0
  r_max = c_max = 0.0

  def start(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    ref, cand = pairs[s_i]
    if runner is not None and (dt := runner.kernel_dtype(ref, cand)):
      return runner.start_scan(dt, ref, cand, d_sl)
    return None

  def host(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    ref, cand = pairs[s_i]
    return sqnr_stats.scan_tile(
        as_real(read(ref, d_sl)), as_real(read(cand, d_sl))
    )

  for t in sqnr_stats.run_tiles(runner, d_tiles, start, host):
    if t is None:
      return None
    n_nf += t.n_non_finite
    if t.n_finite:
      n_f += t.n_finite
      n_el += t.n_elements
      r_max = max(r_max, t.ref_max)
      c_max = max(c_max, t.cand_max)
  return _LeafScan(n_f, n_el, r_max, c_max, n_nf)


def _per_shard_meta(
    arrs: Sequence[Any],
    shapes: Sequence[tuple[int, ...]],
    read: Callable[[Any, tuple[slice, ...]], np.ndarray],
) -> list[tuple[tuple[int, ...], np.dtype]] | None:
  """Returns (shape, dtype) per array when `arrs` fit the shards, else None.

  The arrays fit when there is one per shard, each can be read and each has
  the shape of its shard. Input views and the input energy use this rule.

  Args:
    arrs: One array per shard.
    shapes: The shard shapes of the leaf.
    read: The accessor.
  """
  if len(arrs) != len(shapes):
    return None
  try:
    metas = [_shape_dtype(a, read) for a in arrs]
  except (TypeError, ValueError):
    return None
  if any(m[0] != s for m, s in zip(metas, shapes)):
    return None
  return metas


def _filter_views(
    input_views: Sequence[Sequence[Any]],
    shapes: Sequence[tuple[int, ...]],
    is_complex: bool,
    full_n: int,
    read: Callable[[Any, tuple[slice, ...]], np.ndarray],
    whole_leaf: bool = True,
) -> list[list[Any]]:
  """Returns the input views that the input-delta checks can use.

  A view qualifies when it has one array per shard with the shard shapes, one
  dtype on every shard, a float dtype (or a discrete dtype on a leaf of more
  than one element), and the leaf complexness. For a single-shard leaf that is
  the whole leaf, a qualifying view with equal minor dimensions is followed by
  its lazy transpose.

  Args:
    input_views: Candidate views, one array per shard each.
    shapes: Shard shapes of the leaf.
    is_complex: Leaf complexness.
    full_n: Element count of the leaf.
    read: The accessor.
    whole_leaf: False when the one shard is a part of a larger leaf, such as the
      one shard of a sharded leaf that this process has. The transpose of a part
      is not inside the part, so it gets no transpose.
  """
  out: list[list[Any]] = []
  for view in input_views:
    arrs = list(view)
    metas = _per_shard_meta(arrs, shapes, read)
    if metas is None:
      continue
    view_dts = {m[1] for m in metas}
    if len(view_dts) != 1:
      continue
    (dt,) = view_dts
    ok_dt = _eps_sq(dt) is not None or (_is_discrete(dt) and full_n > 1)
    if not ok_dt or _is_complex(dt) != is_complex:
      continue
    out.append(arrs)
    shp = metas[0][0]
    # A boxed operand is one shard of a larger leaf. Its transpose is not
    # inside the box.
    boxed = (
        isinstance(arrs[0], sqnr_stats.TileSource) and arrs[0].box is not None
    )
    if (
        len(arrs) == 1
        and whole_leaf
        and not boxed
        and len(shp) >= 2
        and shp[-2] == shp[-1] > 1
    ):
      out.append([sqnr_stats.swapped(arrs[0])])
  return out


def _build_context(
    pairs: Sequence[tuple[Any, Any]],
    read: Callable[[Any, tuple[slice, ...]], np.ndarray],
    input_views: Sequence[Sequence[Any]],
    threshold_db: float,
    precision: PrecisionSpec,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    scan: _LeafScan | None = None,
    runner: sqnr_stats.DeviceRunner | None = None,
    whole_leaf: bool = True,
    local_floor_db: float | None = None,
    input_energy: Sequence[Any] | None = None,
) -> _LeafContext:
  """Builds the _LeafContext with one tiled pass of prescaled float64 sums.

  The caller has applied the leaf rules: shapes match, dtypes are float or
  complex and agree, the non-finite masks match, and the reference has a
  nonzero finite element.

  Args:
    pairs: The (reference, candidate) shards.
    read: The accessor.
    input_views: Candidate input views. They are filtered here.
    threshold_db: The resolved global floor.
    precision: The PrecisionSpec used for the threshold.
    block_size: Block size of the config.
    scan: The first-pass result, if the caller has it.
    runner: A `sqnr_stats.DeviceRunner` for device arrays, or None.
    whole_leaf: False when `pairs` hold a part of a larger leaf. See
      `_filter_views`.
    local_floor_db: The floor of the local checks. See `_LeafContext`.
    input_energy: The checked `input_energy` of `audit_leaf`, or None.

  Returns:
    The context.
  """
  read = _reader(read)
  metas = [_shape_dtype(r, read) for r, _ in pairs]
  shapes = [m[0] for m in metas]
  ref_dt = metas[0][1]
  cand_dt = _shape_dtype(pairs[0][1], read)[1]
  is_cplx = _is_complex(ref_dt)
  d_tiles, o_tiles = _leaf_tiles(shapes, block_size)
  if scan is None:
    scan = _scan_leaf(pairs, read, d_tiles, runner)
    if scan is None:
      raise ValueError("non-finite masks differ")
  full_n = sum(math.prod(s) for s in shapes)
  eps_sq = _eps_sq(ref_dt)
  sh = math.frexp(max(scan.ref_max, scan.cand_max))[1]
  c_dim = 2 if is_cplx else 1
  sig = err = sig_el = err_el = max_e = sum_ey = cand_sq = sum_cy = 0.0
  # Chan et al. pairwise update of the centered sums of squares of (y, c, e)
  # per component. Each tile is shifted by its own minimum first.
  cn = 0
  ca = cmu = cm2 = np.zeros((3, c_dim))

  def start(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    ref, cand = pairs[s_i]
    if runner is not None and (dt := runner.kernel_dtype(ref, cand)):
      return runner.start_core(dt, ref, cand, d_sl, sh)
    return None

  def host(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    ref, cand = pairs[s_i]
    return sqnr_stats.core_tile(
        as_real(read(ref, d_sl)), as_real(read(cand, d_sl)), sh
    )

  for t in sqnr_stats.run_tiles(runner, d_tiles, start, host):
    if t is None:
      continue
    max_e = max(max_e, t.max_abs_err)
    sig += t.sig
    err += t.err
    sum_ey += t.sum_ey
    cand_sq += t.cand_sq
    sum_cy += t.sum_cy
    if (el := t.element) is not None:
      sig_el += el.sig
      err_el += el.err
      nt, at, mut, m2t = el.n, el.minimum, el.mean, el.m2
      if cn == 0:
        cn, ca, cmu, cm2 = nt, at, mut, m2t
      else:
        nn, dl = cn + nt, (at - ca) + (mut - cmu)
        cmu = cmu + dl * (nt / nn)
        cm2 = cm2 + m2t + np.square(dl) * (cn * nt / nn)
        cn = nn
  n_el = scan.n_elements
  eac = float(np.sum(cm2[2])) if n_el > 1 else err_el
  if n_el > 0:
    gmsq = sig_el / float(n_el)
    rel_eac = eac / max(sig_el, 1e-300)
  else:
    gmsq = sig / float(scan.n_finite)
    rel_eac = err / max(sig, 1e-300)
  row_tiles = []
  for s_i, shape in enumerate(shapes):
    row_tiles.extend((s_i, sl) for sl in _row_tile_slices(shape, block_size))
  return _LeafContext(
      pairs=pairs,
      read=read,
      disjoint_tiles=d_tiles,
      overlap_tiles=o_tiles,
      row_tiles=row_tiles,
      input_views=_filter_views(
          input_views, shapes, is_cplx, full_n, read, whole_leaf
      ),
      cand_dtype=cand_dt,
      is_complex=is_cplx,
      eps_sq=0.0 if eps_sq is None else eps_sq,
      full_n=full_n,
      shift=sh,
      sig=sig,
      err=err,
      n_finite=scan.n_finite,
      max_abs_err=max_e,
      sqnr_db=_db(sig, err),
      threshold_db=threshold_db,
      precision=precision,
      block_size=block_size,
      n_elements=n_el,
      centered_sig=float(np.sum(cm2[0])),
      centered_cand=float(np.sum(cm2[1])),
      centered_err=float(np.sum(cm2[2])),
      gmsq=gmsq,
      rel_eac=rel_eac,
      sum_ey=sum_ey,
      cand_sq=cand_sq,
      sum_cy=sum_cy,
      ref_max=scan.ref_max,
      cand_max=scan.cand_max,
      runner=runner,
      local_floor_db=local_floor_db,
      input_energy=input_energy,
  )


def _projection_residual(
    sig: np.ndarray | float,
    cand: np.ndarray | float,
    err: np.ndarray | float,
    *,
    den_floor: float = 1e-300,
) -> np.ndarray:
  """Energy of y that its projection on c leaves, from sums of squares.

  With <y, c> = max((|y|**2 + |c|**2 - |c - y|**2) / 2, 0), the residual is
  |y|**2 - <y, c>**2 / max(|c|**2, den_floor), and |y|**2 where |c|**2 is 0.
  The result is clamped at 0. All inputs broadcast elementwise.

  Args:
    sig: |y|**2.
    cand: |c|**2.
    err: |c - y|**2.
    den_floor: Lowest denominator. Pass 0.0 to divide by |c|**2 itself.

  Returns:
    The residual energy, with the broadcast shape of the inputs.
  """
  sig, cand, err = np.asarray(sig), np.asarray(cand), np.asarray(err)
  cov = np.maximum(0.5 * (sig + cand - err), 0.0)
  with np.errstate(divide="ignore", invalid="ignore"):
    resid = np.where(
        cand > 0.0, sig - cov * cov / np.maximum(cand, den_floor), sig
    )
  return np.maximum(resid, 0.0)


def _input_view_shift(
    ctx: _LeafContext, iv_shards: Sequence[Any]
) -> int | None:
  """Returns the prescale exponent for one input view, or None.

  The view is not usable (None) when one of its components is not finite
  where the reference component is finite.

  Args:
    ctx: The leaf context.
    iv_shards: The view, one array per shard.

  Returns:
    ctx.shift, raised to the frexp exponent of the largest view magnitude
    over finite reference components. None when the view is not usable.
  """
  view_max = 0.0

  def start(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    ref, view = ctx.pairs[s_i][0], iv_shards[s_i]
    if ctx.runner is not None and (dt := ctx.runner.kernel_dtype(ref, view)):
      return ctx.runner.start_view_max(dt, ref, view, d_sl)
    return None

  def host(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    ref, view = ctx.pairs[s_i][0], iv_shards[s_i]
    return sqnr_stats.view_max_tile(
        as_real(ctx.read(ref, d_sl)), as_real(ctx.read(view, d_sl))
    )

  for t_max in sqnr_stats.run_tiles(
      ctx.runner, ctx.disjoint_tiles, start, host
  ):
    if t_max is None:
      return None
    view_max = max(view_max, t_max)
  if view_max == 0.0:
    return ctx.shift
  return max(ctx.shift, math.frexp(view_max)[1])


# --- BEGIN SIX_GATE_V1 CHECKS (port of the fixed-constant gates) ---
# Fixed constants of the six_gate_v1 preset. The names describe each use.
_V1_BLOCK_MARGIN_DB = 6.0  # Block floor: threshold_db - 6 dB.
_V1_AC_MIN_DB = 6.0  # AC survival: every AC SNR must reach 6 dB.
_V1_CENTERED_MIN_DB = 6.0  # Lowest centered floor.
_V1_CENTERED_CORR_DB = 0.5  # Correlation floor when DC dominates.
_V1_MACRO_WINDOW = 1024  # Elements per macro-correlation window.
_V1_MACRO_CORR_DB = 0.2  # Macro-window correlation floor.
_V1_SLICE_CORR_DB = 0.5  # Quiet-slice and complex-part correlation floor.
_V1_PEAK_MAX = 16.0  # Peak error / allowed noise RMS cap.
_V1_FLOOR_FRACTION = 0.0625  # Block signal floor, as a fraction of gmsq.
_V1_DEAD_FRACTION = 1e-12  # Macro windows below this gmsq fraction are dead.
_V1_SLICE_ABS = 1e-12  # Absolute slice floor, as a fraction of gmsq.
_V1_RESOLVE_EPS_FACTOR = 32.0  # Window variance must exceed 32 eps^2 sig.
_V1_RESOLVE_REL = 1e-26  # Variance floor relative to the deviation energy.
_V1_EPS_FACTOR = 16.0  # 16 eps^2: the reference dtype resolution floor.
_V1_TNF_FACTOR = 4.0  # Noise-floor multiple for "high variance" tests.
_V1_REL_EAC_AC = 8.0  # AC window gate: var > min(4 tnf, 8 rel_eac) sig.
# A quarter of the honest centered noise. Gates the macro windows, the
# plaquettes and the centered check.
_V1_REL_EAC_LOW = 0.25
_V1_SLICE_MIN_SAMPLES = 32.0  # Slice correlation band: sqrt(32 / selem).
_V1_SLICE_REL = 0.25  # Lowest slice floor, as a fraction of rel_eac.
_V1_PLAQ_DIFF_RATIO = 64.0  # Plaquette: neighbor energy over 64 x variance.
_V1_COMPLEX_REL = 0.6  # Complex-part floor, as a fraction of rel_eac.
_V1_COMPLEX_ABS = 0.5e-12  # Absolute complex-part floor.
_V1_DELTA_P_FL_DB = 6.0205999  # Input views must be at least 1 bit from y.
_V1_DELTA_MAX_DB = 20.0  # Highest input-delta floor.
_V1_DELTA_MIN_DB = 6.0  # Input-delta floor far from the dtype limit.
_V1_DELTA_LIMIT_DB = 3.0  # Input-delta floor near the dtype limit.
# Slack of the block check (config ulp_tie_slack and integer_lsb_slack). An
# error of one step is a rounding tie, so 1.0001 steps come off each error.
_V1_SLACK_STEPS = 1.0001
_V1_SLACK_MAX_MANT_BITS = 10  # ULP slack only for narrow candidate formats.
_V1_SLACK_ULP_TOL_DB = 1e-3  # Raw block floor: one-ULP SQNR - 1e-3 dB.
# LSB slack: a block with max(4, block_size / 4) or more changed elements
# keeps its raw error, because ties do not change that many elements.
_V1_SLACK_MIN_FLIPS = 4
_V1_SLACK_FLIP_DIVISOR = 4


@dataclasses.dataclass(frozen=True, kw_only=True)
class _V1Slack:
  """Per-element error slack of the block check.

  Attributes:
    mant_bits: Mantissa bits of the candidate format for 1-ULP slack, or None
      for 1-LSB slack on an integer grid.
    min_ulp: Smallest candidate ULP (unscaled). Used for ULP slack only.
    ulp1_db: SQNR of a one-ULP error, -20 log10(eps of the candidate). inf for
      LSB slack.
    normal_min: Smallest normal candidate value (unscaled). The raw block check
      of ULP slack gives each block at least block_size * normal_min**2 of
      signal, so a block in the subnormal range is not graded on 1 ULP.
  """

  mant_bits: int | None
  min_ulp: float = 0.0
  ulp1_db: float = math.inf
  normal_min: float = 0.0


def _v1_block_margin_db(config: SqnrConfig, full_n: int) -> float:
  """Block margin in dB: 6 dB plus the size term of the config."""
  if config.block_margin_slope_db == 0.0:
    return _V1_BLOCK_MARGIN_DB
  decades = math.log10(max(full_n / float(config.block_size), 1.0))
  return _V1_BLOCK_MARGIN_DB + min(
      config.block_margin_cap_db, config.block_margin_slope_db * decades
  )


def _v1_integer_grid(ctx: _LeafContext) -> bool:
  """True when the leaf is real and every finite value is an integer."""
  if ctx.is_complex:
    return False
  for s_i, d_sl in ctx.disjoint_tiles:
    for arr in ctx.pairs[s_i]:
      vals = as_real(ctx.read(arr, d_sl))
      vals = vals[np.isfinite(vals)]
      if not np.array_equal(vals, np.trunc(vals)):
        return False
  return True


def _v1_slack(
    ctx: _LeafContext, config: SqnrConfig, block_floor_db: float
) -> _V1Slack | None:
  """Returns the slack of the block check, or None for no slack."""
  if config.ulp_tie_slack:
    try:
      info = ml_dtypes.finfo(np.dtype(ctx.cand_dtype))
    except (TypeError, ValueError):
      info = None
    if info is not None and (eps := float(info.eps)) > 0.0:
      bits = max(0, round(-math.log2(eps)))
      ulp1_db = -20.0 * math.log10(eps)
      if bits <= _V1_SLACK_MAX_MANT_BITS and block_floor_db > ulp1_db:
        normal = float(info.smallest_normal)
        return _V1Slack(
            mant_bits=bits,
            min_ulp=normal * eps,
            ulp1_db=ulp1_db,
            normal_min=normal,
        )
  if config.integer_lsb_slack and _v1_integer_grid(ctx):
    return _V1Slack(mant_bits=None)
  return None


def _f64_ulp(min_abs: np.ndarray, mant_bits: int, floor: float) -> np.ndarray:
  """Returns max(2**(floor(log2(min_abs)) - mant_bits), floor), floor at 0.

  Bit-identical to `where(min_abs > 0, maximum(ldexp(1.0, frexp(min_abs)[1] -
  (mant_bits + 1)), floor), floor)` for all finite non-negative float64 values
  without per-element libc frexp/ldexp calls.

  Args:
    min_abs: Non-negative finite float64 magnitudes.
    mant_bits: Candidate mantissa bit count (>= 0).
    floor: Scaled minimum ULP (non-negative).
  """
  if 0 <= mant_bits < 1023:
    exp_bits = np.bitwise_and(min_abs.view(np.uint64), _F64_EXP_MASK)
    bias_shift = np.uint64(mant_bits << 52)
    normal_ulp = (exp_bits > bias_shift) & (exp_bits < _F64_EXP_MASK)
    ulp_bits = np.where(normal_ulp, exp_bits - bias_shift, np.uint64(0))
    step = np.maximum(ulp_bits.view(np.float64), floor)
    # Only nonzero float64 values with biased exponent <= mant_bits (below
    # 2**(-1022 + mant_bits)) produce a subnormal ULP; handle them with ldexp.
    if floor < math.ldexp(1.0, -1022) and np.any(
        tiny := (min_abs > 0.0) & ~normal_ulp
    ):
      tiny_ulp = np.ldexp(1.0, np.frexp(min_abs[tiny])[1] - (mant_bits + 1))
      step = step.copy()
      step[tiny] = np.maximum(tiny_ulp, floor)
    return step
  ulp = np.ldexp(1.0, np.frexp(min_abs)[1] - (mant_bits + 1))
  return np.where(min_abs > 0.0, np.maximum(ulp, floor), floor)


def _v1_excess(
    ref_u: np.ndarray,
    cand_u: np.ndarray,
    err_u: np.ndarray,
    slack: _V1Slack,
    shift: int,
    *,
    abs_err: np.ndarray | None = None,
) -> np.ndarray:
  """|err_u| minus the slack, clamped at 0. All arrays are over 2**shift."""
  with np.errstate(over="ignore"):
    if slack.mant_bits is None:
      step = float(np.ldexp(_V1_SLACK_STEPS, -shift))
    else:
      min_abs = np.minimum(np.abs(ref_u), np.abs(cand_u))
      floor = float(np.ldexp(slack.min_ulp, -shift))
      step = _f64_ulp(min_abs, slack.mant_bits, floor)
      step *= _V1_SLACK_STEPS
  mag = np.abs(err_u) if abs_err is None else abs_err
  return np.maximum(mag - step, 0.0)


def _v1_win_stats(
    ycf: np.ndarray, ecf: np.ndarray, w: int, eps_sq: float, gmsq: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Per-window signal, error, centered signal, centered error, resolved."""
  yc, ec = _window_chunks(ycf, w), _window_chunks(ecf, w)
  sig, err = np.sum(np.square(yc), (1, 2)), np.sum(np.square(ec), (1, 2))
  d = yc - np.min(yc, axis=1, keepdims=True)
  var = np.sum(np.square(d - np.mean(d, 1, keepdims=True)), (1, 2))
  dev = np.sum(np.square(d), (1, 2))
  eac = np.sum(np.square(ec - np.mean(ec, 1, keepdims=True)), (1, 2))
  fl = np.maximum(
      _V1_RESOLVE_EPS_FACTOR * eps_sq * np.maximum(sig, w * gmsq),
      _V1_RESOLVE_REL * dev,
  )
  res = (var > fl) & (eac > 0.0)
  return sig, err, var, eac, res


@dataclasses.dataclass(frozen=True)
class _V1Tile:
  """Prescaled data of one tile for the six_gate_v1 checks.

  Attributes:
    ref: Reference over 2**shift, 0 at elements that are not finite.
    cand: Candidate over 2**shift, 0 at elements that are not finite.
    err: cand - ref, 0 at elements that are not finite.
    ref_el: Finite elements of ref, flattened to (n_elements, components).
    cand_el: Finite elements of cand, flattened the same way.
    err_el: Finite elements of err, flattened the same way.
    finite: Mask of finite elements (all components finite).
    all_finite: True when every element of the tile is finite.
    n_elements: Count of finite elements.
    target_noise: Noise-to-signal energy ratio at target_db.
    slack_err: |err| minus the block-check slack, 0 at elements that are not
      finite, or None when the check has no slack.
  """

  ref: np.ndarray
  cand: np.ndarray
  err: np.ndarray
  ref_el: np.ndarray
  cand_el: np.ndarray
  err_el: np.ndarray
  finite: np.ndarray
  all_finite: bool
  n_elements: int
  target_noise: float
  slack_err: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class _V1AxisRows:
  """Tile data with one axis moved last, as rows along that axis.

  Attributes:
    ref: Reference rows, shape (rows, axis length, components).
    cand: Candidate rows, the same shape.
    err: Error rows, the same shape.
    ref_flat: Finite reference elements of all rows, shape (n, components).
    cand_flat: Finite candidate elements, the same shape.
    err_flat: Finite error elements, the same shape.
    slack_flat: Finite elements of tile.slack_err, the same shape, or None.
  """

  ref: np.ndarray
  cand: np.ndarray
  err: np.ndarray
  ref_flat: np.ndarray
  cand_flat: np.ndarray
  err_flat: np.ndarray
  slack_flat: np.ndarray | None = None


def _v1_prepare_tile(
    r_arr: np.ndarray,
    c_arr: np.ndarray,
    ctx: _LeafContext,
    target_db: float,
    slack: _V1Slack | None = None,
) -> _V1Tile | None:
  """Prescales one tile. Returns None when the tile has no error to check."""
  ref_c, cand_c = as_real(r_arr), as_real(c_arr)
  finite = np.isfinite(ref_c) & np.isfinite(cand_c)
  if not np.any(finite):
    return None
  ref_u = np.where(finite, np.ldexp(ref_c, -ctx.shift), 0.0)
  cand_u = np.where(finite, np.ldexp(cand_c, -ctx.shift), 0.0)
  err_u = np.where(finite, cand_u - ref_u, 0.0)
  finite_el = np.all(finite, -1)
  n_el = int(np.count_nonzero(finite_el))
  if float(np.max(np.abs(err_u))) == 0.0 or n_el == 0:
    return None
  all_finite = bool(np.all(finite_el))
  el_mask = finite_el[..., None]
  slack_err = None
  if slack is not None:
    slack_err = _v1_excess(ref_u, cand_u, err_u, slack, ctx.shift)
    slack_err = np.where(el_mask, slack_err, 0.0)
  return _V1Tile(
      ref=ref_u if all_finite else np.where(el_mask, ref_u, 0.0),
      cand=cand_u if all_finite else np.where(el_mask, cand_u, 0.0),
      err=err_u if all_finite else np.where(el_mask, err_u, 0.0),
      ref_el=ref_u[finite_el],
      cand_el=cand_u[finite_el],
      err_el=err_u[finite_el],
      finite=finite_el,
      all_finite=all_finite,
      n_elements=n_el,
      target_noise=10.0 ** (-target_db / 10.0),
      slack_err=slack_err,
  )


def _v1_axis_rows(tile: _V1Tile, axis: int) -> _V1AxisRows:
  """Returns the tile data as rows along `axis`."""
  length, c_dim = tile.finite.shape[axis], tile.ref.shape[-1]
  rows_finite = np.moveaxis(tile.finite, axis, -1).reshape(-1, length)
  ref, cand, err = (
      np.moveaxis(t, axis, -2).reshape(-1, length, c_dim)
      for t in (tile.ref, tile.cand, tile.err)
  )
  if tile.all_finite:
    ref_flat, cand_flat, err_flat = (
        t.reshape(-1, c_dim) for t in (ref, cand, err)
    )
  else:
    ref_flat, cand_flat, err_flat = (
        ref[rows_finite],
        cand[rows_finite],
        err[rows_finite],
    )
  slack_flat = None
  if tile.slack_err is not None:
    slack_rows = np.moveaxis(tile.slack_err, axis, -2).reshape(
        -1, length, c_dim
    )
    slack_flat = (
        slack_rows.reshape(-1, c_dim)
        if tile.all_finite
        else slack_rows[rows_finite]
    )
  return _V1AxisRows(
      ref, cand, err, ref_flat, cand_flat, err_flat, slack_flat=slack_flat
  )


def _v1_is_windowed(n: int, ctx: _LeafContext) -> bool:
  """True when an axis with n finite elements is split into blocks."""
  bs = ctx.block_size
  return not (n < bs or (n == bs and ctx.full_n <= bs))


def _v1_slack_block_err(
    rows: _V1AxisRows,
    ctx: _LeafContext,
    slack: _V1Slack | None,
    b_err: np.ndarray,
) -> np.ndarray | None:
  """Per-block error energy after the slack, or None without slack.

  Args:
    rows: The tile rows along the axis. The axis must be windowed.
    ctx: The leaf context.
    slack: The slack of the block check, or None for no slack.
    b_err: Raw error energy per block of `_v1_win_stats`.

  Returns:
    One value per block of `_v1_win_stats`, or None when slack is None or
    rows has no slack.
  """
  if rows.slack_flat is None or slack is None:
    return None
  bs = ctx.block_size
  ex_err = np.sum(np.square(_window_chunks(rows.slack_flat, bs)), (1, 2))
  if slack.mant_bits is None:
    # Ties change few elements. A block with many changed elements keeps its
    # raw error.
    e_chunks = _window_chunks(rows.err_flat, bs)
    flips = np.sum(np.max(np.abs(e_chunks), axis=2) > 0.0, axis=1)
    many = flips >= max(_V1_SLACK_MIN_FLIPS, bs // _V1_SLACK_FLIP_DIVISOR)
    ex_err = np.where(many, b_err, ex_err)
  return ex_err


def _v1_axis_blocks(
    rows: _V1AxisRows,
    ctx: _LeafContext,
    tile: _V1Tile,
    slack: _V1Slack | None = None,
) -> tuple[float, float, float | None]:
  """Block SQNR and AC SNR along one axis.

  Args:
    rows: The tile rows along the axis.
    ctx: The leaf context.
    tile: The tile.
    slack: The slack of the block check, or None.

  Returns:
    (min block SQNR, inf when no block has error; the same after the slack,
    equal to the first without slack; min AC SNR over the resolved
    high-variance blocks, or None when there is none). With ULP slack, the
    first value gives each block at least the signal of slack.normal_min.
  """
  ref_flat, err_flat = rows.ref_flat, rows.err_flat
  n, bs = ref_flat.shape[0], ctx.block_size
  floor_msq = _V1_FLOOR_FRACTION * ctx.gmsq
  raw_msq = floor_msq
  if slack is not None and slack.mant_bits is not None:
    with np.errstate(over="ignore"):
      normal_u = float(np.ldexp(slack.normal_min, -ctx.shift))
    raw_msq = max(floor_msq, normal_u * normal_u)
  if not _v1_is_windowed(n, ctx):
    # The axis is one short block.
    if n > 0 and (err_e := float(np.sum(np.square(err_flat)))) > 0.0:
      sig_n = float(np.sum(np.square(ref_flat)))
      sig_e = max(sig_n, n * floor_msq)
      raw_db = _db(max(sig_n, n * raw_msq), err_e)
      if rows.slack_flat is None or slack is None:
        return raw_db, raw_db, None
      ex_e = float(np.sum(np.square(rows.slack_flat)))
      if slack.mant_bits is None:
        flips = int(np.count_nonzero(np.max(np.abs(err_flat), axis=-1) > 0.0))
        if flips >= max(
            _V1_SLACK_MIN_FLIPS,
            (n + _V1_SLACK_FLIP_DIVISOR - 1) // _V1_SLACK_FLIP_DIVISOR,
        ):
          ex_e = err_e
      return raw_db, _db(sig_e, ex_e), None
    return math.inf, math.inf, None
  b_sig, b_err, b_var, b_eac, resolved = _v1_win_stats(
      ref_flat, err_flat, bs, ctx.eps_sq, ctx.gmsq
  )
  block_db = math.inf
  if np.any(active := b_err > 0.0):
    block_db = _min_db(np.maximum(b_sig[active], bs * raw_msq), b_err[active])
  slack_db = block_db
  if (ex_err := _v1_slack_block_err(rows, ctx, slack, b_err)) is not None:
    slack_db = math.inf
    if np.any(active):
      slack_db = _min_db(
          np.maximum(b_sig[active], bs * floor_msq), ex_err[active]
      )
  var_floor = min(
      _V1_TNF_FACTOR * tile.target_noise, _V1_REL_EAC_AC * ctx.rel_eac
  )
  resolved = resolved & (b_var > var_floor * np.maximum(b_sig, bs * ctx.gmsq))
  if not np.any(resolved):
    return block_db, slack_db, None
  return block_db, slack_db, _min_db(b_var[resolved], b_eac[resolved])


def _v1_macro_corr(
    rows: _V1AxisRows, ctx: _LeafContext, tile: _V1Tile
) -> float | None:
  """Min correlation SNR over live macro windows along one axis, or None."""
  mw = _V1_MACRO_WINDOW
  if rows.ref_flat.shape[0] < mw:
    return None
  w_sig, _, w_var, w_eac, resolved = _v1_win_stats(
      rows.ref_flat, rows.err_flat, mw, ctx.eps_sq, ctx.gmsq
  )
  cand_w = _window_chunks(rows.cand_flat, mw)
  cand_w = cand_w - np.min(cand_w, axis=1, keepdims=True)
  w_cvar = np.sum(np.square(cand_w - np.mean(cand_w, 1, keepdims=True)), (1, 2))
  var_floor = min(
      _V1_TNF_FACTOR * tile.target_noise, _V1_REL_EAC_LOW * ctx.rel_eac
  ) * np.maximum(w_sig, mw * ctx.gmsq)
  dead_msq = _V1_DEAD_FRACTION * ctx.gmsq
  resolved &= (w_sig > mw * dead_msq) & (w_var > var_floor)
  if not np.any(resolved):
    return None
  resid = _projection_residual(
      w_var[resolved], w_cvar[resolved], w_eac[resolved]
  )
  return _min_db(w_var[resolved], resid)


def _v1_slice_checks(
    rows: _V1AxisRows, slice_n: int, ctx: _LeafContext, tile: _V1Tile
) -> tuple[float | None, float | None]:
  """Checks the slices across one axis of a tile with 2 or more axes.

  Loud slices get an AC SNR. Quiet slices get a projection correlation SNR.

  Args:
    rows: The tile rows along the axis.
    slice_n: Mean count of finite elements per slice.
    ctx: The leaf context.
    tile: The tile.

  Returns:
    (min AC SNR of loud slices or None, min correlation SNR of quiet slices
    or None).
  """
  gmsq, rel_eac, target_noise = ctx.gmsq, ctx.rel_eac, tile.target_noise
  s_sig = np.sum(np.square(rows.ref), (0, 2))
  s_err = np.sum(np.square(rows.err), (0, 2))
  # Honest noise correlates with a short quiet slice by chance. With r the
  # slice signal over the mean noise energy, the 0.5 dB band below fails
  # when the noise projection u ~ N(0, 1 / selem) is under 0.35 - sqrt(r).
  # r >= sqrt(32 / selem) keeps that at least 3.4 sigma away.
  quiet_fl = (
      max(_V1_SLICE_REL, math.sqrt(_V1_SLICE_MIN_SAMPLES / slice_n)) * rel_eac
  )
  live_fl = (
      slice_n * max(_V1_EPS_FACTOR * ctx.eps_sq, quiet_fl, _V1_SLICE_ABS) * gmsq
  )
  live = (s_err > 0.0) & (s_sig > live_fl)
  if not np.any(live):
    return None, None
  loud = live & (
      s_sig > slice_n * _V1_TNF_FACTOR * max(target_noise, rel_eac) * gmsq
  )
  loud_ac = _min_db(s_sig[loud], s_err[loud]) if np.any(loud) else None
  quiet_corr = None
  if np.any(quiet := live & ~loud):
    s_cand = np.sum(np.square(rows.cand), (0, 2))
    resid = _projection_residual(s_sig[quiet], s_cand[quiet], s_err[quiet])
    quiet_corr = _min_db(s_sig[quiet], resid)
  return loud_ac, quiet_corr


def _v1_plaquette_ac(
    tile: _V1Tile, axes: Sequence[int], ctx: _LeafContext
) -> float | None:
  """AC SNR of the 2D second differences over the two minor axes, or None."""
  eps_sq, rel_eac, target_noise = ctx.eps_sq, ctx.rel_eac, tile.target_noise
  finite, c_dim = tile.finite, tile.ref.shape[-1]
  ax0, ax1 = axes[-2], axes[-1]
  perm = [ax for ax in range(finite.ndim) if ax not in (ax0, ax1)] + [ax0, ax1]
  h, w = finite.shape[ax0], finite.shape[ax1]
  fin2 = np.transpose(finite, perm).reshape(-1, h, w)
  ref2 = np.transpose(tile.ref, perm + [finite.ndim]).reshape(-1, h, w, c_dim)
  err2 = np.transpose(tile.err, perm + [finite.ndim]).reshape(-1, h, w, c_dim)
  quad = (
      fin2[:, :-1, :-1] & fin2[:, 1:, :-1] & fin2[:, :-1, 1:] & fin2[:, 1:, 1:]
  )
  if not np.any(quad):
    return None
  quad_c = quad[..., None]
  d2_ref = np.diff(np.diff(ref2, 1, 2), 1, 1)
  d2_err = np.diff(np.diff(err2, 1, 2), 1, 1)
  p_var = 0.25 * float(np.sum(np.square(np.where(quad_c, d2_ref, 0.0))))
  p_err = 0.25 * float(np.sum(np.square(np.where(quad_c, d2_err, 0.0))))
  sq = np.sum(np.square(ref2), -1)
  quad_sq = sq[:, :-1, :-1] + sq[:, 1:, :-1] + sq[:, :-1, 1:] + sq[:, 1:, 1:]
  p_sig = 0.25 * float(np.sum(np.where(quad, quad_sq, 0.0)))
  corner = ref2[:, :-1, :-1]
  nbr_sq = np.square(corner - ref2[:, 1:, :-1]) + np.square(
      corner - ref2[:, :-1, 1:]
  )
  p_dev = 0.5 * float(np.sum(np.where(quad_c, nbr_sq, 0.0)))
  resolved = p_var > max(
      _V1_EPS_FACTOR * eps_sq * p_sig, _V1_RESOLVE_REL * p_dev
  )
  high_var = p_var > _V1_TNF_FACTOR * target_noise * p_sig or (
      p_var > _V1_REL_EAC_LOW * rel_eac * p_sig
      and p_dev > _V1_PLAQ_DIFF_RATIO * p_var
  )
  if p_err > 0.0 and resolved and high_var:
    return _db(p_var, p_err)
  return None


def _v1_complex_parts(
    tile: _V1Tile, ctx: _LeafContext
) -> tuple[list[float], list[float]]:
  """Checks the real and imaginary parts of a complex tile one by one.

  A loud part gets an AC SNR. A quiet part gets a projection correlation SNR.

  Args:
    tile: The tile.
    ctx: The leaf context.

  Returns:
    (AC SNRs of the loud parts, correlation SNRs of the quiet parts).
  """
  ref_el, cand_el, err_el = tile.ref_el, tile.cand_el, tile.err_el
  sig_el = float(np.sum(np.square(ref_el)))
  rel_eac = ctx.rel_eac
  part_fl = (
      max(
          _V1_EPS_FACTOR * ctx.eps_sq,
          _V1_COMPLEX_REL * rel_eac,
          _V1_COMPLEX_ABS,
      )
      * sig_el
  )
  loud_fl = _V1_TNF_FACTOR * max(tile.target_noise, rel_eac) * sig_el
  ac_values: list[float] = []
  corr_values: list[float] = []
  for part in (0, 1):
    p_sig = float(np.sum(np.square(ref_el[:, part])))
    p_err = float(np.sum(np.square(err_el[:, part])))
    if not (p_err > 0.0 and p_sig > part_fl):
      continue
    if p_sig > loud_fl:
      ac_values.append(_db(p_sig, p_err))
    else:
      p_cand = float(np.sum(np.square(cand_el[:, part])))
      resid = _projection_residual(p_sig, p_cand, p_err, den_floor=0.0)
      corr_values.append(_db(p_sig, float(resid)))
  return ac_values, corr_values


def _v1_peak_ratio(tile: _V1Tile, gmsq: float, target_db: float) -> float:
  """Ratio of peak normalized error to allowed noise RMS at target_db."""
  e_mag = np.sqrt(np.sum(np.square(tile.err_el), -1))
  y_mag = np.sqrt(np.sum(np.square(tile.ref_el), -1))
  denom = np.maximum(y_mag, math.sqrt(max(gmsq, 1e-300)))
  max_rel = float(np.max(e_mag / denom))
  lp = -math.inf if max_rel <= 0.0 else math.log10(max_rel) + target_db / 20.0
  return 0.0 if lp < -300.0 else (math.inf if lp > 300.0 else 10.0**lp)


def _v1_worst_corr(
    corrs: Sequence[tuple[float, float]],
) -> tuple[float, float] | None:
  """Returns the (value, floor) pair furthest below its floor, or None.

  The first pair wins a tie.

  Args:
    corrs: (correlation SNR, floor) pairs in check order.
  """
  worst: tuple[float, float] | None = None
  for val, floor in corrs:
    if val < floor and (worst is None or (val - floor) < (worst[0] - worst[1])):
      worst = (val, floor)
  return worst


def _v1_spatial_tile(
    r_arr: np.ndarray,
    c_arr: np.ndarray,
    ctx: _LeafContext,
    target_db: float,
    slack: _V1Slack | None = None,
) -> tuple[float, float, float | None, bool, tuple[float, float] | None, float]:
  """Block, AC, correlation and peak metrics on one overlapping tile.

  Args:
    r_arr: Reference tile.
    c_arr: Candidate tile.
    ctx: The leaf context.
    target_db: The global floor.
    slack: The slack of the block check, or None.

  Returns:
    (min block SQNR, min block SQNR after the slack, min AC SNR or None, AC
    survival, worst correlation (value, floor) below its floor or None, peak
    error / allowed noise RMS).
  """
  tile = _v1_prepare_tile(r_arr, c_arr, ctx, target_db, slack)
  if tile is None:
    return math.inf, math.inf, None, True, None, 0.0
  finite = tile.finite
  axes = [k for k in range(finite.ndim) if finite.shape[k] > 1]
  block_db = math.inf if axes else ctx.sqnr_db
  slack_db = block_db
  if not axes and tile.slack_err is not None:
    # A quiet shard of a multi-shard leaf gets the block signal floor, and the
    # slack never makes the check stricter than the leaf SQNR.
    sig_n = max(
        float(np.sum(np.square(tile.ref))),
        tile.n_elements * _V1_FLOOR_FRACTION * ctx.gmsq,
    )
    slack_db = max(
        block_db, _db(sig_n, float(np.sum(np.square(tile.slack_err))))
    )
  ac_values: list[float] = []
  corrs: list[tuple[float, float]] = []
  for k in axes:
    rows = _v1_axis_rows(tile, k)
    axis_block_db, axis_slack_db, axis_ac = _v1_axis_blocks(
        rows, ctx, tile, slack
    )
    block_db = min(block_db, axis_block_db)
    slack_db = min(slack_db, axis_slack_db)
    if axis_ac is not None:
      ac_values.append(axis_ac)
    if _v1_is_windowed(rows.ref_flat.shape[0], ctx):
      if (macro := _v1_macro_corr(rows, ctx, tile)) is not None:
        corrs.append((macro, _V1_MACRO_CORR_DB))
    slice_n = tile.n_elements // finite.shape[k]
    if len(axes) >= 2 and slice_n >= ctx.block_size:
      loud_ac, quiet_corr = _v1_slice_checks(rows, slice_n, ctx, tile)
      if loud_ac is not None:
        ac_values.append(loud_ac)
      if quiet_corr is not None:
        corrs.append((quiet_corr, _V1_SLICE_CORR_DB))
  if len(axes) >= 2:
    if (plaq := _v1_plaquette_ac(tile, axes, ctx)) is not None:
      ac_values.append(plaq)
  if tile.ref.shape[-1] == 2:
    part_ac, part_corr = _v1_complex_parts(tile, ctx)
    ac_values.extend(part_ac)
    corrs.extend((val, _V1_SLICE_CORR_DB) for val in part_corr)
  ac_db = min(ac_values) if ac_values else None
  ac_ok = all(val >= _V1_AC_MIN_DB for val in ac_values)
  peak = _v1_peak_ratio(tile, ctx.gmsq, target_db)
  return block_db, slack_db, ac_db, ac_ok, _v1_worst_corr(corrs), peak


def _v1_centered(
    ctx: _LeafContext, target_db: float, loc: str
) -> tuple[float | None, list[str]]:
  """Centered SNR and its check. Returns (centered_snr_db, reasons)."""
  n_el, gmsq, rel = ctx.n_elements, ctx.gmsq, ctx.rel_eac
  if n_el <= 1:
    return None, []
  g_var, g_cvar, g_eac = ctx.centered_sig, ctx.centered_cand, ctx.centered_err
  if g_var <= 0.0:
    return None, []
  g_cdb = _db(g_var, g_eac)
  gv, tnf = g_var / float(n_el), 10.0 ** (-target_db / 10.0)
  reasons: list[str] = []
  if gv > _V1_EPS_FACTOR * ctx.eps_sq * gmsq and (
      gv > tnf * gmsq or gv > _V1_REL_EAC_LOW * rel * gmsq
  ):
    hd = target_db - 10.0 * math.log10(max(gmsq / max(gv, 1e-300), 1.0))
    if hd >= 0.0:
      floor = max(_V1_CENTERED_MIN_DB, hd)
      if g_cdb < floor:
        reasons.append(
            f"{loc}: centered_snr_db {_fmt2(g_cdb)} < {_fmt2(floor)}"
        )
    else:
      # A clamped covariance of 0 leaves g_var, as the unclamped rule does.
      p_err = float(_projection_residual(g_var, g_cvar, g_eac, den_floor=0.0))
      if (p_db := _db(g_var, p_err)) < _V1_CENTERED_CORR_DB:
        reasons.append(
            f"{loc}: centered_corr_snr_db {_fmt2(p_db)} <"
            f" {_fmt2(_V1_CENTERED_CORR_DB)}"
        )
  return g_cdb, reasons


def _v1_delta_sums(
    ctx: _LeafContext, view: Sequence[Any], psi: int
) -> tuple[float, float, float]:
  """Returns (rsig, dsig, derr) for one input view across disjoint tiles."""
  read, pairs, runner = ctx.read, ctx.pairs, ctx.runner

  def start(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    ref, cand = pairs[s_i]
    if runner is not None and (dt := runner.kernel_dtype(ref, view[s_i], cand)):
      return runner.start_v1_delta(dt, ref, view[s_i], cand, d_sl, psi)
    return None

  def host(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    ref, cand = pairs[s_i]
    rc = as_real(read(ref, d_sl))
    if not np.any(m := np.isfinite(rc)):
      return None
    return sqnr_stats.v1_delta_tile(
        rc,
        m,
        as_real(read(view[s_i], d_sl)),
        as_real(read(cand, d_sl)),
        psi,
    )

  rsig = dsig = derr = 0.0
  for sums in sqnr_stats.run_tiles(runner, ctx.disjoint_tiles, start, host):
    if sums is None:
      continue
    t_rsig, t_dsig, t_derr = sums
    rsig += t_rsig
    dsig += t_dsig
    derr += t_derr
  return rsig, dsig, derr


def _v1_input_delta(
    ctx: _LeafContext, target_db: float, loc: str
) -> tuple[float | None, list[str]]:
  """Input-delta check. Returns (min_delta_sqnr_db, reasons).

  For an input view x with in_db = S(x, y), a passthrough `return x` gives
  S(c - x, y - x) = 0 dB. The check runs only for views with
  _V1_DELTA_P_FL_DB <= in_db < max_in, where max_in is the reference dtype
  limit, 16 eps^2.

  Args:
    ctx: The leaf context.
    target_db: The global floor.
    loc: Leaf name for messages.

  Returns:
    A tuple (min_delta_sqnr_db, reasons). min_delta_sqnr_db is None when
    no view qualifies.
  """
  max_in = -10.0 * math.log10(max(_V1_EPS_FACTOR * ctx.eps_sq, 1e-300))
  min_ddb: float | None = None
  bad_delta: tuple[float, float, float] | None = None
  for iv_shards in ctx.input_views:
    psi = _input_view_shift(ctx, iv_shards)
    if psi is None:
      continue
    rsig, dsig, derr = _v1_delta_sums(ctx, iv_shards, psi)
    in_db = math.inf if dsig == 0.0 else _db(rsig, dsig)
    if dsig == 0.0:
      d_db = math.inf if derr == 0.0 else -math.inf
    else:
      d_db = _db(dsig, derr)
    if _V1_DELTA_P_FL_DB <= in_db < max_in:
      min_ddb = d_db if min_ddb is None else min(min_ddb, d_db)
      v_fl = min(
          _V1_DELTA_MAX_DB,
          max(_V1_DELTA_MIN_DB, target_db - in_db),
          max(_V1_DELTA_LIMIT_DB, max_in - in_db),
      )
      if d_db < v_fl:
        gap = d_db - v_fl
        if bad_delta is None or gap < bad_delta[0]:
          bad_delta = (gap, d_db, v_fl)
  reasons = []
  if bad_delta is not None:
    reasons.append(
        f"{loc}: min_delta_sqnr_db {_fmt2(bad_delta[1])} <"
        f" {_fmt2(bad_delta[2])}"
    )
  return min_ddb, reasons


def _six_gate_v1_checks(
    ctx: _LeafContext, config: SqnrConfig, loc: str
) -> _CheckOutcome:
  """Centered, block, AC, macro-correlation, input-delta and peak/RMS checks.

  The verdicts and metric values follow the fixed-constant six-check preset.
  The global SQNR check runs in `audit_leaf`.

  Args:
    ctx: The leaf context.
    config: The policy. The block check reads block_margin_slope_db,
      block_margin_cap_db, ulp_tie_slack and integer_lsb_slack. `block_size`
      comes through ctx. With format_aware_checks, `_six_gate_v1_fa_checks` runs
      in place of these checks.
    loc: Leaf name for messages.

  Returns:
    Metrics centered_snr_db, min_block_sqnr_db, min_ac_snr_db,
    min_delta_sqnr_db and peak_error_rms_ratio, and the failed checks.
  """
  if config.format_aware_checks:
    return _six_gate_v1_fa_checks(ctx, config, loc)
  target = ctx.check_floor_db
  block_floor = target - _v1_block_margin_db(config, ctx.full_n)
  slack = _v1_slack(ctx, config, block_floor)
  block_db, slack_db = math.inf, math.inf
  ac_db, ac_ok, m_cdb, pk = None, True, None, 0.0
  for s_i, o_sl in ctx.overlap_tiles:
    tb, tsb, tac, tok, tm, tpk = _v1_spatial_tile(
        ctx.read(ctx.pairs[s_i][0], o_sl),
        ctx.read(ctx.pairs[s_i][1], o_sl),
        ctx,
        target,
        slack,
    )
    block_db, ac_ok, pk = min(block_db, tb), ac_ok and tok, max(pk, tpk)
    slack_db = min(slack_db, tsb)
    if tac is not None:
      ac_db = tac if ac_db is None else min(ac_db, tac)
    if tm is not None and (
        m_cdb is None or (tm[0] - tm[1]) < (m_cdb[0] - m_cdb[1])
    ):
      m_cdb = tm
  g_cdb, reasons = _v1_centered(ctx, target, loc)
  if slack_db < block_floor:
    reasons.append(
        f"{loc}: min_block_sqnr_db {_fmt2(slack_db)} < {_fmt2(block_floor)}"
    )
  elif slack is not None and slack.mant_bits is not None:
    # The slack must not hide an error of more than one ULP.
    raw_floor = min(block_floor, slack.ulp1_db - _V1_SLACK_ULP_TOL_DB)
    if block_db < raw_floor:
      reasons.append(
          f"{loc}: min_block_sqnr_db {_fmt2(block_db)} < {_fmt2(raw_floor)}"
      )
  if not ac_ok:
    reasons.append(f"{loc}: min_ac_snr_db failed AC survival")
  if m_cdb is not None:
    reasons.append(
        f"{loc}: macro_corr_snr_db {_fmt2(m_cdb[0])} < {_fmt2(m_cdb[1])}"
    )
  min_ddb, d_reasons = _v1_input_delta(ctx, target, loc)
  reasons.extend(d_reasons)
  if pk > _V1_PEAK_MAX:
    reasons.append(
        f"{loc}: peak_error_rms_ratio {_fmt2(pk)} > {_fmt2(_V1_PEAK_MAX)}"
    )
  return _CheckOutcome(
      metrics=dict(
          centered_snr_db=g_cdb,
          min_block_sqnr_db=block_db,
          min_ac_snr_db=ac_db,
          min_delta_sqnr_db=min_ddb,
          peak_error_rms_ratio=pk,
      ),
      reasons=tuple(reasons),
  )


# Format-aware rules of the six checks (config.format_aware_checks). The
# floors follow the reference format r, the candidate format c and the global
# floor T. eps_r and eps_c are the format epsilons.
_V1FA_TILE_ELEMENTS = 1 << 18  # Elements per spatial tile.
# Device shards whose combined ref + cand bytes fit within this limit are read
# once per shard in _six_gate_v1_fa_checks rather than sliced per tile over
# remote device backends.
_V1FA_SHARD_FETCH_MAX_BYTES = 512 << 20
_V1FA_DB_PER_BIT = 10.0 * math.log10(2.0)
# Resolve deadzones (dz16, dz32) as multiples of eps_r**2, by the byte width of
# one real component of r. A 1-byte format keeps small deadzones, so that the
# window and slice checks stay active on float8 references.
_V1FA_DEADZONES = types.MappingProxyType({1: (1e-4, 2e-4), 2: (4.0, 16.0)})
_V1FA_DEADZONES_WIDE = (16.0, 32.0)
# AC floor: 6 dB for T >= 15 dB, else max(1.5, min(6, 0.4 T)) dB.
_V1FA_AC_KNEE_DB = 15.0
_V1FA_AC_SLOPE = 0.4
_V1FA_AC_MIN_DB = 1.5
_V1FA_FLOOR_FRACTION = 0.5  # Block signal floor: 0.5 gmsq per element.
_V1FA_QUIET_FRACTION = 0.01  # A quiet block has 0.01 to 0.5 gmsq per element.
_V1FA_QUIET_DB = 6.0  # Quiet block floor: min(block floor, 6 dB).
_V1FA_CENTERED_TNF = 1e-3  # Centered gate: variance > 1e-3 T_noise gmsq.
_V1FA_CORR_DB = 0.5  # Correlation floor of blocks, slices, parts, centered.
_V1FA_MACRO_MIN_NONZERO = 16  # A macro window needs 16 nonzero errors.
# Quantized-oracle floors: with c wider in eps than r, a correlation floor
# becomes min(cap, scale * q), where q is the correlation SNR of r cast to c.
# Blocks and macro windows use scale 0.4 and check only q >= 0.5 dB (blocks)
# or q >= 0.3 dB (macro). The centered and plaquette floors use scale 0.5,
# and drop the check for q < 0.2 dB.
_V1FA_QUANT_SCALE = 0.4
_V1FA_QUANT_BLOCK_MIN_DB = 0.5
_V1FA_QUANT_MACRO_MIN_DB = 0.3
_V1FA_QUANT_WHOLE_SCALE = 0.5
_V1FA_QUANT_WHOLE_MIN_DB = 0.2
# Low-AC blocks: resolved, AC variance between the correlation and the AC
# thresholds, AC error >= 0.85 x AC variance, block_size >= 16 and at least
# max(8, 3 block_size / 4) nonzero errors.
_V1FA_LOW_AC_EAC = 0.85
_V1FA_LOW_AC_MIN_BLOCK = 16
_V1FA_LOW_AC_MIN_NONZERO = 8
# Window and correlation thresholds, as fractions of the block energy:
# AC: max(4 T_noise, 16 eps_c**2 / bs, 2/3 eps_c**2 when c is wider).
# Correlation: max(0.5 T_noise, min(2 T_noise, 1.5 rel_eac), 16 eps_c**2 / bs,
# 2/3 eps_c**2 when c is wider). On an integer grid both are >= 16 LSB**2.
_V1FA_RTN_EPS_SQ = 2.0 / 3.0
_V1FA_BLOCK_EPS_SQ = 16.0
_V1FA_LSB_AC_SQ = 16.0
_V1FA_BC_LOW_TNF = 0.5
_V1FA_BC_HIGH_TNF = 2.0
_V1FA_BC_REL = 1.5
# Window statistics: a window whose one-pass variance is below 1e-8 of its
# energy (or whose energy is below 1e-290) switches every window to the
# shifted two-pass form.
_V1FA_FLAT_REL = 1e-8
_V1FA_TINY = 1e-290
_V1FA_CORR_VC_REL = 1e-24  # Projection: ignore |c|**2 below 1e-24 |y|**2.
_V1FA_SLICE_MIN_ELEMENTS = 32  # Slices need >= 32 elements each.
# Zero leak: with c wider than r and at most 10 mantissa bits in c, an error
# of up to 0.75 eps_c is slack at a zero reference element when the leaf RMS
# is below 4 eps_c (narrow reductions of exact cancellations).
_V1FA_ZERO_LEAK_EPS = 0.75
_V1FA_ZERO_LEAK_RMS_EPS = 4.0
# Input delta: views with 1 bit <= in_db < max_in. max_in comes from
# max(dz16, 0.25 eps_c**2 when c is wider). With slack and T - in_db below
# the AC floor, the update must reach T - in_db, and keep a correlation of
# 0.5 dB when its energy is above 0.25 x its error.
_V1FA_DELTA_EPS_SQ = 0.25
_V1FA_DELTA_CORR_RATIO = 0.25


def _v1fa_ldexp(val: float, shift: int) -> float:
  """val * 2**shift: inf above the float64 range, 0.0 far below it."""
  if val == 0.0:
    return 0.0
  mant, exp = math.frexp(val)
  exp += shift
  if exp > 1024:
    return math.inf
  return 0.0 if exp < -1075 else math.ldexp(mant, exp)


def _v1fa_db(num: float, den: float) -> float:
  """10 log10(num / den) in the log2 form, with the edge cases of `_db`."""
  if den <= 0.0:
    return math.inf
  if num <= 0.0:
    return -math.inf
  return _V1FA_DB_PER_BIT * (math.log2(num) - math.log2(den))


def _v1fa_ratio_db(num: np.ndarray, den: np.ndarray) -> np.ndarray:
  """Elementwise `_v1fa_db`."""
  with np.errstate(all="ignore"):
    vals = _V1FA_DB_PER_BIT * (
        np.log2(np.where((den > 0.0) & (num > 0.0), num, 1.0))
        - np.log2(np.where(den > 0.0, den, 1.0))
    )
  return np.where(den > 0.0, np.where(num > 0.0, vals, -math.inf), math.inf)


def _v1fa_min_db(num: np.ndarray, den: np.ndarray) -> float:
  if num.size == 0:
    return math.inf
  pos_den = den > 0.0
  if not np.any(pos_den):
    return math.inf
  num_p = num[pos_den]
  if not np.all(num_p > 0.0):
    return -math.inf
  den_p = den[pos_den]
  with np.errstate(all="ignore"):
    return float(np.min(_V1FA_DB_PER_BIT * (np.log2(num_p) - np.log2(den_p))))


def _v1fa_corr_db(
    var_r: np.ndarray, var_c: np.ndarray, err: np.ndarray
) -> np.ndarray:
  """Elementwise correlation SNR of y with its projection on c, in dB.

  Args:
    var_r: |y|**2 (centered or not).
    var_c: |c|**2, the same way.
    err: |c - y|**2, the same way.

  Returns:
    10 log10(|y|**2 / residual). The residual is |y|**2 - <y, c>**2 / |c|**2,
    clamped at 0, and |y|**2 where |c|**2 <= 1e-24 |y|**2.
  """
  cov = np.maximum(0.5 * (var_r + var_c - err), 0.0)
  pos = (var_c > 0.0) & (var_c > _V1FA_CORR_VC_REL * var_r)
  with np.errstate(all="ignore"):
    red = np.maximum(
        var_r - np.square(cov / np.sqrt(np.where(pos, var_c, 1.0))), 0.0
    )
  return _v1fa_ratio_db(var_r, np.where(pos, red, var_r))


def _v1fa_corr_scalar_db(var_r: float, var_c: float, err: float) -> float:
  """Scalar `_v1fa_corr_db`. A projection at or above |y| leaves 0."""
  if not var_r > 0.0:
    return math.inf
  cov = max(0.0, 0.5 * (var_r + var_c - err))
  if var_c > 0.0 and var_c > _V1FA_CORR_VC_REL * var_r:
    proj = cov / math.sqrt(var_c)
    resid = 0.0 if proj >= math.sqrt(var_r) else max(0.0, var_r - proj * proj)
  else:
    resid = var_r
  return _v1fa_db(var_r, resid)


def _v1fa_shifted_var(chunks: np.ndarray) -> np.ndarray:
  """Two-pass centered energy per window, after a shift by the window min."""
  if chunks.shape[2] == 1:
    c2 = chunks[:, :, 0]
    d = c2 - np.min(c2, axis=1, keepdims=True)
    d -= np.mean(d, axis=1, keepdims=True)
    d *= d
    return np.sum(d, axis=1)
  d = chunks - np.min(chunks, axis=1, keepdims=True)
  d -= np.mean(d, axis=1, keepdims=True)
  d *= d
  return np.sum(d, (1, 2))


def _v1fa_nonzero(chunks: np.ndarray) -> np.ndarray:
  """Count of elements with a nonzero component, per window."""
  if chunks.shape[2] == 1:
    return np.count_nonzero(chunks[:, :, 0], axis=1)
  return np.sum(np.max(np.abs(chunks), axis=2) > 0.0, axis=1)


def _v1fa_win_stats(
    y: np.ndarray, e: np.ndarray, w: int, dz32: float, gmsq: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Per-window signal, error, AC variance, AC error and resolved mask.

  The AC sums use the one-pass form with a 1 / w mean. When one window is
  flat in that form, every window uses the shifted two-pass form. A window
  is resolved when its AC variance is above dz32 max(sig, w gmsq) (and above
  1e-26 of its shifted energy in the two-pass form) and its AC error is > 0.

  Args:
    y: Reference elements, shape (n, components).
    e: Error elements, the same shape.
    w: Window length.
    dz32: The second resolve deadzone.
    gmsq: Mean squared element magnitude of the leaf.

  Returns:
    (signal, error, AC variance, AC error, resolved mask), one entry per
    window.
  """
  yc, ec = _window_chunks(y, w), _window_chunks(e, w)
  inv_w = 1.0 / float(w)
  sig = np.sum(np.square(yc), (1, 2))
  err = np.sum(np.square(ec), (1, 2))
  eac = np.maximum(err - np.sum(np.square(np.sum(ec, 1)), -1) * inv_w, 0.0)
  flat_e = (eac <= _V1FA_FLAT_REL * err) | (err < _V1FA_TINY)
  if np.any((err > 0.0) & flat_e):
    eac = _v1fa_shifted_var(ec)
  var = np.maximum(sig - np.sum(np.square(np.sum(yc, 1)), -1) * inv_w, 0.0)
  floor = dz32 * np.maximum(sig, w * gmsq)
  flat_y = (var <= _V1FA_FLAT_REL * sig) | (sig < _V1FA_TINY)
  if np.any((sig > 0.0) & flat_y):
    d = yc - np.min(yc, axis=1, keepdims=True)
    var = np.sum(np.square(d - np.mean(d, axis=1, keepdims=True)), (1, 2))
    floor = np.maximum(floor, _V1_RESOLVE_REL * np.sum(np.square(d), (1, 2)))
  return sig, err, var, eac, (var > floor) & (eac > 0.0)


def _v1fa_worst(
    vals: np.ndarray, floors: np.ndarray
) -> tuple[float, float] | None:
  """The (value, floor) pair furthest below its floor, or None."""
  bad = vals < floors
  if not np.any(bad):
    return None
  i = int(np.argmin(vals[bad] - floors[bad]))
  return float(vals[bad][i]), float(floors[bad][i])


def _v1fa_format(dt: Any) -> tuple[float, int, float]:
  """(eps, mantissa bits, smallest normal * eps) of a float or complex dtype."""
  info = ml_dtypes.finfo(np.dtype(dt))
  eps = float(info.eps)
  return eps, max(0, round(-math.log2(eps))), float(info.smallest_normal) * eps


@dataclasses.dataclass(frozen=True)
class _V1FaLeaf:
  """Per-leaf constants of the format-aware rules.

  Attributes:
    target_db: The global floor T.
    block_floor_db: T minus the block margin.
    ac_floor_db: The AC floor.
    dz16: First resolve deadzone (slices, plaquettes, parts, centered).
    dz32: Second resolve deadzone (windows).
    c_eps: Epsilon of the candidate format.
    c_bits: Mantissa bits of the candidate format.
    c_min_ulp: Smallest candidate ULP (unscaled).
    wider: True when eps_c > eps_r.
    cand_dtype: The candidate dtype.
    ulp: True when the block check takes 1-ULP slack.
    ulp1_db: SQNR of a one-ULP error, -20 log10(eps_c).
    int_grid: True when the block check takes 1-LSB slack.
  """

  target_db: float
  block_floor_db: float
  ac_floor_db: float
  dz16: float
  dz32: float
  c_eps: float
  c_bits: int
  c_min_ulp: float
  wider: bool
  cand_dtype: Any
  ulp: bool
  ulp1_db: float
  int_grid: bool


def _v1fa_leaf(ctx: _LeafContext, config: SqnrConfig) -> _V1FaLeaf:
  """Returns the per-leaf constants of the format-aware rules."""
  target = ctx.check_floor_db
  ref_dt = np.dtype(_shape_dtype(ctx.pairs[0][0], ctx.read)[1])
  c_eps, c_bits, c_min_ulp = _v1fa_format(ctx.cand_dtype)
  width = ref_dt.itemsize // (2 if _is_complex(ref_dt) else 1)
  dz = _V1FA_DEADZONES.get(width, _V1FA_DEADZONES_WIDE)
  block_floor = target - _v1_block_margin_db(config, ctx.full_n)
  ulp1_db = -20.0 * math.log10(c_eps) if c_eps > 0.0 else math.inf
  if target >= _V1FA_AC_KNEE_DB:
    ac_floor = _V1_AC_MIN_DB
  else:
    ac_floor = max(_V1FA_AC_MIN_DB, min(_V1_AC_MIN_DB, _V1FA_AC_SLOPE * target))
  return _V1FaLeaf(
      target_db=target,
      block_floor_db=block_floor,
      ac_floor_db=ac_floor,
      dz16=dz[0] * ctx.eps_sq,
      dz32=dz[1] * ctx.eps_sq,
      c_eps=c_eps,
      c_bits=c_bits,
      c_min_ulp=c_min_ulp,
      wider=c_eps * c_eps > ctx.eps_sq,
      cand_dtype=ctx.cand_dtype,
      ulp=config.ulp_tie_slack
      and c_bits <= _V1_SLACK_MAX_MANT_BITS
      and block_floor > ulp1_db,
      ulp1_db=ulp1_db,
      int_grid=config.integer_lsb_slack
      and not ctx.is_complex
      and _v1_integer_grid(ctx),
  )


class _V1FaAcc:
  """Worst AC SNR, AC survival and worst correlation over the tiles."""

  def __init__(self, ac_floor_db: float):
    self.ac_floor_db = ac_floor_db
    self.ac_db: float | None = None
    self.ac_ok = True
    self.corr: tuple[float, float] | None = None

  def add_ac(self, val: float) -> None:
    self.ac_db = val if self.ac_db is None else min(self.ac_db, val)
    self.ac_ok = self.ac_ok and val >= self.ac_floor_db

  def add_corr(self, val: float, floor: float) -> None:
    if val < floor and (
        self.corr is None or (val - floor) < (self.corr[0] - self.corr[1])
    ):
      self.corr = (val, floor)


class _V1FaTile:
  """Scaled data of one tile, 0 at elements that are not finite.

  Attributes:
    ref: Reference over 2**shift, shape tile + (components,).
    cand: Candidate, the same way.
    err: cand - ref.
    slack: |err| after the slack, or |err| without slack.
    has_slack: True when slack differs from |err| by rule.
    finite: Finite element mask, or None when every element is finite.
    n_elements: Count of finite elements.
    leaf: The per-leaf constants.
  """

  def __init__(
      self,
      *,
      r_arr: np.ndarray,
      ref: np.ndarray,
      cand: np.ndarray,
      err: np.ndarray,
      slack: np.ndarray,
      has_slack: bool,
      finite: np.ndarray | None,
      n_elements: int,
      leaf: _V1FaLeaf,
      shift: int,
  ):
    self.ref, self.cand, self.err, self.slack = ref, cand, err, slack
    self.has_slack, self.finite, self.n_elements = has_slack, finite, n_elements
    self.leaf, self._r_arr, self._shift = leaf, r_arr, shift
    self._quant: tuple[np.ndarray, np.ndarray] | None = None

  def quant(self) -> tuple[np.ndarray, np.ndarray]:
    """(reference cast to the candidate dtype and scaled, its finite mask)."""
    if self._quant is None:
      with np.errstate(all="ignore"):
        q = as_real(np.asarray(self._r_arr).astype(self.leaf.cand_dtype))
        ok = np.all(np.isfinite(q), -1)
        if self.finite is not None:
          ok &= self.finite
        self._quant = (
            np.where(ok[..., None], np.ldexp(q, -self._shift), 0.0),
            ok,
        )
    return self._quant

  def rows_mask(self, axis: int) -> np.ndarray | None:
    if self.finite is None:
      return None
    return np.moveaxis(self.finite, axis, -1).reshape(
        -1, self.finite.shape[axis]
    )

  def flat(
      self, t: np.ndarray, axis: int, mask: np.ndarray | None
  ) -> np.ndarray:
    """Finite elements of t as rows along `axis`, shape (n, ...)."""
    length = t.shape[axis]
    if t.ndim == self.ref.ndim:
      rows = np.moveaxis(t, axis, -2).reshape(-1, length, t.shape[-1])
      return rows.reshape(-1, t.shape[-1]) if mask is None else rows[mask]
    rows = np.moveaxis(t, axis, -1).reshape(-1, length)
    return rows.reshape(-1) if mask is None else rows[mask]


def _v1fa_prepare(
    r_arr: np.ndarray,
    c_arr: np.ndarray,
    ctx: _LeafContext,
    leaf: _V1FaLeaf,
    with_peak: bool,
) -> tuple[_V1FaTile | None, float]:
  """Scales one tile and takes the slack.

  Args:
    r_arr: Reference tile.
    c_arr: Candidate tile.
    ctx: The leaf context.
    leaf: The per-leaf constants.
    with_peak: True to measure the peak ratio on the slack error.

  Returns:
    (tile, peak ratio). The tile is None when no finite element has an error.
  """
  rc, cc = as_real(r_arr), as_real(c_arr)
  fin = np.isfinite(rc) & np.isfinite(cc)
  all_f = bool(np.all(fin))
  # An empty shard has no element to check.
  if not fin.size or (not all_f and not np.any(fin)):
    return None, 0.0
  sh = ctx.shift
  ref_u = sqnr_stats.scale_pow2(rc, sh)
  cand_u = sqnr_stats.scale_pow2(cc, sh)
  if not all_f:
    ref_u, cand_u = np.where(fin, ref_u, 0.0), np.where(fin, cand_u, 0.0)
  err_u = cand_u - ref_u
  abs_err = np.abs(err_u)
  if float(np.max(abs_err)) == 0.0:
    return None, 0.0
  has_slack = leaf.ulp or leaf.int_grid
  if leaf.ulp:
    slack = _v1_excess(
        ref_u,
        cand_u,
        err_u,
        _V1Slack(mant_bits=leaf.c_bits, min_ulp=leaf.c_min_ulp),
        sh,
        abs_err=abs_err,
    )
  elif leaf.int_grid:
    slack = _v1_excess(
        ref_u, cand_u, err_u, _V1Slack(mant_bits=None), sh, abs_err=abs_err
    )
  else:
    slack = abs_err
  leak = (
      _V1FA_ZERO_LEAK_EPS * leaf.c_eps
      if leaf.wider and leaf.c_bits <= _V1_SLACK_MAX_MANT_BITS
      else 0.0
  )
  if leak > 0.0 and math.sqrt(max(ctx.gmsq, 0.0)) < (
      _V1FA_ZERO_LEAK_RMS_EPS * leaf.c_eps
  ):
    leaked = np.maximum(abs_err - leak, 0.0)
    slack = np.where((ref_u == 0.0) & (leaked < slack), leaked, slack)
    has_slack = True
  peak = (
      _v1fa_peak(ref_u, slack, ctx.gmsq, leaf.target_db) if with_peak else 0.0
  )
  if all_f:
    return (
        _V1FaTile(
            r_arr=r_arr,
            ref=ref_u,
            cand=cand_u,
            err=err_u,
            slack=slack,
            has_slack=has_slack,
            finite=None,
            n_elements=math.prod(ref_u.shape[:-1]),
            leaf=leaf,
            shift=sh,
        ),
        peak,
    )
  fel = np.all(fin, -1)
  if (n_el := int(np.count_nonzero(fel))) == 0:
    return None, peak
  m = fel[..., None]
  return (
      _V1FaTile(
          r_arr=r_arr,
          ref=np.where(m, ref_u, 0.0),
          cand=np.where(m, cand_u, 0.0),
          err=np.where(m, err_u, 0.0),
          slack=np.where(m, slack, 0.0),
          has_slack=has_slack,
          finite=fel,
          n_elements=n_el,
          leaf=leaf,
          shift=sh,
      ),
      peak,
  )


def _v1fa_peak(
    ref_u: np.ndarray, slack: np.ndarray, gmsq: float, target_db: float
) -> float:
  """Peak slack error over max(|y|, RMS), as a multiple of the allowed RMS."""
  if ref_u.shape[-1] == 1:
    e_mag, y_mag = slack[..., 0], np.abs(ref_u[..., 0])
  else:
    e_mag = np.hypot(slack[..., 0], slack[..., 1])
    y_mag = np.hypot(ref_u[..., 0], ref_u[..., 1])
  if not float(np.max(e_mag)) > 0.0:
    return 0.0
  if gmsq > 0.0:
    rms = math.sqrt(gmsq)
    with np.errstate(all="ignore"):
      max_rel = float(np.max(e_mag / np.maximum(y_mag, rms)))
  else:
    if float(np.max(y_mag)) == 0.0:
      return math.inf
    with np.errstate(all="ignore"):
      ratio = np.where(
          e_mag > 0.0, np.where(y_mag > 0.0, e_mag / y_mag, math.inf), 0.0
      )
    max_rel = float(np.max(ratio))
  lp = (
      math.log10(max_rel) + target_db / 20.0
      if math.isfinite(max_rel)
      else math.inf
  )
  return 0.0 if lp < -300.0 else (math.inf if lp > 300.0 else 10.0**lp)


@dataclasses.dataclass(frozen=True)
class _V1FaFloors:
  """Per-leaf floors of the format-aware rules (see the constants above).

  Energies are over 2**(2 shift), per element unless stated.

  Attributes:
    fmsq: Block signal floor, _V1FA_FLOOR_FRACTION x gmsq.
    dmsq: Signal below which a macro window is dead.
    tnf: Noise-to-signal energy ratio at the global floor.
    min_ulp_sq: Squared smallest candidate ULP when c is wider in eps than r,
      else 0.
    sub_sig: Raw-check signal floor of one block with ULP slack, block_size x
      the squared smallest normal candidate value, else 0.
    lsb_ac: Lowest AC threshold of a block on the integer grid, else 0.
    bc_f: Block correlation threshold, as a fraction of the block signal.
    ng_f: Block AC threshold, as a fraction of the block signal.
  """

  fmsq: float
  dmsq: float
  tnf: float
  min_ulp_sq: float
  sub_sig: float
  lsb_ac: float
  bc_f: float
  ng_f: float


def _v1fa_floors(ctx: _LeafContext, leaf: _V1FaLeaf) -> _V1FaFloors:
  """Returns the per-leaf floors."""
  bs, gmsq = ctx.block_size, ctx.gmsq
  tnf = 10.0 ** (-leaf.target_db / 10.0)
  c_eps_sq = leaf.c_eps * leaf.c_eps
  min_ulp_u = _v1fa_ldexp(leaf.c_min_ulp, -ctx.shift)
  sn_u = min_ulp_u / leaf.c_eps if leaf.ulp and leaf.c_eps > 0.0 else 0.0
  lsb_u = _v1fa_ldexp(1.0, -ctx.shift) if leaf.int_grid else 0.0
  rtn = _V1FA_RTN_EPS_SQ * c_eps_sq if leaf.wider else 0.0
  blk_eps = _V1FA_BLOCK_EPS_SQ * c_eps_sq / float(bs)
  return _V1FaFloors(
      fmsq=_V1FA_FLOOR_FRACTION * gmsq,
      dmsq=_V1_DEAD_FRACTION * gmsq,
      tnf=tnf,
      min_ulp_sq=min_ulp_u * min_ulp_u if leaf.wider else 0.0,
      sub_sig=bs * (sn_u * sn_u),
      lsb_ac=_V1FA_LSB_AC_SQ * (lsb_u * lsb_u) if leaf.int_grid else 0.0,
      bc_f=max(
          _V1FA_BC_LOW_TNF * tnf,
          min(_V1FA_BC_HIGH_TNF * tnf, _V1FA_BC_REL * ctx.rel_eac),
          blk_eps,
          rtn,
      ),
      ng_f=max(_V1_TNF_FACTOR * tnf, blk_eps, rtn),
  )


def _v1fa_quant_floors(
    tile: _V1FaTile,
    axis: int,
    mask: np.ndarray | None,
    w: int,
    sel: np.ndarray,
    *,
    y_win: np.ndarray,
    y_var: np.ndarray,
    min_db: float,
    cap_db: float,
) -> tuple[np.ndarray, np.ndarray]:
  """Quantized-oracle floors of the selected windows along one axis.

  Args:
    tile: The tile.
    axis: The axis.
    mask: The finite row mask of the axis, or None.
    w: Window length.
    sel: Selected windows.
    y_win: Reference windows of the selection.
    y_var: Shifted variance of y_win.
    min_db: Windows with a quantized correlation below this are not checked.
    cap_db: Highest floor.

  Returns:
    (checked mask over the selection, floor per window of the selection).
  """
  q, ok = tile.quant()
  q_win = _window_chunks(tile.flat(q, axis, mask), w)[sel]
  ok_win = np.all(_window_chunks(tile.flat(ok, axis, mask), w), axis=1)[sel]
  qv = _v1fa_corr_db(
      y_var, _v1fa_shifted_var(q_win), _v1fa_shifted_var(q_win - y_win)
  )
  return ok_win & (qv >= min_db), np.minimum(_V1FA_QUANT_SCALE * qv, cap_db)


def _v1fa_window_corr(
    tile: _V1FaTile,
    axis: int,
    mask: np.ndarray | None,
    w: int,
    sel: np.ndarray,
    *,
    rows: tuple[np.ndarray, np.ndarray],
    floor_db: float,
    quant_min_db: float,
    acc: _V1FaAcc,
) -> None:
  """Correlation check of the selected windows along one axis.

  Args:
    tile: The tile.
    axis: The axis of the windows.
    mask: The finite row mask of the axis, or None.
    w: Window length.
    sel: Mask over the windows of `rows` that are checked.
    rows: (reference, error) rows along the axis, shape (n, components).
    floor_db: Correlation floor of a window.
    quant_min_db: When the candidate format is wider in eps, windows whose
      quantized-oracle correlation is below this are not checked.
    acc: Collects the worst correlation. Updated in place.
  """
  all_sel = bool(np.all(sel))
  y_chunks = _window_chunks(rows[0], w)
  y_win = y_chunks if all_sel else y_chunks[sel]
  y_var = _v1fa_shifted_var(y_win)
  c_chunks = _window_chunks(tile.flat(tile.cand, axis, mask), w)
  c_win = c_chunks if all_sel else c_chunks[sel]
  e_chunks = _window_chunks(rows[1], w)
  e_win = e_chunks if all_sel else e_chunks[sel]
  corr = _v1fa_corr_db(
      y_var,
      _v1fa_shifted_var(c_win),
      _v1fa_shifted_var(e_win),
  )
  if not float(np.min(corr)) < floor_db:
    return
  if not tile.leaf.wider:
    acc.add_corr(float(np.min(corr)), floor_db)
    return
  chk, floors = _v1fa_quant_floors(
      tile,
      axis,
      mask,
      w,
      sel,
      y_win=y_win,
      y_var=y_var,
      min_db=quant_min_db,
      cap_db=floor_db,
  )
  if np.any(chk) and (worst := _v1fa_worst(corr[chk], floors[chk])):
    acc.add_corr(*worst)


def _v1fa_short_axis(
    rows: tuple[np.ndarray, np.ndarray],
    ex: np.ndarray,
    *,
    has_slack: bool,
    ctx: _LeafContext,
    leaf: _V1FaLeaf,
    fl: _V1FaFloors,
) -> tuple[float, float, float]:
  """Block SQNRs of an axis that is one short block.

  Args:
    rows: (reference, error) rows along the axis, shape (n, components).
    ex: Error rows after the slack, the same shape. Read only with has_slack.
    has_slack: True when ex differs from |error| by rule.
    ctx: The leaf context.
    leaf: The per-leaf constants.
    fl: The per-leaf floors.

  Returns:
    (raw block SQNR, block SQNR after the slack, quiet block SQNR). Each one
    is inf when the axis has no error.
  """
  y, e = rows
  bs, gmsq, n = ctx.block_size, ctx.gmsq, y.shape[0]
  raw = eff = quiet = math.inf
  if n > 0 and (err_t := float(np.sum(np.square(e)))) > 0.0:
    sig_n = float(np.sum(np.square(y)))
    sig_b = max(sig_n, n * fl.fmsq)
    raw = _v1fa_db(max(sig_b, fl.sub_sig * (n / float(bs))), err_t)
    ex_t = float(np.sum(np.square(ex))) if has_slack else err_t
    if leaf.int_grid and int(
        np.count_nonzero(np.max(np.abs(e), -1) > 0.0)
    ) >= max(
        _V1_SLACK_MIN_FLIPS,
        (n + _V1_SLACK_FLIP_DIVISOR - 1) // _V1_SLACK_FLIP_DIVISOR,
    ):
      ex_t = max(ex_t, err_t)
    eff = _v1fa_db(sig_b, ex_t)
    if n * _V1FA_QUIET_FRACTION * gmsq < sig_n < n * fl.fmsq:
      quiet = _v1fa_db(sig_n, ex_t)
  return raw, eff, quiet


def _v1fa_low_ac_corr(
    tile: _V1FaTile,
    axis: int,
    mask: np.ndarray | None,
    rows: tuple[np.ndarray, np.ndarray],
    low: np.ndarray,
    *,
    ctx: _LeafContext,
    acc: _V1FaAcc,
) -> None:
  """Correlation check of the low-AC blocks along one axis.

  Args:
    tile: The tile.
    axis: The axis of the blocks.
    mask: The finite row mask of the axis, or None.
    rows: (reference, error) rows along the axis, shape (n, components).
    low: Mask over the blocks that are resolved but below the AC threshold.
    ctx: The leaf context.
    acc: Collects the worst correlation. Updated in place.
  """
  bs = ctx.block_size
  if bs < _V1FA_LOW_AC_MIN_BLOCK or not np.any(low):
    return
  low = low & (
      _v1fa_nonzero(_window_chunks(rows[1], bs))
      >= max(_V1FA_LOW_AC_MIN_NONZERO, (3 * bs) // 4)
  )
  if np.any(low):
    _v1fa_window_corr(
        tile,
        axis,
        mask,
        bs,
        low,
        rows=rows,
        floor_db=_V1FA_CORR_DB,
        quant_min_db=_V1FA_QUANT_BLOCK_MIN_DB,
        acc=acc,
    )


def _v1fa_windowed_axis(
    tile: _V1FaTile,
    axis: int,
    mask: np.ndarray | None,
    rows: tuple[np.ndarray, np.ndarray],
    ex: np.ndarray,
    *,
    ctx: _LeafContext,
    leaf: _V1FaLeaf,
    fl: _V1FaFloors,
    acc: _V1FaAcc,
) -> tuple[float, float, float]:
  """Block, AC and low-AC checks of an axis that is split into blocks.

  Args:
    tile: The tile.
    axis: The axis of the blocks.
    mask: The finite row mask of the axis, or None.
    rows: (reference, error) rows along the axis, shape (n, components).
    ex: Error rows after the slack, the same shape. Read only with
      tile.has_slack.
    ctx: The leaf context.
    leaf: The per-leaf constants.
    fl: The per-leaf floors.
    acc: Collects the AC and correlation results. Updated in place.

  Returns:
    (raw block SQNR, block SQNR after the slack, quiet block SQNR).
  """
  y, e = rows
  bs, gmsq = ctx.block_size, ctx.gmsq
  b_sig, b_err, b_var, b_eac, res = _v1fa_win_stats(y, e, bs, leaf.dz32, gmsq)
  ex_err = (
      np.sum(np.square(_window_chunks(ex, bs)), (1, 2))
      if tile.has_slack
      else b_err
  )
  if leaf.int_grid:
    many = _v1fa_nonzero(_window_chunks(e, bs)) >= max(
        _V1_SLACK_MIN_FLIPS, bs // _V1_SLACK_FLIP_DIVISOR
    )
    ex_err = np.where(many, b_err, ex_err)
  b_num = np.maximum(b_sig, bs * fl.fmsq)
  r_num = np.maximum(b_num, fl.sub_sig) if fl.sub_sig > 0.0 else b_num
  raw = _v1fa_min_db(r_num, b_err)
  eff = _v1fa_min_db(b_num, ex_err)
  is_quiet = (b_sig > _V1FA_QUIET_FRACTION * bs * gmsq) & (b_sig < bs * fl.fmsq)
  quiet = _v1fa_min_db(b_sig, np.where(is_quiet, ex_err, 0.0))
  b_base = np.maximum(b_sig, bs * gmsq)
  ac_th, bc_th = fl.ng_f * b_base, fl.bc_f * b_base
  if fl.lsb_ac > 0.0:
    ac_th, bc_th = np.maximum(ac_th, fl.lsb_ac), np.maximum(bc_th, fl.lsb_ac)
  res_ac = res & (b_var > ac_th)
  ac_min = _v1fa_min_db(b_var, np.where(res_ac, b_eac, 0.0))
  if math.isfinite(ac_min) or ac_min == -math.inf:
    acc.add_ac(ac_min)
  low = res & ~res_ac & (b_var > bc_th) & (b_eac >= _V1FA_LOW_AC_EAC * b_var)
  _v1fa_low_ac_corr(tile, axis, mask, rows, low, ctx=ctx, acc=acc)
  return raw, eff, quiet


def _v1fa_macro_corr(
    tile: _V1FaTile,
    axis: int,
    mask: np.ndarray | None,
    rows: tuple[np.ndarray, np.ndarray],
    *,
    ctx: _LeafContext,
    leaf: _V1FaLeaf,
    fl: _V1FaFloors,
    acc: _V1FaAcc,
) -> None:
  """Correlation check of the live macro windows along one axis.

  Args:
    tile: The tile.
    axis: The axis of the windows.
    mask: The finite row mask of the axis, or None.
    rows: (reference, error) rows along the axis, shape (n, components).
    ctx: The leaf context.
    leaf: The per-leaf constants.
    fl: The per-leaf floors.
    acc: Collects the worst correlation. Updated in place.
  """
  if tile.n_elements < _V1_MACRO_WINDOW:
    return
  y, e = rows
  mw, gmsq = _V1_MACRO_WINDOW, ctx.gmsq
  m_sig, _, m_var, _, m_res = _v1fa_win_stats(y, e, mw, leaf.dz32, gmsq)
  m_th = max(
      min(_V1_TNF_FACTOR * fl.tnf, _V1_REL_EAC_LOW * ctx.rel_eac),
      _V1FA_CENTERED_TNF * fl.tnf,
  ) * np.maximum(m_sig, mw * gmsq)
  live = m_res & (m_sig > mw * fl.dmsq) & (m_var > m_th)
  if not np.any(live):
    return
  live = live & (
      _v1fa_nonzero(_window_chunks(e, mw)) >= _V1FA_MACRO_MIN_NONZERO
  )
  if np.any(live):
    _v1fa_window_corr(
        tile,
        axis,
        mask,
        mw,
        live,
        rows=rows,
        floor_db=_V1_MACRO_CORR_DB,
        quant_min_db=_V1FA_QUANT_MACRO_MIN_DB,
        acc=acc,
    )


def _v1fa_axis(
    tile: _V1FaTile,
    axis: int,
    ctx: _LeafContext,
    leaf: _V1FaLeaf,
    fl: _V1FaFloors,
    acc: _V1FaAcc,
) -> tuple[float, float, float]:
  """Block, AC, low-AC and macro checks along one axis.

  Args:
    tile: The tile.
    axis: The axis of the windows.
    ctx: The leaf context.
    leaf: The per-leaf constants.
    fl: The per-leaf floors.
    acc: Collects the AC and correlation results. Updated in place.

  Returns:
    (raw block SQNR, block SQNR after the slack, quiet block SQNR).
  """
  mask = tile.rows_mask(axis)
  y = tile.flat(tile.ref, axis, mask)
  e = tile.flat(tile.err, axis, mask)
  ex = tile.flat(tile.slack, axis, mask) if tile.has_slack else e
  if _v1_is_windowed(y.shape[0], ctx):
    out = _v1fa_windowed_axis(
        tile, axis, mask, (y, e), ex, ctx=ctx, leaf=leaf, fl=fl, acc=acc
    )
  else:
    out = _v1fa_short_axis(
        (y, e), ex, has_slack=tile.has_slack, ctx=ctx, leaf=leaf, fl=fl
    )
  _v1fa_macro_corr(tile, axis, mask, (y, e), ctx=ctx, leaf=leaf, fl=fl, acc=acc)
  return out


def _v1fa_slices(
    tile: _V1FaTile,
    axis: int,
    ctx: _LeafContext,
    leaf: _V1FaLeaf,
    fl: _V1FaFloors,
    acc: _V1FaAcc,
) -> None:
  """Loud slices get an AC SNR, quiet live slices a correlation SNR.

  A slice is the part of the tile at one index of `axis`.

  Args:
    tile: The tile.
    axis: The axis of the slices.
    ctx: The leaf context.
    leaf: The per-leaf constants.
    fl: The per-leaf floors.
    acc: Collects the AC and correlation results. Updated in place.
  """
  length = tile.ref.shape[axis]
  selem = tile.n_elements // length
  if selem < _V1FA_SLICE_MIN_ELEMENTS:
    return
  gmsq, rel = ctx.gmsq, ctx.rel_eac
  dims = tuple(a for a in range(tile.ref.ndim) if a != axis)
  s_sig = np.sum(np.square(tile.ref), axis=dims)
  s_err = np.sum(np.square(tile.err), axis=dims)
  q_fl = max(_V1_SLICE_REL, math.sqrt(_V1_SLICE_MIN_SAMPLES / selem)) * rel
  live_fl = max(max(leaf.dz16, q_fl, _V1_SLICE_ABS) * gmsq, fl.min_ulp_sq)
  live = (s_err > 0.0) & (s_sig > selem * live_fl)
  loud = live & (s_sig > selem * _V1_TNF_FACTOR * max(fl.tnf, rel) * gmsq)
  s_ac = _v1fa_min_db(s_sig, np.where(loud, s_err, 0.0))
  if math.isfinite(s_ac) or s_ac == -math.inf:
    acc.add_ac(s_ac)
  if np.any(quiet := live & ~loud):
    s_cand = np.sum(np.square(tile.cand), axis=dims)
    corr = _v1fa_corr_db(s_sig[quiet], s_cand[quiet], s_err[quiet])
    acc.add_corr(float(np.min(corr)), _V1FA_CORR_DB)


def _v1fa_mix(t: np.ndarray) -> np.ndarray:
  """2D mixed second difference over axes 1 and 2."""
  dh = t[:, :, 1:] - t[:, :, :-1]
  return dh[:, 1:, :] - dh[:, :-1, :]


def _v1fa_plaquette_sum(t: np.ndarray, sel: np.ndarray | None) -> float:
  """Quarter of the squared 2D second differences of t, over sel or all."""
  vals = _v1fa_mix(t)
  vals *= vals
  if sel is not None:
    vals = np.where(sel[..., None], vals, 0.0)
  return 0.25 * float(np.sum(vals))


def _v1fa_plaquette(
    tile: _V1FaTile,
    axes: Sequence[int],
    ctx: _LeafContext,
    leaf: _V1FaLeaf,
    fl: _V1FaFloors,
    acc: _V1FaAcc,
) -> None:
  """2D second differences over the two minor axes: AC or correlation.

  Args:
    tile: The tile.
    axes: The axes of the tile with more than one element. The last two are
      used.
    ctx: The leaf context.
    leaf: The per-leaf constants.
    fl: The per-leaf floors.
    acc: Collects the AC and correlation results. Updated in place.
  """
  ndim, c_dim = tile.ref.ndim - 1, tile.ref.shape[-1]
  ax0, ax1 = axes[-2], axes[-1]
  h, w = tile.ref.shape[ax0], tile.ref.shape[ax1]
  perm = [a for a in range(ndim) if a not in (ax0, ax1)] + [ax0, ax1]

  def to2(t: np.ndarray) -> np.ndarray:
    if t.ndim == ndim:
      return np.transpose(t, perm).reshape(-1, h, w)
    return np.transpose(t, perm + [ndim]).reshape(-1, h, w, c_dim)

  def quads(ok: np.ndarray) -> np.ndarray:
    ok2 = to2(ok)
    return ok2[:, :-1, :-1] & ok2[:, 1:, :-1] & ok2[:, :-1, 1:] & ok2[:, 1:, 1:]

  y2, e2 = to2(tile.ref), to2(tile.err)
  quad = None if tile.finite is None else quads(tile.finite)
  if quad is not None and not np.any(quad):
    return
  p_var = _v1fa_plaquette_sum(y2, quad)
  p_err = _v1fa_plaquette_sum(e2, quad)
  ys = np.sum(np.square(y2), -1)
  q_ys = ys[:, :-1, :-1] + ys[:, 1:, :-1] + ys[:, :-1, 1:] + ys[:, 1:, 1:]
  y00 = y2[:, :-1, :-1]
  d01 = np.square(y00 - y2[:, 1:, :-1]) + np.square(y00 - y2[:, :-1, 1:])
  if quad is None:
    p_sig = 0.25 * float(np.sum(q_ys))
    p_dev = 0.5 * float(np.sum(d01))
  else:
    p_sig = 0.25 * float(np.sum(np.where(quad, q_ys, 0.0)))
    p_dev = 0.5 * float(np.sum(np.where(quad[..., None], d01, 0.0)))
  rel = ctx.rel_eac
  if not (
      p_err > 0.0 and p_var > max(leaf.dz16 * p_sig, _V1_RESOLVE_REL * p_dev)
  ):
    return
  if p_var > _V1_TNF_FACTOR * max(fl.tnf, rel) * p_sig:
    acc.add_ac(_v1fa_db(p_var, p_err))
  elif p_var > _V1_REL_EAC_LOW * rel * p_sig and p_dev > (
      _V1_PLAQ_DIFF_RATIO * p_var
  ):
    p_corr = _v1fa_corr_scalar_db(
        p_var, _v1fa_plaquette_sum(to2(tile.cand), quad), p_err
    )
    floor = _V1FA_CORR_DB
    if p_corr < _V1FA_CORR_DB and leaf.wider:
      q, ok = tile.quant()
      q_quad = quads(ok)
      floor = 0.0
      if np.any(q_quad):
        q2 = to2(q)
        q_corr = _v1fa_corr_scalar_db(
            _v1fa_plaquette_sum(y2, q_quad),
            _v1fa_plaquette_sum(q2, q_quad),
            _v1fa_plaquette_sum(q2 - y2, q_quad),
        )
        floor = _v1fa_quant_whole_floor(q_corr)
    if floor > 0.0:
      acc.add_corr(p_corr, floor)


def _v1fa_quant_whole_floor(q_db: float) -> float:
  """Floor of a whole-tile or whole-leaf correlation from its quantized one."""
  if q_db < _V1FA_QUANT_WHOLE_MIN_DB:
    return 0.0
  return min(_V1FA_CORR_DB, _V1FA_QUANT_WHOLE_SCALE * q_db)


def _v1fa_complex_parts(
    tile: _V1FaTile,
    ctx: _LeafContext,
    leaf: _V1FaLeaf,
    fl: _V1FaFloors,
    acc: _V1FaAcc,
) -> None:
  """Real and imaginary parts one by one: AC when loud, else correlation.

  Args:
    tile: A complex tile, components (real, imaginary).
    ctx: The leaf context.
    leaf: The per-leaf constants.
    fl: The per-leaf floors.
    acc: Collects the AC and correlation results. Updated in place.
  """
  sig_el = float(np.sum(np.square(tile.ref)))
  rel = ctx.rel_eac
  part_fl = max(
      max(leaf.dz16, _V1_COMPLEX_REL * rel, _V1_COMPLEX_ABS) * sig_el,
      tile.n_elements * fl.min_ulp_sq,
  )
  dims = tuple(range(tile.ref.ndim - 1))
  p_sig = np.sum(np.square(tile.ref), axis=dims)
  p_cand = np.sum(np.square(tile.cand), axis=dims)
  p_err = np.sum(np.square(tile.err), axis=dims)
  for part in (0, 1):
    s, c, e = float(p_sig[part]), float(p_cand[part]), float(p_err[part])
    if e > 0.0 and s > part_fl:
      if s > _V1_TNF_FACTOR * max(fl.tnf, rel) * sig_el:
        acc.add_ac(_v1fa_db(s, e))
      else:
        acc.add_corr(_v1fa_corr_scalar_db(s, c, e), _V1FA_CORR_DB)


def _v1fa_tile(
    r_arr: np.ndarray,
    c_arr: np.ndarray,
    ctx: _LeafContext,
    leaf: _V1FaLeaf,
    fl: _V1FaFloors,
    acc: _V1FaAcc,
    only_axes: tuple[int, ...] | None,
) -> tuple[float, float, float, float]:
  """All spatial checks of one tile.

  Args:
    r_arr: Reference tile.
    c_arr: Candidate tile.
    ctx: The leaf context.
    leaf: The per-leaf constants.
    fl: The per-leaf floors.
    acc: Collects the AC and correlation results.
    only_axes: None for a primary tile. For a fiber tile, the axes that the
      primary tiles split below one block. A fiber tile runs only the block, AC,
      low-AC and macro checks on those axes.

  Returns:
    (raw block SQNR, block SQNR after the slack, quiet block SQNR, peak).
  """
  tile, peak = _v1fa_prepare(r_arr, c_arr, ctx, leaf, only_axes is None)
  inf = math.inf
  if tile is None:
    return inf, inf, inf, peak
  shape_el = tile.ref.shape[:-1]
  axes = [
      k
      for k in (range(len(shape_el)) if only_axes is None else only_axes)
      if shape_el[k] > 1
  ]
  if axes or only_axes is not None:
    raw = eff = inf
  else:
    raw = eff = ctx.sqnr_db
    if tile.has_slack:
      # A quiet shard of a multi-shard leaf gets the block signal floor, and
      # the slack never makes the check stricter than the leaf SQNR.
      sig_n = max(float(np.sum(np.square(tile.ref))), tile.n_elements * fl.fmsq)
      eff = max(raw, _v1fa_db(sig_n, float(np.sum(np.square(tile.slack)))))
  quiet = inf
  for k in axes:
    a_raw, a_eff, a_quiet = _v1fa_axis(tile, k, ctx, leaf, fl, acc)
    raw, eff, quiet = min(raw, a_raw), min(eff, a_eff), min(quiet, a_quiet)
    if only_axes is None and len(axes) >= 2:
      _v1fa_slices(tile, k, ctx, leaf, fl, acc)
  if only_axes is None:
    if len(axes) >= 2:
      _v1fa_plaquette(tile, axes, ctx, leaf, fl, acc)
    if ctx.is_complex:
      _v1fa_complex_parts(tile, ctx, leaf, fl, acc)
  return raw, eff, quiet, peak


def _v1fa_steps(
    shape: Sequence[int],
    order: Sequence[int],
    *,
    block: int,
    tile_elements: int,
) -> list[int]:
  """Shrinks the axis steps in `order` until a tile fits tile_elements."""
  steps = list(shape)
  for k in order:
    cur = math.prod(steps)
    if cur <= tile_elements:
      break
    q = max(1, tile_elements // max(cur // max(steps[k], 1), 1))
    if q < steps[k]:
      steps[k] = max(block, (q // block) * block) if q >= block else q
  return steps


def _v1fa_slice_plan(
    shape: Sequence[int],
    steps: Sequence[int],
    *,
    block: int,
    overlap: Set[int],
) -> list[tuple[slice, ...]]:
  """Tiles of `steps`. Axes in `overlap` reach one element back."""
  per_axis = []
  for k, (dim, step) in enumerate(zip(shape, steps)):
    if step >= dim:
      per_axis.append((slice(None),))
      continue
    out = []
    for i0 in range(0, dim, step):
      i1 = min(i0 + step, dim)
      if i1 - i0 < block <= dim and step >= block:
        out.append(slice(dim - block, i1))
      else:
        out.append(slice(max(0, i0 - 1) if k in overlap else i0, i1))
    per_axis.append(tuple(out))
  return list(itertools.product(*per_axis))


def _v1fa_tile_runs(
    shape: Sequence[int], block: int, tile_elements: int
) -> list[tuple[tuple[int, ...] | None, list[tuple[slice, ...]]]]:
  """Primary tiles, then fiber tiles for axes split below one block.

  The primary plan is the `_tile_slices` plan for tile_elements. An axis of
  more than one element whose primary step is below min(length, block) is
  missed. One fiber run shrinks the other axes first (minor axis last) and
  checks the missed axes that it widens. An axis that run does not widen to
  min(length, block, tile_elements) gets a run of its own.

  Args:
    shape: Shard shape.
    block: Block size.
    tile_elements: Elements per tile.

  Returns:
    (only_axes, tiles) runs. only_axes is None for the primary run.
  """
  if math.prod(shape) <= tile_elements:
    return [(None, [()])]
  ndim = len(shape)
  tail = sorted(
      range(max(0, ndim - 2), ndim), key=lambda k: shape[k], reverse=True
  )
  steps = _v1fa_steps(
      shape,
      list(range(max(0, ndim - 2))) + tail,
      block=block,
      tile_elements=tile_elements,
  )
  overlap = set([i for i, s in enumerate(steps) if s > 1][-2:])
  if len(overlap) < 2 and (
      split := [i for i, (s, d) in enumerate(zip(steps, shape)) if s < d]
  ):
    overlap.add(split[-1])
  runs: list[tuple[tuple[int, ...] | None, list[tuple[slice, ...]]]] = [
      (None, _v1fa_slice_plan(shape, steps, block=block, overlap=overlap))
  ]
  missed = [
      k
      for k, (dim, step) in enumerate(zip(shape, steps))
      if dim > 1 and step < min(dim, block)
  ]
  if not missed:
    return runs
  others = [k for k in range(ndim - 1, -1, -1) if k not in missed]
  e_steps = _v1fa_steps(
      shape, others + missed[::-1], block=block, tile_elements=tile_elements
  )
  if widened := tuple(k for k in missed if e_steps[k] > steps[k]):
    runs.append(
        (widened, _v1fa_slice_plan(shape, e_steps, block=block, overlap=set()))
    )
  for k in missed:
    if e_steps[k] >= min(shape[k], block, tile_elements) or tile_elements < 2:
      continue
    order = [a for a in range(ndim - 1, -1, -1) if a != k] + [k]
    one = _v1fa_steps(shape, order, block=block, tile_elements=tile_elements)
    if one[k] > max(steps[k], e_steps[k]):
      runs.append(
          ((k,), _v1fa_slice_plan(shape, one, block=block, overlap=set()))
      )
  return runs


def _v1fa_quant_centered_db(ctx: _LeafContext, leaf: _V1FaLeaf) -> float:
  """Centered correlation SNR of the reference cast to the candidate dtype.

  Args:
    ctx: The leaf context.
    leaf: The per-leaf constants.

  Returns:
    The SNR in dB, or 0.0 when one finite element or less remains after the
    cast.
  """
  n = 0
  base = mean = m2 = np.zeros(0)
  for s_i, d_sl in ctx.disjoint_tiles:
    r = np.asarray(ctx.read(ctx.pairs[s_i][0], d_sl))
    with np.errstate(all="ignore"):
      rc, qc = as_real(r), as_real(r.astype(leaf.cand_dtype))
    fel = np.all(np.isfinite(rc) & np.isfinite(qc), -1)
    if not np.any(fel):
      continue
    ye = np.ldexp(rc[fel], -ctx.shift)
    qe = np.ldexp(qc[fel], -ctx.shift)
    st3 = np.stack([ye, qe, qe - ye], axis=0)
    nt, at = ye.shape[0], np.min(st3, axis=1)
    dv = st3 - at[:, None, :]
    mut = np.mean(dv, axis=1)
    m2t = np.sum(np.square(dv - mut[:, None, :]), axis=1)
    if n == 0:
      n, base, mean, m2 = nt, at, mut, m2t
    else:
      nn, dl = n + nt, (at - base) + (mut - mean)
      mean = mean + dl * (nt / nn)
      m2 = m2 + m2t + np.square(dl) * (n * nt / nn)
      n = nn
  if n <= 1:
    return 0.0
  vals = np.sum(m2, axis=-1)
  return _v1fa_corr_scalar_db(float(vals[0]), float(vals[1]), float(vals[2]))


def _v1fa_centered(
    ctx: _LeafContext, leaf: _V1FaLeaf, loc: str
) -> tuple[float | None, list[str]]:
  """Centered SNR and its check. Returns (centered_snr_db, reasons)."""
  n_el, gmsq, rel = ctx.n_elements, ctx.gmsq, ctx.rel_eac
  var_r = ctx.centered_sig
  if n_el <= 1 or not var_r > 0.0:
    return None, []
  target = leaf.target_db
  g_cdb = _v1fa_db(var_r, ctx.centered_err)
  gv, tnf = var_r / float(n_el), 10.0 ** (-target / 10.0)
  reasons: list[str] = []
  if not (
      gv > max(leaf.dz16, _V1FA_CENTERED_TNF * tnf) * gmsq
      and (gv > tnf * gmsq or gv > _V1_REL_EAC_LOW * rel * gmsq)
  ):
    return g_cdb, reasons
  hd = target - _v1fa_db(gmsq, gv) if gmsq > gv else target
  if hd >= leaf.ac_floor_db or (hd > 0.0 and g_cdb < hd):
    if g_cdb < hd:
      reasons.append(f"{loc}: centered_snr_db {_fmt2(g_cdb)} < {_fmt2(hd)}")
  if hd < leaf.ac_floor_db:
    p_db = _v1fa_corr_scalar_db(var_r, ctx.centered_cand, ctx.centered_err)
    floor = _V1FA_CORR_DB
    if p_db < _V1FA_CORR_DB and leaf.wider:
      floor = _v1fa_quant_whole_floor(_v1fa_quant_centered_db(ctx, leaf))
    if floor > 0.0 and p_db < floor:
      reasons.append(
          f"{loc}: centered_corr_snr_db {_fmt2(p_db)} < {_fmt2(floor)}"
      )
  return g_cdb, reasons


def _v1fa_input_delta(
    ctx: _LeafContext, leaf: _V1FaLeaf, loc: str
) -> tuple[float | None, list[str]]:
  """Input-delta check. Returns (min_delta_sqnr_db, reasons)."""
  read, pairs = ctx.read, ctx.pairs
  target, ac_fl = leaf.target_db, leaf.ac_floor_db
  d_dz = max(
      leaf.dz16,
      _V1FA_DELTA_EPS_SQ * leaf.c_eps * leaf.c_eps if leaf.wider else 0.0,
  )
  max_in = math.inf if d_dz <= 0.0 else -_V1FA_DB_PER_BIT * math.log2(d_dz)
  min_ddb: float | None = None
  bad: tuple[float, float, float] | None = None
  need_csig = leaf.ulp or leaf.int_grid
  for view in ctx.input_views:
    psi = _input_view_shift(ctx, view)
    if psi is None:
      continue
    csig = 0.0
    if not need_csig:
      rsig, dsig, derr = _v1_delta_sums(ctx, view, psi)
    else:
      rsig = dsig = derr = 0.0
      for s_i, d_sl in ctx.disjoint_tiles:
        rc = as_real(read(pairs[s_i][0], d_sl))
        m = np.isfinite(rc)
        all_m = bool(rc.size and np.all(m))
        if not all_m and not np.any(m):
          continue
        vc = as_real(read(view[s_i], d_sl))
        cc = as_real(read(pairs[s_i][1], d_sl))
        ru = sqnr_stats.scale_pow2(rc if all_m else rc[m], psi)
        vu = sqnr_stats.scale_pow2(vc if all_m else vc[m], psi)
        cu = sqnr_stats.scale_pow2(cc if all_m else cc[m], psi)
        rsig += float(np.sum(np.square(ru)))
        dsig += float(np.sum(np.square(ru - vu)))
        derr += float(np.sum(np.square(cu - ru)))
        csig += float(np.sum(np.square(cu - vu)))
    in_db = math.inf if dsig == 0.0 else _v1fa_db(rsig, dsig)
    if dsig == 0.0:
      d_db = math.inf if derr == 0.0 else -math.inf
    else:
      d_db = _v1fa_db(dsig, derr)
    if not _V1_DELTA_P_FL_DB <= in_db < max_in:
      continue
    min_ddb = d_db if min_ddb is None else min(min_ddb, d_db)
    req = target - in_db
    if need_csig and req < ac_fl:
      if req > 0.0 and d_db < req:
        if bad is None or (d_db - req) < bad[0]:
          bad = (d_db - req, d_db, req)
      elif dsig > _V1FA_DELTA_CORR_RATIO * derr:
        d_corr = _v1fa_corr_scalar_db(dsig, csig, derr)
        if d_corr < _V1FA_CORR_DB and (
            bad is None or (d_corr - _V1FA_CORR_DB) < bad[0]
        ):
          bad = (d_corr - _V1FA_CORR_DB, d_corr, _V1FA_CORR_DB)
    else:
      v_fl = min(
          _V1_DELTA_MAX_DB,
          max(ac_fl, req),
          max(min(_V1_DELTA_LIMIT_DB, ac_fl), max_in - in_db),
      )
      if d_db < v_fl and (bad is None or (d_db - v_fl) < bad[0]):
        bad = (d_db - v_fl, d_db, v_fl)
  reasons = []
  if bad is not None:
    reasons.append(
        f"{loc}: min_delta_sqnr_db {_fmt2(bad[1])} < {_fmt2(bad[2])}"
    )
  return min_ddb, reasons


def _six_gate_v1_fa_checks(
    ctx: _LeafContext, config: SqnrConfig, loc: str
) -> _CheckOutcome:
  """The six checks with format-aware floors (config.format_aware_checks).

  The rules that differ from the fixed six_gate_v1 checks:
    - Resolve deadzones (dz16, dz32) are (1e-4, 2e-4), (4, 16) or (16, 32)
      eps_r**2 for a 1-byte, 2-byte or wider real component of r.
    - The AC floor is 6 dB for T >= 15 dB, else max(1.5, min(6, 0.4 T)) dB.
    - Blocks use a 0.5 gmsq signal floor. A quiet block (0.01 to 0.5 gmsq per
      element) must reach min(block floor, 6 dB) after the slack. The block
      metric is min(raw, quiet).
    - Window AC and correlation thresholds follow eps_c (see
      `_v1fa_floors`). A resolved block between the two thresholds, with
      AC error >= 0.85 x AC variance, gets a 0.5 dB correlation check.
    - Macro windows need 16 nonzero errors and 1e-3 T_noise of variance.
    - With eps_c > eps_r, every correlation floor is capped by the
      correlation that the reference cast to c reaches (quantized oracle).
    - Slices need 32 elements each and use dz16 and the candidate ULP floor.
      Plaquettes between the loud and quiet bands get a correlation check.
    - The centered floor is T - 10 log10(gmsq / var) at or above the AC
      floor. Below it, the centered correlation must reach 0.5 dB.
    - The input-delta floor uses max(dz16, 0.25 eps_c**2) as the format
      limit, and the AC floor in place of 6 dB. With slack and T - in_db below
      the AC floor, the update must reach T - in_db and correlate.
    - An error of at most 0.75 eps_c at a zero reference element is slack
      when c is wider with at most 10 mantissa bits and the RMS is below
      4 eps_c. The peak check uses the error after the slack.
    - Spatial tiles hold 2**18 elements, with fiber tiles for axes that the
    tiles split below one block.

  Args:
    ctx: The leaf context.
    config: The policy.
    loc: Leaf name for messages.

  Returns:
    The metrics and the failed checks, as `_six_gate_v1_checks` returns them.
  """
  leaf = _v1fa_leaf(ctx, config)
  fl = _v1fa_floors(ctx, leaf)
  acc = _V1FaAcc(leaf.ac_floor_db)
  raw = eff = quiet = math.inf
  peak = 0.0
  for ref, cand in ctx.pairs:
    shape, r_dt = _shape_dtype(ref, ctx.read)
    c_dt = _shape_dtype(cand, ctx.read)[1]
    runs = _v1fa_tile_runs(shape, ctx.block_size, _V1FA_TILE_ELEMENTS)
    tile_read = ctx.read
    if (
        ctx.runner is not None
        and sum(len(tiles) for _, tiles in runs) > 1
        and math.prod(shape) * (r_dt.itemsize + c_dt.itemsize)
        <= _V1FA_SHARD_FETCH_MAX_BYTES
    ):
      ref, cand = ctx.read(ref, ()), ctx.read(cand, ())
      tile_read = default_read
    for only_axes, tiles in runs:
      for sl in tiles:
        t_raw, t_eff, t_quiet, t_peak = _v1fa_tile(
            tile_read(ref, sl),
            tile_read(cand, sl),
            ctx,
            leaf,
            fl,
            acc,
            only_axes,
        )
        raw, eff = min(raw, t_raw), min(eff, t_eff)
        quiet, peak = min(quiet, t_quiet), max(peak, t_peak)
  g_cdb, reasons = _v1fa_centered(ctx, leaf, loc)
  blk_fl = leaf.block_floor_db
  if eff < blk_fl:
    reasons.append(f"{loc}: min_block_sqnr_db {_fmt2(eff)} < {_fmt2(blk_fl)}")
  elif leaf.ulp and raw < (
      raw_fl := min(blk_fl, leaf.ulp1_db - _V1_SLACK_ULP_TOL_DB)
  ):
    reasons.append(f"{loc}: min_block_sqnr_db {_fmt2(raw)} < {_fmt2(raw_fl)}")
  elif quiet < (quiet_fl := min(blk_fl, _V1FA_QUIET_DB)):
    reasons.append(
        f"{loc}: min_block_sqnr_db {_fmt2(quiet)} < {_fmt2(quiet_fl)}"
    )
  if not acc.ac_ok:
    reasons.append(
        f"{loc}: min_ac_snr_db {_fmt2(0.0 if acc.ac_db is None else acc.ac_db)}"
        f" < {_fmt2(leaf.ac_floor_db)}"
    )
  if acc.corr is not None:
    reasons.append(
        f"{loc}: macro_corr_snr_db {_fmt2(acc.corr[0])} < {_fmt2(acc.corr[1])}"
    )
  min_ddb, d_reasons = _v1fa_input_delta(ctx, leaf, loc)
  reasons.extend(d_reasons)
  if peak > _V1_PEAK_MAX:
    reasons.append(
        f"{loc}: peak_error_rms_ratio {_fmt2(peak)} > {_fmt2(_V1_PEAK_MAX)}"
    )
  return _CheckOutcome(
      metrics=dict(
          centered_snr_db=g_cdb,
          min_block_sqnr_db=min(raw, quiet),
          min_ac_snr_db=acc.ac_db,
          min_delta_sqnr_db=min_ddb,
          peak_error_rms_ratio=peak,
      ),
      reasons=tuple(reasons),
  )


# --- END SIX_GATE_V1 CHECKS ---


# --- BEGIN DERIVED CHECKS (alpha-derived gates) ---
# Honest-noise model of the derived checks: E[e_i**2] = A v_i + B + C h_i.
# Each output y_i is rounded once to a grid with step u_i (the candidate dtype
# or a PrecisionSpec format), so the error has E[e_i**2] = v_i = u_i**2 / 12
# (Widrow and Kollar, "Quantization Noise", 2008). Accumulation and upstream
# rounding add noise that does not scale with u_i: the B term. The B term also
# covers error near zero that comes from larger inputs, so u_i has no near-zero
# floor: a floor at 2**-8 max|y| overstates the step of small elements, biases
# A low, and makes outlier elements look like spikes. The noise of a sum of
# products also scales with its energy sum_k a_k**2 b_k**2, which varies per
# row and column when one operand has per-channel outliers: the C h term, with
# h a row-column estimate of that energy (`_dc_energy`). The checks fit A, B
# and C by least squares on the leaf and test the fit against the leaf
# structure. The fit keeps A >= _DC_MIN_A, so every element keeps its rounding
# variance. The checks then grade each element with max(h, y**2) in place of
# h: when one product holds most of the energy of an element (heavy-tailed
# inputs), the row-column mean h is far below y**2, and the honest error of
# the input rounding is about eps_in |y|. The spike bound of an element with
# y**2 below the resolution of the reference dtype at the mean reference power
# also allows e**2 = y**2: an honest kernel can flush it to zero.
# A fitted term can take in extra noise of the candidate. On inputs with
# per-channel outliers, the fitted C can take in extra noise in the
# low-energy columns. The column-noise check (`_dc_column_worst`) bounds it
# with a prior on C (`_dc_column_prior`). The same check catches a small gain
# error on one column: its error is below the block and spike bounds at each
# element, but adds up over the column. Extra noise that B takes in (the same
# variance in every element) raises the block and spike bounds of every
# element, so it can hide a local error. The checks cap B by the noise budget
# of the rounding sources (`_dc_flat_cap`).

# Safety factor on the block-noise bound (3 dB). The bound is the chi-square
# quantile for normal e. If e has kurtosis kappa (3 for normal e, 1.8 for one
# uniform rounding), the block sum of e**2 / sigma**2 matches chi2 with
# n * 2 / (kappa - 1) degrees of freedom instead of n. The Wilson-Hilferty
# quantile ratio of the two is at most 2.0 for kappa <= 4.76, at every n >= 1
# and every z <= 7.6 (alpha / n_blocks >= 1e-14). A sum of K products of
# normal terms has kappa = 3 + 6 / K, so the factor covers every K >= 4.
_DC_BLOCK_SAFETY = 2.0
# Safety factor on the spike bound (6 dB). The bound is z(alpha / 2N) for a
# normal e. Accumulated error is a sum of K products of normal terms, which has
# heavier tails. Its upper quantile over the normal one, at tail p, is 1.67 for
# K = 6 at p = 1e-9 and 2.07 for K = 6 at p = 1e-16 (exact chi-square difference
# form). A single rounding has |e| <= u / 2 = 1.7 sigma, far below the bound.
_DC_SPIKE_SAFETY = 2.0
# Smallest element count of a column in the column-noise check. A column
# with fewer elements is left to the block-noise check.
_DC_MIN_COLUMN = 32
# Extra safety factor on the column-noise bound, on top of _DC_BLOCK_SAFETY.
# A column of a matmul output shares one column of the right operand. The
# check removes the column mean of e, which holds the shared part when the
# left operand has a nonzero mean. The rest of the shared part is the error
# of a fitted model: the fit holds the mean noise of all columns, not the
# noise of each column.
_DC_COLUMN_SAFETY = 2.0
# Top-k distinct element scores of the isolated-spike test
# (`_dc_isolation_p`).
_DC_ISOLATION_K = 16
# The isolated-spike test fails at a p-value below this level. The test has
# its own false-alarm budget, not alpha: it runs only when the top score is
# above z(alpha / 2N), but a heavy-tailed honest leaf passes that gate often,
# so the level is close to the false-alarm rate of such leaves.
_DC_ISOLATION_P = 1e-3
# Elements per correlation window: 32 blocks of 32. The r**2 floor z**2 / n is
# then below 0.03 for z <= 5.5, far from the honest minimum k / (1 + k) = 0.41.
_DC_CORR_WINDOW = 1024
# Gate on the window AC energy of y over the AC energy of e. A candidate that
# drops the window AC gives 1. A candidate that is noise of the same variance as
# y, but independent of it, gives 1/2. 1/sqrt(2) is 1.5 dB from both, so the
# gate tests the first and skips the second: noise in place of a small part
# (for example the AC of a DC-dominated leaf, or a quiet complex part) is not
# tested, and passes when the block-noise check and the global floor pass. A
# skipped window with a significantly negative correlation on the centered
# transform is still tested (see `_dc_window_corr`).
_DC_CORR_GATE = 1.0 / math.sqrt(2.0)
# The window correlation uses the error sums up to see / syy = 1/4. Then
# sqrt(scc) >= sqrt(syy) - sqrt(see) gives scc / syy >= 1/4, so the
# denominator of `_dc_corr_see_db` has no cancellation.
_DC_CORR_SEE_MAX_A = 0.25
# A window needs at least 4 z**2 samples, so that the r**2 floor z**2 / n is
# at most 1/4, below the honest minimum k / (1 + k) = 0.41.
_DC_MIN_SAMPLES_Z2 = 4.0
# The reference dtype resolves an AC energy above 16 eps**2 of the energy of
# the reference values that enter the window: a standard deviation of 4 eps,
# that is 2 ulp at the top binade.
_DC_RESOLVE_EPS_FACTOR = 16.0
# An input view is a residual base only when it is at least one bit closer to
# y than zero: 20 log10(2) dB.
_DC_DELTA_MIN_IN_DB = 20.0 * math.log10(2.0)
# By the same one-bit rule, the update is present in the candidate when the
# gain g = sum(d (c - x)) / sum(d**2) of c - x on d = y - x is within one bit
# of 1: |1 - g| < 1/2. An honest candidate with a small systematic gain error
# (an approximate function, a different normalization) stays inside it. A
# passthrough, an attenuated, wrong-sign or 2x update, or noise in place of
# the update is outside it.
_DC_DELTA_GAIN_TOL = 10.0 ** (-_DC_DELTA_MIN_IN_DB / 20.0)
# Tests of the input-delta family that use alpha: gain, sign count and
# correlation. Each gets alpha / _DC_DELTA_TESTS of the family (a Bonferroni
# split), so the family stays at or below alpha.
_DC_DELTA_TESTS = 3
# Correlation transforms per window position: centered and first difference
# in two orientations, and the 2-D mixed difference.
_DC_TRANSFORMS = 5
# Smallest count of row tiles for which `_dc_spatial` computes the window
# sums of the correlation check on a device. The kernel compiles once per
# row-tile shape, which costs more than the host pass of a small leaf.
_DC_DEVICE_MIN_TILES: int = 16
# Smallest count of row tiles of one layout for which `_dc_spatial` computes
# the block, spike and column sums on a device. The kernel compiles once per
# layout, as for the window sums. The spatial pass runs only when the window
# sums run on the device too, so that `_dc_spatial` reads no tile to the host.
# Thus the minimum in effect is the larger of this and _DC_DEVICE_MIN_TILES,
# and `_dc_spatial_device_pass` uses that larger value.
_DC_SPATIAL_DEVICE_MIN_TILES: int = 16
# Smallest count of row tiles for which `_dc_fit_energy` computes its binned
# sums on a device.
_DC_FIT_DEVICE_MIN_TILES: int = 16
# Floor on the fitted A. One round-to-nearest into the candidate format has
# E[e**2] = u**2 / 12, so A = 1 is the prior for one honest rounding. The fit
# can go far below it when most errors are 0. This is the case when the
# reference and the candidate round values that are almost equal to the same
# grid (a different summation order): only a few elements differ, each by one
# step. With A < 1 such a step looks like a spike. At A = 1 the largest honest
# step |e| = u is sqrt(12) = 3.5 sigma, which is below the spike bound
# _DC_SPIKE_SAFETY * z(alpha / 2N) for every alpha <= 0.08 and N >= 1
# (2 * 4.9 = 9.8 at alpha = 1e-6, N = 1).
_DC_MIN_A = 1.0
# Offset of the frexp exponent of v in the fit bins. float64 exponents span
# -1073..1024, so 1100 holds them all.
_DC_BIN_OFFSET = 1100
# Reweighting rounds of the fit. Each round moves the weights to the current
# fit. Five rounds are a fixed cost, not a convergence test. The weights only
# set how the bins are balanced: each round is a valid weighted least-squares
# fit, and the checks grade against the last one.
_DC_FIT_ITERATIONS = 5
# Floor of the fit variance relative to its largest bin. 1e-12 caps the
# weight ratio at 1e24, so the weighted sums stay finite in float64.
_DC_FIT_REL_FLOOR = 1e-12
# Share of the noise power that the global floor allows, as the smallest flat
# noise budget of `_dc_flat_cap`. Under AUTO the floor is 6 dB below the
# expected SQNR, so a quarter of its noise power is the expected rounding
# noise. An explicit floor below the expected SQNR (the caller allows more
# sources) widens the budget by the same rule.
_DC_FLAT_FLOOR_SHARE = 0.25
# Smallest B that `_dc_flat_cap` allows, as a share of the budget q P. The
# rounding part A mean(v) of one honest rounding is about q P (the
# expected SQNR follows the same rounding model), so q P - A mean(v) is near 0
# and leaves no room for small honest noise that does not scale with v. A
# quarter of the budget adds at most 1 dB to the variance of such a leaf.
_DC_FLAT_MIN_SHARE = 0.25
# Largest prescaled input energy h. The fit sums w * h * h over the elements of
# a bin in float64, with weights w up to 1e24 (about 2**80), see
# `_DC_FIT_REL_FLOOR`. h <= 2**400 keeps h * h <= 2**800 and leaves more than
# 2**140 for the weights and the bin counts. A larger h is an energy more than
# 1e120 times the square of the output, which gives no energy term.
_DC_MAX_INPUT_ENERGY = 2.0**400

# A rounding format: (nmant, minexp, emax, block), see `_dc_formats`.
_DcFormat = tuple[int, int, int, int]


@dataclasses.dataclass(frozen=True)
class _DcTransform:
  """One correlation transform of a tile, flattened over the tile rows.

  Attributes:
    name: Report field name of the transform.
    y: Transformed reference, shape (n, components).
    c: Transformed candidate, same shape.
    v: Honest rounding variance of the transformed values, same shape.
    y2: Sum of the squares of the reference values that enter each transformed
      value, same shape.
    mask: Element mask, shape (n,).
  """

  name: str
  y: np.ndarray
  c: np.ndarray
  v: np.ndarray
  y2: np.ndarray
  mask: np.ndarray


def _dc_z(tail: float) -> float:
  """Returns z with P(N(0, 1) > z) = tail."""
  return -statistics.NormalDist().inv_cdf(min(max(tail, 1e-300), 0.5))


def _dc_chi2_upper(n: np.ndarray, z: float) -> np.ndarray:
  """Upper quantile of chi2_n / n at normal score z (Wilson-Hilferty)."""
  h = 2.0 / (9.0 * np.maximum(n, 1.0))
  return np.maximum(1.0 - h + z * np.sqrt(h), 0.0) ** 3


def _dc_formats(ctx: _LeafContext) -> list[_DcFormat]:
  """Returns (nmant, minexp, emax, block) for each rounding format.

  The formats are the candidate dtype and the float names in the PrecisionSpec.
  block is 0 for an element format, else the elements per power-of-two scale
  along the last axis (the OCP MX rule: scale = 2**(floor(log2 amax) - emax)).

  Args:
    ctx: The leaf context.
  """
  p = ctx.precision
  names = [ctx.cand_dtype, p.output_dtype, p.accumulator_dtype]
  names.extend(p.operand_dtypes)
  out = set()
  for name in names:
    blk = 0
    if isinstance(name, str) and name in BLOCK_SCALED_FORMATS:
      name, blk = BLOCK_SCALED_FORMATS[name]
    if name is None:
      continue
    try:
      fi = ml_dtypes.finfo(np.dtype(name))
    except (TypeError, ValueError):
      continue
    out.add((int(fi.nmant), int(fi.minexp), int(fi.maxexp) - 1, blk))
  return sorted(out)


def _dc_var(
    y: np.ndarray,
    fmts: Sequence[_DcFormat],
    ctx: _LeafContext,
    capped: bool = True,
) -> np.ndarray:
  """Returns the honest rounding variance v = u**2 / 12 of each component.

  Args:
    y: Scaled reference tile, shape core + (components,).
    fmts: The output of `_dc_formats`.
    ctx: The leaf context.
    capped: Whether to cap v at y**2. The error of an element below u / 2 is at
      most |y|, so the cap gives the tighter bound on its error. The correlation
      gate uses the uncapped v: an element below u / 2 can round to 0, so its AC
      is not a signal that the candidate must keep.

  An exact zero has no exponent (frexp(0) gives 0, as for values in [0.5, 1)).
  It gets the exponent `low`, below every format, so its step is the subnormal
  step of the format: the limit of u as y goes to 0. A block of zeros has no
  scale, so its step is 0. The uncapped v of a zero is then not a top-binade
  step, which would mask the AC of a sparse or ReLU leaf from the correlation
  gate.
  """
  a = np.abs(y)
  # Far below every float64 exponent, and 2 * low still fits in int64.
  low = np.int64(np.iinfo(np.int32).min // 2)
  e_y = np.where(a > 0.0, np.frexp(a)[1] - 1, low)
  ex = np.full(y.shape, low, np.int64)
  for nmant, minexp, emax, blk in fmts:
    lo = np.int64(minexp - ctx.shift)
    if blk and y.ndim >= 2:
      a_el = np.max(a, -1)
      starts = np.arange(0, a_el.shape[-1], blk)
      amax = np.maximum.reduceat(a_el, starts, axis=-1)
      cnt = np.diff(np.append(starts, a_el.shape[-1]))
      e_amax = np.where(amax > 0.0, np.frexp(amax)[1] - 1 - emax, low)
      e_s = np.repeat(e_amax, cnt, axis=-1)[..., None]
      # The scale maps amax into [2**emax, 2**(emax + 1)), above the largest
      # element value for E2M1 (6 of [4, 8)). The top binade saturates, with
      # error up to one step, so its step counts double.
      top = (e_y >= e_s + emax).astype(np.int64)
      ex = np.maximum(ex, np.maximum(e_y, e_s + minexp) - nmant + top)
      continue
    ex = np.maximum(ex, np.maximum(e_y, lo) - nmant)
  if not capped:
    return np.ldexp(1.0 / 12.0, 2 * ex)
  # An element below u / 2 can round to 0, so its error is at most |y|. This
  # also gives v = 0 at y = 0, where a rounding is exact.
  return np.minimum(np.ldexp(1.0 / 12.0, 2 * ex), np.square(y))


def _dc_tile(
    ctx: _LeafContext,
    s_i: int,
    sl: tuple[slice, ...],
    fmts: Sequence[_DcFormat],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
  """Returns scaled (y, c, v_uncapped, mask, h) for a tile.

  y, c and v_uncapped have the shape (rows, L, components). The rows are the
  rows of the (h, L) planes of the tile, plane after plane, so rows is a
  multiple of h. h is the tile length along axis -2 of the leaf, or 1 for a
  leaf with fewer than two axes. y and c are zero where an element is not
  finite. v_uncapped = u**2 / 12, and 0 where an element is not finite. The
  capped v of `_dc_var` is np.minimum(v_uncapped, y**2). A tile of an empty
  shard gives size-0 arrays.

  Args:
    ctx: The leaf context.
    s_i: Shard index.
    sl: Tile slices.
    fmts: The output of `_dc_formats`.
  """
  rc = as_real(ctx.read(ctx.pairs[s_i][0], sl))
  cc = as_real(ctx.read(ctx.pairs[s_i][1], sl))
  if rc.size == 0:
    # An empty shard, for example (0,) or (4, 0). Callers skip size-0 tiles.
    empty = np.zeros((0, 0, rc.shape[-1]))
    return empty, empty, empty, np.zeros((0, 0), dtype=bool), 1
  if rc.ndim == 1:
    rc, cc = rc[None, None], cc[None, None]
  # The last axis of rc holds the components, so axis -3 is axis -2 of the
  # leaf.
  h = rc.shape[-3] if rc.ndim >= 3 else 1
  m = np.all(np.isfinite(rc) & np.isfinite(cc), -1)
  y = np.where(m[..., None], np.ldexp(rc, -ctx.shift), 0.0)
  c = np.where(m[..., None], np.ldexp(cc, -ctx.shift), 0.0)
  vu = np.where(m[..., None], _dc_var(y, fmts, ctx, capped=False), 0.0)
  shape = (-1,) + y.shape[-2:]
  return (
      y.reshape(shape),
      c.reshape(shape),
      vu.reshape(shape),
      m.reshape(shape[:-1]),
      h,
  )


def _dc_block_sums(t: np.ndarray, starts: np.ndarray) -> np.ndarray:
  """Sums `t` over each block of the minor axis, flattened over the rows."""
  return np.add.reduceat(np.sum(t, -1), starts, axis=1).ravel()


def _dc_subnormal_var(ctx: _LeafContext, fmts: Sequence[_DcFormat]) -> float:
  """Returns u**2 / 12 for the finest subnormal step u of the element formats.

  The step is in prescaled units. It is capped at 1, the prescaled leaf
  scale: every prescaled |y| and |c| is below 1, so a coarser step cannot
  apply. The cap also keeps `math.ldexp` and the squares of the result in
  range. Block-scaled formats are left out: their subnormal step is
  relative to a block scale, and a block of zeros has no scale.

  The step is positive, but for a float64 format at a normal leaf scale its
  square is below the float64 range (2**-2148 at shift 0) and rounds to 0.
  A block of reference zeros would then have sigma**2 = 0 and not be graded.
  The result is thus at least the smallest float64 subnormal. That value is
  above the exact u**2 / 12, so the floor can only make the bound more
  lenient.

  Args:
    ctx: The leaf context.
    fmts: The output of `_dc_formats`.
  """
  tiny = float(np.finfo(np.float64).smallest_subnormal)
  return min(
      (
          max(
              math.ldexp(1.0 / 12.0, 2 * min(minexp - ctx.shift - nmant, 0)),
              tiny,
          )
          for nmant, minexp, _, blk in fmts
          if not blk
      ),
      default=0.0,
  )


class _DcColEnergy:
  """Collects the column means of y**2 per shard, see `_dc_energy`.

  `_dc_fit` adds each tile in its pass over the leaf, so the means need no
  pass of their own. The mean of each column is over its finite elements. A
  component with fewer than two columns of positive mean gets zero means, so
  it has no energy term. A shard gets None when no component is left, when it
  has fewer than two rows with a finite element, or when the derived tiles
  split its last axis. Such a shard has no energy term.
  """

  def __init__(self, ctx: _LeafContext):
    n_shards = len(ctx.pairs)
    self._sums: list[np.ndarray | None] = [None] * n_shards
    self._counts: list[np.ndarray | None] = [None] * n_shards
    self._rows = [0] * n_shards
    self._bad = {
        s_i
        for s_i, sl in ctx.row_tiles
        if sl and sl[-1] != slice(None) and sl[-1].start != 0
    }

  def drop(self, s_i: int) -> None:
    """Gives shard s_i no energy term, for example for an empty tile."""
    self._bad.add(s_i)

  def add(self, s_i: int, y2: np.ndarray, m: np.ndarray) -> None:
    """Adds a tile of shard s_i.

    Args:
      s_i: Shard index.
      y2: y**2 for the y of `_dc_tile`.
      m: The mask of `_dc_tile`.
    """
    if s_i in self._bad:
      return
    # y is 0 where an element is not finite, so the sum is over finite ones.
    part, cnt = np.sum(y2, 0), np.sum(m, 0)
    prev, prev_cnt = self._sums[s_i], self._counts[s_i]
    if prev is not None and prev.shape != part.shape:
      self._bad.add(s_i)
      return
    self._sums[s_i] = part if prev is None else prev + part
    self._counts[s_i] = cnt if prev_cnt is None else prev_cnt + cnt
    self._rows[s_i] += int(np.count_nonzero(np.any(m, 1)))

  def means(self) -> list[np.ndarray | None]:
    """Returns the column means per shard, or None for a shard without them."""
    out: list[np.ndarray | None] = []
    for s_i, (total, cnt) in enumerate(zip(self._sums, self._counts)):
      if (
          s_i in self._bad
          or total is None
          or cnt is None
          or self._rows[s_i] < 2
      ):
        out.append(None)
        continue
      col = np.where(cnt[:, None] > 0, total / np.maximum(cnt, 1)[:, None], 0.0)
      col[:, np.sum(col > 0.0, 0) < 2] = 0.0
      out.append(col if np.any(col > 0.0) else None)
    return out


def _dc_energy(
    cols: Sequence[np.ndarray | None],
    s_i: int,
    sl: tuple[slice, ...],
    y: np.ndarray,
    m: np.ndarray,
) -> np.ndarray | None:
  """Returns the row-column energy h of a tile, or None for no energy term.

  h = r_i c_j, with c_j the mean of y**2 over the finite elements of column j
  of the shard and r_i the mean of y**2 / c_j over the finite elements of the
  tile row with c_j > 0, per component. Columns with c_j = 0 (for example zero
  padding) and elements that are not finite do not enter r_i, so they do not
  scale h. r_i is a mean of
  ratios, so a few high-energy columns do not set the row factor. For a sum
  y = sum_k a_k b_k of independent zero-mean terms, E[y**2] = sum_k a_k**2
  b_k**2 is the variance scale of its accumulated and operand rounding error.
  A rank-one product of row and column means follows it when the row and the
  column energies vary, for example per-channel outliers in one operand.

  Args:
    cols: Column means of y**2 per shard, shape (L, components), or None.
    s_i: Shard index.
    sl: Tile slices.
    y: Scaled reference tile, shape (rows, L, components).
    m: Element mask of the tile, shape (rows, L).
  """
  col = cols[s_i]
  if col is None:
    return None
  if sl:
    col = col[sl[-1]]
  valid = m[..., None] & (col > 0.0)
  with np.errstate(all="ignore"):
    ratio = np.where(valid, np.square(y) / col, 0.0)
  n_valid = np.maximum(np.sum(valid, 1, keepdims=True), 1)
  return np.sum(ratio, 1, keepdims=True) / n_valid * col


def _dc_input_energy(
    ctx: _LeafContext,
    s_i: int,
    sl: tuple[slice, ...],
    y: np.ndarray,
    m: np.ndarray,
) -> np.ndarray:
  """Returns the energy h of a tile from the `input_energy` of `audit_leaf`.

  h is the energy of the summed input terms of each element, for example
  sum_k a[i, k]**2 b[k, j]**2 for a matmul, prescaled as y**2. An output that
  is small by cancellation still has the large energy of its terms, so its
  rounding error is graded at the scale of its terms. Each component of an
  element gets the same h. h is 0 where the element is not finite or the
  energy is not a finite value of at least 0, and where the prescaled energy
  is above `_DC_MAX_INPUT_ENERGY`.

  Args:
    ctx: The leaf context. ctx.input_energy is not None.
    s_i: Shard index.
    sl: Tile slices.
    y: Scaled reference tile, shape (rows, L, components).
    m: Element mask of the tile, shape (rows, L).
  """
  assert ctx.input_energy is not None
  raw = np.asarray(ctx.read(ctx.input_energy[s_i], sl), np.float64)
  raw = raw.reshape(m.shape)
  with np.errstate(all="ignore"):
    # Scale first: a finite energy can overflow when the output is tiny.
    scaled = np.ldexp(raw, -2 * ctx.shift)
    ok = m & (scaled <= _DC_MAX_INPUT_ENERGY) & (raw >= 0.0)
    h = np.where(ok, scaled, 0.0)
  return np.repeat(h[..., None], y.shape[-1], -1)


def _dc_tile_energy(
    ctx: _LeafContext,
    cols: Sequence[np.ndarray | None],
    s_i: int,
    sl: tuple[slice, ...],
    y: np.ndarray,
    m: np.ndarray,
) -> np.ndarray | None:
  """Returns h of a tile: `_dc_input_energy` when given, else `_dc_energy`."""
  if ctx.input_energy is not None:
    return _dc_input_energy(ctx, s_i, sl, y, m)
  return _dc_energy(cols, s_i, sl, y, m)


def _dc_add_bins(
    acc: MutableMapping[int, np.ndarray], *, keys: np.ndarray, sums: np.ndarray
) -> None:
  """Adds the sums of bins to acc, by the bin keys of `_dc_fit_energy`.

  Args:
    acc: Bin key -> the sums of the bin.
    keys: The key of each bin.
    sums: The sums, shape (sums per bin, bins).
  """
  for j, key in enumerate(keys.tolist()):
    old = acc.get(key)
    acc[key] = sums[:, j].copy() if old is None else old + sums[:, j]


def _dc_fit_bin_key(
    *, exp_v: np.ndarray, exp_h: np.ndarray, has_h: np.ndarray
) -> np.ndarray:
  """Returns the bin keys of `_dc_fit_energy`.

  The host and the device tiles add their sums to one map by this key.

  Args:
    exp_v: The frexp exponents of v.
    exp_h: The frexp exponents of h. Not used where has_h is False.
    has_h: Whether h > 0. All h = 0 of one v exponent share one bin.
  """
  kh = np.where(has_h, exp_h + _DC_BIN_OFFSET, 0)
  return (exp_v + _DC_BIN_OFFSET) * (2 * _DC_BIN_OFFSET) + kh


def _dc_col_in_kernel_range(col: np.ndarray) -> bool:
  """Returns whether the positive column energies fit the device kernels.

  Args:
    col: The column means of y**2 of a shard, with at least one above 0.
  """
  pos = col[col > 0.0]
  return not (
      np.min(pos) < np.max(pos) * 2.0**-sqnr_stats.DC_SPATIAL_COLUMN_RANGE
  )


def _dc_device_layouts(
    ctx: _LeafContext, runner: sqnr_stats.DeviceRunner, *, min_tiles: int
) -> set[tuple[int, ...]]:
  """Returns the tile layouts with at least min_tiles row tiles.

  A device kernel compiles once per tile layout. A layout with fewer tiles,
  such as the last tile of a shard, is computed on the host.

  Args:
    ctx: The leaf context.
    runner: The device runner of the leaf.
    min_tiles: The smallest count of row tiles of a layout for the device.
  """
  counts = collections.Counter(
      sqnr_stats.dc_tile_layout(runner.tile_shape(ctx.pairs[s_i][0], sl))
      for s_i, sl in ctx.row_tiles
  )
  return {
      layout
      for layout, count in counts.items()
      if count >= min_tiles and math.prod(layout) > 0
  }


def _dc_put_tile_col(
    runner: sqnr_stats.DeviceRunner,
    cache: MutableMapping[tuple[int, int | None, int | None], Any],
    col: np.ndarray,
    *,
    s_i: int,
    sl: tuple[slice, ...],
    ref: Any,
    cand: Any,
) -> Any:
  """Returns the column energies of a tile on the device.

  The tiles of a shard with the same columns share one copy on the device.

  Args:
    runner: The device runner of the leaf.
    cache: Copies on the device, per shard and column range. Updated here.
    col: The column energies of the shard.
    s_i: The shard of the tile.
    sl: The tile slices.
    ref: The reference shard, for the device placement.
    cand: The candidate shard, for the device placement.
  """
  key = (s_i, sl[-1].start, sl[-1].stop) if sl else (s_i, None, None)
  col_t = cache.get(key)
  if col_t is None:
    col_t = runner.put(col[sl[-1]] if sl else col, "float32", ref, cand)
    cache[key] = col_t
  return col_t


def _dc_fit_energy_tile(
    ctx: _LeafContext,
    fmts: Sequence[_DcFormat],
    cols: Sequence[np.ndarray | None],
    *,
    s_i: int,
    sl: tuple[slice, ...],
    acc: MutableMapping[int, np.ndarray],
) -> None:
  """Adds the binned sums of `_dc_fit_energy` for one row tile to acc.

  Args:
    ctx: The leaf context.
    fmts: The output of `_dc_formats`.
    cols: Column means of y**2 per shard, see `_dc_energy`. None for a shard
      without an energy term.
    s_i: The shard of the tile.
    sl: The tile slices.
    acc: Bin key -> the sums of the bin.
  """
  if cols[s_i] is None and ctx.input_energy is None:
    return
  y, c, vu, m, _ = _dc_tile(ctx, s_i, sl, fmts)
  if y.size == 0:
    return
  v = np.minimum(vu, np.square(y))
  h = _dc_tile_energy(ctx, cols, s_i, sl, y, m)
  if h is None:
    return
  mk = np.broadcast_to(m[..., None], y.shape).ravel()
  v, h, e2 = v.ravel()[mk], h.ravel()[mk], np.square(c - y).ravel()[mk]
  # Bin 0 of v (reference zeros) stays out, as in `_dc_fit`.
  keep = v > 0.0
  v, h, e2 = v[keep], h[keep], e2[keep]
  _, exp_v = np.frexp(v)
  _, exp_h = np.frexp(h)
  keys, inv = np.unique(
      _dc_fit_bin_key(exp_v=exp_v, exp_h=exp_h, has_h=h > 0.0),
      return_inverse=True,
  )
  rows = (None, v, h, v * v, v * h, h * h, e2, e2 * v, e2 * h)
  part = np.stack([np.bincount(inv, w, minlength=keys.size) for w in rows])
  _dc_add_bins(acc, keys=keys, sums=part)


@dataclasses.dataclass(frozen=True)
class _DcFitShard:
  """The inputs of `sqnr_stats.dc_fit_energy_kernel` for one shard of a leaf.

  Attributes:
    params: The kernel parameters of `sqnr_stats.dc_fit_energy_params`.
    params_on_device: params, on the device.
    col: The column means of y**2 over their largest one.
  """

  params: np.ndarray
  params_on_device: Any
  col: np.ndarray


def _dc_fit_shards(
    ctx: _LeafContext,
    runner: sqnr_stats.DeviceRunner,
    cols: Sequence[np.ndarray | None],
) -> list[_DcFitShard | None]:
  """Returns the device inputs of each shard of a leaf, or None for the host.

  A shard without an energy term, and a shard whose column energies span more
  than the range of the kernel, are computed on the host.

  Args:
    ctx: The leaf context.
    runner: The device runner of the leaf.
    cols: Column means of y**2 per shard, see `_dc_energy`. None for a shard
      without an energy term.
  """
  shards: list[_DcFitShard | None] = []
  for s_i, (ref, cand) in enumerate(ctx.pairs):
    col = cols[s_i]
    if col is None or not _dc_col_in_kernel_range(col):
      shards.append(None)
      continue
    pos = col[col > 0.0]
    top, low = float(np.max(pos)), float(np.min(pos))
    # Every prescaled y**2 is below 1, so h < top / low.
    _, kh_top = math.frexp(top / low)
    params = sqnr_stats.dc_fit_energy_params(shift=ctx.shift, kh_top=kh_top)
    shards.append(
        _DcFitShard(
            params=params,
            params_on_device=runner.put(params, "float32", ref, cand),
            col=col / top,
        )
    )
  return shards


def _dc_fetch_fit_bins(
    runner: sqnr_stats.DeviceRunner,
    shards: Sequence[_DcFitShard | None],
    states: Mapping[int, Any],
) -> dict[int, np.ndarray]:
  """Copies the bin states of the device tiles to the host.

  Args:
    runner: The device runner of the leaf.
    shards: The output of `_dc_fit_shards`.
    states: The bin state on the device, per shard index.

  Returns:
    The sums of the device tiles per bin key of `_dc_fit_energy`.
  """
  acc: dict[int, np.ndarray] = {}
  keys = list(states)
  fetched = runner.backend.fetch([states[k] for k in keys]) if keys else []
  for s_i, state in zip(keys, fetched, strict=True):
    shard = shards[s_i]
    if shard is None:
      continue
    kv, kh, has_h, sums = sqnr_stats.dc_fit_bins(state, shard.params)
    bin_keys = _dc_fit_bin_key(exp_v=kv, exp_h=kh, has_h=has_h)
    _dc_add_bins(acc, keys=bin_keys, sums=sums)
  return acc


def _dc_fit_device_eligible(
    ctx: _LeafContext, runner: sqnr_stats.DeviceRunner
) -> bool:
  """Returns whether `_dc_fit_energy` can compute its sums on the device.

  Args:
    ctx: The leaf context.
    runner: The device runner of the leaf.
  """
  return (
      len(ctx.row_tiles) >= _DC_FIT_DEVICE_MIN_TILES
      and runner.supports(*sqnr_stats.DC_FIT_OPS)
      and all(runner.kernel_dtype(r, c) == "float32" for r, c in ctx.pairs)
  )


def _dc_fit_energy_device_pass(
    ctx: _LeafContext,
    fmts: Sequence[_DcFormat],
    cols: Sequence[np.ndarray | None],
) -> tuple[dict[int, np.ndarray], list[tuple[int, tuple[slice, ...]]]] | None:
  """The binned sums of `_dc_fit_energy` on a device.

  The device path runs only for a leaf of device arrays with at least
  _DC_FIT_DEVICE_MIN_TILES row tiles and the float32 kernel dtype, on a
  backend whose `ArrayOps` have the methods that the kernel needs. A shard
  whose column energies span more than the range of the kernel, and a tile
  whose values or bins are outside that range, are computed on the host.

  Args:
    ctx: The leaf context.
    fmts: The output of `_dc_formats`.
    cols: Column means of y**2 per shard, see `_dc_energy`. None for a shard
      without an energy term.

  Returns:
    None when the leaf takes the host path. Else (the sums of the device
    tiles per bin key, the row tiles that the host computes).
  """
  runner = ctx.runner
  # The fit kernel takes its energy only from the column means of y**2. A
  # leaf with input_energy uses the per-tile energy of `_dc_tile_energy`, so
  # its fit sums are computed on the host.
  if (
      runner is None
      or ctx.input_energy is not None
      or not _dc_fit_device_eligible(ctx, runner)
  ):
    return None
  layouts = _dc_device_layouts(ctx, runner, min_tiles=_DC_FIT_DEVICE_MIN_TILES)
  if not layouts:
    return None
  shards = _dc_fit_shards(ctx, runner, cols)
  cols_on_device: dict[tuple[int, int | None, int | None], Any] = {}
  # The bin state on the device, per shard index.
  states: dict[int, Any] = {}

  def start(s_i: int, sl: tuple[slice, ...]) -> Any:
    shard = shards[s_i]
    ref, cand = ctx.pairs[s_i]
    layout = sqnr_stats.dc_tile_layout(runner.tile_shape(ref, sl))
    if shard is None or layout not in layouts:
      return None
    col_t = _dc_put_tile_col(
        runner, cols_on_device, shard.col, s_i=s_i, sl=sl, ref=ref, cand=cand
    )
    state = states.get(s_i)
    if state is None:
      state = np.zeros(sqnr_stats.dc_fit_state_size())
    pending, states[s_i] = runner.start_dc_fit_energy(
        "float32",
        ref,
        cand,
        sl,
        fmts,
        params=shard.params_on_device,
        col=col_t,
        state=state,
    )
    return pending

  results = sqnr_stats.run_tiles(runner, ctx.row_tiles, start, lambda *_: True)
  # A device tile gives True when the host computes it.
  host_tiles = [
      tile for tile, res in zip(ctx.row_tiles, results, strict=True) if res
  ]
  return _dc_fetch_fit_bins(runner, shards, states), host_tiles


def _dc_fit_energy(
    ctx: _LeafContext,
    fmts: Sequence[_DcFormat],
    fit: tuple[float, float],
    cols: Sequence[np.ndarray | None],
) -> tuple[float, float, float]:
  """Fits E[e**2] = A v + B + C h with A >= _DC_MIN_A, B >= 0 and C >= 0.

  The fit is the reweighted least squares of `_dc_fit`, with one more term.
  It starts from the (A, B) of `_dc_fit` and C = 0. The sums are binned by
  the binary exponents of v and h. A joint fit is needed: with A and B held
  at the values of `_dc_fit`, B holds the noise of the high-energy columns,
  and is too large for the other columns.

  Args:
    ctx: The leaf context.
    fmts: The output of `_dc_formats`.
    fit: (A, B) from `_dc_fit`.
    cols: Column means of y**2 per shard, see `_dc_energy`.

  Returns:
    (A, B, C). When the constrained fit gives C = 0, C is 0 and (A, B) is the
    input.
  """
  acc: dict[int, np.ndarray] = {}
  host_tiles = ctx.row_tiles
  device = _dc_fit_energy_device_pass(ctx, fmts, cols)
  if device is not None:
    acc, host_tiles = device
  for s_i, sl in host_tiles:
    _dc_fit_energy_tile(ctx, fmts, cols, s_i=s_i, sl=sl, acc=acc)
  if not acc:
    return fit[0], fit[1], 0.0
  n_k, v_k, h_k, vv_k, vh_k, hh_k, e_k, ev_k, eh_k = np.stack(
      list(acc.values()), 1
  )
  if not np.any(hh_k > 0.0):
    return fit[0], fit[1], 0.0
  a_fit, b_fit, c_fit = fit[0], fit[1], 0.0
  for _ in range(_DC_FIT_ITERATIONS):
    s2 = (a_fit * v_k + c_fit * h_k) / n_k + b_fit
    s2_max = float(np.max(s2))
    if not s2_max > 0.0:
      break
    s2 = np.maximum(s2, _DC_FIT_REL_FLOOR * s2_max)
    w = np.square(s2_max / s2)
    g = np.array([
        [np.sum(w * vv_k), np.sum(w * v_k), np.sum(w * vh_k)],
        [np.sum(w * v_k), np.sum(w * n_k), np.sum(w * h_k)],
        [np.sum(w * vh_k), np.sum(w * h_k), np.sum(w * hh_k)],
    ])
    r = np.array([np.sum(w * ev_k), np.sum(w * e_k), np.sum(w * eh_k)])
    a_fit, b_fit, c_fit = (float(x) for x in _dc_bounded_lsq3(g, r))
  if not c_fit > 0.0:
    return fit[0], fit[1], 0.0
  return a_fit, b_fit, c_fit


def _dc_bounded_lsq3(g: np.ndarray, r: np.ndarray) -> np.ndarray:
  """Minimizes x g x - 2 r x over A >= _DC_MIN_A, B >= 0, C >= 0.

  x = (A, B, C), g and r are the weighted normal equations of
  `_dc_fit_energy`, so the objective is the weighted residual of the fit up
  to a constant. The problem is convex, so its minimum is the stationary
  point of one face of the box: the interior, a face, an edge or the vertex
  (_DC_MIN_A, 0, 0). Each of the 8 is solved with the other coordinates at
  their bounds, and the feasible point with the smallest objective is kept.
  A clamp of the unconstrained solution would keep an A that compensates
  for a negative B or C.

  Args:
    g: The 3x3 weighted normal matrix.
    r: The weighted right-hand side.

  Returns:
    The minimizer (A, B, C).
  """
  lo = np.array([_DC_MIN_A, 0.0, 0.0])
  best = lo
  best_obj = float(lo @ g @ lo - 2.0 * r @ lo)
  for n_free in (1, 2, 3):
    for free in itertools.combinations(range(3), n_free):
      f = list(free)
      fixed = [i for i in range(3) if i not in free]
      g_ff = g[np.ix_(f, f)]
      # By Sylvester's criterion, g_ff is positive definite when its diagonal
      # and the leading minors of the equilibrated matrix (unit diagonal) are
      # positive. The minors must be above a margin of 1e-12, so that a
      # near-singular face is not solved. The test runs on the equilibrated
      # matrix, so that it does not depend on the scale of g: at a small
      # scale, det(g_ff) and the product of its diagonal can underflow to 0.
      d = np.diag(g_ff)
      if not np.all(d > 0.0):
        continue
      s = np.sqrt(d)
      g_eq = g_ff / np.outer(s, s)
      if not all(
          np.linalg.det(g_eq[:k, :k]) > 1e-12 for k in range(2, n_free + 1)
      ):
        continue
      # The solve also runs on the equilibrated matrix. On g_ff, a subnormal
      # diagonal entry or a wide range of scales loses the pivot to rounding:
      # the solve then raises on a matrix that passed the test above, or
      # gives a wrong point.
      x = lo.copy()
      rhs = r[f] - g[np.ix_(f, fixed)] @ lo[fixed]
      with np.errstate(all="ignore"):
        x[f] = np.linalg.solve(g_eq, rhs / s) / s
      # A NaN or an infinity fails this test.
      if not np.all(np.isfinite(x[f]) & (x[f] >= lo[f])):
        continue
      obj = float(x @ g @ x - 2.0 * r @ x)
      if obj < best_obj:
        best, best_obj = x, obj
  return best


def _dc_fit(
    ctx: _LeafContext, fmts: Sequence[_DcFormat]
) -> tuple[
    float, float, float, tuple[float, float], int, list[np.ndarray | None]
]:
  """Fits E[e**2] = A v + B. Returns (A, B, v_min, means, blocks, cols).

  The fit is weighted least squares with weights 1 / (A v + B)**2, the inverse
  variance of e**2 for normal e, so that a few large elements do not set A.
  The sums are binned by the binary exponent of v, which takes few values, so
  the reweighting runs on the bins and needs one pass over the leaf. The same
  pass collects the column means of y**2 for the energy term.

  Args:
    ctx: The leaf context.
    fmts: The output of `_dc_formats`.

  Returns:
    A tuple (A, B, v_min, means, block count, cols). means is (mean v, mean
    y**2) over the elements of the fit bins (v > 0). v_min is the smallest
    mean v of
    a fit bin. When no bin has v > 0 (for example a reference of zeros), it is
    the variance of the finest subnormal step, from `_dc_subnormal_var`. cols
    holds the column means of y**2 per shard, from `_DcColEnergy`.
  """
  # Bin 0 holds v = 0. Bin k > 0 holds frexp exponent k - _DC_BIN_OFFSET.
  # n, v, v**2, e**2, e**2 v, y**2
  sums = np.zeros((6, 2 * _DC_BIN_OFFSET))
  n_blocks = 0
  cols = _DcColEnergy(ctx)
  for s_i, sl in ctx.row_tiles:
    y, c, vu, m, _ = _dc_tile(ctx, s_i, sl, fmts)
    if y.size == 0:
      cols.drop(s_i)
      continue
    y2 = np.square(y)
    cols.add(s_i, y2, m)
    v = np.minimum(vu, y2)
    mk = np.broadcast_to(m[..., None], y.shape).ravel()
    v, e2 = v.ravel()[mk], np.square(c - y).ravel()[mk]
    k = np.where(v > 0.0, np.frexp(v)[1] + _DC_BIN_OFFSET, 0)
    k = np.clip(k, 0, 2 * _DC_BIN_OFFSET - 1)
    for row, w in enumerate((None, v, v * v, e2, e2 * v, y2.ravel()[mk])):
      sums[row] += np.bincount(k, w, minlength=2 * _DC_BIN_OFFSET)
    n_blocks += y.shape[0] * (-(-y.shape[1] // ctx.block_size))
  # Bin 0 (reference zeros) stays out of the fit. It holds no information on
  # A, and its weight 1 / B**2 grows without bound as B goes to 0. A few zero
  # elements with error then set B alone: the fit alternates between B = 0 and
  # their mean error, and grades them against themselves. `_dc_spatial` grades
  # them against the B of the other bins.
  fit_bins = sums[0] > 0.0
  fit_bins[0] = False
  if not np.any(fit_bins):
    return (
        _DC_MIN_A,
        0.0,
        _dc_subnormal_var(ctx, fmts),
        (0.0, 0.0),
        n_blocks,
        cols.means(),
    )
  n_k, v_k, v2_k, e_k, ev_k, y2_k = sums[:, fit_bins]
  v_min = float(np.min(v_k / n_k))
  # Start from A = 1 and B = mean(e**2). Then a single large element that is
  # exact in the output format (e = 0, large v) gets a small weight from the
  # first round, and cannot pull A to 0.
  a_fit, b_fit = 1.0, float(np.sum(e_k) / max(np.sum(n_k), 1.0))
  for _ in range(_DC_FIT_ITERATIONS):
    s2 = a_fit * v_k / n_k + b_fit
    s2_max = float(np.max(s2))
    if not s2_max > 0.0:
      break  # Every error is 0 and the fit is exact.
    # Weighted least squares does not change when all weights scale by the
    # same factor. Scale them by s2_max**2 so that they stay finite. The floor
    # caps the weight ratio at 1e24 (well inside float64). Without it a bin
    # with e = 0 and v = 0 (for example zeros in the reference) gets the
    # weight 1 / 0 once the fit sets B = 0.
    s2 = np.maximum(s2, _DC_FIT_REL_FLOOR * s2_max)
    w = np.square(s2_max / s2)
    sw, swv, swv2 = np.sum(w * n_k), np.sum(w * v_k), np.sum(w * v2_k)
    swe, swev = np.sum(w * e_k), np.sum(w * ev_k)
    # The fit holds A >= _DC_MIN_A and B >= 0 inside the loop. A clamp of A
    # after an unconstrained fit would keep a B that already holds the v
    # term, and give sigma**2 = 2 v for one binade of rounding.
    det = sw * swv2 - swv * swv
    if det > 1e-12 * sw * swv2:
      a_fit = float((sw * swev - swv * swe) / det)
      b_fit = float((swv2 * swe - swv * swev) / det)
    if det <= 1e-12 * sw * swv2 or a_fit < _DC_MIN_A:
      # At the floor, A v is an upper bound on the rounding part. A bin with
      # mean e**2 below A v shows that the floor is above its noise, not
      # that B is small: B >= 0 already holds there. If such bins enter the
      # refit of B, their negative residuals cancel the excess of the bins
      # where the noise does not scale with v (accumulation error at outputs
      # near zero), and B falls to 0. So B is the weighted mean of the excess
      # max(0, e**2 - A v) per bin. One binade has one bin, so B is its
      # excess over v and sigma**2 stays at v, not 2 v.
      a_fit = _DC_MIN_A
      b_fit = float(np.sum(w * np.maximum(e_k - _DC_MIN_A * v_k, 0.0)) / sw)
    elif b_fit < 0.0:
      a_fit, b_fit = max(_DC_MIN_A, float(swev / swv2)), 0.0
  n_fit = float(np.sum(n_k))
  means = (float(np.sum(v_k)) / n_fit, float(np.sum(y2_k)) / n_fit)
  return a_fit, b_fit, v_min, means, n_blocks, cols.means()


def _dc_partial_noise_model(precision: PrecisionSpec) -> bool:
  """Returns True when the expected SQNR of `precision` leaves out a source.

  This is so for integer formats, block-scaled formats (their error follows
  the largest element of each block, not the element), and an accumulator
  narrower than float32 with an unknown reduction length. The format-based
  bounds of the derived checks (`_dc_flat_cap`, `_dc_column_prior`) then do
  not hold.

  Args:
    precision: The rounding sources of the leaf.
  """
  names = [
      *precision.operand_dtypes,
      precision.output_dtype,
      precision.accumulator_dtype,
  ]
  return bool(
      _integer_formats(precision)
      or any(n is not None and n.lower() in BLOCK_SCALED_FORMATS for n in names)
      or (
          precision.accumulator_dtype is not None
          and precision.reduction_length is None
          and _format_sqnr_db(precision.accumulator_dtype) is not None
      )
  )


def _dc_flat_cap(
    precision: PrecisionSpec,
    threshold_db: float,
    a: float,
    b: float,
    means: tuple[float, float],
) -> float:
  """Returns the fitted B, capped by the noise budget of the rounding sources.

  B is the variance that every element gets on top of its rounding variance.
  The fit sets B from the error of the candidate, so a candidate that adds
  flat noise up to the global floor raises B, and with it the block and spike
  bounds of every element. A local error then passes under the flat noise.
  The cap bounds the flat part of the fitted model, A mean(v) + B, by the
  budget q P, and keeps at least _DC_FLAT_MIN_SHARE of the budget for B. P is
  the mean y**2 and mean(v) the mean v of the fit elements (v > 0), so zero
  padding does not change the cap. q is the larger of 10**(-E / 10), with E
  the expected SQNR of the rounding sources (`expected_sqnr_db`), and
  _DC_FLAT_FLOOR_SHARE times the noise power that the global floor allows.
  The energy term C h stays free: it holds the noise of high-energy rows and
  columns, which a flat budget does not model.

  The cap does not apply when the expected SQNR leaves out a source
  (`_dc_partial_noise_model`).

  Args:
    precision: The rounding sources of the leaf.
    threshold_db: The floor of the local checks: the global floor without the
      term of PrecisionSpec.chained_roundings (`_LeafContext.check_floor_db`).
    a: The fitted A.
    b: The fitted B.
    means: (mean v, mean y**2) of the fit elements, from `_dc_fit`.

  Returns:
    min(B, max(q P - A mean(v), _DC_FLAT_MIN_SHARE q P)), or B when the cap
    does not apply.
  """
  if b <= 0.0 or _dc_partial_noise_model(precision):
    return b
  q = _DC_FLAT_FLOOR_SHARE * 10.0 ** (-threshold_db / 10.0)
  if (exp := expected_sqnr_db(precision)) is not None:
    q = max(q, 10.0 ** (-exp[0] / 10.0))
  v_mean, y2_mean = means
  budget = q * y2_mean
  return min(b, max(budget - a * v_mean, _DC_FLAT_MIN_SHARE * budget))


def _dc_window_corr(
    tr: _DcTransform,
    z: float,
    eps_sq: float,
) -> tuple[np.ndarray, np.ndarray]:
  """AC correlation of candidate and reference on windows.

  A window is tested only when its centered reference sum of squares is above
  the resolution of the reference dtype. The resolution uses the squares of
  the untransformed reference values that enter each transformed value: a
  difference of two large, nearly equal values has a small result but the
  rounding error of the large values.

  Args:
    tr: One transform from `_dc_transforms`.
    z: Normal score of the per-window false-alarm rate.
    eps_sq: finfo(reference dtype).eps ** 2.

  Returns:
    (p_db, p_fl) per window and component, NaN where the window is not
    tested. p_db = -10 log10(1 - r**2) is the share of the window AC of y that
    the candidate explains. p_fl is the same for r**2 = z**2 / n, the largest
    value that a candidate independent of y reaches at the alpha level.
  """
  y, c, v, y2, m = tr.y, tr.c, tr.v, tr.y2, tr.mask
  mw = _window_chunks(m, _DC_CORR_WINDOW)
  cnt = np.sum(mw, 1).astype(np.float64)
  den = np.maximum(cnt, 1.0)[:, None, None]
  mk = mw[..., None]

  def _window_sum(t: np.ndarray) -> np.ndarray:
    return np.sum(np.where(mk, _window_chunks(t, _DC_CORR_WINDOW), 0.0), 1)

  def _dev(t: np.ndarray) -> np.ndarray:
    tw = np.where(mk, _window_chunks(t, _DC_CORR_WINDOW), 0.0)
    return np.where(mk, tw - np.sum(tw, 1, keepdims=True) / den, 0.0)

  dy, dc = _dev(y), _dev(c)
  syy = np.sum(np.square(dy), 1)
  scc = np.sum(np.square(dc), 1)
  syc = np.sum(dy * dc, 1)
  # c - y keeps every bit of an error that is exact in the inputs (a constant
  # offset gives de = 0). It rounds at the scale of its window mean me, so a
  # mean far above the window AC can absorb the AC error: fl(c - y) is then
  # constant. Such windows use dc - dy, centered again, whose rounding is at
  # the scale of the AC.
  ew = np.where(mk, _window_chunks(c - y, _DC_CORR_WINDOW), 0.0)
  me = np.sum(ew, 1, keepdims=True) / den
  de = np.where(mk, ew - me, 0.0)
  del ew
  big_mean = cnt[:, None] * np.square(me[:, 0, :]) > syy + scc
  if np.any(big_mean):
    d = dc - dy
    d = np.where(mk, d - np.sum(d, 1, keepdims=True) / den, 0.0)
    de = np.where(big_mean[:, None, :], d, de)
  see = np.sum(np.square(de), 1)
  g = np.sum(de * (dc + dy), 1)
  q = _window_sum(v)
  res = _DC_RESOLVE_EPS_FACTOR * eps_sq * _window_sum(y2)
  return _dc_window_gate(
      tr.name,
      cnt=cnt,
      syy=syy,
      scc=scc,
      syc=syc,
      see=see,
      g=g,
      q=q,
      res=res,
      z=z,
  )


def _dc_window_gate(
    name: str,
    *,
    cnt: np.ndarray,
    syy: np.ndarray,
    scc: np.ndarray,
    syc: np.ndarray,
    see: np.ndarray,
    g: np.ndarray,
    q: np.ndarray,
    res: np.ndarray,
    z: float,
    rss: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """The window gates and the correlation SNR of `_dc_window_corr`.

  Args:
    name: Report field name of the transform.
    cnt: Sample count of each window, shape (windows,).
    syy: Centered sum of squares of the reference, shape (windows, components).
    scc: The same for the candidate.
    syc: Centered cross sum.
    see: Centered sum of squares of the error e = c - y.
    g: Centered sum of e (y + c).
    q: Window sum of the gate variance.
    res: Resolution of the reference dtype on the window.
    z: Normal score of the per-window false-alarm rate.
    rss: see - sey**2 / syy, with sey the centered sum of e y, from a sum that
      avoids the cancellation of that difference, or None to compute it from see
      and g. See `_dc_corr_see_db`.

  Returns:
    (p_db, p_fl) as `_dc_window_corr` returns them.
  """
  ok = (cnt >= _DC_MIN_SAMPLES_Z2 * z * z)[:, None]
  ok = ok & (syy > _DC_CORR_GATE * q) & (syy > res)
  # On the centered transform, a window with r < -z / sqrt(n) is tested even
  # when the see gate skips it. By the Chebyshev sum inequality,
  # cov(y, f(y)) >= 0 for any monotone elementwise f (round, cast, flush), so
  # honest rounding gives a gain g >= 0 on the window AC. Added noise that is
  # independent of y, or noise in place of a part (g = 0), then reaches
  # r < -z / sqrt(n) with probability at most Phi(-z), the false-alarm rate of
  # the window test. Each window gets one of the two tests, so the rate per
  # window stays Phi(-z). r is set to 0 for syc <= 0, so such a window fails.
  # Differences of a monotone map are not monotone in the differences, so this
  # does not hold for the other transforms: a correctly rounded cast of a
  # staircase can give r near -1 on the diff transform.
  with np.errstate(all="ignore"):
    neg = (syc < 0.0) & (
        -syc
        > z
        / np.sqrt(np.maximum(cnt, 1.0))[:, None]
        * np.sqrt(syy)
        * np.sqrt(scc)
    )
  neg &= name == "centered_corr_snr_db"
  ok &= (syy >= _DC_CORR_GATE * see) | neg
  p_db, p_fl = _dc_corr_see_db(
      syy=syy, scc=scc, syc=syc, see=see, g=g, n=cnt[:, None], z=z, rss=rss
  )
  return np.where(ok, p_db, np.nan), np.where(ok, p_fl, np.nan)


def _dc_corr_see_db(
    *,
    syy: np.ndarray,
    scc: np.ndarray,
    syc: np.ndarray,
    see: np.ndarray,
    g: np.ndarray,
    n: np.ndarray,
    z: float,
    rss: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Correlation SNR from the error sums, and its floor at the alpha level.

  With a = see / syy and b = g / syy, the centered sums of the candidate are
  scc = syy (1 + b) and syc = syy (1 + (b - a) / 2), so

    1 - r**2 = (a - (b - a)**2 / 4) / (1 + b).

  For a <= _DC_CORR_SEE_MAX_A, each term is accurate relative to its own
  size and 1 + b >= 1 / 4, so 1 - r**2 keeps its relative accuracy when it is
  far below the rounding of r**2. The direct form
  1 - (syc / sqrt(syy scc))**2 loses it there: in float64 its result is
  rounding noise above about 120 dB. For a larger a, the candidate can have
  little AC of its own (scc << syy), and then 1 + b is the difference of two
  nearly equal values. The direct form is used there: its error is small
  next to 1 - r**2, which is not small unless the error is mostly a gain.

  Args:
    syy: Centered sum of squares of the reference part.
    scc: Centered sum of squares of the candidate part, same shape.
    syc: Centered cross sum, same shape.
    see: Centered sum of squares of the error e = c - y, same shape.
    g: Centered sum of e (y + c), that is scc - syy, same shape.
    n: Sample count. Broadcasts against syy.
    z: Normal score of the false-alarm rate.
    rss: The residual sum of squares of e regressed on y, see - sey**2 / syy
      (sey = (g - see) / 2), or None to compute it here. Then a - (b - a)**2 / 4
      = rss / syy. Sums with float32 terms lose the relative accuracy of that
      difference for an error that is mostly a gain, so they pass a residual sum
      that does not take a difference.

  Returns:
    (p_db, p_fl), each with the shape of syy, as in `_dc_corr_db`.
  """
  p_direct, p_fl = _dc_corr_db(syy, scc, syc, n, z)
  with np.errstate(all="ignore"):
    a = see / syy
    b = g / syy
    if rss is None:
      one_minus_r2 = (a - np.square(b - a) / 4.0) / (1.0 + b)
    else:
      one_minus_r2 = rss / syy / (1.0 + b)
    p_see = -10.0 * np.log10(np.minimum(np.maximum(one_minus_r2, 0.0), 1.0))
  use_see = (syy > 0.0) & (a <= _DC_CORR_SEE_MAX_A) & (syc > 0.0)
  return np.where(use_see, p_see, p_direct), p_fl


def _dc_corr_db(
    syy: np.ndarray, scc: np.ndarray, syc: np.ndarray, n: np.ndarray, z: float
) -> tuple[np.ndarray, np.ndarray]:
  """Correlation SNR of centered sums and its floor at the alpha level.

  Args:
    syy: Centered sum of squares of the reference part.
    scc: Centered sum of squares of the candidate part, same shape.
    syc: Centered cross sum, same shape.
    n: Sample count. Broadcasts against syy.
    z: Normal score of the false-alarm rate.

  Returns:
    (p_db, p_fl), each with the shape of syy. p_db = -10 log10(1 - r**2).
    p_fl is the same for r**2 = z**2 / n.
  """
  with np.errstate(all="ignore"):
    # r = syc / (sqrt(syy) sqrt(scc)) and not syc**2 / (syy scc): the squares
    # and the product underflow to 0 for prescaled sums near 1e-160, and a
    # window with r**2 = 0 / 0 would not be tested.
    denom = np.sqrt(syy) * np.sqrt(scc)
    r = np.where((syc > 0.0) & (denom > 0.0), syc / denom, 0.0)
    r2 = r * r
    p_db = -10.0 * np.log10(np.maximum(1.0 - np.minimum(r2, 1.0), 0.0))
    fl = np.minimum(z * z / np.maximum(n, 1.0), 1.0)
    p_fl = np.broadcast_to(-10.0 * np.log10(1.0 - fl + 1e-300), p_db.shape)
  return p_db, p_fl


def _dc_diff(t: np.ndarray) -> np.ndarray:
  """First difference along axis 1."""
  return t[:, 1:] - t[:, :-1]


def _dc_mixed_diff(t: np.ndarray) -> np.ndarray:
  """Mixed second difference along axes 0 and 1."""
  return t[1:, 1:] - t[1:, :-1] - t[:-1, 1:] + t[:-1, :-1]


def _dc_pair_sum(t: np.ndarray) -> np.ndarray:
  """Sum of neighbors along axis 1, the variance sum of `_dc_diff`."""
  return t[:, 1:] + t[:, :-1]


def _dc_corner_sum(t: np.ndarray) -> np.ndarray:
  """Sum of the 4 corners, the variance sum of `_dc_mixed_diff`."""
  return t[1:, 1:] + t[1:, :-1] + t[:-1, 1:] + t[:-1, :-1]


def _dc_transforms(
    y: np.ndarray, c: np.ndarray, v: np.ndarray, m: np.ndarray, h: int
) -> Iterator[_DcTransform]:
  """Yields the correlation transforms of a tile.

  The centered transform tests the window mean-free part. The first
  difference also removes per-row constants, and the mixed difference removes
  any separable row-plus-column part. Each runs on row-major windows. The
  first two also run on column-major windows. The rounding variance and the
  squared reference of each transformed value are the sums over the elements
  that enter it. The rows of a tile with leading axes are the rows of several
  (h, L) planes. A difference across rows uses only rows of the same plane,
  so that a per-plane separable part cancels, as in a 2-D leaf.

  Args:
    y: Reference tile, shape (rows, L, components).
    c: Candidate tile.
    v: Rounding variance tile.
    m: Element mask, shape (rows, L).
    h: Rows per plane, from `_dc_tile`. rows is a multiple of h.

  Yields:
    One `_DcTransform` per transform, with y, c, v and y2 of shape
    (n, components) and mask of shape (n,).
  """
  k_c = y.shape[-1]
  y2 = np.square(y)
  # same_plane[r] is True when rows r and r + 1 are in the same plane.
  same_plane = np.arange(1, y.shape[0]) % h != 0

  def _flat(name: str, *ts: np.ndarray) -> _DcTransform:
    ty, tc, tv, ty2, tm = (
        t.reshape((-1, k_c) if t.ndim == 3 else (-1,)) for t in ts
    )
    return _DcTransform(name, ty, tc, tv, ty2, tm)

  yield _flat("centered_corr_snr_db", y, c, v, y2, m)
  if y.shape[1] >= 2:
    yield _flat(
        "diff_corr_snr_db",
        _dc_diff(y),
        _dc_diff(c),
        _dc_pair_sum(v),
        _dc_pair_sum(y2),
        m[:, 1:] & m[:, :-1],
    )
  if y.shape[0] >= 2:
    yt, ct, vt, y2t = (np.transpose(t, (1, 0, 2)) for t in (y, c, v, y2))
    mt = m.T
    yield _flat("centered_corr_snr_db", yt, ct, vt, y2t, mt)
    yield _flat(
        "diff_corr_snr_db",
        _dc_diff(yt),
        _dc_diff(ct),
        _dc_pair_sum(vt),
        _dc_pair_sum(y2t),
        mt[:, 1:] & mt[:, :-1] & same_plane,
    )
    if y.shape[1] >= 2:
      m4 = m[1:, 1:] & m[1:, :-1] & m[:-1, 1:] & m[:-1, :-1]
      yield _flat(
          "plaquette_corr_snr_db",
          _dc_mixed_diff(y),
          _dc_mixed_diff(c),
          _dc_corner_sum(v),
          _dc_corner_sum(y2),
          m4 & same_plane[:, None],
      )


@dataclasses.dataclass(frozen=True)
class _DcBlockResult:
  """Block-noise reductions of one tile or of the leaf.

  Attributes:
    min_sqnr_db: Smallest block SQNR over the blocks with error, or None.
    max_ratio: Largest R_b = sum_b e**2 / sum_b sigma**2, or None.
    worst: (R_b, bound) at the largest R_b / bound.
  """

  min_sqnr_db: float | None = None
  max_ratio: float | None = None
  worst: tuple[float, float] = (0.0, 1.0)


@dataclasses.dataclass(frozen=True)
class _DcSpikeResult:
  """Spike reductions of one tile or of the leaf.

  Attributes:
    worst: (|e| / sigma, sigma / u) at the element with the largest |e| / sigma
      among the elements with u > 0.
    max_ulp: Largest |e| / u over the elements with u > 0.
    top: (|e| / sigma, |e| / u) of the _DC_ISOLATION_K largest positive |e| /
      sigma, one per distinct |e| / u, in descending order of |e| / sigma. See
      `_dc_top_scores`.
  """

  worst: tuple[float, float] = (0.0, 1.0)
  max_ulp: float = 0.0
  top: tuple[tuple[float, float], ...] = ()


@dataclasses.dataclass(frozen=True)
class _DcColumnSums:
  """Per-column sums of the column-noise check for one key of tiles.

  Each column has its own variance unit `scale`, the largest s2 or e**2 of
  the column. The sums are in that unit (the mean in units of sqrt(scale)).
  Thus a quiet column next to a large one keeps its s2**2 sums, and no sum
  overflows. A column without error and variance has scale 0 and zero sums.

  Attributes:
    n: Element count per column, shape (L,).
    mean: Mean of e per column and component, shape (L, components).
    m2: Sum of (e - mean)**2 per column, over its components, shape (L,).
    s2: Sum of the allowed variance per column, shape (L,).
    s4: Sum of its square per column, shape (L,).
    scale: The variance unit of each column, shape (L,).
  """

  n: np.ndarray
  mean: np.ndarray
  m2: np.ndarray
  s2: np.ndarray
  s4: np.ndarray
  scale: np.ndarray

  def merge(self, other: "_DcColumnSums") -> "_DcColumnSums":
    """Returns the sums of both, in the larger unit of each column.

    The centered sums merge with the pairwise update of Chan et al., as in
    `_build_context`, so a column mean far above the noise does not cancel.

    Args:
      other: The sums of the same columns over other rows.
    """
    ref = np.maximum(self.scale, other.scale)
    pos = ref > 0.0
    # A wide key has as many columns as a tile has elements, so each step
    # keeps few column-sized temporaries.
    a = np.divide(self.scale, ref, out=np.zeros_like(ref), where=pos)
    b = np.divide(other.scale, ref, out=np.zeros_like(ref), where=pos)
    n = self.n + other.n
    w = other.n / np.maximum(n, 1.0)
    mean = self.mean * np.sqrt(a)[:, None]
    d = other.mean * np.sqrt(b)[:, None]
    d -= mean
    mean += d * w[:, None]
    w *= self.n
    m2 = self.m2 * a
    m2 += other.m2 * b
    m2 += np.sum(np.square(d, out=d), -1) * w
    del d, w
    s2 = self.s2 * a
    s2 += other.s2 * b
    s4 = self.s4 * np.square(a)
    s4 += other.s4 * np.square(b)
    return _DcColumnSums(n=n, mean=mean, m2=m2, s2=s2, s4=s4, scale=ref)


@dataclasses.dataclass(frozen=True)
class _DcCorrResult:
  """AC-correlation reductions of one tile or of the leaf.

  Attributes:
    min_ac_db: Smallest tested p_db, or None when no window is tested.
    worst: Per transform name, (p_db, p_fl) at the most negative p_db - p_fl,
      for the names with a negative gap.
  """

  min_ac_db: float | None = None
  worst: dict[str, tuple[float, float]] = dataclasses.field(
      default_factory=dict
  )


def _min_or_none(a: float | None, b: float | None) -> float | None:
  """Returns min(a, b), with None for a missing value."""
  if a is None:
    return b
  return a if b is None else min(a, b)


def _dc_tile_blocks(
    y: np.ndarray,
    e2: np.ndarray,
    s2: np.ndarray,
    mk: np.ndarray,
    s2_zero: float,
    bs: int,
    z_blk: float,
) -> _DcBlockResult:
  """Block-noise check of one tile.

  Args:
    y: Reference tile, shape (rows, L, components).
    e2: Squared error, same shape.
    s2: Allowed variance of each element, as in `_dc_spatial`, zero outside the
      mask, same shape.
    mk: Element mask, shape (rows, L, 1).
    s2_zero: Variance per component for a block of reference zeros that has
      sigma**2 = 0.
    bs: Block size.
    z_blk: Normal score of the per-block false-alarm rate.

  Returns:
    The reductions of the tile.
  """
  starts = np.arange(0, y.shape[1], bs)
  b_e = _dc_block_sums(e2, starts)
  b_s = _dc_block_sums(s2, starts)
  # The effective sample count uses s2 / max_b(s2), which is in [0, 1]. A sum
  # of s2**2 underflows to 0 for s2 below about 1e-154, and the count would
  # then fall to 1.
  b_mx = np.maximum.reduceat(np.max(s2, -1), starts, axis=1)
  cnt = np.diff(np.append(starts, y.shape[1]))
  mx = np.repeat(b_mx, cnt, axis=1)[..., None]
  with np.errstate(all="ignore"):
    s2n = np.where(mx > 0.0, s2 / mx, 0.0)
  b_sn = _dc_block_sums(s2n, starts)
  b_qn = _dc_block_sums(np.square(s2n), starts)
  min_db = None
  if np.any(act := b_e > 0.0):
    min_db = _min_db(_dc_block_sums(np.square(y), starts)[act], b_e[act])
  if np.any(zero := (b_s == 0.0) & act):
    # A block of reference zeros has sigma**2 = B, and B can be 0. Grade it
    # against s2_zero per component instead of skipping it. s2_zero is the
    # same for each component, so the effective count is the component count.
    b_n = _dc_block_sums(np.broadcast_to(mk, e2.shape).astype(float), starts)
    b_s = np.where(zero, b_n * s2_zero, b_s)
    b_sn = np.where(zero, b_n, b_sn)
    b_qn = np.where(zero, b_n, b_qn)
  if not np.any(pos := b_s > 0.0):
    return _DcBlockResult(min_sqnr_db=min_db)
  b_e, b_s, b_sn, b_qn = b_e[pos], b_s[pos], b_sn[pos], b_qn[pos]
  with np.errstate(all="ignore"):
    # b_s can be a count times the smallest subnormal (a zero block), so the
    # ratio can overflow to inf. That is a fail, as it should be.
    ratio = b_e / b_s
    # Effective sample count (sum s2)**2 / sum s2**2: the chi-square count
    # with the same mean and variance as the block sum of e**2 / s2.
    n_eff = np.where(b_qn > 0.0, np.square(b_sn) / b_qn, 1.0)
  bound = _DC_BLOCK_SAFETY * _dc_chi2_upper(n_eff, z_blk)
  j = int(np.argmax(ratio / bound))
  return _DcBlockResult(
      min_sqnr_db=min_db,
      max_ratio=float(np.max(ratio)),
      worst=(float(ratio[j]), float(bound[j])),
  )


def _dc_tile_spike(
    e: np.ndarray, v: np.ndarray, s2: np.ndarray
) -> _DcSpikeResult:
  """Spike check of one tile.

  An element is graded against its sigma**2 from `_dc_spatial`. An element
  with u = 0 (a reference zero) has no step of its own and is left to the
  block-noise check, which grades it against the variance of its block.

  Known gap: a spike at a reference zero that is small next to the block
  variance can pass both checks. In a bfloat16 ReLU leaf with 1e-3 noise, a
  0.02 error at a zero passes and a 0.05 error fails the block-noise check.
  A bound of B alone at the zeros would catch it, but B is not the variance
  of an error at a zero output that comes from a cancellation of large terms,
  and it gives false reds on honest masked float32 matmuls.

  Args:
    e: Error tile, shape (rows, L, components).
    v: Rounding variance tile, same shape.
    s2: Allowed variance of each element, as in `_dc_spatial`, zero outside the
      mask, same shape.

  Returns:
    The reductions of the tile.
  """
  with np.errstate(all="ignore"):
    u = np.sqrt(12.0 * v)
    # Elements with u = 0 have no step to compare with. Leave them out of
    # the argmax too, so that one of them cannot hide a spike elsewhere in
    # the tile.
    t = np.where((s2 > 0.0) & (u > 0.0), np.abs(e) / np.sqrt(s2), 0.0)
    ulp = np.where(u > 0.0, np.abs(e) / u, 0.0)
  i = int(np.argmax(t))
  t_max, k_u = float(t.flat[i]), 1.0
  if t_max > 0.0:
    k_u = float(np.sqrt(s2.flat[i]) / u.flat[i])
  return _DcSpikeResult(
      (t_max, k_u),
      float(np.max(ulp, initial=0.0)),
      _dc_top_scores(t.ravel(), ulp.ravel()),
  )


def _dc_top_scores(
    t: np.ndarray, ulp: np.ndarray
) -> tuple[tuple[float, float], ...]:
  """Returns (t, ulp) of the largest scores, one per distinct ulp.

  Elements without a score have t = 0. Errors on a grid of steps have equal
  ulp = |e| / u, but their scores t = |e| / sigma differ slightly when sigma
  is not proportional to u (B > 0 or C > 0). Neither holds information on
  the shape of the tail, so the isolated-spike test keeps only the largest
  score of each distinct ulp. A continuous tail has distinct ulp values and
  keeps all its scores.

  Args:
    t: Scores, any shape.
    ulp: |e| / u of the same elements, same shape.

  Returns:
    Up to _DC_ISOLATION_K pairs (t, ulp), in descending order of t.
  """
  keep = (t > 0.0) & np.isfinite(ulp)
  t, ulp = t[keep], ulp[keep]
  m = 4 * _DC_ISOLATION_K
  while True:
    m = min(m, t.size)
    if m == 0:
      return ()
    idx = np.argpartition(t, t.size - m)[t.size - m :]
    idx = idx[np.argsort(-t[idx], kind="stable")]
    # The first index of each ulp in descending t holds its largest score.
    _, first = np.unique(ulp[idx], return_index=True)
    idx = idx[np.sort(first)]
    if idx.size >= _DC_ISOLATION_K or m == t.size:
      break
    # Grid ties fill the m largest scores. Read more of them.
    m *= 4
  return tuple((float(t[i]), float(ulp[i])) for i in idx[:_DC_ISOLATION_K])


def _dc_tile_columns(
    e: np.ndarray, s2: np.ndarray, mk: np.ndarray
) -> _DcColumnSums:
  """Column sums of one tile for the column-noise check.

  Args:
    e: Error, zero outside the mask, shape (rows, L, components).
    s2: Allowed variance of each element, zero outside the mask, same shape.
    mk: Element mask, shape (rows, L, 1).

  Returns:
    The sums. A column without variance keeps its count and its error, so
    the sums of a leaf do not depend on its row tiles.
  """
  # e and s2 are divided by the unit before they are squared, so a quiet
  # column does not underflow. The unit is at least the largest e**2 of the
  # column, so no normalized value is above 1. A wide tile has as many
  # columns as elements, so the steps below work in place on one
  # tile-sized array at a time.
  scale = np.maximum(np.max(s2, (0, 2)), np.max(np.square(e), (0, 2)))
  safe = np.where(scale > 0.0, scale, 1.0)
  n = np.sum(mk, (0, 2), dtype=float)
  en = e / np.sqrt(safe)[:, None]
  mean = np.sum(en, 0) / np.maximum(n, 1.0)[:, None]
  en -= mean
  en *= mk
  m2 = np.sum(np.square(en, out=en), (0, 2))
  del en
  s2n = s2 / safe[:, None]
  s2_sum = np.sum(s2n, (0, 2))
  s4 = np.sum(np.square(s2n, out=s2n), (0, 2))
  return _DcColumnSums(n=n, mean=mean, m2=m2, s2=s2_sum, s4=s4, scale=scale)


def _dc_column_prior(precision: PrecisionSpec, c: float) -> tuple[float, float]:
  """Returns (C, safety) of the column-noise check for a fitted C.

  The fit sets C from the same elements that it grades. Extra noise in many
  low-energy columns thus raises C, and C h then allows that noise. The
  prior of C is q = 10**(-E / 10), with E the expected SQNR of the rounding
  sources (`expected_sqnr_db`): each source rounds every product once, with
  noise power q times the energy of the sum. Above q, the check uses q in
  place of C, and the safety factor falls from _DC_COLUMN_SAFETY at C = q to
  1 at C = 2 q. A fit with C > q is outside the prior, so the bound then
  moves from the fitted model to the prior and gets tighter as C grows.

  The prior does not hold when the expected SQNR leaves out a source: a spec
  without operand dtypes (the caller gives only the output format, and the
  kernel can round its inputs to a narrower one), or one of the cases of
  `_dc_partial_noise_model`. C is then not capped.

  Args:
    precision: The rounding sources of the leaf.
    c: The fitted C.

  Returns:
    The C of the column-noise variance, and its safety factor on top of
    _DC_BLOCK_SAFETY.
  """
  if (
      c <= 0.0
      or not precision.operand_dtypes
      or _dc_partial_noise_model(precision)
      or (exp := expected_sqnr_db(precision)) is None
  ):
    return c, _DC_COLUMN_SAFETY
  q = 10.0 ** (-exp[0] / 10.0)
  if c <= q:
    return c, _DC_COLUMN_SAFETY
  return q, max(1.0, _DC_COLUMN_SAFETY * q / c)


def _dc_column_worst(
    cols: Mapping[tuple[int, int], _DcColumnSums],
    alpha: float,
    safety: float,
) -> tuple[float, float] | None:
  """Column-noise check over the column sums of a leaf.

  The check removes the mean of e from each column and component. A column
  of a matmul output shares one column of the right operand, so with a
  left operand of nonzero mean, the honest error of a column has a common
  part that does not average out over the rows. A gain error on a column of
  zero-mean output has no such mean, so the check still sees it.

  Args:
    cols: Column sums per (shard index, first column of the tile).
    alpha: The leaf false-alarm rate.
    safety: Safety factor of `_dc_column_prior`.

  Returns:
    (R_j, bound) at the column with the largest R_j / bound, with R_j =
    sum_j (e - mean_j e)**2 / ((1 - 1 / n_j) sum_j sigma**2) over the
    columns with at least _DC_MIN_COLUMN elements and a positive variance.
    None when no column is tested.
  """
  parts = []
  for s in cols.values():
    ok = (s.n >= _DC_MIN_COLUMN) & (s.s2 > 0.0)
    if np.any(ok):
      parts.append((s.m2[ok], s.s2[ok] * (1.0 - 1.0 / s.n[ok]), s.s4[ok]))
  n_cols = sum(p[0].size for p in parts)
  if not n_cols:
    return None
  z_col = _dc_z(alpha / n_cols)
  best, worst = -1.0, None
  for m2, s2, s4 in parts:
    with np.errstate(all="ignore"):
      ratio = m2 / s2
      n_eff = np.where(s4 > 0.0, np.square(s2) / s4, 1.0)
    # A ratio that is not finite fails, so that it cannot hide the other
    # columns from the argmax.
    ratio = np.where(np.isnan(ratio), np.inf, ratio)
    bound = _DC_BLOCK_SAFETY * safety * _dc_chi2_upper(n_eff, z_col)
    j = int(np.argmax(ratio / bound))
    if ratio[j] / bound[j] > best:
      best, worst = ratio[j] / bound[j], (float(ratio[j]), float(bound[j]))
  return worst


def _dc_isolation_p(top: Sequence[float]) -> float:
  """Returns the p-value that the largest score stands apart from the rest.

  For the k largest of many values from an exponential tail, the normalized
  spacings D_i = i (x_i - x_(i+1)) are independent with one mean (Renyi).
  F = D_1 / mean(D_2 .. D_(k-1)) then follows an F(2, 2(k - 2)) law, with
  P(F > f) = (1 + f / (k - 2))**-(k - 2). The test uses x = log t: the log
  of a normal, Student-t or lognormal score has a tail that is exponential
  or lighter, so the law holds or is conservative for these tails. On t
  itself, it is anticonservative for a power-law tail. A spike that a
  candidate adds on top of honest noise makes D_1 large.

  Args:
    top: The largest distinct positive scores, in descending order.

  Returns:
    The p-value, or 1 when there are fewer than 3 scores or the spacings
    after the first are all zero.
  """
  t = np.asarray(top, dtype=float)
  t = t[t > 0.0]
  k = t.size
  if k < 3:
    return 1.0
  x = np.log(t)
  d = np.arange(1, k) * (x[:-1] - x[1:])
  rest = float(np.mean(d[1:]))
  if rest <= 0.0:
    return 1.0
  return float((1.0 + d[0] / rest / (k - 2)) ** -(k - 2))


def _dc_tile_corr(
    y: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    m: np.ndarray,
    h: int,
    z_cor: float,
    eps_sq: float,
) -> _DcCorrResult:
  """AC-correlation checks of one tile.

  The gate variance v of a window is the noise that the window AC must be
  above before the window is tested (q in `_dc_window_corr`). `_dc_spatial`
  sets it to u**2 / 12 + b per element, with
  b = min(B, _DC_RESOLVE_EPS_FACTOR * eps**2 * sig / n). B is the noise
  floor of `_dc_fit`, not the B of `_dc_fit_energy`. sig is the sum of y**2 over
  the finite components of the
  prescaled reference (`_LeafContext.sig`), n is the finite component count,
  and eps is finfo(reference dtype).eps. Thus b is at most the resolution of
  the reference dtype at the mean reference power.

  Both terms remove false failures on windows that an honest candidate
  cannot keep. u**2 / 12 is not capped at y**2 here (the block-noise and
  spike checks keep the cap): an element below u / 2 can round to 0, so a
  window of such elements holds no AC that the candidate must keep. b covers
  values far below the mean power (for example outputs of 1e-40 next to
  outputs of 1e4). Their AC can be below the honest noise of an
  accumulation, so a candidate that flushes them to 0 is not wrong.

  The cap uses the reference only. A candidate error raises the fitted A and
  B, so a gate of A v + B or v + B grows with the error: a candidate that
  drops a low-power detail raises B by the power of that detail, and then
  the windows that would show the loss are not tested. The cap keeps b below
  a bound that no candidate can move.

  One gate of `_dc_window_corr` uses the candidate: a window whose error
  energy is above sqrt(2) times its AC energy (`_DC_CORR_GATE`) is not
  tested, unless its correlation is significantly negative on the centered
  transform. So noise that replaces a small part (a DC-dominated AC, or a
  quiet complex part) passes when the block-noise check and the global floor
  pass.

  Trade-off: a window whose AC per element is below b is not tested. A
  candidate can raise B with noise, but not b above the cap. The cap is
  about 126 dB (float32), 301 dB (float64) or 30 dB (bfloat16) below the
  mean reference power. For a bfloat16 reference, a cheat that adds noise
  near that level can thus flatten a region whose AC power is below it, and
  pass when the block-noise check and the global floor pass.

  Args:
    y: Reference tile, shape (rows, L, components).
    c: Candidate tile, same shape.
    v: Gate variance tile, same shape.
    m: Element mask, shape (rows, L).
    h: Rows per plane, from `_dc_tile`.
    z_cor: Normal score of the per-window false-alarm rate.
    eps_sq: finfo(reference dtype).eps ** 2.

  Returns:
    The reductions of the tile.
  """
  min_ac = None
  worst: dict[str, tuple[float, float]] = {}
  for tr in _dc_transforms(y, c, v, m, h):
    p_db, p_fl = _dc_window_corr(tr, z_cor, eps_sq)
    if np.all(np.isnan(p_db)):
      continue
    min_ac = _min_or_none(min_ac, float(np.nanmin(p_db)))
    _dc_keep_worst_gap(worst, tr.name, p_db, p_fl)
  return _DcCorrResult(min_ac, worst)


# Report field name of each kind of `sqnr_stats.DcWindowSums`.
_DC_CORR_NAMES = types.MappingProxyType({
    "centered": "centered_corr_snr_db",
    "diff": "diff_corr_snr_db",
    "plaquette": "plaquette_corr_snr_db",
})


def _dc_corr_from_sums(
    parts: Sequence[sqnr_stats.DcWindowSums],
    *,
    b_gate: float,
    z_cor: float,
    eps_sq: float,
) -> _DcCorrResult:
  """`_dc_tile_corr` of one tile from the window sums of a device kernel.

  Args:
    parts: The window sums of each transform, from
      `sqnr_stats.dc_window_corr_partials`.
    b_gate: The noise floor b that `_dc_spatial` adds to the gate variance of
      each element.
    z_cor: Normal score of the per-window false-alarm rate.
    eps_sq: finfo(reference dtype).eps ** 2.

  Returns:
    The reductions of the tile.
  """
  min_ac = None
  worst: dict[str, tuple[float, float]] = {}
  for p in parts:
    name = _DC_CORR_NAMES[p.kind]
    cnt = p.cnt[:, None]
    p_db, p_fl = _dc_window_gate(
        name,
        cnt=p.cnt,
        syy=p.syy,
        scc=p.scc,
        syc=p.syc,
        see=p.see,
        g=2.0 * p.sey + p.see,
        q=p.q + p.terms * b_gate * cnt,
        res=_DC_RESOLVE_EPS_FACTOR * eps_sq * p.y2,
        z=z_cor,
        rss=p.srr,
    )
    if np.all(np.isnan(p_db)):
      continue
    min_ac = _min_or_none(min_ac, float(np.nanmin(p_db)))
    _dc_keep_worst_gap(worst, name, p_db, p_fl)
  return _DcCorrResult(min_ac, worst)


def _dc_corr_device_pass(
    ctx: _LeafContext,
    fmts: Sequence[_DcFormat],
    b_gate: float,
    z_cor: float,
) -> _DcCorrResult | None:
  """The AC-correlation check of `_dc_spatial` with the window sums on a device.

  The device path runs only for a leaf of device arrays with at least
  _DC_DEVICE_MIN_TILES row tiles of one layout and the float32 kernel dtype,
  on a backend whose `ArrayOps` have the methods that the kernel needs. A tile
  of a layout with fewer tiles, and a tile whose values are outside the range
  of the kernel, are computed on the host.

  Args:
    ctx: The leaf context.
    fmts: The output of `_dc_formats`.
    b_gate: The noise floor of the correlation gate, per element.
    z_cor: Normal score of the per-window false-alarm rate.

  Returns:
    The reductions of the leaf, or None when the leaf takes the host path.
  """
  runner = ctx.runner
  if (
      runner is None
      or len(ctx.row_tiles) < _DC_DEVICE_MIN_TILES
      or not runner.supports(*sqnr_stats.DC_WINDOW_CORR_OPS)
      or any(runner.kernel_dtype(r, c) != "float32" for r, c in ctx.pairs)
  ):
    return None
  layouts = _dc_device_layouts(ctx, runner, min_tiles=_DC_DEVICE_MIN_TILES)
  if not layouts:
    return None

  def start(s_i: int, sl: tuple[slice, ...]) -> Any:
    ref, cand = ctx.pairs[s_i]
    if sqnr_stats.dc_tile_layout(runner.tile_shape(ref, sl)) not in layouts:
      return None
    return runner.start_dc_window_corr(
        "float32", ref, cand, sl, ctx.shift, fmts, _DC_CORR_WINDOW
    )

  def host(s_i: int, sl: tuple[slice, ...]) -> _DcCorrResult:
    y, c, vu, m, h = _dc_tile(ctx, s_i, sl, fmts)
    if y.size == 0:
      return _DcCorrResult()
    v_gate = np.where(m[..., None], vu + b_gate, 0.0)
    return _dc_tile_corr(y, c, v_gate, m, h, z_cor, ctx.eps_sq)

  corr = _DcCorrResult()
  results = sqnr_stats.run_tiles(runner, ctx.row_tiles, start, host)
  for (s_i, sl), res in zip(ctx.row_tiles, results, strict=True):
    if res is None:
      # A value outside the range of the kernel.
      res = host(s_i, sl)
    elif not isinstance(res, _DcCorrResult):
      res = _dc_corr_from_sums(
          res, b_gate=b_gate, z_cor=z_cor, eps_sq=ctx.eps_sq
      )
    corr = _dc_merge_corr(corr, res)
  return corr


def _dc_keep_worst_gap(
    worst: dict[str, tuple[float, float]],
    name: str,
    p_db: Any,
    p_fl: Any,
) -> None:
  """Stores (p_db, p_fl) at the most negative gap p_db - p_fl under name.

  Args:
    worst: Per name, the (p_db, p_fl) kept so far. Updated in place.
    name: Transform name.
    p_db: Correlation SNR per window and component, NaN where not tested.
    p_fl: Its floor, same shape.
  """
  gap = np.asarray(p_db) - np.asarray(p_fl)
  j = int(np.nanargmin(gap))
  if gap.flat[j] < 0.0 and (
      name not in worst or gap.flat[j] < worst[name][0] - worst[name][1]
  ):
    worst[name] = (
        float(np.asarray(p_db).flat[j]),
        float(np.asarray(p_fl).flat[j]),
    )


def _dc_merge_blocks(a: _DcBlockResult, b: _DcBlockResult) -> _DcBlockResult:
  """Merges the block-noise reductions of two tile sets."""
  worst = a.worst
  if b.worst[0] / b.worst[1] > a.worst[0] / a.worst[1]:
    worst = b.worst
  max_ratio = a.max_ratio
  if b.max_ratio is not None:
    max_ratio = (
        b.max_ratio if max_ratio is None else max(max_ratio, b.max_ratio)
    )
  return _DcBlockResult(
      _min_or_none(a.min_sqnr_db, b.min_sqnr_db), max_ratio, worst
  )


def _dc_merge_spikes(a: _DcSpikeResult, b: _DcSpikeResult) -> _DcSpikeResult:
  """Merges the spike reductions of two tile sets."""
  worst = b.worst if b.worst[0] > a.worst[0] else a.worst
  best: dict[float, float] = {}
  for t, ulp in a.top + b.top:
    best[ulp] = max(best.get(ulp, 0.0), t)
  top = sorted(((t, ulp) for ulp, t in best.items()), reverse=True)
  return _DcSpikeResult(
      worst, max(a.max_ulp, b.max_ulp), tuple(top[:_DC_ISOLATION_K])
  )


def _dc_merge_corr(a: _DcCorrResult, b: _DcCorrResult) -> _DcCorrResult:
  """Merges the AC-correlation reductions of two tile sets."""
  worst = dict(a.worst)
  for name, (p_db, p_fl) in b.worst.items():
    _dc_keep_worst_gap(worst, name, [p_db], [p_fl])
  return _DcCorrResult(_min_or_none(a.min_ac_db, b.min_ac_db), worst)


def _dc_spatial_report(
    blocks: _DcBlockResult,
    spikes: _DcSpikeResult,
    corr: _DcCorrResult,
    spk_bound: float,
    loc: str,
    *,
    z_spk: float,
    column: tuple[float, float] | None,
) -> tuple[dict[str, float | None], list[str]]:
  """Turns the leaf reductions of `_dc_spatial` into metrics and reasons.

  Args:
    blocks: Block-noise reductions of the leaf.
    spikes: Spike reductions of the leaf.
    corr: AC-correlation reductions of the leaf.
    spk_bound: Spike bound in sigma units.
    loc: Leaf name for messages.
    z_spk: z(alpha / 2N), the spike bound without _DC_SPIKE_SAFETY. The
      isolated-spike test runs only when the largest score is above it.
    column: (R_j, bound) of `_dc_column_worst`, or None.

  Returns:
    A tuple (metrics, reasons). metrics maps report field names to values.
  """
  metrics: dict[str, float | None] = {}
  reasons: list[str] = []
  if blocks.min_sqnr_db is not None:
    metrics["min_block_sqnr_db"] = blocks.min_sqnr_db
  if blocks.max_ratio is not None:
    # The ratio uses the fitted variance directly. A ratio to the leaf mean
    # sum(e**2) / sum(s2) is wrong when the largest elements are exact in the
    # output format (e = 0): the mean then falls far below 1 and a block with
    # one honest large element looks noisy.
    metrics["max_block_noise_ratio_db"] = 10.0 * math.log10(
        max(blocks.max_ratio, 1e-300)
    )
    r_b, bound = blocks.worst
    if r_b > bound:
      reasons.append(
          f"{loc}: max_block_noise_ratio_db {_fmt2(10.0 * math.log10(r_b))}"
          f" > {_fmt2(10.0 * math.log10(bound))}"
      )
  metrics["max_error_ulp"] = spikes.max_ulp
  t_max, k_u = spikes.worst
  if t_max > spk_bound:
    # Both sides in ULP units of the worst element: |e| / u and its bound.
    reasons.append(
        f"{loc}: max_error_ulp {_fmt2(t_max * k_u)} > {_fmt2(spk_bound * k_u)}"
    )
  elif spikes.top and spikes.top[0][0] > z_spk:
    # The largest score is above the normal bound but inside the safety
    # factor, which covers heavy-tailed honest error. Such a tail raises the
    # other top scores too. A single added spike stands apart from them.
    # The gate uses the scores of the test itself, so that a shard outside
    # the test cannot open it for the others.
    p = _dc_isolation_p(sorted({t for t, _ in spikes.top}, reverse=True))
    metrics["isolated_error_p"] = p
    if p < _DC_ISOLATION_P:
      reasons.append(f"{loc}: isolated_error_p {p:.2e} < {_DC_ISOLATION_P:.0e}")
  if column is not None:
    r_j, bound = column
    r_db = 10.0 * math.log10(max(r_j, 1e-300))
    metrics["max_column_noise_ratio_db"] = r_db
    if r_j > bound:
      reasons.append(
          f"{loc}: max_column_noise_ratio_db {_fmt2(r_db)}"
          f" > {_fmt2(10.0 * math.log10(bound))}"
      )
  metrics["min_ac_snr_db"] = corr.min_ac_db
  for name, (p_db, p_fl) in sorted(corr.worst.items()):
    reasons.append(f"{loc}: {name} {_fmt2(p_db)} < {_fmt2(p_fl)}")
  return metrics, reasons


@dataclasses.dataclass(frozen=True)
class _DcFit:
  """The fitted noise model of a leaf, sigma**2 = A v + B + C h.

  Attributes:
    a: A of `_dc_fit_energy`, at or above _DC_MIN_A.
    b: B of `_dc_fit_energy`.
    c: C of `_dc_fit_energy`, 0 when the leaf has no energy term.
    s2_zero: Variance per component for a block of reference zeros that has
      sigma**2 = 0, max(b, a v_min).
    cols: The column means of y**2 from `_dc_fit`, used for h as in
      `_dc_energy`.
    a_plain: A of `_dc_fit`, before `_dc_fit_energy`.
    b_plain: B of `_dc_fit`, before `_dc_fit_energy`.
    s2_zero_plain: s2_zero for (a_plain, b_plain).
  """

  a: float
  b: float
  c: float
  s2_zero: float
  cols: Sequence[np.ndarray | None]
  a_plain: float
  b_plain: float
  s2_zero_plain: float


def _dc_from_spatial_sums(
    res: sqnr_stats.DcSpatialSums, s2_zero: float, z_blk: float
) -> tuple[_DcBlockResult, _DcSpikeResult]:
  """Returns the block and spike reductions of a tile from its device sums.

  The result is that of `_dc_tile_blocks` and `_dc_tile_spike`. A block of
  reference zeros with error and sigma**2 = 0 gets the variance s2_zero per
  component, as in `_dc_tile_blocks`.

  Args:
    res: The device sums of the tile.
    s2_zero: The s2_zero of the tile.
    z_blk: Normal score of the per-block false-alarm rate.
  """
  min_db = None
  if res.n_act:
    min_db = 10.0 * math.log10(res.min_snr) if res.min_snr > 0.0 else -math.inf
  found = []
  if res.n_pos:
    found.append((res.max_ratio, res.worst))
  if res.n_zero and s2_zero > 0.0:
    with np.errstate(all="ignore"):
      z_max = float(np.float64(res.zero_max) / s2_zero)
      z_ratio = float(np.float64(res.zero_worst[0]) / s2_zero)
    z_bound = _DC_BLOCK_SAFETY * float(
        _dc_chi2_upper(np.array(res.zero_worst[1]), z_blk)
    )
    found.append((z_max, (z_ratio, z_bound)))
  blocks = _DcBlockResult(min_sqnr_db=min_db)
  if found:
    worst = max((w for _, w in found), key=lambda w: w[0] / w[1])
    blocks = _DcBlockResult(min_db, max(r for r, _ in found), worst)
  spikes = _DcSpikeResult((res.t_max, res.k_u), res.max_ulp, res.top)
  return blocks, spikes


@dataclasses.dataclass(frozen=True)
class _DcDeviceShard:
  """The inputs of `sqnr_stats.dc_spatial_kernel` for one shard of a leaf.

  Attributes:
    params: The kernel parameters of `sqnr_stats.dc_spatial_params`, on the
      device.
    s2_zero: sigma**2 of the noise model where y is 0.
    col: The column means of y**2 over their largest one, or None.
    keep_cols: Whether the shard keeps column sums.
    keep_top: Whether the spike scores of the shard enter the isolated-spike
      test.
  """

  params: Any
  s2_zero: float
  col: np.ndarray | None
  keep_cols: bool
  keep_top: bool


def _dc_device_shards(
    ctx: _LeafContext,
    runner: sqnr_stats.DeviceRunner,
    fit: _DcFit,
    c_col: float,
    b_res: float,
    z_blk: float,
    col_shards: Set[int],
) -> list[_DcDeviceShard | None]:
  """Returns the device inputs of each shard of a leaf, or None for the host.

  A shard whose column energies span more than the range of the kernel is
  computed on the host.

  Args:
    ctx: The leaf context.
    runner: The device runner of the leaf.
    fit: The fitted noise model, as in `_dc_spatial`.
    c_col: C of the column-noise check.
    b_res: The resolution of the spike check, as in `_dc_spatial`.
    z_blk: Normal score of the per-block false-alarm rate.
    col_shards: The shards that keep column sums.
  """
  shards: list[_DcDeviceShard | None] = []
  for s_i, (ref, cand) in enumerate(ctx.pairs):
    col = fit.cols[s_i] if fit.c > 0.0 else None
    if col is not None:
      # The same three models as in `_dc_spatial`.
      if not _dc_col_in_kernel_range(col):
        shards.append(None)
        continue
      params = sqnr_stats.dc_spatial_params(
          a=fit.a,
          b=fit.b,
          c=fit.c,
          c_col=c_col,
          shift=ctx.shift,
          b_res=b_res,
          z_blk=z_blk,
      )
      s2_zero, col, keep_cols = fit.s2_zero, col / np.max(col), True
    elif fit.c > 0.0:
      params = sqnr_stats.dc_spatial_params(
          a=fit.a_plain,
          b=fit.b_plain,
          c=0.0,
          c_col=0.0,
          shift=ctx.shift,
          b_res=b_res,
          z_blk=z_blk,
      )
      s2_zero, keep_cols = fit.s2_zero_plain, False
    else:
      params = sqnr_stats.dc_spatial_params(
          a=fit.a,
          b=fit.b,
          c=0.0,
          c_col=0.0,
          shift=ctx.shift,
          b_res=b_res,
          z_blk=z_blk,
      )
      s2_zero, keep_cols = fit.s2_zero, True
    shards.append(
        _DcDeviceShard(
            params=runner.put(params, "float32", ref, cand),
            s2_zero=s2_zero,
            col=col,
            keep_cols=keep_cols and s_i in col_shards,
            keep_top=keep_cols,
        )
    )
  return shards


def _dc_fetch_columns(
    ctx: _LeafContext,
    runner: sqnr_stats.DeviceRunner,
    states: Mapping[tuple[int, int], Any],
    lengths: Mapping[tuple[int, int], int],
    kc: int,
) -> dict[tuple[int, int], _DcColumnSums]:
  """Copies the column states of the device tiles to the host.

  Args:
    ctx: The leaf context.
    runner: The device runner of the leaf.
    states: The column state on the device, per key of `_dc_spatial`.
    lengths: The row length of the tiles, per key of `_dc_spatial`.
    kc: 2 for a complex leaf, else 1.

  Returns:
    The column sums per key of `_dc_spatial`, for the keys with data.
  """
  cols: dict[tuple[int, int], _DcColumnSums] = {}
  keys = list(states)
  fetched = runner.backend.fetch([states[k] for k in keys]) if keys else []
  for key, state in zip(keys, fetched, strict=True):
    st = sqnr_stats.dc_column_state(state, ctx.shift, lengths[key], kc)
    if np.any(st.n > 0.0):
      cols[key] = _DcColumnSums(*st)
  return cols


def _dc_spatial_device_pass(
    ctx: _LeafContext,
    fmts: Sequence[_DcFormat],
    fit: _DcFit,
    c_col: float,
    b_res: float,
    z_blk: float,
    col_shards: Set[int],
) -> (
    tuple[
        list[tuple[_DcBlockResult, _DcSpikeResult] | None],
        dict[tuple[int, int], _DcColumnSums],
    ]
    | None
):
  """The block, spike and column sums of `_dc_spatial` on a device.

  The device path runs only for a leaf of device arrays with the float32
  kernel dtype, on a backend whose `ArrayOps` have the methods that the kernel
  needs. Only the tiles of a layout with at least max(_DC_DEVICE_MIN_TILES,
  _DC_SPATIAL_DEVICE_MIN_TILES) row tiles go to the device. A tile of a layout
  with fewer tiles, a shard whose column energies span more than the range of
  the kernel, and a tile whose values are outside that range are computed on
  the host.

  Args:
    ctx: The leaf context.
    fmts: The output of `_dc_formats`.
    fit: The fitted noise model, as in `_dc_spatial`.
    c_col: C of the column-noise check.
    b_res: The resolution of the spike check, as in `_dc_spatial`.
    z_blk: Normal score of the per-block false-alarm rate.
    col_shards: The shards that keep column sums.

  Returns:
    None when the leaf takes the host path. Else (the block and spike
    reductions of each row tile, or None for a tile that the host computes,
    the column sums of the device tiles per key of `_dc_spatial`).
  """
  runner = ctx.runner
  min_tiles = max(_DC_DEVICE_MIN_TILES, _DC_SPATIAL_DEVICE_MIN_TILES)
  # The device kernel takes its energy only from the column means of y**2.
  # A leaf with input_energy uses the per-tile energy of `_dc_tile_energy`,
  # so its spatial checks run on the host.
  if (
      runner is None
      or ctx.input_energy is not None
      or len(ctx.row_tiles) < min_tiles
      or not runner.supports(*sqnr_stats.DC_SPATIAL_OPS)
      or any(runner.kernel_dtype(r, c) != "float32" for r, c in ctx.pairs)
  ):
    return None
  layouts = _dc_device_layouts(ctx, runner, min_tiles=min_tiles)
  if not layouts:
    return None
  kc = 2 if ctx.is_complex else 1
  shards = _dc_device_shards(ctx, runner, fit, c_col, b_res, z_blk, col_shards)
  cols_on_device: dict[tuple[int, int | None, int | None], Any] = {}
  # Per key of `_dc_spatial`: the column state on the device, and the row
  # length of its tiles.
  states: dict[tuple[int, int], Any] = {}
  lengths: dict[tuple[int, int], int] = {}

  def start(s_i: int, sl: tuple[slice, ...]) -> Any:
    shard = shards[s_i]
    ref, cand = ctx.pairs[s_i]
    shape = runner.tile_shape(ref, sl)
    if shard is None or sqnr_stats.dc_tile_layout(shape) not in layouts:
      return None
    col = shard.col
    col_t = None
    if col is not None:
      col_t = _dc_put_tile_col(
          runner, cols_on_device, col, s_i=s_i, sl=sl, ref=ref, cand=cand
      )
    state, key = None, (s_i, (sl[-1].start or 0) if sl else 0)
    length = sqnr_stats.dc_tile_layout(shape)[1]
    if shard.keep_cols:
      state = states.get(key)
      if state is None:
        state = np.zeros(sqnr_stats.dc_column_state_size(length, kc))
    pending, new_state = runner.start_dc_spatial(
        "float32",
        ref,
        cand,
        sl,
        ctx.shift,
        shard.params,
        fmts,
        block=ctx.block_size,
        safety=_DC_BLOCK_SAFETY,
        top=_DC_ISOLATION_K,
        col=col_t,
        state=state,
    )
    if shard.keep_cols:
      states[key] = new_state
      lengths[key] = length
    return pending

  out: list[tuple[_DcBlockResult, _DcSpikeResult] | None] = []
  results = sqnr_stats.run_tiles(runner, ctx.row_tiles, start, lambda *_: None)
  for (s_i, _), res in zip(ctx.row_tiles, results, strict=True):
    shard = shards[s_i]
    if res is None or shard is None:
      # A value outside the range of the kernel, or a tile of the host.
      out.append(None)
      continue
    blocks, spikes = _dc_from_spatial_sums(res, shard.s2_zero, z_blk)
    if not shard.keep_top:
      spikes = dataclasses.replace(spikes, top=())
    out.append((blocks, spikes))
  return out, _dc_fetch_columns(ctx, runner, states, lengths, kc)


def _dc_spatial(
    ctx: _LeafContext,
    config: SqnrConfig,
    fmts: Sequence[_DcFormat],
    fit: _DcFit,
    n_blocks: int,
    loc: str,
) -> tuple[dict[str, float | None], list[str]]:
  """Block noise, spike, column noise and AC correlation over the row tiles.

  Each tile is read once and reduced by the checks before the next one is
  read. The memory use is O(tile), plus O(columns) column sums for each
  shard with at least _DC_MIN_COLUMN rows. It does not grow with the rows.

  Args:
    ctx: The leaf context.
    config: The policy (alpha).
    fmts: The output of `_dc_formats`.
    fit: The fitted noise model. The checks grade each element with C max(h,
      y**2) in place of C h. A shard without an energy term uses the fit of
      `_dc_fit` when C > 0. The spike check adds y**2 where y**2 is below the
      resolution of the reference dtype. Only the block-noise and spike checks
      use the fit. The correlation gate uses fit.b_plain, as it does without the
      energy term.
    n_blocks: Block count of the leaf.
    loc: Leaf name for messages.

  Returns:
    A tuple (metrics, reasons). metrics maps report field names to values.
  """
  bs, alpha = ctx.block_size, config.alpha
  z_blk = _dc_z(alpha / max(n_blocks, 1))
  z_spk = _dc_z(alpha / (2.0 * max(ctx.n_finite, 1)))
  n_tests = (
      _DC_TRANSFORMS
      * (ctx.full_n // _DC_CORR_WINDOW + len(ctx.row_tiles))
      * (2 if ctx.is_complex else 1)
  )
  z_cor = _dc_z(alpha / (2.0 * max(n_tests, 1)))
  # The noise floor of the correlation gate, capped by the resolution of the
  # reference dtype at the mean reference power. See `_dc_tile_corr`. Below
  # b_res per element, the reference dtype does not resolve the error. The
  # gate uses the B of `_dc_fit`: the energy fit can move noise from B to
  # C h, and B = 0 then tests windows of flushed values (see the boundary
  # probe tests).
  b_res = _DC_RESOLVE_EPS_FACTOR * ctx.eps_sq * ctx.sig / max(ctx.n_finite, 1)
  b_gate = min(fit.b_plain, b_res)
  # The column-noise check caps C at the prior q of the rounding sources (see
  # `_dc_column_prior`).
  c_col, col_safety = _dc_column_prior(ctx.precision, fit.c)
  # A shard with fewer rows than _DC_MIN_COLUMN has no tested column, so it
  # keeps no column sums. Thus a 1-D or shallow shard does not hold sums for
  # each of its many columns.
  col_shards = {
      s_i
      for s_i, (ref, _) in enumerate(ctx.pairs)
      if math.prod(_shape_dtype(ref, ctx.read)[0][:-1]) >= _DC_MIN_COLUMN
  }
  blocks, spikes, corr = _DcBlockResult(), _DcSpikeResult(), _DcCorrResult()
  cols: dict[tuple[int, int], _DcColumnSums] = {}
  corr_on_device = _dc_corr_device_pass(ctx, fmts, b_gate, z_cor)
  device = None
  if corr_on_device is not None:
    corr = corr_on_device
    device = _dc_spatial_device_pass(
        ctx, fmts, fit, c_col, b_res, z_blk, col_shards
    )
  for t_i, (s_i, sl) in enumerate(ctx.row_tiles):
    if device is not None and (res := device[0][t_i]) is not None:
      blocks = _dc_merge_blocks(blocks, res[0])
      spikes = _dc_merge_spikes(spikes, res[1])
      continue
    y, c, vu, m, h = _dc_tile(ctx, s_i, sl, fmts)
    if y.size == 0:
      continue
    v = np.minimum(vu, np.square(y))
    e = c - y
    mk = m[..., None]
    # The allowed variance A v + B + C max(h, y**2). The fit stays on h, so
    # the y**2 term grades elements but does not set A, B or C.
    y2 = np.square(y)
    # With C = 0 the energy term adds nothing, so the energy is not computed.
    # No check depends on this condition.
    en = _dc_tile_energy(ctx, fit.cols, s_i, sl, y, m) if fit.c > 0.0 else None
    # A shard without an energy term in a leaf with C > 0 uses a fallback
    # model, which can be too small for its large columns. Its tiles stay out
    # of the column-noise check and the isolated-spike test. The spike bound
    # still applies to them.
    uses_fallback = en is None and fit.c > 0.0
    s2_col = None
    if en is not None:
      s2, s2_zero = fit.a * v + fit.b + fit.c * np.maximum(en, y2), fit.s2_zero
      s2_col = fit.a * v + fit.b + c_col * np.maximum(en, y2)
    elif uses_fallback:
      # The shard has no energy term, so the B of `_dc_fit_energy` lacks the
      # noise that C h holds. The fit of `_dc_fit` has it in B.
      s2, s2_zero = fit.a_plain * v + fit.b_plain, fit.s2_zero_plain
    else:
      s2, s2_zero = fit.a * v + fit.b, fit.s2_zero
      s2_col = s2
    s2 = np.where(mk, s2, 0.0)
    e2 = np.square(e)
    blocks = _dc_merge_blocks(
        blocks, _dc_tile_blocks(y, e2, s2, mk, s2_zero, bs, z_blk)
    )
    if s2_col is not None and s_i in col_shards:
      part = _dc_tile_columns(
          np.where(mk, e, 0.0), np.where(mk, s2_col, 0.0), mk
      )
      key = (s_i, (sl[-1].start or 0) if sl else 0)
      cols[key] = part if key not in cols else cols[key].merge(part)
      # The sums of a wide tile are as large as the tile. Free them before
      # the other checks of the tile run.
      del part
    # An honest kernel can flush an element with y**2 below b_res to zero, so
    # the spike bound of such an element also allows e**2 = y**2. The block
    # check does not get this term: a block of such elements next to larger
    # ones still has its own noise bound.
    s2_spk = s2 + np.where(mk & (y2 < b_res), y2, 0.0)
    tile_spikes = _dc_tile_spike(e, v, s2_spk)
    if uses_fallback:
      tile_spikes = dataclasses.replace(tile_spikes, top=())
    spikes = _dc_merge_spikes(spikes, tile_spikes)
    if corr_on_device is not None:
      continue
    # The correlation pass holds the window arrays of each transform. Free
    # the arrays of the other checks first, so that the peak memory per tile
    # does not grow.
    del e, e2, en, s2, s2_col, s2_spk, v, y2
    v_gate = np.where(mk, vu + b_gate, 0.0)
    corr = _dc_merge_corr(
        corr, _dc_tile_corr(y, c, v_gate, m, h, z_cor, ctx.eps_sq)
    )
  if device is not None:
    # The device sums of a key merge with the sums of its host tiles.
    for key, part in device[1].items():
      cols[key] = part if key not in cols else part.merge(cols[key])
  spk_bound = _DC_SPIKE_SAFETY * z_spk
  return _dc_spatial_report(
      blocks,
      spikes,
      corr,
      spk_bound,
      loc,
      z_spk=z_spk,
      column=_dc_column_worst(cols, alpha, col_safety),
  )


@dataclasses.dataclass(frozen=True)
class _DcDeltaRefSums:
  """Pass-1 sums of `_dc_input_delta`, per component.

  d = y - x is the update from the input view x to the reference y.

  Attributes:
    n: Finite element count.
    sum_d: sum(d).
    sum_y2: sum(y**2).
    sum_d2: sum(d**2).
  """

  n: np.ndarray
  sum_d: np.ndarray
  sum_y2: np.ndarray
  sum_d2: np.ndarray


@dataclasses.dataclass(frozen=True)
class _DcDeltaCandSums:
  """Pass-2 sums of `_dc_input_delta`, per component.

  d = y - x, e = c - y and v is the honest rounding variance.

  Attributes:
    sum_cx: sum(c - x).
    sum_e2: sum(e**2).
    sum_cx2: sum((c - x)**2).
    q: sum(v).
    q_norm: sum(v_norm), with v_norm the largest v of the components of each
      element. It equals q on a real leaf.
    sum_de: sum(d e).
    root_de2: sqrt(sum(d**2 e**2)), from `_dc_norm_merge`.
    root_d2v: sqrt(sum(d**2 v)), from `_dc_norm_merge`.
    n_sign: Count m of the elements with e**2 > 3 v and d != 0.
    n_neg: Count k of the elements in n_sign with d e < 0.
  """

  sum_cx: np.ndarray
  sum_e2: np.ndarray
  sum_cx2: np.ndarray
  q: np.ndarray
  q_norm: np.ndarray
  sum_de: np.ndarray
  root_de2: np.ndarray
  root_d2v: np.ndarray
  n_sign: np.ndarray
  n_neg: np.ndarray


@dataclasses.dataclass(frozen=True)
class _DcDeltaTests:
  """Per-leaf constants of the `_dc_input_delta` tests.

  Attributes:
    z: Normal score of the one-sided tail per test.
    log_tail: ln(1 / tail), the Chernoff bound of the sign test.
    t_gain: Hoeffding multiplier of the gain test, sqrt(2 ln(1 / tail)).
  """

  z: float
  log_tail: float
  t_gain: float


# A failed input-delta test: (gap, reason). The smallest gap is reported.
_DcDeltaFailure = tuple[float, str]


def _dc_delta_tile(
    ctx: _LeafContext, s_i: int, d_sl: tuple[slice, ...], x: Any, psi: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Reads one tile of the reference and of an input view.

  Args:
    ctx: The leaf context.
    s_i: Shard index.
    d_sl: Tile slices.
    x: The input view shard.
    psi: The view shift from `_input_view_shift`.

  Returns:
    A tuple (mask, rc, ru, xu): the finite mask of the reference, the raw
    reference, and the reference and the view scaled by 2**-psi (0 where the
    mask is False).
  """
  rc = as_real(ctx.read(ctx.pairs[s_i][0], d_sl))
  m = np.isfinite(rc)
  ru = np.where(m, np.ldexp(rc, -psi), 0.0)
  xu = np.where(m, np.ldexp(as_real(ctx.read(x, d_sl)), -psi), 0.0)
  return m, rc, ru, xu


def _dc_delta_ref_pass(
    ctx: _LeafContext, iv_shards: Sequence[Any], psi: int
) -> _DcDeltaRefSums:
  """Pass 1: reads the reference and the view only.

  A view outside the in_db range then costs no candidate read.

  Args:
    ctx: The leaf context.
    iv_shards: The input view, one array per shard.
    psi: The view shift.

  Returns:
    The pass-1 sums.
  """
  k_c = 2 if ctx.is_complex else 1
  n, sum_d, sum_y2, sum_d2 = (np.zeros(k_c) for _ in range(4))

  def start(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    ref, view = ctx.pairs[s_i][0], iv_shards[s_i]
    if ctx.runner is not None and (dt := ctx.runner.kernel_dtype(ref, view)):
      return ctx.runner.start_dc_delta_ref(dt, ref, view, d_sl, psi)
    return None

  def host(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    m, _, ru, xu = _dc_delta_tile(ctx, s_i, d_sl, iv_shards[s_i], psi)
    return sqnr_stats.dc_delta_ref_tile(m, ru, xu)

  for t_n, t_d, t_y2, t_d2 in sqnr_stats.run_tiles(
      ctx.runner, ctx.row_tiles, start, host
  ):
    n += t_n
    sum_d += t_d
    sum_y2 += t_y2
    sum_d2 += t_d2
  return _DcDeltaRefSums(n, sum_d, sum_y2, sum_d2)


def _dc_norm_merge(
    acc: tuple[np.ndarray, np.ndarray], t: np.ndarray, ax: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
  """Adds sum(t**2) over ax to acc = (scale, ssq) without underflow.

  The norm is scale * sqrt(ssq), as in the BLAS dnrm2. The squares of
  prescaled products near 1e-200 underflow to 0, but t / scale does not.

  Args:
    acc: (scale, ssq) per component.
    t: The terms, with the components on the last axis.
    ax: The axes to sum over.

  Returns:
    The new (scale, ssq).
  """
  scale, ssq = acc
  t_max = np.max(np.abs(t), ax, initial=0.0)
  new = np.maximum(scale, t_max)
  safe = np.where(new > 0.0, new, 1.0)
  t_ssq = np.sum(np.square(t / safe), ax)
  return new, ssq * np.square(scale / safe) + t_ssq


def _dc_delta_cand_pass(
    ctx: _LeafContext,
    fmts: Sequence[_DcFormat],
    iv_shards: Sequence[Any],
    psi: int,
) -> _DcDeltaCandSums:
  """Pass 2: the sums of the equality, gain and sign tests.

  Args:
    ctx: The leaf context.
    fmts: The output of `_dc_formats`.
    iv_shards: The input view, one array per shard.
    psi: The view shift.

  Returns:
    The pass-2 sums.
  """
  k_c = 2 if ctx.is_complex else 1
  sums = [np.zeros(k_c) for _ in range(8)]
  # sum(d**2 e**2) and sum(d**2 v) as norms of d e and d sqrt(v): each square
  # underflows to 0 on a component near 1e-100 of a complex128 leaf near
  # 1e100, which would drop the random-sign term of the gain bound.
  n_de = n_dv = (np.zeros(k_c), np.zeros(k_c))
  for s_i, d_sl in ctx.row_tiles:
    m, rc, ru, xu = _dc_delta_tile(ctx, s_i, d_sl, iv_shards[s_i], psi)
    cc = as_real(ctx.read(ctx.pairs[s_i][1], d_sl))
    cu = np.where(m, np.ldexp(cc, -psi), 0.0)
    ys = np.where(m, np.ldexp(rc, -ctx.shift), 0.0)
    v = _dc_var(ys if ys.ndim >= 2 else ys[None], fmts, ctx)
    v = np.where(m, np.ldexp(v.reshape(m.shape), 2 * (ctx.shift - psi)), 0.0)
    ax = tuple(range(m.ndim - 1))
    d, e = ru - xu, cu - ru
    for acc, t_sum in zip(
        sums, sqnr_stats.dc_delta_cand_tile(m, ru, xu, cu, v, d, e)
    ):
      acc += t_sum
    n_de = _dc_norm_merge(n_de, d * e, ax)
    n_dv = _dc_norm_merge(n_dv, d * np.sqrt(v), ax)
  sum_cx, sum_e2, sum_cx2, q, q_norm, sum_de, n_sign, n_neg = sums
  return _DcDeltaCandSums(
      sum_cx=sum_cx,
      sum_e2=sum_e2,
      sum_cx2=sum_cx2,
      q=q,
      q_norm=q_norm,
      sum_de=sum_de,
      root_de2=n_de[0] * np.sqrt(n_de[1]),
      root_d2v=n_dv[0] * np.sqrt(n_dv[1]),
      n_sign=n_sign,
      n_neg=n_neg,
  )


def _dc_delta_gain_failure(
    ref: _DcDeltaRefSums,
    cand: _DcDeltaCandSums,
    tests: _DcDeltaTests,
    eps_sq: float,
    d_db: float,
    loc: str,
) -> _DcDeltaFailure | None:
  """Gain and sign tests (2 and 3 of `_dc_input_delta`).

  A component is tested only when its update is above the resolution of the
  reference dtype, as in the correlation test. An update below it can come
  from the rounding of y alone, so its gain holds no information.

  Args:
    ref: The pass-1 sums.
    cand: The pass-2 sums.
    tests: The test constants.
    eps_sq: finfo(reference dtype).eps ** 2.
    d_db: The delta SQNR of the view, for the message.
    loc: Leaf name for messages.

  Returns:
    The failure with the smallest gap, or None.
  """
  dev, d2, q = cand.sum_de, ref.sum_d2, cand.q
  # sqrt(3) sqrt(q) sqrt(d2), and not sqrt(3 q d2): the product underflows to
  # 0 for prescaled sums near 1e-160.
  g_bound = math.sqrt(3.0) * np.sqrt(q) * np.sqrt(d2) + tests.t_gain * (
      cand.root_de2 + math.sqrt(3.0) * cand.root_d2v
  )
  m_s = cand.n_sign
  p_s = np.minimum(cand.n_neg, m_s - cand.n_neg) / np.maximum(m_s, 1.0)
  with np.errstate(all="ignore"):
    # m D(p) with 0 ln 0 = 0.
    kl = m_s * (
        np.where(p_s > 0.0, p_s * np.log(2.0 * p_s), 0.0)
        + (1.0 - p_s) * np.log(2.0 * (1.0 - p_s))
    )
    g_gap = np.minimum(
        20.0 * np.log10(g_bound / np.abs(dev)),
        10.0 * np.log10(tests.log_tail / kl),
    )
  out = d2 > _DC_RESOLVE_EPS_FACTOR * eps_sq * ref.sum_y2
  out &= np.abs(dev) >= _DC_DELTA_GAIN_TOL * d2
  out &= (np.abs(dev) > g_bound) | (kl > tests.log_tail)
  bad: _DcDeltaFailure | None = None
  for k in np.flatnonzero(out):
    if bad is None or g_gap[k] < bad[0]:
      bad = (
          float(g_gap[k]),
          (
              f"{loc}: min_delta_sqnr_db {_fmt2(d_db)} (gain"
              f" {1.0 + dev[k] / d2[k]:.3g} of candidate - input on"
              f" reference - input, outside 1 +- {_DC_DELTA_GAIN_TOL:.2g})"
          ),
      )
  return bad


def _dc_delta_corr_failure(
    ctx: _LeafContext,
    iv_shards: Sequence[Any],
    psi: int,
    ref: _DcDeltaRefSums,
    cand: _DcDeltaCandSums,
    tests: _DcDeltaTests,
    loc: str,
) -> _DcDeltaFailure | None:
  """Pass 3: the correlation test (4 of `_dc_input_delta`).

  The centered sums need a third pass with the global means. A one-pass
  merge of per-tile means makes the cross sum a difference of nearly equal
  terms when c - x is close to a constant, so r**2 is no longer bounded by 1
  and the `x + const` candidate could pass.

  Args:
    ctx: The leaf context.
    iv_shards: The input view, one array per shard.
    psi: The view shift.
    ref: The pass-1 sums.
    cand: The pass-2 sums.
    tests: The test constants.
    loc: Leaf name for messages.

  Returns:
    The failure with the smallest gap, or None.
  """
  n = ref.n
  mean_y = ref.sum_d / np.maximum(n, 1.0)
  mean_c = cand.sum_cx / np.maximum(n, 1.0)
  k_c = 2 if ctx.is_complex else 1
  syy, scc, syc = (np.zeros(k_c) for _ in range(3))
  for s_i, d_sl in ctx.row_tiles:
    m, _, ru, xu = _dc_delta_tile(ctx, s_i, d_sl, iv_shards[s_i], psi)
    cu = np.ldexp(as_real(ctx.read(ctx.pairs[s_i][1], d_sl)), -psi)
    t_yy, t_cc, t_yc = sqnr_stats.dc_corr_tile(m, ru, xu, cu, mean_y, mean_c)
    syy += t_yy
    scc += t_cc
    syc += t_yc
  ok = n >= _DC_MIN_SAMPLES_Z2 * tests.z * tests.z
  # A rounding of y adds e_q with |e_q| <= u / 2, so its centered energy is at
  # most sum(e_q**2) <= 3 q. By Cauchy-Schwarz, r**2(d + e_q, d) >= 1 - 3 q /
  # syy. So the test cannot fail an honest rounding where syy (1 - z**2 / n) >
  # 3 q. Below that, c - x = 0 can be the rounding of y. On a complex leaf, q
  # is q_norm: the error of complex arithmetic on a quiet component scales
  # with |z|. The gate uses the reference only, so a candidate error cannot
  # turn the test off.
  fl = np.minimum(tests.z * tests.z / np.maximum(n, 1.0), 1.0)
  ok &= (syy * (1.0 - fl) > 3.0 * cand.q_norm) & (
      syy > _DC_RESOLVE_EPS_FACTOR * ctx.eps_sq * ref.sum_y2
  )
  p_db, p_fl = _dc_corr_db(syy, scc, syc, n, tests.z)
  bad: _DcDeltaFailure | None = None
  for k in np.flatnonzero(ok & (p_db < p_fl)):
    gap = float(p_db[k] - p_fl[k])
    if bad is None or gap < bad[0]:
      bad = (
          gap,
          (
              f"{loc}: min_delta_sqnr_db {_fmt2(p_db[k])} < {_fmt2(p_fl[k])}"
              " (correlation of candidate - input with reference - input)"
          ),
      )
  return bad


def _worse_failure(
    a: _DcDeltaFailure | None, b: _DcDeltaFailure | None
) -> _DcDeltaFailure | None:
  """Returns the failure with the smaller gap. a wins a tie."""
  if b is None or (a is not None and a[0] <= b[0]):
    return a
  return b


def _dc_input_delta(
    ctx: _LeafContext,
    config: SqnrConfig,
    fmts: Sequence[_DcFormat],
    loc: str,
) -> tuple[float | None, list[str]]:
  """Input-delta check. Returns (min_delta_sqnr_db, reasons).

  For an input view x with in_db = S(x, y) in [_DC_DELTA_MIN_IN_DB, max_in),
  where max_in is the reference dtype limit, the update d = y - x must show in
  the candidate. Four tests run per component:

  1. Equality: c equals x on every element while sum(d**2) is above 3 q, the
     largest value at which every |d| can be below u / 2.
  2. Gain: with e = c - y, the gain of c - x on d is g = 1 + sum(d e) /
     sum(d**2). The test fails when |1 - g| >= _DC_DELTA_GAIN_TOL and
     |sum(d e)| is above the honest bound. Honest e is the sum of a rounding
     part with |e_q| <= u / 2, so e_q**2 <= 3 v pointwise, and a part e_r
     whose sign does not depend on d. The bound uses 3 v and not the fitted
     A: an error that scales with |y| (for example a wrong multiplicative
     update) goes into the fitted A and would widen the bound around itself.
     Cauchy-Schwarz bounds sum(d e_q) by sqrt(3 q sum(d**2)), with
     q = sum(v). Given the magnitudes, sum(d e_r) is a sum of terms with
     random signs, so by Hoeffding P(|sum(d e_r)| > t sqrt(sum(d**2
     e_r**2))) <= 2 exp(-t**2 / 2) at every n. By Minkowski,
     sqrt(sum(d**2 e_r**2)) <= sqrt(sum(d**2 e**2)) + sqrt(3 sum(d**2 v)).
     The test is uncentered, so it also covers a constant d and small n.
  3. Sign count: where |e| > u / 2 = sqrt(3 v), |e_q| < |e|, so e has the
     sign of e_r, and d e is positive or negative with probability 1/2. Of
     the m such elements with d != 0, k have d e < 0. By the Chernoff bound,
     P(k or fewer, or m - k or more) <= 2 exp(-m D(min(k, m - k) / m)), with
     D(p) = p ln(2 p) + (1 - p) ln(2 (1 - p)) the relative entropy to 1/2.
     The bound is exact when all m signs agree, so the test resolves a
     one-sided error from m >= log2(1 / tail) elements, where Hoeffding
     needs about 2 ln(1 / tail) effective samples. It fails only when the
     gain is also outside 1 +- _DC_DELTA_GAIN_TOL, because an honest
     candidate with a small gain error (g = 0.8) has mostly d e < 0.
  4. Correlation: honest e that is independent of d gives r**2(c - x, d) >=
     k / (1 + k) once the gates below hold. The test fails when r**2 is below
     z**2 / n. It runs only when the centered energy of d is above
     3 q / (1 - z**2 / n), where a rounding alone cannot fail it.

  Tests 2-4 each use alpha / _DC_DELTA_TESTS per view and component.

  Args:
    ctx: The leaf context.
    config: The policy (alpha).
    fmts: The output of `_dc_formats`.
    loc: Leaf name for messages.

  Returns:
    A tuple (min_delta_sqnr_db, reasons). min_delta_sqnr_db is None when
    no view qualifies.
  """
  max_in = -10.0 * math.log10(max(_DC_RESOLVE_EPS_FACTOR * ctx.eps_sq, 1e-300))
  k_c = 2 if ctx.is_complex else 1
  # One side of each two-sided test, per view, component and test.
  tail = config.alpha / (
      2.0 * _DC_DELTA_TESTS * max(len(ctx.input_views) * k_c, 1)
  )
  # Hoeffding and Chernoff: the two-sided gain and sign tests fail at 2 tail.
  log_tail = math.log(1.0 / min(max(tail, 1e-300), 0.5))
  tests = _DcDeltaTests(
      z=_dc_z(tail), log_tail=log_tail, t_gain=math.sqrt(2.0 * log_tail)
  )
  min_ddb: float | None = None
  bad: _DcDeltaFailure | None = None
  for iv_shards in ctx.input_views:
    psi = _input_view_shift(ctx, iv_shards)
    if psi is None:
      continue
    ref = _dc_delta_ref_pass(ctx, iv_shards, psi)
    rsig, dsig = ref.sum_y2.sum(), ref.sum_d2.sum()
    in_db = math.inf if dsig == 0.0 else _db(rsig, dsig)
    if not _DC_DELTA_MIN_IN_DB <= in_db < max_in:
      continue
    cand = _dc_delta_cand_pass(ctx, fmts, iv_shards, psi)
    d_db = _db(dsig, cand.sum_e2.sum())
    min_ddb = d_db if min_ddb is None else min(min_ddb, d_db)
    # The rounding of y moves each element by at most u / 2, so c = x can be
    # honest while every |d| <= u / 2, that is, up to sum(d**2) = 3 q. Above
    # it, at least one |d| is above u / 2.
    if cand.sum_cx2.sum() == 0.0 and dsig > 3.0 * cand.q.sum():
      bad = (
          -math.inf,
          (
              f"{loc}: min_delta_sqnr_db {_fmt2(d_db)} < inf"
              " (candidate equals an input view)"
          ),
      )
      continue
    bad = _worse_failure(
        bad, _dc_delta_gain_failure(ref, cand, tests, ctx.eps_sq, d_db, loc)
    )
    bad = _worse_failure(
        bad,
        _dc_delta_corr_failure(ctx, iv_shards, psi, ref, cand, tests, loc),
    )
  return min_ddb, [bad[1]] if bad is not None else []


def _derived_checks(
    ctx: _LeafContext, config: SqnrConfig, loc: str
) -> _CheckOutcome:
  """Checks with bounds from config.alpha and the honest-noise model.

  1. Block noise: R_b = sum_b e**2 / sum_b sigma**2 with sigma**2 = A v + B
     + C max(h, y**2), A, B and C as in `_dc_fit_energy` (`_dc_spatial`).
     Fails when R_b is above the
     1 - alpha / n_blocks quantile of chi2_n / n times _DC_BLOCK_SAFETY, with
     n = (sum_b sigma**2)**2 / sum_b sigma**4, the effective sample count of
     the block.
  2. Spike: max |e| / sigma above z(1 - alpha / (2 N)) * _DC_SPIKE_SAFETY.
     sigma**2 also allows e**2 = y**2 where y**2 is below the resolution of
     the reference dtype. When max |e| / sigma is above z(1 - alpha / (2 N))
     but inside the safety factor, the largest score must not stand apart
     from the next ones (`_dc_isolation_p`).
  3. AC correlation (centered, first difference, mixed difference) on windows
     of _DC_CORR_WINDOW elements, as in `_dc_window_corr`.
  4. Input delta: equality, gain, sign count and correlation, as in
     `_dc_input_delta`.
  5. Column noise: R_j = sum_j e**2 / sum_j sigma**2 over each column of at
     least _DC_MIN_COLUMN elements, with C capped at its prior
     (`_dc_column_prior`). Fails when R_j is above the 1 - alpha / n_columns
     quantile of chi2_n / n times _DC_BLOCK_SAFETY and the column safety
     factor.

  Args:
    ctx: The leaf context.
    config: The policy (alpha).
    loc: Leaf name for messages.

  Returns:
    Metrics max_block_noise_ratio_db, min_block_sqnr_db, max_error_ulp,
    max_column_noise_ratio_db, isolated_error_p, min_ac_snr_db,
    centered_snr_db and min_delta_sqnr_db, and the failed checks.
  """
  fmts = _dc_formats(ctx)
  a_fit, b_fit, v_min, means, n_blocks, cols = _dc_fit(ctx, fmts)
  # A block of reference zeros has sigma**2 = B, which is 0 when the other
  # elements show no noise beyond their rounding. Its error is then graded
  # against the smallest honest rounding variance of the leaf.
  a_plain, b_plain, c_fit = a_fit, b_fit, 0.0
  if ctx.input_energy is not None or any(col is not None for col in cols):
    a_fit, b_fit, c_fit = _dc_fit_energy(ctx, fmts, (a_fit, b_fit), cols)
  # The B of `_dc_fit` stays free: the correlation gate and the shards
  # without an energy term use it, and they do not grade single elements.
  b_fit = _dc_flat_cap(ctx.precision, ctx.check_floor_db, a_fit, b_fit, means)
  fit = _DcFit(
      a=a_fit,
      b=b_fit,
      c=c_fit,
      s2_zero=max(b_fit, a_fit * v_min),
      cols=cols,
      a_plain=a_plain,
      b_plain=b_plain,
      s2_zero_plain=max(b_plain, a_plain * v_min),
  )
  metrics, reasons = _dc_spatial(ctx, config, fmts, fit, n_blocks, loc)
  if ctx.n_elements > 1 and ctx.centered_sig > 0.0:
    metrics["centered_snr_db"] = _db(ctx.centered_sig, ctx.centered_err)
  min_ddb, d_reasons = _dc_input_delta(ctx, config, fmts, loc)
  metrics["min_delta_sqnr_db"] = min_ddb
  reasons.extend(d_reasons)
  return _CheckOutcome(metrics=metrics, reasons=tuple(reasons))


# --- END DERIVED CHECKS ---


def _oracle_reasons(
    o_c: float, o_r: float, threshold_db: float, config: SqnrConfig, loc: str
) -> list[str]:
  """Oracle rule. It fails closed when the reference is below the floor.

  A reference below the floor (o_r < threshold_db) cannot vouch for the
  candidate, so the leaf fails with `reference_below_floor`. Otherwise the
  rule fails only if the candidate misses BOTH bounds, the floor and the
  reference-relative bound: o_c < min(threshold_db, o_r + oracle_delta_db).

  Args:
    o_c: oracle_sqnr_db of the candidate.
    o_r: reference_oracle_sqnr_db.
    threshold_db: The global floor.
    config: The policy.
    loc: Leaf name for messages.

  Returns:
    The failure reasons. The list is empty when the rule passes.
  """
  if o_r < threshold_db:
    return [
        f"{loc}: reference_below_floor: reference_oracle_sqnr_db"
        f" {_fmt2(o_r)} < {_fmt2(threshold_db)}"
    ]
  bound = min(threshold_db, o_r + config.oracle_delta_db)
  if o_c < bound:
    return [f"{loc}: oracle_sqnr_db {_fmt2(o_c)} < {_fmt2(bound)}"]
  return []


def _oracle_non_finite_mismatches(
    pairs: Sequence[tuple[Any, Any]],
    read: Callable[[Any, tuple[slice, ...]], np.ndarray],
    tiles: Sequence[tuple[int, tuple[slice, ...]]],
    oracle_pairs: Sequence[Any],
    runner: sqnr_stats.DeviceRunner | None = None,
) -> int:
  """Counts non-finite reference components that the oracle does not match.

  The caller has checked that the reference and the candidate have the same
  NaN, +Inf and -Inf components. At each such component the oracle must have
  the same kind of value. Otherwise both outputs left the finite range (for
  example, by overflow together) where the oracle stays finite, and the
  oracle sums, which skip these components, cannot see it.

  Args:
    pairs: (reference, candidate) shards.
    read: The array accessor.
    tiles: Disjoint tiles over the shards.
    oracle_pairs: Oracle shards with the shard shapes.
    runner: A `sqnr_stats.DeviceRunner` for device arrays, or None.

  Returns:
    The number of non-finite reference components where the oracle has a
    different kind of value.
  """
  n_bad = 0

  def start(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    ref, oracle = pairs[s_i][0], oracle_pairs[s_i]
    if runner is not None and (dt := runner.kernel_dtype(ref, oracle)):
      return runner.start_oracle_non_finite(dt, ref, oracle, d_sl)
    return None

  def host(s_i: int, d_sl: tuple[slice, ...]) -> int:
    rc = as_real(read(pairs[s_i][0], d_sl))
    if np.all(np.isfinite(rc)):
      return 0
    oc = as_real(read(oracle_pairs[s_i], d_sl))
    return sqnr_stats.oracle_non_finite_tile(rc, oc)

  for t_bad in sqnr_stats.run_tiles(runner, tiles, start, host):
    n_bad += t_bad
  return n_bad


def _oracle_sums(
    pairs: Sequence[tuple[Any, Any]],
    read: Callable[[Any, tuple[slice, ...]], np.ndarray],
    tiles: Sequence[tuple[int, tuple[slice, ...]]],
    data_max: float,
    oracle_pairs: Sequence[Any],
    runner: sqnr_stats.DeviceRunner | None = None,
) -> tuple[float, float, int, bool]:
  """Returns (oracle_sqnr_db, reference_oracle_sqnr_db, n_bad, oracle_zero).

  The sums run tile by tile over components where the oracle, the reference
  and the candidate are all finite. n_bad counts components where the
  reference and the candidate are finite but the oracle is not. Such
  components drop out of the sums, so the caller must fail the leaf when
  n_bad > 0. oracle_zero is True when every finite oracle component is zero.
  Then the oracle has no signal and the two dB values have no meaning.

  Args:
    pairs: (reference, candidate) shards.
    read: The array accessor.
    tiles: Disjoint tiles over the shards.
    data_max: max(|reference|, |candidate|) over finite components.
    oracle_pairs: Oracle shards with the shard shapes.
    runner: A `sqnr_stats.DeviceRunner` for device arrays, or None.
  """
  o_max = 0.0

  def start_max(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    oracle = oracle_pairs[s_i]
    if runner is not None and (dt := runner.kernel_dtype(oracle)):
      return runner.start_oracle_max(dt, oracle, d_sl)
    return None

  def host_max(s_i: int, d_sl: tuple[slice, ...]) -> float:
    return sqnr_stats.oracle_max_tile(as_real(read(oracle_pairs[s_i], d_sl)))

  for t_max in sqnr_stats.run_tiles(runner, tiles, start_max, host_max):
    o_max = max(o_max, t_max)
  sh = math.frexp(max(data_max, o_max))[1]
  o_sig = e_c = e_r = 0.0
  n_bad = 0

  def start_sums(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    oracle, (ref, cand) = oracle_pairs[s_i], pairs[s_i]
    if runner is not None and (dt := runner.kernel_dtype(oracle, ref, cand)):
      return runner.start_oracle_sums(dt, oracle, ref, cand, d_sl, sh)
    return None

  def host_sums(s_i: int, d_sl: tuple[slice, ...]) -> Any:
    oracle, (ref, cand) = oracle_pairs[s_i], pairs[s_i]
    return sqnr_stats.oracle_sums_tile(
        as_real(read(oracle, d_sl)),
        as_real(read(ref, d_sl)),
        as_real(read(cand, d_sl)),
        sh,
    )

  for t_bad, t_sums in sqnr_stats.run_tiles(
      runner, tiles, start_sums, host_sums
  ):
    n_bad += t_bad
    if t_sums is None:
      continue
    o_sig += t_sums[0]
    e_c += t_sums[1]
    e_r += t_sums[2]
  return _db(o_sig, e_c), _db(o_sig, e_r), n_bad, o_max == 0.0


def _core_metrics(ctx: _LeafContext) -> dict[str, float | None]:
  """sqnr_db, best_fit_scale, si_snr_db, cosine_similarity from the sums.

  The scale is s = <c, y> / <y, y>, and the scale-invariant residual is
  |c - s y|**2. It has two equal forms: |e|**2 - <e, y>**2 / |y|**2 and
  |c|**2 - <c, y>**2 / |y|**2. Each form subtracts terms of its own size, so
  the residual uses the error form when |e| < |c| (high SQNR) and the candidate
  form otherwise (for example a candidate that is near zero). <c, y> and |c|**2
  are sums of their own, not values rebuilt from |y|**2, |e|**2 and <e, y>,
  which would cancel when |c| is much smaller than |y|.

  Args:
    ctx: The leaf context.

  Returns:
    sqnr_db, best_fit_scale, si_snr_db and cosine_similarity by name.
  """
  sig, err, sum_ey = ctx.sig, ctx.err, ctx.sum_ey
  cand_sq, sum_cy = ctx.cand_sq, ctx.sum_cy
  if sig <= 0.0:
    # The reference underflows after the prescale (the candidate is larger
    # by more than the float64 range). Only sqnr_db (-inf) is defined.
    return dict(sqnr_db=ctx.sqnr_db)
  scale = sum_cy / sig
  if err < cand_sq:
    resid = max(err - sum_ey * sum_ey / sig, 0.0)
  else:
    resid = max(cand_sq - sum_cy * sum_cy / sig, 0.0)
  cos: float | None = None
  # Two square roots: sig * cand_sq can round to 0 when one energy is
  # subnormal, while the product of the roots stays positive.
  denom = math.sqrt(sig) * math.sqrt(cand_sq)
  if denom > 0.0:
    cos = max(-1.0, min(1.0, sum_cy / denom))
  return dict(
      sqnr_db=ctx.sqnr_db,
      best_fit_scale=scale,
      # s**2 |y|**2 = s <c, y>: this form cannot overflow when sig is small.
      si_snr_db=_db(scale * sum_cy, resid),
      cosine_similarity=cos,
  )


def compute_sqnr(
    actual: Any,
    expected: Any,
    *,
    oracle: Any = None,
    config: SqnrConfig | None = None,
    precision: PrecisionSpec | None = None,
    atol: float | None = None,
    path: str = "",
) -> SqnrLeafReport:
  """Measures core SQNR metrics of one array pair. Runs no anti-cheat checks.

  Args:
    actual: Candidate array (NumPy, ml_dtypes, or anything np.asarray takes).
    expected: Reference array.
    oracle: Optional high-precision oracle array of the same shape.
    config: Policy. Its `strict` field is ignored here.
    precision: Rounding sources for an AUTO threshold. None infers the output
      dtype from `expected`.
    atol: Absolute tolerance for an all-zero reference.
    path: Leaf name for messages.

  Returns:
    The report. `passed` covers the global floor and the oracle rule only.
  """
  config = dataclasses.replace(config or SqnrConfig(), strict=False)
  return audit_leaf(
      [(expected, actual)],
      config=config,
      precision=precision,
      oracle_pairs=None if oracle is None else [oracle],
      atol=atol,
      path=path,
  )


@dataclasses.dataclass(frozen=True, eq=False)
class _LeafAudit:
  """Inputs and shared report fields of one `audit_leaf` call.

  Attributes:
    pairs: The (reference, candidate) shards.
    read: The wrapped accessor.
    oracle_pairs: Oracle shards, or None.
    config: The policy.
    precision: The PrecisionSpec used for the threshold.
    loc: Leaf name for messages.
    fields: Report fields that every report of the leaf shares.
    warnings: Warnings that every report of the leaf carries.
    runner: The `sqnr_stats.DeviceRunner` of device arrays, or None.
  """

  pairs: Sequence[tuple[Any, Any]]
  read: Callable[[Any, tuple[slice, ...]], np.ndarray]
  oracle_pairs: Sequence[Any] | None
  config: SqnrConfig
  precision: PrecisionSpec
  loc: str
  fields: dict[str, Any]
  warnings: tuple[str, ...]
  runner: sqnr_stats.DeviceRunner | None = None

  @property
  def threshold_db(self) -> float:
    """The resolved SQNR floor in dB."""
    return self.fields["threshold_db"]

  @property
  def local_floor_db(self) -> float:
    """The floor of the local checks: threshold_db without the chain term."""
    if self.fields["threshold_source"].startswith(THRESHOLD_SOURCE_AUTO_PREFIX):
      return self.threshold_db + _chain_term_db(self.precision)
    return self.threshold_db

  def rule_report(
      self, status: str, passed: bool, msg: str = ""
  ) -> SqnrLeafReport:
    """Report of a leaf rule. `msg` is the failure reason."""
    reasons = () if passed or not msg else (f"{self.loc}: {msg}",)
    return SqnrLeafReport(
        status=status,
        passed=passed,
        failed_reasons=reasons,
        warnings=self.warnings,
        **self.fields,
    )

  def metric_report(
      self, status: str, metrics: dict[str, Any], reasons: Sequence[str]
  ) -> SqnrLeafReport:
    """Report with metrics. It passes when `reasons` is empty."""
    metric_fields: dict[str, Any] = {
        k: _finite_or_none(v) for k, v in metrics.items()
    }
    return SqnrLeafReport(
        status=status,
        passed=not reasons,
        failed_reasons=tuple(reasons),
        warnings=self.warnings,
        **self.fields,
        **metric_fields,
    )


def _new_leaf_audit(
    pairs: Sequence[tuple[Any, Any]],
    read: Callable[[Any, tuple[slice, ...]], np.ndarray],
    oracle_pairs: Sequence[Any] | None,
    config: SqnrConfig,
    precision: PrecisionSpec | None,
    ref_dtype: np.dtype | None,
    path: str,
    discrete_leaf: bool,
    runner: sqnr_stats.DeviceRunner | None = None,
) -> _LeafAudit:
  """Resolves the threshold and the shared report fields of a leaf.

  The integer-format warning is left out of a discrete leaf
  (`_discrete_leaf`): the discrete rule (or a shape mismatch, which fails
  first) does not use the floor.

  Args:
    pairs: The (reference, candidate) shards of the leaf.
    read: The callback that reads one tile of a shard.
    oracle_pairs: The oracle shards, or None.
    config: The SQNR policy.
    precision: The rounding sources, or None for the reference dtype only.
    ref_dtype: The reference dtype, or None if it is not known.
    path: The leaf path in the output tree, or "" for a single output.
    discrete_leaf: Whether the leaf goes to the discrete rule.
    runner: The `sqnr_stats.DeviceRunner` of device arrays, or None.

  Returns:
    The leaf audit with the threshold, the report fields and the warnings.
  """
  loc = path or "output"
  ref_name = str(ref_dtype) if ref_dtype is not None else "unknown"
  if precision is None:
    # An object or str reference adds no rounding source. The dtype rule
    # fails the leaf.
    precision = PrecisionSpec(
        output_dtype=(
            ref_name
            if ref_dtype is not None and _numeric_dtype(np.dtype(ref_dtype))
            else None
        )
    )
  th_db, th_src = resolve_threshold(config, precision)
  warnings: tuple[str, ...] = ()
  int_ops = _integer_formats(precision)
  if config.min_sqnr_db == AUTO and int_ops and not discrete_leaf:
    warnings = (
        (
            f"{loc}: integer format ({', '.join(int_ops)}): AUTO does not model"
            f" integer quantization and uses {DEFAULT_MIN_SQNR_DB:g} dB; pass"
            " an explicit min_sqnr_db"
        ),
    )
  return _LeafAudit(
      pairs=pairs,
      read=read,
      oracle_pairs=oracle_pairs,
      config=config,
      precision=precision,
      loc=loc,
      fields=dict(
          path=path,
          dtype=ref_name,
          threshold_db=th_db,
          threshold_source=th_src,
          gate_math=config.gate_math,
      ),
      warnings=warnings,
      runner=runner,
  )


def _shape_report(
    audit: _LeafAudit,
    ref_meta: Sequence[tuple[tuple[int, ...], np.dtype]],
    cand_meta: Sequence[tuple[tuple[int, ...], np.dtype]],
    oracle_meta: Sequence[tuple[tuple[int, ...], np.dtype]] | None,
) -> SqnrLeafReport | None:
  """Shape rule over every shard. Returns None when the shapes match."""
  if any(rm[0] != cm[0] for rm, cm in zip(ref_meta, cand_meta)):
    return audit.rule_report(STATUS_SHAPE_MISMATCH, False, "shape mismatch")
  if oracle_meta is not None and (
      len(oracle_meta) != len(ref_meta)
      or any(om[0] != rm[0] for om, rm in zip(oracle_meta, ref_meta))
  ):
    return audit.rule_report(
        STATUS_SHAPE_MISMATCH, False, "oracle shape mismatch"
    )
  return None


def _dtype_report(
    audit: _LeafAudit,
    ref_meta: Sequence[tuple[tuple[int, ...], np.dtype]],
    cand_meta: Sequence[tuple[tuple[int, ...], np.dtype]],
    oracle_meta: Sequence[tuple[tuple[int, ...], np.dtype]] | None,
    d_tiles: Sequence[tuple[int, tuple[slice, ...]]],
) -> SqnrLeafReport | None:
  """Dtype and discrete rules over every shard.

  All reference shards must share one dtype, and all candidate shards must
  share one dtype. A discrete leaf needs equal dtypes and equal values. A
  float leaf needs float or complex dtypes of the same complexness, and an
  oracle needs float or complex dtypes of the leaf complexness.

  Args:
    audit: The leaf audit.
    ref_meta: (shape, dtype) per reference shard.
    cand_meta: (shape, dtype) per candidate shard.
    oracle_meta: (shape, dtype) per oracle shard, or None.
    d_tiles: Disjoint tiles of the leaf.

  Returns:
    The report of a discrete leaf or of a dtype mismatch. None for a float
    leaf that can go on.
  """
  dtype_mismatch = audit.rule_report(
      STATUS_DTYPE_MISMATCH, False, "dtype mismatch"
  )
  ref_dts = {m[1] for m in ref_meta}
  cand_dts = {m[1] for m in cand_meta}
  if _discrete_leaf(ref_dts | cand_dts):
    if len(ref_dts | cand_dts) != 1:
      return dtype_mismatch
    read, pairs = audit.read, audit.pairs
    if all(
        np.array_equal(read(pairs[s_i][1], sl), read(pairs[s_i][0], sl))
        for s_i, sl in d_tiles
    ):
      return audit.rule_report(STATUS_DISCRETE_EXACT, True)
    return audit.rule_report(
        STATUS_DISCRETE_MISMATCH, False, "discrete mismatch"
    )
  if len(ref_dts) != 1 or len(cand_dts) != 1:
    return dtype_mismatch
  (ref_dt,), (cand_dt,) = ref_dts, cand_dts
  if (
      _eps_sq(ref_dt) is None
      or _eps_sq(cand_dt) is None
      or _is_complex(ref_dt) != _is_complex(cand_dt)
  ):
    return dtype_mismatch
  if oracle_meta is not None and any(
      _eps_sq(om[1]) is None or _is_complex(om[1]) != _is_complex(ref_dt)
      for om in oracle_meta
  ):
    return audit.rule_report(
        STATUS_DTYPE_MISMATCH, False, "oracle dtype mismatch"
    )
  return None


def _oracle_check(
    audit: _LeafAudit,
    tiles: Sequence[tuple[int, tuple[slice, ...]]],
    data_max: float,
    *,
    within_atol: bool = False,
) -> tuple[dict[str, float], list[str]]:
  """Runs the oracle rule. Returns (metrics, failed reasons).

  Args:
    audit: The leaf audit.
    tiles: Disjoint tiles of the leaf.
    data_max: max(|reference|, |candidate|) over finite components.
    within_atol: True when every |cand| is <= atol on a zero reference. If the
      oracle is zero too, the dB rule has no signal to grade. Then this flag
      decides the leaf instead of the -inf oracle_sqnr_db.

  Returns:
    The oracle metrics and the failure reasons.
  """
  if audit.oracle_pairs is None:
    return {}, []
  o_c, o_r, n_bad, oracle_zero = _oracle_sums(
      audit.pairs,
      audit.read,
      tiles,
      data_max,
      audit.oracle_pairs,
      audit.runner,
  )
  o_metrics = dict(
      oracle_sqnr_db=o_c,
      reference_oracle_sqnr_db=o_r,
      oracle_delta_db=o_c - o_r,
  )
  if n_bad:
    # The oracle cannot grade components that it does not cover, so the
    # leaf fails closed instead of skipping them.
    return o_metrics, [
        f"{audit.loc}: oracle_non_finite: {n_bad} components where the"
        " reference and the candidate are finite"
    ]
  if within_atol and oracle_zero:
    # Zero reference, zero oracle and |cand| <= atol: the allclose rule
    # already graded the leaf. A nonzero oracle still goes to the dB rule,
    # where the zero reference fails with reference_below_floor.
    return o_metrics, []
  return o_metrics, _oracle_reasons(
      o_c, o_r, audit.threshold_db, audit.config, audit.loc
  )


def _exact_report(
    audit: _LeafAudit,
    status: str,
    tiles: Sequence[tuple[int, tuple[slice, ...]]],
    data_max: float,
    **metrics: float,
) -> SqnrLeafReport:
  """Report for a candidate equal to the reference. The oracle still runs."""
  o_metrics, o_reasons = _oracle_check(audit, tiles, data_max)
  return audit.metric_report(status, {**o_metrics, **metrics}, o_reasons)


def _zero_reference_report(
    audit: _LeafAudit,
    scan: _LeafScan,
    d_tiles: Sequence[tuple[int, tuple[slice, ...]]],
    is_complex: bool,
    atol: float | None,
) -> SqnrLeafReport:
  """Allclose rule for a leaf whose finite reference values are all zero.

  Zero signal has no dB ratio, so every |cand| must be <= atol, where |.| is
  the modulus on complex leaves.

  Args:
    audit: The leaf audit.
    scan: The first-pass result. scan.ref_max is 0.
    d_tiles: Disjoint tiles of the leaf.
    is_complex: Leaf complexness.
    atol: Absolute tolerance, or None.

  Returns:
    The report.
  """
  if scan.cand_max == 0.0:
    return _exact_report(audit, STATUS_EXACT, d_tiles, 0.0)
  cand_abs = scan.cand_max
  if is_complex:
    cand_abs = 0.0
    for s_i, sl in d_tiles:
      cand_c = as_real(audit.read(audit.pairs[s_i][1], sl))
      cand_abs = max(cand_abs, sqnr_stats.complex_modulus_max_tile(cand_c))
  within_atol = (
      atol is not None
      and math.isfinite(atol)
      and atol >= 0.0
      and cand_abs <= atol
  )
  if not within_atol:
    return audit.rule_report(
        STATUS_ZERO_SIGNAL, False, "nonzero error on zero reference"
    )
  # The oracle still runs. Only a zero oracle lets atol decide the leaf.
  o_metrics, o_reasons = _oracle_check(
      audit, d_tiles, scan.cand_max, within_atol=True
  )
  return audit.metric_report(STATUS_ZERO_SIGNAL, o_metrics, o_reasons)


def _measured_report(audit: _LeafAudit, ctx: _LeafContext) -> SqnrLeafReport:
  """Core metrics, the global or oracle rule, and the strict checks."""
  config, loc = audit.config, audit.loc
  metrics = _core_metrics(ctx)
  reasons: list[str] = []
  if audit.oracle_pairs is None:
    if ctx.sqnr_db < audit.threshold_db:
      reasons.append(
          f"{loc}: sqnr_db {_fmt2(ctx.sqnr_db)} < {_fmt2(audit.threshold_db)}"
      )
  else:
    o_metrics, o_reasons = _oracle_check(
        audit, ctx.disjoint_tiles, max(ctx.ref_max, ctx.cand_max)
    )
    metrics.update(o_metrics)
    reasons.extend(o_reasons)
  if config.strict:
    if config.gate_math == GATE_MATH_SIX_GATE_V1:
      outcome = _six_gate_v1_checks(ctx, config, loc)
    else:
      outcome = _derived_checks(ctx, config, loc)
    metrics.update(outcome.metrics)
    reasons.extend(outcome.reasons)
  return audit.metric_report(STATUS_OK, metrics, reasons)


def _global_shape(x: Any) -> tuple[int, ...] | None:
  """Returns the shape of x, or None for a value without one."""
  try:
    return tuple(int(d) for d in np.shape(x))
  except (TypeError, ValueError):
    return None


def _align_shards(
    device: Any,
    x: Any,
    boxes: Sequence[sqnr_stats.Box],
    shape: tuple[int, ...],
) -> list[Any] | None:
  """Returns one operand of x per box, or None when x has another layout.

  x matches when its unique shards have exactly these boxes. An x that is one
  whole array (a host array, or an array on one device) matches any layout:
  each box becomes a `sqnr_stats.TileSource` that cuts it.

  Args:
    device: The device backend module.
    x: A host array or an array of the backend, with the leaf shape.
    boxes: The shard boxes of the leaf.
    shape: The global shape of the leaf.
  """
  shards = dict(device.unique_shards(x))
  if len(shards) == len(boxes) and set(shards) == set(boxes):
    return [shards[b] for b in boxes]
  full = tuple((0, d) for d in shape)
  if len(shards) != 1 or full not in shards:
    return None
  whole = shards[full]
  return [
      whole if b == full else sqnr_stats.TileSource(whole, box=b) for b in boxes
  ]


def _shard_boxes(
    device: Any, ref: Any, cand: Any, shape: tuple[int, ...]
) -> list[sqnr_stats.Box]:
  """Returns the shard boxes of a (reference, candidate) entry.

  A whole reference takes the shard layout of the candidate. A reference with
  one partial shard keeps its own box.

  Args:
    device: The device backend module.
    ref: The reference entry.
    cand: The candidate entry.
    shape: The global shape of the entry.
  """
  boxes = [b for b, _ in device.unique_shards(ref)]
  if not boxes or boxes == [tuple((0, d) for d in shape)]:
    boxes = [b for b, _ in device.unique_shards(cand)] or boxes
  return boxes


def _device_layout(
    device: Any,
    pairs: Sequence[tuple[Any, Any]],
    input_views: Sequence[Sequence[Any]],
    oracle_pairs: Sequence[Any] | None,
) -> tuple[list[tuple[Any, Any]], list[list[Any]], list[Any] | None] | str:
  """Splits the arrays of a leaf into shards, for a device backend.

  Each (reference, candidate) entry of `pairs` can be a global array of the
  backend, sharded over devices. It becomes one pair per unique shard
  (`unique_shards`: replicated shards count once), on the device of the
  shard. The candidate, the oracle and each input view entry follow the
  shards of the reference (or of the candidate, when only the candidate is
  sharded). An input view entry with another shape or another layout drops
  the view. No data moves between devices to build the shards.

  Args:
    device: The device backend module.
    pairs: The (reference, candidate) entries of `audit_leaf`.
    input_views: The input views of `audit_leaf`, one array per entry.
    oracle_pairs: The oracle per entry, or None.

  Returns:
    (pairs, input_views, oracle_pairs) per shard, or the failure reason when
    the shapes or the shard layouts do not match.
  """
  if oracle_pairs is not None and len(oracle_pairs) != len(pairs):
    return "oracle shape mismatch"
  out_pairs: list[tuple[Any, Any]] = []
  layouts = []
  for ref, cand in pairs:
    shape = _global_shape(ref)
    if shape is None or shape != _global_shape(cand):
      return "shape mismatch"
    boxes = _shard_boxes(device, ref, cand, shape)
    refs = _align_shards(device, ref, boxes, shape)
    cands = _align_shards(device, cand, boxes, shape)
    if refs is None or cands is None:
      return "shard mismatch"
    out_pairs.extend(zip(refs, cands))
    layouts.append((boxes, shape))
  out_oracle = None
  if oracle_pairs is not None:
    out_oracle = []
    for oracle, (boxes, shape) in zip(oracle_pairs, layouts):
      if _global_shape(oracle) != shape:
        return "oracle shape mismatch"
      parts = _align_shards(device, oracle, boxes, shape)
      if parts is None:
        return "oracle shard mismatch"
      out_oracle.extend(parts)
  out_views = []
  for view in input_views:
    arrs = list(view)
    if len(arrs) != len(layouts):
      continue
    parts = []
    for x, (boxes, shape) in zip(arrs, layouts):
      aligned = None
      if _global_shape(x) == shape:
        aligned = _align_shards(device, x, boxes, shape)
      if aligned is None:
        break
      parts.extend(aligned)
    else:
      out_views.append(parts)
  return out_pairs, out_views, out_oracle


def _device_energy(
    device: Any,
    pairs: Sequence[tuple[Any, Any]],
    input_energy: Sequence[Any],
) -> tuple[list[Any] | None, str]:
  """Splits the input energy of a leaf into the shards of `_device_layout`.

  Each entry follows the shards of its (reference, candidate) entry, by the
  rule of the oracle in `_device_layout`.

  Args:
    device: The device backend module.
    pairs: The (reference, candidate) entries of `audit_leaf`.
    input_energy: The input energy per entry.

  Returns:
    (the input energy per shard, ""), or (None, the reason) when an entry has
    another shape or another shard layout.
  """
  reason = "input_energy does not match the shard layout; it is not used"
  if len(input_energy) != len(pairs):
    return None, reason
  out = []
  for (ref, cand), x in zip(pairs, input_energy):
    shape = _global_shape(ref)
    if shape is None or _global_shape(x) != shape:
      return None, reason
    aligned = _align_shards(
        device, x, _shard_boxes(device, ref, cand, shape), shape
    )
    if aligned is None:
      return None, reason
    out.extend(aligned)
  return out, ""


def _checked_input_energy(
    input_energy: Sequence[Any] | None,
    energy_error: str,
    shapes: Sequence[tuple[int, ...]],
    read: Callable[[Any, tuple[slice, ...]], np.ndarray],
    loc: str,
) -> tuple[Sequence[Any] | None, str]:
  """Returns the input energy that `audit_leaf` uses, and a warning.

  Args:
    input_energy: The input energy per shard, or None.
    energy_error: Why `_device_energy` dropped the energy, or "".
    shapes: The shard shapes of the leaf.
    read: The accessor.
    loc: Leaf name for messages.

  Returns:
    (input_energy, "") when it fits the shards or is None. Else (None, the
    warning for the report).
  """
  if energy_error:
    return None, f"{loc}: {energy_error}"
  if input_energy is None:
    return None, ""
  metas = _per_shard_meta(list(input_energy), shapes, read)
  if metas is None or any(
      not _numeric_dtype(dt) or _is_complex(dt) or np.dtype(dt) == np.bool_
      for _, dt in metas
  ):
    return None, (
        f"{loc}: input_energy needs one real array per shard with the shard"
        " shape; it is not used"
    )
  return input_energy, ""


def audit_leaf(
    pairs: Sequence[tuple[Any, Any]],
    *,
    config: SqnrConfig | None = None,
    precision: PrecisionSpec | None = None,
    input_views: Sequence[Sequence[Any]] = (),
    oracle_pairs: Sequence[Any] | None = None,
    atol: float | None = None,
    path: str = "",
    read: Callable[[Any, tuple[slice, ...]], np.ndarray] = default_read,
    input_energy: Sequence[Any] | None = None,
) -> SqnrLeafReport:
  """Audits one output leaf, given as (reference, candidate) shards.

  The leaf rules run in this order: shape mismatch, discrete dtypes (exact
  match required), float dtypes, empty leaf, non-finite mask match, oracle
  non-finite match (with an oracle, each NaN or Inf of the outputs needs the
  same value in the oracle), no finite elements, zero reference (allclose rule
  with `atol`), exact match. Then the global SQNR rule (or the oracle rule)
  and, in strict mode, the check family of `config.gate_math` run.

  Args:
    pairs: One (reference, candidate) pair per shard. Shapes must match per
      pair. Shards of one leaf are disjoint and share the leaf dtypes. With the
      default `read`, an entry can also be a global JAX array, sharded over
      devices or not. Each unique shard (replicas count once) is then audited on
      its own device, one tile at a time, and only small partial sums go to the
      host. Entries whose shapes or shard layouts differ give
      STATUS_SHAPE_MISMATCH.
    config: Policy. None uses SqnrConfig().
    precision: Rounding sources for an AUTO threshold. None infers the output
      dtype from the reference.
    input_views: Optional input arrays for the input-delta check. Each entry is
      one view, given as one array per shard, with the shard shapes. Views of
      another shape, dtype or complexness are skipped. For a single-shard leaf,
      the transpose of a square view is added here. With JAX arrays, a view
      entry can be a global array with the leaf shape: one with the shard layout
      of the leaf, or one whole array, which is cut per shard.
    oracle_pairs: Optional oracle array per shard, same shapes as `pairs`. With
      JAX arrays, the same layout rule as for input views applies.
    atol: Absolute tolerance for an all-zero reference.
    path: Leaf name for messages.
    read: Accessor `read(x, slices) -> np.ndarray`. Every array access goes
      through it, so callers can keep data on a device and copy one tile at a
      time. `slices` is () for the whole array. With the default, the arrays
      pick the backend (`sqnr_stats.leaf_backend`): JAX or PyTorch arrays use
      the read of their backend module when that module is available.
    input_energy: Optional energy of the summed input terms of each output
      element, one array per shard with the shard shape (or, with JAX arrays, a
      global array with the layout rule of `oracle_pairs`). For a matmul out[m,
      n] = sum_k a[m, k] b[k, n], it is sum_k a[m, k]**2 b[k, n]**2, for example
      `contraction_energy("mk,kn->mn", a, b)`. The derived checks then scale the
      honest error of each element by this energy in place of the estimate from
      the reference values, so an output that is small by cancellation is graded
      at the scale of its terms. It changes only gate_math GATE_MATH_DERIVED in
      strict mode. An entry that does not fit the shards is not used, and the
      report gets a warning.

  Returns:
    The report.
  """
  config = config or SqnrConfig()
  runner = None
  layout_error = ""
  energy_error = ""
  whole_leaf = True
  if read is default_read:
    device = _device_backend(
        itertools.chain(
            itertools.chain.from_iterable(pairs),
            itertools.chain.from_iterable(input_views),
            oracle_pairs or (),
            input_energy or (),
        )
    )
    if device is not None:
      read = device.read
      layout = _device_layout(device, pairs, input_views, oracle_pairs)
      if isinstance(layout, str):
        layout_error = layout
      else:
        if input_energy is not None:
          input_energy, energy_error = _device_energy(
              device, pairs, input_energy
          )
        # The shards of this process can be a part of the leaf: a raw local
        # shard or a boxed `sqnr_stats.TileSource` has a smaller shape.
        whole_leaf = [_global_shape(r) for r, _ in layout[0]] == [
            _global_shape(r) for r, _ in pairs
        ]
        pairs, input_views, oracle_pairs = layout
        runner = sqnr_stats.DeviceRunner(device)
  read = _reader(read)
  ref_meta = [_shape_dtype(r, read) for r, _ in pairs]
  cand_meta = [_shape_dtype(c, read) for _, c in pairs]
  audit = _new_leaf_audit(
      pairs,
      read,
      oracle_pairs,
      config,
      precision,
      ref_meta[0][1] if pairs else None,
      path,
      discrete_leaf=_discrete_leaf([m[1] for m in ref_meta + cand_meta]),
      runner=runner,
  )
  if layout_error:
    return audit.rule_report(STATUS_SHAPE_MISMATCH, False, layout_error)
  if not pairs:
    return audit.rule_report(STATUS_NO_FINITE_ELEMENTS, True)
  oracle_meta = (
      None
      if oracle_pairs is None
      else [_shape_dtype(o, read) for o in oracle_pairs]
  )
  if rep := _shape_report(audit, ref_meta, cand_meta, oracle_meta):
    return rep
  shapes = [m[0] for m in ref_meta]
  d_tiles, _ = _leaf_tiles(shapes, config.block_size)
  if rep := _dtype_report(audit, ref_meta, cand_meta, oracle_meta, d_tiles):
    return rep
  if sum(math.prod(s) for s in shapes) == 0:
    return audit.rule_report(STATUS_NO_FINITE_ELEMENTS, True)
  input_energy, msg = _checked_input_energy(
      input_energy, energy_error, shapes, read, audit.loc
  )
  if msg:
    audit = dataclasses.replace(audit, warnings=audit.warnings + (msg,))
  scan = _scan_leaf(pairs, read, d_tiles, runner)
  if scan is None:
    return audit.rule_report(
        STATUS_NON_FINITE_MISMATCH, False, "non finite mask"
    )
  if oracle_pairs is not None and scan.n_non_finite:
    # Runs before the no-finite pass: outputs that are all NaN or Inf where
    # the oracle is finite must not pass.
    if n_bad := _oracle_non_finite_mismatches(
        pairs, read, d_tiles, oracle_pairs, runner
    ):
      return audit.rule_report(
          STATUS_NON_FINITE_MISMATCH,
          False,
          f"oracle_non_finite_mismatch: {n_bad} components where the"
          " reference and the candidate are non-finite and the oracle is"
          " finite or of another kind",
      )
  if scan.n_finite == 0:
    return audit.rule_report(STATUS_NO_FINITE_ELEMENTS, True)
  if scan.ref_max == 0.0:
    return _zero_reference_report(
        audit, scan, d_tiles, _is_complex(ref_meta[0][1]), atol
    )
  ctx = _build_context(
      pairs,
      read,
      input_views,
      audit.threshold_db,
      audit.precision,
      block_size=config.block_size,
      scan=scan,
      runner=runner,
      whole_leaf=whole_leaf,
      local_floor_db=audit.local_floor_db,
      input_energy=input_energy,
  )
  if ctx.max_abs_err == 0.0:
    exact_metrics: dict[str, float] = {}
    if config.strict and config.gate_math == GATE_MATH_SIX_GATE_V1:
      exact_metrics["peak_error_rms_ratio"] = 0.0
    return _exact_report(
        audit,
        STATUS_EXACT,
        d_tiles,
        max(scan.ref_max, scan.cand_max),
        **exact_metrics,
    )
  return _measured_report(audit, ctx)


def merge_reports(
    reports: Iterable[SqnrLeafReport | Mapping[str, Any]],
) -> dict[str, Any]:
  """Merges leaf or sample reports into one worst-case summary dict.

  Args:
    reports: SqnrLeafReport objects or dicts with the same keys (the status
      under `sqnr_status`).

  Returns:
    A dict with `sqnr_status` (worst), `passed` (all), `failed_reasons` and
    `warnings` (concatenated), the minimum of each MIN_MERGED_KEYS metric and
    the maximum of each MAX_MERGED_KEYS metric (None when no report has a
    value).
  """
  rank = {s: i for i, s in enumerate(STATUS_ORDER)}
  worst: str | None = None
  ok = True
  reasons: list[str] = []
  warnings: list[str] = []
  out: dict[str, Any] = {k: None for k in MIN_MERGED_KEYS + MAX_MERGED_KEYS}
  for r in reports:
    d = r.to_dict() if isinstance(r, SqnrLeafReport) else r
    ok = ok and bool(d.get("passed", False))
    reasons.extend(str(x) for x in d.get("failed_reasons") or ())
    warnings.extend(str(x) for x in d.get("warnings") or ())
    st = str(d.get("sqnr_status", STATUS_ERROR))
    if worst is None or rank.get(st, len(rank)) > rank.get(worst, len(rank)):
      worst = st
    for k in MIN_MERGED_KEYS + MAX_MERGED_KEYS:
      v = d.get(k)
      if isinstance(v, (int, float)) and math.isfinite(v):
        pick = min if k in MIN_MERGED_KEYS else max
        out[k] = float(v) if out[k] is None else pick(out[k], float(v))
  out.update(
      sqnr_status=worst or STATUS_EXACT,
      passed=ok,
      failed_reasons=reasons,
      warnings=warnings,
  )
  return out
