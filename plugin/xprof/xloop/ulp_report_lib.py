# Copyright 2026 The XProf Authors. All Rights Reserved.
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
"""Reports how far a candidate's outputs are from the reference, in ULPs.

By default the report is for information only. It does not decide whether an
output is correct: the item's `atol` and `rtol` do that (see `compare_lib`). A
ULP (unit in the last place) count shows how close a passing output is, and
how far off a failing one is, in the units of the output's own dtype. A run
that picks the ulp check enforces the report (`enforce_verdicts`): then it
measures every element, and a sample over its limit is a mismatch.

Each output leaf is measured in its reference's dtype, against the ULP
contract that xparity gives for that dtype. Integer leaves, the sub-byte ones
included, have a contract of 0. NaN and infinity have no useful ULP distance,
so they are counted instead and left out of the distances. A finite candidate
value that is out of the range of the reference dtype counts as a non-finite
mismatch.

Leaves are copied once and measured in blocks of about a million elements.
A report-only run measures at most `_MAX_ELEMENTS` elements per report: a
larger leaf is measured on a strided sample of its elements. An enforced run
measures every element.

This module needs only NumPy and the xparity `ulp` module. It does not import
JAX: the caller gives it host arrays.
"""

from __future__ import annotations

import collections
import collections.abc
import logging
import math
from typing import Any

import ml_dtypes
import numpy as np

from xprof.xloop import compare_lib
from xprof.xparity import ulp

_Sequence = collections.abc.Sequence

logger = logging.getLogger(__name__)

# Report status values.
STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_NOT_MEASURED = "not_measured"
STATUS_ERROR = "error"

# Leaf status values.
LEAF_OK = "ok"
LEAF_SHAPE_MISMATCH = "shape_mismatch"
LEAF_DTYPE_MISMATCH = "dtype_mismatch"
LEAF_UNSUPPORTED_DTYPE = "unsupported_dtype"
LEAF_SKIPPED = "skipped"
LEAF_ERROR = "error"

# Leaves are measured in blocks of at most this many elements, so that the
# temporaries of the distances stay bounded.
_BLOCK_ELEMENTS = 1 << 20

# At most this many elements are measured for one report. What is left is
# shared out evenly over the leaves still to measure. A leaf larger than its
# share is measured on a strided sample of its elements, so that no leaf is
# left out however large the outputs are. The caller draws where the stride
# starts, after the code under test has run, so that code cannot know which
# elements are measured.
_MAX_ELEMENTS = 1 << 24

# Spreads the stride start of one leaf from the seed, the sample and the leaf.
_START_MIX = 0x9E3779B1

# ULP distances below this count are kept exactly in the median histogram.
# Larger ones go into one bucket per power of two, so the histogram has a
# fixed size whatever the size of the outputs.
_EXACT_ULP_LIMIT = 1024
_EXACT_ULP_BITS = 10  # log2(_EXACT_ULP_LIMIT).
_LOG2_BUCKETS = 64

# The named histogram of the report, as in the earlier engine: upper edges of
# the buckets, and their names. The last bucket holds the rest.
_NAMED_BUCKET_EDGES = np.array([0, 1, 2, 4, 8, 16, 256], dtype=np.int64)
_NAMED_BUCKETS = ("0", "1", "2", "3-4", "5-8", "9-16", "17-256", ">256")

# The largest distance. Larger distances, such as between float64 values of
# opposite signs near the top of the range, saturate here.
_MAX_DISTANCE = np.iinfo(np.int64).max

# Counts of NaN and infinite elements, summed from the leaves into the report.
_NON_FINITE_KEYS = (
    "nan_count",
    "inf_count",
    "reference_nan_count",
    "reference_inf_count",
    "non_finite_mismatch_count",
)

# How many unmeasured leaves or samples the report names in `detail`.
_MAX_DETAILS = 5


def not_measured(detail: str) -> dict[str, Any]:
  """Returns a report for outputs that cannot be compared at all.

  Args:
    detail: Why the outputs were not measured.
  """
  return {"status": STATUS_NOT_MEASURED, "detail": detail}


# The prefixes of the reasons of an enforced report. A failure of the check is
# a wrong output. A measurement error is a failure of the check itself.
CHECK_FAILED = "ULP check failed"
MEASUREMENT_ERROR = "ULP measurement error"


def _leaf_failure(
    record: collections.abc.Mapping[str, Any],
    max_ulp: int | None,
    sampled: bool = False,
) -> str:
  """Returns why one leaf fails the enforced ULP check, or "".

  Args:
    record: A leaf record of `compare_outputs`.
    max_ulp: The limit for float leaves, or None for the leaf's contract.
      Integer leaves always have a limit of 0.
    sampled: Whether the report declares a sampled check (`compare_outputs` with
      `max_elements`): then a leaf measured on a strided sample passes the
      measurement test. A leaf with no measured element still fails.
  """
  status = record.get("status")
  leaf = record.get("leaf")
  if status == LEAF_UNSUPPORTED_DTYPE and record.get("dtype") is None:
    # A PRNG key. `compare_lib` compares keys exactly.
    return ""
  if status in (LEAF_SHAPE_MISMATCH, LEAF_DTYPE_MISMATCH):
    return f"{CHECK_FAILED}: leaf {leaf}: {record.get('detail', status)}"
  if status != LEAF_OK:
    return (
        f"{MEASUREMENT_ERROR}: leaf {leaf}: {status}"
        f" ({record.get('detail', '')})"
    )
  if record.get("elements_measured") != record.get("elements") and not (
      sampled
      and record.get("sample_stride")
      and record.get("elements_measured")
  ):
    return f"{MEASUREMENT_ERROR}: leaf {leaf}: not every element was measured"
  if record.get("non_finite_mismatch_count"):
    return (
        f"{CHECK_FAILED}: leaf {leaf}:"
        f" {record['non_finite_mismatch_count']} elements have NaN or"
        " infinity in other places than the reference"
    )
  contract = int(record.get("contract_ulp") or 0)
  is_float = record.get("kind") == "float"
  limit = max_ulp if max_ulp is not None and is_float else contract
  distance = int(record.get("max_ulp") or 0)
  if distance <= limit:
    return ""
  where = ""
  if record.get("worst_index") is not None:
    where = (
        f" at index {record['worst_index']}: reference"
        f" {record.get('worst_reference_value')} vs output"
        f" {record.get('worst_output_value')}"
    )
  rule = "limit" if max_ulp is not None and is_float else "contract"
  return (
      f"{CHECK_FAILED}: leaf {leaf} ({record.get('dtype')}): max distance"
      f" {distance} ULP > {rule} {limit} ULP{where}"
  )


def enforce_verdicts(
    report: collections.abc.Mapping[str, Any],
    num_samples: int,
    max_ulp: int | None = None,
) -> list[str]:
  """Returns, per sample, why the enforced report fails it, or "".

  A sample fails when one of its leaves is over its limit, has NaN or
  infinity in other places than the reference, or has another shape or kind
  of dtype (`CHECK_FAILED`), or when a leaf could not be measured in full
  (`MEASUREMENT_ERROR`). PRNG keys have no ULP distance and are left to the
  exact checks. A report that declares a sampled check (`"sampled": True`,
  from `compare_outputs` with `max_elements`) checks only the measured
  elements of a leaf that was measured on a strided sample.

  Args:
    report: A `compare_outputs` report, measured with `full=True` or with
      `max_elements`.
    num_samples: The number of samples that the report should cover.
    max_ulp: The limit for float leaves, or None for xparity's contract of each
      leaf's dtype.

  Returns:
    One entry per sample. A report without one entry per expected sample
    fails every sample with a measurement error.
  """
  per_sample: Any = report.get("per_sample")
  if not isinstance(per_sample, list) or len(per_sample) != num_samples:
    detail = report.get("detail") or report.get("status") or "no report"
    return [f"{MEASUREMENT_ERROR}: no ULP report per sample: {detail}"] * (
        num_samples
    )
  failures = []
  sampled = bool(report.get("sampled"))
  for sample in per_sample:
    if (
        not isinstance(sample, collections.abc.Mapping)
        or sample.get("status") != STATUS_OK
    ):
      detail = (
          sample.get("detail")
          if isinstance(sample, collections.abc.Mapping)
          else sample
      )
      failures.append(f"{MEASUREMENT_ERROR}: {detail}")
      continue
    reasons = [
        reason
        for reason in (
            _leaf_failure(record, max_ulp, sampled)
            for record in sample.get("leaves") or ()
        )
        if reason
    ]
    # A measurement error outranks a failure, so that the sample counts as
    # one that could not be checked.
    reasons.sort(key=lambda reason: not is_measurement_error(reason))
    failures.append(reasons[0] if reasons else "")
  return failures


def is_measurement_error(failure: str) -> bool:
  """Returns whether an `enforce_verdicts` reason is a measurement error."""
  return failure.startswith(MEASUREMENT_ERROR)


def mark_enforced(
    report: dict[str, Any],
    failures: _Sequence[str],
    max_ulp: int | None,
    limit_source: str,
) -> None:
  """Records in an enforced report its limit and whether it passed.

  Args:
    report: The report, changed in place.
    failures: What `enforce_verdicts` returned for it.
    max_ulp: The limit for float leaves, or None for the contracts.
    limit_source: Where the limit came from, e.g. "contract" or "flag".
  """
  report["enforced"] = True
  report["limit_source"] = limit_source
  if max_ulp is not None:
    report["max_ulp_limit"] = max_ulp
  report["passed"] = bool(failures) and not any(failures)


def _is_sub_byte_integer(dtype: np.dtype) -> bool:
  """Whether `dtype` is an ml_dtypes integer such as int4."""
  if dtype.kind != "V":
    return False
  try:
    ml_dtypes.iinfo(dtype)
  except ValueError:
    return False
  return True


def _kind(dtype: np.dtype) -> str | None:
  """Returns "float", "int" or "bool", or None if it cannot be measured."""
  canonical = ulp.resolve_canonical_dtype(dtype)
  if canonical == "bool":
    return "bool"
  if canonical in ulp.INTEGER_DTYPES or _is_sub_byte_integer(dtype):
    return "int"
  # These are the floating-point dtypes that have a ULP bit layout.
  if canonical in ulp.DTYPE_TOLERANCES:
    return "float"
  return None


def _int_sign_magnitude(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Returns whether each integer is negative, and its magnitude in uint64."""
  if _is_sub_byte_integer(x.dtype):
    x = x.astype(np.int16)
  if np.issubdtype(x.dtype, np.unsignedinteger):
    return np.zeros(x.shape, dtype=bool), x.astype(np.uint64)
  x = x.astype(np.int64)
  negative = x < 0
  # |x| - 1 = -(x + 1) cannot overflow, even for the smallest int64.
  below = (-(np.where(negative, x, -1) + 1)).astype(np.uint64)
  magnitude = np.where(negative, below + np.uint64(1), x.astype(np.uint64))
  return negative, magnitude


def _sign_magnitude_distance(
    a_negative: np.ndarray,
    a_magnitude: np.ndarray,
    b_negative: np.ndarray,
    b_magnitude: np.ndarray,
) -> np.ndarray:
  """Returns the distance of two sign-magnitude values, saturated, in int64.

  Args:
    a_negative: The signs of the first values.
    a_magnitude: Their magnitudes, in uint64.
    b_negative: The signs of the second values.
    b_magnitude: Their magnitudes, in uint64.
  """
  with np.errstate(over="ignore"):
    difference = np.where(
        a_magnitude >= b_magnitude,
        a_magnitude - b_magnitude,
        b_magnitude - a_magnitude,
    )
    total = a_magnitude + b_magnitude
  # The sum wrapped past 2**64 - 1 when it is smaller than an operand.
  total = np.where(total < a_magnitude, np.iinfo(np.uint64).max, total)
  distance = np.where(a_negative == b_negative, difference, total)
  return np.minimum(distance, np.uint64(_MAX_DISTANCE)).astype(np.int64)


def _float64_sign_magnitude(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Returns the sign and the magnitude bits of float64 values."""
  bits = x.astype(np.float64).view(np.uint64)
  negative = (bits >> np.uint64(63)) != 0
  return negative, bits & np.uint64(0x7FFFFFFFFFFFFFFF)


def _block_distance(
    candidate: np.ndarray,
    reference: np.ndarray,
    kind: str,
    dtype_name: str,
    scale: float | None,
) -> np.ndarray:
  """Returns the elementwise ULP distance of one block, in int64.

  Args:
    candidate: Candidate values.
    reference: Reference values of the same shape.
    kind: What `_kind` returns for the reference dtype.
    dtype_name: The canonical name of the reference dtype.
    scale: The magnitude that near-zero errors are measured against, for the
      whole leaf.
  """
  if kind == "bool":
    return (candidate != reference).astype(np.int64)
  if kind == "int":
    return _sign_magnitude_distance(
        *_int_sign_magnitude(candidate), *_int_sign_magnitude(reference)
    )
  distance = np.asarray(
      ulp.compute_ulp_distance(candidate, reference, dtype_name, scale=scale),
      dtype=np.int64,
  )
  if dtype_name == "float64":
    # xparity takes the difference of two signed int64 indices, which wraps
    # for values of opposite signs whose magnitudes add up past 2**63 - 1.
    # Such values are never near zero, so their raw distance stands.
    exact = _sign_magnitude_distance(
        *_float64_sign_magnitude(candidate),
        *_float64_sign_magnitude(reference),
    )
    wrapped = exact == _MAX_DISTANCE
    if np.any(wrapped):
      distance = np.where(wrapped, exact, distance)
  return distance


def _value(value: Any, kind: str) -> float | int | bool:
  """Returns one element for the report: exact for integers, else a float."""
  value = np.asarray(value)
  if kind == "float":
    return float(value.astype(np.float64))
  if kind == "bool":
    return bool(value)
  if _is_sub_byte_integer(value.dtype):
    value = value.astype(np.int16)
  return int(value.item())


def _distance_histogram(distances: np.ndarray) -> np.ndarray:
  """Counts ULP distances in a fixed number of buckets.

  Args:
    distances: Non-negative integer distances.

  Returns:
    `_EXACT_ULP_LIMIT + _LOG2_BUCKETS` counts. Bucket `d` counts the distance
    `d` for `d < _EXACT_ULP_LIMIT`. Bucket `_EXACT_ULP_LIMIT + k` counts the
    distances in `[2**k, 2**(k + 1))` for `k >= _EXACT_ULP_BITS`.
  """
  histogram = np.zeros(_EXACT_ULP_LIMIT + _LOG2_BUCKETS, dtype=np.int64)
  distances = np.asarray(distances, dtype=np.int64).reshape(-1)
  small = distances[distances < _EXACT_ULP_LIMIT]
  histogram[:_EXACT_ULP_LIMIT] = np.bincount(small, minlength=_EXACT_ULP_LIMIT)[
      :_EXACT_ULP_LIMIT
  ]
  large = distances[distances >= _EXACT_ULP_LIMIT].astype(np.uint64)
  if large.size:
    # Integer comparisons give the exponent of the highest set bit exactly,
    # which float64 `log2` does not near 2**53 and 2**63.
    at_least = [
        int(np.count_nonzero(large >= np.uint64(1 << k)))
        for k in range(_EXACT_ULP_BITS, _LOG2_BUCKETS)
    ] + [0]
    for k in range(_EXACT_ULP_BITS, _LOG2_BUCKETS):
      index = k - _EXACT_ULP_BITS
      histogram[_EXACT_ULP_LIMIT + k] = at_least[index] - at_least[index + 1]
  return histogram


def _bucket_value(bucket: int) -> float:
  """The distance that a histogram bucket stands for: exact or its low edge."""
  if bucket < _EXACT_ULP_LIMIT:
    return float(bucket)
  return float(2 ** (bucket - _EXACT_ULP_LIMIT))


def _histogram_median(histogram: np.ndarray) -> float | None:
  """The median of the distances in `histogram`, as `np.median` defines it.

  Args:
    histogram: Counts from `_distance_histogram`, summed over leaves.

  Returns:
    The median: exact when it is below `_EXACT_ULP_LIMIT`, else the low edge
    of its power-of-two bucket. None when the histogram is empty.
  """
  total = int(histogram.sum())
  if not total:
    return None
  cumulative = np.cumsum(histogram)
  # The 0-based ranks of the middle element, or of the two middle elements.
  low_rank, high_rank = (total - 1) // 2, total // 2
  low = int(np.searchsorted(cumulative, low_rank, side="right"))
  high = int(np.searchsorted(cumulative, high_rank, side="right"))
  return (_bucket_value(low) + _bucket_value(high)) / 2.0


def _named_histogram(distances: np.ndarray) -> np.ndarray:
  """Counts distances in the `_NAMED_BUCKETS`."""
  return np.bincount(
      np.searchsorted(_NAMED_BUCKET_EDGES, distances, side="left"),
      minlength=len(_NAMED_BUCKETS),
  ).astype(np.int64)


def _finite_or_none(value: float) -> float | None:
  """Returns `value`, or None if it is not finite, which JSON cannot hold."""
  return value if math.isfinite(value) else None


def _scalar_tolerances(atol: Any, rtol: Any) -> tuple[float, float] | None:
  """Returns float `(atol, rtol)` for the tolerance ratio, or None.

  Only scalar tolerances give a ratio: leaves are measured in flat blocks.

  Args:
    atol: The absolute tolerance of the verdict, or None.
    rtol: The relative tolerance of the verdict, or None.
  """
  if atol is None or rtol is None or np.ndim(atol) or np.ndim(rtol):
    return None
  return float(atol), float(rtol)


def _leaf_array(leaf: Any) -> np.ndarray | None:
  """Returns a leaf as a host array, or None for typed PRNG keys."""
  if isinstance(leaf, compare_lib.HostKeys):
    return None
  return np.asarray(leaf)


def _leaf_elements(leaf: Any) -> int:
  """Returns the number of elements of a leaf, keys included."""
  data = leaf.data if isinstance(leaf, compare_lib.HostKeys) else leaf
  return int(math.prod(np.shape(data)))


def _measure_leaf(
    candidate: Any,
    reference: Any,
    share: int,
    tolerances: tuple[float, float] | None,
    sample_start: int = 0,
) -> dict[str, Any]:
  """Measures one output leaf against its reference leaf.

  Args:
    candidate: Candidate leaf, a host array or `compare_lib.HostKeys`.
    reference: Reference leaf, the same.
    share: The most elements to measure. A larger leaf is measured on every
      `ceil(elements / share)`-th element.
    tolerances: Scalar `(atol, rtol)` for the tolerance ratio, or None.
    sample_start: Picks the first measured element of a sampled leaf, as
      `sample_start % stride`.

  Returns:
    A JSON-safe leaf record, see `compare_outputs`, plus private `_histogram`
    and `_named` histograms of the distances of the finite elements when the
    leaf was measured.
  """
  reference_array = _leaf_array(reference)
  candidate_array = _leaf_array(candidate)
  if reference_array is None or candidate_array is None:
    # A PRNG key has no ULP distance. `compare_lib` compares keys exactly.
    return {
        "status": LEAF_UNSUPPORTED_DTYPE,
        "detail": "PRNG keys have no ULP distance",
    }
  reference, candidate = reference_array, candidate_array
  reference_shape, reference_dtype = reference.shape, reference.dtype
  candidate_shape, candidate_dtype = candidate.shape, candidate.dtype
  dtype_name = ulp.resolve_canonical_dtype(reference_dtype)
  record: dict[str, Any] = {
      "dtype": dtype_name,
      "output_dtype": ulp.resolve_canonical_dtype(candidate_dtype),
      "elements": int(math.prod(reference_shape)),
  }
  if candidate_shape != reference_shape:
    record["status"] = LEAF_SHAPE_MISMATCH
    record["detail"] = f"{candidate_shape} vs {reference_shape}"
    return record
  kind = _kind(reference_dtype)
  candidate_kind = _kind(candidate_dtype)
  if kind is None or candidate_kind is None:
    record["status"] = LEAF_UNSUPPORTED_DTYPE
    record["detail"] = (
        f"cannot measure {record['output_dtype']} against {dtype_name} in ULPs"
    )
    return record
  if kind != candidate_kind:
    record["status"] = LEAF_DTYPE_MISMATCH
    record["detail"] = f"{candidate_kind} output vs {kind} reference"
    return record
  contract_ulp = 0 if kind != "float" else ulp.get_contract(dtype_name)[0]
  record["contract_ulp"] = contract_ulp
  record["kind"] = kind
  if share < 1:
    record["status"] = LEAF_SKIPPED
    record["detail"] = "no elements left in the budget"
    return record
  stride = max(1, -(-record["elements"] // share))
  start = sample_start % stride
  flat_candidate = candidate.reshape(-1)[start::stride]
  flat_reference = reference.reshape(-1)[start::stride]
  record["elements_measured"] = int(flat_reference.size)
  if stride > 1:
    record["sample_stride"] = stride
    record["sample_start"] = start
  with np.errstate(over="ignore", invalid="ignore"):
    record.update(
        _measure_blocks(
            flat_candidate,
            flat_reference,
            kind,
            dtype_name,
            contract_ulp,
            tolerances,
        )
    )
  if "worst_flat_index" in record:
    flat_index = start + stride * record.pop("worst_flat_index")
    record["worst_index"] = [
        int(i) for i in np.unravel_index(flat_index, reference_shape)
    ]
  record["status"] = LEAF_OK
  record["measured_on"] = "host"
  return record


def _measure_blocks(
    candidate: np.ndarray,
    reference: np.ndarray,
    kind: str,
    dtype_name: str,
    contract_ulp: int,
    tolerances: tuple[float, float] | None,
) -> dict[str, Any]:
  """Measures a flat leaf block by block; see `_measure_leaf`."""
  same_dtype = candidate.dtype == reference.dtype
  scale = None
  if kind == "float":
    # Near zero is relative to the whole leaf, not to one block of it.
    scale = max(
        (
            ulp.reference_scale(reference[start : start + _BLOCK_ELEMENTS])
            for start in range(0, reference.size, _BLOCK_ELEMENTS)
        ),
        default=0.0,
    )
  fields: dict[str, Any] = dict.fromkeys(_NON_FINITE_KEYS, 0)
  fields.update(
      max_ulp=0,
      mismatch_count=0,
      over_contract_count=0,
      # Bit patterns of different dtypes are never identical.
      bit_mismatch_count=0 if same_dtype else int(candidate.size),
  )
  histogram = np.zeros(_EXACT_ULP_LIMIT + _LOG2_BUCKETS, dtype=np.int64)
  named = np.zeros(len(_NAMED_BUCKETS), dtype=np.int64)
  tolerance_ratio = 0.0
  worst_flat_index = None
  for start in range(0, reference.size, _BLOCK_ELEMENTS):
    stop = start + _BLOCK_ELEMENTS
    ref_block = reference[start:stop]
    out_block = candidate[start:stop]
    distance = _block_distance(out_block, ref_block, kind, dtype_name, scale)
    if same_dtype:
      fields["bit_mismatch_count"] += int(
          np.count_nonzero(ulp.bitwise_mismatch_mask(out_block, ref_block))
      )
    if tolerances is not None:
      atol, rtol = tolerances
      tolerance_ratio = max(
          tolerance_ratio,
          ulp.tolerance_ratio(out_block, ref_block, atol, rtol),
      )
    if kind == "float":
      finite = _count_non_finite(out_block, ref_block, same_dtype, fields)
      distance[~finite] = 0
      measured = distance[finite]
    else:
      measured = distance
    fields["mismatch_count"] += int(np.count_nonzero(measured))
    fields["over_contract_count"] += int(
        np.count_nonzero(measured > contract_ulp)
    )
    histogram += _distance_histogram(measured)
    named += _named_histogram(measured)
    if distance.size:
      block_argmax = int(np.argmax(distance))
      block_max = int(distance[block_argmax])
      if block_max > fields["max_ulp"]:
        fields["max_ulp"] = block_max
        worst_flat_index = start + block_argmax
  fields["_histogram"] = histogram
  fields["_named"] = named
  if tolerances is not None:
    fields["tolerance_ratio"] = _finite_or_none(tolerance_ratio)
  if worst_flat_index is not None:
    fields["worst_flat_index"] = worst_flat_index
    fields["worst_reference_value"] = _value(reference[worst_flat_index], kind)
    fields["worst_output_value"] = _value(candidate[worst_flat_index], kind)
  return fields


def _count_non_finite(
    candidate: np.ndarray,
    reference: np.ndarray,
    same_dtype: bool,
    fields: dict[str, Any],
) -> np.ndarray:
  """Counts the NaN and infinite elements of one float block.

  Each array is checked in its own dtype. A finite candidate value that
  narrows to NaN or infinity in the reference dtype has no meaningful
  distance, and is a non-finite mismatch whatever the reference holds.

  Args:
    candidate: Candidate block.
    reference: Reference block.
    same_dtype: Whether the two blocks have the same dtype.
    fields: Receives the counts, added to the keys of `_NON_FINITE_KEYS`.

  Returns:
    Where both values are finite in the reference dtype.
  """
  candidate_nan, candidate_inf = np.isnan(candidate), np.isinf(candidate)
  reference_nan, reference_inf = np.isnan(reference), np.isinf(reference)
  out_of_range = np.zeros(reference.shape, dtype=bool)
  if not same_dtype:
    narrowed = candidate.astype(reference.dtype)
    out_of_range = ~(candidate_nan | candidate_inf) & ~np.isfinite(narrowed)
  non_finite = (
      candidate_nan
      | candidate_inf
      | reference_nan
      | reference_inf
      | out_of_range
  )
  same = (candidate_nan & reference_nan) | (
      candidate_inf
      & reference_inf
      & (np.signbit(candidate) == np.signbit(reference))
  )
  fields["nan_count"] += int(np.count_nonzero(candidate_nan))
  fields["inf_count"] += int(np.count_nonzero(candidate_inf))
  fields["reference_nan_count"] += int(np.count_nonzero(reference_nan))
  fields["reference_inf_count"] += int(np.count_nonzero(reference_inf))
  fields["non_finite_mismatch_count"] += int(
      np.count_nonzero(non_finite & ~same)
  )
  return ~non_finite


def _contract_ratio(record: dict[str, Any]) -> float:
  """How far a measured leaf is over its contract: `max_ulp / contract_ulp`.

  Args:
    record: A measured leaf record.

  Returns:
    The ratio. Infinite for a non-finite mismatch, or for a distance above a
    contract of 0.
  """
  if record["non_finite_mismatch_count"]:
    return math.inf
  if not record["contract_ulp"]:
    return math.inf if record["max_ulp"] else 0.0
  return record["max_ulp"] / record["contract_ulp"]


def compare_outputs(
    reference_samples: _Sequence[_Sequence[Any]],
    candidate_samples: _Sequence[_Sequence[Any]],
    atol: Any = None,
    rtol: Any = None,
    sample_seed: int = 0,
    full: bool = False,
    max_elements: int | None = None,
) -> dict[str, Any]:
  """Reports the ULP distance of a candidate's outputs from the reference.

  Never raises: a failure is reported with status "error".

  Args:
    reference_samples: Per sample, the flattened output leaves of the reference,
      as host arrays.
    candidate_samples: The same for the candidate, in the same order.
    atol: The absolute tolerance that the verdict used, or None. Scalar `atol`
      and `rtol` enable the tolerance ratio fields.
    rtol: The relative tolerance that the verdict used, or None.
    sample_seed: Picks where the stride of each sampled leaf starts. The engine
      draws it at random after the code under test has run.
    full: Measure every element of every leaf, with no element budget, as the
      enforced ULP check does.
    max_elements: Without `full`, the element budget of a declared sampled check
      (`--sampled_check_elements`) in place of the default budget. Every leaf
      gets at least one element, so that no leaf is skipped, and the report has
      "sampled": True and "sampled_check_elements". None uses the default budget
      and declares no sampled check.

  Returns:
    A JSON-safe report with these keys:
      status: "ok" if every leaf was measured, in full or on a strided
        sample, "partial" if only some were, "not_measured" if none were, or
        "error".
      detail: Why samples or leaves were not measured, or why the report
        failed. Each distinct reason once, with how many gave it.
      samples, samples_total: Number of samples.
      samples_measured: Samples with at least one measured leaf.
      leaves_total, leaves_measured: Leaves over all samples.
      truncated: Whether the element budget left a leaf unmeasured.
      leaves_sampled: Measured leaves that were measured on a strided sample
        of their elements, because they were larger than their share of the
        element budget.
      elements, elements_measured: Elements measured, over all leaves.
      elements_total: Elements in the measured leaves, sampled or not.
      max_ulp: Largest distance over the finite elements of measured leaves.
      median_ulp: Median distance over the same elements, from a histogram
        of fixed size: exact below 1024 ULPs, else the low edge of the
        power-of-two bucket that holds it. None when no finite element was
        measured.
      histogram: Counts of the same distances in named buckets: "0", "1",
        "2", "3-4", "5-8", "9-16", "17-256" and ">256".
      within_contract: No measured element is over its leaf's contract and no
        NaN or infinity differs. None when nothing was measured, or when a
        sample or leaf could not be measured for a reason other than the
        element budget.
      bit_identical: Every leaf was measured in full and matches bit for
        bit. None when every measured element matches but a leaf was
        sampled.
      contract_ulp, dtype: The contract and the reference dtype of the worst
        leaf: the one furthest over its contract, as `max_ulp /
        contract_ulp`, then with the largest `max_ulp`.
      worst_max_ulp: The largest distance of the worst leaf.
      worst_sample, worst_leaf, worst_index: Where `worst_max_ulp` occurs.
        Absent when it is 0.
      worst_reference_value, worst_output_value: The values there.
      max_tolerance_ratio: Only with scalar `atol` and `rtol`: the largest
        `|output - reference| / (atol + rtol * |reference|)` of a measured
        leaf. None when it is unbounded.
      dtype_mismatch_count: Paired leaves whose candidate dtype differs from
        the reference dtype. Float leaves are still measured, in the
        reference dtype.
      nan_count, inf_count: NaN and infinite elements in the candidate.
      reference_nan_count, reference_inf_count: The same in the reference.
      non_finite_mismatch_count: Elements where the candidate and the
        reference do not have the same NaN or infinity, or where a finite
        candidate value is out of the range of the reference dtype.
      measured_on: "host".
      per_sample: Per sample, `{"status": "ok", "leaves": [...]}` with one
        record per leaf, or `{"status": "error", "detail": ...}`. A leaf
        record has "status" ("ok", "shape_mismatch", "dtype_mismatch",
        "unsupported_dtype", "skipped" or "error"), "dtype", "output_dtype",
        "elements" and, when measured, "elements_measured", "max_ulp",
        "mismatch_count", "bit_mismatch_count", "over_contract_count", the
        non-finite counts, "histogram", "contract_ulp" and the worst element.
        A sampled leaf also has "sample_stride" and "sample_start".
      sampled, sampled_check_elements: Only with `max_elements`: True, and the
        budget.
  """
  try:
    return _compare_outputs(
        reference_samples,
        candidate_samples,
        _scalar_tolerances(atol, rtol),
        sample_seed,
        full,
        max_elements,
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    logger.exception("ULP report failed")
    return {"status": STATUS_ERROR, "detail": f"{type(e).__name__}: {e}"}


def _summarize_details(details: _Sequence[str]) -> str:
  """Returns each distinct reason once, with its count, most common first."""
  counts = collections.Counter(details)
  parts = [
      f"{count}x {reason}" if count > 1 else reason
      for reason, count in counts.most_common(_MAX_DETAILS)
  ]
  more = len(counts) - _MAX_DETAILS
  return "; ".join(parts) + (f"; and {more} more" if more > 0 else "")


def _compare_outputs(
    reference_samples: _Sequence[_Sequence[Any]],
    candidate_samples: _Sequence[_Sequence[Any]],
    tolerances: tuple[float, float] | None,
    sample_seed: int = 0,
    full: bool = False,
    max_elements: int | None = None,
) -> dict[str, Any]:
  """Implements `compare_outputs`, which handles any exception."""
  if len(reference_samples) != len(candidate_samples):
    return not_measured(
        f"{len(candidate_samples)} candidate samples vs"
        f" {len(reference_samples)} reference samples"
    )
  if not reference_samples:
    return not_measured("no samples")

  report: dict[str, Any] = {
      "samples": len(reference_samples),
      "samples_total": len(reference_samples),
      "samples_measured": 0,
      "leaves_total": 0,
      "leaves_measured": 0,
      "leaves_sampled": 0,
      "elements": 0,
      "elements_measured": 0,
      "elements_total": 0,
      "dtype_mismatch_count": 0,
      "measured_on": "host",
  }
  report.update(dict.fromkeys(_NON_FINITE_KEYS, 0))
  remaining = _MAX_ELEMENTS
  sampled = False
  if not full and max_elements is not None:
    sampled = True
    remaining = max_elements
    report["sampled"] = True
    report["sampled_check_elements"] = max_elements
  histogram = np.zeros(_EXACT_ULP_LIMIT + _LOG2_BUCKETS, dtype=np.int64)
  named = np.zeros(len(_NAMED_BUCKETS), dtype=np.int64)
  details: list[str] = []
  per_sample: list[dict[str, Any]] = []
  measured: list[tuple[int, int, dict[str, Any]]] = []
  incomplete = False
  skipped = False
  leaves_left = sum(
      len(reference_leaves)
      for reference_leaves, candidate_leaves in zip(
          reference_samples, candidate_samples
      )
      if len(reference_leaves) == len(candidate_leaves)
  )

  for sample, (reference_leaves, candidate_leaves) in enumerate(
      zip(reference_samples, candidate_samples)
  ):
    if len(reference_leaves) != len(candidate_leaves):
      detail = (
          f"{len(candidate_leaves)} candidate leaves vs"
          f" {len(reference_leaves)} reference leaves"
      )
      per_sample.append({"status": STATUS_ERROR, "detail": detail})
      details.append(f"sample {detail}")
      incomplete = True
      continue
    leaves: list[dict[str, Any]] = []
    for leaf, (reference, candidate) in enumerate(
        zip(reference_leaves, candidate_leaves)
    ):
      report["leaves_total"] += 1
      # Each leaf gets an even share of what is left, at least one element.
      # A full report gives each leaf all of its elements, and a sampled
      # check never runs out: it measures at least one element of each leaf.
      if full:
        share = max(_leaf_elements(reference), 1)
      elif sampled:
        share = max(remaining // leaves_left, 1)
      else:
        share = max(remaining // leaves_left, 1) if remaining else 0
      leaves_left -= 1
      start = (sample_seed + _START_MIX * (sample * 65537 + leaf)) & 0xFFFFFFFF
      try:
        record: dict[str, Any] = _measure_leaf(
            candidate, reference, share, tolerances, start
        )
      except Exception as e:  # pylint: disable=broad-exception-caught
        logger.exception("Failed to measure an output leaf in ULPs")
        record = {"status": LEAF_ERROR, "detail": f"{type(e).__name__}: {e}"}
      record["leaf"] = leaf
      if record.get("dtype") and record.get("status") != LEAF_SHAPE_MISMATCH:
        if record["dtype"] != record.get("output_dtype"):
          report["dtype_mismatch_count"] += 1
      if record["status"] != LEAF_OK:
        if record["status"] == LEAF_SKIPPED:
          skipped = True
        else:
          incomplete = True
        details.append(f"{record['status']} ({record.get('detail', '')})")
        leaves.append(record)
        continue
      remaining -= record["elements_measured"]
      if record.get("sample_stride"):
        report["leaves_sampled"] += 1
      histogram += record.pop("_histogram")
      leaf_named = record.pop("_named")
      named += leaf_named
      record["histogram"] = dict(zip(_NAMED_BUCKETS, leaf_named.tolist()))
      report["leaves_measured"] += 1
      report["elements"] += record["elements_measured"]
      report["elements_measured"] += record["elements_measured"]
      report["elements_total"] += record["elements"]
      for name in _NON_FINITE_KEYS:
        report[name] += record[name]
      measured.append((sample, leaf, record))
      leaves.append(record)
    if any(record["status"] == LEAF_OK for record in leaves):
      report["samples_measured"] += 1
    per_sample.append({"status": STATUS_OK, "leaves": leaves})

  report["per_sample"] = per_sample
  report["truncated"] = skipped
  if sampled:
    # First, so that the summary of the details always keeps it.
    details.insert(
        0, f"sampled check: a budget of {max_elements} elements in all"
    )
  if report["leaves_sampled"]:
    details.append(
        f"{report['leaves_sampled']} of {report['leaves_measured']} measured"
        f" leaves on a strided sample: {report['elements_measured']} of"
        f" {report['elements_total']} elements"
    )
  if details:
    report["detail"] = _summarize_details(details)
  if not measured:
    report.update(
        status=STATUS_NOT_MEASURED,
        within_contract=None,
        bit_identical=None,
        max_ulp=None,
        median_ulp=None,
    )
    return report

  report["status"] = STATUS_PARTIAL if (incomplete or skipped) else STATUS_OK
  records = [record for _, _, record in measured]
  if incomplete:
    report["within_contract"] = None
  else:
    report["within_contract"] = all(
        not record["over_contract_count"]
        and not record["non_finite_mismatch_count"]
        for record in records
    )
  all_bits_match = all(not record["bit_mismatch_count"] for record in records)
  if all_bits_match and report["leaves_sampled"]:
    # The elements between the samples were not compared.
    report["bit_identical"] = None
  else:
    report["bit_identical"] = not (incomplete or skipped) and all_bits_match
  report["max_ulp"] = max(record["max_ulp"] for record in records)
  report["median_ulp"] = _histogram_median(histogram)
  report["histogram"] = dict(zip(_NAMED_BUCKETS, named.tolist()))
  if tolerances is not None:
    ratios = [record.get("tolerance_ratio") for record in records]
    bounded = [ratio for ratio in ratios if ratio is not None]
    report["max_tolerance_ratio"] = (
        max(bounded) if len(bounded) == len(ratios) else None
    )
  sample, leaf, worst = max(
      measured,
      key=lambda item: (_contract_ratio(item[2]), item[2]["max_ulp"]),
  )
  report["contract_ulp"] = worst["contract_ulp"]
  report["dtype"] = worst["dtype"]
  report["worst_max_ulp"] = worst["max_ulp"]
  if worst["max_ulp"] > 0:
    report["worst_sample"] = sample
    report["worst_leaf"] = leaf
    for name in (
        "worst_index",
        "worst_reference_value",
        "worst_output_value",
    ):
      report[name] = worst[name]
  return report
