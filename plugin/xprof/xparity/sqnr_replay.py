"""Runs the parity gates again on dumped kernel outputs.

A benchmark harness can dump the inputs, the reference outputs and the outputs
under test of a kernel (see `dump_format`). This tool reads such a dump and
runs every gate on each output leaf, so that the gates can be compared on real
kernels and not only on the synthetic cases of `sqnr_head_to_head`:

  derived: `sqnr.SqnrConfig()`, the derived checks with the AUTO floor.
  six_gate_v1: `sqnr.SqnrConfig.six_gate_v1()`, fixed constants at 45 dB.
  six_gate_v1_scaled: `sqnr.SqnrConfig.six_gate_v1_scaled(atol=atol)`.
  ulp: The largest ULP distance, measured in the reference dtype, against the
    recommended contract of that dtype (`ulp.get_contract`). Non-finite
    values must match.
  allclose: max(|c - y| / (atol + rtol |y|)) <= 1 with the tolerances of the
    harness (`ulp.tolerance_ratio`). Integer and bool leaves must match
    exactly. Not run when the dump has no tolerances.

The SQNR gates get the PrecisionSpec of the reference and candidate dtypes and
the dumped inputs as input views, the same as a harness that audits its
outputs with `sqnr.audit_leaf`.

Usage:
  sqnr_replay --dump_dir=<dir> [--json_out=<file>]

The tool prints one table row per (kernel, model): how many leaves pass each
gate, the lowest SQNR and the largest ULP distance. Then it lists each failed
gate of each leaf with its reasons. --json_out writes the same data, and each
leaf result, as JSON.
"""

from collections.abc import Iterable, Sequence
import json
import math
from typing import Any

from absl import app
from absl import flags
import ml_dtypes
import numpy as np

from xprof.xparity import dump_format
from xprof.xparity import sqnr
from xprof.xparity import ulp

GATE_DERIVED = "derived"
GATE_SIX_GATE_V1 = "six_gate_v1"
GATE_SIX_GATE_V1_SCALED = "six_gate_v1_scaled"
GATE_ULP = "ulp"
GATE_ALLCLOSE = "allclose"
SQNR_GATES = (GATE_DERIVED, GATE_SIX_GATE_V1, GATE_SIX_GATE_V1_SCALED)
GATES = SQNR_GATES + (GATE_ULP, GATE_ALLCLOSE)

# SqnrLeafReport metrics that each SQNR gate result keeps.
_SQNR_KEYS = (
    "sqnr_status",
    "threshold_db",
    "threshold_source",
    "sqnr_db",
    "min_block_sqnr_db",
    "min_ac_snr_db",
    "min_delta_sqnr_db",
    "peak_error_rms_ratio",
)


def _sqnr_configs(atol: float | None) -> list[tuple[str, sqnr.SqnrConfig]]:
  return [
      (GATE_DERIVED, sqnr.SqnrConfig()),
      (GATE_SIX_GATE_V1, sqnr.SqnrConfig.six_gate_v1()),
      (GATE_SIX_GATE_V1_SCALED, sqnr.SqnrConfig.six_gate_v1_scaled(atol=atol)),
  ]


def _is_float_dtype(dt: np.dtype) -> bool:
  """Returns whether dt is a NumPy or ml_dtypes float or complex dtype."""
  if dt.kind in "fc":
    return True
  try:
    ml_dtypes.finfo(dt)
    return True
  except (TypeError, ValueError):
    return False


def _is_view_dtype(dt: np.dtype, size: int) -> bool:
  """Returns whether an input of this dtype can be a passthrough view."""
  if _is_float_dtype(dt):
    return True
  return size > 1 and (dt == np.bool_ or ulp.is_integer_array(np.empty(0, dt)))


def _input_views(
    inputs: Sequence[np.ndarray], shape: tuple[int, ...], is_cplx: bool
) -> list[list[np.ndarray]]:
  """Returns the input views of a leaf, the same rule as a JAX harness.

  An input of the leaf shape is a view as it is. An input with the element
  count of the leaf and another shape is a view swapped on its two minor axes
  when that gives the leaf shape, and reshaped otherwise.

  Args:
    inputs: The dumped inputs.
    shape: The leaf shape.
    is_cplx: Whether the reference leaf is complex.
  """
  n = math.prod(shape)
  views = []
  for x in inputs:
    if (
        bool(np.iscomplexobj(x)) != is_cplx
        or x.size != n
        or not _is_view_dtype(x.dtype, x.size)
    ):
      continue
    if x.shape == shape:
      views.append([x])
      continue
    swapped = np.swapaxes(x, -2, -1) if x.ndim >= 2 else None
    if swapped is not None and swapped.shape == shape:
      views.append([swapped])
    reshaped = x.reshape(shape)
    if (
        swapped is None
        or swapped.shape != shape
        or not np.array_equal(reshaped, swapped)
    ):
      views.append([reshaped])
  return views


def _real_parts(x: np.ndarray) -> np.ndarray:
  """Returns a flat array, with the real and imaginary parts of a complex x."""
  flat = x.reshape(-1)
  if np.iscomplexobj(flat):
    return np.concatenate([flat.real, flat.imag])
  return flat


def _kind(dt: np.dtype) -> str:
  """Returns "bool", "int", "float" (also complex) or "other"."""
  if dt == np.bool_:
    return "bool"
  if ulp.is_integer_array(np.empty(0, dt)):
    return "int"
  if _is_float_dtype(dt):
    return "float"
  return "other"


def _exact_ints(x: np.ndarray) -> np.ndarray:
  """Returns a discrete array as a NumPy bool or integer array."""
  # ml_dtypes sub-byte integers fit in int64 exactly.
  return x if x.dtype.kind in "biu" else x.astype(np.int64)


def _discrete_mismatches(ref: np.ndarray, cand: np.ndarray) -> int:
  """Returns how many values of two discrete arrays differ, exactly."""
  r, c = _exact_ints(ref), _exact_ints(cand)
  if r.dtype == c.dtype:
    return int(np.count_nonzero(r != c))
  # Mixed widths or signedness: the exact uint64 integer distance.
  dist = ulp.compute_ulp_distance(c, r, ulp.resolve_canonical_dtype(r.dtype))
  return int(np.count_nonzero(dist))


def _mismatch(ref: np.ndarray, cand: np.ndarray) -> dict[str, Any] | None:
  """Returns a failed gate result if the two leaves cannot be compared."""
  if ref.shape != cand.shape:
    return {
        "passed": False,
        "status": "shape_mismatch",
        "failed_reasons": [f"shape {cand.shape} vs {ref.shape}"],
    }
  if "other" in (_kind(ref.dtype), _kind(cand.dtype)):
    # Strings, dates and objects: a float cast could parse text as numbers.
    return {
        "passed": False,
        "status": "unsupported_dtype",
        "failed_reasons": [f"dtype {cand.dtype} vs {ref.dtype} is not numeric"],
    }
  if bool(np.iscomplexobj(ref)) != bool(np.iscomplexobj(cand)) or (
      _kind(ref.dtype) != _kind(cand.dtype)
  ):
    return {
        "passed": False,
        "status": "dtype_mismatch",
        "failed_reasons": [f"dtype {cand.dtype} vs {ref.dtype}"],
    }
  return None


def _ulp_gate(ref: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
  """Returns the ULP verdict of one leaf, measured in the reference dtype.

  The candidate is not cast to the reference dtype first: a cast could wrap,
  truncate or overflow a wrong value into a right one. `compute_ulp_distance`
  measures mixed widths itself.

  Args:
    ref: The reference leaf.
    cand: The candidate leaf.
  """
  if mismatch := _mismatch(ref, cand):
    return mismatch
  r, c = _real_parts(ref), _real_parts(cand)
  dtype_str = ulp.resolve_canonical_dtype(r.dtype)
  # ulp.py lists no contract for the sub-byte integer types. Every discrete
  # leaf must match exactly.
  discrete = _kind(r.dtype) != "float"
  contract = 0 if discrete else ulp.get_contract(dtype_str)[0]
  non_finite_mismatches = 0
  out_of_range = 0
  scale = None
  if not discrete:
    r64, c64 = r.astype(np.float64), c.astype(np.float64)
    finite = np.isfinite(r64) & np.isfinite(c64)
    same = (r64 == c64) | (np.isnan(r64) & np.isnan(c64))
    non_finite_mismatches = int(np.count_nonzero(~finite & ~same))
    if c.dtype != r.dtype:
      # `compute_ulp_distance` casts a wider candidate to the reference dtype,
      # which would turn a finite value out of its range into inf, NaN or the
      # saturated maximum. Such a value fails on its own.
      over = finite & (np.abs(c64) > float(ulp.get_finfo(r.dtype).max))
      out_of_range = int(np.count_nonzero(over))
      finite &= ~over
    scale = ulp.reference_scale(r)
    r, c = r[finite], c[finite]
  dist = ulp.compute_ulp_distance(c, r, dtype_str, scale=scale)
  max_ulp = int(dist.max()) if dist.size else 0
  reasons = []
  if max_ulp > contract:
    reasons.append(f"max_ulp {max_ulp} > contract {contract}")
  if non_finite_mismatches:
    reasons.append(f"{non_finite_mismatches} non-finite mismatches")
  if out_of_range:
    reasons.append(
        f"{out_of_range} finite values out of the {ref.dtype.name} range"
    )
  return {
      "passed": not reasons,
      "status": "ok",
      "max_ulp": max_ulp,
      "contract_ulp": contract,
      "non_finite_mismatches": non_finite_mismatches,
      "out_of_range": out_of_range,
      "failed_reasons": reasons,
  }


def _allclose_gate(
    ref: np.ndarray,
    cand: np.ndarray,
    atol: float | None,
    rtol: float | None,
) -> dict[str, Any]:
  """Returns the allclose verdict of a leaf (None without tolerances)."""
  if atol is None or rtol is None:
    return {"passed": None, "status": "no_tolerances"}
  if mismatch := _mismatch(ref, cand):
    return mismatch
  r, c = _real_parts(ref), _real_parts(cand)
  if _kind(r.dtype) != "float":
    # A float64 cast can round two different large integers to one value, and
    # a tolerance can hide a wrong integer or bool. Discrete leaves must match.
    diff = _discrete_mismatches(r, c)
    return {
        "passed": not diff,
        "status": "ok",
        "tolerance_ratio": None,
        "mismatches": diff,
        "failed_reasons": (
            [f"{diff} of {r.size} discrete values differ"] if diff else []
        ),
    }
  ratio = ulp.tolerance_ratio(c, r, atol, rtol)
  # A NaN ratio fails too, because NaN <= 1.0 is False.
  reasons = [] if ratio <= 1.0 else [f"tolerance_ratio {ratio:.3g} > 1"]
  return {
      "passed": not reasons,
      "status": "ok",
      "tolerance_ratio": ratio if math.isfinite(ratio) else None,
      "failed_reasons": reasons,
  }


def replay_leaf(
    leaf: dump_format.Leaf,
    inputs: Sequence[np.ndarray] = (),
    atol: float | None = None,
    rtol: float | None = None,
) -> dict[str, Any]:
  """Runs every gate on one leaf.

  Args:
    leaf: The leaf.
    inputs: The inputs of the record, for the input-delta checks.
    atol: The absolute tolerance of the harness, or None.
    rtol: The relative tolerance of the harness, or None.

  Returns:
    A JSON-safe dict: path, dtype, candidate_dtype, shape, and gates (one dict
    per name in GATES, each with `passed`).
  """
  ref, cand = leaf.reference, leaf.candidate
  result: dict[str, Any] = {
      "path": leaf.path,
      "dtype": ref.dtype.name,
      "candidate_dtype": cand.dtype.name,
      "shape": list(ref.shape),
  }
  try:
    precision = sqnr.precision_from_dtypes(ref.dtype, cand.dtype)
  except TypeError:
    precision = None
  views = _input_views(inputs, ref.shape, bool(np.iscomplexobj(ref)))
  gates: dict[str, Any] = {}
  for name, config in _sqnr_configs(atol):
    try:
      rep = sqnr.audit_leaf(
          [(ref, cand)],
          config=config,
          precision=precision,
          input_views=views,
          atol=atol,
          path=leaf.path,
      ).to_dict()
    # One leaf that the audit cannot measure must not stop the replay of the
    # other leaves, so it gets a failed result with the error.
    except Exception as e:  # pylint: disable=broad-exception-caught
      gates[name] = {
          "passed": False,
          "sqnr_status": sqnr.STATUS_ERROR,
          "failed_reasons": [f"{type(e).__name__}: {e}"],
      }
      continue
    gates[name] = {"passed": bool(rep["passed"])}
    gates[name].update({k: rep.get(k) for k in _SQNR_KEYS})
    gates[name]["failed_reasons"] = rep["failed_reasons"]
  try:
    gates[GATE_ULP] = _ulp_gate(ref, cand)
  # A dtype without a ULP layout raises. The SQNR gates still count.
  except (TypeError, ValueError, KeyError) as e:
    gates[GATE_ULP] = {
        "passed": False,
        "status": "error",
        "failed_reasons": [f"{type(e).__name__}: {e}"],
    }
  try:
    gates[GATE_ALLCLOSE] = _allclose_gate(ref, cand, atol, rtol)
  # A dtype that the tolerance check cannot cast raises. The other gates count.
  except (TypeError, ValueError) as e:
    gates[GATE_ALLCLOSE] = {
        "passed": False,
        "status": "error",
        "failed_reasons": [f"{type(e).__name__}: {e}"],
    }
  result["gates"] = gates
  return result


def _finite(value: float | None) -> bool:
  return value is not None and math.isfinite(value)


def replay(records: Iterable[dump_format.Record]) -> dict[str, Any]:
  """Runs every gate on every leaf of the records.

  The records are read once, in order, so `dump_format.iter_records` keeps
  only one record in memory at a time.

  Args:
    records: The records, from `dump_format.iter_records` or `load_records`.

  Returns:
    A JSON-safe summary:
      records: How many records there were.
      gates: GATES.
      kernels: One entry per (kernel, model), in first-seen order: kernel,
        model, leaves, and per gate the counts passed, failed and not_run, the
        lowest SQNR (min_sqnr_db, from the derived gate) and the largest ULP
        distance (max_ulp).
      leaves: Each leaf result of `replay_leaf`, with kernel, model, sample
        and record.
      skipped: Each skip message of each record, with its record name.
  """
  leaves = []
  skipped = []
  num_records = 0
  for rec in records:
    num_records += 1
    skipped.extend(f"{rec.name}: {msg}" for msg in rec.skipped)
    for leaf in rec.leaves:
      row = replay_leaf(leaf, rec.inputs, rec.atol, rec.rtol)
      row.update(
          kernel=rec.kernel, model=rec.model, sample=rec.sample, record=rec.name
      )
      leaves.append(row)
  kernels: dict[tuple[str, str], dict[str, Any]] = {}
  for row in leaves:
    entry = kernels.setdefault(
        (row["kernel"], row["model"]),
        {
            "kernel": row["kernel"],
            "model": row["model"],
            "leaves": 0,
            **{g: {"passed": 0, "failed": 0, "not_run": 0} for g in GATES},
            "min_sqnr_db": None,
            "max_ulp": None,
        },
    )
    entry["leaves"] += 1
    for g in GATES:
      verdict = row["gates"][g]["passed"]
      key = "not_run" if verdict is None else "passed" if verdict else "failed"
      entry[g][key] += 1
    # One pass: the lowest SQNR (derived gate) and largest ULP distance so far.
    sqnr_db = row["gates"][GATE_DERIVED].get("sqnr_db")
    if _finite(sqnr_db) and (
        entry["min_sqnr_db"] is None or sqnr_db < entry["min_sqnr_db"]
    ):
      entry["min_sqnr_db"] = sqnr_db
    max_ulp = row["gates"][GATE_ULP].get("max_ulp")
    if _finite(max_ulp) and (
        entry["max_ulp"] is None or max_ulp > entry["max_ulp"]
    ):
      entry["max_ulp"] = max_ulp
  return {
      "records": num_records,
      "gates": list(GATES),
      "kernels": list(kernels.values()),
      "leaves": leaves,
      "skipped": skipped,
  }


def _json_safe(value: Any) -> Any:
  """Returns the value with each non-finite float replaced by None."""
  if isinstance(value, float) and not math.isfinite(value):
    return None
  if isinstance(value, dict):
    return {k: _json_safe(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_json_safe(v) for v in value]
  return value


def _fmt(value: float | None, digits: int = 1) -> str:
  return "-" if value is None else f"{value:.{digits}f}"


def format_table(summary: dict[str, Any]) -> str:
  """Returns the summary as a text table and a list of failed gates."""
  header = ["kernel", "model", "leaves", *GATES, "min_sqnr_db", "max_ulp"]
  rows = [header]
  for entry in summary["kernels"]:
    cells = [entry["kernel"], entry["model"], str(entry["leaves"])]
    for g in GATES:
      run = entry[g]["passed"] + entry[g]["failed"]
      cells.append(f"{entry[g]['passed']}/{run}" if run else "-")
    cells.append(_fmt(entry["min_sqnr_db"]))
    # An int, not a float: ULP distances go up to 2**63 - 1.
    max_ulp = entry["max_ulp"]
    cells.append("-" if max_ulp is None else str(max_ulp))
    rows.append(cells)
  widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
  lines = [
      "  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows
  ]
  failed = []
  for row in summary["leaves"]:
    for g in GATES:
      gate = row["gates"][g]
      if gate["passed"] is not None and not gate["passed"]:
        reasons = "; ".join(gate.get("failed_reasons") or ()) or gate.get(
            "status", ""
        )
        failed.append(
            f"  {row['kernel']} {row['model']} sample {row['sample']}"
            f" {row['path'] or 'output'} {g}: {reasons}"
        )
  if failed:
    lines += ["", "Failed gates:", *failed]
  if summary["skipped"]:
    lines += ["", "Skipped by the harness:"]
    lines += [f"  {msg}" for msg in summary["skipped"]]
  return "\n".join(lines)


_DUMP_DIR = flags.DEFINE_string(
    "dump_dir", "", "Directory of a dump in the dump_format layout."
)
_JSON_OUT = flags.DEFINE_string(
    "json_out", "", "Optional path for the summary and leaf results as JSON."
)


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Too many positional arguments: {argv[1:]}")
  if not _DUMP_DIR.value:
    raise app.UsageError("--dump_dir is required.")
  summary = replay(dump_format.iter_records(_DUMP_DIR.value))
  print(format_table(summary))
  if _JSON_OUT.value:
    with open(_JSON_OUT.value, "w") as f:
      # Strict JSON: other tools reject Infinity and NaN.
      json.dump(
          _json_safe(summary), f, indent=1, sort_keys=True, allow_nan=False
      )


if __name__ == "__main__":
  app.run(main)
