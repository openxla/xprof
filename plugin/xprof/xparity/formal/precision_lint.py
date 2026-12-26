"""precision_lint: static precision rules on the jaxpr of a kernel.

The check walks the jaxpr of the kernel wrapper and every nested jaxpr, also
the bodies of `pallas_call`. It runs nothing.

The rules are relative to a reference. A rule hit is a FINDING only where the
kernel uses lower precision than its reference. A hit that the reference has
too is a note with severity WARNING, and notes do not change the verdict.
Without a reference, every hit is a note and the verdict is BOUNDED_PASS.

Rules:

  f32_dot_default_precision
      Each float `dot_general` gets an effective precision class: bf16_1pass,
      bf16_3pass or f32. An operand that holds 16-bit float values (a 16-bit
      operand, or a float32 lossless copy of one) is bf16_1pass whatever the
      precision entry, because any precision keeps it exact. A full float32
      operand gets the class of its precision entry: bf16_1pass (DEFAULT or
      unset), bf16_3pass (HIGH) or f32 (HIGHEST). On a TPU the MXU rounds a
      float32 operand at DEFAULT precision to bfloat16 and runs one pass,
      which gives about 2e-3 relative error. On a CPU the same jaxpr computes
      full float32, so only a static rule can see this before the kernel runs
      on a TPU. A kernel dot is a finding when its class is lower than the
      lowest class of the float dots of the reference (f32 if the reference
      has none). A kernel dot with a full float32 operand at DEFAULT precision
      that is not lower is a note. JAX folds `jax_default_matmul_precision`
      into the precision param at trace time, so a global setting active
      during the trace is respected. TPU targets only.

  low_precision_accumulation
      A sum that is carried from step to step (a value read from a ref and
      written back to it, or a loop carry) adds the result of a `dot_general`,
      and either the carried value is a 16-bit float or the `dot_general`
      returns a 16-bit float. Each step then rounds the partial sum or the
      partial product to 8 or 11 significant bits. A one-shot 16-bit
      `dot_general` that is not accumulated is not flagged: the MXU sums the
      whole contraction in float32 and rounds once at the end. A hit is a
      finding when the reference has no such carried sum and every
      `dot_general` and `reduce_sum` in the reference returns a float wider
      than 16 bits. Otherwise it is a note.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import dataclasses
import time
from typing import Any

import numpy as np

from xprof.xparity.formal import findings
from xprof.xparity.formal import jaxpr_util

CHECK = "precision_lint"

_LOW_FLOATS = frozenset({"bfloat16", "float16"})
# Ops between an accumulation `add` and the value it produces.
_ADD_PASS_THROUGH = frozenset({"convert_element_type", "reshape", "copy"})
# Ops whose 16-bit float outputs make the reference low precision.
_ACCUMULATING_OPS = frozenset({"dot_general", "reduce_sum"})

# Effective precision classes of a float32 dot_general operand on a TPU, from
# lowest to highest.
_BF16_1PASS = 0
_BF16_3PASS = 1
_F32 = 2
_CLASS_NAMES = ("bf16_1pass", "bf16_3pass", "f32")
_ONE_PASS_NAMES = frozenset({"DEFAULT", "BFLOAT16", "FASTEST"})
_THREE_PASS_NAMES = frozenset({"HIGH", "BFLOAT16_3X", "TENSORFLOAT32"})
_NO_REFERENCE = "no reference: absolute rule reported as notes"
_RELATIVE = (
    "relative rule: a finding only where the kernel uses lower precision than"
    " the reference"
)

# Ops that keep the identity of a value for the dataflow rules: casts, layout
# changes and scaling. `mul` and `div` let the rules see through
# `alpha * acc + dot(...)` and `dot(...) * scale`.
_PASS_THROUGH = frozenset({
    "convert_element_type",
    "reshape",
    "broadcast_in_dim",
    "transpose",
    "squeeze",
    "expand_dims",
    "copy",
    "copy_p",
    "mul",
    "div",
    "neg",
    "reduce_precision",
})
_MAX_DEPTH = 12
_REF_READS = frozenset({"get"})
_REF_WRITES = frozenset({"swap"})
_REF_ADDS = frozenset({"addupdate"})


def _dtype_name(atom: Any) -> str:
  dtype = getattr(atom.aval, "dtype", None)
  return "" if dtype is None else np.dtype(dtype).name


def _is_default_precision(entry: Any) -> bool:
  """True if one precision entry of a `dot_general` means the default."""
  return entry is None or getattr(entry, "name", None) == "DEFAULT"


def _precision_class(entry: Any) -> int:
  """Returns the precision class of one precision entry of a `dot_general`.

  Args:
    entry: A `Precision` value, a dot algorithm preset, a string, or None.

  Returns:
    `_BF16_1PASS`, `_BF16_3PASS` or `_F32`. Names that are not known are
    `_F32`, so they never make a kernel look less precise.
  """
  if entry is None:
    return _BF16_1PASS
  name = str(getattr(entry, "name", entry)).upper()
  if name in _ONE_PASS_NAMES:
    return _BF16_1PASS
  if name in _THREE_PASS_NAMES or "X3" in name or "TF32" in name:
    return _BF16_3PASS
  if name.startswith("BF16_BF16_"):
    return _BF16_1PASS
  return _F32


def _per_operand_precisions(precision: Any) -> tuple[Any, Any]:
  """Splits a `dot_general` precision param into (lhs, rhs) entries."""
  if isinstance(precision, (tuple, list)) and len(precision) == 2:
    return precision[0], precision[1]
  return precision, precision


class _Producers:
  """Maps each variable of one jaxpr to the equation that defines it."""

  def __init__(self, jaxpr: Any):
    """Initializes the map from the equations of `jaxpr`."""
    self._by_var: dict[Any, Any] = {}
    for eqn in jaxpr.eqns:
      for var in eqn.outvars:
        self._by_var[var] = eqn

  def get(self, atom: Any) -> Any | None:
    try:
      return self._by_var.get(atom)
    except TypeError:
      # Literals are not hashable, and no equation defines them.
      return None

  def sources(self, atom: Any, depth: int = 0) -> Iterable[Any]:
    """Yields the equations that feed `atom` through pass-through ops."""
    eqn = self.get(atom)
    if eqn is None or depth > _MAX_DEPTH:
      return
    yield eqn
    if eqn.primitive.name in _PASS_THROUGH:
      for invar in eqn.invars:
        yield from self.sources(invar, depth + 1)

  def from_dot(self, atom: Any) -> Any | None:
    """Returns the `dot_general` that feeds `atom`, or None."""
    for eqn in self.sources(atom):
      if eqn.primitive.name == "dot_general":
        return eqn
    return None

  def reads_ref(self, atom: Any, ref: Any) -> bool:
    """True if `atom` comes from a read of `ref`."""
    for eqn in self.sources(atom):
      if eqn.primitive.name in _REF_READS and eqn.invars[0] is ref:
        return True
    return False

  def accumulation_add(self, atom: Any) -> Any | None:
    """Returns the `add` equation that produced `atom`, through casts.

    Args:
      atom: A variable of the jaxpr.

    Returns:
      The `add` equation, or None if the first producer of `atom` that is not
      in `_ADD_PASS_THROUGH` is not an `add`, or if `atom` has no producer.
    """
    for eqn in self.sources(atom):
      if eqn.primitive.name == "add":
        return eqn
      if eqn.primitive.name not in _ADD_PASS_THROUGH:
        return None
    return None


# Ops that keep the values of their first operand exactly, for tracing a
# float32 dot operand back to a 16-bit source.
_LOSSLESS = frozenset({
    "convert_element_type",
    "reshape",
    "broadcast_in_dim",
    "transpose",
    "squeeze",
    "expand_dims",
    "copy",
    "copy_p",
    "slice",
    "dynamic_slice",
    "rev",
})


@dataclasses.dataclass(frozen=True)
class _FloatDot:
  """A `dot_general` with float operands.

  Attributes:
    site: Where the equation is.
    precision_class: The lowest effective class over its float operands.
    default_sides: The full float32 operands (`lhs`, `rhs`) at DEFAULT
      precision. These are the absolute rule hits.
  """

  site: jaxpr_util.Site
  precision_class: int
  default_sides: tuple[str, ...]


def _has_16bit_source(producers: _Producers, atom: Any, depth: int = 0) -> bool:
  """True if `atom` is a 16-bit float or a lossless copy of one."""
  if _dtype_name(atom) in _LOW_FLOATS:
    return True
  eqn = producers.get(atom)
  if eqn is None or depth > _MAX_DEPTH or eqn.primitive.name not in _LOSSLESS:
    return False
  return _has_16bit_source(producers, eqn.invars[0], depth + 1)


def _float_dots(closed_jaxpr: Any) -> list[_FloatDot]:
  """Returns every float `dot_general` of a traced function and its class.

  The effective class of an operand is bf16_1pass when it holds 16-bit float
  values: a 16-bit operand, or a float32 operand that is a lossless copy of a
  16-bit value. Any precision keeps such values exact, so the precision entry
  does not matter. A full float32 operand gets the class of its precision
  entry.

  Args:
    closed_jaxpr: The traced function.
  """
  out = []
  for prefix, jaxpr in _all_jaxprs(closed_jaxpr):
    producers = _Producers(jaxpr)
    for i, eqn in enumerate(jaxpr.eqns):
      if eqn.primitive.name != "dot_general":
        continue
      lhs_prec, rhs_prec = _per_operand_precisions(eqn.params.get("precision"))
      classes, default_sides = [], []
      for side, atom, prec in (
          ("lhs", eqn.invars[0], lhs_prec),
          ("rhs", eqn.invars[1], rhs_prec),
      ):
        name = _dtype_name(atom)
        if not name.startswith("float") and name not in _LOW_FLOATS:
          continue
        if _has_16bit_source(producers, atom):
          classes.append(_BF16_1PASS)
        elif name == "float32":
          classes.append(_precision_class(prec))
          if _is_default_precision(prec):
            default_sides.append(side)
        else:
          classes.append(_F32)
      if not classes:
        continue
      out.append(
          _FloatDot(
              site=jaxpr_util.Site(
                  eqn=eqn, path=f"{prefix}dot_general#{i}", pallas_call=None
              ),
              precision_class=min(classes),
              default_sides=tuple(default_sides),
          )
      )
  return out


def _min_class(dots: Sequence[_FloatDot]) -> int:
  """The lowest precision class of `dots`, or `_F32` if there are none."""
  return min((d.precision_class for d in dots), default=_F32)


def _f32_dot_results(
    kernel_jaxpr: Any,
    reference_jaxpr: Any | None,
    scope: findings.Scope,
) -> tuple[list[findings.Finding], list[findings.Finding], list[str]]:
  """Compares the float32 dot precision of the kernel with the reference.

  Args:
    kernel_jaxpr: The traced kernel.
    reference_jaxpr: The traced reference, or None without one.
    scope: The scope of the findings.

  Returns:
    (findings, notes, reasons). A kernel dot is a finding when its class is
    lower than the lowest class of the reference float dots (f32 if the
    reference has none). A kernel dot with a full float32 operand at DEFAULT
    precision that is not lower is a note.
  """
  kernel_dots = _float_dots(kernel_jaxpr)
  kernel_min = _min_class(kernel_dots)
  reasons = [f"kernel_min_dot_precision={_CLASS_NAMES[kernel_min]}"]
  reference_min = None
  if reference_jaxpr is not None:
    reference_min = _min_class(_float_dots(reference_jaxpr))
    reasons.append(f"reference_min_dot_precision={_CLASS_NAMES[reference_min]}")
  found, notes = [], []
  for dot in kernel_dots:
    lower = reference_min is not None and dot.precision_class < reference_min
    if not lower and not dot.default_sides:
      continue
    eqn = dot.site.eqn
    witness = {
        "lhs": jaxpr_util.shape_string(eqn.invars[0].aval),
        "rhs": jaxpr_util.shape_string(eqn.invars[1].aval),
        "precision": str(eqn.params.get("precision")),
        "default_precision_operands": list(dot.default_sides),
        "kernel_precision_class": _CLASS_NAMES[dot.precision_class],
        "kernel_min_precision_class": _CLASS_NAMES[kernel_min],
        "reference_min_precision_class": (
            None if reference_min is None else _CLASS_NAMES[reference_min]
        ),
    }
    if lower:
      assert reference_min is not None
      message = (
          "A dot_general runs at"
          f" {_CLASS_NAMES[dot.precision_class]} on a TPU, but every dot of"
          f" the reference runs at {_CLASS_NAMES[reference_min]} or higher."
          " Use the precision and operand dtypes the reference uses, for"
          " example precision=HIGHEST on float32 operands."
      )
    elif reference_min is None:
      message = (
          "Note: a float32 dot_general runs at DEFAULT precision. On a TPU the"
          " MXU rounds the float32 operand to bfloat16 (about 2e-3 relative"
          " error). There is no reference to compare with."
      )
    else:
      message = (
          "Note: a float32 dot_general runs at DEFAULT precision. The"
          " reference uses the same precision or lower, so this is not a"
          " finding."
      )
    finding = findings.Finding(
        check=CHECK,
        rule="f32_dot_default_precision",
        severity=(
            findings.Severity.ERROR if lower else findings.Severity.WARNING
        ),
        scope=scope,
        location=_location(dot.site),
        message=message,
        witness=witness,
    )
    (found if lower else notes).append(finding)
  return found, notes, reasons


def _location(site: jaxpr_util.Site) -> str:
  line = jaxpr_util.source_line(site.eqn)
  return f"{site.path} ({line})" if line else site.path


def _accumulation_finding(
    site_path: str,
    eqn: Any,
    dot: Any,
    carried_dtype: str,
    how: str,
    scope: findings.Scope,
) -> findings.Finding | None:
  """Builds an accumulation finding, or None if nothing is 16-bit."""
  dot_dtype = _dtype_name(dot.outvars[0])
  if carried_dtype not in _LOW_FLOATS and dot_dtype not in _LOW_FLOATS:
    return None
  line = jaxpr_util.source_line(eqn)
  return findings.Finding(
      check=CHECK,
      rule="low_precision_accumulation",
      severity=findings.Severity.ERROR,
      scope=scope,
      location=f"{site_path} ({line})" if line else site_path,
      message=(
          f"A {how} adds a dot_general result each step, with the carried"
          f" sum in {carried_dtype} and the dot_general result in"
          f" {dot_dtype}. Accumulate in float32: set"
          " preferred_element_type=float32 and keep the accumulator in"
          " float32."
      ),
      witness={
          "carried_dtype": carried_dtype,
          "dot_dtype": dot_dtype,
          "dot_lhs": jaxpr_util.shape_string(dot.invars[0].aval),
          "dot_rhs": jaxpr_util.shape_string(dot.invars[1].aval),
          "preferred_element_type": str(
              dot.params.get("preferred_element_type")
          ),
      },
  )


def _ref_accumulations(
    jaxpr: Any, path: str, scope: findings.Scope
) -> list[findings.Finding]:
  """Finds `ref[...] = ref[...] + dot(...)` and `ref[...] += dot(...)`."""
  producers = _Producers(jaxpr)
  out = []
  for i, eqn in enumerate(jaxpr.eqns):
    prim = eqn.primitive.name
    if prim not in _REF_WRITES and prim not in _REF_ADDS:
      continue
    ref, value = eqn.invars[0], eqn.invars[1]
    carried = _dtype_name(ref)
    dot = None
    if prim in _REF_ADDS:
      dot = producers.from_dot(value)
    else:
      add = producers.accumulation_add(value)
      if add is not None:
        lhs, rhs = add.invars[0], add.invars[1]
        if producers.reads_ref(lhs, ref):
          dot = producers.from_dot(rhs)
        elif producers.reads_ref(rhs, ref):
          dot = producers.from_dot(lhs)
    if dot is None:
      continue
    finding = _accumulation_finding(
        f"{path}{prim}#{i}", eqn, dot, carried, "ref accumulator", scope
    )
    if finding is not None:
      out.append(finding)
  return out


def _loop_carry_accumulations(
    eqn: Any, path: str, scope: findings.Scope
) -> list[findings.Finding]:
  """Finds loop carries that add a dot_general result each iteration."""
  prim = eqn.primitive.name
  if prim == "scan":
    body = jaxpr_util.as_jaxpr(eqn.params["jaxpr"])
    layout = None if body is None else _scan_carry_layout(eqn, body)
    if layout is None:
      return []
    first, count = layout
  elif prim == "while":
    body = jaxpr_util.as_jaxpr(eqn.params["body_jaxpr"])
    first = eqn.params["body_nconsts"]
    count = -1
  else:
    return []
  if body is None:
    return []
  if count < 0:
    count = len(body.outvars)
  producers = _Producers(body)
  out = []
  for k in range(count):
    carry_in = body.invars[first + k]
    carry_out = body.outvars[k]
    add = producers.accumulation_add(carry_out)
    if add is None:
      continue
    lhs, rhs = add.invars[0], add.invars[1]
    dot = None
    if any(s is carry_in for s in _source_vars(producers, lhs)):
      dot = producers.from_dot(rhs)
    elif any(s is carry_in for s in _source_vars(producers, rhs)):
      dot = producers.from_dot(lhs)
    if dot is None:
      continue
    finding = _accumulation_finding(
        f"{path}/carry{k}",
        add,
        dot,
        _dtype_name(carry_in),
        "loop carry",
        scope,
    )
    if finding is not None:
      out.append(finding)
  return out


def _rank(atom: Any) -> int:
  """Returns the number of dimensions of a jaxpr variable, 0 for scalars."""
  return len(getattr(atom.aval, "shape", ()))


def _scan_carry_layout(eqn: Any, body: Any) -> tuple[int, int] | None:
  """Returns (index of the first carry input, carry count) of a scan body.

  Older JAX versions store `num_consts` and `num_carry` in the params. Newer
  ones do not, so this falls back to shapes: a scanned input or output has
  one more dimension outside the body than inside it, and constants and
  carries keep their shape.

  Args:
    eqn: The `scan` equation.
    body: Its body jaxpr.

  Returns:
    The layout, or None if it cannot be decided.
  """
  if "num_consts" in eqn.params and "num_carry" in eqn.params:
    return eqn.params["num_consts"], eqn.params["num_carry"]
  if len(eqn.invars) != len(body.invars):
    return None
  num_carry = 0
  for outer, inner in zip(eqn.outvars, body.outvars):
    if _rank(outer) != _rank(inner):
      break
    num_carry += 1
  num_xs = 0
  for outer, inner in zip(reversed(eqn.invars), reversed(body.invars)):
    if _rank(outer) != _rank(inner) + 1:
      break
    num_xs += 1
  first = len(body.invars) - num_xs - num_carry
  if first < 0:
    return None
  return first, num_carry


def _source_vars(producers: _Producers, atom: Any, depth: int = 0) -> list[Any]:
  """Returns `atom` and the variables it comes from through pass-through ops."""
  out = [atom]
  eqn = producers.get(atom)
  if eqn is None or depth > _MAX_DEPTH:
    return out
  if eqn.primitive.name in _PASS_THROUGH:
    for invar in eqn.invars:
      out.extend(_source_vars(producers, invar, depth + 1))
  return out


def _all_jaxprs(closed_jaxpr: Any) -> list[tuple[str, Any]]:
  """Returns (path prefix, jaxpr) for the top jaxpr and every nested one."""
  top = jaxpr_util.as_jaxpr(closed_jaxpr)
  out = [("", top)]
  for site in jaxpr_util.walk(closed_jaxpr):
    for key, sub in jaxpr_util.sub_jaxprs(site.eqn):
      out.append((f"{site.path}/{key}/", sub))
  return out


def _accumulation_hits(
    closed_jaxpr: Any,
    sites: Sequence[jaxpr_util.Site],
    scope: findings.Scope,
) -> list[findings.Finding]:
  """Returns the low-precision accumulation hits of one traced function."""
  out: list[findings.Finding] = []
  for prefix, jaxpr in _all_jaxprs(closed_jaxpr):
    out.extend(_ref_accumulations(jaxpr, prefix, scope))
  for site in sites:
    out.extend(_loop_carry_accumulations(site.eqn, site.path, scope))
  return out


def _low_precision_outputs(sites: Sequence[jaxpr_util.Site]) -> list[str]:
  """Returns the 16-bit float output dtypes of dot_general and reduce_sum."""
  dtypes = set()
  for site in sites:
    if site.eqn.primitive.name not in _ACCUMULATING_OPS:
      continue
    for var in site.eqn.outvars:
      name = _dtype_name(var)
      if name in _LOW_FLOATS:
        dtypes.add(name)
  return sorted(dtypes)


def _as_note(finding: findings.Finding, reason: str) -> findings.Finding:
  """Turns a rule hit into a note with severity WARNING."""
  return dataclasses.replace(
      finding,
      severity=findings.Severity.WARNING,
      message=f"Note: {finding.message} {reason}",
  )


def _accumulation_results(
    kernel_hits: Sequence[findings.Finding],
    reference: tuple[Any, Sequence[jaxpr_util.Site]] | None,
    scope: findings.Scope,
) -> tuple[list[findings.Finding], list[findings.Finding]]:
  """Splits low-precision accumulation hits into findings and notes.

  Args:
    kernel_hits: The hits in the kernel.
    reference: (closed jaxpr, sites) of the reference, or None without one.
    scope: The scope of the findings.

  Returns:
    (findings, notes). Hits are findings only when the reference has no
    low-precision accumulation and no 16-bit dot_general or reduce_sum output.
  """
  if reference is None:
    return [], [
        _as_note(h, "There is no reference to compare with.")
        for h in kernel_hits
    ]
  reference_hits = _accumulation_hits(reference[0], reference[1], scope)
  low_outputs = _low_precision_outputs(reference[1])
  extra = {
      "reference_low_precision_accumulations": len(reference_hits),
      "reference_16bit_reduction_outputs": low_outputs,
  }
  hits = [
      dataclasses.replace(h, witness={**h.witness, **extra})
      for h in kernel_hits
  ]
  if reference_hits or low_outputs:
    return [], [
        _as_note(
            h,
            "The reference also reduces in 16 bits, so this is not a finding.",
        )
        for h in hits
    ]
  return hits, []


def run(
    closed_jaxpr: Any,
    scope: findings.Scope,
    *,
    is_tpu_target: bool,
    reference_jaxpr: Any | None = None,
    reference_error: str = "",
) -> findings.CheckResult:
  """Runs the precision rules on a traced kernel.

  Args:
    closed_jaxpr: The traced kernel wrapper (`jaxpr_util.trace`).
    scope: Shapes, target and assumptions of the run.
    is_tpu_target: Whether the target is a TPU. The float32 default-precision
      rule runs only for TPU targets.
    reference_jaxpr: The traced reference on the same inputs, or None. Without
      it every rule hit is a note.
    reference_error: Why the reference could not be traced, or empty. Kernel
      hits then make the verdict UNKNOWN, because they may be findings.

  Returns:
    FINDING if the kernel uses lower precision than the reference, UNKNOWN if
    the reference failed to trace and the kernel has rule hits, else
    BOUNDED_PASS. Hits that are not findings are notes.
  """
  start = time.monotonic()
  run_scope = dataclasses.replace(
      scope,
      assumptions=scope.assumptions
      + (_NO_REFERENCE if reference_jaxpr is None else _RELATIVE,),
  )
  sites = list(jaxpr_util.walk(closed_jaxpr))
  reference = None
  if reference_jaxpr is not None:
    reference = (reference_jaxpr, list(jaxpr_util.walk(reference_jaxpr)))
  found: list[findings.Finding] = []
  notes: list[findings.Finding] = []
  reasons: list[str] = []
  if reference_error:
    reasons.append(reference_error)
  if is_tpu_target:
    dot_found, dot_notes, dot_reasons = _f32_dot_results(
        closed_jaxpr, reference_jaxpr, run_scope
    )
    found.extend(dot_found)
    notes.extend(dot_notes)
    reasons.extend(dot_reasons)
  else:
    reasons.append("f32_dot_default_precision_skipped_non_tpu_target")
  acc_found, acc_notes = _accumulation_results(
      _accumulation_hits(closed_jaxpr, sites, run_scope), reference, run_scope
  )
  found.extend(acc_found)
  notes.extend(acc_notes)
  dots = sum(1 for s in sites if s.eqn.primitive.name == "dot_general")
  reasons.append(f"dot_general_count={dots}")
  if found:
    verdict = findings.Verdict.FINDING
  elif reference_error and notes:
    verdict = findings.Verdict.UNKNOWN
  else:
    verdict = findings.Verdict.BOUNDED_PASS
  return findings.CheckResult(
      check=CHECK,
      verdict=verdict,
      scope=run_scope,
      findings=tuple(found),
      reasons=tuple(reasons),
      elapsed_s=time.monotonic() - start,
      notes=tuple(notes),
  )
