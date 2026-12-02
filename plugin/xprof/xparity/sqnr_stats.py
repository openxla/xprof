"""Per-tile reductions for the SQNR metrics and checks.

Each function takes the arrays of one tile, as `sqnr.as_real` returns them
(float64 with a trailing real[, imag] component axis), and returns a fixed set
of partial values: Python floats and ints, or float64 arrays with one entry per
component. `sqnr` reads the tiles, adds the partials over the tiles, and keeps
every threshold and verdict. This keeps the data passes apart from the policy,
so that other array backends can compute the same partials later.

This module is the NumPy backend. Its operations and their order are the ones
`sqnr` used before the split, so the results are the same bit for bit.

This module imports only the standard library, NumPy and ml_dtypes, so
standalone benchmark harnesses can carry its source inline next to `sqnr`.
"""

from typing import NamedTuple

import numpy as np

BACKEND_NUMPY = "numpy"
BACKENDS = (BACKEND_NUMPY,)


class ScanTile(NamedTuple):
  """First-pass partials of one tile.

  Attributes:
    n_finite: Components where the reference and the candidate are finite.
    n_elements: Elements whose components are all finite in both arrays.
    n_non_finite: Components where one of the two arrays is not finite.
    ref_max: Largest finite |reference| component, 0.0 if there is none.
    cand_max: Largest finite |candidate| component, 0.0 if there is none.
  """

  n_finite: int
  n_elements: int
  n_non_finite: int
  ref_max: float
  cand_max: float


def scan_tile(rc: np.ndarray, cc: np.ndarray) -> ScanTile | None:
  """Returns the first-pass partials, or None when the non-finite masks differ.

  NaN, +Inf and -Inf must sit at the same components in both arrays.

  Args:
    rc: The reference tile.
    cc: The candidate tile.
  """
  eq = np.array_equal
  if not (
      eq(np.isnan(cc), np.isnan(rc))
      and eq(np.isposinf(cc), np.isposinf(rc))
      and eq(np.isneginf(cc), np.isneginf(rc))
  ):
    return None
  f = np.isfinite(rc) & np.isfinite(cc)
  cnt = int(np.count_nonzero(f))
  if not cnt:
    return ScanTile(0, 0, f.size, 0.0, 0.0)
  return ScanTile(
      n_finite=cnt,
      n_elements=int(np.count_nonzero(np.all(f, -1))),
      n_non_finite=f.size - cnt,
      ref_max=float(np.max(np.abs(rc[f]))),
      cand_max=float(np.max(np.abs(cc[f]))),
  )


class ElementTile(NamedTuple):
  """Partials over the elements whose components are all finite.

  The centered sums use the Chan et al. form: the tile is shifted by its own
  minimum, and the caller merges (n, minimum, mean, m2) over the tiles.

  Attributes:
    sig: sum(y**2) over these elements.
    err: sum(e**2) over these elements.
    n: Number of these elements.
    minimum: Per-component minimum of (y, c, e), shape (3, components).
    mean: Per-component mean of (y, c, e) minus `minimum`.
    m2: Per-component centered sum of squares of (y, c, e).
  """

  sig: float
  err: float
  n: int
  minimum: np.ndarray
  mean: np.ndarray
  m2: np.ndarray


class CoreTile(NamedTuple):
  """Prescaled core sums of one tile.

  y is the reference, c the candidate and e = c - y, each scaled by 2**-shift
  and set to 0 where a component is not finite in both arrays.

  Attributes:
    max_abs_err: max(|e|).
    sig: sum(y**2).
    err: sum(e**2).
    sum_ey: sum(e y).
    cand_sq: sum(c**2).
    sum_cy: sum(c y).
    element: The partials over fully finite elements, or None if there is none.
  """

  max_abs_err: float
  sig: float
  err: float
  sum_ey: float
  cand_sq: float
  sum_cy: float
  element: ElementTile | None


def core_tile(rc: np.ndarray, cc: np.ndarray, shift: int) -> CoreTile | None:
  """Returns the core sums of one tile, or None if no component is finite.

  Args:
    rc: The reference tile.
    cc: The candidate tile.
    shift: The prescale exponent of the leaf.
  """
  f = np.isfinite(rc) & np.isfinite(cc)
  if not np.any(f):
    return None
  yu = np.where(f, np.ldexp(rc, -shift), 0.0)
  cu = np.where(f, np.ldexp(cc, -shift), 0.0)
  eu = np.where(f, cu - yu, 0.0)
  max_e = float(np.max(np.abs(eu)))
  sig = float(np.sum(np.square(yu)))
  err = float(np.sum(np.square(eu)))
  sum_ey = float(np.sum(eu * yu))
  cand_sq = float(np.sum(np.square(cu)))
  sum_cy = float(np.sum(cu * yu))
  element = None
  fel = np.all(f, -1)
  if np.any(fel):
    ye, ce, ee = yu[fel], cu[fel], eu[fel]
    sig_el = float(np.sum(np.square(ye)))
    err_el = float(np.sum(np.square(ee)))
    nt, st3 = ye.shape[0], np.stack([ye, ce, ee], axis=0)
    at = np.min(st3, axis=1)
    dv = st3 - at[:, None, :]
    mut = np.mean(dv, axis=1)
    m2t = np.sum(np.square(dv - mut[:, None, :]), axis=1)
    element = ElementTile(sig_el, err_el, nt, at, mut, m2t)
  return CoreTile(max_e, sig, err, sum_ey, cand_sq, sum_cy, element)


def view_max_tile(ref_c: np.ndarray, view_c: np.ndarray) -> float | None:
  """Returns max(|view|) over finite reference components of one tile.

  Args:
    ref_c: The reference tile.
    view_c: The input view tile.

  Returns:
    The maximum, 0.0 if no reference component is finite, or None if a view
    component is not finite where the reference component is finite.
  """
  if not np.any(ref_finite := np.isfinite(ref_c)):
    return 0.0
  if not np.all(np.isfinite(view_c)[ref_finite]):
    return None
  return float(np.max(np.abs(view_c[ref_finite])))


def v1_delta_tile(
    rc: np.ndarray,
    mask: np.ndarray,
    view_c: np.ndarray,
    cc: np.ndarray,
    psi: int,
) -> tuple[float, float, float]:
  """Returns (sum(y**2), sum((y - x)**2), sum((c - y)**2)) for one tile.

  The sums run over the components in `mask`, with every array scaled by
  2**-psi.

  Args:
    rc: The reference tile.
    mask: The finite mask of the reference tile. It has a True entry.
    view_c: The input view tile.
    cc: The candidate tile.
    psi: The view shift.
  """
  ru = np.ldexp(rc[mask], -psi)
  dr = ru - np.ldexp(view_c[mask], -psi)
  dc = np.ldexp(cc[mask], -psi) - ru
  return (
      float(np.sum(np.square(ru))),
      float(np.sum(np.square(dr))),
      float(np.sum(np.square(dc))),
  )


def _leading_axes(mask: np.ndarray) -> tuple[int, ...]:
  """Returns every axis but the trailing component axis."""
  return tuple(range(mask.ndim - 1))


def dc_delta_ref_tile(
    mask: np.ndarray, ru: np.ndarray, xu: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Returns the per-component (n, sum(d), sum(y**2), sum(d**2)) of one tile.

  d = y - x. `ru` and `xu` are the scaled reference and view, 0 where `mask`
  is False.

  Args:
    mask: The finite mask of the reference tile.
    ru: The scaled reference tile.
    xu: The scaled view tile.
  """
  ax = _leading_axes(mask)
  return (
      np.sum(mask, ax),
      np.sum(ru - xu, ax),
      np.sum(np.square(ru), ax),
      np.sum(np.square(ru - xu), ax),
  )


def dc_delta_cand_tile(
    mask: np.ndarray,
    ru: np.ndarray,
    xu: np.ndarray,
    cu: np.ndarray,
    v: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> tuple[np.ndarray, ...]:
  """Returns the 8 per-component sums of the candidate pass of one tile.

  Args:
    mask: The finite mask of the reference tile.
    ru: The scaled reference tile.
    xu: The scaled view tile.
    cu: The scaled candidate tile, 0 where `mask` is False.
    v: The rounding variance of each component, 0 where `mask` is False.
    d: ru - xu.
    e: cu - ru.

  Returns:
    sum(c - x), sum((c - y)**2), sum((c - x)**2), sum(v), sum(v_norm),
    sum(d e), the count of resolved updates and the count of those with
    d e < 0. v_norm is the largest v of the components of an element.
  """
  del ru  # Unused: e already holds cu - ru.
  ax = _leading_axes(mask)
  e2 = np.square(e)
  sel = (e2 > 3.0 * v) & (d != 0.0)
  # Complex arithmetic mixes the components, so its error on each component
  # is bounded by a multiple of u |z| (Higham, "Accuracy and Stability of
  # Numerical Algorithms", 2002, Lemma 3.5), not by the step of that
  # component. The largest v of the components is u**2 / 12 at the binade of
  # max(|Re z|, |Im z|), which is within a factor 2 of |z|.
  v_norm = np.where(mask, np.max(v, -1, keepdims=True), 0.0)
  cx = cu - xu
  de = d * e
  terms = (cx, e2, np.square(cx), v, v_norm, de, sel, sel & (de < 0.0))
  return tuple(np.sum(term, ax) for term in terms)


def dc_corr_tile(
    mask: np.ndarray,
    ru: np.ndarray,
    xu: np.ndarray,
    cu: np.ndarray,
    mean_y: np.ndarray,
    mean_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Returns the per-component centered (syy, scc, syc) of one tile.

  dy = y - x - mean_y and dc = c - x - mean_c, 0 where `mask` is False.

  Args:
    mask: The finite mask of the reference tile.
    ru: The scaled reference tile.
    xu: The scaled view tile.
    cu: The scaled candidate tile.
    mean_y: The global per-component mean of y - x.
    mean_c: The global per-component mean of c - x.
  """
  ax = _leading_axes(mask)
  dy = np.where(mask, ru - xu - mean_y, 0.0)
  dc = np.where(mask, cu - xu - mean_c, 0.0)
  return (
      np.sum(np.square(dy), ax),
      np.sum(np.square(dc), ax),
      np.sum(dy * dc, ax),
  )


def oracle_non_finite_tile(rc: np.ndarray, oc: np.ndarray) -> int:
  """Counts non-finite reference components with another oracle value kind.

  Args:
    rc: The reference tile.
    oc: The oracle tile.

  Returns:
    The number of NaN, +Inf or -Inf reference components where the oracle
    does not have the same kind of value.
  """
  bad = (
      (np.isnan(rc) & ~np.isnan(oc))
      | (np.isposinf(rc) & ~np.isposinf(oc))
      | (np.isneginf(rc) & ~np.isneginf(oc))
  )
  return int(np.count_nonzero(bad))


def oracle_max_tile(oc: np.ndarray) -> float:
  """Returns max(|oracle|) over finite components, 0.0 if there is none."""
  fo = np.isfinite(oc)
  if not np.any(fo):
    return 0.0
  return float(np.max(np.abs(oc[fo])))


def oracle_sums_tile(
    oc: np.ndarray, rc: np.ndarray, cc: np.ndarray, shift: int
) -> tuple[int, tuple[float, float, float] | None]:
  """Returns the oracle partials of one tile.

  Args:
    oc: The oracle tile.
    rc: The reference tile.
    cc: The candidate tile.
    shift: The prescale exponent.

  Returns:
    A tuple (n_bad, sums). n_bad counts components where the reference and the
    candidate are finite but the oracle is not. sums is (sum(o**2),
    sum((c - o)**2), sum((y - o)**2)) over components where all three are
    finite, scaled by 2**-shift, or None if there is no such component.
  """
  fd = np.isfinite(rc) & np.isfinite(cc)
  fo = np.isfinite(oc)
  n_bad = int(np.count_nonzero(fd & ~fo))
  f = fd & fo
  if not np.any(f):
    return n_bad, None
  ou = np.ldexp(oc[f], -shift)
  return n_bad, (
      float(np.sum(np.square(ou))),
      float(np.sum(np.square(np.ldexp(cc[f], -shift) - ou))),
      float(np.sum(np.square(np.ldexp(rc[f], -shift) - ou))),
  )


def complex_modulus_max_tile(cand_c: np.ndarray) -> float:
  """Returns the largest |z| of one complex tile, with non-finite parts as 0.

  Args:
    cand_c: The candidate tile, with the (real, imag) axis last.
  """
  cand_c = np.where(np.isfinite(cand_c), cand_c, 0.0)
  modulus = np.hypot(cand_c[..., 0], cand_c[..., 1])
  return float(np.max(modulus, initial=0.0))
