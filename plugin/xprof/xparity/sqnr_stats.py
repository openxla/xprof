"""Per-tile reductions for the SQNR metrics and checks.

Each function takes the arrays of one tile, as `sqnr.as_real` returns them
(float64 with a trailing real[, imag] component axis), and returns a fixed set
of partial values: Python floats and ints, or float64 arrays with one entry per
component. `sqnr` reads the tiles, adds the partials over the tiles, and keeps
every threshold and verdict. This keeps the data passes apart from the policy,
so that other array backends can compute the same partials later.

This module is the NumPy backend. Its operations and their order are the ones
`sqnr` used before the split, so the results are the same bit for bit.

This module also defines the interface of the other array backends:
  - `ArrayOps`: the array operations that backend tile code uses. `NUMPY_OPS`
    is the NumPy implementation.
  - `pow2_factors`, `scale_by`, `frexp_exponent`: a power-of-two scale and a
    binary exponent with the same results on every backend.
  - `array_backend`, `leaf_backend`, `load_backend`: pick a backend from the
    array types and load its module. They import no framework. A framework
    counts only when the caller has already imported it.

A backend module, for example `sqnr_stats_jax`, is a separate module that
`sqnr` does not import. `load_backend` finds it through the package, or under
its inline module name (`BACKEND_MODULES`) where a harness loaded its source.

This module imports only the standard library, NumPy and ml_dtypes, so
standalone benchmark harnesses can carry its source inline next to `sqnr`.
"""

from collections.abc import Callable, Iterable, Sequence
import importlib
import sys
import types
from typing import Any, NamedTuple, Protocol

import numpy as np

BACKEND_NUMPY = "numpy"
BACKEND_JAX = "jax"
BACKEND_TORCH = "torch"
# Backends that `sqnr` and its tools can run.
BACKENDS = (BACKEND_NUMPY,)
# Device backend name -> (module name in this package, inline module name).
BACKEND_MODULES = types.MappingProxyType({
    BACKEND_JAX: ("sqnr_stats_jax", "xparity_sqnr_stats_jax"),
    BACKEND_TORCH: ("sqnr_stats_torch", "xparity_sqnr_stats_torch"),
})


class ArrayOps(Protocol):
  """Array operations that the tile code of a backend uses.

  Python operators (+, -, *, /, comparisons, &, |, ~), indexing and Python
  float scalars work on the arrays of every backend, so they are not listed.
  Axis arguments are an int, a tuple of ints, or None for all axes. Dtype
  arguments are NumPy dtype names, for example "float32" or "int32".
  """

  name: str

  def where(self, cond: Any, x: Any, y: Any) -> Any:
    """Returns x where cond is True, else y."""
    ...

  def abs(self, x: Any) -> Any:
    """Returns |x|."""
    ...

  def isfinite(self, x: Any) -> Any:
    """Returns True where x is not NaN, +Inf or -Inf."""
    ...

  def isnan(self, x: Any) -> Any:
    """Returns True where x is NaN."""
    ...

  def sqrt(self, x: Any) -> Any:
    """Returns the square root of x."""
    ...

  def any(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    """Returns True where any entry over axis is True."""
    ...

  def all(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    """Returns True where every entry over axis is True."""
    ...

  def sum(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    """Returns the sum over axis, in the dtype of x (an int dtype for bool)."""
    ...

  def compensated_sum(
      self, x: Any, axis: int | tuple[int, ...] | None = None
  ) -> tuple[Any, Any]:
    """Returns (hi, lo) over axis, with hi + lo close to the exact sum.

    A float64 backend can return (sum, 0). A float32 backend adds the
    rounding error of each addition into lo (TwoSum), so that the host can
    add hi and lo in float64 without the float32 summation error.

    Args:
      x: A float array.
      axis: The axes to sum over.
    """
    ...

  def max(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    """Returns the maximum over axis. The reduced axes are not empty."""
    ...

  def min(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    """Returns the minimum over axis. The reduced axes are not empty."""
    ...

  def maximum(self, x: Any, y: Any) -> Any:
    """Returns the elementwise maximum."""
    ...

  def astype(self, x: Any, dtype: str) -> Any:
    """Returns x converted to dtype."""
    ...

  def reshape(self, x: Any, shape: Sequence[int]) -> Any:
    """Returns x with a new shape and the same elements."""
    ...

  def pad_to(self, x: Any, shape: Sequence[int]) -> Any:
    """Returns x padded with zeros at the end of each axis to shape."""
    ...

  def frexp_exponent(self, x: Any) -> Any:
    """Returns the int32 binary exponent e of x, with |x| in [2**(e-1), 2**e).

    It must be exact for normal numbers. `frexp_exponent` (the module
    function) handles subnormal numbers, zeros and non-finite values.

    Args:
      x: A float array of normal numbers.
    """
    ...

  def ldexp(self, x: Any, n: Any) -> Any:
    """Returns x * 2**n for an integer array n. Exact for normal results."""
    ...

  def to_host(self, x: Any) -> np.ndarray:
    """Returns x as a host NumPy array."""
    ...

  def real(self, x: Any) -> Any:
    """Returns the real part of x."""
    ...

  def imag(self, x: Any) -> Any:
    """Returns the imaginary part of x."""
    ...

  def stack(self, xs: Sequence[Any], axis: int) -> Any:
    """Returns the arrays stacked on a new axis."""
    ...


class DeviceBackend(Protocol):
  """What a device backend module gives `sqnr`.

  `sqnr_stats_jax` and `sqnr_stats_torch` are such modules. The reduction
  math stays in this module, written once against `ArrayOps`. A device
  backend moves the data and compiles that math:
    1. `unique_shards` splits a global array into the shards to audit.
    2. `tile` cuts one tile out of a shard on its device and pads it to a
       fixed shape, so a compiled tile function sees few shapes.
    3. `compile` turns a tile function into a device function, and `fetch`
       copies its small outputs to the host, where `sqnr` adds them in
       float64.
    4. `read` copies one tile to the host, for the checks whose work depends
       on the values. They stay on the host.

  Attributes:
    NAME: The backend name, a key of `BACKEND_MODULES`.
    OPS: The array operations of the backend.
  """

  NAME: str
  OPS: ArrayOps

  def compute_dtype(self, dtype: Any) -> str:
    """Returns "float32" or "float64", the dtype of the tile math for a leaf.

    A device without float64 (TPU) uses "float32" with
    `ArrayOps.compensated_sum`. A device with float64 can use "float64" for
    64-bit leaves, so that their values do not round.

    Args:
      dtype: The dtype of the leaf arrays.
    """
    ...

  def unique_shards(self, x: Any) -> Sequence[tuple[tuple[slice, ...], Any]]:
    """Returns (global index, local array) for each shard of x.

    Replicated shards with the same index come once. An array on one device
    is one shard with the full index.

    Args:
      x: A global array of the backend.
    """
    ...

  def tile(self, x: Any, sl: tuple[slice, ...], shape: Sequence[int]) -> Any:
    """Returns x[sl] on the device of x, padded with zeros to shape."""
    ...

  def valid(self, extent: Sequence[int], shape: Sequence[int]) -> Any:
    """Returns a bool array of shape, True where each index < extent."""
    ...

  def compile(self, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Returns fn compiled for the device. Python float arguments stay data."""
    ...

  def fetch(self, tree: Any) -> Any:
    """Returns the arrays in tree (tuples and lists) as host NumPy arrays."""
    ...

  def read(self, x: Any, sl: tuple[slice, ...]) -> np.ndarray:
    """Returns x[sl] as a host NumPy array, like `sqnr.default_read`."""
    ...


class NumpyOps:
  """`ArrayOps` for NumPy arrays."""

  name = BACKEND_NUMPY

  def where(self, cond: Any, x: Any, y: Any) -> Any:
    return np.where(cond, x, y)

  def abs(self, x: Any) -> Any:
    return np.abs(x)

  def isfinite(self, x: Any) -> Any:
    return np.isfinite(x)

  def isnan(self, x: Any) -> Any:
    return np.isnan(x)

  def sqrt(self, x: Any) -> Any:
    return np.sqrt(x)

  def any(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    return np.any(x, axis)

  def all(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    return np.all(x, axis)

  def sum(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    return np.sum(x, axis)

  def compensated_sum(
      self, x: Any, axis: int | tuple[int, ...] | None = None
  ) -> tuple[Any, Any]:
    total = np.sum(x, axis)
    return total, np.zeros_like(total)

  def max(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    return np.max(x, axis)

  def min(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    return np.min(x, axis)

  def maximum(self, x: Any, y: Any) -> Any:
    return np.maximum(x, y)

  def astype(self, x: Any, dtype: str) -> Any:
    return np.asarray(x).astype(dtype)

  def reshape(self, x: Any, shape: Sequence[int]) -> Any:
    return np.reshape(x, tuple(shape))

  def pad_to(self, x: Any, shape: Sequence[int]) -> np.ndarray:
    x = np.asarray(x)
    target = tuple(shape)
    if len(target) != x.ndim:
      raise ValueError(f"pad_to rank mismatch: {x.shape} vs {target}")
    if x.shape == target:
      return x
    return np.pad(x, [(0, n - d) for d, n in zip(x.shape, target, strict=True)])

  def frexp_exponent(self, x: Any) -> Any:
    return np.frexp(x)[1].astype(np.int32)

  def ldexp(self, x: Any, n: Any) -> Any:
    return np.ldexp(x, n)

  def to_host(self, x: Any) -> np.ndarray:
    return np.asarray(x)

  def real(self, x: Any) -> Any:
    return np.real(x)

  def imag(self, x: Any) -> Any:
    return np.imag(x)

  def stack(self, xs: Sequence[Any], axis: int) -> Any:
    return np.stack(xs, axis=axis)


NUMPY_OPS: ArrayOps = NumpyOps()

# (step, count) of `pow2_factors` per float dtype. Each factor 2**k with
# |k| <= step is a normal number of the dtype, and step * count is larger
# than the exponent span of the dtype (subnormals included), so a larger |n|
# takes every finite value out of the range.
_POW2_STEPS = types.MappingProxyType({"float32": (64, 5), "float64": (1000, 3)})


def pow2_factors(n: int, dtype: str) -> tuple[float, ...]:
  """Returns factors whose product is 2**n, for `scale_by`.

  The count of factors is fixed per dtype, so a compiled tile function that
  takes them as arguments does not depend on n.

  Args:
    n: The exponent.
    dtype: "float32" or "float64", the dtype of the scaled array.

  Raises:
    ValueError: If dtype is not "float32" or "float64".
  """
  if dtype not in _POW2_STEPS:
    raise ValueError(f"pow2_factors supports float32 and float64, not {dtype}")
  step, count = _POW2_STEPS[dtype]
  n = max(-step * count, min(step * count, int(n)))
  out = []
  for _ in range(count):
    k = max(-step, min(step, n))
    out.append(2.0**k)
    n -= k
  return tuple(out)


def scale_by(x: Any, factors: Iterable[Any]) -> Any:
  """Returns x times each factor of `pow2_factors`, in order.

  Each step is a multiplication by a power of two, so the result is exact
  when it is a normal number. A result below the normal range can round more
  than once, or flush to zero where the device flushes subnormal numbers.

  Args:
    x: A float32 or float64 array of any backend.
    factors: The output of `pow2_factors` for the dtype of x, as Python floats
      or as scalars of the backend.
  """
  for f in factors:
    x = x * f
  return x


# Magnitudes below 2**-100 are multiplied by 2**64 before the exponent is
# read, so that `ArrayOps.frexp_exponent` sees a normal number. This maps the
# float32 range [2**-149, 2**-100) into [2**-85, 2**-36) and the float64 range
# [2**-1074, 2**-100) into [2**-1010, 2**-36): all normal, and exact.
_FREXP_TINY = 2.0**-100
_FREXP_LIFT = 64


def frexp_exponent(ops: ArrayOps, x: Any) -> Any:
  """Returns the int32 exponent of `np.frexp` for an array of any backend.

  It is exact for normal and subnormal float32 and float64 numbers, and 0 for
  zeros, NaN and infinities, as `np.frexp` gives. A device that flushes
  subnormal numbers treats them as zeros, so it gives 0 for them.

  Args:
    ops: The array operations of the backend of x.
    x: A float32 or float64 array.
  """
  a = ops.abs(x)
  tiny = a < _FREXP_TINY
  # Lift only the tiny values, so no large value overflows. Each `where` has
  # an operand of the dtype of x, so a float32 x stays float32.
  a_tiny = ops.where(tiny, a, 0.0)
  lifted = ops.where(tiny, a_tiny * 2.0**_FREXP_LIFT, a)
  # A device that flushes subnormal products to zero gives lifted == 0 for a
  # subnormal x. Such a value is not live, so it gets 0 like a zero.
  live = ops.isfinite(a) & (lifted > 0.0)
  safe = ops.where(live, lifted, 1.0)
  e = ops.frexp_exponent(safe) - ops.astype(tiny, "int32") * _FREXP_LIFT
  return ops.where(live, e, 0)


def array_backend(x: Any) -> str:
  """Returns the backend name for one array. Imports no framework.

  A JAX array needs `jax` in sys.modules, and a PyTorch tensor needs `torch`
  in sys.modules: a caller that made such an array has imported its
  framework. Every other value is a NumPy value.

  Args:
    x: An array or a scalar.
  """
  if isinstance(x, (np.ndarray, np.generic, int, float, complex, bool)):
    return BACKEND_NUMPY
  jax = sys.modules.get("jax")
  if jax is not None and isinstance(x, getattr(jax, "Array", ())):
    return BACKEND_JAX
  torch = sys.modules.get("torch")
  if torch is not None and isinstance(x, getattr(torch, "Tensor", ())):
    return BACKEND_TORCH
  return BACKEND_NUMPY


def leaf_backend(arrays: Iterable[Any]) -> str:
  """Returns the backend for the arrays of one leaf.

  NumPy arrays can go with arrays of one device framework, so the leaf gets
  that framework. Arrays of two device frameworks get the NumPy backend.

  Args:
    arrays: The arrays of the leaf, for example the reference and candidate
      shards, the input views and the oracle.
  """
  names = {array_backend(a) for a in arrays} - {BACKEND_NUMPY}
  return names.pop() if len(names) == 1 else BACKEND_NUMPY


def load_backend(name: str) -> types.ModuleType | None:
  """Returns the module of a backend, or None when it cannot be loaded.

  NumPy is this module. A device backend comes from this package, or from
  sys.modules under its inline module name where a harness loaded its source.

  Args:
    name: A backend name, for example `BACKEND_JAX`.

  Raises:
    ValueError: If name is not a known backend.
  """
  if name == BACKEND_NUMPY:
    return sys.modules[__name__]
  if name not in BACKEND_MODULES:
    raise ValueError(f"Unknown backend {name!r}")
  base, inline = BACKEND_MODULES[name]
  if __package__:
    try:
      return importlib.import_module(f"{__package__}.{base}")
    except ImportError:
      pass
  return sys.modules.get(inline)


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
