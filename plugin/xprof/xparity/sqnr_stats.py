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

from collections.abc import Callable, Iterable, Iterator, Sequence
import dataclasses
import functools
import importlib
import math
import sys
import types
from typing import Any, NamedTuple, Protocol

import numpy as np

BACKEND_NUMPY = "numpy"
BACKEND_JAX = "jax"
BACKEND_TORCH = "torch"
# Backends that `sqnr` and its tools can run.
BACKENDS = (BACKEND_NUMPY, BACKEND_JAX, BACKEND_TORCH)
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

  def concatenate(self, xs: Sequence[Any], axis: int) -> Any:
    """Returns the arrays joined along an existing axis."""
    ...

  def swapaxes(self, x: Any, axis1: int, axis2: int) -> Any:
    """Returns x with two axes swapped."""
    ...

  def abs_bits(self, x: Any) -> Any:
    """Returns the bits of |x| as a non-negative integer array.

    The integers have the width of the dtype of x and sort like |x|, subnormal
    numbers included, so a maximum over them does not depend on how the
    device treats subnormal numbers. `from_bits` converts them back.

    Args:
      x: A float32 or float64 array.
    """
    ...

  def signbit(self, x: Any) -> Any:
    """Returns True where the sign bit of x is set, for -0.0 and subnormals too.

    Args:
      x: A float array.
    """
    ...

  def arange(self, n: int) -> Any:
    """Returns the int32 array 0, 1, ..., n - 1."""
    ...

  def is_complex(self, x: Any) -> bool:
    """Returns whether x has a complex dtype, as a Python bool."""
    ...

  def from_bits(self, x: Any, dtype: str) -> Any:
    """Returns the integer array x read as floats of dtype, bit for bit.

    Args:
      x: A 32-bit integer array for "float32", or a 64-bit integer array for
        "float64".
      dtype: "float32" or "float64".
    """
    ...


# A box is the (start, stop) pair of each axis of a shard in its global array.
Box = tuple[tuple[int, int], ...]


class DeviceBackend(Protocol):
  """What a device backend module gives `sqnr`.

  `sqnr_stats_jax` and `sqnr_stats_torch` are such modules. The reduction
  math stays in this module, written once against `ArrayOps` (the functions
  that end in `_kernel`). A device backend moves the data and compiles that
  math:
    1. `unique_shards` splits a global array into the shards to audit.
    2. `tile` cuts one tile out of a shard on its device, flattens it and pads
       it to a power-of-two length, so a compiled kernel sees few shapes. The
       kernels get the count of elements that are not padding.
    3. `compile` turns a kernel into a device function, and `fetch` copies its
       small outputs to the host, where `sqnr` adds them in float64.
    4. `read` copies one tile to the host, for the checks whose work depends
       on the values. They stay on the host.

  Attributes:
    NAME: The backend name, a key of `BACKEND_MODULES`.
    OPS: The array operations of the backend.
  """

  NAME: str
  OPS: ArrayOps

  def compute_dtype(self, dtypes: Sequence[Any], like: Any) -> str | None:
    """Returns the dtype of the kernel math for arrays of these dtypes.

    "float32" covers the 8-bit, 16-bit and 32-bit float formats and the
    integers of 16 bits or less without rounding. Other dtypes need "float64".
    A device without float64 (TPU) returns None for them, and `sqnr` then
    reads those tiles to the host.

    Args:
      dtypes: The dtypes of the kernel operands.
      like: An array on the device that runs the kernel.
    """
    ...

  def unique_shards(self, x: Any) -> Sequence[tuple[Box, Any]]:
    """Returns (box, local array) for each shard of x that this process has.

    Replicated shards with the same box come once, in the order of the first
    one. A host array or an array on one device is one shard with the full
    box. No data moves between devices.

    Args:
      x: A host array or a global array of the backend.
    """
    ...

  def tile(
      self,
      x: Any,
      sl: tuple[slice, ...],
      size: int,
      dtype: str,
      *,
      swap: bool = False,
      like: Any = None,
  ) -> Any:
    """Returns x[sl] flattened, converted and padded with zeros to `size`.

    Args:
      x: A host array or an array on one device.
      sl: The tile slices. () is the whole array.
      size: The padded length.
      dtype: The kernel dtype. A complex x becomes the complex dtype of the same
        precision.
      swap: Read the tile of x with its two minor axes swapped. sl then gives
        the slices of the swapped array.
      like: The result goes to the device of this array. A host array or None
        means the device of x, or the default device for a host x.
    """
    ...

  def compile(self, fn: Callable[..., Any], dtype: str) -> Callable[..., Any]:
    """Returns fn compiled for the device, for operands of the kernel dtype.

    The compiled function takes the tiles and the valid count n. A change of
    n or of the tile values must not compile it again.

    Args:
      fn: A kernel with `ArrayOps` and dtype bound.
      dtype: The kernel dtype.
    """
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

  def concatenate(self, xs: Sequence[Any], axis: int) -> Any:
    return np.concatenate(xs, axis=axis)

  def swapaxes(self, x: Any, axis1: int, axis2: int) -> Any:
    return np.swapaxes(x, axis1, axis2)

  def abs_bits(self, x: Any) -> Any:
    x = np.asarray(x)
    uint = _UINT_OF_SIZE[x.dtype.itemsize]
    return x.view(uint) & uint(np.iinfo(uint).max >> 1)

  def signbit(self, x: Any) -> Any:
    return np.signbit(x)

  def arange(self, n: int) -> Any:
    return np.arange(n, dtype=np.int32)

  def is_complex(self, x: Any) -> bool:
    return bool(np.iscomplexobj(x))

  def from_bits(self, x: Any, dtype: str) -> Any:
    return np.asarray(x).view(dtype)


NUMPY_OPS: ArrayOps = NumpyOps()

_UINT_OF_SIZE = types.MappingProxyType(
    {2: np.uint16, 4: np.uint32, 8: np.uint64}
)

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


# --- Device kernels ---------------------------------------------------------
#
# A function that ends in `_kernel` computes the partials of one tile on a
# device, written against `ArrayOps`. Its tiles are flat arrays of a padded
# length (`padded_size`), and n gives the count of real elements. The kernels
# use masks and `where`, never boolean indexing, so their shapes do not depend
# on the data. A function that ends in `_partials` converts the fetched
# outputs on the host, in float64, to the result of the tile function of the
# same name above.
#
# The kernels compute in float32 ("float32" kernel dtype) or float64. A float32
# kernel does not round the values of the 8-bit, 16-bit and 32-bit formats,
# but it can lose sum bits, and a device can treat subnormal numbers as zero.
# So a kernel:
#   1. reads maxima, counts and exact-equality tests from the bits of the
#      values (`ArrayOps.abs_bits`), so they are exact, subnormals included;
#   2. scales the tile by 2**-k, with k the exponent of its largest masked
#      magnitude, in exact power-of-two steps that also read subnormal inputs
#      from their bits (`_unit`);
#   3. scales each summed quantity again by the exponent of its own largest
#      magnitude, so its squares stay in the normal range;
#   4. sums with `ArrayOps.compensated_sum`, and returns the exponents, which
#      the host applies in float64.
# Only magnitudes about 2**-126 below the largest one of a tile can drop out.

# Kernel dtype -> (mantissa bits, exponent bias, integer dtype of its bits).
_KERNEL_FLOATS = types.MappingProxyType({
    "float32": (23, 127, "int32"),
    "float64": (52, 1023, "int64"),
})
# Smallest padded tile length. Larger tiles pad to the next power of two, so
# a kernel compiles for few lengths.
MIN_TILE_SIZE = 256


def padded_size(n: int) -> int:
  """Returns the padded tile length for n elements."""
  return max(MIN_TILE_SIZE, 1 << max(n - 1, 0).bit_length())


def _components(ops: ArrayOps, x: Any, dtype: str) -> Any:
  """Returns a flat tile as (size, components) in dtype, like `sqnr.as_real`."""
  if ops.is_complex(x):
    return ops.stack(
        [ops.astype(ops.real(x), dtype), ops.astype(ops.imag(x), dtype)], -1
    )
  return ops.reshape(ops.astype(x, dtype), (-1, 1))


def _valid(ops: ArrayOps, n: Any, size: int) -> Any:
  """Returns the (size, 1) mask of the first n elements."""
  return ops.reshape(ops.arange(size) < n, (-1, 1))


def _pow2(ops: ArrayOps, e: Any, dtype: str) -> Any:
  """Returns 2.0**e for an int32 array e in the normal range, from its bits."""
  nmant, bias, ibits = _KERNEL_FLOATS[dtype]
  return ops.from_bits(ops.astype(e + bias, ibits) << nmant, dtype)


def _exponent(ops: ArrayOps, bits: Any, dtype: str) -> Any:
  """Returns the int32 frexp exponent of the magnitude with these abs bits.

  Subnormal magnitudes are included. Zero gives 0.

  Args:
    ops: The array operations.
    bits: `ArrayOps.abs_bits` of an array of dtype.
    dtype: The kernel dtype.
  """
  nmant, bias, _ = _KERNEL_FLOATS[dtype]
  field = ops.astype(bits >> nmant, "int32")
  mant = bits & ((1 << nmant) - 1)
  # A subnormal is mant * 2**(1 - bias - nmant). The float of mant is exact
  # and normal, and its exponent field gives the bit length of mant.
  lead = ops.astype(ops.abs_bits(ops.astype(mant, dtype)) >> nmant, "int32")
  sub = lead - 2 * bias + 2 - nmant
  return ops.where(field > 0, field - bias + 1, ops.where(mant > 0, sub, 0))


def _unit(ops: ArrayOps, x: Any, k: Any, dtype: str) -> Any:
  """Returns x * 2**-k, exact where the result is a normal number.

  k is a frexp exponent of dtype. A subnormal x is read from its bits, so a
  device that treats subnormal inputs as zero gives the same result.

  Args:
    ops: The array operations.
    x: An array of dtype.
    k: An int32 scalar array, or an int32 array per component.
    dtype: The kernel dtype.
  """
  nmant, bias, _ = _KERNEL_FLOATS[dtype]
  half = k >> 1
  normal = x * _pow2(ops, -half, dtype) * _pow2(ops, half - k, dtype)
  bits = ops.abs_bits(x)
  mant = bits & ((1 << nmant) - 1)
  e = (1 - bias - nmant) - k
  # Results below the normal range are 0, as on a device that flushes them.
  ok = e + nmant >= 1 - bias
  e = ops.where(ok, e, 0)
  h = e >> 1
  sub = (
      ops.astype(mant, dtype) * _pow2(ops, h, dtype) * _pow2(ops, e - h, dtype)
  )
  sub = ops.where(ok, sub, 0.0)
  sub = ops.where(ops.signbit(x), -sub, sub)
  return ops.where((bits >> nmant) == 0, sub, normal)


def _max_bits(ops: ArrayOps, x: Any, mask: Any, axis: Any = None) -> Any:
  """Returns the largest `abs_bits` of x over mask, 0 where mask is empty."""
  return ops.max(ops.where(mask, ops.abs_bits(x), 0), axis)


def _tile_exponent(
    ops: ArrayOps, dtype: str, mask: Any, *xs: Any, axis: Any = None
) -> Any:
  """Returns the exponent of the largest masked magnitude of all xs.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    mask: The elements to read.
    *xs: Arrays of dtype, of the shape of mask.
    axis: The axes of the maximum. None gives one exponent for the tile, and 0
      gives one exponent per component of a (size, components) tile.
  """
  bits = _max_bits(ops, xs[0], mask, axis)
  for x in xs[1:]:
    bits = ops.maximum(bits, _max_bits(ops, x, mask, axis))
  return _exponent(ops, bits, dtype)


def _units(
    ops: ArrayOps, dtype: str, mask: Any, *xs: Any, axis: Any = None
) -> tuple[Any, list[Any]]:
  """Returns (k, [x * 2**-k where mask else 0 for each x]) with a shared k.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    mask: The elements to read.
    *xs: Arrays of dtype, of the shape of mask.
    axis: The axes of the exponent, as in `_tile_exponent`.
  """
  k = _tile_exponent(ops, dtype, mask, *xs, axis=axis)
  return k, [ops.where(mask, _unit(ops, x, k, dtype), 0.0) for x in xs]


def _rescaled(
    ops: ArrayOps, dtype: str, u: Any, mask: Any, axis: Any = None
) -> tuple[Any, Any]:
  """Returns (u * 2**-j where mask else 0, j), j the exponent of max |u|.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    u: An array of dtype, of the shape of mask.
    mask: The elements to read.
    axis: The axes of the exponent, as in `_tile_exponent`.
  """
  j = _tile_exponent(ops, dtype, mask, u, axis=axis)
  return ops.where(mask, _unit(ops, u, j, dtype), 0.0), j


def _sum_sq(ops: ArrayOps, u: Any, axis: Any = None) -> tuple[Any, Any]:
  return ops.compensated_sum(u * u, axis)


def _bits_differ(ops: ArrayOps, a: Any, b: Any) -> Any:
  """Returns True where a != b, from the bits. 0.0 equals -0.0."""
  a_bits, b_bits = ops.abs_bits(a), ops.abs_bits(b)
  return (a_bits != b_bits) | (
      (ops.signbit(a) != ops.signbit(b)) & (a_bits > 0)
  )


def _bits_to_float(bits: Any, dtype: str) -> float:
  """Returns the float of a fetched `ArrayOps.abs_bits` scalar."""
  ibits = _KERNEL_FLOATS[dtype][2]
  return float(np.asarray(bits).astype(ibits).view(dtype))


def _host_sum(pair: Sequence[Any], exp2: Any) -> Any:
  """Returns (hi + lo) * 2**exp2 in float64 from a fetched compensated sum."""
  hi, lo = pair
  total = np.asarray(hi, np.float64) + np.asarray(lo, np.float64)
  return np.ldexp(total, np.asarray(exp2).astype(np.int32))


def scan_kernel(ops: ArrayOps, dtype: str, n: Any, r: Any, c: Any) -> Any:
  """Device form of `scan_tile`, for `scan_partials`."""
  valid = _valid(ops, n, r.shape[0])
  r, c = _components(ops, r, dtype), _components(ops, c, dtype)
  inf = float("inf")
  mismatch = (
      (ops.isnan(r) != ops.isnan(c))
      | ((r == inf) != (c == inf))
      | ((r == -inf) != (c == -inf))
  )
  f = valid & ops.isfinite(r) & ops.isfinite(c)
  return (
      ops.sum(valid & mismatch),
      ops.sum(f),
      ops.sum(ops.all(f, -1)),
      _max_bits(ops, r, f),
      _max_bits(ops, c, f),
  )


def scan_partials(
    out: Sequence[Any], n: int, components: int, dtype: str
) -> ScanTile | None:
  """Returns the `scan_tile` result from the outputs of `scan_kernel`.

  Args:
    out: The fetched kernel outputs.
    n: The count of elements of the tile.
    components: 2 for a complex tile, else 1.
    dtype: The kernel dtype.
  """
  n_mismatch, n_f, n_el, r_bits, c_bits = out
  if int(n_mismatch):
    return None
  n_f, size = int(n_f), n * components
  if not n_f:
    return ScanTile(0, 0, size, 0.0, 0.0)
  return ScanTile(
      n_finite=n_f,
      n_elements=int(n_el),
      n_non_finite=size - n_f,
      ref_max=_bits_to_float(r_bits, dtype),
      cand_max=_bits_to_float(c_bits, dtype),
  )


def core_kernel(ops: ArrayOps, dtype: str, n: Any, r: Any, c: Any) -> Any:
  """Device form of `core_tile`, for `core_partials`."""
  valid = _valid(ops, n, r.shape[0])
  r, c = _components(ops, r, dtype), _components(ops, c, dtype)
  f = valid & ops.isfinite(r) & ops.isfinite(c)
  k, (y, cu) = _units(ops, dtype, f, r, c)
  e = cu - y
  ys, ky = _rescaled(ops, dtype, y, f)
  cs, kc = _rescaled(ops, dtype, cu, f)
  es, ke = _rescaled(ops, dtype, e, f)
  # Per-component (n, minimum, mean, m2) of (y, c, e) over the elements whose
  # components are all finite. The kernel centers with its float mean mu, and
  # `core_partials` corrects m2 to the exact mean.
  fel = ops.reshape(ops.all(f, -1), (-1, 1))
  m3 = ops.reshape(fel, (1, -1, 1))
  st = ops.stack([y, cu, e], 0)
  n_el = ops.sum(fel)
  minimum = ops.min(ops.where(m3, st, 2.0), 1)
  dv = ops.where(m3, st - ops.reshape(minimum, (3, 1, -1)), 0.0)
  s1 = ops.compensated_sum(dv, 1)
  mu = (s1[0] + s1[1]) / ops.astype(ops.maximum(n_el, 1), dtype)
  dd = dv - ops.reshape(mu, (3, 1, -1))
  scaled = [_rescaled(ops, dtype, dd[i], fel) for i in range(3)]
  dds = ops.stack([s for s, _ in scaled], 0)
  kd = ops.stack([j for _, j in scaled], 0)
  sig, err = _sum_sq(ops, ys), _sum_sq(ops, es)
  # A real tile has fel == f, and ys and es are already 0 outside f, so the
  # element sums equal sig and err. Reuse them: an eager backend does not
  # remove repeated work the way a compiler does.
  ky_el, ke_el, sig_el, err_el = ky, ke, sig, err
  if r.shape[-1] > 1:
    # A complex element with one non-finite component is in f but not in fel.
    # Its finite component can set ky and ke far above the elements in fel,
    # and their float squares then flush to 0. Rescale over fel instead.
    ys_el, ky_el = _rescaled(ops, dtype, y, fel)
    es_el, ke_el = _rescaled(ops, dtype, e, fel)
    # `_rescaled` already sets 0 outside fel.
    sig_el, err_el = _sum_sq(ops, ys_el), _sum_sq(ops, es_el)
  return (
      ops.sum(f),
      k,
      ops.sum(f & _bits_differ(ops, r, c)),
      _max_bits(ops, e, f),
      (ky, kc, ke),
      sig,
      err,
      ops.compensated_sum(es * ys),
      _sum_sq(ops, cs),
      ops.compensated_sum(cs * ys),
      n_el,
      (ky_el, ke_el),
      sig_el,
      err_el,
      minimum,
      s1,
      mu,
      kd,
      _sum_sq(ops, dds, 1),
  )


def core_partials(
    out: Sequence[Any], shift: int, dtype: str
) -> CoreTile | None:
  """Returns the `core_tile` result from the outputs of `core_kernel`.

  Args:
    out: The fetched kernel outputs.
    shift: The prescale exponent of the leaf.
    dtype: The kernel dtype.
  """
  (n_f, k, n_diff, e_bits, (ky, kc, ke), sig, err, ey, csq, cy, n_el,
   (ky_el, ke_el), sig_el, err_el, minimum, s1, mu, kd,
   s2) = out  # pyformat: disable
  if not int(n_f):
    return None
  base = int(k) - shift
  ky, kc, ke = int(ky), int(kc), int(ke)
  max_e = 0.0
  if int(n_diff):
    # A difference below the range of the scaled tile is still not 0.
    max_e = max(
        float(np.ldexp(_bits_to_float(e_bits, dtype), base)),
        float(np.finfo(np.float64).smallest_subnormal),
    )
  element = None
  if n_el := int(n_el):
    mean = _host_sum(s1, 0) / float(n_el)
    m2 = _host_sum(s2, 2 * np.asarray(kd)[:, None])
    m2 = np.maximum(m2 - n_el * np.square(mean - np.asarray(mu, np.float64)), 0)
    element = ElementTile(
        sig=float(_host_sum(sig_el, 2 * (base + int(ky_el)))),
        err=float(_host_sum(err_el, 2 * (base + int(ke_el)))),
        n=n_el,
        minimum=np.ldexp(np.asarray(minimum, np.float64), base),
        mean=np.ldexp(mean, base),
        m2=np.ldexp(m2, 2 * base),
    )
  return CoreTile(
      max_abs_err=max_e,
      sig=float(_host_sum(sig, 2 * (base + ky))),
      err=float(_host_sum(err, 2 * (base + ke))),
      sum_ey=float(_host_sum(ey, 2 * base + ke + ky)),
      cand_sq=float(_host_sum(csq, 2 * (base + kc))),
      sum_cy=float(_host_sum(cy, 2 * base + kc + ky)),
      element=element,
  )


def view_max_kernel(ops: ArrayOps, dtype: str, n: Any, r: Any, x: Any) -> Any:
  """Device form of `view_max_tile`, for `view_max_partials`."""
  valid = _valid(ops, n, r.shape[0])
  r, x = _components(ops, r, dtype), _components(ops, x, dtype)
  rf = valid & ops.isfinite(r)
  return ops.sum(rf), ops.sum(rf & ~ops.isfinite(x)), _max_bits(ops, x, rf)


def view_max_partials(out: Sequence[Any], dtype: str) -> float | None:
  """Returns the `view_max_tile` result from `view_max_kernel` outputs."""
  n_rf, n_bad, bits = out
  if not int(n_rf):
    return 0.0
  if int(n_bad):
    return None
  return _bits_to_float(bits, dtype)


def v1_delta_kernel(
    ops: ArrayOps, dtype: str, n: Any, r: Any, x: Any, c: Any
) -> Any:
  """Device form of `v1_delta_tile`, for `v1_delta_partials`."""
  valid = _valid(ops, n, r.shape[0])
  r, x, c = (_components(ops, a, dtype) for a in (r, x, c))
  m = valid & ops.isfinite(r)
  k, (y, xu, cu) = _units(ops, dtype, m, r, x, c)
  ys, ky = _rescaled(ops, dtype, y, m)
  drs, kr = _rescaled(ops, dtype, y - xu, m)
  dcs, kc = _rescaled(ops, dtype, cu - y, m)
  return (
      ops.sum(m),
      k,
      (ky, kr, kc),
      _sum_sq(ops, ys),
      _sum_sq(ops, drs),
      _sum_sq(ops, dcs),
  )


def v1_delta_partials(
    out: Sequence[Any], psi: int
) -> tuple[float, float, float] | None:
  """Returns `v1_delta_tile` sums, or None for a tile without a finite y."""
  n_m, k, (ky, kr, kc), rsig, dsig, derr = out
  if not int(n_m):
    return None
  base = int(k) - psi
  return (
      float(_host_sum(rsig, 2 * (base + int(ky)))),
      float(_host_sum(dsig, 2 * (base + int(kr)))),
      float(_host_sum(derr, 2 * (base + int(kc)))),
  )


def dc_delta_ref_kernel(
    ops: ArrayOps, dtype: str, n: Any, r: Any, x: Any
) -> Any:
  """Device form of `dc_delta_ref_tile`, for `dc_delta_ref_partials`."""
  valid = _valid(ops, n, r.shape[0])
  r, x = _components(ops, r, dtype), _components(ops, x, dtype)
  m = valid & ops.isfinite(r)
  # The sums are per component, so each component gets its own exponents. A
  # shared exponent would scale a small imaginary part of a complex tile
  # below the normal range, and its squares would flush to 0.
  k, (y, xu) = _units(ops, dtype, m, r, x, axis=0)
  # d = y - x as d_hi + d_lo without rounding (TwoSum), so that sum(d) keeps
  # the bits that the float64 host sum keeps.
  d_hi = y - xu
  bb = d_hi - y
  d_lo = (y - (d_hi - bb)) + (-xu - bb)
  ys, ky = _rescaled(ops, dtype, y, m, axis=0)
  ds, kd = _rescaled(ops, dtype, d_hi, m, axis=0)
  dl = ops.where(m, _unit(ops, d_lo, kd, dtype), 0.0)
  return (
      ops.sum(m, 0),
      k,
      (ky, kd),
      ops.compensated_sum(ds, 0),
      ops.compensated_sum(dl, 0),
      _sum_sq(ops, ys, 0),
      _sum_sq(ops, ds, 0),
  )


def dc_delta_ref_partials(
    out: Sequence[Any], psi: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Returns the `dc_delta_ref_tile` sums from `dc_delta_ref_kernel`."""
  cnt, k, (ky, kd), sd_hi, sd_lo, sy2, sd2 = out
  # The exponents are per component.
  base = np.asarray(k, np.int64) - psi
  ky, kd = np.asarray(ky, np.int64), np.asarray(kd, np.int64)
  return (
      np.asarray(cnt, np.float64),
      _host_sum(sd_hi, base + kd) + _host_sum(sd_lo, base + kd),
      _host_sum(sy2, 2 * (base + ky)),
      _host_sum(sd2, 2 * (base + kd)),
  )


def oracle_non_finite_kernel(
    ops: ArrayOps, dtype: str, n: Any, r: Any, o: Any
) -> Any:
  """Device form of `oracle_non_finite_tile`. Returns the count."""
  valid = _valid(ops, n, r.shape[0])
  r, o = _components(ops, r, dtype), _components(ops, o, dtype)
  inf = float("inf")
  bad = (
      (ops.isnan(r) & ~ops.isnan(o))
      | ((r == inf) & (o != inf))
      | ((r == -inf) & (o != -inf))
  )
  return ops.sum(valid & bad)


def oracle_max_kernel(ops: ArrayOps, dtype: str, n: Any, o: Any) -> Any:
  """Device form of `oracle_max_tile`. Returns the bits of the maximum."""
  valid = _valid(ops, n, o.shape[0])
  o = _components(ops, o, dtype)
  return _max_bits(ops, o, valid & ops.isfinite(o))


def oracle_sums_kernel(
    ops: ArrayOps, dtype: str, n: Any, o: Any, r: Any, c: Any
) -> Any:
  """Device form of `oracle_sums_tile`, for `oracle_sums_partials`."""
  valid = _valid(ops, n, o.shape[0])
  o, r, c = (_components(ops, a, dtype) for a in (o, r, c))
  fd = valid & ops.isfinite(r) & ops.isfinite(c)
  fo = ops.isfinite(o)
  f = fd & fo
  k, (ou, yu, cu) = _units(ops, dtype, f, o, r, c)
  os_, ko = _rescaled(ops, dtype, ou, f)
  dcs, kc = _rescaled(ops, dtype, cu - ou, f)
  drs, kr = _rescaled(ops, dtype, yu - ou, f)
  return (
      ops.sum(fd & ~fo),
      ops.sum(f),
      k,
      (ko, kc, kr),
      _sum_sq(ops, os_),
      _sum_sq(ops, dcs),
      _sum_sq(ops, drs),
  )


def oracle_sums_partials(
    out: Sequence[Any], shift: int
) -> tuple[int, tuple[float, float, float] | None]:
  """Returns the `oracle_sums_tile` result from `oracle_sums_kernel`."""
  n_bad, n_f, k, (ko, kc, kr), o_sig, e_c, e_r = out
  if not int(n_f):
    return int(n_bad), None
  base = int(k) - shift
  return int(n_bad), (
      float(_host_sum(o_sig, 2 * (base + int(ko)))),
      float(_host_sum(e_c, 2 * (base + int(kc)))),
      float(_host_sum(e_r, 2 * (base + int(kr)))),
  )


# --- Window correlation of the derived checks --------------------------------
#
# `dc_window_corr_kernel` gives the window sums of the AC-correlation check of
# `sqnr._dc_tile_corr` for one row tile. Its shapes depend on the tile layout
# (rows, length, plane), so the layout is a static argument of the kernel.
# The tile is read in the same layout as `sqnr._dc_tile`: (rows, length,
# components), with the rows of the (plane, length) planes of the tile one
# after the other.

# ArrayOps methods that the window kernel needs beyond the other kernels. A
# backend without them takes the host path (`DeviceRunner.supports`).
DC_WINDOW_CORR_OPS = ("concatenate", "swapaxes")
# Exponent of the elements that `sqnr._dc_var` gives no binade: far below
# every float exponent, and 4 times it still fits in int32.
_DC_LOW_EXPONENT = -(1 << 20)
# The window kernel needs each nonzero |x| of a tile at or above
# 2**(k - _DC_UNIT_RANGE), with k the frexp exponent of the largest one. The
# differences of the scaled values are then normal float32 numbers. A tile
# outside this range goes to the host.
_DC_UNIT_RANGE = 100
# Rows per transform of the two flat outputs of `dc_window_corr_kernel`, each
# row of shape (windows, components). See `_dc_window_sums` for the order.
# One output per dtype keeps the kernel at two device buffers per tile: many
# small buffers make the dispatch, the fetch and the free of each tile slow.
_DC_FLOAT_SUMS = 32
_DC_INT_SUMS = 8
# The relative rounding bound of the float32 terms of the residual sum of
# `dc_window_corr_partials`: 2 eps of float32. The terms have one rounding
# per product and compensated sums, so their error is below eps32 times their
# size.
_DC_RSS_ROUND_EPS = 2.0 * float(np.finfo(np.float32).eps)
# The float32 error e = c - y of the kernel drops a rounding remainder when c
# and y are far apart (for example an offset). A tile whose remainder energy
# is above this value squared times the error sum that the window SNR uses
# (rss where the error-sum form applies, else sum(de**2)) goes to the host,
# which computes e in float64. By the Sterbenz lemma the remainder is 0 when
# c / y is in [1/2, 2].
_DC_LOST_ERROR_EPS = float(np.finfo(np.float32).eps)
# The diff and plaquette transforms take float32 differences of e, which round
# even when e is exact, and can then drop the AC error (for example an
# alternating column offset). A tile goes to the host when the remainder
# energy of these differences is above _DC_DIFF_LOST_TOL times the error sum
# that the window SNR uses, plus _DC_DIFF_ROUND_FLOOR * eps32**2 times the
# centered sum of e**2. Honest rounding gives a remainder energy of about
# eps32**2 / 6 times that sum, far below the floor, and a value inside the
# bound changes the error sum by less than about 2**-9 of its size or of the
# float32 rounding of e.
_DC_DIFF_LOST_TOL = 2.0**-20
_DC_DIFF_ROUND_FLOOR = 256.0


class DcWindowSums(NamedTuple):
  """The window sums of one correlation transform of a tile.

  The sums are float64, in the prescaled units of `sqnr` (2**-shift), with one
  row per window and one column per component. dy, dc and de are the values
  of the transformed reference, candidate and error e = c - y, centered on
  the window.

  Attributes:
    kind: "centered", "diff" or "plaquette".
    terms: The count of elements that enter one transformed value (1, 2 or 4).
    cnt: Sample count of each window, shape (windows,).
    syy: sum(dy**2).
    scc: sum(dc**2).
    syc: sum(dy dc).
    see: sum(de**2).
    sey: sum(de dy). The gain sum(de (dc + dy)) = scc - syy is 2 sey + see,
      without the cancellation of scc - syy.
    srr: The residual sum of squares of de regressed on dy, see - sey**2 / syy,
      without the cancellation of that difference. It is 1 - r**2 times syy (1 +
      b) when the error is mostly a gain.
    q: Window sum of the rounding variance u**2 / 12 of `sqnr._dc_var`
      (uncapped), summed over the elements that enter each transformed value.
    y2: The same sum for y**2.
  """

  kind: str
  terms: int
  cnt: np.ndarray
  syy: np.ndarray
  scc: np.ndarray
  syc: np.ndarray
  see: np.ndarray
  sey: np.ndarray
  srr: np.ndarray
  q: np.ndarray
  y2: np.ndarray


def dc_tile_layout(shape: Sequence[int]) -> tuple[int, int, int]:
  """Returns (rows, length, plane) of a row tile of this shape.

  The layout is that of `sqnr._dc_tile`: length is the last axis, plane is
  axis -2 (1 for a leaf with fewer than two axes), and rows covers every axis
  but the last.

  Args:
    shape: The tile shape, without a component axis.
  """
  if not shape:
    return 1, 1, 1
  if len(shape) == 1:
    return 1, int(shape[0]), 1
  return math.prod(shape[:-1]), int(shape[-1]), int(shape[-2])


def dc_window_transforms(rows: int, length: int) -> list[tuple[str, int]]:
  """Returns (kind, terms) of each correlation transform of a tile layout.

  The order is the order of `sqnr._dc_transforms`: centered, first difference,
  centered and first difference on the transposed tile, then the mixed
  difference.

  Args:
    rows: Rows of the tile.
    length: Row length.
  """
  out = [("centered", 1)]
  if length >= 2:
    out.append(("diff", 2))
  if rows >= 2:
    out += [("centered", 1), ("diff", 2)]
    if length >= 2:
      out.append(("plaquette", 4))
  return out


def _scale_pow2(ops: ArrayOps, x: Any, j: Any, dtype: str) -> Any:
  """Returns x * 2**-j for normal x. Results below the normal range can be 0."""
  half = j >> 1
  return x * _pow2(ops, -half, dtype) * _pow2(ops, half - j, dtype)


def _windows(ops: ArrayOps, a: Any, w: int) -> Any:
  """`sqnr._window_chunks` for a static length: windows of w on axis 0.

  Args:
    ops: The array operations.
    a: An array with the window axis first.
    w: The window length.

  Returns:
    Shape (windows, w) + a.shape[1:], or a[None] when a.shape[0] <= w. The
    last window overlaps the one before it.
  """
  n = a.shape[0]
  if n <= w:
    return a[None]
  nf = (n // w) * w
  out = ops.reshape(a[:nf], (-1, w) + tuple(a.shape[1:]))
  if nf == n:
    return out
  return ops.concatenate([out, a[n - w :][None]], 0)


def _dc_rounding_exponent(
    ops: ArrayOps,
    bits: Any,
    e: Any,
    fmts: Sequence[tuple[int, int, int, int]],
    dtype: str,
) -> Any:
  """Returns ex of `sqnr._dc_var` (uncapped) before the prescale.

  v = 2**(2 (ex - shift)) / 12 is the rounding variance of each component,
  with shift the prescale exponent.

  Args:
    ops: The array operations.
    bits: `ArrayOps.abs_bits` of the raw reference, 0 outside the mask, shape
      (rows, length, components).
    e: The frexp exponent of the same values.
    fmts: (nmant, minexp, emax, block) of each rounding format.
    dtype: The kernel dtype.
  """
  rows, length = bits.shape[0], bits.shape[1]
  low = _DC_LOW_EXPONENT
  e_y = ops.where(bits > 0, e - 1, low)
  ex = e_y * 0 + low
  for nmant, minexp, emax, blk in fmts:
    if not blk:
      ex = ops.maximum(ex, ops.maximum(e_y, minexp) - nmant)
      continue
    nb = -(-length // blk)
    a_el = ops.pad_to(ops.max(bits, -1), (rows, nb * blk))
    amax = ops.max(ops.reshape(a_el, (rows, nb, blk)), -1)
    e_amax = ops.where(amax > 0, _exponent(ops, amax, dtype) - 1 - emax, low)
    zeros = ops.reshape(ops.arange(nb * blk) * 0, (1, nb, blk))
    e_s = ops.reshape(ops.reshape(e_amax, (rows, nb, 1)) + zeros, (rows, -1))
    e_s = ops.reshape(e_s[:, :length], (rows, length, 1))
    # The top binade of a block saturates, so its step counts double.
    top = ops.astype(e_y >= e_s + emax, "int32")
    ex = ops.maximum(ex, ops.maximum(e_y, e_s + minexp) - nmant + top)
  return ex


def _dc_window_sums(
    ops: ArrayOps,
    dtype: str,
    *,
    ty: Any,
    tc: Any,
    te: Any,
    te_lo: Any,
    te_dlo: Any,
    v_terms: Sequence[Any],
    y_terms: Sequence[Any],
    tm: Any,
    window: int,
) -> tuple[Any, ...]:
  """Returns the window sums of one transform, for `dc_window_corr_partials`.

  The result is (floats, ints), two flat arrays of _DC_FLOAT_SUMS and
  _DC_INT_SUMS rows of shape (windows, components): the compensated sums of
  y, c and e, their float means, the compensated sums of dy dy, dc dc, dy dc,
  de de and de dy, the slope gam, the compensated sums of res res and res dy,
  q, y2, the centered remainder of e and the centered remainder of the
  differences of e (floats), then the count and the exponents of dy, dc, de,
  q, y2 and the two remainders (ints).

  Each summed quantity is scaled by the exponent of its largest magnitude in
  the window, so a window of small values keeps its bits. The kernel centers
  with its float mean mu, and the host corrects the sums to the exact mean.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    ty: The transformed scaled reference, shape core + (components,).
    tc: The transformed scaled candidate, same shape.
    te: The transformed scaled error, same shape.
    te_lo: The same transform of the rounding remainder of e (TwoSum), same
      shape.
    te_dlo: The rounding remainder of the float32 differences that form te from
      e (TwoSum), same shape. 0 for the centered transforms.
    v_terms: The exponents 2 (ex - k) of the rounding variance of each element
      that enters a transformed value, each of the shape of ty.
    y_terms: The scaled reference values that enter a transformed value.
    tm: The mask of the transformed values, shape core.
    window: The window length.
  """
  kc = ty.shape[-1]

  def win(t: Any) -> Any:
    return _windows(ops, ops.reshape(t, (-1, kc)), window)

  mw = _windows(ops, ops.reshape(tm, (-1,)), window)
  n_w, w = mw.shape[0], mw.shape[1]
  mk = ops.reshape(mw, (n_w, w, 1))
  cnt = ops.sum(mw, 1)
  den = ops.reshape(ops.astype(ops.maximum(cnt, 1), dtype), (n_w, 1))

  def centered(t: Any) -> tuple[Any, ...]:
    tw = ops.where(mk, win(t), 0.0)
    s = ops.compensated_sum(tw, 1)
    mu = (s[0] + s[1]) / den
    d = ops.where(mk, tw - ops.reshape(mu, (n_w, 1, kc)), 0.0)
    j = _tile_exponent(ops, dtype, mk, d, axis=1)
    ds = ops.where(mk, _scale_pow2(ops, d, ops.reshape(j, (n_w, 1, kc)), dtype),
                   0.0)  # pyformat: disable
    return s, mu, j, ds

  s_y, mu_y, j_y, dys = centered(ty)
  s_c, mu_c, j_c, dcs = centered(tc)
  s_e, mu_e, j_e, des = centered(te)
  _, _, j_lo, dlos = centered(te_lo)
  _, _, j_dl, ddls = centered(te_dlo)
  syy, sey = _sum_sq(ops, dys, 1), ops.compensated_sum(des * dys, 1)
  # The residual of de regressed on dy, in the frame of de. A gain error
  # (c = (1 + g) y plus rounding) leaves only the rounding in it, so its sum
  # of squares keeps the bits that see - sey**2 / syy loses.
  syy_f, sey_f = syy[0] + syy[1], sey[0] + sey[1]
  gam = ops.where(syy_f > 0, sey_f / ops.maximum(syy_f, 1e-30), 0.0)
  res = ops.where(mk, des - ops.reshape(gam, (n_w, 1, kc)) * dys, 0.0)
  # The rounding variance in the frame of the largest one of the window. A
  # term 2**-126 below it adds nothing to the float32 sum, so it is 0.
  evw = [win(t) for t in v_terms]
  e_max = evw[0]
  for t in evw[1:]:
    e_max = ops.maximum(e_max, t)
  j_q = ops.max(ops.where(mk, e_max, _DC_LOW_EXPONENT), 1)
  jq = ops.reshape(j_q, (n_w, 1, kc))
  q = 0.0
  for t in evw:
    d = t - jq
    d_ok = ops.where(d > 0, 0, ops.where(d < -126, -126, d))
    q = q + ops.where(d >= -126, _pow2(ops, d_ok, dtype), 0.0)
  q = ops.where(mk, q, 0.0)
  yw = [win(t) for t in y_terms]
  j_r = _tile_exponent(ops, dtype, mk, *yw, axis=1)
  jr = ops.reshape(j_r, (n_w, 1, kc))
  y2 = 0.0
  for t in yw:
    u = ops.where(mk, _scale_pow2(ops, t, jr, dtype), 0.0)
    y2 = y2 + u * u
  floats = [*s_y, *s_c, *s_e, mu_y, mu_c, mu_e, *syy]
  floats += [*_sum_sq(ops, dcs, 1), *ops.compensated_sum(dcs * dys, 1)]
  floats += [*_sum_sq(ops, des, 1), *sey, gam, *_sum_sq(ops, res, 1)]
  floats += [*ops.compensated_sum(res * dys, 1), *ops.compensated_sum(q, 1)]
  floats += [*ops.compensated_sum(y2, 1), *_sum_sq(ops, dlos, 1)]
  floats += [*_sum_sq(ops, ddls, 1)]
  cnt_k = ops.reshape(ops.astype(cnt, "int32"), (n_w, 1)) + j_y * 0
  ints = [cnt_k, j_y, j_c, j_e, j_q, j_r, j_lo, j_dl]
  # `_dc_unpack` reads the rows at fixed offsets.
  if len(floats) != _DC_FLOAT_SUMS or len(ints) != _DC_INT_SUMS:
    raise AssertionError(
        f"window sums pack {len(floats)} float and {len(ints)} int rows,"
        f" not {_DC_FLOAT_SUMS} and {_DC_INT_SUMS}"
    )
  return (
      ops.reshape(ops.stack([ops.astype(f, dtype) for f in floats], 0), (-1,)),
      ops.reshape(ops.stack([ops.astype(i, "int32") for i in ints], 0), (-1,)),
  )


def _dc_two_diff(a: Any, b: Any) -> tuple[Any, Any]:
  """Returns a - b as (hi, lo) without rounding (TwoSum)."""
  hi = a - b
  bb = hi - a
  return hi, (a - (hi - bb)) + (-b - bb)


def _dc_diff(t: Any) -> Any:
  """Returns the first difference of t along axis 1."""
  return t[:, 1:] - t[:, :-1]


def _dc_mixed(t: Any) -> Any:
  """Returns the 2-D mixed difference of t on axes 0 and 1."""
  # Two first differences, then their difference: each step subtracts values
  # of about the same size, so a smooth tile keeps its bits.
  return (t[1:, 1:] - t[1:, :-1]) - (t[:-1, 1:] - t[:-1, :-1])


def _dc_pair(t: Any) -> list[Any]:
  """Returns the two terms of `_dc_diff`."""
  return [t[:, 1:], t[:, :-1]]


def _dc_corners(t: Any) -> list[Any]:
  """Returns the four terms of `_dc_mixed`."""
  return [t[1:, 1:], t[1:, :-1], t[:-1, 1:], t[:-1, :-1]]


def dc_window_corr_kernel(
    ops: ArrayOps,
    dtype: str,
    n: Any,
    r: Any,
    c: Any,
    *,
    rows: int,
    length: int,
    plane: int,
    fmts: tuple[tuple[int, int, int, int], ...],
    window: int,
) -> Any:
  """Device form of the window sums of `sqnr._dc_tile_corr`.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    n: The element count of the tile, rows * length.
    r: The flat reference tile.
    c: The flat candidate tile.
    rows: Rows of the tile layout (`dc_tile_layout`).
    length: Row length.
    plane: Rows per plane.
    fmts: (nmant, minexp, emax, block) of each rounding format, as
      `sqnr._dc_formats` gives them.
    window: The window length.

  Returns:
    (floats, ints), two flat arrays. ints starts with the count of values
    outside the range and the scale exponent k of each component. Then come
    the outputs of `_dc_window_sums` for each transform of
    `dc_window_transforms`. `_dc_unpack` splits them.
  """
  del n  # Unused: the layout gives the count.
  size = rows * length
  r = _components(ops, r, dtype)[:size]
  c = _components(ops, c, dtype)[:size]
  kc = r.shape[-1]
  r = ops.reshape(r, (rows, length, kc))
  c = ops.reshape(c, (rows, length, kc))
  m = ops.all(ops.isfinite(r) & ops.isfinite(c), -1)
  mk = ops.reshape(m, (rows, length, 1))
  r_bits = ops.where(mk, ops.abs_bits(r), 0)
  c_bits = ops.where(mk, ops.abs_bits(c), 0)
  # One scale per component, so a small component keeps its range.
  k = _exponent(
      ops,
      ops.maximum(ops.max(r_bits, (0, 1)), ops.max(c_bits, (0, 1))),
      dtype,
  )
  e_r = _exponent(ops, r_bits, dtype)
  e_c = _exponent(ops, c_bits, dtype)
  lim = k - (_DC_UNIT_RANGE - 1)
  bad = ops.sum(((r_bits > 0) & (e_r < lim)) | ((c_bits > 0) & (e_c < lim)))
  y = ops.where(mk, _unit(ops, r, k, dtype), 0.0)
  cu = ops.where(mk, _unit(ops, c, k, dtype), 0.0)
  # e = cu - y as e + e_lo without rounding (TwoSum). The host checks that the
  # remainder e_lo is negligible next to the window sums (see
  # `dc_window_corr_partials`).
  e, e_lo = _dc_two_diff(cu, y)
  e_lo = ops.where(mk, e_lo, 0.0)
  ev = 2 * (_dc_rounding_exponent(ops, r_bits, e_r, fmts, dtype) - k)
  specs = [(y, cu, e, e_lo, 0.0 * e, [ev], [y], m)]
  # The differences of e are the same values as _dc_diff(e) and _dc_mixed(e),
  # with their rounding remainders for the host check.
  ed, ed_lo = _dc_two_diff(e[:, 1:], e[:, :-1])
  if length >= 2:
    specs.append((
        _dc_diff(y),
        _dc_diff(cu),
        ed,
        _dc_diff(e_lo),
        ed_lo,
        _dc_pair(ev),
        _dc_pair(y),
        m[:, 1:] & m[:, :-1],
    ))
  if rows >= 2:
    # same_plane[i] is True when rows i and i + 1 are in the same plane.
    same_plane = (ops.arange(rows - 1) + 1) % plane != 0
    yt, ct, et, lt, evt = (ops.swapaxes(t, 0, 1) for t in (y, cu, e, e_lo, ev))
    mt = ops.swapaxes(m, 0, 1)
    specs.append((yt, ct, et, lt, 0.0 * et, [evt], [yt], mt))
    edt, edt_lo = _dc_two_diff(et[:, 1:], et[:, :-1])
    specs.append((
        _dc_diff(yt),
        _dc_diff(ct),
        edt,
        _dc_diff(lt),
        edt_lo,
        _dc_pair(evt),
        _dc_pair(yt),
        mt[:, 1:] & mt[:, :-1] & same_plane,
    ))
    if length >= 2:
      m4 = m[1:, 1:] & m[1:, :-1] & m[:-1, 1:] & m[:-1, :-1]
      em, em_lo = _dc_two_diff(ed[1:], ed[:-1])
      specs.append((
          _dc_mixed(y),
          _dc_mixed(cu),
          em,
          _dc_mixed(e_lo),
          em_lo + (ed_lo[1:] - ed_lo[:-1]),
          _dc_corners(ev),
          _dc_corners(y),
          m4 & ops.reshape(same_plane, (-1, 1)),
      ))
  sums = [
      _dc_window_sums(
          ops,
          dtype,
          ty=ty,
          tc=tc,
          te=te,
          te_lo=tl,
          te_dlo=td,
          v_terms=v_t,
          y_terms=y_t,
          tm=tm,
          window=window,
      )
      for ty, tc, te, tl, td, v_t, y_t, tm in specs
  ]
  head = [ops.reshape(ops.astype(bad, "int32"), (1,)), ops.astype(k, "int32")]
  return (
      ops.concatenate([f for f, _ in sums], 0),
      ops.concatenate(head + [i for _, i in sums], 0),
  )


def _dc_window_count(n: int, window: int) -> int:
  """Returns the window count of `_windows` for n values."""
  return 1 if n <= window else -(-n // window)


def _dc_transform_sizes(rows: int, length: int) -> list[int]:
  """Returns the value count of each transform of `dc_window_transforms`."""
  out = [rows * length]
  if length >= 2:
    out.append(rows * (length - 1))
  if rows >= 2:
    out += [rows * length, length * (rows - 1)]
    if length >= 2:
      out.append((rows - 1) * (length - 1))
  return out


def _dc_unpack(
    out: Sequence[Any], *, rows: int, length: int, window: int
) -> tuple[bool, np.ndarray, list[tuple[Any, ...]]]:
  """Splits the two flat outputs of `dc_window_corr_kernel`.

  Args:
    out: The fetched (floats, ints) of the kernel.
    rows: Rows of the tile layout.
    length: Row length.
    window: The window length.

  Returns:
    (a value is outside the range, k, the sums of each transform in the
    order that `_dc_window_sums` gives them).
  """
  floats = np.asarray(out[0])
  ints = np.asarray(out[1])
  sizes = _dc_transform_sizes(rows, length)
  counts = [_dc_window_count(n, window) for n in sizes]
  kc = (ints.shape[0] - 1) // (1 + _DC_INT_SUMS * sum(counts))
  bad, k = bool(ints[0]), ints[1 : 1 + kc]
  f0, i0 = 0, 1 + kc
  parts = []
  for n_w in counts:
    size = n_w * kc
    f = floats[f0 : f0 + _DC_FLOAT_SUMS * size].reshape(-1, n_w, kc)
    i = ints[i0 : i0 + _DC_INT_SUMS * size].reshape(-1, n_w, kc)
    f0 += _DC_FLOAT_SUMS * size
    i0 += _DC_INT_SUMS * size
    parts.append((
        i[0, :, 0],
        (_dc_rows(f, 0), _dc_rows(f, 2), _dc_rows(f, 4)),
        (f[6], f[7], f[8]),
        (i[1], i[2], i[3]),
        _dc_rows(f, 9),
        _dc_rows(f, 11),
        _dc_rows(f, 13),
        _dc_rows(f, 15),
        _dc_rows(f, 17),
        f[19],
        _dc_rows(f, 20),
        _dc_rows(f, 22),
        i[4],
        _dc_rows(f, 24),
        i[5],
        _dc_rows(f, 26),
        i[6],
        _dc_rows(f, 28),
        i[7],
        _dc_rows(f, 30),
    ))
  return bad, k, parts


def _dc_rows(f: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
  """Returns the compensated sum (hi, lo) in rows j and j + 1 of f."""
  return f[j], f[j + 1]


def dc_window_corr_partials(
    out: Sequence[Any], *, shift: int, rows: int, length: int, window: int
) -> list[DcWindowSums] | None:
  """Returns the window sums from `dc_window_corr_kernel` on the host.

  Args:
    out: The fetched kernel outputs.
    shift: The prescale exponent of the leaf.
    rows: Rows of the tile layout.
    length: Row length.
    window: The window length.

  Returns:
    One `DcWindowSums` per transform of `dc_window_transforms`, or None when a
    value of the tile is outside the range of the kernel. The host then
    computes the tile.
  """
  bad, k, parts = _dc_unpack(out, rows=rows, length=length, window=window)
  if bad:
    return None
  base = k.astype(np.int64) - shift
  result = []
  for (kind, terms), part in zip(
      dc_window_transforms(rows, length), parts, strict=True
  ):
    (cnt, sums, mus, exps, syy, scc, syc, see, sey, gam, srr, sry, j_q, q,
     j_r, y2, j_lo, slo, j_dl, sdl) = part  # pyformat: disable
    n = np.asarray(cnt, np.float64)
    nn = np.maximum(n, 1.0)[:, None]
    # The offset of the exact window mean from the float mean mu of the
    # kernel, per transformed quantity (y, c, e).
    dmy, dmc, dme = (
        _host_sum(s, 0) / nn - np.asarray(mu, np.float64)
        for s, mu in zip(sums, mus)
    )
    j_y, j_c, j_e = (np.asarray(j, np.int64) for j in exps)
    n2 = n[:, None]
    # The residual r = de - slope dy of the kernel, centered on the exact
    # means (see `_centered_sum`). The float32 slope is not the exact one, so
    # the part of r along dy is taken out: rss = srr - sry**2 / syy.
    slope = np.ldexp(np.asarray(gam, np.float64), j_e - j_y)
    dmr = dme - slope * dmy
    s_yy = _host_sum(syy, 2 * j_y) - n2 * dmy * dmy
    h_rr = _host_sum(srr, 2 * j_e)
    s_rr = h_rr - n2 * dmr * dmr
    s_ry = _host_sum(sry, j_e + j_y) - n2 * dmr * dmy
    with np.errstate(all="ignore"):
      proj = np.where(s_yy > 0, np.square(s_ry) / s_yy, 0.0)
      rss = s_rr - proj
    # The float32 terms of rss carry a rounding error up to about eps32 times
    # their size. An rss inside that bound is rounding noise of a residual
    # that is 0 (an exact gain error), as the host computes it, so it is 0.
    noise = _DC_RSS_ROUND_EPS * (np.abs(h_rr) + n2 * dmr * dmr + proj)
    rss = np.where(np.abs(rss) <= noise, 0.0, rss)
    # The float32 e = c - y of the kernel lost its remainder. When that
    # remainder is not negligible next to the error sum that the window SNR
    # uses (rss for see <= syy / 4, see otherwise, as `sqnr._dc_corr_see_db`),
    # the host computes the tile in float64.
    lost = _host_sum(slo, 2 * np.asarray(j_lo, np.int64))
    s_ee = _host_sum(see, 2 * j_e) - n2 * dme * dme
    with np.errstate(all="ignore"):
      use_rss = (s_yy > 0) & (s_ee <= 0.25 * s_yy)
      target = np.where(use_rss, np.maximum(rss, 0.0), np.maximum(s_ee, 0.0))
      if not np.all(lost <= np.square(_DC_LOST_ERROR_EPS) * target):
        return None
      lost_d = _host_sum(sdl, 2 * np.asarray(j_dl, np.int64))
      floor = _DC_DIFF_ROUND_FLOOR * np.square(_DC_LOST_ERROR_EPS)
      bound = _DC_DIFF_LOST_TOL * target + floor * np.maximum(s_ee, 0.0)
      if not np.all(lost_d <= bound):
        return None
    result.append(
        DcWindowSums(
            kind=kind,
            terms=terms,
            cnt=n,
            syy=np.maximum(_centered_sum(syy, 2 * j_y, n2, dmy, dmy, base), 0),
            scc=np.maximum(_centered_sum(scc, 2 * j_c, n2, dmc, dmc, base), 0),
            syc=_centered_sum(syc, j_y + j_c, n2, dmy, dmc, base),
            see=np.maximum(_centered_sum(see, 2 * j_e, n2, dme, dme, base), 0),
            sey=_centered_sum(sey, j_y + j_e, n2, dmy, dme, base),
            srr=np.maximum(np.ldexp(rss, 2 * base), 0),
            q=_host_sum(q, np.asarray(j_q, np.int64) + 2 * base) / 12.0,
            y2=_host_sum(y2, 2 * (np.asarray(j_r, np.int64) + base)),
        )
    )
  return result


def _centered_sum(
    pair: Sequence[Any],
    exp2: Any,
    n: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    base: np.ndarray,
) -> np.ndarray:
  """Returns a centered window sum in the prescaled units, in float64.

  The kernel sums (x - mu) (z - nu) with its float means mu and nu. With the
  exact means mx and mz, sum (x - mx) (z - mz) = sum (x - mu) (z - nu) - n (mx
  - mu) (mz - nu).

  Args:
    pair: The fetched compensated sum, in the frame 2**exp2 of the unit tile.
    exp2: The frame exponent.
    n: The sample count of each window, shape (windows, 1).
    d1: mx - mu in the units of the unit tile.
    d2: mz - nu in the same units.
    base: The exponent of the unit tile in the prescaled units.
  """
  return np.ldexp(_host_sum(pair, exp2) - n * d1 * d2, 2 * base)


@dataclasses.dataclass(frozen=True, eq=False)
class TileSource:
  """An array operand that is swapped or cut before its tiles are read.

  The operand is `array` with its two minor axes swapped when `swap` is True,
  then cut to `box` when `box` is not None. Tile slices are relative to that.
  Both the host path (`read`) and `DeviceRunner` take it.

  Attributes:
    array: A host array or an array of a device backend.
    swap: Swap the two minor axes of `array`.
    box: The (start, stop) pair of each axis of the part to use, in the
      coordinates of the swapped array, or None for all of it.
  """

  array: Any
  swap: bool = False
  box: Box | None = None

  @property
  def shape(self) -> tuple[int, ...]:
    """The shape of the operand."""
    if self.box is not None:
      return tuple(b - a for a, b in self.box)
    shape = tuple(int(d) for d in self.array.shape)
    if self.swap:
      shape = shape[:-2] + (shape[-1], shape[-2])
    return shape

  @property
  def dtype(self) -> Any:
    """The dtype of `array`."""
    return self.array.dtype

  def array_slices(self, sl: tuple[slice, ...]) -> tuple[slice, ...]:
    """Returns the slices of the swapped `array` for the tile slices sl."""
    if self.box is None:
      return sl
    full = full_slices(sl, self.shape)
    return tuple(
        slice(a + s.start, a + s.stop) for s, (a, _) in zip(full, self.box)
    )

  def read(
      self, read: Callable[[Any, tuple[slice, ...]], Any], sl: tuple[slice, ...]
  ) -> np.ndarray:
    """Returns the tile sl of the operand on the host.

    Args:
      read: The accessor of `array`, `read(x, slices) -> array`.
      sl: The tile slices. () is the whole operand.
    """
    sl = self.array_slices(sl)
    if not self.swap:
      return np.asarray(read(self.array, sl))
    if sl:
      sl = tuple(sl) + (slice(None),) * (len(self.array.shape) - len(sl))
      sl = sl[:-2] + (sl[-1], sl[-2])
    return np.swapaxes(np.asarray(read(self.array, sl)), -2, -1)


def full_slices(
    sl: tuple[slice, ...], shape: Sequence[int]
) -> tuple[slice, ...]:
  """Returns sl with one slice per axis, each with explicit start and stop."""
  sl = tuple(sl) + (slice(None),) * (len(shape) - len(sl))
  out = []
  for s, d in zip(sl, shape):
    start, stop, _ = s.indices(d)
    out.append(slice(start, max(start, stop)))
  return tuple(out)


# An operand of `DeviceRunner`: an array of any backend, or a `TileSource`.
TileOperand = Any


def _source(op: TileOperand) -> TileSource:
  return op if isinstance(op, TileSource) else TileSource(op)


def swapped(x: Any) -> TileSource:
  """Returns x with its two minor axes swapped, as a lazy operand.

  Args:
    x: An array, or a `TileSource` whose box (if any) is symmetric in the two
      minor axes, for example the whole of a square array.
  """
  if isinstance(x, TileSource):
    return TileSource(x.array, not x.swap, x.box)
  return TileSource(x, swap=True)


def _tile_count(shape: Sequence[int], sl: tuple[slice, ...]) -> int:
  """Returns the element count of x[sl] for an array x of this shape."""
  return math.prod(s.stop - s.start for s in full_slices(sl, shape))


# (backend name, kernel, kernel dtype, static kernel arguments) -> compiled
# kernel. It outlives one `DeviceRunner`, so the audits of a process compile
# each kernel once per dtype, static arguments and padded tile length.
_COMPILED: dict[
    tuple[str, Callable[..., Any], str, tuple[tuple[str, Any], ...]], Any
] = {}
# Device tiles per fetch in `run_tiles`. A batch holds the small kernel
# outputs of its tiles on the device until the fetch.
FETCH_BATCH = 64


@dataclasses.dataclass(frozen=True)
class Pending:
  """A device tile whose kernel has started and whose outputs are not fetched.

  Attributes:
    out: The kernel outputs on the device.
    finish: Turns the fetched outputs into the tile result.
  """

  out: Any
  finish: Callable[[Any], Any]


class DeviceRunner:
  """Runs the device kernels of one backend.

  Each `_tile` method takes the kernel dtype from `kernel_dtype`, the
  operands and the tile slices, and returns what the tile function of the
  same name returns. `sqnr` calls the tile functions on host tiles instead
  when `kernel_dtype` is None. Each `start_` method takes the same arguments,
  starts the kernel and returns a `Pending`. `finish` then fetches the
  outputs of many tiles at once. `run_tiles` uses them, so a pass over a leaf
  needs one fetch per FETCH_BATCH tiles, not one per tile.
  """

  def __init__(self, backend: DeviceBackend):
    self.backend = backend

  def kernel_dtype(self, *operands: TileOperand) -> str | None:
    """Returns the kernel dtype for these operands, or None for the host.

    It is None when no operand is an array of the backend: a pass over host
    arrays only stays on the host.

    Args:
      *operands: The operands of one tile pass.
    """
    arrays = [_source(op).array for op in operands]
    like = self._like(arrays)
    if like is None:
      return None
    dtypes = []
    for a in arrays:
      dt = getattr(a, "dtype", None)
      if dt is None:
        dt = np.asarray(a).dtype
      try:
        dtypes.append(np.dtype(dt))
      except TypeError:
        dtypes.append(dt)  # A framework dtype: the backend reads it.
    return self.backend.compute_dtype(dtypes, like)

  def _is_complex(self, x: Any) -> bool:
    """Returns whether operand x is complex, for a host or a device array.

    `ArrayOps` methods take arrays of the backend. In a mixed leaf, x can be
    a host array or list, so NumPy reads its dtype instead.

    Args:
      x: The untiled array of one operand.
    """
    if array_backend(x) == self.backend.NAME:
      return self.backend.OPS.is_complex(x)
    return bool(np.iscomplexobj(x))

  def _like(self, arrays: Sequence[Any]) -> Any:
    for a in arrays:
      if array_backend(a) == self.backend.NAME:
        return a
    return None

  def _launch(
      self,
      kernel: Callable[..., Any],
      dtype: str,
      operands: Sequence[TileOperand],
      sl: tuple[slice, ...],
      statics: tuple[tuple[str, Any], ...] = (),
  ) -> tuple[Any, int]:
    """Starts the kernel on one tile and does not wait for its outputs.

    Args:
      kernel: The kernel function, before `ArrayOps` and dtype are bound.
      dtype: The kernel dtype.
      operands: The operands, in the order of the kernel arguments.
      sl: The slices of the tile.
      statics: (name, value) of the keyword arguments that set the shapes of the
        kernel. Each set of values compiles once.

    Returns:
      (kernel outputs on the device, element count of the tile).
    """
    sources = [_source(op) for op in operands]
    n = _tile_count(sources[0].shape, sl)
    size = padded_size(n)
    like = self._like([src.array for src in sources])
    tiles = [
        self.backend.tile(
            src.array, src.array_slices(sl), size, dtype, swap=src.swap,
            like=like,
        )
        for src in sources
    ]  # pyformat: disable
    key = (self.backend.NAME, kernel, dtype, statics)
    if key not in _COMPILED:
      _COMPILED[key] = self.backend.compile(
          functools.partial(kernel, self.backend.OPS, dtype, **dict(statics)),
          dtype,
      )
    return _COMPILED[key](np.int32(n), *tiles), n

  def supports(self, *names: str) -> bool:
    """Returns whether the `ArrayOps` of the backend have these methods."""
    return all(callable(getattr(self.backend.OPS, n, None)) for n in names)

  def tile_shape(
      self, op: TileOperand, sl: tuple[slice, ...]
  ) -> tuple[int, ...]:
    """Returns the shape of the tile sl of an operand."""
    return tuple(s.stop - s.start for s in full_slices(sl, _source(op).shape))

  def finish(self, pending: Sequence[Pending]) -> list[Any]:
    """Fetches the outputs of started tiles at once and returns their results.

    Args:
      pending: Tiles from the `start_` methods.

    Returns:
      The result of each tile, in the order of `pending`, as the tile method
      of the same name returns it.
    """
    if not pending:
      return []
    outs = self.backend.fetch([p.out for p in pending])
    return [p.finish(out) for p, out in zip(pending, outs)]

  def start_scan(
      self, dtype: str, r: TileOperand, c: TileOperand, sl: tuple[slice, ...]
  ) -> Pending:
    out, n = self._launch(scan_kernel, dtype, (r, c), sl)
    comps = 2 if self._is_complex(_source(r).array) else 1
    return Pending(out, lambda res: scan_partials(res, n, comps, dtype))

  def start_core(
      self,
      dtype: str,
      r: TileOperand,
      c: TileOperand,
      sl: tuple[slice, ...],
      shift: int,
  ) -> Pending:
    out, _ = self._launch(core_kernel, dtype, (r, c), sl)
    return Pending(out, lambda res: core_partials(res, shift, dtype))

  def start_view_max(
      self, dtype: str, r: TileOperand, x: TileOperand, sl: tuple[slice, ...]
  ) -> Pending:
    out, _ = self._launch(view_max_kernel, dtype, (r, x), sl)
    return Pending(out, lambda res: view_max_partials(res, dtype))

  def start_v1_delta(
      self,
      dtype: str,
      r: TileOperand,
      x: TileOperand,
      c: TileOperand,
      sl: tuple[slice, ...],
      psi: int,
  ) -> Pending:
    out, _ = self._launch(v1_delta_kernel, dtype, (r, x, c), sl)
    return Pending(out, lambda res: v1_delta_partials(res, psi))

  def start_dc_delta_ref(
      self,
      dtype: str,
      r: TileOperand,
      x: TileOperand,
      sl: tuple[slice, ...],
      psi: int,
  ) -> Pending:
    out, _ = self._launch(dc_delta_ref_kernel, dtype, (r, x), sl)
    return Pending(out, lambda res: dc_delta_ref_partials(res, psi))

  def start_oracle_non_finite(
      self, dtype: str, r: TileOperand, o: TileOperand, sl: tuple[slice, ...]
  ) -> Pending:
    out, _ = self._launch(oracle_non_finite_kernel, dtype, (r, o), sl)
    return Pending(out, int)

  def start_oracle_max(
      self, dtype: str, o: TileOperand, sl: tuple[slice, ...]
  ) -> Pending:
    out, _ = self._launch(oracle_max_kernel, dtype, (o,), sl)
    return Pending(out, lambda res: _bits_to_float(res, dtype))

  def start_oracle_sums(
      self,
      dtype: str,
      o: TileOperand,
      r: TileOperand,
      c: TileOperand,
      sl: tuple[slice, ...],
      shift: int,
  ) -> Pending:
    out, _ = self._launch(oracle_sums_kernel, dtype, (o, r, c), sl)
    return Pending(out, lambda res: oracle_sums_partials(res, shift))

  def start_dc_window_corr(
      self,
      dtype: str,
      r: TileOperand,
      c: TileOperand,
      sl: tuple[slice, ...],
      shift: int,
      fmts: Sequence[tuple[int, int, int, int]],
      window: int,
  ) -> Pending:
    """Starts `dc_window_corr_kernel` on a row tile with at least one element.

    Args:
      dtype: The kernel dtype.
      r: The reference.
      c: The candidate.
      sl: The tile slices.
      shift: The prescale exponent of the leaf.
      fmts: (nmant, minexp, emax, block) of each rounding format.
      window: The window length.

    Returns:
      The tile, whose result is that of `dc_window_corr_partials`.
    """
    rows, length, plane = dc_tile_layout(self.tile_shape(r, sl))
    statics = (
        ("rows", rows),
        ("length", length),
        ("plane", plane),
        ("fmts", tuple(tuple(int(v) for v in f) for f in fmts)),
        ("window", int(window)),
    )
    out, _ = self._launch(dc_window_corr_kernel, dtype, (r, c), sl, statics)
    return Pending(
        out,
        lambda res: dc_window_corr_partials(
            res, shift=shift, rows=rows, length=length, window=window
        ),
    )

  def scan_tile(
      self, dtype: str, r: TileOperand, c: TileOperand, sl: tuple[slice, ...]
  ) -> ScanTile | None:
    return self.finish([self.start_scan(dtype, r, c, sl)])[0]

  def core_tile(
      self,
      dtype: str,
      r: TileOperand,
      c: TileOperand,
      sl: tuple[slice, ...],
      shift: int,
  ) -> CoreTile | None:
    return self.finish([self.start_core(dtype, r, c, sl, shift)])[0]

  def view_max_tile(
      self, dtype: str, r: TileOperand, x: TileOperand, sl: tuple[slice, ...]
  ) -> float | None:
    return self.finish([self.start_view_max(dtype, r, x, sl)])[0]

  def v1_delta_tile(
      self,
      dtype: str,
      r: TileOperand,
      x: TileOperand,
      c: TileOperand,
      sl: tuple[slice, ...],
      psi: int,
  ) -> tuple[float, float, float] | None:
    return self.finish([self.start_v1_delta(dtype, r, x, c, sl, psi)])[0]

  def dc_delta_ref_tile(
      self,
      dtype: str,
      r: TileOperand,
      x: TileOperand,
      sl: tuple[slice, ...],
      psi: int,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return self.finish([self.start_dc_delta_ref(dtype, r, x, sl, psi)])[0]

  def oracle_non_finite_tile(
      self, dtype: str, r: TileOperand, o: TileOperand, sl: tuple[slice, ...]
  ) -> int:
    return self.finish([self.start_oracle_non_finite(dtype, r, o, sl)])[0]

  def oracle_max_tile(
      self, dtype: str, o: TileOperand, sl: tuple[slice, ...]
  ) -> float:
    return self.finish([self.start_oracle_max(dtype, o, sl)])[0]

  def oracle_sums_tile(
      self,
      dtype: str,
      o: TileOperand,
      r: TileOperand,
      c: TileOperand,
      sl: tuple[slice, ...],
      shift: int,
  ) -> tuple[int, tuple[float, float, float] | None]:
    return self.finish([self.start_oracle_sums(dtype, o, r, c, sl, shift)])[0]


def run_tiles(
    runner: DeviceRunner | None,
    tiles: Sequence[tuple[int, tuple[slice, ...]]],
    start: Callable[[int, tuple[slice, ...]], Pending | None],
    host: Callable[[int, tuple[slice, ...]], Any],
) -> Iterator[Any]:
  """Yields the result of each tile, in the order of `tiles`.

  Device tiles run in batches of FETCH_BATCH tiles: the kernels of a batch
  start first, then one fetch copies all their outputs to the host. A host
  tile is computed when its turn comes, so the host holds one host tile at a
  time. The caller adds the results in tile order, so the sums do not depend
  on the batching.

  Args:
    runner: The device runner, or None when every tile is a host tile.
    tiles: (shard index, slices) of each tile.
    start: Starts a device tile. Returns None for a tile of the host.
    host: Computes a host tile.
  """
  if runner is None:
    for s_i, sl in tiles:
      yield host(s_i, sl)
    return
  for i0 in range(0, len(tiles), FETCH_BATCH):
    batch = tiles[i0 : i0 + FETCH_BATCH]
    pending = [start(s_i, sl) for s_i, sl in batch]
    done = iter(runner.finish([p for p in pending if p is not None]))
    for (s_i, sl), p in zip(batch, pending):
      yield host(s_i, sl) if p is None else next(done)
