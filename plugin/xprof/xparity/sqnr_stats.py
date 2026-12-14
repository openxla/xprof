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

  def segment_sum(self, x: Any, ids: Any, n: int) -> Any:
    """Returns the sums of the rows of x per id, shape (n,) + x.shape[1:].

    Args:
      x: The values, summed along axis 0.
      ids: The int32 id in [0, n) of each row of x, shape (x.shape[0],).
      n: The count of ids, a Python int.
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
    4. `read` copies one tile to the host, for the checks that have no device
       form, and for the tiles that are outside the range of a device kernel.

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

  def contraction_energy(self, spec: str, *operands: Any) -> Any:
    """Returns einsum(spec) of the squared operands, on their device.

    `sqnr.contraction_energy` calls this when the operands are arrays of this
    backend. NumPy operands may come with them.

    Args:
      spec: The einsum subscripts of the output, for example "mk,kn->mn".
      *operands: The operands, in the order of `spec`.
    """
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

  def segment_sum(self, x: Any, ids: Any, n: int) -> Any:
    x = np.asarray(x)
    flat = x.reshape(x.shape[0], -1)
    sums = [np.bincount(ids, column, minlength=n) for column in flat.T]
    return np.stack(sums, -1).reshape((n,) + x.shape[1:]).astype(x.dtype)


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


def scale_pow2(x: np.ndarray, shift: int) -> np.ndarray:
  """Returns x * 2**-shift in float64, bit-identical to np.ldexp(x, -shift).

  When 2**-shift is a normal float64 (-1023 <= shift <= 1022), multiplying by
  the exact power-of-2 scalar avoids per-element libc ldexp calls while keeping
  identical IEEE-754 results for finite, subnormal, signed-zero, and non-finite
  values. Callers must not mutate the returned array when shift == 0.

  Args:
    x: A float64 array.
    shift: Power-of-2 exponent subtracted from x's exponent.
  """
  if shift == 0:
    return x
  if -1023 <= shift <= 1022:
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
      return x * math.ldexp(1.0, -shift)
  with np.errstate(over="ignore", under="ignore", invalid="ignore"):
    return np.ldexp(x, -shift)


def scan_tile(rc: np.ndarray, cc: np.ndarray) -> ScanTile | None:
  """Returns the first-pass partials, or None when the non-finite masks differ.

  NaN, +Inf and -Inf must sit at the same components in both arrays.

  Args:
    rc: The reference tile.
    cc: The candidate tile.
  """
  if rc.size and rc.shape == cc.shape:
    # np.max propagates both NaN and +Inf, so finite maxima prove every
    # component of both tiles is finite in one pass without mask copies.
    ref_max = float(np.max(np.abs(rc)))
    cand_max = float(np.max(np.abs(cc)))
    if math.isfinite(ref_max) and math.isfinite(cand_max):
      return ScanTile(
          n_finite=rc.size,
          n_elements=rc.size // rc.shape[-1],
          n_non_finite=0,
          ref_max=ref_max,
          cand_max=cand_max,
      )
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


def _shifted_moments(
    ye: np.ndarray, ce: np.ndarray, ee: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Returns per-component (minimum, shifted mean, shifted m2) of (y, c, e)."""
  c_dim = ye.shape[1]
  at = np.empty((3, c_dim), dtype=np.float64)
  mut = np.empty((3, c_dim), dtype=np.float64)
  m2t = np.empty((3, c_dim), dtype=np.float64)
  for idx, arr in enumerate((ye, ce, ee)):
    a = np.min(arr, axis=0)
    dv = arr - a
    mu = np.mean(dv, axis=0)
    dv -= mu
    dv *= dv
    at[idx] = a
    mut[idx] = mu
    m2t[idx] = np.sum(dv, axis=0)
  return at, mut, m2t


def core_tile(rc: np.ndarray, cc: np.ndarray, shift: int) -> CoreTile | None:
  """Returns the core sums of one tile, or None if no component is finite.

  Args:
    rc: The reference tile.
    cc: The candidate tile.
    shift: The prescale exponent of the leaf.
  """
  if not rc.size:
    return None
  f = np.isfinite(rc) & np.isfinite(cc)
  all_f = bool(np.all(f))
  if not all_f and not np.any(f):
    return None
  yu = scale_pow2(rc, shift)
  cu = scale_pow2(cc, shift)
  if not all_f:
    yu = np.where(f, yu, 0.0)
    cu = np.where(f, cu, 0.0)
    eu = np.where(f, cu - yu, 0.0)
  else:
    eu = cu - yu
  max_e = float(np.max(np.abs(eu)))
  sig = float(np.sum(np.square(yu)))
  err = float(np.sum(np.square(eu)))
  sum_ey = float(np.sum(eu * yu))
  cand_sq = float(np.sum(np.square(cu)))
  sum_cy = float(np.sum(cu * yu))
  element = None
  if all_f:
    c_dim = yu.shape[-1]
    nt = yu.size // c_dim
    at, mut, m2t = _shifted_moments(
        yu.reshape(nt, c_dim), cu.reshape(nt, c_dim), eu.reshape(nt, c_dim)
    )
    element = ElementTile(sig, err, nt, at, mut, m2t)
  elif np.any(fel := np.all(f, -1)):
    ye, ce, ee = yu[fel], cu[fel], eu[fel]
    sig_el = float(np.sum(np.square(ye)))
    err_el = float(np.sum(np.square(ee)))
    at, mut, m2t = _shifted_moments(ye, ce, ee)
    element = ElementTile(sig_el, err_el, ye.shape[0], at, mut, m2t)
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
  if not ref_c.size:
    return 0.0
  ref_finite = np.isfinite(ref_c)
  if bool(np.all(ref_finite)):
    v_max = float(np.max(np.abs(view_c)))
    return v_max if math.isfinite(v_max) else None
  if not np.any(ref_finite):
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
  if bool(np.all(mask)):
    ru = scale_pow2(rc, psi)
    dr = ru - scale_pow2(view_c, psi)
    dc = scale_pow2(cc, psi) - ru
  else:
    ru = scale_pow2(rc[mask], psi)
    dr = ru - scale_pow2(view_c[mask], psi)
    dc = scale_pow2(cc[mask], psi) - ru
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


# --- Spatial checks of the derived checks -----------------------------------
#
# `dc_spatial_kernel` gives the block-noise, spike and column-noise
# reductions of `sqnr._dc_spatial` for one row tile, in the layout of
# `sqnr._dc_tile`. It works in one frame per tile: x * 2**-j, with j =
# k - _DC_SPATIAL_FRAME and k the frexp exponent of the largest magnitude of
# the tile. Each nonzero value of a tile on the device path is at most
# _DC_SPATIAL_RANGE binades below the largest one. Then the squares, the
# rounding variances and the sums of the tile are normal float32 numbers. A
# tile outside this range goes to the host.

# ArrayOps methods that the spatial kernel needs beyond the other kernels.
DC_SPATIAL_OPS = ("concatenate",)
_DC_SPATIAL_RANGE = 50
_DC_SPATIAL_FRAME = 30
# The positive column means of y**2 of a shard on the device path are at most
# this many binades below their largest one. Then y**2 / col and the energy
# h of `sqnr._dc_energy` are normal float32 numbers in the frame of a tile.
DC_SPATIAL_COLUMN_RANGE = 40
# Scalar float outputs of `dc_spatial_kernel`. The top scores follow them,
# then the ulp = |e| / u of each top score.
_DC_SPATIAL_FLOATS = 10
# Length of the parameter vector of `dc_spatial_params`.
_DC_SPATIAL_PARAMS = 9
# The column state of a key holds, per column: n, m2 and its error term, s2
# and its error term, s4 and its error term, and the mantissa and the exponent
# of the scale. The means per column and component come after them. The error
# terms keep the float32 sums over many row tiles close to the float64 sums.
_DC_COLUMN_FIELDS = 9


class DcSpatialSums(NamedTuple):
  """The spatial reductions of one row tile.

  The block check reads the blocks with error (active) and the blocks with
  sigma**2 > 0 (positive). A block of reference zeros with error can have
  sigma**2 = 0. The host grades it against s2_zero per component.

  Attributes:
    n_act: Count of active blocks.
    min_snr: Smallest sum(y**2) / sum(e**2) over the active blocks.
    n_pos: Count of positive blocks.
    max_ratio: Largest sum(e**2) / sum(sigma**2) over the positive blocks.
    worst: (ratio, bound) at the largest ratio / bound of the positive blocks.
    n_zero: Count of active blocks with sigma**2 = 0.
    zero_max: Largest sum(e**2) / count over these blocks, in the prescaled
      units of `sqnr`. The count is the element count times the components.
    zero_worst: (sum(e**2) / count, count) at the largest sum(e**2) / count /
      bound(count) of these blocks.
    t_max: Largest |e| / sigma of the spike check.
    k_u: sigma / u at that element, 1 when t_max is 0.
    max_ulp: Largest |e| / u.
    top: (|e| / sigma, |e| / u) of the largest positive |e| / sigma, one per
      distinct |e| / u, in descending order of |e| / sigma.
  """

  n_act: int
  min_snr: float
  n_pos: int
  max_ratio: float
  worst: tuple[float, float]
  n_zero: int
  zero_max: float
  zero_worst: tuple[float, float]
  t_max: float
  k_u: float
  max_ulp: float
  top: tuple[tuple[float, float], ...]


class DcColumnState(NamedTuple):
  """The column sums of one key of tiles from `dc_spatial_kernel`.

  The fields match those of `sqnr._DcColumnSums`. Each column has its own
  variance unit `scale`, and the other sums are in that unit.

  Attributes:
    n: Element count per column, shape (L,).
    mean: Mean of e per column and component, in units of sqrt(scale), shape (L,
      components).
    m2: Sum of (e - mean)**2 per column, over its components, shape (L,).
    s2: Sum of the allowed variance per column, shape (L,).
    s4: Sum of its square per column, shape (L,).
    scale: The variance unit of each column, in the prescaled units of `sqnr`,
      shape (L,).
  """

  n: np.ndarray
  mean: np.ndarray
  m2: np.ndarray
  s2: np.ndarray
  s4: np.ndarray
  scale: np.ndarray


def dc_spatial_params(
    *,
    a: float,
    b: float,
    c: float,
    c_col: float,
    shift: int,
    b_res: float,
    z_blk: float,
) -> np.ndarray:
  """Returns the parameter vector of `dc_spatial_kernel`.

  Args:
    a: A of the allowed variance A v + B + C max(h, y**2).
    b: B, in the prescaled units.
    c: C. 0 for a shard without an energy term.
    c_col: C of the column check.
    shift: The prescale exponent of the leaf.
    b_res: The resolution of the spike check, in the prescaled units.
    z_blk: Normal score of the per-block false-alarm rate.
  """
  b_m, b_e = math.frexp(b)
  r_m, r_e = math.frexp(b_res)
  return np.array(
      [a, c, c_col, shift, b_m, b_e, r_m, r_e, z_blk], dtype=np.float64
  )


def dc_column_state_size(length: int, components: int) -> int:
  """Returns the length of the column state of a key of tiles."""
  return (_DC_COLUMN_FIELDS + components) * length


def _clip(ops: ArrayOps, x: Any, lo: int, hi: int) -> Any:
  return ops.where(x < lo, lo, ops.where(x > hi, hi, x))


def _chi2_upper(ops: ArrayOps, n: Any, z: Any) -> Any:
  """`sqnr._dc_chi2_upper` with `ArrayOps`."""
  h = 2.0 / (9.0 * ops.maximum(n, 1.0))
  base = 1.0 - h + z * ops.sqrt(h)
  base = ops.where(base > 0.0, base, 0.0)
  return base * base * base


def _first_where(ops: ArrayOps, score: Any, values: Sequence[Any]) -> list[Any]:
  """Returns each of values at the first largest score, as `np.argmax` does."""
  flat = ops.reshape(score, (-1,))
  idx = ops.arange(flat.shape[0])
  first = ops.min(ops.where(flat == ops.max(flat), idx, flat.shape[0]))
  sel = idx == first
  return [
      ops.max(ops.where(sel, ops.reshape(v, (-1,)), -math.inf)) for v in values
  ]


def _two_sum(a: Any, b: Any) -> tuple[Any, Any]:
  """Returns (a + b, its rounding error)."""
  s = a + b
  bb = s - a
  return s, (a - (s - bb)) + (b - bb)


def _dc_merge_columns(
    ops: ArrayOps, dtype: str, state: Any, part: Sequence[Any], kc: int
) -> Any:
  """Returns the column state with the sums of one tile added.

  The update is that of `sqnr._DcColumnSums.merge`. The scale of a column is
  a mantissa and a binary exponent, so it has the range of float64.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    state: The column state of the key, see _DC_COLUMN_FIELDS.
    part: (n, m2, s2, s4, mantissa, exponent, mean) of the tile.
    kc: Components per element.
  """
  length = part[0].shape[0]
  fl = _DC_COLUMN_FIELDS * length
  st = ops.reshape(state[:fl], (_DC_COLUMN_FIELDS, length))
  n_a, m2_a, m2c_a, s2_a, s2c_a, s4_a, s4c_a, sm_a, se_a = (
      st[i] for i in range(_DC_COLUMN_FIELDS)
  )
  mean_a = ops.reshape(state[fl : fl + length * kc], (length, kc))
  n_b, m2_b, s2_b, s4_b, sm_b, se_b, mean_b = part
  a_ref = (sm_a > 0.0) & (
      (sm_b == 0.0) | (se_a > se_b) | ((se_a == se_b) & (sm_a >= sm_b))
  )
  ref_m = ops.where(a_ref, sm_a, sm_b)
  ref_e = ops.where(a_ref, se_a, se_b)

  def rel(sm: Any, se: Any) -> Any:
    # The scale of a part relative to the larger one. A part 2**-120 below
    # it adds nothing to the float32 sums.
    d = se - ref_e
    d_i = ops.astype(_clip(ops, d, -120, 0), "int32")
    scale = sm / ops.where(ref_m > 0.0, ref_m, 1.0) * _pow2(ops, d_i, dtype)
    return ops.where((sm > 0.0) & (d >= -120.0), scale, 0.0)

  a, b = rel(sm_a, se_a), rel(sm_b, se_b)
  n = n_a + n_b
  w = n_b / ops.maximum(n, 1.0)
  mean = mean_a * ops.reshape(ops.sqrt(a), (length, 1))
  d = mean_b * ops.reshape(ops.sqrt(b), (length, 1)) - mean
  mean = mean + d * ops.reshape(w, (length, 1))
  m2, m2c = _two_sum(m2_a * a, m2_b * b)
  m2, extra = _two_sum(m2, ops.sum(d * d, -1) * w * n_a)
  m2c = m2c + extra + m2c_a * a
  s2, s2c = _two_sum(s2_a * a, s2_b * b)
  s2c = s2c + s2c_a * a
  s4, s4c = _two_sum(s4_a * (a * a), s4_b * (b * b))
  s4c = s4c + s4c_a * (a * a)
  fields = [n, m2, m2c, s2, s2c, s4, s4c, ref_m, ref_e]
  return ops.concatenate(
      [ops.reshape(ops.stack(fields, 0), (-1,)), ops.reshape(mean, (-1,))], 0
  )


@dataclasses.dataclass(frozen=True)
class _DcTileFrame:
  """The values of a row tile in the frame of the tile.

  The frame of a tile has its largest finite value near 2**_DC_SPATIAL_FRAME.

  Attributes:
    mk: Whether the element is finite, shape (rows, length, 1).
    y2: y**2, shape (rows, length, components).
    e: The error c - y, in the same shape.
    v: The rounding variance u**2 / 12, capped at y**2, in the same shape.
    k: The binary exponent of the largest finite value of the tile.
    j: The binary exponent of the frame, k - _DC_SPATIAL_FRAME.
    bad: The count of values outside the range of the kernel.
  """

  mk: Any
  y2: Any
  e: Any
  v: Any
  k: Any
  j: Any
  bad: Any


def _dc_tile_frame(
    ops: ArrayOps,
    dtype: str,
    r: Any,
    c: Any,
    *,
    rows: int,
    length: int,
    fmts: tuple[tuple[int, int, int, int], ...],
) -> _DcTileFrame:
  """Returns the frame values of a row tile and its range test.

  `dc_spatial_kernel` and `dc_fit_energy_kernel` both use this frame.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    r: The flat reference tile.
    c: The flat candidate tile.
    rows: Rows of the tile layout (`dc_tile_layout`).
    length: Row length.
    fmts: (nmant, minexp, emax, block) of each rounding format.
  """
  size = rows * length
  r = _components(ops, r, dtype)[:size]
  c = _components(ops, c, dtype)[:size]
  kc = r.shape[-1]
  r = ops.reshape(r, (rows, length, kc))
  c = ops.reshape(c, (rows, length, kc))
  mk = ops.reshape(
      ops.all(ops.isfinite(r) & ops.isfinite(c), -1), (rows, length, 1)
  )
  r_bits = ops.where(mk, ops.abs_bits(r), 0)
  c_bits = ops.where(mk, ops.abs_bits(c), 0)
  k = _exponent(ops, ops.maximum(ops.max(r_bits), ops.max(c_bits)), dtype)
  e_r = _exponent(ops, r_bits, dtype)
  e_c = _exponent(ops, c_bits, dtype)
  lim = k - (_DC_SPATIAL_RANGE - 1)
  bad = ops.sum(((r_bits > 0) & (e_r < lim)) | ((c_bits > 0) & (e_c < lim)))
  j = k - _DC_SPATIAL_FRAME
  y = ops.where(mk, _unit(ops, r, j, dtype), 0.0)
  e = ops.where(mk, _unit(ops, c, j, dtype), 0.0) - y
  y2 = y * y
  # The rounding variance u**2 / 12 = 2**ev / 12 in the frame, capped at y**2.
  ev = 2 * (_dc_rounding_exponent(ops, r_bits, e_r, fmts, dtype) - j)
  bad = bad + ops.sum((r_bits > 0) & (ev < -122))
  vu = ops.where(ev < -126, 0.0, _pow2(ops, _clip(ops, ev, -126, 127), dtype))
  v = ops.where(vu / 12.0 < y2, vu / 12.0, y2)
  return _DcTileFrame(mk=mk, y2=y2, e=e, v=v, k=k, j=j, bad=bad)


def _dc_kernel_energy(
    ops: ArrayOps,
    dtype: str,
    *,
    y2: Any,
    mk: Any,
    col: Any,
    rows: int,
    length: int,
) -> Any:
  """Returns the energy term h of each element of a row tile, in its frame.

  h is the mean over the row of y**2 over the column energy, times the column
  energy. A column with energy 0 does not count.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    y2: y**2 of the tile, shape (rows, length, components).
    mk: Whether the element is finite, shape (rows, length, 1).
    col: The column means of y**2 of the tile columns over their largest one,
      shape (length * components,).
    rows: Rows of the tile layout (`dc_tile_layout`).
    length: Row length.
  """
  kc = y2.shape[-1]
  col = ops.reshape(col[: length * kc], (1, length, kc))
  valid = mk & (col > 0.0)
  ratio = ops.where(valid, y2 / ops.where(valid, col, 1.0), 0.0)
  cnt = ops.astype(ops.maximum(ops.sum(valid, 1), 1), dtype)
  return ops.reshape(ops.sum(ratio, 1) / cnt, (rows, 1, kc)) * col


def dc_spatial_kernel(
    ops: ArrayOps,
    dtype: str,
    n: Any,
    r: Any,
    c: Any,
    params: Any,
    *extras: Any,
    rows: int,
    length: int,
    fmts: tuple[tuple[int, int, int, int], ...],
    block: int,
    safety: float,
    top: int,
    energy: bool,
    columns: bool,
) -> Any:
  """Device form of the per-tile reductions of `sqnr._dc_spatial`.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    n: The element count of the tile, rows * length.
    r: The flat reference tile.
    c: The flat candidate tile.
    params: The output of `dc_spatial_params`.
    *extras: When `energy`, the column means of y**2 of the tile columns over
      their largest one, shape (length * components,). When `columns`, the
      column state of the key of the tile last.
    rows: Rows of the tile layout (`dc_tile_layout`).
    length: Row length.
    fmts: (nmant, minexp, emax, block) of each rounding format.
    block: The block size of the block check.
    safety: The safety factor of the block check.
    top: Count of the largest distinct spike scores to return.
    energy: Whether the allowed variance has the energy term.
    columns: Whether to add the column sums of the tile to the state.

  Returns:
    (floats, ints) for `dc_spatial_partials`, then the new column state when
    `columns`. A tile outside the range keeps the state as it is.
  """
  del n  # Unused: the layout gives the count.
  frame = _dc_tile_frame(ops, dtype, r, c, rows=rows, length=length, fmts=fmts)
  mk, y2, e, v, k, j = frame.mk, frame.y2, frame.e, frame.v, frame.k, frame.j
  kc = y2.shape[-1]
  e2 = e * e
  bad = frame.bad
  a_fit, c_fit, c_col, p_shift, b_m, b_e, r_m, r_e, z_blk = (
      params[i] for i in range(_DC_SPATIAL_PARAMS)
  )
  # From the prescaled units to the frame of the tile, for variances.
  off = 2 * (ops.astype(p_shift, "int32") + _DC_SPATIAL_FRAME - k)
  # A B far below the tile adds nothing to sigma**2, except where sigma**2 is
  # B alone. The check of `lost` below sends such a tile to the host.
  j_b = ops.astype(b_e, "int32") + off
  bad = bad + ops.astype((b_m > 0.0) & (j_b > 100), "int32")
  b_fit = _scale_pow2(ops, b_m, -_clip(ops, j_b, -119, 100), dtype)
  b_fit = ops.where(j_b < -119, 0.0, b_fit)
  # A nonzero y**2 is in [2**-40, 2**60], so a b_res clipped to a wider
  # range compares the same with it.
  j_r = _clip(ops, ops.astype(r_e, "int32") + off, -46, 64)
  b_res = _scale_pow2(ops, r_m, -j_r, dtype)
  hy = y2 * 0.0
  if energy:
    h = _dc_kernel_energy(
        ops, dtype, y2=y2, mk=mk, col=extras[0], rows=rows, length=length
    )
    hy = ops.where(h > y2, h, y2)
  s2 = ops.where(mk, a_fit * v + b_fit + c_fit * hy, 0.0)
  # A positive term of sigma**2 that underflows in the frame would turn a
  # graded block into a block of zeros.
  lost = (b_m > 0.0) | ((c_fit > 0.0) & (hy > 0.0))
  bad = bad + ops.sum(mk & (((s2 <= 0.0) & lost) | ~ops.isfinite(s2)))
  bad, act, pos, zero, blocks = _dc_kernel_blocks(
      ops,
      dtype,
      bad,
      e2,
      s2,
      y2,
      mk,
      rows=rows,
      length=length,
      kc=kc,
      block=block,
      safety=safety,
      z_blk=z_blk,
  )
  bad, spikes, tops, top_ulps = _dc_kernel_spike(
      ops, bad, e, y2, s2, v, mk, b_res, top=top
  )
  floats = blocks + spikes + tops + top_ulps
  floats = ops.stack([ops.astype(f, dtype) for f in floats], 0)
  # The allowed variance of the column check. A non-finite one sends the
  # whole tile to the host, so its count enters bad before bad is packed.
  s2c = ops.where(mk, a_fit * v + b_fit + c_col * hy, 0.0)
  if columns:
    bad = bad + ops.sum(~ops.isfinite(s2c))
  ints = [bad, k, ops.sum(act), ops.sum(pos), ops.sum(zero)]
  ints = ops.stack([ops.astype(i, "int32") for i in ints], 0)
  if not columns:
    return floats, ints
  state = extras[-1][: dc_column_state_size(length, kc)]
  merged = _dc_kernel_columns(
      ops, dtype, e, e2, s2c, mk, j, state, length=length, kc=kc
  )
  return floats, ints, ops.where(bad > 0, state, merged)


def _dc_kernel_blocks(
    ops: ArrayOps,
    dtype: str,
    bad: Any,
    e2: Any,
    s2: Any,
    y2: Any,
    mk: Any,
    *,
    rows: int,
    length: int,
    kc: int,
    block: int,
    safety: float,
    z_blk: Any,
) -> tuple[Any, Any, Any, Any, list[Any]]:
  """Block check of `dc_spatial_kernel`, as `sqnr._dc_tile_blocks`.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    bad: The count of values outside the range of the kernel so far.
    e2: e**2 of the tile in its frame, shape (rows, length, kc).
    s2: The allowed variance, of the shape of e2.
    y2: y**2, of the shape of e2.
    mk: The finite elements, shape (rows, length, 1).
    rows: Rows of the tile layout.
    length: Row length.
    kc: Components per element.
    block: The block size of the block check.
    safety: The safety factor of the block check.
    z_blk: Normal score of the per-block false-alarm rate.

  Returns:
    (bad with the values of the block check added, the active blocks, the
    positive blocks, the blocks of zeros with error, [min_snr, largest ratio,
    ratio and bound at the worst positive block, largest q, q and count at the
    worst block of zeros]).
  """
  nb = -(-length // block)

  def bsum(t: Any) -> Any:
    t = ops.pad_to(ops.sum(t, -1), (rows, nb * block))
    return ops.sum(ops.reshape(t, (rows, nb, block)), -1)

  b_e, b_s, sy = bsum(e2), bsum(s2), bsum(y2)
  s2_max = ops.pad_to(ops.max(s2, -1), (rows, nb * block))
  b_mx = ops.max(ops.reshape(s2_max, (rows, nb, block)), -1)
  zeros = ops.reshape(ops.astype(ops.arange(block), dtype) * 0.0, (1, 1, block))
  mx = ops.reshape(ops.reshape(b_mx, (rows, nb, 1)) + zeros, (rows, -1))
  mx = ops.reshape(mx[:, :length], (rows, length, 1))
  s2n = ops.where(mx > 0.0, s2 / ops.where(mx > 0.0, mx, 1.0), 0.0)
  b_sn, b_qn = bsum(s2n), bsum(s2n * s2n)
  act = b_e > 0.0
  snr = ops.where(act, sy / ops.where(act, b_e, 1.0), 0.0)
  pos = b_s > 0.0
  ratio = ops.where(pos, b_e / ops.where(pos, b_s, 1.0), 0.0)
  min_snr = ops.min(ops.where(act, snr, math.inf))
  # A ratio above the float32 range is computed on the host. An SNR above it
  # matters only when it is the smallest one.
  bad = bad + ops.sum(~ops.isfinite(ratio))
  bad = bad + ops.astype(ops.any(act) & ~ops.isfinite(min_snr), "int32")
  qn_ok = b_qn > 0.0
  n_eff = ops.where(qn_ok, b_sn * b_sn / ops.where(qn_ok, b_qn, 1.0), 1.0)
  bound = safety * _chi2_upper(ops, n_eff, z_blk)
  score = ops.where(pos, ratio / ops.where(bound > 0.0, bound, 1.0), -1.0)
  w_ratio, w_bound = _first_where(ops, score, [ratio, bound])
  zero = (b_s == 0.0) & act
  b_n = bsum(ops.astype(mk, dtype)) * float(kc)
  q = ops.where(zero, b_e / ops.where(zero, b_n, 1.0), 0.0)
  z_score = ops.where(zero, q / (safety * _chi2_upper(ops, b_n, z_blk)), -1.0)
  z_q, z_n = _first_where(ops, z_score, [q, b_n])
  head = [min_snr, ops.max(ratio), w_ratio, w_bound, ops.max(q), z_q, z_n]
  return bad, act, pos, zero, head


def _dc_kernel_spike(
    ops: ArrayOps,
    bad: Any,
    e: Any,
    y2: Any,
    s2: Any,
    v: Any,
    mk: Any,
    b_res: Any,
    *,
    top: int,
) -> tuple[Any, list[Any], list[Any], list[Any]]:
  """Spike check of `dc_spatial_kernel`, as `sqnr._dc_tile_spike`.

  Args:
    ops: The array operations.
    bad: The count of values outside the range of the kernel so far.
    e: The error of the tile in its frame, shape (rows, length, kc).
    y2: y**2, of the shape of e.
    s2: The allowed variance, of the shape of e.
    v: The rounding variance, of the shape of e.
    mk: The finite elements, shape (rows, length, 1).
    b_res: The resolution of the spike check, in the frame.
    top: Count of the largest distinct spike scores to return.

  Returns:
    (bad with the values of the spike check added, [t_max, k_u, largest
    |e| / u], the top scores, the |e| / u of each top score).
  """
  s2_spk = s2 + ops.where(mk & (y2 < b_res), y2, 0.0)
  u = ops.sqrt(12.0 * v)
  t_ok = (s2_spk > 0.0) & (u > 0.0)
  u_safe = ops.where(u > 0.0, u, 1.0)
  t = ops.where(t_ok, ops.abs(e) / ops.sqrt(ops.where(t_ok, s2_spk, 1.0)), 0.0)
  ulp = ops.where(u > 0.0, ops.abs(e) / u_safe, 0.0)
  bad = bad + ops.sum(~ops.isfinite(t) | ~ops.isfinite(ulp))
  t_max = ops.max(t)
  (k_u,) = _first_where(ops, t, [ops.sqrt(s2_spk) / u_safe])
  k_u = ops.where(t_max > 0.0, k_u, 1.0)
  # The largest score of each distinct ulp, as `sqnr._dc_top_scores`: take
  # the largest score left, then drop every element with its ulp.
  tops, top_ulps, left = [], [], t
  for _ in range(top):
    t_i = ops.max(left)
    (u_i,) = _first_where(ops, left, [ulp])
    tops.append(t_i)
    top_ulps.append(ops.where(t_i > 0.0, u_i, 0.0))
    left = ops.where(ulp == u_i, 0.0, left)
  return bad, [t_max, k_u, ops.max(ulp)], tops, top_ulps


def _dc_kernel_columns(
    ops: ArrayOps,
    dtype: str,
    e: Any,
    e2: Any,
    s2c: Any,
    mk: Any,
    j: Any,
    state: Any,
    *,
    length: int,
    kc: int,
) -> Any:
  """Returns the column state with the column sums of one tile merged in.

  The sums are those of `sqnr._dc_tile_columns`.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    e: The error of the tile in its frame, shape (rows, length, kc).
    e2: e**2, of the shape of e.
    s2c: The allowed variance of the column check, of the shape of e.
    mk: The finite elements, shape (rows, length, 1).
    j: The exponent of the frame of the tile.
    state: The column state of the key of the tile.
    length: Row length.
    kc: Components per element.
  """
  scale = ops.maximum(ops.max(s2c, (0, 2)), ops.max(e2, (0, 2)))
  safe = ops.where(scale > 0.0, scale, 1.0)
  cnt = ops.sum(ops.astype(mk, dtype), (0, 2))
  en = e / ops.reshape(ops.sqrt(safe), (1, length, 1))
  mean = ops.sum(en, 0) / ops.reshape(ops.maximum(cnt, 1.0), (length, 1))
  d = ops.where(mk, en - ops.reshape(mean, (1, length, kc)), 0.0)
  s2c = s2c / ops.reshape(safe, (1, length, 1))
  s_e = _exponent(ops, ops.abs_bits(scale), dtype)
  s_m = ops.where(scale > 0.0, _scale_pow2(ops, scale, s_e, dtype), 0.0)
  # The exponent of the scale before the frame, so all tiles share it.
  s_e = ops.astype(s_e + 2 * j, dtype)
  part = [
      cnt,
      ops.sum(d * d, (0, 2)),
      ops.sum(s2c, (0, 2)),
      ops.sum(s2c * s2c, (0, 2)),
      s_m,
      s_e,
      mean,
  ]
  return _dc_merge_columns(ops, dtype, state, part, kc)


def dc_spatial_partials(out: Sequence[Any], shift: int) -> DcSpatialSums | None:
  """Returns the spatial reductions of `dc_spatial_kernel` on the host.

  Args:
    out: The fetched (floats, ints) of the kernel.
    shift: The prescale exponent of the leaf.

  Returns:
    The reductions, or None when a value of the tile is outside the range of
    the kernel. The host then computes the tile.
  """
  floats = [float(x) for x in np.asarray(out[0], np.float64)]
  bad, k, n_act, n_pos, n_zero = (
      int(x) for x in np.asarray(out[1]).astype(np.int64)
  )
  if bad:
    return None
  (
      min_snr,
      max_ratio,
      w_ratio,
      w_bound,
      zero_max,
      z_q,
      z_n,
      t_max,
      k_u,
      max_ulp,
  ) = floats[:_DC_SPATIAL_FLOATS]
  # From the frame of the tile to the prescaled units, for variances.
  to_pre = 2 * (k - _DC_SPATIAL_FRAME - shift)
  # The top scores, then the ulp of each one.
  pairs = floats[_DC_SPATIAL_FLOATS:]
  tops, ulps = pairs[: len(pairs) // 2], pairs[len(pairs) // 2 :]
  return DcSpatialSums(
      n_act=n_act,
      min_snr=min_snr,
      n_pos=n_pos,
      max_ratio=max_ratio,
      worst=(w_ratio, w_bound),
      n_zero=n_zero,
      zero_max=math.ldexp(zero_max, to_pre),
      zero_worst=(math.ldexp(z_q, to_pre), z_n),
      t_max=t_max,
      k_u=k_u,
      max_ulp=max_ulp,
      top=tuple((t, u) for t, u in zip(tops, ulps, strict=True) if t > 0.0),
  )


def dc_column_state(
    state: Any, shift: int, length: int, components: int
) -> DcColumnState:
  """Returns a fetched column state as column sums.

  Args:
    state: The fetched column state.
    shift: The prescale exponent of the leaf.
    length: Columns of the key.
    components: Components per element.
  """
  st = np.asarray(state, np.float64)
  fl = _DC_COLUMN_FIELDS * length
  head = st[:fl].reshape(_DC_COLUMN_FIELDS, length)
  return DcColumnState(
      n=head[0],
      mean=st[fl : fl + length * components].reshape(length, components),
      m2=np.maximum(head[1] + head[2], 0.0),
      s2=np.maximum(head[3] + head[4], 0.0),
      s4=np.maximum(head[5] + head[6], 0.0),
      scale=np.ldexp(head[7], head[8].astype(np.int64) - 2 * shift),
  )


# --- Energy fit of the derived checks ---------------------------------------
#
# `dc_fit_energy_kernel` gives the binned sums of `sqnr._dc_fit_energy` for
# one row tile and adds them to a state per shard on the device. A bin is a
# pair of binary exponents (kv, kh) of v and h in the prescaled units of
# `sqnr`, in a window of DC_FIT_V_BINS x DC_FIT_H_BINS bins that the host sets
# per shard. Each sum is kept relative to the scale of its bin: v * 2**-kv and
# h * 2**-kh are in [0.5, 1), and e**2 * 2**-kv is about e**2 / v. Thus one
# float32 state holds bins far apart in scale. Each tile is added with its
# rounding error (TwoSum), so the sums over many tiles stay close to the
# float64 sums. The frame of a tile and its range test come from
# `_dc_tile_frame`, as in `dc_spatial_kernel`. A tile with a value outside the
# range, or with a bin outside the window, adds nothing, and the host computes
# it.

# ArrayOps methods that the fit kernel needs beyond the other kernels.
DC_FIT_OPS = ("concatenate", "segment_sum")
# Bins of the window per exponent of v, and per exponent of h. Bin 0 of h
# holds the elements with h = 0.
DC_FIT_V_BINS = 256
DC_FIT_H_BINS = 256
# Sums per bin: n, v, h, v**2, v h, h**2, e**2, e**2 v and e**2 h.
_DC_FIT_SUMS = 9
# Exact coarse parts split off each value before the scatter-add.
_DC_FIT_SPLITS = 2
# Length of the parameter vector of `dc_fit_energy_params`.
_DC_FIT_PARAMS = 3


def dc_fit_state_size() -> int:
  """Returns the length of the bin state of a shard (sums, then errors)."""
  return 2 * _DC_FIT_SUMS * DC_FIT_V_BINS * DC_FIT_H_BINS


def dc_fit_energy_params(*, shift: int, kh_top: int) -> np.ndarray:
  """Returns the parameter vector of `dc_fit_energy_kernel`.

  The window holds the exponents kv <= 0 of v, because every prescaled v is
  below 1, and the exponents kh <= kh_top of h.

  Args:
    shift: The prescale exponent of the leaf.
    kh_top: The largest binary exponent of h in the window, in the prescaled
      units.
  """
  return np.array(
      [shift, 1 - DC_FIT_V_BINS, kh_top - (DC_FIT_H_BINS - 2)],
      dtype=np.float64,
  )


def _dc_coarse_part(ops: ArrayOps, x: Any, count: int, dtype: str) -> Any:
  """Returns the coarse part of the non-negative values x, per column.

  The coarse part of a value is the value with its bits below a quantum of
  its column set to 0. The quantum is 2**(m + b - nmant - 1), with 2**m above
  the largest value of the column and 2**b above count. Then any sum of at
  most count coarse parts of a column is a multiple of the quantum below
  2**(m + b), so it is exact in dtype, in any order. x minus its coarse part
  is exact too, and below the quantum.

  Args:
    ops: The array operations.
    x: Values >= 0, shape (rows, columns).
    count: The largest count of values in one sum, at least rows.
    dtype: The kernel dtype.
  """
  nmant, _, ibits = _KERNEL_FLOATS[dtype]
  bits = ops.abs_bits(x)
  top = _exponent(ops, ops.abs_bits(ops.max(x, 0)), dtype)
  quantum = top + (count.bit_length() - nmant - 1)
  # Count of low bits to set to 0. With nmant + 1 or more, the value is below
  # the quantum and its coarse part is 0.
  low = quantum - _exponent(ops, bits, dtype) + nmant + 1
  mask = (1 << ops.astype(_clip(ops, low, 0, nmant), ibits)) - 1
  coarse = ops.from_bits(ops.astype(bits, ibits) & ~mask, dtype)
  return ops.where(low > nmant, 0.0, coarse)


def _dc_fit_bin_values(
    ops: ArrayOps,
    dtype: str,
    frame: _DcTileFrame,
    *,
    params: Any,
    col: Any,
    rows: int,
    length: int,
) -> tuple[Any, Any, Any]:
  """Returns the values that a row tile adds to its bins.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    frame: The output of `_dc_tile_frame`.
    params: The output of `dc_fit_energy_params`.
    col: The column means of y**2 of the tile columns over their largest one,
      shape (length * components,).
    rows: Rows of the tile layout (`dc_tile_layout`).
    length: Row length.

  Returns:
    (the sums of each element, shape (elements, _DC_FIT_SUMS) and 0 for an
    element that adds nothing, the bin index of each element, the count of
    elements with a bin outside the window).
  """
  shift, kv_low, kh_low = (
      ops.astype(params[i], "int32") for i in range(_DC_FIT_PARAMS)
  )
  h = _dc_kernel_energy(
      ops, dtype, y2=frame.y2, mk=frame.mk, col=col, rows=rows, length=length
  )
  has_h = h > 0.0
  kv = _exponent(ops, ops.abs_bits(frame.v), dtype)
  kh = _exponent(ops, ops.abs_bits(h), dtype)
  # From the frame of the tile to the prescaled units, for variances.
  off = 2 * (frame.j - shift)
  iv = kv + off - kv_low
  ih = ops.where(has_h, kh + off - kh_low + 1, 0)
  vn = _scale_pow2(ops, frame.v, kv, dtype)
  hn = ops.where(has_h, _scale_pow2(ops, h, kh, dtype), 0.0)
  en = _scale_pow2(ops, frame.e * frame.e, kv, dtype)
  # Bin 0 of h holds only h = 0, so a positive h needs a bin of 1 or more.
  ih_ok = (ih >= 1) & (ih < DC_FIT_H_BINS)
  ok = (iv >= 0) & (iv < DC_FIT_V_BINS) & (~has_h | ih_ok)
  ok = ok & ops.isfinite(en) & ops.isfinite(hn)
  # Bin 0 of v (reference zeros) stays out, as in `sqnr._dc_fit_energy`.
  keep = frame.mk & (frame.v > 0.0)
  outside = ops.sum(keep & ~ok)
  keep = keep & ok
  sums = [ops.astype(keep, dtype), vn, hn, vn * vn, vn * hn, hn * hn]
  sums += [en, en * vn, en * hn]
  data = ops.stack([ops.where(keep, s, 0.0) for s in sums], -1)
  data = ops.reshape(data, (-1, _DC_FIT_SUMS))
  ids = ops.where(keep, iv * DC_FIT_H_BINS + ih, 0)
  return data, ops.reshape(ids, (-1,)), outside


def _dc_fit_scatter(
    ops: ArrayOps, dtype: str, *, data: Any, ids: Any
) -> tuple[Any, Any]:
  """Returns the sums of data per bin, and their rounding errors, both flat.

  A float32 scatter-add can lose 1e-3 of a sum when it adds in sequence (as on
  a CPU), and the fit can amplify that. The coarse parts of the values add up
  exactly in any order, so only the last fine part carries a rounding error.
  Each split moves about 5 bits into an exact part.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    data: The output sums of `_dc_fit_bin_values`.
    ids: The output bin indexes of `_dc_fit_bin_values`.
  """
  count = data.shape[0]
  parts, rest = [], data
  for _ in range(_DC_FIT_SPLITS):
    parts.append(_dc_coarse_part(ops, rest, count, dtype))
    rest = rest - parts[-1]
  part = ops.segment_sum(
      ops.concatenate(parts + [rest], 1), ids, DC_FIT_V_BINS * DC_FIT_H_BINS
  )
  sums, errs = part[:, :_DC_FIT_SUMS], part[:, :_DC_FIT_SUMS] * 0.0
  for i in range(1, _DC_FIT_SPLITS + 1):
    sums, err = _two_sum(
        sums, part[:, i * _DC_FIT_SUMS : (i + 1) * _DC_FIT_SUMS]
    )
    errs = errs + err
  return ops.reshape(sums, (-1,)), ops.reshape(errs, (-1,))


def dc_fit_energy_kernel(
    ops: ArrayOps,
    dtype: str,
    n: Any,
    r: Any,
    c: Any,
    params: Any,
    col: Any,
    state: Any,
    *,
    rows: int,
    length: int,
    fmts: tuple[tuple[int, int, int, int], ...],
) -> Any:
  """Device form of the binned sums of `sqnr._dc_fit_energy` for a row tile.

  Args:
    ops: The array operations.
    dtype: The kernel dtype.
    n: The element count of the tile, rows * length.
    r: The flat reference tile.
    c: The flat candidate tile.
    params: The output of `dc_fit_energy_params`.
    col: The column means of y**2 of the tile columns over their largest one,
      shape (length * components,).
    state: The bin state of the shard, of `dc_fit_state_size`.
    rows: Rows of the tile layout (`dc_tile_layout`).
    length: Row length.
    fmts: (nmant, minexp, emax, block) of each rounding format.

  Returns:
    (the count of values outside the range of the kernel, the new state). A
    tile with such values keeps the state as it is.
  """
  del n  # Unused: the layout gives the count.
  frame = _dc_tile_frame(ops, dtype, r, c, rows=rows, length=length, fmts=fmts)
  data, ids, outside = _dc_fit_bin_values(
      ops, dtype, frame, params=params, col=col, rows=rows, length=length
  )
  sums, errs = _dc_fit_scatter(ops, dtype, data=data, ids=ids)
  total = DC_FIT_V_BINS * DC_FIT_H_BINS * _DC_FIT_SUMS
  state = state[: 2 * total]
  hi, err = _two_sum(state[:total], sums)
  # A sum above the float32 range is computed on the host.
  bad = frame.bad + outside + ops.sum(~ops.isfinite(hi) | ~ops.isfinite(err))
  merged = ops.reshape(ops.stack([hi, state[total:] + (err + errs)], 0), (-1,))
  bad = ops.astype(bad, "int32")
  return ops.stack([bad], 0), ops.where(bad > 0, state, merged)


class DcFitBins(NamedTuple):
  """The bins with elements of a fetched bin state of a shard.

  Attributes:
    kv: The binary exponent of v of each bin, in the prescaled units of `sqnr`.
    kh: The binary exponent of h of each bin, in the same units. 0 for the bins
      of h = 0.
    has_h: False for the bins of h = 0.
    sums: The sums of each bin, shape (_DC_FIT_SUMS, bins), in the order of
      `dc_fit_energy_kernel`, in the prescaled units.
  """

  kv: np.ndarray
  kh: np.ndarray
  has_h: np.ndarray
  sums: np.ndarray


def dc_fit_bins(state: Any, params: np.ndarray) -> DcFitBins:
  """Returns the bins with elements of a fetched state of a shard.

  Args:
    state: The fetched state from `dc_fit_energy_kernel`.
    params: The output of `dc_fit_energy_params` for the shard.
  """
  flat_state = np.asarray(state, np.float64)
  total = DC_FIT_V_BINS * DC_FIT_H_BINS * _DC_FIT_SUMS
  all_sums = (flat_state[:total] + flat_state[total : 2 * total]).reshape(
      -1, _DC_FIT_SUMS
  )
  idx = np.flatnonzero(all_sums[:, 0] > 0.0)
  bin_sums = all_sums[idx].T
  iv, ih = np.divmod(idx, DC_FIT_H_BINS)
  has_h = ih > 0
  _, kv_low, kh_low = (int(p) for p in params)
  kv = iv + kv_low
  kh = np.where(has_h, ih - 1 + kh_low, 0)
  exps = [0 * kv, kv, kh, 2 * kv, kv + kh, 2 * kh, kv, 2 * kv, kv + kh]
  return DcFitBins(kv, kh, has_h, np.ldexp(bin_sums, np.stack(exps)))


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
      extras: Sequence[Any] = (),
  ) -> tuple[Any, int]:
    """Starts the kernel on one tile and does not wait for its outputs.

    Args:
      kernel: The kernel function, before `ArrayOps` and dtype are bound.
      dtype: The kernel dtype.
      operands: The operands, in the order of the kernel arguments.
      sl: The slices of the tile.
      statics: (name, value) of the keyword arguments that set the shapes of the
        kernel. Each set of values compiles once.
      extras: Whole arrays that follow the tiles in the kernel arguments. A
        NumPy array goes to the device of the tiles, flat and in the kernel
        dtype. Any other value is already there (an output of `put` or of a
        kernel).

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
    for x in extras:
      if isinstance(x, np.ndarray):
        x = self.backend.tile(x.reshape(-1), (), x.size, dtype, like=like)
      tiles.append(x)
    key = (self.backend.NAME, kernel, dtype, statics)
    if key not in _COMPILED:
      _COMPILED[key] = self.backend.compile(
          functools.partial(kernel, self.backend.OPS, dtype, **dict(statics)),
          dtype,
      )
    return _COMPILED[key](np.int32(n), *tiles), n

  def put(self, x: np.ndarray, dtype: str, *like: TileOperand) -> Any:
    """Returns the host array x flat in dtype, on the device of the tiles.

    The device is the one that `_launch` picks for tiles of the operands like:
    the device of the first operand that is an array of the backend. A kernel
    operand made once with `put` does not move to the device again for each
    tile.

    Args:
      x: A host array.
      dtype: The kernel dtype.
      *like: The tile operands of the kernel.
    """
    x = np.asarray(x).reshape(-1)
    target = self._like([_source(op).array for op in like])
    return self.backend.tile(x, (), x.size, dtype, like=target)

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

  def start_dc_spatial(
      self,
      dtype: str,
      r: TileOperand,
      c: TileOperand,
      sl: tuple[slice, ...],
      shift: int,
      params: np.ndarray,
      fmts: Sequence[tuple[int, int, int, int]],
      *,
      block: int,
      safety: float,
      top: int,
      col: np.ndarray | None = None,
      state: Any = None,
  ) -> tuple[Pending, Any]:
    """Starts `dc_spatial_kernel` on a row tile with at least one element.

    Args:
      dtype: The kernel dtype.
      r: The reference.
      c: The candidate.
      sl: The tile slices.
      shift: The prescale exponent of the leaf.
      params: The output of `dc_spatial_params`, or of `put` for it.
      fmts: (nmant, minexp, emax, block) of each rounding format.
      block: The block size of the block check.
      safety: The safety factor of the block check.
      top: Count of the largest distinct spike scores to return.
      col: The column means of y**2 of the tile columns over their largest one,
        flat in (length, components) order, for the energy term: a NumPy array,
        or the output of `put`. None for no energy term.
      state: The column state of the key of the tile: an output of this method,
        or a NumPy array of zeros of `dc_column_state_size` for the first tile
        of a key. None for no column sums.

    Returns:
      (the tile, whose result is that of `dc_spatial_partials`, the new column
      state or None). The state stays on the device. `dc_column_state` reads it
      after `fetch`.
    """
    rows, length, _ = dc_tile_layout(self.tile_shape(r, sl))
    statics = (
        ("rows", rows),
        ("length", length),
        ("fmts", tuple(tuple(int(v) for v in f) for f in fmts)),
        ("block", int(block)),
        ("safety", float(safety)),
        ("top", int(top)),
        ("energy", col is not None),
        ("columns", state is not None),
    )
    extras = [params]
    if col is not None:
      extras.append(col)
    if state is not None:
      extras.append(state)
    out, _ = self._launch(dc_spatial_kernel, dtype, (r, c), sl, statics, extras)
    new_state = out[2] if state is not None else None
    return (
        Pending(out[:2], lambda res: dc_spatial_partials(res, shift)),
        new_state,
    )

  def start_dc_fit_energy(
      self,
      dtype: str,
      r: TileOperand,
      c: TileOperand,
      sl: tuple[slice, ...],
      fmts: Sequence[tuple[int, int, int, int]],
      *,
      params: Any,
      col: Any,
      state: Any,
  ) -> tuple[Pending, Any]:
    """Starts `dc_fit_energy_kernel` on a row tile with at least one element.

    Args:
      dtype: The kernel dtype.
      r: The reference.
      c: The candidate.
      sl: The tile slices.
      fmts: (nmant, minexp, emax, block) of each rounding format.
      params: The output of `dc_fit_energy_params`, or of `put` for it.
      col: The column means of y**2 of the tile columns over their largest one,
        flat in (length, components) order: a NumPy array, or the output of
        `put`.
      state: The bin state of the shard: an output of this method, or a NumPy
        array of zeros of `dc_fit_state_size` for the first tile.

    Returns:
      (the tile, whose result is True when a value of the tile is outside the
      range of the kernel and the host computes the tile, the new state). The
      state stays on the device. `dc_fit_bins` reads it after `fetch`.
    """
    rows, length, _ = dc_tile_layout(self.tile_shape(r, sl))
    statics = (
        ("rows", rows),
        ("length", length),
        ("fmts", tuple(tuple(int(v) for v in f) for f in fmts)),
    )
    out, _ = self._launch(
        dc_fit_energy_kernel, dtype, (r, c), sl, statics, (params, col, state)
    )
    bad, new_state = out
    return Pending(bad, lambda res: bool(np.asarray(res)[0])), new_state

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
