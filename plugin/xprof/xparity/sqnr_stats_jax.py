"""JAX backend of the per-tile SQNR reductions.

`sqnr.audit_leaf` uses this module for JAX arrays, through
`sqnr_stats.load_backend`. `sqnr` does not import it, so importing xparity
does not import JAX. The reduction math is the `_kernel` functions of
`sqnr_stats`, written once against `sqnr_stats.ArrayOps`. This module gives
those functions JAX operations, compiles them with `jax.jit`, and moves the
data:
  - `unique_shards` splits a global array into its addressable shards, one
    per index, so a sharded leaf is reduced shard by shard on the device that
    holds the shard. No data moves between devices.
  - `tile` cuts one tile out of a shard on its device (`lax.dynamic_slice`
    with traced starts), flattens it and pads it to a power-of-two length, so
    each kernel compiles for few shapes.
  - `read` copies one tile to the host, for the checks whose work depends on
    the values.

Kernels for 8-bit, 16-bit and 32-bit data run in float32. Data of 64-bit
floats or of integers wider than 16 bits runs in float64 where the device
has it (CPU, GPU), with 64-bit types enabled for that call only. On a device
without float64 (TPU), and for the 6-bit float formats, `compute_dtype`
returns None and `sqnr` reads those tiles to the host.

Known limits:
  - On TPU, 64-bit float leaves and leaves of integers wider than 16 bits do
    not run on the device. `sqnr` reads them to the host tile by tile.
  - The 6-bit float formats (float6_e2m3fn, float6_e3m2fn) do not run on the
    device on any platform. `sqnr` reads them to the host tile by tile.
  - On TPU, the device kernels count bfloat16 subnormal values
    (|x| < 2**-126) as zero. The TPU flushes them in every operation that
    reads bfloat16 values, a bitcast included, so the kernels cannot read
    them from their bits. The checks that read tiles to the host see them.
    The verdict can move either way. A false pass is possible: a zero
    reference with subnormal candidate values, or an all-subnormal reference
    with a wrong subnormal candidate, reads as exact on the device, so the
    audit passes and the host checks do not run. A leaf of mostly subnormal
    values can also fail on TPU and pass on the host (a false fail). When
    normal values well above 2**-126 carry the signal and the error of the
    leaf, the subnormal energy is too small to change the verdict. Subnormal
    float32, float16 and 8-bit float values are exact.
  - The device kernels give the per-tile sums of the fixed-shape passes.
    The window sums of the correlation check also run on the device, for
    float32 kernel dtypes and leaves of at least `sqnr._DC_DEVICE_MIN_TILES`
    row tiles. With them, the block-noise, spike and column-noise sums run on
    the device for leaves of at least `sqnr._DC_SPATIAL_DEVICE_MIN_TILES` row
    tiles. The binned sums of the energy fit run on the device for leaves of
    at least `sqnr._DC_FIT_DEVICE_MIN_TILES` row tiles. The first fit pass of
    the derived checks still reads each tile to the host. On a large leaf, it
    takes most of the audit time.

This module imports only the standard library, NumPy, ml_dtypes, JAX and the
xparity `sqnr_stats` module, so standalone benchmark harnesses can carry its
source inline. Where the xparity package cannot be imported, it uses the
`sqnr_stats` module that the harness loaded first as `xparity_sqnr_stats`.
The harness loads this source as `INLINE_JAX_BACKEND_MODULE`, after
`sqnr_stats` and before `sqnr`.
"""

from collections.abc import Callable, Iterator, Sequence
import contextlib
import functools
import sys
import time
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

# Module name under which a harness that carries this source inline loads it.
# It is `sqnr_stats.BACKEND_MODULES[sqnr_stats.BACKEND_JAX][1]`.
INLINE_JAX_BACKEND_MODULE = "xparity_sqnr_stats_jax"
# Module name of the inline `sqnr_stats` source (`sqnr.INLINE_STATS_MODULE`).
_INLINE_STATS_MODULE = "xparity_sqnr_stats"

if not __package__ and _INLINE_STATS_MODULE in sys.modules:
  # Loaded from source by a harness: use the sqnr_stats source it loaded, also
  # where an installed xparity package could be imported, so that `sqnr` and
  # this module use the same sqnr_stats.
  sqnr_stats = sys.modules[_INLINE_STATS_MODULE]
else:
  try:
    # pylint: disable=g-import-not-at-top
    from xprof.xparity import sqnr_stats
  except ImportError:
    if _INLINE_STATS_MODULE not in sys.modules:
      raise ImportError(
          "sqnr_stats_jax needs sqnr_stats. Where the xparity package cannot"
          " be imported, load the sqnr_stats source as module"
          f" {_INLINE_STATS_MODULE!r} before the sqnr_stats_jax source."
      ) from None
    sqnr_stats = sys.modules[_INLINE_STATS_MODULE]

NAME = sqnr_stats.BACKEND_JAX

# 6-bit float formats. XLA CPU cannot convert them, so they stay on the host.
_HOST_ONLY_DTYPES = frozenset({"float6_e2m3fn", "float6_e3m2fn"})
# Platforms without float64 arithmetic.
_NO_FLOAT64_PLATFORMS = frozenset({"tpu"})
# "kernel/dtype" -> [compile count, compile seconds], for `compile_stats`.
_COMPILE_STATS: dict[str, list[Any]] = {}


def _two_sum(
    a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]
) -> tuple[jax.Array, jax.Array]:
  """Adds two (hi, lo) pairs, with the rounding error of hi + hi in lo."""
  (ah, al), (bh, bl) = a, b
  s = ah + bh
  bb = s - ah
  err = (ah - (s - bb)) + (bh - bb)
  return s, al + bl + err


def _axes(ndim: int, axis: int | tuple[int, ...] | None) -> tuple[int, ...]:
  if axis is None:
    return tuple(range(ndim))
  axes = axis if isinstance(axis, tuple) else (axis,)
  return tuple(a % ndim for a in axes)


class JaxOps:
  """`sqnr_stats.ArrayOps` for JAX arrays, inside `jax.jit`."""

  name = sqnr_stats.BACKEND_JAX

  def where(self, cond: Any, x: Any, y: Any) -> Any:
    return jnp.where(cond, x, y)

  def abs(self, x: Any) -> Any:
    return jnp.abs(x)

  def isfinite(self, x: Any) -> Any:
    return jnp.isfinite(x)

  def isnan(self, x: Any) -> Any:
    return jnp.isnan(x)

  def sqrt(self, x: Any) -> Any:
    return jnp.sqrt(x)

  def any(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    return jnp.any(x, axis)

  def all(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    return jnp.all(x, axis)

  def sum(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    return jnp.sum(x, axis)

  def compensated_sum(
      self, x: Any, axis: int | tuple[int, ...] | None = None
  ) -> tuple[Any, Any]:
    x = jnp.asarray(x)
    zero = jnp.zeros((), x.dtype)
    hi, lo = lax.reduce(
        (x, jnp.zeros_like(x)), (zero, zero), _two_sum, _axes(x.ndim, axis)
    )
    return hi, lo

  def max(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    return jnp.max(x, axis)

  def min(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    return jnp.min(x, axis)

  def maximum(self, x: Any, y: Any) -> Any:
    return jnp.maximum(x, y)

  def astype(self, x: Any, dtype: str) -> Any:
    return jnp.asarray(x).astype(dtype)

  def reshape(self, x: Any, shape: Sequence[int]) -> Any:
    return jnp.reshape(x, tuple(shape))

  def pad_to(self, x: Any, shape: Sequence[int]) -> Any:
    x = jnp.asarray(x)
    target = tuple(shape)
    if len(target) != x.ndim:
      raise ValueError(f"pad_to rank mismatch: {x.shape} vs {target}")
    if x.shape == target:
      return x
    return jnp.pad(
        x, [(0, n - d) for d, n in zip(x.shape, target, strict=True)]
    )

  def frexp_exponent(self, x: Any) -> Any:
    return jnp.frexp(x)[1].astype(jnp.int32)

  def ldexp(self, x: Any, n: Any) -> Any:
    return jnp.ldexp(x, n)

  def to_host(self, x: Any) -> np.ndarray:
    return np.asarray(jax.device_get(x))

  def real(self, x: Any) -> Any:
    return jnp.real(x)

  def imag(self, x: Any) -> Any:
    return jnp.imag(x)

  def stack(self, xs: Sequence[Any], axis: int) -> Any:
    return jnp.stack(xs, axis=axis)

  def concatenate(self, xs: Sequence[Any], axis: int) -> Any:
    return jnp.concatenate(xs, axis=axis)

  def swapaxes(self, x: Any, axis1: int, axis2: int) -> Any:
    return jnp.swapaxes(x, axis1, axis2)

  def abs_bits(self, x: Any) -> Any:
    x = jnp.asarray(x)
    uint = {2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint64}[x.dtype.itemsize]
    mask = np.array(np.iinfo(uint).max >> 1, uint)
    return lax.bitcast_convert_type(x, uint) & mask

  def signbit(self, x: Any) -> Any:
    return jnp.signbit(x)

  def arange(self, n: int) -> Any:
    return jnp.arange(n, dtype=jnp.int32)

  def is_complex(self, x: Any) -> bool:
    return bool(jnp.iscomplexobj(x))

  def from_bits(self, x: Any, dtype: str) -> Any:
    return lax.bitcast_convert_type(x, dtype)

  def segment_sum(self, x: Any, ids: Any, n: int) -> Any:
    return jax.ops.segment_sum(x, ids, n)


OPS = JaxOps()


def _needs_x64(dtype: Any) -> bool:
  """Returns whether arrays of dtype need JAX 64-bit types enabled."""
  try:
    dt = np.dtype(dtype)
  except TypeError:
    return False
  return dt.itemsize >= (16 if dt.kind == "c" else 8)


@contextlib.contextmanager
def _x64(enabled: bool) -> Iterator[None]:
  """Enables JAX 64-bit types inside the block when `enabled` is True."""
  if not enabled:
    yield
    return
  with jax.enable_x64(True):
    yield


def _platform(like: Any) -> str:
  if isinstance(like, jax.Array):
    return next(iter(like.devices())).platform
  return jax.default_backend()


def _kind(dt: np.dtype) -> str | None:
  """Returns "c", "f" or "i" (integer or bool) for a numeric dtype, else None.

  The ml_dtypes formats have dtype kind "V", so they are classified by
  `ml_dtypes.finfo` and `ml_dtypes.iinfo`.

  Args:
    dt: A dtype.
  """
  if dt.kind == "c":
    return "c"
  if dt.kind == "f":
    return "f"
  if dt.kind in "biu":
    return "i"
  if dt.kind != "V":
    return None
  for info, kind in ((ml_dtypes.finfo, "f"), (ml_dtypes.iinfo, "i")):
    try:
      info(dt)
    except (TypeError, ValueError):
      continue
    return kind
  return None


def compute_dtype(dtypes: Sequence[Any], like: Any) -> str | None:
  """Returns the kernel dtype for operands of these dtypes, or None.

  See `sqnr_stats.DeviceBackend.compute_dtype`.

  Args:
    dtypes: The dtypes of the kernel operands.
    like: An array on the device that runs the kernel, or None for the default
      device.
  """
  wide = False
  for dtype in dtypes:
    try:
      dt = np.dtype(dtype)
    except TypeError:
      return None
    if dt.name in _HOST_ONLY_DTYPES:
      return None
    kind = _kind(dt)
    if kind is None:
      return None
    wide |= dt.itemsize > {"c": 8, "f": 4, "i": 2}[kind]
  if not wide:
    return "float32"
  if _platform(like) in _NO_FLOAT64_PLATFORMS:
    return None
  return "float64"


def _box(index: tuple[slice, ...], shape: Sequence[int]) -> sqnr_stats.Box:
  return tuple(s.indices(d)[:2] for s, d in zip(index, shape))


def unique_shards(x: Any) -> list[tuple[sqnr_stats.Box, Any]]:
  """Returns (box, local array) per addressable index of x.

  See `sqnr_stats.DeviceBackend.unique_shards`.

  Args:
    x: A host array or a JAX array.
  """
  if not isinstance(x, jax.Array):
    x = np.asarray(x)
    return [(tuple((0, int(d)) for d in x.shape), x)]
  shape = tuple(x.shape)
  out, seen = [], set()
  for shard in x.addressable_shards:
    box = _box(shard.index, shape)
    if box not in seen:
      seen.add(box)
      out.append((box, shard.data))
  return out


def _swap_minor(sl: tuple[Any, ...]) -> tuple[Any, ...]:
  return sl[:-2] + (sl[-1], sl[-2]) if len(sl) >= 2 else sl


def _array_slices(
    x: Any, sl: tuple[slice, ...], swap: bool
) -> tuple[slice, ...]:
  """Returns full slices of x for tile slices sl of x, swapped if `swap`."""
  shape = tuple(int(d) for d in np.shape(x))
  if swap:
    shape = _swap_minor(shape)
  full = sqnr_stats.full_slices(sl, shape)
  return _swap_minor(full) if swap else full


@functools.partial(jax.jit, static_argnames=("sizes",))
def _slice(x: jax.Array, starts: tuple[Any, ...], sizes: tuple[int, ...]):
  """Returns the part of x of this size at the traced starts."""
  return lax.dynamic_slice(x, starts, sizes)


@functools.partial(jax.jit, static_argnames=("sizes", "swap", "size", "dtype"))
def _cut(
    x: jax.Array,
    starts: tuple[Any, ...],
    *,
    sizes: tuple[int, ...],
    swap: bool,
    size: int,
    dtype: str,
) -> jax.Array:
  """Returns one tile of x, flattened, converted and padded to `size`."""
  t = lax.dynamic_slice(x, starts, sizes)
  if swap:
    t = jnp.swapaxes(t, -2, -1)
  t = t.reshape(-1).astype(dtype)
  return jnp.pad(t, (0, size - t.shape[0]))


def _tile_dtype(x: Any, dtype: str) -> str:
  """Returns the kernel dtype, or its complex dtype for a complex x."""
  if np.dtype(x.dtype).kind != "c":
    return dtype
  return "complex64" if dtype == "float32" else "complex128"


def _device(x: Any) -> Any:
  if isinstance(x, jax.Array):
    return next(iter(x.devices()))
  return None


def tile(
    x: Any,
    sl: tuple[slice, ...],
    size: int,
    dtype: str,
    *,
    swap: bool = False,
    like: Any = None,
) -> jax.Array:
  """Returns x[sl] flattened, converted and padded to `size` on a device.

  See `sqnr_stats.DeviceBackend.tile`.

  Args:
    x: A host array or a JAX array on one device.
    sl: The tile slices of x (with its minor axes swapped if `swap`).
    size: The padded length.
    dtype: The kernel dtype.
    swap: Read x with its two minor axes swapped.
    like: The tile goes to the device of this array, or to the device of x.
  """
  if not isinstance(x, jax.Array):
    x = np.asarray(x)
  full = _array_slices(x, sl, swap)
  target = _device(like) or _device(x)
  out_dtype = _tile_dtype(x, dtype)
  with _x64(dtype == "float64" or _needs_x64(x.dtype)):
    if isinstance(x, jax.Array):
      starts = tuple(np.int32(s.start) for s in full)
      sizes = tuple(s.stop - s.start for s in full)
      if target is not None and _device(x) != target:
        # Cuts x in its own dtype on its own device, and moves only that part.
        # The conversion runs on the target device, so a float64 kernel dtype
        # chosen for the target never runs on a device without float64.
        x = jax.device_put(_slice(x, starts, sizes), target)
        starts = tuple(np.int32(0) for _ in sizes)
      return _cut(x, starts, sizes=sizes, swap=swap, size=size, dtype=out_dtype)
    host = x[full] if full else x
    if swap:
      host = np.swapaxes(host, -2, -1)
    host = host.reshape(-1).astype(out_dtype)
    host = np.pad(host, (0, size - host.shape[0]))
    return jax.device_put(host, target)


def compile(  # pylint: disable=redefined-builtin
    fn: Callable[..., Any], dtype: str
) -> Callable[..., Any]:
  """Returns fn compiled ahead of time per tile shape and device.

  See `sqnr_stats.DeviceBackend.compile`. A float64 kernel runs with 64-bit
  types enabled. `compile_stats` reports the compile count and time.

  Args:
    fn: A kernel of `sqnr_stats` with the operations and dtype bound.
    dtype: The kernel dtype.
  """
  jitted = jax.jit(fn)
  name = getattr(getattr(fn, "func", fn), "__name__", "kernel")
  executables: dict[tuple[Any, ...], Any] = {}

  def run(n: Any, *tiles: Any) -> Any:
    key = tuple((t.shape, str(t.dtype), _device(t)) for t in tiles)
    with _x64(dtype == "float64"):
      if key not in executables:
        start = time.perf_counter()
        executables[key] = jitted.lower(n, *tiles).compile()
        stats = _COMPILE_STATS.setdefault(f"{name}/{dtype}", [0, 0.0])
        stats[0] += 1
        stats[1] += time.perf_counter() - start
      return executables[key](n, *tiles)

  return run


def compile_stats() -> dict[str, tuple[int, float]]:
  """Returns (compile count, compile seconds) per "kernel/dtype" so far."""
  return {k: (int(c), float(s)) for k, (c, s) in _COMPILE_STATS.items()}


def fetch(tree: Any) -> Any:
  """Returns the arrays in tree as host NumPy arrays."""
  return jax.device_get(tree)


def read(x: Any, sl: tuple[slice, ...]) -> np.ndarray:
  """Returns x[sl] as a host NumPy array.

  A tile of a JAX array is cut on its device first, so only the tile moves
  to the host, and the array keeps no host copy.

  Args:
    x: A host array or a JAX array on one device.
    sl: The tile slices. () is the whole array.
  """
  if not isinstance(x, jax.Array):
    x = np.asarray(x)
    return np.asarray(x[sl] if sl else x)
  with _x64(_needs_x64(x.dtype)):
    if not sl:
      return np.asarray(jax.device_get(x))
    full = sqnr_stats.full_slices(sl, x.shape)
    starts = tuple(np.int32(s.start) for s in full)
    sizes = tuple(s.stop - s.start for s in full)
    return np.asarray(jax.device_get(_slice(x, starts, sizes)))


def _host_wide(x: Any) -> np.ndarray:
  """Returns x on the host as float32, or complex64 for complex x.

  astype(order="C") gives a C-contiguous copy and keeps the shape of a 0-D
  operand, which np.ascontiguousarray does not.

  Args:
    x: A host array or a JAX array on one device.
  """
  host = np.asarray(jax.device_get(x) if isinstance(x, jax.Array) else x)
  wide_dtype = np.complex64 if np.iscomplexobj(host) else np.float32
  return host.astype(wide_dtype, order="C")


def contraction_energy(spec: str, *operands: Any) -> jax.Array:
  """Returns einsum(spec) of the squared operands, on their devices.

  `sqnr.contraction_energy` calls this for JAX operands. The squares and the
  sum are float32, which TPUs have: a square above the float32 range gives
  inf, and `sqnr.audit_leaf` gives that element no energy term.

  Args:
    spec: The einsum subscripts of the output, for example "mk,kn->mn".
    *operands: The operands, in the order of `spec`.
  """
  squares = []
  for x in operands:
    is_jax = isinstance(x, jax.Array)
    if is_jax and x.committed and np.dtype(x.dtype).name in _HOST_ONLY_DTYPES:
      # XLA cannot convert these dtypes on the device. Converts each local
      # shard on the host and puts it back on its device, so a multi-host
      # array works and the full array is never gathered. The explicit dtype
      # is needed when this process holds no shard of the array. These dtypes
      # are real, so `_host_wide` gives float32.
      x = jax.make_array_from_single_device_arrays(
          x.shape,
          x.sharding,
          [
              jax.device_put(_host_wide(s.data), s.device)
              for s in x.addressable_shards
          ],
          dtype=jnp.float32,
      )
    elif not is_jax or np.dtype(x.dtype).name in _HOST_ONLY_DTYPES:
      # A host operand, or an uncommitted (single-device) array of a host-only
      # dtype: converts on the host, as `tile` does. The result stays
      # uncommitted, so it can still combine with arrays on other devices.
      x = jnp.asarray(_host_wide(x))
    if jnp.iscomplexobj(x):
      squares.append(jnp.square(jnp.abs(x.astype(jnp.complex64))))
    else:
      squares.append(jnp.square(x.astype(jnp.float32)))
  return jnp.einsum(spec, *squares, preferred_element_type=jnp.float32)
