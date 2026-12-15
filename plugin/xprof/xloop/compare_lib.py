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
"""Output comparison on host arrays, with NumPy and ml_dtypes only.

The process that judges correctness never imports JAX or torch, so the
comparison of outputs lives here. A role sends its outputs as host leaves:
plain NumPy arrays, or, for dtypes that NumPy does not know (bfloat16, the
float8 formats, the sub-byte integers), the raw bits as an unsigned integer
array plus the dtype name. Typed PRNG keys travel as their key data plus the
key dtype name, such as `"key<fry>"`. `encode_leaf` and `decode_leaf` convert
between the two forms.

Correctness is exact on structure: every leaf must have the same shape and the
same dtype as the reference leaf. A scalar does not broadcast against an
array, because the engine already rejects outputs whose sizes differ. Then:

  * Integer and bool leaves, the sub-byte integers included, must be equal.
  * Floating-point and complex leaves must be close. As in
    `numpy.testing.assert_allclose(reference, output)`, a finite element
    passes when `|reference - output| <= atol + rtol * |output|`, and a NaN or
    an infinity passes only against the same value at the same place. The
    test runs in the leaf's own width: bfloat16 and the narrower floats in
    float32, float16 in float16, float32 in float32 and float64 in float64.
  * A typed PRNG key matches only a key of the same implementation and shape
    whose key data is equal, whatever the tolerances.

A run picks the numeric checks of float leaves from `CHECKS` (see
`OutputChecks`). Without `allclose` in the set, float leaves skip the `atol`
and `rtol` test (`float_tolerances`), but they still get every exact check
above: shapes, dtypes, and NaN and infinity in the same places.

`atol` and `rtol` are scalars or arrays that broadcast to each leaf. Leaves
are compared in blocks of about a million elements, so no full-size upcast
copy is made. Two large float32 or bfloat16 `jax.Array` leaves are first
compared on their device, and only a few scalars come back. JAX is imported
only then.

The SQNR report of the outputs is in `sqnr_report_lib`, on xparity's `sqnr`
module.
"""

from __future__ import annotations

import ast
import collections.abc
import dataclasses
import math
import sys
from typing import Any

import ml_dtypes
import numpy as np

_Sequence = collections.abc.Sequence
_Mapping = collections.abc.Mapping

# One leaf as a role sends it: an array, `(bits, dtype_name)` for a dtype that
# NumPy cannot carry, a mapping with the keys "bits" and "dtype", or
# `HostKeys`.
WireLeaf = Any

# A tolerance in any form that `numpy.isclose` accepts: a Python number, a
# NumPy scalar, or an array that broadcasts to the leaf.
Tolerance = Any

# The prefix of the dtype name of a typed PRNG key, as JAX prints it, for
# example "key<fry>".
KEY_DTYPE_PREFIX = "key<"

# The host compares leaves in blocks of at most this many elements, so that
# upcast copies and comparison temporaries stay bounded.
_HOST_BLOCK_ELEMENTS = 1 << 20

# Two `jax.Array` leaves with more elements than this are first compared on
# their device. Smaller ones cost one small transfer and compile nothing.
_DEVICE_MIN_ELEMENTS = 1 << 20

# The device flushes subnormal values to zero, and NumPy does not. That can
# change a verdict only through a nonzero value or tolerance below this
# magnitude.
_FLUSH_SAFE_MAGNITUDE = 2.0**-100

# How much of a comparison error a verdict keeps. The first line of an error
# names the failure. The rest can run to pages.
_MAX_ERROR_CHARS = 500


@dataclasses.dataclass(frozen=True, eq=False)
class HostKeys:
  """Typed PRNG keys on the host.

  Attributes:
    dtype_name: The key dtype as JAX prints it, for example "key<fry>". It names
      the implementation of the keys.
    data: The key data, as `jax.random.key_data` returns it: uint32 values with
      the shape of the keys followed by the shape of one key.
  """

  dtype_name: str
  data: np.ndarray

  def __post_init__(self):
    if not is_key_dtype_name(self.dtype_name):
      raise ValueError(f"{self.dtype_name!r} is not a PRNG key dtype name")

  @property
  def dtype(self) -> str:
    """The key dtype name, as `str(keys.dtype)` gives it in JAX."""
    return self.dtype_name

  @property
  def shape(self) -> tuple[int, ...]:
    """The shape of the key data, which ends with the shape of one key."""
    return self.data.shape


def is_key_dtype_name(name: str) -> bool:
  """Returns whether `name` is the dtype name of a typed PRNG key."""
  return name.startswith(KEY_DTYPE_PREFIX) and name.endswith(">")


def needs_bit_view(dtype: np.dtype) -> bool:
  """Returns whether a host dtype must travel as the bits of its values.

  These are the dtypes that only ml_dtypes gives NumPy, such as bfloat16, the
  float8 formats and int4. `dtype.kind` does not find all of them: bfloat16
  has the kind "V", but float8_e5m2 has the kind "f".

  Args:
    dtype: A host array dtype.

  Returns:
    True for an ml_dtypes dtype.
  """
  dtype = np.dtype(dtype)
  return (
      dtype.kind == "V"
      or dtype.type.__module__.partition(".")[0] == "ml_dtypes"
  )


def _bits_dtype(itemsize: int) -> np.dtype:
  """Returns the unsigned dtype that holds the bits of one item, or of 8 bytes.

  Items wider than 8 bytes, such as complex128, travel as several uint64
  words.

  Args:
    itemsize: The size of one item, in bytes.
  """
  if itemsize in (1, 2, 4, 8):
    return np.dtype(f"uint{8 * itemsize}")
  return np.dtype(np.uint64)


def bit_view(array: np.ndarray) -> np.ndarray:
  """Returns an unsigned integer view of the bytes of `array`.

  Args:
    array: A host array.

  Returns:
    For items of 1, 2, 4 or 8 bytes, an array of the same shape and of the
    unsigned dtype of that width. For wider items, such as complex128, uint64
    words with one more axis of `itemsize // 8` words.

  Raises:
    ValueError: If the item size is wider than 8 bytes and not a multiple of 8.
  """
  array = np.asarray(array)
  itemsize = array.dtype.itemsize
  if itemsize in (1, 2, 4, 8):
    return array.view(_bits_dtype(itemsize))
  if itemsize % 8:
    raise ValueError(f"cannot view {array.dtype} items as unsigned words")
  words = itemsize // 8
  flat = np.ascontiguousarray(array).reshape(-1)
  return flat.view(np.uint64).reshape(array.shape + (words,))


def _from_bits(bits: np.ndarray, dtype: np.dtype) -> np.ndarray:
  """Reverses `bit_view`.

  Args:
    bits: Unsigned integer bits, as `bit_view` returns them.
    dtype: The dtype of the values.

  Returns:
    The values.

  Raises:
    ValueError: If `bits` cannot hold values of `dtype`.
  """
  if bits.dtype == dtype:
    return bits
  if bits.dtype.kind == "u":
    if bits.dtype.itemsize == dtype.itemsize:
      return bits.view(dtype)
    if bits.ndim and bits.dtype.itemsize * bits.shape[-1] == dtype.itemsize:
      flat = np.ascontiguousarray(bits).reshape(-1)
      return flat.view(dtype).reshape(bits.shape[:-1])
  raise ValueError(f"bits of dtype {bits.dtype} cannot hold {dtype} values")


def encode_leaf(array: Any) -> WireLeaf:
  """Returns `array` in the form `decode_leaf` reads.

  Args:
    array: A host array, or `HostKeys`.

  Returns:
    The array itself for a native NumPy dtype. For an ml_dtypes dtype such as
    bfloat16 or float8_e5m2, a `(bits, dtype_name)` pair, where `bits` is an
    unsigned integer view of the same bytes. For `HostKeys`, the pair
    `(data, dtype_name)`.
  """
  if isinstance(array, HostKeys):
    return array.data, array.dtype_name
  array = np.asarray(array)
  if not needs_bit_view(array.dtype):
    return array
  return bit_view(array), array.dtype.name


def _dtype_from_name(name: str) -> np.dtype | None:
  """Resolves a dtype name, the ml_dtypes names included, or returns None."""
  ml_type = getattr(ml_dtypes, name, None)
  candidates = [name] if ml_type is None else [ml_type, name]
  for candidate in candidates:
    try:
      return np.dtype(candidate)
    except TypeError:
      continue
  return None


def _wire_pair(leaf: Any) -> tuple[Any, str] | None:
  """Returns `(bits, dtype_name)` if `leaf` is in a bits form, else None.

  A plain pair counts only when its second item names a PRNG key dtype or a
  dtype that travels as bits, so that a two-element list of values is never
  read as bits.

  Args:
    leaf: A wire leaf.
  """
  if isinstance(leaf, _Mapping):
    if "bits" in leaf and "dtype" in leaf:
      return leaf["bits"], str(leaf["dtype"])
    return None
  if not (
      isinstance(leaf, (tuple, list))
      and len(leaf) == 2
      and isinstance(leaf[1], str)
      and not isinstance(leaf[0], str)
  ):
    return None
  name = leaf[1]
  if is_key_dtype_name(name):
    return leaf[0], name
  dtype = _dtype_from_name(name)
  if dtype is not None and (needs_bit_view(dtype) or dtype.itemsize > 8):
    return leaf[0], name
  return None


def decode_leaf(leaf: WireLeaf) -> np.ndarray | HostKeys:
  """Returns the host value that `leaf` stands for.

  Args:
    leaf: An array, a `(bits, dtype_name)` pair, a mapping with the keys "bits"
      and "dtype", or `HostKeys`.

  Returns:
    The array, in its real dtype, or `HostKeys` for typed PRNG keys.

  Raises:
    ValueError: If the bits do not have the item size of the named dtype.
  """
  if isinstance(leaf, HostKeys):
    return leaf
  pair = _wire_pair(leaf)
  if pair is None:
    return np.asarray(leaf)
  bits, dtype_name = pair
  if is_key_dtype_name(dtype_name):
    return HostKeys(dtype_name, np.asarray(bits, dtype=np.uint32))
  dtype = _dtype_from_name(dtype_name)
  if dtype is None:
    raise ValueError(f"unknown dtype {dtype_name!r}")
  if not isinstance(bits, np.ndarray):
    # Bits that went through JSON are a nested list of Python integers.
    bits = np.asarray(bits, dtype=_bits_dtype(dtype.itemsize))
  return _from_bits(bits, dtype)


def _is_integer(dtype: np.dtype) -> bool:
  """Whether `dtype` is an integer type, the ml_dtypes sub-byte ones included."""
  if dtype.kind in "iu":
    return True
  if dtype.kind != "V":
    return False
  try:
    ml_dtypes.iinfo(dtype)
  except ValueError:
    return False
  return True


def _compute_dtype(dtype: np.dtype) -> np.dtype:
  """Returns the dtype that values of `dtype` are compared in.

  Args:
    dtype: A floating-point or complex dtype.

  Returns:
    `dtype` itself for the NumPy floats and complex types. float32 for the
    ml_dtypes floats, which it holds exactly: `numpy.testing` would see
    bfloat16 upcast to float32 too.
  """
  if dtype.kind in "fc" and not needs_bit_view(dtype):
    return dtype
  return np.dtype(np.float32)


def _jax_module() -> Any:
  """Returns the JAX module if this process has imported it, else None."""
  return sys.modules.get("jax")


def _is_jax_array(value: Any) -> bool:
  """Whether `value` is a `jax.Array`, without importing JAX."""
  jax = _jax_module()
  return jax is not None and isinstance(value, jax.Array)


def _is_key_array(value: Any) -> bool:
  """Whether `value` is a `jax.Array` of typed PRNG keys."""
  jax = _jax_module()
  return _is_jax_array(value) and jax.dtypes.issubdtype(
      value.dtype, jax.dtypes.prng_key
  )


def _is_jax_runtime_error(exc: BaseException) -> bool:
  """Whether `exc` or an error it chains is a JAX or XLA runtime error.

  Such errors mean that the device or the run failed, not the comparison, so
  they propagate. The check does not import JAX.

  Args:
    exc: An exception.

  Returns:
    True for a JAX or XLA runtime error.
  """
  seen: set[int] = set()
  current: BaseException | None = exc
  while current is not None and id(current) not in seen:
    seen.add(id(current))
    cls = type(current)
    if cls.__name__ in (
        "JaxRuntimeError",
        "XlaRuntimeError",
    ) and cls.__module__.partition(".")[0] in ("jax", "jaxlib"):
      return True
    current = current.__cause__ or current.__context__
  return False


def _host_value(leaf: Any) -> np.ndarray | HostKeys:
  """Returns a leaf on the host: decoded, or copied from its device."""
  if not _is_jax_array(leaf):
    return decode_leaf(leaf)
  if _is_key_array(leaf):
    jax = _jax_module()
    return HostKeys(str(leaf.dtype), np.asarray(jax.random.key_data(leaf)))
  return _device_to_host(leaf)


def _device_to_host(leaf: Any) -> np.ndarray:
  """Copies a `jax.Array` to the host, without caching the copy on it.

  When JAX copies an array to the host, it keeps the copy on the array. A fresh
  array over the same buffers takes that copy instead and is dropped on
  return, so the copy lives only while the comparison uses it.

  Args:
    leaf: A `jax.Array`.

  Returns:
    The global value of the leaf.
  """
  jax = _jax_module()
  if leaf.is_fully_addressable:
    leaf = jax.make_array_from_single_device_arrays(
        leaf.shape, leaf.sharding, [s.data for s in leaf.addressable_shards]
    )
  return np.asarray(leaf)


def _check_tolerance(value: Tolerance, name: str) -> Tolerance:
  """Returns a tolerance if it is a non-negative number or array.

  Args:
    value: The tolerance.
    name: "atol" or "rtol", for the error message.

  Raises:
    ValueError: If the tolerance is negative, NaN or not numeric.
  """
  array = np.asarray(value)
  if array.dtype.kind not in "biuf":
    raise ValueError(f"{name} must be numeric, got {array.dtype}")
  if not np.all(array >= 0):
    raise ValueError(f"{name} must be non-negative and not NaN")
  if not array.ndim:
    return value if isinstance(value, (int, float)) else array[()]
  return array


def _tolerance_for(
    tolerance: Tolerance, shape: tuple[int, ...], name: str
) -> Tolerance:
  """Returns a tolerance broadcast to a leaf shape, or the scalar itself.

  Args:
    tolerance: A tolerance from `_check_tolerance`.
    shape: The shape of the leaf.
    name: "atol" or "rtol", for the error message.

  Raises:
    ValueError: If an array tolerance does not broadcast to `shape`.
  """
  if not np.ndim(tolerance):
    return tolerance
  try:
    return np.broadcast_to(tolerance, shape)
  except ValueError as e:
    raise ValueError(
        f"{name} of shape {np.shape(tolerance)} does not broadcast to an"
        f" output of shape {shape}"
    ) from e


def _tolerance_block(tolerance: Tolerance, start: int, stop: int) -> Tolerance:
  """Returns the flat block `[start, stop)` of a broadcast tolerance."""
  if not np.ndim(tolerance):
    return tolerance
  return np.asarray(tolerance.flat[start:stop])


def _blocks(size: int):
  """Yields the `(start, stop)` flat bounds of the comparison blocks."""
  for start in range(0, size, _HOST_BLOCK_ELEMENTS):
    yield start, min(size, start + _HOST_BLOCK_ELEMENTS)


def _host_close(
    x: np.ndarray, y: np.ndarray, rtol: Tolerance, atol: Tolerance
) -> np.ndarray:
  """Returns where `assert_allclose(x, y)` accepts `x`.

  This is `numpy.isclose(x, y, equal_nan=True)`, with the same arithmetic and
  dtypes, except that an infinity passes only against the same infinity. With
  an infinite tolerance, `isclose` would accept an infinity against a finite
  value, but `assert_allclose` requires infinities in the same places.

  Args:
    x: Reference values.
    y: Output values, which scale `rtol`.
    rtol: Relative tolerance.
    atol: Absolute tolerance.
  """
  with np.errstate(all="ignore"):
    finite = np.isfinite(x) & np.isfinite(y)
    within = np.abs(x - y) <= atol + rtol * np.abs(y)
    return (finite & within) | (x == y) | (np.isnan(x) & np.isnan(y))


def _item(value: Any) -> Any:
  """Returns one element as a Python scalar, for a message."""
  return np.asarray(value).item()


def _unravel(flat_index: int, shape: tuple[int, ...]) -> list[int]:
  return [int(i) for i in np.unravel_index(flat_index, shape)]


def _describe_mismatch(
    *,
    n_bad: int,
    n_nonfinite: int,
    shape: tuple[int, ...],
    first: tuple[int, Any, Any],
    worst: tuple[Any, int, Any, Any] | None,
    max_rel: Any,
    rtol: Tolerance,
    atol: Tolerance,
    dtype: np.dtype,
    exact: bool,
) -> str:
  """Describes the elements of a leaf that fail, for the mismatch reason.

  Args:
    n_bad: How many elements fail.
    n_nonfinite: How many of them involve NaN or infinity.
    shape: The shape of the leaf.
    first: `(flat index, reference value, output value)` of the first failure.
    worst: `(absolute difference, flat index, reference value, output value)` of
      the largest finite failure, or None when every failure involves NaN or
      infinity.
    max_rel: The largest relative difference of a finite failure.
    rtol: Relative tolerance.
    atol: Absolute tolerance.
    dtype: The dtype of the leaf.
    exact: Whether the leaf must be equal, so the tolerances do not apply.

  Returns:
    The description.
  """
  n_total = math.prod(shape)
  rule = "differ" if exact else f"are not close (rtol={rtol}, atol={atol})"
  if not exact and (np.ndim(rtol) or np.ndim(atol)):
    rule = "are not close (per-element rtol and atol)"
  elif not exact and math.isinf(atol):
    # `float_tolerances` without the allclose check: only the exact checks.
    rule = "have NaN or infinity in other places than the reference"
  text = f"{n_bad} / {n_total} elements ({100 * n_bad / n_total:.4g}%) {rule}."
  if n_nonfinite:
    text += f" {n_nonfinite} of them involve NaN or infinity."
  if worst is not None:
    max_abs, flat_index, reference, output = worst
    text += (
        " Max absolute difference among finite violations:"
        f" {_item(max_abs)} at index {_unravel(flat_index, shape)}: reference"
        f" {_item(reference)} vs output {_item(output)}."
    )
    if max_rel is not None:
      text += (
          f" Max relative difference among finite violations: {_item(max_rel)}."
      )
  flat_index, reference, output = first
  text += (
      f" First mismatch at index {_unravel(flat_index, shape)}: reference"
      f" {_item(reference)} vs output {_item(output)}."
  )
  return text + f" Dtype: {dtype}."


def _host_mismatch(
    expected: np.ndarray,
    actual: np.ndarray,
    rtol: Tolerance,
    atol: Tolerance,
) -> str:
  """Compares two host leaves of one shape and dtype, block by block.

  Args:
    expected: The reference leaf.
    actual: The candidate leaf.
    rtol: Relative tolerance, a scalar or broadcast to the leaf shape.
    atol: Absolute tolerance, the same.

  Returns:
    An empty string if the leaves match, else why they do not.
  """
  shape = expected.shape
  dtype = expected.dtype
  exact = dtype.kind == "b" or _is_integer(dtype)
  if exact:
    # Sub-byte integers compare through a native integer type.
    compute = np.dtype(np.int16) if dtype.kind == "V" else dtype
  else:
    compute = _compute_dtype(dtype)
  flat_expected = expected.reshape(-1)
  flat_actual = actual.reshape(-1)
  n_bad = n_nonfinite = 0
  first = worst = max_rel = None
  for start, stop in _blocks(expected.size):
    x = flat_expected[start:stop].astype(compute, copy=False)
    y = flat_actual[start:stop].astype(compute, copy=False)
    if exact:
      bad = x != y
    else:
      bad = ~_host_close(
          x,
          y,
          _tolerance_block(rtol, start, stop),
          _tolerance_block(atol, start, stop),
      )
    count = int(np.count_nonzero(bad))
    if not count:
      continue
    n_bad += count
    k = int(np.argmax(bad))
    if first is None:
      first = (start + k, x[k], y[k])
    if exact:
      continue
    finite = np.isfinite(x) & np.isfinite(y)
    n_nonfinite += int(np.count_nonzero(bad & ~finite))
    positions = np.flatnonzero(bad & finite)
    if not positions.size:
      continue
    with np.errstate(all="ignore"):
      wide = np.result_type(compute, np.float64)
      x_bad = x[positions].astype(wide)
      y_bad = y[positions].astype(wide)
      error = np.abs(x_bad - y_bad)
      k = int(np.argmax(error))
      if worst is None or error[k] > worst[0]:
        worst = (
            error[k],
            start + int(positions[k]),
            x[positions[k]],
            y[positions[k]],
        )
      divisible = y_bad != 0
      if np.any(divisible):
        relative = np.max(error[divisible] / np.abs(y_bad[divisible]))
        max_rel = relative if max_rel is None else max(max_rel, relative)
  if first is None:
    return ""
  return _describe_mismatch(
      n_bad=n_bad,
      n_nonfinite=n_nonfinite,
      shape=shape,
      first=first,
      worst=worst,
      max_rel=max_rel,
      rtol=rtol,
      atol=atol,
      dtype=dtype,
      exact=exact,
  )


# The jitted device comparison, built on first use so that JAX stays a lazy
# import.
_device_stats_fn: Any = None


def _device_close_stats(a: Any, b: Any, rtol: float, atol: float) -> Any:
  """Counts on device the elements that fail, and the undecided ones.

  The device decides as the host does, except in two cases, which it counts
  as undecided so that the host decides them. It may fuse the multiply and add
  of the tolerance into one rounding, which moves the tolerance by at most one
  float. It flushes subnormal values to zero, which matters only when `atol`
  is below `_FLUSH_SAFE_MAGNITUDE` or `rtol` is above 1.

  Args:
    a: The reference leaf, a float32 or bfloat16 `jax.Array`.
    b: The candidate leaf, of the same shape and dtype.
    rtol: Relative tolerance.
    atol: Absolute tolerance.

  Returns:
    `(failing, undecided)` element counts, as device scalars.
  """
  global _device_stats_fn
  if _device_stats_fn is None:
    jax = _jax_module()
    jnp = jax.numpy

    def tiny(v):
      # Nonzero magnitudes below the flush-safe limit, compared as integers,
      # so that the device sees the subnormal values it reads as zero.
      uint = jnp.uint32 if v.dtype == jnp.float32 else jnp.uint16
      bits = jax.lax.bitcast_convert_type(v, uint)
      magnitude = bits << 1
      limit = np.asarray(_FLUSH_SAFE_MAGNITUDE, v.dtype).view(uint) << 1
      return bits, (magnitude != 0) & (magnitude < limit)

    def stats(a, b, rtol, atol):
      x, y = a.astype(jnp.float32), b.astype(jnp.float32)
      error = jnp.abs(x - y)
      finite = jnp.isfinite(x) & jnp.isfinite(y)
      tolerance = atol + rtol * jnp.abs(y)
      close = (finite & (error <= tolerance)) | (x == y)
      bad = ~(close | (jnp.isnan(x) & jnp.isnan(y)))
      undecided = (
          finite
          & (x != y)
          & (
              (error == tolerance)
              | (error == jnp.nextafter(tolerance, jnp.inf))
          )
      )
      if not (atol >= _FLUSH_SAFE_MAGNITUDE and rtol <= 1):
        a_bits, a_tiny = tiny(a)
        b_bits, b_tiny = tiny(b)
        undecided |= (a_tiny | b_tiny) & (a_bits != b_bits)
      count = jnp.float32 if a.size > 2**32 - 1 else jnp.uint32
      return (
          jnp.sum(bad & ~undecided, dtype=count),
          jnp.sum(undecided, dtype=count),
      )

    _device_stats_fn = jax.jit(stats, static_argnums=(2, 3))
  return _device_stats_fn(a, b, rtol, atol)


def _device_says_close(
    a: Any, b: Any, rtol: Tolerance, atol: Tolerance
) -> bool:
  """Returns True when the device shows that two large leaves match.

  False means that the host must decide: the leaves differ, some elements
  are undecided, or the device cannot apply the tolerances as the host does.

  Args:
    a: The reference leaf, a `jax.Array`.
    b: The candidate leaf, a `jax.Array` of the same shape and dtype.
    rtol: Relative tolerance.
    atol: Absolute tolerance.
  """
  jax = _jax_module()
  if np.dtype(a.dtype) not in (
      np.dtype(np.float32),
      np.dtype(jax.numpy.bfloat16),
  ):
    return False
  if np.ndim(rtol) or np.ndim(atol):
    return False
  rtol, atol = float(rtol), float(atol)
  with np.errstate(over="ignore"):
    for t in (np.float32(rtol), np.float32(atol)):
      if not (t == 0 or _FLUSH_SAFE_MAGNITUDE <= t < np.inf):
        return False
  failing, undecided = jax.device_get(_device_close_stats(a, b, rtol, atol))
  return not int(failing) and not int(undecided)


def _key_mismatch(expected: Any, actual: Any) -> str:
  """Compares leaves where at least one is a typed PRNG key.

  Args:
    expected: The reference leaf.
    actual: The candidate leaf.

  Returns:
    An empty string if both are keys of the same implementation and shape with
    equal key data, else why they do not match.
  """
  if not (isinstance(expected, HostKeys) and isinstance(actual, HostKeys)) or (
      expected.dtype_name != actual.dtype_name
  ):
    return (
        f"dtype {_dtype_text(actual)} vs reference {_dtype_text(expected)}: a"
        " PRNG key matches only a key of the same implementation"
    )
  if expected.data.shape != actual.data.shape:
    return (
        f"key data shape {actual.data.shape} vs reference {expected.data.shape}"
    )
  return _host_mismatch(expected.data, actual.data, 0.0, 0.0)


def _dtype_text(value: Any) -> str:
  if isinstance(value, HostKeys):
    return value.dtype_name
  return str(getattr(value, "dtype", type(value).__name__))


def compare_leaf(
    expected: WireLeaf,
    actual: WireLeaf,
    rtol: Tolerance,
    atol: Tolerance,
) -> tuple[bool | None, str]:
  """Compares one output leaf with the reference leaf, and says why.

  Args:
    expected: The reference leaf: a wire leaf, `HostKeys`, or a `jax.Array`.
    actual: The candidate leaf, in any of the same forms.
    rtol: Relative tolerance: a scalar, or an array that broadcasts to the leaf.
    atol: Absolute tolerance, in the same forms.

  Returns:
    `(True, "")` when the leaves match, `(False, why)` when they do not, and
    `(None, error)` when they could not be compared, for example because a
    tolerance does not broadcast to the leaf. A failure to compare is not a
    wrong answer. JAX and XLA runtime errors propagate.
  """
  try:
    on_device = (
        _is_jax_array(expected)
        and _is_jax_array(actual)
        and not _is_key_array(expected)
        and not _is_key_array(actual)
    )
    if not on_device:
      expected = _host_value(expected)
      actual = _host_value(actual)
      if isinstance(expected, HostKeys) or isinstance(actual, HostKeys):
        reason = _key_mismatch(expected, actual)
        return not reason, reason
    expected_shape = tuple(expected.shape)
    actual_shape = tuple(actual.shape)
    if expected_shape != actual_shape:
      return False, f"shape {actual_shape} vs reference {expected_shape}"
    expected_dtype = np.dtype(expected.dtype)
    actual_dtype = np.dtype(actual.dtype)
    if expected_dtype != actual_dtype:
      return False, f"dtype {actual_dtype} vs reference {expected_dtype}"
    rtol = _tolerance_for(
        _check_tolerance(rtol, "rtol"), expected_shape, "rtol"
    )
    atol = _tolerance_for(
        _check_tolerance(atol, "atol"), expected_shape, "atol"
    )
    size = math.prod(expected_shape)
    if not size:
      return True, ""
    if on_device:
      if size > _DEVICE_MIN_ELEMENTS and _device_says_close(
          expected, actual, rtol, atol
      ):
        return True, ""
      expected = _device_to_host(expected)
      actual = _device_to_host(actual)
    reason = _host_mismatch(expected, actual, rtol, atol)
    return not reason, reason
  except Exception as e:  # pylint: disable=broad-exception-caught
    # Any error of the comparison itself, other than a device runtime error,
    # is a mismatch with a reason, not a crash of the check.
    if _is_jax_runtime_error(e):
      raise
    lines = str(e).strip().splitlines()
    error = f"{type(e).__name__}: {lines[0] if lines else ''}"
    return None, error[:_MAX_ERROR_CHARS]


def leaf_mismatch(
    expected: WireLeaf,
    actual: WireLeaf,
    rtol: Tolerance,
    atol: Tolerance,
) -> str:
  """Compares one output leaf with the reference leaf.

  Args:
    expected: The reference leaf.
    actual: The candidate leaf.
    rtol: Relative tolerance.
    atol: Absolute tolerance.

  Returns:
    An empty string if the leaves match (see `compare_leaf`). Otherwise, why
    they do not match. A failure to compare starts with "comparison error: ".
  """
  verdict, reason = compare_leaf(expected, actual, rtol, atol)
  if verdict is None:
    return f"comparison error: {reason}"
  return reason


def compare_sample(
    expected_leaves: _Sequence[WireLeaf],
    actual_leaves: _Sequence[WireLeaf],
    rtol: Tolerance,
    atol: Tolerance,
    paths: _Sequence[str] | None = None,
) -> tuple[bool | None, str]:
  """Compares the leaves of one sample with the reference leaves.

  Args:
    expected_leaves: The flattened reference outputs of the sample.
    actual_leaves: The flattened candidate outputs, in the same order.
    rtol: Relative tolerance.
    atol: Absolute tolerance.
    paths: The path of each leaf in the output tree, for the reason. None names
      leaves by their index.

  Returns:
    `(True, "")` if every leaf matches. Otherwise the verdict of the first leaf
    that does not, as in `compare_leaf`, with the leaf named in the reason.
  """
  if len(expected_leaves) != len(actual_leaves):
    return False, (
        f"{len(actual_leaves)} output leaves vs reference"
        f" {len(expected_leaves)}"
    )
  for index, (expected, actual) in enumerate(
      zip(expected_leaves, actual_leaves)
  ):
    verdict, reason = compare_leaf(expected, actual, rtol, atol)
    if verdict:
      continue
    name = f"leaf {index}"
    if paths is not None and index < len(paths) and paths[index]:
      name += f" ({paths[index]})"
    return verdict, f"{name}: {reason}"
  return True, ""


def sample_mismatch(
    expected_leaves: _Sequence[WireLeaf],
    actual_leaves: _Sequence[WireLeaf],
    rtol: Tolerance,
    atol: Tolerance,
) -> str:
  """Compares the leaves of one sample with the reference leaves.

  Args:
    expected_leaves: The flattened reference outputs of the sample.
    actual_leaves: The flattened candidate outputs, in the same order.
    rtol: Relative tolerance.
    atol: Absolute tolerance.

  Returns:
    An empty string if every leaf matches, else the first reason. A failure to
    compare starts with "comparison error: " after the leaf name.
  """
  verdict, reason = compare_sample(expected_leaves, actual_leaves, rtol, atol)
  if verdict is None:
    name, _, error = reason.partition(": ")
    return f"{name}: comparison error: {error}"
  return reason


def check_equal(
    reference_samples: _Sequence[_Sequence[WireLeaf]] | None,
    candidate_samples: _Sequence[_Sequence[WireLeaf]],
    rtol: Tolerance,
    atol: Tolerance,
) -> list[bool] | None:
  """Compares per-sample outputs of a candidate with the reference.

  Args:
    reference_samples: Per sample, the flattened reference outputs. None when no
      reference ran.
    candidate_samples: The same for the candidate.
    rtol: Relative tolerance.
    atol: Absolute tolerance.

  Returns:
    One boolean per candidate sample. A sample that could not be compared is
    False. All False when the sample counts differ. None when there is no
    reference, so correctness is not applicable.
  """
  if reference_samples is None:
    return None
  if len(reference_samples) != len(candidate_samples):
    return [False] * len(candidate_samples)
  return [
      bool(compare_sample(expected, actual, rtol, atol)[0])
      for expected, actual in zip(reference_samples, candidate_samples)
  ]


# The numeric checks that a run can pick for float leaves. Every check in
# the set must pass. The exact checks (structure, shapes, dtypes, integer,
# bool and PRNG key equality, and NaN and infinity in the same places) run
# whatever the set.
CHECK_ALLCLOSE = "allclose"
CHECK_ULP = "ulp"
CHECK_SQNR = "sqnr"
CHECKS = (CHECK_ALLCLOSE, CHECK_ULP, CHECK_SQNR)

# The set of a run that picks none.
DEFAULT_CHECKS = (CHECK_ALLCLOSE,)

# The `CORRECTNESS` value that turns the comparison of output values off.
CORRECTNESS_NONE = "none"

# The single values of `CORRECTNESS`. A list of checks from `CHECKS` is also
# valid.
CORRECTNESS_MODES = (CHECK_ALLCLOSE, CORRECTNESS_NONE)

# The hooks of the input generation code that pick the set, the ULP limit and
# the SQNR floor.
CORRECTNESS_HOOK = "CORRECTNESS"
MAX_ULP_HOOK = "MAX_ULP"
MIN_SQNR_DB_HOOK = "MIN_SQNR_DB"

# The `MIN_SQNR_DB` value that asks for the floor of each leaf's dtype.
MIN_SQNR_DB_AUTO = "auto"

# Where the set, or the ULP limit, of a run came from.
SOURCE_DEFAULT = "default"
SOURCE_ITEM = "item"
SOURCE_FLAG = "flag"

# The ULP limit of a run that sets none: xparity's contract of each dtype.
ULP_LIMIT_CONTRACT = "contract"


def _ordered_checks(names: collections.abc.Iterable[str]) -> tuple[str, ...]:
  """Returns the checks in `names` once each, in the order of `CHECKS`."""
  chosen = set(names)
  return tuple(check for check in CHECKS if check in chosen)


def parse_checks(value: Any, name: str) -> tuple[str, ...]:
  """Returns a check set, in the order of `CHECKS`.

  Args:
    value: A check name, names separated by commas, or a list or tuple of names.
    name: The flag or hook that gave the set, for the error.

  Raises:
    ValueError: If the set is empty, or names something that is not in
      `CHECKS`.
  """
  if isinstance(value, str):
    names = [part.strip() for part in value.split(",")]
  elif isinstance(value, (list, tuple)) and all(
      isinstance(part, str) for part in value
  ):
    names = [part.strip() for part in value]
  else:
    raise ValueError(
        f"{name} must be a check name or a list of check names from"
        f" {list(CHECKS)}, got {value!r}"
    )
  names = [part for part in names if part]
  if not names:
    raise ValueError(f"{name} must name at least one check of {list(CHECKS)}")
  unknown = sorted({part for part in names if part not in CHECKS})
  if unknown:
    raise ValueError(
        f"{name} names unknown checks {unknown}: use checks from {list(CHECKS)}"
    )
  return _ordered_checks(names)


def parse_max_ulp(value: Any, name: str) -> int:
  """Returns a ULP limit: an integer of 0 or more.

  Args:
    value: The limit.
    name: The flag or hook that gave it, for the error.

  Raises:
    ValueError: If `value` is not an integer of 0 or more.
  """
  if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
    raise ValueError(f"{name} must be an integer of 0 or more, got {value!r}")
  if value < 0:
    raise ValueError(f"{name} must be 0 or more, got {value}")
  return int(value)


def parse_min_sqnr_db(value: Any, name: str) -> str:
  """Returns an SQNR floor as "auto" or a number of dB as a string.

  Args:
    value: The floor: "auto", or a positive finite number of dB.
    name: The hook that gave it, for the error.

  Raises:
    ValueError: If `value` is neither "auto" nor a positive finite number.
  """
  if isinstance(value, str) and value.strip().lower() == MIN_SQNR_DB_AUTO:
    return MIN_SQNR_DB_AUTO
  if (
      isinstance(value, bool)
      or not isinstance(value, (int, float))
      or not math.isfinite(value)
      or value <= 0
  ):
    raise ValueError(
        f"{name} must be {MIN_SQNR_DB_AUTO!r} or a positive finite number of"
        f" dB, got {value!r}"
    )
  return str(value)


def parse_sampled_check_elements(value: Any, name: str) -> int:
  """Returns the element budget of a sampled ULP check: an integer of 1 or more.

  Args:
    value: The budget.
    name: The flag that gave it, for the error.

  Raises:
    ValueError: If `value` is not an integer of 1 or more.
  """
  if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
    raise ValueError(f"{name} must be an integer of 1 or more, got {value!r}")
  if value < 1:
    raise ValueError(f"{name} must be 1 or more, got {value}")
  return int(value)


@dataclasses.dataclass(frozen=True)
class ItemChecks:
  """The check hooks of an item's input generation code.

  Attributes:
    checks: The set that `CORRECTNESS` picks, or None when it picks none: unset,
      "allclose" alone counts as a pick, and "none" sets `values_compared`
      instead.
    values_compared: False for `CORRECTNESS = 'none'`: output values are not
      compared.
    max_ulp: `MAX_ULP`, the ULP limit of the ulp check, or None.
    min_sqnr_db: `MIN_SQNR_DB`, the floor of the sqnr check as "auto" or a
      number of dB, or None.
  """

  checks: tuple[str, ...] | None = None
  values_compared: bool = True
  max_ulp: int | None = None
  min_sqnr_db: str | None = None


def _module_literals(code: str, names: _Sequence[str]) -> dict[str, Any]:
  """Returns the literal values that the code's top level assigns to names.

  Args:
    code: Python source.
    names: The global names to read.

  Raises:
    ValueError: If one of the names is assigned a value that is not a
      literal, so that it cannot be read without running the code.
  """
  try:
    tree = ast.parse(code)
  except (SyntaxError, ValueError, MemoryError, RecursionError):
    # The child that runs the code reports the error. Code that is too complex
    # for the parser raises MemoryError or RecursionError, not SyntaxError.
    return {}
  values = {}
  for node in tree.body:
    if isinstance(node, ast.Assign):
      targets, value = node.targets, node.value
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
      targets, value = [node.target], node.value
    else:
      continue
    for target in targets:
      if isinstance(target, ast.Name) and target.id in names:
        try:
          values[target.id] = ast.literal_eval(value)
        except (
            ValueError,
            TypeError,
            SyntaxError,
            MemoryError,
            RecursionError,
        ) as e:
          # For example, an unhashable dict key raises TypeError.
          raise ValueError(
              f"{target.id} must be a literal, such as a string or a list of"
              " strings, so that the engine can read it without running the"
              " input generation code"
          ) from e
  return values


def item_checks(code: str) -> ItemChecks:
  """Reads the check hooks of an item's input generation code.

  The hooks are module-level literals, read without running the code, so
  that the engine knows before any role runs which samples must return their
  full outputs:

    CORRECTNESS = "allclose"            # the default: allclose only
    CORRECTNESS = "none"                # no value comparison
    CORRECTNESS = ["allclose", "sqnr"]  # every check in the list
    MAX_ULP = 4                         # the ULP limit of the ulp check
    MIN_SQNR_DB = 60                    # the floor of the sqnr check

  Args:
    code: The input generation code.

  Returns:
    The hooks. A hook that the code does not set is None.

  Raises:
    ValueError: If a hook is not a literal or not a valid value, or `MAX_ULP`
      or `MIN_SQNR_DB` is set but `CORRECTNESS` does not pick its check.
  """
  values = _module_literals(
      code or "", (CORRECTNESS_HOOK, MAX_ULP_HOOK, MIN_SQNR_DB_HOOK)
  )
  checks = None
  values_compared = True
  if CORRECTNESS_HOOK in values:
    correctness = values[CORRECTNESS_HOOK]
    if correctness == CORRECTNESS_NONE:
      values_compared = False
    else:
      checks = parse_checks(correctness, CORRECTNESS_HOOK)
  max_ulp = None
  if MAX_ULP_HOOK in values:
    max_ulp = parse_max_ulp(values[MAX_ULP_HOOK], MAX_ULP_HOOK)
    if CHECK_ULP not in (checks or ()):
      raise ValueError(
          f"{MAX_ULP_HOOK} sets the limit of the ulp check, so"
          f" {CORRECTNESS_HOOK} must pick it, e.g. {CORRECTNESS_HOOK} ="
          ' ["allclose", "ulp"]'
      )
  min_sqnr_db = None
  if MIN_SQNR_DB_HOOK in values:
    min_sqnr_db = parse_min_sqnr_db(values[MIN_SQNR_DB_HOOK], MIN_SQNR_DB_HOOK)
    if CHECK_SQNR not in (checks or ()):
      raise ValueError(
          f"{MIN_SQNR_DB_HOOK} sets the floor of the sqnr check, so"
          f" {CORRECTNESS_HOOK} must pick it, e.g. {CORRECTNESS_HOOK} ="
          ' ["allclose", "sqnr"]'
      )
  return ItemChecks(
      checks=checks,
      values_compared=values_compared,
      max_ulp=max_ulp,
      min_sqnr_db=min_sqnr_db,
  )


def values_compared_from_hooks(hooks: _Mapping[str, Any] | None) -> bool:
  """Reads `CORRECTNESS` from the globals of the executed input code.

  A role's child process calls this for every kind of item. The worker uses
  only the value of the reference's child, so a candidate cannot turn the
  value comparison off. The parent reads the set of checks from the code
  itself (`item_checks`), so this function checks only the form of the value.

  Args:
    hooks: The global names of the executed input generation code, or None when
      there are none.

  Returns:
    False for `CORRECTNESS = 'none'`: the output values are not compared, only
    their structure, shapes and dtypes. True for all other valid values, and
    when `hooks` is None or does not set `CORRECTNESS`.

  Raises:
    ValueError: If `CORRECTNESS` is not one of `CORRECTNESS_MODES` or a list
      of checks from `CHECKS`.
  """
  mode = (hooks or {}).get(CORRECTNESS_HOOK, CHECK_ALLCLOSE)
  if mode == CORRECTNESS_NONE:
    return False
  try:
    parse_checks(mode, CORRECTNESS_HOOK)
  except ValueError as e:
    raise ValueError(
        f"{CORRECTNESS_HOOK} must be one of {CORRECTNESS_MODES} or a list of"
        f" checks from {list(CHECKS)}, not {mode!r}"
    ) from e
  return True


@dataclasses.dataclass(frozen=True)
class OutputChecks:
  """The numeric checks that decide whether a run's float outputs match.

  Attributes:
    checks: The checks, in the order of `CHECKS`. Every one must pass.
    source: Where the set came from: `SOURCE_DEFAULT`, `SOURCE_ITEM` or
      `SOURCE_FLAG`.
    max_ulp: The ULP limit of the ulp check, or None for xparity's contract of
      each dtype.
    max_ulp_source: Where the limit came from: `ULP_LIMIT_CONTRACT`,
      `SOURCE_ITEM` or `SOURCE_FLAG`.
    sampled_check_elements: With the ulp check, measure a strided sample of at
      most this many elements of a role's outputs over all samples, and at least
      one element of each leaf, in place of every element. None measures every
      element.
  """

  checks: tuple[str, ...] = DEFAULT_CHECKS
  source: str = SOURCE_DEFAULT
  max_ulp: int | None = None
  max_ulp_source: str = ULP_LIMIT_CONTRACT
  sampled_check_elements: int | None = None

  @property
  def allclose(self) -> bool:
    """Whether the set has the allclose check."""
    return CHECK_ALLCLOSE in self.checks

  @property
  def ulp(self) -> bool:
    """Whether the set has the ulp check."""
    return CHECK_ULP in self.checks

  @property
  def sqnr(self) -> bool:
    """Whether the set has the sqnr check."""
    return CHECK_SQNR in self.checks

  @property
  def keeps_every_sample(self) -> bool:
    """Whether every sample must return its full outputs.

    The ULP and SQNR checks measure full outputs, so they check every sample,
    not only the randomly picked ones.
    """
    return self.ulp or self.sqnr

  def to_json(self) -> dict[str, Any]:
    """Returns the settings as JSON-safe values, for `from_json`."""
    return dataclasses.asdict(self) | {"checks": list(self.checks)}

  @classmethod
  def from_json(cls, values: _Mapping[str, Any]) -> OutputChecks:
    """Returns the settings that `to_json` wrote."""
    return cls(**(dict(values) | {"checks": tuple(values["checks"])}))


def resolve_checks(
    item: ItemChecks,
    *,
    flag_checks: _Sequence[str] | None = None,
    flag_max_ulp: int | None = None,
    sqnr_enforced: bool = False,
    flag_sampled_check_elements: int | None = None,
) -> OutputChecks:
  """Returns the checks of a run from the item and the run flags.

  The precedence:

  1. A run flag (`--correctness_checks`) sets the whole set.
  2. Else the item's `CORRECTNESS`.
  3. Else `DEFAULT_CHECKS`.

  Then a run that enforces SQNR (`--min_sqnr_db`, `--xparity_sqnr_enforce`,
  `$XLOOP_MIN_SQNR_DB` or a policy SQNR gate) adds the sqnr check, and a run
  with `--max_ulp` adds the ulp check, unless the set came from the flag:
  then the flag must name the check. The ULP limit is `--max_ulp`, else the
  item's `MAX_ULP`, else xparity's contract of each dtype. The element budget
  of a sampled ulp check applies only to a set with the ulp check.

  Args:
    item: The item's hooks (`item_checks`).
    flag_checks: The set that the run flag gives, or None.
    flag_max_ulp: The ULP limit that the run flag gives, or None.
    sqnr_enforced: Whether the run's SQNR settings enforce the report.
    flag_sampled_check_elements: The element budget of a sampled ulp check that
      the run flag gives, or None.

  Raises:
    ValueError: If the flags contradict each other.
  """
  if flag_checks is not None:
    checks = parse_checks(list(flag_checks), "--correctness_checks")
    source = SOURCE_FLAG
  elif item.checks is not None:
    checks, source = item.checks, SOURCE_ITEM
  else:
    checks, source = DEFAULT_CHECKS, SOURCE_DEFAULT
  if sqnr_enforced and CHECK_SQNR not in checks:
    if source == SOURCE_FLAG:
      raise ValueError(
          "the run enforces an SQNR floor (--min_sqnr_db,"
          " --xparity_sqnr_enforce, $XLOOP_MIN_SQNR_DB or a policy SQNR"
          f" gate), so --correctness_checks={','.join(checks)} must include"
          " sqnr"
      )
    checks = _ordered_checks(checks + (CHECK_SQNR,))
  max_ulp, max_ulp_source = None, ULP_LIMIT_CONTRACT
  if flag_max_ulp is not None:
    max_ulp = parse_max_ulp(flag_max_ulp, "--max_ulp")
    max_ulp_source = SOURCE_FLAG
    if CHECK_ULP not in checks:
      if source == SOURCE_FLAG:
        raise ValueError(
            "--max_ulp sets the limit of the ulp check, so"
            f" --correctness_checks={','.join(checks)} must include ulp"
        )
      checks = _ordered_checks(checks + (CHECK_ULP,))
  elif item.max_ulp is not None and CHECK_ULP in checks:
    max_ulp, max_ulp_source = item.max_ulp, SOURCE_ITEM
  sampled_check_elements = None
  if flag_sampled_check_elements is not None:
    sampled_check_elements = parse_sampled_check_elements(
        flag_sampled_check_elements, "--sampled_check_elements"
    )
  return OutputChecks(
      checks=checks,
      source=source,
      max_ulp=max_ulp,
      max_ulp_source=max_ulp_source,
      sampled_check_elements=(
          sampled_check_elements if CHECK_ULP in checks else None
      ),
  )


def float_tolerances(
    checks: OutputChecks, atol: Tolerance, rtol: Tolerance
) -> tuple[Tolerance, Tolerance]:
  """Returns the `(atol, rtol)` of the float test in `compare_leaf`.

  Without the allclose check, an infinite `atol` passes every pair of finite
  values, so only the exact checks decide: a NaN or an infinity must still be
  in the same place.

  Args:
    checks: The run's checks.
    atol: The item's absolute tolerance.
    rtol: The item's relative tolerance.
  """
  if checks.allclose:
    return atol, rtol
  return math.inf, 0.0
