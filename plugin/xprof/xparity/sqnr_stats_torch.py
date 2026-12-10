"""PyTorch backend of the per-tile SQNR reductions.

`sqnr.audit_leaf` uses this module for PyTorch tensors, through
`sqnr_stats.load_backend`. `sqnr` does not import it, so importing xparity
does not import PyTorch. The reduction math is the `_kernel` functions of
`sqnr_stats`, written once against `sqnr_stats.ArrayOps`. This module gives
those functions PyTorch operations (`OPS`) and moves the data:
  - `unique_shards` gives a tensor as one shard: a tensor is on one device.
  - `tile` cuts one tile out of a tensor on its device, flattens it, converts
    it to the kernel dtype and pads it to the padded tile length.
  - `compile` runs a kernel in eager mode, without autograd, on the device of
    its tiles. There is no torch.compile step.
  - `read` copies one tile to the host, for the checks whose work depends on
    the values.

Numerics: the kernels run in float64 on the device of the tensor. CPU and
CUDA devices have float64, so the kernels see the values of the NumPy path
without rounding. For a tensor on a device without float64 (for example MPS),
and for dtypes that this module cannot convert, `compute_dtype` returns None
and `sqnr` reads those tiles to the host.

Device memory: every copy that this module makes on a device holds at most
`MAX_TILE_ELEMENTS` elements. `tile` rejects larger tiles, and `read` copies
larger slices in row chunks. The bound does not depend on the free device
memory, so a run takes the same steps on every device. `sqnr` tiles have at
most about 1.5 * 2**17 elements, so its padded tiles stay far below it.

dtypes: bool, integer, float, complex, bfloat16 and the float8 formats that
the installed PyTorch has map to the NumPy and ml_dtypes dtypes of the same
name (`dtype_name`). The values copy bit for bit. complex32 widens to
complex64, which is exact, because NumPy has no complex32. Packed formats
(for example float4_e2m1fn_x2) raise TypeError.

This module imports only the standard library, NumPy, ml_dtypes, PyTorch and
the xparity `sqnr_stats` module, so standalone benchmark harnesses can carry
its source inline. Where the xparity package cannot be imported, it uses the
`sqnr_stats` module that the harness loaded first as `xparity_sqnr_stats`.
The harness loads this source as `INLINE_TORCH_BACKEND_MODULE`, after
`sqnr_stats` and before `sqnr`.
"""

from collections.abc import Callable, Mapping, Sequence
import functools
import sys
import types
from typing import Any

import ml_dtypes
import numpy as np
import torch

# Module name under which a harness that carries this source inline loads it.
# It is `sqnr_stats.BACKEND_MODULES[sqnr_stats.BACKEND_TORCH][1]`.
INLINE_TORCH_BACKEND_MODULE = "xparity_sqnr_stats_torch"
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
          "sqnr_stats_torch needs sqnr_stats. Where the xparity package cannot"
          " be imported, load the sqnr_stats source as module"
          f" {_INLINE_STATS_MODULE!r} before the sqnr_stats_torch source."
      ) from None
    sqnr_stats = sys.modules[_INLINE_STATS_MODULE]

NAME = sqnr_stats.BACKEND_TORCH

# Largest number of elements in one device copy that this module makes.
# 2**24 float64 values use 128 MiB.
MAX_TILE_ELEMENTS = 1 << 24

# Device types with float64 arithmetic. The kernels of tensors on other
# device types do not run on the device: their tiles go to the host.
FLOAT64_DEVICE_TYPES = frozenset({"cpu", "cuda"})

# dtypes that `torch.Tensor.numpy` and `torch.from_numpy` convert directly.
_DIRECT_NAMES = (
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
)
# dtypes that convert through a bit view as an integer of the same size.
_BIT_VIEW_NAMES = (
    "uint16",
    "uint32",
    "uint64",
    "bfloat16",
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float8_e8m0fnu",
)
# Float dtype of the tile math -> (explicit mantissa bits, minimum normal
# exponent).
_FLOAT_LAYOUT = types.MappingProxyType({
    torch.float32: (23, -126),
    torch.float64: (52, -1022),
})
# Item size in bytes -> (torch integer dtype, NumPy integer dtype).
_BIT_VIEW_INTS = types.MappingProxyType({
    1: (torch.uint8, np.dtype(np.uint8)),
    2: (torch.int16, np.dtype(np.int16)),
    4: (torch.int32, np.dtype(np.int32)),
    8: (torch.int64, np.dtype(np.int64)),
})


def _numpy_dtype(name: str) -> np.dtype | None:
  """Returns the NumPy or ml_dtypes dtype with this name, or None."""
  ml_type = getattr(ml_dtypes, name, None)
  try:
    return np.dtype(ml_type if ml_type is not None else name)
  except TypeError:
    return None


def _dtype_tables() -> tuple[
    Mapping[torch.dtype, tuple[str, np.dtype, bool]],
    Mapping[str, torch.dtype],
]:
  """Returns the torch -> (name, NumPy dtype, bit view) and name -> torch maps.

  A dtype is in the tables when both the installed PyTorch and NumPy with
  ml_dtypes have it. The float8 dtypes came in different PyTorch releases, so
  the table looks them up by name.
  """
  to_numpy = {}
  to_torch = {}
  for names, bit_view in ((_DIRECT_NAMES, False), (_BIT_VIEW_NAMES, True)):
    for name in names:
      # Older PyTorch releases lack some of these dtypes, so look them up.
      torch_type = getattr(torch, name, None)
      np_dtype = _numpy_dtype(name)
      if isinstance(torch_type, torch.dtype) and np_dtype is not None:
        to_numpy[torch_type] = (name, np_dtype, bit_view)
        to_torch[name] = torch_type
  return types.MappingProxyType(to_numpy), types.MappingProxyType(to_torch)


_TO_NUMPY, _TO_TORCH = _dtype_tables()


def _numpy_entry(dtype: torch.dtype) -> tuple[str, np.dtype, bool]:
  """Returns (name, NumPy dtype, bit view) of a torch dtype.

  Args:
    dtype: A torch dtype.

  Raises:
    TypeError: If NumPy and ml_dtypes have no dtype for it.
  """
  entry = _TO_NUMPY.get(dtype)
  if entry is None:
    raise TypeError(
        f"{dtype} has no NumPy or ml_dtypes dtype. Packed formats (for"
        " example float4_e2m1fn_x2) hold two values per element: unpack them"
        " first."
    )
  return entry


def _widened_dtype(dtype: torch.dtype) -> torch.dtype:
  """Returns complex64 for complex32, which NumPy does not have, else dtype."""
  return torch.complex64 if dtype == torch.complex32 else dtype


def _resolved(t: torch.Tensor) -> torch.Tensor:
  """Returns t without autograd, lazy conj or neg bits, and complex32 widened.

  Args:
    t: A tensor.

  Returns:
    A tensor with the same values, in the dtype of `_widened_dtype`.
  """
  t = t.detach().resolve_conj().resolve_neg()
  return t.to(_widened_dtype(t.dtype))


def dtype_name(dtype: torch.dtype) -> str:
  """Returns the NumPy or ml_dtypes name of a torch dtype, as reports use it.

  complex32 gives "complex64", the dtype that `read` returns for it.

  Args:
    dtype: A torch dtype.

  Raises:
    TypeError: If NumPy and ml_dtypes have no dtype for it.
  """
  return _numpy_entry(_widened_dtype(dtype))[0]


def torch_dtype(name: str) -> torch.dtype:
  """Returns the torch dtype for a NumPy or ml_dtypes dtype name.

  Args:
    name: A dtype name, for example "float32" or "bfloat16".

  Raises:
    TypeError: If the installed PyTorch has no dtype with that name.
  """
  dtype = _TO_TORCH.get(name)
  if dtype is None:
    raise TypeError(f"PyTorch has no dtype {name!r}")
  return dtype


def from_numpy(array: Any, device: Any = None) -> torch.Tensor:
  """Returns a NumPy array as a tensor with the same dtype and bits.

  On the CPU, the tensor can share memory with the array.

  Args:
    array: A NumPy array or array-like, ml_dtypes dtypes included.
    device: The torch device of the result. None is the CPU.

  Raises:
    TypeError: If the installed PyTorch has no dtype for the array dtype.
  """
  array = np.asarray(array, order="C")
  if not array.flags.writeable:
    array = array.copy()
  name = str(array.dtype)
  dtype = _TO_TORCH.get(name)
  if dtype is None:
    raise TypeError(f"PyTorch has no dtype for a NumPy {name!r} array")
  _, _, bit_view = _TO_NUMPY[dtype]
  if bit_view:
    _, np_int = _BIT_VIEW_INTS[array.dtype.itemsize]
    tensor = torch.from_numpy(array.view(np_int)).view(dtype)
  else:
    tensor = torch.from_numpy(array)
  return tensor if device is None else tensor.to(device)


def _tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
  """Returns a tensor as a host NumPy array with the same values."""
  t = _resolved(t)
  _, np_dtype, bit_view = _numpy_entry(t.dtype)
  if not bit_view:
    return t.cpu().numpy()
  int_dtype, _ = _BIT_VIEW_INTS[np_dtype.itemsize]
  return t.view(int_dtype).cpu().numpy().view(np_dtype)


def _dims(
    x: torch.Tensor, axis: int | tuple[int, ...] | None
) -> tuple[int, ...]:
  """Returns the reduced dimensions of x for a NumPy axis argument."""
  if axis is None:
    return tuple(range(x.ndim))
  return (axis,) if isinstance(axis, int) else tuple(axis)


def _scalar_dtype(value: Any) -> torch.dtype:
  """Returns the NumPy result dtype of a Python scalar, as a torch dtype."""
  if isinstance(value, bool):
    return torch.bool
  if isinstance(value, int):
    return torch.int64
  if isinstance(value, complex):
    return torch.complex128
  return torch.float64


def _device_of(*values: Any) -> torch.device:
  """Returns the device of the first non-CPU tensor in values, else the CPU."""
  for value in values:
    if isinstance(value, torch.Tensor) and value.device.type != "cpu":
      return value.device
  return torch.device("cpu")


def _as_tensor(value: Any, dtype: torch.dtype, device: Any) -> torch.Tensor:
  if isinstance(value, torch.Tensor):
    return value.to(device=device, dtype=dtype)
  return torch.as_tensor(value, dtype=dtype, device=device)


def _promote(x: Any, y: Any, device: Any) -> tuple[torch.Tensor, torch.Tensor]:
  """Returns x and y as tensors of their NumPy result dtype on `device`.

  Tensors follow `torch.result_type`, as NumPy arrays do. A Python float or
  complex scalar with a bool or integer tensor gives float64 or complex128,
  as in NumPy, not the torch default dtype. Two Python scalars give the
  NumPy dtype of the scalars.

  Args:
    x: A tensor or a Python scalar.
    y: A tensor or a Python scalar.
    device: The device of the results.
  """
  tensors = [v for v in (x, y) if isinstance(v, torch.Tensor)]
  if len(tensors) == 2:
    dtype = torch.result_type(x, y)
  elif tensors:
    (tensor,) = tensors
    scalar = y if tensor is x else x
    dtype = torch.result_type(tensor, scalar)
    if not (tensor.is_floating_point() or tensor.is_complex()):
      if isinstance(scalar, complex):
        dtype = torch.complex128
      elif isinstance(scalar, float):
        dtype = torch.float64
  else:
    dtype = torch.promote_types(_scalar_dtype(x), _scalar_dtype(y))
  return _as_tensor(x, dtype, device), _as_tensor(y, dtype, device)


def _float_like_numpy(x: torch.Tensor) -> torch.Tensor:
  """Returns x, or a bool or integer x in the float dtype that NumPy ufuncs use.

  NumPy computes sqrt, frexp and ldexp of 8-bit values in float16, of 16-bit
  values in float32 and of wider integers in float64.

  Args:
    x: A tensor.
  """
  if x.is_floating_point() or x.is_complex():
    return x
  if x.dtype == torch.bool or x.element_size() == 1:
    return x.to(torch.float16)
  if x.element_size() == 2:
    return x.to(torch.float32)
  return x.to(torch.float64)


def _pow2(k: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
  """Returns 2**k in dtype, exactly, from the bits of the value.

  Args:
    k: An int64 tensor with entries in [min subnormal exponent, max exponent] of
      dtype, for example [-1074, 1023] for float64.
    dtype: torch.float32 or torch.float64.
  """
  mant, emin = _FLOAT_LAYOUT[dtype]
  normal = (torch.clamp(k, min=emin) + 1 - emin) << mant
  subnormal = torch.ones_like(k) << torch.clamp(k - emin + mant, 0, mant)
  bits = torch.where(k >= emin, normal, subnormal)
  if dtype == torch.float32:
    return bits.to(torch.int32).view(torch.float32)
  return bits.view(torch.float64)


class TorchOps:
  """`sqnr_stats.ArrayOps` for PyTorch tensors.

  Results have the dtypes and the values of `sqnr_stats.NUMPY_OPS`, with
  these limits: sums can round in another order (they are exact where the
  sum of the values is exact), sums of unsigned integers are int64, not
  uint64, and max, min and maximum can give either sign for a zero result.
  """

  name = NAME

  def where(self, cond: Any, x: Any, y: Any) -> Any:
    device = _device_of(cond, x, y)
    x, y = _promote(x, y, device)
    return torch.where(torch.as_tensor(cond, device=device), x, y)

  def abs(self, x: Any) -> Any:
    return torch.abs(x)

  def isfinite(self, x: Any) -> Any:
    return torch.isfinite(x)

  def isnan(self, x: Any) -> Any:
    return torch.isnan(x)

  def sqrt(self, x: Any) -> Any:
    return torch.sqrt(_float_like_numpy(x))

  def any(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    x = x.bool()
    dims = _dims(x, axis)
    return torch.any(x, dim=dims) if dims else x

  def all(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    x = x.bool()
    dims = _dims(x, axis)
    return torch.all(x, dim=dims) if dims else x

  def sum(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    dims = _dims(x, axis)
    if not dims:
      # torch.sum reads dim=() as all dimensions, NumPy as none. NumPy adds
      # each value to a zero, so -0.0 gives +0.0.
      if x.is_floating_point() or x.is_complex():
        return x + 0.0
      return x.to(torch.int64)
    return torch.sum(x, dim=dims)

  def compensated_sum(
      self, x: Any, axis: int | tuple[int, ...] | None = None
  ) -> tuple[Any, Any]:
    total = self.sum(x, axis)
    return total, torch.zeros_like(total)

  def max(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    dims = _dims(x, axis)
    if not dims:
      return x
    if x.dtype == torch.bool:
      return torch.amax(x.to(torch.uint8), dim=dims).bool()
    return torch.amax(x, dim=dims)

  def min(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
    dims = _dims(x, axis)
    if not dims:
      return x
    if x.dtype == torch.bool:
      return torch.amin(x.to(torch.uint8), dim=dims).bool()
    return torch.amin(x, dim=dims)

  def maximum(self, x: Any, y: Any) -> Any:
    x, y = _promote(x, y, _device_of(x, y))
    return torch.maximum(x, y)

  def astype(self, x: Any, dtype: str) -> Any:
    np_dtype = _numpy_dtype(dtype)
    return x.to(torch_dtype(str(np_dtype) if np_dtype is not None else dtype))

  def reshape(self, x: Any, shape: Sequence[int]) -> Any:
    return x.reshape(tuple(shape))

  def pad_to(self, x: Any, shape: Sequence[int]) -> Any:
    """Returns x padded with zeros at the end of each axis to shape.

    Args:
      x: A tensor.
      shape: The target shape, of the rank of x.

    Raises:
      ValueError: If shape has another rank, or an axis smaller than x.
    """
    target = tuple(shape)
    source = tuple(x.shape)
    if len(target) != len(source):
      raise ValueError(f"pad_to rank mismatch: {source} vs {target}")
    if source == target:
      return x
    if any(n < d for d, n in zip(source, target, strict=True)):
      raise ValueError(
          f"pad_to target smaller than input: {source} vs {target}"
      )
    out = x.new_zeros(target)
    out[tuple(slice(0, d) for d in source)] = x
    return out

  def frexp_exponent(self, x: Any) -> Any:
    return torch.frexp(_float_like_numpy(x))[1].to(torch.int32)

  def ldexp(self, x: Any, n: Any) -> Any:
    """Returns x * 2**n with one rounding, the same as `np.ldexp`.

    torch.ldexp multiplies by a rounded 2**n, so it overflows or flushes for
    large |n| where `np.ldexp` does not. This scales by exact powers of two
    instead: three steps that keep the value normal, then one step that
    rounds into the subnormal range or overflows, as `np.ldexp` does.

    Args:
      x: A float tensor. Other dtypes compute in float64.
      n: An integer tensor or a Python int.
    """
    out_dtype = _float_like_numpy(x).dtype
    work = torch.float32 if out_dtype == torch.float32 else torch.float64
    xw = x.to(work)
    n = _as_tensor(n, torch.int64, x.device)
    mant, emin = _FLOAT_LAYOUT[work]
    emax = 1 - emin
    e = sqnr_stats.frexp_exponent(self, xw).to(torch.int64)
    a = torch.clamp(n, emin + 1 - e, emax + 1 - e)
    a1 = torch.div(a, 3, rounding_mode="floor")
    a2 = torch.div(a - a1, 2, rounding_mode="floor")
    a3 = a - a1 - a2
    b = torch.clamp(n - a, emin - mant, emax)
    out = xw * _pow2(a1, work) * _pow2(a2, work) * _pow2(a3, work)
    return (out * _pow2(b, work)).to(out_dtype)

  def to_host(self, x: Any) -> np.ndarray:
    return read(x, ())

  def real(self, x: Any) -> Any:
    return torch.real(x)

  def imag(self, x: Any) -> Any:
    if x.is_complex():
      return torch.imag(x)
    return torch.zeros_like(x)

  def stack(self, xs: Sequence[Any], axis: int) -> Any:
    return torch.stack(list(xs), dim=axis)

  def concatenate(self, xs: Sequence[Any], axis: int) -> Any:
    return torch.cat(list(xs), dim=axis)

  def swapaxes(self, x: Any, axis1: int, axis2: int) -> Any:
    return torch.swapaxes(x, axis1, axis2)

  def abs_bits(self, x: Any) -> Any:
    size = x.element_size()
    int_dtype, _ = _BIT_VIEW_INTS[size]
    # Clears the sign bit. The result is a non-negative integer of the width
    # of x, which sorts like |x|.
    return x.view(int_dtype) & ((1 << (8 * size - 1)) - 1)

  def signbit(self, x: Any) -> Any:
    return torch.signbit(x)

  def arange(self, n: int) -> Any:
    # The functions from `compile` run on the device of their tiles, so the
    # result goes to that device.
    return torch.arange(n, dtype=torch.int32)

  def is_complex(self, x: Any) -> bool:
    if isinstance(x, torch.Tensor):
      return bool(x.is_complex())
    return bool(np.iscomplexobj(x))

  def from_bits(self, x: Any, dtype: str) -> Any:
    float_dtype = torch_dtype(dtype)
    int_dtype, _ = _BIT_VIEW_INTS[float_dtype.itemsize]
    return x.to(int_dtype).view(float_dtype)

  def segment_sum(self, x: Any, ids: Any, n: int) -> Any:
    out = x.new_zeros((n,) + tuple(x.shape[1:]))
    return out.index_add_(0, ids.to(torch.int64), x)


OPS: sqnr_stats.ArrayOps = TorchOps()

# torch dtypes that `tile` converts to the kernel dtype on the device. The
# unsigned integers wider than 8 bits and float8_e8m0fnu have few PyTorch
# operations, so their tiles go to the host.
_KERNEL_INPUT_NAMES = frozenset({
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "complex64",
    "complex128",
})


def _kernel_input(dtype: Any) -> bool:
  """Returns whether operands of dtype (torch or NumPy) can go to a kernel."""
  if isinstance(dtype, torch.dtype):
    entry = _TO_NUMPY.get(_widened_dtype(dtype))
    name = entry[0] if entry is not None else None
  else:
    try:
      name = np.dtype(dtype).name
    except TypeError:
      return False
  return name in _KERNEL_INPUT_NAMES


def compute_dtype(dtypes: Sequence[Any], like: Any) -> str | None:
  """Returns "float64" when the kernels can run for these dtypes, else None.

  See `sqnr_stats.DeviceBackend.compute_dtype`. The kernels run in float64,
  so they see the values of the NumPy path without rounding. A device without
  float64, or an operand dtype that `tile` cannot convert, gives None, and
  `sqnr` then reads the tiles to the host.

  Args:
    dtypes: The dtypes of the kernel operands, as torch or NumPy dtypes.
    like: A tensor on the device that runs the kernel, or None for the CPU.
  """
  if not all(_kernel_input(dtype) for dtype in dtypes):
    return None
  if isinstance(like, torch.Tensor):
    if like.device.type not in FLOAT64_DEVICE_TYPES:
      return None
  return "float64"


def _shape(x: Any) -> tuple[int, ...]:
  return tuple(int(d) for d in np.shape(x))


def unique_shards(x: Any) -> list[tuple[sqnr_stats.Box, Any]]:
  """Returns [(full box, x)]: a tensor is on one device, so it is one shard.

  See `sqnr_stats.DeviceBackend.unique_shards`.

  Args:
    x: A tensor, or a host array or array-like.
  """
  if not isinstance(x, torch.Tensor):
    x = np.asarray(x)
  return [(tuple((0, int(d)) for d in x.shape), x)]


def _swap_minor(sl: tuple[Any, ...]) -> tuple[Any, ...]:
  return sl[:-2] + (sl[-1], sl[-2]) if len(sl) >= 2 else sl


def _array_slices(
    shape: tuple[int, ...], sl: tuple[slice, ...], swap: bool
) -> tuple[slice, ...]:
  """Returns full slices of x for tile slices sl of x, swapped if `swap`."""
  if swap:
    shape = _swap_minor(shape)
  full = sqnr_stats.full_slices(sl, shape)
  return _swap_minor(full) if swap else full


def _target_device(like: Any, x: Any) -> torch.device:
  for value in (like, x):
    if isinstance(value, torch.Tensor):
      return value.device
  return torch.device("cpu")


def tile(
    x: Any,
    sl: tuple[slice, ...],
    size: int,
    dtype: str,
    *,
    swap: bool = False,
    like: Any = None,
) -> torch.Tensor:
  """Returns x[sl] flattened, converted and padded with zeros to `size`.

  See `sqnr_stats.DeviceBackend.tile`. A complex x gives the complex dtype of
  the kernel precision.

  Args:
    x: A tensor or a host array.
    sl: The tile slices of x (with its minor axes swapped if `swap`).
    size: The padded length.
    dtype: The kernel dtype, "float32" or "float64".
    swap: Read x with its two minor axes swapped.
    like: The tile goes to the device of this tensor, else to the device of x,
      else to the CPU.

  Raises:
    ValueError: If size is larger than `MAX_TILE_ELEMENTS`.
  """
  if size > MAX_TILE_ELEMENTS:
    raise ValueError(
        f"Tile size {size} is larger than {MAX_TILE_ELEMENTS} elements"
    )
  target = _target_device(like, x)
  full = _array_slices(_shape(x), sl, swap)
  complex_tile = OPS.is_complex(x)
  if complex_tile:
    dtype = "complex64" if dtype == "float32" else "complex128"
  if isinstance(x, torch.Tensor):
    part = x[full] if full else x
    if swap:
      part = part.transpose(-2, -1)
    part = _resolved(part).reshape(-1)
    # Moves in the source dtype, then converts on the target device. A device
    # without float64 (for example MPS) cannot convert to it during the copy.
    part = part.to(device=target).to(dtype=torch_dtype(dtype))
  else:
    host = np.asarray(x)
    host = host[full] if full else host
    if swap:
      host = np.swapaxes(host, -2, -1)
    host = np.ascontiguousarray(host.reshape(-1).astype(dtype))
    part = torch.from_numpy(host).to(target)
  out = torch.zeros(size, dtype=part.dtype, device=target)
  out[: part.shape[0]] = part
  return out


def _run_kernel(fn: Callable[..., Any], n: Any, *tiles: Any) -> Any:
  """Runs fn on the device of its tiles, without autograd."""
  device = _device_of(*tiles)
  tiles = tuple(t.to(device) for t in tiles)
  # New tensors without a device (`OPS.arange`) go to the tile device, also on
  # CPU where a caller set another default device.
  with torch.no_grad(), device:
    return fn(int(n), *tiles)


def compile(  # pylint: disable=redefined-builtin
    fn: Callable[..., Any], dtype: str
) -> Callable[..., Any]:
  """Returns fn for eager PyTorch, run on the device of its tiles.

  See `sqnr_stats.DeviceBackend.compile`. There is no torch.compile step: the
  kernels are short, eager mode compiles nothing per tile length, and the
  float64 results do not depend on a compiler.

  Args:
    fn: A kernel of `sqnr_stats` with the operations and dtype bound.
    dtype: The kernel dtype. Eager mode does not need it.
  """
  del dtype  # Eager mode runs every dtype the same way.
  return functools.partial(_run_kernel, fn)


def fetch(tree: Any) -> Any:
  """Returns the tensors in tree (tuples and lists) as host NumPy arrays.

  Args:
    tree: A tensor, a NumPy value, None, or tuples and lists of them.
  """
  if isinstance(tree, torch.Tensor):
    return read(tree, ())
  if isinstance(tree, (tuple, list)):
    return type(tree)(fetch(item) for item in tree)
  return tree if tree is None else np.asarray(tree)


def _read_bounded(part: torch.Tensor) -> np.ndarray:
  """Returns a tensor as a host array, in copies of <= MAX_TILE_ELEMENTS.

  Chunks of axis-0 rows copy in one step each. Where one row is larger than
  the bound, each row reads with its own call, along the next axis.

  Args:
    part: A tensor.
  """
  if part.numel() <= MAX_TILE_ELEMENTS or part.ndim == 0:
    return _tensor_to_numpy(part)
  row = part.numel() // part.shape[0]
  if row > MAX_TILE_ELEMENTS:
    rows = [_read_bounded(part[i]) for i in range(part.shape[0])]
    return np.stack(rows, axis=0)
  step = MAX_TILE_ELEMENTS // row
  chunks = [
      _tensor_to_numpy(part[i : i + step])
      for i in range(0, part.shape[0], step)
  ]
  return np.concatenate(chunks, axis=0)


def read(x: Any, sl: tuple[slice, ...]) -> np.ndarray:
  """Returns x[sl] as a host NumPy array, like `sqnr.default_read`.

  A slice with more than `MAX_TILE_ELEMENTS` elements copies in chunks, so
  every device copy holds at most that many elements.

  Args:
    x: A tensor, or a NumPy array or array-like.
    sl: The slices, or () for all of x.

  Raises:
    TypeError: If NumPy and ml_dtypes have no dtype for the tensor dtype.
  """
  if not isinstance(x, torch.Tensor):
    host = np.asarray(x)
    return np.asarray(host[sl] if sl else host)
  return _read_bounded(x[sl] if sl else x)


def contraction_energy(spec: str, *operands: Any) -> torch.Tensor:
  """Returns einsum(spec) of the squared operands, on their device.

  `sqnr.contraction_energy` calls this for PyTorch operands, and NumPy
  operands of the same leaf go to the device of the tensors. The squares and
  the sum are float64 on the devices of `FLOAT64_DEVICE_TYPES`, else float32.
  Complex operands are widened before the modulus, so it does not overflow.

  Args:
    spec: The einsum subscripts of the output, for example "mk,kn->mn".
    *operands: The operands, in the order of `spec`.
  """
  device = _device_of(*operands)
  wide = device.type in FLOAT64_DEVICE_TYPES
  real = torch.float64 if wide else torch.float32
  cplx = torch.complex128 if wide else torch.complex64
  with torch.no_grad():
    squares = []
    for x in operands:
      if isinstance(x, torch.Tensor):
        t = _resolved(x)
      else:
        # Converts on the host first, as `tile` does: PyTorch has no dtype for
        # some host dtypes (for example int4 or float4_e2m1fn). A 0-D operand
        # keeps its shape with astype(order="C").
        host = np.asarray(x)
        if np.iscomplexobj(host):
          np_dtype = np.complex128 if wide else np.complex64
        else:
          np_dtype = np.float64 if wide else np.float32
        host = host.astype(np_dtype, order="C")
        t = torch.from_numpy(host)
      if t.is_complex():
        squares.append(torch.square(torch.abs(t.to(device=device, dtype=cplx))))
      else:
        squares.append(torch.square(t.to(device=device, dtype=real)))
    return torch.einsum(spec, *squares)
