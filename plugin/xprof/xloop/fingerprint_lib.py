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
"""Output fingerprints, so that every timed sample is checked.

The full outputs of all timed samples often do not fit in device memory. The
engine keeps the full outputs of a few randomly picked samples
(`pick_checked_samples`) and a small fingerprint of every sample. The
fingerprint is computed on the device right after the sample runs
(`device_fingerprint` for JAX, `torch_fingerprint` for PyTorch), copied to the
host (`to_host`), and compared with the reference fingerprint of the same
sample (`compare`). `leaf_meta`, `to_host`, `compare` and
`pick_checked_samples` need only NumPy, so a process that must not load JAX or
PyTorch can use them.

`compare` never rejects a pair of outputs that `numpy.allclose` accepts, so a
fingerprint mismatch is a real mismatch. It does not detect every difference.
See "What a fingerprint detects" below.

Fingerprint layout
------------------
The leaves of the output tree are taken in a fixed order: tuples and lists in
order, dicts by sorted key, other mappings in insertion order. None has no
leaves. Each leaf is flattened to 32-bit words and cut into chunks of `CHUNK`
words; the last chunk is padded with zeros. A fingerprint is a dict of two flat
arrays:

* `"float"` (float32), per chunk of each floating-point leaf: the sum, the sum
  of absolute values, and the signed sum `sum_j s_j * x_j`, where `s_j` is a
  pseudo-random +1 or -1 for position `j` of the chunk. Non-finite values
  count as 0.
* `"int"` (int32), per chunk of each floating-point leaf: the counts of NaN,
  +inf and -inf values, and the weighted sum `sum_j w_j * c_j` of their codes
  `c_j` (1, 2, 3), where `w_j` is a pseudo-random weight from 1 to 2048. Per
  chunk of each integer or bool leaf: the weighted sums `sum_j w_j * b_j` of
  each of the 4 bytes `b_j` of the words, and the xor of the words.

Complex values are (real, imaginary) pairs of words. A complex element with a
NaN part is NaN in both of its words, as `numpy.isnan` says. Integers of 32
bits or fewer are one word (converted to int32, or bitcast for uint32). 64-bit
integers are two words (low, high). No int column can overflow int32
(`CHUNK * 2048 * 255 < 2**31`), so all of them are exact.

The signs and the weights come from a 12-bit code per position and chunk: the
sign is its high bit and the weight is its low 11 bits plus 1. The code of
position `j` in chunk `k` is `(p_j * m_k + o_k) mod 4096`, where `p_j` comes
from a counter-based integer hash of the seed, the leaf index and the
position, and `m_k` (odd) and `o_k` come from a hash of the chunk index. For a
fixed chunk this map is a bijection of `p_j`, so two positions of a chunk get
the same weight with probability 1 / 2048, and the sign patterns of the chunks
differ. `device_fingerprint`, `torch_fingerprint` and `host_chunk_signs` give
the same signs and weights for the same seed on every backend. The float sums
use a fixed pairwise tree of float32 additions, so the result does not depend
on the order in which a backend reduces.

Why the bound never rejects an allclose pair
--------------------------------------------
Let `a_j` (reference) and `b_j` (candidate) be the values in one chunk, `n` the
number of values in it that are not padding, and let allclose hold:
`|a_j - b_j| <= atol + rtol * |b_j|` for every `j`, with NaN and inf at the same
positions (they count as 0 and add nothing). For the exact sums `S`, the exact
sums of absolute values `A`, and the exact signed sums `T`:

    |S_a - S_b| <= sum_j |a_j - b_j|
    |T_a - T_b| =  |sum_j s_j (a_j - b_j)| <= sum_j |a_j - b_j|
    |A_a - A_b| <= sum_j ||a_j| - |b_j|| <= sum_j |a_j - b_j|
    sum_j |a_j - b_j| <= n * atol + rtol * A_b

Pairwise summation of float32 terms through `h` levels has an error of at most
`gamma_h` times the sum of the absolute values of the terms (Higham, "Accuracy
and Stability of Numerical Algorithms", 2nd ed., section 4.2), with
`gamma_h = h * u / (1 - h * u)` and `u = 2**-24`. The terms of `S`, `T` and `A`
all have the magnitudes `|a_j|`, so each computed sum is within `gamma * A` of
the exact one. `h = log2(CHUNK) + 1`: the extra level covers the rounding of a
float64 leaf to float32. The computed sum of absolute values `A'` is at least
`(1 - gamma) * A`. Together, for each of `S`, `T` and `A`:

    |computed_a - computed_b|
        <= n * atol + (rtol * A'_b + gamma * (A'_a + A'_b)) / (1 - gamma)

`compare` accepts a chunk when all three differences are within this bound.
It adds three small margins. First, allclose evaluated in the precision of the
leaf (NumPy does this for float16 arrays) can accept `|a_j - b_j|` up to
`(atol + rtol * |b_j|) * (1 + u_d)**3 / (1 - u_d)` plus one subnormal unit in
`atol` for each nonzero tolerance and one in `rtol` when it is nonzero, where
`u_d` is the unit roundoff of the dtype. A zero tolerance rounds to zero
exactly, so it adds no subnormal unit. `compare` knows `u_d` for every NumPy,
`ml_dtypes` and PyTorch floating-point dtype. It does not compare the sums of
a leaf of another floating-point dtype: the fingerprint functions make those
sums NaN, so `overflowed` flags the sample and the full outputs are checked.
Second, a device that flushes float32 subnormals to zero changes a sum by less
than `2**-126` per term and per addition. Third, the host evaluates the bound
in float64. A complex element is two words, so `n` counts it twice, and `rtol`
is doubled: `|Re d| + |Im d| <= sqrt(2) * |d|` and `|b| <= |Re b| + |Im b|`.

What a fingerprint detects
--------------------------
A difference is detected when it moves `S`, `A` or `T` of some chunk by more
than the bound. The bound lets every value of a chunk move by `atol`, so a
single value that moves by less than about `n * atol + rtol * A_b` is not
detected. The full check of the picked samples is there for those. Wrong or
stale outputs usually move many values. Zeros move `S` and `A`. A permutation,
or the output of the previous sample, leaves `S` and `A` almost unchanged but
moves `T` by a random amount with standard deviation
`sqrt(sum_j (a_j - b_j)**2)`. This is above the bound when the root mean square
of `a_j - b_j` is well above `sqrt(CHUNK) * atol` (64 * atol), plus the `rtol`
part. Integer and bool words and the non-finite counts must match exactly per
chunk: any single changed integer word is detected (by the xor), and a swap of
two different words or non-finite values in a chunk is missed only when their
weights are equal, with probability 1 / 2048.

Overflow
--------
A float32 sum can overflow when values are near the float32 range, or when a
float64 value is outside it. Non-finite values count as 0, so a non-finite sum
in the `"float"` array always means overflow. `compare` then returns None, which
means "check the full outputs of this sample instead". The process that runs a
role does not know which samples the parent can check this way, so it calls
`overflowed` on the fingerprint of every sample and keeps the full output of
each flagged sample. `overflowed` flags a chunk whose sum of absolute values is
not finite or is at least `OVERFLOW_GUARD`, a quarter of the float32 range.
Thus, when one side of an allclose pair overflows, the other side is flagged
too, and the parent has both full outputs, as long as `rtol <= 0.5` and
`CHUNK * atol < OVERFLOW_GUARD / 2`, for leaves with a unit roundoff of at
most `2**-8`. With looser tolerances only the overflowed side may be kept.
Then `compare` returns False when the sums prove that the pair is not
allclose, and None otherwise, with a detail that names the cause.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import functools
import hashlib
import math
import operator
import re
import sys
import types
from typing import Any, NamedTuple

import numpy as np

# Words per chunk. A power of two, for the pairwise tree.
CHUNK = 4096

# Keys of a fingerprint dict.
FLOAT_KEY = "float"
INT_KEY = "int"

# Levels of float32 rounding between a leaf value and its chunk sum:
# log2(CHUNK) additions in the pairwise tree, plus the cast of a float64 leaf.
_SUM_LEVELS = CHUNK.bit_length()
_F32_UNIT_ROUNDOFF = 2.0**-24
# The error bound of a computed chunk sum, as a fraction of the sum of the
# absolute values. See the module docstring.
SUM_ERROR_GAMMA = (_SUM_LEVELS * _F32_UNIT_ROUNDOFF) / (
    1.0 - _SUM_LEVELS * _F32_UNIT_ROUNDOFF
)
# Subnormal flushing: 2 values and 2 sums of up to CHUNK terms each.
_FLUSH_SLACK = 4 * CHUNK * 2.0**-126
# Relative margin for evaluating the bound in float64 on the host.
_HOST_SLACK = 2.0**-40
# `overflowed` flags a chunk whose computed sum of absolute values reaches this
# value: a quarter of the largest float32. See "Overflow" in the module
# docstring.
_F32_MAX = float(np.finfo(np.float32).max)
OVERFLOW_GUARD = _F32_MAX / 4.0

_FLOAT_COLUMNS = ("sum", "abs sum", "signed sum")
_COUNT_COLUMNS = (
    "NaN count",
    "+inf count",
    "-inf count",
    "weighted non-finite code sum",
)
_INT_COLUMNS = (
    "weighted byte 0 sum",
    "weighted byte 1 sum",
    "weighted byte 2 sum",
    "weighted byte 3 sum",
    "xor",
)

# Unit roundoff (half the machine epsilon) and smallest subnormal (smallest
# positive value) of each floating-point dtype. The test checks every entry
# against `ml_dtypes.finfo`. The fingerprint does not compare the sums of a
# floating-point dtype that is not here.
_FLOAT_PRECISION = types.MappingProxyType({
    "float64": (2.0**-53, 2.0**-1074),
    "complex128": (2.0**-53, 2.0**-1074),
    "float32": (2.0**-24, 2.0**-149),
    "complex64": (2.0**-24, 2.0**-149),
    "float16": (2.0**-11, 2.0**-24),
    "complex32": (2.0**-11, 2.0**-24),
    "bfloat16": (2.0**-8, 2.0**-133),
    "float8_e3m4": (2.0**-5, 2.0**-6),
    "float8_e4m3": (2.0**-4, 2.0**-9),
    "float8_e4m3fn": (2.0**-4, 2.0**-9),
    "float8_e4m3fnuz": (2.0**-4, 2.0**-10),
    "float8_e4m3b11fnuz": (2.0**-4, 2.0**-13),
    "float8_e5m2": (2.0**-3, 2.0**-16),
    "float8_e5m2fnuz": (2.0**-3, 2.0**-17),
    "float8_e5m3fnu": (2.0**-4, 2.0**-17),
    "float8_e8m0fnu": (2.0**-1, 2.0**-127),
    "float6_e2m3fn": (2.0**-4, 2.0**-3),
    "float6_e3m2fn": (2.0**-3, 2.0**-4),
    "float4_e2m1fn": (2.0**-2, 2.0**-1),
})
_KNOWN_FLOAT_NAMES = frozenset(_FLOAT_PRECISION)

# Details listed by `compare` before it only counts the rest.
_MAX_DETAILS = 5

# Constants of the sign hash: `lowbias32` by Chris Wellons, a Weyl step, and
# a salt. The input digest of `eval_jax_lib` uses the same hash.
_MIX_1 = 0x7FEB352D
_MIX_2 = 0x846CA68B
GOLDEN = 0x9E3779B9
SEED_SALT = 0x6A09E667

_INT_DTYPE_RE = re.compile(r"u?int([1-9][0-9]*)")

# Bits of a position code: the high bit is the sign, the others the weight.
_CODE_BITS = 12
_CODE_MASK = (1 << _CODE_BITS) - 1
_WEIGHT_MASK = _CODE_MASK >> 1
# Constants of the 16-bit chunk hash. Every product stays below 2**31.
_CHUNK_MIX_HIGH = 0x1B3
_CHUNK_MIX_1 = 0x7A2B
_CHUNK_MIX_ADD = 0x3C6E
_CHUNK_MIX_2 = 0x6B4D
_CHUNK_MIX_3 = 0x2F6B

# Packed formats, which hold two values per element. The fingerprint rejects
# them: unpack them to one value per element first.
_PACKED_FLOAT_NAMES = frozenset({"float4_e2m1fn_x2"})


class _LeafKind(NamedTuple):
  """How the words of a leaf are formed and fingerprinted.

  Attributes:
    is_float: The leaf is floating point or complex.
    is_complex: The leaf is complex.
    words_per_element: Words per element: 2 for complex and 64-bit integers.
  """

  is_float: bool
  is_complex: bool
  words_per_element: int


@dataclasses.dataclass(frozen=True)
class _LeafLayout:
  """Where the columns of one leaf are in a fingerprint.

  Attributes:
    dtype_name: The dtype name of the leaf.
    kind: How the leaf is fingerprinted.
    num_words: Words in the leaf.
    num_chunks: Chunks in the leaf.
    float_start: First index of the leaf in the float array.
    int_start: First index of the leaf in the int array.
  """

  dtype_name: str
  kind: _LeafKind
  num_words: int
  num_chunks: int
  float_start: int
  int_start: int


@dataclasses.dataclass
class _Findings:
  """Failed chunks found by `compare`, with the first few described.

  Attributes:
    count: Number of failed checks.
    messages: Descriptions of the first `_MAX_DETAILS` failed checks.
  """

  count: int = 0
  messages: list[str] = dataclasses.field(default_factory=list)

  def add(self, message: str) -> None:
    """Records one failed check."""
    self.count += 1
    if len(self.messages) < _MAX_DETAILS:
      self.messages.append(message)


def _leaf_kind(dtype_name: str) -> _LeafKind:
  """Classifies a dtype by name.

  Args:
    dtype_name: A NumPy, JAX or PyTorch dtype name without a `torch.` prefix.

  Returns:
    How the leaf is fingerprinted.

  Raises:
    ValueError: If the dtype is not boolean, integer, floating or complex, or
      is a packed format.
  """
  if dtype_name in _PACKED_FLOAT_NAMES:
    raise ValueError(
        f"Unsupported output dtype {dtype_name!r}: it packs two values per"
        " element. Unpack it to one value per element first."
    )
  if dtype_name == "bool":
    return _LeafKind(is_float=False, is_complex=False, words_per_element=1)
  if dtype_name.startswith("complex"):
    return _LeafKind(is_float=True, is_complex=True, words_per_element=2)
  if dtype_name.startswith(("float", "bfloat")):
    return _LeafKind(is_float=True, is_complex=False, words_per_element=1)
  match = _INT_DTYPE_RE.fullmatch(dtype_name)
  if match and int(match.group(1)) <= 64:
    words = 2 if int(match.group(1)) > 32 else 1
    return _LeafKind(is_float=False, is_complex=False, words_per_element=words)
  raise ValueError(f"Unsupported output dtype {dtype_name!r}.")


def _dtype_name(dtype: Any) -> str:
  """Returns the dtype name, the same for NumPy, JAX and PyTorch dtypes."""
  return str(dtype).removeprefix("torch.")


def _num_chunks(num_words: int) -> int:
  return -(-num_words // CHUNK)


# Output-tree flattening, shared by all frameworks so that `leaf_meta` and the
# fingerprint functions agree on the order of the leaves.


def _flatten_leaves(tree: Any, is_leaf: Callable[[Any], bool]) -> list[Any]:
  """Returns the array leaves of an output tree in the documented order."""
  leaves = []
  _collect_leaves(tree, is_leaf, leaves)
  return leaves


def _collect_leaves(
    node: Any, is_leaf: Callable[[Any], bool], leaves: list[Any]
) -> None:
  """Appends the leaves of `node` to `leaves`."""
  if node is None:
    return
  if is_leaf(node):
    leaves.append(node)
  elif isinstance(node, (tuple, list)):
    for child in node:
      _collect_leaves(child, is_leaf, leaves)
  elif isinstance(node, Mapping):
    if type(node) in (dict, collections.defaultdict):
      keys = _sorted_keys(node)
    else:
      keys = list(node)
    for key in keys:
      _collect_leaves(node[key], is_leaf, leaves)
  else:
    leaves.extend(_custom_node_leaves(node, is_leaf))


def _sorted_keys(node: Mapping[Any, Any]) -> list[Any]:
  """Returns the keys of a dict in a fixed order.

  Sorts the keys. Keys of different types are sorted by type name first, so
  that `{1: a, "x": b}` has an order too.

  Args:
    node: A dict of an output tree.

  Returns:
    The keys of `node`, sorted.

  Raises:
    TypeError: If keys of the same type cannot be ordered.
  """
  try:
    return sorted(node)
  except TypeError:
    pass
  try:
    return sorted(node, key=lambda key: (type(key).__qualname__, key))
  except TypeError as e:
    raise TypeError(f"Cannot order the keys of an output dict: {e}") from e


def _custom_node_leaves(node: Any, is_leaf: Callable[[Any], bool]) -> list[Any]:
  """Returns the leaves of a custom JAX tree node.

  Args:
    node: A tree node that is not an array or a builtin container.
    is_leaf: The array predicate.

  Returns:
    The array leaves of `node`, in JAX tree order.

  Raises:
    TypeError: If `node` is not a JAX tree node whose leaves are arrays.
  """
  jax = sys.modules.get("jax")
  if jax is not None:
    children = jax.tree.leaves(node)
    is_self = len(children) == 1 and children[0] is node
    if not is_self and all(is_leaf(child) for child in children):
      return children
  raise TypeError(f"Output leaf of type {type(node).__name__} is not an array.")


def _is_array_like(node: Any) -> bool:
  """Returns whether `node` is a NumPy, JAX or PyTorch array.

  Checks the JAX and PyTorch types only when those modules are already loaded,
  so that this never imports them.

  Args:
    node: A tree node.
  """
  if isinstance(node, (np.ndarray, np.generic)):
    return True
  jax = sys.modules.get("jax")
  if jax is not None and isinstance(node, jax.Array):
    return True
  torch = sys.modules.get("torch")
  return torch is not None and isinstance(node, torch.Tensor)


def leaf_meta(outputs: Any) -> Sequence[tuple[str, int]]:
  """Describes the leaves of an output tree, for `compare`.

  Reads only the dtype and the shape of each leaf, so it works on NumPy, JAX
  and PyTorch arrays without a device sync, and never imports JAX or PyTorch.

  The fingerprint does not depend on the shape of a leaf, only on its size.
  Compare `leaf_meta_with_shape` of two outputs to also detect a leaf of the
  same size but another shape.

  Args:
    outputs: The output tree of one sample.

  Returns:
    Per leaf, in fingerprint order, the dtype name and the number of elements.

  Raises:
    TypeError: If a leaf is not an array.
    ValueError: If a leaf has an unsupported dtype.
  """
  return [(name, size) for name, size, _ in leaf_meta_with_shape(outputs)]


def leaf_meta_with_shape(
    outputs: Any,
) -> Sequence[tuple[str, int, tuple[int, ...]]]:
  """Describes the leaves of an output tree with their shapes, for `compare`.

  Like `leaf_meta`, but each entry also has the shape of the leaf. `compare`
  accepts both forms.

  Args:
    outputs: The output tree of one sample.

  Returns:
    Per leaf, in fingerprint order, the dtype name, the number of elements and
    the shape as a tuple of ints.

  Raises:
    TypeError: If a leaf is not an array.
    ValueError: If a leaf has an unsupported dtype.
  """
  meta = []
  for leaf in _flatten_leaves(outputs, _is_array_like):
    name = _dtype_name(leaf.dtype)
    _leaf_kind(name)  # Raises for an unsupported dtype.
    shape = tuple(int(dim) for dim in leaf.shape)
    meta.append((name, math.prod(shape), shape))
  return meta


# The sign hash. `mix32` and `_leaf_position_codes` work on NumPy and JAX
# uint32 arrays, and `_chunk_signs_and_weights` also on PyTorch int32 tensors,
# so that the host and the device compute the same signs and weights.


def mix32(x: Any) -> Any:
  """Hashes uint32 values with `lowbias32`, wrapping modulo 2**32."""
  uint32 = x.dtype.type
  x = x ^ (x >> 16)
  x = x * uint32(_MIX_1)
  x = x ^ (x >> 15)
  x = x * uint32(_MIX_2)
  return x ^ (x >> 16)


@functools.cache
def _position_weyl() -> np.ndarray:
  """Returns `j * GOLDEN mod 2**32` for each position `j` of a chunk."""
  weyl = np.arange(CHUNK, dtype=np.uint64) * np.uint64(GOLDEN)
  weyl = (weyl % np.uint64(2**32)).astype(np.uint32)
  weyl.flags.writeable = False
  return weyl


def _int_seed_words(seed: int) -> tuple[int, int]:
  """Splits an integer seed into its high and low 32-bit words."""
  seed &= 2**64 - 1
  return seed >> 32, seed & 0xFFFFFFFF


def _check_int_seed(seed: Any) -> None:
  """Raises TypeError unless `seed` is a Python or NumPy int (not a bool)."""
  if isinstance(seed, (bool, np.bool_)) or not isinstance(
      seed, (int, np.integer)
  ):
    raise TypeError(
        f"The fingerprint seed must be an int, not {type(seed).__name__}."
    )


def _seed_hash(words: Iterable[Any], xp: Any) -> Any:
  """Folds 32-bit seed words into one uint32 hash of shape (1,)."""
  hashed = xp.full((1,), SEED_SALT, dtype=xp.uint32)
  for word in words:
    hashed = mix32(hashed ^ word)
  return hashed


def _leaf_position_codes(seed_hash: Any, leaf_index: int, xp: Any) -> Any:
  """Returns the int32 position codes of one leaf, from 0 to 4095."""
  leaf_salt = ((leaf_index + 1) * GOLDEN) % 2**32
  leaf_seed = mix32(seed_hash + np.uint32(leaf_salt))
  hashed = mix32(mix32(leaf_seed + xp.asarray(_position_weyl())))
  return (hashed >> (32 - _CODE_BITS)).astype(xp.int32)


def _chunk_hash(chunk_index: Any) -> Any:
  """Hashes int32 chunk indices to 16 bits.

  Works on NumPy, JAX and PyTorch int32 arrays. Every intermediate value stays
  below 2**31, so no backend overflows.

  Args:
    chunk_index: Non-negative int32 chunk indices.

  Returns:
    The hashes, from 0 to 65535.
  """
  hashed = (chunk_index ^ ((chunk_index >> 16) * _CHUNK_MIX_HIGH)) & 0xFFFF
  hashed = (hashed * _CHUNK_MIX_1 + _CHUNK_MIX_ADD) & 0xFFFF
  hashed = hashed ^ (hashed >> 7)
  hashed = (hashed * _CHUNK_MIX_2) & 0xFFFF
  return hashed ^ (hashed >> 8)


def _chunk_signs_and_weights(
    position_codes: Any, chunk_index: Any
) -> tuple[Any, Any]:
  """Returns the signs and the weights of each position of each chunk.

  See the module docstring. Works on NumPy, JAX and PyTorch int32 arrays
  without int32 overflow.

  Args:
    position_codes: The int32 position codes of a leaf, shape (CHUNK,).
    chunk_index: The int32 indices of its chunks, shape (num_chunks,).

  Returns:
    `(signs, weights)`, both of shape (num_chunks, CHUNK): bool signs (True
    for +1) and int32 weights from 1 to 2048.
  """
  hashed = _chunk_hash(chunk_index)
  multiplier = ((hashed & _WEIGHT_MASK) << 1) | 1
  offset = ((hashed * _CHUNK_MIX_3) & 0xFFFF) >> (16 - _CODE_BITS)
  codes = (
      position_codes[None, :] * multiplier[:, None] + offset[:, None]
  ) & _CODE_MASK
  return codes > _WEIGHT_MASK, (codes & _WEIGHT_MASK) + 1


def host_signs(seed: int, num_leaves: int) -> np.ndarray:
  """Computes the position codes of the fingerprint signs on the host.

  The signs and the weights of each chunk come from these codes and the
  chunk index (`host_chunk_signs`).

  Args:
    seed: The fingerprint seed. `device_fingerprint` uses the same codes for the
      integer key `seed` and, when `0 <= seed < 2**32`, for
      `jax.random.key(seed)` with the default threefry implementation and for
      its raw key data.
    num_leaves: Number of output leaves.

  Returns:
    A read-only int32 array of shape (num_leaves, CHUNK), with values from 0
    to 4095.

  Raises:
    TypeError: If `seed` is not an int.
  """
  _check_int_seed(seed)
  seed_hash = _seed_hash(
      [np.uint32(word) for word in _int_seed_words(int(seed))], np
  )
  codes = np.zeros((num_leaves, CHUNK), dtype=np.int32)
  for index in range(num_leaves):
    codes[index] = _leaf_position_codes(seed_hash, index, np)
  codes.flags.writeable = False
  return codes


def host_chunk_signs(
    seed: int, leaf_index: int, num_chunks: int
) -> tuple[np.ndarray, np.ndarray]:
  """Computes the signs and the weights of the chunks of one leaf on the host.

  Args:
    seed: The fingerprint seed, as for `host_signs`.
    leaf_index: Index of the leaf in fingerprint order.
    num_chunks: Number of chunks of the leaf.

  Returns:
    `(signs, weights)` of shape (num_chunks, CHUNK): bool signs (True for +1)
    and int32 weights from 1 to 2048, as the fingerprint functions use them.
  """
  codes = host_signs(seed, leaf_index + 1)[leaf_index]
  return _chunk_signs_and_weights(codes, np.arange(num_chunks, dtype=np.int32))


# Fingerprint math shared by JAX and PyTorch. `ops` hides the few calls that
# differ between the two.


class _JaxOps:
  """Array operations of JAX."""

  def __init__(self, jax_module: Any):
    """Initializes the instance.

    Args:
      jax_module: The `jax` module.
    """
    self._jax = jax_module
    self._jnp = jax_module.numpy

  def is_leaf(self, node: Any) -> bool:
    """Returns whether `node` is an array leaf."""
    return isinstance(node, (self._jax.Array, np.ndarray, np.generic))

  def where(self, condition: Any, x: Any, y: Any) -> Any:
    """Selects `x` where `condition` holds, else `y`."""
    return self._jnp.where(condition, x, y)

  def as_int32(self, x: Any) -> Any:
    """Converts to int32."""
    return x.astype(self._jnp.int32)

  def chunked(self, flat: Any, num_chunks: int) -> Any:
    """Pads a flat array with zeros and reshapes it to (num_chunks, CHUNK)."""
    padding = self._jnp.zeros((num_chunks * CHUNK - flat.shape[0],), flat.dtype)
    return self._jnp.concatenate([flat, padding]).reshape(num_chunks, CHUNK)

  def interleave(self, columns: Sequence[Any]) -> Any:
    """Interleaves per-chunk columns into one flat array, chunk by chunk."""
    return self._jnp.stack(columns, axis=1).reshape(-1)

  def chunk_index(self, num_chunks: int, like: Any) -> Any:
    """Returns the int32 indices of `num_chunks` chunks."""
    del like  # JAX places the result itself.
    return self._jnp.arange(num_chunks, dtype=self._jnp.int32)


class _TorchOps:
  """Array operations of PyTorch."""

  def __init__(self, torch_module: Any):
    """Initializes the instance.

    Args:
      torch_module: The `torch` module.
    """
    self._torch = torch_module

  def is_leaf(self, node: Any) -> bool:
    """Returns whether `node` is a tensor leaf."""
    return isinstance(node, self._torch.Tensor)

  def where(self, condition: Any, x: Any, y: Any) -> Any:
    """Selects `x` where `condition` holds, else `y`."""
    return self._torch.where(condition, x, y)

  def as_int32(self, x: Any) -> Any:
    """Converts to int32."""
    return x.to(self._torch.int32)

  def chunked(self, flat: Any, num_chunks: int) -> Any:
    """Pads a flat tensor with zeros and reshapes it to (num_chunks, CHUNK)."""
    padding = flat.new_zeros((num_chunks * CHUNK - flat.shape[0],))
    return self._torch.cat([flat, padding]).reshape(num_chunks, CHUNK)

  def interleave(self, columns: Sequence[Any]) -> Any:
    """Interleaves per-chunk columns into one flat tensor, chunk by chunk."""
    return self._torch.stack(columns, dim=1).reshape(-1)

  def chunk_index(self, num_chunks: int, like: Any) -> Any:
    """Returns the int32 indices of `num_chunks` chunks, on `like`'s device."""
    return self._torch.arange(
        num_chunks, dtype=self._torch.int32, device=like.device
    )


def _halving_reduce(chunks: Any, op: Callable[[Any, Any], Any]) -> Any:
  """Reduces each row of a (num_chunks, CHUNK) array with a pairwise tree."""
  width = CHUNK
  while width > 1:
    width //= 2
    chunks = op(chunks[:, :width], chunks[:, width:])
  return chunks[:, 0]


def _float_leaf_columns(
    values: Any,
    nan: Any,
    posinf: Any,
    neginf: Any,
    position_codes: Any,
    ops: _JaxOps | _TorchOps,
) -> tuple[Any, Any]:
  """Fingerprints one floating-point leaf.

  Args:
    values: The flat float32 words of the leaf.
    nan: Where the leaf is NaN.
    posinf: Where the leaf is +inf.
    neginf: Where the leaf is -inf.
    position_codes: The int32 position codes of the leaf, shape (CHUNK,).
    ops: The array operations of the framework.

  Returns:
    The float columns and the int (count) columns of the leaf, flat and
    interleaved per chunk.
  """
  num_chunks = _num_chunks(values.shape[0])
  signs, weights = _chunk_signs_and_weights(
      position_codes, ops.chunk_index(num_chunks, position_codes)
  )
  finite = ~(nan | posinf | neginf)
  values = ops.chunked(ops.where(finite, values, 0.0), num_chunks)
  sums = [
      _halving_reduce(values, operator.add),
      _halving_reduce(abs(values), operator.add),
      _halving_reduce(ops.where(signs, values, -values), operator.add),
  ]
  codes = (
      ops.as_int32(nan) + 2 * ops.as_int32(posinf) + 3 * ops.as_int32(neginf)
  )
  codes = ops.chunked(codes, num_chunks)
  counts = [
      _halving_reduce(ops.as_int32(codes == code), operator.add)
      for code in (1, 2, 3)
  ]
  counts.append(_halving_reduce(weights * codes, operator.add))
  return ops.interleave(sums), ops.interleave(counts)


def _int_leaf_columns(
    words: Any, position_codes: Any, ops: _JaxOps | _TorchOps
) -> Any:
  """Fingerprints the flat int32 words of one integer or bool leaf."""
  num_chunks = _num_chunks(words.shape[0])
  _, weights = _chunk_signs_and_weights(
      position_codes, ops.chunk_index(num_chunks, position_codes)
  )
  words = ops.chunked(words, num_chunks)
  columns = [
      _halving_reduce(weights * ((words >> shift) & 0xFF), operator.add)
      for shift in (0, 8, 16, 24)
  ]
  columns.append(_halving_reduce(words, operator.xor))
  return ops.interleave(columns)


# JAX.


def _jax_seed_words(key: Any, jax: Any) -> list[Any]:
  """Returns the 32-bit seed words of a fingerprint key.

  Args:
    key: A Python or NumPy int, a typed JAX PRNG key, raw uint32 key data, or an
      int32 or uint32 scalar array.
    jax: The `jax` module.

  Returns:
    The seed words, high word first.

  Raises:
    TypeError: If `key` has another type, or is empty raw key data.
  """
  jnp = jax.numpy
  if isinstance(key, (bool, np.bool_)):
    raise TypeError("Unsupported fingerprint key: a bool.")
  if isinstance(key, (int, np.integer)):
    return [jnp.uint32(word) for word in _int_seed_words(int(key))]
  if not isinstance(key, (np.ndarray, np.generic, jax.Array)):
    raise TypeError(f"Unsupported fingerprint key type {type(key).__name__}.")
  if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
    key = jax.random.key_data(key)
  key = jnp.asarray(key)
  if key.ndim == 1 and key.dtype == jnp.uint32 and key.shape[0]:
    return [key[index] for index in range(key.shape[0])]
  if key.ndim == 0 and key.dtype == jnp.uint32:
    return [jnp.uint32(0), key]
  if key.ndim == 0 and key.dtype == jnp.int32:
    high = jnp.where(key < 0, jnp.uint32(0xFFFFFFFF), jnp.uint32(0))
    return [high, jax.lax.bitcast_convert_type(key, jnp.uint32)]
  raise TypeError(
      f"Unsupported fingerprint key: dtype {key.dtype}, shape {key.shape}."
  )


def _complex_nan_words(element_nan: Any, xp: Any) -> Any:
  """Repeats a per-element NaN mask of a complex leaf for its two words."""
  return xp.stack([element_nan, element_nan], -1).reshape(-1)


def _with_word_nan(
    nan: Any, posinf: Any, neginf: Any, word_nan: Any | None
) -> tuple[Any, Any, Any]:
  """Marks both words of a NaN complex element as NaN and not infinite."""
  if word_nan is None:
    return nan, posinf, neginf
  return nan | word_nan, posinf & ~word_nan, neginf & ~word_nan


def _jax_float_values(leaf: Any, kind: _LeafKind, jnp: Any) -> tuple[Any, ...]:
  """Returns the float32 words of a leaf and its NaN, +inf and -inf masks."""
  xp = np if isinstance(leaf, (np.ndarray, np.generic)) else jnp
  flat = xp.asarray(leaf).reshape(-1)
  word_nan = None
  if kind.is_complex:
    word_nan = _complex_nan_words(xp.isnan(flat.real) | xp.isnan(flat.imag), xp)
    flat = xp.stack([flat.real, flat.imag], axis=-1).reshape(-1)
  if flat.dtype.itemsize > 4:
    # A float64 value can round to inf in float32, so take the masks first.
    # A NumPy leaf is cast here: JAX without 64-bit mode casts on transfer.
    masks = _with_word_nan(
        xp.isnan(flat), flat == np.inf, flat == -np.inf, word_nan
    )
    with np.errstate(over="ignore"):
      values = flat.astype(np.float32)
    return tuple(jnp.asarray(part) for part in (values,) + masks)
  if xp is np:
    # Exact. Casting on the host also takes narrow formats that JAX lacks.
    flat = flat.astype(np.float32)
  flat = jnp.asarray(flat).astype(jnp.float32)
  if word_nan is not None:
    word_nan = jnp.asarray(word_nan)
  return (flat,) + _with_word_nan(
      jnp.isnan(flat), flat == jnp.inf, flat == -jnp.inf, word_nan
  )


def _jax_int_words(leaf: Any, jax: Any) -> Any:
  """Returns the flat int32 words of an integer or bool leaf."""
  jnp = jax.numpy
  bitcast = jax.lax.bitcast_convert_type
  if isinstance(leaf, (np.ndarray, np.generic)) and leaf.dtype.itemsize == 8:
    # Split on the host: without 64-bit mode, JAX would truncate the values.
    # A strided view must be made contiguous before it is viewed as int32.
    little_endian = np.ascontiguousarray(
        leaf, dtype=leaf.dtype.newbyteorder("<")
    )
    return jnp.asarray(little_endian.reshape(-1).view("<i4"))
  flat = jnp.asarray(leaf).reshape(-1)
  if flat.dtype.itemsize == 8:
    if flat.dtype == jnp.int64:
      flat = bitcast(flat, jnp.uint64)
    low = bitcast((flat & 0xFFFFFFFF).astype(jnp.uint32), jnp.int32)
    high = bitcast((flat >> 32).astype(jnp.uint32), jnp.int32)
    return jnp.stack([low, high], axis=-1).reshape(-1)
  if flat.dtype == jnp.uint32:
    return bitcast(flat, jnp.int32)
  return flat.astype(jnp.int32)


def device_fingerprint(outputs: Any, key: Any) -> Mapping[str, Any]:
  """Fingerprints the outputs of one sample with JAX.

  Can run inside `jax.jit`. The shapes of the result depend only on the
  structure, dtypes and shapes of `outputs`.

  Args:
    outputs: The output tree of one sample, with JAX or NumPy array leaves.
    key: The fingerprint seed: a Python or NumPy int, a typed JAX PRNG key, raw
      uint32 key data, or an int32 or uint32 scalar array. An int `seed` gives
      the same signs as `torch_fingerprint(..., seed)` and `host_signs(seed,
      ...)`. So does `jax.random.key(seed)` when `0 <= seed < 2**32`.

  Returns:
    `{"float": float32[...], "int": int32[...]}`, as described in the module
    docstring. The float sums of a leaf whose floating-point dtype has no
    known precision are NaN, so that `overflowed` flags the sample.

  Raises:
    TypeError: If a leaf is not an array, or the key has an unsupported type.
    ValueError: If a leaf has an unsupported dtype.
  """
  import jax  # pylint: disable=g-import-not-at-top

  jnp = jax.numpy
  ops = _JaxOps(jax)
  seed_hash = _seed_hash(_jax_seed_words(key, jax), jnp)
  float_parts = []
  int_parts = []
  for index, leaf in enumerate(_flatten_leaves(outputs, ops.is_leaf)):
    name = _dtype_name(leaf.dtype)
    kind = _leaf_kind(name)
    position_codes = _leaf_position_codes(seed_hash, index, jnp)
    if kind.is_float:
      values, nan, posinf, neginf = _jax_float_values(leaf, kind, jnp)
      float_columns, count_columns = _float_leaf_columns(
          values, nan, posinf, neginf, position_codes, ops
      )
      if name not in _KNOWN_FLOAT_NAMES:
        float_columns = float_columns + np.float32(np.nan)
      float_parts.append(float_columns)
      int_parts.append(count_columns)
    else:
      int_parts.append(
          _int_leaf_columns(_jax_int_words(leaf, jax), position_codes, ops)
      )
  return {
      FLOAT_KEY: (
          jnp.concatenate(float_parts)
          if float_parts
          else jnp.zeros((0,), jnp.float32)
      ),
      INT_KEY: (
          jnp.concatenate(int_parts)
          if int_parts
          else jnp.zeros((0,), jnp.int32)
      ),
  }


# PyTorch.


@functools.lru_cache(maxsize=32)
def _cached_torch_signs(seed: int, num_leaves: int, device: str) -> Any:
  """Returns `host_signs` as an int32 tensor on `device`, cached."""
  # PyTorch is optional, and the build does not depend on it: callers that
  # pass tensors have it installed.
  import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  return torch.as_tensor(host_signs(seed, num_leaves).copy()).to(device)


def torch_signs(seed: int, num_leaves: int, device: Any) -> Any:
  """Returns the position codes of the fingerprint signs on `device`.

  The codes are computed on the host once per (seed, num_leaves, device) and
  cached. Under `torch.compile`, compute them with this function outside the
  compiled code and pass them to `torch_fingerprint`, so that the compiled
  graph has no host code in it.

  Args:
    seed: The fingerprint seed.
    num_leaves: Number of output leaves.
    device: The device of the outputs.

  Returns:
    `host_signs(seed, num_leaves)` as an int32 tensor of shape (num_leaves,
    CHUNK). The signs and the weights of each chunk come from these codes and
    the chunk index.

  Raises:
    TypeError: If `seed` is not an int.
  """
  _check_int_seed(seed)
  return _cached_torch_signs(int(seed), num_leaves, str(device))


def _torch_int_dtypes(torch: Any) -> tuple[Any, ...]:
  """Returns the PyTorch integer and bool dtypes that the fingerprint takes."""
  return (
      torch.bool,
      torch.uint8,
      torch.int8,
      torch.int16,
      torch.int32,
      torch.int64,
      # Newer PyTorch versions only.
      getattr(torch, "uint16", torch.bool),
      getattr(torch, "uint32", torch.bool),
      getattr(torch, "uint64", torch.bool),
  )


def _torch_leaf_kind(dtype: Any, torch: Any) -> _LeafKind:
  """Classifies a PyTorch dtype with its attributes, which Dynamo can trace.

  Args:
    dtype: The dtype of a leaf.
    torch: The `torch` module.

  Returns:
    How the leaf is fingerprinted.

  Raises:
    ValueError: If the dtype is packed (`float4_e2m1fn_x2`), quantized, a bits
      dtype or another dtype that is not boolean, integer, floating or
      complex.
  """
  if dtype.is_complex:
    return _LeafKind(is_float=True, is_complex=True, words_per_element=2)
  if dtype == getattr(torch, "float4_e2m1fn_x2", None):
    raise ValueError(
        f"Unsupported output dtype {dtype}: it packs two values per element."
        " Unpack it to one value per element first."
    )
  if dtype.is_floating_point:
    return _LeafKind(is_float=True, is_complex=False, words_per_element=1)
  if dtype not in _torch_int_dtypes(torch):
    raise ValueError(f"Unsupported output dtype {dtype}.")
  words = 2 if dtype.itemsize == 8 else 1
  return _LeafKind(is_float=False, is_complex=False, words_per_element=words)


def _torch_float_values(leaf: Any, torch: Any) -> tuple[Any, ...]:
  """Returns the float32 words of a leaf and its NaN, +inf and -inf masks."""
  flat = leaf.reshape(-1)
  word_nan = None
  if flat.dtype.is_complex:
    pairs = torch.view_as_real(flat.contiguous())
    word_nan = _complex_nan_words(torch.isnan(pairs).any(dim=-1), torch)
    flat = pairs.reshape(-1)
  if flat.dtype.itemsize > 4:
    # A float64 value can round to inf in float32: take the masks first.
    masks = _with_word_nan(
        torch.isnan(flat), torch.isposinf(flat), torch.isneginf(flat), word_nan
    )
    return (flat.to(torch.float32),) + masks
  flat = flat.to(torch.float32)
  return (flat,) + _with_word_nan(
      torch.isnan(flat), torch.isposinf(flat), torch.isneginf(flat), word_nan
  )


def _torch_int_words(leaf: Any, torch: Any) -> Any:
  """Returns the flat int32 words of an integer or bool leaf."""
  flat = leaf.reshape(-1)
  dtype = flat.dtype
  # 64-bit: (low, high) word pairs, as all PyTorch devices are little-endian.
  if dtype.itemsize == 8 or (dtype.itemsize == 4 and not dtype.is_signed):
    return flat.contiguous().view(torch.int32)
  return flat.to(torch.int32)


def torch_fingerprint(
    outputs: Any, seed: int, signs: Any | None = None
) -> Mapping[str, Any]:
  """Fingerprints the outputs of one sample with PyTorch.

  Computes the same values as `device_fingerprint` with the integer key
  `seed`, on the device of the outputs. With `signs` given, it can run inside
  `torch.compile(fullgraph=True)`.

  Args:
    outputs: The output tree of one sample, with tensor leaves on one device.
    seed: The fingerprint seed.
    signs: `torch_signs(seed, num_leaves, device)`, or None to get it here. Pass
      it from outside when this runs under `torch.compile`.

  Returns:
    `{"float": float32 tensor, "int": int32 tensor}`, as described in the module
    docstring. The float sums of a leaf whose floating-point dtype has no
    known precision are NaN, so that `overflowed` flags the sample.

  Raises:
    TypeError: If a leaf is not a tensor, or `seed` is not an int.
    ValueError: If a leaf has an unsupported dtype.
  """
  # PyTorch is optional, and the build does not depend on it: callers that
  # pass tensors have it installed. A plain import, not importlib, so that
  # Dynamo can trace this function.
  import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  ops = _TorchOps(torch)
  leaves = _flatten_leaves(outputs, ops.is_leaf)
  device = leaves[0].device if leaves else torch.device("cpu")
  if signs is None:
    signs = torch_signs(seed, len(leaves), device)
  float_parts = []
  int_parts = []
  for index, leaf in enumerate(leaves):
    kind = _torch_leaf_kind(leaf.dtype, torch)
    if kind.is_float:
      values, nan, posinf, neginf = _torch_float_values(leaf, torch)
      float_columns, count_columns = _float_leaf_columns(
          values, nan, posinf, neginf, signs[index], ops
      )
      if _dtype_name(leaf.dtype) not in _KNOWN_FLOAT_NAMES:
        float_columns = float_columns + float("nan")
      float_parts.append(float_columns)
      int_parts.append(count_columns)
    else:
      int_parts.append(
          _int_leaf_columns(_torch_int_words(leaf, torch), signs[index], ops)
      )
  empty = torch.zeros((0,), dtype=torch.int32, device=device)
  return {
      FLOAT_KEY: (
          torch.cat(float_parts) if float_parts else empty.to(torch.float32)
      ),
      INT_KEY: torch.cat(int_parts) if int_parts else empty,
  }


# Host side: NumPy only.


def _to_numpy(value: Any) -> np.ndarray:
  """Copies a NumPy, JAX or PyTorch array to a NumPy array."""
  torch = sys.modules.get("torch")
  if torch is not None and isinstance(value, torch.Tensor):
    value = value.detach().cpu().numpy()
  return np.asarray(value)


def to_host(fingerprint: Mapping[str, Any]) -> Mapping[str, np.ndarray]:
  """Copies a fingerprint to the host.

  Args:
    fingerprint: The result of `device_fingerprint` or `torch_fingerprint`.

  Returns:
    `{"float": float32 array, "int": int32 array}`.
  """
  return {
      FLOAT_KEY: _to_numpy(fingerprint[FLOAT_KEY]).astype(np.float32),
      INT_KEY: _to_numpy(fingerprint[INT_KEY]).astype(np.int32),
  }


def overflowed(fingerprint: Mapping[str, Any]) -> bool:
  """Returns whether the full output of a sample must be kept.

  Call it where the role runs, on the fingerprint of every sample, and keep
  the full output of each sample for which it returns True. `compare` cannot
  decide such a sample (it returns None), so the parent checks the full
  outputs instead.

  It flags a sample when the sum of absolute values of some chunk is not
  finite or is at least `OVERFLOW_GUARD`. So if the float32 sums of one output
  of an allclose pair overflow, the other output is flagged too, as long as
  `rtol <= 0.5` and `CHUNK * atol < OVERFLOW_GUARD / 2`, for leaves with a unit
  roundoff of at most `2**-8`. It also flags a sample with a floating-point
  leaf of unknown precision, whose sums the fingerprint functions make NaN.
  See "Overflow" in the module docstring.

  Needs only NumPy. Accepts a host fingerprint (`to_host`) or the result of
  `device_fingerprint` or `torch_fingerprint`, which it copies to the host.

  Args:
    fingerprint: The fingerprint of one sample.

  Returns:
    True if a float32 chunk sum overflowed or came close to overflowing.
  """
  values = _to_numpy(fingerprint[FLOAT_KEY]).astype(np.float32).reshape(-1)
  if values.size % len(_FLOAT_COLUMNS):
    raise ValueError(
        f"The float array has {values.size} values, not a multiple of"
        f" {len(_FLOAT_COLUMNS)}."
    )
  # The float array holds (sum, abs sum, signed sum) per chunk. A rounded sum
  # is never larger in magnitude than the rounded abs sum of the same terms,
  # so the abs sums alone show any overflow. The finite check is kept on all
  # columns anyway.
  abs_sums = values[1 :: len(_FLOAT_COLUMNS)]
  return bool(
      not np.isfinite(values).all() or (abs_sums >= OVERFLOW_GUARD).any()
  )


def _meta_entry(entry: Any) -> tuple[str, int]:
  """Checks one leaf meta entry and returns its dtype name and size.

  Args:
    entry: `(dtype_name, size)` or `(dtype_name, size, shape)`, as tuples or as
      lists read back from JSON.

  Returns:
    The dtype name and the size of the leaf.

  Raises:
    ValueError: If the entry is malformed.
  """
  if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence):
    raise ValueError(f"Leaf meta entry {entry!r} is not a sequence.")
  if len(entry) not in (2, 3):
    raise ValueError(f"Leaf meta entry {entry!r} needs 2 or 3 items.")
  dtype_name, size = entry[0], entry[1]
  if not isinstance(dtype_name, str):
    raise ValueError(f"Leaf meta entry {entry!r} has no dtype name.")
  if not _is_count(size):
    raise ValueError(f"Leaf meta entry {entry!r} has a bad size.")
  if len(entry) == 3:
    shape = entry[2]
    if (
        isinstance(shape, (str, bytes))
        or not isinstance(shape, Sequence)
        or not all(_is_count(dim) for dim in shape)
        or math.prod(int(dim) for dim in shape) != size
    ):
      raise ValueError(
          f"Leaf meta entry {entry!r} has a shape that does not match its size."
      )
  return dtype_name, int(size)


def _is_count(value: Any) -> bool:
  """Returns whether `value` is a non-negative int (not a bool)."""
  return bool(
      isinstance(value, (int, np.integer))
      and not isinstance(value, (bool, np.bool_))
      and value >= 0
  )


def _layout(
    meta: Sequence[Any],
) -> tuple[list[_LeafLayout], int, int]:
  """Returns the layout of each leaf and the float and int array sizes."""
  layouts = []
  float_size = 0
  int_size = 0
  for entry in meta:
    dtype_name, size = _meta_entry(entry)
    kind = _leaf_kind(dtype_name)
    num_words = size * kind.words_per_element
    num_chunks = _num_chunks(num_words)
    layouts.append(
        _LeafLayout(
            dtype_name, kind, num_words, num_chunks, float_size, int_size
        )
    )
    if kind.is_float:
      float_size += len(_FLOAT_COLUMNS) * num_chunks
      int_size += len(_COUNT_COLUMNS) * num_chunks
    else:
      int_size += len(_INT_COLUMNS) * num_chunks
  return layouts, float_size, int_size


def _effective_tolerances(
    atol: float, rtol: float, leaf: _LeafLayout
) -> tuple[float, float]:
  """Returns `(atol, rtol)` with the margins of the module docstring.

  Args:
    atol: Absolute tolerance.
    rtol: Relative tolerance.
    leaf: A floating-point leaf whose dtype is in `_FLOAT_PRECISION`.
  """
  roundoff, subnormal = _FLOAT_PRECISION[leaf.dtype_name]
  margin = (1.0 + roundoff) ** 3 / (1.0 - roundoff)
  # Rounding a nonzero tolerance, or the product `rtol * |b|`, to the leaf
  # dtype can add one subnormal unit. Zero rounds to zero exactly.
  rtol_slack = subnormal if rtol else 0.0
  atol_eff = atol * margin + (subnormal if atol else 0.0) + rtol_slack
  rtol_eff = rtol * margin + rtol_slack
  if leaf.kind.is_complex:
    rtol_eff *= 2.0
  return atol_eff, rtol_eff


def _sum_bound(
    terms: np.ndarray,
    ref_abs: np.ndarray,
    cand_abs: np.ndarray,
    tolerances: tuple[float, float],
) -> np.ndarray:
  """Returns the largest accepted difference of each chunk's sums.

  See "Why the bound never rejects an allclose pair" in the module docstring.

  Args:
    terms: Values per chunk that are not padding.
    ref_abs: Computed sums of absolute values of the reference, per chunk.
    cand_abs: Computed sums of absolute values of the candidate, per chunk.
    tolerances: `_effective_tolerances` of the leaf.
  """
  atol_eff, rtol_eff = tolerances
  gamma = SUM_ERROR_GAMMA
  bound = (
      terms * atol_eff
      + (rtol_eff * cand_abs + gamma * (ref_abs + cand_abs)) / (1.0 - gamma)
      + _FLUSH_SLACK
  )
  return bound * (1.0 + _HOST_SLACK)


def _overflow_mismatch(
    terms: np.ndarray,
    ref_sums: np.ndarray,
    cand_sums: np.ndarray,
    tolerances: tuple[float, float],
) -> np.ndarray:
  """Returns the chunks where only one side overflowed and allclose fails.

  An overflowed sum of absolute values has an exact value of at least
  `F = float32 max / (1 + gamma)`. Allclose bounds each side by the other:
  `(1 - rtol) * A_b <= A_a + n * atol` and `A_a <= (1 + rtol) * A_b + n *
  atol`. When the finite side is too small for that, the pair is not allclose.
  Only for real leaves: a complex element adds a factor `sqrt(2)`.

  Args:
    terms: Values per chunk that are not padding.
    ref_sums: The (sum, abs sum, signed sum) of the reference, per chunk.
    cand_sums: The same for the candidate.
    tolerances: `_effective_tolerances` of the leaf.
  """
  atol_eff, rtol_eff = tolerances
  gamma = SUM_ERROR_GAMMA
  ref_over = ~np.isfinite(ref_sums).all(axis=1)
  cand_over = ~np.isfinite(cand_sums).all(axis=1)
  smallest_overflow = _F32_MAX / (1.0 + gamma) / (1.0 + _HOST_SLACK)
  with np.errstate(invalid="ignore", over="ignore"):
    # The largest exact sum of absolute values of the finite side.
    ref_largest = ref_sums[:, 1] / (1.0 - gamma) * (1.0 + _HOST_SLACK)
    cand_largest = cand_sums[:, 1] / (1.0 - gamma) * (1.0 + _HOST_SLACK)
    slack = terms * atol_eff + _FLUSH_SLACK
    cand_side = (
        cand_over
        & ~ref_over
        & ((1.0 - rtol_eff) * smallest_overflow > ref_largest + slack)
    )
    ref_side = (
        ref_over
        & ~cand_over
        & (smallest_overflow > (1.0 + rtol_eff) * cand_largest + slack)
    )
  return cand_side | ref_side


def _chunk_terms(leaf: _LeafLayout) -> np.ndarray:
  """Returns the number of words per chunk that are not padding."""
  terms = np.full(leaf.num_chunks, CHUNK, dtype=np.float64)
  terms[-1] = leaf.num_words - (leaf.num_chunks - 1) * CHUNK
  return terms


def _compare_float_leaf(
    index: int,
    leaf: _LeafLayout,
    ref: tuple[np.ndarray, np.ndarray],
    cand: tuple[np.ndarray, np.ndarray],
    tolerances: tuple[float, float, bool],
    findings: _Findings,
    float_sums: bool = True,
) -> bool:
  """Compares one floating-point leaf.

  Args:
    index: Index of the leaf.
    leaf: Layout of the leaf.
    ref: The float and int arrays of the reference fingerprint.
    cand: The float and int arrays of the candidate fingerprint.
    tolerances: (atol, rtol, equal_nan).
    findings: Receives the failed checks.
    float_sums: Whether to compare the sums. False compares only the counts.

  Returns:
    Whether some sums could not be compared: they overflowed, or the dtype of
    the leaf has no known precision. Always False without `float_sums`.
  """
  atol, rtol, equal_nan = tolerances
  rows = leaf.num_chunks
  float_slice = slice(leaf.float_start, leaf.float_start + 3 * rows)
  int_slice = slice(leaf.int_start, leaf.int_start + 4 * rows)
  ref_sums = ref[0][float_slice].reshape(rows, 3).astype(np.float64)
  cand_sums = cand[0][float_slice].reshape(rows, 3).astype(np.float64)
  ref_counts = ref[1][int_slice].reshape(rows, 4)
  cand_counts = cand[1][int_slice].reshape(rows, 4)
  prefix = f"leaf {index} ({leaf.dtype_name})"
  for chunk, column in np.argwhere(ref_counts != cand_counts):
    findings.add(
        f"{prefix} chunk {chunk}: {_COUNT_COLUMNS[column]}"
        f" {ref_counts[chunk, column]} != {cand_counts[chunk, column]}"
    )
  if not equal_nan:
    has_nan = (ref_counts[:, 0] > 0) | (cand_counts[:, 0] > 0)
    for chunk in np.flatnonzero(has_nan):
      findings.add(f"{prefix} chunk {chunk}: NaN with equal_nan=False")
  if not float_sums:
    return False
  if leaf.dtype_name not in _KNOWN_FLOAT_NAMES:
    return True
  # Non-finite values count as 0, so a non-finite sum is an overflow.
  finite = np.isfinite(ref_sums).all(axis=1) & np.isfinite(cand_sums).all(
      axis=1
  )
  leaf_tolerances = _effective_tolerances(atol, rtol, leaf)
  terms = _chunk_terms(leaf)
  with np.errstate(invalid="ignore", over="ignore"):
    bound = _sum_bound(terms, ref_sums[:, 1], cand_sums[:, 1], leaf_tolerances)
    difference = np.abs(ref_sums - cand_sums)
  failed = (difference > bound[:, np.newaxis]) & finite[:, np.newaxis]
  for chunk, column in np.argwhere(failed):
    findings.add(
        f"{prefix} chunk {chunk}: {_FLOAT_COLUMNS[column]} differs by"
        f" {difference[chunk, column]:.6g} > bound {bound[chunk]:.6g}"
    )
  if not leaf.kind.is_complex:
    proven = _overflow_mismatch(terms, ref_sums, cand_sums, leaf_tolerances)
    for chunk in np.flatnonzero(proven):
      findings.add(
          f"{prefix} chunk {chunk}: the sums of one side overflowed and those"
          " of the other side are too small for allclose"
      )
  return not finite.all()


def _compare_int_leaf(
    index: int,
    leaf: _LeafLayout,
    ref_int: np.ndarray,
    cand_int: np.ndarray,
    findings: _Findings,
) -> None:
  """Compares one integer or bool leaf exactly."""
  rows = leaf.num_chunks
  int_slice = slice(leaf.int_start, leaf.int_start + 5 * rows)
  ref_columns = ref_int[int_slice].reshape(rows, 5)
  cand_columns = cand_int[int_slice].reshape(rows, 5)
  for chunk, column in np.argwhere(ref_columns != cand_columns):
    findings.add(
        f"leaf {index} ({leaf.dtype_name}) chunk {chunk}:"
        f" {_INT_COLUMNS[column]} differs"
    )


def _host_parts(
    fingerprint: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
  """Returns the flat float32 and int32 arrays of a host fingerprint.

  Args:
    fingerprint: A host fingerprint, or one read back from JSON.

  Raises:
    KeyError: If a key is missing.
    ValueError: If the int array holds values that are not int32 integers.
  """
  int_values = np.asarray(fingerprint[INT_KEY])
  if int_values.size:
    if int_values.dtype.kind not in "iu":
      raise ValueError(
          f"The {INT_KEY!r} array holds {int_values.dtype} values, not"
          " integers."
      )
    info = np.iinfo(np.int32)
    if int_values.min() < info.min or int_values.max() > info.max:
      raise ValueError(f"The {INT_KEY!r} array holds values beyond int32.")
  return (
      np.asarray(fingerprint[FLOAT_KEY], dtype=np.float32).reshape(-1),
      int_values.astype(np.int32).reshape(-1),
  )


def _check_tolerance(name: str, value: float) -> None:
  """Raises ValueError unless a tolerance is finite and not negative."""
  if not math.isfinite(value) or value < 0:
    raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")


def compare(
    ref_fp: Mapping[str, Any],
    cand_fp: Mapping[str, Any],
    leaf_meta: Sequence[Any],  # pylint: disable=redefined-outer-name
    atol: float,
    rtol: float,
    equal_nan: bool,
    *,
    float_sums: bool = True,
) -> tuple[bool | None, str]:
  """Compares the fingerprints of a reference and a candidate output.

  Floating-point leaves follow `numpy.allclose(ref, cand, rtol, atol,
  equal_nan)`, so `rtol` is relative to the candidate. `compare` never fails a
  pair that allclose accepts (see the module docstring for the proof). With
  `equal_nan=False`, a NaN in either output fails, as in allclose. Integer and
  bool leaves must match exactly, which is stricter than allclose for values of
  magnitude 1 / rtol or more.

  Args:
    ref_fp: The host fingerprint (`to_host`) of the reference. Lists, as read
      back from JSON, also work.
    cand_fp: The host fingerprint of the candidate.
    leaf_meta: `leaf_meta(outputs)` of the reference, with or without shapes.
      The caller checks first that the candidate has the same leaf meta.
    atol: Absolute tolerance.
    rtol: Relative tolerance, relative to the candidate values.
    equal_nan: Whether NaN values at the same positions are equal.
    float_sums: Whether to compare the sums of floating-point leaves. False
      compares only their counts and places of NaN and infinite values, and the
      integer and bool leaves, for a run that does not check floats with
      allclose.

  Returns:
    `(ok, detail)`. `ok` is True if the fingerprints match, False if they show
    a mismatch, and None if no mismatch was found but some sums could not be
    compared, because a float32 sum overflowed or a leaf has a floating-point
    dtype of unknown precision: keep and check the full output instead.
    `detail` describes the result.

  Raises:
    ValueError: If `atol` or `rtol` is negative or not finite.
  """
  _check_tolerance("atol", atol)
  _check_tolerance("rtol", rtol)
  try:
    layouts, float_size, int_size = _layout(leaf_meta)
    ref = _host_parts(ref_fp)
    cand = _host_parts(cand_fp)
  except (KeyError, TypeError, ValueError, OverflowError) as e:
    return False, f"malformed fingerprint or leaf meta: {e}"
  for name, parts in (("reference", ref), ("candidate", cand)):
    if parts[0].size != float_size or parts[1].size != int_size:
      return False, (
          f"{name} fingerprint has {parts[0].size} float and"
          f" {parts[1].size} int values, but the leaf meta needs {float_size}"
          f" and {int_size}"
      )
  findings = _Findings()
  overflowed_leaves = []
  unknown_leaves = []
  for index, leaf in enumerate(layouts):
    if not leaf.num_chunks:
      continue
    if not leaf.kind.is_float:
      _compare_int_leaf(index, leaf, ref[1], cand[1], findings)
    elif _compare_float_leaf(
        index, leaf, ref, cand, (atol, rtol, equal_nan), findings, float_sums
    ):
      if leaf.dtype_name in _KNOWN_FLOAT_NAMES:
        overflowed_leaves.append(index)
      else:
        unknown_leaves.append(index)
  if findings.count:
    detail = ", ".join(findings.messages)
    if findings.count > len(findings.messages):
      detail += f", and {findings.count - len(findings.messages)} more"
    return False, detail
  reasons = []
  if overflowed_leaves:
    reasons.append(f"float32 sums overflowed in leaves {overflowed_leaves}")
  if unknown_leaves:
    reasons.append(
        f"leaves {unknown_leaves} have a floating-point dtype of unknown"
        " precision"
    )
  if not reasons:
    return True, "fingerprints match"
  detail = " and ".join(reasons) + ". Check the full outputs instead."
  if overflowed_leaves and not (
      rtol <= 0.5 and CHUNK * atol < OVERFLOW_GUARD / 2
  ):
    detail += (
        f" With atol={atol:g} and rtol={rtol:g}, `overflowed` may keep the"
        " full output of only one side."
    )
  return None, detail


# Sample selection.


def _sample_rank(run_key: int, sample: int) -> int:
  """Returns a pseudo-random rank of a sample, fixed by the run key."""
  digest = hashlib.blake2b(
      f"{run_key}:{sample}".encode(), digest_size=8, person=b"xloop-sample"
  ).digest()
  return int.from_bytes(digest, "little")


def pick_checked_samples(
    num_samples: int, num_blocks: int, run_key: int, per_block: int = 1
) -> Sequence[int]:
  """Picks the samples whose full outputs are kept and checked.

  Splits the samples into `num_blocks` contiguous blocks the same way as the
  timed blocks of the JAX harness, and picks `per_block` samples from each
  block, uniformly at random. The pick depends only on the arguments, so the
  parent and every child agree on it without talking.

  Args:
    num_samples: Number of timed samples.
    num_blocks: Number of timed blocks. Capped at `num_samples`.
    run_key: A random key, new for each run, so that the pick cannot be
      predicted from the item.
    per_block: Samples to pick per block, or all of a block if it is smaller.

  Returns:
    The picked sample indices, in increasing order.

  Raises:
    ValueError: If an argument is out of range.
  """
  if num_samples < 0 or num_blocks < 1 or per_block < 0:
    raise ValueError(
        "Need num_samples >= 0, num_blocks >= 1 and per_block >= 0, got"
        f" {num_samples}, {num_blocks} and {per_block}."
    )
  num_blocks = max(1, min(num_blocks, num_samples))
  bounds = [num_samples * k // num_blocks for k in range(num_blocks + 1)]
  picked = []
  for start, stop in zip(bounds[:-1], bounds[1:]):
    ranked = sorted(
        range(start, stop), key=functools.partial(_sample_rank, run_key)
    )
    picked.extend(sorted(ranked[:per_block]))
  return picked
