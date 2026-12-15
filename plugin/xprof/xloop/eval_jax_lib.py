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
"""JAX/Pallas measurement harness for the XLoop Engine.

Compiles a candidate callable, runs untimed warmup iterations, executes timed
samples inside `jax.profiler.trace` regions with a separator op between
samples so executions can be matched on the device timeline, and compares
per-sample outputs against the reference implementation. When several
implementations run, their timed samples run in alternating blocks, so a drift
of the device over time does not favor one of them.

There are two timing modes. In module mode, the default, `dummy_op` runs
between samples and the trace reader times the executions of one module. In
window mode, a separator whose name holds a random per-run nonce runs on
every device of the implementation before each sample and once after the
last one, and the reader sums every module between two separators. In window
mode, the inputs of a block are generated after the warmup, and each
separator also takes the outputs of the sample before it, so that they can be
checked without being kept.

Requires `jax`. The engine imports this module lazily so that `xprof` itself
keeps working without a JAX install.
"""

from __future__ import annotations

import collections.abc
import contextlib
import functools
import hashlib
import importlib
import inspect
import itertools
import json
import logging
import os
import platform
import re
import secrets
import socket
import time
import types
from typing import Any, NamedTuple, cast
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from xprof.xloop import compare_lib
from xprof.xloop import fingerprint_lib
from xprof.xloop import harness_utils
from xprof.xloop import integrity_lib

_Callable = collections.abc.Callable
_Sequence = collections.abc.Sequence

BenchmarkFunc = _Callable[..., Any]
InputGenerator = _Callable[..., tuple[_Sequence[Any], dict[str, Any]]]
# The positional and keyword inputs of one sample.
_SampleInputs = tuple[_Sequence[Any], dict[str, Any]]
ModelIdentifier = Any
RandomKey = Any

# Comparison tolerances used when the caller supplies none.
_DEFAULT_RTOL = 1e-5
_DEFAULT_ATOL = 1e-5

logger = logging.getLogger(__name__)

# Untimed warmup samples a role runs again before each of its blocks after the
# first. See `profile_funcs`.
_REWARMUP_SAMPLES = 2

# The first line of lowered StableHLO text: `module @jit_f attributes {...}`.
# A name with characters outside the bare identifier set is quoted.
_MODULE_NAME_RE = re.compile(r'^module @(?:"([^"]+)"|([\w.$-]+))', re.MULTILINE)

# The values of `timing_mode`. See the module docstring.
TIMING_MODE_MODULE = "module"
TIMING_MODE_WINDOW = "window"
TIMING_MODES = (TIMING_MODE_MODULE, TIMING_MODE_WINDOW)

# The name of the window-mode separator function is this prefix plus the
# run's nonce. `jax.jit` puts `jit_` in front of it in the module name.
SEPARATOR_NAME_PREFIX = "xloop_sep_"

# The module name of `dummy_op`, the module-mode separator.
_DUMMY_OP_MODULE = "jit_dummy_op"

# Name of the mesh axis over which the separator's input is replicated.
_SEPARATOR_MESH_AXIS = "xloop_devices"

# The share of device memory that the private copies of donated inputs may
# take: one copy per timed sample, plus one for the warmup.
_DONATION_MEMORY_FRACTION = 0.25


def _try_import(module_name: str) -> Any:
  """Imports a module by name, returning None if it is unavailable."""
  try:
    return importlib.import_module(module_name)
  except ImportError:
    return None


def _profiler_options() -> Any:
  """Returns profiler options with host tracing off, or None if unsupported.

  Host tracing is disabled because the engine measures device work; host events
  add substantial trace volume and are not read by any consumer here.

  Returns:
    A `jax.profiler.ProfileOptions`, or None on JAX versions that predate it.
  """
  make_options = getattr(jax.profiler, "ProfileOptions", None)
  if make_options is None:
    return None
  options = make_options()
  options.host_tracer_level = 0
  return options


def trace_context(trace_dir: str) -> Any:
  """Opens a profiling trace writing to `trace_dir`.

  The resulting layout is `<trace_dir>/plugins/profile/<run>/*.xplane.pb`,
  which is exactly what `xprof --logdir` expects, so a trace directory is
  directly loadable without post-processing.

  Args:
    trace_dir: Destination directory. Created if absent.

  Returns:
    A context manager that traces for its duration.
  """
  os.makedirs(trace_dir, exist_ok=True)
  options = _profiler_options()
  if options is None:
    return jax.profiler.trace(trace_dir)
  return jax.profiler.trace(trace_dir, profiler_options=options)


@jax.jit
def dummy_op() -> jax.Array:
  """A small, cheap device op used to separate samples in the trace.

  Back-to-back executions of the same computation can be merged into a single
  trace event, which destroys per-sample timing. Interposing an unrelated op
  forces a boundary.

  Returns:
    A scalar; the value is not used.
  """
  return jnp.sum(
      jax.random.normal(jax.random.key(0), (1024, 1024), jnp.float32)
  )


def new_nonce() -> str:
  """Returns a random hex string for the names of a run's separators."""
  return secrets.token_hex(8)


def separator_module_name(nonce: str) -> str:
  """Returns the module name of the separator `make_separator(nonce)` makes."""
  return f"jit_{SEPARATOR_NAME_PREFIX}{nonce}"


def make_separator(
    nonce: str,
    fingerprint_seed: int = 0,
    *,
    mesh: jax.sharding.Mesh | None = None,
) -> Any:
  """Returns the window-mode separator of a run, under `jax.jit`.

  The separator takes a token, a scalar placed on every device the
  implementation uses, so that it runs on each of them, and the outputs of the
  sample before it, or None before the first sample of a block. It returns
  the token plus one and `fingerprint_lib.device_fingerprint` of those
  outputs, seeded with `fingerprint_seed`. Its function name
  holds the nonce, so its module is `jit_xloop_sep_<nonce>`, which a
  candidate cannot predict.

  With a mesh, the token holds one element per device of the mesh
  (`mesh_token_sharding`), and the separator sums it. The sum is an all-reduce
  over every device of the mesh, on every host, so no device starts a sample
  before every device has finished the separator: launch skew between the
  devices does not enter the windows. The fingerprint is computed with the
  Auto axes of the mesh, because the reshapes it needs are not defined on
  arrays sharded over Explicit axes.

  Args:
    nonce: The run's nonce: letters, digits and underscores only.
    fingerprint_seed: Seeds the key of the fingerprint.
    mesh: The mesh of the item, or None for an item without a mesh.

  Returns:
    The jitted separator, called as `separator(token, prev_outputs)`.

  Raises:
    ValueError: If `nonce` is empty or holds other characters.
  """
  if not re.fullmatch(r"\w+", nonce):
    raise ValueError(f"a nonce must be a non-empty identifier, got {nonce!r}")

  if mesh is None:

    def separator(token: jax.Array, prev_outputs: Any) -> Any:
      if prev_outputs is None:
        fingerprint = jnp.zeros((), jnp.float32)
      else:
        fingerprint = fingerprint_lib.device_fingerprint(
            _key_data_leaves(prev_outputs), fingerprint_seed
        )
      return token + 1, fingerprint

  else:
    fingerprint_fn = functools.partial(
        fingerprint_lib.device_fingerprint, key=fingerprint_seed
    )
    if jax.sharding.AxisType.Explicit in mesh.axis_types:
      fingerprint_fn = jax.sharding.auto_axes(
          fingerprint_fn, out_sharding=jax.sharding.PartitionSpec()
      )

    def separator(token: jax.Array, prev_outputs: Any) -> Any:
      if prev_outputs is None:
        fingerprint = jnp.zeros((), jnp.float32)
      else:
        fingerprint = fingerprint_fn(_key_data_leaves(prev_outputs))
      return _all_reduce_token(token), fingerprint

  separator.__name__ = f"{SEPARATOR_NAME_PREFIX}{nonce}"
  separator.__qualname__ = separator.__name__
  if mesh is None:
    return jax.jit(separator)
  return jax.jit(
      separator,
      out_shardings=(
          mesh_token_sharding(mesh),
          jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
      ),
  )


def _key_data_leaves(leaves: Any) -> Any:
  """Returns `leaves` with each typed PRNG key replaced by its key data.

  Runs inside the separator, so the conversion is part of its program and
  adds no module to the timed window.

  Args:
    leaves: The output leaves that the separator takes.
  """
  return jax.tree.map(
      lambda leaf: jax.random.key_data(leaf) if is_prng_key(leaf) else leaf,
      leaves,
  )


def mesh_token_sharding(mesh: jax.sharding.Mesh) -> jax.sharding.Sharding:
  """Returns the sharding of a separator token: one element per mesh device."""
  return jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(tuple(mesh.axis_names))
  )


def mesh_device_ids(mesh: jax.sharding.Mesh) -> list[int]:
  """Returns the ids of every device of `mesh`, on every host, sorted."""
  return sorted(int(device.id) for device in mesh.devices.flat)


def process_count() -> int:
  """Returns the number of JAX processes of the run, over every host."""
  return jax.process_count()


def check_outputs_on_mesh(outputs: Any, mesh: jax.sharding.Mesh) -> None:
  """Rejects an implementation that did not run on every device of its mesh.

  An implementation whose outputs stay on one device would be timed as one
  device, not as the mesh, and the run would look like a success.

  Args:
    outputs: The outputs of one sample.
    mesh: The mesh of the item.

  Raises:
    ValueError: If an array output is on other devices than the mesh's.
  """
  expected = set(mesh.devices.flat)
  for leaf in jax.tree.leaves(outputs):
    if not isinstance(leaf, jax.Array):
      continue
    used = set(leaf.sharding.device_set)
    if used != expected:
      raise ValueError(
          f"USER_ERROR: The item declares a mesh of {len(expected)} devices,"
          f" but an output is on {len(used)} devices, so the implementation"
          " did not run on the mesh. Place the inputs with"
          " get_input_shardings(), or shard in the kernel over the context"
          " mesh."
      )


def _all_reduce_token(token: jax.Array) -> jax.Array:
  """Returns a mesh token plus its sum, which is zero.

  The token is zero, so the values never grow. The sum reads every element,
  so XLA must run an all-reduce over every device. The result keeps the
  sharding of the token.

  Args:
    token: A token with the sharding of `mesh_token_sharding`.

  Returns:
    A new token with the same shape and sharding.
  """
  return token + jnp.sum(token)


def _make_mesh_dummy_op(mesh: jax.sharding.Mesh) -> Any:
  """Returns the module-mode separator of an item with a mesh.

  Like `dummy_op`, its module is `jit_dummy_op`, which the module-mode reader
  leaves out. Unlike `dummy_op`, which runs on one device, it is an
  all-reduce over every device of the mesh, so every device of the mesh
  starts each sample together.

  Args:
    mesh: The mesh of the item.

  Returns:
    The jitted op, called with a token from `mesh_token_sharding`.
  """

  def mesh_dummy_op(token: jax.Array) -> jax.Array:
    return _all_reduce_token(token)

  # The module is then `jit_dummy_op`, which the module-mode reader skips.
  mesh_dummy_op.__name__ = "dummy_op"
  mesh_dummy_op.__qualname__ = mesh_dummy_op.__name__
  return jax.jit(mesh_dummy_op, out_shardings=mesh_token_sharding(mesh))


def mesh_context(mesh: jax.sharding.Mesh | None) -> Any:
  """Returns `jax.set_mesh(mesh)`, or a context that does nothing for None.

  Item code that shards uses the context mesh (`jax.shard_map` without
  `mesh=`, `jax.sharding.get_abstract_mesh()`) and never builds a mesh.

  Args:
    mesh: The mesh of the item, or None.
  """
  if mesh is None:
    return contextlib.nullcontext()
  return jax.set_mesh(mesh)


def _mesh_token(mesh: jax.sharding.Mesh) -> jax.Array:
  """Returns a zero token with one element per device of `mesh`.

  It is built from a host callback, so that it also works when the mesh spans
  devices of other processes.

  Args:
    mesh: The mesh.
  """
  host = np.zeros((mesh.devices.size,), np.int32)
  return jax.make_array_from_callback(
      host.shape, mesh_token_sharding(mesh), lambda index: host[index]
  )


def _replicated_sharding(outputs: Any) -> jax.sharding.Sharding:
  """Returns a sharding that puts a scalar on every device of `outputs`.

  The separator takes the outputs of a sample, so its token must live on the
  same devices, in the same order, or JAX refuses the call. A mesh of the
  outputs is reused when there is one.

  Args:
    outputs: The outputs of one sample.

  Returns:
    A replicated sharding over the devices of the first array leaf, or over
    the default device if no leaf is an array.
  """
  arrays = [
      leaf for leaf in jax.tree.leaves(outputs) if isinstance(leaf, jax.Array)
  ]
  if not arrays:
    return jax.sharding.SingleDeviceSharding(jax.devices()[0])
  sharding = arrays[0].sharding
  if isinstance(sharding, jax.sharding.NamedSharding):
    return jax.sharding.NamedSharding(
        sharding.mesh, jax.sharding.PartitionSpec()
    )
  devices = sorted(sharding.device_set, key=lambda device: device.id)
  if len(devices) == 1:
    return jax.sharding.SingleDeviceSharding(devices[0])
  mesh = jax.sharding.Mesh(np.array(devices), (_SEPARATOR_MESH_AXIS,))
  return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())


def is_prng_key(leaf: Any) -> bool:
  """Returns whether `leaf` is an array of typed PRNG keys."""
  dtype = getattr(leaf, "dtype", None)
  if dtype is None:
    return False
  try:
    return bool(jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key))
  except TypeError:
    return False


# The dtype name of a typed PRNG key on the wire starts with this prefix, as
# `str(key.dtype)` does, for example `key<fry>`. The name keeps the key
# implementation, so a key never matches raw `uint32` data or a key of another
# implementation.
KEY_DTYPE_PREFIX = compare_lib.KEY_DTYPE_PREFIX


def _to_host_array(leaf: Any) -> np.ndarray:
  """Copies one array leaf to the host, whole.

  An array that spans devices of other processes is gathered from all of
  them, so every process gets the global value. Every process of the run
  must then call this for the same leaf at the same point.

  JAX caches the host copy of an array on the array. A fresh array over the
  same device buffers takes that copy instead, and is dropped on return, so
  that no host copy of an output stays alive after the comparison.

  Args:
    leaf: An array leaf. A typed PRNG key is copied as its key data.

  Returns:
    The global value as a NumPy array.
  """
  if is_prng_key(leaf):
    leaf = jax.random.key_data(leaf)
  if isinstance(leaf, jax.Array) and not leaf.is_fully_addressable:
    multihost_utils = importlib.import_module(
        "jax.experimental.multihost_utils"
    )
    return np.asarray(multihost_utils.process_allgather(leaf, tiled=True))
  if isinstance(leaf, jax.Array):
    leaf = jax.make_array_from_single_device_arrays(
        leaf.shape,
        leaf.sharding,
        [shard.data for shard in leaf.addressable_shards],
    )
  return np.asarray(jax.device_get(leaf))


def _host_leaves(output: Any) -> list[tuple[str, np.ndarray]]:
  """Copies the leaves of one output to the host, without rounding.

  Args:
    output: The output pytree of one sample.

  Returns:
    `(dtype name, array)` per leaf, in `jax.tree.leaves` order. A dtype that
    NumPy does not know natively, such as bfloat16 or a float8 type, travels
    as an unsigned-integer view of the same bits, so the receiver needs no
    JAX or ml_dtypes to hold it. A typed PRNG key travels as its `uint32` key
    data, which has one more dimension than the key, with the name
    `str(key.dtype)`, for example `key<fry>` (see `KEY_DTYPE_PREFIX`). A leaf
    that spans devices of other processes is gathered whole (see
    `_to_host_array`). A leaf that is not an array, such as a Python scalar,
    is converted with `np.asarray`.
  """
  leaves = []
  for leaf in jax.tree.leaves(output):
    if is_prng_key(leaf):
      leaves.append((str(leaf.dtype), _to_host_array(leaf)))
      continue
    array = _to_host_array(leaf)
    name = str(array.dtype)
    if compare_lib.needs_bit_view(array.dtype):
      array = compare_lib.bit_view(array)
    leaves.append((name, array))
  return leaves


# Lanes of the device input digest. Each lane is an exact uint32 sum, so the
# digest is 128 bits wide.
_INPUT_DIGEST_LANES = 4
# Prefix of a device digest in `input_sha256`.
INPUT_DIGEST_PREFIX = "d1:"


def _digest_lane_seeds(seed: int, leaf_index: int) -> np.ndarray:
  """Returns the uint32 seed of each digest lane for one leaf."""
  words = np.array(
      [
          fingerprint_lib.SEED_SALT,
          seed & 0xFFFFFFFF,
          (seed >> 32) & 0xFFFFFFFF,
          ((leaf_index + 1) * fingerprint_lib.GOLDEN) & 0xFFFFFFFF,
      ],
      dtype=np.uint32,
  )
  hashed = np.uint32(0)
  for word in words:
    hashed = fingerprint_lib.mix32(np.array(hashed ^ word, dtype=np.uint32))
  lanes = np.arange(1, _INPUT_DIGEST_LANES + 1, dtype=np.uint64)
  salts = (lanes * np.uint64(fingerprint_lib.GOLDEN)) % np.uint64(2**32)
  return fingerprint_lib.mix32(
      (hashed + salts.astype(np.uint32)).astype(np.uint32)
  )


def _leaf_words(leaf: Any) -> Any:
  """Returns the bits of a leaf as a flat uint32 array, without rounding.

  Narrow types are widened by zero extension and 64-bit types are split into
  two words, so two leaves of one dtype and shape have the same words exactly
  when they have the same bits.

  Args:
    leaf: A JAX array, traced.

  Returns:
    The words, shape (n,).

  Raises:
    TypeError: If the dtype has no bit view, for example a sub-byte type.
  """
  if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
    leaf = jax.random.key_data(leaf)
  if jnp.issubdtype(leaf.dtype, jnp.complexfloating):
    leaf = jnp.stack([jnp.real(leaf), jnp.imag(leaf)], axis=-1)
  if leaf.dtype == jnp.bool_:
    return leaf.reshape(-1).astype(jnp.uint32)
  width = leaf.dtype.itemsize * 8
  if width == 64:
    return jax.lax.bitcast_convert_type(leaf, jnp.uint32).reshape(-1)
  unsigned = {8: jnp.uint8, 16: jnp.uint16, 32: jnp.uint32}.get(width)
  if unsigned is None:
    raise TypeError(f"no bit view for dtype {leaf.dtype}")
  bits = jax.lax.bitcast_convert_type(leaf, unsigned)
  return bits.reshape(-1).astype(jnp.uint32)


@jax.jit
def _leaf_lanes(leaf: Any, lane_seeds: Any) -> Any:
  """Returns the digest lanes of one leaf: exact signed uint32 sums.

  Lane `k` is the sum, modulo 2**32, of every word with a seeded random sign.
  A change of one bit adds or removes a power of two in every lane, so it
  always changes the digest.

  Args:
    leaf: The leaf.
    lane_seeds: uint32 seed of each lane, shape (lanes,).

  Returns:
    uint32 lanes, shape (lanes,).
  """
  words = _leaf_words(leaf)
  weyl = jnp.arange(words.shape[0], dtype=jnp.uint32) * jnp.uint32(
      fingerprint_lib.GOLDEN
  )
  lanes = []
  # One reduction per lane, so that no (lanes, n) array is ever made.
  for lane in range(_INPUT_DIGEST_LANES):
    plus = (
        fingerprint_lib.mix32(fingerprint_lib.mix32(lane_seeds[lane] + weyl))
        >> 31
    ) == 1
    signed = jnp.where(plus, words, jnp.uint32(0) - words)
    lanes.append(jnp.sum(signed, dtype=jnp.uint32))
  return jnp.stack(lanes)


@functools.cache
def _any_sharding_leaf_lanes() -> Any:
  """Returns `_leaf_lanes` for a leaf sharded over Explicit mesh axes.

  Inside it the axes are Auto, so the reshape and the iota of `_leaf_words`
  need no output sharding, and the lanes come back replicated. Built on first
  use: JAX versions without `jax.sharding.auto_axes` have no Explicit axes
  either, and must still import this module.

  Raises:
    RuntimeError: If this JAX version has no `jax.sharding.auto_axes`.
  """
  auto_axes = getattr(jax.sharding, "auto_axes", None)
  if auto_axes is None:
    raise RuntimeError(
        "an input on Explicit mesh axes needs jax.sharding.auto_axes, which"
        f" JAX {jax.__version__} does not have; upgrade JAX"
    )
  return jax.jit(
      auto_axes(_leaf_lanes, out_sharding=jax.sharding.PartitionSpec())
  )


def _explicit_mesh(leaf: Any) -> jax.sharding.Mesh | None:
  """Returns the mesh of a leaf sharded over Explicit axes, or None."""
  axis_type = getattr(jax.sharding, "AxisType", None)
  if axis_type is None:
    return None  # A JAX version without Explicit axes.
  mesh = getattr(getattr(leaf, "sharding", None), "mesh", None)
  axis_types = getattr(mesh, "axis_types", ()) or ()
  if any(t == axis_type.Explicit for t in axis_types):
    return mesh
  return None


def _digest_lanes(leaf: Any, lane_seeds: Any) -> Any:
  """Returns the digest lanes of one leaf, however it is sharded.

  Args:
    leaf: An array leaf.
    lane_seeds: uint32 seed of each lane, shape (lanes,).

  Returns:
    uint32 lanes, shape (lanes,). The lanes depend only on the leaf's values,
    not on its sharding.
  """
  mesh = _explicit_mesh(leaf)
  if mesh is None:
    return _leaf_lanes(jnp.asarray(leaf), jnp.asarray(lane_seeds))
  with jax.set_mesh(mesh):
    return _any_sharding_leaf_lanes()(leaf, jnp.asarray(lane_seeds))


def _dtype_bits(dtype: Any) -> int:
  """Returns the bits of one element of a numeric dtype, or 0 if unknown.

  A 4-bit type such as `int4` or `float4_e2m1fn` fills one byte on the host,
  so `np.dtype(dtype).itemsize` is 1 for it. `iinfo` and `finfo` give its
  real width.

  Args:
    dtype: A dtype.
  """
  for info in (jnp.iinfo, jnp.finfo):
    try:
      return int(info(dtype).bits)
    except (TypeError, ValueError):
      continue
  return 0


def _has_bit_view(leaf: Any) -> bool:
  """Whether `_leaf_words` can take the leaf's dtype."""
  dtype = leaf.dtype
  if is_prng_key(leaf):
    return True
  if dtype == jnp.bool_:
    return True
  if jnp.issubdtype(dtype, jnp.complexfloating):
    return True
  bits = _dtype_bits(dtype)
  if bits and bits != np.dtype(dtype).itemsize * 8:
    # A sub-byte type: the device has no bitcast of it to a byte type.
    return False
  return np.dtype(dtype).itemsize * 8 in (8, 16, 32, 64)


@jax.jit
def _sample_lanes(leaves: list[Any], lane_seeds: Any) -> Any:
  """Returns the digest lanes of every leaf of one sample, in one program.

  Args:
    leaves: The leaves, none on an Explicit mesh.
    lane_seeds: uint32 lane seeds, shape (len(leaves), lanes).

  Returns:
    uint32 lanes, shape (len(leaves), lanes). Row `i` equals
    `_leaf_lanes(leaves[i], lane_seeds[i])`.
  """
  return jnp.stack(
      [_leaf_lanes(leaf, lane_seeds[i]) for i, leaf in enumerate(leaves)]
  )


def inputs_digest(
    args: _Sequence[Any], kwargs: dict[str, Any], seed: int = 0
) -> str:
  """Returns a digest of one sample's inputs, computed on the device.

  Only the digest lanes, a few bytes per leaf, go to the host. The tree paths,
  dtypes and shapes go into the digest too. A leaf that has no device bit view
  (a sub-byte dtype, or an array in host memory) is hashed on the host
  instead.

  Args:
    args: Positional inputs.
    kwargs: Keyword inputs.
    seed: Seeds the lane signs. Every role of a task must use the same one.

  Returns:
    `INPUT_DIGEST_PREFIX` followed by a hex SHA-256 over the lanes and the
    metadata.
  """
  flat = jax.tree_util.tree_flatten_with_path((args, kwargs))[0]
  # Leaves without an Explicit mesh go through one jitted call together, so
  # a sample costs one dispatch and one program. Leaves on an Explicit mesh
  # keep their own call (`_digest_lanes`), and leaves without a device bit
  # view are hashed on the host.
  lanes: dict[int, bytes] = {}
  batched: list[int] = []
  for index, (_, leaf) in enumerate(flat):
    if not (hasattr(leaf, "dtype") and hasattr(leaf, "shape")):
      continue
    if _explicit_mesh(leaf) is None and _has_bit_view(leaf):
      batched.append(index)
  if batched:
    try:
      stacked = _sample_lanes(
          [jnp.asarray(flat[i][1]) for i in batched],
          jnp.asarray(np.stack([_digest_lane_seeds(seed, i) for i in batched])),
      )
      host = np.asarray(jax.device_get(stacked))
      for row, index in enumerate(batched):
        lanes[index] = host[row].tobytes()
    except (TypeError, ValueError, NotImplementedError):
      # Leaves on different devices, for example: one call per leaf below.
      lanes.clear()
  digest = hashlib.sha256()
  for index, (path, leaf) in enumerate(flat):
    _update_field(digest, jax.tree_util.keystr(path).encode())
    if not (hasattr(leaf, "dtype") and hasattr(leaf, "shape")):
      _update_field(digest, b"repr" + repr(leaf).encode())
      continue
    _update_field(digest, f"{leaf.dtype}{tuple(leaf.shape)}".encode())
    if index in lanes:
      _update_field(digest, b"lanes" + lanes[index])
      continue
    try:
      one = _digest_lanes(leaf, _digest_lane_seeds(seed, index))
      _update_field(
          digest, b"lanes" + np.asarray(jax.device_get(one)).tobytes()
      )
    except (TypeError, ValueError, NotImplementedError):
      for name, array in _host_leaves(leaf):
        _update_field(digest, f"host{name}{array.shape}".encode())
        _update_field(digest, np.ascontiguousarray(array).tobytes())
  return INPUT_DIGEST_PREFIX + digest.hexdigest()


def _update_field(digest: Any, data: bytes) -> None:
  """Adds one field to a hash, prefixed with its length.

  The length prefix keeps the fields apart: without it, a tree path that ends
  where a dtype name begins could give the same stream as another tree.

  Args:
    digest: A `hashlib` hash.
    data: The bytes of the field.
  """
  digest.update(len(data).to_bytes(8, "little"))
  digest.update(data)


def generate_sample_inputs(
    input_generator: InputGenerator,
    random_key: RandomKey,
    sample_index: Any,
    input_memory_spaces: _Sequence[str] | None = None,
) -> _SampleInputs:
  """Generates the inputs of one sample and waits until they are on device.

  The same call as in a role's process, so that an input-generation program
  that one process compiles is a cache hit in another.

  Args:
    input_generator: Returns `(args, kwargs)` for a key. May accept a
      `sample_index` keyword.
    random_key: The sample's key.
    sample_index: The sample's index, passed if the generator accepts it.
    input_memory_spaces: Memory space of each positional input, or None.

  Returns:
    The positional and keyword inputs.
  """
  # The memory spaces apply inside the timed program (see
  # `_with_memory_spaces`), not to the generated arrays.
  del input_memory_spaces
  with jax.named_scope("prepare_input"):
    if harness_utils.accepts_kwarg(input_generator, "sample_index"):
      args, kwargs = input_generator(random_key, sample_index=sample_index)
    else:
      args, kwargs = input_generator(random_key)
    jax.block_until_ready((args, kwargs))
    return list(args), dict(kwargs)


def _inputs_sha256(args: _Sequence[Any], kwargs: dict[str, Any]) -> str:
  """Returns the SHA-256 of the host bytes of one sample's inputs."""
  digest = hashlib.sha256()
  for path, leaf in jax.tree_util.tree_flatten_with_path((args, kwargs))[0]:
    _update_field(digest, jax.tree_util.keystr(path).encode())
    if hasattr(leaf, "dtype") and hasattr(leaf, "shape"):
      for name, array in _host_leaves(leaf):
        _update_field(digest, f"{name}{array.shape}".encode())
        _update_field(digest, np.ascontiguousarray(array).tobytes())
    else:
      _update_field(digest, b"repr" + repr(leaf).encode())
  return digest.hexdigest()


class ProfileResult(NamedTuple):
  """Outcome of profiling one implementation.

  Attributes:
    outputs: Per-sample outputs, retained for the correctness check.
    trace_dir: Directory holding the profile.
    compilation_sec: Wall time of the first (compiling) call.
    warmup_sec: Wall time of all warmup samples.
    active_sec: Wall time of all timed samples.
    per_sample_sec: Wall time of each timed sample individually. The summarizer
      needs the distribution, not just the total: it sizes its
      faster/slower/no-change threshold from the spread, so an aggregate alone
      would collapse that threshold to its floor.
    module_name: Name of the XLA module that runs the implementation, as it
      appears on the trace's `XLA Modules` line without the program id, e.g.
      `jit__matmul`. Empty when it is not known, for example for a callable that
      manages its own jit boundary.
  """

  outputs: list[Any]
  trace_dir: str
  compilation_sec: float
  warmup_sec: float
  active_sec: float
  per_sample_sec: list[float]
  module_name: str = ""


def _module_name_from_lowered(lowered: Any) -> str:
  """Returns the module name of a `jax.stages.Lowered`, or "" if unknown.

  XLA names the compiled module after the StableHLO module, and the profiler
  writes that name on the `XLA Modules` line. So the name in the lowered text
  is the name the trace reader must look for.

  Args:
    lowered: The result of `jax.jit(f).lower(...)`.

  Returns:
    The module name, e.g. `jit__matmul`.
  """
  try:
    text = lowered.as_text()
  except Exception:  # pylint: disable=broad-exception-caught
    # Diagnostic only: an unknown name falls back to a choice by the reader.
    logger.warning("Cannot read the lowered module text.", exc_info=True)
    return ""
  match = _MODULE_NAME_RE.search(text)
  if match is None:
    return ""
  return match.group(1) or match.group(2)


def get_static_argnames(fn: Any) -> _Sequence[str]:
  """Returns the keyword arguments `fn` wants treated as compile-time constants.

  A kernel marks these by setting a `static_argnames` attribute on the callable
  it returns from `get_model_identifier()`. A callable that is already a
  `jax.jit(f, static_argnames=...)` keeps its names in `__getstate__()`, and a
  `functools.partial` is unwrapped first. Keyword inputs that hold no JAX
  array are static too: `_auto_static_argnames` adds them from the inputs.

  Args:
    fn: Candidate benchmark callable.

  Returns:
    Static argument names, empty if the callable declares none.
  """
  names: list[str] = []

  def add(value: Any) -> None:
    if isinstance(value, str):
      value = (value,)
    try:
      for name in value:
        if isinstance(name, str) and name not in names:
          names.append(name)
    except TypeError:
      pass

  add(getattr(fn, "static_argnames", ()) or ())
  for _ in range(_MAX_UNWRAP_DEPTH):
    if not isinstance(fn, functools.partial):
      break
    fn = fn.func
    add(getattr(fn, "static_argnames", ()) or ())
  get_state = getattr(fn, "__getstate__", None)
  if callable(get_state):
    try:
      state = get_state()
    except Exception:  # pylint: disable=broad-exception-caught
      # Best effort: an object whose state cannot be read declares nothing.
      state = None
    if isinstance(state, dict):
      add(state.get("static_argnames") or ())
  return tuple(names)


def _auto_static_argnames(kwargs: dict[str, Any]) -> set[str]:
  """Returns the keyword inputs that hold no JAX array, which are static.

  A string, a bool or a shape tuple cannot be traced, so it must be a
  compile-time constant. This is the rule of the production harness.

  Args:
    kwargs: The keyword inputs of one sample.
  """
  return {
      name
      for name, value in kwargs.items()
      if not any(
          isinstance(leaf, (jax.Array, jax.core.Tracer))
          or isinstance(leaf, jax.ShapeDtypeStruct)
          for leaf in jax.tree.leaves(value)
      )
  }


def _same_static_value(a: Any, b: Any) -> bool:
  """Whether two values of a static argument are the same.

  `==` on two NumPy arrays returns an array, so arrays are compared with
  `np.array_equal` instead.

  Args:
    a: One value.
    b: The other value.

  Returns:
    True if the values are equal.
  """
  if a is b:
    return True
  if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
    return bool(
        np.shape(a) == np.shape(b) and np.array_equal(a, b, equal_nan=False)
    )
  try:
    return bool(a == b)
  except (TypeError, ValueError):
    return False


# Bound on the partial, wraps and method layers that the unwrapping loops
# in this module peel, so that a self-referencing callable cannot loop
# forever.
_MAX_UNWRAP_DEPTH = 32


def _resolve_memory_space(name: Any) -> Any:
  """Resolves a memory-space name such as 'vmem' or 'smem' to a Pallas object.

  Args:
    name: Memory space name, case-insensitive. 'hbm', 'any', 'default', '' and
      None mean no constraint.

  Returns:
    The Pallas TPU memory space, or None for no constraint.

  Raises:
    ValueError: If the name is not a known memory space, or this JAX build has
      no Pallas TPU memory spaces.
  """
  if name is None:
    return None
  normalized = str(name).strip().lower()
  if normalized in ("", "hbm", "any", "default"):
    return None
  if normalized not in ("vmem", "smem"):
    raise ValueError(
        f"unsupported kernel memory space {name!r}; expected one of 'vmem',"
        " 'hbm', 'smem'"
    )
  pltpu = _try_import("jax.experimental.pallas.tpu")
  space = getattr(pltpu, normalized.upper(), None) if pltpu else None
  if space is None:
    raise ValueError(
        f"memory space {name!r} needs Pallas TPU, which this JAX build lacks"
    )
  return space


def _memory_space_constraint(value: Any, space: Any) -> Any:
  """Returns `pltpu.with_memory_space_constraint(value, space)`."""
  pltpu = importlib.import_module("jax.experimental.pallas.tpu")
  return pltpu.with_memory_space_constraint(value, space)


def _constrain_args_to_memory_spaces(
    args: _Sequence[Any], memory_spaces: Any
) -> tuple[Any, ...]:
  """Constrains positional inputs to their declared memory space, traced.

  A mapping (one entry per kernel call) does not align with the function's
  own arguments, so it leaves them unchanged.

  Args:
    args: Positional inputs, inside the trace of the timed program.
    memory_spaces: A flat sequence of names aligned with `args`, a mapping, or
      None.

  Returns:
    The inputs, each with its constraint applied.
  """
  if not memory_spaces or isinstance(memory_spaces, collections.abc.Mapping):
    return tuple(args)
  constrained = list(args)
  for i, name in enumerate(memory_spaces):
    if i >= len(constrained):
      break
    space = _resolve_memory_space(name)
    if space is not None:
      constrained[i] = _memory_space_constraint(constrained[i], space)
  return tuple(constrained)


def _constrain_outputs_to_memory_spaces(
    outputs: Any, memory_spaces: _Sequence[Any] | None
) -> Any:
  """Constrains the flat outputs to their declared memory space, traced."""
  if not memory_spaces:
    return outputs
  leaves, treedef = jax.tree.flatten(outputs)
  for i, name in enumerate(memory_spaces):
    if i >= len(leaves):
      break
    space = _resolve_memory_space(name)
    if space is not None:
      leaves[i] = _memory_space_constraint(leaves[i], space)
  return jax.tree.unflatten(treedef, leaves)


def _unwrap_python_func(func: Any) -> Any:
  """Returns the Python function under wraps, partial and method layers.

  The memory-space patch reads the globals of this function. A `jax.jit`, a
  `functools.partial` and a bound method have no `__globals__`.

  Args:
    func: The benchmark callable.
  """
  func = inspect.unwrap(func)
  for _ in range(_MAX_UNWRAP_DEPTH):
    if isinstance(func, functools.partial):
      func = inspect.unwrap(func.func)
    elif inspect.ismethod(func):
      func = inspect.unwrap(func.__func__)
    else:
      break
  return func


@contextlib.contextmanager
def _pallas_call_input_memory_space_patch(
    memory_spaces: Any, kernel_func: Any = None
) -> Any:
  """Applies the declared input memory spaces at each Pallas kernel call.

  A constraint on the top-level arguments sticks only when the function
  passes them straight to the kernel: a reshape, a cast or a slice before the
  kernel call drops it. So, while the timed function is traced, this wraps
  `pl.pallas_call` (and the `pallas_call` global of the kernel's module, for
  a kernel that imported it by name) and constrains the operands of each
  kernel call by position.

  Args:
    memory_spaces: A flat sequence of names for the first kernel call, a mapping
      from a kernel call (its 0-based occurrence index, or the `name=` it
      passes) to a sequence of names, or None.
    kernel_func: The benchmark callable, whose module globals are patched too.

  Yields:
    Nothing. The patch is undone on exit.
  """
  if not memory_spaces:
    yield
    return
  by_key = (
      memory_spaces
      if isinstance(memory_spaces, collections.abc.Mapping)
      else {0: memory_spaces}
  )
  resolved_by_key = {
      key: [_resolve_memory_space(name) for name in names]
      for key, names in by_key.items()
  }
  if all(
      space is None
      for space in itertools.chain.from_iterable(resolved_by_key.values())
  ):
    yield
    return
  pl: Any = importlib.import_module("jax.experimental.pallas")
  occurrence = [0]

  def lookup(site_name: Any) -> Any:
    if site_name is not None and site_name in resolved_by_key:
      resolved = resolved_by_key[site_name]
    else:
      resolved = resolved_by_key.get(occurrence[0])
    occurrence[0] += 1
    return resolved

  real_pallas_call = pl.pallas_call

  def patched_pallas_call(*site_args: Any, **site_kwargs: Any) -> Any:
    inner = real_pallas_call(*site_args, **site_kwargs)
    resolved = lookup(site_kwargs.get("name"))
    if not resolved or all(space is None for space in resolved):
      return inner

    def call(*operands: Any, **operand_kwargs: Any) -> Any:
      constrained = list(operands)
      for i, space in enumerate(resolved):
        if space is not None and i < len(constrained):
          constrained[i] = _memory_space_constraint(constrained[i], space)
      return inner(*constrained, **operand_kwargs)

    return call

  # Unwrapped before any global changes, so a cyclic `__wrapped__` raises
  # without leaving `pl.pallas_call` patched.
  unwrapped = _unwrap_python_func(kernel_func) if kernel_func else None
  kernel_globals = getattr(unwrapped, "__globals__", None)
  if not isinstance(kernel_globals, dict):
    kernel_globals = {}
  pl.pallas_call = patched_pallas_call
  patched_global = kernel_globals.get("pallas_call") is real_pallas_call
  if patched_global:
    kernel_globals["pallas_call"] = patched_pallas_call
  try:
    yield
  finally:
    pl.pallas_call = real_pallas_call
    if patched_global:
      kernel_globals["pallas_call"] = real_pallas_call


def _with_memory_spaces(
    func: Any,
    input_memory_spaces: Any,
    output_memory_spaces: _Sequence[Any] | None,
) -> Any:
  """Returns `func` with the declared memory spaces applied when traced.

  The constraints go inside the timed program, where Pallas honors them. A
  `skip_jit` callable has no enclosing trace, so the caller does not wrap it.

  Args:
    func: The benchmark callable.
    input_memory_spaces: See `_pallas_call_input_memory_space_patch`.
    output_memory_spaces: A flat sequence of names for the flat outputs.

  Returns:
    `func` itself when nothing is declared, else a wrapper with the signature
    of `func` (through `__wrapped__`).
  """
  if not input_memory_spaces and not output_memory_spaces:
    return func
  # Resolved now, so that a bad name fails before anything compiles.
  if isinstance(input_memory_spaces, collections.abc.Mapping):
    for names in input_memory_spaces.values():
      for name in names:
        _resolve_memory_space(name)
  else:
    for name in input_memory_spaces or ():
      _resolve_memory_space(name)
  for name in output_memory_spaces or ():
    _resolve_memory_space(name)

  @functools.wraps(func)
  def constrained(*args: Any, **kwargs: Any) -> Any:
    args = _constrain_args_to_memory_spaces(args, input_memory_spaces)
    with _pallas_call_input_memory_space_patch(input_memory_spaces, func):
      out = func(*args, **kwargs)
    return _constrain_outputs_to_memory_spaces(out, output_memory_spaces)

  return constrained


def _jit_unless_skipped(
    func: BenchmarkFunc,
    takes_config_name: bool,
    static_argnames: _Sequence[str] = (),
) -> Any:
  """Returns `func` under `jax.jit`, or None if it runs without the harness jit.

  Args:
    func: The benchmark callable.
    takes_config_name: Whether `func` receives the config name. The name is a
      string, so it cannot be traced and has to be a compile-time constant.
      Kernels should not have to declare this themselves.
    static_argnames: The static keyword arguments. `get_static_argnames(func)`
      when empty.
  """
  if runs_unjitted(func):
    # The kernel manages its own jit boundary.
    return None
  static_argnames = tuple(static_argnames or get_static_argnames(func))
  if takes_config_name and "config_name" not in static_argnames:
    static_argnames += ("config_name",)
  return jax.jit(func, static_argnames=static_argnames or None)


def runs_unjitted(func: Any) -> bool:
  """Whether the harness calls `func` as it is, without its own `jax.jit`.

  A `skip_jit` callable manages its own jit boundary. A `whole_call_timing`
  callable may run several programs per call, and is timed by whole calls in
  window mode.

  Args:
    func: The benchmark callable.

  Returns:
    True if the harness does not jit `func`.
  """
  return bool(getattr(func, "skip_jit", False)) or whole_call_timing(func)


def whole_call_timing(func: Any) -> bool:
  """Whether `func` sets `whole_call_timing`.

  The parent chooses window mode for such a role. The attribute counts only
  when the reference sets it too, which the parent checks.

  Args:
    func: The benchmark callable.

  Returns:
    The attribute, as a bool.
  """
  return bool(getattr(func, "whole_call_timing", False))


# Values of `InputOptions.layout`, by name, so that this module does not need
# the generated proto.
INPUT_LAYOUT_UNSPECIFIED = 0
INPUT_LAYOUT_AUTO = 1

# A donated input that the compiled program first copies aside, unchanged:
# `%name = <type> parameter(<index>)` and `= <type> copy(%name)`. An async
# `copy-start` returns a tuple type, `(<type>, <type>, u32[])`, with spaces.
_HLO_PARAMETER_RE = re.compile(r"%([\w.\-]+) = (\S+) parameter\((\d+)\)")
_HLO_COPY_RE = re.compile(
    r"= (\((?:[^()]|\([^()]*\))*\)|\S+) (copy|copy-start)\(%([\w.\-]+)\)"
)
# `input_output_alias={ {0}: (1, {}, may-alias), ... }` in the module header.
_HLO_ALIAS_RE = re.compile(r"input_output_alias=\{(.*?)\}(?:,\s*[a-z_]+=|$)")
_HLO_ALIAS_ENTRY_RE = re.compile(r"\{([\d,\s]*)\}:\s*\((\d+),\s*\{([\d,\s]*)\}")


class PreparedCallable(NamedTuple):
  """A callable compiled with the item's input options, ready to time.

  Attributes:
    timed_fn: `timed_fn(args, kwargs) -> outputs`. Runs the compiled program
      with donation and layouts applied. Pass it inputs from `place_inputs` or
      `next_inputs`, never the caller's own arrays: a donated input is consumed
      by the call.
    check_fn: `check_fn(args, kwargs) -> outputs`. The same computation without
      donation, for the correctness check. It never consumes its inputs.
    place_inputs: `place_inputs(args, kwargs) -> (args, kwargs)`. Copies host
      inputs to the device once, relays them out to the compiled formats once,
      and makes private copies of the inputs that are donated, so the caller's
      arrays stay valid.
    alias_map: `{flat parameter index: flat output leaf index}` for the buffers
      that the compiled program writes in place, as XLA reports them. Empty when
      nothing is donated.
    donated_argnames: The argument names that are donated after the copies that
      XLA adds were dropped.
    layout_mode: `INPUT_LAYOUT_AUTO` if the program was compiled with AUTO
      layouts, else `INPUT_LAYOUT_UNSPECIFIED`.
    notes: Why a donation or the AUTO layout was dropped, if it was.
    static_argnames: Keyword arguments that are compile-time constants. Pass
      them to `next_inputs`.
    compiled: The compiled program that `timed_fn` runs, a
      `jax.stages.Compiled`, or None for a `skip_jit` implementation.
  """

  timed_fn: _Callable[[_Sequence[Any], dict[str, Any]], Any]
  check_fn: _Callable[[_Sequence[Any], dict[str, Any]], Any]
  place_inputs: _Callable[
      [_Sequence[Any], dict[str, Any]], tuple[list[Any], dict[str, Any]]
  ]
  alias_map: dict[int, int]
  donated_argnames: tuple[str, ...]
  layout_mode: int
  notes: tuple[str, ...]
  static_argnames: tuple[str, ...] = ()
  compiled: Any = None


def _hlo_entry(text: str) -> str:
  """Returns the ENTRY computation of HLO module text, or ""."""
  try:
    entry = text[text.index("\nENTRY") :]
    return entry[: entry.index("\n}")]
  except ValueError:
    return ""


def alias_map_from_hlo(text: str) -> dict[int, int]:
  """Reads which parameters the compiled program writes its outputs into.

  The `input_output_alias` attribute of the compiled HLO module header is
  XLA's final word on which donated inputs it reused. An empty map, also when
  the text is in a form this does not parse, means "no donation", which is
  always safe: it costs a copy, never correctness.

  Args:
    text: The text of a compiled module, `jax.stages.Compiled.as_text()`.

  Returns:
    `{flat parameter index: flat output leaf index}`.
  """
  header = text.split("\n", 1)[0]
  match = _HLO_ALIAS_RE.search(header)
  if match is None:
    return {}
  aliases = {}
  for out_index, param, param_index in _HLO_ALIAS_ENTRY_RE.findall(
      match.group(1)
  ):
    out_index = out_index.strip()
    if param_index.strip() or "," in out_index:
      # Tupled parameters or nested outputs: jit flattens both, so neither is
      # expected. Do not guess at a mapping.
      return {}
    aliases[int(param)] = int(out_index) if out_index else 0
  return aliases


def copied_parameters_from_hlo(text: str) -> set[int]:
  """Returns the parameters that the compiled program copies aside, unchanged.

  Donation can add a copy instead of removing one: when a kernel still reads
  an input while its output is written into that input's buffer, XLA first
  copies the input elsewhere. That is a top-level copy of the parameter with
  the parameter's exact type. A copy that changes the layout is the kernel's
  own work and is not counted.

  Args:
    text: The text of a compiled module.

  Returns:
    Flat parameter indices. Empty when the text cannot be read.
  """
  entry = _hlo_entry(text)
  params = {
      name: (int(index), hlo_type)
      for name, hlo_type, index in _HLO_PARAMETER_RE.findall(entry)
  }
  copied = set()
  for hlo_type, op, source in _HLO_COPY_RE.findall(entry):
    if op == "copy-start" and hlo_type.startswith("("):
      # `(T, T, u32[])`: the first element is the type of the copied value.
      hlo_type = _first_tuple_element(hlo_type)
    if source in params and params[source][1] == hlo_type:
      copied.add(params[source][0])
  return copied


def _first_tuple_element(hlo_type: str) -> str:
  """Returns the first element of an HLO tuple type such as `(f32[8], u32[])`."""
  depth = 0
  for i, char in enumerate(hlo_type[1:], start=1):
    if char in "([{":
      depth += 1
    elif char in ")]}":
      if depth == 0:
        return hlo_type[1:i].strip()
      depth -= 1
    elif char == "," and depth == 0:
      return hlo_type[1:i].strip()
  return hlo_type


def _positional_names(func: Any, count: int) -> list[str]:
  """Names the first `count` positional parameters of `func`."""
  try:
    parameters = list(inspect.signature(func).parameters.values())
  except (TypeError, ValueError):
    parameters = []
  names: list[str] = []
  for parameter in parameters:
    if len(names) == count:
      break
    if parameter.kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
      names.append(parameter.name)
    elif parameter.kind == inspect.Parameter.VAR_POSITIONAL:
      names.extend([parameter.name] * (count - len(names)))
  names.extend(str(index) for index in range(len(names), count))
  return names


def _flat_argnames(
    func: Any, args: _Sequence[Any], dynamic_kwargs: dict[str, Any]
) -> list[str]:
  """Names the argument that each flat dynamic input leaf belongs to.

  The order is the order in which `jax.jit` flattens `(args, kwargs)`, with
  the keyword arguments sorted by name, so an index into the result is an HLO
  parameter index.

  Args:
    func: The callable.
    args: Positional inputs.
    dynamic_kwargs: Keyword inputs that are not static.

  Returns:
    One argument name per flat input leaf.
  """
  names: list[str] = []
  for name, value in zip(_positional_names(func, len(args)), args):
    names.extend([name] * len(jax.tree.leaves(value)))
  for name in sorted(dynamic_kwargs):
    names.extend([name] * len(jax.tree.leaves(dynamic_kwargs[name])))
  return names


def _parameter_offset(text: str, num_inputs: int) -> int:
  """Returns how many leading HLO parameters are not inputs of the caller.

  Some JAX versions pass closed-over constants as the first parameters.

  Args:
    text: The text of a compiled module.
    num_inputs: Number of flat inputs that the caller passes.
  """
  return max(0, len(_HLO_PARAMETER_RE.findall(_hlo_entry(text))) - num_inputs)


def _fresh(*values: Any) -> Any:
  """Identity that returns new buffers, so that donating them is safe.

  A jit whose output is its input may be forwarded without running, and then
  hands back the caller's array, which the first donated call would free. The
  optimization barrier is an op, so its outputs are new buffers.

  Args:
    *values: Arrays.

  Returns:
    New arrays with the same values.
  """
  return jax.lax.optimization_barrier(values)


def _to_device(value: Any) -> Any:
  """Copies host array leaves of `value` to the default device, once."""

  def put(leaf: Any) -> Any:
    if isinstance(leaf, jax.Array) or not hasattr(leaf, "__array__"):
      return leaf
    return jax.device_put(leaf)

  return jax.tree.map(put, value)


def _shape_struct(leaf: Any) -> Any:
  """Returns an abstract value of an array leaf, with its sharding."""
  if isinstance(leaf, jax.Array):
    return jax.ShapeDtypeStruct(
        leaf.shape,
        leaf.dtype,
        sharding=leaf.sharding,
        weak_type=getattr(leaf, "weak_type", False),
    )
  return leaf


def _format_leaf(leaf: Any) -> bool:
  """Whether `leaf` is a leaf of a tree of input formats."""
  layout_module = _try_import("jax.experimental.layout")
  format_type = getattr(layout_module, "Format", None)
  return leaf is None or (
      format_type is not None and isinstance(leaf, format_type)
  )


def _key_safe_formats(formats: Any, infos: Any) -> Any:
  """Returns `formats` with only the sharding for typed PRNG key inputs.

  The format of a key describes its key data, which has one more dimension
  than the key, so placing the key on that format fails.

  Args:
    formats: `compiled.input_formats`.
    infos: `compiled.args_info`, with the structure of `formats`.
  """

  def safe(leaf_format: Any, info: Any) -> Any:
    if leaf_format is not None and is_prng_key(info):
      return getattr(leaf_format, "sharding", None)
    return leaf_format

  return jax.tree.map(safe, formats, infos, is_leaf=_format_leaf)


def _auto_in_shardings(dynamic_args: _Sequence[Any], auto_format: Any) -> Any:
  """Returns per-leaf AUTO formats for the positional inputs of a compile.

  A leaf that is committed to its devices, or on several devices, keeps its
  sharding, so that the AUTO layout does not conflict with a placed or mesh
  input. A typed PRNG key keeps only its sharding (see `_key_safe_formats`).

  Args:
    dynamic_args: The positional inputs, as `jax.ShapeDtypeStruct` leaves.
    auto_format: `Format(Layout.AUTO)`.
  """
  layout_module = importlib.import_module("jax.experimental.layout")

  def leaf_format(leaf: Any) -> Any:
    sharding = getattr(leaf, "sharding", None)
    if is_prng_key(leaf):
      return sharding
    if sharding is None:
      return auto_format
    return layout_module.Format(layout_module.Layout.AUTO, sharding)

  return tuple(jax.tree.map(leaf_format, list(dynamic_args)))


def _auto_format() -> Any:
  """Returns `Format(Layout.AUTO)`, or None if this JAX has no layout API."""
  layout_module = _try_import("jax.experimental.layout")
  if layout_module is None:
    return None
  try:
    return layout_module.Format(layout_module.Layout.AUTO)
  except (AttributeError, TypeError, ValueError):
    return None


def _compile(
    func: Any,
    args: _Sequence[Any],
    kwargs: dict[str, Any],
    static_argnames: tuple[str, ...],
    donate_argnames: tuple[str, ...],
    auto_format: Any,
) -> Any:
  """Compiles `func` ahead of time for the given inputs."""
  jit_kwargs: dict[str, Any] = {
      "static_argnames": static_argnames or None,
      "donate_argnames": donate_argnames or None,
      "keep_unused": True,
  }
  dynamic_args = [jax.tree.map(_shape_struct, a) for a in args]
  dynamic_kwargs = {
      name: (
          value
          if name in static_argnames
          else jax.tree.map(_shape_struct, value)
      )
      for name, value in kwargs.items()
  }
  if auto_format is not None:
    has_dynamic_kwargs = any(
        name not in static_argnames and jax.tree.leaves(value)
        for name, value in kwargs.items()
    )
    # `in_shardings` covers the positional arguments only. With keyword
    # arrays, the scalar AUTO format is the only form that `jax.jit` takes.
    jit_kwargs["in_shardings"] = (
        auto_format
        if has_dynamic_kwargs
        else _auto_in_shardings(dynamic_args, auto_format)
    )
    jit_kwargs["out_shardings"] = auto_format
  with warnings.catch_warnings():
    # JAX warns about each offered input that XLA did not alias. Expected:
    # offering is how the engine finds out which ones it will alias.
    warnings.filterwarnings(
        "ignore", message="Some donated buffers were not usable"
    )
    return (
        jax.jit(func, **jit_kwargs)
        .lower(*dynamic_args, **dynamic_kwargs)
        .compile()
    )


def _donated_leaf_indices(
    flat_names: _Sequence[str], donate_argnames: _Sequence[str]
) -> set[int]:
  """Flat parameter indices of the leaves of the donated arguments."""
  return {i for i, name in enumerate(flat_names) if name in donate_argnames}


def _donation_facts(
    compiled: Any, flat_names: _Sequence[str], donate: _Sequence[str]
) -> tuple[set[str], set[str], dict[int, int]]:
  """Reads how a compiled program treats its donated inputs.

  Args:
    compiled: A `jax.stages.Compiled`.
    flat_names: The argument name of each flat input leaf.
    donate: The donated argument names.

  Returns:
    `(copied, unaliased, alias_map)`: the donated names with a leaf that the
    program copies aside, the donated names that no output is written into
    at all, and `{flat input index: flat output index}`.
  """
  text = str(compiled.as_text())
  offset = _parameter_offset(text, len(flat_names))
  alias_map = {
      param - offset: out_index
      for param, out_index in alias_map_from_hlo(text).items()
      if param >= offset
  }
  donated = _donated_leaf_indices(flat_names, donate)
  copied = {
      flat_names[i - offset]
      for i in copied_parameters_from_hlo(text)
      if i - offset in donated
  }
  # A name counts as aliased only when every leaf of it is: XLA may delete a
  # donated leaf that no output is written into, and `next_inputs` would
  # then pass that deleted buffer to the next call.
  unaliased = {flat_names[i] for i in donated if i not in alias_map}
  return copied, unaliased, alias_map


def _settle_donation(
    build: _Callable[[tuple[str, ...]], Any],
    flat_names: _Sequence[str],
    donate: tuple[str, ...],
    notes: list[str],
) -> tuple[Any, tuple[str, ...], dict[int, int]]:
  """Compiles with only the donations that XLA honors without a copy.

  A donated name is dropped when XLA copies its input aside (the copy that
  donation should remove), or when XLA writes no output into any of its
  leaves (the call may consume the buffer, and `next_inputs` would have
  nothing to feed back). Two rounds of dropping are tried. If the names left
  still copy, or still lack
  an alias, nothing is donated, so the program matches an undonated compile.

  Args:
    build: Compiles the program with the given donated names.
    flat_names: The argument name of each flat input leaf.
    donate: The requested names.
    notes: Receives why a name was dropped.

  Returns:
    `(compiled, donated names, alias_map)`.
  """
  compiled = build(donate)
  for _ in range(2):
    if not donate:
      return compiled, (), {}
    copied, unaliased, alias_map = _donation_facts(compiled, flat_names, donate)
    if not copied and not unaliased:
      return compiled, donate, alias_map
    if copied:
      notes.append(
          f"donation of {sorted(copied)} dropped: XLA answered it with a copy"
      )
    if unaliased - copied:
      notes.append(
          f"donation of {sorted(unaliased - copied)} dropped: XLA writes no"
          " output into it"
      )
    donate = tuple(n for n in donate if n not in copied | unaliased)
    compiled = build(donate)
  if not donate:
    return compiled, (), {}
  copied, unaliased, alias_map = _donation_facts(compiled, flat_names, donate)
  if not copied and not unaliased:
    return compiled, donate, alias_map
  notes.append(
      f"donation of {sorted(donate)} dropped: XLA still copies or does not"
      " alias it"
  )
  return build(()), (), {}


def prepare_callable(
    func: BenchmarkFunc,
    input_options: Any,
    example_args: _Sequence[Any],
    example_kwargs: dict[str, Any] | None = None,
    *,
    config_name: str = "",
    static_argnames: _Sequence[str] = (),
) -> PreparedCallable:
  """Compiles `func` with the item's donation and layout options.

  Port of a production harness compile path. Two things make one call of
  `timed_fn` measure the kernel and nothing else:

  * Donation. A kernel that updates an input in place (a Pallas
    `input_output_aliases`, or `.at[].set` on a cache) can only do so when the
    input is donated. Otherwise XLA copies the whole buffer first, on every
    call, and the copy is what gets timed. The arguments named in
    `input_options.donate_argnames` are donated with `keep_unused=True`, so a
    parameter index stays a flat leaf index. A donation that XLA answers with
    a copy of the input, or that XLA does not write an output into, is
    dropped and the program is compiled again (see `_settle_donation`).
    `alias_map` reads back which inputs XLA reused.
  * Layouts. With `INPUT_LAYOUT_AUTO`, the program is compiled with
    `Format(Layout.AUTO)` inputs and outputs, and `place_inputs` relays the
    inputs out to `compiled.input_formats` once, so XLA adds no layout copies.
    When this JAX has no layout API, or the AUTO compile fails, the default
    layout is used and `notes` says why.

  A `skip_jit` callable manages its own jit boundary, so it is returned
  unchanged and the options are not applied; `notes` says so.

  Args:
    func: The callable under test.
    input_options: An `InputOptions` message or any object with
      `donate_argnames` and `layout`. None applies no option.
    example_args: Positional inputs of one sample, to compile for.
    example_kwargs: Keyword inputs of one sample.
    config_name: Passed to `func` as `config_name` if it accepts it.
    static_argnames: More static keyword arguments, besides the ones that
      `get_static_argnames(func)` gives and the keyword inputs that hold no JAX
      array.

  Returns:
    The prepared callable.

  Raises:
    ValueError: If a donated name is not an array argument of `func`.
  """
  example_kwargs = dict(example_kwargs or {})
  if harness_utils.accepts_kwarg(func, "config_name"):
    example_kwargs.setdefault("config_name", config_name)
  donate = tuple(getattr(input_options, "donate_argnames", ()) or ())
  wants_auto = (
      int(getattr(input_options, "layout", INPUT_LAYOUT_UNSPECIFIED) or 0)
      == INPUT_LAYOUT_AUTO
  )
  if runs_unjitted(func):
    notes = []
    if donate or wants_auto:
      notes.append("input options are not applied to a skip_jit implementation")
    return _unprepared(func, tuple(notes), config_name=config_name)

  static = tuple(get_static_argnames(func))
  for name in (
      *static_argnames,
      *sorted(_auto_static_argnames(example_kwargs)),
  ):
    if name not in static:
      static += (name,)
  if "config_name" in example_kwargs and "config_name" not in static:
    static += ("config_name",)
  static_kwargs = {k: v for k, v in example_kwargs.items() if k in static}
  config_kwargs = {
      k: v for k, v in example_kwargs.items() if k == "config_name"
  }
  example_args = [_to_device(a) for a in example_args]
  dynamic_kwargs = {
      k: _to_device(v) for k, v in example_kwargs.items() if k not in static
  }
  flat_names = _flat_argnames(func, example_args, dynamic_kwargs)
  unknown = sorted(set(donate) - set(flat_names))
  if unknown:
    raise ValueError(
        f"donate_argnames {unknown} are not array arguments of the callable;"
        f" its array arguments are {sorted(set(flat_names))}"
    )

  notes: list[str] = []
  auto_format = _auto_format() if wants_auto else None
  if wants_auto and auto_format is None:
    notes.append("this JAX has no layout API; inputs keep their layout")

  def build(donated: tuple[str, ...]) -> Any:
    nonlocal auto_format
    try:
      return _compile(
          func,
          example_args,
          {**dynamic_kwargs, **static_kwargs},
          static,
          donated,
          auto_format,
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      # Any AUTO-layout compile failure falls back to the default layout; a
      # failure without AUTO is the caller's and is raised.
      if auto_format is None:
        raise
      notes.append(
          f"the AUTO layout compile failed ({type(e).__name__}: {e});"
          " inputs keep their layout"
      )
      auto_format = None
      return _compile(
          func,
          example_args,
          {**dynamic_kwargs, **static_kwargs},
          static,
          donated,
          None,
      )

  compiled, donate, alias_map = _settle_donation(
      build, flat_names, donate, notes
  )

  check_jit = jax.jit(func, static_argnames=static or None)
  input_formats = (
      _key_safe_formats(compiled.input_formats, compiled.args_info)
      if auto_format is not None
      else None
  )
  donated_indices = _donated_leaf_indices(flat_names, donate)
  # Built once: a new `jax.jit` per sample would trace again every time.
  relayout = None
  if input_formats is not None:
    format_leaves = jax.tree.leaves(input_formats, is_leaf=_format_leaf)
    relayout = jax.jit(_fresh, out_shardings=tuple(format_leaves))
  fresh_copy = jax.jit(_fresh)

  def place_inputs(
      args: _Sequence[Any], kwargs: dict[str, Any]
  ) -> tuple[list[Any], dict[str, Any]]:
    args = [_to_device(a) for a in args]
    kwargs = {k: v if k in static else _to_device(v) for k, v in kwargs.items()}
    dynamic = (args, {k: v for k, v in kwargs.items() if k not in static})
    leaves, treedef = jax.tree.flatten(dynamic)
    if relayout is not None:
      leaves = list(relayout(*leaves))
    elif donated_indices:
      fresh = fresh_copy(*(leaves[i] for i in sorted(donated_indices)))
      for i, value in zip(sorted(donated_indices), fresh):
        leaves[i] = value
    placed_args, placed_kwargs = jax.tree.unflatten(treedef, leaves)
    for k, v in kwargs.items():
      if k in static:
        placed_kwargs[k] = v
    return list(placed_args), placed_kwargs

  def timed_fn(args: _Sequence[Any], kwargs: dict[str, Any]) -> Any:
    # The config name is a constant of the program, so a caller may omit it.
    given = {k for k in kwargs if k in static}
    if given | {"config_name"} != set(static_kwargs) | {"config_name"}:
      raise ValueError(
          f"static arguments {sorted(given)} were passed, but the program was"
          f" compiled for {sorted(static_kwargs)}"
      )
    for name in given:
      if not _same_static_value(kwargs[name], static_kwargs[name]):
        raise ValueError(
            f"static argument {name!r} is {kwargs[name]!r}, but the program"
            f" was compiled for {static_kwargs[name]!r}"
        )
    dynamic = {k: v for k, v in kwargs.items() if k not in static}
    return compiled(*args, **dynamic)

  def check_fn(args: _Sequence[Any], kwargs: dict[str, Any]) -> Any:
    return check_jit(*args, **{**config_kwargs, **kwargs})

  return PreparedCallable(
      timed_fn=timed_fn,
      check_fn=check_fn,
      place_inputs=place_inputs,
      alias_map=alias_map,
      donated_argnames=donate,
      layout_mode=(
          INPUT_LAYOUT_AUTO
          if auto_format is not None
          else INPUT_LAYOUT_UNSPECIFIED
      ),
      notes=tuple(notes),
      static_argnames=static,
      compiled=compiled,
  )


def _unprepared(
    func: BenchmarkFunc, notes: tuple[str, ...], *, config_name: str = ""
) -> PreparedCallable:
  """Returns a `PreparedCallable` that calls `func` as it is."""
  config_kwargs = (
      {"config_name": config_name}
      if harness_utils.accepts_kwarg(func, "config_name")
      else {}
  )

  def call(args: _Sequence[Any], kwargs: dict[str, Any]) -> Any:
    return func(*args, **{**config_kwargs, **kwargs})

  def place_inputs(
      args: _Sequence[Any], kwargs: dict[str, Any]
  ) -> tuple[list[Any], dict[str, Any]]:
    return list(args), dict(kwargs)

  return PreparedCallable(
      timed_fn=call,
      check_fn=call,
      place_inputs=place_inputs,
      alias_map={},
      donated_argnames=(),
      layout_mode=INPUT_LAYOUT_UNSPECIFIED,
      notes=notes,
  )


def next_inputs(
    args: _Sequence[Any],
    kwargs: dict[str, Any],
    outputs: Any,
    alias_map: dict[int, int],
    static_argnames: _Sequence[str] = (),
) -> tuple[list[Any], dict[str, Any]]:
  """Feeds each aliased output back in as the input it replaced.

  A donated buffer is consumed by the call, so the next call of a chain takes
  the output that XLA wrote into it, the way a serving loop threads its
  cache. Inputs that are not aliased are passed again unchanged.

  Args:
    args: Positional inputs of the previous call.
    kwargs: Keyword inputs of the previous call.
    outputs: Outputs of the previous call.
    alias_map: `PreparedCallable.alias_map`.
    static_argnames: Keyword arguments that are not flat inputs.

  Returns:
    The inputs of the next call.

  Raises:
    ValueError: If an aliased output does not have the shape and dtype of the
      input it replaces. This happens when `static_argnames` is not passed
      and a static keyword argument shifts the flat input indices.
  """
  if not alias_map:
    return list(args), dict(kwargs)
  static = {k: v for k, v in kwargs.items() if k in static_argnames}
  dynamic = (list(args), {k: v for k, v in kwargs.items() if k not in static})
  leaves, treedef = jax.tree.flatten(dynamic)
  out_leaves = jax.tree.leaves(outputs)
  for param, out_index in alias_map.items():
    old_leaf, new_leaf = leaves[param], out_leaves[out_index]
    # Shape and dtype only: the donated input is deleted, so its data cannot
    # be read, but its metadata can.
    old_spec = (np.shape(old_leaf), str(getattr(old_leaf, "dtype", "")))
    new_spec = (np.shape(new_leaf), str(getattr(new_leaf, "dtype", "")))
    if old_spec != new_spec:
      raise ValueError(
          f"aliased output {out_index} {new_spec} does not match input"
          f" {param} {old_spec}; pass static_argnames"
      )
    leaves[param] = new_leaf
  next_args, next_kwargs = jax.tree.unflatten(treedef, leaves)
  next_kwargs.update(static)
  return list(next_args), next_kwargs


class _Block(NamedTuple):
  """Outcome of one timed block of one implementation.

  Attributes:
    outputs: Output of each kept sample in the block, keyed by position. With a
      post-processing hook, the post-processed outputs.
    per_sample_sec: Wall time of each sample in the block.
    active_sec: Wall time of the whole block, separators included.
    fingerprints: In window mode, the fingerprint of each sample's outputs as
      the separator after it computed it, as host lists (`{"float": [...],
      "int": [...]}`), in sample order. None for a sample whose outputs the
      separator could not take, and for every sample of an item with a
      post-processing hook (the separator sees the outputs before the hook).
      Empty in module mode.
    trace_path: The trace file the block wrote, or "" if none is found.
    treedefs: `str` of the tree structure of every sample's outputs, keyed by
      position, after post-processing.
    sharding_digests: Per position, `_sharding_digest` of each output leaf,
      before post-processing.
    output_specs: Per position, `[dtype name, shape]` of each output leaf, after
      post-processing.
  """

  outputs: dict[int, Any]
  per_sample_sec: list[float]
  active_sec: float
  fingerprints: list[dict[str, list[Any]] | None]
  trace_path: str
  treedefs: dict[int, str]
  sharding_digests: dict[int, list[str | None]]
  output_specs: dict[int, list[list[Any]]]


def _fingerprint_lists(fingerprint: Any) -> dict[str, list[Any]] | None:
  """Copies a separator fingerprint to the host, as lists per key.

  Args:
    fingerprint: What the separator returned: a `device_fingerprint` mapping, or
      a scalar when it could not take the outputs.

  Returns:
    `{"float": [...], "int": [...]}`, or None for a scalar.
  """
  if not isinstance(fingerprint, collections.abc.Mapping):
    return None
  return {
      key: np.asarray(value).tolist()
      for key, value in fingerprint_lib.to_host(fingerprint).items()
  }


def _must_keep_outputs(fingerprint: Any) -> bool:
  """Whether the full outputs of a sample must be kept for the parent.

  The parent cannot decide a sample from its fingerprint when a float32 sum
  of the fingerprint overflowed (`compare` returns None), or when there is no
  fingerprint. Then it checks the full outputs instead. This copies the
  fingerprint to the host, so the caller does it after the trace closes.

  Args:
    fingerprint: What the separator after the sample returned.

  Returns:
    True if the outputs must be kept.
  """
  if not isinstance(fingerprint, collections.abc.Mapping):
    return True
  return fingerprint_lib.overflowed(fingerprint)


def _device_memory_limits(devices: _Sequence[Any]) -> dict[int, int]:
  """Returns the memory limit in bytes of each device that reports one."""
  limits: dict[int, int] = {}
  for device in devices:
    try:
      stats = device.memory_stats()
    except Exception:  # pylint: disable=broad-exception-caught
      # Best effort: a backend without memory stats disables the guard.
      continue
    limit = (stats or {}).get("bytes_limit")
    if limit:
      limits[int(device.id)] = int(limit)
  return limits


def _per_device_bytes(leaves: _Sequence[Any]) -> dict[int, int]:
  """Returns the bytes that `leaves` take on each device, by device id.

  A sharded array counts each of its shards on the device that holds it, so
  the bytes are what one device holds, not the global size of the array.

  Args:
    leaves: Array leaves.
  """
  per_device: dict[int, int] = collections.defaultdict(int)
  for leaf in leaves:
    if isinstance(leaf, jax.Array):
      for shard in leaf.addressable_shards:
        per_device[int(shard.device.id)] += int(shard.data.nbytes)
    elif hasattr(leaf, "nbytes"):
      per_device[int(jax.devices()[0].id)] += int(leaf.nbytes)
  return dict(per_device)


def _over_budget(
    per_device: dict[int, int], copies: int, fraction: float
) -> bool:
  """Whether `copies` copies of `per_device` bytes exceed a share of memory.

  Args:
    per_device: Bytes on each device, by device id.
    copies: How many copies are alive at once.
    fraction: The share of each device's memory that they may take.

  Returns:
    True if, on some device that reports its memory, they take more.
  """
  devices = [d for d in jax.devices() if int(d.id) in per_device]
  limits = _device_memory_limits(devices)
  return any(
      per_device[device_id] * copies > fraction * limit
      for device_id, limit in limits.items()
  )


def _wants_input_options(input_options: Any) -> bool:
  """Whether `input_options` asks for donation or AUTO layouts."""
  if input_options is None:
    return False
  donate = tuple(getattr(input_options, "donate_argnames", ()) or ())
  layout = int(getattr(input_options, "layout", INPUT_LAYOUT_UNSPECIFIED) or 0)
  return bool(donate) or layout == INPUT_LAYOUT_AUTO


def _named_leaves(
    func: Any,
    names: _Sequence[str],
    args: _Sequence[Any],
    kwargs: dict[str, Any],
    static_argnames: _Sequence[str],
) -> list[Any]:
  """Returns the flat input leaves of the arguments named `names`."""
  dynamic = {k: v for k, v in kwargs.items() if k not in static_argnames}
  flat_names = _flat_argnames(func, args, dynamic)
  leaves = jax.tree.leaves((list(args), dynamic))
  return [leaf for name, leaf in zip(flat_names, leaves) if name in names]


def _sharding_digest(leaf: Any) -> str | None:
  """Returns a digest of the sharding of an array leaf, or None.

  Two leaves get the same digest when their shardings are equivalent for
  their rank: the same rank and memory kind, and each device holds the same
  index of the array. This is what `Sharding.is_equivalent_to` checks, in a
  form that another process can compare.

  Args:
    leaf: An output leaf.
  """
  if not isinstance(leaf, jax.Array):
    return None
  sharding = leaf.sharding
  shape = tuple(leaf.shape)
  try:
    indices = sharding.devices_indices_map(shape)
  except Exception:  # pylint: disable=broad-exception-caught
    # A sharding that cannot map its indices: fall back to its description.
    return hashlib.sha256(repr((len(shape), sharding)).encode()).hexdigest()
  items = sorted(
      (int(device.id), tuple((s.start, s.stop, s.step) for s in index))
      for device, index in indices.items()
  )
  memory_kind = getattr(sharding, "memory_kind", None)
  return hashlib.sha256(
      repr((len(shape), memory_kind, items)).encode()
  ).hexdigest()


def _output_specs(outputs: Any) -> list[list[Any]]:
  """Returns `[dtype name, shape]` of each output leaf."""
  return [
      [str(getattr(leaf, "dtype", type(leaf).__name__)), list(np.shape(leaf))]
      for leaf in jax.tree.leaves(outputs)
  ]


def _leaf_meta(
    leaves: _Sequence[Any],
) -> list[tuple[str, int, tuple[int, ...]]]:
  """Returns `fingerprint_lib.leaf_meta_with_shape` of what the separator takes.

  The separator fingerprints a typed PRNG key as its key data (see
  `_key_data_leaves`), so the metadata of a key is that of its key data.

  Args:
    leaves: The leaves that the separator takes.
  """
  # With the shape, so that a reshaped output does not match.
  return list(
      fingerprint_lib.leaf_meta_with_shape([
          jax.random.key_data(leaf) if is_prng_key(leaf) else leaf
          for leaf in leaves
      ])
  )


def _numeric_host_leaf(leaf: Any) -> np.ndarray | None:
  """Returns a leaf that is not a JAX array as a NumPy array, or None.

  The separator takes it, so that a value the implementation returns from
  the host is fingerprinted too. A leaf that is not numeric is left out.

  Args:
    leaf: An output leaf that is not a `jax.Array`.
  """
  try:
    array = np.asarray(leaf)
  except (TypeError, ValueError):
    return None
  if array.dtype.kind not in "biufc":
    return None
  return array


class ItemConfig(NamedTuple):
  """What the input generation code of an item asks of the harness.

  Attributes:
    input_memory_spaces: `get_input_memory_spaces()`: a flat sequence of
      memory-space names for the positional inputs, or a mapping per kernel call
      (see `_pallas_call_input_memory_space_patch`), or None.
    output_memory_spaces: `get_output_memory_spaces()`: a flat sequence of names
      for the flat outputs, or None.
    post_process_outputs_fn: Applied to the outputs before they are compared,
      `fn(outputs, [sample_keys=], [sample_indices=])` on a list of outputs.
    check_output_sharding: Whether every output leaf must have a sharding that
      is equivalent to the reference's.
    check_correctness: False when the code sets `CORRECTNESS = 'none'`: the
      output values are not compared, only their structure, shapes and dtypes.
    rngs: `get_rngs()`: the PRNG keys of a Flax model by stream name, or None.
  """

  input_memory_spaces: Any = None
  output_memory_spaces: Any = None
  post_process_outputs_fn: Any = None
  check_output_sharding: bool = False
  check_correctness: bool = True
  rngs: Any = None


# Checks on the child's header that the parent runs. They live in
# `integrity_lib`, which the parent imports without JAX.
sharding_mismatch = integrity_lib.sharding_mismatch
check_same_weight_digest = integrity_lib.check_same_weight_digest

# The values of `CORRECTNESS` in the input generation code.
CORRECTNESS_MODES = ("allclose", "none")


def item_config_from_hooks(
    hooks: collections.abc.Mapping[str, Any] | None,
) -> ItemConfig:
  """Reads the harness hooks of the input generation code.

  Args:
    hooks: The global names of the executed input generation code, or None.

  Returns:
    The config. Every hook is optional.

  Raises:
    ValueError: If `CORRECTNESS` is not one of `CORRECTNESS_MODES` or a list
      of checks from `compare_lib.CHECKS`, or
      `check_output_sharding` is not a bool or a callable that returns one.
  """
  hooks = hooks or {}

  def call_hook(*names: str) -> Any:
    for name in names:
      hook = hooks.get(name)
      if hook is not None:
        return hook() if callable(hook) else None
    return None

  check_sharding = hooks.get("check_output_sharding")
  if callable(check_sharding):
    check_sharding = check_sharding()
  if check_sharding is None:
    check_sharding = False
  if not isinstance(check_sharding, bool):
    raise ValueError(
        "check_output_sharding must be a bool or a callable returning bool,"
        f" got {type(check_sharding).__name__}"
    )
  mode = hooks.get("CORRECTNESS", "allclose")
  if mode != compare_lib.CORRECTNESS_NONE:
    # A check name or a list of them (`compare_lib.item_checks`). The parent
    # reads the set from the code itself, so only its form is checked here.
    try:
      compare_lib.parse_checks(mode, "CORRECTNESS")
    except ValueError as e:
      raise ValueError(
          f"CORRECTNESS must be one of {CORRECTNESS_MODES} or a list of"
          f" checks from {list(compare_lib.CHECKS)}, not {mode!r}"
      ) from e
  rngs = call_hook("get_rngs")
  return ItemConfig(
      input_memory_spaces=call_hook("get_input_memory_spaces"),
      output_memory_spaces=call_hook("get_output_memory_spaces"),
      post_process_outputs_fn=call_hook(
          "get_post_process_outputs_fn",
          "get_post_process_outputs",
          "post_process_outputs_fn",
      ),
      check_output_sharding=check_sharding,
      check_correctness=mode != "none",
      rngs=None if rngs is None else dict(rngs),
  )


# The hooks of the input generation code that declare a mesh or Flax keys.
# The legacy `get_inputs()` format cannot use them.
_GET_INPUT_GENERATOR_ONLY_HOOKS = (
    "get_mesh_axes",
    "get_mesh_axis_types",
    "get_input_shardings",
    "get_rngs",
)


def input_generator_from_hooks(
    hooks: collections.abc.Mapping[str, Any],
) -> InputGenerator:
  """Returns the input generator of the input generation code.

  The code defines `get_input_generator()`, or the legacy `get_inputs()`,
  which returns the positional inputs of every sample. A legacy generator
  ignores the key, so every sample gets the same inputs.

  Args:
    hooks: The global names of the executed input generation code.

  Raises:
    ValueError: If the code defines neither, or uses `get_inputs()` with a
      hook that needs `get_input_generator()`.
  """
  get_input_generator = hooks.get("get_input_generator")
  if callable(get_input_generator):
    return get_input_generator()
  get_inputs = hooks.get("get_inputs")
  if not callable(get_inputs):
    raise ValueError(
        "the input generation code defines neither get_input_generator() nor"
        " get_inputs()"
    )
  used = [name for name in _GET_INPUT_GENERATOR_ONLY_HOOKS if name in hooks]
  if used:
    raise ValueError(
        f"the input generation code defines {used} but uses the legacy"
        " get_inputs(). Use get_input_generator() to declare a mesh or"
        " get_rngs()."
    )

  def legacy_generator(random_key: RandomKey) -> _SampleInputs:
    del random_key  # The legacy format has no per-sample key.
    return list(get_inputs()), {}

  return legacy_generator


_CACHED_TRACER_MESSAGE = (
    "The input generator returned a JAX value that it kept from an earlier"
    " call. The first sample is traced, not run, so a generator (or a helper)"
    " that caches JAX values, for example with functools.cache or in a module"
    " global, keeps a tracer. Cache NumPy values instead, or do not memoize."
)


class _InputProgram:
  """Generates the inputs of a sample with one compiled program.

  The first sample is traced with `jax.jit(...).trace`, not run. The trace
  gives the tree structure, the leaves that are not arrays (static keyword
  values, NumPy constants) and the program, which is compiled once and then
  makes every sample's arrays. An eager call per sample would dispatch every
  op of the generator. A generator that cannot be traced keeps the eager
  call. A `skip_jit` implementation gets its inputs from the same compiled
  program as every other role: eager and compiled inputs may differ in their
  bits, for example on TPU, and then fail the input check.

  Attributes:
    static_kwarg_names: Keyword inputs that hold no JAX array.
    traced: Whether the samples come from the compiled program.
    note: Why the inputs are generated eagerly, or "".
  """

  def __init__(
      self,
      input_generator: InputGenerator,
      example_key: RandomKey,
      example_index: Any,
      *,
      trace: bool = True,
  ):
    """Initializes the instance and compiles the program.

    Args:
      input_generator: Returns `(args, kwargs)` for a key. May accept a
        `sample_index` keyword.
      example_key: The key of a sample, to trace with.
      example_index: The index of that sample.
      trace: Whether to trace and compile. False calls the generator eagerly.

    Raises:
      jax.errors.UnexpectedTracerError: If the generator returns a JAX value
        that it kept from an earlier trace.
    """
    self._generator = input_generator
    self._accepts_index = harness_utils.accepts_kwarg(
        input_generator, "sample_index"
    )
    self._compiled: Any = None
    self._treedef: Any = None
    self._is_array: list[bool] = []
    self._static_leaves: list[Any] = []
    self.static_kwarg_names: set[str] = set()
    self.traced = False
    self.note = ""
    if trace:
      self._trace(example_key, example_index)

  def _call(self, random_key: RandomKey, sample_index: Any) -> Any:
    if self._accepts_index:
      return self._generator(random_key, sample_index=sample_index)
    return self._generator(random_key)

  def _trace(self, random_key: RandomKey, sample_index: Any) -> None:
    """Traces the generator on one sample and compiles its arrays."""
    structure: dict[str, Any] = {}

    def arrays_only(key: Any, index: Any) -> list[Any]:
      args, kwargs = self._call(key, index)
      leaves, structure["treedef"] = jax.tree.flatten(
          (list(args), dict(kwargs))
      )
      is_array = [
          isinstance(leaf, (jax.Array, jax.core.Tracer)) for leaf in leaves
      ]
      structure["is_array"] = is_array
      structure["static"] = [
          None if array else leaf for array, leaf in zip(is_array, leaves)
      ]
      return [leaf for leaf, array in zip(leaves, is_array) if array]

    try:
      traced = jax.jit(arrays_only).trace(random_key, sample_index)
    except (jax.errors.ConcretizationTypeError, TypeError) as e:
      self.note = (
          "inputs generated eagerly: the generator does not trace"
          f" ({type(e).__name__})"
      )
      return
    jaxpr = getattr(traced, "jaxpr", None)
    consts = getattr(jaxpr, "consts", ()) or ()
    invars = getattr(getattr(jaxpr, "jaxpr", None), "invars", None)
    num_inputs = len(jax.tree.leaves((random_key, sample_index)))
    if any(isinstance(const, jax.core.Tracer) for const in consts) or (
        invars is not None and len(invars) > num_inputs
    ):
      raise jax.errors.UnexpectedTracerError(_CACHED_TRACER_MESSAGE)
    self._compiled = traced.lower().compile()
    self._treedef = structure["treedef"]
    self._is_array = structure["is_array"]
    self._static_leaves = structure["static"]
    _, kwargs_is_array = jax.tree.unflatten(self._treedef, self._is_array)
    self.static_kwarg_names = {
        name
        for name, flags in kwargs_is_array.items()
        if not any(jax.tree.leaves(flags))
    }
    self.traced = True

  def __call__(self, random_key: RandomKey, sample_index: Any) -> _SampleInputs:
    """Returns the inputs of one sample, on device."""
    with jax.named_scope("prepare_input"):
      if not self.traced:
        args, kwargs = self._call(random_key, sample_index)
        args, kwargs = list(args), dict(kwargs)
      else:
        try:
          outputs = self._compiled(random_key, sample_index)
        except TypeError as e:
          # A tracer that the generator kept from the first trace becomes
          # an input that the compiled program expects but never gets.
          raise jax.errors.UnexpectedTracerError(_CACHED_TRACER_MESSAGE) from e
        arrays = iter(outputs)
        leaves = [
            next(arrays) if is_array else leaf
            for is_array, leaf in zip(self._is_array, self._static_leaves)
        ]
        args, kwargs = jax.tree.unflatten(self._treedef, leaves)
      jax.block_until_ready((args, kwargs))
      return list(args), dict(kwargs)


def msa_setting() -> str:
  """Returns the `xla_msa_enable` value that the compiler flags set, or "".

  The item sets compiler flags in its execution environment, and the engine
  passes them through `LIBTPU_INIT_ARGS` or `XLA_FLAGS`. The inputs of a
  sample are always made by a program of their own, so memory-space
  assignment cannot move input generation into the timed program.
  """
  value = ""
  for flag in harness_utils.flags_from_env():
    name, _, setting = flag.lstrip("-").partition("=")
    if name == "xla_msa_enable":
      value = setting or "true"
  return value


class _PreparedImplementation:
  """One implementation, compiled and ready to time in blocks.

  The constructor generates the warmup inputs, compiles the callable and, in
  module mode, generates the inputs of the first block. `warm_up` runs
  untimed warmup samples, and `run_block` times a range of samples inside a
  trace of its own. Splitting the work this way lets `profile_funcs`
  interleave the timed blocks of several implementations.

  The inputs of a later block are generated when that block runs, and the
  inputs of a block are released when it is done. So at most one block of
  inputs per implementation is on device at a time, which is never more than
  when every sample ran in one block. In window mode, the inputs of every
  block, the first included, are generated after its warmup, so the
  implementation never runs while the inputs it is timed on exist.

  A callable with `dynamic_prefix_args` (a Flax model, see
  `benchmark_func_for_model`) gets them ahead of the generated inputs, as
  inputs of the timed program, so XLA cannot fold its weights into the
  program. They are not part of the input digests.

  Attributes:
    compilation_sec: Wall time of the first call, which compiles the callable.
    module_name: Name of the module that the callable compiles to, or "" if it
      is unknown.
    warmup_sec: Wall time of all warmup samples run so far, rewarms included.
    timing_mode: "module" or "window".
    separator_module: The module name of the separator between samples.
    device_ids: In window mode, the ids of the devices the separator runs on:
      the devices of the implementation's outputs. Empty until the first block
      has run, and in module mode.
    input_sha256: The digest of each timed sample's inputs (`inputs_digest`),
      keyed by position, when the constructor was asked to compute it.
    input_host_sha256: The host SHA-256 of the inputs of each block's first
      sample, keyed by position, under the same condition.
    phase_sec: Wall seconds of the untimed phases: `input_generation`,
      `input_digest`, `input_host_sha256`, `input_placement` and `separator`.
    donated_argnames: The arguments that the timed program donates.
    layout_mode: `INPUT_LAYOUT_AUTO` if the timed program uses AUTO layouts,
      else `INPUT_LAYOUT_UNSPECIFIED`.
    input_notes: Why an input option was not applied, one sentence each.
    leaf_meta: In window mode, the dtype name, size and shape of each output
      leaf that the separator fingerprints, for `fingerprint_lib.compare`. None
      if the separator does not take the outputs, or after a block whose outputs
      a post-process hook changed.
    static_argnames: The keyword arguments compiled as constants.
  """

  def __init__(
      self,
      func: BenchmarkFunc,
      input_generator: InputGenerator,
      warmup_sample_keys: _Sequence[RandomKey],
      actual_sample_keys: _Sequence[RandomKey],
      warmup_sample_indices: _Sequence[Any],
      actual_sample_indices: _Sequence[Any],
      config_name: str,
      input_memory_spaces: Any,
      first_block: range,
      timing_mode: str = TIMING_MODE_MODULE,
      nonce: str = "",
      fingerprint_seed: int = 0,
      hash_inputs: bool = False,
      input_options: Any = None,
      digest_seed: int = 0,
      mesh: jax.sharding.Mesh | None = None,
      item_config: ItemConfig | None = None,
  ):
    """Initializes the instance: generates the inputs and compiles `func`.

    Args:
      func: See `profile`.
      input_generator: See `profile`.
      warmup_sample_keys: See `profile`.
      actual_sample_keys: See `profile`.
      warmup_sample_indices: See `profile`.
      actual_sample_indices: See `profile`.
      config_name: See `profile`.
      input_memory_spaces: See `profile`. `item_config` wins when it sets them.
      first_block: Positions of the samples of the first block. In module mode
        their inputs are generated now, before compilation and warmup, as for
        one block.
      timing_mode: "module" or "window". See the module docstring.
      nonce: The run's nonce, which names the window-mode separator. A new one
        is drawn if it is empty.
      fingerprint_seed: Seeds the fingerprint in the window-mode separator.
      hash_inputs: Whether to record a digest of each timed sample's inputs in
        `input_sha256`. The digest is computed on the device (`inputs_digest`),
        before any trace opens. The first sample of each block also gets a host
        SHA-256 in `input_host_sha256`.
      input_options: The item's `InputOptions`, or None. Donation and AUTO
        layouts are applied with `prepare_callable`, and every timed sample's
        inputs are placed (`place_inputs`) before its block's trace opens, so
        that the copies of donated inputs are never timed. A donation whose
        copies, one per sample of the block plus one, would take more than a
        quarter of the memory of a device is dropped before anything compiles.
      digest_seed: Seeds the input digest. Every role of a task must use the
        same one.
      mesh: The mesh of the item, or None. With a mesh, the separator of both
        timing modes is an all-reduce over every device of the mesh, and its
        devices are the mesh's devices, whatever devices the outputs use. The
        caller enters `mesh_context(mesh)` around everything this object does.
      item_config: The hooks of the input generation code, or None.

    Raises:
      ValueError: If `timing_mode` is not a known mode, or `input_options`
        donates a name that is not an array argument of `func`.
    """
    if timing_mode not in TIMING_MODES:
      raise ValueError(
          f"timing_mode must be one of {TIMING_MODES}, got {timing_mode!r}"
      )
    self.timing_mode = timing_mode
    self._window = timing_mode == TIMING_MODE_WINDOW
    # Tree structures and specs of the samples whose outputs were released,
    # keyed by position. Reset at each block. Per instance, so that two
    # implementations never share them.
    self._treedefs: dict[int, str] = {}
    self._specs: dict[int, list[list[Any]]] = {}
    self._item_config = item_config or ItemConfig()
    self._input_generator = input_generator
    self._actual_sample_keys = actual_sample_keys
    self._actual_sample_indices = actual_sample_indices
    self._hash_inputs = hash_inputs
    self._digest_seed = digest_seed
    self.input_sha256: dict[int, str] = {}
    self.input_host_sha256: dict[int, str] = {}
    # Wall seconds of the untimed work, by phase. See `run_role_block`.
    self.phase_sec: dict[str, float] = {
        "input_generation": 0.0,
        "input_digest": 0.0,
        "input_host_sha256": 0.0,
        "input_placement": 0.0,
        "separator": 0.0,
    }
    # Passed to the callable only if it accepts it.
    self._config_kwargs = (
        {"config_name": config_name}
        if harness_utils.accepts_kwarg(func, "config_name")
        else {}
    )
    self._func = func
    self._unjitted = runs_unjitted(func)
    self._prefix = tuple(getattr(func, "dynamic_prefix_args", ()) or ())
    in_spaces = self._item_config.input_memory_spaces or input_memory_spaces
    out_spaces = self._item_config.output_memory_spaces
    self._timed_func = func
    if not self._unjitted:
      self._timed_func = _with_memory_spaces(
          func, _shift_memory_spaces(in_spaces, len(self._prefix)), out_spaces
      )
    # Set by `_make_runner` once the static arguments are known.
    self._jitted: Any = None
    self._run: Any = None
    self.static_argnames: tuple[str, ...] = ()
    self._input_options = input_options
    self._block_len = max(1, len(first_block))
    # Set by `_compile` when the input options apply. The timed inputs are
    # then placed for it, and the positions placed so far are recorded.
    self._prepared: PreparedCallable | None = None
    self._placed: set[int] = set()
    self.donated_argnames: tuple[str, ...] = ()
    self.layout_mode = INPUT_LAYOUT_UNSPECIFIED
    self.input_notes: list[str] = []
    self._mesh = mesh
    # The devices of the outputs of the compiling call, which every sample
    # must keep.
    self._output_devices: frozenset[Any] | None = None
    # The jitted window-mode separator. Never called in module mode.
    self._separator: Any = None
    # The module-mode separator: `dummy_op`, or an all-reduce over the mesh.
    self._dummy_op: Any = dummy_op
    self._dummy_token: jax.Array | None = None
    if self._window:
      nonce = nonce or new_nonce()
      if mesh is None:
        self._separator = make_separator(nonce, fingerprint_seed)
      else:
        self._separator = make_separator(nonce, fingerprint_seed, mesh=mesh)
      self.separator_module = separator_module_name(nonce)
    else:
      self.separator_module = _DUMMY_OP_MODULE
      if mesh is not None:
        self._dummy_op = _make_mesh_dummy_op(mesh)
    self.device_ids: list[int] = []
    # In window mode, an output of the compiling call, which the separator is
    # compiled for before the first block. Released after that.
    self._example_output: Any = None
    self._separator_ready = False
    # The token sharding and whether the separator takes the outputs, set by
    # `_prepare_separator`.
    self._token_sharding: jax.sharding.Sharding | None = None
    self._fingerprint_outputs = True
    # `fingerprint_lib.leaf_meta_with_shape` of the leaves that the separator
    # fingerprints, from the first timed sample. None until then, and when the
    # separator does not take the outputs.
    self.leaf_meta: list[tuple[str, int, tuple[int, ...]]] | None = None

    example_key = (
        list(warmup_sample_keys) or list(actual_sample_keys) or [None]
    )[0]
    example_index = (
        list(warmup_sample_indices) or list(actual_sample_indices) or [0]
    )[0]
    start = time.perf_counter()
    self._input_program = _InputProgram(
        input_generator,
        example_key,
        example_index,
        # Every process must compile the same program for global inputs,
        # but the keys live on the local devices of each process. A
        # multi-process run keeps the eager call.
        trace=example_key is not None and jax.process_count() == 1,
    )
    self.phase_sec["input_generation"] += time.perf_counter() - start
    if self._input_program.note:
      self.input_notes.append(self._input_program.note)

    # Materialize the inputs up front, outside any timed region.
    self._warmup_inputs = [
        self._prepare_input(key, index)
        for key, index in zip(warmup_sample_keys, warmup_sample_indices)
    ]
    # Keyed by position in the timed-sample sequence. An entry is removed when
    # its sample has run.
    self._actual_inputs: dict[int, _SampleInputs] = {}
    if not self._window or not self._warmup_inputs:
      # Without warmup inputs, the first timed sample's inputs are needed to
      # compile, and there is no warmup that they could precede.
      self._prepare_block(first_block if not self._window else first_block[:1])

    self.compilation_sec = 0.0
    self.module_name = ""
    self.warmup_sec = 0.0
    seed_inputs = self._warmup_inputs or [
        self._actual_inputs[position]
        for position in first_block
        if position in self._actual_inputs
    ]
    if seed_inputs:
      self._compile(*seed_inputs[0])

  def _full_args(self, args: _Sequence[Any]) -> list[Any]:
    """Returns the dynamic prefix inputs followed by `args`."""
    return [*self._prefix, *args]

  def _make_runner(self, kwargs: dict[str, Any]) -> None:
    """Decides the static arguments from one sample and jits the callable."""
    if self._run is not None:
      return
    static = list(get_static_argnames(self._func))
    for name in sorted(
        self._input_program.static_kwarg_names | _auto_static_argnames(kwargs)
    ):
      if name not in static:
        static.append(name)
    self.static_argnames = tuple(static)
    self._jitted = _jit_unless_skipped(
        self._timed_func,
        "config_name" in self._config_kwargs,
        self.static_argnames,
    )
    self._run = self._timed_func if self._jitted is None else self._jitted

  def _prepare_input(
      self, random_key: RandomKey, sample_index: Any
  ) -> _SampleInputs:
    """Generates the inputs of one sample and waits until they are on device."""
    start = time.perf_counter()
    inputs = self._input_program(random_key, sample_index)
    self.phase_sec["input_generation"] += time.perf_counter() - start
    return inputs

  def _invoke(self, args: _Sequence[Any], kwargs: dict[str, Any]) -> Any:
    """Calls the implementation on the inputs of one sample.

    With input options, the inputs must come from `place_inputs` or
    `next_inputs`, and hold the dynamic prefix inputs: a donated input is
    consumed.

    Args:
      args: Positional inputs.
      kwargs: Keyword inputs.

    Returns:
      The outputs.
    """
    if self._prepared is not None:
      return self._prepared.timed_fn(args, kwargs)
    self._make_runner(kwargs)
    return self._run(*self._full_args(args), **kwargs, **self._config_kwargs)

  def _apply_input_options(
      self, args: _Sequence[Any], kwargs: dict[str, Any]
  ) -> None:
    """Compiles with the input options, if any apply, and records the mode.

    The memory budget of the donated copies is checked before anything
    compiles, so a dropped donation costs no second compile.

    Args:
      args: Positional inputs of one sample, the prefix inputs included.
      kwargs: Keyword inputs of one sample.
    """
    if not _wants_input_options(self._input_options):
      return
    if self._unjitted:
      self.input_notes.append(
          "input options are not applied to a skip_jit implementation"
      )
      return
    options = self._input_options
    donate = tuple(getattr(options, "donate_argnames", ()) or ())
    layout = int(getattr(options, "layout", INPUT_LAYOUT_UNSPECIFIED) or 0)
    if donate:
      leaves = _named_leaves(
          self._func, donate, args, kwargs, self.static_argnames
      )
      # One block of placed copies is alive at a time, plus the warmup's.
      if _over_budget(
          _per_device_bytes(leaves),
          self._block_len + 1,
          _DONATION_MEMORY_FRACTION,
      ):
        self.input_notes.append(
            "donation dropped: placed copies exceed HBM budget"
        )
        if layout != INPUT_LAYOUT_AUTO:
          return
        options = types.SimpleNamespace(donate_argnames=(), layout=layout)
    prepared = prepare_callable(
        self._timed_func,
        options,
        args,
        kwargs,
        config_name=self._config_kwargs.get("config_name", ""),
        static_argnames=self.static_argnames,
    )
    self.input_notes.extend(prepared.notes)
    self._prepared = prepared
    self.donated_argnames = prepared.donated_argnames
    self.layout_mode = prepared.layout_mode

  def _check_sample_outputs(self, outputs: Any) -> None:
    """Rejects outputs that left the devices of the implementation.

    Reads shardings only: no device work. Runs on every sample, because a
    `skip_jit` callable can change where its outputs live after the
    compiling call.

    Args:
      outputs: The outputs of one sample.

    Raises:
      ValueError: With a mesh, if an output is not on every device of the
        mesh. Without a mesh, if the outputs are on different sets of
        devices, or on other devices than at the compiling call.
    """
    if self._mesh is not None:
      check_outputs_on_mesh(outputs, self._mesh)
      return
    device_sets = {
        frozenset(leaf.sharding.device_set)
        for leaf in jax.tree.leaves(outputs)
        if isinstance(leaf, jax.Array)
    }
    if len(device_sets) > 1:
      raise ValueError(
          "USER_ERROR: The outputs are on different sets of devices, but the"
          " item declares no mesh. Declare get_mesh_axes() to run on several"
          " devices."
      )
    if not device_sets:
      return
    devices = device_sets.pop()
    if self._output_devices is None:
      self._output_devices = devices
    elif devices != self._output_devices:
      raise ValueError(
          "USER_ERROR: The outputs of a sample are on other devices than the"
          " outputs of the first call."
      )

  def _compile(self, args: _Sequence[Any], kwargs: dict[str, Any]) -> None:
    """Runs the first call, which compiles, and reads the module name.

    The compilation is timed off the first available sample so that its cost
    is reported apart from the warmup.

    Args:
      args: Positional inputs of the first available sample.
      kwargs: Keyword inputs of the first available sample.
    """
    start = time.perf_counter()
    self._make_runner(kwargs)
    full_args = self._full_args(args)
    self._apply_input_options(full_args, kwargs)
    if self._prepared is None:
      # Read before the call, from the program that runs: no input of it is
      # donated.
      self.module_name = self._module_name_for(full_args, kwargs)
      output = self._invoke(args, kwargs)
    else:
      placed_args, placed_kwargs = self._prepared.place_inputs(
          full_args, kwargs
      )
      output = self._invoke(placed_args, placed_kwargs)
      self.module_name = _module_name_from_compiled(self._prepared.compiled)
    jax.block_until_ready(output)
    self.compilation_sec = time.perf_counter() - start
    self._check_sample_outputs(output)
    # Inputs generated before the compile are placed now, outside every
    # trace.
    self._place_pending()
    if self._window:
      self._example_output = output
    del output

  def _module_name_for(
      self, args: _Sequence[Any], kwargs: dict[str, Any]
  ) -> str:
    """Returns the name of the module that the inputs compile to, or "".

    Args:
      args: Positional inputs, the prefix inputs included. Not consumed.
      kwargs: Keyword inputs.
    """
    if self._jitted is None:
      # The callable manages its own jit boundary, so it may run any number
      # of modules of its own.
      return ""
    try:
      lowered = self._jitted.lower(*args, **kwargs, **self._config_kwargs)
    except Exception:  # pylint: disable=broad-exception-caught
      logger.warning("Cannot lower the callable.", exc_info=True)
      return ""
    return _module_name_from_lowered(lowered)

  def _prepare_block(self, positions: range) -> None:
    """Generates the inputs of the samples at `positions` that have none.

    With `hash_inputs`, each sample gets a device digest, and the first sample
    of `positions` also a host SHA-256. Both happen here, before any trace
    opens, and before the inputs are placed.

    Args:
      positions: Positions in the timed-sample sequence.
    """
    first = positions[0] if len(positions) else None
    for position in positions:
      if position in self._actual_inputs:
        continue
      inputs = self._prepare_input(
          self._actual_sample_keys[position],
          self._actual_sample_indices[position],
      )
      self._actual_inputs[position] = inputs
      if self._hash_inputs:
        start = time.perf_counter()
        self.input_sha256[position] = inputs_digest(
            *inputs, seed=self._digest_seed
        )
        self.phase_sec["input_digest"] += time.perf_counter() - start
        if position == first and position not in self.input_host_sha256:
          start = time.perf_counter()
          self.input_host_sha256[position] = _inputs_sha256(*inputs)
          self.phase_sec["input_host_sha256"] += time.perf_counter() - start
    self._place_pending()

  def _place_pending(self) -> None:
    """Places the timed inputs that are not placed yet for the input options.

    The private copies of donated inputs, and the relayout to AUTO formats,
    happen here, never in a timed region. A placed sample holds the prefix
    inputs.
    """
    if self._prepared is None:
      return
    start = time.perf_counter()
    for position, (args, kwargs) in list(self._actual_inputs.items()):
      if position in self._placed:
        continue
      placed = self._prepared.place_inputs(self._full_args(args), kwargs)
      jax.block_until_ready(placed)
      self._actual_inputs[position] = placed
      self._placed.add(position)
    self.phase_sec["input_placement"] += time.perf_counter() - start

  def _prepare_separator(self) -> None:
    """Compiles and runs the separator once, before any timed block.

    Otherwise its compilation would land in the first timed block, which the
    other implementations do not pay for. In window mode it also fixes the
    devices of the separator's token: the devices of the mesh, or else the
    devices of the implementation's outputs. If the separator cannot take the
    outputs, because the fingerprint does not support a dtype of them, it
    runs without them, and the outputs are kept instead, up to a memory
    budget.
    """
    if self._separator_ready:
      return
    self._separator_ready = True
    if not self._window:
      jax.block_until_ready(self._run_dummy_op())
      return
    example = self._example_output
    self._example_output = None
    if self._mesh is not None:
      self._token_sharding = mesh_token_sharding(self._mesh)
      self.device_ids = mesh_device_ids(self._mesh)
    else:
      self._token_sharding = _replicated_sharding(example)
      self.device_ids = sorted(
          device.id for device in self._token_sharding.device_set
      )
    leaves = self._separator_leaves(example) or []
    token = self._new_token()
    jax.block_until_ready(self._separator(token, None))
    try:
      jax.block_until_ready(self._separator(token, leaves))
    except (TypeError, ValueError):
      logger.warning(
          "The separator cannot take the outputs; their fingerprints are not"
          " computed.",
          exc_info=True,
      )
      self._fingerprint_outputs = False
      self.input_notes.append(
          "outputs not fingerprinted: the separator cannot take them"
      )

  def _run_dummy_op(self) -> jax.Array:
    """Runs the module-mode separator: on one device, or over the mesh."""
    if self._mesh is None:
      return self._dummy_op()
    if self._dummy_token is None:
      # Made once, outside every trace, so that no transfer lands in a block.
      self._dummy_token = _mesh_token(self._mesh)
    return self._dummy_op(self._dummy_token)

  def _new_token(self) -> jax.Array:
    """Returns a zero token on every device of the separator."""
    if self._mesh is not None:
      return _mesh_token(self._mesh)
    return jax.device_put(jnp.zeros((), jnp.int32), self._token_sharding)

  def _separator_leaves(self, outputs: Any) -> list[Any] | None:
    """Returns what the separator after a sample takes from its outputs.

    Every array leaf, which `_check_sample_outputs` keeps on the separator's
    devices, and every numeric leaf that is not a JAX array, as a NumPy
    array.

    Args:
      outputs: The outputs of one sample.
    """
    if not self._fingerprint_outputs or self._token_sharding is None:
      return None
    leaves = []
    for leaf in jax.tree.leaves(outputs):
      if isinstance(leaf, jax.Array):
        leaves.append(leaf)
      else:
        host = _numeric_host_leaf(leaf)
        if host is not None:
          leaves.append(host)
    return leaves

  def warm_up(self, count: int | None = None) -> None:
    """Runs warmup samples untimed, and adds their wall time to `warmup_sec`.

    Args:
      count: How many of the warmup samples to run. None runs all of them.
    """
    inputs = (
        self._warmup_inputs if count is None else self._warmup_inputs[:count]
    )
    start = time.perf_counter()
    prepared = self._prepared
    if prepared is None:
      for args, kwargs in inputs:
        jax.block_until_ready(self._invoke(args, kwargs))
    elif not prepared.alias_map:
      # Nothing is consumed: every warmup sample runs on its own inputs.
      for args, kwargs in inputs:
        placed = prepared.place_inputs(self._full_args(args), kwargs)
        jax.block_until_ready(prepared.timed_fn(*placed))
        del placed
    elif inputs:
      # A donated input is consumed by the call, so the warmup places the
      # first sample once and then feeds each aliased output back in, as a
      # serving loop does, instead of copying the inputs for every call.
      args, kwargs = prepared.place_inputs(
          self._full_args(inputs[0][0]), inputs[0][1]
      )
      for _ in inputs:
        outputs = prepared.timed_fn(args, kwargs)
        jax.block_until_ready(outputs)
        args, kwargs = next_inputs(
            args,
            kwargs,
            outputs,
            prepared.alias_map,
            prepared.static_argnames,
        )
      del args, kwargs
    self.warmup_sec += time.perf_counter() - start

  def run_block(
      self,
      positions: range,
      trace_dir: str,
      rewarm_samples: int = 0,
      keep_output_positions: collections.abc.Container[int] | None = None,
  ) -> _Block:
    """Times a contiguous range of samples inside one trace.

    In module mode, `dummy_op` runs between samples. In window mode, the
    separator runs on every device of the implementation before each sample
    and once after the last one, so N samples have N + 1 separators, and each
    separator after a sample takes that sample's outputs.

    Args:
      positions: Positions of the samples in the timed-sample sequence. Each
        sample runs once at most.
      trace_dir: Destination of the trace for this block.
      rewarm_samples: Warmup samples to run, untimed, before the trace opens. In
        module mode they run after the inputs of the block are generated, and in
        window mode before.
      keep_output_positions: The positions whose outputs are kept. None keeps
        every output. With a post-processing hook, every output is kept.

    Returns:
      The outputs, wall times and, in window mode, fingerprints of the
      samples, in order. In window mode, the outputs of a sample whose
      fingerprint the parent cannot decide (see `_must_keep_outputs`) are kept
      too.
    """
    if self._window:
      # The warmup comes first, so that the implementation never runs while
      # the inputs it is about to be timed on exist.
      if rewarm_samples:
        self.warm_up(rewarm_samples)
      self._prepare_block(positions)
    else:
      self._prepare_block(positions)
      if rewarm_samples:
        self.warm_up(rewarm_samples)
    post_process = self._item_config.post_process_outputs_fn
    if post_process is not None:
      keep_output_positions = None
    start = time.perf_counter()
    self._prepare_separator()
    self.phase_sec["separator"] += time.perf_counter() - start
    # Made before the trace opens, so that the module that makes it is not in
    # the trace.
    token = self._new_token() if self._window else None
    os.makedirs(trace_dir, exist_ok=True)
    before = harness_utils.trace_files(trace_dir)
    sharding_digests: dict[int, list[str | None]] = {}
    start = time.perf_counter()
    with trace_context(trace_dir):
      if self._window:
        outputs, per_sample_sec, fingerprints, undecided = self._time_windows(
            positions, keep_output_positions, token, sharding_digests
        )
      else:
        outputs, per_sample_sec = self._time_modules(
            positions, keep_output_positions, sharding_digests
        )
        fingerprints, undecided = [], {}
    active_sec = time.perf_counter() - start
    # Outside the trace: the overflow check copies each fingerprint to the
    # host.
    for position, (fingerprint, result) in undecided.items():
      if _must_keep_outputs(fingerprint):
        outputs[position] = result
    del undecided
    written = harness_utils.trace_files(trace_dir) - before
    trace_path = max(written, key=os.path.getmtime) if written else ""
    fingerprint_lists: list[dict[str, list[Any]] | None] = [
        _fingerprint_lists(fp) for fp in fingerprints
    ]
    if post_process is not None:
      outputs = self._post_process(post_process, outputs)
      # The separator fingerprinted the outputs before the hook: the parent
      # compares the kept, post-processed outputs instead.
      fingerprint_lists = [None] * len(fingerprint_lists)
      # The meta is of the raw outputs: the parent reads the kept outputs'.
      self.leaf_meta = None
    return _Block(
        outputs,
        per_sample_sec,
        active_sec,
        fingerprint_lists,
        trace_path,
        treedefs=self._treedefs | {
            position: str(jax.tree.structure(output))
            for position, output in outputs.items()
        },
        sharding_digests=sharding_digests,
        output_specs=self._specs | {
            position: _output_specs(output)
            for position, output in outputs.items()
        },
    )

  def _post_process(
      self, post_process: Any, outputs: dict[int, Any]
  ) -> dict[int, Any]:
    """Applies the post-processing hook to the outputs of a block."""
    positions = sorted(outputs)
    kwargs = {}
    if harness_utils.accepts_kwarg(post_process, "sample_keys"):
      kwargs["sample_keys"] = [self._actual_sample_keys[p] for p in positions]
    if harness_utils.accepts_kwarg(post_process, "sample_indices"):
      kwargs["sample_indices"] = [
          self._actual_sample_indices[p] for p in positions
      ]
    processed = post_process([outputs[p] for p in positions], **kwargs)
    processed = list(processed)
    if len(processed) != len(positions):
      raise ValueError(
          f"the post-processing hook returned {len(processed)} outputs for"
          f" {len(positions)} samples"
      )
    # Every structure and spec now comes from the post-processed outputs.
    self._treedefs = {}
    self._specs = {}
    return dict(zip(positions, processed))

  def _record_sample(
      self,
      position: int,
      result: Any,
      sharding_digests: dict[int, list[str | None]],
  ) -> None:
    """Checks and records what the parent needs of a sample's outputs.

    Metadata only: no device work, so it may run inside the trace.

    Args:
      position: The sample's position.
      result: The sample's outputs.
      sharding_digests: Receives the sharding digest of each output leaf.
    """
    self._check_sample_outputs(result)
    sharding_digests[position] = [
        _sharding_digest(leaf) for leaf in jax.tree.leaves(result)
    ]
    self._treedefs[position] = str(jax.tree.structure(result))
    self._specs[position] = _output_specs(result)

  def _time_sample(self, position: int) -> tuple[Any, float]:
    """Runs one timed sample, and returns its output and wall time."""
    args, kwargs = self._actual_inputs.pop(position)
    # The annotation names the position in the whole sequence, so a sample
    # has the same name whichever block runs it.
    with jax.profiler.TraceAnnotation(f"xloop_sample_{position}"):
      sample_start = time.perf_counter()
      result = self._invoke(args, kwargs)
      jax.block_until_ready(result)
      return result, time.perf_counter() - sample_start

  def _time_modules(
      self,
      positions: range,
      keep_output_positions: collections.abc.Container[int] | None,
      sharding_digests: dict[int, list[str | None]],
  ) -> tuple[dict[int, Any], list[float]]:
    """Runs the samples of a block in module mode, inside an open trace."""
    self._treedefs, self._specs = {}, {}
    outputs: dict[int, Any] = {}
    per_sample_sec: list[float] = []
    for position in positions:
      if position != positions.start:
        # Force a trace-event boundary between samples. Deliberately outside
        # the per-sample timer below.
        jax.block_until_ready(self._run_dummy_op())
      result, wall_sec = self._time_sample(position)
      per_sample_sec.append(wall_sec)
      self._record_sample(position, result, sharding_digests)
      if keep_output_positions is None or position in keep_output_positions:
        outputs[position] = result
    return outputs, per_sample_sec

  def _time_windows(
      self,
      positions: range,
      keep_output_positions: collections.abc.Container[int] | None,
      token: Any,
      sharding_digests: dict[int, list[str | None]],
  ) -> tuple[
      dict[int, Any], list[float], list[Any], dict[int, tuple[Any, Any]]
  ]:
    """Runs the samples of a block in window mode, inside an open trace.

    A sample whose outputs are not kept is decided after the trace closes,
    because the overflow check of its fingerprint copies it to the host. Its
    outputs are held until then, up to `_DONATION_MEMORY_FRACTION` of the
    memory of a device. Past that budget, a sample is decided at once.

    Args:
      positions: The positions of the samples of the block.
      keep_output_positions: The positions whose outputs are kept, or None.
      token: The separator token, made before the trace opened.
      sharding_digests: Receives the sharding digests of each sample.

    Returns:
      The kept outputs, the wall time and fingerprint of each sample, and the
      undecided samples: `{position: (fingerprint, outputs)}`.

    Raises:
      RuntimeError: If the separator cannot fingerprint the outputs and
        keeping them exceeds the memory budget.
    """
    self._treedefs, self._specs = {}, {}
    outputs: dict[int, Any] = {}
    undecided: dict[int, tuple[Any, Any]] = {}
    held_bytes: dict[int, int] = collections.defaultdict(int)
    per_sample_sec: list[float] = []
    fingerprints: list[Any] = []
    token, _ = self._separator(token, None)
    jax.block_until_ready(token)
    for position in positions:
      result, wall_sec = self._time_sample(position)
      per_sample_sec.append(wall_sec)
      self._record_sample(position, result, sharding_digests)
      leaves = self._separator_leaves(result)
      if self.leaf_meta is None and leaves is not None:
        # Reads dtypes and shapes only: no device work in the trace.
        self.leaf_meta = _leaf_meta(leaves)
      token, fingerprint = self._separator(token, leaves)
      jax.block_until_ready((token, fingerprint))
      fingerprints.append(fingerprint)
      if keep_output_positions is None or position in keep_output_positions:
        outputs[position] = result
      elif not isinstance(fingerprint, collections.abc.Mapping):
        # No fingerprint: the parent needs the outputs.
        sample_bytes = _per_device_bytes(jax.tree.leaves(result))
        for device_id, size in sample_bytes.items():
          held_bytes[device_id] += size
        if _over_budget(held_bytes, 1, _DONATION_MEMORY_FRACTION):
          raise RuntimeError(
              "The separator cannot fingerprint the outputs, and keeping the"
              " outputs of every sample exceeds the memory budget. Run fewer"
              " samples per block."
          )
        outputs[position] = result
      else:
        sample_bytes = _per_device_bytes(jax.tree.leaves(result))
        candidate = dict(held_bytes)
        for device_id, size in sample_bytes.items():
          candidate[device_id] = candidate.get(device_id, 0) + size
        if _over_budget(candidate, 1, _DONATION_MEMORY_FRACTION):
          if _must_keep_outputs(fingerprint):
            outputs[position] = result
        else:
          held_bytes = collections.defaultdict(int, candidate)
          undecided[position] = (fingerprint, result)
      del result
    return outputs, per_sample_sec, fingerprints, undecided


def _shift_memory_spaces(memory_spaces: Any, num_prefix: int) -> Any:
  """Aligns flat input memory spaces with inputs that have a prefix.

  Args:
    memory_spaces: A flat sequence for the generated inputs, a mapping per
      kernel call, or None.
    num_prefix: The number of prefix inputs ahead of the generated ones.

  Returns:
    The memory spaces, with None for each prefix input.
  """
  if (
      not memory_spaces
      or not num_prefix
      or isinstance(memory_spaces, collections.abc.Mapping)
  ):
    return memory_spaces
  return [None] * num_prefix + list(memory_spaces)


_HLO_MODULE_RE = re.compile(r"^HloModule ([^\s,]+)", re.MULTILINE)


def _module_name_from_compiled(compiled: Any) -> str:
  """Returns the HLO module name of a `jax.stages.Compiled`, or "".

  Reading the compiled text needs no inputs, so a donated input that a call
  consumed is never lowered again.

  Args:
    compiled: The compiled program.
  """
  try:
    text = str(compiled.as_text())
  except Exception:  # pylint: disable=broad-exception-caught
    logger.warning("Cannot read the compiled module text.", exc_info=True)
    return ""
  match = _HLO_MODULE_RE.search(text)
  return match.group(1) if match else ""


def profile(
    func: BenchmarkFunc,
    input_generator: InputGenerator,
    warmup_sample_keys: _Sequence[RandomKey],
    actual_sample_keys: _Sequence[RandomKey],
    warmup_sample_indices: _Sequence[Any],
    actual_sample_indices: _Sequence[Any],
    profile_subdir: str,
    config_name: str,
    input_memory_spaces: Any = None,
    output_memory_spaces: _Sequence[str] | None = None,
) -> ProfileResult:
  """Compiles, warms up and times one implementation in a single trace.

  Inputs for every sample are generated and materialized on device *before*
  the timed region opens, so the measurement covers the computation alone.

  Args:
    func: The callable under test.
    input_generator: Returns `(args, kwargs)` for a sample. May optionally
      accept a `sample_index` keyword.
    warmup_sample_keys: PRNG keys for warmup samples.
    actual_sample_keys: PRNG keys for timed samples.
    warmup_sample_indices: Sample indices paired with `warmup_sample_keys`.
    actual_sample_indices: Sample indices paired with `actual_sample_keys`.
    profile_subdir: Directory for this implementation's trace.
    config_name: Input-generation config name, passed to `func` if it accepts a
      `config_name` keyword.
    input_memory_spaces: Optional per-argument memory-space names, applied
      inside the timed program (see `_with_memory_spaces`).
    output_memory_spaces: Optional per-output memory-space names.

  Returns:
    The measurements and per-sample outputs.
  """
  implementation = _PreparedImplementation(
      func,
      input_generator,
      warmup_sample_keys,
      actual_sample_keys,
      warmup_sample_indices,
      actual_sample_indices,
      config_name,
      input_memory_spaces,
      first_block=range(len(actual_sample_keys)),
      item_config=ItemConfig(
          input_memory_spaces=input_memory_spaces,
          output_memory_spaces=output_memory_spaces,
      ),
  )
  # Warmup. Everything is compiled by now; this settles caches and clocks.
  implementation.warm_up()
  block = implementation.run_block(
      range(len(actual_sample_keys)), profile_subdir
  )
  return ProfileResult(
      outputs=[block.outputs[position] for position in sorted(block.outputs)],
      trace_dir=profile_subdir,
      compilation_sec=implementation.compilation_sec,
      warmup_sec=implementation.warmup_sec,
      active_sec=block.active_sec,
      per_sample_sec=block.per_sample_sec,
      module_name=implementation.module_name,
  )


def _append_block(
    results: dict[str, Any], role: str, trace_dir: str, block: _Block
) -> None:
  """Adds the outcome of one block of `role` to the `profile_funcs` results."""
  results[f"{role}_outputs"].extend(
      block.outputs[position] for position in sorted(block.outputs)
  )
  results[f"{role}_per_sample_sec"].extend(block.per_sample_sec)
  results[f"{role}_active_sec"] += block.active_sec
  results[f"{role}_trace_dirs"].append(trace_dir)
  results[f"{role}_block_sample_counts"].append(len(block.per_sample_sec))
  if f"{role}_trace_paths" in results:
    results[f"{role}_trace_paths"].append(block.trace_path)
    results[f"{role}_fingerprints"].extend(block.fingerprints)


def profile_funcs(
    funcs: _Sequence[tuple[str, BenchmarkFunc]],
    input_generator: InputGenerator,
    warmup_sample_keys: _Sequence[RandomKey],
    actual_sample_keys: _Sequence[RandomKey],
    warmup_sample_indices: _Sequence[Any],
    actual_sample_indices: _Sequence[Any],
    config_name: str,
    directory: str,
    input_memory_spaces: Any = None,
    output_memory_spaces: _Sequence[str] | None = None,
    num_blocks: int = harness_utils.DEFAULT_NUM_BLOCKS,
    timing_mode: str = TIMING_MODE_MODULE,
    nonce: str = "",
    fingerprint_seed: int = 0,
    *,
    mesh: jax.sharding.Mesh | None = None,
    input_options: Any = None,
    hash_inputs: bool = False,
    digest_seed: int = 0,
    item_hooks: collections.abc.Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Profiles several implementations in alternating blocks.

  The timed samples are split into `num_blocks` contiguous blocks, and the
  blocks of the roles run in the order of `harness_utils.block_order`, each in
  a trace of its own. If all samples of one role ran before the next role, a
  drift of the device over time would favor the role that runs later.

  Each role is compiled and warmed up just before its first block. Before each
  later block it runs up to `_REWARMUP_SAMPLES` of its warmup samples again,
  untimed: between its blocks the other roles ran, replaced the program and
  its data in the device caches, and could change the clock state, and the
  inputs of the block were generated on the device. Without the rewarm, the
  first sample of the block would pay for that. Two samples are enough
  because the program is already compiled.

  Every role sees the same sample keys in the same positions, so sample i of
  one role still pairs with sample i of another. A single role runs in one
  block, as there is nothing to alternate with.

  Args:
    funcs: `(role, callable)` pairs, e.g. `[('reference', f), ('custom', g)]`.
      Each role name may appear once.
    input_generator: Shared input generator.
    warmup_sample_keys: PRNG keys for warmup samples.
    actual_sample_keys: PRNG keys for timed samples.
    warmup_sample_indices: Indices paired with `warmup_sample_keys`.
    actual_sample_indices: Indices paired with `actual_sample_keys`.
    config_name: Input-generation config name.
    directory: Parent directory for per-role trace subdirectories.
    input_memory_spaces: Optional per-argument memory-space names.
    output_memory_spaces: Optional per-output memory-space names.
    num_blocks: Timed blocks per role when there is more than one role. Capped
      at the number of samples.
    timing_mode: "module" or "window". See the module docstring.
    nonce: The run's nonce, which names the window-mode separators. A new one is
      drawn if it is empty. Every role uses the same one.
    fingerprint_seed: Seeds the fingerprint in the window-mode separator.
    mesh: The mesh of the item, or None. Everything runs inside
      `mesh_context(mesh)`.
    input_options: The item's `InputOptions`, or None.
    hash_inputs: Whether to record `{role}_input_sha256`, the device digest of
      each timed sample's inputs.
    digest_seed: Seeds the input digest.
    item_hooks: The global names of the input generation code, for the hooks
      that `item_config_from_hooks` reads, or None.

  Returns:
    A dictionary keyed by `{role}_outputs`, `{role}_trace_dir`,
    `{role}_trace_dirs`, `{role}_block_sample_counts`, `{role}_skip_jit`,
    `{role}_whole_call_timing`, `{role}_compilation_sec`, `{role}_warmup_sec`,
    `{role}_active_sec`, `{role}_per_sample_sec` and `{role}_module_name`.
    Outputs and per-sample times are in sample order. `{role}_trace_dir` is
    the trace of block 0, and `{role}_trace_dirs` lists the trace of every
    block, with the number of samples of each in
    `{role}_block_sample_counts`. `{role}_warmup_sec` includes the rewarm
    samples, and `{role}_active_sec` is the sum over the blocks. In window
    mode, it also holds `{role}_timing_mode`, `{role}_separator_module`,
    `{role}_trace_paths` (the trace file of each block),
    `{role}_fingerprints` (one list per sample) and `{role}_device_ids` (the
    devices of the separator). With `hash_inputs`, `{role}_input_sha256`.

  Raises:
    ValueError: If `num_blocks` is less than 1, `timing_mode` is unknown, or a
      role name appears twice.
  """
  if num_blocks < 1:
    raise ValueError(f"num_blocks must be at least 1, got {num_blocks}")
  if timing_mode not in TIMING_MODES:
    raise ValueError(
        f"timing_mode must be one of {TIMING_MODES}, got {timing_mode!r}"
    )
  roles = [name for name, _ in funcs]
  duplicates = sorted({name for name in roles if roles.count(name) > 1})
  if duplicates:
    raise ValueError(f"role names must be unique, got {duplicates} twice")
  item_config = item_config_from_hooks(item_hooks)
  item_config = item_config._replace(
      input_memory_spaces=item_config.input_memory_spaces
      or input_memory_spaces,
      output_memory_spaces=item_config.output_memory_spaces
      or output_memory_spaces,
  )
  window = timing_mode == TIMING_MODE_WINDOW
  nonce = nonce or (new_nonce() if window else "")
  by_role = dict(funcs)
  blocks = harness_utils.sample_blocks(
      len(actual_sample_keys), num_blocks if len(roles) > 1 else 1
  )

  prepare = functools.partial(
      _PreparedImplementation,
      input_generator=input_generator,
      warmup_sample_keys=warmup_sample_keys,
      actual_sample_keys=actual_sample_keys,
      warmup_sample_indices=warmup_sample_indices,
      actual_sample_indices=actual_sample_indices,
      config_name=config_name,
      input_memory_spaces=input_memory_spaces,
      timing_mode=timing_mode,
      nonce=nonce,
      fingerprint_seed=fingerprint_seed,
      hash_inputs=hash_inputs,
      input_options=input_options,
      digest_seed=digest_seed,
      mesh=mesh,
      item_config=item_config,
  )
  implementations: dict[str, _PreparedImplementation] = {}
  results: dict[str, Any] = {}
  for name in roles:
    results.update({
        f"{name}_outputs": [],
        f"{name}_trace_dirs": [],
        f"{name}_block_sample_counts": [],
        f"{name}_active_sec": 0.0,
        f"{name}_per_sample_sec": [],
    })
    if window:
      results.update({
          f"{name}_trace_paths": [],
          f"{name}_fingerprints": [],
      })
  with mesh_context(mesh):
    for name, block in harness_utils.block_order(roles, len(blocks)):
      implementation = implementations.get(name)
      rewarm_samples = _REWARMUP_SAMPLES
      if implementation is None:
        # Prepared just before its first block rather than all up front, so
        # no other role's work runs between the warmup and the first block.
        implementation = prepare(by_role[name], first_block=blocks[block])
        implementation.warm_up()
        implementations[name] = implementation
        rewarm_samples = 0
      trace_dir = harness_utils.block_trace_dir(directory, name, block)
      outcome = implementation.run_block(
          blocks[block], trace_dir, rewarm_samples
      )
      _append_block(results, name, trace_dir, outcome)

  for name in roles:
    implementation = implementations[name]
    results.update({
        f"{name}_trace_dir": results[f"{name}_trace_dirs"][0],
        f"{name}_skip_jit": bool(getattr(by_role[name], "skip_jit", False)),
        f"{name}_whole_call_timing": whole_call_timing(by_role[name]),
        f"{name}_compilation_sec": implementation.compilation_sec,
        f"{name}_warmup_sec": implementation.warmup_sec,
        f"{name}_module_name": implementation.module_name,
    })
    if hash_inputs:
      results[f"{name}_input_sha256"] = [
          implementation.input_sha256.get(position, "")
          for position in range(len(actual_sample_keys))
      ]
    if window:
      results.update({
          f"{name}_timing_mode": TIMING_MODE_WINDOW,
          f"{name}_separator_module": implementation.separator_module,
          f"{name}_device_ids": list(implementation.device_ids),
      })
  return results


def run_role_block(
    role: str,
    func: BenchmarkFunc,
    input_generator: InputGenerator,
    warmup_keys: _Sequence[RandomKey],
    actual_keys: _Sequence[RandomKey],
    positions: _Sequence[int],
    *,
    config_name: str,
    trace_dir: str,
    timing_mode: str = TIMING_MODE_WINDOW,
    nonce: str = "",
    fingerprint_seed: int = 0,
    keep_output_positions: _Sequence[int] = (),
    num_warmups: int | None = None,
    rewarm_samples: int = 0,
    input_options: Any = None,
    digest_seed: int = 0,
    mesh: jax.sharding.Mesh | None = None,
    item_hooks: collections.abc.Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Compiles, warms up and times one block of one role, in this process.

  This is the entry point of a worker child process that runs one block of
  one role. Sample keys and indices are positions in the whole timed
  sequence, so a sample has the same inputs whichever block runs it.

  Args:
    role: The role, for messages.
    func: The callable under test.
    input_generator: Returns `(args, kwargs)` for a sample. May accept a
      `sample_index` keyword, which receives the sample's position.
    warmup_keys: PRNG keys for the warmup samples.
    actual_keys: PRNG keys for all timed samples of the role, every block.
    positions: The positions of this block's samples in `actual_keys`: a range,
      or a list of consecutive positions.
    config_name: Input-generation config name, passed to `func` if it accepts a
      `config_name` keyword.
    trace_dir: Destination of the block's trace.
    timing_mode: "module" or "window". See the module docstring.
    nonce: The run's nonce. Every block of every role must get the same one. A
      new one is drawn if it is empty.
    fingerprint_seed: Seeds the fingerprint in the window-mode separator.
    keep_output_positions: The positions whose full outputs are returned. All
      other outputs are released after the separator fingerprints them.
    num_warmups: How many of `warmup_keys` to run before the block. None runs
      all of them.
    rewarm_samples: Accepted for the callers of blocks that follow other roles'
      blocks. This process has just run its warmup, right before the block, so
      it runs no second warmup.
    input_options: The item's `InputOptions`, or None. See
      `_PreparedImplementation`. Correctness is unaffected: the separator
      fingerprints the outputs of the donated program, and the parent compares
      them as before.
    digest_seed: Seeds the device input digest. Every role of a task must get
      the same one.
    mesh: The mesh of the item, or None. Everything runs inside
      `jax.set_mesh(mesh)`, the separator is an all-reduce over the mesh, and
      `device_ids` lists every device of the mesh in both timing modes.
    item_hooks: The global names of the executed input generation code, for
      `CORRECTNESS`, `check_output_sharding`, the memory-space hooks and the
      post-processing hook (see `item_config_from_hooks`), or None.

  Returns:
    A dictionary with `per_sample_sec`, `active_sec`, `warmup_sec`,
    `compilation_sec`, `module_name` (the role's module, or "" if unknown),
    `separator_module`, `fingerprints` (per sample, `{"float": [...], "int":
    [...]}` or None), `kept_outputs` ({position: [(dtype name, host
    array)]}, see `_host_leaves`), `output_treedefs` ({position: tree
    structure} for every sample of the block), `output_specs` ({position:
    [[dtype name, shape], ...]}), `output_sharding_digests` ({position:
    [digest or None per leaf]}, see `sharding_mismatch`), `trace_path`,
    `input_sha256` (per sample), `skip_jit`, `whole_call_timing`,
    `timing_mode`, `device_ids`, `leaf_meta` (of the fingerprinted leaves, or
    None), `donation` (the names donated), `layout_mode`, `input_notes`,
    `mesh_device_count` (0 without a mesh), `input_host_sha256` ({position:
    host SHA-256} for the block's first sample), `check_output_sharding`,
    `correctness_not_applicable` (True for `CORRECTNESS = 'none'`: compare
    the structure, shapes and dtypes only), `flax_weight_digest` (see
    `flax_weight_digest`, or None), `xla_msa_enable` (see `msa_setting`) and
    `phase_sec` (wall seconds of the untimed phases: `input_generation`,
    `input_digest`, `input_host_sha256`, `input_placement`, `separator`).

  Raises:
    ValueError: If `timing_mode` is unknown, `positions` are not consecutive
      or not within `actual_keys`, `input_options` donates an unknown
      argument, the outputs are not on every device of `mesh`, or a hook of
      `item_hooks` is not valid.
  """
  del rewarm_samples  # The warmup of this process runs right before the block.
  if not isinstance(positions, range):
    listed = [int(p) for p in positions]
    if listed and listed != list(range(listed[0], listed[-1] + 1)):
      raise ValueError(f"role {role}: positions {listed} are not consecutive")
    positions = range(listed[0], listed[-1] + 1) if listed else range(0)
  if positions and (positions.start < 0 or positions.stop > len(actual_keys)):
    raise ValueError(
        f"role {role}: positions {positions} are not within the"
        f" {len(actual_keys)} timed samples"
    )
  item_config = item_config_from_hooks(item_hooks)
  warmup_keys = list(warmup_keys)[:num_warmups]
  with mesh_context(mesh):
    implementation = _PreparedImplementation(
        func,
        input_generator,
        warmup_keys,
        actual_keys,
        list(range(len(warmup_keys))),
        list(range(len(actual_keys))),
        config_name,
        None,
        first_block=positions,
        timing_mode=timing_mode,
        nonce=nonce,
        fingerprint_seed=fingerprint_seed,
        hash_inputs=True,
        input_options=input_options,
        mesh=mesh,
        digest_seed=digest_seed,
        item_config=item_config,
    )
    implementation.warm_up()
    keep = set(keep_output_positions)
    block = implementation.run_block(
        positions, trace_dir, 0, keep_output_positions=keep
    )
    kept_outputs = {
        position: _host_leaves(output)
        for position, output in block.outputs.items()
    }
    weight_digest = flax_weight_digest(func)
  device_ids = list(implementation.device_ids)
  if not device_ids and mesh is not None:
    device_ids = mesh_device_ids(mesh)
  return {
      "per_sample_sec": block.per_sample_sec,
      "active_sec": block.active_sec,
      "warmup_sec": implementation.warmup_sec,
      "compilation_sec": implementation.compilation_sec,
      "module_name": implementation.module_name,
      "separator_module": implementation.separator_module,
      "fingerprints": block.fingerprints,
      "kept_outputs": kept_outputs,
      "output_treedefs": {
          position: block.treedefs[position]
          for position in positions
          if position in block.treedefs
      },
      "output_specs": {
          position: block.output_specs[position]
          for position in positions
          if position in block.output_specs
      },
      "output_sharding_digests": {
          position: block.sharding_digests[position]
          for position in positions
          if position in block.sharding_digests
      },
      "trace_path": block.trace_path,
      "input_sha256": [
          implementation.input_sha256.get(position, "")
          for position in positions
      ],
      "skip_jit": bool(getattr(func, "skip_jit", False)),
      "whole_call_timing": whole_call_timing(func),
      "timing_mode": implementation.timing_mode,
      "device_ids": device_ids,
      "leaf_meta": implementation.leaf_meta,
      "donation": list(implementation.donated_argnames),
      "layout_mode": implementation.layout_mode,
      "input_notes": list(implementation.input_notes),
      "input_host_sha256": {
          str(position): digest
          for position, digest in implementation.input_host_sha256.items()
      },
      "phase_sec": dict(implementation.phase_sec),
      "mesh_device_count": 0 if mesh is None else int(mesh.devices.size),
      "check_output_sharding": item_config.check_output_sharding,
      "correctness_not_applicable": not item_config.check_correctness,
      "flax_weight_digest": weight_digest,
      "xla_msa_enable": msa_setting(),
  }


def warm_input_programs(
    input_generator: InputGenerator,
    warmup_keys: _Sequence[RandomKey],
    actual_keys: _Sequence[RandomKey],
    digest_seed: int = 0,
) -> dict[str, float]:
  """Compiles the input-generation and input-digest programs of a task.

  Runs no role code. A process that does this with a compile cache leaves the
  programs in the cache, so that the roles' processes, which generate and
  digest the same inputs with the same `_InputProgram`, find them there
  instead of compiling them.

  Args:
    input_generator: The item's input generator.
    warmup_keys: Keys of the warmup samples.
    actual_keys: Keys of the timed samples.
    digest_seed: The task's input digest seed.

  Returns:
    Wall seconds of `input_generation` and `input_digest`.
  """
  keys = list(warmup_keys)[:1] or list(actual_keys)[:1]
  phases = {"input_generation": 0.0, "input_digest": 0.0}
  if not keys:
    return phases
  start = time.perf_counter()
  # Index 0 is the first sample of either sequence.
  program = _InputProgram(
      input_generator, keys[0], 0, trace=jax.process_count() == 1
  )
  args, kwargs = program(keys[0], 0)
  phases["input_generation"] = time.perf_counter() - start
  start = time.perf_counter()
  inputs_digest(args, kwargs, seed=digest_seed)
  phases["input_digest"] = time.perf_counter() - start
  return phases


def _tree_host_leaves(value: Any) -> tuple[Any, list[Any]]:
  """Returns the tree structure of `value` and its leaves on the host.

  A typed PRNG key becomes a `compare_lib.HostKeys`, every other leaf a NumPy
  array, with no host copy left cached on the device array (see
  `_to_host_array`).

  Args:
    value: An output pytree.
  """
  leaves, treedef = jax.tree.flatten(value)
  return treedef, [_host_leaf(leaf) for leaf in leaves]


def _host_leaf(leaf: Any) -> Any:
  """Copies one leaf to the host: a key as `compare_lib.HostKeys`.

  Args:
    leaf: An output leaf.

  Returns:
    The host value of the leaf.
  """
  if not is_prng_key(leaf):
    return _to_host_array(leaf)
  return compare_lib.HostKeys(str(leaf.dtype), _to_host_array(leaf))


def is_jax_runtime_error(exc: BaseException) -> bool:
  """Whether `exc`, or an exception it was raised from, is a JAX runtime error.

  Such an error, for example a lost device, says that the run failed, not
  that the outputs differ, so it must not become a mismatch.

  Args:
    exc: An exception.

  Returns:
    True for a JAX or XLA runtime error.
  """
  seen: set[int] = set()
  current: BaseException | None = exc
  while current is not None and id(current) not in seen:
    seen.add(id(current))
    runtime_error = getattr(jax.errors, "JaxRuntimeError", None)
    if runtime_error is not None and isinstance(current, runtime_error):
      return True
    cls = type(current)
    if cls.__name__ in ("JaxRuntimeError", "XlaRuntimeError") and (
        cls.__module__.startswith(("jax", "jaxlib"))
    ):
      return True
    current = current.__cause__ or current.__context__
  return False


def check_output_shardings(reference: Any, output: Any) -> str | None:
  """Returns why the output shardings are not the reference's, or None.

  Every `jax.Array` leaf of `output` must have a sharding that is equivalent
  to the sharding of the matching leaf of `reference`
  (`Sharding.is_equivalent_to`), not only span the same devices.

  Args:
    reference: The reference outputs of one sample.
    output: The outputs under test of the same sample.
  """
  reference_leaves, reference_tree = jax.tree.flatten(reference)
  output_leaves, output_tree = jax.tree.flatten(output)
  if reference_tree != output_tree:
    return f"tree structures differ: {output_tree} vs {reference_tree}"
  for index, (a, b) in enumerate(zip(reference_leaves, output_leaves)):
    if not isinstance(a, jax.Array):
      continue
    if not isinstance(b, jax.Array):
      return f"leaf {index}: expected {a.sharding}, got {type(b).__name__}"
    if a.ndim != b.ndim or not b.sharding.is_equivalent_to(a.sharding, a.ndim):
      return f"leaf {index}: expected {a.sharding}, got {b.sharding}"
  return None


def check_element_equal(
    a: Any,
    b: Any,
    rtol: float,
    atol: float,
    *,
    check_sharding: bool = False,
) -> bool | None:
  """Compares two output pytrees leaf by leaf.

  Args:
    a: Expected value.
    b: Actual value.
    rtol: Relative tolerance, or an array that broadcasts to each leaf.
    atol: Absolute tolerance, as `rtol`.
    check_sharding: Whether every array leaf of `b` must have a sharding
      equivalent to the one of `a` (see `check_output_shardings`).

  Returns:
    True if the trees have the same structure and every leaf has the same
    shape and dtype as the expected leaf and is close to it. A typed PRNG key
    must equal the expected key exactly, and have the same implementation.
    None if the comparison itself failed (an error, not a mismatch).

  Raises:
    Exception: A JAX runtime error, such as a lost device, is raised again:
      it fails the run, not the comparison (see `is_jax_runtime_error`).
  """
  try:
    if check_sharding:
      reason = check_output_shardings(a, b)
      if reason:
        logger.error("Output sharding mismatch: %s", reason)
        return False
    # The device arrays go to `compare_lib` as they are, so that a large leaf
    # can be compared on the device.
    a_flat, a_tree = jax.tree_util.tree_flatten_with_path(a)
    b_flat, b_tree = jax.tree.flatten(b)
    if a_tree != b_tree:
      logger.error("Output mismatch: tree structure %s vs %s", b_tree, a_tree)
      return False
    verdict, reason = compare_lib.compare_sample(
        [leaf for _, leaf in a_flat],
        b_flat,
        rtol,
        atol,
        paths=[jax.tree_util.keystr(path) for path, _ in a_flat],
    )
    if verdict is None:
      logger.error("Output comparison error: %s", reason)
      return None
    if not verdict:
      logger.error("Output mismatch: %s", reason)
    return bool(verdict)
  except Exception as e:  # pylint: disable=broad-exception-caught
    if is_jax_runtime_error(e):
      raise
    # An output that cannot reach the host fails the comparison, never the run.
    logger.exception("Failed to copy outputs to the host")
    return False


def host_output_leaves(
    outputs: _Sequence[Any], as_wire: bool = False
) -> list[tuple[Any, list[Any]]]:
  """Copies per-sample outputs to the host as flat lists of arrays.

  Args:
    outputs: Per-sample output pytrees.
    as_wire: Encode each leaf with `compare_lib.encode_leaf`, so that a dtype
      that NumPy does not know, such as bfloat16, travels as integer bits plus
      the dtype name.

  Returns:
    Per sample, the tree structure of the output and its leaves as NumPy
    arrays, or as wire leaves, in `jax.tree.flatten` order. A typed PRNG key
    is a `(key data, dtype name)` pair in both forms, for example
    `(uint32 array, "key<fry>")`, never bare `uint32` data.
  """
  flattened = []
  for output in outputs:
    treedef, leaves = _tree_host_leaves(output)
    encoded = []
    for leaf in leaves:
      if not isinstance(leaf, np.ndarray):
        # `compare_lib.HostKeys`: its wire form is the same named pair.
        encoded.append(compare_lib.encode_leaf(leaf))
      elif as_wire:
        encoded.append(compare_lib.encode_leaf(leaf))
      else:
        encoded.append(leaf)
    flattened.append((treedef, encoded))
  return flattened


def check_equal(
    reference_outputs: _Sequence[Any] | None,
    custom_outputs: _Sequence[Any] | None,
    rtol: float = _DEFAULT_RTOL,
    atol: float = _DEFAULT_ATOL,
    *,
    check_sharding: bool = False,
    check_correctness: bool = True,
) -> list[bool | None] | bool:
  """Compares per-sample outputs of two implementations.

  Each leaf must have the same shape and the same dtype as the reference leaf,
  and be close to it. A candidate that returns float32 for a bfloat16
  reference does not match, even when the values are close.

  Args:
    reference_outputs: Outputs from the oracle.
    custom_outputs: Outputs from the implementation under test.
    rtol: Relative tolerance.
    atol: Absolute tolerance.
    check_sharding: Whether the output shardings must be the reference's.
    check_correctness: False for `CORRECTNESS = 'none'`: only the structure, the
      leaf shapes and dtypes (and the shardings with `check_sharding`) are
      compared, not the values.

  Returns:
    A per-sample list of booleans, or False if the two sequences cannot be
    compared at all. Without a reference, correctness is not applicable: use
    `compare_lib.check_equal`, which returns None then.
  """
  if reference_outputs is None or custom_outputs is None:
    return False
  if len(reference_outputs) != len(custom_outputs):
    logger.error(
        "Output length mismatch: reference_outputs=%s, custom_outputs=%s",
        len(reference_outputs),
        len(custom_outputs),
    )
    return False
  if not reference_outputs or not custom_outputs:
    return False
  if not check_correctness:
    verdicts = []
    for a, b in zip(reference_outputs, custom_outputs):
      same = jax.tree.structure(a) == jax.tree.structure(b) and (
          _output_specs(a) == _output_specs(b)
      )
      if same and check_sharding:
        same = check_output_shardings(a, b) is None
      verdicts.append(bool(same))
    return verdicts
  return [
      check_element_equal(a, b, rtol, atol, check_sharding=check_sharding)
      for a, b in zip(reference_outputs, custom_outputs)
  ]


def _flax_rngs(
    rngs: collections.abc.Mapping[str, Any] | None,
) -> dict[str, Any]:
  """Returns the Flax RNG keys by stream name: `get_rngs()`, else params."""
  if rngs is None:
    return {"params": jax.random.key(42)}
  return dict(rngs)


def _replicate_on_mesh(leaf: Any, mesh: jax.sharding.Mesh) -> Any:
  """Returns `leaf` on `mesh`: as it is if it is there, else replicated."""
  if not isinstance(leaf, (jax.Array, np.ndarray)):
    return leaf
  if (
      isinstance(leaf, jax.Array)
      and getattr(leaf.sharding, "mesh", None) == mesh
  ):
    return leaf
  return jax.device_put(
      leaf, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  )


class _FlaxLinenApply:
  """Applies a Flax Linen module to variables it takes as its first input.

  The harness passes `dynamic_prefix_args` (the variables, then the apply RNG
  keys if there are any) ahead of the generated inputs, as inputs of the
  timed program. Closed over instead, as `module.apply` partially applied to
  them, the weights would be constants of the program: XLA could fold them
  into the computation, and the timing would not include reading them.
  Streams other than 'params' (for example 'dropout') are passed to `apply`
  the same way.

  Attributes:
    module: The Flax Linen module.
    dynamic_prefix_args: The inputs that go ahead of the generated inputs.
  """

  def __init__(
      self,
      module: Any,
      variables: Any,
      rngs: collections.abc.Mapping[str, Any],
  ):
    self.module = module
    apply_rngs = {k: v for k, v in rngs.items() if k != "params"}
    self._has_apply_rngs = bool(apply_rngs)
    self.dynamic_prefix_args = (
        (variables, apply_rngs) if apply_rngs else (variables,)
    )

  def __call__(self, variables: Any, *args: Any, **kwargs: Any) -> Any:
    """Returns `module.apply` of `variables` on the generated inputs."""
    if self._has_apply_rngs:
      kwargs = {"rngs": args[0], **kwargs}
      args = args[1:]
    return self.module.apply(variables, *args, **kwargs)


class _FlaxNnxApply:
  """Runs a Flax NNX module as a pure function of its state.

  `nnx.split` separates the module into its graph definition and its state.
  The state is the dynamic prefix input, so the weights are inputs of the
  timed program, and each call merges a fresh module from them. A draw from
  an `nnx.Rngs` stream advances its count (`nnx.RngCount`) only in that
  fresh module, so every call (warmup or timed) starts from the same counts
  and draws the same keys, as `nnx.jit` with the counts put back does.

  Attributes:
    graphdef: The graph definition of the module.
    dynamic_prefix_args: `(state,)`.
  """

  def __init__(self, nnx: Any, module: Any):
    self._nnx = nnx
    self.graphdef, state = nnx.split(module)
    self.dynamic_prefix_args = (state,)

  def __call__(self, state: Any, *args: Any, **kwargs: Any) -> Any:
    """Returns the module merged from `state`, called on the inputs."""
    return self._nnx.merge(self.graphdef, state)(*args, **kwargs)


def _copy_flags(source: Any, target: Any) -> None:
  """Copies the flags that change how the harness runs a callable."""
  for flag in ("skip_jit", "whole_call_timing", "static_argnames"):
    value = getattr(source, flag, None)
    if value:
      setattr(target, flag, value)


def benchmark_func_for_model(
    model_identifier: ModelIdentifier,
    input_generator: InputGenerator,
    get_init_inputs: (
        _Callable[[], _Sequence[Any]] | _Sequence[Any] | None
    ) = None,
    *,
    rngs: collections.abc.Mapping[str, Any] | None = None,
    mesh: jax.sharding.Mesh | None = None,
    item_hooks: collections.abc.Mapping[str, Any] | None = None,
) -> BenchmarkFunc:
  """Turns a model identifier into a callable that can be benchmarked.

  A plain function is returned as-is. A class is assumed to be a Flax Linen
  or Flax NNX module, and is instantiated and initialized with the keys of
  `get_rngs()` (else `{'params': jax.random.key(42)}`). Its weights become
  the `dynamic_prefix_args` of the returned callable, which the harness
  passes as inputs of the timed program. With a mesh, every weight that is
  not on it yet is replicated over it. Flax is optional: if it is not
  installed, a class is instantiated directly from its init inputs.

  Args:
    model_identifier: The object returned by the kernel's
      `get_model_identifier()`.
    input_generator: Used to build sample arguments for Flax Linen `init`.
    get_init_inputs: Returns positional arguments for the constructor. A
      sequence of the arguments themselves is also accepted.
    rngs: The Flax keys by stream name, or None. `item_hooks` gives them too.
    mesh: The mesh of the item, or None.
    item_hooks: The global names of the input generation code, for `get_rngs()`,
      or None.

  Returns:
    A callable ready to be profiled.

  Raises:
    ValueError: If an NNX module sets `whole_call_timing`.
  """
  if not inspect.isclass(model_identifier):
    return model_identifier

  if rngs is None and item_hooks is not None:
    rngs = item_config_from_hooks(item_hooks).rngs
  if get_init_inputs is None:
    init_args = []
  elif callable(get_init_inputs):
    init_args = list(get_init_inputs())
  else:
    # The arguments themselves, as returned by an item's `get_init_inputs()`.
    init_args = list(get_init_inputs)

  nnx = _try_import("flax.nnx")
  if nnx is not None and issubclass(model_identifier, nnx.Module):
    if whole_call_timing(model_identifier):
      raise ValueError(
          "An NNX model cannot set whole_call_timing: its calls run as one"
          " program."
      )
    try:
      module = model_identifier(*init_args, rngs=nnx.Rngs(**_flax_rngs(rngs)))
    except TypeError:
      module = model_identifier(*init_args)
    if mesh is not None:
      nnx.update(
          module,
          jax.tree.map(
              lambda leaf: _replicate_on_mesh(leaf, mesh), nnx.state(module)
          ),
      )
    benchmark_func = _FlaxNnxApply(nnx, module)
    _copy_flags(model_identifier, benchmark_func)
    return cast(BenchmarkFunc, benchmark_func)

  model = model_identifier(*init_args)
  if hasattr(model, "init") and hasattr(model, "apply"):
    keys = _flax_rngs(rngs)
    if harness_utils.accepts_kwarg(input_generator, "sample_index"):
      sample_args, sample_kwargs = input_generator(
          jax.random.key(0), sample_index=0
      )
    else:
      sample_args, sample_kwargs = input_generator(jax.random.key(0))
    variables = model.init(keys, *sample_args, **sample_kwargs)
    if mesh is not None:
      linen = _try_import("flax.linen")
      partitioned = getattr(linen, "Partitioned", None)

      def place(leaf: Any) -> Any:
        if partitioned is not None and isinstance(leaf, partitioned):
          return leaf.replace_boxed(
              jax.device_put(
                  leaf.value,
                  leaf.get_sharding(
                      leaf.mesh if leaf.mesh is not None else mesh
                  ),
              )
          )
        return _replicate_on_mesh(leaf, mesh)

      variables = jax.tree.map(
          place,
          variables,
          is_leaf=lambda v: partitioned is not None
          and isinstance(v, partitioned),
      )
      keys = {
          k: v if k == "params" else _replicate_on_mesh(v, mesh)
          for k, v in keys.items()
      }
    benchmark_func = _FlaxLinenApply(model, variables, keys)
    _copy_flags(model_identifier, benchmark_func)
    _copy_flags(model, benchmark_func)
    return cast(BenchmarkFunc, benchmark_func)

  return cast(BenchmarkFunc, model)


def _flax_weight_state(func: Any) -> Any:
  """Returns the initialized weights of a Flax benchmark callable, or None.

  For a Linen model, its variables. For an NNX model, its state without the
  RNG streams (`nnx.RngState`), which are keys, not weights.

  Args:
    func: A callable from `benchmark_func_for_model`.
  """
  if isinstance(func, _FlaxLinenApply):
    return func.dynamic_prefix_args[0]
  if isinstance(func, _FlaxNnxApply):
    nnx = func._nnx  # pylint: disable=protected-access
    state = func.dynamic_prefix_args[0]
    rng_state = getattr(nnx, "RngState", None)
    if rng_state is None:
      return state
    module = nnx.merge(func.graphdef, state)
    return nnx.state(module, nnx.Not(rng_state))
  return None


def _host_bits(leaf: Any) -> np.ndarray:
  """Returns the raw bits of the elements of an array, one entry per element.

  An element of at most 8 bytes becomes one unsigned integer of its size. A
  wider element, such as a complex128 value, becomes one structured entry of
  unsigned words, so that a sort keeps its words together and the size of
  the result is the element count.

  Args:
    leaf: An array leaf.

  Returns:
    A 1-D array with one entry per element of `leaf`.
  """
  host = np.ascontiguousarray(_to_host_array(leaf)).reshape(-1)
  itemsize = host.dtype.itemsize
  if itemsize <= 8:
    # A bool or sub-byte element fills a whole byte on the host, so these
    # views keep its bits.
    return host.view(f"uint{itemsize * 8}")
  word = np.uint64 if itemsize % 8 == 0 else np.uint8
  words = itemsize // np.dtype(word).itemsize
  return host.view(np.dtype([(f"w{i}", word) for i in range(words)]))


def flax_weight_digest(func: Any) -> dict[str, dict[str, Any]] | None:
  """Returns a digest of the initialized weights of a Flax model, by dtype.

  A Flax model is initialized outside the timed program. There, a candidate
  could do work that the timed program then skips: scale or fold weights,
  change their dtype, or store precomputed tables. So, for each dtype, its
  weights must hold the same elements as the reference's, bit for bit. The
  order and the shapes may change: fused, transposed or blocked weights pass.
  The digest hashes the sorted bits of each dtype, so two models get the same
  digest exactly when they hold the same elements.

  Args:
    func: A callable from `benchmark_func_for_model`.

  Returns:
    `{dtype name: {"count": elements, "sha256": hex}}`, or None for a
    callable that is not a Flax model.

  Raises:
    TypeError: If a leaf of the weights is not an array.
  """
  state = _flax_weight_state(func)
  if state is None:
    return None
  bits_by_dtype: dict[str, list[np.ndarray]] = {}
  for path, leaf in jax.tree_util.tree_leaves_with_path(state):
    if not isinstance(leaf, (jax.Array, np.ndarray)):
      raise TypeError(
          f"The model state has a leaf of type {type(leaf).__name__} at"
          f" {jax.tree_util.keystr(path)}. The state of a Flax model may hold"
          " arrays only."
      )
    bits_by_dtype.setdefault(str(leaf.dtype), []).append(_host_bits(leaf))
  digest = {}
  for dtype, bits in sorted(bits_by_dtype.items()):
    values = np.sort(np.concatenate(bits))
    digest[dtype] = {
        "count": int(values.size),
        "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
    }
  return digest


def serialize_results(results: dict[str, Any], directory: str) -> None:
  """Writes `results.json` into `directory`, dropping the output arrays.

  Args:
    results: The dictionary produced by `profile_funcs`, possibly augmented with
      correctness verdicts.
    directory: Destination directory, created if absent.
  """
  serializable = {
      k: v for k, v in results.items() if not k.endswith("_outputs")
  }
  os.makedirs(directory, exist_ok=True)
  with open(os.path.join(directory, "results.json"), "w") as f:
    json.dump(serializable, f, indent=2, default=str, sort_keys=True)


def sample_keys(
    seed: int, num_warmups: int, num_samples: int
) -> tuple[list[RandomKey], list[RandomKey]]:
  """Splits a seed into warmup and timed-sample PRNG keys.

  The seed is fixed across implementations so every one of them sees
  byte-identical inputs, which is what makes the correctness comparison
  meaningful and the timings comparable.

  Args:
    seed: PRNG seed.
    num_warmups: Number of warmup samples.
    num_samples: Number of timed samples.

  Returns:
    A tuple of warmup keys and timed-sample keys.
  """
  keys = jax.random.split(jax.random.key(seed), num_warmups + num_samples)
  return list(keys[:num_warmups]), list(keys[num_warmups:])


def sample_inputs(
    input_generator: InputGenerator,
    keys: _Sequence[RandomKey],
    positions: _Sequence[int],
) -> dict[int, _SampleInputs]:
  """Returns the inputs of timed samples, made as the roles make them.

  On one host, the roles make their inputs with one compiled program
  (`_InputProgram`). Eager and compiled inputs may differ in their bits, so an
  oracle of the roles' outputs makes its inputs with the same program.

  Args:
    input_generator: The input generator, as the roles get it.
    keys: The key of each timed sample, by position (`sample_keys`).
    positions: The positions of the samples to make. Each position is also the
      sample index, as for the roles.

  Returns:
    The `(args, kwargs)` of each position.
  """
  if not positions:
    return {}
  program = _InputProgram(
      input_generator,
      keys[positions[0]],
      positions[0],
      trace=jax.process_count() == 1,
  )
  return {position: program(keys[position], position) for position in positions}


def _topology(devices: _Sequence[Any]) -> str:
  """Returns the extent of the device coordinate grid, e.g. "2x4x1"."""
  coords = [getattr(d, "coords", None) for d in devices]
  coords = [tuple(c) for c in coords if c is not None]
  if not coords or len({len(c) for c in coords}) != 1:
    return ""
  extents = [
      max(c[axis] for c in coords) - min(c[axis] for c in coords) + 1
      for axis in range(len(coords[0]))
  ]
  return "x".join(str(e) for e in extents)


def describe_environment() -> dict[str, Any]:
  """Records the software and hardware a measurement is taken on.

  Two results are only comparable if they were measured on the same kind of
  device with the same software and flags, so the engine stores this record
  beside every result. Each entry is best effort: anything that cannot be
  determined is left empty rather than failing the run.

  Returns:
    A dictionary keyed by the field names of the `RunEnvironment` message.
  """
  env: dict[str, Any] = {
      "python_version": platform.python_version(),
      "jax_version": harness_utils.package_version("jax"),
      "jaxlib_version": harness_utils.package_version("jaxlib"),
      "libtpu_version": harness_utils.package_version(
          "libtpu", "libtpu-nightly"
      ),
      "xprof_version": harness_utils.package_version("xprof", "xprof-nightly"),
      "accelerator_type": os.environ.get("TPU_ACCELERATOR_TYPE", ""),
      "xla_flags": harness_utils.flags_from_env(),
  }
  try:
    env["host_name"] = socket.gethostname()
  except OSError:
    env["host_name"] = ""
  if not env["jax_version"]:
    env["jax_version"] = getattr(jax, "__version__", "")
  try:
    devices = jax.devices()
  except Exception:  # pylint: disable=broad-exception-caught
    logger.exception("Could not list devices")
    devices = []
  if devices:
    first = devices[0]
    env["platform"] = str(getattr(first, "platform", ""))
    env["device_kind"] = str(getattr(first, "device_kind", ""))
    env["device_count"] = len(devices)
    env["topology"] = _topology(devices)
    client = getattr(first, "client", None)
    env["platform_version"] = str(getattr(client, "platform_version", ""))
  return env
