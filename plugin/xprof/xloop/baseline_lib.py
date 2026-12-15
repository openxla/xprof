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
"""Grading a port of a kernel against a baseline from another platform.

A `BaselineRecord` pins what an existing kernel, for example a CUDA kernel on
a GPU, produced on inputs made on the host: the digest of those inputs, its
outputs (the goldens), its device times, and its own error against a float64
oracle. A port is graded on the same host-made inputs: the engine checks the
input digest, compares the port's outputs with the goldens, measures the
port's error against the same float64 oracle, and compares the medians of
the two platforms' times with an unpaired bootstrap interval.

File formats, shared with the capture side:

* Goldens and oracle outputs: an `.npz` file with one array per sample
  position and output leaf, named by `golden_key`. Leaves of the dtypes that
  only ml_dtypes gives NumPy (bfloat16, the float8 and float4 types, int4 and
  the other narrow integers) are stored as unsigned integers of the same
  width, and the `__xloop_dtypes__` entry maps each name to its dtype name.
* Input digest (`host_inputs_digest`): SHA-256 over every timed sample, in
  order, and every input leaf, in flattening order (positional inputs left to
  right, then keyword inputs sorted by name), of `<dtype name>|<shape>` and
  the leaf's bytes in C order.

Imports NumPy only, so the parent process stays free of any framework.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import hashlib
import io
import itertools
import json
import math
import os
import random
import shutil
import statistics
import tempfile
from typing import Any, BinaryIO

from google.protobuf import text_format
import ml_dtypes
import numpy as np

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import compare_lib
from xprof.xloop import input_utils
from xprof.xloop import kernel_result_lib
from xprof.xloop import summarize_results_lib
from xprof.xloop import ulp_report_lib

_Collection = collections.abc.Collection
_Mapping = collections.abc.Mapping
_Sequence = collections.abc.Sequence

BASELINE_SCHEMA = "baseline_record.v1"
ORACLE_NAME = "float64-reference"

# `OracleError.oracle` when the oracle is the item's `oracle_code`.
ORACLE_CODE_NAME = "float64-oracle-code"
# `OracleError.oracle` for an oracle that ran on the device in float32 at the
# highest matmul precision (`OracleDevice.ORACLE_DEVICE_F32_HIGHEST`).
ORACLE_DEVICE_NAME = "float32-highest-reference"
ORACLE_CODE_DEVICE_NAME = "float32-highest-oracle-code"
# The floating-point dtypes, by name, that an unset oracle device treats as
# wide enough for the CPU float64 oracle.
_WIDE_FLOAT_DTYPES = frozenset(
    {"float32", "float64", "complex64", "complex128"}
)
HOST_INPUTS_FILENAME = "host_inputs.npz"
# The PRNG key of each warmup and timed sample, in order, as a JSON list.
HOST_INPUT_KEYS_FILENAME = "host_input_keys.json"
ORACLE_OUTPUTS_FILENAME = "oracle_outputs.npz"
# What `write_record` writes in the record directory.
RECORD_FILENAME = "baseline_record.textproto"
_GOLDENS_FILENAME = "goldens_{index}.npz"
_KERNEL_SOURCE_FILENAME = "kernel_source{suffix}"
BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 0
_NORMALIZATION_PREFIX = "CROSS_NORMALIZATION_"
# The normalization names that `cross_platform` accepts. It applies no factor.
_IMPLEMENTED_NORMALIZATIONS = frozenset(
    {"CROSS_NORMALIZATION_UNSPECIFIED", "CROSS_NORMALIZATION_NONE"}
)

_DTYPES_KEY = "__xloop_dtypes__"
_INPUT_DIGEST_HEADER = b"xloop-host-inputs-v1\n"


@dataclasses.dataclass(frozen=True)
class LoadedBaseline:
  """A pinned baseline record with its goldens checked.

  Attributes:
    record: The record.
    sha256: SHA-256 of the record file's bytes.
    golden_paths: The local golden file of each config, by config name.
  """

  record: xloop_item_pb2.BaselineRecord
  sha256: str
  golden_paths: _Mapping[str, str]

  def config(self, name: str) -> xloop_item_pb2.BaselineConfig | None:
    """Returns the record's config of that name, or None."""
    for config in self.record.configs:
      if config.name == name:
        return config
    return None


def load_baseline(
    uri: str, expected_sha256: str, base_dir: str = "", golden_dir: str = ""
) -> LoadedBaseline:
  """Reads a `BaselineRecord` textproto and checks it and its goldens.

  Args:
    uri: A local path or `file://` URI of the record.
    expected_sha256: The SHA-256 the record must have. Empty skips the check.
    base_dir: The directory a relative `uri` is relative to.
    golden_dir: A directory of goldens named by their SHA-256, as a service
      stages them. A golden found there is read from there; others are read from
      their URI, relative to the record's directory.

  Returns:
    The record, its SHA-256 and the local golden file of each config.

  Raises:
    kernel_result_lib.RequestError: If a file cannot be read, a SHA-256
      differs, or the record is not valid.
  """
  data, digest, path = kernel_result_lib.read_pinned(
      uri, expected_sha256, "baseline record", base_dir
  )
  record = xloop_item_pb2.BaselineRecord()
  try:
    text_format.Parse(data.decode("utf-8"), record)
  except (text_format.ParseError, UnicodeDecodeError) as e:
    raise kernel_result_lib.RequestError(
        f"not a valid BaselineRecord: {e}"
    ) from e
  if record.HasField("schema") and record.schema != BASELINE_SCHEMA:
    raise kernel_result_lib.RequestError(
        f"baseline schema {record.schema!r} is not {BASELINE_SCHEMA!r}"
    )
  record_dir = os.path.dirname(os.path.abspath(path))
  golden_paths = {}
  for config in record.configs:
    if not config.golden_outputs_uri:
      continue
    golden_uri = config.golden_outputs_uri
    staged = (
        os.path.join(golden_dir, config.golden_outputs_sha256)
        if golden_dir and config.golden_outputs_sha256
        else ""
    )
    if staged and os.path.isfile(staged):
      golden_uri = staged
    _, _, golden_path = kernel_result_lib.read_pinned(
        golden_uri,
        config.golden_outputs_sha256,
        f"golden outputs of {config.name!r}",
        record_dir,
    )
    golden_paths[config.name] = golden_path
  return LoadedBaseline(record=record, sha256=digest, golden_paths=golden_paths)


def golden_key(position: int, leaf: int) -> str:
  """Names the array of one sample position and output leaf."""
  return f"s{position}_l{leaf}"


def _file_sha256(path: str) -> str:
  with open(path, "rb") as f:
    return kernel_result_lib.sha256_hex(f.read())


def _baseline_config(
    name: str,
    result: xloop_item_pb2.ExecutionResult,
    outputs_path: str,
    tolerances: tuple[float, float] | None,
) -> xloop_item_pb2.BaselineConfig:
  """Returns the baseline of one config from the run of the baseline kernel.

  Args:
    name: The config name.
    result: The config's result. The baseline kernel ran as the custom role.
    outputs_path: The custom role's outputs (`outputs_custom.npz`).
    tolerances: The config's `(atol, rtol)`. The baseline is refused if its
      error against the float64 oracle is above both. None skips this check.

  Returns:
    The config, without its goldens' URI and SHA-256.

  Raises:
    ValueError: If the result cannot be a baseline.
  """
  custom = result.custom_role_result
  error = custom.oracle_error
  times = [s.custom_execution_time for s in result.sample_execution_results]
  positions = load_samples(outputs_path) if os.path.isfile(outputs_path) else {}
  problem = ""
  if result.execution_status != xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS:
    problem = f"it did not succeed: {result.error_message or 'no message'}"
  elif custom.timing_source != xloop_item_pb2.RoleResult.TIMING_SOURCE_TRACE:
    problem = "its custom role was not timed from the device trace"
  elif not times or len(_usable_times(times)) != len(times):
    problem = "not every sample has a positive, finite custom time"
  elif not custom.input_sha256:
    problem = "it has no input digest: run it with host-made inputs"
  elif error.oracle not in (ORACLE_NAME, ORACLE_CODE_NAME) or not (
      error.HasField("max_abs") and math.isfinite(error.max_abs)
  ):
    problem = "it has no finite error against the float64 oracle"
  elif tolerances is not None and (
      error.max_abs > tolerances[0] and error.max_rel > tolerances[1]
  ):
    problem = (
        f"its error against the float64 oracle (max_abs {error.max_abs:.3g},"
        f" max_rel {error.max_rel:.3g}) is above the config's tolerances"
        f" (atol {tolerances[0]:.3g}, rtol {tolerances[1]:.3g})"
    )
  elif not positions:
    problem = f"it kept no outputs in {outputs_path}"
  elif not set(positions) <= set(range(len(times))):
    problem = (
        f"its outputs have sample positions {sorted(positions)} out of range"
    )
  if problem:
    raise ValueError(f"config {name!r} cannot be a baseline: {problem}")
  config = xloop_item_pb2.BaselineConfig(
      name=name, input_digest=custom.input_sha256, device_us=times
  )
  config.baseline_vs_oracle.CopyFrom(error)
  return config


def _config_tolerances(
    config: xloop_item_pb2.InputGenerationConfig,
) -> tuple[float, float]:
  """Returns a config's `(atol, rtol)`, with the engine defaults if unset."""
  atol, rtol = input_utils.tolerances(config)
  return (
      input_utils.DEFAULT_ATOL if atol is None else atol,
      input_utils.DEFAULT_RTOL if rtol is None else rtol,
  )


def write_record(
    item: xloop_item_pb2.XLoopItem,
    task_dirs: _Mapping[str, str],
    record_dir: str,
    *,
    platform: str,
    accelerator: str,
    provenance: str = "",
    kernel_source_path: str = "",
    engine_build: str = "",
    allow_inexact: bool = False,
) -> tuple[str, str]:
  """Writes the `BaselineRecord` of a run of the baseline kernel.

  The baseline kernel, for example a CUDA kernel on a GPU, ran as the custom
  role of `item` on host-made inputs, so that its input digest and oracle
  error are those of the port's item (`TaskOptions.host_prep_item`). Each
  config of the run becomes a `BaselineConfig`: the custom role's input
  digest, device times and oracle error, and its outputs as the goldens.

  Every config is checked before anything is written. The files are written
  to a temporary directory, which then becomes `record_dir`, so a failed
  capture leaves no partial record.

  Args:
    item: The executed item.
    task_dirs: The task directory of each config of the run.
    record_dir: Where to write the record, the goldens and the kernel source. It
      must not exist or be empty.
    platform: The name of an `XLoopRequest.Platform`, e.g. "PLATFORM_GPU".
    accelerator: The accelerator, e.g. "h100".
    provenance: The repository, commit, path and license of the kernel.
    kernel_source_path: The baseline kernel's source file, copied next to the
      record. Empty means that no source is copied.
    engine_build: The version or build label of the engine.
    allow_inexact: Accept a baseline whose error against the float64 oracle is
      above the config's tolerances, e.g. when the item's input-generation
      module sets its own tolerances.

  Returns:
    The record's path and the SHA-256 of its bytes, for `XLoopItem.baseline_uri`
    and `baseline_sha256`.

  Raises:
    ValueError: If the item has no results, a config cannot be a baseline, or
      `record_dir` is not empty.
    FileNotFoundError: If `kernel_source_path` does not exist.
  """
  if not item.execution_results:
    raise ValueError("the item has no results to make a baseline from")
  if os.path.isdir(record_dir) and os.listdir(record_dir):
    raise ValueError(
        f"{record_dir} is not empty: write each record to its own directory"
    )
  if kernel_source_path and not os.path.isfile(kernel_source_path):
    raise FileNotFoundError(f"no kernel source at {kernel_source_path}")
  names = sorted(item.execution_results)
  configs = [
      _baseline_config(
          name,
          item.execution_results[name],
          os.path.join(task_dirs[name], "outputs_custom.npz"),
          None
          if allow_inexact
          else _config_tolerances(item.input_generation_configs[name]),
      )
      for name in names
  ]
  record = xloop_item_pb2.BaselineRecord(
      schema=BASELINE_SCHEMA,
      platform=platform,
      accelerator=accelerator,
      provenance=provenance,
      engine_build=engine_build,
  )
  parent = os.path.dirname(os.path.abspath(record_dir))
  os.makedirs(parent, exist_ok=True)
  staging = tempfile.mkdtemp(prefix=".baseline-", dir=parent)
  try:
    for index, (name, config) in enumerate(zip(names, configs, strict=True)):
      goldens = _GOLDENS_FILENAME.format(index=index)
      shutil.copyfile(
          os.path.join(task_dirs[name], "outputs_custom.npz"),
          os.path.join(staging, goldens),
      )
      config.golden_outputs_uri = goldens
      config.golden_outputs_sha256 = _file_sha256(
          os.path.join(staging, goldens)
      )
      record.configs.append(config)
      result = item.execution_results[name]
      if not record.HasField("environment") and result.HasField("environment"):
        record.environment.CopyFrom(result.environment)
    if kernel_source_path:
      source = _KERNEL_SOURCE_FILENAME.format(
          suffix=os.path.splitext(kernel_source_path)[1]
      )
      shutil.copyfile(kernel_source_path, os.path.join(staging, source))
      record.kernel_source_uri = source
      record.kernel_source_sha256 = _file_sha256(os.path.join(staging, source))
    with open(os.path.join(staging, RECORD_FILENAME), "w") as f:
      f.write(text_format.MessageToString(record))
    if os.path.isdir(record_dir):
      os.rmdir(record_dir)
    os.replace(staging, record_dir)
  except BaseException:
    shutil.rmtree(staging, ignore_errors=True)
    raise
  path = os.path.join(record_dir, RECORD_FILENAME)
  return path, _file_sha256(path)


def save_arrays(path: str, arrays: _Mapping[str, np.ndarray]) -> str:
  """Writes named arrays to an `.npz` file, keeping extension dtypes.

  The file is made in memory first, so that the caller gets the SHA-256 of
  the bytes it meant to write. A process that changes the file afterwards
  cannot change that digest.

  Args:
    path: The file.
    arrays: The arrays by name.

  Returns:
    The SHA-256 of the bytes written, as hex.
  """
  # Any: np.savez takes the arrays as keyword arguments.
  stored: dict[str, Any] = {}
  dtypes: dict[str, str] = {}
  for name, array in arrays.items():
    array = np.asarray(array)
    if compare_lib.needs_bit_view(array.dtype):
      dtypes[name] = array.dtype.name
      array = array.view(np.dtype(f"uint{8 * array.dtype.itemsize}"))
    stored[name] = array
  stored[_DTYPES_KEY] = np.frombuffer(
      json.dumps(dtypes, sort_keys=True).encode("utf-8"), dtype=np.uint8
  )
  buffer = io.BytesIO()
  np.savez(buffer, **stored)
  data = buffer.getvalue()
  with open(path, "wb") as f:
    f.write(data)
  return hashlib.sha256(data).hexdigest()


def load_arrays(path: str | BinaryIO) -> dict[str, np.ndarray]:
  """Reads the arrays that `save_arrays` wrote.

  Args:
    path: The file, or an open binary file.

  Returns:
    The arrays by name, with their dtypes.

  Raises:
    ValueError: If the file names a dtype that is not an ml_dtypes dtype, or
      a stored array does not have the width of its dtype.
  """
  with np.load(path, allow_pickle=False) as data:
    dtypes = {}
    if _DTYPES_KEY in data.files:
      dtypes = json.loads(bytes(data[_DTYPES_KEY]).decode("utf-8"))
    out = {}
    for name in data.files:
      if name == _DTYPES_KEY:
        continue
      array = data[name]
      if name in dtypes:
        dtype = _ml_dtype(dtypes[name])
        if array.dtype.kind != "u" or array.dtype.itemsize != dtype.itemsize:
          raise ValueError(
              f"array {name!r} is stored as {array.dtype.name}, not as the"
              f" bits of {dtype.name}"
          )
        array = array.view(dtype)
      out[name] = array
  return out


def _ml_dtype(name: Any) -> np.dtype:
  """Returns the ml_dtypes dtype of a name that `save_arrays` recorded.

  Args:
    name: The recorded dtype name.

  Returns:
    The dtype.

  Raises:
    ValueError: If the name is not the name of an ml_dtypes dtype.
  """
  found = None
  if isinstance(name, str) and name.isidentifier() and name[0] != "_":
    found = getattr(ml_dtypes, name, None)
  if isinstance(found, type):
    try:
      dtype = np.dtype(found)
    except TypeError:
      dtype = None
    if (
        dtype is not None
        and dtype.name == name
        and compare_lib.needs_bit_view(dtype)
    ):
      return dtype
  raise ValueError(f"{name!r} is not an ml_dtypes dtype")


def save_samples(
    path: str, samples: _Mapping[int, _Sequence[np.ndarray]]
) -> str:
  """Writes the output leaves of each sample position, as goldens are kept.

  Args:
    path: The file.
    samples: The output leaves by sample position.

  Returns:
    The SHA-256 of the bytes written, as hex (see `save_arrays`).
  """
  arrays = {}
  for position, leaves in samples.items():
    for leaf, array in enumerate(leaves):
      arrays[golden_key(position, leaf)] = array
  return save_arrays(path, arrays)


def load_samples(path: str | BinaryIO) -> dict[int, list[np.ndarray]]:
  """Reads the output leaves of each sample position, in leaf order."""
  found: dict[int, dict[int, np.ndarray]] = {}
  for name, array in load_arrays(path).items():
    sample, _, leaf = name[1:].partition("_l")
    if not name.startswith("s") or not sample.isdigit() or not leaf.isdigit():
      continue
    found.setdefault(int(sample), {})[int(leaf)] = array
  return {
      position: [leaves[i] for i in sorted(leaves)]
      for position, leaves in found.items()
  }


def host_inputs_digest(samples: _Sequence[_Sequence[np.ndarray]]) -> str:
  """Returns the digest of host-made inputs, the same on every platform.

  Args:
    samples: Per timed sample, in order, the flattened input leaves.

  Returns:
    The hex SHA-256.
  """
  digest = hashlib.sha256(_INPUT_DIGEST_HEADER)
  for leaves in samples:
    for leaf in leaves:
      array = np.ascontiguousarray(np.asarray(leaf))
      digest.update(f"{array.dtype.name}|{array.shape}\n".encode("utf-8"))
      digest.update(array.tobytes())
  return digest.hexdigest()


def _widened(array: np.ndarray) -> np.ndarray:
  """Returns `array` as complex128 when it is complex, else as float64."""
  array = np.asarray(array)
  return array.astype(np.complex128 if array.dtype.kind == "c" else np.float64)


def _error_stats(
    actual: _Sequence[np.ndarray], expected: _Sequence[np.ndarray]
) -> tuple[float, float, float | None]:
  """Returns the max absolute error, max relative error and SQNR in dB.

  The relative error of a leaf is its max absolute error over the largest
  magnitude of the expected leaf, so that elements near zero do not dominate.
  The SQNR is over every leaf; None when the outputs are identical. The scale
  and the signal use only the finite elements of the expected leaf. A leaf
  with an infinite error has an infinite relative error.

  Equal elements, equal infinities and NaN where the expected leaf has NaN
  count as exact, as in `golden_compare`. Any other NaN or infinity in the
  difference is an infinite error, so a non-finite output never looks exact.

  Args:
    actual: The leaves to measure.
    expected: The leaves they should equal, in the same order and shapes.

  Returns:
    `(max_abs, max_rel, sqnr_db)`.
  """
  max_abs = 0.0
  max_rel = 0.0
  signal = 0.0
  noise = 0.0
  for a, e in zip(actual, expected):
    a64, e64 = _widened(a), _widened(e)
    with np.errstate(invalid="ignore"):
      diff = np.abs(a64 - e64)
    exact = (a64 == e64) | (np.isnan(a64) & np.isnan(e64))
    diff = np.where(exact, 0.0, diff)
    diff = np.where(np.isfinite(diff), diff, math.inf)
    leaf_abs = float(np.max(diff)) if diff.size else 0.0
    finite = np.abs(e64[np.isfinite(e64)])
    scale = float(np.max(finite)) if finite.size else 0.0
    max_abs = max(max_abs, leaf_abs)
    if scale > 0 and math.isfinite(leaf_abs):
      max_rel = max(max_rel, leaf_abs / scale)
    elif leaf_abs > 0:
      max_rel = math.inf
    signal += float(np.sum(finite**2))
    noise += float(np.sum(diff * diff))
  if noise == 0:
    sqnr = None
  elif signal == 0 or not math.isfinite(noise):
    sqnr = -math.inf
  else:
    sqnr = 10.0 * math.log10(signal / noise)
  return max_abs, max_rel, sqnr


def _core_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
  return tuple(d for d in shape if d != 1)


def _aligned(
    actual: _Mapping[int, _Sequence[np.ndarray]],
    expected: _Mapping[int, _Sequence[np.ndarray]],
    positions: _Sequence[int],
) -> tuple[list[list[np.ndarray]], str]:
  """Reshapes each actual leaf to the expected leaf's shape.

  The engine keeps a scalar output as an array of one element, so shapes that
  differ only in dimensions of size 1 are the same output.

  Args:
    actual: The outputs to check, by sample position.
    expected: The outputs they should equal.
    positions: The positions to compare.

  Returns:
    The actual leaves of each position in the expected shapes, and why they
    cannot be compared ("" when they can).
  """
  out = []
  for position in positions:
    a, e = actual[position], expected[position]
    if len(a) != len(e):
      return [], f"sample {position}: {len(a)} output leaves, expected {len(e)}"
    leaves = []
    for leaf, (x, y) in enumerate(zip(a, e)):
      x = np.asarray(x)
      y_shape = np.shape(y)
      if x.shape != y_shape:
        if _core_shape(x.shape) != _core_shape(y_shape):
          return [], (
              f"sample {position} leaf {leaf}: shape {x.shape}, expected"
              f" {y_shape}"
          )
        x = x.reshape(y_shape)
      leaves.append(x)
    out.append(leaves)
  return out, ""


def _ulp_report(
    expected: _Sequence[_Sequence[np.ndarray]],
    actual: _Sequence[_Sequence[np.ndarray]],
    atol: float | None,
    rtol: float | None,
    out: xloop_item_pb2.UlpReport,
) -> None:
  """Fills `out` with the ULP distance of `actual` from `expected`."""
  report = ulp_report_lib.compare_outputs(
      expected, actual, atol=atol, rtol=rtol
  )
  summarize_results_lib.fill_ulp_report(report, out)


def golden_compare(
    candidate: _Mapping[int, _Sequence[np.ndarray]],
    goldens: _Mapping[int, _Sequence[np.ndarray]],
    atol: float,
    rtol: float,
) -> tuple[xloop_item_pb2.GoldenCompare, str]:
  """Compares a role's outputs with the baseline's goldens.

  Args:
    candidate: The role's output leaves of each checked sample position.
    goldens: The goldens of each sample position.
    atol: The item's absolute tolerance.
    rtol: The item's relative tolerance.

  Each sample is compared as `compare_lib.compare_sample` compares outputs:
  the dtypes must be equal, and integer and bool leaves must be exact.

  Returns:
    The comparison, and a note: why `outputs_match` is unset (no common
    sample) or false (the first sample that does not match), else "".
  """
  out = xloop_item_pb2.GoldenCompare()
  positions = sorted(set(candidate) & set(goldens))
  if not positions:
    return out, "golden: no sample of the run has a golden"
  actual, problem = _aligned(candidate, goldens, positions)
  if problem:
    out.outputs_match = False
    return out, f"golden: {problem}"
  expected = [list(goldens[p]) for p in positions]
  flat_actual = list(itertools.chain.from_iterable(actual))
  flat_expected = list(itertools.chain.from_iterable(expected))
  note = ""
  for position, leaves, golden in zip(positions, actual, expected):
    verdict, reason = compare_lib.compare_sample(golden, leaves, rtol, atol)
    if verdict:
      continue
    if verdict is None:
      reason = f"comparison error: {reason}"
    note = f"golden: sample {position}: {reason}"
    break
  out.outputs_match = not note
  max_abs, max_rel, sqnr = _error_stats(flat_actual, flat_expected)
  out.max_abs = max_abs
  out.max_rel = max_rel
  if sqnr is not None:
    out.sqnr_db = sqnr
  _ulp_report(expected, actual, atol, rtol, out.ulp)
  return out, note


def resolve_oracle_device(
    requested: xloop_item_pb2.OracleDevice,
    output_dtypes: _Sequence[str],
) -> xloop_item_pb2.OracleDevice:
  """Returns the oracle mode that a task uses.

  An explicit mode always wins. An unset one is `ORACLE_DEVICE_CPU_F64` when
  every floating-point output leaf of the reference is float32 or wider
  (complex64 and complex128 count as wide), or when no leaf is floating-point
  or the dtypes are unknown. Any narrower floating-point leaf, such as
  bfloat16, float16 or a float8 type, gives `ORACLE_DEVICE_F32_HIGHEST`.

  Args:
    requested: The `OracleDevice` that the item or the run asks for.
    output_dtypes: The dtype names of the reference's output leaves, as its role
      child reports them in `leaf_meta`. Empty when unknown.

  Returns:
    The `OracleDevice` to use: never `ORACLE_DEVICE_UNSPECIFIED`.
  """
  if requested != xloop_item_pb2.OracleDevice.ORACLE_DEVICE_UNSPECIFIED:
    return requested
  if any(
      name not in _WIDE_FLOAT_DTYPES and _is_float_dtype(name)
      for name in output_dtypes
  ):
    return xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST
  return xloop_item_pb2.OracleDevice.ORACLE_DEVICE_CPU_F64


def _is_float_dtype(name: str) -> bool:
  """Returns whether a dtype name is a real or complex floating-point type."""
  try:
    dtype = np.dtype(getattr(ml_dtypes, name, None) or name)
  except TypeError:
    return False  # For example a typed PRNG key, "key<fry>".
  if dtype.kind in "fc":
    return True
  # bfloat16 and the float8 and float4 types of ml_dtypes have kind "V".
  try:
    ml_dtypes.finfo(dtype)
  except (TypeError, ValueError):
    return False
  return True


def oracle_label(
    has_oracle_code: bool, device: xloop_item_pb2.OracleDevice
) -> str:
  """Returns the `OracleError.oracle` of an oracle.

  Args:
    has_oracle_code: The oracle is the item's `oracle_code`, not the reference.
    device: The `OracleDevice` that it ran on.
  """
  if device == xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST:
    return ORACLE_CODE_DEVICE_NAME if has_oracle_code else ORACLE_DEVICE_NAME
  return ORACLE_CODE_NAME if has_oracle_code else ORACLE_NAME


def oracle_error(
    candidate: _Mapping[int, _Sequence[np.ndarray]],
    oracle: _Mapping[int, _Sequence[np.ndarray]],
    oracle_name: str = ORACLE_NAME,
    device: xloop_item_pb2.OracleDevice = (
        xloop_item_pb2.OracleDevice.ORACLE_DEVICE_UNSPECIFIED
    ),
) -> tuple[xloop_item_pb2.OracleError | None, str]:
  """Measures a role's error against an oracle.

  The ULP distance is in the role's own dtype, against the oracle rounded to
  that dtype.

  Args:
    candidate: The role's output leaves of each checked sample position.
    oracle: The outputs of the oracle, in float64 or complex128, by sample
      position.
    oracle_name: Recorded in `OracleError.oracle`; see `oracle_label()`.
    device: Recorded in `OracleError.device`, when set: the `OracleDevice` that
      the oracle ran on.

  Returns:
    The error, or None with a note when no sample can be compared.
  """
  positions = sorted(set(candidate) & set(oracle))
  if not positions:
    return None, "oracle: no checked sample has an oracle output"
  actual, problem = _aligned(candidate, oracle, positions)
  if problem:
    return None, f"oracle: {problem}"
  rounded = [
      [np.asarray(o).astype(np.asarray(a).dtype) for a, o in zip(c, oracle[p])]
      for p, c in zip(positions, actual)
  ]
  flat_actual = list(itertools.chain.from_iterable(actual))
  flat_oracle = list(
      itertools.chain.from_iterable(oracle[p] for p in positions)
  )
  max_abs, max_rel, sqnr = _error_stats(flat_actual, flat_oracle)
  out = xloop_item_pb2.OracleError(
      max_abs=max_abs, max_rel=max_rel, oracle=oracle_name
  )
  if device:
    out.device = device
  if sqnr is not None:
    out.sqnr_db = sqnr
  _ulp_report(rounded, actual, None, None, out.ulp)
  return out, ""


def _geomean(values: _Sequence[float]) -> float:
  return math.exp(sum(math.log(v) for v in values) / len(values))


def _bootstrap_ratio_interval(
    baseline: _Mapping[str, _Sequence[float]],
    candidate: _Mapping[str, _Sequence[float]],
    seed: int,
    iterations: int,
) -> tuple[float, float]:
  """Returns a 95% unpaired bootstrap interval on the ratio of medians.

  Each iteration resamples the times of each platform and config on its own,
  with replacement, and takes the geometric mean over configs of the
  baseline median over the candidate median.

  Args:
    baseline: The baseline's times of each config.
    candidate: The candidate's times of each config.
    seed: The fixed seed.
    iterations: The bootstrap iterations.

  Returns:
    The 2.5th and 97.5th percentiles.
  """
  rng = random.Random(seed)
  ratios = []
  for _ in range(iterations):
    logs = []
    for name in sorted(baseline):
      b, c = baseline[name], candidate[name]
      b_median = statistics.median(rng.choices(b, k=len(b)))
      c_median = statistics.median(rng.choices(c, k=len(c)))
      logs.append(math.log(b_median / c_median))
    ratios.append(math.exp(sum(logs) / len(logs)))
  ratios.sort()
  low = ratios[int(0.025 * (iterations - 1))]
  high = ratios[int(math.ceil(0.975 * (iterations - 1)))]
  return low, high


def cross_platform(
    baseline_us: _Mapping[str, _Sequence[float]],
    candidate_us: _Mapping[str, _Sequence[float]],
    *,
    baseline_platform: int,
    baseline_accelerator: str,
    normalization: str = "NONE",
    seed: int = BOOTSTRAP_SEED,
    iterations: int = BOOTSTRAP_ITERATIONS,
) -> tuple[xloop_item_pb2.CrossPlatform | None, str]:
  """Compares the median times of the baseline and the candidate.

  Samples on two machines cannot be paired, so the interval comes from an
  unpaired bootstrap with a fixed seed. Configs with several samples on both
  sides count with the same weight, through a geometric mean.

  Args:
    baseline_us: The baseline's device times of each config, in us.
    candidate_us: The candidate's device times of each config, in us.
    baseline_platform: An `XLoopRequest.Platform`, e.g. PLATFORM_GPU.
    baseline_accelerator: E.g. "h100".
    normalization: "NONE". This build applies no factor, so "PER_CHIP" and
      "PER_DOLLAR" are not implemented and give None with a note.
    seed: The bootstrap seed.
    iterations: The bootstrap iterations.

  Returns:
    The comparison, or None with a note when no config has positive times on
    both sides or the normalization is not implemented.
  """
  configs = {
      name: (
          [t for t in baseline_us[name] if t > 0 and math.isfinite(t)],
          [t for t in candidate_us.get(name, ()) if t > 0 and math.isfinite(t)],
      )
      for name in baseline_us
  }
  configs = {name: pair for name, pair in configs.items() if all(pair)}
  if not configs:
    return None, "cross-platform: no config has times on both platforms"
  normalization_name = _NORMALIZATION_PREFIX + (normalization or "NONE")
  if normalization_name not in xloop_item_pb2.CrossNormalization.keys():
    return None, f"cross-platform: unknown normalization {normalization!r}"
  if normalization_name not in _IMPLEMENTED_NORMALIZATIONS:
    return None, (
        f"cross-platform: normalization {normalization!r} is not implemented"
    )
  baseline = {name: pair[0] for name, pair in configs.items()}
  candidate = {name: pair[1] for name, pair in configs.items()}
  b_medians = [statistics.median(baseline[n]) for n in sorted(configs)]
  c_medians = [statistics.median(candidate[n]) for n in sorted(configs)]

  low, high = _bootstrap_ratio_interval(baseline, candidate, seed, iterations)
  return (
      xloop_item_pb2.CrossPlatform(
          baseline_platform=xloop_item_pb2.XLoopRequest.Platform.Name(
              baseline_platform
          ),
          baseline_accelerator=baseline_accelerator,
          baseline_median_us=_geomean(b_medians),
          candidate_median_us=_geomean(c_medians),
          ratio=_geomean([b / c for b, c in zip(b_medians, c_medians)]),
          ratio_ci_low=low,
          ratio_ci_high=high,
          normalization=normalization_name,
      ),
      "",
  )


def annotate_result(
    result: xloop_item_pb2.ExecutionResult,
    config: xloop_item_pb2.BaselineConfig,
) -> list[str]:
  """Adds the baseline's facts to a config's result, in place.

  Sets `input_digest_match` of every role's golden comparison from the role's
  `input_sha256`, and copies the baseline's own oracle error into it, so that
  scoring needs nothing else. Each finding is also added to its role's
  `timing_notes`, once, as `baseline: <finding without the role>`.

  Args:
    result: The config's result.
    config: The baseline's config of the same name.

  Returns:
    Findings, one line each: an input digest that does not match.
  """
  findings = []
  for role, role_result in kernel_result_lib.candidate_role_results(result):
    compare = role_result.golden_compare
    match = bool(config.input_digest) and (
        role_result.input_sha256 == config.input_digest
    )
    compare.input_digest_match = match
    if config.HasField("baseline_vs_oracle"):
      compare.baseline_oracle_error.CopyFrom(config.baseline_vs_oracle)
    if not match:
      finding = (
          f"input digest {role_result.input_sha256 or 'unset'} is not"
          f" the baseline's {config.input_digest or 'unset'}"
      )
      role_result.timing_notes.append(f"baseline: {finding}")
      findings.append(f"{role}: {finding}")
  return findings


def _usable_times(times: _Sequence[float]) -> list[float]:
  """Returns the positive, finite times."""
  return [t for t in times if t > 0 and math.isfinite(t)]


def _scored_times(
    item: xloop_item_pb2.XLoopItem,
    baseline: LoadedBaseline,
    scored: _Collection[str],
) -> tuple[dict[str, list[float]], dict[str, list[float]], str]:
  """Returns the times of the scored configs on both platforms.

  Args:
    item: The executed item.
    baseline: The item's baseline.
    scored: The names of the scored configs.

  Returns:
    The baseline's and the candidate's times of each scored config, and why a
    scored config has no usable times ("" when every one has them). A
    candidate config has usable times only when it succeeded and its custom
    role is timed from the trace.
  """
  baseline_us: dict[str, list[float]] = {}
  candidate_us: dict[str, list[float]] = {}
  for name in sorted(scored):
    config = baseline.config(name)
    baseline_us[name] = _usable_times(
        config.device_us if config is not None else ()
    )
    if not baseline_us[name]:
      return {}, {}, f"scored config {name!r} has no baseline times"
    result = item.execution_results.get(name)
    if (
        result is not None
        and result.execution_status == xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
        and result.custom_role_result.timing_source
        == xloop_item_pb2.RoleResult.TIMING_SOURCE_TRACE
    ):
      candidate_us[name] = _usable_times(
          [s.custom_execution_time for s in result.sample_execution_results]
      )
    if not candidate_us.get(name):
      return {}, {}, f"scored config {name!r} has no usable candidate times"
  return baseline_us, candidate_us, ""


def fill_cross_platform(
    item: xloop_item_pb2.XLoopItem,
    baseline: LoadedBaseline,
    normalization: str = "NONE",
    scored: _Collection[str] | None = None,
) -> str:
  """Fills `item.execution_report.cross_platform` from the custom role's times.

  Args:
    item: The executed item.
    baseline: The item's baseline.
    normalization: The policy's normalization name.
    scored: The names of the configs whose times count. Each one needs usable
      times on both platforms, or nothing is filled. None counts every config
      that succeeded and has times on both platforms.

  Returns:
    A note when no comparison could be made, else "".
  """
  if scored is not None:
    baseline_us, candidate_us, problem = _scored_times(item, baseline, scored)
    if problem:
      return f"cross-platform: {problem}"
  else:
    baseline_us = {
        config.name: list(config.device_us)
        for config in baseline.record.configs
        if config.name in item.execution_results
    }
    candidate_us = {
        name: [s.custom_execution_time for s in result.sample_execution_results]
        for name, result in item.execution_results.items()
        if result.execution_status == xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    }
  compare, note = cross_platform(
      baseline_us,
      candidate_us,
      baseline_platform=baseline.record.platform,
      baseline_accelerator=baseline.record.accelerator,
      normalization=normalization or "NONE",
  )
  if compare is not None:
    item.execution_report.cross_platform.CopyFrom(compare)
  return note
