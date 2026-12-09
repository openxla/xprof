"""Writes and reads dumps of kernel inputs, reference outputs and outputs.

A benchmark harness dumps what a kernel read and wrote, so that the parity
gates can run again on real data later (see `sqnr_replay`). A dump directory
holds one record per (kernel, model, sample). A record is two files with the
same stem:

  <stem>.json: the manifest, a JSON object with these keys.
    format: FORMAT.
    version: VERSION.
    kernel: Name of the kernel or task.
    model: Name of the output under test, for example "custom".
    sample: Sample index (an int).
    atol, rtol: The allclose tolerances of the harness, or null.
    note: Free text, for example how the outputs were sharded.
    leaves: One object per output leaf: path (the pytree path, "" for one
      array), dtype and candidate_dtype (dtype names), and shape and
      candidate_shape (lists).
    inputs: One object per input array: path, dtype and shape.
    skipped: One message per leaf or input that the harness did not write,
      for example because it was over a size cap.
  <stem>.npz: the arrays. Leaf i is `reference_<i>` and `candidate_<i>`, and
    input j is `input_<j>`.

NumPy cannot store the ml_dtypes formats (bfloat16, the float8 formats, int4
and others) in an npz file. Such an array is stored as its raw bits, viewed as
an unsigned integer of the same width, and the manifest dtype gives the type
back on load. Arrays of the NumPy bool, integer, float and complex types are
stored as they are.

This module imports only the standard library, NumPy and ml_dtypes, so a
harness that cannot import the xparity package can carry its source inline.

Public API:
  write_record: Writes one record.
  load_records: Reads every record of a directory.
  Record, Leaf: A loaded record and its leaves.
  FORMAT, VERSION: The format name and version in each manifest.
"""

from collections.abc import Iterator, Sequence
import dataclasses
import json
import math
import os
from typing import Any

import ml_dtypes
import numpy as np

FORMAT = "xparity_output_dump"
VERSION = 1

# Dtype kinds that an npz file stores as they are: bool, signed and unsigned
# integers, floats and complex. ml_dtypes types have kind "V".
_NATIVE_KINDS = frozenset("biufc")


@dataclasses.dataclass(frozen=True)
class Leaf:
  """One output leaf of a record.

  Attributes:
    path: The pytree path of the leaf, "" for an output that is one array.
    reference: The reference output.
    candidate: The output under test.
  """

  path: str
  reference: np.ndarray
  candidate: np.ndarray


@dataclasses.dataclass(frozen=True)
class Record:
  """One loaded record.

  Attributes:
    name: The file stem of the record.
    kernel: Name of the kernel or task.
    model: Name of the output under test.
    sample: Sample index.
    leaves: The output leaves.
    inputs: The input arrays.
    atol: The absolute tolerance of the harness, or None.
    rtol: The relative tolerance of the harness, or None.
    note: Free text from the harness.
    skipped: One message per leaf or input that the harness did not write.
  """

  name: str
  kernel: str
  model: str
  sample: int
  leaves: tuple[Leaf, ...]
  inputs: tuple[np.ndarray, ...] = ()
  atol: float | None = None
  rtol: float | None = None
  note: str = ""
  skipped: tuple[str, ...] = ()


def _storable(dt: np.dtype) -> bool:
  """Returns whether the format stores arrays of this dtype."""
  if dt.kind in _NATIVE_KINDS:
    return True
  # ml_dtypes types are of void kind with their own scalar type. Raw void and
  # structured dtypes have np.void as their type.
  return (
      dt.kind == "V"
      and dt.type is not np.void
      and dt.names is None
      and dt.itemsize in (1, 2, 4, 8)
  )


def _dtype(name: Any) -> np.dtype:
  """Returns the dtype of a NumPy or ml_dtypes dtype name.

  Args:
    name: The dtype name from a manifest.

  Raises:
    ValueError: If name is not a string or does not name a dtype that the
      format stores.
  """
  if not isinstance(name, str):
    raise ValueError(f"Dtype name {name!r} is not a string.")
  try:
    dt = np.dtype(name)
  except TypeError:
    try:
      dt = np.dtype(getattr(ml_dtypes, name))
    except (AttributeError, TypeError) as e:
      raise ValueError(f"Unknown dtype name {name!r}.") from e
  if not _storable(dt):
    raise ValueError(f"The dump format does not store dtype {name!r}.")
  return dt


def _encode(arr: np.ndarray) -> np.ndarray:
  """Returns arr in a form that an npz file can store.

  Args:
    arr: A NumPy numeric array, or an ml_dtypes array of 1, 2, 4 or 8 bytes.

  Raises:
    ValueError: For other dtypes (strings, objects, structured arrays).
  """
  if not _storable(arr.dtype):
    raise ValueError(f"The dump format does not store dtype {arr.dtype}.")
  if arr.dtype.kind in _NATIVE_KINDS:
    # The manifest keeps dtype.name, which has no byte order, so the npz
    # file keeps the native byte order.
    if arr.dtype.isnative:
      return arr
    return arr.astype(arr.dtype.newbyteorder("="))
  bits = np.dtype(f"uint{8 * arr.dtype.itemsize}")
  # np.ascontiguousarray returns at least 1-D, so the shape is put back for a
  # 0-D array.
  return np.ascontiguousarray(arr).view(bits).reshape(arr.shape)


def _decode(arr: np.ndarray, name: str, shape: Sequence[int]) -> np.ndarray:
  """Returns a stored array in its manifest dtype and shape."""
  dtype = _dtype(name)
  if arr.dtype != dtype:
    # Only the raw bits that `_encode` writes for an ml_dtypes dtype can be
    # viewed as that dtype. Any other stored dtype does not match the manifest.
    if dtype.kind in _NATIVE_KINDS or arr.dtype != np.dtype(
        f"uint{8 * dtype.itemsize}"
    ):
      raise ValueError(f"Stored dtype {arr.dtype} does not hold {name}.")
    arr = arr.view(dtype)
  if tuple(arr.shape) != tuple(shape):
    raise ValueError(f"Stored shape {arr.shape} is not {tuple(shape)}.")
  return arr


def _tolerance(value: float | None) -> float | None:
  if value is None:
    return None
  value = float(value)
  return value if math.isfinite(value) else None


def write_record(
    directory: str,
    stem: str,
    *,
    kernel: str,
    model: str,
    sample: int,
    leaves: Sequence[tuple[str, np.ndarray, np.ndarray]],
    inputs: Sequence[tuple[str, np.ndarray]] = (),
    atol: float | None = None,
    rtol: float | None = None,
    note: str = "",
    skipped: Sequence[str] = (),
) -> str:
  """Writes one record and returns the path of its manifest.

  Args:
    directory: The dump directory. It is created if it does not exist.
    stem: The file stem of the record, unique in the directory.
    kernel: Name of the kernel or task.
    model: Name of the output under test.
    sample: Sample index.
    leaves: (path, reference, candidate) per output leaf, as host arrays.
    inputs: (path, array) per input, as host arrays.
    atol: The absolute tolerance of the harness, or None.
    rtol: The relative tolerance of the harness, or None.
    note: Free text, for example how the outputs were sharded.
    skipped: One message per leaf or input that the caller did not pass.

  Returns:
    The path of the manifest. The manifest is written last, so a manifest
    always has its arrays.

  Raises:
    ValueError: If stem is not a plain file name.
  """
  if not stem or stem in (".", "..") or os.path.basename(stem) != stem:
    raise ValueError(f"stem={stem!r} must be a plain file name.")
  os.makedirs(directory, exist_ok=True)
  # Any values, because np.savez also takes keyword options.
  arrays: dict[str, Any] = {}
  leaf_meta = []
  for i, (path, ref, cand) in enumerate(leaves):
    ref, cand = np.asarray(ref), np.asarray(cand)
    arrays[f"reference_{i}"] = _encode(ref)
    arrays[f"candidate_{i}"] = _encode(cand)
    leaf_meta.append({
        "path": path,
        "dtype": ref.dtype.name,
        "candidate_dtype": cand.dtype.name,
        "shape": list(ref.shape),
        "candidate_shape": list(cand.shape),
    })
  input_meta = []
  for j, (path, x) in enumerate(inputs):
    x = np.asarray(x)
    arrays[f"input_{j}"] = _encode(x)
    input_meta.append(
        {"path": path, "dtype": x.dtype.name, "shape": list(x.shape)}
    )
  base = os.path.join(directory, stem)
  with open(base + ".npz", "wb") as f:
    np.savez(f, **arrays)
  manifest = {
      "format": FORMAT,
      "version": VERSION,
      "kernel": kernel,
      "model": model,
      "sample": int(sample),
      "atol": _tolerance(atol),
      "rtol": _tolerance(rtol),
      "note": note,
      "leaves": leaf_meta,
      "inputs": input_meta,
      "skipped": list(skipped),
  }
  with open(base + ".json", "w") as f:
    json.dump(manifest, f, indent=1, sort_keys=True)
  return base + ".json"


def _load_record(directory: str, stem: str, manifest: dict[str, Any]) -> Record:
  """Returns the record of one manifest."""
  if manifest.get("version") != VERSION:
    raise ValueError(
        f"{stem}: dump version {manifest.get('version')!r} is not {VERSION}."
    )
  leaves = []
  inputs = []
  # allow_pickle=False also under NumPy versions with another default, because
  # a harness can carry this module inline.
  with np.load(
      os.path.join(directory, stem + ".npz"), allow_pickle=False
  ) as data:
    for i, meta in enumerate(manifest["leaves"]):
      leaves.append(
          Leaf(
              path=str(meta["path"]),
              reference=_decode(
                  data[f"reference_{i}"], meta["dtype"], meta["shape"]
              ),
              candidate=_decode(
                  data[f"candidate_{i}"],
                  meta["candidate_dtype"],
                  meta.get("candidate_shape", meta["shape"]),
              ),
          )
      )
    for j, meta in enumerate(manifest.get("inputs", ())):
      inputs.append(_decode(data[f"input_{j}"], meta["dtype"], meta["shape"]))
  return Record(
      name=stem,
      kernel=str(manifest["kernel"]),
      model=str(manifest["model"]),
      sample=int(manifest["sample"]),
      leaves=tuple(leaves),
      inputs=tuple(inputs),
      atol=_tolerance(manifest.get("atol")),
      rtol=_tolerance(manifest.get("rtol")),
      note=str(manifest.get("note", "")),
      skipped=tuple(str(s) for s in manifest.get("skipped", ())),
  )


def iter_records(directory: str) -> Iterator[Record]:
  """Yields the records of a dump directory one at a time, by file stem.

  Only one record is in memory at a time, so a large dump does not need to fit
  in memory. JSON files that are not dump manifests (another `format` value)
  are ignored.

  Args:
    directory: The dump directory.

  Yields:
    The records.

  Raises:
    ValueError: If a manifest has another version, or its arrays do not match
      it.
  """
  for entry in sorted(os.listdir(directory)):
    stem, ext = os.path.splitext(entry)
    if ext != ".json":
      continue
    with open(os.path.join(directory, entry)) as f:
      manifest = json.load(f)
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
      continue
    yield _load_record(directory, stem, manifest)


def load_records(directory: str) -> list[Record]:
  """Returns every record of a dump directory (see `iter_records`)."""
  return list(iter_records(directory))
