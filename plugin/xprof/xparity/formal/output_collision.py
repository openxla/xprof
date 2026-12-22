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
"""output_collision: two parallel grid points must not write one output block.

For each `pallas_call`, the check evaluates every output BlockSpec index map at
every point of the grid, vectorized with `jax.vmap`. Two grid points that
differ on a grid axis marked parallel (`parallel`, `core_parallel` or
`subcore_parallel` in `dimension_semantics`) and map to the same output block
form a write race: parallel axes may run on different cores, each core keeps
its own copy of the block, and the last write wins.

The enumeration is exact for the traced shapes. It covers outputs with blocked
or squeezed dimensions. It does not cover outputs in the ANY memory space
(written by manual DMA), index maps that read scalar-prefetch operands,
element-indexed dimensions, dynamic grids, or `pallas_call`s built from a
mesh. Those parts are listed in `reasons`. Grids larger than the enumeration
limit give UNKNOWN.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
import time
from typing import Any

import jax
from jax.experimental import pallas as pl
import numpy as np

from xprof.xparity.formal import findings
from xprof.xparity.formal import jaxpr_util

CHECK = "output_collision"

# 4M grid points use about 100 MB of index arrays for a 4-D output.
DEFAULT_ENUMERATION_LIMIT = 1 << 22


@dataclasses.dataclass(frozen=True)
class _OutputResult:
  verdict: findings.Verdict
  finding: findings.Finding | None = None
  reason: str = ""


# Supported Pallas block dimension classes on the active JAX version.
_SUPPORTED_BLOCK_DIMS = tuple(
    cls
    for cls in (getattr(pl, "Blocked", None), getattr(pl, "Squeezed", None))
    if cls is not None
)
_PARALLEL_SEMANTICS = frozenset({
    "parallel",
    "core_parallel",
    "subcore_parallel",
})
_NON_PARALLEL_SEMANTICS = frozenset({"arbitrary", "sequential"})


def _semantics_from_params(params: Any) -> Any | None:
  """Extracts `dimension_semantics` from `compiler_params`."""
  if params is None:
    return None
  if isinstance(params, Mapping):
    direct = params.get("dimension_semantics")
    if direct is not None:
      return direct
    for value in params.values():
      if isinstance(value, Mapping):
        nested = value.get("dimension_semantics")
        if nested is not None:
          return nested
      else:
        nested = getattr(value, "dimension_semantics", None)
        if nested is not None:
          return nested
    return None
  return getattr(params, "dimension_semantics", None)


def _parallel_axes(
    semantics: Any, rank: int, vmapped_dims: Sequence[int] = ()
) -> list[int] | None:
  """Returns the grid axes whose semantics allow parallel execution.

  `jax.vmap` adds grid axes and lists them in `vmapped_dims` without changing
  `dimension_semantics`. Like the TPU lowering, this treats every vmapped axis
  as parallel and maps `dimension_semantics` onto the other axes in order.

  Args:
    semantics: The `dimension_semantics` of the `pallas_call`
      (`_semantics_from_params`), or None when it is not set.
    rank: The number of grid axes.
    vmapped_dims: The grid axes that `jax.vmap` added.

  Returns:
    Sorted parallel grid axis indices, or None when `dimension_semantics` is a
    bare string/bytes, is not iterable, its length differs from the number of
    non-vmapped grid axes, or it contains an unrecognized semantics entry.
  """
  vmapped = sorted({int(d) for d in vmapped_dims if 0 <= int(d) < rank})
  out = list(vmapped)
  if semantics is not None:
    if isinstance(semantics, (str, bytes)):
      return None
    try:
      sem_tuple = tuple(semantics)
    except TypeError:
      return None
    others = [axis for axis in range(rank) if axis not in vmapped]
    try:
      pairs = list(zip(others, sem_tuple, strict=True))
    except ValueError:
      return None
    for axis, sem in pairs:
      if sem is None:
        continue
      name = str(getattr(sem, "value", sem)).lower()
      if name in _PARALLEL_SEMANTICS:
        out.append(axis)
      elif name not in _NON_PARALLEL_SEMANTICS:
        return None
  return sorted(out)


def _is_any_memory_space(block_mapping: Any) -> bool:
  """True if the block is not windowed: ANY, HBM or semaphore memory.

  The TPU lowering does not window these operands. The kernel moves their
  data by hand, so the index map does not say which block a grid point
  writes. A `CoreMemorySpace` adds `@<core_type>` to the name.

  Args:
    block_mapping: The block mapping of one operand.

  Returns:
    True for the ANY, HBM and semaphore memory spaces.
  """
  space = getattr(block_mapping.block_aval, "memory_space", None)
  if space is None:
    return False
  text = str(space).lower().split("@", 1)[0]
  return text.endswith("any") or "hbm" in text or "semaphore" in text


def _block_dims_supported(block_mapping: Any) -> bool:
  """Returns whether every block dimension is blocked, squeezed, or static int."""
  for dim in block_mapping.block_shape:
    if dim is None:
      continue
    if isinstance(dim, (int, np.integer)) and not isinstance(dim, bool):
      continue
    if _SUPPORTED_BLOCK_DIMS and isinstance(dim, _SUPPORTED_BLOCK_DIMS):
      continue
    return False
  return True


def _grid_points(grid: Sequence[int]) -> np.ndarray:
  """Returns all grid points as an int32 array of shape (n, rank)."""
  if not grid:
    return np.zeros((1, 0), dtype=np.int32)
  if any(d < 0 for d in grid):
    raise ValueError(f"grid dimensions must be non-negative, got {tuple(grid)}")
  if any(d == 0 for d in grid):
    return np.zeros((0, len(grid)), dtype=np.int32)
  mesh = np.meshgrid(
      *[np.arange(d, dtype=np.int32) for d in grid], indexing="ij"
  )
  return np.stack([m.reshape(-1) for m in mesh], axis=1)


def _eval_index_map(block_mapping: Any, points: np.ndarray) -> np.ndarray:
  """Evaluates an index map at every grid point. Returns (n, out_rank)."""
  index_map = block_mapping.index_map_jaxpr

  def one(*coords):
    return jaxpr_util.eval_closed(index_map, *coords)

  with jax.default_device(jax.devices("cpu")[0]):
    columns = [points[:, k] for k in range(points.shape[1])]
    outs = jax.jit(jax.vmap(one))(*columns)
  if not outs:
    # A 0-D output has one block, so every grid point writes block ().
    return np.zeros((points.shape[0], 0), dtype=np.int32)
  return np.stack(
      [np.broadcast_to(np.asarray(o), (points.shape[0],)) for o in outs],
      axis=1,
  )


def _first_collision(
    blocks: np.ndarray, par_ids: np.ndarray
) -> tuple[int, int] | None:
  """Finds two rows with equal `blocks` rows and different `par_ids` values.

  Args:
    blocks: (n, k) block indices per grid point.
    par_ids: 1-D array of length n encoding the parallel-axis coordinates per
      grid point.

  Returns:
    The row indices of one colliding pair, or None if no two rows share a
    block with different parallel coordinates.
  """
  if blocks.shape[0] < 2:
    return None
  if blocks.shape[1] == 0:
    hits = np.nonzero(par_ids != par_ids[0])[0]
    if hits.size == 0:
      return None
    return 0, int(hits[0])
  order = np.lexsort((par_ids, *blocks.T[::-1]))
  sorted_blocks = blocks[order]
  sorted_par = par_ids[order]
  same_block = np.all(sorted_blocks[1:] == sorted_blocks[:-1], axis=1)
  diff_par = sorted_par[1:] != sorted_par[:-1]
  hits = np.nonzero(same_block & diff_par)[0]
  if hits.size == 0:
    return None
  k = int(hits[0])
  return int(order[k]), int(order[k + 1])


def _static_output_result(
    out_index: int,
    block_mapping: Any,
    grid_rank: int,
    num_index_operands: int,
) -> _OutputResult | None:
  """Returns a verdict without grid enumeration if an output is ineligible."""
  if _is_any_memory_space(block_mapping):
    return _OutputResult(
        findings.Verdict.OUT_OF_SCOPE,
        reason=f"output{out_index}_any_memory_space",
    )
  if not _block_dims_supported(block_mapping):
    return _OutputResult(
        findings.Verdict.UNKNOWN,
        reason=f"output{out_index}_unsupported_block_dims",
    )
  index_map = block_mapping.index_map_jaxpr
  open_map = jaxpr_util.as_jaxpr(index_map)
  if open_map is None:
    return _OutputResult(
        findings.Verdict.UNKNOWN,
        reason=f"output{out_index}_index_map_not_a_jaxpr",
    )
  if num_index_operands or len(open_map.invars) != grid_rank:
    return _OutputResult(
        findings.Verdict.UNKNOWN,
        reason=f"output{out_index}_scalar_prefetch_index_map",
    )
  return None


def _check_output(
    call_name: str,
    out_index: int,
    block_mapping: Any,
    grid: tuple[int, ...],
    parallel_axes: list[int],
    points: np.ndarray,
    par_ids: np.ndarray,
    site: jaxpr_util.Site,
    scope: findings.Scope,
) -> _OutputResult:
  """Checks one eligible output of one `pallas_call` for collisions."""
  try:
    blocks = _eval_index_map(block_mapping, points)
  # Index maps are user code, so any failure means the check cannot decide.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return _OutputResult(
        findings.Verdict.UNKNOWN,
        reason=findings.format_error(
            f"output{out_index}_index_map_eval_error", e
        ),
    )
  pair = _first_collision(blocks, par_ids)
  if pair is None:
    return _OutputResult(findings.Verdict.BOUNDED_PASS)
  a, b = pair
  differing_axes = [
      axis for axis in parallel_axes if points[a, axis] != points[b, axis]
  ]
  finding = findings.Finding(
      check=CHECK,
      rule="parallel_output_block_collision",
      severity=findings.Severity.ERROR,
      scope=dataclasses.replace(
          scope,
          grid=grid,
          assumptions=scope.assumptions
          + ("grid axes marked parallel may run on different cores",),
      ),
      location=f"{site.path} output {out_index} ({call_name})",
      message=(
          f"Grid points {points[a].tolist()} and {points[b].tolist()} differ"
          f" on parallel axes {differing_axes} but both write output"
          f" {out_index} block {blocks[a].tolist()}. Mark the axis"
          " 'arbitrary' if it is a reduction, or fix the output index map."
      ),
      witness={
          "output_index": out_index,
          "grid": list(grid),
          "parallel_axes": list(parallel_axes),
          "grid_point_a": points[a].tolist(),
          "grid_point_b": points[b].tolist(),
          "block_index": blocks[a].tolist(),
          "block_shape": jaxpr_util.shape_string(block_mapping.block_aval),
      },
  )
  return _OutputResult(findings.Verdict.FINDING, finding=finding)


# The verdict of each output, the findings, and the reasons of one call.
_CallResult = tuple[list[findings.Verdict], list[findings.Finding], list[str]]


@dataclasses.dataclass(frozen=True)
class _Grid:
  """The static grid of one `pallas_call` and its parallel axes."""

  shape: tuple[int, ...]
  parallel_axes: list[int]


def _stop(verdict: findings.Verdict, name: str, reason: str) -> _CallResult:
  """Returns the result of a call that the check stops on, with one reason."""
  return [verdict], [], [f"{name}:{reason}"]


def _resolve_grid_and_parallel_axes(
    eqn: Any, name: str, *, is_tpu_target: bool
) -> _Grid | _CallResult:
  """Reads the static grid and the parallel axes of one `pallas_call`.

  Args:
    eqn: The `pallas_call` equation.
    name: The name of the `pallas_call`, for the reasons.
    is_tpu_target: Whether the target is a TPU. Only the TPU lowering reads
      `dimension_semantics` and runs the grid in order when it is not set.

  Returns:
    The grid, or the result of the call when the check cannot model it.
  """
  if eqn.params.get("mesh") is not None:
    return _stop(findings.Verdict.OUT_OF_SCOPE, name, "mesh_pallas_call")
  grid_mapping = eqn.params["grid_mapping"]
  raw_grid = tuple(grid_mapping.grid)
  if not all(
      isinstance(d, (int, np.integer)) and not isinstance(d, bool)
      for d in raw_grid
  ):
    return _stop(findings.Verdict.UNKNOWN, name, "dynamic_grid")
  grid = tuple(int(d) for d in raw_grid)
  if any(d < 0 for d in grid):
    return _stop(findings.Verdict.UNKNOWN, name, "invalid_grid")
  semantics = _semantics_from_params(eqn.params.get("compiler_params"))
  # Other backends, for example GPU, may run every grid axis in parallel
  # when `dimension_semantics` is not set, so the check cannot model them.
  if not is_tpu_target and semantics is None:
    return _stop(
        findings.Verdict.OUT_OF_SCOPE,
        name,
        "non_tpu_target_missing_dimension_semantics",
    )
  parallel_axes = _parallel_axes(
      semantics, len(grid), getattr(grid_mapping, "vmapped_dims", ())
  )
  if parallel_axes is None:
    return _stop(findings.Verdict.UNKNOWN, name, "dimension_semantics_mismatch")
  return _Grid(shape=grid, parallel_axes=parallel_axes)


def _partition_eligible_outputs(
    name: str, outputs: Sequence[Any], grid_rank: int, num_index_operands: int
) -> tuple[list[tuple[int, Any]], _CallResult]:
  """Splits the outputs into those to enumerate and those decided statically.

  Args:
    name: The name of the `pallas_call`, for the reasons.
    outputs: The block mappings of the outputs.
    grid_rank: The number of grid axes.
    num_index_operands: The number of scalar-prefetch operands.

  Returns:
    The (index, block mapping) of each output to enumerate, and the result
    of the outputs that need no enumeration.
  """
  eligible: list[tuple[int, Any]] = []
  verdicts: list[findings.Verdict] = []
  reasons: list[str] = []
  for k, block_mapping in enumerate(outputs):
    static_res = _static_output_result(
        k, block_mapping, grid_rank, num_index_operands
    )
    if static_res is None:
      eligible.append((k, block_mapping))
      continue
    verdicts.append(static_res.verdict)
    if static_res.reason:
      reasons.append(f"{name}:{static_res.reason}")
  return eligible, (verdicts, [], reasons)


def _check_eligible_outputs(
    name: str,
    eligible: Sequence[tuple[int, Any]],
    grid: _Grid,
    limit: int,
    site: jaxpr_util.Site,
    scope: findings.Scope,
) -> _CallResult:
  """Enumerates the grid and checks each eligible output for collisions.

  Args:
    name: The name of the `pallas_call`, for the reasons.
    eligible: The (index, block mapping) of each output to enumerate.
    grid: The grid and its parallel axes.
    limit: Largest grid that is enumerated.
    site: The `pallas_call` equation and its path.
    scope: Shapes, target and assumptions of the run.

  Returns:
    The result of the eligible outputs.
  """
  shape, parallel_axes = grid.shape, grid.parallel_axes
  # Python integers do not overflow, so a huge grid cannot pass the limit.
  size = math.prod(shape)
  if size == 0:
    return _stop(findings.Verdict.BOUNDED_PASS, name, "empty_grid")
  # With extent 1 on every parallel axis, all grid points share one parallel
  # coordinate, so no two of them can collide.
  if all(shape[a] == 1 for a in parallel_axes):
    return _stop(findings.Verdict.BOUNDED_PASS, name, "singleton_parallel_axes")
  if size > limit:
    return _stop(findings.Verdict.UNKNOWN, name, f"grid_size_{size}_over_limit")
  points = _grid_points(shape)
  par_ids = np.ravel_multi_index(
      tuple(points[:, a] for a in parallel_axes),
      tuple(shape[a] for a in parallel_axes),
  )
  verdicts: list[findings.Verdict] = []
  found: list[findings.Finding] = []
  reasons: list[str] = []
  for k, block_mapping in eligible:
    result = _check_output(
        name,
        k,
        block_mapping,
        shape,
        parallel_axes,
        points,
        par_ids,
        site,
        scope,
    )
    verdicts.append(result.verdict)
    if result.finding is not None:
      found.append(result.finding)
    if result.reason:
      reasons.append(f"{name}:{result.reason}")
  return verdicts, found, reasons


def _check_call(
    site: jaxpr_util.Site,
    scope: findings.Scope,
    limit: int,
    *,
    is_tpu_target: bool,
) -> _CallResult:
  """Checks every output of one `pallas_call`.

  Args:
    site: The `pallas_call` equation and its path.
    scope: Shapes, target and assumptions of the run.
    limit: Largest grid that is enumerated.
    is_tpu_target: Whether the target is a TPU. Only the TPU lowering reads
      `dimension_semantics` and runs the grid in order when it is not set.

  Returns:
    The verdict of each output, the findings, and the reasons.
  """
  eqn = site.eqn
  name = jaxpr_util.pallas_call_name(eqn)
  grid = _resolve_grid_and_parallel_axes(eqn, name, is_tpu_target=is_tpu_target)
  if not isinstance(grid, _Grid):
    return grid
  if not grid.parallel_axes:
    return _stop(findings.Verdict.BOUNDED_PASS, name, "no_parallel_axes")
  grid_mapping = eqn.params["grid_mapping"]
  start = grid_mapping.num_inputs
  outputs = grid_mapping.block_mappings[
      start : start + grid_mapping.num_outputs
  ]
  if not outputs:
    return _stop(findings.Verdict.OUT_OF_SCOPE, name, "no_outputs")
  eligible, (verdicts, found, reasons) = _partition_eligible_outputs(
      name, outputs, len(grid.shape), grid_mapping.num_index_operands
  )
  if eligible:
    more_verdicts, more_found, more_reasons = _check_eligible_outputs(
        name, eligible, grid, limit, site, scope
    )
    verdicts.extend(more_verdicts)
    found.extend(more_found)
    reasons.extend(more_reasons)
  return verdicts, found, reasons


def run(
    closed_jaxpr: Any,
    scope: findings.Scope,
    *,
    is_tpu_target: bool,
    enumeration_limit: int = DEFAULT_ENUMERATION_LIMIT,
) -> findings.CheckResult:
  """Runs the collision check on every `pallas_call` of a traced kernel.

  Args:
    closed_jaxpr: The traced kernel wrapper (`jaxpr_util.trace`).
    scope: Shapes, target and assumptions of the run.
    is_tpu_target: Whether the target is a TPU. On other targets a `pallas_call`
      without `dimension_semantics` is OUT_OF_SCOPE.
    enumeration_limit: Largest grid (number of points) that is enumerated.

  Returns:
    FINDING if two parallel grid points share an output block. OUT_OF_SCOPE if
    the kernel has no `pallas_call` or no output the check can model.
  """
  start = time.monotonic()
  calls = jaxpr_util.pallas_calls(closed_jaxpr)
  if not calls:
    return findings.CheckResult(
        check=CHECK,
        verdict=findings.Verdict.OUT_OF_SCOPE,
        scope=scope,
        reasons=("no_pallas_call",),
        elapsed_s=time.monotonic() - start,
    )
  verdicts: list[findings.Verdict] = []
  found: list[findings.Finding] = []
  reasons: list[str] = []
  for site in calls:
    call_verdicts, call_findings, call_reasons = _check_call(
        site, scope, enumeration_limit, is_tpu_target=is_tpu_target
    )
    verdicts.extend(call_verdicts)
    found.extend(call_findings)
    reasons.extend(call_reasons)
  return findings.CheckResult(
      check=CHECK,
      verdict=findings.combine_verdicts(verdicts),
      scope=scope,
      findings=tuple(found),
      reasons=tuple(reasons),
      elapsed_s=time.monotonic() - start,
  )
