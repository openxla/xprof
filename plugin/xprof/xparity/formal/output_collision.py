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

from collections.abc import Sequence
import dataclasses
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


def _parallel_axes(eqn: Any, rank: int) -> list[int]:
  """Returns the grid axes whose semantics allow parallel execution."""
  params = eqn.params.get("compiler_params")
  semantics = None
  if isinstance(params, dict):
    for value in params.values():
      semantics = getattr(value, "dimension_semantics", None)
      if semantics is not None:
        break
  elif params is not None:
    semantics = getattr(params, "dimension_semantics", None)
  if semantics is None:
    return []
  out = []
  for axis, sem in enumerate(semantics[:rank]):
    name = str(getattr(sem, "value", sem)).lower()
    if "parallel" in name:
      out.append(axis)
  return out


def _is_any_memory_space(block_mapping: Any) -> bool:
  """True if the block lives in the ANY or HBM memory space (manual DMA)."""
  space = getattr(block_mapping.block_aval, "memory_space", None)
  if space is None:
    return False
  text = str(space).lower()
  return text.endswith("any") or "hbm" in text


def _block_dims_supported(block_mapping: Any) -> bool:
  for dim in block_mapping.block_shape:
    if isinstance(dim, (pl.Element, pl.BoundedSlice)):
      return False
  return True


def _grid_points(grid: Sequence[int]) -> np.ndarray:
  """Returns all grid points as an int32 array of shape (n, rank)."""
  if not grid:
    return np.zeros((1, 0), dtype=np.int32)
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
  return np.stack(
      [np.broadcast_to(np.asarray(o), (points.shape[0],)) for o in outs],
      axis=1,
  )


def _first_collision(
    blocks: np.ndarray, parallel: np.ndarray
) -> tuple[int, int] | None:
  """Finds two rows with equal `blocks` rows and different `parallel` rows.

  Args:
    blocks: (n, k) block indices per grid point.
    parallel: (n, p) parallel-axis coordinates per grid point.

  Returns:
    The row indices of one colliding pair, or None if no two rows share a
    block with different parallel coordinates.
  """
  if blocks.shape[0] < 2:
    return None
  _, block_ids = np.unique(blocks, axis=0, return_inverse=True)
  _, par_ids = np.unique(parallel, axis=0, return_inverse=True)
  block_ids = block_ids.reshape(-1)
  par_ids = par_ids.reshape(-1)
  order = np.lexsort((par_ids, block_ids))
  same_block = block_ids[order][1:] == block_ids[order][:-1]
  diff_par = par_ids[order][1:] != par_ids[order][:-1]
  hits = np.nonzero(same_block & diff_par)[0]
  if hits.size == 0:
    return None
  k = int(hits[0])
  return int(order[k]), int(order[k + 1])


def _check_output(
    eqn: Any,
    out_index: int,
    block_mapping: Any,
    grid: tuple[int, ...],
    parallel_axes: list[int],
    points: np.ndarray,
    num_index_operands: int,
    site: jaxpr_util.Site,
    scope: findings.Scope,
) -> _OutputResult:
  """Checks one output of one `pallas_call` for parallel block collisions."""
  del eqn
  if _is_any_memory_space(block_mapping):
    return _OutputResult(
        findings.Verdict.OUT_OF_SCOPE,
        reason=f"output{out_index}_any_memory_space",
    )
  if not _block_dims_supported(block_mapping):
    return _OutputResult(
        findings.Verdict.UNKNOWN,
        reason=f"output{out_index}_element_indexed_dims",
    )
  index_map = block_mapping.index_map_jaxpr
  open_map = jaxpr_util.as_jaxpr(index_map)
  if open_map is None:
    return _OutputResult(
        findings.Verdict.UNKNOWN,
        reason=f"output{out_index}_index_map_not_a_jaxpr",
    )
  if num_index_operands or len(open_map.invars) != len(grid):
    return _OutputResult(
        findings.Verdict.UNKNOWN,
        reason=f"output{out_index}_scalar_prefetch_index_map",
    )
  try:
    blocks = _eval_index_map(block_mapping, points)
  # Index maps are user code, so any failure means the check cannot decide.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return _OutputResult(
        findings.Verdict.UNKNOWN,
        reason=f"output{out_index}_index_map_eval_error:{type(e).__name__}",
    )
  pair = _first_collision(blocks, points[:, parallel_axes])
  if pair is None:
    return _OutputResult(findings.Verdict.BOUNDED_PASS)
  a, b = pair
  call = site.pallas_call or jaxpr_util.pallas_call_name(site.eqn)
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
      location=f"{site.path} output {out_index} ({call})",
      message=(
          f"Grid points {points[a].tolist()} and {points[b].tolist()} differ"
          f" on parallel axes {parallel_axes} but both write output"
          f" {out_index} block {blocks[a].tolist()}. Mark the axis"
          " 'arbitrary' if it is a reduction, or fix the output index map."
      ),
      witness={
          "output_index": out_index,
          "grid": list(grid),
          "parallel_axes": parallel_axes,
          "grid_point_a": points[a].tolist(),
          "grid_point_b": points[b].tolist(),
          "block_index": blocks[a].tolist(),
          "block_shape": jaxpr_util.shape_string(block_mapping.block_aval),
      },
  )
  return _OutputResult(findings.Verdict.FINDING, finding=finding)


def _check_call(
    site: jaxpr_util.Site, scope: findings.Scope, limit: int
) -> tuple[list[findings.Verdict], list[findings.Finding], list[str]]:
  """Checks every output of one `pallas_call`.

  Args:
    site: The `pallas_call` equation and its path.
    scope: Shapes, target and assumptions of the run.
    limit: Largest grid that is enumerated.

  Returns:
    The verdict of each output, the findings, and the reasons.
  """
  eqn = site.eqn
  name = jaxpr_util.pallas_call_name(eqn)
  if eqn.params.get("mesh") is not None:
    return [findings.Verdict.OUT_OF_SCOPE], [], [f"{name}:mesh_pallas_call"]
  grid_mapping = eqn.params["grid_mapping"]
  raw_grid = tuple(grid_mapping.grid)
  if not all(isinstance(d, (int, np.integer)) for d in raw_grid):
    return [findings.Verdict.UNKNOWN], [], [f"{name}:dynamic_grid"]
  grid = tuple(int(d) for d in raw_grid)
  parallel_axes = _parallel_axes(eqn, len(grid))
  if not parallel_axes:
    return [findings.Verdict.BOUNDED_PASS], [], [f"{name}:no_parallel_axes"]
  size = int(np.prod(grid)) if grid else 1
  if size > limit:
    return (
        [findings.Verdict.UNKNOWN],
        [],
        [f"{name}:grid_size_{size}_over_limit"],
    )
  points = _grid_points(grid)
  start = grid_mapping.num_inputs
  outputs = grid_mapping.block_mappings[
      start : start + grid_mapping.num_outputs
  ]
  verdicts, found, reasons = [], [], []
  for k, block_mapping in enumerate(outputs):
    result = _check_output(
        eqn,
        k,
        block_mapping,
        grid,
        parallel_axes,
        points,
        grid_mapping.num_index_operands,
        site,
        scope,
    )
    verdicts.append(result.verdict)
    if result.finding is not None:
      found.append(result.finding)
    if result.reason:
      reasons.append(f"{name}:{result.reason}")
  return verdicts, found, reasons


def run(
    closed_jaxpr: Any,
    scope: findings.Scope,
    *,
    enumeration_limit: int = DEFAULT_ENUMERATION_LIMIT,
) -> findings.CheckResult:
  """Runs the collision check on every `pallas_call` of a traced kernel.

  Args:
    closed_jaxpr: The traced kernel wrapper (`jaxpr_util.trace`).
    scope: Shapes, target and assumptions of the run.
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
        site, scope, enumeration_limit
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
