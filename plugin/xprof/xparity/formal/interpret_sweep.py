"""interpret_sweep: run the kernel in Pallas TPU interpret mode on CPU.

The passes are adapted from earlier work on CPU-only static and interpret
verification of Pallas kernels. Each run executes the kernel wrapper once
under `pltpu.force_tpu_interpret_mode` on the CPU device.

  strict     Race detection on, out-of-bounds reads raise, uninitialized
             memory filled with NaN, DMAs run when waited on. Each DMA gets
             its own entry in the race detector's vector clocks, so a wait on
             a semaphore that a different copy signaled does not hide a race.
  zero_init  The same schedule with uninitialized memory filled with zeros.
             If an output differs from the strict run, and no input holds
             NaN, the kernel reads memory it did not write
             (`uninitialized_read`).
  schedules  Eager and on-wait DMA execution, and several seeds for the order
             of parallel grid points. An output that is not bitwise equal to
             the zero_init run depends on the schedule
             (`schedule_dependent_output`).

An exception in any run maps to a rule by its message: `out_of_bounds_access`,
`data_race`, `semaphore_or_dma_error` or `output_block_revisit`. An exception
that matches no rule gives UNKNOWN, because it is not evidence of a kernel bug.

Interpret mode models one TPU core, and the verdict covers the given inputs
only. A single run cannot be interrupted, so the budget is checked between
runs.

Reduced grid. Interpret mode runs the kernel body once per grid point, so
large inputs can take minutes per run. With `reduce_grid`, the check looks for
smaller inputs that give the same kernel: every `pallas_call` must keep its
kernel body, block shapes, index maps, dimension semantics and scratch
shapes, and only its grid may get smaller. Each grid axis with at least 2
points keeps at least 2. Float inputs are cut to the smaller shape. Other
inputs keep their values and shapes. The sweep runs on the reduced inputs
first. Then it runs at full size if the reduced run times say that the full
sweep fits in the budget left. A full-size sweep that finishes gives the
result. Otherwise the reduced result is returned, and its scope names the
reduced grid and input shapes.

Vmapped kernels. `jax.vmap` adds grid axes to a `pallas_call` but keeps its
`dimension_semantics`. The TPU lowering marks the added axes parallel.
Interpret mode does not, and fails on the length mismatch. For such kernels
each run traces the wrapper, applies the lowering rule to the semantics, and
runs the edited program. The scope records this as an assumption.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import inspect
import re
import time
from typing import Any, Literal

from absl import logging
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import findings
from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import kernel_loader

CHECK = "interpret_sweep"
DEFAULT_SEEDS = (0, 1, 2)
# Vector clock entries for DMAs in the strict run, one per DMA started. With
# exact entries the race detector sees every DMA as its own thread, so it
# finds races between a DMA and code that waited on a shared semaphore for a
# different copy of the same size.
DEFAULT_EXACT_DMA_SLOTS = 1024

_MESSAGE_CHARS = 300
_REASON_CHARS = 200
# Longest kernel text line quoted in a debug log of a rejected trial trace.
_DEBUG_LINE_CHARS = 160
# Smallest axis size that the search for a reduced shape tries to shrink.
_MIN_REDUCIBLE_SIZE = 4
# Most traces that the search for a reduced grid may run.
_MAX_REDUCTION_TRACES = 32

# Messages raised by Pallas TPU interpret mode. The exception that reaches the
# caller is often a runtime error that wraps the original one, so the rules
# match the message text, not the exception type.
_OUT_OF_BOUNDS_RE = re.compile(
    r"Out-of-bounds (?:masked swap|swap|read|write|block index)"
    r"|is (?:entirely|\(at least partially\)) out of bounds"
)
_RACE_RE = re.compile(r"RACE DETECTED")
_SEMAPHORE_OR_DMA_RE = re.compile(
    r"\bdeadlock"
    r"|Semaphore \d+ occurs as both fixed-id and internal"
    r"|Semaphore \d+ has non-zero count",
    re.IGNORECASE,
)
_REVISIT_RE = re.compile(r"Revisited block .* of output \d+ in iteration")
_SLOTS_EXHAUSTED_RE = re.compile(r"exact_dma_clock_slots=\d+ exhausted")

# Whether this JAX version accepts `InterpretParams(exact_dma_clock_slots=)`.
_HAS_EXACT_DMA_SLOTS = (
    "exact_dma_clock_slots" in inspect.signature(
        pltpu.InterpretParams
    ).parameters
)
# The last line of a wrapped traceback names the original exception.
_INNER_ERROR_RE = re.compile(r"^[\w.]*(?:Error|Exception): ")

_EXCEPTION_RULES = (
    (
        _OUT_OF_BOUNDS_RE,
        "out_of_bounds_access",
        "Interpret mode raised an out-of-bounds access in the {run} run.",
    ),
    (
        _RACE_RE,
        "data_race",
        (
            "The race detector found two unordered accesses to one buffer in"
            " the {run} run."
        ),
    ),
    (
        _SEMAPHORE_OR_DMA_RE,
        "semaphore_or_dma_error",
        "Interpret mode raised a semaphore or DMA error in the {run} run.",
    ),
    (
        _REVISIT_RE,
        "output_block_revisit",
        (
            "The kernel returns to an output block after it moved to another"
            " block in the {run} run. The block is not read back, so the"
            " earlier result is lost."
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class _Run:
  """One interpret run: its name and the schedule it uses."""

  name: str
  dma_execution_mode: Literal["eager", "on_wait"]
  seed: int
  uninitialized_memory: Literal["nan", "zero"] = "zero"
  detect_races: bool = True
  exact_dma_slots: int | None = None

  @property
  def label(self) -> str:
    return f"{self.name}:{self.dma_execution_mode}:seed={self.seed}"

  def params(self) -> pltpu.InterpretParams:
    kwargs: dict[str, Any] = {}
    if self.detect_races and self.exact_dma_slots is not None:
      kwargs["exact_dma_clock_slots"] = self.exact_dma_slots
    return pltpu.InterpretParams(
        detect_races=self.detect_races,
        on_race="raise",
        out_of_bounds_reads="raise",
        uninitialized_memory=self.uninitialized_memory,
        dma_execution_mode=self.dma_execution_mode,
        random_seed=self.seed,
        **kwargs,
    )


@dataclasses.dataclass(frozen=True)
class _Outcome:
  """Outputs of one run, or the exception it raised."""

  leaves: Sequence[np.ndarray] | None
  error: Exception | None


def _concrete_args(
    example_args: Sequence[Any], seed: int
) -> tuple[list[Any], bool]:
  """Replaces `jax.ShapeDtypeStruct` values with seeded random arrays.

  Args:
    example_args: Arrays, `jax.ShapeDtypeStruct` values or other values.
    seed: Seed for the random arrays.

  Returns:
    The arguments, and True if any of them was made at random.
  """
  abstract = [a for a in example_args if isinstance(a, jax.ShapeDtypeStruct)]
  if not abstract:
    return list(example_args), False
  made = iter(
      kernel_loader.random_args([(a.shape, a.dtype) for a in abstract], seed)
  )
  return [
      next(made) if isinstance(a, jax.ShapeDtypeStruct) else a
      for a in example_args
  ], True


def _is_inexact(dtype: Any) -> bool:
  return bool(jnp.issubdtype(dtype, jnp.inexact))


def _nan_mask(x: np.ndarray) -> np.ndarray:
  if not _is_inexact(x.dtype):
    return np.zeros(x.shape, dtype=bool)
  if jnp.issubdtype(x.dtype, jnp.complexfloating):
    return np.isnan(x)
  return np.isnan(x.astype(np.float32))


def _has_nan_input(args: Sequence[Any]) -> bool:
  for a in args:
    if (
        hasattr(a, "shape")
        and hasattr(a, "dtype")
        and _nan_mask(np.asarray(a)).any()
    ):
      return True
  return False


def _diff_mask(
    a: np.ndarray, b: np.ndarray, *, nan_equal: bool
) -> np.ndarray | None:
  """Compares two outputs bit by bit.

  Args:
    a: The first output.
    b: The second output.
    nan_equal: Count positions that are NaN in both outputs as equal, even if
      the NaN payloads differ.

  Returns:
    A boolean mask of differing elements with the shape of `a`, or None if the
    shapes or dtypes differ.
  """
  if a.shape != b.shape or a.dtype != b.dtype:
    return None
  width = a.dtype.itemsize
  a_bytes = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
  b_bytes = np.ascontiguousarray(b).reshape(-1).view(np.uint8)
  differ = (a_bytes.reshape(-1, width) != b_bytes.reshape(-1, width)).any(
      axis=1
  )
  differ = differ.reshape(a.shape)
  if nan_equal:
    differ &= ~(_nan_mask(a) & _nan_mask(b))
  return differ


def _difference_witness(
    a: np.ndarray, b: np.ndarray, *, nan_equal: bool
) -> dict[str, Any] | None:
  """Returns a witness of the first difference, or None if equal."""
  mask = _diff_mask(a, b, nan_equal=nan_equal)
  if mask is None:
    return {
        "differing_elements": int(max(a.size, b.size)),
        "first_differing_index": None,
        "shapes": [jaxpr_util.shape_string(a), jaxpr_util.shape_string(b)],
    }
  count = int(mask.sum())
  if not count:
    return None
  first = np.unravel_index(int(np.argmax(mask.reshape(-1))), mask.shape)
  return {
      "differing_elements": count,
      "first_differing_index": [int(i) for i in first],
  }


def _one_line(text: str) -> str:
  """Joins `text` into one line and cuts it to `_REASON_CHARS`."""
  return " ".join(text.split())[:_REASON_CHARS]


def _slots_exhausted(error: Exception | None) -> bool:
  """True if a run failed because it ran out of exact DMA clock entries."""
  return error is not None and bool(_SLOTS_EXHAUSTED_RE.search(str(error)))


def _error_summary(error: Exception) -> str:
  """Returns the most specific line of an exception message, on one line.

  Errors raised inside interpret-mode callbacks reach the caller wrapped in a
  runtime error whose message holds the whole traceback. The last line that
  names an exception type is the original error.

  Args:
    error: The exception.
  """
  lines = [line.strip() for line in str(error).splitlines()]
  inner = [line for line in lines if _INNER_ERROR_RE.match(line)]
  return _one_line(inner[-1] if inner else str(error))


def _vmap_semantics(eqn: Any) -> tuple[Any, ...] | None:
  """Returns full dimension semantics for a `pallas_call` under `jax.vmap`.

  `jax.vmap` adds grid axes to a `pallas_call` but keeps the user's
  `dimension_semantics`, which then has fewer entries than the grid. The TPU
  lowering marks each added axis parallel. Interpret mode does not, and
  fails on the length mismatch. This function applies the lowering rule.

  Args:
    eqn: A `pallas_call` equation.

  Returns:
    The semantics with one entry per grid axis, or None if the equation
    needs no change.
  """
  grid_mapping = eqn.params["grid_mapping"]
  vmapped = set(grid_mapping.vmapped_dims)
  semantics = getattr(
      eqn.params.get("compiler_params"), "dimension_semantics", None
  )
  grid_rank = len(grid_mapping.grid)
  if not vmapped or semantics is None:
    return None
  if len(semantics) + len(vmapped) != grid_rank:
    return None
  user = iter(semantics)
  return tuple(
      pltpu.PARALLEL if axis in vmapped else next(user)
      for axis in range(grid_rank)
  )


def _needs_vmap_semantics(calls: Sequence[jaxpr_util.Site]) -> bool:
  return any(_vmap_semantics(s.eqn) is not None for s in calls)


def _with_vmap_semantics(value: Any) -> Any:
  """Returns `value` with `_vmap_semantics` applied to every `pallas_call`.

  Args:
    value: A jaxpr, or a closed jaxpr as `jax.make_jaxpr` returns it.

  Returns:
    A new jaxpr of the same kind if any equation changed, else `value`.
  """
  jaxpr = jaxpr_util.as_jaxpr(value)
  if jaxpr is None:
    return value
  eqns = []
  changed = False
  for eqn in jaxpr.eqns:
    new_eqn = eqn
    if eqn.primitive.name == "pallas_call":
      semantics = _vmap_semantics(eqn)
      if semantics is not None:
        params = dict(eqn.params)
        params["compiler_params"] = dataclasses.replace(
            params["compiler_params"], dimension_semantics=semantics
        )
        new_eqn = eqn.replace(params=params)
    else:
      params = {k: _with_vmap_params(v) for k, v in eqn.params.items()}
      if any(params[k] is not v for k, v in eqn.params.items()):
        new_eqn = eqn.replace(params=params)
    changed |= new_eqn is not eqn
    eqns.append(new_eqn)
  if not changed:
    return value
  new_jaxpr = jaxpr.replace(eqns=eqns)
  if jaxpr is value:
    return new_jaxpr
  return value.replace(jaxpr=new_jaxpr)


def _with_vmap_params(value: Any) -> Any:
  """Applies `_with_vmap_semantics` to a parameter that may hold jaxprs."""
  if jaxpr_util.as_jaxpr(value) is not None:
    return _with_vmap_semantics(value)
  if isinstance(value, (tuple, list)):
    items = [_with_vmap_params(v) for v in value]
    if any(new is not old for new, old in zip(items, value)):
      return type(value)(items)
  return value


def _call_with_vmap_semantics(
    fn: Callable[..., Any], args: Sequence[Any]
) -> list[Any]:
  """Traces `fn`, applies `_vmap_semantics`, and evaluates the result.

  Call this inside `pltpu.force_tpu_interpret_mode`, so that the traced
  `pallas_call`s carry the interpret parameters of the run.

  Args:
    fn: The kernel wrapper.
    args: Its arguments.

  Returns:
    The output leaves.
  """
  closed = jax.make_jaxpr(fn)(*args)
  return jaxpr_util.eval_closed(
      _with_vmap_semantics(closed), *jax.tree.leaves(list(args))
  )


def _execute(
    fn: Callable[..., Any],
    args: Sequence[Any],
    step: _Run,
    vmap_semantics: bool = False,
) -> _Outcome:
  """Runs `fn(*args)` once in TPU interpret mode on the CPU device.

  Args:
    fn: The kernel wrapper.
    args: Its arguments.
    step: The run and its interpret parameters.
    vmap_semantics: Apply `_vmap_semantics` before the run.

  Returns:
    The output leaves, or the exception that the run raised.
  """
  pltpu.reset_tpu_interpret_mode_state()
  try:
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu), pltpu.force_tpu_interpret_mode(step.params()):
      device_args = [
          jax.device_put(a, cpu) if hasattr(a, "shape") else a for a in args
      ]
      if vmap_semantics:
        out = _call_with_vmap_semantics(fn, device_args)
      else:
        out = fn(*device_args)
      out = jax.block_until_ready(out)
    return _Outcome([np.asarray(x) for x in jax.tree.leaves(out)], None)
  # Kernel code is untrusted; the caller classifies the exception.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return _Outcome(None, e)
  finally:
    pltpu.reset_tpu_interpret_mode_state()


def _exception_finding(
    error: Exception, step: _Run, scope: findings.Scope, location: str
) -> findings.Finding | None:
  """Maps an exception to a finding, or None if no rule matches."""
  text = f"{type(error).__name__}: {error}"
  for pattern, rule, message in _EXCEPTION_RULES:
    match = pattern.search(text)
    if match is None:
      continue
    line_start = text.rfind("\n", 0, match.start()) + 1
    return findings.Finding(
        check=CHECK,
        rule=rule,
        severity=findings.Severity.ERROR,
        scope=scope,
        location=location,
        message=message.format(run=step.name),
        witness={
            "pass": step.name,
            "params": _params_dict(step),
            "exception_type": type(error).__name__,
            "exception_message": str(error)[:_MESSAGE_CHARS],
            "matched_text": text[line_start : line_start + _MESSAGE_CHARS],
        },
    )
  return None


def _params_dict(step: _Run) -> dict[str, Any]:
  return {
      "dma_execution_mode": step.dma_execution_mode,
      "random_seed": step.seed,
      "uninitialized_memory": step.uninitialized_memory,
      "detect_races": step.detect_races,
  }


def _output_finding(
    rule: str,
    message: str,
    step: _Run,
    index: int,
    witness: dict[str, Any],
    scope: findings.Scope,
    location: str,
) -> findings.Finding:
  return findings.Finding(
      check=CHECK,
      rule=rule,
      severity=findings.Severity.ERROR,
      scope=scope,
      location=f"{location} output {index}",
      message=message,
      witness={
          "pass": step.name,
          "params": _params_dict(step),
          "output_index": index,
          **witness,
      },
  )


def _schedule_runs(seeds: Sequence[int]) -> list[_Run]:
  runs = [_Run("schedules", "eager", s) for s in seeds]
  runs += [_Run("schedules", "on_wait", s) for s in seeds[1:]]
  return runs


def _static_grid(eqn: Any) -> tuple[int, ...] | None:
  """Returns the grid of a `pallas_call`, or None if it is dynamic."""
  grid = tuple(eqn.params["grid_mapping"].grid)
  if not all(isinstance(d, (int, np.integer)) for d in grid):
    return None
  return tuple(int(d) for d in grid)


def _single_grid(calls: Sequence[jaxpr_util.Site]) -> tuple[int, ...] | None:
  if len(calls) != 1:
    return None
  return _static_grid(calls[0].eqn)


def _prefetch_shapes(grid_mapping: Any) -> list[str]:
  """Returns the shape strings of the scalar-prefetch operands.

  Scalar-prefetch operands, for example a table of which blocks to visit,
  often have a shape that grows with the input. The kernel code that reads
  them does not change, so their shapes are left out of the signature.

  Args:
    grid_mapping: The `grid_mapping` parameter of a `pallas_call`.

  Returns:
    Strings such as `i32[8,16]`, longest first.
  """
  count = grid_mapping.num_index_operands
  if not count:
    return []
  shapes = set()
  for aval in grid_mapping.index_map_avals[-count:]:
    if getattr(aval, "shape", ()):
      shapes.add(aval.str_short())
  return sorted(shapes, key=len, reverse=True)


def _call_signature(eqn: Any) -> str:
  """Returns a text that is equal for two `pallas_call`s with the same kernel.

  The text holds the kernel body, the block shapes, the index maps, the
  scratch shapes, the compiler parameters (with the dimension semantics) and
  the operand counts. It leaves out the grid, the full array shapes, the cost
  estimate and the shapes of scalar-prefetch operands.

  Args:
    eqn: A `pallas_call` equation.
  """
  grid_mapping = eqn.params["grid_mapping"]
  parts = [
      str(eqn.params.get("name")),
      str(eqn.params["jaxpr"]),
      str(grid_mapping.scratch_avals),
      str(grid_mapping.index_map_avals[len(grid_mapping.grid) :]),
      str(grid_mapping.vmapped_dims),
      str((
          grid_mapping.num_index_operands,
          grid_mapping.num_inputs,
          grid_mapping.num_outputs,
      )),
      str(eqn.params.get("compiler_params")),
      str(eqn.params.get("input_output_aliases")),
  ]
  for mapping in grid_mapping.block_mappings:
    parts += [
        str(mapping.block_shape),
        str(mapping.block_aval),
        str(getattr(mapping.block_aval, "memory_space", None)),
        str(mapping.index_map_jaxpr),
        str(jaxpr_util.consts_of(mapping.index_map_jaxpr)),
        str(mapping.pipeline_mode),
    ]
  text = "\n".join(parts)
  for shape in _prefetch_shapes(grid_mapping):
    text = text.replace(shape, shape.split("[", 1)[0] + "[*]")
  return text


@dataclasses.dataclass(frozen=True)
class _Traced:
  """The signature and the grid of every `pallas_call` of one trace."""

  signatures: tuple[str, ...]
  grids: tuple[tuple[int, ...] | None, ...]


def _trace_calls(fn: Callable[..., Any], args: Sequence[Any]) -> _Traced | None:
  """Traces `fn` and returns its `pallas_call`s, or None if tracing fails."""
  try:
    calls = jaxpr_util.pallas_calls(jaxpr_util.trace(fn, args))
  # A smaller shape that the wrapper rejects is not a candidate.
  except Exception:  # pylint: disable=broad-exception-caught
    return None
  return _Traced(
      signatures=tuple(_call_signature(s.eqn) for s in calls),
      grids=tuple(_static_grid(s.eqn) for s in calls),
  )


def _same_kernel_smaller_grid(full: _Traced, candidate: _Traced) -> bool:
  """True if `candidate` has the kernels of `full` and no larger grid.

  Args:
    full: The trace at full size.
    candidate: The trace at a smaller size.

  Returns:
    True if every `pallas_call` keeps its signature, no grid axis grows, and
    every axis with at least 2 points keeps at least 2.
  """
  if full.signatures != candidate.signatures:
    return False
  for full_grid, grid in zip(full.grids, candidate.grids, strict=True):
    if full_grid is None or grid is None or len(full_grid) != len(grid):
      return False
    for full_size, size in zip(full_grid, grid):
      if size > full_size or (full_size >= 2 and size < 2):
        return False
  return True


def _rejection(full: _Traced, traced: _Traced | None) -> str:
  """Says why a trial trace was not accepted, for debug logs."""
  if traced is None:
    return "trace failed"
  if len(full.signatures) != len(traced.signatures):
    return "different number of pallas_calls"
  for full_text, text in zip(full.signatures, traced.signatures):
    if full_text == text:
      continue
    for full_line, line in zip(full_text.splitlines(), text.splitlines()):
      if full_line != line:
        return (
            f"kernel differs: {line[:_DEBUG_LINE_CHARS]!r} vs"
            f" {full_line[:_DEBUG_LINE_CHARS]!r}"
        )
    return "kernel differs in length"
  return f"grid {traced.grids} vs {full.grids}"


def _grid_points(grids: Sequence[tuple[int, ...] | None]) -> int:
  return sum(int(np.prod(g)) for g in grids if g is not None)


def _is_float_array(x: Any) -> bool:
  return isinstance(x, (np.ndarray, jax.Array)) and bool(
      jnp.issubdtype(x.dtype, jnp.floating)
  )


def _block_sizes(calls: Sequence[jaxpr_util.Site]) -> list[int]:
  """Returns the block sizes of all blocked dimensions, smallest first."""
  sizes = {1}
  for site in calls:
    for mapping in site.eqn.params["grid_mapping"].block_mappings:
      for size in mapping.block_aval.shape:
        sizes.add(int(size))
  return sorted(sizes)


def _candidate_sizes(size: int, blocks: Sequence[int]) -> list[int]:
  """Returns smaller sizes to try for one dimension, smallest first.

  A candidate is 2, 4, 8, ... times a block size that divides `size`, and it
  must divide `size` too. Larger multiples are tried when a smaller one
  changes the kernel.

  Args:
    size: The full size of the dimension.
    blocks: All block sizes of the kernel.
  """
  out = set()
  for block in blocks:
    if size % block:
      continue
    factor = 2
    while block * factor < size:
      if size % (block * factor) == 0:
        out.add(block * factor)
      factor *= 2
  return sorted(out)


def _shrunk_shapes(
    args: Sequence[Any], sizes: dict[tuple[int, int], int]
) -> list[Any]:
  """Returns `jax.ShapeDtypeStruct` stand-ins with some dimensions replaced."""
  out = []
  for i, a in enumerate(args):
    if not hasattr(a, "shape") or not hasattr(a, "dtype"):
      out.append(a)
      continue
    shape = tuple(sizes.get((i, axis), d) for axis, d in enumerate(a.shape))
    out.append(jax.ShapeDtypeStruct(shape, a.dtype))
  return out


@dataclasses.dataclass(frozen=True)
class _Reduction:
  """Smaller inputs that give the same kernels with smaller grids."""

  args: Sequence[Any]
  full_grids: tuple[tuple[int, ...] | None, ...]
  grids: tuple[tuple[int, ...] | None, ...]

  @property
  def scale(self) -> float:
    """Full grid points per reduced grid point."""
    return _grid_points(self.full_grids) / max(1, _grid_points(self.grids))

  @property
  def assumption(self) -> str:
    full = " and ".join(str(g) for g in self.full_grids)
    reduced = " and ".join(str(g) for g in self.grids)
    return (
        f"grid reduced from {full} to {reduced}; same kernel body and block"
        " shapes"
    )


def _units(args: Sequence[Any]) -> list[list[tuple[int, int]]]:
  """Returns the dimensions to shrink, as single axes and same-size groups.

  Each float array axis is one unit. Axes of equal size across inputs (for
  example the sequence length of q, k and v) also form a group, for kernels
  that need them to stay equal. Larger sizes come first.

  Args:
    args: The full-size arguments.
  """
  by_size: dict[int, list[tuple[int, int]]] = {}
  for i, a in enumerate(args):
    if not _is_float_array(a):
      continue
    for axis, size in enumerate(a.shape):
      if size >= _MIN_REDUCIBLE_SIZE:
        by_size.setdefault(int(size), []).append((i, axis))
  units = []
  for size in sorted(by_size, reverse=True):
    axes = by_size[size]
    units += [[axis] for axis in axes]
    if len(axes) > 1:
      units.append(axes)
  return units


def _find_reduction(
    fn: Callable[..., Any],
    args: Sequence[Any],
    calls: Sequence[jaxpr_util.Site],
) -> _Reduction | None:
  """Searches for smaller inputs with the same kernels and smaller grids.

  The search is greedy and deterministic. For each unit of `_units` it first
  tries the largest size of `_candidate_sizes`. If that size keeps the
  kernels and has fewer grid points, a binary search finds the smallest such
  size. A unit whose largest size fails is skipped, so a dimension that the
  kernel body depends on costs one trace. The search stops after
  `_MAX_REDUCTION_TRACES` traces.

  Args:
    fn: The kernel wrapper.
    args: The full-size arguments, as arrays.
    calls: The `pallas_call`s of the full-size trace.

  Returns:
    The reduction, or None if no smaller grid keeps the kernels.
  """
  full = _Traced(
      signatures=tuple(_call_signature(s.eqn) for s in calls),
      grids=tuple(_static_grid(s.eqn) for s in calls),
  )
  if any(g is None for g in full.grids):
    logging.info("interpret_sweep: a grid is dynamic, so it is not reduced")
    return None
  blocks = _block_sizes(calls)
  sizes: dict[tuple[int, int], int] = {}
  best = full
  traces = 0

  def accepts(unit: Sequence[tuple[int, int]], size: int) -> _Traced | None:
    """Traces one trial size. Returns the trace if the trial is accepted."""
    nonlocal traces
    traces += 1
    trial = {**sizes, **{a: size for a in unit}}
    traced = _trace_calls(fn, _shrunk_shapes(args, trial))
    # A size that leaves the grid as it is only makes a block larger than
    # the array, so it is not taken.
    if (
        traced is not None
        and _same_kernel_smaller_grid(full, traced)
        and _grid_points(traced.grids) < _grid_points(best.grids)
    ):
      logging.debug("interpret_sweep: %s -> %d accepted", unit, size)
      return traced
    logging.debug(
        "interpret_sweep: %s -> %d rejected: %s",
        unit,
        size,
        _rejection(full, traced),
    )
    return None

  for unit in _units(args):
    if any(axis in sizes for axis in unit):
      continue
    i, axis = unit[0]
    candidates = _candidate_sizes(int(args[i].shape[axis]), blocks)
    if not candidates or traces >= _MAX_REDUCTION_TRACES:
      continue
    found = accepts(unit, candidates[-1])
    if found is None:
      continue
    low, high = 0, len(candidates) - 1
    while low < high and traces < _MAX_REDUCTION_TRACES:
      mid = (low + high) // 2
      traced = accepts(unit, candidates[mid])
      if traced is None:
        low = mid + 1
      else:
        high, found = mid, traced
    sizes = {**sizes, **{a: candidates[high] for a in unit}}
    best = found
  logging.info(
      "interpret_sweep: grid search ran %d traces, grids %s -> %s",
      traces,
      full.grids,
      best.grids,
  )
  if best is full:
    return None
  reduced = []
  for i, a in enumerate(args):
    if not _is_float_array(a):
      reduced.append(a)
      continue
    cut = tuple(
        slice(0, sizes.get((i, axis), d)) for axis, d in enumerate(a.shape)
    )
    reduced.append(np.asarray(a)[cut])
  return _Reduction(args=reduced, full_grids=full.grids, grids=best.grids)


@dataclasses.dataclass
class _Sweep:
  """State of one sweep: the runs done so far and the findings."""

  fn: Callable[..., Any]
  args: Sequence[Any]
  location: str
  base_scope: findings.Scope
  budget_s: float
  start: float
  labels: list[str] = dataclasses.field(default_factory=list)
  found: list[findings.Finding] = dataclasses.field(default_factory=list)
  reasons: list[str] = dataclasses.field(default_factory=list)
  run_s: float = 0.0
  vmap_semantics: bool = False
  exact_dma_slots: int | None = None
  last_error: Exception | None = None

  @property
  def scope(self) -> findings.Scope:
    return dataclasses.replace(
        self.base_scope,
        assumptions=self.base_scope.assumptions
        + (f"runs: {', '.join(self.labels)}",),
    )

  def out_of_budget(self) -> bool:
    return time.monotonic() - self.start >= self.budget_s

  def execute(self, step: _Run) -> _Outcome | str:
    """Runs once. Returns the outcome, or an UNKNOWN reason to stop with."""
    run_start = time.monotonic()
    outcome = _execute(self.fn, self.args, step, self.vmap_semantics)
    run_s = time.monotonic() - run_start
    self.run_s += run_s
    logging.info(
        "interpret_sweep: run %s took %.1f s (%s)",
        step.label,
        run_s,
        "ok" if outcome.error is None else type(outcome.error).__name__,
    )
    self.labels.append(step.label)
    self.last_error = outcome.error
    if outcome.error is None:
      return outcome
    finding = _exception_finding(outcome.error, step, self.scope, self.location)
    if finding is None:
      return (
          f"interpret_error:{type(outcome.error).__name__}:"
          f"{_error_summary(outcome.error)}"
      )
    self.found.append(finding)
    return outcome

  def result(self, verdict: findings.Verdict) -> findings.CheckResult:
    if self.found:
      verdict = findings.Verdict.FINDING
    return findings.CheckResult(
        check=CHECK,
        verdict=verdict,
        scope=self.scope,
        findings=tuple(self.found),
        reasons=tuple(self.reasons),
        elapsed_s=time.monotonic() - self.start,
    )

  def unknown(self, reason: str) -> findings.CheckResult:
    self.reasons.append(reason)
    return self.result(findings.Verdict.UNKNOWN)

  def budget_unknown(self) -> findings.CheckResult:
    return self.unknown(f"budget_exceeded_after_{len(self.labels)}_runs")


def _check_uninitialized(
    sweep: _Sweep,
    nan_leaves: Sequence[np.ndarray],
    zero_leaves: Sequence[np.ndarray],
    step: _Run,
) -> None:
  """Adds an `uninitialized_read` finding to `sweep.found` per output.

  Args:
    sweep: The sweep state. Findings are appended to `sweep.found`.
    nan_leaves: The outputs of the run with NaN-filled uninitialized memory.
    zero_leaves: The outputs of the run with zero-filled uninitialized memory.
    step: The run that made `nan_leaves`.
  """
  for index, (n_out, z_out) in enumerate(zip(nan_leaves, zero_leaves)):
    witness = _difference_witness(n_out, z_out, nan_equal=True)
    if witness is None:
      continue
    sweep.found.append(
        _output_finding(
            "uninitialized_read",
            f"Output {index} differs between NaN-filled and zero-filled"
            " uninitialized memory. The kernel reads memory it did not write,"
            " or leaves part of the output unwritten.",
            step,
            index,
            {**witness, "nan_run_has_nan": bool(_nan_mask(n_out).any())},
            sweep.scope,
            sweep.location,
        )
    )


def _check_schedule(
    sweep: _Sweep,
    base_leaves: Sequence[np.ndarray],
    leaves: Sequence[np.ndarray],
    step: _Run,
) -> None:
  """Adds a `schedule_dependent_output` finding to `sweep.found` per output.

  Args:
    sweep: The sweep state. Findings are appended to `sweep.found`.
    base_leaves: The outputs of the base schedule.
    leaves: The outputs of `step`, which uses another schedule.
    step: The run that made `leaves`.
  """
  for index, (b_out, s_out) in enumerate(zip(base_leaves, leaves)):
    witness = _difference_witness(b_out, s_out, nan_equal=False)
    if witness is None:
      continue
    sweep.found.append(
        _output_finding(
            "schedule_dependent_output",
            f"Output {index} changes with the schedule (dma_execution_mode"
            f" {step.dma_execution_mode}, seed {step.seed}). It depends on DMA"
            " timing or on the order of parallel grid points.",
            step,
            index,
            witness,
            sweep.scope,
            sweep.location,
        )
    )


def _sweep(sweep: _Sweep, seeds: Sequence[int]) -> findings.CheckResult:
  """Runs the three passes. Stops at the first exception or finding."""
  first = seeds[0]
  strict = _Run(
      "strict",
      "on_wait",
      first,
      uninitialized_memory="nan",
      exact_dma_slots=sweep.exact_dma_slots,
  )
  zero = _Run("zero_init", "on_wait", first, detect_races=False)
  outcomes: list[_Outcome] = []
  for step in (strict, zero):
    if sweep.out_of_budget():
      return sweep.budget_unknown()
    outcome = sweep.execute(step)
    if isinstance(outcome, str) and _slots_exhausted(sweep.last_error):
      # The kernel starts more DMAs than there are exact clock entries. Run
      # again with shared entries, which can miss DMA races.
      sweep.reasons.append(
          f"exact_dma_clock_slots_exhausted:{step.exact_dma_slots}"
      )
      if sweep.out_of_budget():
        return sweep.budget_unknown()
      outcome = sweep.execute(dataclasses.replace(step, exact_dma_slots=None))
    if isinstance(outcome, str):
      return sweep.unknown(outcome)
    if sweep.found:
      return sweep.result(findings.Verdict.FINDING)
    outcomes.append(outcome)
  nan_leaves, zero_leaves = outcomes[0].leaves, outcomes[1].leaves
  assert nan_leaves is not None and zero_leaves is not None
  if _has_nan_input(sweep.args):
    sweep.reasons.append("uninitialized_read_skipped:input_has_nan")
  else:
    _check_uninitialized(sweep, nan_leaves, zero_leaves, zero)
    if sweep.found:
      # Uninitialized reads also change with the schedule, so pass 3 would
      # only repeat this finding under another rule.
      return sweep.result(findings.Verdict.FINDING)
  for step in _schedule_runs(seeds):
    if sweep.out_of_budget():
      return sweep.budget_unknown()
    outcome = sweep.execute(step)
    if isinstance(outcome, str):
      return sweep.unknown(outcome)
    if sweep.found:
      return sweep.result(findings.Verdict.FINDING)
    assert outcome.leaves is not None
    _check_schedule(sweep, zero_leaves, outcome.leaves, step)
    if sweep.found:
      return sweep.result(findings.Verdict.FINDING)
  return sweep.result(findings.Verdict.BOUNDED_PASS)


def _full_runs(seeds: Sequence[int]) -> int:
  """Returns the number of runs of a complete sweep."""
  return 2 + len(_schedule_runs(seeds))


def _with_reason(
    result: findings.CheckResult, reason: str
) -> findings.CheckResult:
  return dataclasses.replace(result, reasons=result.reasons + (reason,))


def _reduced_then_full(
    full: _Sweep, reduction: _Reduction, seeds: Sequence[int]
) -> findings.CheckResult:
  """Runs the sweep on reduced inputs, then at full size if it fits.

  Args:
    full: The sweep at full size. No run has started.
    reduction: The smaller inputs.
    seeds: Seeds of the schedule runs.

  Returns:
    The full-size result if the full sweep finishes in the budget, else the
    reduced result. The reduced result names the reduced grid and shapes in
    its scope, and says why the full-size sweep did not decide.
  """
  reduced = dataclasses.replace(
      full,
      args=reduction.args,
      base_scope=dataclasses.replace(
          full.base_scope,
          shapes=tuple(jaxpr_util.shape_string(a) for a in reduction.args),
          grid=reduction.grids[0] if len(reduction.grids) == 1 else None,
          assumptions=full.base_scope.assumptions + (reduction.assumption,),
      ),
      labels=[],
      found=[],
      reasons=[],
  )
  reduced_result = _sweep(reduced, seeds)
  if not reduced.labels:
    return reduced_result
  per_run_s = reduced.run_s / len(reduced.labels)
  estimate_s = per_run_s * reduction.scale * _full_runs(seeds)
  left_s = full.budget_s - (time.monotonic() - full.start)
  if estimate_s > left_s:
    return _with_reason(
        reduced_result, "full_size_skipped:estimate_over_budget"
    )
  full_result = _sweep(full, seeds)
  ran_out = any(r.startswith("budget_exceeded") for r in full_result.reasons)
  if full_result.verdict == findings.Verdict.UNKNOWN and ran_out:
    return dataclasses.replace(
        _with_reason(reduced_result, "full_size_budget_exceeded"),
        elapsed_s=full_result.elapsed_s,
    )
  return full_result


def run(
    fn: Callable[..., Any],
    example_args: Sequence[Any],
    scope: findings.Scope,
    *,
    budget_s: float,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    input_seed: int = 0,
    reduce_grid: bool = True,
    exact_dma_slots: int | None = DEFAULT_EXACT_DMA_SLOTS,
) -> findings.CheckResult:
  """Runs the interpret sweep on a kernel wrapper.

  Args:
    fn: The kernel wrapper. It calls `pl.pallas_call`.
    example_args: Arrays, or `jax.ShapeDtypeStruct` values that are replaced
      with seeded random arrays (normal floats, small non-negative ints).
    scope: Shapes, target and assumptions of the run.
    budget_s: Time budget in seconds, checked between runs.
    seeds: Seeds for the order of parallel grid points. The first seed is used
      by the strict and zero_init runs. Pass 3 runs eager DMAs with every seed
      and on-wait DMAs with the other seeds.
    input_seed: Seed for the random inputs.
    reduce_grid: Run on smaller inputs with the same kernels first, as the
      module docstring describes. If False, or if no smaller grid keeps the
      kernels, only the full-size sweep runs.
    exact_dma_slots: Exact vector clock entries for DMAs in the strict run, or
      None for the shared entries of interpret mode, which can miss races
      between a DMA and the kernel. If a kernel starts more DMAs, the strict run
      is repeated with shared entries and the reasons say so.

  Returns:
    FINDING if a run raised a classified error or outputs differ, UNKNOWN if
    the budget ran out or a run raised an error that matches no rule,
    OUT_OF_SCOPE if the kernel has no `pallas_call`, else BOUNDED_PASS.

  Raises:
    ValueError: `seeds` is empty.
  """
  if not seeds:
    raise ValueError("seeds must not be empty")
  start = time.monotonic()
  try:
    calls = jaxpr_util.pallas_calls(jaxpr_util.trace(fn, example_args))
  # Kernel code is untrusted; a trace failure makes the check UNKNOWN.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return findings.CheckResult(
        check=CHECK,
        verdict=findings.Verdict.UNKNOWN,
        scope=scope,
        reasons=(f"trace_error:{type(e).__name__}:{str(e)[:_REASON_CHARS]}",),
        elapsed_s=time.monotonic() - start,
    )
  if not calls:
    return findings.CheckResult(
        check=CHECK,
        verdict=findings.Verdict.OUT_OF_SCOPE,
        scope=scope,
        reasons=("no_pallas_call",),
        elapsed_s=time.monotonic() - start,
    )
  args, generated = _concrete_args(example_args, input_seed)
  assumptions = (
      "interpret mode models one TPU core",
      "verdict covers the given inputs only",
  )
  if generated:
    assumptions += ("inputs: seeded random",)
  vmap_semantics = _needs_vmap_semantics(calls)
  if vmap_semantics:
    assumptions += (
        "vmapped grid axes marked parallel, as the TPU lowering does",
    )
  if exact_dma_slots is not None and not _HAS_EXACT_DMA_SLOTS:
    # Older JAX releases have no exact DMA clock entries. The race detector
    # then shares clock entries between DMAs and can miss some DMA races.
    exact_dma_slots = None
    assumptions += (
        (
            "race detector shares DMA clock entries (this JAX version has no"
            " exact entries)"
        ),
    )
  names = sorted({jaxpr_util.pallas_call_name(s.eqn) for s in calls})
  full = _Sweep(
      fn=fn,
      args=args,
      location=", ".join(f"pallas_call[{n}]" for n in names),
      base_scope=dataclasses.replace(
          scope,
          grid=_single_grid(calls),
          assumptions=scope.assumptions + assumptions,
      ),
      budget_s=budget_s,
      start=start,
      vmap_semantics=vmap_semantics,
      exact_dma_slots=exact_dma_slots,
  )
  search_start = time.monotonic()
  reduction = _find_reduction(fn, args, calls) if reduce_grid else None
  logging.info(
      "interpret_sweep: grid search took %.1f s",
      time.monotonic() - search_start,
  )
  if reduction is None:
    return _sweep(full, seeds)
  return _reduced_then_full(full, reduction, seeds)
