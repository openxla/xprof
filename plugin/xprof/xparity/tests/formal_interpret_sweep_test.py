"""Tests for the interpret_sweep formal check."""

import contextlib
import functools
import io
import json
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity import xparity_cli
from xprof.xparity.formal import api
from xprof.xparity.formal import findings
from xprof.xparity.formal import interpret_sweep

_ROWS = 16
_COLS = 128
_BLOCK = 8
_CHECK = interpret_sweep.CHECK


def _add_one_body(x_ref, o_ref):
  o_ref[...] = x_ref[...] + 1.0


def _tiled_add_one(x, in_index_map):
  return pl.pallas_call(
      _add_one_body,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(x.shape[0] // _BLOCK,),
      in_specs=[pl.BlockSpec((_BLOCK, _COLS), in_index_map)],
      out_specs=pl.BlockSpec((_BLOCK, _COLS), lambda i: (i, 0)),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL,)
      ),
  )(x)


def clean_kernel(x):
  return _tiled_add_one(x, lambda i: (i, 0))


def off_by_one_kernel(x):
  # The last grid point reads block 2 of an input that has 2 blocks.
  return _tiled_add_one(x, lambda i: (i + 1, 0))


def _sum_rows_body(x_ref, o_ref, acc_ref):
  # The accumulator is never zeroed on the first step.
  acc_ref[...] += x_ref[...]

  @pl.when(pl.program_id(0) == pl.num_programs(0) - 1)
  def _():
    o_ref[...] = acc_ref[...]


def uninitialized_accumulator_kernel(x):
  return pl.pallas_call(
      _sum_rows_body,
      out_shape=jax.ShapeDtypeStruct((_BLOCK, _COLS), x.dtype),
      grid=(_ROWS // _BLOCK,),
      in_specs=[pl.BlockSpec((_BLOCK, _COLS), lambda k: (k, 0))],
      out_specs=pl.BlockSpec((_BLOCK, _COLS), lambda k: (0, 0)),
      scratch_shapes=[pltpu.VMEM((_BLOCK, _COLS), x.dtype)],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,)
      ),
  )(x)


def _use_before_wait_body(x_hbm_ref, o_ref, buf_ref, sem):
  copy = pltpu.make_async_copy(x_hbm_ref, buf_ref, sem)
  copy.start()
  o_ref[...] = buf_ref[...] + 1.0  # Reads the buffer before the wait.
  copy.wait()


def use_before_wait_kernel(x):
  return pl.pallas_call(
      _use_before_wait_body,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
      out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      scratch_shapes=[
          pltpu.VMEM(x.shape, x.dtype),
          pltpu.SemaphoreType.DMA,
      ],
  )(x)


def _shared_semaphore_body(x_hbm_ref, o_ref, buf_ref, sem):
  half = _ROWS // 2
  first = pltpu.make_async_copy(
      x_hbm_ref.at[pl.ds(0, half)], buf_ref.at[pl.ds(0, half)], sem
  )
  second = pltpu.make_async_copy(
      x_hbm_ref.at[pl.ds(half, half)], buf_ref.at[pl.ds(half, half)], sem
  )
  first.start()
  second.start()
  # Both copies have the same size and signal one semaphore, so this wait
  # can return when `second` lands while `first` is still in flight.
  first.wait()
  o_ref[pl.ds(0, half)] = buf_ref[pl.ds(0, half)] + 1.0
  second.wait()
  o_ref[pl.ds(half, half)] = buf_ref[pl.ds(half, half)] + 1.0


def shared_semaphore_kernel(x):
  return pl.pallas_call(
      _shared_semaphore_body,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
      out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      scratch_shapes=[
          pltpu.VMEM(x.shape, x.dtype),
          pltpu.SemaphoreType.DMA,
      ],
  )(x)


def _three_copies_body(x_hbm_ref, o_ref, buf_ref, sem):
  rows = _ROWS // 4
  for k in range(3):
    copy = pltpu.make_async_copy(
        x_hbm_ref.at[pl.ds(k * rows, rows)],
        buf_ref.at[pl.ds(k * rows, rows)],
        sem,
    )
    copy.start()
    copy.wait()
  o_ref[pl.ds(0, 3 * rows)] = buf_ref[pl.ds(0, 3 * rows)]
  o_ref[pl.ds(3 * rows, rows)] = jnp.zeros((rows, _COLS), o_ref.dtype)


def three_copies_kernel(x):
  return pl.pallas_call(
      _three_copies_body,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
      out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      scratch_shapes=[
          pltpu.VMEM(x.shape, x.dtype),
          pltpu.SemaphoreType.DMA,
      ],
  )(x)


def _double_body(x_ref, o_ref):
  o_ref[...] = x_ref[...] * 2.0


def _double_one(x):
  return pl.pallas_call(
      _double_body,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(x.shape[0] // _BLOCK,),
      in_specs=[pl.BlockSpec((_BLOCK, _COLS), lambda i: (i, 0))],
      out_specs=pl.BlockSpec((_BLOCK, _COLS), lambda i: (i, 0)),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL,)
      ),
  )(x)


def vmapped_kernel(x):
  # `jax.vmap` adds a grid axis, but the semantics keep one entry.
  return jax.vmap(_double_one)(x)


def plain_jax_kernel(x):
  return x + 1.0


def raises_when_run_kernel(x):
  out = clean_kernel(x)
  if not isinstance(x, jax.core.Tracer):
    raise ValueError("this wrapper only traces")
  return out


def _input():
  return np.arange(_ROWS * _COLS, dtype=np.float32).reshape(_ROWS, _COLS)


# Inputs for the reduced-grid tests. With 1024 grid points a full-size sweep
# takes far longer than the budget, so only the reduced sweep runs.
_LARGE_ROWS = 1024 * _BLOCK
# With 8 grid points a full-size sweep fits in the budget.
_MEDIUM_ROWS = 8 * _BLOCK
_REDUCED_SHAPE = f"f32[{2 * _BLOCK},{_COLS}]"


def _rows_input(rows):
  return (
      np.random.default_rng(0).standard_normal((rows, _COLS)).astype(np.float32)
  )


def _scaled_body(scale, x_ref, o_ref):
  o_ref[...] = x_ref[...] * scale


def size_dependent_body_kernel(x):
  # The body holds the row count as a constant, so a smaller input gives a
  # different body and the grid is not reduced.
  return pl.pallas_call(
      functools.partial(_scaled_body, float(x.shape[0])),
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(x.shape[0] // _BLOCK,),
      in_specs=[pl.BlockSpec((_BLOCK, _COLS), lambda i: (i, 0))],
      out_specs=pl.BlockSpec((_BLOCK, _COLS), lambda i: (i, 0)),
  )(x)


def _local_copy_race_body(x_ref, o_ref, buf_ref, sem):
  copy = pltpu.make_async_copy(x_ref, buf_ref, sem)
  copy.start()
  o_ref[...] = buf_ref[...] + 1.0  # Reads the buffer before the wait.
  copy.wait()


def tiled_copy_race_kernel(x):
  return pl.pallas_call(
      _local_copy_race_body,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(x.shape[0] // _BLOCK,),
      in_specs=[pl.BlockSpec((_BLOCK, _COLS), lambda i: (i, 0))],
      out_specs=pl.BlockSpec((_BLOCK, _COLS), lambda i: (i, 0)),
      scratch_shapes=[
          pltpu.VMEM((_BLOCK, _COLS), x.dtype),
          pltpu.SemaphoreType.DMA,
      ],
  )(x)


def _abstract_input():
  return jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.float32)


def _run(fn, args, **kwargs):
  report = api.check(fn, args, checks=(_CHECK,), **kwargs)
  return report.result(_CHECK)


def _rules(result):
  return sorted({f.rule for f in result.findings})


class InterpretSweepTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="concrete", args=(_input(),)),
      dict(testcase_name="abstract", args=(_abstract_input(),)),
  )
  def test_clean_kernel_is_bounded_pass(self, args):
    result = _run(clean_kernel, args)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEmpty(result.findings)
    self.assertIn(
        "interpret mode models one TPU core", result.scope.assumptions
    )
    self.assertIn(
        "verdict covers the given inputs only", result.scope.assumptions
    )
    runs = [a for a in result.scope.assumptions if a.startswith("runs: ")]
    self.assertLen(runs, 1)
    # strict, zero_init, then eager with seeds 0, 1, 2 and on-wait with 1, 2.
    self.assertLen(runs[0].split(", "), 7)

  def test_random_inputs_are_recorded_in_scope(self):
    result = _run(clean_kernel, (_abstract_input(),))
    self.assertIn("inputs: seeded random", result.scope.assumptions)
    concrete = _run(clean_kernel, (_input(),))
    self.assertNotIn("inputs: seeded random", concrete.scope.assumptions)

  def test_seeds_set_the_schedule_runs(self):
    scope = findings.Scope(shapes=("f32[16,128]",), target="tpu7x")
    result = interpret_sweep.run(
        clean_kernel, (_input(),), scope, budget_s=600.0, seeds=(5,)
    )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertIn(
        "runs: strict:on_wait:seed=5, zero_init:on_wait:seed=5,"
        " schedules:eager:seed=5",
        result.scope.assumptions,
    )

  def test_off_by_one_index_map_is_out_of_bounds(self):
    result = _run(off_by_one_kernel, (_input(),))
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(_rules(result), ["out_of_bounds_access"])
    witness = result.findings[0].witness
    self.assertEqual(witness["pass"], "strict")
    self.assertIn("Out-of-bounds", witness["matched_text"])

  def test_accumulator_not_zeroed_is_uninitialized_read(self):
    result = _run(uninitialized_accumulator_kernel, (_input(),))
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(_rules(result), ["uninitialized_read"])
    witness = result.findings[0].witness
    self.assertEqual(witness["output_index"], 0)
    self.assertEqual(witness["differing_elements"], _BLOCK * _COLS)
    self.assertEqual(witness["first_differing_index"], [0, 0])
    self.assertTrue(witness["nan_run_has_nan"])

  def test_read_before_dma_wait_is_a_data_race(self):
    # With DMAs run on wait, the copy into the buffer happens at `wait`, after
    # the kernel read the buffer. The race detector sees the DMA write and the
    # earlier read as unordered, and the strict run raises.
    result = _run(use_before_wait_kernel, (_input(),))
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(_rules(result), ["data_race"])
    self.assertEqual(result.findings[0].witness["pass"], "strict")

  def test_kernel_without_pallas_call_is_out_of_scope(self):
    result = _run(plain_jax_kernel, (_input(),))
    self.assertEqual(result.verdict, findings.Verdict.OUT_OF_SCOPE)
    self.assertEqual(result.reasons, ("no_pallas_call",))

  def test_zero_budget_is_unknown(self):
    result = _run(clean_kernel, (_input(),), budget_s=0.0)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertEqual(result.reasons, ("budget_exceeded_after_0_runs",))

  def test_unclassified_exception_is_unknown(self):
    result = _run(raises_when_run_kernel, (_input(),))
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertEqual(
        result.reasons,
        ("interpret_error:ValueError:this wrapper only traces",),
    )
    self.assertEmpty(result.findings)

  @parameterized.named_parameters(
      dict(testcase_name="clean", fn=clean_kernel),
      dict(testcase_name="uninitialized", fn=uninitialized_accumulator_kernel),
  )
  def test_same_inputs_give_the_same_result(self, fn):
    first = _run(fn, (_abstract_input(),)).to_dict()
    second = _run(fn, (_abstract_input(),)).to_dict()
    del first["elapsed_s"], second["elapsed_s"]
    self.assertEqual(first, second)

  def test_large_grid_runs_reduced(self):
    result = _run(clean_kernel, (_rows_input(_LARGE_ROWS),))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertIn(
        f"grid reduced from ({_LARGE_ROWS // _BLOCK},) to (2,); same kernel"
        " body and block shapes",
        result.scope.assumptions,
    )
    self.assertEqual(result.scope.shapes, (_REDUCED_SHAPE,))
    self.assertEqual(result.scope.grid, (2,))
    self.assertIn("full_size_skipped:estimate_over_budget", result.reasons)

  def test_full_size_result_is_used_when_it_fits(self):
    result = _run(clean_kernel, (_rows_input(_MEDIUM_ROWS),), budget_s=600.0)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEqual(result.scope.shapes, (f"f32[{_MEDIUM_ROWS},{_COLS}]",))
    self.assertEqual(result.scope.grid, (_MEDIUM_ROWS // _BLOCK,))
    self.assertFalse(
        [a for a in result.scope.assumptions if a.startswith("grid reduced")]
    )

  def test_body_that_changes_with_size_is_not_reduced(self):
    result = _run(size_dependent_body_kernel, (_rows_input(_MEDIUM_ROWS),))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEqual(result.scope.shapes, (f"f32[{_MEDIUM_ROWS},{_COLS}]",))
    self.assertFalse(
        [a for a in result.scope.assumptions if a.startswith("grid reduced")]
    )

  def test_race_is_caught_after_reduction(self):
    result = _run(tiled_copy_race_kernel, (_rows_input(_LARGE_ROWS),))
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(_rules(result), ["data_race"])
    reduced = (
        f"grid reduced from ({_LARGE_ROWS // _BLOCK},) to (2,); same kernel"
        " body and block shapes"
    )
    self.assertIn(reduced, result.findings[0].scope.assumptions)
    self.assertEqual(result.findings[0].scope.shapes, (_REDUCED_SHAPE,))

  def test_reduce_grid_false_runs_full_size(self):
    scope = findings.Scope(shapes=("f32[64,128]",), target="tpu7x")
    result = interpret_sweep.run(
        clean_kernel,
        (_rows_input(_MEDIUM_ROWS),),
        scope,
        budget_s=600.0,
        reduce_grid=False,
    )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEqual(result.scope.grid, (_MEDIUM_ROWS // _BLOCK,))
    self.assertFalse(
        [a for a in result.scope.assumptions if a.startswith("grid reduced")]
    )

  @parameterized.named_parameters(
      dict(testcase_name="reduce_grid", reduce_grid=True),
      dict(testcase_name="full_size", reduce_grid=False),
  )
  def test_vmapped_kernel_runs_with_parallel_vmap_axes(self, reduce_grid):
    x = _rows_input(2 * _ROWS).reshape(2, _ROWS, _COLS)
    scope = findings.Scope(shapes=("f32[2,16,128]",), target="tpu7x")
    result = interpret_sweep.run(
        vmapped_kernel, (x,), scope, budget_s=600.0, reduce_grid=reduce_grid
    )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertIn(
        "vmapped grid axes marked parallel, as the TPU lowering does",
        result.scope.assumptions,
    )

  def test_kernel_without_vmap_has_no_vmap_assumption(self):
    result = _run(clean_kernel, (_input(),))
    self.assertNotIn(
        "vmapped grid axes marked parallel, as the TPU lowering does",
        result.scope.assumptions,
    )

  @absltest.skipUnless(
      interpret_sweep._HAS_EXACT_DMA_SLOTS,
      "needs InterpretParams(exact_dma_clock_slots=), not in older JAX",
  )
  def test_shared_semaphore_wait_is_a_data_race_in_strict_pass(self):
    result = _run(shared_semaphore_kernel, (_input(),))
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(_rules(result), ["data_race"])
    self.assertEqual(result.findings[0].witness["pass"], "strict")

  @absltest.skipUnless(
      interpret_sweep._HAS_EXACT_DMA_SLOTS,
      "needs InterpretParams(exact_dma_clock_slots=), not in older JAX",
  )
  def test_too_few_exact_dma_slots_falls_back_to_shared_slots(self):
    scope = findings.Scope(shapes=("f32[16,128]",), target="tpu7x")
    result = interpret_sweep.run(
        three_copies_kernel,
        (_input(),),
        scope,
        budget_s=600.0,
        exact_dma_slots=2,
    )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertIn("exact_dma_clock_slots_exhausted:2", result.reasons)

  def test_jax_without_exact_dma_slots_still_runs(self):
    # Older JAX releases have no `exact_dma_clock_slots` parameter.
    scope = findings.Scope(shapes=("f32[16,128]",), target="tpu7x")
    with mock.patch.object(interpret_sweep, "_HAS_EXACT_DMA_SLOTS", False):
      result = interpret_sweep.run(
          clean_kernel, (_input(),), scope, budget_s=600.0
      )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertTrue(
        any("shares DMA clock entries" in a for a in result.scope.assumptions),
        result.scope.assumptions,
    )

  def test_seeds_must_not_be_empty(self):
    scope = findings.Scope(shapes=(), target="tpu7x")
    with self.assertRaisesRegex(ValueError, "seeds must not be empty"):
      interpret_sweep.run(
          clean_kernel, (_input(),), scope, budget_s=1.0, seeds=()
      )

  def test_cli_exits_five_on_a_finding(self):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      # The CLI loads kernels from `path.py:fn`, so this points it at a
      # kernel defined in this test file.
      code = xparity_cli.main([
          "xparity",
          "formal",
          f"--kernel={__file__}:uninitialized_accumulator_kernel",
          "--shapes=f32[16,128]",
          "--checks=interpret_sweep",
          "--json",
      ])
    self.assertEqual(code, xparity_cli.EXIT_FINDINGS)
    report = json.loads(out.getvalue())
    self.assertEqual(report["results"][0]["check"], _CHECK)
    self.assertEqual(
        report["results"][0]["findings"][0]["rule"], "uninitialized_read"
    )


if __name__ == "__main__":
  absltest.main()
