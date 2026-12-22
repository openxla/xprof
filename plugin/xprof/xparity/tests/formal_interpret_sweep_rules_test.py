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
"""Tests for interpret_sweep rules that need their own kernels or inputs."""

import contextlib
import dataclasses
import io
from unittest import mock

from absl.testing import absltest
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import api
from xprof.xparity.formal import findings
from xprof.xparity.formal import interpret_sweep

_ROWS = 16
_COLS = 128
_BLOCK = 8
_CHECK = interpret_sweep.CHECK


def _run(fn, args):
  return api.check(fn, args, checks=(_CHECK,)).result(_CHECK)


def _rules(result):
  return sorted({f.rule for f in result.findings})


def _copy_body(x_ref, o_ref):
  o_ref[...] = x_ref[...]


def revisit_kernel(x):
  # Grid point 2 writes output block 0 again after grid point 1 moved to
  # block 1, so the result of grid point 0 is lost.
  return pl.pallas_call(
      _copy_body,
      out_shape=jax.ShapeDtypeStruct((2 * _BLOCK, _COLS), x.dtype),
      grid=(3,),
      in_specs=[pl.BlockSpec((_BLOCK, _COLS), lambda i: (i, 0))],
      out_specs=pl.BlockSpec((_BLOCK, _COLS), lambda i: (i % 2, 0)),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,)
      ),
  )(x)


def _add_one_body(x_ref, o_ref):
  o_ref[...] = x_ref[...] + 1.0


def add_one_kernel(x):
  return pl.pallas_call(
      _add_one_body,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(x.shape[0] // _BLOCK,),
      in_specs=[pl.BlockSpec((_BLOCK, _COLS), lambda i: (i, 0))],
      out_specs=pl.BlockSpec((_BLOCK, _COLS), lambda i: (i, 0)),
  )(x)


# Tile size of the kernels below whose leading grid axis has 1 point.
_TILE = 128


def _matmul_body(x_ref, y_ref, o_ref, acc_ref):
  @pl.when(pl.program_id(2) == 0)
  def _init():
    acc_ref[...] = jnp.zeros_like(acc_ref)

  acc_ref[...] += jnp.dot(
      x_ref[...],
      y_ref[...],
      preferred_element_type=jnp.float32,
      precision=jax.lax.Precision.HIGHEST,
  )

  @pl.when(pl.program_id(2) == pl.num_programs(2) - 1)
  def _store():
    o_ref[...] = acc_ref[...]


def accumulating_matmul_kernel(x, y):
  # A correct tiled matmul. Its grid is (m // 128, n // 128, k // 128), so
  # an m of 128 gives a leading axis with 1 point.
  m, k = x.shape
  _, n = y.shape
  return pl.pallas_call(
      _matmul_body,
      grid=(m // _TILE, n // _TILE, k // _TILE),
      in_specs=[
          pl.BlockSpec((_TILE, _TILE), lambda i, j, kk: (i, kk)),
          pl.BlockSpec((_TILE, _TILE), lambda i, j, kk: (kk, j)),
      ],
      out_specs=pl.BlockSpec((_TILE, _TILE), lambda i, j, kk: (i, j)),
      out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
      scratch_shapes=[pltpu.VMEM((_TILE, _TILE), jnp.float32)],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(
              pltpu.PARALLEL,
              pltpu.PARALLEL,
              pltpu.ARBITRARY,
          )
      ),
  )(x, y)


def _logsumexp_body(x_ref, o_ref, max_ref, sum_ref):
  j = pl.program_id(1)

  @pl.when(j == 0)
  def _init():
    max_ref[...] = jnp.full(max_ref.shape, -jnp.inf, max_ref.dtype)
    sum_ref[...] = jnp.zeros_like(sum_ref)

  x = x_ref[...]
  new_max = jnp.maximum(max_ref[...], jnp.max(x, axis=-1, keepdims=True))
  sum_ref[...] = sum_ref[...] * jnp.exp(max_ref[...] - new_max) + jnp.sum(
      jnp.exp(x - new_max), axis=-1, keepdims=True
  )
  max_ref[...] = new_max

  @pl.when(j == pl.num_programs(1) - 1)
  def _store():
    o_ref[...] = max_ref[...] + jnp.log(sum_ref[...])


def row_logsumexp_kernel(x):
  # A correct row log-sum-exp over column blocks. 128 rows give a leading
  # grid axis with 1 point.
  rows, cols = x.shape
  return pl.pallas_call(
      _logsumexp_body,
      grid=(rows // _TILE, cols // _TILE),
      in_specs=[pl.BlockSpec((_TILE, _TILE), lambda i, j: (i, j))],
      out_specs=pl.BlockSpec((_TILE, 1), lambda i, j: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((rows, 1), jnp.float32),
      scratch_shapes=[
          pltpu.VMEM((_TILE, 1), jnp.float32),
          pltpu.VMEM((_TILE, 1), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY)
      ),
  )(x)


def _grid_assumptions(result):
  return [a for a in result.scope.assumptions if a.startswith("grid reduced")]


class InterpretSweepRulesTest(absltest.TestCase):

  def test_grid_axis_with_one_point_must_keep_it(self):
    traced = interpret_sweep._Traced  # pylint: disable=protected-access
    accepts = interpret_sweep._same_kernel_smaller_grid  # pylint: disable=protected-access
    full = traced(signatures=("k",), grids=((1, 8),))
    self.assertFalse(accepts(full, traced(signatures=("k",), grids=((0, 8),))))
    self.assertFalse(accepts(full, traced(signatures=("k",), grids=((1, 1),))))
    self.assertTrue(accepts(full, traced(signatures=("k",), grids=((1, 2),))))

  def test_tiled_matmul_with_one_row_tile_is_clean(self):
    rng = np.random.default_rng(301)
    x = rng.standard_normal((_TILE, 4 * _TILE), dtype=np.float32)
    y = rng.standard_normal((4 * _TILE, 2 * _TILE), dtype=np.float32)
    result = _run(accumulating_matmul_kernel, (x, y))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEmpty(result.findings)
    for assumption in _grid_assumptions(result):
      self.assertNotIn("(0,", assumption)

  def test_row_logsumexp_with_one_row_tile_is_clean(self):
    rng = np.random.default_rng(1002)
    x = rng.standard_normal((_TILE, 8 * _TILE), dtype=np.float32)
    result = _run(row_logsumexp_kernel, (x,))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEmpty(result.findings)
    for assumption in _grid_assumptions(result):
      self.assertNotIn("(0,", assumption)

  def test_output_that_changes_with_the_schedule_is_a_finding(self):
    # Interpret mode runs this kernel the same way under every schedule, so
    # the eager runs are made to give another output, as a kernel that reads
    # a buffer before its DMA lands would.
    real_execute = interpret_sweep._execute  # pylint: disable=protected-access

    def eager_differs(fn, args, step, vmap_semantics=False):
      outcome = real_execute(fn, args, step, vmap_semantics)
      if step.dma_execution_mode != "eager" or outcome.leaves is None:
        return outcome
      return dataclasses.replace(
          outcome, leaves=[leaf + 1.0 for leaf in outcome.leaves]
      )

    x = np.zeros((_ROWS, _COLS), np.float32)
    with mock.patch.object(
        interpret_sweep, "_execute", autospec=True, side_effect=eager_differs
    ):
      result = _run(add_one_kernel, (x,))
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(_rules(result), ["schedule_dependent_output"])
    witness = result.findings[0].witness
    self.assertEqual(witness["params"]["dma_execution_mode"], "eager")
    self.assertEqual(witness["differing_elements"], _ROWS * _COLS)

  def test_output_block_revisit(self):
    x = np.ones((3 * _BLOCK, _COLS), np.float32)
    result = _run(revisit_kernel, (x,))
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(_rules(result), ["output_block_revisit"])
    self.assertIn("Revisited block", result.findings[0].witness["matched_text"])

  def test_semaphore_error_maps_to_its_rule(self):
    step = interpret_sweep._Run("strict", "on_wait", 0)  # pylint: disable=protected-access
    scope = findings.Scope(shapes=("f32[8,128]",), target="tpu7x")
    error = RuntimeError("Semaphore 3 has non-zero count at kernel exit")
    finding = interpret_sweep._exception_finding(  # pylint: disable=protected-access
        error, step, scope, "pallas_call[k]"
    )
    self.assertIsNotNone(finding)
    assert finding is not None
    self.assertEqual(finding.rule, "semaphore_or_dma_error")
    self.assertEqual(finding.witness["pass"], "strict")

  def test_effects_barrier_runs_when_the_kernel_raises(self):
    # A late interpret-mode print must be flushed inside the stdout capture,
    # also when the wrapper raises after it dispatched a kernel.
    def raising(x):
      del x
      raise ValueError("kernel wrapper failed")

    step = interpret_sweep._Run("strict", "on_wait", 0)  # pylint: disable=protected-access
    with mock.patch.object(
        jax, "effects_barrier", autospec=True, wraps=jax.effects_barrier
    ) as barrier:
      outcome = interpret_sweep._execute(  # pylint: disable=protected-access
          raising, [np.zeros((_BLOCK, _COLS), np.float32)], step
      )
    self.assertIsInstance(outcome.error, ValueError)
    barrier.assert_called()

  def test_effects_barrier_error_does_not_hide_the_kernel_error(self):
    def raising(x):
      del x
      raise ValueError("kernel wrapper failed")

    step = interpret_sweep._Run("strict", "on_wait", 0)  # pylint: disable=protected-access
    with mock.patch.object(
        jax,
        "effects_barrier",
        autospec=True,
        side_effect=RuntimeError("barrier failed"),
    ):
      outcome = interpret_sweep._execute(  # pylint: disable=protected-access
          raising, [np.zeros((_BLOCK, _COLS), np.float32)], step
      )
    self.assertIsInstance(outcome.error, ValueError)

  def test_nonzero_semaphore_at_exit_caught_end_to_end(self):
    def leaked_sem_body(x_ref, o_ref, sem):
      pl.semaphore_signal(sem, 1)
      o_ref[...] = x_ref[...]

    def leaked_sem_kernel(x):
      return pl.pallas_call(
          leaked_sem_body,
          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          scratch_shapes=[pltpu.SemaphoreType.REGULAR],
      )(x)

    x = np.zeros((_ROWS, _COLS), np.float32)
    outer_stdout = io.StringIO()
    with contextlib.redirect_stdout(outer_stdout):
      result = _run(leaked_sem_kernel, (x,))
    # Interpret mode's warning must be captured rather than leaked to stdout.
    self.assertEqual(outer_stdout.getvalue(), "")
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(_rules(result), ["semaphore_or_dma_error"])
    self.assertIn(
        "has non-zero count", result.findings[0].witness["matched_text"]
    )

  def test_unmatched_error_gives_no_finding(self):
    step = interpret_sweep._Run("strict", "on_wait", 0)  # pylint: disable=protected-access
    scope = findings.Scope(shapes=("f32[8,128]",), target="tpu7x")
    finding = interpret_sweep._exception_finding(  # pylint: disable=protected-access
        ValueError("something else"), step, scope, "pallas_call[k]"
    )
    self.assertIsNone(finding)

  def test_interpreter_semaphore_id_collision_gives_no_finding(self):
    # The interpreter numbers its own semaphores from 2000, so a valid
    # collective_id can collide with them. That is not a kernel bug.
    step = interpret_sweep._Run("strict", "on_wait", 0)  # pylint: disable=protected-access
    scope = findings.Scope(shapes=("f32[8,128]",), target="tpu7x")
    error = ValueError("Semaphore 2000 occurs as both fixed-id and internal.")
    finding = interpret_sweep._exception_finding(  # pylint: disable=protected-access
        error, step, scope, "pallas_call[k]"
    )
    self.assertIsNone(finding)

  def test_odd_factor_chains_keep_each_chain_divisible(self):
    candidates = interpret_sweep._candidate_sizes(3072, [1, 128, 192])  # pylint: disable=protected-access
    chains = interpret_sweep._odd_factor_chains(candidates)  # pylint: disable=protected-access
    self.assertEqual(
        chains,
        [
            [384, 768, 1536],
            [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
        ],
    )

  def test_odd_factor_chains_find_a_size_off_the_largest_candidate(self):
    candidates = interpret_sweep._candidate_sizes(240, [1, 12, 20])  # pylint: disable=protected-access
    chains = interpret_sweep._odd_factor_chains(candidates)  # pylint: disable=protected-access
    self.assertEqual(chains, [[40, 80], [24, 48], [2, 4, 8, 16]])

  def test_nan_input_skips_the_uninitialized_read_rule(self):
    x = np.zeros((_ROWS, _COLS), np.float32)
    x[3, 5] = np.nan
    result = _run(add_one_kernel, (x,))
    self.assertIn("uninitialized_read_skipped:input_has_nan", result.reasons)
    self.assertNotIn("uninitialized_read", _rules(result))


if __name__ == "__main__":
  absltest.main()
