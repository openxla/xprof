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
"""Tests for the interpret_sweep formal check."""

import contextlib
import functools
import io
import json
import types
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
from xprof.xparity.formal import jaxpr_util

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


_real_sweep = interpret_sweep._sweep  # pylint: disable=protected-access


def _fake_reduced_finding(
    run_s, *, rule="uninitialized_read", full_sweep=_real_sweep
):
  """Returns a `_sweep` stand-in that makes the reduced sweep find a defect.

  Args:
    run_s: Run time that the fake reduced run reports.
    rule: Rule of the fake finding on the reduced grid.
    full_sweep: The `_sweep` to run at full size. The default is the real one.
  """

  def sweep(state, seeds):
    if not any(
        a.startswith("grid reduced") for a in state.base_scope.assumptions
    ):
      return full_sweep(state, seeds)
    step = interpret_sweep._Run(  # pylint: disable=protected-access
        "strict", "on_wait", seeds[0], uninitialized_memory="nan"
    )
    state.labels.append(step.label)
    state.run_s += run_s
    state.found.append(
        interpret_sweep._output_finding(  # pylint: disable=protected-access
            rule,
            "fake finding on the reduced grid",
            step,
            0,
            {},
            state.scope,
            state.location,
        )
    )
    return state.result(findings.Verdict.FINDING)

  return sweep


def _bare_sweep(**kwargs):
  """Returns a `_Sweep` of `clean_kernel` with no time limit and no runs."""
  fields = dict(
      fn=clean_kernel,
      args=[_input()],
      location="pallas_call[k]",
      base_scope=findings.Scope(shapes=("f32[16,128]",), target="tpu7x"),
      budget_s=float("inf"),
      start=0.0,
  )
  fields.update(kwargs)
  return interpret_sweep._Sweep(**fields)  # pylint: disable=protected-access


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

  @parameterized.named_parameters(
      dict(testcase_name="gpu", target="gpu"),
      dict(testcase_name="cpu", target="cpu"),
  )
  def test_non_tpu_target_is_out_of_scope(self, target):
    result = _run(clean_kernel, (_input(),), target=target)
    self.assertEqual(result.verdict, findings.Verdict.OUT_OF_SCOPE, result)
    self.assertEqual(result.reasons, ("non_tpu_target",))
    self.assertEqual(result.scope.target, target)

  def test_run_with_non_tpu_target_does_not_trace(self):
    scope = findings.Scope(shapes=("f32[16,128]",), target="gpu")
    with mock.patch.object(jaxpr_util, "trace", autospec=True) as trace:
      result = interpret_sweep.run(
          clean_kernel, (_input(),), scope, budget_s=600.0, is_tpu_target=False
      )
    trace.assert_not_called()
    self.assertEqual(result.verdict, findings.Verdict.OUT_OF_SCOPE)
    self.assertEqual(result.reasons, ("non_tpu_target",))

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
    # The witness names the NaN run, so its params reproduce the NaN output.
    self.assertEqual(witness["pass"], "strict")
    self.assertEqual(witness["params"]["uninitialized_memory"], "nan")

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
    x = _input()
    scope = findings.Scope(
        target="tpu7x",
        shapes=(f"f32[{_ROWS},{_COLS}]",),
    )
    result = interpret_sweep.run(clean_kernel, (x,), scope, budget_s=0.0)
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
    def deterministic_sweep(state, seeds):
      res = _real_sweep(state, seeds)
      state.run_s = 10.0
      return res

    with mock.patch.object(
        interpret_sweep,
        "_sweep",
        autospec=True,
        side_effect=deterministic_sweep,
    ):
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
    with mock.patch.object(
        interpret_sweep,
        "_reduced_then_full",
        autospec=True,
        wraps=interpret_sweep._reduced_then_full,  # pylint: disable=protected-access
    ) as reduced_then_full:
      result = _run(size_dependent_body_kernel, (_rows_input(_MEDIUM_ROWS),))
    reduced_then_full.assert_not_called()
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEqual(result.scope.shapes, (f"f32[{_MEDIUM_ROWS},{_COLS}]",))
    self.assertFalse(
        [a for a in result.scope.assumptions if a.startswith("grid reduced")]
    )

  def test_race_found_on_reduced_grid_is_confirmed_at_full_size(self):
    result = _run(
        tiled_copy_race_kernel, (_rows_input(_MEDIUM_ROWS),), budget_s=600.0
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(_rules(result), ["data_race"])
    scope = result.findings[0].scope
    self.assertEqual(scope.shapes, (f"f32[{_MEDIUM_ROWS},{_COLS}]",))
    self.assertFalse(
        [a for a in scope.assumptions if a.startswith("grid reduced")]
    )

  def test_reduced_finding_that_full_size_cannot_check_is_unknown(self):
    # The fake reduced run takes 10 s, so the full-size check of 1024 grid
    # points cannot fit in the budget.
    with mock.patch.object(
        interpret_sweep,
        "_sweep",
        autospec=True,
        side_effect=_fake_reduced_finding(run_s=10.0),
    ):
      result = _run(clean_kernel, (_rows_input(_LARGE_ROWS),))
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertEmpty(result.findings)
    self.assertIn("full_size_skipped:estimate_over_budget", result.reasons)
    self.assertIn(
        "reduced_grid_finding_unconfirmed:uninitialized_read", result.reasons
    )

  def test_reduced_finding_not_seen_at_full_size_is_dropped(self):
    with mock.patch.object(
        interpret_sweep,
        "_sweep",
        autospec=True,
        side_effect=_fake_reduced_finding(run_s=0.0),
    ):
      result = _run(clean_kernel, (_rows_input(_MEDIUM_ROWS),), budget_s=600.0)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEqual(result.scope.shapes, (f"f32[{_MEDIUM_ROWS},{_COLS}]",))
    self.assertIn(
        "reduced_grid_finding_not_reproduced:uninitialized_read",
        result.reasons,
    )

  def test_reduced_data_race_with_full_dma_slot_exhaustion_is_unknown(self):
    def full_sweep(state, seeds):
      step = interpret_sweep._Run(  # pylint: disable=protected-access
          "strict", "on_wait", seeds[0], uninitialized_memory="nan"
      )
      state.labels.append(step.label)
      state.reasons.append("exact_dma_clock_slots_exhausted:2")
      state.dma_slots_exhausted = True
      return state.result(findings.Verdict.BOUNDED_PASS)

    with mock.patch.object(
        interpret_sweep,
        "_sweep",
        autospec=True,
        side_effect=_fake_reduced_finding(
            run_s=0.0, rule="data_race", full_sweep=full_sweep
        ),
    ):
      result = _run(clean_kernel, (_rows_input(_MEDIUM_ROWS),), budget_s=600.0)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertEmpty(result.findings)
    self.assertIn("exact_dma_clock_slots_exhausted:2", result.reasons)
    self.assertIn("reduced_grid_finding_unconfirmed:data_race", result.reasons)

  def test_reduced_uninit_with_tail_nan_at_full_size_is_unknown(self):
    x = _rows_input(_MEDIUM_ROWS)
    # Place a NaN outside the trimmed reduced prefix so the reduced sweep
    # runs `_check_uninitialized` while the full-size sweep skips it.
    x[-1, 0] = np.nan
    with mock.patch.object(
        interpret_sweep,
        "_sweep",
        autospec=True,
        side_effect=_fake_reduced_finding(run_s=0.0),
    ):
      result = _run(clean_kernel, (x,), budget_s=600.0)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertEmpty(result.findings)
    self.assertIn("uninitialized_read_skipped:input_has_nan", result.reasons)
    self.assertIn(
        "reduced_grid_finding_unconfirmed:uninitialized_read", result.reasons
    )

  def test_reduced_finding_with_full_size_interpret_error_is_unconfirmed(self):
    def full_sweep(state, seeds):
      state.labels.append(f"strict:on_wait:seed={seeds[0]}")
      return state.unknown("interpret_error:RuntimeError:boom")

    with mock.patch.object(
        interpret_sweep,
        "_sweep",
        autospec=True,
        side_effect=_fake_reduced_finding(run_s=0.0, full_sweep=full_sweep),
    ):
      result = _run(clean_kernel, (_rows_input(_MEDIUM_ROWS),), budget_s=600.0)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertIn("interpret_error:RuntimeError:boom", result.reasons)
    self.assertIn(
        "reduced_grid_finding_unconfirmed:uninitialized_read", result.reasons
    )
    self.assertFalse(
        any("not_reproduced" in r for r in result.reasons), result.reasons
    )

  def test_dma_flag_without_reason_makes_reduced_race_unknown(self):
    def full_sweep(state, seeds):
      state.labels.append(f"strict:on_wait:seed={seeds[0]}")
      state.dma_slots_exhausted = True
      return state.result(findings.Verdict.BOUNDED_PASS)

    with mock.patch.object(
        interpret_sweep,
        "_sweep",
        autospec=True,
        side_effect=_fake_reduced_finding(
            run_s=0.0, rule="data_race", full_sweep=full_sweep
        ),
    ):
      result = _run(clean_kernel, (_rows_input(_MEDIUM_ROWS),), budget_s=600.0)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertEmpty(result.findings)
    self.assertIn("reduced_grid_finding_unconfirmed:data_race", result.reasons)
    self.assertFalse(
        any(r.startswith("exact_dma_clock_slots") for r in result.reasons),
        result.reasons,
    )

  def test_budget_flag_without_reason_leaves_reduced_finding_undecided(self):
    def full_sweep(state, seeds):
      state.labels.append(f"strict:on_wait:seed={seeds[0]}")
      state.budget_exceeded = True
      return state.unknown("stopped")

    with mock.patch.object(
        interpret_sweep,
        "_sweep",
        autospec=True,
        side_effect=_fake_reduced_finding(run_s=0.0, full_sweep=full_sweep),
    ):
      result = _run(clean_kernel, (_rows_input(_MEDIUM_ROWS),), budget_s=600.0)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertIn("full_size_budget_exceeded", result.reasons)
    self.assertIn(
        "reduced_grid_finding_unconfirmed:uninitialized_read", result.reasons
    )
    self.assertNotIn("stopped", result.reasons)

  @parameterized.named_parameters(
      dict(
          testcase_name="race_with_shared_slots",
          rule="data_race",
          flags=dict(dma_slots_exhausted=True),
          unconfirmed=True,
      ),
      dict(
          testcase_name="uninit_with_skipped_pass",
          rule="uninitialized_read",
          flags=dict(uninit_check_skipped=True),
          unconfirmed=True,
      ),
      dict(
          testcase_name="race_with_skipped_uninit_pass",
          rule="data_race",
          flags=dict(uninit_check_skipped=True),
          unconfirmed=False,
      ),
      dict(
          testcase_name="uninit_with_shared_slots",
          rule="uninitialized_read",
          flags=dict(dma_slots_exhausted=True),
          unconfirmed=False,
      ),
      dict(
          testcase_name="no_flags",
          rule="data_race",
          flags={},
          unconfirmed=False,
      ),
  )
  def test_confirm_reduced_finding(self, rule, flags, unconfirmed):
    reduced = _bare_sweep()
    step = interpret_sweep._Run("strict", "on_wait", 0)  # pylint: disable=protected-access
    reduced.found.append(
        interpret_sweep._output_finding(  # pylint: disable=protected-access
            rule, "fake", step, 0, {}, reduced.scope, reduced.location
        )
    )
    reduced_result = reduced.result(findings.Verdict.FINDING)
    full = _bare_sweep(**flags)
    full_result = full.result(findings.Verdict.BOUNDED_PASS)
    result = interpret_sweep._confirm_reduced_finding(  # pylint: disable=protected-access
        reduced_result, full_result, full
    )
    if unconfirmed:
      self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
      self.assertEmpty(result.findings)
      self.assertEqual(
          result.reasons, (f"reduced_grid_finding_unconfirmed:{rule}",)
      )
    else:
      self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
      self.assertEqual(
          result.reasons, (f"reduced_grid_finding_not_reproduced:{rule}",)
      )

  def test_execute_with_slot_fallback_runs_again_with_shared_slots(self):
    errors = [RuntimeError("exact_dma_clock_slots=2 exhausted"), None]

    def fake_execute(fn, args, step, vmap_semantics=False):
      del fn, args, step, vmap_semantics
      error = errors.pop(0)
      leaves = None if error else [np.zeros((1,), np.float32)]
      return interpret_sweep._Outcome(leaves, error)  # pylint: disable=protected-access

    sweep = _bare_sweep()
    step = interpret_sweep._Run("strict", "on_wait", 0, exact_dma_slots=2)  # pylint: disable=protected-access
    with mock.patch.object(
        interpret_sweep, "_execute", autospec=True, side_effect=fake_execute
    ):
      outcome, ran = interpret_sweep._execute_with_slot_fallback(  # pylint: disable=protected-access
          sweep, step
      )
    self.assertIsInstance(outcome, interpret_sweep._Outcome)  # pylint: disable=protected-access
    self.assertIsNone(ran.exact_dma_slots)
    self.assertTrue(sweep.dma_slots_exhausted)
    self.assertEqual(sweep.reasons, ["exact_dma_clock_slots_exhausted:2"])
    self.assertLen(sweep.labels, 2)

  def test_execute_with_slot_fallback_keeps_other_errors(self):
    def fake_execute(fn, args, step, vmap_semantics=False):
      del fn, args, step, vmap_semantics
      return interpret_sweep._Outcome(None, RuntimeError("boom"))  # pylint: disable=protected-access

    sweep = _bare_sweep()
    step = interpret_sweep._Run("strict", "on_wait", 0, exact_dma_slots=2)  # pylint: disable=protected-access
    with mock.patch.object(
        interpret_sweep, "_execute", autospec=True, side_effect=fake_execute
    ):
      outcome, ran = interpret_sweep._execute_with_slot_fallback(  # pylint: disable=protected-access
          sweep, step
      )
    self.assertEqual(outcome, "interpret_error:RuntimeError:boom")
    self.assertIs(ran, step)
    self.assertFalse(sweep.dma_slots_exhausted)
    self.assertEmpty(sweep.reasons)
    self.assertLen(sweep.labels, 1)

  def test_budget_reason_sets_budget_exceeded(self):
    sweep = _bare_sweep()
    sweep.labels.append("strict:on_wait:seed=0")
    self.assertEqual(sweep.budget_reason(), "budget_exceeded_after_1_runs")
    self.assertTrue(sweep.budget_exceeded)
    self.assertEmpty(sweep.reasons)

  def test_nan_input_sets_uninit_check_skipped(self):
    x = _input()
    x[0, 0] = np.nan
    sweep = _bare_sweep(args=[x])
    result = interpret_sweep._sweep(sweep, (0,))  # pylint: disable=protected-access
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertTrue(sweep.uninit_check_skipped)
    self.assertFalse(sweep.dma_slots_exhausted)
    self.assertFalse(sweep.budget_exceeded)

  def test_zero_budget_skips_reduction_search_and_keeps_full_scope(self):
    x = _rows_input(_LARGE_ROWS)
    scope = findings.Scope(
        target="tpu7x",
        shapes=(f"f32[{_LARGE_ROWS},{_COLS}]",),
    )
    with mock.patch.object(
        interpret_sweep, "_find_reduction", autospec=True
    ) as find_reduction:
      result = interpret_sweep.run(clean_kernel, (x,), scope, budget_s=0.0)
    find_reduction.assert_not_called()
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertEqual(result.reasons, ("budget_exceeded_after_0_runs",))
    self.assertFalse(
        [a for a in result.scope.assumptions if a.startswith("grid reduced")]
    )

  def test_find_reduction_stops_when_budget_expires(self):
    x = _rows_input(_LARGE_ROWS)
    sites = jaxpr_util.pallas_calls(jaxpr_util.trace(clean_kernel, (x,)))
    self.assertLen(sites, 1)
    # Probe _find_reduction directly with an already-expired budget check.
    with mock.patch.object(
        interpret_sweep, "_trace_calls", autospec=True
    ) as trace_calls:
      result = interpret_sweep._find_reduction(  # pylint: disable=protected-access
          clean_kernel,
          [x],
          sites,
          out_of_budget=lambda: True,
      )
    self.assertIsNone(result)
    trace_calls.assert_not_called()

  def test_prefetch_scalar_grid_spec_masks_short_dtype_shapes(self):
    def body(idx_ref, x_ref, o_ref):
      del idx_ref
      o_ref[...] = x_ref[...]

    def prefetch_kernel(idx, x):
      grid_len = idx.shape[0]
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=1,
              grid=(grid_len,),
              in_specs=[
                  pl.BlockSpec((_BLOCK, _COLS), lambda i, idx: (idx[i], 0))
              ],
              out_specs=pl.BlockSpec((_BLOCK, _COLS), lambda i, idx: (i, 0)),
          ),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(pltpu.PARALLEL,)
          ),
      )(idx, x)

    small_eqn = jax.make_jaxpr(prefetch_kernel)(
        np.arange(2, dtype=np.int32), _rows_input(2 * _BLOCK)
    ).jaxpr.eqns[0]
    large_eqn = jax.make_jaxpr(prefetch_kernel)(
        np.arange(4, dtype=np.int32), _rows_input(4 * _BLOCK)
    ).jaxpr.eqns[0]
    self.assertEqual(
        interpret_sweep._call_signature(small_eqn),  # pylint: disable=protected-access
        interpret_sweep._call_signature(large_eqn),  # pylint: disable=protected-access
    )

  def test_prefetch_masking_does_not_mask_smem_scratch_shapes(self):
    def body(idx_ref, x_ref, o_ref, scratch_ref):
      del idx_ref, scratch_ref
      o_ref[...] = x_ref[...]

    def scratch_kernel(idx, x):
      grid_len = idx.shape[0]
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=1,
              grid=(grid_len,),
              in_specs=[
                  pl.BlockSpec((_BLOCK, _COLS), lambda i, idx: (idx[i], 0))
              ],
              out_specs=pl.BlockSpec((_BLOCK, _COLS), lambda i, idx: (i, 0)),
              scratch_shapes=[pltpu.SMEM((grid_len,), jnp.int32)],
          ),
      )(idx, x)

    small_eqn = jaxpr_util.pallas_calls(
        jaxpr_util.trace(
            scratch_kernel,
            (np.arange(2, dtype=np.int32), _rows_input(2 * _BLOCK)),
        )
    )[0].eqn
    large_eqn = jaxpr_util.pallas_calls(
        jaxpr_util.trace(
            scratch_kernel,
            (np.arange(4, dtype=np.int32), _rows_input(4 * _BLOCK)),
        )
    )[0].eqn
    self.assertNotEqual(
        interpret_sweep._call_signature(small_eqn),  # pylint: disable=protected-access
        interpret_sweep._call_signature(large_eqn),  # pylint: disable=protected-access
    )

  def test_prefetch_masking_matches_whole_dtype_names_only(self):
    # `f16[4]` must not match inside `bf16[4]`, and `int32[4]` must not match
    # inside `uint32[4]`. Otherwise two kernels whose other operands differ
    # only in size get the same signature.
    mask = interpret_sweep._mask_prefetch_shapes  # pylint: disable=protected-access
    self.assertNotEqual(
        mask("p:f16[4] q:bf16[4] r:uint32[4]", ["f16[4]", "int32[4]"]),
        mask("p:f16[8] q:bf16[8] r:uint32[8]", ["f16[8]", "int32[8]"]),
    )
    self.assertEqual(
        mask("(f16[4], int32[4]) bf16[4] uint32[4]", ["f16[4]", "int32[4]"]),
        "(f16[*], int32[*]) bf16[4] uint32[4]",
    )

  def test_grid_points_uses_unbounded_int_product(self):
    # pylint: disable=protected-access
    self.assertEqual(
        interpret_sweep._grid_points(((1 << 40, 1 << 40), ())),
        (1 << 80) + 1,
    )
    # pylint: enable=protected-access

  def test_zero_sized_block_dimension_ignored_in_candidate_sizes(self):
    self.assertEqual(
        interpret_sweep._candidate_sizes(64, [0, -8, 8]),  # pylint: disable=protected-access
        [16, 32],
    )
    fake_mapping = types.SimpleNamespace(
        block_aval=jax.ShapeDtypeStruct((0, 8), np.float32)
    )
    fake_gm = types.SimpleNamespace(block_mappings=[fake_mapping])
    fake_eqn = types.SimpleNamespace(params={"grid_mapping": fake_gm})
    fake_site = jaxpr_util.Site(
        eqn=fake_eqn, path="pallas_call#0", pallas_call=None
    )
    self.assertEqual(
        interpret_sweep._block_sizes([fake_site]),  # pylint: disable=protected-access
        [1, 8],
    )

  def test_reduce_grid_false_runs_full_size(self):
    scope = findings.Scope(shapes=("f32[64,128]",), target="tpu7x")
    with mock.patch.object(
        interpret_sweep, "_find_reduction", autospec=True
    ) as find_reduction:
      result = interpret_sweep.run(
          clean_kernel,
          (_rows_input(_MEDIUM_ROWS),),
          scope,
          budget_s=600.0,
          reduce_grid=False,
      )
    find_reduction.assert_not_called()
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
    witness = result.findings[0].witness
    self.assertEqual(witness["pass"], "strict")
    self.assertEqual(
        witness["params"]["exact_dma_clock_slots"],
        interpret_sweep.DEFAULT_EXACT_DMA_SLOTS,
    )
    # Witness params replay the InterpretParams directly and reproduce the race.
    replay_params = pltpu.InterpretParams(**witness["params"])
    self.addCleanup(pltpu.reset_tpu_interpret_mode_state)
    pltpu.reset_tpu_interpret_mode_state()
    with self.assertRaisesRegex(Exception, r"RACE DETECTED"):
      with (
          jax.default_device(jax.devices("cpu")[0]),
          pltpu.force_tpu_interpret_mode(replay_params),
      ):
        jax.block_until_ready(shared_semaphore_kernel(_input()))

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

  @absltest.skipUnless(
      interpret_sweep._HAS_EXACT_DMA_SLOTS,
      "needs InterpretParams(exact_dma_clock_slots=), not in older JAX",
  )
  def test_slot_exhaustion_uninit_witness_drops_exact_dma_clock_slots(self):
    def three_copies_uninit_body(x_hbm_ref, o_ref, buf_ref, sem):
      rows = _ROWS // 4
      for k in range(3):
        copy = pltpu.make_async_copy(
            x_hbm_ref.at[pl.ds(k * rows, rows)],
            buf_ref.at[pl.ds(k * rows, rows)],
            sem,
        )
        copy.start()
        copy.wait()
      # Leaves the last quarter of buf_ref uninitialized and copies it to out.
      o_ref[...] = buf_ref[...]

    def kernel(x):
      return pl.pallas_call(
          three_copies_uninit_body,
          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          scratch_shapes=[
              pltpu.VMEM(x.shape, x.dtype),
              pltpu.SemaphoreType.DMA,
          ],
      )(x)

    scope = findings.Scope(shapes=("f32[16,128]",), target="tpu7x")
    result = interpret_sweep.run(
        kernel, (_input(),), scope, budget_s=600.0, exact_dma_slots=2
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(_rules(result), ["uninitialized_read"])
    self.assertIn("exact_dma_clock_slots_exhausted:2", result.reasons)
    self.assertNotIn(
        "exact_dma_clock_slots", result.findings[0].witness["params"]
    )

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

  def test_unrelated_deadlock_traceback_is_not_classified_as_finding(self):
    err = RuntimeError('File "deadlock_kernel.py", line 12: boom')
    step = interpret_sweep._Run("strict", "eager", 0, "nan")  # pylint: disable=protected-access
    scope = findings.Scope(shapes=("f32[16,128]",), target="tpu7x")
    self.assertIsNone(
        interpret_sweep._exception_finding(err, step, scope, "loc")  # pylint: disable=protected-access
    )

  def test_donated_jax_array_input_survives_multi_pass_sweep(self):
    @functools.partial(jax.jit, donate_argnums=(0,))
    def donated_kernel(x):
      return clean_kernel(x)

    x_jax = jnp.asarray(_input())
    before = np.asarray(x_jax).copy()
    result = _run(donated_kernel, (x_jax,))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertFalse(x_jax.is_deleted())
    np.testing.assert_array_equal(np.asarray(x_jax), before)

  def test_typed_prng_key_input_passes_sweep(self):
    def keyed_kernel(key, x):
      # Use the typed PRNG key outside the Pallas body so all passes see it.
      bits = jax.random.key_data(key).reshape(-1)[0].astype(x.dtype)
      return clean_kernel(x) + bits * 0.0

    key = jax.random.key(0)
    x = _input()
    scope = findings.Scope(shapes=("key<fry>[]", "f32[16,128]"), target="tpu7x")
    result = interpret_sweep.run(keyed_kernel, (key, x), scope, budget_s=600.0)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_find_reduction_shrinks_coupled_axis_on_square_matmul(self):
    block = 128
    dim = 512

    def body(a_ref, b_ref, out_ref):
      del a_ref, b_ref
      out_ref[...] = jnp.zeros((block, block), dtype=jnp.float32)

    def matmul(a, b):
      m, k = a.shape
      k2, n = b.shape
      if k != k2:
        raise ValueError(f"k mismatch: {k} vs {k2}")
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((m, n), a.dtype),
          grid=(m // block, n // block, k // block),
          in_specs=[
              pl.BlockSpec((block, block), lambda i, j, kk: (i, kk)),
              pl.BlockSpec((block, block), lambda i, j, kk: (kk, j)),
          ],
          out_specs=pl.BlockSpec((block, block), lambda i, j, kk: (i, j)),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(
                  pltpu.PARALLEL,
                  pltpu.PARALLEL,
                  pltpu.ARBITRARY,
              )
          ),
      )(a, b)

    a = np.zeros((dim, dim), dtype=np.float32)
    b = np.zeros((dim, dim), dtype=np.float32)
    sites = jaxpr_util.pallas_calls(jaxpr_util.trace(matmul, (a, b)))
    self.assertLen(sites, 1)
    reduced = interpret_sweep._find_reduction(matmul, [a, b], sites)  # pylint: disable=protected-access
    self.assertIsNotNone(reduced)
    self.assertEqual(reduced.grids, ((2, 2, 2),))
    self.assertEqual(reduced.args[0].shape, (2 * block, 2 * block))
    self.assertEqual(reduced.args[1].shape, (2 * block, 2 * block))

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
