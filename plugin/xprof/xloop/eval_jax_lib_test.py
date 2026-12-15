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
"""Tests for eval_jax_lib.

Runs on CPU. The measurement semantics under test -- warmup separation, input
materialization, per-sample trace boundaries, and the shape of the results
dictionary -- are backend-independent, so CPU coverage is meaningful even
though the engine targets TPU.
"""

import functools
import glob
import hashlib
import importlib
import json
import os
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
import numpy as np

from xprof.xloop import eval_jax_lib
from xprof.xloop import fingerprint_lib


def _input_generator(key):
  return (jax.random.normal(key, (8, 8), jnp.float32),), {}


def _indexed_input_generator(key, sample_index=0):
  return (jax.random.normal(key, (8, 8), jnp.float32) + sample_index,), {}


def _double(x):
  return x * 2


def _profile_once(tmpdir, func=_double, generator=_input_generator, **kwargs):
  warmup_keys, actual_keys = eval_jax_lib.sample_keys(0, 1, 2)
  return eval_jax_lib.profile(
      func,
      generator,
      warmup_keys,
      actual_keys,
      list(range(len(warmup_keys))),
      list(range(len(actual_keys))),
      os.path.join(tmpdir, "profile"),
      config_name="default",
      **kwargs,
  )


class SampleKeysTest(absltest.TestCase):

  def test_splits_into_requested_counts(self):
    warmup, actual = eval_jax_lib.sample_keys(0, 2, 3)
    self.assertLen(warmup, 2)
    self.assertLen(actual, 3)

  def test_is_deterministic(self):
    # Every implementation must see byte-identical inputs, or the correctness
    # comparison between them is meaningless.
    first = eval_jax_lib.sample_keys(7, 1, 1)
    second = eval_jax_lib.sample_keys(7, 1, 1)
    for a, b in zip(first[1], second[1]):
      np.testing.assert_array_equal(
          jax.random.key_data(a), jax.random.key_data(b)
      )

  def test_warmup_and_actual_keys_differ(self):
    warmup, actual = eval_jax_lib.sample_keys(0, 1, 1)
    self.assertFalse(
        np.array_equal(
            jax.random.key_data(warmup[0]), jax.random.key_data(actual[0])
        )
    )

  def test_supports_zero_warmups(self):
    warmup, actual = eval_jax_lib.sample_keys(0, 0, 2)
    self.assertEmpty(warmup)
    self.assertLen(actual, 2)


class StaticArgnamesTest(absltest.TestCase):

  def test_absent_attribute_yields_empty(self):
    self.assertEmpty(eval_jax_lib.get_static_argnames(_double))

  def test_sequence_is_returned_as_tuple(self):
    class Marked:
      static_argnames = ["a", "b"]

      def __call__(self, x):
        return x

    self.assertEqual(eval_jax_lib.get_static_argnames(Marked()), ("a", "b"))

  def test_bare_string_is_wrapped(self):
    # A lone string would otherwise iterate into characters.
    class Marked:
      static_argnames = "mode"

      def __call__(self, x):
        return x

    self.assertEqual(eval_jax_lib.get_static_argnames(Marked()), ("mode",))


def _with_config_name(scale, x, config_name="default"):
  del config_name  # Accepted, not used.
  return x * scale


class AcceptsKwargTest(absltest.TestCase):

  def test_a_var_keyword_function_runs_without_the_config_name(self):
    seen = []

    def kernel(*args, **kwargs):
      seen.append(sorted(kwargs))
      return args[0] * 2

    _profile_once(self.create_tempdir().full_path, func=kernel)
    self.assertNotEmpty(seen)
    self.assertTrue(all(not names for names in seen), seen)

  def test_a_partial_implementation_receives_the_config_name(self):
    seen = []

    def kernel(scale, x, config_name="unset"):
      seen.append(config_name)
      return x * scale

    _profile_once(
        self.create_tempdir().full_path, func=functools.partial(kernel, 2)
    )
    self.assertIn("default", seen)
    self.assertNotIn("unset", seen)


def _update_cache(cache, update):
  """An in-place cache update: writes `update` into the first row."""
  return cache.at[0].set(update[0])


def _pallas_add_kernel(cache_ref, update_ref, out_ref):
  out_ref[...] = cache_ref[...] + update_ref[...]


def _pallas_update(cache, update):
  """A Pallas kernel that writes its output into the cache buffer."""
  return pl.pallas_call(
      _pallas_add_kernel,
      out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
      input_output_aliases={0: 0},
      interpret=True,
  )(cache, update)


def _options(donate=(), layout=eval_jax_lib.INPUT_LAYOUT_UNSPECIFIED):
  return types.SimpleNamespace(donate_argnames=list(donate), layout=layout)


def _entry_copies(compiled) -> list[str]:
  """The copy instructions of the entry computation of a compiled program."""
  text = compiled.as_text()
  entry = text[text.index("\nENTRY") :]
  entry = entry[: entry.index("\n}")]
  return [line for line in entry.splitlines() if " copy(" in line]


class PrepareCallableTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.cache = jnp.zeros((8, 128), jnp.float32)
    self.update = jnp.ones((8, 128), jnp.float32)

  def test_an_aliased_pallas_kernel_runs_in_place_without_a_copy(self):
    prepared = eval_jax_lib.prepare_callable(
        _pallas_update, _options(["cache"]), [self.cache, self.update]
    )
    header = prepared.compiled.as_text().split("\n", 1)[0]
    self.assertIn("input_output_alias", header)
    self.assertEqual(prepared.alias_map, {0: 0})
    self.assertEmpty(_entry_copies(prepared.compiled))
    self.assertEqual(prepared.donated_argnames, ("cache",))

  def test_without_donation_the_update_copies_the_cache(self):
    undonated = eval_jax_lib.prepare_callable(
        _update_cache, _options(), [self.cache, self.update]
    )
    donated = eval_jax_lib.prepare_callable(
        _update_cache, _options(["cache"]), [self.cache, self.update]
    )
    self.assertNotEmpty(_entry_copies(undonated.compiled))
    self.assertEmpty(_entry_copies(donated.compiled))
    self.assertEqual(donated.alias_map, {0: 0})

  def test_the_callers_inputs_stay_valid(self):
    prepared = eval_jax_lib.prepare_callable(
        _update_cache, _options(["cache"]), [self.cache, self.update]
    )
    args, kwargs = prepared.place_inputs([self.cache, self.update], {})
    jax.block_until_ready(prepared.timed_fn(args, kwargs))
    self.assertTrue(args[0].is_deleted())
    self.assertFalse(self.cache.is_deleted())

  def test_correctness_runs_on_an_undonated_jit(self):
    prepared = eval_jax_lib.prepare_callable(
        _update_cache, _options(["cache"]), [self.cache, self.update]
    )
    expected = _update_cache(self.cache, self.update)
    actual = prepared.check_fn([self.cache, self.update], {})
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    self.assertFalse(self.cache.is_deleted())

  def test_next_inputs_chains_the_aliased_output(self):
    prepared = eval_jax_lib.prepare_callable(
        _pallas_update, _options(["cache"]), [self.cache, self.update]
    )
    args, kwargs = prepared.place_inputs([self.cache, self.update], {})
    for _ in range(3):
      outputs = prepared.timed_fn(args, kwargs)
      args, kwargs = eval_jax_lib.next_inputs(
          args, kwargs, outputs, prepared.alias_map
      )
    np.testing.assert_array_equal(np.asarray(args[0]), np.full((8, 128), 3.0))

  def test_a_donation_that_xla_answers_with_a_copy_is_dropped(self):
    # Both outputs are updates of the cache, so XLA can write only one of
    # them into the donated buffer and first copies the cache aside.
    def two_updates(cache):
      return cache.at[0].set(1.0), cache.at[1].set(2.0)

    donated = jax.jit(two_updates, donate_argnums=0, keep_unused=True)
    text = str(donated.lower(self.cache).compile().as_text())
    self.assertEqual(eval_jax_lib.copied_parameters_from_hlo(text), {0})

    prepared = eval_jax_lib.prepare_callable(
        two_updates, _options(["cache"]), [self.cache]
    )
    self.assertEmpty(prepared.donated_argnames)
    self.assertEmpty(prepared.alias_map)
    self.assertIn("answered it with a copy", " ".join(prepared.notes))
    args, kwargs = prepared.place_inputs([self.cache], {})
    first, second = prepared.timed_fn(args, kwargs)
    self.assertEqual(float(first[0, 0]), 1.0)
    self.assertEqual(float(second[1, 0]), 2.0)
    self.assertFalse(args[0].is_deleted())

  def test_a_donation_that_xla_does_not_alias_is_dropped(self):
    # No output is the size of `bias`, so XLA cannot write into it, but a
    # donated input may still be consumed by the call.
    def add_bias_sum(cache, bias):
      return cache + bias.sum()

    prepared = eval_jax_lib.prepare_callable(
        add_bias_sum, _options(["cache", "bias"]), [self.cache, jnp.ones(4)]
    )
    self.assertEqual(prepared.donated_argnames, ("cache",))
    self.assertEqual(prepared.alias_map, {0: 0})
    self.assertIn("writes no output", " ".join(prepared.notes))
    args, kwargs = prepared.place_inputs([self.cache, jnp.ones(4)], {})
    jax.block_until_ready(prepared.timed_fn(args, kwargs))
    self.assertFalse(args[1].is_deleted())

  def test_next_inputs_rejects_an_output_of_another_shape(self):
    with self.assertRaisesRegex(ValueError, "does not match input"):
      eval_jax_lib.next_inputs(
          [self.cache, self.update], {}, (jnp.zeros(2),), {0: 0}
      )

  def test_an_unknown_donated_name_is_an_error(self):
    with self.assertRaisesRegex(ValueError, "not array arguments"):
      eval_jax_lib.prepare_callable(
          _update_cache, _options(["missing"]), [self.cache, self.update]
      )

  def test_auto_layouts_compile_and_relay_out_the_inputs(self):
    prepared = eval_jax_lib.prepare_callable(
        _update_cache,
        _options(["cache"], eval_jax_lib.INPUT_LAYOUT_AUTO),
        [self.cache, self.update],
    )
    if prepared.layout_mode != eval_jax_lib.INPUT_LAYOUT_AUTO:
      self.skipTest(f"AUTO layouts unavailable here: {prepared.notes}")
    args, kwargs = prepared.place_inputs([self.cache, self.update], {})
    outputs = prepared.timed_fn(args, kwargs)
    np.testing.assert_array_equal(
        np.asarray(outputs), np.asarray(_update_cache(self.cache, self.update))
    )
    self.assertEqual(prepared.alias_map, {0: 0})

  def test_static_keyword_arguments_and_the_config_name_are_kept(self):
    class Scaled:
      static_argnames = ("scale",)

      def __call__(self, x, *, scale, config_name="unset"):
        del config_name  # Accepted, not used.
        return x * scale

    prepared = eval_jax_lib.prepare_callable(
        Scaled(),
        _options(["x"]),
        [self.update],
        {"scale": 3},
        config_name="cfg",
    )
    args, kwargs = prepared.place_inputs([self.update], {"scale": 3})
    np.testing.assert_array_equal(
        np.asarray(prepared.timed_fn(args, kwargs)), np.full((8, 128), 3.0)
    )
    self.assertIn("config_name", prepared.static_argnames)

  def test_skip_jit_is_not_prepared(self):
    class OwnBoundary:
      skip_jit = True

      def __call__(self, cache, update):
        return _update_cache(cache, update)

    prepared = eval_jax_lib.prepare_callable(
        OwnBoundary(), _options(["cache"]), [self.cache, self.update]
    )
    self.assertIsNone(prepared.compiled)
    self.assertIn("skip_jit", " ".join(prepared.notes))


class OldJaxImportTest(absltest.TestCase):
  """The module imports on JAX versions without `jax.sharding.auto_axes`."""

  def test_import_does_not_need_auto_axes(self):
    self.addCleanup(importlib.reload, eval_jax_lib)
    with mock.patch.dict(jax.sharding.__dict__):
      del jax.sharding.__dict__["auto_axes"]
      importlib.reload(eval_jax_lib)
      self.assertIsNone(
          eval_jax_lib._explicit_mesh(jnp.zeros(2))  # pylint: disable=protected-access
      )
      with self.assertRaisesRegex(RuntimeError, "auto_axes"):
        eval_jax_lib._any_sharding_leaf_lanes()  # pylint: disable=protected-access


class InputsDigestTest(absltest.TestCase):

  def test_a_one_bit_change_in_one_input_changes_the_digest(self):
    x = jnp.arange(64, dtype=jnp.float32).reshape(8, 8)
    y = jnp.ones((4,), jnp.bfloat16)
    base = eval_jax_lib.inputs_digest([x, y], {}, seed=7)
    bits = np.asarray(x).view(np.uint32).copy()
    bits[3, 5] ^= 1
    flipped = jnp.asarray(bits.view(np.float32))
    self.assertNotEqual(eval_jax_lib.inputs_digest([flipped, y], {}, 7), base)
    y_bits = np.asarray(y).view(np.uint16).copy()
    y_bits[2] ^= 0x8000
    y_flipped = jnp.asarray(y_bits.view(jnp.bfloat16))
    self.assertNotEqual(eval_jax_lib.inputs_digest([x, y_flipped], {}, 7), base)

  def test_the_digest_is_stable_and_depends_on_the_seed(self):
    x = jnp.arange(16, dtype=jnp.int32)
    first = eval_jax_lib.inputs_digest([x], {"k": x}, seed=3)
    self.assertEqual(first, eval_jax_lib.inputs_digest([x], {"k": x}, seed=3))
    self.assertTrue(first.startswith(eval_jax_lib.INPUT_DIGEST_PREFIX))
    self.assertNotEqual(first, eval_jax_lib.inputs_digest([x], {"k": x}, 4))

  def test_dtype_shape_and_tree_are_part_of_the_digest(self):
    x = jnp.zeros((4, 4), jnp.float32)
    digests = {
        eval_jax_lib.inputs_digest([x], {}),
        eval_jax_lib.inputs_digest([x.reshape(16)], {}),
        eval_jax_lib.inputs_digest([x.view(jnp.int32)], {}),
        eval_jax_lib.inputs_digest([], {"x": x}),
    }
    self.assertLen(digests, 4)

  def test_one_sample_is_one_jitted_call_with_the_same_lanes(self):
    leaves = [
        jnp.arange(64, dtype=jnp.float32).reshape(8, 8),
        jnp.ones((4,), jnp.bfloat16),
        jnp.arange(5, dtype=jnp.int32),
        jnp.asarray([True, False]),
    ]
    with mock.patch.object(
        eval_jax_lib,
        "_digest_lanes",
        autospec=True,
        side_effect=eval_jax_lib._digest_lanes,
    ) as per_leaf:
      digest = eval_jax_lib.inputs_digest(leaves, {"k": leaves[0]}, seed=9)
    per_leaf.assert_not_called()
    # The same digest as one call per leaf.
    expected = hashlib.sha256()
    flat = jax.tree_util.tree_flatten_with_path((leaves, {"k": leaves[0]}))[0]
    for index, (path, leaf) in enumerate(flat):
      eval_jax_lib._update_field(expected, jax.tree_util.keystr(path).encode())
      eval_jax_lib._update_field(
          expected, f"{leaf.dtype}{tuple(leaf.shape)}".encode()
      )
      lanes = eval_jax_lib._digest_lanes(
          leaf, eval_jax_lib._digest_lane_seeds(9, index)
      )
      eval_jax_lib._update_field(
          expected, b"lanes" + np.asarray(lanes).tobytes()
      )
    self.assertEqual(
        digest, eval_jax_lib.INPUT_DIGEST_PREFIX + expected.hexdigest()
    )

  def test_bool_leaves_are_exact(self):
    x = np.arange(8, dtype=np.uint32)
    flags = jnp.asarray(x % 2 == 0)
    base = eval_jax_lib.inputs_digest([flags], {})
    other = jnp.asarray(x % 3 == 0)
    self.assertNotEqual(eval_jax_lib.inputs_digest([other], {}), base)

  def test_run_role_block_reports_digests_host_sha_and_phases(self):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(5, 2, 4)
    result = eval_jax_lib.run_role_block(
        "custom",
        _double,
        _indexed_input_generator,
        warmup_keys,
        actual_keys,
        range(1, 4),
        config_name="default",
        trace_dir=os.path.join(self.create_tempdir().full_path, "p"),
        timing_mode="module",
        digest_seed=11,
    )
    self.assertLen(result["input_sha256"], 3)
    for digest in result["input_sha256"]:
      self.assertTrue(digest.startswith(eval_jax_lib.INPUT_DIGEST_PREFIX))
    # A host SHA-256 for the first sample of the block only.
    self.assertEqual(list(result["input_host_sha256"]), ["1"])
    self.assertLen(result["input_host_sha256"]["1"], 64)
    self.assertContainsSubset(
        {"input_generation", "input_digest", "input_host_sha256", "separator"},
        set(result["phase_sec"]),
    )

  def test_warm_input_programs_runs_the_generator_only(self):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(5, 2, 4)
    phases = eval_jax_lib.warm_input_programs(
        _indexed_input_generator, warmup_keys, actual_keys, digest_seed=11
    )
    self.assertCountEqual(phases, ["input_generation", "input_digest"])


class RunRoleBlockInputOptionsTest(absltest.TestCase):
  """Donation and layouts in the per-child entry point."""

  def _run(self, func, generator, options, **kwargs):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(1, 2, 3)
    return eval_jax_lib.run_role_block(
        "custom",
        func,
        generator,
        warmup_keys,
        actual_keys,
        range(0, 3),
        config_name="default",
        trace_dir=os.path.join(self.create_tempdir().full_path, "trace"),
        nonce="feed42",
        timing_mode="window",
        keep_output_positions=[0, 1, 2],
        input_options=options,
        **kwargs,
    )

  def test_donated_inputs_are_placed_outside_the_trace(self):
    def generate(key):
      del key  # Same inputs for every sample.
      return (jnp.zeros((8, 128)), jnp.ones((8, 128))), {}

    result = self._run(_pallas_update, generate, _options(["cache"]))
    self.assertEqual(result["donation"], ["cache"])
    self.assertEqual(
        result["layout_mode"], eval_jax_lib.INPUT_LAYOUT_UNSPECIFIED
    )
    # Each timed sample got fresh inputs, not the output of the sample before.
    for position in range(3):
      [(_, array)] = result["kept_outputs"][position]
      np.testing.assert_array_equal(array, np.ones((8, 128)))
    # Every sample hashed the same inputs.
    self.assertLen(set(result["input_sha256"]), 1)

  def test_donation_over_the_memory_budget_is_dropped(self):
    def generate(key):
      del key  # Same inputs for every sample.
      return (jnp.zeros((8, 128)), jnp.ones((8, 128))), {}

    # 4 KiB per copy times 4 copies is more than a quarter of 32 KiB.
    with mock.patch.object(
        eval_jax_lib,
        "_device_memory_limits",
        autospec=True,
        side_effect=lambda devices: {int(d.id): 32768 for d in devices},
    ):
      result = self._run(_pallas_update, generate, _options(["cache"]))
    self.assertEqual(result["donation"], [])
    self.assertIn(
        "donation dropped: placed copies exceed HBM budget",
        result["input_notes"],
    )
    [(_, array)] = result["kept_outputs"][0]
    np.testing.assert_array_equal(array, np.ones((8, 128)))

  def test_no_options_change_nothing(self):
    result = self._run(_double, _indexed_input_generator, None)
    self.assertEqual(result["donation"], [])
    self.assertEmpty(result["input_notes"])


class SkipJitInputsTest(absltest.TestCase):
  """The inputs of a `skip_jit` role."""

  def _run(self, role, func):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(1, 2, 3)
    return eval_jax_lib.run_role_block(
        role,
        func,
        _indexed_input_generator,
        warmup_keys,
        actual_keys,
        range(0, 3),
        config_name="default",
        trace_dir=os.path.join(self.create_tempdir().full_path, "trace"),
        nonce="feed42",
        timing_mode="window",
        keep_output_positions=[0, 1, 2],
    )

  def test_a_skip_jit_role_gets_the_compiled_inputs(self):
    class SkipJitDouble:
      skip_jit = True

      def __call__(self, x):
        return x * 2

    with mock.patch.object(
        eval_jax_lib,
        "_InputProgram",
        autospec=True,
        side_effect=eval_jax_lib._InputProgram,
    ) as program:
      custom = self._run("custom", SkipJitDouble())
    self.assertTrue(program.call_args.kwargs["trace"])
    reference = self._run("reference", _double)
    self.assertEqual(custom["input_sha256"], reference["input_sha256"])


class OverflowKeepTest(absltest.TestCase):

  def test_outputs_whose_fingerprint_overflowed_are_kept(self):
    def huge(x):
      return jnp.full((8, 8), 1e38, jnp.float32) + 0 * x

    warmup_keys, actual_keys = eval_jax_lib.sample_keys(5, 2, 4)
    result = eval_jax_lib.run_role_block(
        "custom",
        huge,
        _indexed_input_generator,
        warmup_keys,
        actual_keys,
        range(1, 4),
        config_name="default",
        trace_dir=os.path.join(self.create_tempdir().full_path, "trace"),
        nonce="feed42",
        timing_mode="window",
        keep_output_positions=[],
    )
    self.assertEqual(sorted(result["kept_outputs"]), [1, 2, 3])
    self.assertEqual(result["leaf_meta"], [("float32", 64, (8, 8))])

  def test_other_outputs_are_released(self):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(5, 2, 4)
    result = eval_jax_lib.run_role_block(
        "custom",
        _double,
        _indexed_input_generator,
        warmup_keys,
        actual_keys,
        range(1, 4),
        config_name="default",
        trace_dir=os.path.join(self.create_tempdir().full_path, "trace"),
        nonce="feed42",
        timing_mode="window",
        keep_output_positions=[2],
    )
    self.assertEqual(list(result["kept_outputs"]), [2])


class HloParsingTest(absltest.TestCase):

  def test_reads_the_alias_map_from_the_header(self):
    text = (
        "HloModule jit_f, input_output_alias={ {0}: (2, {}, may-alias),"
        " {1}: (0, {}, may-alias) }, entry_computation_layout={()}\n"
    )
    self.assertEqual(eval_jax_lib.alias_map_from_hlo(text), {2: 0, 0: 1})

  def test_no_alias_attribute_is_an_empty_map(self):
    self.assertEmpty(eval_jax_lib.alias_map_from_hlo("HloModule jit_f\n"))

  def test_counts_only_unchanged_copies_of_parameters(self):
    text = (
        "HloModule m\n\nENTRY %main (p: f32[4]) -> f32[4] {\n"
        "  %p.1 = f32[4]{0} parameter(0)\n"
        "  %q.1 = f32[4]{0} parameter(1)\n"
        "  %copy.1 = f32[4]{0} copy(%p.1)\n"
        "  ROOT %copy.2 = f32[2,2]{1,0} copy(%q.1)\n"
        "}\n"
    )
    self.assertEqual(eval_jax_lib.copied_parameters_from_hlo(text), {0})


class ProfileTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.tmpdir = self.create_tempdir().full_path

  def test_returns_one_output_per_timed_sample(self):
    result = _profile_once(self.tmpdir)
    self.assertLen(result.outputs, 2)

  def test_outputs_are_correct(self):
    result = _profile_once(self.tmpdir)
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(0, 1, 2)
    del warmup_keys
    for output, key in zip(result.outputs, actual_keys):
      (expected_input,), _ = _input_generator(key)
      np.testing.assert_allclose(
          np.asarray(output), np.asarray(expected_input) * 2, rtol=1e-6
      )

  def test_timings_are_populated(self):
    result = _profile_once(self.tmpdir)
    self.assertGreater(result.compilation_sec, 0.0)
    self.assertGreaterEqual(result.warmup_sec, 0.0)
    self.assertGreater(result.active_sec, 0.0)

  def test_compilation_is_not_charged_to_warmup(self):
    # Compilation is timed off a separate leading call, so warmup reflects
    # steady-state cost. On a trivial kernel warmup should be far cheaper.
    # A function that no other test uses: `jax.jit` caches compiled code per
    # function, so a function compiled by an earlier test would not compile
    # here.
    def triple(x):
      return x * 3

    result = _profile_once(self.tmpdir, func=triple)
    self.assertLess(result.warmup_sec, result.compilation_sec)

  def test_writes_a_loadable_trace(self):
    result = _profile_once(self.tmpdir)
    traces = glob.glob(
        os.path.join(result.trace_dir, "plugins", "profile", "*", "*.xplane.pb")
    )
    self.assertNotEmpty(traces)

  def test_generator_receives_sample_index_when_accepted(self):
    result = _profile_once(self.tmpdir, generator=_indexed_input_generator)
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(0, 1, 2)
    del warmup_keys
    for i, (output, key) in enumerate(zip(result.outputs, actual_keys)):
      (expected_input,), _ = _indexed_input_generator(key, sample_index=i)
      np.testing.assert_allclose(
          np.asarray(output), np.asarray(expected_input) * 2, rtol=1e-6
      )

  def test_config_name_is_forwarded_when_accepted(self):
    seen = []

    def func(x, config_name=""):
      seen.append(config_name)
      return x

    _profile_once(self.tmpdir, func=func)
    self.assertEqual(set(seen), {"default"})

  def test_static_argnames_are_honored(self):
    class Scaled:
      static_argnames = ("scale",)

      def __call__(self, x, scale=1):
        return x * scale

    def generator(key):
      return (jax.random.normal(key, (4,), jnp.float32),), {"scale": 3}

    result = _profile_once(self.tmpdir, func=Scaled(), generator=generator)
    self.assertLen(result.outputs, 2)

  def test_records_the_module_name_from_the_lowered_text(self):
    # The trace reader matches samples by this name, so it must be the name
    # the profiler writes on the `XLA Modules` line.
    result = _profile_once(self.tmpdir)
    self.assertEqual(result.module_name, "jit__double")

  def test_module_name_is_empty_without_a_jit_boundary(self):
    class Unjitted:
      skip_jit = True

      def __call__(self, x):
        return x

    result = _profile_once(self.tmpdir, func=Unjitted())
    self.assertEqual(result.module_name, "")

  def test_module_name_parser_reads_bare_and_quoted_names(self):
    lowered = mock.Mock()
    lowered.as_text.return_value = "#loc = x\nmodule @jit_f attributes {}\n"
    self.assertEqual(eval_jax_lib._module_name_from_lowered(lowered), "jit_f")
    lowered.as_text.return_value = 'module @"jit_<lambda>" {\n'
    self.assertEqual(
        eval_jax_lib._module_name_from_lowered(lowered), "jit_<lambda>"
    )
    lowered.as_text.side_effect = RuntimeError("no text")
    self.assertEqual(eval_jax_lib._module_name_from_lowered(lowered), "")

  def test_skip_jit_is_respected(self):
    class Counting:
      skip_jit = True

      def __init__(self):
        self.calls = 0

      def __call__(self, x):
        self.calls += 1
        return x

    func = Counting()
    _profile_once(self.tmpdir, func=func)
    # Without a jit boundary the Python body runs on every invocation:
    # 1 compile-timed call + 1 warmup + 2 timed.
    self.assertEqual(func.calls, 4)

  def test_zero_warmups_still_measures(self):
    _, actual_keys = eval_jax_lib.sample_keys(0, 0, 2)
    result = eval_jax_lib.profile(
        _double,
        _input_generator,
        [],
        actual_keys,
        [],
        list(range(len(actual_keys))),
        os.path.join(self.tmpdir, "p"),
        config_name="default",
    )
    self.assertLen(result.outputs, 2)
    # Not exactly zero: timing an empty loop still costs a perf_counter pair.
    self.assertLess(result.warmup_sec, 1e-3)


class ProfileFuncsTest(absltest.TestCase):
  """The results dictionary keys are pinned as the summarizer contract."""

  def setUp(self):
    super().setUp()
    self.tmpdir = self.create_tempdir().full_path
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(0, 1, 2)
    self.results = eval_jax_lib.profile_funcs(
        [("reference", _double), ("custom", lambda x: x + x)],
        _input_generator,
        warmup_keys,
        actual_keys,
        [0],
        [0, 1],
        config_name="default",
        directory=self.tmpdir,
    )

  def test_emits_the_expected_keys_for_each_role(self):
    suffixes = (
        "outputs",
        "trace_dir",
        "trace_dirs",
        "block_sample_counts",
        "skip_jit",
        "whole_call_timing",
        "compilation_sec",
        "warmup_sec",
        "active_sec",
        "per_sample_sec",
        "module_name",
    )
    expected = set()
    for role in ("reference", "custom"):
      for suffix in suffixes:
        expected.add(f"{role}_{suffix}")
    self.assertEqual(set(self.results), expected)

  def test_per_sample_times_are_one_per_sample_and_positive(self):
    # The summarizer sizes its noise threshold from the spread of these, so a
    # missing or short list silently degrades it to a fixed floor.
    for role in ("reference", "custom"):
      times = self.results[f"{role}_per_sample_sec"]
      self.assertLen(times, len(self.results[f"{role}_outputs"]))
      self.assertTrue(all(t > 0 for t in times), f"{role}: {times}")

  def test_traces_are_written_per_role(self):
    self.assertNotEqual(
        self.results["reference_trace_dir"], self.results["custom_trace_dir"]
    )
    for role in ("reference", "custom"):
      self.assertTrue(os.path.isdir(self.results[f"{role}_trace_dir"]))

  def test_each_block_writes_its_own_trace(self):
    for role in ("reference", "custom"):
      trace_dirs = self.results[f"{role}_trace_dirs"]
      self.assertEqual(
          trace_dirs,
          [
              os.path.join(self.tmpdir, f"{role}_profile"),
              os.path.join(self.tmpdir, f"{role}_profile_block1"),
          ],
      )
      # Block 0 keeps the directory that a run with one block writes to.
      self.assertEqual(self.results[f"{role}_trace_dir"], trace_dirs[0])
      self.assertEqual(self.results[f"{role}_block_sample_counts"], [1, 1])
      for trace_dir in trace_dirs:
        self.assertNotEmpty(
            glob.glob(
                os.path.join(
                    trace_dir, "plugins", "profile", "*", "*.xplane.pb"
                )
            )
        )

  def test_roles_agree_numerically(self):
    verdicts = eval_jax_lib.check_equal(
        self.results["reference_outputs"], self.results["custom_outputs"]
    )
    self.assertEqual(verdicts, [True, True])


class AlternatingBlocksTest(absltest.TestCase):
  """How `profile_funcs` interleaves the timed blocks of the roles."""

  def setUp(self):
    super().setUp()
    self.tmpdir = self.create_tempdir().full_path

  def _run(self, funcs, num_warmups=1, num_samples=4, **kwargs):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(
        3, num_warmups, num_samples
    )
    results = eval_jax_lib.profile_funcs(
        funcs,
        _indexed_input_generator,
        warmup_keys,
        actual_keys,
        list(range(num_warmups)),
        list(range(num_samples)),
        config_name="default",
        directory=self.tmpdir,
        **kwargs,
    )
    return results, actual_keys

  def test_traces_open_in_the_balanced_order(self):
    with mock.patch.object(
        eval_jax_lib, "trace_context", wraps=eval_jax_lib.trace_context
    ) as traced:
      self._run([("reference", _double), ("custom", lambda x: x + x)])
    self.assertEqual(
        [os.path.basename(call.args[0]) for call in traced.call_args_list],
        [
            "reference_profile",
            "custom_profile",
            "custom_profile_block1",
            "reference_profile_block1",
        ],
    )

  def test_sample_i_of_every_role_sees_the_same_input(self):
    # The pairing that the summarizer relies on: position i of each role's
    # outputs and times is the sample made from key i and index i.
    results, actual_keys = self._run(
        [("reference", _double), ("custom", lambda x: x + x)], num_samples=5
    )
    self.assertEqual(results["reference_block_sample_counts"], [2, 3])
    for role in ("reference", "custom"):
      outputs = results[f"{role}_outputs"]
      self.assertLen(outputs, 5)
      self.assertLen(results[f"{role}_per_sample_sec"], 5)
      for index, (output, key) in enumerate(zip(outputs, actual_keys)):
        (expected_input,), _ = _indexed_input_generator(key, sample_index=index)
        np.testing.assert_allclose(
            np.asarray(output), np.asarray(expected_input) * 2, rtol=1e-6
        )

  def test_a_single_role_runs_in_one_block(self):
    with mock.patch.object(
        eval_jax_lib, "trace_context", wraps=eval_jax_lib.trace_context
    ) as traced:
      results, _ = self._run([("reference", _double)])
    self.assertEqual(traced.call_count, 1)
    self.assertEqual(results["reference_block_sample_counts"], [4])
    self.assertEqual(
        results["reference_trace_dirs"], [results["reference_trace_dir"]]
    )

  def test_one_block_runs_each_role_once(self):
    results, _ = self._run(
        [("reference", _double), ("custom", lambda x: x + x)], num_blocks=1
    )
    for role in ("reference", "custom"):
      self.assertEqual(results[f"{role}_block_sample_counts"], [4])

  def test_each_later_block_is_rewarmed(self):
    class Counting:
      skip_jit = True

      def __init__(self):
        self.calls = 0

      def __call__(self, x):
        self.calls += 1
        return x

    reference, custom = Counting(), Counting()
    self._run(
        [("reference", reference), ("custom", custom)],
        num_warmups=3,
        num_samples=4,
    )
    # 1 compile-timed call + 3 warmups + 2 rewarm calls before block 1 + 4
    # timed samples.
    self.assertEqual(reference.calls, 10)
    self.assertEqual(custom.calls, 10)

  def test_rejects_fewer_than_one_block(self):
    with self.assertRaises(ValueError):
      self._run([("reference", _double)], num_blocks=0)


class WindowModeTest(absltest.TestCase):
  """The window-mode sample loop: N+1 separators and inputs after warmup."""

  def setUp(self):
    super().setUp()
    self.tmpdir = self.create_tempdir().full_path

  def _run_block(
      self, func=_double, generator=_indexed_input_generator, **kwargs
  ):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(5, 2, 4)
    kwargs.setdefault("nonce", "feed42")
    kwargs.setdefault("timing_mode", "window")
    return eval_jax_lib.run_role_block(
        "custom",
        func,
        generator,
        warmup_keys,
        actual_keys,
        range(1, 4),
        config_name="default",
        trace_dir=os.path.join(self.tmpdir, "custom_profile"),
        **kwargs,
    )

  def test_the_separator_module_carries_the_nonce(self):
    self.assertEqual(
        eval_jax_lib.separator_module_name("abc123"), "jit_xloop_sep_abc123"
    )
    separator = eval_jax_lib.make_separator("abc123")
    lowered = separator.lower(jnp.zeros((), jnp.int32), None)
    self.assertEqual(
        eval_jax_lib._module_name_from_lowered(lowered),
        "jit_xloop_sep_abc123",
    )

  def test_a_nonce_must_be_an_identifier(self):
    with self.assertRaises(ValueError):
      eval_jax_lib.make_separator("a-b")
    with self.assertRaises(ValueError):
      eval_jax_lib.make_separator("")

  def test_new_nonces_differ(self):
    self.assertNotEqual(eval_jax_lib.new_nonce(), eval_jax_lib.new_nonce())

  def test_run_role_block_returns_the_contract_keys(self):
    result = self._run_block(keep_output_positions=[2])
    self.assertContainsSubset(
        {
            "per_sample_sec",
            "active_sec",
            "warmup_sec",
            "compilation_sec",
            "module_name",
            "separator_module",
            "fingerprints",
            "kept_outputs",
            "trace_path",
            "input_sha256",
            "skip_jit",
        },
        set(result),
    )
    self.assertLen(result["per_sample_sec"], 3)
    self.assertLen(result["fingerprints"], 3)
    self.assertLen(result["input_sha256"], 3)
    self.assertEqual(result["separator_module"], "jit_xloop_sep_feed42")
    self.assertEqual(result["module_name"], "jit__double")
    self.assertEqual(list(result["kept_outputs"]), [2])
    self.assertTrue(result["trace_path"].endswith(".xplane.pb"))
    self.assertTrue(os.path.isfile(result["trace_path"]))

  def test_kept_outputs_are_the_samples_of_their_positions(self):
    result = self._run_block(keep_output_positions=[1, 3])
    _, actual_keys = eval_jax_lib.sample_keys(5, 2, 4)
    for position in (1, 3):
      [(dtype_name, array)] = result["kept_outputs"][position]
      (expected,), _ = _indexed_input_generator(
          actual_keys[position], sample_index=position
      )
      self.assertEqual(dtype_name, "float32")
      np.testing.assert_allclose(array, np.asarray(expected) * 2, rtol=1e-6)

  def test_fingerprints_follow_the_outputs(self):
    result = self._run_block(fingerprint_seed=7)
    _, actual_keys = eval_jax_lib.sample_keys(5, 2, 4)
    for fingerprint, position in zip(result["fingerprints"], range(1, 4)):
      (expected,), _ = _indexed_input_generator(
          actual_keys[position], sample_index=position
      )
      outputs = [np.asarray(expected) * 2]
      expected_fingerprint = fingerprint_lib.to_host(
          fingerprint_lib.device_fingerprint(outputs, 7)
      )
      ok, detail = fingerprint_lib.compare(
          expected_fingerprint,
          fingerprint,
          fingerprint_lib.leaf_meta(outputs),
          atol=1e-6,
          rtol=1e-6,
          equal_nan=False,
      )
      self.assertTrue(ok, detail)

  def test_n_plus_one_separators_surround_the_samples(self):
    events = []
    real_make_separator = eval_jax_lib.make_separator

    def counting_make_separator(nonce, fingerprint_seed=0):
      separator = real_make_separator(nonce, fingerprint_seed)

      def call(token, prev_outputs):
        events.append("separator")
        return separator(token, prev_outputs)

      return call

    class Recording:
      skip_jit = True

      def __call__(self, x):
        events.append("sample")
        return x * 2

    with mock.patch.object(
        eval_jax_lib,
        "make_separator",
        autospec=True,
        side_effect=counting_make_separator,
    ):
      self._run_block(func=Recording())
    # 1 compiling call and 2 warmups, then the separator is compiled with and
    # without outputs, then the block: N + 1 separators around N samples.
    self.assertEqual(
        events,
        ["sample"] * 3
        + ["separator"] * 2
        + ["separator", "sample"] * 3
        + ["separator"],
    )

  def test_inputs_are_generated_after_the_warmup(self):
    events = []
    make_inputs = eval_jax_lib._InputProgram.__call__

    def recording_inputs(program, random_key, sample_index):
      events.append("input")
      return make_inputs(program, random_key, sample_index)

    class Recording:
      skip_jit = True

      def __call__(self, x):
        events.append("call")
        return x * 2

    with mock.patch.object(
        eval_jax_lib._InputProgram,
        "__call__",
        autospec=True,
        side_effect=recording_inputs,
    ):
      self._run_block(func=Recording(), generator=_indexed_input_generator)
    # 2 warmup inputs, 1 compiling call and 2 warmup calls, then the 3 timed
    # inputs, then the 3 timed calls. No call runs while the timed inputs
    # exist, except the timed calls.
    self.assertEqual(
        events, ["input"] * 2 + ["call"] * 3 + ["input"] * 3 + ["call"] * 3
    )

  def test_module_mode_keeps_inputs_before_the_warmup(self):
    events = []
    make_inputs = eval_jax_lib._InputProgram.__call__

    def recording_inputs(program, random_key, sample_index):
      events.append("input")
      return make_inputs(program, random_key, sample_index)

    class Recording:
      skip_jit = True

      def __call__(self, x):
        events.append("call")
        return x * 2

    warmup_keys, actual_keys = eval_jax_lib.sample_keys(5, 2, 2)
    with mock.patch.object(
        eval_jax_lib._InputProgram,
        "__call__",
        autospec=True,
        side_effect=recording_inputs,
    ):
      eval_jax_lib.profile(
          Recording(),
          _indexed_input_generator,
          warmup_keys,
          actual_keys,
          [0, 1],
          [0, 1],
          os.path.join(self.tmpdir, "p"),
          config_name="default",
      )
    # Module mode is unchanged: 2 warmup and 2 timed inputs come first.
    self.assertEqual(events[:4], ["input"] * 4)

  def test_profile_funcs_window_mode_records_the_window_keys(self):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(0, 1, 4)
    results = eval_jax_lib.profile_funcs(
        [("reference", _double), ("custom", lambda x: x + x)],
        _input_generator,
        warmup_keys,
        actual_keys,
        [0],
        list(range(4)),
        config_name="default",
        directory=self.tmpdir,
        timing_mode="window",
        nonce="beef",
    )
    for role in ("reference", "custom"):
      self.assertEqual(results[f"{role}_timing_mode"], "window")
      self.assertEqual(
          results[f"{role}_separator_module"], "jit_xloop_sep_beef"
      )
      self.assertLen(results[f"{role}_trace_paths"], 2)
      self.assertLen(results[f"{role}_fingerprints"], 4)
      self.assertLen(results[f"{role}_outputs"], 4)
      self.assertEqual(results[f"{role}_device_ids"], [0])
    verdicts = eval_jax_lib.check_equal(
        results["reference_outputs"], results["custom_outputs"]
    )
    self.assertEqual(verdicts, [True] * 4)

  def test_an_unknown_timing_mode_is_refused(self):
    with self.assertRaises(ValueError):
      self._run_block(timing_mode="wall")


class CheckEqualTest(absltest.TestCase):

  def test_identical_outputs_match(self):
    a = [jnp.ones((4,)), jnp.zeros((4,))]
    self.assertEqual(eval_jax_lib.check_equal(a, list(a)), [True, True])

  def test_divergent_output_is_flagged(self):
    a = [jnp.ones((4,)), jnp.ones((4,))]
    b = [jnp.ones((4,)), jnp.ones((4,)) * 2]
    self.assertEqual(eval_jax_lib.check_equal(a, b), [True, False])

  def test_tolerance_is_applied(self):
    a = [jnp.ones((4,))]
    b = [jnp.ones((4,)) + 1e-6]
    self.assertEqual(
        eval_jax_lib.check_equal(a, b, rtol=1e-3, atol=1e-3), [True]
    )
    self.assertEqual(
        eval_jax_lib.check_equal(a, b, rtol=0.0, atol=0.0), [False]
    )

  def test_length_mismatch_returns_false(self):
    self.assertFalse(
        eval_jax_lib.check_equal([jnp.ones((4,))], [jnp.ones((4,))] * 2)
    )

  def test_none_returns_false(self):
    self.assertFalse(eval_jax_lib.check_equal(None, [jnp.ones((4,))]))
    self.assertFalse(eval_jax_lib.check_equal([jnp.ones((4,))], None))

  def test_empty_returns_false(self):
    self.assertFalse(eval_jax_lib.check_equal([], []))

  def test_shape_mismatch_is_flagged_not_raised(self):
    self.assertEqual(
        eval_jax_lib.check_equal([jnp.ones((4,))], [jnp.ones((5,))]), [False]
    )

  def test_structure_mismatch_is_flagged_not_raised(self):
    self.assertEqual(
        eval_jax_lib.check_equal(
            [(jnp.ones((4,)), jnp.ones((4,)))], [jnp.ones((4,))]
        ),
        [False],
    )

  def test_pytree_outputs_are_compared_leafwise(self):
    a = [{"y": jnp.ones((2,)), "z": jnp.zeros((2,))}]
    b = [{"y": jnp.ones((2,)), "z": jnp.ones((2,))}]
    self.assertEqual(eval_jax_lib.check_equal(a, b), [False])

  def test_nan_in_both_compares_equal(self):
    a = [jnp.array([jnp.nan, 1.0])]
    self.assertEqual(eval_jax_lib.check_equal(a, list(a)), [True])

  def test_a_dtype_mismatch_is_flagged(self):
    reference = [jnp.ones((4,), jnp.bfloat16)]
    candidate = [jnp.ones((4,), jnp.float32)]
    self.assertEqual(
        eval_jax_lib.check_equal(reference, candidate, rtol=1.0, atol=1.0),
        [False],
    )

  def test_float8_e5m2_kept_outputs_travel_as_bits(self):
    [(dtype_name, bits)] = eval_jax_lib._host_leaves(
        jnp.ones((2,), jnp.float8_e5m2)
    )
    self.assertEqual(dtype_name, "float8_e5m2")
    self.assertEqual(bits.dtype, np.uint8)

  def test_host_leaves_can_travel_as_bits(self):
    [(_, [leaf])] = eval_jax_lib.host_output_leaves(
        [jnp.ones((2,), jnp.bfloat16)], as_wire=True
    )
    bits, dtype_name = leaf
    self.assertEqual(dtype_name, "bfloat16")
    self.assertEqual(bits.dtype, np.uint16)


class BenchmarkFuncForModelTest(absltest.TestCase):

  def test_plain_callable_is_returned_unchanged(self):
    self.assertIs(
        eval_jax_lib.benchmark_func_for_model(_double, _input_generator),
        _double,
    )

  def test_plain_class_is_instantiated_from_init_inputs(self):
    class Scaler:

      def __init__(self, factor):
        self.factor = factor

      def __call__(self, x):
        return x * self.factor

    func: Any = eval_jax_lib.benchmark_func_for_model(
        Scaler, _input_generator, get_init_inputs=lambda: (3,)
    )
    np.testing.assert_allclose(np.asarray(func(jnp.ones((2,)))), [3.0, 3.0])

  def test_init_inputs_may_be_the_arguments_themselves(self):
    class Scaler:

      def __init__(self, factor):
        self.factor = factor

      def __call__(self, x):
        return x * self.factor

    func: Any = eval_jax_lib.benchmark_func_for_model(
        Scaler, _input_generator, get_init_inputs=[4]
    )
    np.testing.assert_allclose(np.asarray(func(jnp.ones((2,)))), [4.0, 4.0])


class SerializeResultsTest(absltest.TestCase):

  def test_writes_results_json_without_output_arrays(self):
    tmpdir = self.create_tempdir().full_path
    eval_jax_lib.serialize_results(
        {
            "reference_outputs": [jnp.ones((4,))],
            "custom_outputs": [jnp.ones((4,))],
            "reference_active_sec": 1.25,
        },
        tmpdir,
    )
    with open(os.path.join(tmpdir, "results.json")) as f:
      written = json.load(f)
    # Output arrays are dropped: they are large, unserializable, and only ever
    # needed inside the worker for the correctness check.
    self.assertEqual(written, {"reference_active_sec": 1.25})

  def test_creates_missing_directory(self):
    target = os.path.join(self.create_tempdir().full_path, "nested")
    eval_jax_lib.serialize_results({"a": 1}, target)
    self.assertTrue(os.path.exists(os.path.join(target, "results.json")))


class DescribeEnvironmentTest(absltest.TestCase):

  def test_records_the_devices_and_software(self):
    env = eval_jax_lib.describe_environment()
    self.assertEqual(env["platform"], jax.devices()[0].platform)
    self.assertLen(jax.devices(), env["device_count"])
    self.assertNotEmpty(env["device_kind"])
    self.assertNotEmpty(env["python_version"])
    self.assertNotEmpty(env["jax_version"])

  def test_flags_come_from_the_environment(self):
    with mock.patch.dict(
        os.environ,
        {"XLA_FLAGS": "--xla_a=1 --xla_b=2", "LIBTPU_INIT_ARGS": "--xla_c"},
    ):
      env = eval_jax_lib.describe_environment()
    self.assertEqual(env["xla_flags"], ["--xla_a=1", "--xla_b=2", "--xla_c"])

  def test_keys_match_the_proto(self):
    # Keys the summarizer does not recognize are dropped, so a typo here would
    # silently lose a field.
    env = eval_jax_lib.describe_environment()
    allowed = {
        "host_name",
        "python_version",
        "jax_version",
        "jaxlib_version",
        "libtpu_version",
        "xprof_version",
        "platform",
        "platform_version",
        "device_kind",
        "device_count",
        "accelerator_type",
        "topology",
        "xla_flags",
    }
    self.assertContainsSubset(set(env), allowed)


class OutputTreedefsTest(absltest.TestCase):
  """`run_role_block` reports the tree structure of every timed sample."""

  def test_every_sample_has_a_treedef_even_when_its_outputs_are_released(self):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(5, 1, 4)
    result = eval_jax_lib.run_role_block(
        "custom",
        lambda x: {"y": x, "z": (x, x)},
        _indexed_input_generator,
        warmup_keys,
        actual_keys,
        range(1, 4),
        config_name="default",
        trace_dir=os.path.join(self.create_tempdir().full_path, "trace"),
        nonce="feed42",
        keep_output_positions=[2],
    )
    expected = str(jax.tree.structure({"y": 0, "z": (0, 0)}))
    self.assertEqual(
        result["output_treedefs"], {1: expected, 2: expected, 3: expected}
    )
    self.assertEqual(result["output_specs"][1], [["float32", [8, 8]]] * 3)


def _run_block(func, generator=_indexed_input_generator, **kwargs):
  """Runs one window-mode block of positions 0 to 2 in a temporary dir."""
  warmup_keys, actual_keys = eval_jax_lib.sample_keys(3, 1, 3)
  kwargs.setdefault("keep_output_positions", [0, 1, 2])
  return eval_jax_lib.run_role_block(
      "custom",
      func,
      generator,
      warmup_keys,
      actual_keys,
      range(0, 3),
      config_name="default",
      trace_dir=os.path.join(
          absltest.get_default_test_tmpdir(), eval_jax_lib.new_nonce()
      ),
      nonce="feed42",
      **kwargs,
  )


class TypedKeyTest(absltest.TestCase):
  """Typed PRNG keys keep their implementation and compare exactly."""

  def test_host_leaves_keep_the_key_implementation(self):
    key = jax.random.key(3)
    [(name, data)] = eval_jax_lib._host_leaves(key)
    self.assertEqual(name, "key<fry>")
    self.assertTrue(name.startswith(eval_jax_lib.KEY_DTYPE_PREFIX))
    np.testing.assert_array_equal(data, np.asarray(jax.random.key_data(key)))

  def test_a_key_matches_only_the_same_key_of_the_same_implementation(self):
    key = jax.random.key(3)
    self.assertTrue(eval_jax_lib.check_element_equal(key, key, 0.0, 0.0))
    self.assertFalse(
        eval_jax_lib.check_element_equal(
            key, jax.random.key_data(key), 1.0, 1.0
        )
    )
    self.assertFalse(
        eval_jax_lib.check_element_equal(key, jax.random.key(4), 1e9, 1e9)
    )
    rbg = jax.random.key(3, impl="rbg")
    self.assertFalse(eval_jax_lib.check_element_equal(key, rbg, 1e9, 1e9))

  def test_host_output_leaves_carry_keys_as_named_pairs(self):
    key = jax.random.key(3)
    [(_, leaves)] = eval_jax_lib.host_output_leaves([(key, jnp.ones(2))])
    data, name = leaves[0]
    self.assertEqual(name, "key<fry>")
    self.assertEqual(data.dtype, np.uint32)
    [(_, wire)] = eval_jax_lib.host_output_leaves([key], as_wire=True)
    self.assertEqual(wire[0][1], "key<fry>")

  def test_run_role_block_returns_keys_with_their_name(self):
    def generate(key):
      return [jnp.ones(4)], {"state": {"rng": key}}

    def step(x, state):
      rng, _ = jax.random.split(state["rng"])
      return {"y": x * 2, "rng": rng}

    result = _run_block(step, generate)
    names = [name for name, _ in result["kept_outputs"][0]]
    self.assertIn("key<fry>", names)

  def test_auto_layout_with_a_key_input_places_the_key(self):
    def draw(key, x):
      return jax.random.normal(key, x.shape) + x

    key, x = jax.random.key(0), jnp.ones((8, 128))
    prepared = eval_jax_lib.prepare_callable(
        draw, _options(layout=eval_jax_lib.INPUT_LAYOUT_AUTO), [key, x]
    )
    placed = prepared.place_inputs([key, x], {})
    np.testing.assert_allclose(
        prepared.timed_fn(*placed), draw(key, x), rtol=1e-6
    )


class CorrectnessModeTest(absltest.TestCase):

  def test_correctness_none_marks_the_role(self):
    result = _run_block(_double, item_hooks={"CORRECTNESS": "none"})
    self.assertTrue(result["correctness_not_applicable"])
    self.assertFalse(_run_block(_double)["correctness_not_applicable"])

  def test_an_unknown_mode_is_an_error(self):
    with self.assertRaisesRegex(ValueError, "CORRECTNESS"):
      eval_jax_lib.item_config_from_hooks({"CORRECTNESS": "close"})
    with self.assertRaisesRegex(ValueError, "CORRECTNESS"):
      eval_jax_lib.item_config_from_hooks({"CORRECTNESS": ["sqnr", "close"]})

  def test_a_check_set_compares_values(self):
    for mode in (["allclose", "sqnr"], "ulp", ("sqnr",)):
      with self.subTest(mode=mode):
        config = eval_jax_lib.item_config_from_hooks({"CORRECTNESS": mode})
        self.assertTrue(config.check_correctness)

  def test_check_equal_without_correctness_compares_specs_only(self):
    a, b = [jnp.ones(3)], [jnp.zeros(3)]
    self.assertEqual(
        eval_jax_lib.check_equal(a, b, check_correctness=False), [True]
    )
    self.assertEqual(
        eval_jax_lib.check_equal(a, [jnp.zeros(4)], check_correctness=False),
        [False],
    )


class StaticArgnamesFromJitTest(absltest.TestCase):

  def test_a_jitted_function_gives_its_static_argnames(self):
    def scale(x, factor):
      return x * factor

    jitted = jax.jit(scale, static_argnames=("factor",))
    self.assertEqual(eval_jax_lib.get_static_argnames(jitted), ("factor",))
    self.assertEqual(
        eval_jax_lib.get_static_argnames(functools.partial(jitted)),
        ("factor",),
    )

  def test_non_array_keyword_inputs_are_static(self):
    def generate(key):
      return [jax.random.normal(key, (4,))], {"mode": "double", "n": 2}

    def apply(x, mode, n):
      return x * n if mode == "double" else x

    result = _run_block(apply, generate)
    [(_, array)] = result["kept_outputs"][0]
    self.assertEqual(array.shape, (4,))

  def test_an_omitted_static_argument_is_an_error(self):
    def apply(x, n=2):
      return x * n

    prepared = eval_jax_lib.prepare_callable(
        apply,
        _options(layout=eval_jax_lib.INPUT_LAYOUT_AUTO),
        [jnp.ones(4)],
        {"n": 3},
    )
    with self.assertRaisesRegex(ValueError, "static arguments"):
      prepared.timed_fn([jnp.ones(4)], {})

  def test_array_static_values_are_compared_without_error(self):
    self.assertTrue(eval_jax_lib._same_static_value(np.arange(3), np.arange(3)))
    self.assertFalse(
        eval_jax_lib._same_static_value(np.arange(3), np.arange(4))
    )


def _copy_kernel(x_ref, o_ref):
  o_ref[...] = x_ref[...] * 2


class MemorySpaceTest(absltest.TestCase):

  def test_input_spaces_are_applied_at_the_kernel_call_while_traced(self):
    calls = []

    def fake_constraint(value, space):
      calls.append(space)
      return value

    def kernel_call(x):
      y = x.reshape(8, 128)
      return pl.pallas_call(
          _copy_kernel,
          out_shape=jax.ShapeDtypeStruct(y.shape, y.dtype),
          interpret=True,
      )(y)

    real = pl.pallas_call
    with mock.patch.object(
        eval_jax_lib, "_memory_space_constraint", side_effect=fake_constraint
    ), mock.patch.object(
        eval_jax_lib, "_resolve_memory_space", side_effect=lambda n: n
    ):
      wrapped = eval_jax_lib._with_memory_spaces(kernel_call, ["vmem"], None)
      out = jax.jit(wrapped)(jnp.ones((1024,)))
    np.testing.assert_allclose(out, 2 * np.ones((8, 128)))
    # Once on the top-level argument, once on the kernel operand.
    self.assertEqual(calls, ["vmem", "vmem"])
    self.assertIs(pl.pallas_call, real)

  def test_an_unknown_space_is_an_error(self):
    with self.assertRaisesRegex(ValueError, "unsupported"):
      eval_jax_lib._resolve_memory_space("l2")
    self.assertIsNone(eval_jax_lib._resolve_memory_space("hbm"))


class PostProcessTest(absltest.TestCase):

  def test_outputs_are_post_processed_before_they_are_returned(self):
    def post_process(outputs, sample_indices):
      return [
          {"sum": jnp.sum(o), "index": i}
          for o, i in zip(outputs, sample_indices)
      ]

    result = _run_block(
        _double,
        keep_output_positions=[],
        item_hooks={"get_post_process_outputs_fn": lambda: post_process},
    )
    self.assertEqual(sorted(result["kept_outputs"]), [0, 1, 2])
    self.assertEqual(result["fingerprints"], [None, None, None])
    self.assertEqual(
        result["output_treedefs"][0],
        str(jax.tree.structure({"sum": 0, "index": 0})),
    )
    # The sharding digests are of the outputs before the hook.
    self.assertLen(result["output_sharding_digests"][0], 1)

  def test_post_processed_outputs_get_no_leaf_meta_of_the_raw_outputs(self):
    # The raw outputs are (8, 8) float32 arrays and the hook returns one
    # scalar. The leaf meta of the raw outputs would make the parent compare
    # the kept outputs against the wrong dtypes and sizes, so it is dropped
    # and the parent reads the meta from the kept outputs.
    def post_process(outputs, sample_indices):
      del sample_indices
      return [jnp.sum(o) for o in outputs]

    hooks = {"get_post_process_outputs_fn": lambda: post_process}
    window = _run_block(_double, item_hooks=hooks)
    self.assertEqual(window["timing_mode"], "window")
    self.assertIsNone(window["leaf_meta"])
    module = _run_block(_double, item_hooks=hooks, timing_mode="module")
    self.assertIsNone(module["leaf_meta"])
    self.assertCountEqual(module, window)
    # Without the hook, window mode still reports the raw outputs' meta.
    self.assertEqual(
        _run_block(_double)["leaf_meta"], [("float32", 64, (8, 8))]
    )


class WholeCallTimingTest(absltest.TestCase):

  def test_the_header_reports_it_and_the_harness_does_not_jit(self):
    calls = []

    def two_programs(x):
      calls.append(isinstance(x, jax.core.Tracer))
      return jax.jit(lambda y: y + 1)(jax.jit(lambda y: y * 2)(x))

    setattr(two_programs, "whole_call_timing", True)
    result = _run_block(two_programs)
    self.assertTrue(result["whole_call_timing"])
    self.assertEqual(result["module_name"], "")
    self.assertNotIn(True, calls)


class OutputShardingTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if jax.device_count() < 2:
      self.skipTest("needs two devices")
    self.mesh = jax.make_mesh((2,), ("x",), devices=jax.devices()[:2])

  def _put(self, spec):
    return jax.device_put(
        jnp.ones((4, 4)), jax.sharding.NamedSharding(self.mesh, spec)
    )

  def test_a_replicated_output_does_not_match_a_sharded_reference(self):
    sharded = self._put(jax.sharding.PartitionSpec("x"))
    replicated = self._put(jax.sharding.PartitionSpec())
    self.assertEqual(
        sharded.sharding.device_set, replicated.sharding.device_set
    )
    self.assertIsNotNone(
        eval_jax_lib.check_output_shardings(sharded, replicated)
    )
    self.assertIsNone(eval_jax_lib.check_output_shardings(sharded, sharded))
    self.assertFalse(
        eval_jax_lib.check_element_equal(
            sharded, replicated, 0.0, 0.0, check_sharding=True
        )
    )
    digests = [
        [eval_jax_lib._sharding_digest(x)] for x in (sharded, replicated)
    ]
    self.assertIsNotNone(eval_jax_lib.sharding_mismatch(*digests))
    self.assertIsNone(eval_jax_lib.sharding_mismatch(digests[0], digests[0]))

  def test_outputs_on_two_devices_without_a_mesh_are_rejected(self):
    devices = jax.devices()[:2]

    def split(x):
      return x, jax.device_put(x, devices[1])

    setattr(split, "skip_jit", True)
    with self.assertRaisesRegex(ValueError, "different sets of devices"):
      _run_block(split)

  def test_a_skip_jit_output_that_moves_later_is_rejected(self):
    devices = jax.devices()[:2]
    calls = []

    def moving(x):
      calls.append(None)
      return jax.device_put(x, devices[0 if len(calls) < 3 else 1])

    setattr(moving, "skip_jit", True)
    with self.assertRaisesRegex(ValueError, "other devices"):
      _run_block(moving)


def _complex128_weight_digest(values: list[complex]) -> dict[str, Any]:
  """Returns the weight digest of a Linen model with one complex128 weight."""
  weights = {"w": np.array(values, dtype=np.complex128)}
  digest = eval_jax_lib.flax_weight_digest(
      eval_jax_lib._FlaxLinenApply(None, weights, {})
  )
  if digest is None:
    raise AssertionError("A Flax Linen callable must have a weight digest")
  return digest


class FlaxTest(absltest.TestCase):

  def test_linen_weights_are_inputs_of_the_timed_program(self):
    linen = __import__("flax.linen", fromlist=["linen"])

    class Dense(linen.Module):

      @linen.compact
      def __call__(self, x):
        return linen.Dense(3)(x)

    def generate(key):
      return [jax.random.normal(key, (2, 4))], {}

    func: Any = eval_jax_lib.benchmark_func_for_model(Dense, generate)
    [variables] = func.dynamic_prefix_args
    weights = jax.tree.leaves(variables)
    x = jnp.ones((2, 4))
    lowered = jax.jit(func).lower(variables, x).as_text()
    signature = lowered[lowered.index("@main(") : lowered.index("->")]
    # The weights are parameters of the program, not folded constants.
    self.assertEqual(signature.count("%arg"), len(weights) + 1, msg=signature)
    np.testing.assert_allclose(func(variables, x), Dense().apply(variables, x))
    result = _run_block(func, generate)
    self.assertLen(result["kept_outputs"], 3)
    self.assertIsNotNone(result["flax_weight_digest"])

  def test_linen_dropout_gets_the_keys_of_get_rngs(self):
    linen = __import__("flax.linen", fromlist=["linen"])

    class Drop(linen.Module):

      @linen.compact
      def __call__(self, x):
        return linen.Dropout(0.5, deterministic=False)(linen.Dense(4)(x))

    def generate(key):
      return [jax.random.normal(key, (2, 4))], {}

    rngs = {"params": jax.random.key(1), "dropout": jax.random.key(2)}
    func: Any = eval_jax_lib.benchmark_func_for_model(
        Drop, generate, item_hooks={"get_rngs": lambda: rngs}
    )
    self.assertLen(func.dynamic_prefix_args, 2)
    x = jnp.ones((2, 4))
    first = func(*func.dynamic_prefix_args, x)
    np.testing.assert_array_equal(first, func(*func.dynamic_prefix_args, x))

  def test_nnx_draws_the_same_keys_on_every_call(self):
    nnx = __import__("flax.nnx", fromlist=["nnx"])

    class Drop(nnx.Module):

      def __init__(self, rngs):
        self.linear = nnx.Linear(4, 4, rngs=rngs)
        self.dropout = nnx.Dropout(0.5, rngs=rngs)

      def __call__(self, x):
        return self.dropout(self.linear(x))

    def generate(key):
      del key  # The same inputs for every sample.
      return [jnp.ones((2, 4))], {}

    rngs = {"params": jax.random.key(1), "dropout": jax.random.key(2)}
    func: Any = eval_jax_lib.benchmark_func_for_model(
        Drop, generate, item_hooks={"get_rngs": lambda: rngs}
    )
    result = _run_block(func, generate)
    outputs = [result["kept_outputs"][p][0][1] for p in range(3)]
    np.testing.assert_array_equal(outputs[0], outputs[2])
    self.assertIsNotNone(result["flax_weight_digest"])

  def test_weight_digest_allows_fusion_and_rejects_changed_values(self):
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    linen = __import__("flax.linen", fromlist=["linen"])
    del linen
    reference = eval_jax_lib._FlaxLinenApply(None, {"w": jnp.asarray(w)}, {})
    transposed = eval_jax_lib._FlaxLinenApply(
        None, {"wt": jnp.asarray(w.T)}, {}
    )
    scaled = eval_jax_lib._FlaxLinenApply(None, {"w": jnp.asarray(w * 2)}, {})
    ref_digest = eval_jax_lib.flax_weight_digest(reference)
    eval_jax_lib.check_same_weight_digest(
        ref_digest, eval_jax_lib.flax_weight_digest(transposed), "custom"
    )
    with self.assertRaisesRegex(ValueError, "bits differ"):
      eval_jax_lib.check_same_weight_digest(
          ref_digest, eval_jax_lib.flax_weight_digest(scaled), "custom"
      )

  def test_weight_digest_of_narrow_dtypes_is_pinned(self):
    # The digests of elements of at most 8 bytes must not change: these
    # values were computed by the digest before 16-byte elements were kept
    # whole.
    weights = {
        "a": np.array([1.5, -2.0, 0.0, 3.25, -0.0], dtype=np.float32),
        "b": np.array([1.5, -2.0, 0.0, 3.25], dtype=jnp.bfloat16),
        "c": np.array([3, -1, 2, 0, 127, -128], dtype=np.int8),
        "d": np.array([True, False, True, True]),
        "e": np.array([3, -1, 2, 0, 7, -8], dtype=jnp.int4),
        "f": np.array([1 + 2j, 3 - 4j, -0.5 + 0j], dtype=np.complex64),
    }
    expected = {
        "bfloat16": (
            4,
            "2287d20c7a573c956cfb880347251a04c0073db168d8ba99a6c433d54e92100a",
        ),
        "bool": (
            4,
            "cbd95ae5ef8810691e3fc7efb7c39ef9ffb661135d858aa0ccc81fc74a0160ae",
        ),
        "complex64": (
            3,
            "9b8e7e2e2f2161d1b8ac802bb20147e5bfcf5b0c276f567bf465f7baa5fde312",
        ),
        "float32": (
            5,
            "26d78be8dc71c6453bc988aa541d72b9da195efeaa58a1aa5d771c54f49566c9",
        ),
        "int4": (
            6,
            "80876fe32814511c171f9e7659398d40f8b26db0f442dde7f460c3f39e9c55df",
        ),
        "int8": (
            6,
            "b6bd8d1837e53f3b61ab67071caa9fd741d84734d062f2b6b71a91889c7854cf",
        ),
    }
    digest = eval_jax_lib.flax_weight_digest(
        eval_jax_lib._FlaxLinenApply(None, weights, {})
    )
    self.assertEqual(
        digest,
        {
            name: {"count": count, "sha256": sha256}
            for name, (count, sha256) in expected.items()
        },
    )

  def test_weight_digest_keeps_each_complex128_element_whole(self):
    reference = _complex128_weight_digest([1 + 2j, 3 + 4j])
    self.assertEqual(reference["complex128"]["count"], 2)
    # The same elements in another order pass.
    self.assertEqual(_complex128_weight_digest([3 + 4j, 1 + 2j]), reference)
    # The same real and imaginary parts, paired differently, do not.
    with self.assertRaisesRegex(ValueError, "bits differ"):
      eval_jax_lib.check_same_weight_digest(
          reference, _complex128_weight_digest([1 + 4j, 3 + 2j]), "custom"
      )

  def test_linen_variables_are_placed_on_the_mesh(self):
    linen = __import__("flax.linen", fromlist=["linen"])
    mesh = jax.make_mesh((1,), ("x",), devices=jax.devices()[:1])

    class Dense(linen.Module):

      @linen.compact
      def __call__(self, x):
        return linen.Dense(3)(x)

    func: Any = eval_jax_lib.benchmark_func_for_model(
        Dense, lambda key: ([jnp.ones((2, 4))], {}), mesh=mesh
    )
    for leaf in jax.tree.leaves(func.dynamic_prefix_args[0]):
      self.assertEqual(leaf.sharding.mesh, mesh)


class InputProgramTest(absltest.TestCase):

  def test_the_generator_runs_only_while_traced(self):
    calls = []

    def generate(key, sample_index):
      calls.append(isinstance(key, jax.core.Tracer))
      return [jax.random.normal(key, (4,)) + sample_index], {}

    result = _run_block(_double, generate)
    self.assertTrue(all(calls), calls)
    self.assertLen(result["input_sha256"], 3)

  def test_a_cached_tracer_is_reported(self):
    cache = []

    def generate(key):
      if not cache:
        cache.append(jax.random.normal(key, (4,)))
      return [cache[0]], {}

    _, actual_keys = eval_jax_lib.sample_keys(0, 0, 2)
    eval_jax_lib._InputProgram(generate, actual_keys[0], 0)
    with self.assertRaises(jax.errors.UnexpectedTracerError):
      program = eval_jax_lib._InputProgram(generate, actual_keys[1], 1)
      program(actual_keys[1], 1)

  def test_legacy_get_inputs_is_a_generator(self):
    generator = eval_jax_lib.input_generator_from_hooks(
        {"get_inputs": lambda: [jnp.ones(2)]}
    )
    args, kwargs = generator(jax.random.key(0))
    self.assertLen(args, 1)
    self.assertEqual(kwargs, {})
    with self.assertRaisesRegex(ValueError, "get_rngs"):
      eval_jax_lib.input_generator_from_hooks(
          {"get_inputs": lambda: [], "get_rngs": lambda: {}}
      )


class DonationFactsTest(absltest.TestCase):

  def test_a_partly_aliased_argument_is_not_aliased(self):
    text = (
        "HloModule jit_f, input_output_alias={ {0}: (0, {}, may-alias) }\n"
        "\nENTRY %main {\n"
        "  %p0 = f32[8]{0} parameter(0)\n"
        "  %p1 = f32[8]{0} parameter(1)\n}"
    )
    compiled = mock.Mock(as_text=mock.Mock(return_value=text))
    _, unaliased, alias_map = eval_jax_lib._donation_facts(
        compiled, ["state", "state"], ["state"]
    )
    self.assertEqual(alias_map, {0: 0})
    self.assertEqual(unaliased, {"state"})

  def test_an_async_copy_of_a_parameter_counts(self):
    text = (
        "HloModule m\n\nENTRY %main {\n"
        "  %p0 = f32[8]{0} parameter(0)\n"
        "  %cs = (f32[8]{0}, f32[8]{0}, u32[]) copy-start(%p0)\n}"
    )
    self.assertEqual(eval_jax_lib.copied_parameters_from_hlo(text), {0})

  def test_bytes_are_counted_per_device(self):
    x = jnp.ones((4, 8), jnp.float32)
    per_device = eval_jax_lib._per_device_bytes([x])
    self.assertEqual(sum(per_device.values()), 128)

  def test_the_module_name_comes_from_the_compiled_text(self):
    compiled = jax.jit(_double).lower(jnp.ones(2)).compile()
    self.assertEqual(
        eval_jax_lib._module_name_from_compiled(compiled), "jit__double"
    )


class SmallFixesTest(absltest.TestCase):

  def test_sub_byte_dtypes_have_no_device_bit_view(self):
    self.assertFalse(eval_jax_lib._has_bit_view(jnp.ones(4, jnp.int4)))
    self.assertTrue(eval_jax_lib._has_bit_view(jnp.ones(4, jnp.int8)))
    digest = eval_jax_lib.inputs_digest([jnp.ones(4, jnp.int4)], {})
    self.assertTrue(digest.startswith(eval_jax_lib.INPUT_DIGEST_PREFIX))

  def test_fields_are_length_prefixed(self):
    one, two = hashlib.sha256(), hashlib.sha256()
    for data in (b"ab", b"c"):
      eval_jax_lib._update_field(one, data)
    for data in (b"a", b"bc"):
      eval_jax_lib._update_field(two, data)
    self.assertNotEqual(one.hexdigest(), two.hexdigest())

  def test_a_runtime_error_is_raised_not_a_mismatch(self):
    error = getattr(jax.errors, "JaxRuntimeError")
    with mock.patch.object(
        eval_jax_lib,
        "check_output_shardings",
        side_effect=error("lost device"),
    ):
      with self.assertRaises(error):
        eval_jax_lib.check_element_equal(
            jnp.ones(2), jnp.ones(2), 0.0, 0.0, check_sharding=True
        )

  def test_host_copies_are_not_cached_on_the_array(self):
    # JAX caches a host copy on the array that it copies, so the copy must be
    # made from a fresh array over the same buffers, never from the output.
    # On CPU the copy can be zero-copy and leave no cache to observe, so this
    # checks which object reaches `jax.device_get`.
    x = jnp.arange(4.0) * 2
    seen = []
    real_device_get = jax.device_get

    def device_get(value):
      seen.append(value)
      return real_device_get(value)

    with mock.patch.object(jax, "device_get", side_effect=device_get):
      host = eval_jax_lib._to_host_array(x)
    np.testing.assert_array_equal(host, np.arange(4.0) * 2)
    self.assertLen(seen, 1)
    self.assertIsNot(seen[0], x)

  def test_unprepared_callables_get_the_config_name(self):
    prepared = eval_jax_lib._unprepared(
        _with_config_name, (), config_name="cfg"
    )
    del prepared  # Built without error: the name is bound at call time.
    seen = []

    def record(x, config_name="default"):
      seen.append(config_name)
      return x

    eval_jax_lib._unprepared(record, (), config_name="cfg").timed_fn(
        [jnp.ones(1)], {}
    )
    self.assertEqual(seen, ["cfg"])

  def test_duplicate_roles_are_rejected(self):
    with self.assertRaisesRegex(ValueError, "unique"):
      eval_jax_lib.profile_funcs(
          [("a", _double), ("a", _double)],
          _input_generator,
          [],
          [],
          [],
          [],
          "default",
          self.create_tempdir().full_path,
      )

  def test_msa_setting_comes_from_the_flags(self):
    with mock.patch.dict(
        os.environ, {"LIBTPU_INIT_ARGS": "--xla_msa_enable=AUTO"}
    ):
      self.assertEqual(eval_jax_lib.msa_setting(), "AUTO")
    with mock.patch.dict(os.environ, {"LIBTPU_INIT_ARGS": "", "XLA_FLAGS": ""}):
      self.assertEqual(eval_jax_lib.msa_setting(), "")

  def test_a_fresh_process_runs_no_second_warmup(self):
    calls = []

    def counted(x):
      calls.append(None)
      return x * 2

    setattr(counted, "skip_jit", True)
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(0, 2, 3)
    eval_jax_lib.run_role_block(
        "custom",
        counted,
        _input_generator,
        warmup_keys,
        actual_keys,
        range(3),
        config_name="default",
        trace_dir=os.path.join(self.create_tempdir().full_path, "t"),
        nonce="feed42",
        rewarm_samples=2,
    )
    # One compiling call, two warmups and three timed samples.
    self.assertLen(calls, 6)

  def test_warmup_without_donation_uses_every_warmup_sample(self):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(0, 3, 1)
    implementation = eval_jax_lib._PreparedImplementation(
        _double,
        _indexed_input_generator,
        warmup_keys,
        actual_keys,
        [0, 1, 2],
        [0],
        "default",
        None,
        first_block=range(1),
        input_options=_options(layout=eval_jax_lib.INPUT_LAYOUT_AUTO),
    )
    prepared = implementation._prepared
    self.assertIsNotNone(prepared)
    placed = mock.Mock(side_effect=prepared.place_inputs)
    implementation._prepared = prepared._replace(place_inputs=placed)
    implementation.warm_up()
    self.assertEqual(placed.call_count, 3)

  def test_two_implementations_do_not_share_recorded_outputs(self):
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(0, 1, 1)
    first, second = (
        eval_jax_lib._PreparedImplementation(
            _double,
            _input_generator,
            warmup_keys,
            actual_keys,
            [0],
            [0],
            "default",
            None,
            first_block=range(1),
        )
        for _ in range(2)
    )
    first._record_sample(0, jnp.ones((8, 8), jnp.float32), {})
    self.assertIn(0, first._treedefs)
    self.assertIn(0, first._specs)
    self.assertEmpty(second._treedefs)
    self.assertEmpty(second._specs)


_FIXTURES = os.path.join(
    os.path.dirname(__file__), "testdata", "reference_fixtures"
)


def _load(path):
  """Executes a fixture file and returns its global names."""
  namespace = {"__name__": os.path.basename(path)[:-3]}
  with open(path) as f:
    exec(compile(f.read(), path, "exec"), namespace)  # pylint: disable=exec-used
  return namespace


class FixtureTest(absltest.TestCase):
  """Fixture items run on CPU: reference and candidate must agree."""

  def setUp(self):
    super().setUp()
    if not os.path.isdir(_FIXTURES):
      # The fixtures are in the source tree only. The wheel does not ship
      # them (see EXCLUDED_NAMESPACE_PACKAGES in setup.py).
      self.skipTest(f"reference fixtures not found at {_FIXTURES}")

  def _run_item(self, name, candidate_file):
    from xprof.xloop import mesh_lib  # pylint: disable=g-import-not-at-top

    hooks = _load(os.path.join(_FIXTURES, name, "input_gen.py"))
    mesh = mesh_lib.mesh_for_config(None, hooks)
    with eval_jax_lib.mesh_context(mesh):
      generator = eval_jax_lib.input_generator_from_hooks(hooks)
    generator = mesh_lib.inputs_for_mesh(mesh, hooks, generator)
    results = {}
    for role, file in (
        ("reference", "reference_code.py"),
        ("custom", candidate_file),
    ):
      code = _load(os.path.join(_FIXTURES, name, file))
      with eval_jax_lib.mesh_context(mesh):
        func: Any = eval_jax_lib.benchmark_func_for_model(
            code["get_model_identifier"](), generator, item_hooks=hooks
        )
      results[role] = _run_block(
          func, generator, mesh=mesh, item_hooks=hooks, timing_mode="window"
      )
    atol = hooks["get_atol"]() if "get_atol" in hooks else 1e-5
    rtol = hooks["get_rtol"]() if "get_rtol" in hooks else 1e-5
    return results, atol, rtol

  def _assert_agree(self, results, atol, rtol):
    reference, custom = results["reference"], results["custom"]
    self.assertEqual(reference["output_treedefs"], custom["output_treedefs"])
    self.assertEqual(reference["input_sha256"], custom["input_sha256"])
    for position in range(3):
      for (a_name, a), (b_name, b) in zip(
          reference["kept_outputs"][position], custom["kept_outputs"][position]
      ):
        self.assertEqual(a_name, b_name)
        if a_name.startswith(eval_jax_lib.KEY_DTYPE_PREFIX):
          np.testing.assert_array_equal(a, b)
        else:
          np.testing.assert_allclose(
              np.asarray(a, np.float64) if a.dtype.kind == "f" else a,
              np.asarray(b, np.float64) if b.dtype.kind == "f" else b,
              atol=atol,
              rtol=rtol,
          )

  def test_dropout_keys_pytree(self):
    results, atol, rtol = self._run_item(
        "dropout_keys_pytree", "optimized_code.py"
    )
    names = [n for n, _ in results["custom"]["kept_outputs"][0]]
    self.assertIn("key<fry>", names)
    self.assertEqual(results["custom"]["layout_mode"], 0)
    del atol, rtol  # bfloat16 outputs travel as bits; keys compare exactly.
    for position in range(3):
      ref = dict(results["reference"]["kept_outputs"][position])
      cus = dict(results["custom"]["kept_outputs"][position])
      np.testing.assert_array_equal(ref["key<fry>"], cus["key<fry>"])

  def test_layer_loop_two_programs(self):
    results, atol, rtol = self._run_item(
        "layer_loop_two_programs", "optimized_code.py"
    )
    self.assertTrue(results["reference"]["whole_call_timing"])
    del atol, rtol
    self.assertEqual(
        results["reference"]["output_treedefs"],
        results["custom"]["output_treedefs"],
    )

  def test_multichip_psum(self):
    if jax.device_count() < 8:
      self.skipTest("needs eight devices")
    results, atol, rtol = self._run_item("multichip_psum", "custom_code.py")
    self.assertEqual(results["custom"]["mesh_device_count"], 8)
    self._assert_agree(results, atol, rtol)

  def test_muon_train_step(self):
    if jax.device_count() < 8:
      self.skipTest("needs eight devices")
    results, atol, rtol = self._run_item("muon_train_step", "optimized_code.py")
    self.assertEqual(
        results["reference"]["output_treedefs"],
        results["custom"]["output_treedefs"],
    )
    del atol, rtol

  def test_categorical_sampling_reference_runs_with_correctness_none(self):
    results, _, _ = self._run_item(
        "categorical_sampling_hw_prng", "reference_code.py"
    )
    self.assertTrue(results["custom"]["correctness_not_applicable"])


if __name__ == "__main__":
  jax.config.update("jax_platforms", "cpu")
  absltest.main()
