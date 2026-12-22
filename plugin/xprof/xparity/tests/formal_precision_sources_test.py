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
"""Unit tests for the value source engine of the precision rules."""

import types
from unittest import mock

from absl.testing import absltest
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import precision_sources

_ROWS = 8
_COLS = 128
_F32 = jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.float32)


def _narrow(x):
  return x.astype(jnp.bfloat16).astype(jnp.float32)


def _output_source(fn, *args, narrowed=False):
  """Returns the source of the first output of `fn` traced on `args`."""
  levels = precision_sources.levels_of(jax.make_jaxpr(fn)(*args))
  sources = precision_sources.Sources(levels)
  return sources.source(0, levels[0].jaxpr.outvars[0], narrowed=narrowed)


class LevelsTest(absltest.TestCase):

  def test_one_walk_links_each_nested_jaxpr_to_its_equation(self):
    def kernel(x):
      def body(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 2

      return pl.pallas_call(body, out_shape=_F32)(x)

    closed = jax.make_jaxpr(lambda x: jax.lax.cond(True, kernel, _narrow, x))(
        _F32
    )
    levels = precision_sources.levels_of(closed)
    self.assertEqual(
        [level.prefix for level in levels],
        [prefix for prefix, _, _ in jaxpr_util.walk_jaxprs(closed)],
    )
    self.assertIsNone(levels[0].parent)
    for level in levels[1:]:
      parent = level.parent
      self.assertIsNotNone(parent)
      self.assertIn(level.parent_eqn, levels[parent].jaxpr.eqns)
    kernel_levels = [level for level in levels if level.pallas_call]
    self.assertNotEmpty(kernel_levels)
    self.assertTrue(all(level.mosaic for level in kernel_levels))
    self.assertFalse(levels[0].mosaic)

  def test_rejects_a_value_that_is_not_a_jaxpr(self):
    with self.assertRaisesRegex(TypeError, "not a jaxpr"):
      precision_sources.levels_of(object())


class SourcesTest(absltest.TestCase):

  def test_cast_to_bfloat16_and_back_is_narrowed(self):
    source = _output_source(_narrow, _F32)
    self.assertEqual(source.cap, precision_sources.BF16_1PASS)
    self.assertEqual(source.origin, precision_sources.F32)
    self.assertTrue(source.narrowed)

  def test_arithmetic_on_narrowed_data_keeps_the_mark_and_origin(self):
    def fn(x):
      narrow = x.astype(jnp.bfloat16)
      return narrow + narrow

    source = _output_source(fn, _F32)
    self.assertTrue(source.upstream)
    self.assertEqual(source.cap, precision_sources.BF16_1PASS)
    self.assertEqual(source.origin, precision_sources.F32)

  def test_fresh_input_is_not_narrowed(self):
    source = _output_source(lambda x: x * 2, _F32)
    self.assertEqual(source.cap, precision_sources.F32)
    self.assertFalse(source.narrowed)
    self.assertFalse(source.upstream)

  def test_scan_carry_reaches_a_fixed_point_over_the_loop(self):
    # The carry holds the float32 input and the narrowed body result.
    def fn(x):
      return jax.lax.fori_loop(0, 4, lambda i, c: _narrow(c), x)

    source = _output_source(fn, _F32)
    self.assertEqual(source.cap, precision_sources.F32)
    self.assertEqual(source.low, precision_sources.BF16_1PASS)
    self.assertTrue(source.narrowed)

  def test_while_carry_reaches_a_fixed_point_over_the_loop(self):
    def fn(x):
      def body(state):
        i, carry = state
        return i + 1, _narrow(carry)

      return jax.lax.while_loop(lambda s: s[0] < 4, body, (0, x))[1]

    source = _output_source(fn, _F32)
    self.assertEqual(source.low, precision_sources.BF16_1PASS)
    self.assertTrue(source.narrowed)

  def test_kernel_output_follows_the_stores_into_its_ref(self):
    def fn(x):
      def body(x_ref, o_ref):
        o_ref[...] = _narrow(x_ref[...])

      return pl.pallas_call(body, out_shape=_F32)(x)

    source = _output_source(fn, _F32)
    self.assertEqual(source.cap, precision_sources.BF16_1PASS)
    self.assertTrue(source.narrowed)

  def test_aliased_kernel_output_starts_with_the_aliased_input(self):
    # The body reads the output ref before it writes it, so the output holds
    # data of the aliased input, which the program narrowed.
    def fn(x):
      def body(x_ref, o_ref):
        del x_ref
        o_ref[...] = o_ref[...] * 2

      return pl.pallas_call(body, out_shape=_F32, input_output_aliases={0: 0})(
          _narrow(x)
      )

    source = _output_source(fn, _F32)
    self.assertEqual(source.low, precision_sources.BF16_1PASS)
    self.assertTrue(source.upstream)

  def test_unmapped_value_takes_the_chosen_fill(self):
    value = jax.make_jaxpr(lambda x: x)(_F32).jaxpr.invars[0]
    parent_eqn = types.SimpleNamespace(
        primitive=types.SimpleNamespace(name="unmapped_call"),
        invars=[],
        outvars=[],
        params={},
    )
    top = types.SimpleNamespace(eqns=[parent_eqn], invars=[], outvars=[])
    inner = types.SimpleNamespace(eqns=[], invars=[value], outvars=[value])
    levels = [
        precision_sources.Level(
            prefix="",
            jaxpr=top,
            producers=precision_sources.Producers(top),
            pallas_call=None,
        ),
        precision_sources.Level(
            prefix="unmapped_call#0/jaxpr/",
            jaxpr=inner,
            producers=precision_sources.Producers(inner),
            pallas_call=None,
            parent=0,
            parent_eqn=parent_eqn,
            key="jaxpr",
        ),
    ]
    sources = precision_sources.Sources(levels)
    own = sources.source(1, value)
    narrowed = sources.source(1, value, narrowed=True)
    self.assertEqual(own.cap, precision_sources.F32)
    self.assertFalse(own.narrowed)
    self.assertEqual(narrowed.cap, precision_sources.BF16_1PASS)
    self.assertTrue(narrowed.narrowed)
    self.assertEqual(sources.unmapped, {"unmapped_call"})

  def test_walk_back_enters_every_cond_branch(self):
    def fn(acc, partial):
      return jax.lax.cond(
          True, lambda a, p: a + p, lambda a, p: p, acc, partial
      )

    levels = precision_sources.levels_of(jax.make_jaxpr(fn)(_F32, _F32))
    sources = precision_sources.Sources(levels)
    walk = sources.walk_back(
        0, levels[0].jaxpr.outvars[0], frozenset({"convert_element_type"})
    )
    self.assertIn("add", [eqn.primitive.name for _, eqn in walk.eqns])
    self.assertFalse(walk.untraced)


class EngineEdgeTest(absltest.TestCase):

  def test_masked_store_is_a_ref_write(self):
    # `pltpu.store` traces to `masked_swap` (jax/_src/pallas/primitives.py:292).
    def fn(x):
      def body(x_ref, o_ref):
        mask = jnp.ones((_ROWS, _COLS), jnp.bool_)
        pltpu.store(o_ref, _narrow(x_ref[...]), mask=mask)

      return pl.pallas_call(body, out_shape=_F32)(x)

    source = _output_source(fn, _F32)
    self.assertEqual(source.cap, precision_sources.BF16_1PASS)
    self.assertTrue(source.narrowed)

  def test_masked_load_reads_the_ref(self):
    # `pltpu.load` traces to `masked_load` (jax/_src/pallas/primitives.py:142).
    def fn(x):
      def body(x_ref, o_ref):
        o_ref[...] = pltpu.load(x_ref) * 2

      return pl.pallas_call(body, out_shape=_F32)(_narrow(x))

    source = _output_source(fn, _F32)
    self.assertTrue(source.upstream)
    self.assertEqual(source.origin, precision_sources.F32)

  def test_walk_back_through_a_kernel_result_is_untraced(self):
    # A kernel result is a ref of the kernel body, not a jaxpr result. The
    # walk does not follow it, so it must say so.
    def fn(x):
      def body(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 2

      return pl.pallas_call(body, out_shape=_F32)(x) + 1

    levels = precision_sources.levels_of(jax.make_jaxpr(fn)(_F32))
    sources = precision_sources.Sources(levels)
    walk = sources.walk_back(0, levels[0].jaxpr.outvars[0], frozenset({"add"}))
    self.assertTrue(walk.untraced)

  def test_a_later_shallow_narrowing_keeps_the_deeper_upstream_cap(self):
    # The data is narrowed to bfloat16, scaled, then narrowed to float16 and
    # used again. The values still carry the bfloat16 narrowing.
    def fn(x):
      a = _narrow(x) * 2.0
      return a.astype(jnp.float16).astype(jnp.float32) + 1.0

    source = _output_source(fn, _F32)
    self.assertEqual(source.upstream_low, precision_sources.BF16_1PASS)
    self.assertEqual(source.upstream_shallow, precision_sources.BF16_1PASS)

  def test_while_body_ref_is_followed_for_the_cond(self):
    # The `while` body closes over the output ref and the cond does not. The
    # cond never takes the ref, so the ref content stays known.
    def fn(x):
      def body(x_ref, o_ref):
        o_ref[...] = x_ref[...]

        def step(i):
          o_ref[...] = o_ref[...] * 2
          return i + 1

        jax.lax.while_loop(lambda i: i < 3, step, 0)

      return pl.pallas_call(body, out_shape=_F32)(x)

    levels = precision_sources.levels_of(jax.make_jaxpr(fn)(_F32))
    sources = precision_sources.Sources(levels)
    source = sources.source(0, levels[0].jaxpr.outvars[0], narrowed=True)
    self.assertNotIn("ref_operand", sources.unmapped)
    self.assertEqual(source.cap, precision_sources.F32)

  def test_walk_back_lists_each_equation_once(self):
    # The depth-first walk takes the long path to `mul` first, then reaches
    # it again by the short path and expands it again. It must list it once.
    def fn(x):
      y = x * 3
      return (-(-y)) + y

    levels = precision_sources.levels_of(jax.make_jaxpr(fn)(_F32))
    sources = precision_sources.Sources(levels)
    walk = sources.walk_back(
        0, levels[0].jaxpr.outvars[0], frozenset({"add", "neg", "mul"})
    )
    keys = [(i, id(eqn)) for i, eqn in walk.eqns]
    self.assertLen(keys, len(set(keys)))

  def test_walk_back_past_the_depth_limit_is_untraced(self):
    def fn(x):
      for _ in range(20):
        x = -x
      return x

    levels = precision_sources.levels_of(jax.make_jaxpr(fn)(_F32))
    sources = precision_sources.Sources(levels)
    walk = sources.walk_back(0, levels[0].jaxpr.outvars[0], frozenset({"neg"}))
    self.assertTrue(walk.untraced)

  def test_walk_back_within_the_depth_limit_is_traced(self):
    def fn(x):
      for _ in range(4):
        x = -x
      return x

    levels = precision_sources.levels_of(jax.make_jaxpr(fn)(_F32))
    sources = precision_sources.Sources(levels)
    walk = sources.walk_back(0, levels[0].jaxpr.outvars[0], frozenset({"neg"}))
    self.assertFalse(walk.untraced)

  def test_walk_back_skips_predicates_and_indices(self):
    # Only `x` gives values to the result. `y` gives the predicate and the
    # index, so the walk must not reach it or the `mul` ops after it.
    def fn(x, y):
      which = (y * 2.0).astype(jnp.int32)
      index = (y * 3.0).astype(jnp.int32)[0, 0]
      picked = jax.lax.select_n(which, x, -x)
      return jax.lax.dynamic_slice_in_dim(picked, index, 1)

    levels = precision_sources.levels_of(jax.make_jaxpr(fn)(_F32, _F32))
    sources = precision_sources.Sources(levels)
    walk = sources.walk_back(
        0,
        levels[0].jaxpr.outvars[0],
        frozenset({
            "select_n",
            "dynamic_slice",
            "neg",
            "mul",
            "convert_element_type",
            "slice",
            "squeeze",
        }),
    )
    x, y = levels[0].jaxpr.invars
    names = [eqn.primitive.name for _, eqn in walk.eqns]
    self.assertContainsSubset({"dynamic_slice", "select_n", "neg"}, names)
    self.assertNotIn("mul", names)
    self.assertIn((0, id(x)), walk.reached)
    self.assertNotIn((0, id(y)), walk.reached)
    self.assertFalse(walk.untraced)

  def test_ref_content_does_not_depend_on_the_read_order(self):
    # The body never writes `o_ref`, so its content is unknown. A bfloat16
    # view of it must not set the cap of a later float32 read.
    def fn(x):
      def body(x_ref, o_ref, view_ref, copy_ref):
        del x_ref
        view_ref[...] = o_ref.bitcast(jnp.bfloat16)[...]
        copy_ref[...] = o_ref[...]

      return pl.pallas_call(
          body,
          out_shape=(
              _F32,
              jax.ShapeDtypeStruct((2 * _ROWS, _COLS), jnp.bfloat16),
              _F32,
          ),
      )(x)

    closed = jax.make_jaxpr(fn)(_F32)
    levels = precision_sources.levels_of(closed)
    _, view, copy = levels[0].jaxpr.outvars
    direct = precision_sources.Sources(levels).source(0, copy)
    view_first = precision_sources.Sources(levels)
    view_first.source(0, view)
    after_view = view_first.source(0, copy)
    self.assertEqual(direct.cap, precision_sources.F32)
    self.assertEqual(after_view, direct)

  def test_settle_timeout_keeps_each_member_cap(self):
    # The int8 flag and the float32 sum form one cycle. When the loop does not
    # settle, the flag must keep its own cap and must not look narrowed.
    def fn(x):
      def body(_, carry):
        acc, flag = carry
        return acc + flag.astype(jnp.float32), (acc > 0).astype(jnp.int8)

      init = (x, jnp.zeros((_ROWS, _COLS), jnp.int8))
      return jax.lax.fori_loop(0, 4, body, init)

    levels = precision_sources.levels_of(jax.make_jaxpr(fn)(_F32))
    acc, flag = levels[0].jaxpr.outvars
    with mock.patch.object(precision_sources, "_MAX_SETTLE_ROUNDS", 0):
      sources = precision_sources.Sources(levels)
      sources.source(0, acc)
      flag_source = sources.source(0, flag)
    self.assertEqual(flag_source.cap, precision_sources.BF16_1PASS)
    self.assertFalse(flag_source.narrowed)
    self.assertIn("no_fixed_point", sources.unmapped)

  def test_upstream_low_keeps_the_lowest_narrowed_cap(self):
    def scaled(x, dtype):
      return (x.astype(dtype) * 2).astype(jnp.float32)

    bf16 = _output_source(lambda x: scaled(x, jnp.bfloat16), _F32)
    f16 = _output_source(lambda x: scaled(x, jnp.float16) * 3, _F32)
    both = _output_source(
        lambda x: jnp.maximum(scaled(x, jnp.bfloat16), scaled(x, jnp.float16)),
        _F32,
    )
    fresh = _output_source(lambda x: x * 2, _F32)
    self.assertEqual(bf16.upstream_low, precision_sources.BF16_1PASS)
    self.assertEqual(f16.upstream_low, precision_sources.BF16_3PASS)
    self.assertEqual(both.upstream_low, precision_sources.BF16_1PASS)
    self.assertIsNone(fresh.upstream_low)
    self.assertFalse(fresh.upstream)

  def test_upstream_shallow_keeps_the_shallowest_path(self):
    def scaled(x, dtype):
      return (x.astype(dtype) * 2).astype(jnp.float32)

    both = _output_source(
        lambda x: jnp.maximum(scaled(x, jnp.bfloat16), scaled(x, jnp.float16)),
        _F32,
    )
    with_fresh = _output_source(
        lambda x: jnp.maximum(scaled(x, jnp.bfloat16), x * 2), _F32
    )
    self.assertEqual(both.upstream_low, precision_sources.BF16_1PASS)
    self.assertEqual(both.upstream_shallow, precision_sources.BF16_3PASS)
    self.assertEqual(with_fresh.upstream_low, precision_sources.BF16_1PASS)
    self.assertIsNone(with_fresh.upstream_shallow)

  def test_arithmetic_on_a_partly_narrowed_value_is_not_shallow_narrowed(self):
    # One path of the select holds float32 data that the program never
    # narrowed, so the sum is not narrowed on every path.
    def fn(x, p):
      part = jnp.where(p > 0, x.astype(jnp.bfloat16).astype(jnp.float32), x)
      return part * 2

    source = _output_source(fn, _F32, _F32)
    self.assertEqual(source.upstream_low, precision_sources.BF16_1PASS)
    self.assertEqual(source.upstream_shallow, precision_sources.F32)

  def test_int64_literal_above_2_pow_53_keeps_its_dtype_cap(self):
    with jax.enable_x64(True):
      closed = jax.make_jaxpr(lambda k: k + (2**53 + 1))(
          jax.ShapeDtypeStruct((), jnp.int64)
      )
    levels = precision_sources.levels_of(closed)
    (add,) = levels[0].jaxpr.eqns
    literal = add.invars[1]
    self.assertEqual(type(literal).__name__, "Literal")
    source = precision_sources.Sources(levels).source(0, literal)
    self.assertEqual(source.cap, precision_sources.F64_CAP)

  def test_small_int64_literal_is_exact_in_one_pass(self):
    with jax.enable_x64(True):
      closed = jax.make_jaxpr(lambda k: k + 2**53)(
          jax.ShapeDtypeStruct((), jnp.int64)
      )
    levels = precision_sources.levels_of(closed)
    (add,) = levels[0].jaxpr.eqns
    source = precision_sources.Sources(levels).source(0, add.invars[1])
    self.assertEqual(source.cap, precision_sources.BF16_1PASS)


if __name__ == "__main__":
  absltest.main()
