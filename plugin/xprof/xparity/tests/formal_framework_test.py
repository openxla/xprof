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
"""Tests for the formal check framework: API, results, loader, jaxpr helpers."""

import contextlib
import json
import os
import sys
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import api
from xprof.xparity.formal import findings
from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import kernel_loader

_M = _N = _K = 256


def _args(dtype):
  return (
      jax.ShapeDtypeStruct((_M, _K), dtype),
      jax.ShapeDtypeStruct((_K, _N), dtype),
  )


def _add_one_body(x_ref, o_ref):
  o_ref[...] = x_ref[...] + 1.0


def _add_one_kernel(x):
  return pl.pallas_call(
      _add_one_body,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      name="add_one",
  )(x)


def example_args():
  return (np.ones((8, 128), np.float32),)


def example_array():
  return np.ones((8, 128), np.float32)


NOT_CALLABLE_VALUE = 3


def _scope():
  return findings.Scope(shapes=("f32[8]",), target="tpu7x")


def _finding(rule="r"):
  return findings.Finding(
      check="c",
      rule=rule,
      severity=findings.Severity.ERROR,
      scope=_scope(),
      location="loc",
      message="msg",
      witness={"k": 1},
  )


class ApiTest(parameterized.TestCase):

  def test_no_checks_gives_an_empty_report(self):
    report = api.check(jnp.dot, _args(jnp.float32), checks=())
    self.assertEqual(report.target, api.DEFAULT_TARGET)
    self.assertEqual(report.results, ())
    self.assertFalse(report.has_findings)

  @parameterized.named_parameters(
      ("empty", ""),
      ("whitespace", "   "),
      ("int", 7),
      ("none", None),
  )
  def test_rejects_bad_target(self, target: Any):
    with self.assertRaisesRegex(ValueError, "target"):
      api.check(jnp.dot, _args(jnp.float32), checks=(), target=target)

  @parameterized.named_parameters(
      ("zero", 0.0),
      ("negative", -1.0),
      ("nan", float("nan")),
      ("inf", float("inf")),
      ("string", "abc"),
      ("bool_true", True),
  )
  def test_rejects_bad_budget(self, budget_s: Any):
    with self.assertRaisesRegex(ValueError, "budget_s"):
      api.check(jnp.dot, _args(jnp.float32), checks=(), budget_s=budget_s)

  def test_is_tpu_target(self):
    self.assertTrue(api.is_tpu_target("tpu7x"))
    self.assertTrue(api.is_tpu_target(" v6e "))
    self.assertFalse(api.is_tpu_target("cpu"))
    self.assertFalse(api.is_tpu_target("gpu"))

  def test_dispatches_static_and_dynamic_checks_in_order(self):
    seen = []

    def static_runner(ctx):
      seen.append(("static", ctx.closed_jaxpr is not None, ctx.reference_error))
      return findings.CheckResult(
          check="s", verdict=findings.Verdict.BOUNDED_PASS, scope=ctx.scope
      )

    def dyn_runner(ctx):
      seen.append(("dyn", ctx.budget_s, ctx.is_tpu))
      return findings.CheckResult(
          check="d", verdict=findings.Verdict.BOUNDED_PASS, scope=ctx.scope
      )

    registry = types.MappingProxyType({
        "s": api._CheckSpec(
            runner=static_runner, is_static=True, needs_reference_jaxpr=True
        ),
        "d": api._CheckSpec(runner=dyn_runner),
    })

    def bad_ref(x, y):
      del x, y
      raise RuntimeError("ref boom")

    with mock.patch.object(api, "_CHECK_REGISTRY", registry):
      report = api.check(
          jnp.dot,
          _args(jnp.float32),
          checks=("d", "s"),
          target="tpu7x",
          budget_s=12.5,
          reference=bad_ref,
      )
    self.assertEqual([r.check for r in report.results], ["d", "s"])
    self.assertEqual(seen[0], ("dyn", 12.5, True))
    self.assertTrue(seen[1][1])
    self.assertIn("reference_trace_error:RuntimeError:ref boom", seen[1][2])

  def test_runner_failure_returns_unknown_for_that_check_only(self):
    long_msg = "y" * 400

    def raising_runner(ctx):
      del ctx
      raise RuntimeError(long_msg)

    def passing_runner(ctx):
      return findings.CheckResult(
          check="ok", verdict=findings.Verdict.BOUNDED_PASS, scope=ctx.scope
      )

    registry = types.MappingProxyType({
        "boom": api._CheckSpec(runner=raising_runner),
        "ok": api._CheckSpec(runner=passing_runner),
    })
    with mock.patch.object(api, "_CHECK_REGISTRY", registry):
      report = api.check(
          jnp.dot, _args(jnp.float32), checks=("boom", "ok"), target="tpu7x"
      )
    self.assertEqual(["boom", "ok"], [r.check for r in report.results])
    failed = report.result("boom")
    self.assertEqual(findings.Verdict.UNKNOWN, failed.verdict)
    self.assertLen(failed.reasons, 1)
    self.assertStartsWith(failed.reasons[0], "check_error:RuntimeError:yyy")
    self.assertLessEqual(
        len(failed.reasons[0]),
        len("check_error:RuntimeError:") + findings.MAX_ERROR_CHARS,
    )
    self.assertGreaterEqual(failed.elapsed_s, 0.0)
    self.assertEqual(findings.Verdict.BOUNDED_PASS, report.result("ok").verdict)

  def test_runner_keyboard_interrupt_propagates(self):

    def interrupted_runner(ctx):
      del ctx
      raise KeyboardInterrupt()

    registry = types.MappingProxyType({
        "stop": api._CheckSpec(runner=interrupted_runner),
    })
    with mock.patch.object(api, "_CHECK_REGISTRY", registry):
      with self.assertRaises(KeyboardInterrupt):
        api.check(jnp.dot, _args(jnp.float32), checks=("stop",))

  def test_trace_failure_returns_unknown_for_static_checks(self):
    long_msg = "x" * 400

    def broken(x):
      del x
      raise RuntimeError(long_msg)

    registry = types.MappingProxyType({
        "s": api._CheckSpec(
            runner=lambda ctx: findings.CheckResult(
                check="s",
                verdict=findings.Verdict.BOUNDED_PASS,
                scope=ctx.scope,
            ),
            is_static=True,
        ),
    })
    with mock.patch.object(api, "_CHECK_REGISTRY", registry):
      report = api.check(
          broken,
          (jax.ShapeDtypeStruct((4,), jnp.float32),),
          checks=("s",),
      )
    res = report.result("s")
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN)
    self.assertLen(res.reasons, 1)
    self.assertTrue(res.reasons[0].startswith("trace_error:RuntimeError:"))
    self.assertLessEqual(
        len(res.reasons[0]),
        len("trace_error:RuntimeError:") + findings.MAX_ERROR_CHARS,
    )

  def test_check_accepts_prng_key_argument(self):
    report = api.check(lambda k: k, (jax.random.key(0),), checks=())
    self.assertEqual(report.results, ())

  def test_non_static_check_receives_reference_jaxpr(self):
    seen_ref_jaxpr = []

    def dyn_runner(ctx):
      seen_ref_jaxpr.append(ctx.reference_jaxpr)
      return findings.CheckResult(
          check="d", verdict=findings.Verdict.BOUNDED_PASS, scope=ctx.scope
      )

    registry = types.MappingProxyType({
        "d": api._CheckSpec(runner=dyn_runner, needs_reference_jaxpr=True),
    })
    with mock.patch.object(api, "_CHECK_REGISTRY", registry):
      api.check(
          jnp.dot,
          _args(jnp.float32),
          checks=("d",),
          reference=jnp.dot,
      )
    self.assertLen(seen_ref_jaxpr, 1)
    self.assertIsNotNone(seen_ref_jaxpr[0])

  def test_static_trace_failure_skips_reference_trace(self):
    ref_calls = []

    def broken(x):
      del x
      raise RuntimeError("kernel boom")

    def ref(x):
      ref_calls.append(x)
      return x

    registry = types.MappingProxyType({
        "s": api._CheckSpec(
            runner=lambda ctx: findings.CheckResult(
                check="s",
                verdict=findings.Verdict.BOUNDED_PASS,
                scope=ctx.scope,
            ),
            is_static=True,
            needs_reference_jaxpr=True,
        ),
    })
    with mock.patch.object(api, "_CHECK_REGISTRY", registry):
      report = api.check(
          broken,
          (jax.ShapeDtypeStruct((4,), jnp.float32),),
          checks=("s",),
          reference=ref,
      )
    self.assertEqual(report.result("s").verdict, findings.Verdict.UNKNOWN)
    self.assertEmpty(ref_calls)


class ResultTypesTest(absltest.TestCase):

  def test_findings_need_finding_verdict(self):
    with self.assertRaisesRegex(ValueError, "with 1 findings"):
      findings.CheckResult(
          check="x",
          verdict=findings.Verdict.BOUNDED_PASS,
          scope=_scope(),
          findings=(_finding(),),
      )

  def test_report_accessors(self):
    found = findings.CheckResult(
        check="a",
        verdict=findings.Verdict.FINDING,
        scope=_scope(),
        findings=(_finding(),),
    )
    passed = findings.CheckResult(
        check="b", verdict=findings.Verdict.BOUNDED_PASS, scope=_scope()
    )
    report = findings.Report(target="tpu7x", results=(found, passed))
    self.assertEqual(report.findings, (_finding(),))
    self.assertTrue(report.has_findings)
    self.assertTrue(report.has_gating_findings)
    self.assertEqual(report.gating_findings, (_finding(),))
    self.assertIs(report.result("b"), passed)
    with self.assertRaises(KeyError):
      report.result("missing")

  def test_report_only_finding_does_not_gate(self):
    self.assertEqual(
        findings.REPORT_ONLY_CHECKS, {"rounding_bound", "metamorphic"}
    )
    for check in sorted(findings.REPORT_ONLY_CHECKS):
      with self.subTest(check=check):
        self._check_report_only_finding_does_not_gate(check)

  def _check_report_only_finding_does_not_gate(self, check):
    report_only = findings.CheckResult(
        check=check,
        verdict=findings.Verdict.FINDING,
        scope=_scope(),
        findings=(_finding(),),
    )
    report = findings.Report(target="tpu7x", results=(report_only,))
    self.assertTrue(report.has_findings)
    self.assertFalse(report.has_gating_findings)
    self.assertEqual(report.gating_findings, ())
    self.assertFalse(report.to_dict()["has_gating_findings"])
    gating = findings.CheckResult(
        check="precision_lint",
        verdict=findings.Verdict.FINDING,
        scope=_scope(),
        findings=(_finding("gate"),),
    )
    both = findings.Report(target="tpu7x", results=(report_only, gating))
    self.assertTrue(both.has_gating_findings)
    self.assertEqual(both.gating_findings, (_finding("gate"),))
    self.assertTrue(both.to_dict()["has_gating_findings"])

  def test_report_dict_and_json(self):
    result = findings.CheckResult(
        check="a",
        verdict=findings.Verdict.BOUNDED_PASS,
        scope=_with_grid(_scope(), (2, 3)),
        reasons=("why",),
        elapsed_s=0.12345,
        notes=(_finding("note_rule"),),
    )
    report = findings.Report(target="tpu7x", results=(result,))
    data = report.to_dict()
    self.assertEqual(data["schema"], "xparity.formal.report/v1")
    self.assertFalse(data["has_findings"])
    entry = data["results"][0]
    self.assertEqual(entry["verdict"], "BOUNDED_PASS")
    self.assertEqual(entry["scope"]["grid"], [2, 3])
    self.assertEqual(entry["elapsed_s"], 0.123)
    self.assertEqual(entry["reasons"], ["why"])
    note = entry["notes"][0]
    self.assertEqual(note["rule"], "note_rule")
    self.assertNotIn("verdict", note)
    self.assertEqual(json.loads(report.to_json()), data)

  def test_finding_dict_has_the_verdict(self):
    data = _finding().to_dict()
    self.assertEqual(data["verdict"], "FINDING")
    self.assertEqual(data["severity"], "ERROR")
    self.assertEqual(data["witness"], {"k": 1})
    self.assertIsNone(data["scope"]["grid"])

  def test_report_to_json_sanitizes_non_finite_floats(self):
    bad = findings.Finding(
        check="m",
        rule="softmax_shift",
        severity=findings.Severity.ERROR,
        scope=_scope(),
        location="loc",
        message="overflow",
        witness={
            "got": float("nan"),
            "expected": float("inf"),
            "nested": {"neg_inf": float("-inf"), "ok": 1.5, "flag": True},
            "pair": (float("nan"), 2.0),
        },
    )
    result = findings.CheckResult(
        check="m",
        verdict=findings.Verdict.FINDING,
        scope=_scope(),
        findings=(bad,),
        elapsed_s=float("inf"),
    )
    text = findings.Report(target="tpu7x", results=(result,)).to_json()

    def reject_constant(token: str):
      raise ValueError(f"non-RFC-8259 JSON token: {token}")

    parsed = json.loads(text, parse_constant=reject_constant)
    entry = parsed["results"][0]
    self.assertIsNone(entry["elapsed_s"])
    witness = entry["findings"][0]["witness"]
    self.assertIsNone(witness["got"])
    self.assertIsNone(witness["expected"])
    self.assertEqual(
        witness["nested"], {"neg_inf": None, "ok": 1.5, "flag": True}
    )
    self.assertEqual(witness["pair"], [None, 2.0])


def _with_grid(scope, grid):
  return findings.Scope(
      shapes=scope.shapes,
      target=scope.target,
      grid=grid,
      assumptions=scope.assumptions,
  )


class KernelLoaderTest(parameterized.TestCase):

  def test_parse_shapes(self):
    parsed = kernel_loader.parse_shapes(" f32[8, 128] ; bf16[4];s64[]")
    self.assertEqual([shape for shape, _ in parsed], [(8, 128), (4,), ()])
    self.assertEqual(
        [np.dtype(dtype).name for _, dtype in parsed],
        ["float32", "bfloat16", "int64"],
    )

  @parameterized.named_parameters(
      ("empty_dimension", "f32[8,,16]"),
      ("only_commas", "f32[,]"),
      ("blank", "  "),
      ("only_separators", ";;"),
      ("unknown_dtype", "f99[8]"),
      ("no_brackets", "f32"),
      ("not_a_string", (8, 128)),
  )
  def test_parse_shapes_rejects(self, text: Any):
    with self.assertRaises(ValueError):
      kernel_loader.parse_shapes(text)

  def test_random_args(self):
    shapes = kernel_loader.parse_shapes("f32[4];s32[4];pred[4]")
    first = kernel_loader.random_args(shapes, seed=1)
    second = kernel_loader.random_args(shapes, seed=1)
    self.assertEqual([a.dtype.kind for a in first], ["f", "i", "b"])
    for a, b in zip(first, second, strict=True):
      np.testing.assert_array_equal(a, b)

  def test_random_args_preserves_float64_precision(self):
    shapes = kernel_loader.parse_shapes("f64[32];bf16[4];f16[4]")
    arr64, bf16, f16 = kernel_loader.random_args(shapes, seed=7)
    self.assertEqual(arr64.dtype, np.float64)
    self.assertFalse(
        np.array_equal(arr64, arr64.astype(np.float32).astype(np.float64))
    )
    self.assertEqual(bf16.dtype.name, "bfloat16")
    self.assertEqual(f16.dtype, np.float16)

  def test_load_callable_caches_py_file_without_reexecuting(self):
    log_file = self.create_tempfile("exec_count.txt", content="")
    mod_file = self.create_tempfile(
        "cached_kernel.py",
        content=(
            f"with open({log_file.full_path!r}, 'a') as _f:\n"
            "  _f.write('1')\n"
            "class Marker:\n"
            "  pass\n"
            "def fn():\n"
            "  return Marker()\n"
            "def marker_type():\n"
            "  return Marker\n"
        ),
    )
    first_fn = kernel_loader.load_callable(f"{mod_file.full_path}:fn")
    marker_type = kernel_loader.load_callable(
        f"{mod_file.full_path}:marker_type"
    )
    self.assertEqual(log_file.read_text(), "1")
    self.assertIsInstance(first_fn(), marker_type())
    # A symlink to the same file must reuse the cached module, even when its
    # extension differs from a content-addressed backing file.
    link = os.path.join(self.create_tempdir().full_path, "alias.py")
    os.symlink(mod_file.full_path, link)
    alias_fn = kernel_loader.load_callable(f"{link}:fn")
    self.assertIs(alias_fn, first_fn)
    self.assertEqual(log_file.read_text(), "1")

  def test_load_callable_cleans_sys_modules_on_failure(self):
    broken = self.create_tempfile(
        "broken_kernel.py", content="raise RuntimeError('import boom')\n"
    )
    before = set(sys.modules)
    with self.assertRaisesRegex(RuntimeError, "import boom"):
      kernel_loader.load_callable(f"{broken.full_path}:fn")
    self.assertEqual(set(sys.modules) - before, set())

  def test_load_callable_avoids_module_name_collision(self):
    dash = self.create_tempfile("a-b.py", content="def fn(): return 'dash'\n")
    under = self.create_tempfile("a_b.py", content="def fn(): return 'under'\n")
    self.assertEqual(
        kernel_loader.load_callable(f"{dash.full_path}:fn")(), "dash"
    )
    self.assertEqual(
        kernel_loader.load_callable(f"{under.full_path}:fn")(), "under"
    )

  def test_load_callable_from_module(self):
    self.assertIs(kernel_loader.load_callable("os.path:join"), os.path.join)

  def test_load_callable_rejects_bad_targets(self):
    with self.assertRaisesRegex(ValueError, "module:name"):
      kernel_loader.load_callable("no_colon")
    not_a_string: Any = 123
    with self.assertRaisesRegex(ValueError, "module:name"):
      kernel_loader.load_callable(not_a_string)
    with self.assertRaisesRegex(TypeError, "not callable"):
      kernel_loader.load_callable(f"{__file__}:NOT_CALLABLE_VALUE")

  def test_load_args(self):
    from_shapes = kernel_loader.load_args("", "f32[2,3]", seed=0)
    self.assertEqual(from_shapes[0].shape, (2, 3))
    from_fn = kernel_loader.load_args(f"{__file__}:example_args", " ", seed=0)
    self.assertEqual(from_fn[0].shape, (8, 128))

  @parameterized.named_parameters(
      ("neither", "", ""),
      ("blank", " ", "  "),
      ("both", "os.path:join", "f32[2]"),
  )
  def test_load_args_needs_exactly_one(self, args, shapes):
    with self.assertRaisesRegex(ValueError, "exactly one"):
      kernel_loader.load_args(args, shapes, seed=0)

  def test_load_args_rejects_a_single_array(self):
    with self.assertRaisesRegex(ValueError, "tuple or list"):
      kernel_loader.load_args(f"{__file__}:example_array", "", seed=0)


class JaxprUtilTest(absltest.TestCase):

  def test_np_dot_general_matches_jax_in_float64(self):
    rng = np.random.default_rng(0)
    lhs = rng.standard_normal((2, 3, 4))
    rhs = rng.standard_normal((2, 5, 4))
    dims = (((2,), (2,)), ((0,), (0,)))
    expected = np.einsum("bik,bjk->bij", lhs, rhs)
    got = jaxpr_util.np_dot_general(lhs, rhs, dims)
    self.assertEqual(got.dtype, np.float64)
    self.assertEqual(
        got.shape,
        jax.eval_shape(
            lambda a, b: jax.lax.dot_general(a, b, dims), lhs, rhs
        ).shape,
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    # A float32 product of 1e-30 and 1e-30 flushes to zero. The float64 result
    # keeps it.
    tiny = jaxpr_util.np_dot_general(
        np.full((1,), 1e-30, np.float32),
        np.full((1,), 1e-30, np.float32),
        (((0,), (0,)), ((), ())),
    )
    self.assertGreater(float(tiny), 0.0)

  def test_shape_string(self):
    self.assertEqual(
        jaxpr_util.shape_string(np.zeros((2, 3), np.int64)), "s64[2,3]"
    )
    self.assertEqual(
        jaxpr_util.shape_string(jax.ShapeDtypeStruct((4,), jnp.bfloat16)),
        "bf16[4]",
    )
    self.assertEqual(jaxpr_util.shape_string(3), "int")
    key_str = jaxpr_util.shape_string(jax.random.key(0))
    self.assertTrue(key_str.endswith("[]"), msg=key_str)

  def test_abstract_args_keeps_scalars(self):
    out = jaxpr_util.abstract_args([np.zeros((2,), np.float32), 5])
    self.assertIsInstance(out[0], jax.ShapeDtypeStruct)
    self.assertEqual(out[1], 5)

  def test_walk_enters_pallas_call_bodies(self):
    closed = jaxpr_util.trace(
        _add_one_kernel, (jax.ShapeDtypeStruct((8, 128), jnp.float32),)
    )
    calls = jaxpr_util.pallas_calls(closed)
    self.assertLen(calls, 1)
    self.assertEqual(jaxpr_util.pallas_call_name(calls[0].eqn), "add_one")
    inner = [s for s in jaxpr_util.walk(closed) if s.pallas_call == "add_one"]
    self.assertNotEmpty(inner)
    self.assertTrue(
        all(s.path.startswith("pallas_call[add_one]/") for s in inner)
    )
    self.assertIn("add", {s.eqn.primitive.name for s in inner})
    source = jaxpr_util.source_line(inner[0].eqn)
    self.assertIn("formal_framework_test.py:", source)
    levels = list(jaxpr_util.walk_jaxprs(closed))
    self.assertEqual(levels[0][0], "")
    self.assertIsNone(levels[0][2])
    self.assertTrue(
        any(
            pfx == "pallas_call[add_one]/jaxpr/" and call == "add_one"
            for pfx, _, call in levels
        )
    )

  def test_walk_rejects_non_jaxprs(self):
    self.assertIsNone(jaxpr_util.as_jaxpr(None))
    with self.assertRaisesRegex(TypeError, "not a jaxpr"):
      list(jaxpr_util.walk(None))

  def test_eval_closed(self):
    closed = jax.make_jaxpr(lambda x: x * 2.0 + 1.0)(1.0)
    (out,) = jaxpr_util.eval_closed(closed, 3.0)
    self.assertEqual(float(out), 7.0)

  def test_target_device_context(self):
    self.assertIsInstance(
        jaxpr_util.target_device_context("cpu"), contextlib.nullcontext
    )
    with jaxpr_util.target_device_context("tpu7x"):
      closed = jaxpr_util.trace(jnp.sin, (np.zeros((4,), np.float32),))
    self.assertNotEmpty(closed.eqns)

  def test_target_device_context_preserves_outer_mesh_size(self):
    sharding = jax.sharding
    if not all(
        hasattr(sharding, n)
        for n in (
            "AbstractDevice",
            "AbstractMesh",
            "AxisType",
            "get_abstract_mesh",
            "use_abstract_mesh",
        )
    ) or not hasattr(sharding.AbstractMesh, "update"):
      self.skipTest("AbstractMesh not available in this JAX build")
    outer = sharding.AbstractMesh((2,), ("dp",), (sharding.AxisType.Auto,))
    with sharding.use_abstract_mesh(outer):
      with jaxpr_util.target_device_context("tpu7x"):
        active = sharding.get_abstract_mesh()
        self.assertEqual(active.axis_sizes, (2,))
        self.assertEqual(active.abstract_device.platform, "tpu")


if __name__ == "__main__":
  absltest.main()
