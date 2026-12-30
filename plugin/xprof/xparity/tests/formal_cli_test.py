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
"""Tests for the `formal` subcommand of the Xparity CLI."""

import contextlib
import importlib
import io
import json
import sys
from typing import Any
from unittest import mock

from absl.testing import absltest
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity import xparity_cli
from xprof.xparity.formal import api as formal_api
from xprof.xparity.formal import findings
from xprof.xparity.formal import formal_cli

_FORMAL_PACKAGE = formal_api.__name__.rpartition(".")[0]


def _copy_body(x_ref, o_ref):
  o_ref[...] = x_ref[...]


def _copy(x, semantics):
  return pl.pallas_call(
      _copy_body,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(2, 2),
      in_specs=[pl.BlockSpec((8, 128), lambda i, j: (i, 0))],
      out_specs=pl.BlockSpec((8, 128), lambda i, j: (i, 0)),
      compiler_params=pltpu.CompilerParams(dimension_semantics=semantics),
  )(x)


def clean_kernel(x):
  return _copy(x, (pltpu.PARALLEL, pltpu.ARBITRARY))


def racy_kernel(x):
  return _copy(x, (pltpu.PARALLEL, pltpu.PARALLEL))


def f32_dot_kernel(x):
  return jnp.dot(x, x.T)


def f32_dot_highest_reference(x):
  return jnp.dot(x, x.T, precision=jax.lax.Precision.HIGHEST)


def example_args():
  return (np.ones((16, 128), np.float32),)


def doubled_kernel(x):
  return x * 2.0


def identity_reference(x):
  return x * 1.0


def _report_with_a_finding(check="c", severity=findings.Severity.ERROR):
  scope = findings.Scope(shapes=(), target="tpu7x")
  finding = findings.Finding(
      check=check,
      rule="r",
      severity=severity,
      scope=scope,
      location="loc",
      message="msg",
  )
  result = findings.CheckResult(
      check=check,
      verdict=findings.Verdict.FINDING,
      scope=scope,
      findings=(finding,),
  )
  return findings.Report(target="tpu7x", results=(result,))


# The CLI loads kernels from `path.py:fn`, the form users pass. The tests
# point it at the kernels defined above through this file's own path.
class FormalCliTest(absltest.TestCase):

  def _run(self, *argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      code = xparity_cli.main(["xparity", "formal", *argv])
    return code, out.getvalue()

  def test_default_checks_exit_zero_with_json(self):
    code, out = self._run(
        f"--kernel={__file__}:clean_kernel", "--shapes=f32[16,128]", "--json"
    )
    self.assertEqual(code, xparity_cli.EXIT_OK)
    report = json.loads(out)
    self.assertEqual(report["target"], "tpu7x")
    self.assertEqual(
        [r["check"] for r in report["results"]],
        list(formal_api.DEFAULT_CHECKS),
    )

  def test_text_summary_and_args_flag(self):
    code, out = self._run(
        f"--kernel={__file__}:clean_kernel",
        f"--args={__file__}:example_args",
        "--target=v6e",
        "--nojson",
    )
    self.assertEqual(code, xparity_cli.EXIT_OK)
    self.assertIn("target: v6e", out)

  def test_clean_kernel_exits_zero(self):
    code, out = self._run(
        f"--kernel={__file__}:clean_kernel",
        "--shapes=f32[16,128]",
        "--checks=output_collision",
        "--json",
    )
    self.assertEqual(code, xparity_cli.EXIT_OK)
    report = json.loads(out)
    self.assertFalse(report["has_findings"])
    self.assertEqual(report["results"][0]["verdict"], "BOUNDED_PASS")

  def test_racy_kernel_exits_five(self):
    code, out = self._run(
        f"--kernel={__file__}:racy_kernel",
        "--shapes=f32[16,128]",
        "--json",
    )
    self.assertEqual(code, xparity_cli.EXIT_FINDINGS)
    report = json.loads(out)
    self.assertTrue(report["has_findings"])
    rules = []
    for result in report["results"]:
      rules.extend(f["rule"] for f in result["findings"])
    self.assertIn("parallel_output_block_collision", rules)

  def test_reference_flag_reaches_rounding_bound(self):
    code, out = self._run(
        f"--kernel={__file__}:doubled_kernel",
        f"--reference={__file__}:identity_reference",
        "--shapes=f32[16,128]",
        "--checks=rounding_bound",
        "--json",
    )
    # rounding_bound is report-only: its FINDING is printed, but the exit code
    # stays 0.
    self.assertEqual(code, xparity_cli.EXIT_OK)
    report = json.loads(out)
    self.assertTrue(report["has_findings"])
    self.assertFalse(report["has_gating_findings"])
    result = report["results"][0]
    self.assertEqual(result["verdict"], "FINDING")
    self.assertEqual(result["findings"][0]["severity"], "WARNING")

  def test_text_output_names_the_rule(self):
    code, out = self._run(
        f"--kernel={__file__}:f32_dot_kernel",
        f"--reference={__file__}:f32_dot_highest_reference",
        "--shapes=f32[8,128]",
        "--checks=precision_lint",
    )
    self.assertEqual(code, xparity_cli.EXIT_FINDINGS)
    self.assertIn("f32_dot_default_precision", out)

  def test_note_without_reference_exits_zero(self):
    code, out = self._run(
        f"--kernel={__file__}:f32_dot_kernel",
        "--shapes=f32[8,128]",
        "--checks=precision_lint",
    )
    self.assertEqual(code, xparity_cli.EXIT_OK)
    self.assertIn("note: f32_dot_default_precision", out)

  def test_comma_separated_checks_reach_the_api(self):
    # Fire passes `a,b` as a tuple. Unknown names are an invalid value.
    code, _ = self._run(
        f"--kernel={__file__}:clean_kernel",
        "--shapes=f32[16,128]",
        "--checks=no_such_check,other_check",
    )
    self.assertEqual(code, xparity_cli.EXIT_INVALID_VALUE)

  def test_check_names(self):
    self.assertEqual(formal_cli.check_names(" a, b ,"), ("a", "b"))
    self.assertEqual(formal_cli.check_names(("a", " b")), ("a", "b"))
    self.assertEqual(formal_cli.check_names(""), ())
    not_names: Any = 5
    with self.assertRaisesRegex(ValueError, "check names"):
      formal_cli.check_names(not_names)

  def test_finding_exits_five(self):
    with mock.patch.object(
        formal_api,
        "check",
        autospec=True,
        return_value=_report_with_a_finding(),
    ):
      code, out = self._run(
          f"--kernel={__file__}:clean_kernel", "--shapes=f32[16,128]"
      )
    self.assertEqual(code, xparity_cli.EXIT_FINDINGS)
    self.assertIn("r at loc", out)

  def test_report_only_finding_is_printed_and_exits_zero(self):
    for check in sorted(findings.REPORT_ONLY_CHECKS):
      with self.subTest(check=check):
        report = _report_with_a_finding(check, findings.Severity.WARNING)
        with mock.patch.object(
            formal_api, "check", autospec=True, return_value=report
        ):
          code, out = self._run(
              f"--kernel={__file__}:clean_kernel", "--shapes=f32[16,128]"
          )
        self.assertEqual(code, xparity_cli.EXIT_OK)
        self.assertIn(f"{check}: FINDING", out)
        self.assertIn("r at loc", out)

  def test_bad_shape_is_invalid_value(self):
    code, _ = self._run(f"--kernel={__file__}:clean_kernel", "--shapes=f99[8]")
    self.assertEqual(code, xparity_cli.EXIT_INVALID_VALUE)

  def test_missing_file_is_path_error(self):
    code, _ = self._run("--kernel=/no/such/file.py:fn", "--shapes=f32[8]")
    self.assertEqual(code, xparity_cli.EXIT_PATH_ERROR)

  def test_numeric_target_is_invalid_value(self):
    code, _ = self._run(
        f"--kernel={__file__}:clean_kernel",
        "--shapes=f32[16,128]",
        "--target=7",
    )
    self.assertEqual(code, xparity_cli.EXIT_INVALID_VALUE)

  def test_bad_budget_is_invalid_value(self):
    for bad in ("abc", "0", "-1"):
      code, _ = self._run(
          f"--kernel={__file__}:clean_kernel",
          "--shapes=f32[16,128]",
          f"--budget_s={bad}",
      )
      self.assertEqual(code, xparity_cli.EXIT_INVALID_VALUE, msg=bad)

  def test_help_lists_the_flags(self):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
      code, out = self._run("--help")
    self.assertEqual(code, xparity_cli.EXIT_OK)
    text = out + err.getvalue()
    for flag in ("KERNEL", "--shapes", "--checks", "--json", "--reference"):
      self.assertIn(flag, text)

  def test_importing_the_cli_does_not_load_the_checks(self):
    prefix = _FORMAL_PACKAGE + "."
    loaded = [
        name
        for name in sys.modules
        if name.startswith(prefix) and name != findings.__name__
    ]
    pkg = sys.modules.get(_FORMAL_PACKAGE)
    saved_attrs: dict[str, Any] = {}
    saved = {name: sys.modules.pop(name) for name in loaded}
    if pkg is not None:
      for name in loaded:
        child = name.removeprefix(prefix)
        if "." not in child and hasattr(pkg, child):
          saved_attrs[child] = getattr(pkg, child)
          delattr(pkg, child)
    try:
      importlib.reload(xparity_cli)
      for module in ("api", "jaxpr_util", "kernel_loader"):
        self.assertNotIn(prefix + module, sys.modules)
        if pkg is not None:
          self.assertFalse(hasattr(pkg, module))
    finally:
      newly_loaded = [
          name
          for name in list(sys.modules)
          if name.startswith(prefix)
          and name != findings.__name__
          and name not in saved
      ]
      for name in newly_loaded:
        sys.modules.pop(name, None)
        if pkg is not None:
          child = name.removeprefix(prefix)
          if "." not in child and hasattr(pkg, child):
            delattr(pkg, child)
      sys.modules.update(saved)
      if pkg is not None:
        for child, mod in saved_attrs.items():
          setattr(pkg, child, mod)
      importlib.reload(xparity_cli)


if __name__ == "__main__":
  absltest.main()
