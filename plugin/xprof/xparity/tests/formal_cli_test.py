"""Tests for the `formal` subcommand of the Xparity CLI."""

import contextlib
import io
import json

from absl.testing import absltest
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from xprof.xparity import xparity_cli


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


def doubled_kernel(x):
  return x * 2.0


def identity_reference(x):
  return x * 1.0


# The CLI loads kernels from `path.py:fn`, the form users pass. The tests
# point it at the kernels defined above through this file's own path.
class FormalCliTest(absltest.TestCase):

  def _run(self, *argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      code = xparity_cli.main(["xparity", "formal", *argv])
    return code, out.getvalue()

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
    self.assertEqual(code, xparity_cli.EXIT_FINDINGS)
    result = json.loads(out)["results"][0]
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

  def test_bad_shape_is_invalid_value(self):
    code, _ = self._run(f"--kernel={__file__}:clean_kernel", "--shapes=f99[8]")
    self.assertEqual(code, xparity_cli.EXIT_INVALID_VALUE)

  def test_missing_file_is_path_error(self):
    code, _ = self._run("--kernel=/no/such/file.py:fn", "--shapes=f32[8]")
    self.assertEqual(code, xparity_cli.EXIT_PATH_ERROR)


if __name__ == "__main__":
  absltest.main()
