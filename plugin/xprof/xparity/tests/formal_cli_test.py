"""Tests for the `formal` subcommand of the Xparity CLI."""

import contextlib
import io

from absl.testing import absltest
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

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


# The CLI loads kernels from `path.py:fn`, the form users pass. The tests
# point it at the kernels defined above through this file's own path.
class FormalCliTest(absltest.TestCase):

  def _run(self, *argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      code = xparity_cli.main(["xparity", "formal", *argv])
    return code, out.getvalue()

  def test_bad_shape_is_invalid_value(self):
    code, _ = self._run(f"--kernel={__file__}:clean_kernel", "--shapes=f99[8]")
    self.assertEqual(code, xparity_cli.EXIT_INVALID_VALUE)

  def test_missing_file_is_path_error(self):
    code, _ = self._run("--kernel=/no/such/file.py:fn", "--shapes=f32[8]")
    self.assertEqual(code, xparity_cli.EXIT_PATH_ERROR)


if __name__ == "__main__":
  absltest.main()
