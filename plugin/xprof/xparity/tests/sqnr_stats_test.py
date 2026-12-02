"""Tests for sqnr_stats and for loading sqnr from source text."""

import ast
import builtins
import importlib.util
import inspect
import sys
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
import numpy as np

from xprof.xparity import sqnr
from xprof.xparity import sqnr_stats

_ALLOWED_STATS_IMPORTS = frozenset(
    {"numpy", "ml_dtypes"} | sys.stdlib_module_names
)
# Top-level package of the xparity modules, which a harness does not have.
_TOP_PACKAGE = sqnr_stats.__name__.split(".")[0]


def _no_package_import(
    name: str,
    globals_: Any = None,
    locals_: Any = None,
    fromlist: Any = (),
    level: int = 0,
) -> Any:
  """An __import__ for a process where the xparity package is not available."""
  if name.split(".")[0] == _TOP_PACKAGE:
    raise ModuleNotFoundError(f"No module named {name!r}")
  return builtins.__import__(name, globals_, locals_, fromlist, level)


def _load_from_source(
    name: str, source: str, *, package_importable: bool = False
) -> types.ModuleType:
  """Loads `source` as module `name`, the way a benchmark harness does.

  The module goes into sys.modules before its code runs. Unless
  `package_importable` is True, its imports go through `_no_package_import`,
  so the package import of `sqnr` fails as it does where only the standard
  library, NumPy and ml_dtypes exist.

  Args:
    name: The module name.
    source: The module source code.
    package_importable: Whether the module can import the xparity package.

  Returns:
    The loaded module.
  """
  spec = importlib.util.spec_from_loader(name, loader=None)
  assert spec is not None
  module = importlib.util.module_from_spec(spec)
  if not package_importable:
    module.__dict__["__builtins__"] = dict(
        vars(builtins), __import__=_no_package_import
    )
  sys.modules[name] = module
  exec(compile(source, f"<{name}>", "exec", dont_inherit=True), module.__dict__)  # pylint: disable=exec-used
  return module


class ModuleTest(absltest.TestCase):

  def test_imports_only_stdlib_numpy_and_ml_dtypes(self):
    imported = set()
    for node in ast.walk(ast.parse(inspect.getsource(sqnr_stats))):
      if isinstance(node, ast.Import):
        imported.update(a.name.split(".")[0] for a in node.names)
      elif isinstance(node, ast.ImportFrom):
        imported.add((node.module or "").split(".")[0])
    self.assertContainsSubset(imported, _ALLOWED_STATS_IMPORTS)

  def test_sqnr_uses_the_package_module(self):
    self.assertIs(sqnr.sqnr_stats, sqnr_stats)

  def test_numpy_is_the_only_backend(self):
    self.assertEqual(sqnr_stats.BACKENDS, (sqnr_stats.BACKEND_NUMPY,))


class InlineLoadTest(absltest.TestCase):
  """Pins how a harness without the package loads both sources."""

  def _pairs(self) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(3)
    ref = rng.standard_normal((64, 96)).astype(np.float32)
    cand = (ref + 1e-3 * rng.standard_normal(ref.shape)).astype(np.float32)
    return [(ref, cand)]

  def test_stats_first_then_sqnr_gives_the_same_report(self):
    with mock.patch.dict(sys.modules):
      stats = _load_from_source(
          sqnr.INLINE_STATS_MODULE, inspect.getsource(sqnr_stats)
      )
      inline = _load_from_source("xparity_sqnr", inspect.getsource(sqnr))
      self.assertIs(inline.sqnr_stats, stats)
      self.assertIsNot(inline.sqnr_stats, sqnr_stats)
      for config_name in ("derived", "six_gate_v1"):
        with self.subTest(config_name):
          if config_name == "derived":
            inline_cfg, pkg_cfg = inline.SqnrConfig(), sqnr.SqnrConfig()
          else:
            inline_cfg = inline.SqnrConfig.six_gate_v1()
            pkg_cfg = sqnr.SqnrConfig.six_gate_v1()
          got = inline.audit_leaf(self._pairs(), config=inline_cfg)
          want = sqnr.audit_leaf(self._pairs(), config=pkg_cfg)
          self.assertEqual(got.to_dict(), want.to_dict())
          self.assertTrue(got.passed)

  def test_inline_stats_win_over_an_importable_package(self):
    with mock.patch.dict(sys.modules):
      stats = _load_from_source(
          sqnr.INLINE_STATS_MODULE, inspect.getsource(sqnr_stats)
      )
      inline = _load_from_source(
          "xparity_sqnr", inspect.getsource(sqnr), package_importable=True
      )
      self.assertIs(inline.sqnr_stats, stats)
      self.assertIsNot(inline.sqnr_stats, sqnr_stats)

  def test_sqnr_without_stats_raises_import_error(self):
    with mock.patch.dict(sys.modules):
      sys.modules.pop(sqnr.INLINE_STATS_MODULE, None)
      with self.assertRaisesRegex(ImportError, sqnr.INLINE_STATS_MODULE):
        _load_from_source("xparity_sqnr", inspect.getsource(sqnr))


class TileTest(absltest.TestCase):

  def test_scan_tile_returns_none_when_masks_differ(self):
    rc = np.array([[1.0], [np.nan]])
    cc = np.array([[1.0], [2.0]])
    self.assertIsNone(sqnr_stats.scan_tile(rc, cc))

  def test_scan_tile_counts_and_maxima(self):
    rc = np.array([[1.0, -3.0], [np.inf, 2.0]])
    cc = np.array([[0.5, 4.0], [np.inf, -1.0]])
    t = sqnr_stats.scan_tile(rc, cc)
    self.assertEqual(t, sqnr_stats.ScanTile(3, 1, 1, 3.0, 4.0))

  def test_core_tile_is_none_without_finite_components(self):
    rc = np.array([[np.nan]])
    self.assertIsNone(sqnr_stats.core_tile(rc, rc, 0))

  def test_core_tile_sums(self):
    rc = np.array([[1.0], [2.0]])
    cc = np.array([[1.5], [2.0]])
    t = sqnr_stats.core_tile(rc, cc, 1)
    assert t is not None
    self.assertEqual(t.sig, 0.25 + 1.0)
    self.assertEqual(t.err, 0.0625)
    self.assertEqual(t.max_abs_err, 0.25)
    assert t.element is not None
    self.assertEqual(t.element.n, 2)

  def test_view_max_tile(self):
    ref = np.array([[1.0], [np.nan]])
    self.assertEqual(
        sqnr_stats.view_max_tile(ref, np.array([[-5.0], [np.nan]])), 5.0
    )
    self.assertIsNone(
        sqnr_stats.view_max_tile(ref, np.array([[np.inf], [1.0]]))
    )
    self.assertEqual(
        sqnr_stats.view_max_tile(np.array([[np.nan]]), np.array([[9.0]])), 0.0
    )

  def test_oracle_sums_tile_counts_bad_components(self):
    oc = np.array([[1.0], [np.nan]])
    rc = np.array([[1.0], [1.0]])
    n_bad, sums = sqnr_stats.oracle_sums_tile(oc, rc, rc, 0)
    self.assertEqual(n_bad, 1)
    self.assertEqual(sums, (1.0, 0.0, 0.0))

  def test_complex_modulus_max_tile(self):
    z = np.array([[3.0, 4.0], [np.nan, 1.0]])
    self.assertEqual(sqnr_stats.complex_modulus_max_tile(z), 5.0)

  def test_v1_delta_tile_sums_over_the_mask(self):
    rc = np.array([[4.0], [np.nan]])
    mask = np.isfinite(rc)
    view_c = np.array([[2.0], [7.0]])
    cc = np.array([[8.0], [np.nan]])
    # Scaled by 2**-1: y = 2, x = 1, c = 4.
    self.assertEqual(
        sqnr_stats.v1_delta_tile(rc, mask, view_c, cc, 1), (4.0, 1.0, 4.0)
    )

  def test_dc_delta_ref_tile_sums_per_component(self):
    mask = np.array([[True, True], [True, False]])
    ru = np.array([[3.0, 1.0], [2.0, 0.0]])
    xu = np.array([[1.0, 1.0], [1.0, 0.0]])
    n, sum_d, sum_y2, sum_d2 = sqnr_stats.dc_delta_ref_tile(mask, ru, xu)
    np.testing.assert_array_equal(n, [2, 1])
    np.testing.assert_array_equal(sum_d, [3.0, 0.0])
    np.testing.assert_array_equal(sum_y2, [13.0, 1.0])
    np.testing.assert_array_equal(sum_d2, [5.0, 0.0])

  def test_dc_delta_cand_tile_sums_per_component(self):
    mask = np.array([[True, True], [True, True]])
    ru = np.array([[2.0, 1.0], [3.0, 1.0]])
    xu = np.array([[1.0, 1.0], [1.0, 1.0]])
    cu = np.array([[4.0, 1.0], [0.0, 1.5]])
    v = np.array([[0.5, 0.25], [0.5, 0.25]])
    d, e = ru - xu, cu - ru
    got = sqnr_stats.dc_delta_cand_tile(mask, ru, xu, cu, v, d, e)
    want = (
        [2.0, 0.5],  # sum(c - x)
        [13.0, 0.25],  # sum((c - y)**2)
        [10.0, 0.25],  # sum((c - x)**2)
        [1.0, 0.5],  # sum(v)
        [1.0, 1.0],  # sum(v_norm), v_norm = max(v) of each element
        [-4.0, 0.0],  # sum(d e): 1 * 2 + 2 * -3 and 0 * 0 + 0 * 0.5
        [2, 0],  # resolved: e**2 > 3 v and d != 0
        [1, 0],  # resolved with d e < 0
    )
    self.assertLen(got, len(want))
    for g, w in zip(got, want):
      np.testing.assert_array_equal(g, w)

  def test_dc_corr_tile_centers_and_masks(self):
    mask = np.array([[True], [True], [False]])
    ru = np.array([[3.0], [1.0], [9.0]])
    xu = np.zeros((3, 1))
    cu = np.array([[1.0], [3.0], [9.0]])
    syy, scc, syc = sqnr_stats.dc_corr_tile(
        mask, ru, xu, cu, np.array([2.0]), np.array([2.0])
    )
    np.testing.assert_array_equal(syy, [2.0])
    np.testing.assert_array_equal(scc, [2.0])
    np.testing.assert_array_equal(syc, [-2.0])

  def test_oracle_non_finite_tile_counts_kind_mismatches(self):
    rc = np.array([[np.nan, np.inf, -np.inf, np.inf, 1.0]])
    oc = np.array([[np.nan, 1.0, np.inf, np.inf, np.nan]])
    self.assertEqual(sqnr_stats.oracle_non_finite_tile(rc, oc), 2)

  def test_oracle_max_tile(self):
    self.assertEqual(
        sqnr_stats.oracle_max_tile(np.array([[-3.0], [np.inf], [2.0]])), 3.0
    )
    self.assertEqual(sqnr_stats.oracle_max_tile(np.array([[np.nan]])), 0.0)


if __name__ == "__main__":
  absltest.main()
