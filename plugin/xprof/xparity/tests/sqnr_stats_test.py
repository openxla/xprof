"""Tests for sqnr_stats and for loading sqnr from source text."""

import ast
import builtins
from collections.abc import Callable, Mapping, Sequence
import importlib
import importlib.util
import inspect
import math
import sys
import types
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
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

  def test_backends(self):
    self.assertEqual(
        sqnr_stats.BACKENDS,
        (
            sqnr_stats.BACKEND_NUMPY,
            sqnr_stats.BACKEND_JAX,
            sqnr_stats.BACKEND_TORCH,
        ),
    )

  def test_numpy_ops_follow_the_protocol(self):
    protocol_names = {
        name for name in vars(sqnr_stats.ArrayOps) if not name.startswith("_")
    }
    self.assertContainsSubset(protocol_names, set(dir(sqnr_stats.NUMPY_OPS)))


class ShimTest(parameterized.TestCase):

  @parameterized.parameters("float32", "float64")
  def test_frexp_exponent_matches_numpy(self, dtype: str):
    fi = np.finfo(dtype)
    special = np.array(
        [
            0.0,
            -0.0,
            np.inf,
            -np.inf,
            np.nan,
            fi.smallest_subnormal,
            3 * fi.smallest_subnormal,
            fi.smallest_normal,
            2.0**-100,
            2.0**-101,
            0.5,
            1.0,
            -3.5,
            fi.max,
        ],
        dtype,
    )
    rng = np.random.default_rng(0)
    low = -150 if dtype == "float32" else -1075
    spread = rng.standard_normal(4096) * np.exp2(rng.integers(low, 120, 4096))
    x = np.concatenate([special, spread.astype(dtype)])
    ops = mock.Mock(wraps=sqnr_stats.NUMPY_OPS)
    got = sqnr_stats.frexp_exponent(ops, x)
    self.assertEqual(got.dtype, np.int32)
    np.testing.assert_array_equal(got, np.frexp(x)[1])
    # The shim reads the exponent of an array of the dtype of x.
    (safe,), _ = ops.frexp_exponent.call_args
    self.assertEqual(safe.dtype, np.dtype(dtype))

  def test_frexp_exponent_is_zero_where_a_device_flushes_subnormals(self):

    class FlushOps(sqnr_stats.NumpyOps):
      """NumPy ops that flush subnormal results to zero, like some devices."""

      def where(self, cond: Any, x: Any, y: Any) -> Any:
        out = np.where(cond, x, y)
        if not np.issubdtype(out.dtype, np.floating):
          return out
        tiny = np.finfo(out.dtype).smallest_normal
        return np.where(np.abs(out) < tiny, np.zeros_like(out), out)

    fi = np.finfo(np.float32)
    x = np.array([fi.smallest_subnormal, -fi.smallest_normal, 1.0], np.float32)
    got = sqnr_stats.frexp_exponent(FlushOps(), x)
    np.testing.assert_array_equal(got, [0, -125, 1])

  @parameterized.product(
      dtype=("float32", "float64"), n=(-1100, -149, -20, 0, 20, 200, 1100)
  )
  def test_scale_by_pow2_factors_matches_ldexp(self, dtype: str, n: int):
    fi = np.finfo(dtype)
    rng = np.random.default_rng(1)
    x = (
        rng.standard_normal(4096) * np.exp2(rng.integers(-60, 60, 4096))
    ).astype(dtype)
    factors = sqnr_stats.pow2_factors(n, dtype)
    with np.errstate(over="ignore"):
      got = sqnr_stats.scale_by(x, [np.dtype(dtype).type(f) for f in factors])
      want = np.ldexp(x.astype(np.float64), n)
    self.assertEqual(got.dtype, np.dtype(dtype))
    normal = (np.abs(want) >= fi.smallest_normal) & (np.abs(want) <= fi.max)
    np.testing.assert_array_equal(got[normal], want[normal])
    self.assertTrue(np.all(np.isinf(got[np.abs(want) > fi.max])))

  def test_pow2_factor_count_does_not_depend_on_n(self):
    counts = {len(sqnr_stats.pow2_factors(n, "float32")) for n in (-500, 0, 9)}
    self.assertLen(counts, 1)

  def test_pow2_factors_rejects_other_dtypes(self):
    with self.assertRaisesRegex(ValueError, "float16"):
      sqnr_stats.pow2_factors(1, "float16")

  @parameterized.parameters(-1024, -1023, -1, 0, 1, 1022, 1023, 1024)
  def test_scale_pow2_matches_ldexp_bit_for_bit(self, shift: int):
    fi = np.finfo(np.float64)
    x = np.array(
        [
            0.0,
            -0.0,
            fi.smallest_subnormal,
            -fi.smallest_subnormal,
            # Underflow rounding ties for shift 1, 1022, 1023, and 1024.
            3.0 * fi.smallest_subnormal,
            5.0 * fi.smallest_subnormal,
            math.ldexp(1.0, -53),
            math.ldexp(3.0, -53),
            math.ldexp(5.0, -53),
            math.ldexp(-3.0, -53),
            math.ldexp(1.0, -52),
            math.ldexp(3.0, -52),
            math.ldexp(5.0, -52),
            math.ldexp(3.0, -51),
            math.ldexp(1.0, -1023),
            float(np.nextafter(fi.smallest_normal, 0.0)),
            fi.smallest_normal,
            -fi.smallest_normal,
            1.0,
            -1.0,
            fi.max,
            -fi.max,
            np.inf,
            -np.inf,
            np.nan,
        ],
        dtype=np.float64,
    )
    got = sqnr_stats.scale_pow2(x, shift)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
      want = np.ldexp(x, -shift)
    self.assertEqual(got.dtype, np.float64)
    np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))
    if shift == 0:
      self.assertIs(got, x)

  def test_compensated_sum_of_numpy_has_zero_low_part(self):
    hi, lo = sqnr_stats.NUMPY_OPS.compensated_sum(
        np.arange(6.0).reshape(2, 3), 1
    )
    np.testing.assert_array_equal(hi, [3.0, 12.0])
    np.testing.assert_array_equal(lo, [0.0, 0.0])

  def test_pad_to(self):
    got = sqnr_stats.NUMPY_OPS.pad_to(np.ones((2, 3)), (4, 5))
    self.assertEqual(got.shape, (4, 5))
    self.assertEqual(float(np.sum(got)), 6.0)

  def test_pad_to_keeps_an_array_of_the_target_shape(self):
    x = np.ones((2, 3))
    self.assertIs(sqnr_stats.NUMPY_OPS.pad_to(x, (2, 3)), x)
    scalar = np.float32(2.0)
    self.assertEqual(sqnr_stats.NUMPY_OPS.pad_to(scalar, ()).shape, ())

  def test_pad_to_rejects_a_rank_mismatch(self):
    for shape in ((4,), (4, 5, 6)):
      with self.subTest(shape):
        with self.assertRaisesRegex(ValueError, "rank mismatch"):
          sqnr_stats.NUMPY_OPS.pad_to(np.ones((2, 3)), shape)


class _FakeTensor:
  """A device array that holds host data. `_fake_torch` makes it a tensor."""

  def __init__(self, data: Any = 0.0):
    self._data = np.asarray(data)

  @property
  def shape(self) -> tuple[int, ...]:
    return self._data.shape

  @property
  def dtype(self) -> np.dtype:
    return self._data.dtype

  def __getitem__(self, sl: Any) -> "_FakeTensor":
    return _FakeTensor(self._data[sl])

  def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
    del copy  # Unused: np.asarray copies as needed.
    return np.asarray(self._data, dtype)


def _fake_torch() -> types.ModuleType:
  """Returns a `torch` module whose Tensor type is `_FakeTensor`."""
  torch = types.ModuleType("torch")
  setattr(torch, "Tensor", _FakeTensor)
  return torch


def _host_read(x: Any, sl: tuple[slice, ...]) -> np.ndarray:
  """A read with the behavior of `sqnr.default_read`."""
  return np.asarray(x[sl] if sl else x)


class DispatchTest(absltest.TestCase):

  def test_host_values_use_numpy(self):
    for value in (np.ones(3), np.float32(1.0), 2.0, [1.0, 2.0]):
      with self.subTest(type(value).__name__):
        self.assertEqual(
            sqnr_stats.array_backend(value), sqnr_stats.BACKEND_NUMPY
        )

  def test_torch_tensor_type_comes_from_sys_modules(self):
    with mock.patch.dict(sys.modules):
      sys.modules.pop("torch", None)
      self.assertEqual(
          sqnr_stats.array_backend(_FakeTensor()), sqnr_stats.BACKEND_NUMPY
      )
      # The None sentinel blocks an import.
      sys.modules["torch"] = cast(types.ModuleType, None)
      self.assertEqual(
          sqnr_stats.array_backend(_FakeTensor()), sqnr_stats.BACKEND_NUMPY
      )
      sys.modules["torch"] = types.ModuleType("torch")
      self.assertEqual(
          sqnr_stats.array_backend(_FakeTensor()), sqnr_stats.BACKEND_NUMPY
      )
      sys.modules["torch"] = _fake_torch()
      self.assertEqual(
          sqnr_stats.array_backend(_FakeTensor()), sqnr_stats.BACKEND_TORCH
      )

      class SubTensor(_FakeTensor):
        pass

      self.assertEqual(
          sqnr_stats.array_backend(SubTensor()), sqnr_stats.BACKEND_TORCH
      )

  def test_jax_array_type_comes_from_sys_modules(self):
    fake_jax = types.ModuleType("jax")

    class FakeArray:
      pass

    setattr(fake_jax, "Array", FakeArray)
    with mock.patch.dict(sys.modules, {"jax": fake_jax}):
      self.assertEqual(
          sqnr_stats.array_backend(FakeArray()), sqnr_stats.BACKEND_JAX
      )

  def test_leaf_backend(self):
    with mock.patch.dict(sys.modules, {"torch": _fake_torch()}):
      self.assertEqual(
          sqnr_stats.leaf_backend([np.ones(1), _FakeTensor()]),
          sqnr_stats.BACKEND_TORCH,
      )
      self.assertEqual(
          sqnr_stats.leaf_backend([np.ones(1), 1.0]), sqnr_stats.BACKEND_NUMPY
      )

  def test_load_backend(self):
    self.assertIs(sqnr_stats.load_backend(sqnr_stats.BACKEND_NUMPY), sqnr_stats)
    with self.assertRaisesRegex(ValueError, "nope"):
      sqnr_stats.load_backend("nope")

  def test_load_backend_finds_the_inline_module(self):
    inline = types.ModuleType("inline_backend")
    _, inline_name = sqnr_stats.BACKEND_MODULES[sqnr_stats.BACKEND_TORCH]
    with mock.patch.dict(sys.modules, {inline_name: inline}):
      with mock.patch.object(
          sqnr_stats.importlib,
          "import_module",
          autospec=True,
          side_effect=ImportError,
      ):
        self.assertIs(sqnr_stats.load_backend(sqnr_stats.BACKEND_TORCH), inline)

  def _leaf(self) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    ref = rng.standard_normal((32, 48)).astype(np.float32)
    cand = (ref + 1e-3 * rng.standard_normal(ref.shape)).astype(np.float32)
    return ref, cand

  def test_audit_leaf_without_backend_module_reads_like_numpy(self):
    ref, cand = self._leaf()
    want = sqnr.audit_leaf([(ref, cand)]).to_dict()
    with (
        mock.patch.dict(sys.modules, {"torch": _fake_torch()}),
        mock.patch.object(
            sqnr_stats, "load_backend", autospec=True, return_value=None
        ) as load,
    ):
      got = sqnr.audit_leaf([(_FakeTensor(ref), _FakeTensor(cand))]).to_dict()
    load.assert_called_once_with(sqnr_stats.BACKEND_TORCH)
    self.assertEqual(got, want)

  def test_audit_leaf_reads_device_arrays_with_the_backend_read(self):
    ref, cand = self._leaf()
    want = sqnr.audit_leaf([(ref, cand)]).to_dict()
    backend = types.ModuleType("fake_backend")
    device_read = mock.Mock(side_effect=_host_read)
    setattr(backend, "read", device_read)
    setattr(backend, "NAME", sqnr_stats.BACKEND_TORCH)
    # Whole arrays, and no kernel dtype: the tiles go to the host.
    setattr(
        backend,
        "unique_shards",
        lambda x: [(tuple((0, d) for d in x.shape), x)],
    )
    setattr(backend, "compute_dtype", lambda dtypes, like: None)
    with (
        mock.patch.dict(sys.modules, {"torch": _fake_torch()}),
        mock.patch.object(
            sqnr_stats, "load_backend", autospec=True, return_value=backend
        ),
    ):
      got = sqnr.audit_leaf([(_FakeTensor(ref), _FakeTensor(cand))]).to_dict()
    self.assertTrue(device_read.called)
    self.assertEqual(got, want)

  def test_audit_leaf_keeps_an_explicit_read(self):
    ref, cand = self._leaf()
    want = sqnr.audit_leaf([(ref, cand)]).to_dict()
    read = mock.Mock(side_effect=_host_read)
    with (
        mock.patch.dict(sys.modules, {"torch": _fake_torch()}),
        mock.patch.object(sqnr_stats, "load_backend", autospec=True) as load,
    ):
      got = sqnr.audit_leaf(
          [(_FakeTensor(ref), _FakeTensor(cand))], read=read
      ).to_dict()
    load.assert_not_called()
    self.assertTrue(read.called)
    self.assertEqual(got, want)

  def test_importing_xparity_sqnr_imports_no_framework(self):
    frameworks = ("jax", "jaxlib", "torch")
    fresh = (sqnr.__name__, sqnr_stats.__name__)
    package = sys.modules[sqnr.__name__.rpartition(".")[0]]
    with mock.patch.dict(sys.modules), mock.patch.dict(vars(package)):
      for name in list(sys.modules):
        if name.split(".")[0] in frameworks or name in fresh:
          del sys.modules[name]
      importlib.import_module(sqnr.__name__)
      loaded = sorted(m for m in frameworks if m in sys.modules)
    self.assertEqual(loaded, [])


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


class _NumpyDevice:
  """A `DeviceBackend` whose device is the host: kernels run on NumPy."""

  NAME = "fake_numpy_device"
  OPS = sqnr_stats.NUMPY_OPS

  def __init__(self, kernel_dtype: str | None = "float64"):
    self.kernel_dtype = kernel_dtype
    self.dtype_calls: list[list[Any]] = []
    self.fetch_sizes: list[int] = []

  def compute_dtype(self, dtypes: Sequence[Any], like: Any) -> str | None:
    del like  # Unused: one device.
    self.dtype_calls.append(list(dtypes))
    return self.kernel_dtype

  def unique_shards(self, x: Any) -> list[tuple[sqnr_stats.Box, Any]]:
    return [(tuple((0, d) for d in np.shape(x)), x)]

  def tile(
      self,
      x: Any,
      sl: tuple[slice, ...],
      size: int,
      dtype: str,
      *,
      swap: bool = False,
      like: Any = None,
  ) -> np.ndarray:
    del like  # Unused: one device.
    x = np.asarray(x)
    if swap:
      x = np.swapaxes(x, -2, -1)
    t = x[sqnr_stats.full_slices(sl, x.shape)].reshape(-1)
    if t.dtype.kind == "c":
      t = t.astype(np.complex64 if dtype == "float32" else np.complex128)
    else:
      t = t.astype(dtype)
    return np.pad(t, (0, size - t.shape[0]))

  def compile(self, fn: Callable[..., Any], dtype: str) -> Callable[..., Any]:
    del dtype  # Unused: NumPy needs no compile.
    return fn

  def fetch(self, tree: Any) -> Any:
    self.fetch_sizes.append(len(tree))
    return tree

  def read(self, x: Any, sl: tuple[slice, ...]) -> np.ndarray:
    return _host_read(x, sl)

  def contraction_energy(self, spec: str, *operands: Any) -> np.ndarray:
    squares = []
    for x in operands:
      x = np.asarray(x)
      wide = np.complex128 if np.iscomplexobj(x) else np.float64
      squares.append(np.square(np.abs(x.astype(wide))))
    return np.einsum(spec, *squares)


class _DeviceTile(np.ndarray):
  """A tile that `_ArrayOnlyDevice.tile` made: an array of the backend."""


class _ArrayOnlyOps(sqnr_stats.NumpyOps):
  """NumPy ops whose `is_complex` takes only arrays of the backend."""

  def is_complex(self, x: Any) -> bool:
    if not isinstance(x, _DeviceTile):
      raise TypeError(f"not a backend array: {type(x).__name__}")
    return super().is_complex(x)


class _ArrayOnlyDevice(_NumpyDevice):
  """A `_NumpyDevice` whose ops take only the tiles that it makes."""

  OPS: sqnr_stats.ArrayOps = _ArrayOnlyOps()

  def tile(
      self,
      x: Any,
      sl: tuple[slice, ...],
      size: int,
      dtype: str,
      *,
      swap: bool = False,
      like: Any = None,
  ) -> np.ndarray:
    t = super().tile(x, sl, size, dtype, swap=swap, like=like)
    return t.view(_DeviceTile)


class _FrameworkDtype:
  """A dtype object of an array framework that NumPy cannot read."""


class _FrameworkArray:
  """An array whose dtype is a `_FrameworkDtype`."""

  shape = (4,)
  dtype = _FrameworkDtype()


class _OnDevice(np.ndarray):
  """A host array that stands for an array on the `_NumpyDevice` device."""


_REAL_ARRAY_BACKEND = sqnr_stats.array_backend


def _fake_array_backend(x: Any) -> str:
  """`sqnr_stats.array_backend`, with the fake arrays on `_NumpyDevice`."""
  if isinstance(x, (_OnDevice, _FrameworkArray)):
    return _NumpyDevice.NAME
  return _REAL_ARRAY_BACKEND(x)


class DeviceRunnerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # Each test gets its own compiled-kernel cache.
    self.enter_context(mock.patch.dict(sqnr_stats._COMPILED, clear=True))  # pylint: disable=protected-access
    # A runner sends a tile pass to its device only when an operand is an
    # array of the device backend.
    self.enter_context(
        mock.patch.object(
            sqnr_stats,
            "array_backend",
            autospec=True,
            side_effect=_fake_array_backend,
        )
    )

  def test_fake_contraction_energy_keeps_the_imaginary_part(self):
    c = np.array([[3.0 + 4.0j, 1.0j], [2.0, 0.0]], np.complex64)
    got = _NumpyDevice().contraction_energy("mk,kn->mn", c, c)
    want = np.einsum("mk,kn->mn", np.abs(c) ** 2, np.abs(c) ** 2)
    np.testing.assert_allclose(got, want, rtol=1e-12)

  def test_kernel_dtype_is_none_for_host_arrays_only(self):
    device = _NumpyDevice()
    runner = sqnr_stats.DeviceRunner(device)
    host = np.ones(4, np.float32)
    self.assertIsNone(runner.kernel_dtype(host, host.copy()))
    self.assertEqual(device.dtype_calls, [])
    self.assertEqual(runner.kernel_dtype(host, host.view(_OnDevice)), "float64")

  def test_kernel_dtype_passes_framework_dtypes_to_the_backend(self):
    device = _NumpyDevice(kernel_dtype="float32")
    runner = sqnr_stats.DeviceRunner(device)
    x = _FrameworkArray()
    self.assertEqual(runner.kernel_dtype(np.ones(4, np.float16), x), "float32")
    self.assertEqual(
        device.dtype_calls, [[np.dtype(np.float16), _FrameworkArray.dtype]]
    )

  def test_kernel_dtype_reads_the_dtype_of_a_tile_source(self):
    device = _NumpyDevice()
    runner = sqnr_stats.DeviceRunner(device)
    x = np.ones((2, 3), np.float32).view(_OnDevice)
    runner.kernel_dtype(sqnr_stats.swapped(x), [1, 2])
    self.assertEqual(
        device.dtype_calls, [[np.dtype(np.float32), np.asarray([1, 2]).dtype]]
    )

  def test_tile_methods_match_the_host_tile_functions(self):
    runner = sqnr_stats.DeviceRunner(_NumpyDevice())
    rng = np.random.default_rng(0)
    ref = rng.standard_normal((6, 5))
    ref[0, 0] = np.inf
    cand = ref + 1e-3 * rng.standard_normal(ref.shape)
    view = ref + 1e-2 * rng.standard_normal(ref.shape)
    oracle = ref + 1e-6
    sl = (slice(1, 5),)
    rc, cc = sqnr.as_real(ref[sl]), sqnr.as_real(cand[sl])
    xc, oc = sqnr.as_real(view[sl]), sqnr.as_real(oracle[sl])
    ref, cand, view, oracle = (
        a.view(_OnDevice) for a in (ref, cand, view, oracle)
    )
    dt = runner.kernel_dtype(ref, cand)
    assert dt is not None
    self.assertEqual(
        runner.scan_tile(dt, ref, cand, sl), sqnr_stats.scan_tile(rc, cc)
    )
    got, want = (
        runner.core_tile(dt, ref, cand, sl, 2),
        sqnr_stats.core_tile(rc, cc, 2),
    )
    assert got is not None and want is not None
    for name in ("max_abs_err", "sig", "err", "sum_ey", "cand_sq", "sum_cy"):
      self.assertAlmostEqual(
          getattr(got, name), getattr(want, name), places=12, msg=name
      )
    self.assertEqual(
        runner.view_max_tile(dt, ref, view, sl),
        sqnr_stats.view_max_tile(rc, xc),
    )
    mask = np.isfinite(rc)
    got_v1 = runner.v1_delta_tile(dt, ref, view, cand, sl, 1)
    assert got_v1 is not None
    np.testing.assert_allclose(
        got_v1, sqnr_stats.v1_delta_tile(rc, mask, xc, cc, 1), rtol=1e-12
    )
    ru = np.where(mask, np.ldexp(rc, -1), 0.0)
    xu = np.where(mask, np.ldexp(xc, -1), 0.0)
    for g, w in zip(
        runner.dc_delta_ref_tile(dt, ref, view, sl, 1),
        sqnr_stats.dc_delta_ref_tile(mask, ru, xu),
        strict=True,
    ):
      np.testing.assert_allclose(g, w, rtol=1e-12)
    self.assertEqual(
        runner.oracle_non_finite_tile(dt, ref, oracle, sl),
        sqnr_stats.oracle_non_finite_tile(rc, oc),
    )
    self.assertEqual(
        runner.oracle_max_tile(dt, oracle, sl), sqnr_stats.oracle_max_tile(oc)
    )
    got_bad, got_sums = runner.oracle_sums_tile(dt, oracle, ref, cand, sl, 2)
    want_bad, want_sums = sqnr_stats.oracle_sums_tile(oc, rc, cc, 2)
    self.assertEqual(got_bad, want_bad)
    assert got_sums is not None and want_sums is not None
    np.testing.assert_allclose(got_sums, want_sums, rtol=1e-12)

  def test_scan_tile_takes_a_host_array_in_a_mixed_leaf(self):
    # The untiled host operand is not an array of the backend, so its ops
    # must not read it. cand is the device operand.
    runner = sqnr_stats.DeviceRunner(_ArrayOnlyDevice())
    ref = np.asarray([1 + 2j, 3 - 1j, -2 + 0.5j, 0.25j])
    cand = ref + 1e-3
    sl = (slice(0, 4),)
    dt = runner.kernel_dtype(ref, cand.view(_OnDevice))
    assert dt is not None
    self.assertEqual(
        runner.scan_tile(dt, ref, cand.view(_OnDevice), sl),
        sqnr_stats.scan_tile(sqnr.as_real(ref), sqnr.as_real(cand)),
    )

  def test_run_tiles_keeps_tile_order_with_mixed_device_and_host_tiles(self):
    device = _NumpyDevice()
    runner = sqnr_stats.DeviceRunner(device)
    tiles = [(i, (slice(i, i + 1),)) for i in range(5)]

    def start(s_i: int, sl: tuple[slice, ...]) -> sqnr_stats.Pending | None:
      del sl  # Unused: the result is the tile index.
      if s_i % 2:
        return None
      return sqnr_stats.Pending(s_i, lambda res: ("device", res))

    def host(s_i: int, sl: tuple[slice, ...]) -> tuple[str, int]:
      del sl  # Unused: the result is the tile index.
      return ("host", s_i)

    with mock.patch.object(sqnr_stats, "FETCH_BATCH", 2):
      got = list(sqnr_stats.run_tiles(runner, tiles, start, host))
    self.assertEqual(
        got,
        [("device", 0), ("host", 1), ("device", 2), ("host", 3), ("device", 4)],
    )
    # Batches [0, 1], [2, 3] and [4] each fetch their one device tile.
    self.assertEqual(device.fetch_sizes, [1, 1, 1])

  def test_run_tiles_without_a_runner_uses_the_host(self):
    tiles = [(0, ()), (1, ())]
    start = mock.Mock()
    got = list(
        sqnr_stats.run_tiles(None, tiles, start, lambda s_i, sl: s_i * 10)
    )
    self.assertEqual(got, [0, 10])
    start.assert_not_called()


def _host_window_corr(
    ref: np.ndarray,
    cand: np.ndarray,
    sl: tuple[slice, ...] = (),
    precision: sqnr.PrecisionSpec | None = None,
) -> tuple[Any, int, list[Any], Any]:
  """Returns (runner inputs, shift, fmts, host result) of `_dc_tile_corr`.

  Args:
    ref: The reference shard.
    cand: The candidate shard.
    sl: The tile slices.
    precision: The precision spec of the leaf.
  """
  r = sqnr.as_real(ref)
  amax = float(np.max(np.abs(r[np.isfinite(r)]), initial=0.0))
  shift = int(np.frexp(max(amax, 1e-300))[1])
  ctx = sqnr._LeafContext(  # pylint: disable=protected-access
      pairs=[(ref, cand)],
      read=sqnr.default_read,
      disjoint_tiles=(),
      overlap_tiles=(),
      row_tiles=(),
      input_views=(),
      cand_dtype=cand.dtype,
      is_complex=np.iscomplexobj(ref),
      eps_sq=_EPS_SQ,
      full_n=ref.size,
      shift=shift,
      sig=1.0,
      err=0.0,
      n_finite=ref.size,
      max_abs_err=0.0,
      sqnr_db=0.0,
      threshold_db=0.0,
      precision=precision or sqnr.PrecisionSpec(),
  )
  fmts = sqnr._dc_formats(ctx)  # pylint: disable=protected-access
  y, c, vu, m, h = sqnr._dc_tile(ctx, 0, sl, fmts)  # pylint: disable=protected-access
  v_gate = np.where(m[..., None], vu + _B_GATE, 0.0)
  want = sqnr._dc_tile_corr(y, c, v_gate, m, h, _Z_COR, _EPS_SQ)  # pylint: disable=protected-access
  return (ref, cand, sl), shift, fmts, want


_EPS_SQ = float(np.finfo(np.float32).eps) ** 2
_B_GATE = 1e-9
_Z_COR = 5.0


# The float32 window sums give the correlation SNR of the float64 host path to
# this many dB. Near 150 dB (a gain error with float32 rounding), the float32
# residual sum limits it.
_CORR_DB_TOL = 0.01


class DcWindowCorrTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.dict(sqnr_stats._COMPILED, clear=True))  # pylint: disable=protected-access
    self.runner = sqnr_stats.DeviceRunner(_NumpyDevice(kernel_dtype="float32"))

  def assert_same_corr(self, got: Any, want: Any) -> None:
    if want.min_ac_db is None or math.isinf(want.min_ac_db):
      self.assertEqual(got.min_ac_db, want.min_ac_db)
    else:
      self.assertAlmostEqual(got.min_ac_db, want.min_ac_db, delta=_CORR_DB_TOL)
    self.assertEqual(got.worst.keys(), want.worst.keys())
    for name, w in want.worst.items():
      np.testing.assert_allclose(got.worst[name], w, atol=_CORR_DB_TOL)

  def _device(self, args: Any, shift: int, fmts: Any) -> Any:
    ref, cand, sl = args
    return self.runner.finish([
        self.runner.start_dc_window_corr(
            "float32", ref, cand, sl, shift, fmts, sqnr._DC_CORR_WINDOW  # pylint: disable=protected-access
        )
    ])[0]

  def test_tile_layout(self):
    self.assertEqual(sqnr_stats.dc_tile_layout(()), (1, 1, 1))
    self.assertEqual(sqnr_stats.dc_tile_layout((7,)), (1, 7, 1))
    self.assertEqual(sqnr_stats.dc_tile_layout((4, 3, 5)), (12, 5, 3))

  def test_window_transforms(self):
    self.assertEqual(sqnr_stats.dc_window_transforms(1, 1), [("centered", 1)])
    self.assertEqual(
        sqnr_stats.dc_window_transforms(1, 5), [("centered", 1), ("diff", 2)]
    )
    self.assertEqual(
        sqnr_stats.dc_window_transforms(3, 5),
        [
            ("centered", 1),
            ("diff", 2),
            ("centered", 1),
            ("diff", 2),
            ("plaquette", 4),
        ],
    )

  @parameterized.named_parameters(
      ("noise", (16, 2500), np.float32, 1e-3, ()),
      ("exact", (16, 2500), np.float32, 0.0, ()),
      ("3d_slice", (4, 8, 700), np.float32, 1e-3, (slice(1, 3),)),
      ("1d", (5000,), np.float32, 1e-3, ()),
      ("complex", (8, 1500), np.complex64, 1e-5, ()),
  )
  def test_sums_give_the_host_result(
      self,
      shape: tuple[int, ...],
      dtype: Any,
      eps: float,
      sl: tuple[slice, ...],
  ):
    rng = np.random.default_rng(7)
    ref = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
      ref = ref + 1j * rng.standard_normal(shape)
    ref = ref.astype(dtype)
    cand = (ref + eps * rng.standard_normal(shape)).astype(dtype)
    args, shift, fmts, want = _host_window_corr(ref, cand, sl)
    parts = self._device(args, shift, fmts)
    self.assertIsNotNone(parts)
    got = sqnr._dc_corr_from_sums(  # pylint: disable=protected-access
        parts, b_gate=_B_GATE, z_cor=_Z_COR, eps_sq=_EPS_SQ
    )
    self.assert_same_corr(got, want)

  def test_flat_candidate_gives_the_host_gaps(self):
    ref = np.random.default_rng(8).standard_normal((16, 2500))
    ref = ref.astype(np.float32)
    cand = np.full_like(ref, ref.mean())
    args, shift, fmts, want = _host_window_corr(ref, cand)
    self.assertNotEmpty(want.worst)
    got = sqnr._dc_corr_from_sums(  # pylint: disable=protected-access
        self._device(args, shift, fmts),
        b_gate=_B_GATE,
        z_cor=_Z_COR,
        eps_sq=_EPS_SQ,
    )
    self.assert_same_corr(got, want)

  def test_block_scaled_format(self):
    ref = np.random.default_rng(9).standard_normal((16, 2048))
    ref = ref.astype(np.float32)
    cand = (ref * np.float32(1 + 1e-2)).astype(np.float32)
    args, shift, fmts, want = _host_window_corr(
        ref, cand, precision=sqnr.PrecisionSpec(output_dtype="mxfp8_e4m3")
    )
    self.assertTrue(any(f[3] for f in fmts))
    got = sqnr._dc_corr_from_sums(  # pylint: disable=protected-access
        self._device(args, shift, fmts),
        b_gate=_B_GATE,
        z_cor=_Z_COR,
        eps_sq=_EPS_SQ,
    )
    self.assert_same_corr(got, want)

  def test_exact_error_with_rounded_differences_goes_to_the_host(self):
    # c / y is in [1/2, 2], so c - y is exact in float32, but the column
    # differences of e round away the AC error of an alternating column
    # offset. The kernel must send the tile to the host.
    rng = np.random.default_rng(13)
    ref = (
        0.95
        + 0.01 * rng.standard_normal((128, 1))
        + 0.01 * rng.standard_normal((1, 384))
        + 2.0**-19 * rng.standard_normal((128, 384))
    ).astype(np.float32)
    off = np.where(np.arange(384) % 2 == 0, 0.75, -0.375).astype(np.float32)
    args, shift, fmts, _ = _host_window_corr(
        ref, (ref + off).astype(np.float32)
    )
    self.assertIsNone(self._device(args, shift, fmts))

  def test_wide_range_tile_goes_to_the_host(self):
    ref = np.random.default_rng(10).standard_normal((16, 2500))
    ref = ref.astype(np.float32)
    ref[0, 0] = 1e30
    args, shift, fmts, _ = _host_window_corr(ref, ref + np.float32(1e-3))
    self.assertIsNone(self._device(args, shift, fmts))

  def test_supports(self):
    self.assertTrue(self.runner.supports(*sqnr_stats.DC_WINDOW_CORR_OPS))
    # A backend whose ops lack swapaxes.
    backend = types.SimpleNamespace(
        OPS=types.SimpleNamespace(concatenate=np.concatenate)
    )
    runner = sqnr_stats.DeviceRunner(cast(Any, backend))
    self.assertFalse(runner.supports(*sqnr_stats.DC_WINDOW_CORR_OPS))

  def test_same_layout_compiles_once(self):
    ref = np.random.default_rng(11).standard_normal((4, 8, 700))
    ref = ref.astype(np.float32)
    args, shift, fmts, _ = _host_window_corr(ref, ref + np.float32(1e-3))
    self._device(args, shift, fmts)
    keys = set(sqnr_stats._COMPILED)  # pylint: disable=protected-access
    self._device(args, shift, fmts)
    self.assertEqual(set(sqnr_stats._COMPILED), keys)  # pylint: disable=protected-access
    self._device((ref, ref, (slice(0, 2),)), shift, fmts)
    self.assertLen(sqnr_stats._COMPILED, len(keys) + 1)  # pylint: disable=protected-access


class DcDeviceAuditTest(absltest.TestCase):
  """The derived checks give the host report with the window sums on a device."""

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.dict(sqnr_stats._COMPILED, clear=True))  # pylint: disable=protected-access
    # The runner sends a pass to its device only for arrays of the backend.
    self.enter_context(
        mock.patch.object(
            sqnr_stats,
            "array_backend",
            autospec=True,
            side_effect=_fake_array_backend,
        )
    )
    rng = np.random.default_rng(12)
    # Three row tiles.
    ref = rng.standard_normal((1024, 384)).astype(np.float32)
    cand = (ref + 1e-3 * rng.standard_normal(ref.shape)).astype(np.float32)
    self.ref, self.cand = ref.view(_OnDevice), cand.view(_OnDevice)

  def _audit(self, min_tiles: int) -> tuple[dict[str, Any], int]:
    real = sqnr_stats.DeviceRunner.start_dc_window_corr
    with (
        mock.patch.object(
            sqnr,
            "_device_backend",
            autospec=True,
            return_value=_NumpyDevice(kernel_dtype="float32"),
        ),
        mock.patch.object(sqnr, "_DC_DEVICE_MIN_TILES", min_tiles),
        mock.patch.object(
            sqnr_stats.DeviceRunner,
            "start_dc_window_corr",
            autospec=True,
            side_effect=real,
        ) as spy,
    ):
      report = sqnr.audit_leaf([(self.ref, self.cand)])
    return report.to_dict(), spy.call_count

  def test_device_window_sums_give_the_host_report(self):
    want, host_calls = self._audit(min_tiles=1 << 30)
    got, device_calls = self._audit(min_tiles=1)
    self.assertEqual(host_calls, 0)
    self.assertEqual(device_calls, 3)
    self.assertIsNotNone(want["min_ac_snr_db"])
    self.assertAlmostEqual(
        got.pop("min_ac_snr_db"), want.pop("min_ac_snr_db"), places=3
    )
    self.assertEqual(got, want)

  def test_layout_with_few_tiles_takes_the_host_path(self):
    # The row tiles have 341, 341 and 342 rows, so two layouts. With a
    # minimum of 2 tiles, only the two tiles of the first layout go to the
    # device, and the kernel compiles once.
    want, _ = self._audit(min_tiles=1 << 30)
    got, device_calls = self._audit(min_tiles=2)
    self.assertEqual(device_calls, 2)
    compiled = [
        key
        for key in sqnr_stats._COMPILED  # pylint: disable=protected-access
        if key[1] is sqnr_stats.dc_window_corr_kernel
    ]
    self.assertLen(compiled, 1)
    self.assertAlmostEqual(
        got.pop("min_ac_snr_db"), want.pop("min_ac_snr_db"), places=3
    )
    self.assertEqual(got, want)
    _, device_calls = self._audit(min_tiles=3)
    self.assertEqual(device_calls, 0)

  def test_backend_without_the_ops_takes_the_host_path(self):
    want, _ = self._audit(min_tiles=1 << 30)
    with mock.patch.object(
        sqnr_stats.DeviceRunner, "supports", autospec=True, return_value=False
    ):
      got, device_calls = self._audit(min_tiles=1)
    self.assertEqual(device_calls, 0)
    self.assertEqual(got, want)


def _spatial_case(name: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
  """Returns (ref, cand, audit_leaf keywords) of a leaf of three row tiles."""
  rng = np.random.default_rng(13)
  ref = rng.standard_normal((1024, 384)).astype(np.float32)
  noise = 1e-3 * rng.standard_normal(ref.shape)
  kwargs: dict[str, Any] = {}
  match name:
    case "noise":
      pass
    case "spike":
      noise[100, 5] += 0.5
    case "small_spike":
      noise[200, 7] += 4e-3
    case "relu_zero_blocks":
      ref = np.maximum(ref, 0.0)
      noise[ref == 0.0] *= 0.1
      noise[3, :64] = 1e-3 - ref[3, :64]
    case "column_energy":
      x = rng.standard_normal((1024, 64)).astype(np.float32)
      w = rng.standard_normal((64, 384)) * np.logspace(0, 2, 384)
      ref = (x @ w.astype(np.float32)).astype(np.float32)
      noise = noise * np.abs(ref).mean(0)
    case "wide_column_energy":
      # The column means of y**2 span about 46 binades, more than
      # DC_SPATIAL_COLUMN_RANGE.
      x = rng.standard_normal((1024, 64)).astype(np.float32)
      w = rng.standard_normal((64, 384)) * np.logspace(0, 7, 384)
      ref = (x @ w.astype(np.float32)).astype(np.float32)
      noise = noise * np.abs(ref).mean(0)
    case "complex":
      ref = ref[:512] + 1j * rng.standard_normal((512, 384))
      ref = ref.astype(np.complex64)
      noise = noise[:512]
    case "3d":
      ref = ref.reshape(8, 128, 384)
      noise = noise.reshape(ref.shape)
    case "block_format":
      noise = 1e-2 * ref
      kwargs["precision"] = sqnr.PrecisionSpec(output_dtype="mxfp8_e4m3")
    case "wide_range":
      ref[0, 0] = 1e30
    case _:
      raise ValueError(f"Unknown case: {name!r}")
  return ref, (ref + noise).astype(ref.dtype), kwargs


def _assert_same_report(
    test: absltest.TestCase,
    *,
    got: Mapping[str, Any],
    want: Mapping[str, Any],
) -> None:
  """Checks that a report with float32 device sums is the host report."""
  # The float32 sums give the float64 host metrics to about 1e-6. The reasons
  # print them to two decimals, so the check compares their names.
  test.assertEqual(got.keys(), want.keys())
  for key, w in want.items():
    if key == "failed_reasons":
      test.assertEqual(
          [r.split(" ")[:2] for r in got[key]],
          [r.split(" ")[:2] for r in w],
      )
    elif isinstance(w, float) and math.isfinite(w):
      test.assertAlmostEqual(got[key], w, delta=1e-5 * max(1.0, abs(w)))
    else:
      test.assertEqual(got[key], w, key)


class DcSpatialDeviceTest(parameterized.TestCase):
  """The derived checks give the host report with the spatial sums on a device."""

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.dict(sqnr_stats._COMPILED, clear=True))  # pylint: disable=protected-access
    self.enter_context(
        mock.patch.object(
            sqnr_stats,
            "array_backend",
            autospec=True,
            side_effect=_fake_array_backend,
        )
    )

  def _audit(
      self,
      ref: np.ndarray,
      cand: np.ndarray,
      min_tiles: int,
      corr_min_tiles: int = 1,
      **kwargs: Any,
  ) -> tuple[dict[str, Any], int]:
    report, device_refs = self._audit_shards(
        [(ref, cand)], min_tiles, corr_min_tiles, **kwargs
    )
    return report, len(device_refs)

  def _audit_shards(
      self,
      shards: Sequence[tuple[np.ndarray, np.ndarray]],
      min_tiles: int,
      corr_min_tiles: int = 1,
      **kwargs: Any,
  ) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Returns (the report, the reference of each `start_dc_spatial` call)."""
    real = sqnr_stats.DeviceRunner.start_dc_spatial
    with (
        mock.patch.object(
            sqnr,
            "_device_backend",
            autospec=True,
            return_value=_NumpyDevice(kernel_dtype="float32"),
        ),
        mock.patch.object(sqnr, "_DC_DEVICE_MIN_TILES", corr_min_tiles),
        mock.patch.object(sqnr, "_DC_SPATIAL_DEVICE_MIN_TILES", min_tiles),
        mock.patch.object(
            sqnr_stats.DeviceRunner,
            "start_dc_spatial",
            autospec=True,
            side_effect=real,
        ) as spy,
    ):
      report = sqnr.audit_leaf(
          [(r.view(_OnDevice), c.view(_OnDevice)) for r, c in shards],
          **kwargs,
      )
    # The arguments are (runner, dtype, ref, cand, ...).
    return report.to_dict(), [call.args[2] for call in spy.call_args_list]

  def assert_same_report(self, got: Mapping[str, Any], want: Mapping[str, Any]):
    _assert_same_report(self, got=got, want=want)

  @parameterized.parameters(
      "noise",
      "spike",
      "small_spike",
      "relu_zero_blocks",
      "column_energy",
      "complex",
      "3d",
      "block_format",
      "wide_range",
  )
  def test_device_sums_give_the_host_report(self, name: str):
    ref, cand, kwargs = _spatial_case(name)
    want, host_calls = self._audit(ref, cand, min_tiles=1 << 30, **kwargs)
    got, device_calls = self._audit(ref, cand, min_tiles=1, **kwargs)
    self.assertEqual(host_calls, 0)
    self.assertLen(sqnr._row_tile_slices(ref.shape, 32), device_calls)  # pylint: disable=protected-access
    self.assert_same_report(got, want)

  def test_wide_range_tile_goes_to_the_host(self):
    ref, cand, _ = _spatial_case("wide_range")
    runner = sqnr_stats.DeviceRunner(_NumpyDevice(kernel_dtype="float32"))
    params = sqnr_stats.dc_spatial_params(
        a=1.0, b=1e-9, c=0.0, c_col=0.0, shift=0, b_res=1e-9, z_blk=4.0
    )
    pending, state = runner.start_dc_spatial(
        "float32",
        ref,
        cand,
        (slice(0, 2),),
        0,
        params,
        [(23, -125, 127, 0)],
        block=32,
        safety=2.0,
        top=16,
    )
    self.assertIsNone(state)
    self.assertIsNone(runner.finish([pending])[0])

  def test_non_finite_column_variance_sends_the_tile_to_the_host(self):
    # C of the column check overflows the column variance, while the variance
    # of the block and spike checks (C = 0) stays finite. The whole tile must
    # go to the host, not only its column sums.
    ref, cand, _ = _spatial_case("noise")
    runner = sqnr_stats.DeviceRunner(_NumpyDevice(kernel_dtype="float32"))
    params = sqnr_stats.dc_spatial_params(
        a=1.0, b=1e-9, c=0.0, c_col=3e38, shift=0, b_res=1e-9, z_blk=4.0
    )
    length = ref.shape[1]
    pending, state = runner.start_dc_spatial(
        "float32",
        ref,
        cand,
        (slice(0, 2),),
        0,
        params,
        [(23, -125, 127, 0)],
        block=32,
        safety=2.0,
        top=16,
        col=np.ones(length),
        state=np.zeros(sqnr_stats.dc_column_state_size(length, 1)),
    )
    self.assertIsNotNone(state)
    self.assertIsNone(runner.finish([pending])[0])

  def test_needs_the_device_window_sums(self):
    ref, cand, _ = _spatial_case("noise")
    _, device_calls = self._audit(ref, cand, 1, corr_min_tiles=1 << 30)
    self.assertEqual(device_calls, 0)

  def test_layout_with_few_tiles_takes_the_host_path(self):
    # The row tiles have 341, 341 and 342 rows, so two layouts. With a
    # minimum of 2 tiles, only the two tiles of the first layout go to the
    # device, and the spatial kernel compiles once.
    ref, cand, _ = _spatial_case("noise")
    want, _ = self._audit(ref, cand, min_tiles=1 << 30)
    got, device_calls = self._audit(ref, cand, min_tiles=2)
    self.assertEqual(device_calls, 2)
    compiled = [
        key
        for key in sqnr_stats._COMPILED  # pylint: disable=protected-access
        if key[1] is sqnr_stats.dc_spatial_kernel
    ]
    self.assertLen(compiled, 1)
    self.assert_same_report(got, want)
    _, device_calls = self._audit(ref, cand, min_tiles=3)
    self.assertEqual(device_calls, 0)

  def test_minimum_is_the_larger_of_the_two_minimums(self):
    # The window sums need 2 tiles of a layout, so the spatial sums do too,
    # although their own minimum is 1.
    ref, cand, _ = _spatial_case("noise")
    _, device_calls = self._audit(ref, cand, min_tiles=1, corr_min_tiles=2)
    self.assertEqual(device_calls, 2)

  def test_shard_with_wide_column_energies_takes_the_host_path(self):
    # The column energies of the second shard span more than
    # DC_SPATIAL_COLUMN_RANGE binades, so its tiles go to the host. The
    # first shard (about 13 binades) stays on the device.
    ref, cand, _ = _spatial_case("column_energy")
    wide_ref, wide_cand, _ = _spatial_case("wide_column_energy")
    shards = [(ref, cand), (wide_ref, wide_cand)]
    want, host_refs = self._audit_shards(shards, min_tiles=1 << 30)
    got, device_refs = self._audit_shards(shards, min_tiles=1)
    self.assertEmpty(host_refs)
    self.assertLen(device_refs, len(sqnr._row_tile_slices(ref.shape, 32)))  # pylint: disable=protected-access
    self.assertTrue(all(np.shares_memory(r, ref) for r in device_refs))
    self.assert_same_report(got, want)

  def test_all_zero_tile_stays_on_the_device(self):
    # Zero rows, as from padding or a dead ReLU, fill the first row tile.
    ref, cand, _ = _spatial_case("noise")
    ref[:341] = 0.0
    cand[:341] = 0.0
    want, _ = self._audit(ref, cand, min_tiles=1 << 30)
    real = sqnr._dc_from_spatial_sums  # pylint: disable=protected-access
    with mock.patch.object(
        sqnr, "_dc_from_spatial_sums", autospec=True, side_effect=real
    ) as spy:
      got, device_calls = self._audit(ref, cand, min_tiles=1)
    self.assertEqual(device_calls, 3)
    # Each tile whose sums come back from the device.
    self.assertEqual(spy.call_count, 3)
    self.assert_same_report(got, want)

  def test_backend_without_the_ops_takes_the_host_path(self):
    ref, cand, _ = _spatial_case("noise")
    want, _ = self._audit(ref, cand, 1 << 30, corr_min_tiles=1 << 30)
    with mock.patch.object(
        sqnr_stats.DeviceRunner, "supports", autospec=True, return_value=False
    ):
      got, device_calls = self._audit(ref, cand, min_tiles=1)
    self.assertEqual(device_calls, 0)
    self.assertEqual(got, want)

  def test_same_layout_compiles_once(self):
    ref, cand, _ = _spatial_case("noise")
    self._audit(ref, cand, min_tiles=1)
    keys = set(sqnr_stats._COMPILED)  # pylint: disable=protected-access
    # A new noise draw of the same scale keeps the fit, so the same kernels.
    self._audit(ref, (ref + 1.5 * (cand - ref)).astype(ref.dtype), min_tiles=1)
    self.assertEqual(set(sqnr_stats._COMPILED), keys)  # pylint: disable=protected-access


class DcFitDeviceTest(parameterized.TestCase):
  """The energy fit gives the host fit with its binned sums on a device."""

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.dict(sqnr_stats._COMPILED, clear=True))  # pylint: disable=protected-access
    self.enter_context(
        mock.patch.object(
            sqnr_stats,
            "array_backend",
            autospec=True,
            side_effect=_fake_array_backend,
        )
    )
    self._real_fit = sqnr._dc_fit_energy  # pylint: disable=protected-access
    self._fits: list[tuple[float, float, float]] = []

  def _record_fit(self, *args: Any) -> tuple[float, float, float]:
    """Calls the real `_dc_fit_energy` and keeps its fit."""
    fit = self._real_fit(*args)
    self._fits.append(fit)
    return fit

  def _audit(
      self, ref: np.ndarray, cand: np.ndarray, *, min_tiles: int, **kwargs: Any
  ) -> tuple[dict[str, Any], list[tuple[float, float, float]], int]:
    """Returns (the report, the fits of `_dc_fit_energy`, device tile calls)."""
    self._fits = []
    with (
        mock.patch.object(
            sqnr,
            "_device_backend",
            autospec=True,
            return_value=_NumpyDevice(kernel_dtype="float32"),
        ),
        # The other passes of the derived checks stay on the host in both
        # runs, so the fit is the only difference.
        mock.patch.object(sqnr, "_DC_DEVICE_MIN_TILES", 1 << 30),
        mock.patch.object(sqnr, "_DC_SPATIAL_DEVICE_MIN_TILES", 1 << 30),
        mock.patch.object(sqnr, "_DC_FIT_DEVICE_MIN_TILES", min_tiles),
        mock.patch.object(
            sqnr, "_dc_fit_energy", autospec=True, side_effect=self._record_fit
        ),
        mock.patch.object(
            sqnr_stats.DeviceRunner,
            "start_dc_fit_energy",
            autospec=True,
            side_effect=sqnr_stats.DeviceRunner.start_dc_fit_energy,
        ) as spy,
    ):
      report = sqnr.audit_leaf(
          [(ref.view(_OnDevice), cand.view(_OnDevice))], **kwargs
      )
    return report.to_dict(), self._fits, spy.call_count

  def assert_same_fits(
      self,
      *,
      got: Sequence[tuple[float, float, float]],
      want: Sequence[tuple[float, float, float]],
  ) -> None:
    self.assertLen(got, len(want))
    # The bin sums agree to about 1e-7, the float32 rounding of the values.
    # When C is small, the fit of C can be 100 times more sensitive.
    np.testing.assert_allclose(
        np.array(got).reshape(-1, 3), np.array(want).reshape(-1, 3), rtol=1e-4
    )

  @parameterized.named_parameters(
      dict(testcase_name="noise", name="noise", on_device=True),
      dict(testcase_name="spike", name="spike", on_device=True),
      dict(testcase_name="small_spike", name="small_spike", on_device=True),
      dict(
          testcase_name="relu_zero_blocks",
          name="relu_zero_blocks",
          on_device=True,
      ),
      dict(testcase_name="column_energy", name="column_energy", on_device=True),
      dict(testcase_name="complex", name="complex", on_device=True),
      dict(testcase_name="3d", name="3d", on_device=True),
      dict(testcase_name="block_format", name="block_format", on_device=True),
      # The column energies span more than the range of the kernel.
      dict(testcase_name="wide_range", name="wide_range", on_device=False),
  )
  def test_device_sums_give_the_host_fit(self, name: str, on_device: bool):
    ref, cand, kwargs = _spatial_case(name)
    want, want_fits, host_calls = self._audit(
        ref, cand, min_tiles=1 << 30, **kwargs
    )
    got, got_fits, device_calls = self._audit(ref, cand, min_tiles=1, **kwargs)
    self.assertEqual(host_calls, 0)
    tiles = sqnr._row_tile_slices(ref.shape, 32)  # pylint: disable=protected-access
    self.assertEqual(device_calls, len(tiles) if on_device else 0)
    self.assert_same_fits(got=got_fits, want=want_fits)
    _assert_same_report(self, got=got, want=want)

  def test_column_energy_case_fits_an_energy_term(self):
    ref, cand, kwargs = _spatial_case("column_energy")
    _, fits, _ = self._audit(ref, cand, min_tiles=1, **kwargs)
    self.assertLen(fits, 1)
    _, _, c_fit = fits[0]
    self.assertGreater(c_fit, 0.0)

  def test_tile_outside_the_range_goes_to_the_host(self):
    ref, cand, _ = _spatial_case("wide_range")
    runner = sqnr_stats.DeviceRunner(_NumpyDevice(kernel_dtype="float32"))
    state = np.zeros(sqnr_stats.dc_fit_state_size())
    pending, new_state = runner.start_dc_fit_energy(
        "float32",
        ref,
        cand,
        (slice(0, 2),),
        [(23, -125, 127, 0)],
        params=sqnr_stats.dc_fit_energy_params(shift=0, kh_top=1),
        col=np.ones(ref.shape[1]),
        state=state,
    )
    self.assertTrue(runner.finish([pending])[0])
    np.testing.assert_array_equal(new_state, state)

  def test_bins_outside_the_window_go_to_the_host(self):
    ref, cand, _ = _spatial_case("noise")
    runner = sqnr_stats.DeviceRunner(_NumpyDevice(kernel_dtype="float32"))
    sl = (slice(0, 2),)
    fmts = [(23, -125, 127, 0)]
    col = np.ones(ref.shape[1])
    empty = np.zeros(sqnr_stats.dc_fit_state_size())
    # A prescale far above the values puts every v below the window.
    low, _ = runner.start_dc_fit_energy(
        "float32",
        ref,
        cand,
        sl,
        fmts,
        params=sqnr_stats.dc_fit_energy_params(shift=200, kh_top=1),
        col=col,
        state=empty,
    )
    params = sqnr_stats.dc_fit_energy_params(shift=3, kh_top=1)
    ok, state = runner.start_dc_fit_energy(
        "float32", ref, cand, sl, fmts, params=params, col=col, state=empty
    )
    self.assertEqual(runner.finish([low, ok]), [True, False])
    bins = sqnr_stats.dc_fit_bins(state, params)
    self.assertNotEmpty(bins.kv)
    self.assertTrue(np.all(bins.kv <= 0))
    self.assertTrue(np.all(bins.has_h))
    # Every finite element with v > 0 is in one bin.
    self.assertEqual(np.sum(bins.sums[0]), np.count_nonzero(ref[sl]))

  def test_h_one_binade_below_the_window_goes_to_the_host(self):
    ref, cand, _ = _spatial_case("noise")
    runner = sqnr_stats.DeviceRunner(_NumpyDevice(kernel_dtype="float32"))
    sl = (slice(0, 2),)
    fmts = [(23, -125, 127, 0)]
    col = np.ones(ref.shape[1])
    empty = np.zeros(sqnr_stats.dc_fit_state_size())
    params = sqnr_stats.dc_fit_energy_params(shift=3, kh_top=1)
    pending, state = runner.start_dc_fit_energy(
        "float32", ref, cand, sl, fmts, params=params, col=col, state=empty
    )
    self.assertEqual(runner.finish([pending]), [False])
    bins = sqnr_stats.dc_fit_bins(state, params)
    kh_min = int(np.min(bins.kh[bins.has_h]))
    # The window starts at kh_min + 1. Bin 0 of h holds only h = 0, so the
    # elements with the smallest h have no bin, and the tile goes to the host.
    below = sqnr_stats.dc_fit_energy_params(
        shift=3, kh_top=kh_min + sqnr_stats.DC_FIT_H_BINS - 1
    )
    pending, new_state = runner.start_dc_fit_energy(
        "float32", ref, cand, sl, fmts, params=below, col=col, state=empty
    )
    self.assertEqual(runner.finish([pending]), [True])
    np.testing.assert_array_equal(new_state, empty)

  def test_layout_with_few_tiles_takes_the_host_path(self):
    # The row tiles have 341, 341 and 342 rows, so two layouts. With a
    # minimum of 2 tiles, only the two tiles of the first layout go to the
    # device, and the fit kernel compiles once.
    ref, cand, kwargs = _spatial_case("column_energy")
    _, want_fits, _ = self._audit(ref, cand, min_tiles=1 << 30, **kwargs)
    _, got_fits, device_calls = self._audit(ref, cand, min_tiles=2, **kwargs)
    self.assertEqual(device_calls, 2)
    compiled = [
        key
        for key in sqnr_stats._COMPILED  # pylint: disable=protected-access
        if key[1] is sqnr_stats.dc_fit_energy_kernel
    ]
    self.assertLen(compiled, 1)
    self.assert_same_fits(got=got_fits, want=want_fits)
    _, _, device_calls = self._audit(ref, cand, min_tiles=3, **kwargs)
    self.assertEqual(device_calls, 0)

  def test_input_energy_fit_takes_the_host_path(self):
    # The fit kernel takes h only from the column means, so a leaf with
    # input_energy computes its fit sums on the host, with the same report.
    ref, cand, kwargs = _spatial_case("column_energy")
    energy = (4.0 * np.square(ref.astype(np.float64)) + 1.0).astype(np.float32)
    kwargs["input_energy"] = [energy.view(_OnDevice)]
    want, want_fits, _ = self._audit(ref, cand, min_tiles=1 << 30, **kwargs)
    got, got_fits, device_calls = self._audit(ref, cand, min_tiles=1, **kwargs)
    self.assertEqual(device_calls, 0)
    self.assertLen(got_fits, 1)
    self.assertEqual(got_fits, want_fits)
    self.assertEqual(got, want)

  def test_backend_without_the_ops_takes_the_host_path(self):
    ref, cand, _ = _spatial_case("column_energy")
    want, _, _ = self._audit(ref, cand, min_tiles=1 << 30)
    with mock.patch.object(
        sqnr_stats.DeviceRunner, "supports", autospec=True, return_value=False
    ):
      got, _, device_calls = self._audit(ref, cand, min_tiles=1)
    self.assertEqual(device_calls, 0)
    self.assertEqual(got, want)

  def test_same_layout_compiles_once(self):
    ref, cand, _ = _spatial_case("column_energy")
    self._audit(ref, cand, min_tiles=1)
    keys = set(sqnr_stats._COMPILED)  # pylint: disable=protected-access
    self._audit(ref, (ref + 1.5 * (cand - ref)).astype(ref.dtype), min_tiles=1)
    self.assertEqual(set(sqnr_stats._COMPILED), keys)  # pylint: disable=protected-access

  @parameterized.parameters("float32", "float64")
  def test_numpy_segment_sum(self, dtype: str):
    x = np.arange(12, dtype=dtype).reshape(6, 2)
    ids = np.array([2, 0, 2, 3, 0, 2])
    got = sqnr_stats.NUMPY_OPS.segment_sum(x, ids, 5)
    want = np.zeros((5, 2), dtype)
    np.add.at(want, ids, x)
    self.assertEqual(got.dtype, np.dtype(dtype))
    np.testing.assert_array_equal(got, want)


if __name__ == "__main__":
  absltest.main()
