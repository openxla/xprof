"""Tests for the JAX backend of the SQNR tile stats (`sqnr_stats_jax`)."""

import ast
import builtins
import importlib.util
import inspect
import math
import sys
import types
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import ml_dtypes
import numpy as np

from xprof.xparity import sqnr
from xprof.xparity import sqnr_stats
from xprof.xparity import sqnr_stats_jax

# Four CPU devices for the sharded cases. This must run before JAX starts a
# backend.
jax.config.update("jax_num_cpu_devices", 4)

_ALLOWED_JAX_BACKEND_IMPORTS = frozenset({
    "collections",
    "contextlib",
    "functools",
    "sys",
    "time",
    "typing",
    "jax",
    "ml_dtypes",
    "numpy",
})
_TOP_PACKAGE = sqnr_stats.__name__.split(".")[0]
# Metrics of the device kernels (float32 partials) agree with the NumPy path
# (float64) to this relative tolerance.
_RTOL = 1e-5

_CONFIGS = types.MappingProxyType({
    "derived": sqnr.SqnrConfig(),
    "derived_report": sqnr.SqnrConfig(strict=False),
    "six_gate_v1": sqnr.SqnrConfig.six_gate_v1(),
    "six_gate_v1_scaled": sqnr.SqnrConfig.six_gate_v1_scaled(),
})


def _rng(seed: int = 0) -> np.random.Generator:
  return np.random.default_rng(seed)


def _noisy(
    shape: tuple[int, ...], dtype: Any, eps: float = 1e-3, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
  rng = _rng(seed)
  ref = rng.standard_normal(shape).astype(np.float32)
  cand = ref + eps * rng.standard_normal(shape).astype(np.float32)
  return ref.astype(dtype), cand.astype(dtype)


def _device(x: Any) -> Any:
  """Returns x on the default JAX device, with its dtype."""
  if x is None:
    return None
  with jax.enable_x64(True):
    return jax.device_put(np.asarray(x))


def _close(a: Any, b: Any) -> bool:
  if isinstance(a, float) and isinstance(b, float):
    if math.isnan(a) or math.isinf(a) or math.isnan(b) or math.isinf(b):
      return a == b or (math.isnan(a) and math.isnan(b))
    return math.isclose(a, b, rel_tol=_RTOL, abs_tol=_RTOL)
  return a == b


def _diffs(
    want: sqnr.SqnrLeafReport, got: sqnr.SqnrLeafReport
) -> dict[str, tuple[Any, Any]]:
  w, g = want.to_dict(), got.to_dict()
  return {k: (w[k], g[k]) for k in w if not _close(w[k], g[k])}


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


def _mesh() -> Mesh:
  return Mesh(np.array(jax.devices("cpu")[:4]).reshape(2, 2), ("a", "b"))


class ModuleTest(absltest.TestCase):

  def test_imports_only_stdlib_numpy_ml_dtypes_and_jax(self):
    imported = set()
    for node in ast.walk(ast.parse(inspect.getsource(sqnr_stats_jax))):
      if isinstance(node, ast.Import):
        imported.update(a.name.split(".")[0] for a in node.names)
      elif isinstance(node, ast.ImportFrom):
        imported.add((node.module or "").split(".")[0])
    imported.discard(_TOP_PACKAGE)
    self.assertContainsSubset(imported, _ALLOWED_JAX_BACKEND_IMPORTS)

  def test_inline_module_name_matches_the_dispatch_table(self):
    self.assertEqual(
        sqnr_stats_jax.INLINE_JAX_BACKEND_MODULE,
        sqnr_stats.BACKEND_MODULES[sqnr_stats.BACKEND_JAX][1],
    )

  def test_jax_arrays_load_this_backend(self):
    self.assertIs(
        sqnr_stats.load_backend(sqnr_stats.BACKEND_JAX), sqnr_stats_jax
    )
    self.assertEqual(
        sqnr_stats.array_backend(jnp.ones(2)), sqnr_stats.BACKEND_JAX
    )

  def test_ops_follow_the_protocol(self):
    protocol_names = {
        name for name in vars(sqnr_stats.ArrayOps) if not name.startswith("_")
    }
    self.assertContainsSubset(protocol_names, set(dir(sqnr_stats_jax.OPS)))


class ComputeDtypeTest(parameterized.TestCase):

  @parameterized.parameters(
      ("float32", "float32"),
      ("bfloat16", "float32"),
      ("float8_e4m3fn", "float32"),
      ("int16", "float32"),
      ("complex64", "float32"),
      ("float64", "float64"),
      ("int32", "float64"),
      ("float6_e2m3fn", None),
  )
  def test_cpu(self, dtype: str, want: str | None):
    got = sqnr_stats_jax.compute_dtype([np.dtype(dtype)], jnp.ones(1))
    self.assertEqual(got, want)


class ParityTest(parameterized.TestCase):
  """The JAX backend gives the verdicts and metrics of the NumPy path."""

  def _check(
      self,
      ref: Any,
      cand: Any,
      views: tuple[Any, ...] = (),
      oracle: Any = None,
  ) -> None:
    for name, config in _CONFIGS.items():
      with self.subTest(name):
        kwargs: dict[str, Any] = {}
        if oracle is not None:
          kwargs["oracle_pairs"] = [oracle]
        want = sqnr.audit_leaf(
            [(ref, cand)],
            config=config,
            input_views=[[v] for v in views],
            **kwargs,
        )
        if oracle is not None:
          kwargs["oracle_pairs"] = [_device(oracle)]
        got = sqnr.audit_leaf(
            [(_device(ref), _device(cand))],
            config=config,
            input_views=[[_device(v)] for v in views],
            **kwargs,
        )
        self.assertEqual(got.passed, want.passed)
        self.assertEqual(got.status, want.status)
        self.assertEqual(_diffs(want, got), {})

  @parameterized.parameters(
      "float32",
      "bfloat16",
      "float16",
      "float8_e4m3fn",
      "float64",
      "float6_e2m3fn",
  )
  def test_dtypes(self, dtype: str):
    self._check(*_noisy((64, 96), np.dtype(dtype), eps=3e-2))

  def test_many_tiles_with_input_views(self):
    ref, cand = _noisy((1024, 384), np.float32)
    view = _rng(1).standard_normal(ref.shape).astype(np.float32)
    self._check(ref, cand, views=(view, ref + np.float32(1e-4)))

  def test_host_reference_with_a_candidate_on_another_device(self):
    # The tiles go to the device of the candidate. The parameters and the
    # column means of the spatial kernel must go there too.
    ref, cand = _noisy((512, 384), np.float32, seed=3)
    want = sqnr.audit_leaf([(ref, cand)])
    other = jax.devices("cpu")[1]
    on_other = jax.device_put(cand, other)
    real_put = sqnr_stats.DeviceRunner.put
    placed = []

    def spy(runner: Any, *args: Any) -> Any:
      out = real_put(runner, *args)
      placed.append(out.devices())
      return out

    with (
        mock.patch.object(sqnr, "_DC_DEVICE_MIN_TILES", 1),
        mock.patch.object(sqnr, "_DC_SPATIAL_DEVICE_MIN_TILES", 1),
        mock.patch.object(
            sqnr_stats.DeviceRunner, "put", autospec=True, side_effect=spy
        ),
    ):
      got = sqnr.audit_leaf([(ref, on_other)])
    self.assertNotEmpty(placed)
    self.assertEqual(placed, [{other}] * len(placed))
    self.assertEqual(got.passed, want.passed)
    self.assertEqual(got.status, want.status)
    self.assertEqual(_diffs(want, got), {})

  @parameterized.parameters("float32", "bfloat16")
  def test_many_tiles_with_device_window_sums(self, dtype: str):
    # Two row tiles.
    ref, cand = _noisy((512, 384), np.dtype(dtype), seed=3)
    with (
        mock.patch.object(sqnr, "_DC_DEVICE_MIN_TILES", 1),
        mock.patch.object(sqnr, "_DC_SPATIAL_DEVICE_MIN_TILES", 1),
        mock.patch.object(sqnr, "_DC_FIT_DEVICE_MIN_TILES", 1),
    ):
      self._check(ref, cand)
      self._check(ref, np.full_like(ref, ref.mean()))

  @parameterized.parameters(0, 1, 2, 3)
  def test_exact_gain_error_gives_the_host_ac_snr(self, seed: int):
    # Two values 1 +- 6 ulp, and an error of 2 ulp with the same sign: the
    # error is exactly 1/3 of the AC, so the host residual is 0 and the
    # report has no AC SNR. The float32 window sums must not make a value
    # from the rounding of the mean correction.
    signs = _rng(seed).choice(np.array([-1.0, 1.0], np.float32), (128, 128))
    ulp = np.float32(2.0**-23)
    ref = (np.float32(1.0) + 6 * ulp * signs).astype(np.float32)
    cand = (ref + 2 * ulp * signs).astype(np.float32)
    self.assertIsNone(sqnr.audit_leaf([(ref, cand)]).min_ac_snr_db)
    with mock.patch.object(sqnr, "_DC_DEVICE_MIN_TILES", 1):
      self._check(ref, cand)

  @parameterized.named_parameters(
      ("dc", "dc"),
      ("per_row", "per_row"),
      ("moderate", "moderate"),
      ("column_offsets", "column_offsets"),
  )
  def test_large_offset_candidate_gives_the_host_report(self, kind: str):
    # A float32 reference and a candidate with an offset: the float32 c - y
    # of the kernel rounds at the scale of the offset and drops the AC error,
    # so such a tile must take the host path. "moderate" is an O(1) reference
    # with an offset of 3, where the lost remainder is small next to syy but
    # holds all of the error.
    rng = _rng(5)
    if kind == "column_offsets":
      # c / y is in [1/2, 2], so c - y is exact, but the column differences of
      # e round away the AC error in float32.
      ref = (
          0.95
          + 0.01 * rng.standard_normal((512, 1))
          + 0.01 * rng.standard_normal((1, 384))
          + 2.0**-19 * rng.standard_normal((512, 384))
      ).astype(np.float32)
      off = np.where(np.arange(384) % 2 == 0, 0.75, -0.375)
      off = off.astype(np.float32)[None, :]
    elif kind == "moderate":
      signs = rng.choice(np.array([-1.0, 1.0]), (512, 384))
      ref = 0.95 * signs + 0.04 * rng.uniform(-1.0, 1.0, (512, 384))
      ref = ref.astype(np.float32)
      off = np.full((512, 1), 3.0, np.float32)
    else:
      ref = (1e-4 * rng.standard_normal((512, 384))).astype(np.float32)
      off = np.full((512, 1), 1.5, np.float32)
      if kind == "per_row":
        off[1::2] = -1.5
    cand = (off + ref).astype(np.float32)
    want = sqnr.audit_leaf([(ref, cand)])
    with mock.patch.object(sqnr, "_DC_DEVICE_MIN_TILES", 1):
      got = sqnr.audit_leaf([(_device(ref), _device(cand))])
    # This test covers the window correlation. The leaf-level centered SNR
    # comes from another pass and is not compared here.
    self.assertEqual(got.passed, want.passed)
    self.assertEqual(got.failed_reasons, want.failed_reasons)
    self.assertIsNotNone(want.min_ac_snr_db)
    self.assertIsNotNone(got.min_ac_snr_db)
    np.testing.assert_allclose(
        got.min_ac_snr_db, want.min_ac_snr_db, rtol=_RTOL, atol=_RTOL
    )

  def test_one_two_ulp_error_on_a_one_ulp_grid_gives_the_host_report(self):
    # A bf16 grid output with absolute noise (B > 0) and one honest 1-ulp
    # error moved to 2 ulp. The device spike kernel must count each ulp once,
    # as the host does, so both give the same isolated_error_p and verdict.
    rng = _rng(121)
    shape = (512, 512)
    exact = rng.standard_normal(shape) * np.exp2(rng.integers(-6, 6, shape))
    ref = exact.astype(ml_dtypes.bfloat16).astype(np.float32)
    cand = exact + 0.5 * 2.0**-13 * rng.standard_normal(shape)
    cand = cand.astype(ml_dtypes.bfloat16).astype(np.float32)
    with np.errstate(divide="ignore"):
      u = np.exp2(np.floor(np.log2(np.abs(ref))) - 7)
    one = np.flatnonzero((ref != 0.0) & (np.abs(cand - ref) == u))
    i = int(rng.choice(one))
    cand.flat[i] = ref.flat[i] + 2.0 * (cand.flat[i] - ref.flat[i])
    with (
        mock.patch.object(sqnr, "_DC_DEVICE_MIN_TILES", 1),
        mock.patch.object(sqnr, "_DC_SPATIAL_DEVICE_MIN_TILES", 1),
    ):
      self._check(ref, cand)

  def test_host_values_read_like_numpy(self):
    ((box, local),) = sqnr_stats_jax.unique_shards([1.0, 2.0])
    self.assertEqual(box, ((0, 2),))
    self.assertIsInstance(local, np.ndarray)
    np.testing.assert_array_equal(local, [1.0, 2.0])
    np.testing.assert_array_equal(
        sqnr_stats_jax.read([[1.0, 2.0], [3.0, 4.0]], (slice(1, 2),)),
        [[3.0, 4.0]],
    )

  def test_host_list_with_a_jax_array(self):
    want = sqnr.audit_leaf([([1.0, 2.0, 3.0], np.array([1.0, 2.0, 3.0]))])
    got = sqnr.audit_leaf([([1.0, 2.0, 3.0], jnp.array([1.0, 2.0, 3.0]))])
    self.assertEqual(_diffs(want, got), {})

  def test_square_view_adds_its_transpose(self):
    ref, cand = _noisy((256, 256), np.float32)
    self._check(ref, cand, views=(ref.T + np.float32(1e-5),))

  def test_oracle_with_non_finite_values(self):
    ref, cand = _noisy((256, 128), np.float32)
    oracle = ref + np.float32(1e-6)
    ref[3, 4] = cand[3, 4] = oracle[3, 4] = np.nan
    ref[5, 6] = cand[5, 6] = oracle[5, 6] = np.inf
    self._check(ref, cand, oracle=oracle)
    oracle[3, 4] = 0.0
    self._check(ref, cand, oracle=oracle)

  def test_non_finite_mismatch(self):
    ref, cand = _noisy((64, 64), np.float32)
    cand[0, 0] = np.nan
    self._check(ref, cand)

  def test_complex(self):
    rng = _rng(2)
    ref = (
        rng.standard_normal((128, 64)) + 1j * rng.standard_normal((128, 64))
    ).astype(np.complex64)
    cand = (ref + 1e-3 * rng.standard_normal(ref.shape)).astype(np.complex64)
    self._check(ref, cand)

  def test_zero_reference_and_exact(self):
    zero = np.zeros((32, 32), np.float32)
    self._check(zero, zero + np.float32(1e-9))
    ref, _ = _noisy((32, 32), np.float32)
    self._check(ref, ref.copy())

  def test_subnormal_values(self):
    # XLA on CPU flushes float32 subnormals, so the kernels read bits.
    sub = (_rng(3).standard_normal((64, 64)) * 1e-41).astype(np.float32)
    self._check(sub, (sub * np.float32(1 + 1e-3)).astype(np.float32))
    ref, _ = _noisy((64, 128), np.float32)
    ref[:, :64] = sub
    self._check(ref, ref + np.float32(1e-3) * np.abs(ref))

  def test_ranks_and_integers(self):
    self._check(np.float32(1.5), np.float32(1.5001))
    self._check(*_noisy((1000,), np.float32))
    self._check(*_noisy((8, 130, 70), np.float32))
    ints = _rng(4).integers(-100, 100, (64, 64)).astype(np.int32)
    self._check(ints, ints.copy())
    self._check(ints, ints + 1)

  def test_low_sqnr_fails(self):
    self._check(*_noisy((256, 128), np.float32, eps=0.5))

  def test_bfloat16_near_zero_reference_reason_text(self):
    # A bfloat16 reference of values below its subnormal range is almost all
    # zero. Its centered SNR is near 0 dB, and the device and host sums can
    # give it opposite signs. The reason must print 0.00 on both paths.
    rng = _rng(2)
    ref = (rng.standard_normal((512, 384)) * 1e-41).astype(np.float32)
    cand = ref * (1.0 + 1e-2 * rng.standard_normal(ref.shape)).astype(
        np.float32
    )
    ref, cand = ref.astype(ml_dtypes.bfloat16), cand.astype(ml_dtypes.bfloat16)
    want = sqnr.audit_leaf([(ref, cand)], config=sqnr.SqnrConfig.six_gate_v1())
    got = sqnr.audit_leaf(
        [(jnp.asarray(ref), jnp.asarray(cand))],
        config=sqnr.SqnrConfig.six_gate_v1(),
    )
    self.assertEqual(got.failed_reasons, want.failed_reasons)
    self.assertNotEmpty(want.failed_reasons)
    for reason in want.failed_reasons:
      self.assertNotIn("-0.00", reason)
    self._check(ref, cand)

  def test_batched_fetches_give_the_per_tile_results(self):
    ref, cand = _noisy((1024, 384), np.float32, seed=9)
    view = ref + np.float32(1e-4) * _rng(10).standard_normal(ref.shape).astype(
        np.float32
    )
    oracle = ref + np.float32(1e-6)
    real_fetch = sqnr_stats_jax.fetch
    fetches = []

    def spy(tree: Any) -> Any:
      fetches.append(len(tree))
      return real_fetch(tree)

    reports = {}
    n_fetches = {}
    for batch in (1, sqnr_stats.FETCH_BATCH):
      fetches.clear()
      with (
          mock.patch.object(sqnr_stats, "FETCH_BATCH", batch),
          mock.patch.object(
              sqnr_stats_jax, "fetch", autospec=True, side_effect=spy
          ),
      ):
        reports[batch] = sqnr.audit_leaf(
            [(jnp.asarray(ref), jnp.asarray(cand))],
            input_views=[[jnp.asarray(view)]],
            oracle_pairs=[jnp.asarray(oracle)],
        ).to_dict()
      self.assertNotEmpty(fetches)
      self.assertLessEqual(max(fetches), batch)
      n_fetches[batch] = len(fetches)
    self.assertLess(n_fetches[sqnr_stats.FETCH_BATCH], n_fetches[1])
    # The sums add up in tile order, so the reports are the same bit for bit.
    self.assertEqual(reports[1], reports[sqnr_stats.FETCH_BATCH])


class ShardTest(parameterized.TestCase):
  """Sharded leaves are audited per unique shard on the shard's device."""

  def setUp(self):
    super().setUp()
    self.mesh = _mesh()
    self.ref, self.cand = _noisy((512, 256), np.float32)
    rng = _rng(5)
    self.view = self.ref + np.float32(1e-4) * rng.standard_normal(
        self.ref.shape
    ).astype(np.float32)
    self.oracle = self.ref + np.float32(1e-6) * rng.standard_normal(
        self.ref.shape
    ).astype(np.float32)

  def _put(self, x: np.ndarray, spec: P) -> jax.Array:
    return jax.device_put(x, NamedSharding(self.mesh, spec))

  @parameterized.parameters(
      (P("a", "b"),), (P("a", None),), (P(None, "b"),), (P(None, None),)
  )
  def test_matches_numpy_audit_of_the_same_shards(self, spec: P):
    ref = self._put(self.ref, spec)
    cand = self._put(self.cand, spec)
    index = [
        tuple(slice(a, b) for a, b in box)
        for box, _ in sqnr_stats_jax.unique_shards(ref)
    ]
    for name, config in _CONFIGS.items():
      with self.subTest(name):
        want = sqnr.audit_leaf(
            [(self.ref[i], self.cand[i]) for i in index],
            config=config,
            input_views=[[self.view[i] for i in index]],
            oracle_pairs=[self.oracle[i] for i in index],
        )
        sharded = sqnr.audit_leaf(
            [(ref, cand)],
            config=config,
            input_views=[[self._put(self.view, spec)]],
            oracle_pairs=[self._put(self.oracle, spec)],
        )
        # A global host view and oracle are cut per shard.
        host_views = sqnr.audit_leaf(
            [(ref, cand)],
            config=config,
            input_views=[[self.view]],
            oracle_pairs=[self.oracle],
        )
        for got in (sharded, host_views):
          self.assertEqual(got.passed, want.passed)
          self.assertEqual(_diffs(want, got), {})

  @parameterized.parameters((P("a", "b"),), (P("a", None),), (P(None, None),))
  def test_input_energy_matches_numpy_audit_of_the_same_shards(self, spec: P):
    ref = self._put(self.ref, spec)
    cand = self._put(self.cand, spec)
    index = [
        tuple(slice(a, b) for a, b in box)
        for box, _ in sqnr_stats_jax.unique_shards(ref)
    ]
    energy = (np.square(self.ref) + np.float32(1.0)).astype(np.float32)
    want = sqnr.audit_leaf(
        [(self.ref[i], self.cand[i]) for i in index],
        input_energy=[energy[i] for i in index],
    )
    without = sqnr.audit_leaf([(self.ref[i], self.cand[i]) for i in index])
    # The energy changes the derived checks of this leaf.
    self.assertNotEqual(_diffs(want, without), {})
    sharded = sqnr.audit_leaf(
        [(ref, cand)], input_energy=[self._put(energy, spec)]
    )
    # A global host energy is cut per shard.
    host = sqnr.audit_leaf([(ref, cand)], input_energy=[energy])
    for got in (sharded, host):
      self.assertEqual(got.warnings, ())
      self.assertEqual(_diffs(want, got), {})

  @parameterized.parameters((P("a", "b"),), (P(None, None),))
  def test_input_energy_with_device_tiles_matches_numpy_audit(self, spec: P):
    ref = self._put(self.ref, spec)
    cand = self._put(self.cand, spec)
    index = [
        tuple(slice(a, b) for a, b in box)
        for box, _ in sqnr_stats_jax.unique_shards(ref)
    ]
    energy = (np.square(self.ref) + np.float32(1.0)).astype(np.float32)
    want = sqnr.audit_leaf(
        [(self.ref[i], self.cand[i]) for i in index],
        input_energy=[energy[i] for i in index],
    )
    spatial_results = []
    real_spatial_pass = sqnr._dc_spatial_device_pass  # pylint: disable=protected-access

    def recording_spatial_pass(*args: Any) -> Any:
      spatial_results.append(real_spatial_pass(*args))
      return spatial_results[-1]

    with (
        mock.patch.object(sqnr, "_DC_DEVICE_MIN_TILES", 1),
        mock.patch.object(sqnr, "_DC_SPATIAL_DEVICE_MIN_TILES", 1),
        mock.patch.object(
            sqnr,
            "_dc_spatial_device_pass",
            autospec=True,
            side_effect=recording_spatial_pass,
        ),
    ):
      got = sqnr.audit_leaf(
          [(ref, cand)], input_energy=[self._put(energy, spec)]
      )
    # The spatial checks of a leaf with input_energy run on the host, with
    # the per-tile energy.
    self.assertNotEmpty(spatial_results)
    self.assertEqual(spatial_results, [None] * len(spatial_results))
    self.assertEqual(got.warnings, ())
    self.assertEqual(_diffs(want, got), {})

  def test_input_energy_of_another_shape_is_not_used(self):
    spec = P("a", "b")
    ref, cand = self._put(self.ref, spec), self._put(self.cand, spec)
    got = sqnr.audit_leaf(
        [(ref, cand)], input_energy=[np.ones((4, 4), np.float32)]
    )
    want = sqnr.audit_leaf([(ref, cand)])
    diffs = _diffs(want, got)
    # Only the warning differs from the audit without the energy.
    self.assertEqual(list(diffs), ["warnings"])
    self.assertLen(got.warnings, 1)
    self.assertIn("input_energy", got.warnings[0])

  def test_contraction_energy_of_jax_operands_stays_on_the_device(self):
    rng = _rng(7)
    a = rng.standard_normal((16, 8)).astype(np.float32)
    b = rng.standard_normal((8, 4)).astype(np.float32)
    got = sqnr.contraction_energy("mk,kn->mn", jnp.asarray(a), jnp.asarray(b))
    self.assertIsInstance(got, jax.Array)
    self.assertEqual(got.dtype, jnp.float32)
    np.testing.assert_allclose(
        np.asarray(got), sqnr.contraction_energy("mk,kn->mn", a, b), rtol=1e-5
    )

  def test_contraction_energy_takes_host_and_bool_operands(self):
    rng = _rng(8)
    a = rng.standard_normal((16, 8)).astype(np.float32)
    b = rng.standard_normal((8, 4)) > 0.0
    got = sqnr.contraction_energy("mk,kn->mn", jnp.asarray(a), b)
    self.assertIsInstance(got, jax.Array)
    np.testing.assert_allclose(
        np.asarray(got), sqnr.contraction_energy("mk,kn->mn", a, b), rtol=1e-5
    )

  @parameterized.product(
      dtype=("float6_e2m3fn", "float6_e3m2fn"), on_device=(False, True)
  )
  def test_contraction_energy_takes_host_only_dtypes(
      self, dtype: str, on_device: bool
  ):
    rng = _rng(9)
    a = rng.standard_normal((16, 8)).astype(np.float32)
    b = rng.standard_normal((8, 4)).astype(getattr(ml_dtypes, dtype))
    got = sqnr.contraction_energy(
        "mk,kn->mn", jnp.asarray(a), jax.device_put(b) if on_device else b
    )
    self.assertIsInstance(got, jax.Array)
    np.testing.assert_allclose(
        np.asarray(got), sqnr.contraction_energy("mk,kn->mn", a, b), rtol=1e-5
    )

  def test_contraction_energy_keeps_the_shape_of_a_host_scalar(self):
    rng = _rng(10)
    a = rng.standard_normal((16, 8)).astype(np.float32)
    b = rng.standard_normal((8, 4)).astype(np.float32)
    scale = np.float32(3.0)
    got = sqnr.contraction_energy("mk,kn,->mn", jnp.asarray(a), b, scale)
    np.testing.assert_allclose(
        np.asarray(got),
        sqnr.contraction_energy("mk,kn,->mn", a, b, scale),
        rtol=1e-5,
    )

  def test_contraction_energy_of_an_uncommitted_host_only_array(self):
    rng = _rng(11)
    a = rng.standard_normal((16, 8)).astype(np.float32)
    b = rng.standard_normal((8, 4)).astype(ml_dtypes.float6_e2m3fn)
    on_other_device = jax.device_put(a, jax.devices("cpu")[1])
    uncommitted = jax.device_put(b)
    self.assertFalse(uncommitted.committed)
    got = sqnr.contraction_energy("mk,kn->mn", on_other_device, uncommitted)
    self.assertEqual(got.devices(), on_other_device.devices())
    np.testing.assert_allclose(
        np.asarray(got), sqnr.contraction_energy("mk,kn->mn", a, b), rtol=1e-5
    )

  def test_contraction_energy_of_a_sharded_host_only_array_per_shard(self):
    rng = _rng(12)
    a = rng.standard_normal((16, 8)).astype(np.float32)
    b = rng.standard_normal((8, 4)).astype(ml_dtypes.float6_e2m3fn)
    sharded = jax.device_put(b, NamedSharding(_mesh(), P("a", "b")))
    self.assertTrue(sharded.committed)
    seen_shapes = []
    real_host_wide = sqnr_stats_jax._host_wide  # pylint: disable=protected-access

    def recording_host_wide(x):
      seen_shapes.append(np.shape(x))
      return real_host_wide(x)

    with (
        mock.patch.object(
            sqnr_stats_jax, "_host_wide", side_effect=recording_host_wide
        ),
        mock.patch.object(
            jax,
            "make_array_from_single_device_arrays",
            autospec=True,
            side_effect=jax.make_array_from_single_device_arrays,
        ) as make_array,
    ):
      got = sqnr.contraction_energy("mk,kn->mn", jnp.asarray(a), sharded)
    # One conversion per local shard; the full (8, 4) array is never gathered.
    self.assertEqual(seen_shapes, [(4, 2)] * 4)
    # A process that holds no shard of a multi-host array needs the dtype.
    make_array.assert_called_once()
    self.assertEqual(make_array.call_args.kwargs["dtype"], jnp.float32)
    np.testing.assert_allclose(
        np.asarray(got), sqnr.contraction_energy("mk,kn->mn", a, b), rtol=1e-5
    )

  def test_candidate_equal_to_an_input_view_has_the_host_reason_text(self):
    spec = P("a", "b")
    index = [
        tuple(slice(a, b) for a, b in box)
        for box, _ in sqnr_stats_jax.unique_shards(self._put(self.ref, spec))
    ]
    want = sqnr.audit_leaf(
        [(self.ref[i], self.view[i]) for i in index],
        input_views=[[self.view[i] for i in index]],
    )
    got = sqnr.audit_leaf(
        [(self._put(self.ref, spec), self._put(self.view, spec))],
        input_views=[[self._put(self.view, spec)]],
    )
    self.assertFalse(want.passed)
    self.assertIn(
        "(candidate equals an input view)", " ".join(want.failed_reasons)
    )
    # The reason text, not only the verdict, is the same on both paths.
    self.assertEqual(got.failed_reasons, want.failed_reasons)
    self.assertEqual(_diffs(want, got), {})

  def test_replicated_shards_count_once(self):
    ref = self._put(self.ref, P(None, None))
    self.assertLen(ref.addressable_shards, 4)
    self.assertEqual(
        sqnr_stats_jax.unique_shards(ref), [(((0, 512), (0, 256)), mock.ANY)]
    )
    got = sqnr_stats_jax.unique_shards(self._put(self.ref, P("a", None)))
    self.assertEqual(
        [b for b, _ in got], [((0, 256), (0, 256)), ((256, 512), (0, 256))]
    )

  def test_tiles_stay_on_the_device_of_their_shard(self):
    spec = P("a", "b")
    ref, cand = self._put(self.ref, spec), self._put(self.cand, spec)
    view = self._put(self.view, spec)
    calls = []
    real_tile = sqnr_stats_jax.tile

    def spy(x: Any, *args: Any, **kwargs: Any) -> Any:
      out = real_tile(x, *args, **kwargs)
      calls.append((x, out))
      return out

    with mock.patch.object(
        sqnr_stats_jax, "tile", autospec=True, side_effect=spy
    ):
      report = sqnr.audit_leaf([(ref, cand)], input_views=[[view]])
    self.assertTrue(report.passed)
    self.assertNotEmpty(calls)
    for x, out in calls:
      self.assertIsInstance(x, jax.Array)
      self.assertLen(x.devices(), 1)
      self.assertEqual(x.shape, (256, 128))
      self.assertEqual(out.devices(), x.devices())

  def test_compiled_kernels_have_no_collectives(self):
    spec = P("a", "b")
    ref, cand = self._put(self.ref, spec), self._put(self.cand, spec)
    texts = []
    real_compile = sqnr_stats_jax.compile

    def spy(fn: Any, dtype: str) -> Any:
      run = real_compile(fn, dtype)

      def wrapped(n: Any, *tiles: Any) -> Any:
        texts.append(jax.jit(fn).lower(n, *tiles).as_text())
        return run(n, *tiles)

      return wrapped

    # Clears the compile cache, so every kernel compiles through the spy.
    with mock.patch.dict(sqnr_stats._COMPILED, clear=True):  # pylint: disable=protected-access
      with (
          mock.patch.object(
              sqnr_stats_jax, "compile", autospec=True, side_effect=spy
          ),
          mock.patch.object(sqnr, "_DC_DEVICE_MIN_TILES", 1),
          mock.patch.object(sqnr, "_DC_SPATIAL_DEVICE_MIN_TILES", 1),
          mock.patch.object(sqnr, "_DC_FIT_DEVICE_MIN_TILES", 1),
      ):
        sqnr.audit_leaf([(ref, cand)])
    self.assertNotEmpty(texts)
    for text in texts:
      for op in ("all_gather", "all_reduce", "all_to_all", "collective"):
        self.assertNotIn(op, text)

  def test_one_partial_shard_keeps_its_box(self):
    # One host holds one off-diagonal shard of ref, and cand is whole.
    box = ((256, 512), (0, 256))
    local = self.ref[256:, :]
    device = types.SimpleNamespace(
        unique_shards=lambda x: (
            [(box, local)] if x is self.ref else sqnr_stats_jax.unique_shards(x)
        )
    )
    got = sqnr._device_layout(device, [(self.ref, self.cand)], [], None)  # pylint: disable=protected-access
    self.assertNotIsInstance(got, str)
    pairs, _, _ = got
    ((ref, cand),) = pairs
    self.assertIs(ref, local)
    self.assertIsInstance(cand, sqnr_stats.TileSource)
    self.assertIs(cand.array, self.cand)
    self.assertEqual(cand.box, box)

  def test_boxed_square_view_adds_no_transpose(self):
    view = np.zeros((512, 256), np.float32)
    boxed = sqnr_stats.TileSource(view, box=((256, 512), (0, 256)))
    got = sqnr._filter_views(  # pylint: disable=protected-access
        [[boxed]], [(256, 256)], False, 256 * 256, sqnr.default_read
    )
    self.assertEqual(got, [[boxed]])
    whole = np.zeros((256, 256), np.float32)
    got = sqnr._filter_views(  # pylint: disable=protected-access
        [[whole]], [(256, 256)], False, 256 * 256, sqnr.default_read
    )
    self.assertLen(got, 2)
    # A raw shard that is a part of a larger leaf gets no transpose either.
    got = sqnr._filter_views(  # pylint: disable=protected-access
        [[whole]],
        [(256, 256)],
        False,
        256 * 256,
        sqnr.default_read,
        whole_leaf=False,
    )
    self.assertEqual(got, [[whole]])

  def test_raw_partial_shard_view_adds_no_transpose(self):
    # This process holds one square shard of ref and of the view, as raw
    # local arrays. cand is whole.
    box = ((256, 512), (0, 256))
    ref, cand = jnp.asarray(self.ref), jnp.asarray(self.cand)
    view = jnp.asarray(self.view)
    local = {
        id(ref): jnp.asarray(self.ref[256:]),
        id(view): jnp.asarray(self.view[256:]),
    }
    real_shards = sqnr_stats_jax.unique_shards

    def shards(x: Any) -> Any:
      if id(x) in local:
        return [(box, local[id(x)])]
      return real_shards(x)

    filtered = []
    real_filter = sqnr._filter_views  # pylint: disable=protected-access

    def spy(*args: Any, **kwargs: Any) -> Any:
      out = real_filter(*args, **kwargs)
      filtered.append(out)
      return out

    with (
        mock.patch.object(
            sqnr_stats_jax, "unique_shards", autospec=True, side_effect=shards
        ),
        mock.patch.object(
            sqnr, "_filter_views", autospec=True, side_effect=spy
        ),
    ):
      report = sqnr.audit_leaf([(ref, cand)], input_views=[[view]])
    self.assertTrue(report.passed)
    self.assertNotEmpty(filtered)
    for out in filtered:
      self.assertLen(out, 1)

  def test_shard_and_shape_mismatch(self):
    ref = self._put(self.ref, P("a", None))
    cand = self._put(self.cand, P(None, "b"))
    report = sqnr.audit_leaf([(ref, cand)])
    self.assertEqual(report.status, sqnr.STATUS_SHAPE_MISMATCH)
    self.assertFalse(report.passed)
    self.assertIn("output: shard mismatch", report.failed_reasons)
    report = sqnr.audit_leaf(
        [(jnp.asarray(self.ref), jnp.asarray(self.cand[:, :10]))]
    )
    self.assertEqual(report.status, sqnr.STATUS_SHAPE_MISMATCH)
    self.assertIn("output: shape mismatch", report.failed_reasons)
    report = sqnr.audit_leaf(
        [(ref, self._put(self.cand, P("a", None)))],
        oracle_pairs=[self._put(self.oracle, P(None, "b"))],
    )
    self.assertIn("output: oracle shard mismatch", report.failed_reasons)


class RunnerTest(absltest.TestCase):
  """`sqnr_stats.DeviceRunner` and the tile operations of the JAX backend."""

  def setUp(self):
    super().setUp()
    self.runner = sqnr_stats.DeviceRunner(
        cast(sqnr_stats.DeviceBackend, sqnr_stats_jax)
    )

  def test_pad_to_checks_the_rank(self):
    ops = sqnr_stats_jax.OPS
    x = jnp.arange(6.0).reshape(2, 3)
    np.testing.assert_array_equal(ops.pad_to(x, (2, 3)), x)
    padded = ops.pad_to(x, (3, 4))
    self.assertEqual(padded.shape, (3, 4))
    np.testing.assert_array_equal(padded[:2, :3], x)
    self.assertEqual(float(jnp.abs(padded).sum()), float(x.sum()))
    with self.assertRaisesRegex(ValueError, "pad_to rank mismatch"):
      ops.pad_to(x, (6,))

  def test_kernel_dtype_is_none_for_host_arrays_only(self):
    host = np.ones(4, np.float32)
    self.assertIsNone(self.runner.kernel_dtype(host, host.copy()))
    self.assertEqual(
        self.runner.kernel_dtype(host, jnp.ones(4, jnp.float32)), "float32"
    )

  def test_tile_moves_only_the_cut_part_to_the_target_device(self):
    source, target = jax.devices("cpu")[1:3]
    x = np.arange(16.0, dtype=np.float32).reshape(4, 4)
    on_source = jax.device_put(x, source)
    like = jax.device_put(np.zeros(1, np.float32), target)
    for swap in (False, True):
      with self.subTest(swap=swap):
        out = sqnr_stats_jax.tile(
            on_source,
            (slice(1, 3), slice(0, 4)),
            12,
            "float32",
            swap=swap,
            like=like,
        )
        self.assertEqual(out.devices(), {target})
        want = (x.T if swap else x)[1:3].reshape(-1)
        np.testing.assert_array_equal(out, np.pad(want, (0, 4)))

  def test_dc_delta_ref_tile_scales_each_component(self):
    # The imaginary part is 1e-20 of the real part. With one exponent for
    # both components, its float32 squares are subnormal and flush to 0.
    rng = _rng(9)
    re, im = rng.standard_normal(64), 1e-20 * rng.standard_normal(64)
    ref = (re + 1j * im).astype(np.complex64)
    view = (
        ref.astype(np.complex128)
        + 1e-3 * rng.standard_normal(64)
        + 1e-23j * rng.standard_normal(64)
    ).astype(np.complex64)
    r, x = _device(ref), _device(view)
    dt = self.runner.kernel_dtype(r, x)
    self.assertEqual(dt, "float32")
    assert dt is not None
    got_n, got_d, got_y2, got_d2 = self.runner.dc_delta_ref_tile(
        dt, r, x, (slice(0, 64),), 0
    )
    rc, xc = sqnr.as_real(ref), sqnr.as_real(view)
    mask = np.isfinite(rc)
    want_n, want_d, want_y2, want_d2 = sqnr_stats.dc_delta_ref_tile(
        mask, np.where(mask, rc, 0.0), np.where(mask, xc, 0.0)
    )
    self.assertGreater(got_y2[1], 0.0)
    self.assertGreater(got_d2[1], 0.0)
    np.testing.assert_array_equal(got_n, want_n)
    np.testing.assert_allclose(got_y2, want_y2, rtol=1e-5)
    np.testing.assert_allclose(got_d2, want_d2, rtol=1e-5)
    # sum(d) cancels, so each component is compared on the scale of its terms.
    for c in range(2):
      np.testing.assert_allclose(
          got_d[c], want_d[c], rtol=0, atol=1e-5 * np.sqrt(64 * want_d2[c])
      )

  def test_core_tile_rescales_the_element_sums_over_whole_elements(self):
    # Element 0 has a finite real part 1e30 times the other elements and a NaN
    # imaginary part. Its real part is in the component sums but not in the
    # element sums. If the element sums used the exponent of the component
    # sums, the float32 squares of the other elements would flush to 0.
    rng = _rng(10)
    ref = (rng.standard_normal(64) + 1j * rng.standard_normal(64)).astype(
        np.complex64
    )
    cand = (
        ref.astype(np.complex128)
        + 1e-3 * rng.standard_normal(64)
        + 1e-3j * rng.standard_normal(64)
    ).astype(np.complex64)
    ref[0] = np.complex64(complex(1e30, np.nan))
    cand[0] = np.complex64(complex(1.001e30, np.nan))
    r, c = _device(ref), _device(cand)
    dt = self.runner.kernel_dtype(r, c)
    self.assertEqual(dt, "float32")
    assert dt is not None
    got = self.runner.core_tile(dt, r, c, (slice(0, 64),), 0)
    want = sqnr_stats.core_tile(
        sqnr.as_real(ref).astype(np.float64),
        sqnr.as_real(cand).astype(np.float64),
        0,
    )
    assert got is not None and want is not None
    assert got.element is not None and want.element is not None
    self.assertEqual(got.element.n, 63)
    self.assertGreater(got.element.sig, 0.0)
    self.assertGreater(got.element.err, 0.0)
    np.testing.assert_allclose(got.element.sig, want.element.sig, rtol=1e-5)
    np.testing.assert_allclose(got.element.err, want.element.err, rtol=1e-5)
    np.testing.assert_allclose(got.sig, want.sig, rtol=1e-5)


class CompileTest(absltest.TestCase):

  def test_second_audit_compiles_nothing(self):
    ref, cand = _noisy((200, 300), np.float32, seed=7)
    pairs = [(jnp.asarray(ref), jnp.asarray(cand))]
    sqnr.audit_leaf(pairs)
    first = sqnr_stats_jax.compile_stats()
    self.assertNotEmpty(first)
    self.assertTrue(all(n >= 1 and s >= 0.0 for n, s in first.values()))
    sqnr.audit_leaf(pairs)
    self.assertEqual(sqnr_stats_jax.compile_stats(), first)


class InlineLoadTest(absltest.TestCase):
  """Pins how a harness without the package loads the three sources."""

  def test_stats_then_jax_backend_then_sqnr(self):
    ref, cand = _noisy((64, 96), np.float32, seed=8)
    want = sqnr.audit_leaf([(ref, cand)])
    with mock.patch.dict(sys.modules):
      stats = _load_from_source(
          sqnr.INLINE_STATS_MODULE, inspect.getsource(sqnr_stats)
      )
      backend = _load_from_source(
          sqnr_stats_jax.INLINE_JAX_BACKEND_MODULE,
          inspect.getsource(sqnr_stats_jax),
      )
      inline = _load_from_source("xparity_sqnr", inspect.getsource(sqnr))
      self.assertIs(backend.sqnr_stats, stats)
      self.assertIs(stats.load_backend(stats.BACKEND_JAX), backend)
      calls = []
      real_tile = backend.tile

      def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return real_tile(*args, **kwargs)

      with mock.patch.object(backend, "tile", autospec=True, side_effect=spy):
        got = inline.audit_leaf([(jnp.asarray(ref), jnp.asarray(cand))])
    self.assertNotEmpty(calls)
    self.assertTrue(got.passed)
    self.assertEqual(_diffs(want, got), {})

  def test_inline_stats_win_over_an_importable_package(self):
    with mock.patch.dict(sys.modules):
      stats = _load_from_source(
          sqnr.INLINE_STATS_MODULE, inspect.getsource(sqnr_stats)
      )
      backend = _load_from_source(
          sqnr_stats_jax.INLINE_JAX_BACKEND_MODULE,
          inspect.getsource(sqnr_stats_jax),
          package_importable=True,
      )
    self.assertIs(backend.sqnr_stats, stats)
    self.assertIsNot(backend.sqnr_stats, sqnr_stats)

  def test_jax_backend_without_stats_raises_import_error(self):
    with mock.patch.dict(sys.modules):
      sys.modules.pop(sqnr.INLINE_STATS_MODULE, None)
      with self.assertRaisesRegex(ImportError, sqnr.INLINE_STATS_MODULE):
        _load_from_source(
            sqnr_stats_jax.INLINE_JAX_BACKEND_MODULE,
            inspect.getsource(sqnr_stats_jax),
        )


if __name__ == "__main__":
  absltest.main()
