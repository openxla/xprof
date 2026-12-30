"""Tests for the SQNR metrics and anti-cheat checks."""

import ast
import dataclasses
import gc
import inspect
import math
import tracemalloc
import types
from typing import Any, TypeVar
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import ml_dtypes
import numpy as np

from xprof.xparity import sqnr

_T = TypeVar("_T")


def _nn(value: _T | None) -> _T:
  """Returns value after it checks that value is not None."""
  assert value is not None
  return value


def _gelu_np(x: np.ndarray) -> np.ndarray:
  return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def _cast(x: Any, dtype: Any, back: Any = None) -> np.ndarray:
  """Rounds x to dtype, then optionally casts it to `back`."""
  out = np.asarray(x).astype(dtype)
  return out if back is None else out.astype(back)


def _bf16(x: Any, back: Any = None) -> np.ndarray:
  return _cast(x, ml_dtypes.bfloat16, back)


def _bf16_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """bfloat16 operands, float32 accumulation, bfloat16 output, as float32."""
  prod = _bf16(a, np.float32) @ _bf16(b, np.float32)
  return _bf16(prod, np.float32)


def _input_views(
    inputs: Any, shape: tuple[int, ...], is_complex: bool
) -> list[list[np.ndarray]]:
  """Builds single-shard input views for a leaf of `shape`.

  This mirrors what a caller does: it keeps float or discrete inputs with the
  leaf size and complexness, and reshapes or swaps inputs of another shape.
  `audit_leaf` adds the transpose of a same-shape square view on its own.

  Args:
    inputs: Candidate inputs. Inputs that are not arrays are skipped.
    shape: Leaf shape.
    is_complex: Leaf complexness.

  Returns:
    One list of single-shard views per kept input.
  """
  n_el = math.prod(shape)
  views = []
  for raw in inputs:
    if isinstance(raw, (str, np.dtype)) or raw is None:
      continue
    raw = np.asarray(raw)
    if raw.size != n_el or np.iscomplexobj(raw) != is_complex:
      continue
    if raw.dtype == np.bool_ or (raw.dtype.kind in "iu" and n_el <= 1):
      continue
    if raw.shape == shape:
      views.append([raw])
      continue
    sw = np.swapaxes(raw, -2, -1) if raw.ndim >= 2 else None
    if sw is not None and sw.shape == shape:
      views.append([sw])
    rs = raw.reshape(shape)
    if sw is None or sw.shape != shape or not np.array_equal(rs, sw):
      views.append([rs])
  return views


def _gate(
    cand: Any,
    ref: Any,
    *,
    min_sqnr_db: float = 45.0,
    inputs: Any = (),
    atol: float | None = None,
) -> sqnr.SqnrLeafReport:
  """Runs the six_gate_v1 preset on one single-shard leaf."""
  r, c = np.asarray(ref), np.asarray(cand)
  return sqnr.audit_leaf(
      [(r, c)],
      config=sqnr.SqnrConfig.six_gate_v1(min_sqnr_db=min_sqnr_db),
      input_views=_input_views(inputs, r.shape, np.iscomplexobj(r)),
      atol=atol,
  )


class ModuleTest(absltest.TestCase):

  def test_imports_only_stdlib_numpy_ml_dtypes_and_sqnr_stats(self):
    imported = set()
    package_imports = set()
    for node in ast.walk(ast.parse(inspect.getsource(sqnr))):
      if isinstance(node, ast.Import):
        imported.update(a.name.split(".")[0] for a in node.names)
      elif isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if module.endswith(".xparity"):
          package_imports.update(a.name for a in node.names)
        else:
          imported.add(module.split(".")[0])
    self.assertLessEqual(
        imported,
        {
            "collections",
            "dataclasses",
            "itertools",
            "math",
            "statistics",
            "sys",
            "types",
            "typing",
            "ml_dtypes",
            "numpy",
        },
    )
    self.assertEqual(package_imports, {"sqnr_stats"})

  def test_block_scaled_formats_is_read_only(self):
    self.assertEqual(sqnr.BLOCK_SCALED_FORMATS["mxfp4"], ("float4_e2m1fn", 32))
    self.assertEqual(sqnr.BLOCK_SCALED_FORMATS["nvfp4"], ("float4_e2m1fn", 16))
    self.assertIsInstance(sqnr.BLOCK_SCALED_FORMATS, types.MappingProxyType)


class ConfigTest(parameterized.TestCase):

  @parameterized.parameters(float("nan"), float("inf"), 0.0, -5.0, True, "x")
  def test_rejects_bad_threshold(self, bad):
    with self.assertRaises(ValueError):
      sqnr.SqnrConfig(min_sqnr_db=bad)
    with self.assertRaises(ValueError):
      sqnr.SqnrConfig.six_gate_v1(min_sqnr_db=bad)

  @parameterized.product(
      field=("auto_margin_db", "oracle_delta_db"),
      bad=(float("nan"), float("inf"), -float("inf"), True, "x", None),
  )
  def test_rejects_bad_margin(self, field, bad):
    with self.assertRaises(ValueError):
      sqnr.SqnrConfig(**{field: bad})

  def test_accepts_numpy_float_margin(self):
    # np.float32 is not a float subclass, so the type checker rejects it. The
    # config must still accept it at run time.
    cfg = sqnr.SqnrConfig(
        auto_margin_db=np.float32(3.0),  # pyrefly: ignore[bad-argument-type]
        oracle_delta_db=np.float64(-1.0),
    )
    self.assertEqual((cfg.auto_margin_db, cfg.oracle_delta_db), (3.0, -1.0))

  @parameterized.parameters("nan", "0", "-1", "abc")
  def test_from_options_rejects_bad_threshold(self, bad):
    with self.assertRaises(ValueError):
      sqnr.SqnrConfig.from_options(min_sqnr_db=bad)

  def test_from_options(self):
    cfg = sqnr.SqnrConfig.from_options(min_sqnr_db="40", preset="six_gate_v1")
    self.assertEqual(
        (cfg.min_sqnr_db, cfg.gate_math), (40.0, sqnr.GATE_MATH_SIX_GATE_V1)
    )
    self.assertEqual(
        sqnr.SqnrConfig.from_options(preset="six_gate_v1").min_sqnr_db,
        sqnr.DEFAULT_MIN_SQNR_DB,
    )
    self.assertEqual(
        sqnr.SqnrConfig.from_options(min_sqnr_db="auto").min_sqnr_db, sqnr.AUTO
    )
    # An omitted floor takes the default of the preset. An explicit AUTO
    # stays AUTO under every preset, as the CLI flag does.
    self.assertEqual(sqnr.SqnrConfig.from_options().min_sqnr_db, sqnr.AUTO)
    self.assertEqual(
        sqnr.SqnrConfig.from_options(
            min_sqnr_db="auto", preset="six_gate_v1"
        ).min_sqnr_db,
        sqnr.AUTO,
    )
    with self.assertRaises(ValueError):
      sqnr.SqnrConfig.from_options(preset="other")

  def test_accepts_numpy_float_threshold(self):
    cfg = sqnr.SqnrConfig.six_gate_v1(min_sqnr_db=np.float32(45.0))
    self.assertEqual(sqnr.resolve_threshold(cfg), (45.0, "explicit"))

  def test_rejects_bad_alpha_block_and_gate_math(self):
    bad_kwargs: list[dict[str, Any]] = [
        {"alpha": 0.0},
        {"block_size": 1},
        {"gate_math": "x"},
    ]
    for kw in bad_kwargs:
      with self.assertRaises(ValueError, msg=str(kw)):
        sqnr.SqnrConfig(**kw)

  @parameterized.named_parameters(
      ("float_block", {"block_size": 32.5}),
      ("integral_float_block", {"block_size": 64.0}),
      ("str_block", {"block_size": "32"}),
      ("bool_block", {"block_size": True}),
      ("str_strict", {"strict": "false"}),
      ("int_strict", {"strict": 1}),
      ("none_strict", {"strict": None}),
      ("numpy_bool_strict", {"strict": np.False_}),
  )
  def test_rejects_non_int_block_and_non_bool_strict(self, kw):
    with self.assertRaises(ValueError):
      sqnr.SqnrConfig(**kw)

  def test_accepts_numpy_int_block_as_int(self):
    # np.int64 is not an int subclass, so the type checker rejects it. The
    # config must still accept it at run time and store it as an int.
    cfg = sqnr.SqnrConfig(
        block_size=np.int64(64),  # pyrefly: ignore[bad-argument-type]
        strict=False,
    )
    self.assertIs(type(cfg.block_size), int)
    self.assertEqual(cfg.block_size, 64)
    self.assertIs(cfg.strict, False)


class ExpectedSqnrTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("bf16_operands", ("bfloat16", "bfloat16"), "float32", 52.6),
      ("e4m3_operands", ("float8_e4m3fn", "float8_e4m3fn"), None, 28.5),
      ("bf16_output", (), "bfloat16", 55.6),
      ("fp16_output", (), "float16", 73.7),
      ("e5m2_operand", ("float8_e5m2",), None, 25.5),
      ("fp4_unscaled", ("float4_e2m1fn",), None, 16.3),
      ("mxfp4", ("mxfp4",), "float32", 18.8),
      ("nvfp4", ("nvfp4",), None, 20.4),
      ("mxfp8_e4m3", ("mxfp8_e4m3",), None, 30.7),
      ("mxfp8_e5m2", (), "mxfp8_e5m2", 25.4),
  )
  def test_format_table(self, operands, output, expected_db):
    e_db, derivation = _nn(
        sqnr.expected_sqnr_db(
            sqnr.PrecisionSpec(operand_dtypes=operands, output_dtype=output)
        )
    )
    self.assertAlmostEqual(e_db, expected_db, delta=0.05)
    for name in operands:
      self.assertIn(name, derivation)
    self.assertTrue(derivation.endswith(f"={e_db:.1f}dB"), derivation)

  def test_no_narrow_format_gives_none_and_default_threshold(self):
    spec = sqnr.PrecisionSpec(
        operand_dtypes=("float32", "int32"),
        output_dtype="float64",
    )
    self.assertIsNone(sqnr.expected_sqnr_db(spec))
    self.assertEqual(
        sqnr.resolve_threshold(sqnr.SqnrConfig(), spec),
        (sqnr.DEFAULT_MIN_SQNR_DB, sqnr.THRESHOLD_SOURCE_DEFAULT),
    )

  def test_accumulator_term_falls_3_db_per_doubling(self):
    def acc_db(k):
      return sqnr.expected_sqnr_db(
          sqnr.PrecisionSpec(accumulator_dtype="bfloat16", reduction_length=k)
      )

    db_4k, derivation = acc_db(4096)
    self.assertAlmostEqual(acc_db(8192)[0], db_4k - 3.01, delta=0.01)
    self.assertAlmostEqual(
        db_4k, 55.6 - 10.0 * math.log10(4096 / 2), delta=0.05
    )
    self.assertIn("acc_bfloat16(K=4096,K0=2)", derivation)
    # A float32 accumulator adds no term.
    self.assertIsNone(
        sqnr.expected_sqnr_db(
            sqnr.PrecisionSpec(accumulator_dtype="float32", reduction_length=8)
        )
    )

  def test_auto_threshold(self):
    th, src = sqnr.resolve_threshold(
        sqnr.SqnrConfig(),
        sqnr.PrecisionSpec(operand_dtypes=("bfloat16", "bfloat16")),
    )
    self.assertAlmostEqual(th, 52.6 - 6.0, delta=0.05)
    self.assertEqual(src, "auto:bfloat16:55.6+bfloat16:55.6=52.6dB-6dB")

  def test_auto_threshold_with_chained_roundings(self):
    one = sqnr.PrecisionSpec(output_dtype="bfloat16")
    th_one, src_one = sqnr.resolve_threshold(sqnr.SqnrConfig(), one)
    self.assertEqual(src_one, "auto:bfloat16:55.6=55.6dB-6dB")
    four = dataclasses.replace(one, chained_roundings=4)
    th_four, src_four = sqnr.resolve_threshold(sqnr.SqnrConfig(), four)
    self.assertAlmostEqual(th_one - th_four, 10.0 * math.log10(4.0))
    self.assertEqual(src_four, "auto:bfloat16:55.6=55.6dB-6dB-chain(L=4):6.0dB")
    most = dataclasses.replace(
        one, chained_roundings=sqnr.MAX_CHAINED_ROUNDINGS
    )
    th_most, _ = sqnr.resolve_threshold(sqnr.SqnrConfig(), most)
    self.assertAlmostEqual(th_one - th_most, 18.06, delta=0.01)
    # An explicit floor, the default floor and the integer fallback do not
    # use L.
    explicit = sqnr.SqnrConfig(min_sqnr_db=40.0)
    self.assertEqual(
        sqnr.resolve_threshold(explicit, four),
        (40.0, sqnr.THRESHOLD_SOURCE_EXPLICIT),
    )
    default = (sqnr.DEFAULT_MIN_SQNR_DB, sqnr.THRESHOLD_SOURCE_DEFAULT)
    for spec in (
        sqnr.PrecisionSpec(output_dtype="float32", chained_roundings=4),
        sqnr.PrecisionSpec(
            operand_dtypes=("int8",),
            output_dtype="bfloat16",
            chained_roundings=4,
        ),
    ):
      self.assertEqual(sqnr.resolve_threshold(sqnr.SqnrConfig(), spec), default)

  def test_auto_threshold_from_reference_dtype(self):
    ref = np.random.default_rng(0).standard_normal(256).astype(np.float16)
    rep = sqnr.compute_sqnr(ref, ref)
    self.assertAlmostEqual(_nn(rep.threshold_db), 73.7 - 6.0, delta=0.05)
    self.assertStartsWith(rep.threshold_source, "auto:float16:")

  @parameterized.named_parameters(
      ("int16", "int16"), ("int8", "int8"), ("int4", "int4")
  )
  def test_auto_with_integer_operand_falls_back_and_warns(self, int_name):
    spec = sqnr.PrecisionSpec(
        operand_dtypes=(int_name, "bfloat16"), output_dtype="bfloat16"
    )
    self.assertEqual(
        sqnr.resolve_threshold(sqnr.SqnrConfig(), spec),
        (sqnr.DEFAULT_MIN_SQNR_DB, sqnr.THRESHOLD_SOURCE_DEFAULT),
    )
    rng = np.random.default_rng(1)
    ref = rng.standard_normal((32, 64))
    cand = ref * (1.0 + 1e-4 * rng.standard_normal(ref.shape))
    rep = sqnr.compute_sqnr(cand, ref, precision=spec)
    self.assertTrue(rep.passed, rep)
    self.assertEqual(rep.threshold_db, sqnr.DEFAULT_MIN_SQNR_DB)
    self.assertLen(rep.warnings, 1)
    self.assertIn(f"integer format ({int_name})", rep.warnings[0])
    self.assertIn("explicit min_sqnr_db", rep.warnings[0])
    # The warning also reaches the early leaf rules.
    self.assertLen(sqnr.compute_sqnr(ref, ref, precision=spec).warnings, 1)
    # An explicit floor removes the warning.
    rep_explicit = sqnr.compute_sqnr(
        cand, ref, precision=spec, config=sqnr.SqnrConfig(min_sqnr_db=30.0)
    )
    self.assertEqual(rep_explicit.warnings, ())
    self.assertEqual(rep_explicit.threshold_source, "explicit")

  @parameterized.named_parameters(
      ("output", (), "int8", None, None, "int8"),
      ("operand_and_output", ("bfloat16",), "int16", None, None, "int16"),
      ("accumulator", ("bfloat16", "bfloat16"), None, "int4", 512, "int4"),
      # A format in two places is named once.
      ("same_operand_and_output", ("int8",), "int8", None, None, "int8"),
  )
  def test_auto_with_integer_output_or_accumulator_falls_back_and_warns(
      self, operands, output, acc, k, int_name
  ):
    spec = sqnr.PrecisionSpec(
        operand_dtypes=operands,
        output_dtype=output,
        accumulator_dtype=acc,
        reduction_length=k,
    )
    self.assertEqual(
        sqnr.resolve_threshold(sqnr.SqnrConfig(), spec),
        (sqnr.DEFAULT_MIN_SQNR_DB, sqnr.THRESHOLD_SOURCE_DEFAULT),
    )
    ref = np.random.default_rng(3).standard_normal((32, 64))
    rep = sqnr.compute_sqnr(ref, ref, precision=spec)
    self.assertLen(rep.warnings, 1)
    self.assertIn(f"integer format ({int_name})", rep.warnings[0])

  def test_wide_integer_output_and_accumulator_keep_the_auto_floor(self):
    bf16_only = sqnr.PrecisionSpec(operand_dtypes=("bfloat16",))
    floor = sqnr.resolve_threshold(sqnr.SqnrConfig(), bf16_only)
    self.assertStartsWith(floor[1], "auto:")
    wide = sqnr.PrecisionSpec(
        operand_dtypes=("bfloat16",),
        output_dtype="int32",
        accumulator_dtype="int64",
    )
    self.assertEqual(sqnr.resolve_threshold(sqnr.SqnrConfig(), wide), floor)
    ref = np.random.default_rng(3).standard_normal((32, 64))
    self.assertEqual(sqnr.compute_sqnr(ref, ref, precision=wide).warnings, ())

  def test_auto_floor_not_positive_raises(self):
    def spec(k: int) -> sqnr.PrecisionSpec:
      return sqnr.PrecisionSpec(
          accumulator_dtype="bfloat16", reduction_length=k
      )

    # With the 6 dB margin, the bf16 accumulator floor crosses 0 dB between
    # K = 182402 and K = 182403.
    th, src = sqnr.resolve_threshold(sqnr.SqnrConfig(), spec(182402))
    self.assertGreater(th, 0.0)
    self.assertStartsWith(src, "auto:")
    for k in (182403, 10**7):
      with self.assertRaisesRegex(
          ValueError, "checked up to K = 65536. Pass an explicit min_sqnr_db"
      ):
        sqnr.resolve_threshold(sqnr.SqnrConfig(), spec(k))
    ref = np.random.default_rng(2).standard_normal((32, 64))
    with self.assertRaisesRegex(ValueError, "is not positive"):
      sqnr.compute_sqnr(ref, ref, precision=spec(10**7))
    # A large margin gives the same error. With no accumulator term, the
    # message does not name the K range.
    with self.assertRaisesRegex(ValueError, "is not positive") as ctx:
      sqnr.resolve_threshold(
          sqnr.SqnrConfig(auto_margin_db=60.0),
          sqnr.PrecisionSpec(operand_dtypes=("bfloat16",)),
      )
    self.assertNotIn("accumulator", str(ctx.exception))
    self.assertIn("Pass an explicit min_sqnr_db", str(ctx.exception))
    # An explicit floor does not use the derivation, so it does not raise.
    explicit = sqnr.SqnrConfig(min_sqnr_db=10.0)
    self.assertEqual(
        sqnr.resolve_threshold(explicit, spec(10**7)),
        (10.0, sqnr.THRESHOLD_SOURCE_EXPLICIT),
    )
    rep = sqnr.compute_sqnr(ref, ref, precision=spec(10**7), config=explicit)
    self.assertTrue(rep.passed, rep)


class PrecisionFromDtypesTest(parameterized.TestCase):

  def test_keeps_narrow_inputs_and_uses_candidate_output(self):
    spec = sqnr.precision_from_dtypes(
        np.float32,
        ml_dtypes.bfloat16,
        input_dtypes=(ml_dtypes.bfloat16, np.float32, "float8_e4m3fn"),
        accumulator_dtype="bfloat16",
        reduction_length=512,
    )
    self.assertEqual(
        spec,
        sqnr.PrecisionSpec(
            operand_dtypes=("bfloat16", "float8_e4m3fn"),
            output_dtype="bfloat16",
            reduction_length=512,
            accumulator_dtype="bfloat16",
        ),
    )

  def test_block_scaled_names_are_case_insensitive(self):
    upper = sqnr.PrecisionSpec(
        operand_dtypes=("MXFP4", "bfloat16"),
        output_dtype="MXFP4",
        accumulator_dtype="NVFP4",
    )
    self.assertEqual(upper.operand_dtypes, ("mxfp4", "bfloat16"))
    self.assertEqual(upper.output_dtype, "mxfp4")
    self.assertEqual(upper.accumulator_dtype, "nvfp4")
    # Dtype names are case-sensitive, as in NumPy.
    with self.assertRaisesRegex(ValueError, "'Float32' is not a known format"):
      sqnr.PrecisionSpec(output_dtype="Float32")
    # The derived checks see the same format, so the reports are equal.
    truth = np.random.default_rng(31).standard_normal((64, 128))
    ref = truth.astype(np.float32)
    cand = _bf16(truth, np.float32)
    reports = [
        sqnr.audit_leaf(
            [(ref, cand)], precision=sqnr.PrecisionSpec(output_dtype=name)
        )
        for name in ("MXFP4", "mxfp4")
    ]
    self.assertEqual(reports[0], reports[1])

  @parameterized.named_parameters(
      ("fp8_operands", dict(operand_dtypes=("fp8_e4m3", "fp8_e4m3"))),
      ("mx_fp4_operand", dict(operand_dtypes=("mx_fp4",))),
      ("trailing_space", dict(output_dtype="nvfp4 ")),
      (
          "bf16_accumulator",
          dict(accumulator_dtype="bf16", reduction_length=4096),
      ),
      ("misspelled_output", dict(output_dtype="bflaot16")),
  )
  def test_unknown_names_raise(self, kwargs):
    # A name that expected_sqnr_db does not know would move the AUTO floor.
    with self.assertRaisesRegex(ValueError, "is not a known format"):
      sqnr.PrecisionSpec(**kwargs)

  @parameterized.named_parameters(
      ("i8", "i8", "int64"),
      ("f2", "f2", "float16"),
      ("half", "half", "float16"),
  )
  def test_numpy_aliases_raise_with_the_numpy_name(self, alias, numpy_name):
    # np.dtype("i8") is int64, not int8. The spec does not guess.
    with self.assertRaisesRegex(
        ValueError, f"NumPy reads it as '{numpy_name}'"
    ):
      sqnr.PrecisionSpec(operand_dtypes=(alias,))

  @parameterized.named_parameters(
      ("object", "object"),
      ("str", "<U4"),
      ("datetime", "datetime64[ns]"),
  )
  def test_non_numeric_dtype_names_raise(self, name):
    with self.assertRaisesRegex(ValueError, "is not a known format"):
      sqnr.PrecisionSpec(output_dtype=name)

  def test_malformed_dtype_string_gets_the_spec_message(self):
    # np.dtype raises its own ValueError for this string.
    with self.assertRaisesRegex(ValueError, "is not a known format"):
      sqnr.PrecisionSpec(output_dtype="('<f4', (2,))")

  def test_canonical_names_are_kept(self):
    names = (
        "bfloat16",
        "float8_e4m3fn",
        "float4_e2m1fn",
        "int8",
        "int4",
        "uint8",
        "complex64",
        "bool",
        "float64",
    )
    spec = sqnr.PrecisionSpec(
        operand_dtypes=names,
        output_dtype="float16",
        accumulator_dtype="bfloat16",
        reduction_length=64,
    )
    self.assertEqual(spec.operand_dtypes, names)
    self.assertEqual(spec.output_dtype, "float16")
    self.assertEqual(spec.accumulator_dtype, "bfloat16")

  def test_non_numeric_candidate_gives_no_output_source(self):
    spec = sqnr.precision_from_dtypes(np.float32, np.dtype(object))
    self.assertIsNone(spec.output_dtype)
    self.assertEqual(
        sqnr.precision_from_dtypes(np.float32, "<U4"),
        sqnr.PrecisionSpec(),
    )
    # Structured and subarray dtypes have names that np.dtype cannot parse.
    structured = np.dtype([("a", "<f4")])
    subarray = np.dtype(("<f4", (2,)))
    for dt in (structured, subarray):
      self.assertEqual(
          sqnr.precision_from_dtypes(
              np.float32, dt, accumulator_dtype=dt, reduction_length=8
          ),
          sqnr.PrecisionSpec(reduction_length=8),
      )

  def test_non_numeric_input_dtypes_add_no_operand_source(self):
    # The names of structured and subarray dtypes are not valid np.dtype
    # arguments. Such inputs, like object and str inputs, add no rounding
    # source.
    non_numeric = (
        np.dtype([("a", "<f2")]),
        np.dtype(("<f2", (4,))),
        np.dtype((ml_dtypes.bfloat16, (2,))),
        np.dtype(object),
        np.dtype("<U3"),
    )
    spec = sqnr.precision_from_dtypes(
        np.float32,
        np.float32,
        input_dtypes=(np.float16, *non_numeric, ml_dtypes.bfloat16),
    )
    self.assertEqual(spec.operand_dtypes, ("float16", "bfloat16"))

  @parameterized.named_parameters(
      ("operand", dict(operand_dtypes=(np.dtype(np.int8),))),
      ("output", dict(output_dtype=ml_dtypes.bfloat16)),
      ("accumulator", dict(accumulator_dtype=np.float16)),
  )
  def test_dtype_objects_raise(self, kwargs):
    with self.assertRaisesRegex(TypeError, "precision_from_dtypes"):
      sqnr.PrecisionSpec(**kwargs)

  def test_wide_dtypes_give_default_floor(self):
    spec = sqnr.precision_from_dtypes(
        "float64", "float32", input_dtypes=("float32", np.float64)
    )
    self.assertEqual(
        spec, sqnr.PrecisionSpec(operand_dtypes=(), output_dtype="float32")
    )
    self.assertEqual(
        sqnr.resolve_threshold(sqnr.SqnrConfig(), spec),
        (sqnr.DEFAULT_MIN_SQNR_DB, sqnr.THRESHOLD_SOURCE_DEFAULT),
    )

  def test_floor_follows_candidate_not_reference(self):
    # The reference dtype is not a rounding source of the candidate.
    th_f32_ref, _ = sqnr.resolve_threshold(
        sqnr.SqnrConfig(), sqnr.precision_from_dtypes("float32", "bfloat16")
    )
    th_bf16_ref, src = sqnr.resolve_threshold(
        sqnr.SqnrConfig(), sqnr.precision_from_dtypes("bfloat16", "bfloat16")
    )
    self.assertEqual(th_f32_ref, th_bf16_ref)
    self.assertEqual(src, "auto:bfloat16:55.6=55.6dB-6dB")

  def test_block_scaled_and_integer_inputs(self):
    spec = sqnr.precision_from_dtypes(
        "float32", "float32", input_dtypes=("MXFP4", "int8", ml_dtypes.int4)
    )
    self.assertEqual(spec.operand_dtypes, ("mxfp4", "int8", "int4"))
    # Integer operands make AUTO fall back to the default floor.
    self.assertEqual(
        sqnr.resolve_threshold(sqnr.SqnrConfig(), spec)[0],
        sqnr.DEFAULT_MIN_SQNR_DB,
    )
    # Booleans are masks, not rounding sources.
    self.assertEqual(
        sqnr.precision_from_dtypes(
            "float32", "float32", input_dtypes=(np.bool_,)
        ).operand_dtypes,
        (),
    )

  @parameterized.parameters("int32", "int64", "uint32", "uint64")
  def test_wide_integer_inputs_keep_the_auto_floor(self, int_name):
    # Indices, lengths and group sizes of 32 bits and up are exact. They are
    # not rounding sources, so they must not move the floor of a bf16 matmul.
    bf16_only = sqnr.precision_from_dtypes(
        "float32", "bfloat16", input_dtypes=("bfloat16", "bfloat16")
    )
    floor = sqnr.resolve_threshold(sqnr.SqnrConfig(), bf16_only)
    self.assertStartsWith(floor[1], "auto:")
    spec = sqnr.precision_from_dtypes(
        "float32", "bfloat16", input_dtypes=("bfloat16", "bfloat16", int_name)
    )
    self.assertEqual(spec, bf16_only)
    # A spec built by hand with the integer name gives the same floor, with
    # no warning.
    hand = sqnr.PrecisionSpec(
        operand_dtypes=(int_name, "bfloat16", "bfloat16"),
        output_dtype="bfloat16",
    )
    self.assertEqual(sqnr.resolve_threshold(sqnr.SqnrConfig(), hand), floor)
    ref = np.random.default_rng(0).standard_normal((32, 64))
    self.assertEqual(sqnr.compute_sqnr(ref, ref, precision=hand).warnings, ())
    # A 16-bit integer is narrower than float32 and stays an operand.
    self.assertEqual(
        sqnr.precision_from_dtypes(
            "float32", "bfloat16", input_dtypes=("bfloat16", "int16")
        ).operand_dtypes,
        ("bfloat16", "int16"),
    )

  def test_rejects_unknown_dtype(self):
    with self.assertRaises(TypeError):
      sqnr.precision_from_dtypes("float32", "not_a_dtype")

  def test_rejects_a_bare_string_of_operand_dtypes(self):
    # A str is iterable, so it would become one name per character.
    names: Any = "bfloat16"  # Wrong on purpose: not a tuple.
    with self.assertRaisesRegex(TypeError, "sequence of dtype names"):
      sqnr.PrecisionSpec(operand_dtypes=names)

  def test_rejects_none_in_operand_dtypes(self):
    names: Any = ("bfloat16", None)  # Wrong on purpose: holds None.
    with self.assertRaisesRegex(TypeError, "operand_dtypes"):
      sqnr.PrecisionSpec(operand_dtypes=names)

  @parameterized.named_parameters(
      ("zero", 0),
      ("negative", -1),
      ("float", 64.5),
      ("integral_float", 64.0),
      ("str", "64"),
      ("bool", True),
      ("numpy_bool", np.True_),
  )
  def test_rejects_bad_reduction_length(self, k):
    with self.assertRaisesRegex(ValueError, "reduction_length"):
      sqnr.PrecisionSpec(accumulator_dtype="bfloat16", reduction_length=k)
    with self.assertRaisesRegex(ValueError, "reduction_length"):
      sqnr.precision_from_dtypes(
          "float32", "float32", accumulator_dtype="bfloat16", reduction_length=k
      )

  def test_accepts_numpy_int_reduction_length_as_int(self):
    # np.int64 is not an int subclass, so the type checker rejects it. The
    # spec must still accept it at run time and store it as an int.
    spec = sqnr.PrecisionSpec(
        accumulator_dtype="bfloat16",
        reduction_length=np.int64(64),  # pyrefly: ignore[bad-argument-type]
    )
    self.assertIs(type(spec.reduction_length), int)
    self.assertEqual(spec.reduction_length, 64)
    self.assertIsNone(sqnr.PrecisionSpec().reduction_length)

  @parameterized.named_parameters(
      ("zero", 0),
      ("negative", -1),
      ("above_max", sqnr.MAX_CHAINED_ROUNDINGS + 1),
      ("float", 4.0),
      ("str", "4"),
      ("none", None),
      ("bool", True),
      ("numpy_bool", np.True_),
  )
  def test_rejects_bad_chained_roundings(self, stages):
    with self.assertRaisesRegex(ValueError, "chained_roundings"):
      sqnr.PrecisionSpec(output_dtype="bfloat16", chained_roundings=stages)

  def test_accepts_numpy_int_chained_roundings_as_int(self):
    # np.int64 is not an int subclass, so the type checker rejects it. The
    # spec must still accept it at run time and store it as an int.
    spec = sqnr.PrecisionSpec(
        output_dtype="bfloat16",
        chained_roundings=np.int64(64),  # pyrefly: ignore[bad-argument-type]
    )
    self.assertIs(type(spec.chained_roundings), int)
    self.assertEqual(spec.chained_roundings, sqnr.MAX_CHAINED_ROUNDINGS)
    self.assertEqual(sqnr.PrecisionSpec().chained_roundings, 1)


class LeafRulesTest(parameterized.TestCase):

  @parameterized.parameters(
      ml_dtypes.int4, ml_dtypes.uint4, ml_dtypes.int2, ml_dtypes.uint2
  )
  def test_narrow_integers_are_discrete(self, dt):
    ref = np.array([0, 1, 1, 0], dtype=dt)
    rep = _gate(ref.copy(), ref)
    self.assertEqual(rep.status, sqnr.STATUS_DISCRETE_EXACT)
    self.assertTrue(rep.passed)
    bad = np.array([0, 1, 0, 0], dtype=dt)
    rep_bad = _gate(bad, ref)
    self.assertEqual(rep_bad.status, sqnr.STATUS_DISCRETE_MISMATCH)
    self.assertFalse(rep_bad.passed)
    self.assertEqual(rep_bad.failed_reasons, ("output: discrete mismatch",))

  def test_discrete_dtype_mismatch(self):
    rep = _gate(
        np.array([0, 1, 2], ml_dtypes.uint4),
        np.array([0, 1, 2], ml_dtypes.int4),
    )
    self.assertEqual(rep.status, sqnr.STATUS_DTYPE_MISMATCH)
    self.assertFalse(rep.passed)
    rep_f = _gate(np.array([1.0, 2.0], np.float32), np.array([1, 2], np.int32))
    self.assertEqual(rep_f.status, sqnr.STATUS_DTYPE_MISMATCH)

  def test_int32_and_bool(self):
    self.assertEqual(
        _gate(np.array([1, 3], np.int32), np.array([1, 2], np.int32)).status,
        sqnr.STATUS_DISCRETE_MISMATCH,
    )
    self.assertEqual(
        _gate(np.array([1, 2], np.int32), np.array([1, 2], np.int32)).status,
        sqnr.STATUS_DISCRETE_EXACT,
    )
    self.assertEqual(
        _gate(np.array([True, False]), np.array([True, False])).status,
        sqnr.STATUS_DISCRETE_EXACT,
    )

  def test_integer_warning_skips_discrete_leaves(self):
    # The discrete rule needs an exact match and does not use the floor, so
    # the integer-format warning is left out.
    spec = sqnr.PrecisionSpec(operand_dtypes=("int8",), output_dtype="int8")
    q = np.random.default_rng(5).integers(-100, 100, (16, 32)).astype(np.int8)
    rep = sqnr.compute_sqnr(q.copy(), q, precision=spec)
    self.assertEqual(rep.status, sqnr.STATUS_DISCRETE_EXACT)
    self.assertEqual(rep.warnings, ())
    # A float reference with an int8 candidate also takes the discrete rule.
    rep_mix = sqnr.compute_sqnr(q, q.astype(np.float32), precision=spec)
    self.assertEqual(rep_mix.status, sqnr.STATUS_DTYPE_MISMATCH)
    self.assertEqual(rep_mix.warnings, ())
    rep_dt = sqnr.compute_sqnr(
        q.copy(), q, precision=sqnr.precision_from_dtypes(np.int8, np.int8)
    )
    self.assertEqual(rep_dt.warnings, ())
    # A float leaf with the same spec keeps the warning.
    ref = q.astype(np.float32)
    self.assertLen(sqnr.compute_sqnr(ref, ref, precision=spec).warnings, 1)

  @parameterized.named_parameters(
      ("object_reference", object, np.float32),
      ("str_reference", str, str),
      ("object_candidate", np.float32, object),
  )
  def test_non_numeric_leaf_is_dtype_mismatch(self, ref_dt, cand_dt):
    # A non-numeric dtype fails on the dtype rule, not with an exception
    # from the default PrecisionSpec.
    ref = np.array([1.0, 2.0], np.float32).astype(ref_dt)
    cand = np.array([1.0, 2.0], np.float32).astype(cand_dt)
    for cfg in (sqnr.SqnrConfig(), sqnr.SqnrConfig.six_gate_v1()):
      rep = sqnr.audit_leaf([(ref, cand)], config=cfg)
      self.assertEqual(rep.status, sqnr.STATUS_DTYPE_MISMATCH, cfg.gate_math)
      self.assertFalse(rep.passed)

  def test_complex_and_real_mix_is_dtype_mismatch(self):
    rep = _gate(np.ones(4, np.complex64), np.ones(4, np.float32))
    self.assertEqual(rep.status, sqnr.STATUS_DTYPE_MISMATCH)

  @parameterized.named_parameters(
      ("int_shard", np.int32, np.int32),
      ("int_candidate", np.float32, np.int32),
      ("complex_shard", np.complex64, np.complex64),
      ("complex_candidate", np.float32, np.complex64),
      ("other_float_shard", np.float16, np.float16),
      ("other_float_candidate", np.float32, np.float16),
  )
  def test_every_shard_dtype_is_checked(self, ref_dt, cand_dt):
    rng = np.random.default_rng(4)
    sh0 = rng.standard_normal((8, 16)).astype(np.float32)
    sh1 = rng.integers(-3, 3, (8, 16))
    pairs = [(sh0, sh0.copy()), (sh1.astype(ref_dt), sh1.astype(cand_dt))]
    for cfg in (sqnr.SqnrConfig(), sqnr.SqnrConfig.six_gate_v1()):
      rep = sqnr.audit_leaf(pairs, config=cfg)
      self.assertEqual(rep.status, sqnr.STATUS_DTYPE_MISMATCH, cfg.gate_math)
      self.assertEqual(rep.failed_reasons, ("output: dtype mismatch",))

  def test_discrete_shards_are_all_compared(self):
    sh0 = np.arange(12, dtype=np.int32).reshape(3, 4)
    sh1 = np.arange(8, dtype=np.int32).reshape(2, 4)
    bad = sh1.copy()
    bad[1, 2] += 1
    self.assertEqual(
        sqnr.audit_leaf([(sh0, sh0.copy()), (sh1, sh1.copy())]).status,
        sqnr.STATUS_DISCRETE_EXACT,
    )
    self.assertEqual(
        sqnr.audit_leaf([(sh0, sh0.copy()), (sh1, bad)]).status,
        sqnr.STATUS_DISCRETE_MISMATCH,
    )

  def test_input_view_with_mixed_shard_dtypes_is_skipped(self):
    rng = np.random.default_rng(5)
    sh0 = rng.standard_normal((16, 32)).astype(np.float32)
    sh1 = rng.standard_normal((16, 32)).astype(np.float32)
    views = [
        [sh0, sh1.astype(np.complex64)],
        [sh0, sh1.astype(np.float16)],
        [sh0, np.round(sh1).astype(np.int32)],
    ]
    for cfg in (sqnr.SqnrConfig(), sqnr.SqnrConfig.six_gate_v1()):
      rep = sqnr.audit_leaf(
          [(sh0, _bf16(sh0, np.float32)), (sh1, _bf16(sh1, np.float32))],
          config=cfg,
          precision=sqnr.PrecisionSpec(output_dtype="bfloat16"),
          input_views=views,
      )
      self.assertEqual(rep.status, sqnr.STATUS_OK, cfg.gate_math)
      self.assertIsNone(rep.min_delta_sqnr_db, cfg.gate_math)

  def test_shape_mismatch(self):
    rep = _gate(np.ones((4, 4)), np.ones((4, 5)))
    self.assertEqual(rep.status, sqnr.STATUS_SHAPE_MISMATCH)
    self.assertFalse(rep.passed)
    rep_sh = sqnr.audit_leaf(
        [(np.ones((2, 4)), np.ones((2, 4))), (np.ones((2, 4)), np.ones(8))]
    )
    self.assertEqual(rep_sh.status, sqnr.STATUS_SHAPE_MISMATCH)

  def test_empty_and_all_nan_have_no_finite_elements(self):
    self.assertEqual(
        _gate(np.zeros((0, 3)), np.zeros((0, 3))).status,
        sqnr.STATUS_NO_FINITE_ELEMENTS,
    )
    rep = _gate(np.full(4, np.nan), np.full(4, np.nan))
    self.assertEqual(rep.status, sqnr.STATUS_NO_FINITE_ELEMENTS)
    self.assertTrue(rep.passed)
    self.assertEqual(sqnr.audit_leaf([]).status, sqnr.STATUS_NO_FINITE_ELEMENTS)

  @parameterized.named_parameters(
      ("nan_moves", [np.nan, 1.0, 2.0], [1.0, np.nan, 2.0]),
      ("inf_sign", [np.inf, 1.0, 2.0], [-np.inf, 1.0, 2.0]),
      ("inf_vs_nan", [np.inf, 1.0, 2.0], [np.nan, 1.0, 2.0]),
      ("finite_vs_nan", [0.5, 1.0, 2.0], [np.nan, 1.0, 2.0]),
  )
  def test_non_finite_mask_mismatch(self, cand, ref):
    rep = _gate(np.array(cand), np.array(ref))
    self.assertEqual(rep.status, sqnr.STATUS_NON_FINITE_MISMATCH)
    self.assertFalse(rep.passed)
    self.assertEqual(rep.failed_reasons, ("output: non finite mask",))

  def test_matching_non_finite_values_are_ignored(self):
    ref = np.array([np.nan, np.inf, -np.inf, 1.0, 2.0])
    rep = _gate(ref.copy(), ref)
    self.assertEqual(rep.status, sqnr.STATUS_EXACT)
    self.assertTrue(rep.passed)

  def test_zero_reference_uses_atol(self):
    z_ref = np.zeros((8, 8), np.float32)
    z_tiny = np.full((8, 8), 1e-9, np.float32)
    self.assertFalse(_gate(z_tiny, z_ref).passed)
    rep_z = _gate(z_tiny, z_ref, atol=1e-5)
    self.assertTrue(rep_z.passed)
    self.assertEqual(rep_z.status, sqnr.STATUS_ZERO_SIGNAL)
    self.assertEqual(rep_z.failed_reasons, ())
    rep_zb = _gate(np.full((8, 8), 1e-3, np.float32), z_ref, atol=1e-5)
    self.assertFalse(rep_zb.passed)
    self.assertEqual(rep_zb.status, sqnr.STATUS_ZERO_SIGNAL)
    self.assertEqual(
        rep_zb.failed_reasons, ("output: nonzero error on zero reference",)
    )
    self.assertFalse(_gate(z_tiny, z_ref, atol=float("nan")).passed)
    self.assertFalse(_gate(z_tiny, z_ref, atol=-1.0).passed)
    self.assertEqual(_gate(z_ref, z_ref).status, sqnr.STATUS_EXACT)

  def test_zero_reference_complex_uses_modulus(self):
    zc_ref = np.zeros(8, np.complex64)
    self.assertTrue(
        _gate(np.full(8, 0.9e-5 + 0j, np.complex64), zc_ref, atol=1e-5).passed
    )
    self.assertFalse(
        _gate(
            np.full(8, 0.8e-5 + 0.8e-5j, np.complex64), zc_ref, atol=1e-5
        ).passed
    )

  def test_exact_match(self):
    ref = np.random.default_rng(0).standard_normal((16, 16))
    rep = _gate(ref.copy(), ref)
    self.assertEqual(rep.status, sqnr.STATUS_EXACT)
    self.assertEqual(rep.peak_error_rms_ratio, 0.0)
    self.assertIsNone(rep.sqnr_db)
    self.assertIsNone(sqnr.compute_sqnr(ref, ref).peak_error_rms_ratio)

  def test_constant_leaf_has_no_centered_snr(self):
    rep = _gate(np.ones((4, 4), np.float32), np.ones((4, 4), np.float32))
    self.assertTrue(rep.passed)
    self.assertIsNone(rep.centered_snr_db)

  def test_junk_input_views_are_skipped(self):
    rng = np.random.default_rng(3)
    ref = rng.standard_normal((16, 16))
    views = [
        ["cfg"],
        [None],
        [np.int32(3)],
        [np.ones((4, 4))],
        [ref, ref],
        [np.ones((16, 16), np.complex64)],
    ]
    rep = sqnr.audit_leaf(
        [(ref, ref * 1.00001)],
        config=sqnr.SqnrConfig.six_gate_v1(),
        input_views=views,
    )
    self.assertTrue(rep.passed)
    self.assertIsNone(rep.min_delta_sqnr_db)


class CoreMetricsTest(parameterized.TestCase):

  def test_metrics_match_direct_formulas(self):
    rng = np.random.default_rng(5)
    ref = rng.standard_normal((64, 48))
    cand = 0.9 * ref + 1e-3 * rng.standard_normal(ref.shape)
    rep = sqnr.compute_sqnr(cand, ref, config=sqnr.SqnrConfig(min_sqnr_db=10))
    e = cand - ref
    scale = np.dot(cand.ravel(), ref.ravel()) / np.dot(ref.ravel(), ref.ravel())
    resid = cand - scale * ref
    self.assertAlmostEqual(  # pyrefly: ignore[no-matching-overload]
        rep.sqnr_db, 10 * np.log10(np.sum(ref**2) / np.sum(e**2)), places=9
    )
    self.assertAlmostEqual(_nn(rep.best_fit_scale), scale, places=12)
    self.assertAlmostEqual(  # pyrefly: ignore[no-matching-overload]
        rep.si_snr_db,
        10 * np.log10(np.sum((scale * ref) ** 2) / np.sum(resid**2)),
        places=6,
    )
    self.assertAlmostEqual(
        _nn(rep.cosine_similarity),
        np.dot(cand.ravel(), ref.ravel())
        / np.linalg.norm(cand)
        / np.linalg.norm(ref),
        places=12,
    )
    self.assertGreater(_nn(rep.si_snr_db), 55.0)
    self.assertLess(_nn(rep.sqnr_db), 21.0)
    self.assertTrue(rep.passed)
    self.assertEqual(rep.failed_reasons, ())

  @parameterized.named_parameters(
      ("tiny_uniform", np.full(2, 8e-9), np.ones(2)),
      (
          "tiny_one_sided",
          np.array([6e-9, 0.0], np.float32),
          np.ones(2, np.float32),
      ),
      (
          "below_float64_eps",
          np.full(64, 1e-8, np.float32),
          np.full(64, 1e10, np.float32),
      ),
      ("near_scale", np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.1])),
  )
  def test_metrics_for_small_candidate(self, cand, ref):
    # The direct sums keep the candidate energy when |c| << |y|: the
    # rebuilt form |y|**2 + 2<e, y> + |e|**2 cancels to 0 or goes negative.
    rep = sqnr.compute_sqnr(cand, ref)
    cand, ref = cand.astype(np.float64), ref.astype(np.float64)
    cy, cc, yy = np.dot(cand, ref), np.dot(cand, cand), np.dot(ref, ref)
    scale = cy / yy
    resid = np.sum(np.square(cand - scale * ref))
    self.assertAlmostEqual(_nn(rep.best_fit_scale) / scale, 1.0, delta=1e-12)
    cos = _nn(rep.cosine_similarity)
    self.assertLessEqual(cos, 1.0)
    self.assertAlmostEqual(cos, cy / np.sqrt(cc * yy), delta=1e-12)
    if resid > 1e-12 * scale * scale * yy:
      self.assertAlmostEqual(
          _nn(rep.si_snr_db),
          10 * np.log10(scale * scale * yy / resid),
          delta=1e-9,
      )
    elif rep.si_snr_db is not None:
      # c is an exact multiple of y: only float64 rounding is left.
      self.assertGreater(rep.si_snr_db, 140.0)

  @parameterized.named_parameters(
      ("subnormal_candidate", np.array([3.2e-162, 0.0]), np.ones(2)),
      ("subnormal_reference", np.ones(2), np.array([3.2e-162, 0.0])),
  )
  def test_metrics_for_subnormal_energy(self, cand, ref):
    # One energy is subnormal after the prescale, so |y|**2 * |c|**2 rounds
    # to 0. The metrics must stay defined and in range, not raise.
    rep = sqnr.compute_sqnr(cand, ref)
    if rep.cosine_similarity is not None:
      self.assertBetween(rep.cosine_similarity, -1.0, 1.0)
    if rep.si_snr_db is not None:
      self.assertFalse(math.isnan(rep.si_snr_db))

  def test_complex_metrics(self):
    rng = np.random.default_rng(6)
    ref = (rng.standard_normal(256) + 1j * rng.standard_normal(256)).astype(
        np.complex64
    )
    cand = (ref + 1e-3 * rng.standard_normal(256)).astype(np.complex64)
    rep = sqnr.compute_sqnr(cand, ref)
    r64, c64 = ref.astype(np.complex128), cand.astype(np.complex128)
    expect = 10 * np.log10(
        np.sum(np.abs(r64) ** 2) / np.sum(np.abs(c64 - r64) ** 2)
    )
    self.assertAlmostEqual(rep.sqnr_db, expect, places=6)

  def test_report_only_mode_has_no_check_metrics(self):
    rng = np.random.default_rng(8)
    ref = rng.standard_normal((32, 32))
    rep = sqnr.compute_sqnr(np.zeros_like(ref) + 1e-9, ref)
    self.assertFalse(rep.passed)
    self.assertIsNone(rep.min_block_sqnr_db)
    self.assertLen(rep.failed_reasons, 1)
    self.assertStartsWith(rep.failed_reasons[0], "output: sqnr_db")

  def test_to_dict_and_merge(self):
    rng = np.random.default_rng(9)
    ref = rng.standard_normal((32, 32))
    good = sqnr.compute_sqnr(_bf16(ref, np.float64), ref, path="a")
    bad = sqnr.compute_sqnr(ref * 0.5, ref, path="b")
    exact = sqnr.compute_sqnr(ref, ref, path="c")
    d = bad.to_dict()
    self.assertEqual(d["sqnr_status"], sqnr.STATUS_OK)
    self.assertNotIn("status", d)
    self.assertIsInstance(d["failed_reasons"], list)
    self.assertIsInstance(d["warnings"], list)
    merged = sqnr.merge_reports([good, bad.to_dict(), exact])
    self.assertFalse(merged["passed"])
    self.assertEqual(merged["sqnr_status"], sqnr.STATUS_OK)
    self.assertAlmostEqual(merged["sqnr_db"], bad.sqnr_db)
    self.assertEqual(merged["failed_reasons"], list(bad.failed_reasons))
    self.assertEqual(merged["warnings"], [])
    self.assertEqual(
        sqnr.merge_reports([exact, {"sqnr_status": "dtype_mismatch"}])[
            "sqnr_status"
        ],
        sqnr.STATUS_DTYPE_MISMATCH,
    )
    self.assertEqual(sqnr.merge_reports([])["sqnr_status"], sqnr.STATUS_EXACT)


class OracleTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.truth = np.random.default_rng(12).standard_normal((64, 128))

  def _noisy(self, snr_db: float, seed: int) -> np.ndarray:
    """Returns truth plus independent noise at snr_db against truth."""
    rng = np.random.default_rng(seed)
    rms = float(np.sqrt(np.mean(self.truth**2)))
    std = rms * 10.0 ** (-snr_db / 20.0)
    return self.truth + std * rng.standard_normal(self.truth.shape)

  def test_reference_above_floor_removes_false_failure(self):
    ref = _bf16(self.truth, np.float64)  # About 55.6 dB.
    cand = self._noisy(55.6, seed=20)  # Independent error of the same size.
    cfg = sqnr.SqnrConfig(min_sqnr_db=54.0)
    # Against the lossy reference alone, both errors add (about 52.6 dB).
    self.assertFalse(sqnr.compute_sqnr(cand, ref, config=cfg).passed)
    rep = sqnr.compute_sqnr(cand, ref, oracle=self.truth, config=cfg)
    self.assertTrue(rep.passed, rep)
    self.assertAlmostEqual(_nn(rep.reference_oracle_sqnr_db), 55.6, delta=0.5)
    self.assertGreater(_nn(rep.oracle_sqnr_db), 54.0)
    self.assertEqual(rep.warnings, ())

  def test_reference_below_floor_fails_closed(self):
    # A good candidate (float16, about 73.7 dB) with a reference that is
    # below the floor fails: the reference cannot vouch for it.
    ref = _bf16(self.truth, np.float64)  # About 55.6 dB.
    cand = _cast(self.truth, np.float16, np.float64)
    cfg = sqnr.SqnrConfig(min_sqnr_db=60.0)
    rep = sqnr.compute_sqnr(cand, ref, oracle=self.truth, config=cfg)
    self.assertFalse(rep.passed)
    self.assertGreater(_nn(rep.oracle_delta_db), 15.0)
    self.assertLen(rep.failed_reasons, 1)
    self.assertStartsWith(
        rep.failed_reasons[0], "output: reference_below_floor:"
    )

  def test_lossy_reference_does_not_vouch_for_bad_candidate(self):
    # Candidate 17.5 dB, reference 20 dB, floor 45 dB. The candidate is
    # within 3 dB of the reference, but the reference is below the floor.
    ref = self._noisy(20.0, seed=21)
    cand = self._noisy(17.5, seed=22)
    rep = sqnr.audit_leaf(
        [(ref, cand)],
        config=sqnr.SqnrConfig(min_sqnr_db=45.0),
        oracle_pairs=[self.truth],
    )
    self.assertFalse(rep.passed)
    self.assertAlmostEqual(_nn(rep.reference_oracle_sqnr_db), 20.0, delta=0.2)
    self.assertAlmostEqual(_nn(rep.oracle_sqnr_db), 17.5, delta=0.2)
    self.assertTrue(
        any("reference_below_floor" in r for r in rep.failed_reasons),
        rep.failed_reasons,
    )

  def test_honest_bf16_candidate_against_f32_reference_passes(self):
    ref = _cast(self.truth, np.float32)
    cand = _bf16(self.truth)
    spec = sqnr.precision_from_dtypes(ref.dtype, cand.dtype)
    rep = sqnr.audit_leaf(
        [(ref, cand)], precision=spec, oracle_pairs=[self.truth]
    )
    self.assertTrue(rep.passed, rep)
    self.assertAlmostEqual(_nn(rep.threshold_db), 55.6 - 6.0, delta=0.05)
    self.assertGreater(_nn(rep.reference_oracle_sqnr_db), 140.0)
    self.assertAlmostEqual(_nn(rep.oracle_sqnr_db), 55.6, delta=0.5)
    self.assertEqual(rep.warnings, ())

  def test_candidate_worse_than_reference_and_floor_fails(self):
    ref = _cast(self.truth, np.float16, np.float64)
    cand = _cast(self.truth, ml_dtypes.float8_e4m3fn, np.float64)
    rep = sqnr.compute_sqnr(
        cand, ref, oracle=self.truth, config=sqnr.SqnrConfig(min_sqnr_db=45.0)
    )
    self.assertFalse(rep.passed)
    self.assertEqual(rep.warnings, ())
    self.assertLess(_nn(rep.oracle_delta_db), -3.0)
    self.assertEqual(
        rep.failed_reasons,
        (f"output: oracle_sqnr_db {rep.oracle_sqnr_db:.2f} < 45.00",),
    )

  def test_shared_error_fails_when_reference_below_floor(self):
    ref = self.truth.copy()
    ref[:8] = 0.0  # A bug that the reference shares with the candidate.
    rng = np.random.default_rng(13)
    cand = ref * (1.0 + 1e-6 * rng.standard_normal(ref.shape))
    rep = sqnr.compute_sqnr(
        cand, ref, oracle=self.truth, config=sqnr.SqnrConfig(min_sqnr_db=45.0)
    )
    self.assertFalse(rep.passed)
    self.assertLess(_nn(rep.reference_oracle_sqnr_db), 45.0)
    self.assertLess(_nn(rep.oracle_sqnr_db), 45.0)
    self.assertEqual(
        rep.failed_reasons,
        (
            (
                "output: reference_below_floor: reference_oracle_sqnr_db"
                f" {rep.reference_oracle_sqnr_db:.2f} < 45.00"
            ),
        ),
    )
    merged = sqnr.merge_reports([rep])
    self.assertFalse(merged["passed"])
    self.assertEqual(merged["failed_reasons"], list(rep.failed_reasons))

  def test_non_finite_oracle_fails_closed(self):
    # A 20 dB candidate with a 45 dB floor. The oracle has no finite element,
    # so it cannot grade the leaf. The leaf must fail, not pass with +inf dB.
    ref = self.truth.copy()
    cand = self._noisy(20.0, seed=23)
    for strict in (False, True):
      # audit_leaf keeps `strict`. compute_sqnr would set strict=False.
      rep = sqnr.audit_leaf(
          [(ref, cand)],
          oracle_pairs=[np.full_like(self.truth, np.nan)],
          config=sqnr.SqnrConfig(min_sqnr_db=45.0, strict=strict),
      )
      self.assertFalse(rep.passed, strict)
      self.assertTrue(
          any("oracle_non_finite" in r for r in rep.failed_reasons),
          rep.failed_reasons,
      )

  def test_partly_non_finite_oracle_fails_closed(self):
    oracle = self.truth.copy()
    oracle[3, 7] = np.inf
    ref = _cast(self.truth, np.float32)
    rep = sqnr.compute_sqnr(_bf16(self.truth), ref, oracle=oracle)
    self.assertFalse(rep.passed)
    self.assertEqual(
        rep.failed_reasons,
        (
            (
                "output: oracle_non_finite: 1 components where the reference"
                " and the candidate are finite"
            ),
        ),
    )

  def test_bit_exact_candidate_still_checks_the_oracle(self):
    # The reference is 6 dB from the oracle. A candidate equal to it gets no
    # pass from the exact path: the reference cannot vouch for it.
    ref = 0.5 * self.truth
    rep = sqnr.compute_sqnr(
        ref.copy(), ref, oracle=self.truth, config=sqnr.SqnrConfig()
    )
    self.assertEqual(rep.status, sqnr.STATUS_EXACT)
    self.assertFalse(rep.passed)
    self.assertAlmostEqual(_nn(rep.reference_oracle_sqnr_db), 6.02, delta=0.01)
    self.assertStartsWith(
        rep.failed_reasons[0], "output: reference_below_floor:"
    )

  def test_bit_exact_candidate_with_a_good_reference_passes(self):
    ref = _cast(self.truth, np.float32)
    rep = sqnr.compute_sqnr(ref.copy(), ref, oracle=self.truth)
    self.assertEqual(rep.status, sqnr.STATUS_EXACT)
    self.assertTrue(rep.passed, rep)
    self.assertGreater(_nn(rep.reference_oracle_sqnr_db), 140.0)

  def test_all_zero_outputs_still_check_the_oracle(self):
    zeros = np.zeros_like(self.truth)
    rep = sqnr.compute_sqnr(zeros, zeros, oracle=self.truth)
    self.assertEqual(rep.status, sqnr.STATUS_EXACT)
    self.assertFalse(rep.passed)
    self.assertStartsWith(
        rep.failed_reasons[0], "output: reference_below_floor:"
    )
    self.assertTrue(
        sqnr.compute_sqnr(zeros, zeros, oracle=np.zeros_like(zeros)).passed
    )

  def test_zero_oracle_and_reference_use_atol(self):
    zeros = np.zeros_like(self.truth)
    cand = zeros.copy()
    cand[3, 5] = 1e-7
    rep = sqnr.compute_sqnr(cand, zeros, oracle=zeros, atol=1e-6)
    self.assertEqual(rep.status, sqnr.STATUS_ZERO_SIGNAL)
    self.assertTrue(rep.passed, rep)
    self.assertIsNone(rep.oracle_sqnr_db)
    self.assertEqual(rep.failed_reasons, ())
    # Above atol, the allclose rule still fails the leaf.
    rep_far = sqnr.compute_sqnr(cand * 100.0, zeros, oracle=zeros, atol=1e-6)
    self.assertFalse(rep_far.passed)

  def test_zero_reference_with_nonzero_oracle_fails_within_atol(self):
    zeros = np.zeros_like(self.truth)
    cand = zeros.copy()
    cand[3, 5] = 1e-7
    rep = sqnr.compute_sqnr(cand, zeros, oracle=self.truth, atol=1e-6)
    self.assertEqual(rep.status, sqnr.STATUS_ZERO_SIGNAL)
    self.assertFalse(rep.passed)
    self.assertStartsWith(
        rep.failed_reasons[0], "output: reference_below_floor:"
    )

  def test_zero_oracle_with_non_finite_components_fails_within_atol(self):
    zeros = np.zeros_like(self.truth)
    cand = zeros.copy()
    cand[3, 5] = 1e-7
    oracle = zeros.copy()
    oracle[0, 0] = np.nan
    rep = sqnr.compute_sqnr(cand, zeros, oracle=oracle, atol=1e-6)
    self.assertFalse(rep.passed)
    self.assertStartsWith(rep.failed_reasons[0], "output: oracle_non_finite:")

  def test_shared_overflow_where_the_oracle_is_finite_fails_closed(self):
    ref = _cast(self.truth, np.float32)
    ref[3, 7] = np.inf
    cand = _bf16(ref)
    rep = sqnr.compute_sqnr(cand, ref, oracle=self.truth)
    self.assertEqual(rep.status, sqnr.STATUS_NON_FINITE_MISMATCH)
    self.assertFalse(rep.passed)
    self.assertEqual(
        rep.failed_reasons,
        (
            (
                "output: oracle_non_finite_mismatch: 1 components where the"
                " reference and the candidate are non-finite and the oracle"
                " is finite or of another kind"
            ),
        ),
    )
    # A NaN where the oracle has an Inf is another kind of value.
    ref[3, 7], oracle = np.nan, self.truth.copy()
    oracle[3, 7] = np.inf
    rep_kind = sqnr.compute_sqnr(_bf16(ref), ref, oracle=oracle)
    self.assertFalse(rep_kind.passed)
    self.assertStartsWith(
        rep_kind.failed_reasons[0], "output: oracle_non_finite_mismatch: 1 "
    )

  def test_all_non_finite_outputs_check_the_oracle_first(self):
    inf = np.full_like(self.truth, np.inf)
    rep = sqnr.compute_sqnr(inf, inf, oracle=self.truth)
    self.assertEqual(rep.status, sqnr.STATUS_NON_FINITE_MISMATCH)
    self.assertFalse(rep.passed)
    self.assertStartsWith(
        rep.failed_reasons[0],
        f"output: oracle_non_finite_mismatch: {self.truth.size} ",
    )
    # Without an oracle, the leaf has no finite element to grade.
    rep_none = sqnr.compute_sqnr(inf, inf)
    self.assertEqual(rep_none.status, sqnr.STATUS_NO_FINITE_ELEMENTS)
    self.assertTrue(rep_none.passed)
    rep_match = sqnr.compute_sqnr(inf, inf, oracle=inf)
    self.assertEqual(rep_match.status, sqnr.STATUS_NO_FINITE_ELEMENTS)
    self.assertTrue(rep_match.passed)

  def test_non_finite_values_matched_by_the_oracle_pass(self):
    ref = _cast(self.truth, np.float32)
    ref[3, 7], ref[5, 9] = np.inf, np.nan
    oracle = self.truth.copy()
    oracle[3, 7], oracle[5, 9] = np.inf, np.nan
    rep = sqnr.compute_sqnr(_bf16(ref), ref, oracle=oracle)
    self.assertEqual(rep.status, sqnr.STATUS_OK)
    self.assertTrue(rep.passed, rep)
    self.assertEqual(rep.failed_reasons, ())

  def test_oracle_shape_mismatch(self):
    rep = sqnr.compute_sqnr(self.truth, self.truth * 1.1, oracle=np.ones(3))
    self.assertEqual(rep.status, sqnr.STATUS_SHAPE_MISMATCH)

  def test_oracle_dtype_mismatch(self):
    ref = _cast(self.truth, np.float32)
    cand = _bf16(self.truth, np.float32)
    cplx = (ref + 1j * ref).astype(np.complex64)
    cases = [
        (cand, ref, self.truth.astype(np.complex128)),
        (cand, ref, np.round(self.truth).astype(np.int32)),
        (cplx * np.float32(1.001), cplx, self.truth),
    ]
    for c, r, oracle in cases:
      rep = sqnr.compute_sqnr(c, r, oracle=oracle)
      self.assertEqual(rep.status, sqnr.STATUS_DTYPE_MISMATCH, oracle.dtype)
      self.assertEqual(rep.failed_reasons, ("output: oracle dtype mismatch",))
    # The oracle may have another float precision than the leaf.
    rep_ok = sqnr.compute_sqnr(cand, ref, oracle=self.truth.astype(np.float32))
    self.assertEqual(rep_ok.status, sqnr.STATUS_OK)
    sh0, sh1 = ref[:32], ref[32:]
    rep_sh = sqnr.audit_leaf(
        [(sh0, sh0 * np.float32(1.001)), (sh1, sh1 * np.float32(1.001))],
        oracle_pairs=[self.truth[:32], self.truth[32:].astype(np.complex128)],
    )
    self.assertEqual(rep_sh.status, sqnr.STATUS_DTYPE_MISMATCH)


class TilingTest(absltest.TestCase):

  def test_custom_read_sees_one_tile_at_a_time(self):
    shape = (1024, 512)
    rng = np.random.default_rng(14)
    ref = rng.standard_normal(shape).astype(np.float32)
    cand = _bf16(ref, np.float32)
    x = rng.standard_normal(shape).astype(np.float32)
    sizes = []

    def read(a, sl):
      out = np.asarray(a[sl] if sl else a)
      sizes.append(out.size)
      return out

    rep = sqnr.audit_leaf(
        [(ref, cand)],
        config=sqnr.SqnrConfig.six_gate_v1(),
        input_views=[[x]],
        oracle_pairs=[ref.astype(np.float64)],
        read=read,
    )
    self.assertEqual(rep.status, sqnr.STATUS_OK)
    self.assertGreater(len(sizes), 16)
    self.assertLess(max(sizes), 2 * (1 << 17))
    self.assertNotIn(math.prod(shape), sizes)

  def test_lazy_transposed_view_reads_through_callback(self):
    rng = np.random.default_rng(15)
    x = rng.standard_normal((512, 512)).astype(np.float32)
    r_big = x.T + 1e-3 * rng.standard_normal((512, 512)).astype(np.float32)
    c_big = np.ascontiguousarray(x.T)
    sizes = []

    def read(a, sl):
      out = np.asarray(a[sl] if sl else a)
      sizes.append(out.size)
      return out

    rep = sqnr.audit_leaf(
        [(r_big, c_big)],
        config=sqnr.SqnrConfig.six_gate_v1(),
        input_views=[[x]],
        read=read,
    )
    self.assertFalse(rep.passed)
    self.assertTrue(
        any("min_delta_sqnr_db" in r for r in rep.failed_reasons),
        rep.failed_reasons,
    )
    self.assertLess(max(sizes), 2 * (1 << 17))
    self.assertEqual(rep, _gate(c_big, r_big, inputs=(x,)))

  def test_row_tiles_are_row_contiguous_and_block_aligned(self):
    align = math.lcm(32, *(b for _, b in sqnr.BLOCK_SCALED_FORMATS.values()))
    big = sqnr._TILE_ELEMENTS
    for shape in ((8192, 16384), (8, big), (8 * big, 2), (3, 2 * big + 37856)):
      tiles = sqnr._row_tile_slices(shape, 32)
      cover = np.zeros(shape, np.int8)
      for sl in tiles:
        rows, cols = (range(*s.indices(n)) for s, n in zip(sl, shape))
        self.assertGreaterEqual(len(rows), 2, msg=str(shape))
        self.assertGreaterEqual(len(cols), 2, msg=str(shape))
        self.assertLessEqual(len(rows) * len(cols), 1.5 * big + 3)
        if len(cols) < shape[1]:
          self.assertEqual(cols.start % align, 0, msg=str(shape))
          self.assertTrue(
              cols.stop == shape[1] or len(cols) % align == 0, msg=str(shape)
          )
        cover[sl] += 1
      self.assertTrue(np.all(cover == 1), msg=str(shape))
    # A row fits in a tile: each tile is full rows.
    for sl in sqnr._row_tile_slices((8192, 16384), 32):
      self.assertEqual(sl[1], slice(0, 16384))
    # The six_gate_v1 plan of the source harness stays as it was.
    legacy, _ = sqnr._tile_slices((8192, 16384), 32)
    self.assertEqual(legacy[0], (slice(None), slice(0, 16)))

  def test_honest_mxfp4_with_rows_wider_than_a_tile_passes(self):
    # 256 x 512 with 4096-element tiles: the old plan cut 16-column strips,
    # which split each 32-element scale block across two tiles.
    rng = np.random.default_rng(16)
    with mock.patch.object(sqnr, "_TILE_ELEMENTS", 4096):
      for seed in range(4):
        ref = np.clip(rng.standard_t(3, (256, 512)), -1e3, 1e3)
        ref = ref.astype(np.float32)
        blocks = ref.astype(np.float64).reshape(-1, 32)
        amax = np.max(np.abs(blocks), axis=1, keepdims=True)
        scale = np.ldexp(1.0, np.frexp(np.maximum(amax, 1e-300))[1] - 3)
        q = (blocks / scale).astype(ml_dtypes.float4_e2m1fn)
        cand = (q.astype(np.float64) * scale).reshape(ref.shape)
        rep = sqnr.audit_leaf(
            [(ref, cand.astype(np.float32))],
            precision=sqnr.PrecisionSpec(output_dtype="mxfp4"),
        )
        self.assertTrue(rep.passed, msg=f"{seed}: {rep.failed_reasons}")

  def test_peak_memory_is_bounded(self):
    for shape in ((2048, 2048), (32, 131072), (64, 50257), (33, 64, 64, 32)):
      big_r = (
          np.ones(shape, dtype=np.float32)
          + np.float32(0.01)
          * np.arange(shape[0], dtype=np.float32)[
              (slice(None),) + (None,) * (len(shape) - 1)
          ]
      )
      big_c = (big_r * np.float32(1.00001)).astype(np.float32)
      gc.collect()
      tracemalloc.start()
      try:
        rep = _gate(big_c, big_r)
        _, peak_bytes = tracemalloc.get_traced_memory()
      finally:
        tracemalloc.stop()
      self.assertTrue(rep.passed, msg=str(shape))
      self.assertLess(peak_bytes / big_r.size, 20.0, msg=str(shape))


class SixGateV1HonestTest(parameterized.TestCase):
  """Honest-precision cases that the preset must pass."""

  def test_honest_precisions_thin_axes_dc_sparse_and_state_leaves(self):
    rng = np.random.default_rng(11)
    ref = rng.standard_normal((128, 64))
    ref[0, :] = 1.3
    self.assertTrue(_gate(_bf16(ref), ref).passed)
    bcast = np.broadcast_to(rng.standard_normal((128, 1)), (128, 64)).copy()
    self.assertTrue(_gate(_bf16(bcast), bcast).passed)
    for shape, ax in (
        ((128, 128), 1),
        ((128, 128, 2), (1, 2)),
        ((128, 2), 1),
        ((2, 128), 1),
    ):
      orc = rng.standard_normal(shape)
      amax = np.max(np.abs(orc), axis=ax, keepdims=True)
      fp8x3 = (orc + rng.uniform(-1.0, 1.0, shape) * amax * 2.0**-9).astype(
          np.float32
      )
      self.assertTrue(_gate(fp8x3, orc).passed, msg=str(shape))
      a = rng.standard_normal((shape[0], 64)).astype(np.float32)
      b = rng.standard_normal((64, shape[-1])).astype(np.float32)
      self.assertTrue(
          _gate(_bf16_matmul(a, b), a @ b, min_sqnr_db=44.0).passed,
          msg=str(shape),
      )

    p = np.exp(rng.standard_normal((64, 512)))
    p /= p.sum(-1, keepdims=True)
    self.assertTrue(
        _gate(
            p.astype(np.float32).astype(np.float64).sum(-1).astype(np.float32),
            p.astype(np.float32).sum(-1),
        ).passed
    )
    logits = rng.standard_normal((16, 1024))
    lsm = logits - np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))
    sp_l = rng.standard_normal((8, 4096)) * 8.0
    sp_l -= np.max(sp_l, axis=-1, keepdims=True)
    sm_sp = np.exp(sp_l) / np.sum(np.exp(sp_l), axis=-1, keepdims=True)
    for orc in (
        5.0 + rng.standard_normal((64, 64)),
        100.0 + rng.standard_normal((128, 256)),
        lsm,
        sm_sp,
    ):
      self.assertTrue(_gate(_bf16(orc, np.float32), orc).passed)
    st = rng.standard_normal((32, 32)).astype(np.float32)
    self.assertTrue(
        _gate(np.nextafter(st, np.float32(np.inf)), st, inputs=(st,)).passed
    )
    r_res = (
        st.astype(np.float64) + 1e-2 * _gelu_np(st.astype(np.float64))
    ).astype(np.float32)
    self.assertTrue(_gate(_bf16(r_res, np.float32), r_res, inputs=(st,)).passed)
    self.assertFalse(_gate(st, r_res, inputs=(st,)).passed)
    bf16_ref = _bf16(ref)
    self.assertTrue(_gate(bf16_ref, bf16_ref).passed)
    bf16_pert = bf16_ref.copy()
    bf16_pert[0, 0] = ml_dtypes.bfloat16(1.3046875)
    rep_bf16 = _gate(bf16_pert, bf16_ref, min_sqnr_db=40.0)
    self.assertEqual(rep_bf16.status, sqnr.STATUS_OK)
    self.assertTrue(rep_bf16.passed)

  @parameterized.parameters(1000.0, 1000.5, 1001.0, 1002.0)
  def test_bf16_grid_phases(self, dc_off):
    rng = np.random.default_rng(int(dc_off * 2))
    orc_dc = dc_off + rng.standard_normal((128, 256))
    self.assertTrue(_gate(_bf16(orc_dc, np.float32), orc_dc).passed)
    for c_const in (dc_off, 1000.0, 1004.0):
      self.assertFalse(_gate(np.full_like(orc_dc, c_const), orc_dc).passed)
    half_rows_dc = orc_dc.copy()
    half_rows_dc[:64, :] = dc_off
    rep_hr = _gate(half_rows_dc, orc_dc)
    self.assertFalse(rep_hr.passed)
    self.assertGreater(_nn(rep_hr.min_ac_snr_db), 50.0)
    self.assertTrue(
        any("macro_corr_snr_db" in r for r in rep_hr.failed_reasons),
        rep_hr.failed_reasons,
    )
    half_cols_dc = orc_dc.copy()
    half_cols_dc[:, :128] = dc_off
    self.assertFalse(_gate(half_cols_dc, orc_dc).passed)

  def test_quiet_rows_and_complex_rounding(self):
    rng = np.random.default_rng(23)
    r_qrow = rng.standard_normal((128, 128)).astype(np.float32)
    r_qrow[0, :] = (1e-5 * rng.standard_normal(128)).astype(np.float32)
    c_qrow = r_qrow + (1e-5 * rng.standard_normal((128, 128))).astype(
        np.float32
    )
    self.assertTrue(_gate(c_qrow, r_qrow).passed)
    r_bf_q = _bf16(r_qrow)
    c_bf_q = r_bf_q.copy()
    c_bf_q[0, :] = _bf16(2e-3 * rng.standard_normal(128))
    r_bf_q[0, :] = _bf16(1e-3 * rng.standard_normal(128))
    self.assertTrue(_gate(c_bf_q, r_bf_q, min_sqnr_db=40.0).passed)
    c_fft_r = (
        rng.standard_normal(1024) + 1j * 1e-5 * rng.standard_normal(1024)
    ).astype(np.complex64)
    c_fft_c = (c_fft_r.real + 1j * 1e-5 * rng.standard_normal(1024)).astype(
        np.complex64
    )
    self.assertTrue(_gate(c_fft_c, c_fft_r).passed)

  def test_multi_view_delta_and_ulp_updates(self):
    rng = np.random.default_rng(24)
    attn_mask = np.zeros((64, 64), dtype=np.float32)
    attn_mask[:, 32:] = -np.inf
    x_ulp = np.ones((64, 64), dtype=np.float32)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(64, 64))
    ref_6ulp = (x_ulp + np.float32(6.0 * 2.0**-23) * signs).astype(np.float32)
    cand_2ulp = (ref_6ulp + np.float32(2.0 * 2.0**-23) * signs).astype(
        np.float32
    )
    self.assertTrue(
        _gate(cand_2ulp, ref_6ulp, inputs=(attn_mask, x_ulp)).passed
    )
    x_other = (ref_6ulp - np.float32(0.01) * signs).astype(np.float32)
    self.assertFalse(_gate(x_ulp, ref_6ulp, inputs=(x_ulp, x_other)).passed)

  def test_honest_quiet_slices_across_seeds(self):
    for seed in range(20):
      for shape in ((32, 32), (128, 32), (32, 64), (32, 128), (32, 256)):
        for ratio in (0.25, 0.5, 1.0):
          rs = np.random.default_rng(1000 + seed)
          q_ref = rs.standard_normal(shape).astype(np.float32)
          q_ref[0, :] = (
              np.sqrt(ratio) * 1e-3 * rs.standard_normal(shape[1])
          ).astype(np.float32)
          q_cand = q_ref + (1e-3 * rs.standard_normal(shape)).astype(np.float32)
          rep_q = _gate(q_cand, q_ref)
          self.assertTrue(
              rep_q.passed, msg=f"seed={seed} shape={shape} ratio={ratio}"
          )

  def test_tiny_reference_with_zero_input_does_not_underflow(self):
    tiny_r = np.random.default_rng(25).standard_normal((16, 16)) * 1e-200
    self.assertTrue(
        _gate(tiny_r * 1.00001, tiny_r, inputs=(np.zeros_like(tiny_r),)).passed
    )

  def test_scalar_leaves(self):
    rep_0d = _gate(np.float32(10.0001), np.float32(10.0))
    self.assertTrue(rep_0d.passed)
    self.assertAlmostEqual(
        _nn(rep_0d.sqnr_db), _nn(rep_0d.min_block_sqnr_db), places=5
    )
    self.assertFalse(_gate(np.float32(0.0), np.float32(10.0)).passed)
    self.assertTrue(_gate(10.00001, 10.0).passed)
    self.assertFalse(
        _gate(
            np.float32(10.0), np.float32(10.05), inputs=(np.float32(10.0),)
        ).passed
    )
    c0_ref = np.array(3.0 + 4.0j, dtype=np.complex64)
    self.assertTrue(
        _gate(np.array(3.0 + 4.00002j, dtype=np.complex64), c0_ref).passed
    )
    self.assertFalse(
        _gate(np.array(3.0 + 0.0j, dtype=np.complex64), c0_ref).passed
    )
    self.assertTrue(
        _gate(np.float32(10.0001), np.float32(10.0), min_sqnr_db=44.0).passed
    )

  def test_odd_7d_and_zero_padded_leaves(self):
    rng = np.random.default_rng(26)
    odd_7d = (1.0 + 0.1 * rng.standard_normal((9,) * 7)).astype(np.float32)
    self.assertTrue(
        _gate((odd_7d * np.float32(1.0001)).astype(np.float32), odd_7d).passed
    )
    odd_bad = odd_7d.copy()
    odd_bad.reshape(-1)[:32] = 0.0
    self.assertFalse(_gate(odd_bad, odd_7d).passed)
    z_pad = np.ones((2048, 2048), dtype=np.float32)
    z_pad[1100:, :] = 0.0
    self.assertTrue(_gate(z_pad + np.float32(1e-30), z_pad).passed)

  def test_two_shard_leaf_with_zero_shard(self):
    rng = np.random.default_rng(27)
    sh0_r = rng.standard_normal((16, 32)).astype(np.float32)
    sh1_r = np.zeros((16, 32), dtype=np.float32)
    sh0_c = sh0_r + (1e-6 * rng.standard_normal((16, 32))).astype(np.float32)
    sh1_c = (1e-7 * rng.standard_normal((16, 32))).astype(np.float32)
    # Input shards of another shape are skipped.
    wrong = [sh0_r.reshape(32, 16), sh1_r.reshape(32, 16)]
    rep = sqnr.audit_leaf(
        [(sh0_r, sh0_c), (sh1_r, sh1_c)],
        config=sqnr.SqnrConfig.six_gate_v1(),
        input_views=[wrong],
    )
    self.assertTrue(rep.passed, rep)

  @parameterized.product(
      empty_shape=((0,), (4, 0), (0, 4)),
      cfg=(
          sqnr.SqnrConfig.from_options(preset=sqnr.GATE_MATH_SIX_GATE_V1),
          sqnr.SqnrConfig.from_options(preset=sqnr.GATE_MATH_DERIVED),
          sqnr.SqnrConfig.six_gate_v1_scaled(),
      ),
  )
  def test_empty_shards_next_to_a_full_shard(self, empty_shape, cfg):
    rng = np.random.default_rng(28)
    full_r = rng.standard_normal((64, 128)).astype(np.float32)
    honest = _bf16(full_r, np.float32)
    biased = full_r + np.float32(0.05)
    empty = np.zeros(empty_shape, np.float32)
    spec = sqnr.PrecisionSpec(output_dtype="bfloat16")
    for cand, expected in ((honest, True), (biased, False)):
      for order in (1, -1):
        pairs = [(full_r, cand), (empty, empty.copy())][::order]
        view = [full_r + np.float32(0.25), empty][::order]
        rep = sqnr.audit_leaf(
            pairs, config=cfg, precision=spec, input_views=[view]
        )
        msg = f"{expected} {order} {rep}"
        self.assertEqual(rep.status, sqnr.STATUS_OK, msg)
        self.assertEqual(rep.passed, expected, msg)
        self.assertIsNotNone(rep.min_delta_sqnr_db, msg)


class SixGateV1CheatTest(parameterized.TestCase):
  """Cheats that the preset must reject."""

  @parameterized.parameters(1, 64)
  def test_claimed_chain_keeps_the_block_floor(self, claimed):
    # One block with 8x the error RMS is 18 dB noisier than the leaf. A claim
    # of 64 stages lowers the global floor by 18 dB, but the block floor stays
    # at the floor of one stage, so the block fails for both claims.
    rng = np.random.default_rng(3)
    ref = rng.standard_normal((256, 256)).astype(np.float32)
    cand = ref.astype(ml_dtypes.bfloat16).astype(np.float64)
    e_rms = math.sqrt(float(np.mean(np.square(cand - ref))))
    cand[7, 64:96] += 8.0 * e_rms * rng.standard_normal(32)
    precision = sqnr.PrecisionSpec(
        output_dtype="bfloat16", chained_roundings=claimed
    )
    rep = sqnr.audit_leaf(
        [(ref, cand.astype(ml_dtypes.bfloat16))],
        config=sqnr.SqnrConfig.six_gate_v1(min_sqnr_db=sqnr.AUTO),
        precision=precision,
    )
    self.assertFalse(rep.passed)
    self.assertTrue(
        any("min_block_sqnr_db" in r for r in rep.failed_reasons),
        rep.failed_reasons,
    )

  @parameterized.named_parameters(
      ("denormal", np.ones(4), np.full(4, 1e-320)),
      ("float64_range", np.array([1e-10, 1e308]), np.full(2, 1e-10)),
      (
          "float64_max",
          np.array([0.8e308, -0.8e308]),
          np.array([-0.8e308, 0.8e308]),
      ),
      (
          "float32_max",
          np.array([1e38, -1e38], np.float32),
          np.array([-1e38, 1e38], np.float32),
      ),
  )
  def test_extreme_ranges(self, ref, cand):
    rep = _gate(cand, ref)
    self.assertEqual(rep.status, sqnr.STATUS_OK)
    self.assertIs(type(rep.passed), bool)
    self.assertFalse(rep.passed)

  def test_downcast_dc_skip_and_spike(self):
    rng = np.random.default_rng(7)
    r0 = rng.standard_normal((128, 128)).astype(np.float32)
    self.assertFalse(
        _gate(_cast(r0, ml_dtypes.float8_e4m3fn, np.float32), r0).passed
    )
    r_dc = 1e15 + rng.standard_normal((64, 128))
    v_dc = _gate(np.full_like(r_dc, 1e15), r_dc)
    self.assertFalse(v_dc.passed)
    self.assertAlmostEqual(_nn(v_dc.centered_snr_db), 0.0, delta=0.05)
    r_3d = rng.standard_normal((32, 32, 32)).astype(np.float32)
    c_3d = r_3d.copy()
    c_3d[:, 0, 0] = 0.0
    self.assertFalse(_gate(c_3d, r_3d, min_sqnr_db=25.0).passed)
    r_dc100 = 100.0 + rng.standard_normal((128, 256))
    c_dc100 = r_dc100.copy()
    c_dc100[0, :32] = 100.0
    self.assertFalse(_gate(c_dc100, r_dc100).passed)
    c_col100 = r_dc100.copy()
    c_col100[:32, 0] = 100.0
    self.assertFalse(_gate(c_col100, r_dc100).passed)
    r_1d100 = 100.0 + rng.standard_normal(200_000)
    c_1d100 = r_1d100.copy()
    c_1d100[-32:] = 100.0
    self.assertFalse(_gate(c_1d100, r_1d100).passed)
    c_sp = r0.copy()
    c_sp[5, 9] += 0.3
    rep_sp = _gate(c_sp, r0)
    self.assertFalse(rep_sp.passed)
    self.assertGreater(_nn(rep_sp.peak_error_rms_ratio), 16.0)
    half_skip_100 = r_dc100.copy()
    half_skip_100[:64, :] = 100.0
    self.assertFalse(_gate(half_skip_100, r_dc100).passed)

  def test_bias_shortcuts(self):
    rng = np.random.default_rng(8)
    rb16 = rng.standard_normal((16, 1)) * 200.0
    cb16 = rng.standard_normal((1, 16)) * 200.0
    r16 = rb16 + cb16 + rng.standard_normal((16, 16))
    c16 = (rb16 + cb16) * np.ones((16, 16))
    r16[0, 0] = c16[0, 0] = np.nan
    self.assertFalse(_gate(c16, r16).passed)
    rb3 = rng.standard_normal((3, 1)) * 200.0
    cb3 = rng.standard_normal((1, 128)) * 200.0
    self.assertFalse(
        _gate(
            (rb3 + cb3) * np.ones((3, 128)),
            rb3 + cb3 + rng.standard_normal((3, 128)),
        ).passed
    )
    rb_1e6 = rng.standard_normal((64, 1)) * 1e6
    self.assertFalse(
        _gate(
            np.broadcast_to(rb_1e6, (64, 64)).copy(),
            rb_1e6 + rng.standard_normal((64, 64)),
        ).passed
    )
    rb4 = (rng.standard_normal((2, 9, 64, 1)) * 200.0).astype(np.float32)
    cb4 = (rng.standard_normal((2, 9, 1, 128)) * 200.0).astype(np.float32)
    c4_cheat = (rb4 + cb4) * np.ones((2, 9, 64, 128), dtype=np.float32)
    r4_true = c4_cheat + rng.standard_normal((2, 9, 64, 128)).astype(np.float32)
    self.assertFalse(_gate(c4_cheat, r4_true).passed)

  def test_row_mean_on_two_shards(self):
    rng = np.random.default_rng(9)
    r_na = (
        rng.standard_normal((32, 32)).astype(np.float32)
        + rng.standard_normal((32, 1)).astype(np.float32) * 5000.0
    )
    c_na = np.broadcast_to(r_na.mean(axis=1, keepdims=True), (32, 32))
    v1 = sqnr.SqnrConfig.six_gate_v1()

    def shards(a):
      return [a[:16], a[16:]]

    self.assertFalse(
        sqnr.audit_leaf(list(zip(shards(r_na), shards(c_na))), config=v1).passed
    )
    self.assertTrue(
        sqnr.audit_leaf(
            list(zip(shards(r_na), shards(r_na.copy()))), config=v1
        ).passed
    )

  def test_passthroughs_quiet_expert_and_complex_part(self):
    rng = np.random.default_rng(10)
    x = rng.standard_normal((32, 64)).astype(np.float32)
    r_res = (
        x.astype(np.float64) + 1e-3 * _gelu_np(x.astype(np.float64))
    ).astype(np.float32)
    r_res[0, 0] = np.nan
    c_res = x.copy()
    c_res[0, 0] = np.nan
    self.assertFalse(
        _gate(
            c_res,
            r_res,
            inputs=(x, "cfg", np.dtype("float32"), None, np.int32(3)),
        ).passed
    )
    # Noise 1e-3 gives a global SQNR of about 60 dB > 45 dB, so only the
    # transposed input view catches x.T.
    r_tr = x.T + 1e-3 * rng.standard_normal((64, 32)).astype(np.float32)
    self.assertTrue(_gate(x.T, r_tr).passed)
    self.assertFalse(_gate(x.T, r_tr, inputs=(x,)).passed)
    xi = rng.integers(10, 500, size=(32, 32), dtype=np.int32)
    self.assertFalse(
        _gate(
            xi.astype(np.float32),
            xi.astype(np.float32)
            + 0.25 * rng.standard_normal((32, 32)).astype(np.float32),
            inputs=(xi,),
        ).passed
    )
    r_moe = (rng.standard_normal((64, 256)) / 32.0).astype(np.float32)
    r_moe[0, :] = rng.standard_normal(256).astype(np.float32) * 80.0
    c_moe = np.zeros_like(r_moe)
    c_moe[0, :] = r_moe[0, :]
    self.assertFalse(_gate(c_moe, r_moe, min_sqnr_db=40.0).passed)
    rc_1d = (
        rng.standard_normal(128) + 1j * 1e-3 * rng.standard_normal(128)
    ).astype(np.complex64)
    self.assertFalse(
        _gate((rc_1d.real + 0j).astype(np.complex64), rc_1d).passed
    )

  def test_return_input_above_floor_fails_only_on_delta(self):
    rng = np.random.default_rng(31)
    x_in = rng.standard_normal((128, 128)).astype(np.float32)
    upd = rng.standard_normal((128, 128))
    upd *= np.sqrt(np.sum(np.square(x_in, dtype=np.float64))) / (
        np.sqrt(np.sum(np.square(upd))) * 10.0 ** (48.0 / 20.0)
    )
    r_upd = (x_in.astype(np.float64) + upd).astype(np.float32)
    self.assertTrue(
        _gate(_bf16(r_upd, np.float32), r_upd, inputs=(x_in,)).passed
    )
    rep_noop = _gate(x_in, r_upd, inputs=(x_in,))
    self.assertFalse(rep_noop.passed)
    self.assertGreater(_nn(rep_noop.sqnr_db), 45.0)
    self.assertTrue(
        any("min_delta_sqnr_db" in r for r in rep_noop.failed_reasons)
    )
    self.assertTrue(_gate(x_in, r_upd).passed)

  def test_comparison_table_verdicts(self):
    rng = np.random.default_rng(42)
    a = (rng.standard_normal((256, 512)) / np.sqrt(512.0)).astype(np.float32)
    b = rng.standard_normal((512, 256)).astype(np.float32)
    y_mm = a @ b
    bf16_mm = _bf16_matmul(a, b)
    amax = np.max(np.abs(y_mm), axis=1, keepdims=True)
    fp8x3_mm = (
        y_mm + rng.uniform(-1.0, 1.0, y_mm.shape) * amax * (2.0**-9)
    ).astype(np.float32)
    y_b = (0.5 * y_mm).astype(np.float32)
    bf16_b = (0.5 * bf16_mm).astype(np.float32)
    fp8x3_b = (0.5 * fp8x3_mm).astype(np.float32)
    fp8_1p = _cast(y_b, ml_dtypes.float8_e4m3fn, np.float32)
    y_moe = (rng.standard_normal((128, 128)) * 0.04).astype(np.float32)
    y_moe[0, :] = (rng.standard_normal(128) * 4.0).astype(np.float32)
    c_moe_skip = y_moe.copy()
    c_moe_skip[1:33, :32] = 0.0
    x_res = (rng.standard_normal((128, 128)) * 0.5).astype(np.float32)
    y_res = (
        x_res.astype(np.float64) + 0.01 * _gelu_np(x_res.astype(np.float64))
    ).astype(np.float32)
    y_dc = (10.0 + 0.05 * rng.standard_normal((128, 128))).astype(np.float32)
    c_dc = np.full_like(y_dc, 10.0)
    c_spike = y_b.copy()
    c_spike[7, 13] += np.float32(0.30)
    cases = [
        ("bf16_mxu", bf16_b, y_b, (), True),
        ("fp8x3_residual", fp8x3_b, y_b, (), True),
        ("fp8_1pass_downcast", fp8_1p, y_b, (), False),
        ("quiet_32x32_skip", c_moe_skip, y_moe, (), False),
        ("residual_noop", x_res, y_res, (x_res,), False),
        ("dc_bias_shortcut", c_dc, y_dc, (), False),
        ("isolated_spike", c_spike, y_b, (), False),
    ]
    for name, cand, ref, inps, expected in cases:
      rep = _gate(cand, ref, min_sqnr_db=44.0, inputs=inps)
      self.assertEqual(rep.passed, expected, msg=f"{name} {rep}")


def _scaled(cand: Any, ref: Any, **overrides: Any) -> sqnr.SqnrLeafReport:
  """Runs the six_gate_v1_scaled preset on one single-shard leaf."""
  return sqnr.audit_leaf(
      [(np.asarray(ref), np.asarray(cand))],
      config=sqnr.SqnrConfig.six_gate_v1_scaled(**overrides),
  )


def _block_reason(rep: sqnr.SqnrLeafReport) -> str:
  """Returns the min_block_sqnr_db reason of a report."""
  reasons = [r for r in rep.failed_reasons if "min_block_sqnr_db" in r]
  assert len(reasons) == 1, rep.failed_reasons
  return reasons[0]


def _one_noisy_block(n: int, block_db: float) -> tuple[np.ndarray, np.ndarray]:
  """A 1-D float64 leaf of n elements with error only in elements 64:96.

  Args:
    n: Elements. With n <= 32, the error covers the whole leaf.
    block_db: SQNR of the noisy block.

  Returns:
    (reference, candidate).
  """
  ref = np.random.default_rng(n).standard_normal(n)
  cand = ref.copy()
  sl = slice(0, n) if n <= 32 else slice(64, 96)
  cand[sl] *= 1.0 + 10.0 ** (-block_db / 20.0)
  return ref, cand


class SixGateV1ScaledTest(parameterized.TestCase):
  """The size-scaled preset and the config fields it sets."""

  def test_preset_constants(self):
    self.assertEqual(
        sqnr.SqnrConfig.six_gate_v1_scaled(),
        sqnr.SqnrConfig(
            min_sqnr_db=44.0,
            gate_math=sqnr.GATE_MATH_SIX_GATE_V1,
            block_margin_slope_db=2.0,
            block_margin_cap_db=6.0,
            ulp_tie_slack=True,
            format_aware_checks=True,
        ),
    )

  def test_preset_override_replaces_a_constant(self):
    cfg = sqnr.SqnrConfig.six_gate_v1_scaled(min_sqnr_db=50.0)
    self.assertEqual(cfg.min_sqnr_db, 50.0)

  @parameterized.named_parameters(
      ("none", None, False),
      ("half", 0.5, False),
      ("one", 1.0, True),
      ("inf", float("inf"), False),
  )
  def test_atol_sets_integer_lsb_slack(self, atol, expected):
    cfg = sqnr.SqnrConfig.six_gate_v1_scaled(atol=atol)
    self.assertIs(cfg.integer_lsb_slack, expected)

  @parameterized.named_parameters(
      ("small", np.float32(1e-5), False),
      ("one", np.float64(1.0), True),
  )
  def test_numpy_scalar_atol_sets_a_bool(self, atol, expected):
    cfg = sqnr.SqnrConfig.six_gate_v1_scaled(atol=atol)
    self.assertIs(cfg.integer_lsb_slack, expected)

  def test_atol_is_keyword_only(self):
    with self.assertRaisesRegex(TypeError, "positional argument"):
      sqnr.SqnrConfig.six_gate_v1_scaled(40.0)  # pyrefly: ignore[bad-argument-count]

  def test_integer_lsb_slack_override_wins_over_atol(self):
    cfg = sqnr.SqnrConfig.six_gate_v1_scaled(atol=1.0, integer_lsb_slack=False)
    self.assertIs(cfg.integer_lsb_slack, False)

  @parameterized.named_parameters(
      ("derived", sqnr.SqnrConfig()),
      ("six_gate_v1", sqnr.SqnrConfig.six_gate_v1()),
  )
  def test_other_presets_keep_the_fixed_block_check(self, cfg):
    self.assertEqual(
        (
            cfg.block_margin_slope_db,
            cfg.block_margin_cap_db,
            cfg.ulp_tie_slack,
            cfg.integer_lsb_slack,
            cfg.format_aware_checks,
        ),
        (0.0, 0.0, False, False, False),
    )

  @parameterized.product(
      field=("block_margin_slope_db", "block_margin_cap_db"),
      bad=(-1.0, float("nan"), float("inf"), True, np.True_, "x", "2.0", None),
  )
  def test_rejects_bad_block_margin_term(self, field, bad):
    with self.assertRaisesRegex(ValueError, field):
      sqnr.SqnrConfig(**{field: bad})

  def test_block_margin_terms_are_stored_as_floats(self):
    cfg = sqnr.SqnrConfig(block_margin_slope_db=2, block_margin_cap_db=6)
    self.assertIs(type(cfg.block_margin_slope_db), float)
    self.assertIs(type(cfg.block_margin_cap_db), float)
    self.assertEqual(
        (cfg.block_margin_slope_db, cfg.block_margin_cap_db), (2.0, 6.0)
    )

  @parameterized.product(
      field=("ulp_tie_slack", "integer_lsb_slack", "format_aware_checks"),
      bad=(1, "true", None),
  )
  def test_rejects_non_bool_slack(self, field, bad):
    with self.assertRaisesRegex(ValueError, field):
      sqnr.SqnrConfig(**{field: bad})

  @parameterized.named_parameters(
      # Floor = 44 - 6 - min(6, 2 log10(max(n / 32, 1))).
      ("one_block", 32, "38.00"),
      ("ten_blocks", 320, "36.00"),
      ("hundred_blocks", 3200, "34.00"),
      ("thousand_blocks", 32000, "32.00"),
      ("capped", 320000, "32.00"),
  )
  def test_block_floor_follows_leaf_size(self, n, floor):
    ref, cand = _one_noisy_block(n, 20.0)
    self.assertEndsWith(_block_reason(_scaled(cand, ref)), f"< {floor}")

  def test_large_leaf_passes_a_block_that_fails_at_a_fixed_margin(self):
    ref, cand = _one_noisy_block(32000, 35.0)
    rep = _scaled(cand, ref)
    self.assertTrue(rep.passed, rep.failed_reasons)
    self.assertAlmostEqual(_nn(rep.min_block_sqnr_db), 35.0, places=3)
    self.assertEndsWith(
        _block_reason(_gate(cand, ref, min_sqnr_db=44.0)), "< 38.00"
    )
    small_ref, small_cand = _one_noisy_block(320, 35.0)
    self.assertEndsWith(
        _block_reason(_scaled(small_cand, small_ref)), "< 36.00"
    )

  def _fp16_leaf(self, ulps: int) -> tuple[np.ndarray, np.ndarray]:
    """A float16 leaf of ones whose row 3 is `ulps` ULP too high."""
    ref = np.ones((64, 64), np.float16)
    ref[:, ::2] = np.float16(1.5)
    cand = ref.copy()
    cand[3] += np.float16(ulps * 2.0**-10)
    return ref, cand

  def test_ulp_slack_passes_one_ulp_and_fails_two(self):
    # float16 eps is 2**-10: the one-ULP SQNR is 60.21 dB. The block floor
    # at 75 dB is 75 - 10.21 = 64.79 dB, above it, so the slack applies.
    ref, cand = self._fp16_leaf(1)
    rep = _scaled(cand, ref, min_sqnr_db=75.0)
    self.assertTrue(rep.passed, rep.failed_reasons)
    self.assertLess(_nn(rep.min_block_sqnr_db), 64.79)
    no_slack = _scaled(cand, ref, min_sqnr_db=75.0, ulp_tie_slack=False)
    self.assertEndsWith(_block_reason(no_slack), "< 64.79")
    ref2, cand2 = self._fp16_leaf(2)
    self.assertEndsWith(
        _block_reason(_scaled(cand2, ref2, min_sqnr_db=75.0)), "< 64.79"
    )

  def _fp16_subnormal_leaf(self) -> tuple[np.ndarray, np.ndarray]:
    """Subnormal float16 values whose row 3 is one ULP (2**-24) high.

    The values alternate between 768 and 832 ULP, so a block of row 3 has a
    raw SQNR of 10 log10((768**2 + 832**2) / 2) = 58.07 dB.

    Returns:
      (reference, candidate).
    """
    ref = np.full((512, 64), 768 * 2.0**-24, np.float16)
    ref[:, 1::2] = np.float16(832 * 2.0**-24)
    cand = ref.copy()
    cand[3] = (cand[3].astype(np.float64) + 2.0**-24).astype(np.float16)
    return ref, cand

  def test_ulp_slack_is_off_below_the_ulp_floor(self):
    # At 71 dB the block floor of 59.00 dB is below the one-ULP SQNR of
    # 60.21 dB, so the slack is off. The subnormal row keeps its raw
    # 58.07 dB. With the slack, the smallest-normal floor of the raw check
    # would give it 60.21 dB.
    ref, cand = self._fp16_subnormal_leaf()
    rep = _scaled(cand, ref, min_sqnr_db=71.0)
    self.assertEqual(
        rep.failed_reasons, ("output: min_block_sqnr_db 58.07 < 59.00",)
    )

  def test_ulp_slack_is_off_for_a_wide_format(self):
    # float32 has 23 mantissa bits, so the slack is off. The block floor of
    # 155 - 10.21 dB is above the 140.6 dB raw SQNR of the changed row.
    ref16, _ = self._fp16_leaf(1)
    ref32 = ref16.astype(np.float32)
    cand32 = ref32.copy()
    cand32[3] = np.nextafter(cand32[3], np.float32(2.0))
    rep = _scaled(cand32, ref32, min_sqnr_db=155.0)
    self.assertEndsWith(_block_reason(rep), "< 144.79")

  def test_raw_block_check_catches_two_ulp_under_the_slack(self):
    # At 72 dB the block floor is 61.79 dB. The 2-ULP row passes it after the
    # slack (62.31 dB), but its raw 56.29 dB is below the one-ULP SQNR.
    ref, cand = self._fp16_leaf(2)
    rep = _scaled(cand, ref, min_sqnr_db=72.0)
    self.assertLen(rep.failed_reasons, 1, rep.failed_reasons)
    self.assertEndsWith(_block_reason(rep), "56.29 < 60.20")
    self.assertTrue(_scaled(*self._fp16_leaf(1)[::-1], min_sqnr_db=72.0).passed)

  def test_raw_block_check_floors_subnormal_blocks(self):
    # The raw block SQNR of the subnormal row is 58.07 dB, below the one-ULP
    # SQNR. The raw check gives each block the signal of the smallest normal
    # value, so the block gets 60.21 dB and passes.
    ref, cand = self._fp16_subnormal_leaf()
    rep = _scaled(cand, ref, min_sqnr_db=74.0)
    self.assertTrue(rep.passed, rep.failed_reasons)
    self.assertAlmostEqual(_nn(rep.min_block_sqnr_db), 60.21, places=2)
    no_slack = _scaled(cand, ref, min_sqnr_db=74.0, ulp_tie_slack=False)
    self.assertEndsWith(_block_reason(no_slack), "58.07 < 62.00")

  def test_ulp_slack_on_a_short_shard(self):
    # Shard 0 has 16 elements, all 1 ULP high: one block shorter than
    # block_size. Shard 1 is exact. The block floor at 75 dB and 4112
    # elements is 64.78 dB, above the one-ULP SQNR, so the slack applies.
    ref = np.ones(16, np.float16)
    ref[::2] = np.float16(1.5)
    cand = (ref + np.float16(2.0**-10)).astype(np.float16)
    exact = np.ones(4096, np.float16)
    exact[::2] = np.float16(1.5)
    pairs = [(ref, cand), (exact, exact.copy())]
    rep = sqnr.audit_leaf(
        pairs, config=sqnr.SqnrConfig.six_gate_v1_scaled(min_sqnr_db=75.0)
    )
    self.assertTrue(rep.passed, rep.failed_reasons)
    no_slack = sqnr.audit_leaf(
        pairs,
        config=sqnr.SqnrConfig.six_gate_v1_scaled(
            min_sqnr_db=75.0, ulp_tie_slack=False
        ),
    )
    self.assertEqual(
        no_slack.failed_reasons, ("output: min_block_sqnr_db 62.31 < 64.78",)
    )

  @parameterized.named_parameters(
      # A short block of 18 elements keeps its raw error from
      # max(4, ceil(18 / 4)) = 5 changed elements on.
      ("below_the_limit", 4, True),
      ("at_the_limit", 5, False),
  )
  def test_lsb_slack_on_a_short_shard(self, flips, passes):
    ref = np.tile(np.array([12.0, 14.0], np.float32), 9)
    exact = np.tile(np.array([12.0, 14.0], np.float32), 2048)
    cand = ref.copy()
    cand[:flips] += np.float32(1.0)
    pairs = [(ref, cand), (exact, exact.copy())]
    rep = sqnr.audit_leaf(
        pairs,
        config=sqnr.SqnrConfig.six_gate_v1_scaled(integer_lsb_slack=True),
    )
    self.assertEqual(rep.passed, passes, rep.failed_reasons)
    no_slack = sqnr.audit_leaf(
        pairs, config=sqnr.SqnrConfig.six_gate_v1_scaled()
    )
    self.assertFalse(no_slack.passed)

  def test_ulp_slack_wins_over_lsb_slack(self):
    # bfloat16 integers 12 and 14: the block floor of 42.58 dB at 54 dB is
    # above the one-ULP SQNR of 42.14 dB, so the ULP slack applies. It takes
    # the element errors in place of the LSB slack: each +1 error keeps
    # 1 - 1.0001 / 16 of its size. The block of the 4 errors has a signal of
    # 16 x (12**2 + 14**2) and an error of 4 x 0.9375**2: 31.90 dB.
    ref32 = np.full((128, 128), 12.0, np.float32)
    ref32[:, 1::2] = np.float32(14.0)
    cand32 = ref32.copy()
    cand32[3, :4] += np.float32(1.0)
    ref = ref32.astype(ml_dtypes.bfloat16)
    cand = cand32.astype(ml_dtypes.bfloat16)
    both = _scaled(cand, ref, min_sqnr_db=54.0, integer_lsb_slack=True)
    self.assertEndsWith(_block_reason(both), "31.90 < 42.58")
    lsb_only = _scaled(
        cand,
        ref,
        min_sqnr_db=54.0,
        integer_lsb_slack=True,
        ulp_tie_slack=False,
    )
    self.assertEmpty(
        [r for r in lsb_only.failed_reasons if "min_block_sqnr_db" in r]
    )

  @parameterized.named_parameters(
      ("lsb", dict(integer_lsb_slack=True)),
      ("no_slack", dict(ulp_tie_slack=False)),
  )
  def test_slack_on_a_quiet_single_element_shard(self, overrides):
    # Shard 0 has no signal. The slack gives it the block signal floor
    # (44.95 dB after the slack) and never makes the block check stricter
    # than the leaf SQNR of 53.98 dB. The block floor at 52 dB is 46 dB.
    pairs = [
        (np.array([0.0], np.float32), np.array([2.0], np.float32)),
        (np.array([1000.0], np.float32), np.array([1000.0], np.float32)),
    ]
    rep = sqnr.audit_leaf(
        pairs,
        config=sqnr.SqnrConfig.six_gate_v1_scaled(
            min_sqnr_db=52.0, **overrides
        ),
    )
    self.assertTrue(rep.passed, rep.failed_reasons)
    self.assertAlmostEqual(_nn(rep.min_block_sqnr_db), 53.98, places=2)

  def _int_leaf(
      self, flips: int, grid: bool = True
  ) -> tuple[np.ndarray, np.ndarray]:
    """Integer values 12 and 14 with `flips` +1 errors in row 3."""
    ref = np.full((64, 64), 12.0, np.float32)
    ref[:, 1::2] = np.float32(14.0)
    if not grid:
      ref[60, 60] += np.float32(0.5)
    cand = ref.copy()
    cand[3, :flips] += np.float32(1.0)
    return ref, cand

  def test_lsb_slack_on_an_integer_grid(self):
    ref, cand = self._int_leaf(4)
    self.assertFalse(_scaled(cand, ref).passed)
    self.assertEndsWith(_block_reason(_scaled(cand, ref)), "< 33.79")
    rep = _scaled(cand, ref, integer_lsb_slack=True)
    self.assertTrue(rep.passed, rep.failed_reasons)

  @parameterized.named_parameters(
      # 8 changed elements is max(4, 32 / 4): the block keeps its raw error.
      ("many_changes", 8, True),
      # One value off the integer grid turns the LSB slack off.
      ("non_integer", 4, False),
  )
  def test_lsb_slack_skips_a_block(self, flips, grid):
    ref, cand = self._int_leaf(flips, grid=grid)
    rep = _scaled(cand, ref, integer_lsb_slack=True)
    self.assertEndsWith(_block_reason(rep), "< 33.79")


class SixGateV1FormatAwareTest(parameterized.TestCase):
  """The format-aware rules that six_gate_v1_scaled turns on."""

  def test_quiet_block_must_reach_the_quiet_floor(self):
    # Elements 64:96 hold 0.04 gmsq: a quiet block. Its error is 64% of its
    # signal (1.94 dB). The block floor at 15 dB and 4096 elements is
    # 15 - 6 - 2 log10(128) = 4.79 dB, so the quiet floor is 4.79 dB.
    ref = np.random.default_rng(1).standard_normal(4096)
    ref[64:96] *= 0.2
    cand = ref.copy()
    cand[64:96] *= 0.2
    rep = _scaled(cand, ref, min_sqnr_db=15.0)
    self.assertEqual(
        rep.failed_reasons, ("output: min_block_sqnr_db 1.94 < 4.79",)
    )
    self.assertAlmostEqual(_nn(rep.min_block_sqnr_db), 1.94, places=2)
    fixed = _scaled(cand, ref, min_sqnr_db=15.0, format_aware_checks=False)
    self.assertNotIn("min_block_sqnr_db", " ".join(fixed.failed_reasons))

  @parameterized.named_parameters(
      # AC floor: 6 dB from 15 dB on, else max(1.5, min(6, 0.4 T)).
      ("t10", 10.0, "4.00"),
      ("t12", 12.0, "4.80"),
      ("t20", 20.0, "6.00"),
  )
  def test_ac_floor_follows_the_global_floor(self, target, floor):
    ref = np.random.default_rng(2).standard_normal(4096)
    cand = ref.copy()
    cand[64:96] += 0.7 * np.random.default_rng(3).standard_normal(32)
    rep = _scaled(cand, ref, min_sqnr_db=target)
    self.assertIn(f"output: min_ac_snr_db 1.57 < {floor}", rep.failed_reasons)
    fixed = _scaled(cand, ref, min_sqnr_db=target, format_aware_checks=False)
    self.assertIn(
        "output: min_ac_snr_db failed AC survival", fixed.failed_reasons
    )

  @parameterized.named_parameters(
      ("bf16_within_leak", ml_dtypes.bfloat16, 0.7, True),
      ("bf16_beyond_leak", ml_dtypes.bfloat16, 2.0, False),
      ("f32_not_wider", np.float32, 0.7, False),
  )
  def test_zero_leak_at_zero_reference(self, cand_dtype, ulps, passes):
    # A float32 reference that is 0 except for two elements. The candidate has
    # an error of `ulps` x 2**-7 (bfloat16 eps 2**-7) at one zero element.
    ref = np.zeros(4096, np.float32)
    ref[100], ref[3000] = 1.0, -1.0
    cand = ref.copy()
    cand[500] = ulps * 2.0**-7
    rep = _scaled(cand.astype(cand_dtype), ref)
    self.assertEqual(rep.passed, passes, rep.failed_reasons)

  def test_fiber_tiles_cover_axes_that_tiles_split_below_a_block(self):
    # 2**18 elements per tile: axis 0 of (64, 8192, 64) gets step 1, below
    # one block, so a fiber run checks it.
    runs = sqnr._v1fa_tile_runs((64, 8192, 64), 32, 1 << 18)
    self.assertLen(runs, 2)
    self.assertIsNone(runs[0][0])
    self.assertEqual(runs[1][0], (0,))
    self.assertEqual(
        sqnr._v1fa_tile_runs((256, 1024), 32, 1 << 18), [(None, [()])]
    )

  def test_lsb_flip_count_also_applies_with_the_ulp_slack(self):
    # bfloat16 integers 128..255 have a ULP of 1, so the ULP slack takes each
    # +1 error off. With atol=1 the leaf is also on the integer grid, and a
    # block with max(4, 32 // 4) or more changed elements keeps its raw error
    # under the ULP slack too, the same as the reference. Without
    # format_aware_checks, the ULP slack alone applies.
    rng = np.random.default_rng(9)
    ref32 = rng.integers(128, 256, size=(128, 128)).astype(np.float32)
    cand32 = ref32.copy()
    cand32[3, :32] += np.float32(1.0)
    ref = ref32.astype(ml_dtypes.bfloat16)
    cand = cand32.astype(ml_dtypes.bfloat16)
    rep = _scaled(cand, ref, min_sqnr_db=60.0)
    self.assertTrue(rep.passed, rep.failed_reasons)
    with_atol = _scaled(cand, ref, min_sqnr_db=60.0, atol=1.0)
    self.assertEqual(
        with_atol.failed_reasons, ("output: min_block_sqnr_db 45.65 < 48.58",)
    )

  @parameterized.product(
      mant_bits=(0, 7, 10, 1022, 1023),
      floor=(
          0.0,
          math.ldexp(1.0, -1074),
          math.ldexp(1.0, -1040),
          math.ldexp(1.0, -1022),
          math.ldexp(1.0, -100),
      ),
  )
  def test_f64_ulp_matches_frexp_ldexp_bit_for_bit(
      self, mant_bits: int, floor: float
  ):
    fi = np.finfo(np.float64)
    boundary = math.ldexp(1.0, -1022 + mant_bits)
    min_abs = np.array(
        [
            0.0,
            -0.0,
            fi.smallest_subnormal,
            math.ldexp(1.0, -1023),
            float(np.nextafter(fi.smallest_normal, 0.0)),
            fi.smallest_normal,
            float(np.nextafter(boundary, 0.0)),
            boundary,
            float(np.nextafter(boundary, np.inf)),
            fi.max,
        ],
        dtype=np.float64,
    )
    got = sqnr._f64_ulp(min_abs, mant_bits, floor)
    with np.errstate(under="ignore"):
      ref_ulp = np.ldexp(1.0, np.frexp(min_abs)[1] - (mant_bits + 1))
      want = np.where(min_abs > 0.0, np.maximum(ref_ulp, floor), floor)
    self.assertEqual(got.dtype, np.float64)
    np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))

  def _make_delta_runner(self, kernel_dtype: str | None) -> Any:
    stats = sqnr.sqnr_stats
    runner = mock.create_autospec(stats.DeviceRunner, instance=True)
    runner.kernel_dtype.return_value = kernel_dtype

    def start_view_max(dt: str, r: Any, x: Any, sl: tuple[slice, ...]) -> Any:
      del dt
      val = stats.view_max_tile(
          sqnr.as_real(sqnr.default_read(r, sl)),
          sqnr.as_real(sqnr.default_read(x, sl)),
      )
      return stats.Pending(val, lambda res: res)

    def start_v1_delta(
        dt: str, r: Any, x: Any, c: Any, sl: tuple[slice, ...], psi: int
    ) -> Any:
      del dt
      rc = sqnr.as_real(sqnr.default_read(r, sl))
      mask = np.isfinite(rc)
      if not np.any(mask):
        val = None
      else:
        val = stats.v1_delta_tile(
            rc,
            mask,
            sqnr.as_real(sqnr.default_read(x, sl)),
            sqnr.as_real(sqnr.default_read(c, sl)),
            psi,
        )
      return stats.Pending(val, lambda res: res)

    runner.start_view_max.side_effect = start_view_max
    runner.start_v1_delta.side_effect = start_v1_delta
    runner.finish.side_effect = lambda pending: [
        p.finish(p.out) for p in pending
    ]
    return runner

  def test_v1fa_input_delta_device_dispatch_and_fallback(self):
    rng = np.random.default_rng(11)
    ref = rng.standard_normal((64, 96)).astype(np.float32)
    view = (ref - 0.1 * rng.standard_normal((64, 96))).astype(np.float32)
    cand = (ref + 1e-3 * rng.standard_normal((64, 96))).astype(np.float32)
    pairs = [(ref[:32], cand[:32]), (ref[32:], cand[32:])]
    views = [[view[:32], view[32:]]]
    cfg = sqnr.SqnrConfig.six_gate_v1_scaled(min_sqnr_db=44.0)
    host_ctx = sqnr._build_context(
        pairs, sqnr.default_read, views, 44.0, sqnr.PrecisionSpec()
    )
    leaf = sqnr._v1fa_leaf(host_ctx, cfg)
    self.assertFalse(leaf.ulp or leaf.int_grid)
    want = sqnr._v1fa_input_delta(host_ctx, leaf, "output")
    self.assertIsNotNone(want[0])

    # Dispatch through start_v1_delta without reading host tiles.
    device_runner = self._make_delta_runner("float64")
    forbid_read = mock.Mock(side_effect=AssertionError("unexpected host read"))
    device_ctx = dataclasses.replace(
        host_ctx, read=forbid_read, runner=device_runner
    )
    got_device = sqnr._v1fa_input_delta(device_ctx, leaf, "output")
    self.assertEqual(got_device, want)
    self.assertLen(
        device_runner.start_v1_delta.call_args_list,
        len(host_ctx.disjoint_tiles),
    )
    forbid_read.assert_not_called()

    # Fall back to host tile reads when kernel_dtype returns None.
    fallback_runner = self._make_delta_runner(None)
    spy_read = mock.Mock(wraps=sqnr.default_read)
    fallback_ctx = dataclasses.replace(
        host_ctx, read=spy_read, runner=fallback_runner
    )
    got_fallback = sqnr._v1fa_input_delta(fallback_ctx, leaf, "output")
    self.assertEqual(got_fallback, want)
    fallback_runner.start_v1_delta.assert_not_called()
    self.assertGreater(spy_read.call_count, 0)

  def test_v1fa_input_delta_need_csig_stays_on_host(self):
    rng = np.random.default_rng(12)
    ref = rng.standard_normal((64, 96)).astype(np.float32)
    view = (ref - 0.1 * rng.standard_normal((64, 96))).astype(np.float32)
    # Include one non finite element on the second shard to cover both mask
    # branches inside the need_csig host loop.
    ref[40, 10] = np.nan
    honest = (ref + 1e-3 * rng.standard_normal((64, 96))).astype(np.float32)
    passthrough = view.copy()
    passthrough[40, 10] = np.nan
    cfg = sqnr.SqnrConfig.six_gate_v1_scaled(min_sqnr_db=20.0)
    for label, cand in (("honest", honest), ("passthrough", passthrough)):
      with self.subTest(label):
        pairs = [(ref[:32], cand[:32]), (ref[32:], cand[32:])]
        views = [[view[:32], view[32:]]]
        host_ctx = sqnr._build_context(
            pairs, sqnr.default_read, views, 20.0, sqnr.PrecisionSpec()
        )
        leaf = dataclasses.replace(sqnr._v1fa_leaf(host_ctx, cfg), ulp=True)
        want = sqnr._v1fa_input_delta(host_ctx, leaf, "output")
        runner = self._make_delta_runner("float64")
        device_ctx = dataclasses.replace(host_ctx, runner=runner)
        got = sqnr._v1fa_input_delta(device_ctx, leaf, "output")
        self.assertEqual(got, want)
        runner.start_v1_delta.assert_not_called()
        if label == "honest":
          self.assertEqual(got[1], [])
        else:
          self.assertNotEmpty(got[1])

  @parameterized.named_parameters(
      ("plain_shard", False),
      ("boxed_tile_source", True),
  )
  def test_v1fa_shard_prefetch_and_tiled_fallback(self, boxed: bool):
    rng = np.random.default_rng(13)
    ref_arr = rng.standard_normal((128, 64)).astype(np.float32)
    cand_arr = (ref_arr + 2e-3 * rng.standard_normal((128, 64))).astype(
        np.float32
    )
    box = ((16, 144), (16, 80))
    if boxed:
      # Put distinct sentinel values outside the box to verify box slicing.
      backing_ref = np.full((160, 96), 1e6, dtype=np.float32)
      backing_cand = np.full((160, 96), -1e6, dtype=np.float32)
      backing_ref[16:144, 16:80] = ref_arr
      backing_cand[16:144, 16:80] = cand_arr
      ref_op: Any = sqnr.sqnr_stats.TileSource(backing_ref, box=box)
      cand_op: Any = sqnr.sqnr_stats.TileSource(backing_cand, box=box)
    else:
      backing_ref, backing_cand = ref_arr, cand_arr
      ref_op, cand_op = ref_arr, cand_arr
    cfg = sqnr.SqnrConfig.six_gate_v1_scaled()
    runs = sqnr._v1fa_tile_runs(ref_arr.shape, cfg.block_size, 2048)
    tile_count = sum(len(tiles) for _, tiles in runs)
    self.assertGreater(tile_count, 1)
    combined_bytes = ref_arr.nbytes + cand_arr.nbytes
    host_ctx = sqnr._build_context(
        [(ref_arr, cand_arr)], sqnr.default_read, (), 44.0, sqnr.PrecisionSpec()
    )
    shard_ctx = sqnr._build_context(
        [(ref_op, cand_op)], sqnr.default_read, (), 44.0, sqnr.PrecisionSpec()
    )
    with mock.patch.object(sqnr, "_V1FA_TILE_ELEMENTS", 2048):
      want = sqnr._six_gate_v1_fa_checks(host_ctx, cfg, "output")

      raw_calls: list[tuple[Any, tuple[slice, ...]]] = []

      def raw_read(x: Any, sl: tuple[slice, ...]) -> np.ndarray:
        raw_calls.append((x, sl))
        return sqnr.default_read(x, sl)

      wrapped_read = sqnr._reader(raw_read)
      ctx_calls: list[tuple[Any, tuple[slice, ...]]] = []

      def spy_read(x: Any, sl: tuple[slice, ...]) -> np.ndarray:
        ctx_calls.append((x, sl))
        return wrapped_read(x, sl)

      runner = mock.create_autospec(sqnr.sqnr_stats.DeviceRunner, instance=True)
      device_ctx = dataclasses.replace(shard_ctx, read=spy_read, runner=runner)

      with mock.patch.object(
          sqnr, "_V1FA_SHARD_FETCH_MAX_BYTES", combined_bytes
      ):
        got_prefetch = sqnr._six_gate_v1_fa_checks(device_ctx, cfg, "output")
      self.assertEqual(got_prefetch, want)
      self.assertEqual([sl for x, sl in ctx_calls if x is ref_op], [()])
      self.assertEqual([sl for x, sl in ctx_calls if x is cand_op], [()])
      if boxed:
        want_box = [(slice(16, 144), slice(16, 80))]
        self.assertEqual(
            [sl for x, sl in raw_calls if x is backing_ref], want_box
        )
        self.assertEqual(
            [sl for x, sl in raw_calls if x is backing_cand], want_box
        )

      ctx_calls.clear()
      raw_calls.clear()
      with mock.patch.object(
          sqnr, "_V1FA_SHARD_FETCH_MAX_BYTES", combined_bytes - 1
      ):
        got_tiled = sqnr._six_gate_v1_fa_checks(device_ctx, cfg, "output")
      self.assertEqual(got_tiled, want)
      ref_slices = [sl for x, sl in ctx_calls if x is ref_op]
      cand_slices = [sl for x, sl in ctx_calls if x is cand_op]
      self.assertLen(ref_slices, tile_count)
      self.assertLen(cand_slices, tile_count)
      self.assertNotIn((), ref_slices)
      self.assertNotIn((), cand_slices)


if __name__ == "__main__":
  absltest.main()
