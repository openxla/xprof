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
"""Unit tests for the SQNR report."""

import dataclasses
import json
import math
import os
import sys
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import ml_dtypes
import numpy as np

from xprof.xloop import compare_lib
from xprof.xloop import sqnr_report_lib
from xprof.xparity import sqnr

_BF16 = ml_dtypes.bfloat16
_F8 = ml_dtypes.float8_e4m3fn

# Reports of the reference SQNR adapter of the benchmark harness on the
# fixtures below, recorded with xparity's `sqnr` module.
_REFERENCE_REPORTS = os.path.join(
    os.path.dirname(__file__), "testdata", "sqnr_reference_reports.json"
)

_TOP_KEYS = (
    "status",
    "sqnr_status",
    "passed",
    "sqnr_db",
    "threshold_db",
    "threshold_source",
    "thresholds",
    "worst_sqnr_sample",
    "worst_sqnr_leaf",
    "enforced",
    "budget_bytes",
    "gate_math",
    "samples_total",
)
_LEAF_KEYS = (
    "path",
    "dtype",
    "sqnr_status",
    "passed",
    "sqnr_db",
    "threshold_db",
    "threshold_source",
)


@dataclasses.dataclass
class _Fixture:
  reference: list[Any]
  candidate: list[Any]
  atol: float | None = 1e-5
  min_sqnr_db: str = "auto"
  strict: bool = True
  enforced: bool = False
  budget_bytes: int | None = None


def _normal(seed: int, shape: tuple[int, ...]) -> np.ndarray:
  return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def _noisy(values: np.ndarray, relative: float, seed: int) -> np.ndarray:
  noise = np.random.default_rng(seed).standard_normal(values.shape)
  return (values.astype(np.float64) * (1.0 + relative * noise)).astype(
      np.float32
  )


def _fixtures() -> dict[str, _Fixture]:
  """Returns the parity fixtures, the same as in the recorded reports."""
  ref32 = _normal(1, (256, 256))
  ref_bf = ref32.astype(_BF16)
  honest_bf = _noisy(ref32, 2.0**-9, 2).astype(_BF16)
  gain_bf = (ref32 * np.float32(1.004)).astype(_BF16)
  spiked = honest_bf.astype(np.float32).copy()
  spiked.reshape(-1)[::2048] += 3.0
  spiked_bf = spiked.astype(_BF16)
  f32_noisy = _noisy(ref32, 1e-3, 3)
  ref_nan = ref32.copy()
  ref_nan[0, :4] = np.nan
  cand_nan_same = _noisy(ref_nan, 1e-6, 4)
  cand_nan_same[0, :4] = np.nan
  cand_nan_diff = cand_nan_same.copy()
  cand_nan_diff[1, 0] = np.nan
  ints = np.arange(64, dtype=np.int32).reshape(8, 8)
  ints_bad = ints.copy()
  ints_bad[0, 0] = 7
  zeros = np.zeros((16, 16), np.float32)
  tiny = np.full((16, 16), 1e-6, np.float32)
  big = np.full((16, 16), 1e-2, np.float32)
  return {
      "bf16_honest": _Fixture([ref_bf], [honest_bf]),
      "bf16_gain_error": _Fixture([ref_bf], [gain_bf]),
      "bf16_spike_strict": _Fixture([ref_bf], [spiked_bf]),
      "bf16_spike_not_strict": _Fixture([ref_bf], [spiked_bf], strict=False),
      "f32_default_floor": _Fixture([ref32], [f32_noisy]),
      "f32_explicit_floor": _Fixture([ref32], [f32_noisy], min_sqnr_db="70"),
      "exact": _Fixture([ref32], [ref32.copy()]),
      "nan_same_mask": _Fixture([ref_nan], [cand_nan_same]),
      "nan_mask_differs": _Fixture([ref_nan], [cand_nan_diff]),
      "int_exact": _Fixture([ints], [ints.copy()]),
      "int_mismatch": _Fixture([ints], [ints_bad]),
      "int_dtype_mismatch": _Fixture([ints], [ints.astype(np.int64)]),
      "zero_ref_within_atol": _Fixture([zeros], [tiny], atol=1e-5),
      "zero_ref_over_atol": _Fixture([zeros], [big], atol=1e-5),
      "zero_ref_exact": _Fixture([zeros], [zeros.copy()]),
      "downcast_f8_vs_bf16": _Fixture([ref_bf], [ref32.astype(_F8)]),
      "downcast_bf16_vs_f32": _Fixture([ref32], [ref_bf]),
      "wider_f32_vs_bf16": _Fixture([ref_bf], [f32_noisy]),
      "shape_mismatch": _Fixture([ref32], [ref32[:128]]),
      "two_leaves_two_samples": _Fixture(
          [(ref_bf, ref32), (ref_bf, ref32)],
          [(honest_bf, f32_noisy), (gain_bf, ref32.copy())],
      ),
      "budget_skips_first": _Fixture(
          [(ref32, ints)], [(f32_noisy, ints.copy())], budget_bytes=4096
      ),
      "enforced_gain_error": _Fixture([ref_bf], [gain_bf], enforced=True),
      "enforced_ignores_budget": _Fixture(
          [ref32], [f32_noisy], enforced=True, budget_bytes=16
      ),
  }


def _samples(outputs: list[Any]) -> list[list[Any]]:
  """Returns each sample's output as a list of flattened leaves."""
  return [
      list(sample) if isinstance(sample, tuple) else [sample]
      for sample in outputs
  ]


def _report(fixture: _Fixture) -> dict[str, Any]:
  kwargs = {}
  if fixture.budget_bytes is not None:
    kwargs["budget_bytes"] = fixture.budget_bytes
  return sqnr_report_lib.compare_outputs(
      _samples(fixture.reference),
      _samples(fixture.candidate),
      config=sqnr.SqnrConfig.from_options(
          min_sqnr_db=fixture.min_sqnr_db, strict=fixture.strict
      ),
      enforced=fixture.enforced,
      atol=fixture.atol,
      **kwargs,
  )


def _core(report: dict[str, Any]) -> dict[str, Any]:
  """Returns the keys of a report that the parity test compares."""
  core = {key: report.get(key) for key in _TOP_KEYS}
  core["samples"] = [
      {
          "status": sample["status"],
          "sqnr_status": sample["sqnr_status"],
          "passed": sample["passed"],
          "leaves": [
              {key: leaf.get(key) for key in _LEAF_KEYS}
              for leaf in sample["leaves"]
          ],
      }
      for sample in report["samples"]
  ]
  return core


class _Unreadable:
  """A leaf whose dtype cannot be read."""

  @property
  def dtype(self) -> Any:
    raise RuntimeError("cannot read the dtype")


def _config(min_db: str = "auto", strict: bool = True) -> sqnr.SqnrConfig:
  return sqnr.SqnrConfig.from_options(min_sqnr_db=min_db, strict=strict)


class ImportTest(absltest.TestCase):

  def test_import_loads_no_ml_framework(self):
    self.assertEqual(
        [name for name in ("jax", "torch") if name in sys.modules], []
    )


class ReferenceParityTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    with open(_REFERENCE_REPORTS) as f:
      cls.expected = json.load(f)

  def test_every_fixture_has_a_recorded_report(self):
    self.assertEqual(set(self.expected), set(_fixtures()))

  @parameterized.named_parameters((name, name) for name in sorted(_fixtures()))
  def test_report_matches_the_reference_adapter(self, name: str):
    got = json.loads(json.dumps(_core(_report(_fixtures()[name]))))
    want = self.expected[name]
    self.assertEqual(
        {k: v for k, v in got.items() if k not in ("sqnr_db", "samples")},
        {k: v for k, v in want.items() if k not in ("sqnr_db", "samples")},
    )
    if want["sqnr_db"] is None:
      self.assertIsNone(got["sqnr_db"])
    else:
      self.assertAlmostEqual(got["sqnr_db"], want["sqnr_db"], places=9)
    self.assertLen(got["samples"], len(want["samples"]))
    for got_sample, want_sample in zip(got["samples"], want["samples"]):
      for got_leaf, want_leaf in zip(
          got_sample.pop("leaves"), want_sample.pop("leaves")
      ):
        got_db, want_db = got_leaf.pop("sqnr_db"), want_leaf.pop("sqnr_db")
        self.assertEqual(got_leaf, want_leaf)
        if want_db is None:
          self.assertIsNone(got_db)
        else:
          self.assertAlmostEqual(got_db, want_db, places=9)
      self.assertEqual(got_sample, want_sample)


class CompareOutputsTest(absltest.TestCase):

  def test_report_is_json_safe(self):
    report = _report(_fixtures()["two_leaves_two_samples"])
    json.dumps(report, allow_nan=False)

  def test_gain_error_fails_the_bfloat16_auto_floor(self):
    report = _report(_fixtures()["bf16_gain_error"])
    self.assertFalse(report["passed"])
    self.assertEqual(report["sqnr_status"], sqnr.STATUS_OK)
    self.assertAlmostEqual(report["threshold_db"], 49.6, places=6)
    self.assertStartsWith(report["threshold_source"], "auto:bfloat16")
    self.assertLess(report["sqnr_db"], report["threshold_db"])

  def test_narrower_float_fails_at_the_reference_floor(self):
    report = _report(_fixtures()["downcast_f8_vs_bf16"])
    leaf = report["samples"][0]["leaves"][0]
    self.assertEqual(leaf["sqnr_status"], sqnr.STATUS_DTYPE_MISMATCH)
    self.assertFalse(leaf["passed"])
    self.assertEqual(leaf["dtype"], "bfloat16")
    self.assertAlmostEqual(leaf["threshold_db"], 49.6, places=6)
    self.assertIn("narrower than bfloat16", leaf["failed_reasons"][0])

  def test_wider_float_uses_its_own_floor(self):
    report = _report(_fixtures()["wider_f32_vs_bf16"])
    self.assertTrue(report["passed"])
    self.assertEqual(report["threshold_source"], sqnr.THRESHOLD_SOURCE_DEFAULT)

  def test_budget_skips_a_large_leaf_and_measures_a_later_small_one(self):
    report = _report(_fixtures()["budget_skips_first"])
    first, second = report["samples"][0]["leaves"]
    self.assertEqual(first["sqnr_status"], sqnr.STATUS_SKIPPED_OVER_BUDGET)
    self.assertTrue(first["passed"])
    self.assertIn("over the report-only budget", first["warnings"][0])
    self.assertEqual(second["sqnr_status"], sqnr.STATUS_DISCRETE_EXACT)
    self.assertEqual(report["budget_bytes"], 4096)

  def test_enforced_report_measures_every_leaf(self):
    report = _report(_fixtures()["enforced_ignores_budget"])
    self.assertIsNone(report["budget_bytes"])
    self.assertTrue(report["enforced"])
    self.assertEqual(report["sqnr_status"], sqnr.STATUS_OK)

  def test_explicit_floor_applies_to_every_leaf(self):
    report = _report(_fixtures()["f32_explicit_floor"])
    self.assertEqual(report["threshold_db"], 70.0)
    self.assertEqual(report["threshold_source"], sqnr.THRESHOLD_SOURCE_EXPLICIT)
    self.assertFalse(report["passed"])

  def test_strict_checks_catch_a_spike_that_the_floor_alone_reports(self):
    strict = _report(_fixtures()["bf16_spike_strict"])
    loose = _report(_fixtures()["bf16_spike_not_strict"])
    self.assertGreater(
        len(strict["failed_reasons"]), len(loose["failed_reasons"])
    )

  def test_worst_leaf_is_the_lowest_sqnr_over_samples(self):
    report = _report(_fixtures()["two_leaves_two_samples"])
    self.assertEqual(report["worst_sqnr_sample"], 1)
    self.assertEqual(report["worst_sqnr_leaf"], "[0]")
    self.assertLen(report["thresholds"], 2)

  def test_leaf_count_mismatch_is_a_tree_mismatch(self):
    leaf = np.ones(4, np.float32)
    report = sqnr_report_lib.compare_outputs(
        [[leaf, leaf]], [[leaf]], config=_config()
    )
    sample = report["samples"][0]
    self.assertEqual(sample["sqnr_status"], sqnr.STATUS_TREE_MISMATCH)
    self.assertFalse(report["passed"])
    self.assertEqual(report["status"], sqnr_report_lib.STATUS_OK)

  def test_sample_count_mismatch_is_an_error_report(self):
    leaf = np.ones(4, np.float32)
    report = sqnr_report_lib.compare_outputs(
        [[leaf]], [[leaf], [leaf]], config=_config()
    )
    self.assertEqual(report["status"], sqnr_report_lib.STATUS_ERROR)
    self.assertEqual(report["sqnr_status"], sqnr.STATUS_ERROR)
    self.assertFalse(report["passed"])
    self.assertEqual(report["samples"], [])

  def test_a_sample_that_cannot_be_measured_is_an_error_sample(self):
    report = sqnr_report_lib.compare_outputs(
        [[np.ones(4, np.float32)]],
        [[_Unreadable()]],
        config=_config(),
    )
    self.assertEqual(report["status"], sqnr_report_lib.STATUS_ERROR)
    self.assertEqual(
        report["samples"][0]["status"], sqnr_report_lib.STATUS_ERROR
    )

  def test_keys_of_one_type_compare_their_key_data(self):
    keys = compare_lib.HostKeys("key<fry>", np.arange(4, dtype=np.uint32))
    same = compare_lib.HostKeys("key<fry>", np.arange(4, dtype=np.uint32))
    report = sqnr_report_lib.compare_outputs(
        [[keys]], [[same]], config=_config()
    )
    self.assertTrue(report["passed"])
    self.assertEqual(report["sqnr_status"], sqnr.STATUS_DISCRETE_EXACT)

  def test_keys_of_another_type_are_not_numeric(self):
    keys = compare_lib.HostKeys("key<fry>", np.arange(4, dtype=np.uint32))
    other = compare_lib.HostKeys("key<rbg>", np.arange(4, dtype=np.uint32))
    report = sqnr_report_lib.compare_outputs(
        [[keys]], [[other]], config=_config()
    )
    leaf = report["samples"][0]["leaves"][0]
    self.assertEqual(leaf["sqnr_status"], sqnr.STATUS_DTYPE_MISMATCH)
    self.assertEqual(leaf["dtype"], "key<fry>")
    self.assertIn("is not numeric", leaf["failed_reasons"][0])

  def test_array_atol_is_not_used_for_a_zero_reference(self):
    zeros = np.zeros(4, np.float32)
    report = sqnr_report_lib.compare_outputs(
        [[zeros]],
        [[np.full(4, 1e-9, np.float32)]],
        config=_config(),
        atol=np.full(4, 1.0),
    )
    self.assertFalse(report["passed"])

  def test_nan_atol_is_not_used(self):
    zeros = np.zeros(4, np.float32)
    report = sqnr_report_lib.compare_outputs(
        [[zeros]],
        [[np.full(4, 1e-9, np.float32)]],
        config=_config(),
        atol=math.nan,
    )
    self.assertFalse(report["passed"])


class EnforceVerdictsTest(absltest.TestCase):

  def test_only_an_ok_passed_sample_passes(self):
    report = _report(_fixtures()["two_leaves_two_samples"])
    failures = sqnr_report_lib.enforce_verdicts(report, 2)
    self.assertEqual(failures[0], "")
    self.assertStartsWith(failures[1], "SQNR check failed: [0]: sqnr_db")
    self.assertFalse(sqnr_report_lib.is_measurement_error(failures[1]))

  def test_error_sample_is_a_measurement_error(self):
    report = {"samples": [{"status": "error", "failed_reasons": ["boom"]}]}
    failures = sqnr_report_lib.enforce_verdicts(report, 1)
    self.assertEqual(failures, ["SQNR measurement error: boom"])
    self.assertTrue(sqnr_report_lib.is_measurement_error(failures[0]))

  def test_missing_reasons_fall_back_to_the_status(self):
    report = {
        "samples": [{"status": "ok", "passed": False, "sqnr_status": "x"}]
    }
    self.assertEqual(
        sqnr_report_lib.enforce_verdicts(report, 1), ["SQNR check failed: x"]
    )

  def test_a_report_without_each_sample_fails_every_sample(self):
    report = {"samples": [], "failed_reasons": ["no outputs"]}
    self.assertEqual(
        sqnr_report_lib.enforce_verdicts(report, 2),
        ["SQNR check failed: no SQNR report for each sample: no outputs"] * 2,
    )


class ResolveOptionsTest(parameterized.TestCase):

  def test_default_is_off_with_the_auto_floor(self):
    options = sqnr_report_lib.resolve_options(environ={})
    self.assertEqual(options, sqnr_report_lib.SqnrOptions())
    self.assertFalse(options.report)
    self.assertEqual(options.floor_source, sqnr_report_lib.FLOOR_SOURCE_DEFAULT)

  def test_report_only(self):
    options = sqnr_report_lib.resolve_options(xparity_sqnr=True, environ={})
    self.assertTrue(options.report)
    self.assertFalse(options.enforce)

  def test_min_sqnr_db_sets_the_floor_and_enforces(self):
    options = sqnr_report_lib.resolve_options(min_sqnr_db=44, environ={})
    self.assertEqual(
        (options.report, options.enforce, options.min_db),
        (True, True, "44"),
    )
    self.assertEqual(options.floor_source, sqnr_report_lib.FLOOR_SOURCE_FLAG)

  def test_min_sqnr_db_auto_any_case(self):
    options = sqnr_report_lib.resolve_options(min_sqnr_db=" Auto ", environ={})
    self.assertEqual(options.min_db, "auto")

  def test_min_sqnr_db_with_explicit_enforce_is_allowed(self):
    options = sqnr_report_lib.resolve_options(
        min_sqnr_db="44", xparity_sqnr_enforce=True, environ={}
    )
    self.assertTrue(options.enforce)

  def test_long_forms_decide_without_min_sqnr_db(self):
    options = sqnr_report_lib.resolve_options(
        xparity_sqnr_min_db="30", xparity_sqnr_enforce=True, environ={}
    )
    self.assertEqual((options.min_db, options.enforce), ("30", True))

  def test_enforce_alone_keeps_the_auto_floor(self):
    options = sqnr_report_lib.resolve_options(
        xparity_sqnr_enforce=True, environ={}
    )
    self.assertEqual((options.min_db, options.report), ("auto", True))
    # The enforcement came from a flag, so the source is the flag.
    self.assertEqual(options.floor_source, sqnr_report_lib.FLOOR_SOURCE_FLAG)

  def test_environment_sets_an_enforced_floor(self):
    options = sqnr_report_lib.resolve_options(
        environ={sqnr_report_lib.MIN_SQNR_DB_ENV: " 40 "}
    )
    self.assertEqual(
        (options.report, options.enforce, options.min_db),
        (True, True, "40"),
    )
    self.assertEqual(options.floor_source, sqnr_report_lib.FLOOR_SOURCE_ENV)
    self.assertEqual(options.floor_env, "XLOOP_MIN_SQNR_DB")

  def test_flags_and_the_default_record_no_variable(self):
    for options in (
        sqnr_report_lib.resolve_options(environ={}),
        sqnr_report_lib.resolve_options(min_sqnr_db="40", environ={}),
    ):
      self.assertEqual(options.floor_env, "")

  def test_each_floor_variable_sets_the_floor_and_is_recorded(self):
    self.assertEqual(
        sqnr_report_lib.MIN_SQNR_DB_ENVS[0], sqnr_report_lib.MIN_SQNR_DB_ENV
    )
    for name in sqnr_report_lib.MIN_SQNR_DB_ENVS:
      options = sqnr_report_lib.resolve_options(environ={name: "41"})
      self.assertEqual(
          (options.enforce, options.min_db, options.floor_env),
          (True, "41", name),
      )

  def test_two_floor_variables_are_an_error(self):
    first, *others = sqnr_report_lib.MIN_SQNR_DB_ENVS
    # Any second name in the tuple conflicts. The open-source tuple has one
    # name, so a made-up second name stands in for it there.
    second = others[0] if others else "OTHER_MIN_SQNR_DB"
    with mock.patch.object(
        sqnr_report_lib, "MIN_SQNR_DB_ENVS", (first, second)
    ):
      with self.assertRaisesRegex(ValueError, "both set the SQNR floor"):
        sqnr_report_lib.resolve_options(environ={first: "40", second: "40"})
      # One of them empty is not a conflict.
      options = sqnr_report_lib.resolve_options(
          environ={first: " ", second: "42"}
      )
      self.assertEqual((options.min_db, options.floor_env), ("42", second))

  def test_empty_environment_value_is_unset(self):
    options = sqnr_report_lib.resolve_options(
        environ={sqnr_report_lib.MIN_SQNR_DB_ENV: "  "}
    )
    self.assertFalse(options.report)

  @parameterized.named_parameters(
      ("min_db", {"xparity_sqnr_min_db": "30"}, "30", False),
      ("enforce", {"xparity_sqnr_enforce": True}, "auto", True),
      ("no_enforce", {"xparity_sqnr_enforce": False}, "auto", False),
  )
  def test_long_forms_win_over_the_environment(
      self, flags: dict[str, Any], min_db: str, enforce: bool
  ):
    options = sqnr_report_lib.resolve_options(
        environ={sqnr_report_lib.MIN_SQNR_DB_ENV: "40"}, **flags
    )
    self.assertEqual((options.min_db, options.enforce), (min_db, enforce))
    self.assertNotEqual(options.floor_source, sqnr_report_lib.FLOOR_SOURCE_ENV)

  def test_min_sqnr_db_wins_over_the_environment(self):
    options = sqnr_report_lib.resolve_options(
        min_sqnr_db="45", environ={sqnr_report_lib.MIN_SQNR_DB_ENV: "40"}
    )
    self.assertEqual(options.min_db, "45")
    self.assertEqual(options.floor_source, sqnr_report_lib.FLOOR_SOURCE_FLAG)

  def test_min_sqnr_db_with_the_long_floor_is_an_error(self):
    with self.assertRaisesRegex(ValueError, "both set the SQNR floor"):
      sqnr_report_lib.resolve_options(
          min_sqnr_db="40", xparity_sqnr_min_db="30", environ={}
      )

  def test_min_sqnr_db_with_no_enforce_is_an_error(self):
    with self.assertRaisesRegex(ValueError, "--noxparity_sqnr_enforce"):
      sqnr_report_lib.resolve_options(
          min_sqnr_db="40", xparity_sqnr_enforce=False, environ={}
      )

  @parameterized.named_parameters(
      ("empty", ""),
      ("zero", "0"),
      ("negative", "-3"),
      ("inf", "inf"),
      ("nan", "nan"),
      ("word", "loud"),
      ("bool", True),
  )
  def test_invalid_floors_are_errors(self, value: Any):
    with self.assertRaises(ValueError):
      sqnr_report_lib.resolve_options(min_sqnr_db=value, environ={})
    with self.assertRaises(ValueError):
      sqnr_report_lib.resolve_options(xparity_sqnr_min_db=value, environ={})

  def test_invalid_environment_value_is_an_error(self):
    with self.assertRaisesRegex(ValueError, "XLOOP_MIN_SQNR_DB"):
      sqnr_report_lib.resolve_options(
          environ={sqnr_report_lib.MIN_SQNR_DB_ENV: "loud"}
      )

  def test_an_invalid_value_is_reported_before_a_conflict(self):
    with self.assertRaisesRegex(ValueError, "positive finite"):
      sqnr_report_lib.resolve_options(
          min_sqnr_db="0", xparity_sqnr_min_db="30", environ={}
      )

  def test_config_follows_the_options(self):
    config = sqnr_report_lib.SqnrOptions(min_db="40", strict=False).config()
    self.assertEqual(config.min_sqnr_db, 40.0)
    self.assertFalse(config.strict)
    self.assertEqual(config.gate_math, sqnr.GATE_MATH_DERIVED)


if __name__ == "__main__":
  absltest.main()
