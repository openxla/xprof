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
from collections.abc import Callable
import hashlib
import json
import math
import os
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import ml_dtypes
import numpy as np

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import baseline_lib
from xprof.xloop import kernel_result_lib

_GPU = xloop_item_pb2.XLoopRequest.PLATFORM_GPU
_TimingSource = xloop_item_pb2.RoleResult.TimingSource
_TRACE = xloop_item_pb2.RoleResult.TIMING_SOURCE_TRACE
_WALL_CLOCK = xloop_item_pb2.RoleResult.TIMING_SOURCE_WALL_CLOCK
_GPU_NAME = xloop_item_pb2.XLoopRequest.Platform.Name(_GPU)


def _sha(path: str) -> str:
  with open(path, "rb") as f:
    return hashlib.sha256(f.read()).hexdigest()


class FilesTest(absltest.TestCase):

  def test_arrays_round_trip_with_extension_dtypes(self):
    path = os.path.join(self.create_tempdir().full_path, "a.npz")
    arrays = {
        "f32": np.arange(4, dtype=np.float32),
        "bf16": np.arange(4).astype(ml_dtypes.bfloat16),
        "i8": np.arange(3, dtype=np.int8),
    }
    baseline_lib.save_arrays(path, arrays)
    loaded = baseline_lib.load_arrays(path)
    self.assertCountEqual(loaded, arrays)
    for name, array in arrays.items():
      self.assertEqual(loaded[name].dtype, array.dtype)
      np.testing.assert_array_equal(loaded[name], array)

  def test_arrays_round_trip_with_every_narrow_ml_dtype(self):
    path = os.path.join(self.create_tempdir().full_path, "a.npz")
    arrays = {
        "i4": np.array([-8, -1, 0, 7], dtype=ml_dtypes.int4),
        "u4": np.array([0, 1, 15], dtype=ml_dtypes.uint4),
        "i2": np.array([-2, 0, 1], dtype=ml_dtypes.int2),
        "f4": np.array([0.5, -6.0], dtype=ml_dtypes.float4_e2m1fn),
        "e4m3fnuz": np.array([1.0, -0.25], dtype=ml_dtypes.float8_e4m3fnuz),
        "e5m2fnuz": np.array([2.0], dtype=ml_dtypes.float8_e5m2fnuz),
    }
    baseline_lib.save_arrays(path, arrays)
    loaded = baseline_lib.load_arrays(path)
    self.assertCountEqual(loaded, arrays)
    for name, array in arrays.items():
      self.assertEqual(loaded[name].dtype, array.dtype, name)
      self.assertEqual(loaded[name].tobytes(), array.tobytes(), name)

  def test_loads_a_file_in_the_four_dtype_format(self):
    path = os.path.join(self.create_tempdir().full_path, "old.npz")
    arrays = {
        "bf16": np.array([1.0, -2.5], dtype=ml_dtypes.bfloat16),
        "e4m3fn": np.array([0.5], dtype=ml_dtypes.float8_e4m3fn),
        "e5m2": np.array([4.0], dtype=ml_dtypes.float8_e5m2),
        "e4m3b11": np.array([0.125], dtype=ml_dtypes.float8_e4m3b11fnuz),
        "f32": np.arange(3, dtype=np.float32),
    }
    # The bytes that the earlier `save_arrays` wrote: each extension leaf as
    # the unsigned integers of its width, and a JSON map of the names.
    stored = {}
    names = {}
    for name, array in arrays.items():
      if array.dtype != np.float32:
        names[name] = array.dtype.name
        array = array.view(np.dtype(f"uint{8 * array.dtype.itemsize}"))
      stored[name] = array
    stored["__xloop_dtypes__"] = np.frombuffer(
        json.dumps(names, sort_keys=True).encode("utf-8"), dtype=np.uint8
    )
    with open(path, "wb") as f:
      np.savez(f, **stored)

    loaded = baseline_lib.load_arrays(path)
    self.assertCountEqual(loaded, arrays)
    for name, array in arrays.items():
      self.assertEqual(loaded[name].dtype, array.dtype, name)
      self.assertEqual(loaded[name].tobytes(), array.tobytes(), name)

  def test_rejects_a_dtype_name_that_is_not_an_ml_dtype(self):
    tmp = self.create_tempdir().full_path
    for bad in ("float32", "finfo", "__class__", "no_such_dtype", 3):
      with self.subTest(bad=bad):
        path = os.path.join(tmp, "bad.npz")
        with open(path, "wb") as f:
          np.savez(
              f,
              x=np.zeros(2, dtype=np.uint8),
              __xloop_dtypes__=np.frombuffer(
                  json.dumps({"x": bad}).encode("utf-8"), dtype=np.uint8
              ),
          )
        with self.assertRaisesRegex(ValueError, "not an ml_dtypes dtype"):
          baseline_lib.load_arrays(path)

  def test_rejects_bits_of_the_wrong_width(self):
    path = os.path.join(self.create_tempdir().full_path, "bad.npz")
    with open(path, "wb") as f:
      np.savez(
          f,
          x=np.zeros(2, dtype=np.uint32),
          __xloop_dtypes__=np.frombuffer(
              json.dumps({"x": "bfloat16"}).encode("utf-8"), dtype=np.uint8
          ),
      )
    with self.assertRaisesRegex(ValueError, "not as the bits of bfloat16"):
      baseline_lib.load_arrays(path)

  def test_samples_round_trip(self):
    path = os.path.join(self.create_tempdir().full_path, "goldens.npz")
    samples = {0: [np.ones(2), np.zeros(3)], 7: [np.full(2, 5.0), np.ones(3)]}
    baseline_lib.save_samples(path, samples)
    loaded = baseline_lib.load_samples(path)
    self.assertEqual(sorted(loaded), [0, 7])
    np.testing.assert_array_equal(loaded[7][0], samples[7][0])
    self.assertLen(loaded[0], 2)

  def test_input_digest_depends_on_bits_dtype_and_order(self):
    a = [np.arange(4, dtype=np.float32)]
    b = [np.arange(4, dtype=np.float32) + 1]
    digest = baseline_lib.host_inputs_digest([a, b])
    self.assertLen(digest, 64)
    self.assertEqual(digest, baseline_lib.host_inputs_digest([a, b]))
    self.assertNotEqual(digest, baseline_lib.host_inputs_digest([b, a]))
    self.assertNotEqual(
        digest,
        baseline_lib.host_inputs_digest([[x.astype(np.float64) for x in a], b]),
    )

  def test_load_baseline_checks_the_record_and_golden_shas(self):
    tmp = self.create_tempdir().full_path
    golden = os.path.join(tmp, "g.npz")
    baseline_lib.save_samples(golden, {0: [np.ones(2)]})
    record = xloop_item_pb2.BaselineRecord(
        schema="baseline_record.v1", accelerator="h100"
    )
    record.configs.add(
        name="c0",
        input_digest="d" * 64,
        golden_outputs_uri="g.npz",
        golden_outputs_sha256=_sha(golden),
    )
    path = os.path.join(tmp, "baseline.txtpb")
    with open(path, "w") as f:
      f.write(str(record))

    loaded = baseline_lib.load_baseline(path, _sha(path))
    self.assertEqual(loaded.golden_paths, {"c0": golden})
    config = loaded.config("c0")
    assert config is not None
    self.assertEqual(config.input_digest, "d" * 64)
    self.assertIsNone(loaded.config("c1"))

    with self.assertRaisesRegex(kernel_result_lib.RequestError, "SHA-256"):
      baseline_lib.load_baseline(path, "0" * 64)
    record.configs[0].golden_outputs_sha256 = "0" * 64
    with open(path, "w") as f:
      f.write(str(record))
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "golden"):
      baseline_lib.load_baseline(path, "")

  def test_staged_goldens_are_found_by_sha_and_checked(self):
    tmp = self.create_tempdir().full_path
    golden = os.path.join(tmp, "g.npz")
    baseline_lib.save_samples(golden, {0: [np.ones(2)]})
    sha = _sha(golden)
    staged_dir = os.path.join(tmp, "engine_inputs", "goldens")
    os.makedirs(staged_dir)
    os.rename(golden, os.path.join(staged_dir, sha))
    record = xloop_item_pb2.BaselineRecord()
    record.configs.add(
        name="c0",
        golden_outputs_uri="gs://bucket/g.npz",
        golden_outputs_sha256=sha,
    )
    path = os.path.join(tmp, "baseline.txtpb")
    with open(path, "w") as f:
      f.write(str(record))

    loaded = baseline_lib.load_baseline(path, "", golden_dir=staged_dir)
    self.assertEqual(loaded.golden_paths["c0"], os.path.join(staged_dir, sha))
    # Without the staged copy, the remote URI is refused.
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "file://"):
      baseline_lib.load_baseline(path, "")
    # A staged file whose bytes do not match its name fails closed.
    with open(os.path.join(staged_dir, sha), "wb") as f:
      f.write(b"tampered")
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "SHA-256"):
      baseline_lib.load_baseline(path, "", golden_dir=staged_dir)


class CompareTest(absltest.TestCase):

  def test_matching_outputs(self):
    goldens = {0: [np.array([1.0, 2.0, 4.0], np.float32)]}
    candidate = {0: [np.array([1.0, 2.0, 4.0005], np.float32)]}
    compare, note = baseline_lib.golden_compare(candidate, goldens, 1e-3, 1e-3)
    self.assertEqual(note, "")
    self.assertTrue(compare.outputs_match)
    self.assertAlmostEqual(compare.max_abs, 0.0005, places=5)
    self.assertAlmostEqual(compare.max_rel, 0.0005 / 4, places=6)
    self.assertGreater(compare.sqnr_db, 60)
    self.assertTrue(compare.ulp.HasField("max_ulp"))

  def test_a_nan_output_is_an_infinite_error(self):
    goldens = {0: [np.array([1.0, 2.0, np.inf, np.nan], np.float32)]}
    exact = {0: [np.array([1.0, 2.0, np.inf, np.nan], np.float32)]}
    nan_output = {0: [np.array([1.0, np.nan, np.inf, np.nan], np.float32)]}
    compare, _ = baseline_lib.golden_compare(exact, goldens, 1e-3, 1e-3)
    self.assertEqual((compare.max_abs, compare.max_rel), (0.0, 0.0))
    self.assertFalse(compare.HasField("sqnr_db"))
    compare, _ = baseline_lib.golden_compare(nan_output, goldens, 1e-3, 1e-3)
    self.assertFalse(compare.outputs_match)
    self.assertEqual(compare.max_abs, math.inf)
    self.assertEqual(compare.max_rel, math.inf)
    self.assertEqual(compare.sqnr_db, -math.inf)

  def test_a_wrong_epsilon_fails_the_golden_check(self):
    goldens = {0: [np.array([1.0, 2.0], np.float32)]}
    candidate = {0: [np.array([1.01, 2.02], np.float32)]}
    compare, _ = baseline_lib.golden_compare(candidate, goldens, 1e-3, 1e-3)
    self.assertFalse(compare.outputs_match)

  def test_no_common_sample_leaves_the_match_unset(self):
    compare, note = baseline_lib.golden_compare(
        {1: [np.ones(2)]}, {0: [np.ones(2)]}, 1e-3, 1e-3
    )
    self.assertFalse(compare.HasField("outputs_match"))
    self.assertIn("no sample", note)

  def test_a_shape_difference_fails(self):
    compare, note = baseline_lib.golden_compare(
        {0: [np.ones(3)]}, {0: [np.ones(2)]}, 1e-3, 1e-3
    )
    self.assertFalse(compare.outputs_match)
    self.assertIn("shape", note)

  def test_integer_off_by_one_fails_the_golden_check(self):
    # Within rtol of the value, but integers must be exact.
    goldens = {0: [np.array([100, 7], np.int32)]}
    candidate = {0: [np.array([101, 7], np.int32)]}
    compare, note = baseline_lib.golden_compare(candidate, goldens, 1e-3, 1e-2)
    self.assertFalse(compare.outputs_match)
    self.assertTrue(note.startswith("golden: sample 0: leaf 0: "), note)
    self.assertEqual(compare.max_abs, 1.0)

  def test_dtype_mismatch_fails_the_golden_check(self):
    goldens = {0: [np.array([1.0, 2.0], np.float32)]}
    candidate = {0: [np.array([1.0, 2.0], np.float64)]}
    compare, note = baseline_lib.golden_compare(candidate, goldens, 1e-3, 1e-3)
    self.assertFalse(compare.outputs_match)
    self.assertIn("dtype float64 vs reference float32", note)

  def test_error_stats_ignores_matched_infinities_in_scale(self):
    max_abs, max_rel, sqnr = baseline_lib._error_stats(
        [np.array([np.inf, 3.0])], [np.array([np.inf, 2.0])]
    )
    assert sqnr is not None  # Narrows the type for the type checker.
    self.assertEqual(max_abs, 1.0)
    self.assertEqual(max_rel, 0.5)
    self.assertAlmostEqual(sqnr, 10.0 * math.log10(4.0))
    # An infinite error is an infinite relative error.
    max_abs, max_rel, _ = baseline_lib._error_stats(
        [np.array([1.0, 1.0])], [np.array([np.inf, 1.0])]
    )
    self.assertEqual((max_abs, max_rel), (math.inf, math.inf))

  def test_error_stats_ignores_matched_nan_in_scale(self):
    max_abs, max_rel, sqnr = baseline_lib._error_stats(
        [np.array([np.nan, 3.0])], [np.array([np.nan, 2.0])]
    )
    assert sqnr is not None  # Narrows the type for the type checker.
    self.assertEqual(max_abs, 1.0)
    self.assertEqual(max_rel, 0.5)
    self.assertAlmostEqual(sqnr, 10.0 * math.log10(4.0))

  def test_oracle_error_of_a_low_precision_output_is_larger(self):
    oracle = {0: [np.linspace(0.1, 1.0, 64)]}
    f32 = {0: [oracle[0][0].astype(np.float32)]}
    bf16 = {0: [oracle[0][0].astype(ml_dtypes.bfloat16)]}
    err32, note = baseline_lib.oracle_error(f32, oracle)
    err16, _ = baseline_lib.oracle_error(bf16, oracle)
    assert err32 is not None and err16 is not None
    self.assertEqual(note, "")
    self.assertEqual(err32.oracle, "float64-reference")
    self.assertLess(err32.max_abs, err16.max_abs)
    # Each output is the oracle rounded to its own dtype: 0 ULP.
    self.assertEqual(err16.ulp.max_ulp, 0)

  def test_oracle_error_counts_the_imaginary_part(self):
    oracle = {0: [np.array([1 + 1j, 2 + 2j], dtype=np.complex128)]}
    candidate = {0: [np.array([1 + 0j, 2 + 2j], dtype=np.complex64)]}
    error, note = baseline_lib.oracle_error(candidate, oracle)
    assert error is not None
    self.assertEqual(note, "")
    self.assertAlmostEqual(error.max_abs, 1.0)
    self.assertTrue(error.HasField("sqnr_db"))


_DEVICE = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST
_CPU = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_CPU_F64
_UNSPECIFIED = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_UNSPECIFIED


class OracleDeviceTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("explicit_device", _DEVICE, ["float32"], _DEVICE),
      ("explicit_cpu", _CPU, ["bfloat16"], _CPU),
      ("bfloat16_outputs", _UNSPECIFIED, ["float32", "bfloat16"], _DEVICE),
      ("float16_outputs", _UNSPECIFIED, ["float16"], _DEVICE),
      ("float8_outputs", _UNSPECIFIED, ["float8_e4m3fn"], _DEVICE),
      (
          "float32_outputs",
          _UNSPECIFIED,
          ["float32", "int32", "complex64"],
          _CPU,
      ),
      ("float64_outputs", _UNSPECIFIED, ["float64"], _CPU),
      ("no_floating_outputs", _UNSPECIFIED, ["int32", "bool"], _CPU),
      ("unknown_outputs", _UNSPECIFIED, [], _CPU),
  )
  def test_resolve(
      self,
      requested: xloop_item_pb2.OracleDevice,
      dtypes: list[str],
      expected: xloop_item_pb2.OracleDevice,
  ):
    self.assertEqual(
        baseline_lib.resolve_oracle_device(requested, dtypes), expected
    )

  @parameterized.named_parameters(
      ("cpu_reference", False, _CPU, "float64-reference"),
      ("cpu_oracle_code", True, _CPU, "float64-oracle-code"),
      ("device_reference", False, _DEVICE, "float32-highest-reference"),
      ("device_oracle_code", True, _DEVICE, "float32-highest-oracle-code"),
  )
  def test_oracle_label(
      self,
      has_code: bool,
      device: xloop_item_pb2.OracleDevice,
      expected: str,
  ):
    self.assertEqual(baseline_lib.oracle_label(has_code, device), expected)

  def test_the_oracle_error_records_its_device(self):
    exact = np.linspace(-1.0, 1.0, 64)

    error, note = baseline_lib.oracle_error(
        {0: [exact.astype(np.float32)]},
        {0: [exact]},
        baseline_lib.oracle_label(False, _DEVICE),
        device=_DEVICE,
    )

    self.assertEqual(note, "")
    self.assertIsNotNone(error)
    self.assertEqual(error.device, _DEVICE)
    self.assertEqual(error.oracle, "float32-highest-reference")


class CrossPlatformTest(absltest.TestCase):

  def test_ratio_and_a_fixed_seed_interval(self):
    baseline = {"c0": [20.0, 21.0, 19.0, 20.5, 19.5]}
    candidate = {"c0": [10.0, 10.5, 9.5, 10.2, 9.8]}
    compare, note = baseline_lib.cross_platform(
        baseline,
        candidate,
        baseline_platform=_GPU,
        baseline_accelerator="h100",
    )
    self.assertEqual(note, "")
    assert compare is not None
    self.assertAlmostEqual(compare.ratio, 2.0)
    self.assertAlmostEqual(compare.baseline_median_us, 20.0)
    self.assertAlmostEqual(compare.candidate_median_us, 10.0)
    self.assertLessEqual(compare.ratio_ci_low, compare.ratio)
    self.assertGreaterEqual(compare.ratio_ci_high, compare.ratio)
    again, _ = baseline_lib.cross_platform(
        baseline,
        candidate,
        baseline_platform=_GPU,
        baseline_accelerator="h100",
    )
    self.assertEqual(compare, again)
    self.assertEqual(
        compare.normalization, xloop_item_pb2.CROSS_NORMALIZATION_NONE
    )

  def test_configs_count_with_equal_weight(self):
    compare, _ = baseline_lib.cross_platform(
        {"a": [10.0] * 3, "b": [10.0] * 30},
        {"a": [5.0] * 3, "b": [20.0] * 30},
        baseline_platform=_GPU,
        baseline_accelerator="l4",
    )
    assert compare is not None
    self.assertAlmostEqual(compare.ratio, 1.0)

  def test_no_shared_config(self):
    compare, note = baseline_lib.cross_platform(
        {"a": [1.0]},
        {"b": [1.0]},
        baseline_platform=_GPU,
        baseline_accelerator="l4",
    )
    self.assertIsNone(compare)
    self.assertIn("no config", note)

  def test_cross_platform_refuses_unimplemented_normalization(self):
    for name in ("PER_CHIP", "PER_DOLLAR"):
      with self.subTest(name=name):
        compare, note = baseline_lib.cross_platform(
            {"a": [10.0] * 3},
            {"a": [5.0] * 3},
            baseline_platform=_GPU,
            baseline_accelerator="h100",
            normalization=name,
        )
        self.assertIsNone(compare)
        self.assertIn("not implemented", note)


class AnnotateTest(absltest.TestCase):

  def test_digest_match_and_baseline_oracle_error(self):
    result = xloop_item_pb2.ExecutionResult()
    result.custom_role_result.input_sha256 = "a" * 64
    config = xloop_item_pb2.BaselineConfig(name="c0", input_digest="a" * 64)
    config.baseline_vs_oracle.max_abs = 0.25
    self.assertEqual(baseline_lib.annotate_result(result, config), [])
    compare = result.custom_role_result.golden_compare
    self.assertTrue(compare.input_digest_match)
    self.assertEqual(compare.baseline_oracle_error.max_abs, 0.25)

    config.input_digest = "b" * 64
    findings = baseline_lib.annotate_result(result, config)
    self.assertFalse(compare.input_digest_match)
    self.assertLen(findings, 1)
    self.assertTrue(findings[0].startswith("custom: input digest"))

  def test_each_finding_is_noted_once_on_its_role(self):
    result = xloop_item_pb2.ExecutionResult()
    result.custom_role_result.input_sha256 = "a" * 64
    result.optimized_role_result.input_sha256 = "c" * 64
    config = xloop_item_pb2.BaselineConfig(name="c0", input_digest="b" * 64)
    findings = baseline_lib.annotate_result(result, config)
    self.assertLen(findings, 2)
    self.assertEqual(
        list(result.custom_role_result.timing_notes),
        [f"baseline: input digest {'a' * 64} is not the baseline's {'b' * 64}"],
    )
    self.assertEqual(
        list(result.optimized_role_result.timing_notes),
        [f"baseline: input digest {'c' * 64} is not the baseline's {'b' * 64}"],
    )
    self.assertFalse(result.HasField("reference_role_result"))

  def test_fill_cross_platform(self):
    item = xloop_item_pb2.XLoopItem()
    result = item.execution_results["c0"]
    result.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    for t in (5.0, 5.0, 5.0):
      result.sample_execution_results.add(custom_execution_time=t)
    record = xloop_item_pb2.BaselineRecord(accelerator="h100")
    record.configs.add(name="c0", device_us=[10.0, 10.0, 10.0])
    baseline = baseline_lib.LoadedBaseline(record, "s", {})
    self.assertEqual(baseline_lib.fill_cross_platform(item, baseline), "")
    cross = item.execution_report.cross_platform
    self.assertTrue(math.isclose(cross.ratio, 2.0))


def _cross_item(
    configs: dict[str, tuple[float, float, _TimingSource]],
) -> tuple[xloop_item_pb2.XLoopItem, baseline_lib.LoadedBaseline]:
  """Builds an item and its baseline.

  Args:
    configs: By config name: the baseline time, the candidate time and the
      custom role's timing source. A baseline time of 0 gives no baseline times.

  Returns:
    The executed item and its baseline.
  """
  item = xloop_item_pb2.XLoopItem()
  record = xloop_item_pb2.BaselineRecord(accelerator="h100")
  for name, (baseline_us, candidate_us, source) in configs.items():
    result = item.execution_results[name]
    result.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    result.custom_role_result.timing_source = source
    for _ in range(3):
      result.sample_execution_results.add(custom_execution_time=candidate_us)
    record.configs.add(
        name=name, device_us=[baseline_us] * 3 if baseline_us else []
    )
  return item, baseline_lib.LoadedBaseline(record, "s", {})


class FillCrossPlatformTest(absltest.TestCase):

  def test_fill_cross_platform_skips_report_only_configs(self):
    # Config a: ratio 1.0, scored. Config b: ratio 4.0, report only.
    configs = {"a": (10.0, 10.0, _TRACE), "b": (40.0, 10.0, _TRACE)}
    before, baseline = _cross_item(configs)
    self.assertEqual(baseline_lib.fill_cross_platform(before, baseline), "")
    self.assertAlmostEqual(before.execution_report.cross_platform.ratio, 2.0)
    after, baseline = _cross_item(configs)
    note = baseline_lib.fill_cross_platform(after, baseline, scored=["a"])
    self.assertEqual(note, "")
    self.assertAlmostEqual(after.execution_report.cross_platform.ratio, 1.0)

  def test_scoring_every_config_keeps_the_ratio(self):
    for configs in (
        {"c0": (10.0, 5.0, _TRACE)},
        {"a": (10.0, 10.0, _TRACE), "b": (40.0, 10.0, _TRACE)},
    ):
      with self.subTest(configs=sorted(configs)):
        before, baseline = _cross_item(configs)
        baseline_lib.fill_cross_platform(before, baseline)
        after, baseline = _cross_item(configs)
        baseline_lib.fill_cross_platform(after, baseline, scored=list(configs))
        self.assertTrue(after.execution_report.HasField("cross_platform"))
        self.assertEqual(
            after.execution_report.cross_platform,
            before.execution_report.cross_platform,
        )

  def test_fill_cross_platform_fails_when_a_scored_config_lacks_times(self):
    item, baseline = _cross_item(
        {"a": (10.0, 10.0, _TRACE), "b": (0.0, 10.0, _TRACE)}
    )
    note = baseline_lib.fill_cross_platform(item, baseline, scored=["a", "b"])
    self.assertIn("'b' has no baseline times", note)
    self.assertFalse(item.execution_report.HasField("cross_platform"))

  def test_fill_cross_platform_needs_trace_times_of_a_scored_config(self):
    item, baseline = _cross_item(
        {"a": (10.0, 10.0, _TRACE), "b": (40.0, 10.0, _WALL_CLOCK)}
    )
    note = baseline_lib.fill_cross_platform(item, baseline, scored=["a", "b"])
    self.assertIn("'b' has no usable candidate times", note)
    self.assertFalse(item.execution_report.HasField("cross_platform"))
    # A report-only config with wall-clock times does not count.
    note = baseline_lib.fill_cross_platform(item, baseline, scored=["a"])
    self.assertEqual(note, "")
    self.assertAlmostEqual(item.execution_report.cross_platform.ratio, 1.0)


def _captured_item(
    task_dir: str, outputs: dict[int, list[np.ndarray]]
) -> xloop_item_pb2.XLoopItem:
  """Returns an item whose custom role ran a baseline kernel on host inputs."""
  baseline_lib.save_samples(
      os.path.join(task_dir, "outputs_custom.npz"), outputs
  )
  item = xloop_item_pb2.XLoopItem(name="gpu")
  item.input_generation_configs["default"].atol = 1e-2
  item.input_generation_configs["default"].rtol = 1e-2
  result = item.execution_results["default"]
  result.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
  result.environment.host_name = "gpu-host"
  custom = result.custom_role_result
  custom.timing_source = _TRACE
  custom.input_sha256 = "d" * 64
  custom.oracle_error.max_abs = 1e-3
  custom.oracle_error.max_rel = 1e-3
  custom.oracle_error.oracle = baseline_lib.ORACLE_NAME
  for time_us in (5.0, 6.0):
    result.sample_execution_results.add(custom_execution_time=time_us)
  return item


def _fail(result: xloop_item_pb2.ExecutionResult) -> None:
  result.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_ERROR


def _time_by_wall_clock(result: xloop_item_pb2.ExecutionResult) -> None:
  result.custom_role_result.timing_source = _WALL_CLOCK


def _drop_a_time(result: xloop_item_pb2.ExecutionResult) -> None:
  result.sample_execution_results[1].custom_execution_time = 0.0


def _drop_the_digest(result: xloop_item_pb2.ExecutionResult) -> None:
  result.custom_role_result.ClearField("input_sha256")


def _drop_the_oracle_error(result: xloop_item_pb2.ExecutionResult) -> None:
  result.custom_role_result.ClearField("oracle_error")


def _miss_the_oracle(result: xloop_item_pb2.ExecutionResult) -> None:
  result.custom_role_result.oracle_error.max_abs = 1.0
  result.custom_role_result.oracle_error.max_rel = 1.0


class SaveSamplesTest(absltest.TestCase):

  def test_save_samples_returns_the_sha256_of_what_it_wrote(self):
    path = os.path.join(self.create_tempdir().full_path, "outputs.npz")

    sha256 = baseline_lib.save_samples(path, {0: [np.arange(4.0)]})

    with open(path, "rb") as f:
      self.assertEqual(sha256, hashlib.sha256(f.read()).hexdigest())


class WriteRecordTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.task_dir = self.create_tempdir().full_path
    self.record_dir = os.path.join(self.create_tempdir().full_path, "record")
    self.outputs = {0: [np.arange(4, dtype=ml_dtypes.bfloat16)]}

  def _write(self, item: xloop_item_pb2.XLoopItem, **kwargs: Any) -> str:
    path, _ = baseline_lib.write_record(
        item,
        {name: self.task_dir for name in item.execution_results},
        self.record_dir,
        platform=_GPU_NAME,
        accelerator="h100",
        **kwargs,
    )
    return path

  def test_the_record_loads_back_with_its_goldens(self):
    source = self.create_tempfile("rms_norm.cu", content="// kernel\n")
    item = _captured_item(self.task_dir, self.outputs)

    path, sha256 = baseline_lib.write_record(
        item,
        {"default": self.task_dir},
        self.record_dir,
        platform=_GPU_NAME,
        accelerator="h100",
        provenance="repo@abc path Apache-2.0",
        kernel_source_path=source.full_path,
        engine_build="xloop-engine test",
    )

    loaded = baseline_lib.load_baseline(path, sha256)
    self.assertEqual(loaded.record.schema, baseline_lib.BASELINE_SCHEMA)
    self.assertEqual(loaded.record.platform, _GPU)
    self.assertEqual(loaded.record.accelerator, "h100")
    self.assertEqual(loaded.record.provenance, "repo@abc path Apache-2.0")
    self.assertEqual(loaded.record.environment.host_name, "gpu-host")
    self.assertEqual(loaded.record.kernel_source_uri, "kernel_source.cu")
    self.assertEqual(loaded.record.kernel_source_sha256, _sha(source.full_path))
    [config] = loaded.record.configs
    self.assertEqual(config.name, "default")
    self.assertEqual(config.input_digest, "d" * 64)
    self.assertSequenceEqual(config.device_us, [5.0, 6.0])
    self.assertEqual(config.baseline_vs_oracle.max_abs, 1e-3)
    goldens = baseline_lib.load_samples(loaded.golden_paths["default"])
    np.testing.assert_array_equal(goldens[0][0], self.outputs[0][0])
    self.assertEqual(goldens[0][0].dtype, ml_dtypes.bfloat16)

  def test_an_error_against_the_oracle_code_is_accepted(self):
    item = _captured_item(self.task_dir, self.outputs)
    error = item.execution_results["default"].custom_role_result.oracle_error
    error.oracle = baseline_lib.ORACLE_CODE_NAME

    record = baseline_lib.load_baseline(self._write(item), "").record

    [config] = record.configs
    self.assertEqual(
        config.baseline_vs_oracle.oracle, baseline_lib.ORACLE_CODE_NAME
    )

  def test_each_config_gets_its_own_goldens(self):
    item = _captured_item(self.task_dir, self.outputs)
    item.execution_results["other"].CopyFrom(item.execution_results["default"])
    item.input_generation_configs["other"].CopyFrom(
        item.input_generation_configs["default"]
    )

    record = baseline_lib.load_baseline(self._write(item), "").record

    self.assertEqual(
        [(c.name, c.golden_outputs_uri) for c in record.configs],
        [("default", "goldens_0.npz"), ("other", "goldens_1.npz")],
    )

  @parameterized.named_parameters(
      ("failed", _fail, "did not succeed"),
      ("wall_clock", _time_by_wall_clock, "device trace"),
      ("unusable_time", _drop_a_time, "positive, finite custom time"),
      ("no_digest", _drop_the_digest, "no input digest"),
      ("no_oracle_error", _drop_the_oracle_error, "float64 oracle"),
      ("above_tolerances", _miss_the_oracle, "above the config's tolerances"),
  )
  def test_a_config_that_cannot_be_a_baseline_writes_nothing(
      self,
      break_result: Callable[[xloop_item_pb2.ExecutionResult], None],
      message: str,
  ):
    item = _captured_item(self.task_dir, self.outputs)
    item.execution_results["other"].CopyFrom(item.execution_results["default"])
    break_result(item.execution_results["other"])

    with self.assertRaisesRegex(ValueError, message):
      self._write(item)
    self.assertFalse(os.path.exists(self.record_dir))
    self.assertEqual(os.listdir(os.path.dirname(self.record_dir)), [])

  def test_a_config_without_outputs_cannot_be_a_baseline(self):
    item = _captured_item(self.task_dir, self.outputs)
    os.remove(os.path.join(self.task_dir, "outputs_custom.npz"))

    with self.assertRaisesRegex(ValueError, "kept no outputs"):
      self._write(item)

  def test_an_inexact_baseline_is_written_only_when_allowed(self):
    item = _captured_item(self.task_dir, self.outputs)
    _miss_the_oracle(item.execution_results["default"])

    path = self._write(item, allow_inexact=True)

    [config] = baseline_lib.load_baseline(path, "").record.configs
    self.assertEqual(config.baseline_vs_oracle.max_abs, 1.0)

  def test_a_record_is_not_written_over_another(self):
    item = _captured_item(self.task_dir, self.outputs)
    self._write(item)

    with self.assertRaisesRegex(ValueError, "is not empty"):
      self._write(item)

  def test_a_missing_kernel_source_writes_nothing(self):
    item = _captured_item(self.task_dir, self.outputs)

    with self.assertRaises(FileNotFoundError):
      self._write(item, kernel_source_path="/no/such/kernel.cu")
    self.assertFalse(os.path.exists(self.record_dir))


if __name__ == "__main__":
  absltest.main()
