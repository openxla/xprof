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
import json
import math
import os
import stat
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from google.protobuf import json_format

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import kernel_result_lib

_KR = xloop_item_pb2.KernelResult
_STATUS = xloop_item_pb2.CodeStatus


def _item(**kwargs) -> xloop_item_pb2.XLoopItem:
  item = xloop_item_pb2.XLoopItem(
      name="matmul",
      kernel_type=xloop_item_pb2.KernelType.JAX,
      reference_code="def get_model_identifier(): ...",
      **kwargs,
  )
  item.input_generation_configs["small"].input_generation_code = "x = 1"
  item.input_generation_configs["large"].input_generation_code = "x = 2"
  return item


def _success(*matches: bool) -> xloop_item_pb2.ExecutionResult:
  result = xloop_item_pb2.ExecutionResult(
      execution_status=_STATUS.EXECUTE_SUCCESS
  )
  for match in matches:
    result.sample_execution_results.add(
        reference_execution_time=10.0,
        custom_execution_time=5.0,
        custom_outputs_match_reference=match,
    )
  return result


class FilesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = self.create_tempdir().full_path

  def _write(self, name: str, data: bytes | str) -> str:
    path = os.path.join(self.dir, name)
    mode = "wb" if isinstance(data, bytes) else "w"
    with open(path, mode) as f:
      f.write(data)
    return path

  def test_item_file_drops_candidate_code_and_results(self):
    item = _item(custom_code="def f(): ...", model_server="m")
    item.execution_results["small"].execution_status = _STATUS.EXECUTE_SUCCESS
    item.execution_report.verdict = (
        xloop_item_pb2.ExecutionReport.VERDICT_FASTER
    )

    data = kernel_result_lib.item_file_bytes(item)
    parsed = json.loads(data)

    self.assertNotIn("custom_code", parsed)
    self.assertNotIn("model_server", parsed)
    self.assertNotIn("execution_results", parsed)
    self.assertNotIn("execution_report", parsed)
    self.assertEqual(parsed["reference_code"], item.reference_code)
    self.assertIn("input_generation_configs", parsed)

  def test_item_file_bytes_are_canonical(self):
    item = _item()
    data = kernel_result_lib.item_file_bytes(item)
    keys = list(json.loads(data))
    self.assertEqual(keys, sorted(keys))
    self.assertTrue(data.endswith(b"\n"))
    reparsed = kernel_result_lib.parse_item_file(data)
    self.assertEqual(kernel_result_lib.item_file_bytes(reparsed), data)

  def test_parse_item_file_refuses_candidate_code(self):
    data = json.dumps({"name": "x", "custom_code": "y"}).encode()
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "custom_code"):
      kernel_result_lib.parse_item_file(data)

  def test_parse_item_file_refuses_unknown_fields(self):
    data = json.dumps({"name": "x", "not_a_field": 1}).encode()
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "not_a_field"):
      kernel_result_lib.parse_item_file(data)

  def _request_files(self, **overrides):
    item_bytes = kernel_result_lib.item_file_bytes(_item())
    item_path = self._write("item.xloop.json", item_bytes)
    candidate_text = "def get_model_identifier(): ...\n"
    candidate_path = self._write("candidate.py", candidate_text)
    policy_path = self._write(
        "policy.txtpb", 'name: "p"\nsamples { min_pairs: 12 }\n'
    )
    request = {
        "schema": "xloop_request.v1",
        "request_id": "r1",
        "item_uri": "file://" + item_path,
        "item_sha256": kernel_result_lib.sha256_hex(item_bytes),
        "candidate_uri": candidate_path,
        "candidate_sha256": kernel_result_lib.sha256_hex(
            candidate_text.encode("utf-8")
        ),
        "policy_uri": policy_path,
        "purpose": "PURPOSE_GRADE",
    }
    request.update(overrides)
    return self._write("request.json", json.dumps(request))

  def test_load_request_reads_and_checks_every_file(self):
    loaded = kernel_result_lib.load_request(self._request_files())
    self.assertEqual(loaded.request.request_id, "r1")
    self.assertEqual(
        loaded.item.custom_code, "def get_model_identifier(): ...\n"
    )
    assert loaded.policy is not None
    self.assertEqual(loaded.policy.samples.min_pairs, 12)
    self.assertLen(loaded.item_sha256, 64)
    self.assertLen(loaded.candidate_sha256, 64)
    self.assertLen(loaded.policy_sha256, 64)
    self.assertEqual(loaded.item_dir, self.dir)

  def test_load_request_refuses_a_wrong_sha(self):
    path = self._request_files(candidate_sha256="0" * 64)
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "SHA-256"):
      kernel_result_lib.load_request(path)

  def test_load_request_refuses_unknown_fields(self):
    path = self._request_files(alloc="secret-pool")
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "alloc"):
      kernel_result_lib.load_request(path)

  def test_load_request_refuses_remote_uris(self):
    path = self._request_files(item_uri="gs://bucket/item.xloop.json")
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "file://"):
      kernel_result_lib.load_request(path)

  def test_load_request_refuses_capture(self):
    path = self._request_files(purpose="PURPOSE_CAPTURE")
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "CAPTURE"):
      kernel_result_lib.load_request(path)

  def test_load_request_keeps_only_selected_configs(self):
    path = self._request_files(
        configs=[{"name": "large", "role": "ROLE_REPORT_ONLY"}]
    )
    loaded = kernel_result_lib.load_request(path)
    self.assertEqual(list(loaded.item.input_generation_configs), ["large"])

  def test_load_request_refuses_an_unknown_config(self):
    path = self._request_files(configs=[{"name": "huge"}])
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "huge"):
      kernel_result_lib.load_request(path)

  def test_relative_uris_are_relative_to_the_request_file(self):
    elsewhere = self.create_tempdir().full_path
    path = self._request_files(
        item_uri="item.xloop.json",
        candidate_uri="candidate.py",
        policy_uri="policy.txtpb",
    )
    cwd = os.getcwd()
    os.chdir(elsewhere)
    try:
      loaded = kernel_result_lib.load_request(path)
    finally:
      os.chdir(cwd)
    self.assertEqual(loaded.request_dir, self.dir)
    assert loaded.policy is not None
    self.assertEqual(loaded.policy.samples.min_pairs, 12)

  def test_policy_override_replaces_the_requests_policy(self):
    override = self._write("override.txtpb", "samples { min_pairs: 30 }\n")
    loaded = kernel_result_lib.load_request(self._request_files(), override)
    assert loaded.policy is not None
    self.assertEqual(loaded.policy.samples.min_pairs, 30)

  def test_load_request_refuses_a_policy_that_scoring_refuses(self):
    scoring = types.SimpleNamespace(
        check_policy=mock.Mock(side_effect=ValueError("noise_band is bad"))
    )
    path = self._request_files()

    with mock.patch.object(
        kernel_result_lib,
        "_scoring_module",
        autospec=True,
        return_value=scoring,
    ):
      with self.assertRaisesRegex(
          kernel_result_lib.RequestError, "noise_band is bad"
      ):
        kernel_result_lib.load_request(path)

    (checked,) = scoring.check_policy.call_args.args
    self.assertEqual(checked.samples.min_pairs, 12)

  def test_write_kernel_result_sorts_keys(self):
    result = kernel_result_lib.failed_kernel_result("no", engine_build="b")
    path = kernel_result_lib.write_kernel_result(
        result, os.path.join(self.dir, "out", "kernel_result.json")
    )
    with open(path) as f:
      text = f.read()
    keys = list(json.loads(text))
    self.assertEqual(keys, sorted(keys))
    parsed = json_format.Parse(text, xloop_item_pb2.KernelResult())
    self.assertEqual(parsed.blame, _KR.BLAME_INFRA)

  def test_write_kernel_result_does_not_follow_a_link_at_the_old_temp_name(
      self,
  ):
    victim = self.create_tempfile(content="keep")
    path = os.path.join(self.dir, "kernel_result.json")
    os.symlink(victim.full_path, f"{path}.tmp.{os.getpid()}")
    result = kernel_result_lib.failed_kernel_result("no", engine_build="b")
    kernel_result_lib.write_kernel_result(result, path)
    self.assertEqual(victim.read_text(), "keep")
    self.assertFalse(os.path.islink(path))
    with open(path) as f:
      parsed = json_format.Parse(f.read(), xloop_item_pb2.KernelResult())
    self.assertEqual(parsed.blame, _KR.BLAME_INFRA)

  def test_write_kernel_result_replaces_a_link_at_the_path(self):
    victim = self.create_tempfile(content="keep")
    path = os.path.join(self.dir, "kernel_result.json")
    os.symlink(victim.full_path, path)
    result = kernel_result_lib.failed_kernel_result("no", engine_build="b")
    kernel_result_lib.write_kernel_result(result, path)
    self.assertEqual(victim.read_text(), "keep")
    self.assertFalse(os.path.islink(path))
    self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o644)

  def test_write_kernel_result_removes_the_temp_file_on_error(self):
    directory = os.path.join(self.dir, "out")
    self.enter_context(
        mock.patch.object(
            kernel_result_lib,
            "message_json",
            autospec=True,
            side_effect=ValueError("cannot render"),
        )
    )
    result = kernel_result_lib.failed_kernel_result("no", engine_build="b")
    with self.assertRaisesRegex(ValueError, "cannot render"):
      kernel_result_lib.write_kernel_result(
          result, os.path.join(directory, "kernel_result.json")
      )
    self.assertEqual(os.listdir(directory), [])


class SamplePlanTest(absltest.TestCase):

  def test_no_policy_keeps_the_engine_defaults(self):
    self.assertIsNone(kernel_result_lib.sample_plan(None))

  def test_defaults_of_an_empty_policy(self):
    plan = kernel_result_lib.sample_plan(xloop_item_pb2.ScoringPolicy())
    self.assertEqual(plan, kernel_result_lib.SamplePlan(10, 100, 2, None))

  def test_warmups_per_block_is_at_least_two(self):
    policy = xloop_item_pb2.ScoringPolicy()
    policy.samples.warmups_per_block = 0
    plan = kernel_result_lib.sample_plan(policy)
    assert plan is not None
    self.assertEqual(plan.warmups_per_block, 2)

  def test_inconsistent_bounds_are_refused(self):
    policy = xloop_item_pb2.ScoringPolicy()
    policy.samples.min_pairs = 20
    policy.samples.max_pairs = 10
    with self.assertRaisesRegex(kernel_result_lib.RequestError, "max_pairs"):
      kernel_result_lib.sample_plan(policy)

  def test_roles_follow_the_basis(self):
    policy = xloop_item_pb2.ScoringPolicy()
    self.assertEqual(
        kernel_result_lib.roles_for_policy(None), "reference,custom"
    )
    self.assertEqual(
        kernel_result_lib.roles_for_policy(policy), "reference,custom"
    )
    for basis, roles in (
        ("BASIS_OPTIMIZED", "reference,custom,optimized"),
        ("BASIS_BASELINE_RECORD", "custom"),
        ("BASIS_REFERENCE", "reference,custom"),
    ):
      policy = xloop_item_pb2.ScoringPolicy(basis=basis)
      self.assertEqual(kernel_result_lib.roles_for_policy(policy), roles)

  def test_cross_normalization_defaults_to_none(self):
    self.assertEqual(kernel_result_lib.cross_normalization(None), "NONE")
    self.assertEqual(
        kernel_result_lib.cross_normalization(xloop_item_pb2.ScoringPolicy()),
        "NONE",
    )

  def test_timeout_and_ulp_gate(self):
    policy = xloop_item_pb2.ScoringPolicy()
    self.assertIsNone(kernel_result_lib.policy_timeout_sec(policy))
    self.assertFalse(kernel_result_lib.policy_needs_ulp(policy))
    policy.failure.timeout_s = 600
    policy.gates.max_ulp = 4
    self.assertEqual(kernel_result_lib.policy_timeout_sec(policy), 600)
    self.assertTrue(kernel_result_lib.policy_needs_ulp(policy))

  def test_sqnr_gate_floor(self):
    policy = xloop_item_pb2.ScoringPolicy()
    self.assertIsNone(kernel_result_lib.policy_sqnr_floor(None))
    self.assertIsNone(kernel_result_lib.policy_sqnr_floor(policy))
    policy.gates.min_sqnr_db = 44
    self.assertEqual(kernel_result_lib.policy_sqnr_floor(policy), "44.0")
    policy.gates.ClearField("min_sqnr_db")
    policy.gates.min_sqnr_db_auto = True
    self.assertEqual(kernel_result_lib.policy_sqnr_floor(policy), "auto")


class BlameTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.task_dir = self.create_tempdir().full_path

  def _write_json(self, name: str, value) -> None:
    with open(os.path.join(self.task_dir, name), "w") as f:
      json.dump(value, f)

  def test_success_is_nobodys_fault(self):
    blame, detail = kernel_result_lib.config_blame(
        _success(True, True), self.task_dir, 100
    )
    self.assertEqual((blame, detail), (_KR.BLAME_NONE, ""))

  def test_wrong_output_is_the_candidates_fault(self):
    blame, _ = kernel_result_lib.config_blame(
        _success(True, False), self.task_dir, 100
    )
    self.assertEqual(blame, _KR.BLAME_CANDIDATE)

  def test_golden_mismatch_is_the_candidates_fault(self):
    result = _success(True)
    result.custom_role_result.golden_compare.outputs_match = False
    blame, _ = kernel_result_lib.config_blame(result, self.task_dir, 100)
    self.assertEqual(blame, _KR.BLAME_CANDIDATE)

  def test_a_nonfinite_candidate_error_is_the_candidates_fault(self):
    result = _success(True)
    custom = result.custom_role_result
    custom.oracle_error.max_abs = math.inf
    custom.golden_compare.outputs_match = False
    custom.golden_compare.baseline_oracle_error.max_abs = 1e-3
    blame, _ = kernel_result_lib.config_blame(result, self.task_dir, 100)
    self.assertEqual(blame, _KR.BLAME_CANDIDATE)

  @parameterized.named_parameters(("inf", math.inf), ("nan", math.nan))
  def test_a_nonfinite_baseline_error_is_infra(self, value):
    result = _success(True)
    custom = result.custom_role_result
    custom.oracle_error.max_abs = value
    custom.golden_compare.outputs_match = False
    custom.golden_compare.baseline_oracle_error.max_abs = value
    blame, detail = kernel_result_lib.config_blame(result, self.task_dir, 100)
    self.assertEqual(blame, _KR.BLAME_INFRA)
    self.assertStartsWith(detail, "reference_golden_error_nonfinite: ")
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["default"].CopyFrom(result)
    findings = kernel_result_lib.integrity_findings(
        item, {"default": self.task_dir}
    )
    self.assertTrue(
        any("reference_golden_error_nonfinite" in f for f in findings),
        findings,
    )

  @parameterized.named_parameters(
      ("busy", _STATUS.BUSY, "no chip", _KR.BLAME_INFRA),
      (
          "user_error",
          _STATUS.EXECUTE_ERROR,
          "USER_ERROR: bad mesh",
          _KR.BLAME_CANDIDATE,
      ),
      (
          "custom_crash",
          _STATUS.EXECUTE_ERROR,
          "custom block 0: boom",
          _KR.BLAME_CANDIDATE,
      ),
      (
          "compile",
          _STATUS.COMPILE_ERROR,
          "custom block 1: no lowering",
          _KR.BLAME_CANDIDATE,
      ),
      (
          "reference_crash",
          _STATUS.EXECUTE_ERROR,
          "reference block 0: boom",
          _KR.BLAME_INFRA,
      ),
      (
          "oversized_candidate_result",
          _STATUS.EXECUTE_ERROR,
          "custom block 0: the child sent more than 4294967296 bytes of result",
          _KR.BLAME_CANDIDATE,
      ),
      (
          "oversized_reference_result",
          _STATUS.EXECUTE_ERROR,
          (
              "reference block 0: the child sent more than 17179869184 bytes"
              " of result"
          ),
          _KR.BLAME_INFRA,
      ),
      (
          "backend",
          _STATUS.EXECUTE_ERROR,
          "Unable to initialize backend 'tpu'",
          _KR.BLAME_INFRA,
      ),
      (
          "unsafe_compile_cache_root",
          _STATUS.EXECUTE_ERROR,
          (
              "the torch_tpu compile cache root is unsafe:"
              " /dev/shm/torch_tpu_cache belongs to another user"
          ),
          _KR.BLAME_INFRA,
      ),
  )
  def test_failed_status(self, status, message, expected):
    result = xloop_item_pb2.ExecutionResult(
        execution_status=status, error_message=message
    )
    blame, detail = kernel_result_lib.config_blame(result, self.task_dir, 100)
    self.assertEqual(blame, expected)
    self.assertIn(message, detail)

  def test_reference_timing_failure_is_infra(self):
    self._write_json(
        "results.json",
        {"timing_integrity_failures": {"reference": ["trace unreadable"]}},
    )
    blame, _ = kernel_result_lib.config_blame(
        _success(True), self.task_dir, 100
    )
    self.assertEqual(blame, _KR.BLAME_INFRA)

  def test_a_timing_failure_of_a_later_round_counts(self):
    self._write_json("results.json", {"timing_integrity_failures": {}})
    os.makedirs(os.path.join(self.task_dir, "round_1"))
    self._write_json(
        os.path.join("round_1", "results.json"),
        {"timing_integrity_failures": {"reference": ["trace unreadable"]}},
    )
    blame, detail = kernel_result_lib.config_blame(
        _success(True), self.task_dir, 100
    )
    self.assertEqual(blame, _KR.BLAME_INFRA)
    self.assertIn("trace unreadable", detail)

  def test_wrong_outputs_are_blamed_on_the_candidate_first(self):
    # A broken reference timing must not turn wrong outputs into INFRA.
    self._write_json(
        "results.json",
        {"timing_integrity_failures": {"reference": ["trace unreadable"]}},
    )
    blame, detail = kernel_result_lib.config_blame(
        _success(True, False), self.task_dir, 100
    )
    self.assertEqual(blame, _KR.BLAME_CANDIDATE)
    self.assertIn("do not match the reference", detail)

  def test_custom_timing_failure_is_the_candidates_fault(self):
    self._write_json(
        "results.json",
        {"timing_integrity_failures": {"custom": ["env changed"]}},
    )
    blame, _ = kernel_result_lib.config_blame(
        _success(True), self.task_dir, 100
    )
    self.assertEqual(blame, _KR.BLAME_CANDIDATE)

  def _with_oracle_sqnrs(
      self, reference_db: float | None, custom_db: float | None
  ) -> xloop_item_pb2.ExecutionResult:
    """A matching result whose roles have these SQNRs against the oracle."""
    result = _success(True, True)
    for role, db in (
        (result.reference_role_result, reference_db),
        (result.custom_role_result, custom_db),
    ):
      if db is not None:
        role.oracle_error.sqnr_db = db
    return result

  def test_a_failed_relative_sqnr_gate_is_the_candidates_fault(self):
    blame, detail = kernel_result_lib.config_blame(
        self._with_oracle_sqnrs(60.0, 50.0),
        self.task_dir,
        100,
        max_sqnr_drop_db=1.0,
    )

    self.assertEqual(blame, _KR.BLAME_CANDIDATE)
    self.assertStartsWith(detail, "sqnr_drop_vs_reference: ")
    self.assertIn("50.00 dB is more than 1 dB below", detail)

  @parameterized.named_parameters(
      ("no_gate", 60.0, 50.0, None),
      ("within_the_drop", 60.0, 59.5, 1.0),
      ("more_accurate_than_the_reference", 42.48, 53.72, 0.0),
      # Not measured: the scoring library reports it as missing_config.
      ("no_candidate_sqnr", 60.0, None, 1.0),
  )
  def test_no_measured_drop_blames_nobody(
      self,
      reference_db: float,
      custom_db: float | None,
      drop: float | None,
  ):
    blame, detail = kernel_result_lib.config_blame(
        self._with_oracle_sqnrs(reference_db, custom_db),
        self.task_dir,
        100,
        max_sqnr_drop_db=drop,
    )

    self.assertEqual((blame, detail), (_KR.BLAME_NONE, ""))

  def test_the_kernel_result_blames_a_failed_relative_sqnr_gate(self):
    item = _item()
    item.execution_results["small"].CopyFrom(
        self._with_oracle_sqnrs(60.0, 50.0)
    )
    policy = xloop_item_pb2.ScoringPolicy()
    policy.gates.max_sqnr_drop_db_vs_reference = 1.0

    with mock.patch.object(
        kernel_result_lib, "_scoring_module", autospec=True, return_value=None
    ):
      gated = kernel_result_lib.build_kernel_result(
          item, {}, engine_build="b", policy=policy
      )
      ungated = kernel_result_lib.build_kernel_result(
          item, {}, engine_build="b"
      )

    self.assertEqual(gated.blame, _KR.BLAME_CANDIDATE)
    self.assertStartsWith(gated.blame_detail, "small: sqnr_drop_vs_reference")
    self.assertEqual(ungated.blame, _KR.BLAME_NONE)

  def test_a_report_only_label_names_a_failed_relative_sqnr_gate(self):
    request = xloop_item_pb2.XLoopRequest()
    request.configs.add(
        name="small", role=xloop_item_pb2.ConfigSelector.ROLE_SCORED
    )
    request.configs.add(
        name="large", role=xloop_item_pb2.ConfigSelector.ROLE_REPORT_ONLY
    )
    item = _item()
    item.execution_results["small"].CopyFrom(
        self._with_oracle_sqnrs(60.0, 59.5)
    )
    item.execution_results["large"].CopyFrom(
        self._with_oracle_sqnrs(60.0, 50.0)
    )
    policy = xloop_item_pb2.ScoringPolicy()
    policy.gates.max_sqnr_drop_db_vs_reference = 1.0

    with mock.patch.object(
        kernel_result_lib, "_scoring_module", autospec=True, return_value=None
    ):
      result = kernel_result_lib.build_kernel_result(
          item, {}, engine_build="b", request=request, policy=policy
      )

    self.assertEqual(result.blame, _KR.BLAME_NONE)
    self.assertStartsWith(
        result.blame_detail,
        "large: report-only, does not count in the score: candidate:"
        " sqnr_drop_vs_reference",
    )

  @parameterized.named_parameters(
      # The reference needs 2 x 5 s = 10 s of a 100 s budget.
      (
          "fast_reference",
          {"reference": [5.0]},
          "custom",
          100,
          _KR.BLAME_CANDIDATE,
      ),
      # The reference needs 2 x 30 s = 60 s of a 100 s budget.
      (
          "slow_reference",
          {"reference": [30.0]},
          "custom",
          100,
          _KR.BLAME_INFRA,
      ),
      ("reference_timed_out", {}, "reference", 100, _KR.BLAME_INFRA),
      ("no_progress", {}, "", 100, _KR.BLAME_INFRA),
      # The optimized role is trusted, so its timeout is not the candidate's.
      (
          "optimized_timed_out",
          {"reference": [5.0]},
          "optimized",
          100,
          _KR.BLAME_INFRA,
      ),
      # The trusted roles need 2 x 5 s + 2 x 30 s = 70 s of a 100 s budget.
      (
          "fast_reference_slow_optimized",
          {"reference": [5.0], "optimized": [30.0]},
          "custom",
          100,
          _KR.BLAME_INFRA,
      ),
  )
  def test_timeout(self, walls, timed_out, budget, expected):
    self._write_json(
        "status.json",
        {
            "status": "TIMEOUT",
            "role_wall_sec": walls,
            "timed_out_role": timed_out,
            "num_blocks": 2,
        },
    )
    result = xloop_item_pb2.ExecutionResult(
        execution_status=_STATUS.TIMEOUT, error_message="TIMEOUT: x"
    )
    blame, _ = kernel_result_lib.config_blame(result, self.task_dir, budget)
    self.assertEqual(blame, expected)

  def test_timeout_of_a_later_round_reads_its_status(self):
    # Round 0 succeeded. Adaptive round 1 timed out in the candidate, and
    # the reference needs 2 x 5 s of the 100 s budget.
    self._write_json("status.json", {"status": "EXECUTE_SUCCESS"})
    os.makedirs(os.path.join(self.task_dir, "round_1"))
    self._write_json(
        os.path.join("round_1", "status.json"),
        {
            "status": "TIMEOUT",
            "role_wall_sec": {"reference": [5.0]},
            "timed_out_role": "custom",
            "num_blocks": 2,
        },
    )
    result = xloop_item_pb2.ExecutionResult(
        execution_status=_STATUS.TIMEOUT, error_message="round 1: TIMEOUT: x"
    )

    blame, detail = kernel_result_lib.config_blame(result, self.task_dir, 100)

    self.assertEqual(blame, _KR.BLAME_CANDIDATE, detail)

  def test_empty_task_dir_reads_nothing_from_cwd(self):
    # Files in the current directory that would change the blame if read.
    self._write_json(
        "results.json",
        {"timing_integrity_failures": {"reference": ["planted"]}},
    )
    self._write_json(
        "status.json",
        {
            "status": "TIMEOUT",
            "role_wall_sec": {"reference": [5.0]},
            "timed_out_role": "custom",
            "num_blocks": 2,
        },
    )
    item = _item()
    item.execution_results["small"].CopyFrom(_success(True))
    timeout = xloop_item_pb2.ExecutionResult(
        execution_status=_STATUS.TIMEOUT, error_message="TIMEOUT: x"
    )
    cwd = os.getcwd()
    os.chdir(self.task_dir)
    try:
      success_blame = kernel_result_lib.config_blame(_success(True), "", 100)
      timeout_blame, _ = kernel_result_lib.config_blame(timeout, "", 100)
      findings = kernel_result_lib.integrity_findings(item, {})
    finally:
      os.chdir(cwd)

    self.assertEqual(success_blame, (_KR.BLAME_NONE, ""))
    # Without a status, nothing shows that the candidate had enough time.
    self.assertEqual(timeout_blame, _KR.BLAME_INFRA)
    self.assertEmpty(findings)

  @parameterized.named_parameters(
      ("please", "custom block 0: ValueError: please check shapes\n..."),
      (
          "names_reference_block",
          "custom block 0: RuntimeError: mentions reference block\n...",
      ),
      ("round_user_error", "round 2: USER_ERROR: bad item (custom block 0)"),
      (
          "round_user_error_of_reference",
          "round 2: USER_ERROR: bad item (reference block 0)\n...",
      ),
      (
          "forged_chip_broker",
          "custom block 0: RuntimeError: chip broker unavailable\n...",
      ),
      (
          "forged_lease",
          "custom block 0: OSError: please release the lease\nlease busy",
      ),
      (
          "forged_in_a_round",
          "round 1: custom block 3: RuntimeError: no space left on device",
      ),
  )
  def test_candidate_error_text_is_not_infra(self, message):
    result = xloop_item_pb2.ExecutionResult(
        execution_status=_STATUS.EXECUTE_ERROR, error_message=message
    )

    blame, detail = kernel_result_lib.config_blame(result, self.task_dir, 100)

    self.assertEqual(blame, _KR.BLAME_CANDIDATE)
    self.assertEqual(detail, message)

  @parameterized.named_parameters(
      (
          "host_inputs_in_a_round",
          "round 1: host inputs: the host-inputs child failed",
      ),
      ("disk_full", "[Errno 28] No space left on device: '/tmp/out'"),
      ("chip_broker", "cannot open lease directory /run/xloop: denied"),
      (
          "reference_in_a_round",
          "round 1: reference block 0: ValueError: please check shapes\n...",
      ),
      (
          "optimized",
          "optimized block 1: the child exited with code -9 and sent no result",
      ),
  )
  def test_harness_infra_text_is_infra(self, message):
    result = xloop_item_pb2.ExecutionResult(
        execution_status=_STATUS.EXECUTE_ERROR, error_message=message
    )

    blame, detail = kernel_result_lib.config_blame(result, self.task_dir, 100)

    self.assertEqual(blame, _KR.BLAME_INFRA)
    self.assertEqual(detail, message)

  @parameterized.named_parameters(
      # Only the candidate ran, after a setup of 5 s of a 100 s budget, and it
      # hung in its own block.
      ("candidate_only", {}, _KR.BLAME_CANDIDATE),
      # No budget: nothing says how long the candidate had.
      ("no_budget", {"budget": None}, _KR.BLAME_INFRA),
      # The task stopped before the candidate's block started.
      ("no_progress", {"timed_out": ""}, _KR.BLAME_INFRA),
      # The setup took 30 s of 100 s: the host may be slow.
      ("slow_setup", {"setup_sec": 30.0}, _KR.BLAME_INFRA),
      # A status from before the setup time was recorded.
      ("no_setup_time", {"setup_sec": None}, _KR.BLAME_INFRA),
      # Another host may have kept the candidate waiting.
      ("multihost", {"multihost": True}, _KR.BLAME_INFRA),
      # A status from before the multi-host flag was recorded.
      ("no_multihost_flag", {"multihost": None}, _KR.BLAME_INFRA),
      # The setup took exactly the allowed fraction of the budget.
      ("setup_at_limit", {"setup_sec": 25.0}, _KR.BLAME_CANDIDATE),
      # A status from before the roles were recorded.
      ("no_roles", {"roles": None}, _KR.BLAME_INFRA),
      # A reference ran but finished no block: the host may be slow.
      (
          "reference_and_candidate",
          {"roles": ["reference", "custom"]},
          _KR.BLAME_INFRA,
      ),
      (
          "candidate_and_optimized",
          {"roles": ["custom", "optimized"]},
          _KR.BLAME_INFRA,
      ),
  )
  def test_timeout_without_a_reference_role(self, overrides, expected):
    case: dict[str, Any] = {
        "roles": ["custom"],
        "timed_out": "custom",
        "budget": 100,
        "setup_sec": 5.0,
        "multihost": False,
    }
    case.update(overrides)
    status: dict[str, Any] = {
        "status": "TIMEOUT",
        "role_wall_sec": {},
        "timed_out_role": case["timed_out"],
        "num_blocks": 1,
    }
    for key in ("roles", "setup_sec", "multihost"):
      if case[key] is not None:
        status[key] = case[key]
    self._write_json("status.json", status)
    budget = case["budget"]
    result = xloop_item_pb2.ExecutionResult(
        execution_status=_STATUS.TIMEOUT, error_message="TIMEOUT: x"
    )

    blame, reason = kernel_result_lib.config_blame(
        result, self.task_dir, budget
    )

    self.assertEqual(blame, expected, reason)

  def test_infra_wins_over_candidate_and_report_only_is_ignored(self):
    item = _item()
    item.execution_results["small"].CopyFrom(_success(False))
    item.execution_results["large"].CopyFrom(
        xloop_item_pb2.ExecutionResult(
            execution_status=_STATUS.BUSY, error_message="no chip"
        )
    )
    blame, detail = kernel_result_lib.item_blame(
        item, {}, ["large", "small"], 100
    )
    self.assertEqual(blame, _KR.BLAME_INFRA)
    self.assertIn("large", detail)
    blame, _ = kernel_result_lib.item_blame(item, {}, ["small"], 100)
    self.assertEqual(blame, _KR.BLAME_CANDIDATE)

  def test_scored_configs_skips_report_only(self):
    item = _item()
    item.execution_results["small"].CopyFrom(_success(True))
    item.execution_results["large"].CopyFrom(_success(True))
    request = xloop_item_pb2.XLoopRequest()
    request.configs.add(
        name="small", role=xloop_item_pb2.ConfigSelector.ROLE_SCORED
    )
    request.configs.add(
        name="large", role=xloop_item_pb2.ConfigSelector.ROLE_REPORT_ONLY
    )
    self.assertEqual(kernel_result_lib.scored_configs(item, request), ["small"])
    self.assertEqual(
        kernel_result_lib.scored_configs(item, None), ["large", "small"]
    )


class BuildKernelResultTest(absltest.TestCase):

  def test_the_result_keeps_the_config_speedups(self):
    item = _item()
    item.execution_results["small"].CopyFrom(_success(True))
    entry = item.execution_report.config_speedups["small"]
    entry.verdict = xloop_item_pb2.ExecutionReport.VERDICT_FASTER
    entry.median_speedup_over_reference = 1.5
    entry.paired_samples = 0
    entry.scored = False

    with mock.patch.object(
        kernel_result_lib, "_scoring_module", autospec=True, return_value=None
    ):
      result = kernel_result_lib.build_kernel_result(
          item, {}, engine_build="xloop-engine 1"
      )
    path = os.path.join(self.create_tempdir().full_path, "kernel_result.json")
    kernel_result_lib.write_kernel_result(result, path)
    with open(path) as f:
      read = json_format.Parse(f.read(), xloop_item_pb2.KernelResult())

    for kept in (result, read):
      self.assertEqual(
          kept.item.execution_report.config_speedups["small"], entry
      )
    self.assertTrue(
        read.item.execution_report.config_speedups["small"].HasField("scored")
    )

  def test_echoes_request_and_shas_and_collects_findings(self):
    task_dir = self.create_tempdir().full_path
    with open(os.path.join(task_dir, "results.json"), "w") as f:
      json.dump(
          {
              "timing_integrity_failures": {"custom": ["cache planted"]},
              "custom_mismatch_reasons": ["sample 3: max diff 2.0"],
          },
          f,
      )
    item = _item()
    item.execution_results["small"].CopyFrom(_success(True))
    request = xloop_item_pb2.XLoopRequest(request_id="r9")

    with mock.patch.object(
        kernel_result_lib, "_scoring_module", autospec=True, return_value=None
    ):
      result = kernel_result_lib.build_kernel_result(
          item,
          {"small": task_dir},
          engine_build="xloop-engine 1",
          request=request,
          item_sha256="a" * 64,
          candidate_sha256="b" * 64,
          policy_sha256="c" * 64,
      )

    self.assertEqual(result.schema, "kernel_result.v1")
    self.assertEqual(result.request.request_id, "r9")
    self.assertEqual(result.item_sha256, "a" * 64)
    self.assertEqual(result.candidate_sha256, "b" * 64)
    self.assertEqual(result.policy_sha256, "c" * 64)
    self.assertEqual(result.engine_build, "xloop-engine 1")
    self.assertEqual(result.blame, _KR.BLAME_CANDIDATE)
    self.assertIn(
        "small: custom: timing: cache planted", result.integrity_findings
    )
    self.assertIn(
        "small: custom: outputs: sample 3: max diff 2.0",
        result.integrity_findings,
    )
    self.assertFalse(result.HasField("score"))

  def test_a_failed_report_only_config_is_labelled_but_not_blamed(self):
    cases = (
        (
            "reference block 0: boom",
            (
                "large: report-only, does not count in the score:"
                " infrastructure: reference block 0: boom"
            ),
        ),
        (
            "custom block 0: ValueError: bad shape",
            (
                "large: report-only, does not count in the score: candidate:"
                " custom block 0: ValueError: bad shape"
            ),
        ),
    )
    request = xloop_item_pb2.XLoopRequest()
    request.configs.add(
        name="small", role=xloop_item_pb2.ConfigSelector.ROLE_SCORED
    )
    request.configs.add(
        name="large", role=xloop_item_pb2.ConfigSelector.ROLE_REPORT_ONLY
    )
    for message, label in cases:
      with self.subTest(message):
        item = _item()
        item.execution_results["small"].CopyFrom(_success(True))
        item.execution_results["large"].CopyFrom(
            xloop_item_pb2.ExecutionResult(
                execution_status=_STATUS.EXECUTE_ERROR, error_message=message
            )
        )

        with mock.patch.object(
            kernel_result_lib,
            "_scoring_module",
            autospec=True,
            return_value=None,
        ):
          result = kernel_result_lib.build_kernel_result(
              item, {}, engine_build="b", request=request
          )

        self.assertEqual(result.blame, _KR.BLAME_NONE)
        self.assertEqual(result.blame_detail, label)

  def test_a_report_only_label_follows_the_scored_blame(self):
    request = xloop_item_pb2.XLoopRequest()
    request.configs.add(
        name="small", role=xloop_item_pb2.ConfigSelector.ROLE_SCORED
    )
    request.configs.add(
        name="large", role=xloop_item_pb2.ConfigSelector.ROLE_REPORT_ONLY
    )
    item = _item()
    item.execution_results["small"].CopyFrom(_success(False))

    with mock.patch.object(
        kernel_result_lib, "_scoring_module", autospec=True, return_value=None
    ):
      result = kernel_result_lib.build_kernel_result(
          item, {}, engine_build="b", request=request
      )

    self.assertEqual(result.blame, _KR.BLAME_CANDIDATE)
    self.assertEqual(
        result.blame_detail.splitlines(),
        [
            "small: the custom outputs do not match the reference",
            (
                "large: report-only, does not count in the score:"
                " infrastructure: no result"
            ),
        ],
    )

  def test_scoring_library_fills_the_score(self):
    record = xloop_item_pb2.ScoreRecord(policy_name="p", passed=True)
    scoring = types.SimpleNamespace(score=mock.Mock(return_value=record))
    item = _item()
    item.execution_results["small"].CopyFrom(_success(True))
    policy = xloop_item_pb2.ScoringPolicy(name="p")

    with mock.patch.object(
        kernel_result_lib,
        "_scoring_module",
        autospec=True,
        return_value=scoring,
    ):
      result = kernel_result_lib.build_kernel_result(
          item, {}, engine_build="b", policy=policy
      )

    self.assertEqual(result.score, record)
    scored, used_policy = scoring.score.call_args.args
    self.assertEqual(scored.item.name, "matmul")
    self.assertEqual(used_policy, policy)

  def test_scoring_error_becomes_a_finding(self):
    scoring = types.SimpleNamespace(
        score=mock.Mock(side_effect=ValueError("bad policy"))
    )
    with mock.patch.object(
        kernel_result_lib,
        "_scoring_module",
        autospec=True,
        return_value=scoring,
    ):
      result = kernel_result_lib.build_kernel_result(
          _item(), {}, engine_build="b"
      )
    self.assertFalse(result.HasField("score"))
    self.assertIn("scoring: failed: bad policy", result.integrity_findings)

  def test_broken_scoring_import_becomes_a_finding(self):
    with mock.patch.object(
        kernel_result_lib.importlib,
        "import_module",
        autospec=True,
        side_effect=ImportError("no module estimator_lib"),
    ):
      result = kernel_result_lib.build_kernel_result(
          _item(), {}, engine_build="b"
      )

    self.assertFalse(result.HasField("score"))
    self.assertIn(
        "scoring: failed: no module estimator_lib", result.integrity_findings
    )

  def test_a_build_without_the_scoring_package_skips_the_score(self):
    package = kernel_result_lib.__name__.rpartition(".")[0]
    missing = ModuleNotFoundError("no scoring", name=f"{package}.scoring")
    with mock.patch.object(
        kernel_result_lib.importlib,
        "import_module",
        autospec=True,
        side_effect=missing,
    ):
      result = kernel_result_lib.build_kernel_result(
          _item(), {}, engine_build="b"
      )

    self.assertFalse(result.HasField("score"))
    self.assertEmpty(result.integrity_findings)

  def test_broken_scoring_import_refuses_the_policy(self):
    with mock.patch.object(
        kernel_result_lib.importlib,
        "import_module",
        autospec=True,
        side_effect=ImportError("no module estimator_lib"),
    ):
      with self.assertRaisesRegex(
          kernel_result_lib.RequestError, "no module estimator_lib"
      ):
        kernel_result_lib.parse_policy(b'name: "p"\n')


class NewRequestAndPolicyFieldsTest(absltest.TestCase):

  def test_the_request_slice_shape_is_the_default(self):
    request = xloop_item_pb2.XLoopRequest(slice_shape="2x2")

    self.assertEqual(kernel_result_lib.request_slice_shape(request, ""), "2x2")

  def test_the_caller_topology_may_repeat_the_request(self):
    request = xloop_item_pb2.XLoopRequest(slice_shape="2x2")

    self.assertEqual(
        kernel_result_lib.request_slice_shape(request, "2x2"), "2x2"
    )

  def test_a_conflicting_topology_is_refused(self):
    request = xloop_item_pb2.XLoopRequest(slice_shape="2x2")

    with self.assertRaisesRegex(kernel_result_lib.RequestError, "2x4"):
      kernel_result_lib.request_slice_shape(request, "2x4")

  def test_no_request_keeps_the_caller_topology(self):
    self.assertEqual(kernel_result_lib.request_slice_shape(None, "1x1"), "1x1")

  def test_a_request_slice_shape_with_a_platform_prefix_is_accepted(self):
    request = xloop_item_pb2.XLoopRequest(slice_shape="v6e:2x2")

    self.assertEqual(
        kernel_result_lib.request_slice_shape(request, ""), "v6e:2x2"
    )

  def test_a_bad_request_slice_shape_is_a_request_error(self):
    for shape in ("0x2", "abc", "2x", "-1x2", "2x2x"):
      with self.subTest(shape=shape):
        request = xloop_item_pb2.XLoopRequest(slice_shape=shape)
        with self.assertRaisesRegex(
            kernel_result_lib.RequestError, "slice_shape"
        ):
          kernel_result_lib.request_slice_shape(request, "")

  def test_the_relative_sqnr_gate_needs_the_oracle(self):
    policy = xloop_item_pb2.ScoringPolicy()
    self.assertFalse(kernel_result_lib.policy_needs_oracle(policy))
    self.assertFalse(kernel_result_lib.policy_needs_oracle(None))

    policy.gates.max_sqnr_drop_db_vs_reference = 0.0

    self.assertTrue(kernel_result_lib.policy_needs_oracle(policy))

  def test_the_relative_sqnr_gate_is_read_from_the_policy(self):
    policy = xloop_item_pb2.ScoringPolicy()
    self.assertIsNone(kernel_result_lib.policy_max_sqnr_drop_db(policy))
    self.assertIsNone(kernel_result_lib.policy_max_sqnr_drop_db(None))

    policy.gates.max_sqnr_drop_db_vs_reference = 0.0

    self.assertEqual(kernel_result_lib.policy_max_sqnr_drop_db(policy), 0.0)

  def test_the_policy_chip_bands_are_copied(self):
    policy = xloop_item_pb2.ScoringPolicy()
    policy.chip_noise_bands["tpu7x"] = 0.1

    self.assertEqual(
        kernel_result_lib.policy_chip_noise_bands(policy), {"tpu7x": 0.1}
    )
    self.assertEqual(kernel_result_lib.policy_chip_noise_bands(None), {})


if __name__ == "__main__":
  absltest.main()
