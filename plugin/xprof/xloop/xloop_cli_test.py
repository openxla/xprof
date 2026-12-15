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
"""Tests for the `xloop` command line, without running any kernel."""

import dataclasses
import hashlib
import io
import json
import math
import os
import pathlib
import signal
import sys
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from google.protobuf import json_format
import numpy as np

from xprof import version
from xprof.protobuf import xloop_item_pb2
from xprof.xloop import baseline_lib
from xprof.xloop import doctor_lib
from xprof.xloop import input_utils
from xprof.xloop import kernel_result_lib
from xprof.xloop import multihost_lib
from xprof.xloop import sqnr_report_lib
from xprof.xloop import xloop_cli
from xprof.xloop import xloop_lib
from xprof.xloop import xloop_worker_lib

_PACK_MODULE = input_utils.__name__.rpartition(".")[0] + ".pack_lib"

_ITEM = {
    "name": "sum_sq",
    "kernel_type": "JAX",
    "reference_code": "def get_model_identifier():\n  return sum\n",
    "input_generation_configs": {
        "c0": {"input_generation_code": "def get_input_generator(): pass\n"}
    },
}


def _run_main(*args: str) -> tuple[int, str, str]:
  """Runs `xloop` and returns its exit code, stdout and stderr."""
  stdout = io.StringIO()
  stderr = io.StringIO()
  code = 0
  with mock.patch.object(sys, "stdout", stdout), mock.patch.object(
      sys, "stderr", stderr
  ):
    try:
      xloop_cli.main(["xloop", *args])
    except SystemExit as e:
      code = e.code if isinstance(e.code, int) else 1
  return code, stdout.getvalue(), stderr.getvalue()


class CliTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.tmp = self.create_tempdir().full_path
    self.item_path = os.path.join(self.tmp, "item.json")
    with open(self.item_path, "w") as f:
      json.dump(_ITEM, f)
    self.output_dir = os.path.join(self.tmp, "out")
    self.run: Any = self.enter_context(
        mock.patch.object(
            xloop_lib,
            "run_execution_with_outcome",
            autospec=True,
            return_value=xloop_lib.RunOutcome(items=[], busy=[]),
        )
    )

  def test_the_cli_build_scores_results(self):
    # kernel_result_lib finds the scoring library by name, so only a build
    # dependency of the CLI puts it next to the engine.
    self.assertIsNotNone(kernel_result_lib._scoring_module())

  def test_a_host_prep_item_refuses_an_explicit_device_oracle(self):
    with open(self.item_path, "w") as f:
      json.dump(dict(_ITEM, oracle_device="ORACLE_DEVICE_F32_HIGHEST"), f)
    prep_path = os.path.join(self.tmp, "prep.json")
    with open(prep_path, "w") as f:
      json.dump(dict(_ITEM, name="sum_sq_jax"), f)

    with self.assertRaisesRegex(
        kernel_result_lib.RequestError, "pins the float64 oracle on the CPU"
    ):
      xloop_cli.xloop_run(
          self.item_path,
          self.output_dir,
          host_inputs_item_path=prep_path,
          skip_env_check=True,
      )
    self.run.assert_not_called()

  def test_a_baseline_record_refuses_an_explicit_device_oracle(self):
    item = xloop_item_pb2.XLoopItem(
        name="a",
        oracle_device=xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST,
    )

    with self.assertRaisesRegex(
        kernel_result_lib.RequestError, "with a baseline record"
    ):
      xloop_cli._check_pinned_oracle_device([item], {0: mock.Mock()}, {})
    # An unset mode, or a run without a pin, is accepted.
    xloop_cli._check_pinned_oracle_device(
        [xloop_item_pb2.XLoopItem(name="a")], {0: mock.Mock()}, {}
    )
    xloop_cli._check_pinned_oracle_device([item], {}, {})

  def _main(self, *args: str) -> tuple[int, dict[str, Any]]:
    """Runs `xloop` and returns its exit code and the JSON it printed."""
    stdout = io.StringIO()
    code = 0
    with mock.patch.object(sys, "stdout", stdout), mock.patch.object(
        sys, "stderr", io.StringIO()
    ):
      try:
        xloop_cli.main(["xloop", *args])
      except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    text = stdout.getvalue()
    return code, json.loads(text[text.index("{") :]) if "{" in text else {}

  def _config(self) -> xloop_lib.XLoopConfig:
    return self.run.call_args.args[1]

  def test_unknown_flag_prints_the_json_error_contract(self):
    code, payload = self._main(
        "run", self.item_path, self.output_dir, "--bogus_flag=1"
    )
    self.assertEqual(code, 2)
    self.assertEqual(payload["status"], "ERROR")
    self.assertEqual(payload["reason"], "USAGE_ERROR")
    self.assertIn("bogus_flag", payload["error"])
    # The engine never started.
    self.run.assert_not_called()

  def test_extra_positional_argument_is_a_usage_error(self):
    code, payload = self._main("chips", "extra")
    self.assertEqual(code, 2)
    self.assertEqual(payload["reason"], "USAGE_ERROR")
    self.assertIn("extra", payload["error"])

  def test_negated_boolean_flag_is_known(self):
    code, _ = self._main(
        "run", self.item_path, self.output_dir, "--nouse_chip_broker"
    )
    self.assertEqual(code, 0)
    self.assertFalse(self._config().use_chip_broker)

  def test_missing_argument_prints_the_json_error_contract(self):
    code, payload = self._main("run")
    self.assertEqual(code, 2)
    self.assertEqual(payload["reason"], "USAGE_ERROR")
    self.assertIn("item_path", payload["error"])

  def test_unknown_subcommand_is_a_usage_error(self):
    code, payload = self._main("frobnicate")
    self.assertEqual(code, 2)
    self.assertEqual(payload["reason"], "USAGE_ERROR")

  def test_help_is_not_an_error(self):
    code, payload = self._main("run", "--", "--help")
    self.assertEqual(code, 0)
    self.assertEqual(payload, {})

  def test_internal_type_error_is_not_a_usage_error(self):
    self.run.side_effect = TypeError("bug in the engine")
    code, payload = self._main("run", self.item_path, self.output_dir)
    self.assertEqual(code, 1)
    self.assertEqual(payload["reason"], "INTERNAL_ERROR")
    self.assertIn("traceback", payload)

  @parameterized.named_parameters(
      dict(testcase_name="timing_mode", flags=["--timing_mode=fast"]),
      dict(testcase_name="worker_timeout", flags=["--worker_timeout_sec=0"]),
      dict(
          testcase_name="block_warmups",
          flags=["--num_warmups=2", "--block_warmups=3"],
      ),
      dict(
          testcase_name="rank_without_multihost",
          flags=["--process_id=0", "--num_processes=2"],
      ),
      dict(
          testcase_name="rank_out_of_range",
          flags=["--multihost", "--process_id=2", "--num_processes=2"],
      ),
      dict(
          testcase_name="rank_without_count",
          flags=["--multihost", "--process_id=0"],
      ),
      dict(
          testcase_name="coordinator_without_port",
          flags=["--multihost", "--coordinator_address=nohostport"],
      ),
      dict(testcase_name="unknown_role", flags=["--role_path=compiler=/tmp"]),
      dict(testcase_name="role_without_dir", flags=["--role_path=custom"]),
      dict(testcase_name="bucketless_uri", flags=["--output_uri=gs://"]),
      dict(testcase_name="zero_executions", flags=["--num_executions=0"]),
      dict(testcase_name="negative_warmups", flags=["--num_warmups=-1"]),
      dict(testcase_name="zero_blocks", flags=["--num_blocks=0"]),
      dict(
          testcase_name="negative_block_warmups", flags=["--block_warmups=-1"]
      ),
      dict(testcase_name="negative_lease", flags=["--lease_timeout_sec=-1"]),
      dict(testcase_name="nan_lease", flags=["--lease_timeout_sec=nan"]),
      dict(testcase_name="zero_workers", flags=["--max_local_workers=0"]),
      dict(testcase_name="text_seed", flags=["--seed=abc"]),
      dict(testcase_name="no_roles", flags=["--roles="]),
      dict(testcase_name="bad_role", flags=["--roles=reference,compiler"]),
      dict(testcase_name="repeated_role", flags=["--roles=custom,custom"]),
      dict(testcase_name="numeric_roles", flags=["--roles=123"]),
      dict(testcase_name="numeric_dump_layers", flags=["--dump_layers=1"]),
      dict(testcase_name="unhashable_literal_roles", flags=["--roles={[]: 1}"]),
      dict(testcase_name="zero_processes", flags=["--num_processes=0"]),
      dict(testcase_name="run_id_alone", flags=["--multihost_run_id=r1"]),
      dict(testcase_name="s3_uri", flags=["--output_uri=s3://bucket/x"]),
      dict(testcase_name="dump_flag_alone", flags=["--dump_hlo_as_text"]),
      dict(testcase_name="dump_layers_alone", flags=["--dump_layers=hlo"]),
      dict(
          testcase_name="unknown_dump_layer",
          flags=["--dump_dir=d", "--dump_layers=hlo,asm"],
      ),
      dict(
          testcase_name="whitespace_dump_filter",
          flags=["--dump_dir=d", "--dump_llo_filter=a b"],
      ),
      dict(
          testcase_name="fraction_above_one",
          flags=["--all_scopes_min_fraction=1.5"],
      ),
      dict(
          testcase_name="negative_fraction",
          flags=["--all_scopes_min_fraction=-0.1"],
      ),
      dict(
          testcase_name="nan_fraction", flags=["--all_scopes_min_fraction=nan"]
      ),
      dict(
          testcase_name="zero_fraction", flags=["--all_scopes_min_fraction=0"]
      ),
  )
  def test_bad_flag_values_are_invalid_value_errors(self, flags: list[str]):
    code, payload = self._main("run", self.item_path, self.output_dir, *flags)
    self.assertEqual(code, 4, payload)
    self.assertEqual(payload["reason"], "INVALID_VALUE")
    self.run.assert_not_called()

  @parameterized.named_parameters(
      dict(testcase_name="nan_lease", flag="lease_timeout_sec", value=math.nan),
      dict(
          testcase_name="inf_worker", flag="worker_timeout_sec", value=math.inf
      ),
      dict(
          testcase_name="nan_worker", flag="worker_timeout_sec", value=math.nan
      ),
      dict(testcase_name="bool_executions", flag="num_executions", value=True),
      dict(
          testcase_name="inf_fraction",
          flag="all_scopes_min_fraction",
          value=math.inf,
      ),
  )
  def test_non_finite_or_wrong_type_numbers_are_rejected(
      self, flag: str, value: Any
  ):
    with self.assertRaisesRegex(ValueError, f"--{flag}"):
      xloop_cli.xloop_run(self.item_path, self.output_dir, **{flag: value})
    self.run.assert_not_called()

  def test_num_processes_zero_says_that_it_needs_multihost(self):
    code, payload = self._main(
        "run", self.item_path, self.output_dir, "--num_processes=0"
    )
    self.assertEqual(code, 4)
    self.assertIn("need --multihost", payload["error"])

  def test_missing_item_file_is_a_path_error(self):
    code, payload = self._main(
        "run", os.path.join(self.tmp, "absent.json"), self.output_dir
    )
    self.assertEqual(code, 3, payload)
    self.assertEqual(payload["reason"], "PATH_ERROR")

  @parameterized.named_parameters(
      dict(
          testcase_name="multihost",
          error=multihost_lib.MultihostError("hosts disagree"),
      ),
      dict(
          testcase_name="worker",
          error=xloop_worker_lib.WorkerError("item cannot run"),
      ),
      dict(testcase_name="import", error=ImportError("no module named jax")),
  )
  def test_setup_errors_are_user_errors(self, error: Exception):
    self.run.side_effect = error
    code, payload = self._main("run", self.item_path, self.output_dir)
    self.assertEqual(code, 6, payload)
    self.assertEqual(payload["reason"], "USER_ERROR")
    self.assertEqual(payload["error"], str(error))
    self.assertNotIn("traceback", payload)

  def test_output_of_the_run_goes_to_stderr(self):
    def noisy(items, config):
      del items, config
      print("python-noise")
      # What a child process that inherits stdout would write.
      os.write(1, b"fd-noise\n")
      return xloop_lib.RunOutcome(items=[], busy=[])

    self.run.side_effect = noisy
    stderr_file = self.create_tempfile()
    saved_stderr = os.dup(2)
    try:
      with open(stderr_file.full_path, "wb") as f:
        os.dup2(f.fileno(), 2)
      code, stdout, stderr = _run_main(
          "run", self.item_path, self.output_dir, "--verbose"
      )
    finally:
      os.dup2(saved_stderr, 2)
      os.close(saved_stderr)
    self.assertEqual(code, 0, stdout)
    self.assertEqual(json.loads(stdout)["status"], "OK")
    self.assertNotIn("noise", stdout)
    self.assertIn("python-noise", stderr)
    self.assertIn("fd-noise", stderr_file.read_text())

  def test_run_returns_absolute_paths(self):
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(self.tmp)
    root = os.path.join(os.getcwd(), "rel_out")
    item = xloop_item_pb2.XLoopItem(name="sum_sq")
    item.execution_results["c0"].execution_status = (
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    self.run.return_value = xloop_lib.RunOutcome(items=[item], busy=[])
    trace_dir = xloop_lib.profile_dir(root, "sum_sq", "c0", "reference")
    os.makedirs(trace_dir)

    payload = xloop_cli.xloop_run(self.item_path, "rel_out")

    self.assertEqual(
        payload["output_items_path"], os.path.join(root, "items.json")
    )
    self.assertEqual(
        payload["items"][0]["trace_dirs"], {"c0/reference": trace_dir}
    )

  def test_run_reports_the_optimized_speedup(self):
    speedup = xloop_item_pb2.ExecutionReport.ConfigSpeedup
    item = xloop_item_pb2.XLoopItem(name="aa")
    report = item.execution_report
    report.optimized_speedup.CopyFrom(
        speedup(
            median_speedup_over_reference=1.0,
            speedup_lower_bound=0.5,
            speedup_upper_bound=2.0,
            speedup_noise_band=0.25,
            verdict=xloop_item_pb2.ExecutionReport.VERDICT_NO_CHANGE,
            paired_samples=8,
        )
    )
    report.optimized_config_speedups["c0"].CopyFrom(
        speedup(
            verdict=xloop_item_pb2.ExecutionReport.VERDICT_INVALID,
            verdict_note="No speedup: x.",
            scored=False,
        )
    )
    plain = xloop_item_pb2.XLoopItem(name="plain")
    self.run.return_value = xloop_lib.RunOutcome(items=[item, plain], busy=[])

    payload = xloop_cli.xloop_run(self.item_path, self.output_dir)

    record, plain_record = payload["items"]
    self.assertEqual(
        record["optimized_speedup"],
        {
            "median_speedup_over_reference": 1.0,
            "speedup_lower_bound": 0.5,
            "speedup_upper_bound": 2.0,
            "speedup_noise_band": 0.25,
            "verdict": "no change",
            "verdict_note": "",
            "paired_samples": 8,
            "scored": None,
        },
    )
    self.assertEqual(
        record["optimized_config_speedups"],
        {
            "c0": {
                "median_speedup_over_reference": None,
                "speedup_lower_bound": None,
                "speedup_upper_bound": None,
                "speedup_noise_band": None,
                "verdict": "invalid",
                "verdict_note": "No speedup: x.",
                "paired_samples": 0,
                "scored": False,
            }
        },
    )
    self.assertIsNone(plain_record["optimized_speedup"])
    self.assertEqual(plain_record["optimized_config_speedups"], {})

  def test_numeric_looking_string_flags_stay_strings(self):
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(self.tmp)
    code, payload = self._main(
        "run", self.item_path, "123", "--tpu_topology=4", "--seed=7"
    )
    self.assertEqual(code, 0, payload)
    config = self._config()
    self.assertEqual(config.output_dir, os.path.join(os.getcwd(), "123"))
    self.assertEqual(config.tpu_topology, "4")
    self.assertEqual(config.seed, 7)

  @parameterized.parameters("--no-use-chip-broker", "--no_use_chip_broker")
  def test_dashed_negation_of_a_boolean_flag(self, flag: str):
    code, payload = self._main("run", self.item_path, self.output_dir, flag)
    self.assertEqual(code, 0, payload)
    self.assertFalse(self._config().use_chip_broker)

  @parameterized.parameters("false", "FALSE", "0", "no")
  def test_false_value_of_a_boolean_flag(self, value: str):
    code, payload = self._main(
        "run", self.item_path, self.output_dir, f"--use_chip_broker={value}"
    )
    self.assertEqual(code, 0, payload)
    self.assertFalse(self._config().use_chip_broker)

  def test_boolean_flag_with_a_value_that_is_not_boolean(self):
    code, payload = self._main(
        "run", self.item_path, self.output_dir, "--use_chip_broker=maybe"
    )
    self.assertEqual(code, 2, payload)
    self.assertEqual(payload["reason"], "USAGE_ERROR")
    self.run.assert_not_called()

  @parameterized.parameters("--noseed", "--no-num-blocks", "-x", "-n=3")
  def test_negated_non_boolean_and_single_dash_flags_are_rejected(
      self, flag: str
  ):
    code, payload = self._main("run", self.item_path, self.output_dir, flag)
    self.assertEqual(code, 2, payload)
    self.assertEqual(payload["reason"], "USAGE_ERROR")
    self.run.assert_not_called()

  def test_commas_in_repeated_flag_values_survive(self):
    comma_dir = self.create_tempdir("a,b").full_path
    other_dir = self.create_tempdir().full_path
    code, payload = self._main(
        "run",
        self.item_path,
        self.output_dir,
        f"--role_path=custom={comma_dir}",
        "--role_path",
        f"reference={other_dir}",
    )
    self.assertEqual(code, 0, payload)
    self.assertEqual(
        self._config().role_paths,
        {"custom": comma_dir, "reference": other_dir},
    )

  def test_new_config_flags_reach_the_config(self):
    code, payload = self._main(
        "run",
        self.item_path,
        self.output_dir,
        "--multihost",
        "--multihost_run_id=run7",
    )
    self.assertEqual(code, 0, payload)
    config = self._config()
    self.assertEqual(config.multihost_run_id, "run7")

  def test_new_config_flags_are_off_by_default(self):
    xloop_cli.xloop_run(self.item_path, self.output_dir)
    self.assertEqual(self._config().multihost_run_id, "")
    self.assertIsNone(self._config().dump_options)
    self.assertFalse(self._config().llo_analysis)
    self.assertFalse(self._config().one_tensor_core)
    self.assertEqual(self._config().scope_measurements, ())
    self.assertIsNone(self._config().all_scopes_min_fraction)

  def test_timing_scope_flags_reach_the_config(self):
    code, payload = self._main(
        "run",
        self.item_path,
        self.output_dir,
        "--one_tensor_core",
        "--scope_measurements=routed_ffw",
        "--scope_measurements",
        "re:attn_(q,k)",
        "--all_scopes_min_fraction=0.01",
    )
    self.assertEqual(code, 0, payload)
    config = self._config()
    self.assertTrue(config.one_tensor_core)
    self.assertEqual(config.scope_measurements, ("routed_ffw", "re:attn_(q,k)"))
    self.assertEqual(config.all_scopes_min_fraction, 0.01)

  def test_fraction_of_one_is_allowed(self):
    xloop_cli.xloop_run(
        self.item_path, self.output_dir, all_scopes_min_fraction=1
    )
    self.assertEqual(self._config().all_scopes_min_fraction, 1.0)

  def test_dump_flags_reach_the_config(self):
    code, payload = self._main(
        "run",
        self.item_path,
        self.output_dir,
        "--dump_dir=dumps",
        "--dump_layers=hlo,llo",
        "--dump_hlo_as_text",
        "--dump_hlo_pass_re=fusion.*",
        "--dump_llo_use_subdirectories",
        "--dump_llo_filter=jit_kernel",
        "--dump_llo_category_filter=a,b",
        "--dump_mosaic_debug_info",
        "--enable_llo_analysis",
    )
    self.assertEqual(code, 0, payload)
    config = self._config()
    self.assertTrue(config.llo_analysis)
    options = config.dump_options
    assert options is not None
    self.assertEqual(options.layers, frozenset({"hlo", "llo"}))
    self.assertTrue(options.hlo_as_text)
    self.assertFalse(options.hlo_as_proto)
    self.assertEqual(options.hlo_pass_re, "fusion.*")
    self.assertTrue(options.llo_use_subdirectories)
    self.assertEqual(options.llo_filter, "jit_kernel")
    self.assertEqual(options.llo_category_filter, "a,b")
    self.assertTrue(options.mosaic_debug_info)

  def test_code_files_replace_the_code_of_every_item(self):
    reference = self.create_tempfile(
        "ref.py", content="def get_model_identifier():\n  return max\n"
    )
    custom = self.create_tempfile(
        "cand.py", content="def get_model_identifier():\n  return min\n"
    )
    inputs = self.create_tempfile(
        "inputs.py", content="def get_input_generator():\n  return 1\n"
    )
    code, payload = self._main(
        "run",
        self.item_path,
        self.output_dir,
        f"--reference_code={reference.full_path}",
        f"--custom_code={custom.full_path}",
        f"--input_generation_code={inputs.full_path}",
    )
    self.assertEqual(code, 0, payload)
    (item,) = self.run.call_args.args[0]
    self.assertEqual(item.reference_code, reference.read_text())
    self.assertEqual(item.custom_code, custom.read_text())
    self.assertEqual(item.optimized_code, "")
    self.assertEqual(
        item.input_generation_configs["c0"].input_generation_code,
        inputs.read_text(),
    )

  def test_missing_code_file_is_a_path_error(self):
    code, payload = self._main(
        "run",
        self.item_path,
        self.output_dir,
        f"--custom_code={os.path.join(self.tmp, 'absent.py')}",
    )
    self.assertEqual(code, 3, payload)
    self.run.assert_not_called()

  def test_input_code_adds_a_config_to_an_item_without_one(self):
    item = xloop_item_pb2.XLoopItem(name="bare")
    xloop_cli._apply_code_overrides([item], {"input_generation_code": "x"})
    self.assertEqual(list(item.input_generation_configs), ["default"])
    self.assertEqual(
        item.input_generation_configs["default"].input_generation_code, "x"
    )

  def test_only_process_0_uploads_the_run(self):
    dest = self.create_tempdir().full_path
    self.run.return_value = xloop_lib.RunOutcome(
        items=[], busy=[], process_id=1
    )
    payload = xloop_cli.xloop_run(
        self.item_path,
        self.output_dir,
        output_uri=dest,
        multihost=True,
        process_id=1,
        num_processes=2,
    )
    self.assertEqual(payload["upload"]["status"], "SKIPPED")
    self.assertIn("process 1", payload["upload"]["reason"])
    self.assertEmpty(os.listdir(dest))

  def test_sigterm_during_a_run_kills_the_workers(self):
    handlers = []

    def run(items, config):
      del items, config
      handlers.append(signal.getsignal(signal.SIGTERM))
      return xloop_lib.RunOutcome(items=[], busy=[])

    self.run.side_effect = run
    before = signal.getsignal(signal.SIGTERM)
    xloop_cli.xloop_run(self.item_path, self.output_dir)
    self.assertEqual(handlers, [xloop_cli._kill_workers_and_exit])
    self.assertEqual(signal.getsignal(signal.SIGTERM), before)

  def test_the_sigterm_handler_kills_the_worker_groups_first(self):
    calls = []
    self.enter_context(
        mock.patch.object(
            xloop_worker_lib,
            "kill_active_children",
            autospec=True,
            side_effect=lambda: calls.append("kill worker groups"),
        )
    )
    self.enter_context(mock.patch.object(signal, "signal", autospec=True))
    self.enter_context(
        mock.patch.object(
            os,
            "kill",
            autospec=True,
            side_effect=lambda pid, signum: calls.append((pid, signum)),
        )
    )
    xloop_cli._kill_workers_and_exit(signal.SIGTERM, None)
    self.assertEqual(
        calls, ["kill worker groups", (os.getpid(), signal.SIGTERM)]
    )

  def test_missing_role_path_dir_is_a_path_error(self):
    code, payload = self._main(
        "run",
        self.item_path,
        self.output_dir,
        "--role_path=custom=/nonexistent/dir",
    )
    self.assertEqual(code, 3)
    self.assertEqual(payload["reason"], "PATH_ERROR")

  def test_new_run_flags_reach_the_config(self):
    ref_dir = self.create_tempdir().full_path
    custom_dir = self.create_tempdir().full_path
    code, _ = self._main(
        "run",
        self.item_path,
        self.output_dir,
        "--timing_mode=window",
        "--multihost",
        "--coordinator_address=10.0.0.2:8476",
        "--process_id=1",
        "--num_processes=4",
        f"--role_path=reference={ref_dir}",
        "--role_path",
        f"custom={custom_dir}",
        "--worker_timeout_sec=60",
        "--dump_dir=dumps",
        "--llo_debug_info",
    )
    self.assertEqual(code, 0)
    config = self._config()
    self.assertEqual(config.timing_mode, "window")
    self.assertTrue(config.multihost)
    self.assertEqual(config.coordinator_address, "10.0.0.2:8476")
    self.assertEqual((config.process_id, config.num_processes), (1, 4))
    self.assertEqual(
        config.role_paths, {"reference": ref_dir, "custom": custom_dir}
    )
    self.assertEqual(config.worker_timeout_sec, 60)
    self.assertEqual(config.dump_dir, os.path.abspath("dumps"))
    self.assertTrue(config.llo_debug_info)

  def _write_torch_item(self) -> str:
    path = os.path.join(self.tmp, "torch_item.json")
    with open(path, "w") as f:
      json.dump(dict(_ITEM, name="torch_item", kernel_type="TORCH"), f)
    return path

  def test_module_timing_with_a_torch_item_is_a_usage_error(self):
    code, payload = self._main(
        "run", self._write_torch_item(), self.output_dir, "--timing_mode=module"
    )
    self.assertEqual(code, 2)
    self.assertEqual(payload["reason"], "USAGE_ERROR")
    self.assertIn("not supported for PyTorch items", payload["error"])
    self.assertIn("torch_item", payload["error"])
    self.run.assert_not_called()

  def test_a_torch_item_without_a_timing_mode_reaches_the_engine(self):
    code, _ = self._main("run", self._write_torch_item(), self.output_dir)
    self.assertEqual(code, 0)
    # The worker picks window mode for the PyTorch item.
    self.assertFalse(self._config().timing_mode_explicit)

  def test_module_timing_with_a_jax_item_is_kept(self):
    code, _ = self._main(
        "run", self.item_path, self.output_dir, "--timing_mode=module"
    )
    self.assertEqual(code, 0)
    self.assertEqual(self._config().timing_mode, "module")
    self.assertTrue(self._config().timing_mode_explicit)

  def test_defaults_keep_module_timing_and_no_multihost(self):
    xloop_cli.xloop_run(self.item_path, self.output_dir)
    config = self._config()
    self.assertEqual(config.block_warmups, 2)
    self.assertEqual(config.timing_mode, "module")
    self.assertFalse(config.multihost)
    self.assertEqual(config.role_paths, {})
    self.assertEqual(config.dump_dir, "")

  def test_llo_debug_info_is_set_while_the_engine_runs(self):
    seen = {}

    def record(items, config):
      del items, config
      seen.update(os.environ)
      return xloop_lib.RunOutcome(items=[], busy=[])

    self.run.side_effect = record
    with mock.patch.dict(os.environ, {"LIBTPU_INIT_ARGS": "--x"}):
      xloop_cli.xloop_run(
          self.item_path,
          self.output_dir,
          in_process=True,
          llo_debug_info=True,
          dump_dir=os.path.join(self.tmp, "d"),
      )
      self.assertEqual(os.environ["LIBTPU_INIT_ARGS"], "--x")
    self.assertIn(
        "--xla_xprof_register_llo_debug_info=true", seen["LIBTPU_INIT_ARGS"]
    )
    self.assertIn(os.path.join(self.tmp, "d", "hlo"), seen["XLA_FLAGS"])

  def test_output_uri_copies_the_run(self):
    dest = self.create_tempdir().full_path
    payload = xloop_cli.xloop_run(
        self.item_path, self.output_dir, output_uri=dest
    )
    self.assertEqual(payload["upload"]["status"], "OK")
    self.assertEqual(payload["upload"]["method"], "local")
    self.assertTrue(os.path.isfile(os.path.join(dest, "out", "items.json")))

  def test_a_failed_upload_does_not_fail_the_run(self):
    payload = xloop_cli.xloop_run(
        self.item_path, self.output_dir, output_uri=self.output_dir
    )
    self.assertEqual(payload["status"], "OK")
    self.assertEqual(payload["upload"]["status"], "ERROR")


class RequestTest(absltest.TestCase):
  """`xloop run --request` and `--policy`."""

  def setUp(self):
    super().setUp()
    self.tmp = self.create_tempdir().full_path
    self.output_dir = os.path.join(self.tmp, "out")
    item = xloop_item_pb2.XLoopItem()
    json_format.ParseDict(_ITEM, item)
    item.input_generation_configs["c1"].input_generation_code = "x = 1\n"
    self.item_bytes = kernel_result_lib.item_file_bytes(item)
    self.item_path = self._write("item.xloop.json", self.item_bytes)
    self.candidate = b"def get_model_identifier():\n  return sum\n"
    self.candidate_path = self._write("candidate.py", self.candidate)
    self.policy_path = self._write(
        "policy.txtpb",
        b'name: "p" samples { min_pairs: 16 warmups_per_block: 4 }'
        b" failure { timeout_s: 120 } gates { max_ulp: 8 }",
    )
    self.run: Any = self.enter_context(
        mock.patch.object(
            xloop_lib,
            "run_execution_with_outcome",
            autospec=True,
            side_effect=self._fake_run,
        )
    )

  def _write(self, name: str, data: bytes) -> str:
    path = os.path.join(self.tmp, name)
    with open(path, "wb") as f:
      f.write(data)
    return path

  def _fake_run(self, items, config):
    del config
    out = []
    for item in items:
      copy = xloop_item_pb2.XLoopItem()
      copy.CopyFrom(item)
      for name in copy.input_generation_configs:
        result = copy.execution_results[name]
        result.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
        result.sample_execution_results.add(
            reference_execution_time=2.0,
            custom_execution_time=1.0,
            custom_outputs_match_reference=True,
        )
      out.append(copy)
    return xloop_lib.RunOutcome(items=out, busy=[])

  def _request(self, **overrides: Any) -> str:
    request = {
        "schema": "xloop_request.v1",
        "request_id": "req-1",
        "item_uri": "file://" + self.item_path,
        "item_sha256": hashlib.sha256(self.item_bytes).hexdigest(),
        "candidate_uri": self.candidate_path,
        "candidate_sha256": hashlib.sha256(self.candidate).hexdigest(),
        "policy_uri": self.policy_path,
        "purpose": "PURPOSE_GRADE",
        "configs": [
            {"name": "c0", "role": "ROLE_SCORED"},
            {"name": "c1", "role": "ROLE_REPORT_ONLY"},
        ],
    }
    request.update(overrides)
    return self._write("request.json", json.dumps(request).encode())

  def _main(self, *args: str) -> tuple[int, dict[str, Any]]:
    code, stdout, _ = _run_main(*args)
    if "{" not in stdout:
      return code, {}
    return code, json.loads(stdout[stdout.index("{") :])

  def _kernel_result(self) -> xloop_item_pb2.KernelResult:
    with open(os.path.join(self.output_dir, "kernel_result.json")) as f:
      return json_format.Parse(f.read(), xloop_item_pb2.KernelResult())

  def test_request_runs_the_candidate_and_writes_the_kernel_result(self):
    code, payload = self._main(
        "run",
        f"--request={self._request()}",
        f"--output_dir={self.output_dir}",
        "--skip_env_check",
    )

    self.assertEqual(code, 0, payload)
    [items, config] = self.run.call_args.args
    self.assertEqual(items[0].custom_code, self.candidate.decode())
    self.assertEqual(config.num_executions, 16)
    self.assertEqual(config.block_warmups, 4)
    self.assertEqual(config.num_warmups, 4)
    self.assertEqual(config.worker_timeout_sec, 120)
    self.assertTrue(config.xparity_ulp)
    self.assertEqual(config.sample_plan.max_pairs, 100)
    result = self._kernel_result()
    self.assertEqual(result.schema, "kernel_result.v1")
    self.assertEqual(result.request.request_id, "req-1")
    self.assertEqual(
        result.item_sha256, hashlib.sha256(self.item_bytes).hexdigest()
    )
    self.assertEqual(
        result.candidate_sha256, hashlib.sha256(self.candidate).hexdigest()
    )
    self.assertLen(result.policy_sha256, 64)
    self.assertEqual(result.blame, xloop_item_pb2.KernelResult.BLAME_NONE)
    self.assertEqual(sorted(result.item.execution_results), ["c0", "c1"])
    self.assertEqual(
        payload["kernel_result_paths"],
        [os.path.join(self.output_dir, "kernel_result.json")],
    )

  def test_a_wrong_sha_writes_an_infra_result_and_runs_nothing(self):
    code, payload = self._main(
        "run",
        f"--request={self._request(candidate_sha256='0' * 64)}",
        f"--output_dir={self.output_dir}",
    )

    self.assertEqual(code, 4)
    self.assertEqual(payload["reason"], "INVALID_VALUE")
    self.run.assert_not_called()
    result = self._kernel_result()
    self.assertEqual(result.blame, xloop_item_pb2.KernelResult.BLAME_INFRA)
    self.assertIn("SHA-256", result.blame_detail)

  def test_a_policy_that_scoring_refuses_writes_an_infra_result(self):
    # This build has the scoring library, so its policy check runs at load.
    self.policy_path = self._write("policy.txtpb", b'name: "p" noise_band: 2')

    code, payload = self._main(
        "run",
        f"--request={self._request()}",
        f"--output_dir={self.output_dir}",
    )

    self.assertEqual(code, 4, payload)
    self.run.assert_not_called()
    result = self._kernel_result()
    self.assertEqual(result.blame, xloop_item_pb2.KernelResult.BLAME_INFRA)
    self.assertIn("noise_band", result.blame_detail)

  def test_bad_sample_bounds_write_a_kernel_result(self):
    self.policy_path = self._write(
        "policy.txtpb", b'name: "p" samples { min_pairs: 5 max_pairs: 2 }'
    )

    code, payload = self._main(
        "run",
        f"--request={self._request()}",
        f"--output_dir={self.output_dir}",
    )

    self.assertEqual(code, 4, payload)
    self.run.assert_not_called()
    result = self._kernel_result()
    self.assertEqual(result.blame, xloop_item_pb2.KernelResult.BLAME_INFRA)
    self.assertIn("max_pairs", result.blame_detail)

  def test_bad_policy_timeout_writes_a_kernel_result(self):
    self.policy_path = self._write(
        "policy.txtpb", b'name: "p" failure { timeout_s: 0 }'
    )

    code, payload = self._main(
        "run",
        f"--request={self._request()}",
        f"--output_dir={self.output_dir}",
    )

    self.assertEqual(code, 4, payload)
    self.run.assert_not_called()
    result = self._kernel_result()
    self.assertEqual(result.blame, xloop_item_pb2.KernelResult.BLAME_INFRA)
    self.assertIn("timeout", result.blame_detail)

  def test_roles_follow_the_policy_basis_without_roles(self):
    code, _ = self._main(
        "run",
        f"--request={self._request()}",
        f"--output_dir={self.output_dir}",
        "--skip_env_check",
    )
    self.assertEqual(code, 0)
    config = self.run.call_args.args[1]
    self.assertEqual(config.roles(), ("reference", "custom"))

  def test_a_request_without_selectors_scores_every_config_strictly(self):
    code, payload = self._main(
        "run",
        f"--request={self._request(configs=[])}",
        f"--output_dir={self.output_dir}",
        "--skip_env_check",
    )
    self.assertEqual(code, 0, payload)
    config = self.run.call_args.args[1]
    self.assertIsNone(config.scored_configs)
    self.assertTrue(config.strict_cross_platform)

  def test_a_run_without_a_request_keeps_the_lenient_cross_platform(self):
    item_path = os.path.join(self.tmp, "item.json")
    with open(item_path, "w") as f:
      json.dump(_ITEM, f)
    code, _ = self._main("run", item_path, self.output_dir, "--skip_env_check")
    self.assertEqual(code, 0)
    config = self.run.call_args.args[1]
    self.assertIsNone(config.scored_configs)
    self.assertFalse(config.strict_cross_platform)

  def test_explicit_roles_win_over_the_basis(self):
    code, _ = self._main(
        "run",
        f"--request={self._request()}",
        f"--output_dir={self.output_dir}",
        "--roles=custom",
        "--skip_env_check",
    )
    self.assertEqual(code, 0)
    self.assertEqual(self.run.call_args.args[1].roles(), ("custom",))

  def test_a_tampered_staged_golden_writes_an_infra_result(self):
    golden = os.path.join(self.tmp, "g.npz")
    with open(golden, "wb") as f:
      f.write(b"golden bytes")
    sha = hashlib.sha256(b"golden bytes").hexdigest()
    staged = os.path.join(self.output_dir, "engine_inputs", "goldens")
    os.makedirs(staged)
    with open(os.path.join(staged, sha), "wb") as f:
      f.write(b"other bytes")
    record = xloop_item_pb2.BaselineRecord()
    record.configs.add(
        name="c0", golden_outputs_uri="g.npz", golden_outputs_sha256=sha
    )
    record_bytes = str(record).encode()
    self._write("baseline.txtpb", record_bytes)
    item = json.loads(self.item_bytes)
    item["baseline_uri"] = "baseline.txtpb"
    item["baseline_sha256"] = hashlib.sha256(record_bytes).hexdigest()
    self.item_bytes = json.dumps(item).encode()
    self.item_path = self._write("item.xloop.json", self.item_bytes)

    code, payload = self._main(
        "run",
        f"--request={self._request()}",
        f"--output_dir={self.output_dir}",
        "--skip_env_check",
    )

    self.assertEqual(code, 4, payload)
    self.run.assert_not_called()
    result = self._kernel_result()
    self.assertEqual(result.blame, xloop_item_pb2.KernelResult.BLAME_INFRA)
    self.assertIn("golden", result.blame_detail)

  def test_an_sqnr_floor_with_a_baseline_record_is_one_usage_error(self):
    golden_bytes = b"golden bytes"
    sha = hashlib.sha256(golden_bytes).hexdigest()
    self._write("g.npz", golden_bytes)
    staged = os.path.join(self.output_dir, "engine_inputs", "goldens")
    os.makedirs(staged)
    with open(os.path.join(staged, sha), "wb") as f:
      f.write(golden_bytes)
    record = xloop_item_pb2.BaselineRecord()
    record.configs.add(
        name="c0", golden_outputs_uri="g.npz", golden_outputs_sha256=sha
    )
    record_bytes = str(record).encode()
    self._write("baseline.txtpb", record_bytes)
    item = json.loads(self.item_bytes)
    item["baseline_uri"] = "baseline.txtpb"
    item["baseline_sha256"] = hashlib.sha256(record_bytes).hexdigest()
    self.item_bytes = json.dumps(item).encode()
    self.item_path = self._write("item.xloop.json", self.item_bytes)

    # A floor exported for other runs would fail every task one by one.
    with mock.patch.dict(os.environ, {"XLOOP_MIN_SQNR_DB": "40"}):
      code, payload = self._main(
          "run",
          f"--request={self._request()}",
          f"--output_dir={self.output_dir}",
          "--skip_env_check",
      )

    self.assertEqual(code, 2, payload)
    self.assertEqual(payload["reason"], "USAGE_ERROR")
    self.assertIn("baseline record", payload["error"])
    self.run.assert_not_called()

  def test_staged_goldens_leave_the_output_directory_before_the_run(self):
    golden_bytes = b"golden bytes"
    sha = hashlib.sha256(golden_bytes).hexdigest()
    # Only the staged copy exists, so the run must read that one.
    staged = os.path.join(self.output_dir, "engine_inputs", "goldens")
    os.makedirs(staged)
    with open(os.path.join(staged, sha), "wb") as f:
      f.write(golden_bytes)
    record = xloop_item_pb2.BaselineRecord()
    record.configs.add(
        name="c0", golden_outputs_uri="g.npz", golden_outputs_sha256=sha
    )
    record_bytes = str(record).encode()
    self._write("baseline.txtpb", record_bytes)
    item = json.loads(self.item_bytes)
    item["baseline_uri"] = "baseline.txtpb"
    item["baseline_sha256"] = hashlib.sha256(record_bytes).hexdigest()
    self.item_bytes = json.dumps(item).encode()
    self.item_path = self._write("item.xloop.json", self.item_bytes)

    code, payload = self._main(
        "run",
        f"--request={self._request()}",
        f"--output_dir={self.output_dir}",
        "--skip_env_check",
    )

    self.assertEqual(code, 0, payload)
    # A role child under the output directory finds no golden file.
    self.assertEmpty(os.listdir(staged) if os.path.isdir(staged) else [])
    golden_path = self.run.call_args.args[1].baselines[0].golden_paths["c0"]
    self.assertNotIn(self.output_dir, golden_path)
    # The parent still reads the goldens for grading.
    with open(golden_path, "rb") as f:
      self.assertEqual(f.read(), golden_bytes)

  def test_request_and_item_path_together_are_a_usage_error(self):
    code, payload = self._main(
        "run",
        self.item_path,
        self.output_dir,
        f"--request={self._request()}",
    )
    self.assertEqual(code, 2)
    self.assertEqual(payload["reason"], "USAGE_ERROR")

  def test_kernel_result_path_overrides_the_default(self):
    path = os.path.join(self.tmp, "elsewhere", "kr.json")
    code, _ = self._main(
        "run",
        f"--request={self._request()}",
        f"--output_dir={self.output_dir}",
        f"--kernel_result_path={path}",
        "--skip_env_check",
    )
    self.assertEqual(code, 0)
    self.assertTrue(os.path.isfile(path))

  def test_no_policy_keeps_the_engine_defaults(self):
    item_path = os.path.join(self.tmp, "item.json")
    with open(item_path, "w") as f:
      json.dump(_ITEM, f)
    code, _ = self._main("run", item_path, self.output_dir, "--skip_env_check")
    self.assertEqual(code, 0)
    config = self.run.call_args.args[1]
    self.assertEqual(config.num_executions, 10)
    self.assertEqual(config.num_warmups, 3)
    self.assertEqual(config.num_blocks, 2)
    self.assertEqual(config.block_warmups, xloop_lib.DEFAULT_BLOCK_WARMUPS)
    self.assertIsNone(config.sample_plan)
    self.assertFalse(config.xparity_ulp)
    # A run of one item still writes its KernelResult.
    self.assertTrue(
        os.path.isfile(os.path.join(self.output_dir, "kernel_result.json"))
    )

  def test_policy_flag_without_a_request(self):
    item_path = os.path.join(self.tmp, "item.json")
    with open(item_path, "w") as f:
      json.dump(_ITEM, f)
    code, _ = self._main(
        "run",
        item_path,
        self.output_dir,
        f"--policy={self.policy_path}",
        "--skip_env_check",
    )
    self.assertEqual(code, 0)
    self.assertEqual(self.run.call_args.args[1].num_executions, 16)
    self.assertLen(self._kernel_result().policy_sha256, 64)


class SqnrFlagsTest(absltest.TestCase):
  """The SQNR flags of `xloop run`, the environment and the policy gate."""

  def setUp(self):
    super().setUp()
    self.tmp = self.create_tempdir().full_path
    self.output_dir = os.path.join(self.tmp, "out")
    self.item_path = os.path.join(self.tmp, "item.json")
    with open(self.item_path, "w") as f:
      json.dump(_ITEM, f)
    self.run: Any = self.enter_context(
        mock.patch.object(
            xloop_lib,
            "run_execution_with_outcome",
            autospec=True,
            return_value=xloop_lib.RunOutcome(items=[], busy=[]),
        )
    )
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {name: "" for name in sqnr_report_lib.MIN_SQNR_DB_ENVS},
        )
    )

  def _policy(self, gates: str) -> str:
    path = os.path.join(self.tmp, "policy.txtpb")
    with open(path, "w") as f:
      f.write(f'name: "p" gates {{ {gates} }}')
    return path

  def _sqnr(self, *flags: str) -> sqnr_report_lib.SqnrOptions:
    code, stdout, stderr = _run_main(
        "run", self.item_path, self.output_dir, "--skip_env_check", *flags
    )
    self.assertEqual(code, 0, stdout + stderr)
    return self.run.call_args.args[1].sqnr

  def _usage_error(self, *flags: str) -> str:
    code, stdout, stderr = _run_main(
        "run", self.item_path, self.output_dir, "--skip_env_check", *flags
    )
    self.assertEqual(code, 2, stdout + stderr)
    self.run.assert_not_called()
    return stdout + stderr

  def test_the_report_is_off_by_default(self):
    self.assertEqual(self._sqnr(), sqnr_report_lib.SqnrOptions())

  def test_report_only(self):
    options = self._sqnr("--xparity_sqnr")
    self.assertEqual((options.report, options.enforce), (True, False))

  def test_min_sqnr_db_enforces_its_floor(self):
    options = self._sqnr("--min_sqnr_db=44")
    self.assertEqual(
        (options.report, options.enforce, options.min_db, options.floor_source),
        (True, True, "44", "flag"),
    )

  def test_long_forms(self):
    options = self._sqnr(
        "--xparity_sqnr_min_db=auto",
        "--xparity_sqnr_enforce",
        "--noxparity_sqnr_strict",
    )
    self.assertEqual(
        (options.min_db, options.enforce, options.strict), ("auto", True, False)
    )

  def test_the_environment_sets_an_enforced_floor(self):
    with mock.patch.dict(os.environ, {sqnr_report_lib.MIN_SQNR_DB_ENV: "40"}):
      options = self._sqnr()
    self.assertEqual(
        (options.enforce, options.min_db, options.floor_source),
        (True, "40", "env"),
    )
    self.assertEqual(options.floor_env, "XLOOP_MIN_SQNR_DB")

  def test_a_long_form_flag_wins_over_the_environment(self):
    with mock.patch.dict(os.environ, {sqnr_report_lib.MIN_SQNR_DB_ENV: "40"}):
      options = self._sqnr("--noxparity_sqnr_enforce")
    self.assertEqual((options.report, options.enforce), (False, False))

  def test_conflicting_flags_are_a_usage_error(self):
    self.assertIn(
        "both set the SQNR floor",
        self._usage_error("--min_sqnr_db=40", "--xparity_sqnr_min_db=30"),
    )
    self.assertIn(
        "--noxparity_sqnr_enforce",
        self._usage_error("--min_sqnr_db=40", "--noxparity_sqnr_enforce"),
    )

  def test_an_invalid_floor_is_a_usage_error(self):
    self.assertIn("positive finite", self._usage_error("--min_sqnr_db=0"))

  def _config(self, *flags: str) -> xloop_lib.XLoopConfig:
    code, stdout, stderr = _run_main(
        "run", self.item_path, self.output_dir, "--skip_env_check", *flags
    )
    self.assertEqual(code, 0, stdout + stderr)
    return self.run.call_args.args[1]

  def test_the_deprecated_xparity_flag_is_xparity_ulp(self):
    # Older callers pass `--xparity=True`. Fire parses it as the deprecated
    # alias, and the run gets the same configuration as `--xparity_ulp=True`.
    new = self._config("--xparity_ulp=True")
    for flags in (("--xparity=True",), ("--xparity",)):
      with self.subTest(flags=flags):
        old = self._config(*flags)
        self.assertTrue(old.xparity_ulp)
        self.assertEqual(old, new)
    self.assertFalse(self._config("--xparity=False").xparity_ulp)

  def test_xparity_may_repeat_xparity_ulp(self):
    for value in ("True", "False"):
      with self.subTest(value=value):
        config = self._config(f"--xparity={value}", f"--xparity_ulp={value}")
        self.assertEqual(config.xparity_ulp, value == "True")

  def test_xparity_against_xparity_ulp_is_a_usage_error(self):
    for flags in (
        ("--xparity=True", "--xparity_ulp=False"),
        ("--xparity=False", "--xparity_ulp=True"),
    ):
      with self.subTest(flags=flags):
        self.assertIn("disagree", self._usage_error(*flags))

  def test_a_policy_gate_enforces_a_strict_report_at_its_floor(self):
    options = self._sqnr(f"--policy={self._policy('min_sqnr_db: 44')}")
    self.assertEqual(
        (options.report, options.enforce, options.strict, options.min_db),
        (True, True, True, "44.0"),
    )
    self.assertEqual(options.floor_source, "policy")

  def test_an_auto_policy_gate(self):
    options = self._sqnr(f"--policy={self._policy('min_sqnr_db_auto: true')}")
    self.assertEqual((options.min_db, options.enforce), ("auto", True))

  def test_a_policy_gate_wins_over_the_environment(self):
    with mock.patch.dict(os.environ, {sqnr_report_lib.MIN_SQNR_DB_ENV: "40"}):
      options = self._sqnr(f"--policy={self._policy('min_sqnr_db: 44')}")
    self.assertEqual((options.min_db, options.floor_source), ("44.0", "policy"))

  def test_a_flag_may_repeat_the_policy_floor(self):
    options = self._sqnr(
        f"--policy={self._policy('min_sqnr_db: 44')}", "--min_sqnr_db=44"
    )
    self.assertEqual(options.min_db, "44.0")

  def test_a_flag_cannot_change_the_policy_gate(self):
    policy = f"--policy={self._policy('min_sqnr_db: 44')}"
    self.assertIn(
        "cannot change it", self._usage_error(policy, "--min_sqnr_db=30")
    )
    self.assertIn(
        "strict SQNR report",
        self._usage_error(policy, "--noxparity_sqnr_strict"),
    )
    self.assertIn(
        "strict SQNR report",
        self._usage_error(policy, "--noxparity_sqnr_enforce"),
    )

  def test_both_policy_floors_are_refused(self):
    code, _, _ = _run_main(
        "run",
        self.item_path,
        self.output_dir,
        "--skip_env_check",
        f"--policy={self._policy('min_sqnr_db: 44 min_sqnr_db_auto: true')}",
    )
    self.assertNotEqual(code, 0)
    self.run.assert_not_called()


class NormalizeArgvTest(absltest.TestCase):

  def test_repeated_flags_become_one_list(self):
    self.assertEqual(
        xloop_cli.normalize_argv([
            "run",
            "i",
            "o",
            "--role_path=reference=/a",
            "--seed=1",
            "--role_path",
            "custom=/b",
        ]),
        [
            "run",
            "'i'",
            "'o'",
            "--role_path=['reference=/a', 'custom=/b']",
            "--seed=1",
        ],
    )

  def test_argument_equal_to_a_flag_name_is_kept(self):
    self.assertEqual(
        xloop_cli.normalize_argv(["pack", "env", "aux_dir", "--env=A=1"]),
        ["pack", "'env'", "'aux_dir'", "--env=['A=1']"],
    )

  def test_negated_boolean_becomes_false(self):
    self.assertEqual(
        xloop_cli.normalize_argv(
            ["run", "--no-use-chip-broker", "--noxparity_ulp", "--noseed"]
        ),
        ["run", "--use_chip_broker=False", "--xparity_ulp=False", "--noseed"],
    )

  def test_optional_boolean_flag_can_be_negated(self):
    argv = ["pack", "jax", "r.py", "--notorch_fullgraph"]
    xloop_cli._check_known_flags(argv)
    self.assertEqual(
        xloop_cli.normalize_argv(argv),
        ["pack", "'jax'", "'r.py'", "--torch_fullgraph=False"],
    )
    self.assertEqual(
        xloop_cli.normalize_argv(["pack", "--torch_fullgraph=TRUE"]),
        ["pack", "--torch_fullgraph=True"],
    )

  def test_string_values_are_quoted_for_fire(self):
    self.assertEqual(
        xloop_cli.normalize_argv(
            ["run", "--output_dir", "123", "--item_path=1e3", "--seed=4"]
        ),
        ["run", "--output_dir='123'", "--item_path='1e3'", "--seed=4"],
    )

  def test_short_output_flag_of_pack(self):
    self.assertEqual(
        xloop_cli.normalize_argv(["pack", "-o", "x.json"]),
        ["pack", "--output_path='x.json'"],
    )
    # `run` has no short flags: `-o` stays, and `_check_known_flags` rejects
    # it.
    self.assertEqual(
        xloop_cli.normalize_argv(["run", "-o", "x"]), ["run", "-o", "'x'"]
    )

  def test_arguments_after_separator_are_kept(self):
    self.assertEqual(
        xloop_cli.normalize_argv(["run", "--", "--env", "--help"]),
        ["run", "--", "--env", "--help"],
    )

  def test_comma_list_flags_stay_text(self):
    self.assertEqual(
        xloop_cli.normalize_argv(
            ["run", "--roles=123", "--dump_layers=hlo,llo"]
        ),
        ["run", "--roles='123'", "--dump_layers='hlo,llo'"],
    )
    # A value that keeps its Python quotes is read as the text inside them.
    self.assertEqual(
        xloop_cli.normalize_argv(["run", "--roles='reference,custom'"]),
        ["run", "--roles='reference,custom'"],
    )
    # Text that `ast.literal_eval` cannot read stays as it is.
    self.assertEqual(
        xloop_cli.normalize_argv(["run", "--roles={[]: 1}"]),
        ["run", "--roles='{[]: 1}'"],
    )

  def test_a_comma_list_that_is_not_text_is_an_invalid_value(self):
    self.assertEqual(
        xloop_cli._as_csv_list(("a", " b", ""), "roles"), ["a", "b"]
    )
    # What a Python caller can pass despite the type annotation.
    bad_values: list[Any] = [123, ("a", 1)]
    for value in bad_values:
      with self.subTest(value=value):
        with self.assertRaisesRegex(ValueError, "--roles must be"):
          xloop_cli._as_csv_list(value, "roles")


class PackTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    tmp = self.create_tempdir()
    self.ref = tmp.create_file("ref.py", "x = 1\n").full_path
    self.cand = tmp.create_file("cand.py", "x = 2\n").full_path
    self.inputs = tmp.create_file("inputs.py", "y = 1\n").full_path
    self.aux = self.create_tempdir().full_path
    self.out = os.path.join(tmp.full_path, "item.json")
    self.calls: list[dict[str, Any]] = []

    def fake_pack(**kwargs: Any) -> xloop_item_pb2.XLoopItem:
      self.calls.append(kwargs)
      item = xloop_item_pb2.XLoopItem(
          name="packed", kernel_type=kwargs["kernel_type"]
      )
      for name in kwargs["inputs"]:
        item.input_generation_configs[name].input_generation_code = "pass"
      return item

    # Stands in for the pack library module.
    self.fake_module = types.SimpleNamespace(pack=fake_pack)

  def test_item_file_bytes_are_pinned(self):
    item = xloop_item_pb2.XLoopItem(
        name="k\u00e9", reference_code="x = 1\n", custom_code="y = 2\n"
    )
    item.input_generation_configs["c0"].input_generation_code = "z = 3\n"
    # proto3 JSON, proto field names, sorted keys, indent 2, ASCII only,
    # one trailing newline, and no custom code.
    expected = (
        b'{\n  "input_generation_configs": {\n    "c0": {\n'
        b'      "input_generation_code": "z = 3\\n"\n    }\n  },\n'
        b'  "name": "k\\u00e9",\n  "reference_code": "x = 1\\n"\n}\n'
    )
    self.assertEqual(kernel_result_lib.item_file_bytes(item), expected)

  def test_pack_writes_a_pinned_item_file_and_its_sha(self):
    out = os.path.join(os.path.dirname(self.out), "item.xloop.json")
    with mock.patch.dict(sys.modules, {_PACK_MODULE: self.fake_module}):
      payload = xloop_cli.xloop_pack(
          kernel_type="jax",
          reference=self.ref,
          custom=self.cand,
          inputs=f"c0={self.inputs}",
          output_path=out,
      )
    with open(out, "rb") as f:
      data = f.read()
    self.assertEqual(payload["item_sha256"], hashlib.sha256(data).hexdigest())
    self.assertEqual(payload["output_path"], out)
    parsed = json.loads(data)
    self.assertEqual(list(parsed), sorted(parsed))
    self.assertNotIn("custom_code", parsed)
    self.assertEqual(parsed["name"], "packed")
    self.assertEqual(
        kernel_result_lib.item_file_bytes(
            kernel_result_lib.parse_item_file(data)
        ),
        data,
    )

  def test_pack_through_main(self):
    stdout = io.StringIO()
    with mock.patch.dict(sys.modules, {_PACK_MODULE: self.fake_module}):
      with mock.patch.object(sys, "stdout", stdout):
        xloop_cli.main([
            "xloop",
            "pack",
            "--kernel_type=torch",
            f"--reference={self.ref}",
            f"--custom={self.cand}",
            "--inputs",
            f"t4096={self.inputs}",
            f"--inputs=t8192={self.inputs}",
            f"--aux_dir=custom={self.aux}",
            "--env=FOO=1",
            "--atol=0.01",
            "-o",
            self.out,
        ])
    payload = json.loads(stdout.getvalue())
    self.assertEqual(payload["kernel_type"], "TORCH")
    self.assertEqual(payload["configs"], ["t4096", "t8192"])
    self.assertEqual(payload["output_path"], self.out)
    self.assertLen(self.calls, 1)
    call = self.calls[0]
    self.assertEqual(call["kernel_type"], xloop_item_pb2.KernelType.TORCH)
    self.assertEqual(call["reference_path"], self.ref)
    self.assertEqual(call["custom_path"], self.cand)
    self.assertEqual(call["optimized_path"], "")
    self.assertEqual(
        call["inputs"], {"t4096": self.inputs, "t8192": self.inputs}
    )
    self.assertEqual(call["aux_dirs"], {"custom": self.aux})
    self.assertEqual(call["env"], {"FOO": "1"})
    self.assertEqual((call["atol"], call["rtol"]), (0.01, None))
    (item,) = input_utils.load_input_items(self.out)
    self.assertEqual(item.name, "packed")

  def test_comma_in_env_value_survives(self):
    with mock.patch.dict(sys.modules, {_PACK_MODULE: self.fake_module}):
      code, stdout, _ = _run_main(
          "pack",
          "--kernel_type=jax",
          f"--reference={self.ref}",
          f"--inputs=c={self.inputs}",
          "--env=LIST=a,b",
          "--env",
          "FOO=1",
      )
    self.assertEqual(code, 0, stdout)
    self.assertEqual(self.calls[0]["env"], {"LIST": "a,b", "FOO": "1"})

  def test_pack_options_reach_the_pack_library(self):
    with mock.patch.dict(sys.modules, {_PACK_MODULE: self.fake_module}):
      code, stdout, _ = _run_main(
          "pack",
          "--kernel_type=torch",
          f"--reference={self.ref}",
          f"--custom={self.cand}",
          f"--inputs=c={self.inputs}",
          "--config_atol=c=0.5",
          "--config_rtol=c=1e-3",
          "--xla_flag=--xla_a=1",
          "--xla_flag",
          "--xla_b=x,y",
          "--donate_argname=x",
          "--input_layout=auto",
          "--torch_compile_mode=eager",
          "--torch_fullgraph",
          "--min_torch_tpu_version=0.5",
          "--weight_transfer=same_seed",
          "--nofollow_imports",
      )
    self.assertEqual(code, 0, stdout)
    call = self.calls[0]
    self.assertEqual(call["config_atol"], {"c": 0.5})
    self.assertEqual(call["config_rtol"], {"c": 1e-3})
    self.assertEqual(call["xla_flags"], ["--xla_a=1", "--xla_b=x,y"])
    self.assertEqual(call["donate_argnames"], ["x"])
    self.assertEqual(call["input_layout"], xloop_item_pb2.INPUT_LAYOUT_AUTO)
    self.assertEqual(call["torch_compile_mode"], "eager")
    self.assertTrue(call["torch_fullgraph"])
    self.assertEqual(call["min_torch_tpu_version"], "0.5")
    self.assertEqual(call["weight_transfer"], "same_seed")
    self.assertFalse(call["follow"])

  def test_pack_option_defaults(self):
    with mock.patch.dict(sys.modules, {_PACK_MODULE: self.fake_module}):
      xloop_cli.xloop_pack("jax", self.ref, inputs=f"c={self.inputs}")
    call = self.calls[0]
    self.assertEqual(
        call["input_layout"], xloop_item_pb2.INPUT_LAYOUT_UNSPECIFIED
    )
    self.assertTrue(call["follow"])
    self.assertEqual(call["config_atol"], {})
    self.assertEqual(call["xla_flags"], [])

  def test_pack_rejects_bad_options(self):
    with mock.patch.dict(sys.modules, {_PACK_MODULE: self.fake_module}):
      with self.assertRaisesRegex(ValueError, "--input_layout"):
        xloop_cli.xloop_pack(
            "jax", self.ref, inputs=f"c={self.inputs}", input_layout="tiled"
        )
      with self.assertRaisesRegex(ValueError, "--config_atol"):
        xloop_cli.xloop_pack(
            "jax", self.ref, inputs=f"c={self.inputs}", config_atol="c=big"
        )
    self.assertEmpty(self.calls)

  def test_pack_without_output_returns_the_item(self):
    with mock.patch.dict(sys.modules, {_PACK_MODULE: self.fake_module}):
      payload = xloop_cli.xloop_pack("jax", self.ref, inputs=f"c={self.inputs}")
    self.assertEqual(payload["item"]["name"], "packed")

  def test_pack_checks_its_flags(self):
    with mock.patch.dict(sys.modules, {_PACK_MODULE: self.fake_module}):
      with self.assertRaisesRegex(ValueError, "--kernel_type"):
        xloop_cli.xloop_pack("tf", self.ref, inputs=f"c={self.inputs}")
      with self.assertRaisesRegex(ValueError, "at least one"):
        xloop_cli.xloop_pack("jax", self.ref)
      with self.assertRaisesRegex(ValueError, "unknown role"):
        xloop_cli.xloop_pack(
            "jax", self.ref, inputs=f"c={self.inputs}", aux_dir="x=/tmp"
        )
      with self.assertRaisesRegex(FileNotFoundError, "no such file"):
        xloop_cli.xloop_pack("jax", "/nonexistent.py", inputs="c=/x.py")
    self.assertEmpty(self.calls)

  def test_pack_without_pack_support_is_a_clear_error(self):
    with mock.patch.dict(sys.modules, {_PACK_MODULE: None}):
      with self.assertRaisesRegex(ImportError, "no `xloop pack` support"):
        xloop_cli.xloop_pack("jax", self.ref, inputs=f"c={self.inputs}")


class _FakeGceHost:
  """A fake Compute Engine TPU VM: DMI identity, one TPU chip and metadata."""

  def __init__(self, root: str):
    self.root = pathlib.Path(root)
    (self.root / "dmi").mkdir(parents=True)
    (self.root / "dmi" / "product_name").write_text("Google Compute Engine\n")
    function = self.root / "pci" / "0000:00:05.0"
    function.mkdir(parents=True)
    (function / "vendor").write_text("0x1ae0\n")
    (function / "device").write_text("0x006f\n")
    self.metadata = {
        "instance/name": "vm1",
        "instance/zone": "projects/1/zones/us-east5-b",
        "instance/machine-type": "projects/1/machineTypes/ct6e-standard-1t",
        "instance/network-interfaces/0/ip": "10.0.0.7",
    }

  def view(self) -> doctor_lib.HostView:
    return doctor_lib.HostView(
        environ={},
        pci_root=str(self.root / "pci"),
        dev_root=str(self.root / "dev"),
        accel_class_root=str(self.root / "accel"),
        dmi_root=str(self.root / "dmi"),
        fetch_metadata=self.metadata.get,
    )


class EnvCheckTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.tmp = self.create_tempdir().full_path
    self.item_path = os.path.join(self.tmp, "item.json")
    with open(self.item_path, "w") as f:
      json.dump(_ITEM, f)
    self.output_dir = os.path.join(self.tmp, "out")
    self.host = _FakeGceHost(os.path.join(self.tmp, "host"))
    self.enter_context(
        mock.patch.object(
            xloop_cli, "_host_view", autospec=True, side_effect=self.host.view
        )
    )
    self.run: Any = self.enter_context(
        mock.patch.object(
            xloop_lib,
            "run_execution_with_outcome",
            autospec=True,
            return_value=xloop_lib.RunOutcome(items=[], busy=[]),
        )
    )

  def _main(self, *args: str) -> tuple[int, dict[str, Any]]:
    stdout = io.StringIO()
    code = 0
    with mock.patch.object(sys, "stdout", stdout), mock.patch.object(
        sys, "stderr", io.StringIO()
    ):
      try:
        xloop_cli.main(["xloop", *args])
      except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    text = stdout.getvalue()
    return code, json.loads(text[text.index("{") :]) if "{" in text else {}

  def test_missing_tpu_metadata_stops_the_run_with_the_fix(self):
    code, payload = self._main("run", self.item_path, self.output_dir)

    self.assertEqual(code, 6)
    self.assertEqual(payload["reason"], "USER_ERROR")
    self.assertIn("accelerator-type, tpu-env", payload["error"])
    self.assertIn("--skip_env_check", payload["error"])
    self.assertIn("gcloud compute instances add-metadata vm1", payload["fix"])
    self.run.assert_not_called()

  def test_skip_env_check_runs_anyway(self):
    code, _ = self._main(
        "run", self.item_path, self.output_dir, "--skip_env_check"
    )

    self.assertEqual(code, 0)
    self.run.assert_called_once()

  def test_a_vm_with_tpu_metadata_runs(self):
    self.host.metadata.update({
        "instance/attributes/accelerator-type": "v6e-1",
        "instance/attributes/tpu-env": "TOPOLOGY: '1x1'",
    })
    code, _ = self._main("run", self.item_path, self.output_dir)

    self.assertEqual(code, 0)
    self.run.assert_called_once()

  def test_a_host_that_is_not_compute_engine_runs(self):
    (self.host.root / "dmi" / "product_name").write_text("Other\n")
    code, _ = self._main("run", self.item_path, self.output_dir)

    self.assertEqual(code, 0)
    self.run.assert_called_once()

  def test_a_vm_without_tpu_chips_skips_the_metadata_server(self):
    fetch = mock.Mock(side_effect=self.host.metadata.get)
    view = dataclasses.replace(
        self.host.view(),
        pci_root=os.path.join(self.tmp, "no_pci"),
        fetch_metadata=fetch,
    )
    xloop_cli._check_host_before_run(view)

    fetch.assert_not_called()


class DoctorCliTest(absltest.TestCase):

  def test_doctor_reports_every_check(self):
    host = self.enter_context(
        mock.patch.object(
            doctor_lib,
            "host_checks",
            autospec=True,
            return_value=[doctor_lib.Check("chips", "OK", "1 chip")],
        )
    )
    smoke = self.enter_context(
        mock.patch.object(
            doctor_lib,
            "profiler_checks",
            autospec=True,
            return_value=[
                doctor_lib.Check("profiler_jax", "FAIL", "boom", fix="f")
            ],
        )
    )
    payload = xloop_cli.xloop_doctor(torch=True, lease_timeout_sec=5)
    self.assertEqual(payload["status"], "FAIL")
    self.assertEqual(
        [c["name"] for c in payload["checks"]], ["chips", "profiler_jax"]
    )
    self.assertTrue(host.call_args.kwargs["want_torch"])
    self.assertEqual(smoke.call_args.kwargs["lease_timeout_sec"], 5)

  def test_doctor_without_smoke(self):
    self.enter_context(
        mock.patch.object(
            doctor_lib, "host_checks", autospec=True, return_value=[]
        )
    )
    smoke = self.enter_context(
        mock.patch.object(doctor_lib, "profiler_checks", autospec=True)
    )
    self.assertEqual(xloop_cli.xloop_doctor(smoke=False)["status"], "OK")
    smoke.assert_not_called()

  def test_doctor_rejects_a_negative_lease_timeout(self):
    with self.assertRaisesRegex(ValueError, "--lease_timeout_sec"):
      xloop_cli.xloop_doctor(lease_timeout_sec=-1)


class VersionTest(absltest.TestCase):

  def test_version_prints_the_package_version(self):
    code, stdout, _ = _run_main("version")
    self.assertEqual(code, 0)
    payload = json.loads(stdout)
    self.assertEqual(payload["status"], "OK")
    self.assertEqual(payload["version"], version.__version__)


class CaptureTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.run_dir = self.create_tempdir().full_path
    self.item = xloop_item_pb2.XLoopItem(name="gpu_rms_norm", id="gpu_rms_norm")
    result = self.item.execution_results["default"]
    result.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    custom = result.custom_role_result
    custom.timing_source = xloop_item_pb2.RoleResult.TIMING_SOURCE_TRACE
    custom.input_sha256 = "a" * 64
    custom.oracle_error.max_abs = 2e-4
    custom.oracle_error.oracle = baseline_lib.ORACLE_NAME
    result.sample_execution_results.add(custom_execution_time=40.0)
    self._save_items(self.item)
    task_dir = xloop_lib.task_dir(
        self.run_dir, xloop_lib.item_label(self.item, 0), "default"
    )
    os.makedirs(task_dir)
    baseline_lib.save_samples(
        os.path.join(task_dir, "outputs_custom.npz"),
        {0: [np.ones(8, np.float32)]},
    )

  def _save_items(self, *items: xloop_item_pb2.XLoopItem) -> None:
    input_utils.save_output_items(
        list(items), os.path.join(self.run_dir, "items.json")
    )

  def test_capture_writes_a_record_that_an_item_can_pin(self):
    code, stdout, _ = _run_main(
        "capture", f"--run_dir={self.run_dir}", "--accelerator=h100"
    )

    self.assertEqual(code, 0)
    payload = json.loads(stdout)
    self.assertEqual(payload["configs"], ["default"])
    loaded = baseline_lib.load_baseline(
        payload["record_path"], payload["record_sha256"]
    )
    self.assertEqual(
        loaded.record.platform, xloop_item_pb2.XLoopRequest.PLATFORM_GPU
    )
    self.assertEqual(loaded.record.configs[0].input_digest, "a" * 64)
    self.assertStartsWith(loaded.record.engine_build, "xloop-engine ")
    self.assertEqual(
        os.path.dirname(payload["record_path"]),
        os.path.join(self.run_dir, "baseline"),
    )

  def test_capture_writes_to_the_given_record_dir(self):
    record_dir = os.path.join(self.create_tempdir().full_path, "rms_norm")

    payload = xloop_cli.xloop_capture(
        run_dir=self.run_dir, accelerator="h100", record_dir=record_dir
    )

    self.assertEqual(
        payload["record_path"],
        os.path.join(record_dir, baseline_lib.RECORD_FILENAME),
    )

  def test_a_failed_config_is_a_json_error(self):
    self.item.execution_results["default"].execution_status = (
        xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    )
    self._save_items(self.item)

    code, stdout, _ = _run_main(
        "capture", f"--run_dir={self.run_dir}", "--accelerator=h100"
    )

    self.assertNotEqual(code, 0)
    self.assertIn("cannot be a baseline", stdout)
    self.assertFalse(os.path.exists(os.path.join(self.run_dir, "baseline")))

  @parameterized.named_parameters(
      ("no_accelerator", "", "GPU", "--accelerator"),
      ("unknown_platform", "h100", "fpga", "--platform_name"),
      ("unspecified_platform", "h100", "unspecified", "--platform_name"),
  )
  def test_capture_flags_are_checked(
      self, accelerator: str, platform_name: str, message: str
  ):
    with self.assertRaisesRegex(xloop_cli.UsageError, message):
      xloop_cli.xloop_capture(
          run_dir=self.run_dir,
          accelerator=accelerator,
          platform_name=platform_name,
      )

  def test_capture_needs_a_run_of_one_item(self):
    self._save_items(self.item, self.item)

    with self.assertRaisesRegex(xloop_cli.UsageError, "one item, not 2"):
      xloop_cli.xloop_capture(run_dir=self.run_dir, accelerator="h100")

  def test_capture_refuses_a_run_with_secret_inputs(self):
    task_dir = xloop_lib.task_dir(
        self.run_dir, xloop_lib.item_label(self.item, 0), "default"
    )
    with open(os.path.join(task_dir, "results.json"), "w") as f:
      json.dump({"input_secret_sha256": "b" * 64}, f)

    with self.assertRaisesRegex(xloop_cli.UsageError, "secret seed"):
      xloop_cli.xloop_capture(run_dir=self.run_dir, accelerator="h100")


class HostPrepItemsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.path = os.path.join(self.create_tempdir().full_path, "prep.json")
    self.run_item = xloop_item_pb2.XLoopItem(name="a")
    self.run_item.input_generation_configs["default"].SetInParent()

  def test_no_file_gives_no_items(self):
    self.assertEqual(xloop_cli._host_prep_items([self.run_item], ""), {})

  def test_a_jax_item_with_every_config_is_used(self):
    prep = xloop_item_pb2.XLoopItem(name="a_jax")
    prep.input_generation_configs["default"].SetInParent()
    input_utils.save_output_items([prep], self.path)

    [loaded] = xloop_cli._host_prep_items([self.run_item], self.path).values()

    self.assertEqual(loaded.name, "a_jax")

  def test_the_items_must_match_the_run_items(self):
    input_utils.save_output_items(
        [
            xloop_item_pb2.XLoopItem(name="a"),
            xloop_item_pb2.XLoopItem(name="b"),
        ],
        self.path,
    )

    with self.assertRaisesRegex(xloop_cli.UsageError, "2 items for a run of 1"):
      xloop_cli._host_prep_items([self.run_item], self.path)

  def test_an_item_must_be_a_jax_item(self):
    torch_item = xloop_item_pb2.XLoopItem(
        name="a", kernel_type=xloop_item_pb2.KernelType.TORCH
    )
    torch_item.input_generation_configs["default"].SetInParent()
    input_utils.save_output_items([torch_item], self.path)

    with self.assertRaisesRegex(xloop_cli.UsageError, "is a PyTorch item"):
      xloop_cli._host_prep_items([self.run_item], self.path)

  def test_an_item_must_have_every_config_of_its_run_item(self):
    input_utils.save_output_items(
        [xloop_item_pb2.XLoopItem(name="a")], self.path
    )

    with self.assertRaisesRegex(
        xloop_cli.UsageError, r"lacks the configs \['default'\]"
    ):
      xloop_cli._host_prep_items([self.run_item], self.path)


class ValidateTest(parameterized.TestCase):

  def _write(self, *items: dict[str, Any]) -> str:
    path = os.path.join(self.create_tempdir().full_path, "items.jsonl")
    with open(path, "w") as f:
      for item in items:
        f.write(json.dumps(item) + "\n")
    return path

  def test_a_valid_file_passes(self):
    path = self._write(
        _ITEM, dict(_ITEM, name="b", custom_code="from m import *\n")
    )
    code, stdout, _ = _run_main("validate", path)
    self.assertEqual(code, 0, stdout)
    payload = json.loads(stdout)
    self.assertEqual(payload["status"], "OK")
    self.assertEqual(payload["num_items"], 2)
    self.assertEqual([r["errors"] for r in payload["items"]], [[], []])

  @parameterized.named_parameters(
      dict(
          testcase_name="syntax",
          change={"custom_code": "def oops(:\n"},
          error="custom_code: line 1",
      ),
      dict(
          testcase_name="entry_point",
          change={"custom_code": "def other():\n  pass\n"},
          error="custom_code: must define get_model_identifier()",
      ),
      dict(
          testcase_name="no_reference",
          change={"reference_code": ""},
          error="reference_code: missing",
      ),
      dict(
          testcase_name="no_configs",
          change={"input_generation_configs": {}},
          error="needs at least one config",
      ),
      dict(
          testcase_name="input_entry_point",
          change={
              "input_generation_configs": {
                  "c0": {"input_generation_code": "x = 1\n"}
              }
          },
          error="must define get_input_generator()",
      ),
      dict(
          testcase_name="nan_tolerance",
          change={
              "input_generation_configs": {
                  "c0": {
                      "input_generation_code": (
                          "def get_input_generator(): pass\n"
                      ),
                      "atol": "NaN",
                  }
              }
          },
          error="atol: must be finite",
      ),
      dict(
          testcase_name="engine_env",
          change={"execution_environments": [{"env": {"XLA_FLAGS": "--x"}}]},
          error="XLA_FLAGS is set by the engine",
      ),
      dict(
          testcase_name="aux_name",
          change={
              "custom_auxiliary_modules": {"modules": {"class.m": "x = 1\n"}}
          },
          error="'class.m' is not a dotted Python module name",
      ),
      dict(
          testcase_name="kernel_type",
          change={"kernel_type": "UNKNOWN_TYPE"},
          error="kernel_type: must be JAX or TORCH",
      ),
  )
  def test_an_invalid_item_fails_with_its_errors(
      self, change: dict[str, Any], error: str
  ):
    path = self._write(_ITEM, dict(_ITEM, name="bad", **change))
    code, stdout, _ = _run_main("validate", path)
    self.assertEqual(code, 4, stdout)
    payload = json.loads(stdout)
    self.assertEqual(payload["reason"], "INVALID_VALUE")
    self.assertIn("1 of 2 items", payload["error"])
    good, bad = payload["items"]
    self.assertEqual(good["errors"], [])
    self.assertEqual(bad["name"], "bad")
    self.assertTrue(any(error in e for e in bad["errors"]), bad["errors"])

  def test_torch_inputs_may_define_get_inputs(self):
    torch_item = dict(
        _ITEM,
        kernel_type="TORCH",
        input_generation_configs={
            "c0": {"input_generation_code": "def get_inputs(): pass\n"}
        },
    )
    payload = xloop_cli.xloop_validate(self._write(torch_item))
    self.assertEqual(payload["status"], "OK", payload)

  def test_validate_of_a_missing_file_is_a_path_error(self):
    code, stdout, _ = _run_main("validate", "/nonexistent/items.json")
    self.assertEqual(code, 3, stdout)


class RunSettingsTest(absltest.TestCase):
  """`_apply_request_and_policy` and `_kernel_result_on_failure`."""

  def _settings(self, **overrides: Any) -> Any:
    kwargs: dict[str, Any] = dict(
        output_dir=self.create_tempdir().full_path,
        kernel_result_path="",
        item_path="item.json",
        request="",
        policy="",
        code_flags=("", "", "", ""),
        num_executions=7,
        num_warmups=1,
        block_warmups=None,
        worker_timeout_sec=99.0,
        xparity_ulp=None,
        xparity=None,
        xparity_sqnr=False,
        xparity_sqnr_min_db=None,
        xparity_sqnr_enforce=None,
        xparity_sqnr_strict=True,
        min_sqnr_db=None,
        correctness_checks=None,
        max_ulp=None,
        sampled_check_elements=None,
        one_tensor_core=False,
        roles=None,
    )
    kwargs.update(overrides)
    return xloop_cli._apply_request_and_policy(**kwargs)

  def test_the_sampled_ulp_budget_is_checked_and_kept(self):
    self.assertEqual(
        self._settings(sampled_check_elements=8).sampled_check_elements, 8
    )
    self.assertIsNone(self._settings().sampled_check_elements)
    with self.assertRaisesRegex(xloop_cli.UsageError, "1 or more"):
      self._settings(sampled_check_elements=0)

  def test_without_a_policy_the_flags_apply_unchanged(self):
    settings = self._settings()
    self.assertIsNone(settings.loaded)
    self.assertIsNone(settings.scoring_policy)
    self.assertEqual(settings.policy_sha256, "")
    self.assertIsNone(settings.plan)
    self.assertEqual(
        (
            settings.num_executions,
            settings.num_warmups,
            settings.block_warmups,
            settings.worker_timeout_sec,
            settings.xparity_ulp,
            settings.one_tensor_core,
            settings.roles,
        ),
        (7, 1, None, 99.0, False, False, "reference,custom,optimized"),
    )

  def test_the_policy_overrides_the_flags(self):
    policy = os.path.join(self.create_tempdir().full_path, "policy.txtpb")
    with open(policy, "w") as f:
      f.write(
          'name: "p" samples { min_pairs: 16 warmups_per_block: 4 }'
          " failure { timeout_s: 120 } gates { max_ulp: 8 single_core: true }"
      )
    settings = self._settings(policy=policy, roles="reference,custom")
    self.assertLen(settings.policy_sha256, 64)
    self.assertEqual(
        (
            settings.num_executions,
            settings.num_warmups,
            settings.block_warmups,
            settings.worker_timeout_sec,
            settings.xparity_ulp,
            settings.one_tensor_core,
            settings.roles,
        ),
        (16, 4, 4, 120.0, True, True, "reference,custom"),
    )
    # More warmups than the policy's are kept.
    self.assertEqual(
        self._settings(policy=policy, num_warmups=9).num_warmups, 9
    )

  def test_the_deprecated_xparity_flag_still_conflicts(self):
    self.assertTrue(self._settings(xparity=True).xparity_ulp)
    with self.assertRaises(xloop_cli.UsageError):
      self._settings(xparity=True, xparity_ulp=False)

  def test_correctness_checks_and_max_ulp_reach_the_settings(self):
    settings = self._settings(correctness_checks="sqnr,ulp", max_ulp=4)
    self.assertEqual(settings.correctness_checks, ("ulp", "sqnr"))
    self.assertEqual(settings.max_ulp, 4)
    unset = self._settings()
    self.assertIsNone(unset.correctness_checks)
    self.assertIsNone(unset.max_ulp)

  def test_contradicting_check_flags_are_usage_errors(self):
    for overrides, message in (
        ({"correctness_checks": "close"}, "unknown checks"),
        ({"correctness_checks": ""}, "at least one"),
        (
            {"correctness_checks": "allclose", "min_sqnr_db": "40"},
            "must include sqnr",
        ),
        (
            {"correctness_checks": "allclose", "xparity_sqnr_enforce": True},
            "must include sqnr",
        ),
        ({"correctness_checks": "sqnr", "max_ulp": 3}, "must include ulp"),
    ):
      with self.subTest(overrides=overrides):
        with self.assertRaisesRegex(xloop_cli.UsageError, message):
          self._settings(**overrides)

  def test_an_enforcing_variable_needs_sqnr_in_the_flag_set(self):
    with mock.patch.dict(os.environ, {"XLOOP_MIN_SQNR_DB": "40"}):
      with self.assertRaisesRegex(xloop_cli.UsageError, "must include sqnr"):
        self._settings(correctness_checks="allclose")
      self.assertEqual(
          self._settings(correctness_checks="allclose,sqnr").correctness_checks,
          ("allclose", "sqnr"),
      )

  def test_a_request_refuses_an_item_path_and_code_flags(self):
    with self.assertRaisesRegex(xloop_cli.UsageError, "leave --item_path"):
      self._settings(request="r.json")
    with self.assertRaisesRegex(xloop_cli.UsageError, "--\\*_code flags"):
      self._settings(
          request="r.json", item_path="", code_flags=("", "c.py", "", "")
      )

  def test_a_bad_request_writes_a_kernel_result_first(self):
    output_dir = self.create_tempdir().full_path
    with self.assertRaises(kernel_result_lib.RequestError):
      self._settings(
          output_dir=output_dir,
          request=os.path.join(output_dir, "missing.json"),
          item_path="",
      )
    self.assertTrue(
        os.path.isfile(
            os.path.join(output_dir, kernel_result_lib.KERNEL_RESULT_FILENAME)
        )
    )

  def test_the_failure_block_writes_only_when_asked(self):
    output_dir = self.create_tempdir().full_path
    path = os.path.join(output_dir, kernel_result_lib.KERNEL_RESULT_FILENAME)
    with self.assertRaisesRegex(ValueError, "no host"):
      with xloop_cli._kernel_result_on_failure(
          output_dir, "", ValueError, write=False
      ):
        raise ValueError("no host")
    self.assertFalse(os.path.exists(path))
    with self.assertRaisesRegex(KeyError, "other"):
      with xloop_cli._kernel_result_on_failure(output_dir, "", ValueError):
        raise KeyError("other")
    self.assertFalse(os.path.exists(path))
    with self.assertRaisesRegex(ValueError, "no host"):
      with xloop_cli._kernel_result_on_failure(output_dir, "", ValueError):
        raise ValueError("no host")
    with open(path) as f:
      self.assertIn("no host", f.read())


if __name__ == "__main__":
  absltest.main()
