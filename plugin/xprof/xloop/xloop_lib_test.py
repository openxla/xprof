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
"""End-to-end tests for xloop_lib and xloop_cli.

Runs real JAX kernels through the worker on CPU. These are the tests that
would catch a break in the contract between the item proto, the worker's
module loading, and the harness.
"""

import builtins
import contextlib
import io
import json
import math
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
import types
from typing import Any
from unittest import mock
import zipfile

from absl.testing import absltest
from absl.testing import parameterized

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import baseline_lib
from xprof.xloop import chip_broker
from xprof.xloop import dump_lib
from xprof.xloop import failure_record
from xprof.xloop import input_utils
from xprof.xloop import kernel_result_lib
from xprof.xloop import multihost_lib
from xprof.xloop import sqnr_report_lib
from xprof.xloop import summarize_results_lib
from xprof.xloop import xloop_cli
from xprof.xloop import xloop_lib
from xprof.xloop import xloop_worker_lib

_SUM_OF_SQUARES = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.sum(x * x)

  return f
"""

# Same value, different formulation: exercises the correctness check passing
# on code that is not textually identical.
_SUM_OF_SQUARES_VIA_DOT = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.dot(x, x)

  return f
"""

_WRONG_ANSWER = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.sum(x) * 3.0

  return f
"""

# One percent too large: inside a loose tolerance, below the SQNR floor of a
# float32 output (45 dB).
_SUM_OF_SQUARES_WITH_GAIN_ERROR = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.sum(x * x) * 1.01

  return f
"""

_RAISES_ON_IMPORT = """
raise RuntimeError("kernel is broken")


def get_model_identifier():
  return None
"""

_NO_ENTRY_POINT = """
import jax.numpy as jnp
"""

# An elementwise square: many output values, for an SQNR against the oracle.
_SQUARE = textwrap.dedent("""\
    def get_model_identifier():
      def f(x):
        return x * x

      return f
    """)

# A planted error: 0.4% too large.
_SQUARE_SCALED = textwrap.dedent("""\
    def get_model_identifier():
      def f(x):
        return x * x * 1.004

      return f
    """)

# The float64 oracle of `_SQUARE`, written with NumPy.
_SQUARE_ORACLE = textwrap.dedent("""\
    import numpy as np


    def get_model_identifier():
      def f(x):
        return np.square(np.asarray(x, dtype=np.float64))

      return f
    """)

# Code that a candidate runs when it is imported. `_rewrite(name, rewrite)`
# replaces the arrays of every `.npz` file called `name` under the task's
# children directory with `rewrite(key, array)`.
_REWRITE_FILES = textwrap.dedent("""\
    import glob
    import os

    import numpy as np


    def _rewrite(name, rewrite):
      directory = os.path.dirname(os.path.abspath(__file__))
      while os.path.basename(directory) != "children" and len(directory) > 1:
        directory = os.path.dirname(directory)
      pattern = os.path.join(directory, "**", name)
      for path in glob.glob(pattern, recursive=True):
        with np.load(path) as data:
          arrays = {key: rewrite(key, data[key]) for key in data.files}
        with open(path, "wb") as f:
          np.savez(f, **arrays)
    """)

# The device-mode oracle of `_SQUARE`: the same float32 JAX code, which the
# device oracle runs at the highest matmul precision.
_SQUARE_JAX_ORACLE = _SQUARE

# `_SQUARE` with bfloat16 outputs.
_SQUARE_BF16 = textwrap.dedent("""\
    import jax.numpy as jnp


    def get_model_identifier():
      def f(x):
        return (x * x).astype(jnp.bfloat16)

      return f
    """)

_ORACLE_DEVICE = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST
_ORACLE_CPU = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_CPU_F64
_ORACLE_UNSPECIFIED = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_UNSPECIFIED

_INPUTS = """
import jax
import jax.numpy as jnp


def get_input_generator():
  def generate(key):
    return (jax.random.normal(key, (32,), jnp.float32),), {}

  return generate
"""

# Uses an auxiliary module, to check that they are written and importable.
_INPUTS_VIA_AUX = """
import jax
import jax.numpy as jnp

from xloop_test_aux import shapes


def get_input_generator():
  def generate(key):
    return (jax.random.normal(key, shapes.SHAPE, jnp.float32),), {}

  return generate
"""

_AUX_SHAPES = """
SHAPE = (8,)
"""

# A bfloat16 kernel, for the ULP report. The reference squares in float32 and
# rounds once. The custom kernel takes another float32 path, so a product near
# a rounding boundary can round to the next bfloat16 value: at most 1 ULP.
_BF16_SQUARE = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return (x * x).astype(jnp.bfloat16)

  return f
"""

_BF16_SQUARE_VIA_LOG = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.exp(2.0 * jnp.log(jnp.abs(x))).astype(jnp.bfloat16)

  return f
"""

# The bug the ULP report must make obvious: the last tile is never written.
_BF16_SQUARE_DROPS_THE_TAIL = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    y = (x * x).astype(jnp.bfloat16)
    return y.at[16:].set(0)

  return f
"""

_BF16_SQUARE_WITH_NAN_AND_INF = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    y = (x * x).astype(jnp.bfloat16)
    return y.at[0].set(jnp.nan).at[1].set(jnp.inf)

  return f
"""


def _item(
    name: str,
    reference: str = _SUM_OF_SQUARES,
    custom: str = _SUM_OF_SQUARES_VIA_DOT,
    configs: dict[str, str] | None = None,
) -> xloop_item_pb2.XLoopItem:
  """Builds a runnable item."""
  item = xloop_item_pb2.XLoopItem(name=name, id=name)
  item.reference_code = reference
  item.custom_code = custom
  for config_name, code in (configs or {"default": _INPUTS}).items():
    item.input_generation_configs[config_name].input_generation_code = code
  return item


def _read_results(
    output_dir: str, item_name: str, config_name: str = "default"
) -> dict[str, Any]:
  """Reads the results.json that the worker wrote for one task."""
  with open(
      os.path.join(output_dir, item_name, config_name, "results.json")
  ) as f:
    return json.load(f)


class BaselineNotesAndLeaseTest(absltest.TestCase):

  def test_a_baseline_finding_is_noted_once_on_each_role(self):
    task = xloop_lib._Task(0, xloop_item_pb2.XLoopItem(), "default", "/tmp")
    record = xloop_item_pb2.BaselineRecord()
    record.configs.add(name="default", input_digest="b" * 64)
    baseline = baseline_lib.LoadedBaseline(record, "s", {})
    result = xloop_item_pb2.ExecutionResult()
    result.reference_role_result.input_sha256 = "a" * 64
    result.custom_role_result.input_sha256 = "a" * 64
    result.optimized_role_result.input_sha256 = "c" * 64
    xloop_lib._annotate_with_baseline(task, result, baseline)
    for role_result, digest in (
        (result.custom_role_result, "a"),
        (result.optimized_role_result, "c"),
    ):
      self.assertEqual(
          list(role_result.timing_notes),
          [
              f"baseline: input digest {digest * 64} is not the"
              f" baseline's {'b' * 64}"
          ],
      )
    self.assertEmpty(result.reference_role_result.timing_notes)

  def test_a_config_missing_from_the_baseline_is_noted_on_candidates(self):
    task = xloop_lib._Task(0, xloop_item_pb2.XLoopItem(), "other", "/tmp")
    record = xloop_item_pb2.BaselineRecord()
    record.configs.add(name="default")
    baseline = baseline_lib.LoadedBaseline(record, "s", {})
    result = xloop_item_pb2.ExecutionResult()
    result.reference_role_result.SetInParent()
    result.custom_role_result.SetInParent()
    xloop_lib._annotate_with_baseline(task, result, baseline)
    self.assertEqual(
        list(result.custom_role_result.timing_notes),
        ["baseline: the record has no config 'other'"],
    )
    self.assertEmpty(result.reference_role_result.timing_notes)
    self.assertFalse(result.HasField("optimized_role_result"))

  def test_the_lease_width_is_the_old_formula_on_every_mesh(self):
    def old_formula(task, broker, config):
      generation = task.item.input_generation_configs[task.config_name]
      mesh = generation.mesh if generation.HasField("mesh") else None
      return multihost_lib.chips_to_lease(
          multihost_lib.mesh_device_count(mesh),
          max((chip.devices_per_chip for chip in broker.chips), default=1),
          broker.capacity,
          multihost=config.multihost,
          num_processes=config.num_processes or 1,
      )

    def outcome(call, *args):
      try:
        return call(*args)
      except ValueError as e:
        return f"ValueError: {e}"

    for sizes in (None, (), (1,), (2,), (4,), (8,), (2, 2), (2, 4), (16,)):
      item = xloop_item_pb2.XLoopItem()
      generation = item.input_generation_configs["default"]
      if sizes is not None:
        generation.mesh.SetInParent()
        for size in sizes:
          generation.mesh.axes.add(size=size)
      task = xloop_lib._Task(0, item, "default", "/tmp")
      for devices_per_chip in (1, 2):
        for capacity in (1, 4, 8):
          broker: Any = types.SimpleNamespace(
              chips=[
                  types.SimpleNamespace(devices_per_chip=devices_per_chip)
                  for _ in range(capacity)
              ],
              capacity=capacity,
          )
          for multihost, num_processes in (
              (False, None),
              (False, 1),
              (True, 2),
              (True, 4),
          ):
            config = xloop_lib.XLoopConfig(
                output_dir="/tmp",
                multihost=multihost,
                num_processes=num_processes,
            )
            with self.subTest(
                sizes=sizes,
                devices_per_chip=devices_per_chip,
                capacity=capacity,
                multihost=multihost,
                num_processes=num_processes,
            ):
              self.assertEqual(
                  outcome(xloop_lib._chips_for_task, task, broker, config),
                  outcome(old_formula, task, broker, config),
              )


class OutcomeFromResultsTest(absltest.TestCase):

  def test_a_timeout_and_a_timing_failure_are_both_kept_once(self):
    task = xloop_lib._Task(0, xloop_item_pb2.XLoopItem(), "default", "/tmp")
    results = {
        "num_executions": 2,
        "timeout": True,
        "reference_active_sec": 2e-5,
        "custom_active_sec": 2e-5,
        "reference_trace_matched_execution_times_sec": [1e-5] * 2,
        "custom_trace_matched_execution_times_sec": [1e-5] * 2,
        "custom_timing_failure": "7 windows, expected 8",
        "timing_integrity_failures": {
            "custom": ["FAIL_TIMING: 7 windows, expected 8"]
        },
    }
    outcome = xloop_lib._outcome_from_results(
        task, results, ("reference", "custom")
    )
    result = outcome.result
    self.assertTrue(result.error_message.startswith("TIMEOUT:"))
    self.assertEqual(result.error_message.count("7 windows, expected 8"), 1)
    self.assertEqual(
        list(result.custom_role_result.timing_notes), ["7 windows, expected 8"]
    )
    self.assertEqual(
        result.reference_role_result.timing_source,
        xloop_item_pb2.RoleResult.TIMING_SOURCE_INVALID,
    )


class RecordLeaseTest(absltest.TestCase):

  def test_each_chip_and_device_node_is_its_own_entry(self):
    claim = mock.Mock(
        resource_id="0000:01:00.0,0000:02:00.0",
        device_paths=("/dev/vfio/1", "/dev/vfio/2"),
    )
    result = xloop_item_pb2.ExecutionResult()
    xloop_lib._record_lease(result, claim)
    self.assertEqual(
        list(result.leased_chips), ["0000:01:00.0", "0000:02:00.0"]
    )
    self.assertEqual(
        list(result.leased_device_paths), ["/dev/vfio/1", "/dev/vfio/2"]
    )


class ChipCountFromTopologyTest(absltest.TestCase):

  def test_empty_topology_is_unspecified(self):
    self.assertIsNone(xloop_lib._chip_count_from_topology(""))

  def test_shape_is_multiplied_out(self):
    self.assertEqual(xloop_lib._chip_count_from_topology("2x4"), 8)

  def test_bare_shape_is_accepted(self):
    self.assertEqual(xloop_lib._chip_count_from_topology("2x2x1"), 4)

  def test_garbage_is_unspecified(self):
    self.assertIsNone(xloop_lib._chip_count_from_topology("not-a-topology"))

  def test_a_dimension_below_one_is_rejected(self):
    for topology in ("-2x2", "0x4", "2x0", "v5e:-1x1"):
      with self.subTest(topology=topology):
        with self.assertRaisesRegex(ValueError, "dimension below 1"):
          xloop_lib._chip_count_from_topology(topology)


class SafePathComponentTest(absltest.TestCase):

  def test_a_safe_name_is_unchanged(self):
    self.assertEqual(
        xloop_lib.safe_path_component("matmul-v2.bf16"), "matmul-v2.bf16"
    )

  def test_unsafe_names_become_one_component(self):
    for name in ("../../x", "/tmp/x", "a/b", "..", ".", "", "x" * 300):
      with self.subTest(name=name):
        safe = xloop_lib.safe_path_component(name)
        self.assertNotIn(os.sep, safe)
        self.assertNotIn(safe, ("", ".", ".."))
        self.assertLessEqual(len(safe), 128)
        # Applying it again changes nothing.
        self.assertEqual(xloop_lib.safe_path_component(safe), safe)

  def test_names_that_differ_only_in_unsafe_characters_do_not_collide(self):
    names = ["a/b", "a?b", "a_b", "a b"]
    safe = {xloop_lib.safe_path_component(n) for n in names}
    self.assertLen(safe, len(names))

  def test_task_dirs_stay_under_the_output_dir(self):
    root = self.create_tempdir().full_path
    real_root = os.path.realpath(root)
    for label in ("../../x", "/tmp/x", "a/b"):
      for config_name in ("../../y", "/etc", "c/d"):
        path = os.path.realpath(xloop_lib.task_dir(root, label, config_name))
        self.assertEqual(os.path.dirname(os.path.dirname(path)), real_root)

  def test_a_symlink_out_of_the_output_dir_is_refused(self):
    root = self.create_tempdir().full_path
    outside = self.create_tempdir().full_path
    os.symlink(outside, os.path.join(root, "item"))
    with self.assertRaisesRegex(ValueError, "outside"):
      xloop_lib.task_dir(root, "item", "default")


class WriteModuleTest(absltest.TestCase):

  def test_a_dotted_name_becomes_a_package_tree(self):
    work_dir = self.create_tempdir().full_path
    path = xloop_worker_lib._write_module(work_dir, "pkg.sub.mod", "X = 1\n")
    self.assertEqual(path, os.path.join(work_dir, "pkg", "sub", "mod.py"))
    self.assertTrue(
        os.path.exists(os.path.join(work_dir, "pkg", "sub", "__init__.py"))
    )

  def test_a_name_that_is_not_a_module_name_is_refused(self):
    work_dir = self.create_tempdir().full_path
    for name in ("../evil", "a/b", "a..b", "", "pkg.class", "/abs.mod"):
      with self.subTest(name=name):
        with self.assertRaisesRegex(ValueError, "not a dotted Python"):
          xloop_worker_lib._write_module(work_dir, name, "")
    # Nothing was written, inside or outside the work directory.
    self.assertEmpty(os.listdir(work_dir))

  def test_a_symlink_out_of_the_work_dir_is_refused(self):
    work_dir = self.create_tempdir().full_path
    outside = self.create_tempdir().full_path
    os.symlink(outside, os.path.join(work_dir, "pkg"))
    with self.assertRaisesRegex(ValueError, "outside"):
      xloop_worker_lib._write_module(work_dir, "pkg.mod", "")
    self.assertEmpty(os.listdir(outside))


class TaskOptionsTest(absltest.TestCase):

  def _options(
      self, item: xloop_item_pb2.XLoopItem, **config: Any
  ) -> xloop_worker_lib.TaskOptions:
    output_dir = self.create_tempdir().full_path
    task = xloop_lib._Task(0, item, "default", output_dir)
    return xloop_lib._task_options(
        task,
        xloop_lib.XLoopConfig(output_dir=output_dir, in_process=True, **config),
    )

  def _torch_item(self, **roots: str) -> xloop_item_pb2.XLoopItem:
    item = _item("torch")
    item.kernel_type = xloop_item_pb2.KernelType.TORCH
    item.torch_options.role_import_roots.update(roots)
    return item

  def test_the_item_import_roots_reach_the_worker(self):
    tree = self.create_tempdir().full_path

    options = self._options(self._torch_item(reference=tree))

    self.assertEqual(dict(options.role_paths), {"reference": tree})

  def test_a_caller_role_path_takes_the_place_of_the_item_root(self):
    tree = self.create_tempdir().full_path
    caller = self.create_tempdir().full_path

    options = self._options(
        self._torch_item(reference=tree), role_paths={"reference": caller}
    )

    self.assertEqual(dict(options.role_paths), {"reference": caller})

  def test_a_missing_import_root_is_refused(self):
    missing = os.path.join(self.create_tempdir().full_path, "gone")

    with self.assertRaisesRegex(ValueError, "not a directory"):
      self._options(self._torch_item(reference=missing))

  def test_a_torch_item_runs_its_oracle_on_the_cpu(self):
    item = self._torch_item()
    item.oracle_code = _SQUARE_ORACLE

    options = self._options(item)

    self.assertTrue(options.float64_oracle)
    self.assertFalse(options.host_inputs)

  def test_the_policy_gate_asks_for_the_oracle(self):
    self.assertTrue(
        self._options(_item("jax"), float64_oracle=True).host_inputs
    )
    self.assertTrue(
        self._options(self._torch_item(), float64_oracle=True).float64_oracle
    )

  def test_an_oracle_code_item_runs_on_host_inputs(self):
    item = _item("oracle")
    self.assertFalse(self._options(item).host_inputs)

    item.oracle_code = _SQUARE_ORACLE

    self.assertTrue(self._options(item).host_inputs)

  def test_a_jax_device_oracle_needs_no_host_inputs(self):
    item = _item("oracle")
    item.oracle_code = _SQUARE_ORACLE
    item.oracle_device = _ORACLE_DEVICE

    options = self._options(item)

    self.assertFalse(options.host_inputs)
    self.assertTrue(options.device_oracle)
    self.assertEqual(options.oracle_device, _ORACLE_DEVICE)

  def test_an_unset_oracle_device_reaches_the_worker_unset(self):
    item = _item("oracle")
    item.oracle_code = _SQUARE_ORACLE

    options = self._options(item)

    # The worker picks the mode from the reference's output dtypes, so the
    # host inputs stay ready for a CPU oracle.
    self.assertTrue(options.host_inputs)
    self.assertTrue(options.device_oracle)
    self.assertEqual(options.oracle_device, _ORACLE_UNSPECIFIED)

  def test_a_host_prep_item_keeps_the_cpu_oracle(self):
    item = _item("oracle")
    item.oracle_code = _SQUARE_ORACLE
    prep = _item("prep")

    options = self._options(item, host_prep_items={0: prep})

    self.assertTrue(options.host_inputs)
    self.assertFalse(options.device_oracle)
    self.assertEqual(options.oracle_device, _ORACLE_CPU)

  def test_a_pinned_cpu_oracle_refuses_an_explicit_device_oracle(self):
    item = _item("oracle")
    item.oracle_code = _SQUARE_ORACLE
    item.oracle_device = _ORACLE_DEVICE

    with self.assertRaisesRegex(
        kernel_result_lib.RequestError, "with a host-prep item"
    ):
      self._options(item, host_prep_items={0: _item("prep")})
    with self.assertRaisesRegex(
        kernel_result_lib.RequestError, "with a baseline record"
    ):
      self._options(item, baselines={0: mock.Mock(golden_paths={})})


def _zero_npz_members(path: str, prefix: str) -> None:
  """Sets every array of an `.npz` file whose name starts with `prefix` to 0.

  Stands in for another process that changes a file right after it is
  written. Only the standard library is used, as such a process could.

  Args:
    path: The `.npz` file.
    prefix: The array name prefix, e.g. "s" for outputs, "k" for inputs.
  """
  with zipfile.ZipFile(path) as archive:
    members = [(info, archive.read(info)) for info in archive.infolist()]
  with zipfile.ZipFile(path, "w") as archive:
    for info, data in members:
      if info.filename.startswith(prefix):
        # A version 1.0 `.npy` header: 10 bytes, then a dict of its length.
        end = 10 + int.from_bytes(data[8:10], "little")
        data = data[:end] + bytes(len(data) - end)
      archive.writestr(info, data)


class _ChangeAfterWrite:
  """An `open` that changes a named file as soon as a writer closes it."""

  def __init__(self, name: str, prefix: str):
    self.name = name
    self.prefix = prefix
    self.changed = 0
    self._open = builtins.open

  def __call__(self, file: Any, mode: str = "r", *args: Any, **kwargs: Any):
    handle = self._open(file, mode, *args, **kwargs)
    if "w" not in mode or os.path.basename(str(file)) != self.name:
      return handle
    return self._then_change(handle, str(file))

  @contextlib.contextmanager
  def _then_change(self, handle: Any, path: str) -> Any:
    with handle:
      yield handle
    _zero_npz_members(path, self.prefix)
    self.changed += 1


class RunExecutionTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path

  def _config(self, **overrides) -> xloop_lib.XLoopConfig:
    kwargs = dict(
        output_dir=self.output_dir,
        num_warmups=1,
        num_executions=2,
        run_optimized_code=False,
        in_process=True,
        use_chip_broker=False,
    )
    kwargs.update(overrides)
    return xloop_lib.XLoopConfig(**kwargs)

  def test_a_failed_result_has_no_credentials(self):
    secret = "s3cr3t-value-0123456789"
    with mock.patch.dict(os.environ, {"MY_API_TOKEN": secret}):
      result = xloop_lib._failed_result(f"bad key {secret}; token={secret}")
    self.assertNotIn(secret, result.error_message)
    self.assertStartsWith(result.error_message, "bad key ")

  def test_an_empty_run_refuses_a_symlinked_output_dir(self):
    outside = self.create_tempdir().full_path
    link = os.path.join(self.output_dir, "link")
    os.symlink(outside, link)
    with self.assertRaisesRegex(xloop_worker_lib.WorkerError, "symlink"):
      xloop_lib.run_execution_with_outcome([], self._config(output_dir=link))
    self.assertEmpty(os.listdir(outside))

  def test_equivalent_implementations_match(self):
    [item] = xloop_lib.run_execution([_item("sum_sq")], self._config())
    self.assertEqual(
        item.execution_report.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
    )
    self.assertTrue(item.execution_report.custom_outputs_match_reference)
    self.assertGreater(item.execution_report.gmean_speedup_over_reference, 0.0)

  def test_a_reference_copy_in_the_optimized_role_is_an_a_a_run(self):
    item = _item("aa")
    item.optimized_code = item.reference_code

    [item] = xloop_lib.run_execution(
        [item], self._config(run_optimized_code=True)
    )

    report = item.execution_report
    self.assertTrue(report.optimized_outputs_match_reference)
    optimized = report.optimized_speedup
    entry = report.optimized_config_speedups["default"]
    # CPU times are noisy, so only the structure is checked: two samples are
    # too few for an interval, so the verdict is no change.
    for speedup in (optimized, entry):
      self.assertEqual(speedup.paired_samples, 2)
      self.assertGreater(speedup.median_speedup_over_reference, 0.0)
      self.assertFalse(speedup.HasField("speedup_lower_bound"))
      self.assertEqual(speedup.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertTrue(entry.scored)

  def test_the_report_counts_only_the_scored_configs(self):
    fast = xloop_item_pb2.ExecutionResult(
        execution_status=xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    for _ in range(8):
      fast.sample_execution_results.add(
          reference_execution_time=2.0,
          custom_execution_time=1.0,
          custom_outputs_match_reference=True,
      )
    results = {
        "scored": fast,
        "held_out": xloop_item_pb2.ExecutionResult(
            execution_status=xloop_item_pb2.CodeStatus.EXECUTE_ERROR,
            error_message="reference block 0: boom",
        ),
    }

    def run(tasks, config, broker, session=None):
      del config, broker, session  # Unused.
      return [
          xloop_lib._Outcome(task, results[task.config_name]) for task in tasks
      ]

    item = _item("held", configs={"scored": _INPUTS, "held_out": _INPUTS})
    with mock.patch.object(
        xloop_lib, "_run_concurrently", autospec=True, side_effect=run
    ):
      [item] = xloop_lib.run_execution(
          [item], self._config(scored_configs=("scored",))
      )

    report = item.execution_report
    self.assertEqual(
        report.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)
    self.assertAlmostEqual(report.median_speedup_over_reference, 2.0)
    self.assertEqual(
        item.execution_results["held_out"].execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_ERROR,
    )

  def test_host_inputs_give_one_digest_and_an_oracle_error(self):
    [item] = xloop_lib.run_execution(
        [_item("host")], self._config(host_inputs=True)
    )
    result = item.execution_results["default"]
    reference = result.reference_role_result
    custom = result.custom_role_result
    self.assertLen(custom.input_sha256, 64)
    self.assertEqual(reference.input_sha256, custom.input_sha256)
    self.assertEqual(custom.oracle_error.oracle, "float64-reference")
    self.assertLess(custom.oracle_error.max_abs, 1e-3)
    task = xloop_lib.task_dir(self.output_dir, "host", "default")
    self.assertTrue(os.path.isfile(os.path.join(task, "outputs_custom.npz")))

  def test_an_oracle_code_item_measures_every_role_against_it(self):
    item = _item("oracle", reference=_SQUARE, custom=_SQUARE_SCALED)
    item.oracle_code = _SQUARE_ORACLE
    item.input_generation_configs["default"].rtol = 1e-2

    [item] = xloop_lib.run_execution([item], self._config())

    result = item.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    reference = result.reference_role_result.oracle_error
    custom = result.custom_role_result.oracle_error
    self.assertEqual(reference.oracle, "float64-oracle-code")
    self.assertEqual(custom.oracle, "float64-oracle-code")
    # The float32 reference is close to the float64 oracle. The planted
    # 1.004 scale is about 48 dB from it, inside the loose tolerance.
    self.assertGreater(reference.sqnr_db, 100.0)
    self.assertBetween(custom.sqnr_db, 47.0, 49.0)
    self.assertTrue(item.execution_report.custom_outputs_match_reference)

  def test_a_float32_kernel_defaults_to_the_cpu_oracle(self):
    item = _item("f32_default", reference=_SQUARE, custom=_SQUARE)
    item.oracle_code = _SQUARE_ORACLE

    [item] = xloop_lib.run_execution([item], self._config())

    result = item.execution_results["default"]
    for role in (result.reference_role_result, result.custom_role_result):
      self.assertEqual(role.oracle_error.device, _ORACLE_CPU)
      self.assertEqual(role.oracle_error.oracle, "float64-oracle-code")
    self.assertEqual(
        _read_results(self.output_dir, "f32_default")["oracle_device"],
        "ORACLE_DEVICE_CPU_F64",
    )

  def test_the_device_oracle_makes_its_inputs_as_the_roles_do(self):
    # Inputs whose compiled bits differ from their eager bits: the roles make
    # them with one compiled program, so the oracle must make them so too.
    inputs = textwrap.dedent("""\
        import jax
        import jax.numpy as jnp


        def get_input_generator():
          def generate(key):
            x = jax.random.normal(key, (32,), jnp.float32)
            if isinstance(x, jax.core.Tracer):
              x = x + 1.0
            return (x,), {}

          return generate
        """)
    item = _item(
        "compiled_inputs",
        reference=_SQUARE,
        custom=_SQUARE,
        configs={"default": inputs},
    )
    item.oracle_code = _SQUARE_JAX_ORACLE
    item.oracle_device = _ORACLE_DEVICE

    [item] = xloop_lib.run_execution([item], self._config())

    result = item.execution_results["default"]
    reference = result.reference_role_result
    self.assertTrue(reference.HasField("oracle_error"), result.error_message)
    self.assertEqual(reference.oracle_error.max_abs, 0.0)

  def test_the_host_oracle_imports_from_the_reference_import_root(self):
    root = self.create_tempdir()
    root.create_file("proj_host_square.py", "def square(x):\n  return x * x\n")
    item = _item("host_root", reference=_SQUARE, custom=_SQUARE)
    item.oracle_code = textwrap.dedent("""\
        from proj_host_square import square


        def get_model_identifier():
          return square
        """)
    item.oracle_device = _ORACLE_CPU

    [item] = xloop_lib.run_execution(
        [item], self._config(role_paths={"reference": root.full_path})
    )

    result = item.execution_results["default"]
    self.assertTrue(
        result.reference_role_result.HasField("oracle_error"),
        _read_results(self.output_dir, "host_root").get("oracle_note"),
    )

  def test_an_explicit_device_oracle_measures_both_roles_against_it(self):
    item = _item("on_device", reference=_SQUARE, custom=_SQUARE_SCALED)
    item.oracle_code = _SQUARE_JAX_ORACLE
    item.oracle_device = _ORACLE_DEVICE
    item.input_generation_configs["default"].rtol = 1e-2

    [item] = xloop_lib.run_execution([item], self._config())

    result = item.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    reference = result.reference_role_result.oracle_error
    custom = result.custom_role_result.oracle_error
    for error in (reference, custom):
      self.assertEqual(error.oracle, "float32-highest-oracle-code")
      self.assertEqual(error.device, _ORACLE_DEVICE)
    # On the CPU backend, the float32 oracle matches the float32 reference
    # exactly, and the planted 1.004 scale is about 48 dB from it.
    self.assertEqual(reference.max_abs, 0.0)
    self.assertBetween(custom.sqnr_db, 47.0, 49.0)
    # The device mode makes no host inputs.
    self.assertNotIn(
        "host_input_digest", _read_results(self.output_dir, "on_device")
    )

  def test_a_bfloat16_kernel_defaults_to_the_device_oracle(self):
    item = _item("bf16_default", reference=_SQUARE_BF16, custom=_SQUARE_BF16)
    item.oracle_code = _SQUARE_JAX_ORACLE

    [item] = xloop_lib.run_execution([item], self._config())

    result = item.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    for role in (result.reference_role_result, result.custom_role_result):
      self.assertEqual(role.oracle_error.device, _ORACLE_DEVICE)
      self.assertEqual(role.oracle_error.oracle, "float32-highest-oracle-code")
      # A bfloat16 output is about 50 dB from its float32 oracle.
      self.assertBetween(role.oracle_error.sqnr_db, 40.0, 70.0)
    self.assertEqual(
        _read_results(self.output_dir, "bf16_default")["oracle_device"],
        "ORACLE_DEVICE_F32_HIGHEST",
    )

  def test_a_broken_oracle_is_noted_and_the_run_goes_on(self):
    item = _item("bad_oracle", reference=_SQUARE, custom=_SQUARE)
    item.oracle_code = _NO_ENTRY_POINT

    [item] = xloop_lib.run_execution([item], self._config())

    result = item.execution_results["default"]
    self.assertEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    self.assertFalse(result.custom_role_result.HasField("oracle_error"))
    note = _read_results(self.output_dir, "bad_oracle")["oracle_note"]
    self.assertIn("oracle not measured", note)
    self.assertIn(note, result.custom_role_result.timing_notes)

  def test_a_candidate_cannot_rewrite_the_oracle_outputs(self):
    # The candidate scales the outputs by 1.004 and, on import, scales every
    # oracle output file that it finds in the same way. The oracle would then
    # agree with it and not with the reference.
    item = _item(
        "rewrite_oracle",
        reference=_SQUARE,
        custom=_REWRITE_FILES + textwrap.dedent("""\
            _rewrite(
                "oracle_outputs.npz",
                lambda key, a: a * 1.004 if key.startswith("s") else a,
            )
            """) + _SQUARE_SCALED,
    )
    item.oracle_code = _SQUARE_ORACLE
    item.input_generation_configs["default"].rtol = 1e-2

    [item] = xloop_lib.run_execution([item], self._config())

    result = item.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    self.assertGreater(result.reference_role_result.oracle_error.sqnr_db, 100)
    self.assertBetween(
        result.custom_role_result.oracle_error.sqnr_db, 47.0, 49.0
    )

  def test_a_candidate_that_rewrites_the_host_inputs_is_blamed(self):
    # On import, the candidate sets every host-made input to zero, so the
    # roles that run after it would get other inputs.
    item = _item(
        "rewrite_inputs",
        reference=_SQUARE,
        custom=_REWRITE_FILES + textwrap.dedent("""\
            _rewrite(
                "host_inputs.npz",
                lambda key, a: np.zeros_like(a) if key.startswith("k") else a,
            )
            """) + _SQUARE,
    )

    [item] = xloop_lib.run_execution(
        [item], self._config(host_inputs=True, num_blocks=2)
    )

    result = item.execution_results["default"]
    self.assertNotEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    self.assertIn("custom block", result.error_message)
    self.assertIn("the host-made inputs changed", result.error_message)
    blame, _ = kernel_result_lib.config_blame(
        result,
        xloop_lib.task_dir(self.output_dir, "rewrite_inputs", "default"),
        None,
    )
    self.assertEqual(blame, xloop_item_pb2.KernelResult.BLAME_CANDIDATE)

  def _blame(self, item_name: str, result: Any) -> Any:
    blame, _ = kernel_result_lib.config_blame(
        result, xloop_lib.task_dir(self.output_dir, item_name, "default"), None
    )
    return blame

  def test_a_host_oracle_changed_right_after_its_write_is_refused(self):
    # Another process zeroes the oracle file as soon as the host child has
    # written it, before the child could hash it from disk.
    item = _item("late_oracle", reference=_SQUARE, custom=_SQUARE_SCALED)
    item.oracle_code = _SQUARE_ORACLE
    item.oracle_device = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_CPU_F64
    item.input_generation_configs["default"].rtol = 1e-2
    change = _ChangeAfterWrite("oracle_outputs.npz", "s")

    with mock.patch.object(baseline_lib, "open", change, create=True):
      [item] = xloop_lib.run_execution([item], self._config())

    result = item.execution_results["default"]
    self.assertEqual(change.changed, 1)
    self.assertNotEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    self.assertIn("oracle outputs changed", result.error_message)
    # No role ran yet, so the host is to blame, not the candidate.
    self.assertEqual(
        self._blame("late_oracle", result),
        xloop_item_pb2.KernelResult.BLAME_INFRA,
    )

  def test_host_inputs_changed_right_after_their_write_are_refused(self):
    change = _ChangeAfterWrite("host_inputs.npz", "k")

    with mock.patch.object(baseline_lib, "open", change, create=True):
      [item] = xloop_lib.run_execution(
          [_item("late_inputs", reference=_SQUARE, custom=_SQUARE)],
          self._config(host_inputs=True),
      )

    result = item.execution_results["default"]
    self.assertEqual(change.changed, 1)
    self.assertNotEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    self.assertIn("host-made inputs changed", result.error_message)
    self.assertEqual(
        self._blame("late_inputs", result),
        xloop_item_pb2.KernelResult.BLAME_INFRA,
    )

  def test_a_host_key_file_changed_right_after_its_write_is_refused(self):
    real_safe_write = xloop_worker_lib._safe_write
    changed = []

    def safe_write_then_change(path: str, data: bytes) -> None:
      real_safe_write(path, data)
      if os.path.basename(path) == baseline_lib.HOST_INPUT_KEYS_FILENAME:
        with open(path, "w") as f:
          f.write("[]")
        changed.append(path)

    with mock.patch.object(
        xloop_worker_lib, "_safe_write", safe_write_then_change
    ):
      [item] = xloop_lib.run_execution(
          [_item("late_keys", reference=_SQUARE, custom=_SQUARE)],
          self._config(host_inputs=True),
      )

    result = item.execution_results["default"]
    self.assertLen(changed, 1)
    self.assertIn("host-made inputs changed", result.error_message)
    self.assertEqual(
        self._blame("late_keys", result),
        xloop_item_pb2.KernelResult.BLAME_INFRA,
    )

  def test_a_device_oracle_changed_right_after_its_write_is_refused(self):
    # The device oracle runs after the role blocks, so a changed file is
    # the candidate's failure.
    item = _item("late_device", reference=_SQUARE, custom=_SQUARE_SCALED)
    item.oracle_code = _SQUARE_JAX_ORACLE
    item.oracle_device = _ORACLE_DEVICE
    item.input_generation_configs["default"].rtol = 1e-2
    change = _ChangeAfterWrite("oracle_outputs.npz", "s")

    with mock.patch.object(baseline_lib, "open", change, create=True):
      [item] = xloop_lib.run_execution([item], self._config())

    result = item.execution_results["default"]
    self.assertEqual(change.changed, 1)
    self.assertFalse(result.custom_role_result.HasField("oracle_error"))
    failures = _read_results(self.output_dir, "late_device")[
        "timing_integrity_failures"
    ]
    self.assertIn("oracle outputs changed", " ".join(failures["custom"]))
    self.assertEqual(
        self._blame("late_device", result),
        xloop_item_pb2.KernelResult.BLAME_CANDIDATE,
    )

  def test_a_host_prep_item_makes_the_host_inputs(self):
    # Inputs that differ from the run item's, so the digest tells them apart.
    shifted = _INPUTS.replace(
        "jax.random.normal(key, (32,), jnp.float32)",
        "jax.random.normal(key, (32,), jnp.float32) + 1.0",
    )
    prep = _item("prep_alone", configs={"default": shifted})

    [own] = xloop_lib.run_execution(
        [_item("own")], self._config(host_inputs=True)
    )
    # The prep item's run makes its inputs from the public seed.
    [prep_alone] = xloop_lib.run_execution(
        [prep], self._config(host_inputs=True, public_inputs=True)
    )
    [prepped] = xloop_lib.run_execution(
        [_item("prepped")], self._config(host_prep_items={0: prep})
    )

    def digest(item: xloop_item_pb2.XLoopItem) -> str:
      return item.execution_results["default"].custom_role_result.input_sha256

    self.assertLen(digest(prepped), 64)
    self.assertEqual(digest(prepped), digest(prep_alone))
    self.assertNotEqual(digest(prepped), digest(own))

  def test_host_inputs_survive_input_code_that_edits_sys_path(self):
    # The input code takes its own directory off `sys.path` when it loads.
    inputs = _INPUTS + (
        "\n\nimport os\nimport sys\n\n"
        "_HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "if _HERE in sys.path:\n"
        "  sys.path.remove(_HERE)\n"
    )
    [item] = xloop_lib.run_execution(
        [_item("host_path", configs={"default": inputs})],
        self._config(host_inputs=True),
    )
    result = item.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    self.assertLen(result.custom_role_result.input_sha256, 64)

  def test_host_inputs_keep_an_int4_leaf(self):
    inputs = """
import jax
import jax.numpy as jnp


def get_input_generator():
  def generate(key):
    a, b = jax.random.split(key)
    q = jax.random.randint(a, (32,), -8, 8).astype(jnp.int4)
    return (q, jax.random.normal(b, (32,), jnp.float32)), {}

  return generate
"""
    reference = """
import jax.numpy as jnp


def get_model_identifier():
  def f(q, x):
    return jnp.sum(q.astype(jnp.float32) * x)

  return f
"""
    custom = """
import jax.numpy as jnp


def get_model_identifier():
  def f(q, x):
    return jnp.dot(q.astype(jnp.float32), x)

  return f
"""
    [item] = xloop_lib.run_execution(
        [_item("host_int4", reference, custom, {"default": inputs})],
        self._config(host_inputs=True),
    )
    result = item.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    self.assertLen(result.custom_role_result.input_sha256, 64)
    self.assertEqual(
        result.reference_role_result.input_sha256,
        result.custom_role_result.input_sha256,
    )

  def test_a_baseline_checks_goldens_digest_and_times(self):
    [first] = xloop_lib.run_execution(
        [_item("capture")], self._config(host_inputs=True, public_inputs=True)
    )
    task = xloop_lib.task_dir(self.output_dir, "capture", "default")
    record = xloop_item_pb2.BaselineRecord(
        platform=xloop_item_pb2.XLoopRequest.PLATFORM_GPU, accelerator="cpu"
    )
    config = record.configs.add(
        name="default",
        input_digest=first.execution_results[
            "default"
        ].reference_role_result.input_sha256,
        device_us=[5.0, 5.0],
    )
    config.baseline_vs_oracle.max_abs = 1e-6
    baseline = baseline_lib.LoadedBaseline(
        record,
        "s" * 64,
        {"default": os.path.join(task, "outputs_reference.npz")},
    )

    [honest, wrong] = xloop_lib.run_execution(
        [_item("honest"), _item("wrong", custom=_WRONG_ANSWER)],
        self._config(baselines={0: baseline, 1: baseline}),
    )

    custom = honest.execution_results["default"].custom_role_result
    compare = custom.golden_compare
    self.assertTrue(compare.outputs_match)
    self.assertTrue(compare.input_digest_match)
    self.assertEqual(compare.baseline_oracle_error.max_abs, 1e-6)
    cross = honest.execution_report.cross_platform
    self.assertEqual(
        cross.baseline_platform, xloop_item_pb2.XLoopRequest.PLATFORM_GPU
    )
    self.assertGreater(cross.ratio, 0)
    self.assertLessEqual(cross.ratio_ci_low, cross.ratio_ci_high)
    self.assertFalse(
        wrong.execution_results[
            "default"
        ].custom_role_result.golden_compare.outputs_match
    )

  def test_a_wrong_implementation_is_caught(self):
    [item] = xloop_lib.run_execution(
        [_item("wrong", custom=_WRONG_ANSWER)], self._config()
    )
    # It ran fine; it is just incorrect. Those are different failures.
    self.assertEqual(
        item.execution_report.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
    )
    self.assertFalse(item.execution_report.custom_outputs_match_reference)

  def test_a_kernel_that_raises_is_reported_not_propagated(self):
    [item] = xloop_lib.run_execution(
        [_item("broken", custom=_RAISES_ON_IMPORT)], self._config()
    )
    self.assertEqual(
        item.execution_report.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_ERROR,
    )
    message = item.execution_results["default"].error_message
    self.assertIn("kernel is broken", message)

  def test_a_missing_entry_point_names_the_contract(self):
    [item] = xloop_lib.run_execution(
        [_item("no_entry", custom=_NO_ENTRY_POINT)], self._config()
    )
    message = item.execution_results["default"].error_message
    self.assertIn("get_model_identifier", message)

  def test_every_config_is_executed(self):
    item = _item(
        "multi",
        configs={"small": _INPUTS, "also_small": _INPUTS},
    )
    [executed] = xloop_lib.run_execution([item], self._config())
    self.assertCountEqual(
        executed.execution_results.keys(), ["small", "also_small"]
    )

  def test_first_config_only_runs_one(self):
    item = _item("multi", configs={"b": _INPUTS, "a": _INPUTS})
    [executed] = xloop_lib.run_execution(
        [item], self._config(first_config_only=True)
    )
    # Sorted, so the choice is reproducible rather than dict-order dependent.
    self.assertEqual(list(executed.execution_results.keys()), ["a"])

  def test_auxiliary_modules_are_importable(self):
    item = _item("aux", configs={"default": _INPUTS_VIA_AUX})
    config = item.input_generation_configs["default"]
    config.auxiliary_modules.modules["xloop_test_aux.shapes"] = _AUX_SHAPES
    [executed] = xloop_lib.run_execution([item], self._config())
    self.assertEqual(
        executed.execution_report.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
    )

  def test_unsafe_item_and_config_names_stay_under_the_output_dir(self):
    item = _item("../../escape", configs={"../up": _INPUTS, "a/b": _INPUTS})
    [executed] = xloop_lib.run_execution([item], self._config())
    self.assertLen(executed.execution_results, 2)
    for result in executed.execution_results.values():
      self.assertEqual(
          result.execution_status,
          xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
          result.error_message,
      )
    # Everything was written below the output directory. Besides the item's
    # directory, the root holds only the run record.
    self.assertFalse(
        os.path.exists(os.path.join(os.path.dirname(self.output_dir), "up"))
    )
    entries = os.listdir(self.output_dir)
    [label_dir] = [
        e for e in entries if os.path.isdir(os.path.join(self.output_dir, e))
    ]
    self.assertCountEqual(entries, [label_dir, failure_record.RUN_RECORD_FILE])
    self.assertLen(os.listdir(os.path.join(self.output_dir, label_dir)), 2)

  def test_an_unsafe_auxiliary_module_name_fails_the_task(self):
    item = _item("aux_bad", configs={"default": _INPUTS})
    config = item.input_generation_configs["default"]
    config.auxiliary_modules.modules["../evil"] = "X = 1\n"
    [executed] = xloop_lib.run_execution([item], self._config())
    result = executed.execution_results["default"]
    self.assertNotEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    self.assertIn("not a dotted Python", result.error_message)

  def test_an_item_without_configs_is_skipped_not_fatal(self):
    empty = xloop_item_pb2.XLoopItem(name="empty", id="empty")
    empty.reference_code = _SUM_OF_SQUARES
    executed = xloop_lib.run_execution([empty, _item("good")], self._config())
    self.assertEmpty(executed[0].execution_results)
    # The runnable item still ran.
    self.assertNotEmpty(executed[1].execution_results)

  def test_inputs_do_not_change_between_roles(self):
    # Both roles must see identical inputs or the comparison is meaningless.
    # A wrong answer on identical inputs is detectable; on different inputs
    # even a correct kernel would appear to fail.
    [item] = xloop_lib.run_execution([_item("sum_sq")], self._config())
    self.assertTrue(item.execution_report.custom_outputs_match_reference)

  def test_results_are_written_to_disk(self):
    xloop_lib.run_execution([_item("sum_sq")], self._config())
    results_path = os.path.join(
        self.output_dir, "sum_sq", "default", "results.json"
    )
    self.assertTrue(os.path.exists(results_path))
    with open(results_path) as f:
      results = json.load(f)
    self.assertEqual(results["config_name"], "default")
    self.assertIn("num_blocks", results)
    self.assertEqual(results["num_blocks"], 2)

  def test_num_blocks_reaches_the_harness(self):
    xloop_lib.run_execution(
        [_item("sum_sq")], self._config(num_executions=3, num_blocks=3)
    )
    with open(
        os.path.join(self.output_dir, "sum_sq", "default", "results.json")
    ) as f:
      results = json.load(f)
    self.assertEqual(results["num_blocks"], 3)
    for role in ("reference", "custom"):
      self.assertEqual(results[f"{role}_block_sample_counts"], [1, 1, 1])

  def test_input_items_are_not_mutated(self):
    original = _item("sum_sq")
    snapshot = xloop_item_pb2.XLoopItem()
    snapshot.CopyFrom(original)
    xloop_lib.run_execution([original], self._config())
    self.assertEqual(original, snapshot)

  def test_without_xparity_ulp_no_ulp_report_is_written(self):
    [item] = xloop_lib.run_execution([_item("sum_sq")], self._config())
    results = _read_results(self.output_dir, "sum_sq")
    self.assertFalse(results["xparity_ulp"])
    self.assertNotIn("custom_outputs_ulp", results)
    self.assertFalse(
        item.execution_results["default"].custom_role_result.HasField(
            "outputs_ulp"
        )
    )
    self.assertFalse(item.execution_report.HasField("custom_outputs_max_ulp"))

  def test_xparity_ulp_reaches_the_harness_in_process(self):
    [item] = xloop_lib.run_execution(
        [_item("sum_sq")], self._config(xparity_ulp=True)
    )
    results = _read_results(self.output_dir, "sum_sq")
    self.assertTrue(results["xparity_ulp"])
    self.assertEqual(results["custom_outputs_ulp"]["status"], "ok")
    # The reference is the baseline, so it gets no report of its own.
    self.assertNotIn("reference_outputs_ulp", results)
    self.assertTrue(item.execution_report.HasField("custom_outputs_max_ulp"))

  def test_the_deprecated_xparity_name_gives_the_same_report(self):
    self.assertEqual(self._config(xparity=True), self._config(xparity_ulp=True))
    with self.assertRaisesRegex(ValueError, "disagree"):
      self._config(xparity=False, xparity_ulp=True)
    new_dir = os.path.join(self.output_dir, "new")
    old_dir = os.path.join(self.output_dir, "old")
    xloop_lib.run_execution(
        [_item("sum_sq")], self._config(output_dir=new_dir, xparity_ulp=True)
    )
    xloop_lib.run_execution(
        [_item("sum_sq")], self._config(output_dir=old_dir, xparity=True)
    )
    new = _read_results(new_dir, "sum_sq")
    old = _read_results(old_dir, "sum_sq")
    self.assertEqual(set(old), set(new))
    self.assertTrue(old["xparity_ulp"])
    self.assertEqual(old["custom_outputs_ulp"]["status"], "ok")

  def test_a_correct_bf16_kernel_is_within_a_few_ulps(self):
    item = _item("bf16", reference=_BF16_SQUARE, custom=_BF16_SQUARE_VIA_LOG)
    # 1 bfloat16 ULP is up to 0.8% relative error, which the default
    # tolerance rejects. The item states the tolerance it needs.
    config = item.input_generation_configs["default"]
    config.atol = 1e-3
    config.rtol = 2e-2
    [executed] = xloop_lib.run_execution([item], self._config(xparity_ulp=True))
    report = executed.execution_results[
        "default"
    ].custom_role_result.outputs_ulp
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)
    self.assertEqual(report.status, xloop_item_pb2.UlpReport.STATUS_OK)
    self.assertEqual(report.dtype, "bfloat16")
    self.assertLessEqual(report.max_ulp, 2)
    self.assertTrue(report.within_contract)
    self.assertEqual(report.nan_count, 0)

  def test_a_dropped_tail_tile_is_far_over_the_contract(self):
    item = _item(
        "tail", reference=_BF16_SQUARE, custom=_BF16_SQUARE_DROPS_THE_TAIL
    )
    [executed] = xloop_lib.run_execution([item], self._config(xparity_ulp=True))
    report = executed.execution_results[
        "default"
    ].custom_role_result.outputs_ulp
    # `correct` still comes from the tolerance check, not from the report.
    self.assertFalse(executed.execution_report.custom_outputs_match_reference)
    self.assertGreater(report.max_ulp, 1000)
    self.assertFalse(report.within_contract)
    self.assertGreaterEqual(report.worst_index[0], 16)
    self.assertEqual(report.worst_output_value, 0.0)

  def test_nan_and_inf_outputs_are_reported(self):
    item = _item(
        "nonfinite",
        reference=_BF16_SQUARE,
        custom=_BF16_SQUARE_WITH_NAN_AND_INF,
    )
    [executed] = xloop_lib.run_execution([item], self._config(xparity_ulp=True))
    report = executed.execution_results[
        "default"
    ].custom_role_result.outputs_ulp
    self.assertFalse(executed.execution_report.custom_outputs_match_reference)
    self.assertGreaterEqual(report.nan_count, 1)
    self.assertGreaterEqual(report.inf_count, 1)
    self.assertEqual(report.reference_nan_count, 0)
    self.assertGreaterEqual(report.non_finite_mismatch_count, 2)

  def _gain_error_item(self) -> xloop_item_pb2.XLoopItem:
    item = _item("gain", custom=_SUM_OF_SQUARES_WITH_GAIN_ERROR)
    item.input_generation_configs["default"].rtol = 0.05
    return item

  def test_the_sqnr_report_is_off_by_default(self):
    [item] = xloop_lib.run_execution([_item("sum_sq")], self._config())
    results = _read_results(self.output_dir, "sum_sq")
    self.assertFalse(results["xparity_sqnr"])
    self.assertNotIn("custom_outputs_sqnr", results)
    self.assertNotIn("custom_outputs_sqnr_status", results)
    custom = item.execution_results["default"].custom_role_result
    self.assertFalse(custom.HasField("outputs_sqnr"))
    self.assertFalse(custom.HasField("outputs_sqnr_status"))

  def test_a_report_only_sqnr_failure_keeps_the_verdict(self):
    [item] = xloop_lib.run_execution(
        [self._gain_error_item()],
        self._config(sqnr=sqnr_report_lib.SqnrOptions(report=True)),
    )
    report = item.execution_results["default"].custom_role_result.outputs_sqnr
    self.assertTrue(item.execution_report.custom_outputs_match_reference)
    self.assertFalse(report.passed)
    self.assertFalse(report.enforced)
    self.assertEqual(report.min_db, "auto")
    self.assertEqual(report.floor_source, "default")
    self.assertEqual(report.threshold_db, 45.0)
    self.assertLess(report.sqnr_db, 45.0)
    self.assertFalse(item.execution_report.custom_outputs_sqnr_passed)

  def test_an_enforced_sqnr_failure_is_a_mismatch(self):
    [item] = xloop_lib.run_execution(
        [self._gain_error_item()],
        self._config(
            sqnr=sqnr_report_lib.SqnrOptions(
                report=True, enforce=True, floor_source="flag"
            )
        ),
    )
    results = _read_results(self.output_dir, "gain")
    report = item.execution_results["default"].custom_role_result.outputs_sqnr
    self.assertFalse(item.execution_report.custom_outputs_match_reference)
    self.assertTrue(results["sqnr_enforce"])
    self.assertIn(
        "SQNR check failed", " ".join(results["custom_mismatch_reasons"])
    )
    self.assertTrue(report.enforced)
    self.assertFalse(report.HasField("budget_bytes"))
    self.assertEqual(report.floor_source, "flag")

  def test_all_three_checks_pass_a_correct_kernel(self):
    [item] = xloop_lib.run_execution(
        [_item("sum_sq")],
        self._config(
            xparity_ulp=True,
            sqnr=sqnr_report_lib.SqnrOptions(report=True, enforce=True),
        ),
    )
    custom = item.execution_results["default"].custom_role_result
    self.assertTrue(item.execution_report.custom_outputs_match_reference)
    self.assertEqual(
        custom.outputs_ulp.status, xloop_item_pb2.UlpReport.STATUS_OK
    )
    self.assertTrue(custom.outputs_sqnr.passed)
    self.assertTrue(item.execution_report.custom_outputs_sqnr_passed)

  def test_xparity_ulp_does_not_change_the_verdict(self):
    off = xloop_lib.run_execution(
        [_item("wrong", custom=_WRONG_ANSWER)],
        self._config(output_dir=os.path.join(self.output_dir, "off")),
    )
    on = xloop_lib.run_execution(
        [_item("wrong", custom=_WRONG_ANSWER)],
        self._config(
            output_dir=os.path.join(self.output_dir, "on"), xparity_ulp=True
        ),
    )
    self.assertEqual(
        off[0].execution_report.custom_outputs_match_reference,
        on[0].execution_report.custom_outputs_match_reference,
    )
    self.assertEqual(
        off[0].execution_report.execution_status,
        on[0].execution_report.execution_status,
    )


def _worker_binary() -> str | None:
  """Locates the worker binary in runfiles, if this environment has one.

  The worker is a data dependency of this test, so it sits beside this file in
  the runfiles tree whatever the workspace is called.

  Returns:
    The path to the worker binary, or None if it is not present.
  """
  candidate = os.path.join(os.path.dirname(__file__), "xloop_worker")
  return candidate if os.path.exists(candidate) else None


class SubprocessAndBrokerTest(absltest.TestCase):
  """Exercises the production path: real worker processes holding leases.

  The in-process tests bypass process spawning, device pinning and lease
  arbitration, which is most of what the orchestrator does.
  """

  def setUp(self):
    super().setUp()
    worker = _worker_binary()
    if worker is None:
      self.skipTest("worker binary not present in runfiles")
    self.output_dir = self.create_tempdir().full_path
    # No accelerators on a test machine; the broker takes a synthetic count so
    # the lease arbitration still runs for real.
    self.enter_context(
        absltest.mock.patch.dict(
            os.environ,
            {"XLOOP_NUM_CHIPS": "2", "XLOOP_WORKER_CMD": worker},
        )
    )

  def _config(self, **overrides) -> xloop_lib.XLoopConfig:
    kwargs = dict(
        output_dir=self.output_dir,
        num_warmups=1,
        num_executions=2,
        run_optimized_code=False,
        in_process=False,
        use_chip_broker=True,
    )
    kwargs.update(overrides)
    return xloop_lib.XLoopConfig(**kwargs)

  def test_a_worker_subprocess_produces_results(self):
    [item] = xloop_lib.run_execution([_item("sum_sq")], self._config())
    self.assertEqual(
        item.execution_report.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        item.execution_results["default"].error_message,
    )
    self.assertTrue(item.execution_report.custom_outputs_match_reference)

  def test_more_tasks_than_chips_still_all_complete(self):
    items = [_item(f"item_{i}") for i in range(4)]
    executed = xloop_lib.run_execution(items, self._config())
    for item in executed:
      result = item.execution_results["default"]
      self.assertEqual(
          item.execution_report.execution_status,
          xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
          result.error_message,
      )
      # Each result names the chip it ran on, one of the two on the host.
      [chip] = result.leased_chips
      self.assertIn(chip, ("synthetic:0", "synthetic:1"))
      # Synthetic chips have no device node.
      self.assertEmpty(result.leased_device_paths)

  def test_a_failing_worker_reports_its_stderr(self):
    [item] = xloop_lib.run_execution(
        [_item("broken", custom=_RAISES_ON_IMPORT)], self._config()
    )
    self.assertEqual(
        item.execution_report.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_ERROR,
    )
    # The message must name the kernel's own failure, not just an exit code.
    self.assertIn(
        "kernel is broken", item.execution_results["default"].error_message
    )

  def test_num_blocks_reaches_the_worker_process(self):
    output_dir = os.path.join(self.output_dir, "blocks")
    xloop_lib.run_execution(
        [_item("sum_sq")],
        self._config(output_dir=output_dir, num_executions=3, num_blocks=3),
    )
    with open(
        os.path.join(output_dir, "sum_sq", "default", "results.json")
    ) as f:
      results = json.load(f)
    self.assertEqual(results["num_blocks"], 3)
    self.assertEqual(results["custom_block_sample_counts"], [1, 1, 1])

  def test_an_in_process_run_leases_and_pins_a_chip(self):
    # In-process runs go through the broker too. The lease variables are set
    # in this process, so they are restored after the test.
    self.enter_context(mock.patch.dict(os.environ))
    [item] = xloop_lib.run_execution(
        [_item("in_process")], self._config(in_process=True)
    )
    result = item.execution_results["default"]
    self.assertEqual(
        item.execution_report.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    [chip] = result.leased_chips
    self.assertIn(chip, ("synthetic:0", "synthetic:1"))

  def test_leases_are_released_after_the_run(self):
    xloop_lib.run_execution([_item("sum_sq")], self._config())
    payload = xloop_cli.xloop_chips()
    self.assertEmpty(payload["leased_chip_indices"])

  def test_a_relative_output_dir_resolves_against_the_callers_cwd(self):
    # Each child runs in its own work directory. A relative output_dir must
    # still name the directory under the caller's cwd.
    cwd = os.getcwd()
    self.addCleanup(os.chdir, cwd)
    os.chdir(self.output_dir)
    [item] = xloop_lib.run_execution(
        [_item("sum_sq")], self._config(output_dir="relative_out")
    )
    self.assertEqual(
        item.execution_report.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        item.execution_results["default"].error_message,
    )
    self.assertTrue(item.execution_report.custom_outputs_match_reference)
    # The results land under the caller's cwd, not a child's work directory.
    results = _read_results(
        os.path.join(self.output_dir, "relative_out"), "sum_sq"
    )
    self.assertIn("num_blocks", results)

  def test_an_enforced_sqnr_report_reaches_the_worker_process(self):
    output_dir = os.path.join(self.output_dir, "sqnr")
    item = _item("gain", custom=_SUM_OF_SQUARES_WITH_GAIN_ERROR)
    item.input_generation_configs["default"].rtol = 0.05
    [executed] = xloop_lib.run_execution(
        [item],
        self._config(
            output_dir=output_dir,
            sqnr=sqnr_report_lib.SqnrOptions(report=True, enforce=True),
        ),
    )
    results = _read_results(output_dir, "gain")
    self.assertTrue(results["sqnr_enforce"])
    self.assertFalse(results["custom_outputs_sqnr"]["passed"])
    self.assertFalse(executed.execution_report.custom_outputs_match_reference)

  def test_xparity_ulp_reaches_the_worker_process(self):
    output_dir = os.path.join(self.output_dir, "xparity_ulp")
    [item] = xloop_lib.run_execution(
        [_item("sum_sq")], self._config(output_dir=output_dir, xparity_ulp=True)
    )
    results = _read_results(output_dir, "sum_sq")
    self.assertTrue(results["xparity_ulp"])
    self.assertEqual(results["custom_outputs_ulp"]["status"], "ok")
    self.assertTrue(item.execution_report.HasField("custom_outputs_max_ulp"))

  def test_a_busy_host_reports_busy_not_an_error(self):
    # Another process holds every chip on the host.
    holder = chip_broker.ChipBroker()
    with holder.lease(timeout_sec=1.0), holder.lease(timeout_sec=1.0):
      outcome = xloop_lib.run_execution_with_outcome(
          [_item("sum_sq")],
          self._config(max_local_workers=1, lease_timeout_sec=0.0),
      )
    [item] = outcome.items
    result = item.execution_results["default"]
    self.assertEqual(result.execution_status, xloop_item_pb2.CodeStatus.BUSY)
    self.assertEmpty(result.leased_chips)
    [busy] = outcome.busy
    self.assertEqual(busy["config"], "default")
    self.assertEqual(busy["capacity"], 2)
    self.assertGreaterEqual(busy["queue_position"], 1)

  def test_a_capped_run_uses_a_chip_another_run_left_free(self):
    # Regression: a cap of one worker used to mean "chip 0 only", so several
    # capped runs on one host all queued on chip 0.
    peer = chip_broker.ChipBroker()
    with peer.lease(timeout_sec=1.0) as held:
      self.assertEqual(held.resource_id, "synthetic:0")
      for overrides in ({"max_local_workers": 1}, {"tpu_topology": "1x1"}):
        with self.subTest(**overrides):
          [item] = xloop_lib.run_execution(
              [_item("sum_sq")],
              self._config(lease_timeout_sec=0.0, **overrides),
          )
          result = item.execution_results["default"]
          self.assertEqual(
              result.execution_status,
              xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
              result.error_message,
          )
          self.assertEqual(list(result.leased_chips), ["synthetic:1"])


class CliTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path
    self.item_path = os.path.join(self.output_dir, "in.json")
    input_utils.save_output_items([_item("sum_sq")], self.item_path)

  def _run(self, **overrides):
    kwargs = dict(
        item_path=self.item_path,
        output_dir=os.path.join(self.output_dir, "out"),
        num_warmups=1,
        num_executions=2,
        roles="reference,custom",
        in_process=True,
        use_chip_broker=False,
    )
    kwargs.update(overrides)
    return xloop_cli.xloop_run(**kwargs)

  def test_run_returns_a_summary_and_writes_items(self):
    payload = self._run()
    self.assertEqual(payload["status"], "OK")
    self.assertEmpty(payload["busy"])
    self.assertIn("sum_sq", payload["summary"])
    self.assertNotIn("max ULP", payload["summary"])
    self.assertTrue(os.path.exists(payload["output_items_path"]))
    [record] = payload["items"]
    self.assertEqual(record["status"], "EXECUTE_SUCCESS")
    self.assertTrue(record["custom_outputs_match_reference"])
    self.assertEmpty(record["outputs_max_ulp"])
    self.assertIn(record["verdict"], ("faster", "slower", "no change"))
    # The SQNR report is off by default.
    self.assertEmpty(record["outputs_sqnr_status"])
    self.assertEmpty(record["outputs_min_sqnr_db"])
    self.assertEmpty(record["outputs_sqnr_passed"])
    # A CPU run has no device trace, so the map may be empty.
    self.assertIsInstance(
        record["reference_trace_matched_execution_times"], dict
    )
    # The item has no optimized code, so nothing checked it.
    self.assertIsNone(record["optimized_outputs_match_reference"])

  def test_run_passes_xparity_ulp(self):
    payload = self._run(xparity_ulp=True)
    self.assertIn("max ULP", payload["summary"])
    [record] = payload["items"]
    self.assertIn("custom", record["outputs_max_ulp"])
    reread = xloop_cli.xloop_summarize(payload["output_items_path"])
    self.assertEqual(reread["summary"], payload["summary"])

  def test_run_reports_a_busy_host_as_structured_json(self):
    worker = _worker_binary()
    if worker is None:
      self.skipTest("worker binary not present in runfiles")
    self.enter_context(
        mock.patch.dict(
            os.environ, {"XLOOP_NUM_CHIPS": "1", "XLOOP_WORKER_CMD": worker}
        )
    )
    holder = chip_broker.ChipBroker(num_chips=1)
    with holder.lease(timeout_sec=1.0):
      payload = self._run(
          in_process=False, use_chip_broker=True, lease_timeout_sec=0.0
      )
    self.assertEqual(payload["status"], "BUSY")
    [busy] = payload["busy"]
    self.assertEqual(busy["config"], "default")
    self.assertGreaterEqual(busy["queue_position"], 1)
    self.assertEqual(busy["timeout_sec"], 0.0)
    [record] = payload["items"]
    self.assertEqual(record["status"], "BUSY")
    # The payload is what `xloop run` prints, so it must be valid JSON.
    self.assertEqual(json.loads(json.dumps(payload)), payload)

  def test_an_unknown_role_is_rejected_before_any_work(self):
    with self.assertRaises(ValueError):
      self._run(roles="reference,typo")

  def test_detailed_summary_adds_detail(self):
    self.assertNotIn("detail", self._run())
    self.assertIn("detail", self._run(detailed_summary=True))

  def test_per_sample_times_are_measured_individually(self):
    # Regression: the harness used to report only an aggregate `active_sec`,
    # and the reader divided it evenly across samples. Every sample therefore
    # carried an identical time, the summarizer's interquartile spread was
    # exactly zero, and its faster/slower threshold silently collapsed to the
    # 2% floor on every run ever executed -- so any ratio outside 2% became a
    # confident verdict, including ones produced by transient interference.
    items = input_utils.load_input_items(self._run()["output_items_path"])
    result = items[0].execution_results["default"]
    self.assertGreater(len(result.sample_execution_results), 1)
    times = [
        s.reference_execution_time for s in result.sample_execution_results
    ]
    self.assertTrue(all(t > 0 for t in times), times)
    self.assertGreater(
        len(set(times)), 1, f"per-sample times are all identical: {times}"
    )

  def test_the_noise_threshold_responds_to_real_spread(self):
    # Pins the gate as live end to end: a genuinely noisy arm must widen the
    # threshold above its floor. Asserting on compute_speedup_epsilon directly
    # would pass even with the aggregate-only plumbing that caused the bug.
    steady = [1.0] * 8
    noisy = [1.0, 1.9, 0.6, 1.7, 0.7, 1.8, 0.65, 1.85]
    self.assertEqual(
        summarize_results_lib.compute_speedup_epsilon(steady, steady),
        summarize_results_lib.MIN_SPEEDUP_EPSILON,
    )
    self.assertGreater(
        summarize_results_lib.compute_speedup_epsilon(steady, noisy),
        summarize_results_lib.MIN_SPEEDUP_EPSILON,
    )

  def test_run_passes_num_blocks(self):
    self._run(num_executions=3, num_blocks=3)
    with open(
        os.path.join(
            self.output_dir, "out", "sum_sq", "default", "results.json"
        )
    ) as f:
      results = json.load(f)
    self.assertEqual(results["reference_block_sample_counts"], [1, 1, 1])

  def test_run_reports_trace_dirs_that_exist(self):
    # Regression: this was keyed off a proto field nothing ever writes, so it
    # came back empty on real hardware even though the traces were on disk.
    # An empty mapping breaks the whole hand-off to the xprof analyses.
    [record] = self._run()["items"]
    trace_dirs = record["trace_dirs"]
    self.assertNotEmpty(trace_dirs)
    for key, path in trace_dirs.items():
      self.assertIn("/", key)
      self.assertTrue(os.path.isdir(path), f"{key} -> {path}")

  def test_summarize_reports_the_same_trace_dirs_as_run(self):
    payload = self._run()
    reread = xloop_cli.xloop_summarize(payload["output_items_path"])
    self.assertEqual(
        reread["items"][0]["trace_dirs"], payload["items"][0]["trace_dirs"]
    )

  def test_summarize_reproduces_the_run_summary(self):
    payload = self._run()
    reread = xloop_cli.xloop_summarize(payload["output_items_path"])
    self.assertEqual(reread["summary"], payload["summary"])

  def test_main_prints_json(self):
    stdout = io.StringIO()
    with mock.patch.object(sys, "stdout", stdout):
      xloop_cli.main(["xloop", "chips"])
    payload = json.loads(stdout.getvalue())
    self.assertEqual(payload, xloop_cli.xloop_chips())
    self.assertIn("num_chips", payload)

  def test_main_keeps_subcommand_flags(self):
    stdout = io.StringIO()
    with mock.patch.object(sys, "stdout", stdout):
      xloop_cli.main([
          "xloop",
          "summarize",
          self._run()["output_items_path"],
          "--detailed_summary",
      ])
    payload = json.loads(stdout.getvalue())
    self.assertIn("detail", payload)
    self.assertEqual(payload["items"][0]["name"], "sum_sq")

  def _roles_through_fire(self, roles_flag: str) -> tuple[bool, bool, bool]:
    """Runs `xloop run` through Fire and returns the roles the engine got."""
    with mock.patch.object(
        xloop_lib,
        "run_execution_with_outcome",
        autospec=True,
        return_value=xloop_lib.RunOutcome(items=[], busy=[]),
    ) as run, mock.patch.object(sys, "stdout", io.StringIO()):
      xloop_cli.main([
          "xloop",
          "run",
          self.item_path,
          os.path.join(self.output_dir, "out"),
          roles_flag,
      ])
    config = run.call_args.args[1]
    return (
        config.run_reference_code,
        config.run_custom_code,
        config.run_optimized_code,
    )

  def test_main_accepts_an_unquoted_comma_list_of_roles(self):
    # Regression: Fire parses an unquoted `a,b` as a tuple, and the documented
    # `--roles=reference,custom` crashed on `tuple.split`.
    self.assertEqual(
        self._roles_through_fire("--roles=reference,custom"),
        (True, True, False),
    )

  def test_main_accepts_a_quoted_comma_list_of_roles(self):
    self.assertEqual(
        self._roles_through_fire("--roles='reference,custom'"),
        (True, True, False),
    )
    self.assertEqual(
        self._roles_through_fire('--roles="reference,optimized"'),
        (True, False, True),
    )

  def test_main_accepts_a_single_role(self):
    self.assertEqual(
        self._roles_through_fire("--roles=custom"), (False, True, False)
    )

  def test_run_accepts_roles_as_a_sequence(self):
    run = self.enter_context(
        mock.patch.object(
            xloop_lib,
            "run_execution_with_outcome",
            autospec=True,
            return_value=xloop_lib.RunOutcome(items=[], busy=[]),
        )
    )
    self._run(roles=("reference", "custom"))
    self._run(roles=["custom", " "])
    first, second = [c.args[1] for c in run.call_args_list]
    self.assertTrue(first.run_reference_code and first.run_custom_code)
    self.assertFalse(first.run_optimized_code)
    self.assertFalse(second.run_reference_code or second.run_optimized_code)
    self.assertTrue(second.run_custom_code)

  def test_chips_reports_a_count_without_initializing_jax(self):
    payload = xloop_cli.xloop_chips()
    self.assertIn("num_chips", payload)
    self.assertIn("lease_dir", payload)
    self.assertGreaterEqual(payload["available"], 0)


def _successful_outcome(task: Any, results: dict[str, Any], roles: Any) -> Any:
  """Stands in for `xloop_lib._outcome_from_results` on any results."""
  del results, roles  # Unused.
  return xloop_lib._Outcome(
      task,
      xloop_item_pb2.ExecutionResult(
          execution_status=xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
      ),
  )


def _trace_timed_outcome(task: Any, results: dict[str, Any], roles: Any) -> Any:
  """Stands in for `xloop_lib._outcome_from_results`: 5 us custom samples."""
  del results, roles  # Unused.
  result = xloop_item_pb2.ExecutionResult(
      execution_status=xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
  )
  for role_result in (result.reference_role_result, result.custom_role_result):
    role_result.timing_source = xloop_item_pb2.RoleResult.TIMING_SOURCE_TRACE
  for _ in range(3):
    result.sample_execution_results.add(
        reference_execution_time=10.0, custom_execution_time=5.0
    )
  return xloop_lib._Outcome(task, result)


class AdaptiveSamplesTest(absltest.TestCase):
  """Rounds of paired samples under a scoring policy's sample bounds."""

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path
    self.rounds: list[tuple[str, int]] = []
    self.enter_context(
        mock.patch.object(failure_record, "write_run_record", autospec=True)
    )
    # Speedups of 2x with +/-40% alternating noise: wide intervals.
    self.noise = 0.4
    self.fail_round = -1
    self.wall_clock_round = -1
    self.invalid_round = -1
    # Fields merged into the custom role's result of a round, by round index.
    self.custom_fields: dict[int, xloop_item_pb2.RoleResult] = {}
    # The error message of a round that succeeds, by round index.
    self.round_errors: dict[int, str] = {}
    self.enter_context(
        mock.patch.object(
            xloop_lib,
            "_run_task_round",
            autospec=True,
            side_effect=self._fake_round,
        )
    )

  def _fake_round(self, task, config, lease_env, session=None):
    del lease_env, session
    index = len(self.rounds)
    self.rounds.append((task.output_dir, config.num_executions))
    return xloop_lib._Outcome(
        task, self._round_result(index, config.num_executions)
    )

  def _round_result(self, index, num_executions):
    status = xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    timing_source = xloop_item_pb2.RoleResult.TIMING_SOURCE_TRACE
    if index == self.fail_round:
      status = xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    if index == self.wall_clock_round:
      timing_source = xloop_item_pb2.RoleResult.TIMING_SOURCE_WALL_CLOCK
    if index == self.invalid_round:
      timing_source = xloop_item_pb2.RoleResult.TIMING_SOURCE_INVALID
    result = xloop_item_pb2.ExecutionResult(execution_status=status)
    if index == self.fail_round:
      result.error_message = "custom block 0: boom"
    if index in self.round_errors:
      result.error_message = self.round_errors[index]
    result.reference_role_result.timing_source = timing_source
    result.custom_role_result.timing_source = timing_source
    if index in self.custom_fields:
      result.custom_role_result.MergeFrom(self.custom_fields[index])
    for i in range(num_executions):
      factor = 1 + self.noise * (1 if i % 2 else -1)
      result.sample_execution_results.add(
          reference_execution_time=20.0 * factor, custom_execution_time=10.0
      )
    return result

  def _run(self, plan) -> xloop_item_pb2.ExecutionResult:
    config = xloop_lib.XLoopConfig(
        output_dir=self.output_dir,
        num_executions=plan.min_pairs if plan else 10,
        run_optimized_code=False,
        use_chip_broker=False,
        sample_plan=plan,
    )
    [item] = xloop_lib.run_execution([_item("sum_sq")], config)
    return item.execution_results["default"]

  def test_no_plan_runs_one_round(self):
    result = self._run(None)
    self.assertLen(self.rounds, 1)
    self.assertLen(result.sample_execution_results, 10)

  def test_a_narrow_interval_stops_after_the_first_round(self):
    self.noise = 0.0
    plan = kernel_result_lib.SamplePlan(10, 50, 2, None)
    result = self._run(plan)
    self.assertLen(self.rounds, 1)
    self.assertLen(result.sample_execution_results, 10)
    self.assertIn(
        "adaptive samples: 1 round(s), 10 pairs",
        result.custom_role_result.timing_notes[-1],
    )

  def test_a_wide_interval_adds_rounds_up_to_max_pairs(self):
    plan = kernel_result_lib.SamplePlan(10, 35, 2, 0.01)
    result = self._run(plan)
    self.assertEqual([n for _, n in self.rounds], [10, 10, 10, 5])
    self.assertEqual(
        [os.path.basename(d) for d, _ in self.rounds[1:]],
        ["round_1", "round_2", "round_3"],
    )
    self.assertLen(result.sample_execution_results, 35)
    self.assertEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )

  def test_a_wide_target_accepts_the_noise(self):
    plan = kernel_result_lib.SamplePlan(10, 100, 2, 2.0)
    self._run(plan)
    self.assertLen(self.rounds, 1)

  def test_a_failed_round_fails_the_config(self):
    self.fail_round = 1
    plan = kernel_result_lib.SamplePlan(10, 100, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    self.assertEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    )
    self.assertIn("custom block 0: boom", result.error_message)
    # The prefix names the round by its directory.
    self.assertEqual(os.path.basename(self.rounds[1][0]), "round_1")
    self.assertTrue(
        result.error_message.startswith("round 1: "), result.error_message
    )
    # The failed round's samples are not mixed into the first round's.
    self.assertLen(result.sample_execution_results, 10)

  def test_a_round_with_another_timing_source_adds_no_samples(self):
    self.wall_clock_round = 1
    plan = kernel_result_lib.SamplePlan(10, 100, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    self.assertLen(result.sample_execution_results, 10)
    self.assertEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    self.assertEqual(
        result.custom_role_result.timing_source,
        xloop_item_pb2.RoleResult.TIMING_SOURCE_TRACE,
    )
    self.assertTrue(
        any(
            "round 1 changed the timing source" in note
            for note in result.custom_role_result.timing_notes
        )
    )

  def test_a_round_with_invalid_timing_invalidates_the_config(self):
    self.invalid_round = 1
    plan = kernel_result_lib.SamplePlan(10, 100, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    self.assertLen(result.sample_execution_results, 10)
    for role_result in (
        result.reference_role_result,
        result.custom_role_result,
    ):
      self.assertEqual(
          role_result.timing_source,
          xloop_item_pb2.RoleResult.TIMING_SOURCE_INVALID,
      )
      self.assertTrue(
          any(
              "round 1 changed the timing source" in note
              for note in role_result.timing_notes
          )
      )

  def test_a_single_round_result_is_the_first_round_byte_for_byte(self):
    self.noise = 0.0
    self.custom_fields[0] = _gate_fields(
        max_ulp=3, oracle_error=0.5, cores=["0"], notes=["n"]
    )
    plan = kernel_result_lib.SamplePlan(10, 50, 2, None)
    result = self._run(plan)
    self.assertLen(self.rounds, 1)
    # The only change to a run of one round is the summary note.
    for role_result in (
        result.reference_role_result,
        result.custom_role_result,
    ):
      self.assertStartsWith(
          role_result.timing_notes.pop(), "adaptive samples: 1 round(s)"
      )
    self.assertEqual(
        result.SerializeToString(deterministic=True),
        self._round_result(0, 10).SerializeToString(deterministic=True),
    )

  def test_a_later_round_with_a_larger_ulp_error_is_kept(self):
    self.custom_fields[0] = _gate_fields(max_ulp=1)
    self.custom_fields[1] = _gate_fields(max_ulp=50)
    plan = kernel_result_lib.SamplePlan(10, 20, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    self.assertLen(result.sample_execution_results, 20)
    ulp = result.custom_role_result.outputs_ulp
    # `gates.max_ulp` reads this: the round_1/ error must not be dropped.
    self.assertEqual(ulp.max_ulp, 50)
    self.assertEqual(ulp.status, xloop_item_pb2.UlpReport.STATUS_OK)

  def test_a_later_round_with_an_incomplete_ulp_report_is_kept(self):
    self.custom_fields[0] = _gate_fields(max_ulp=3)
    self.custom_fields[1] = _gate_fields(
        max_ulp=1, ulp_status=xloop_item_pb2.UlpReport.STATUS_PARTIAL
    )
    plan = kernel_result_lib.SamplePlan(10, 20, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    ulp = result.custom_role_result.outputs_ulp
    # `gates.require_ulp_report` reads the status, `gates.max_ulp` the max.
    self.assertEqual(ulp.status, xloop_item_pb2.UlpReport.STATUS_PARTIAL)
    self.assertEqual(ulp.max_ulp, 3)

  def test_an_enforced_ulp_report_fails_when_any_round_failed(self):
    for first, later, passed in (
        ((3, True), (50, False), False),
        ((50, False), (3, True), False),
        ((3, True), (50, True), True),
    ):
      with self.subTest(first=first, later=later):
        merged, other = (
            xloop_item_pb2.RoleResult(
                outputs_ulp=xloop_item_pb2.UlpReport(
                    max_ulp=max_ulp,
                    enforced=True,
                    passed=round_passed,
                    status=xloop_item_pb2.UlpReport.STATUS_OK,
                )
            )
            for max_ulp, round_passed in (first, later)
        )
        xloop_lib._merge_ulp_report(merged, other)
        self.assertIs(merged.outputs_ulp.passed, passed)
        self.assertEqual(merged.outputs_ulp.max_ulp, 50)

  def test_a_later_round_with_a_worse_oracle_and_golden_result_is_kept(self):
    self.custom_fields[0] = _gate_fields(oracle_error=0.01, golden_match=True)
    self.custom_fields[1] = _gate_fields(oracle_error=5.0, golden_match=False)
    plan = kernel_result_lib.SamplePlan(10, 20, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    custom = result.custom_role_result
    # `gates.golden_error_ratio` and `golden_mismatch` read these.
    self.assertEqual(custom.oracle_error.max_abs, 5.0)
    self.assertFalse(custom.golden_compare.outputs_match)

  def test_a_later_round_adds_its_tensor_cores_and_timing_notes(self):
    self.custom_fields[0] = _gate_fields(cores=["0"], notes=["a"])
    self.custom_fields[1] = _gate_fields(
        cores=["1"], notes=["a", "timing_suspect: x"]
    )
    plan = kernel_result_lib.SamplePlan(10, 20, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    custom = result.custom_role_result
    # `gates.single_core` reads the cores, `timing_trusted` the notes.
    self.assertEqual(list(custom.active_tensor_cores), ["0", "1"])
    self.assertEqual(list(custom.timing_notes[:2]), ["a", "timing_suspect: x"])

  def test_a_first_round_without_tensor_cores_keeps_none(self):
    # No cores fails `single_core` on a chip with several TensorCores, and
    # one core would pass, so the empty list stays.
    self.custom_fields[1] = _gate_fields(cores=["1"])
    plan = kernel_result_lib.SamplePlan(10, 20, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    self.assertEmpty(result.custom_role_result.active_tensor_cores)

  def test_a_round_with_invalid_timing_keeps_its_error_and_notes(self):
    self.invalid_round = 1
    self.round_errors[1] = "TIMEOUT: custom block 2 took too long"
    self.custom_fields[1] = _gate_fields(notes=["trace: no device events"])
    plan = kernel_result_lib.SamplePlan(10, 100, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    self.assertEqual(
        result.error_message, "round 1: TIMEOUT: custom block 2 took too long"
    )
    self.assertIn(
        "trace: no device events", result.custom_role_result.timing_notes
    )

  def test_a_later_round_without_a_ulp_report_makes_it_incomplete(self):
    self.custom_fields[0] = _gate_fields(max_ulp=3)
    plan = kernel_result_lib.SamplePlan(10, 20, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    ulp = result.custom_role_result.outputs_ulp
    # `gates.require_ulp_report` fails, and `gates.max_ulp` still reads 3.
    self.assertEqual(ulp.status, xloop_item_pb2.UlpReport.STATUS_NOT_MEASURED)
    self.assertEqual(ulp.max_ulp, 3)

  def test_a_later_round_without_an_sqnr_report_fails_the_first_report(self):
    self.custom_fields[0] = xloop_item_pb2.RoleResult(
        outputs_sqnr=xloop_item_pb2.SqnrReport(
            status=xloop_item_pb2.SqnrReport.STATUS_OK, passed=True
        )
    )
    plan = kernel_result_lib.SamplePlan(10, 20, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    # `gates.min_sqnr_db` needs a STATUS_OK report.
    self.assertEqual(
        result.custom_role_result.outputs_sqnr.status,
        xloop_item_pb2.SqnrReport.STATUS_ERROR,
    )

  def test_the_merged_sqnr_is_the_strictest_for_the_relative_gate(self):
    # Round 2 has the larger max_abs error for both roles, but round 1 has
    # the lower candidate SQNR and the higher reference SQNR. Each round
    # alone fails a 5 dB relative gate, so the merge must fail it too.
    def config_result(
        reference: tuple[float, float], custom: tuple[float, float]
    ) -> xloop_item_pb2.ExecutionResult:
      result = xloop_item_pb2.ExecutionResult()
      for role_result, (max_abs, sqnr_db) in (
          (result.reference_role_result, reference),
          (result.custom_role_result, custom),
      ):
        role_result.oracle_error.max_abs = max_abs
        role_result.oracle_error.sqnr_db = sqnr_db
      return result

    merged = config_result(reference=(0.01, 70.0), custom=(0.01, 40.0))
    later = config_result(reference=(0.02, 64.0), custom=(0.02, 50.0))

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    self.assertEqual(merged.reference_role_result.oracle_error.sqnr_db, 70.0)
    self.assertEqual(merged.custom_role_result.oracle_error.sqnr_db, 40.0)
    # The max_abs merge is as before: the larger error and its round.
    self.assertEqual(merged.reference_role_result.oracle_error.max_abs, 0.02)
    self.assertEqual(merged.custom_role_result.oracle_error.max_abs, 0.02)

  def _oracle_round(
      self, reference_db: float, custom_db: float
  ) -> xloop_item_pb2.ExecutionResult:
    """Returns one round's result with the two roles' SQNRs vs the oracle."""
    result = xloop_item_pb2.ExecutionResult()
    for role_result, sqnr_db in (
        (result.reference_role_result, reference_db),
        (result.custom_role_result, custom_db),
    ):
      role_result.oracle_error.max_abs = 0.01
      role_result.oracle_error.sqnr_db = sqnr_db
    return result

  def test_the_relative_gate_reads_the_worst_drop_of_one_round(self):
    # Each round makes its own inputs. Each round drops 0.3 dB, but the
    # reference's highest SQNR and the candidate's lowest come from
    # different rounds, 0.6 dB apart.
    merged = self._oracle_round(60.3, 60.0)
    later = self._oracle_round(60.0, 59.7)

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    self.assertEqual(merged.reference_role_result.oracle_error.sqnr_db, 60.3)
    self.assertEqual(merged.custom_role_result.oracle_error.sqnr_db, 60.0)
    self.assertEqual(summarize_results_lib.sqnr_drop_failure(merged, 0.5), "")

  def test_a_real_drop_in_one_round_still_fails_the_relative_gate(self):
    merged = self._oracle_round(60.3, 60.0)
    later = self._oracle_round(60.0, 59.2)

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    self.assertEqual(merged.reference_role_result.oracle_error.sqnr_db, 60.0)
    self.assertEqual(merged.custom_role_result.oracle_error.sqnr_db, 59.2)
    self.assertIn(
        "more than 0.5 dB below",
        summarize_results_lib.sqnr_drop_failure(merged, 0.5),
    )

  def test_an_exact_candidate_round_against_an_exact_reference_drops_nothing(
      self,
  ):
    # Round 1: both roles match the oracle exactly. Round 2 drops 0.3 dB.
    merged = xloop_item_pb2.ExecutionResult()
    merged.reference_role_result.oracle_error.max_abs = 0.0
    merged.custom_role_result.oracle_error.max_abs = 0.0
    later = self._oracle_round(60.0, 59.7)

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    self.assertEqual(merged.reference_role_result.oracle_error.sqnr_db, 60.0)
    self.assertEqual(merged.custom_role_result.oracle_error.sqnr_db, 59.7)
    self.assertEqual(summarize_results_lib.sqnr_drop_failure(merged, 0.5), "")

  def test_a_nan_sqnr_in_any_round_is_kept(self):
    merged = xloop_item_pb2.ExecutionResult()
    merged.custom_role_result.oracle_error.max_abs = 0.02
    merged.custom_role_result.oracle_error.sqnr_db = 40.0
    later = xloop_item_pb2.ExecutionResult()
    later.custom_role_result.oracle_error.max_abs = 0.01
    later.custom_role_result.oracle_error.sqnr_db = float("nan")

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    self.assertTrue(math.isnan(merged.custom_role_result.oracle_error.sqnr_db))

  def test_a_later_round_without_an_sqnr_keeps_the_first_sqnr(self):
    merged = xloop_item_pb2.ExecutionResult()
    merged.custom_role_result.oracle_error.max_abs = 0.01
    merged.custom_role_result.oracle_error.sqnr_db = 40.0
    later = xloop_item_pb2.ExecutionResult()
    later.custom_role_result.oracle_error.max_abs = 0.02

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    self.assertEqual(merged.custom_role_result.oracle_error.max_abs, 0.02)
    self.assertEqual(merged.custom_role_result.oracle_error.sqnr_db, 40.0)

  def test_an_exact_reference_round_first_keeps_the_highest_bar(self):
    # An exact match sets a zero `max_abs` and no SQNR: an infinite SQNR.
    merged = xloop_item_pb2.ExecutionResult()
    merged.reference_role_result.oracle_error.max_abs = 0.0
    later = xloop_item_pb2.ExecutionResult()
    later.reference_role_result.oracle_error.max_abs = 0.01
    later.reference_role_result.oracle_error.sqnr_db = 40.0

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    error = merged.reference_role_result.oracle_error
    self.assertEqual(error.max_abs, 0.01)
    self.assertEqual(error.sqnr_db, math.inf)

  def test_an_exact_reference_round_later_keeps_the_highest_bar(self):
    merged = xloop_item_pb2.ExecutionResult()
    merged.reference_role_result.oracle_error.max_abs = 0.01
    merged.reference_role_result.oracle_error.sqnr_db = 40.0
    later = xloop_item_pb2.ExecutionResult()
    later.reference_role_result.oracle_error.max_abs = 0.0

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    self.assertEqual(
        merged.reference_role_result.oracle_error.sqnr_db, math.inf
    )

  def test_an_exact_candidate_round_keeps_the_other_rounds_sqnr(self):
    merged = xloop_item_pb2.ExecutionResult()
    merged.custom_role_result.oracle_error.max_abs = 0.0
    later = xloop_item_pb2.ExecutionResult()
    later.custom_role_result.oracle_error.max_abs = 0.01
    later.custom_role_result.oracle_error.sqnr_db = 40.0

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    self.assertEqual(merged.custom_role_result.oracle_error.sqnr_db, 40.0)

  def test_both_exact_rounds_stay_an_exact_match(self):
    merged = xloop_item_pb2.ExecutionResult()
    merged.reference_role_result.oracle_error.max_abs = 0.0
    later = xloop_item_pb2.ExecutionResult()
    later.reference_role_result.oracle_error.max_abs = 0.0

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    error = merged.reference_role_result.oracle_error
    self.assertEqual(error.max_abs, 0.0)
    self.assertFalse(error.HasField("sqnr_db"))

  def test_a_minus_inf_reference_round_first_is_kept(self):
    merged = xloop_item_pb2.ExecutionResult()
    merged.reference_role_result.oracle_error.max_abs = math.inf
    merged.reference_role_result.oracle_error.sqnr_db = -math.inf
    later = xloop_item_pb2.ExecutionResult()
    later.reference_role_result.oracle_error.max_abs = 0.01
    later.reference_role_result.oracle_error.sqnr_db = 40.0

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    # Like a NaN, a broken reference round fails the relative SQNR gate.
    self.assertEqual(
        merged.reference_role_result.oracle_error.sqnr_db, -math.inf
    )

  def test_a_minus_inf_reference_round_later_is_kept(self):
    merged = xloop_item_pb2.ExecutionResult()
    merged.reference_role_result.oracle_error.max_abs = 0.01
    merged.reference_role_result.oracle_error.sqnr_db = 40.0
    later = xloop_item_pb2.ExecutionResult()
    later.reference_role_result.oracle_error.max_abs = math.inf
    later.reference_role_result.oracle_error.sqnr_db = -math.inf

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    self.assertEqual(
        merged.reference_role_result.oracle_error.sqnr_db, -math.inf
    )

  def _sqnr_summary(
      self,
      status: xloop_item_pb2.RoleResult.OutputsSqnrStatus,
      sqnr_db: float | None = None,
      passed: bool = True,
  ) -> xloop_item_pb2.ExecutionResult:
    """A result whose candidate has an SQNR report and its summary fields."""
    result = xloop_item_pb2.ExecutionResult()
    custom = result.custom_role_result
    custom.outputs_sqnr.status = xloop_item_pb2.SqnrReport.STATUS_OK
    custom.outputs_sqnr.passed = passed
    custom.outputs_sqnr_status = status
    if sqnr_db is not None:
      custom.outputs_sqnr_db = sqnr_db
    return result

  def test_a_later_lower_sqnr_lowers_the_summary(self):
    ok = xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_OK
    merged = self._sqnr_summary(ok, 50.0)

    xloop_lib._merge_round_gates(
        merged, self._sqnr_summary(ok, 45.0), merge_notes=False
    )

    self.assertEqual(merged.custom_role_result.outputs_sqnr_db, 45.0)

  def test_a_later_failed_round_sets_its_summary(self):
    ok = xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_OK
    merged = self._sqnr_summary(ok, 50.0)

    xloop_lib._merge_round_gates(
        merged, self._sqnr_summary(ok, 20.0, passed=False), merge_notes=False
    )

    custom = merged.custom_role_result
    self.assertFalse(custom.outputs_sqnr.passed)
    self.assertEqual(custom.outputs_sqnr_db, 20.0)

  def test_a_later_worse_status_is_kept(self):
    merged = self._sqnr_summary(
        xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_IDENTICAL
    )

    xloop_lib._merge_round_gates(
        merged,
        self._sqnr_summary(
            xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_OK, 60.0
        ),
        merge_notes=False,
    )

    custom = merged.custom_role_result
    self.assertEqual(
        custom.outputs_sqnr_status,
        xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_OK,
    )
    self.assertEqual(custom.outputs_sqnr_db, 60.0)

  def test_a_later_round_without_an_sqnr_report_sets_an_error_summary(self):
    merged = self._sqnr_summary(
        xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_OK, 50.0
    )
    later = xloop_item_pb2.ExecutionResult()
    later.custom_role_result.timing_notes.append("no report")

    xloop_lib._merge_round_gates(merged, later, merge_notes=False)

    custom = merged.custom_role_result
    self.assertEqual(
        custom.outputs_sqnr_status,
        xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_ERROR,
    )
    self.assertFalse(custom.HasField("outputs_sqnr_db"))

  def test_a_later_golden_mismatch_keeps_the_baseline_fields(self):
    self.custom_fields[0] = _gate_fields(golden_match=True)
    self.custom_fields[0].golden_compare.input_digest_match = True
    self.custom_fields[0].golden_compare.baseline_oracle_error.max_abs = 1.0
    self.custom_fields[0].golden_compare.max_abs = 0.5
    self.custom_fields[1] = _gate_fields(golden_match=False)
    self.custom_fields[1].golden_compare.max_abs = 7.0
    plan = kernel_result_lib.SamplePlan(10, 20, 2, 0.01)
    result = self._run(plan)
    self.assertLen(self.rounds, 2)
    golden = result.custom_role_result.golden_compare
    self.assertFalse(golden.outputs_match)
    self.assertEqual(golden.max_abs, 7.0)
    self.assertTrue(golden.input_digest_match)
    self.assertEqual(golden.baseline_oracle_error.max_abs, 1.0)


def _gate_fields(
    max_ulp: int | None = None,
    ulp_status: xloop_item_pb2.UlpReport.Status = (
        xloop_item_pb2.UlpReport.STATUS_OK
    ),
    oracle_error: float | None = None,
    golden_match: bool | None = None,
    cores: list[str] | None = None,
    notes: list[str] | None = None,
) -> xloop_item_pb2.RoleResult:
  """Returns a role result with the fields that the scoring gates read."""
  role_result = xloop_item_pb2.RoleResult(
      active_tensor_cores=cores or [], timing_notes=notes or []
  )
  if max_ulp is not None:
    role_result.outputs_ulp.max_ulp = max_ulp
    role_result.outputs_ulp.status = ulp_status
  if oracle_error is not None:
    role_result.oracle_error.max_abs = oracle_error
  if golden_match is not None:
    role_result.golden_compare.outputs_match = golden_match
  return role_result


class _FakeNoChipsFoundError(chip_broker.ChipBrokerError):
  """Stands in for `chip_broker.NoChipsFoundError`: discovery found no chip."""


class OrchestrationTest(parameterized.TestCase):
  """Checks what the orchestrator hands the worker, with a fake worker."""

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path
    # The orchestrator sets and restores variables. Restore them after the
    # test as well, so a failing test does not leak them.
    self.enter_context(mock.patch.dict(os.environ))
    self.run_task = self.enter_context(
        mock.patch.object(
            xloop_worker_lib, "run_task", autospec=True, return_value={}
        )
    )
    self.outcome_from_results = self.enter_context(
        mock.patch.object(
            xloop_lib,
            "_outcome_from_results",
            autospec=True,
            side_effect=_successful_outcome,
        )
    )
    self.write_run_record = self.enter_context(
        mock.patch.object(failure_record, "write_run_record", autospec=True)
    )

  def _config(self, **overrides) -> xloop_lib.XLoopConfig:
    kwargs = dict(
        output_dir=self.output_dir,
        num_warmups=1,
        num_executions=2,
        run_optimized_code=False,
        in_process=False,
        use_chip_broker=False,
    )
    kwargs.update(overrides)
    return xloop_lib.XLoopConfig(**kwargs)

  def _options(self) -> list[Any]:
    """Returns the `TaskOptions` of each `run_task` call, in call order."""
    return [call.args[3] for call in self.run_task.call_args_list]

  def _use_synthetic_chips(self, num_chips: int) -> None:
    """Gives the broker synthetic chips and a lease directory of its own."""
    os.environ["XLOOP_NUM_CHIPS"] = str(num_chips)
    os.environ[chip_broker.LEASE_DIR_ENV] = os.path.join(
        self.create_tempdir().full_path, "leases"
    )

  def test_two_configs_that_map_to_one_directory_are_rejected(self):
    # A literal config name equal to the escaped form of another one.
    unsafe = "a/b"
    item = _item(
        "clash",
        configs={
            unsafe: _INPUTS,
            xloop_lib.safe_path_component(unsafe): _INPUTS,
        },
    )
    with self.assertRaisesRegex(ValueError, "both write to"):
      xloop_lib.run_execution([item], self._config())
    self.run_task.assert_not_called()

  @parameterized.named_parameters(
      dict(testcase_name="zero", timeout=0.0),
      dict(testcase_name="negative", timeout=-5.0),
  )
  def test_a_non_positive_worker_timeout_is_rejected(self, timeout):
    with self.assertRaisesRegex(ValueError, "worker_timeout_sec must be"):
      xloop_lib.run_execution(
          [_item("sum_sq")], self._config(worker_timeout_sec=timeout)
      )
    self.run_task.assert_not_called()

  def test_no_worker_timeout_means_the_default(self):
    xloop_lib.run_execution(
        [_item("sum_sq")], self._config(worker_timeout_sec=None)
    )
    [options] = self._options()
    self.assertEqual(
        options.worker_timeout_sec,
        xloop_worker_lib.DEFAULT_WORKER_TIMEOUT_SEC,
    )

  def test_a_bad_topology_fails_before_any_work(self):
    with self.assertRaisesRegex(ValueError, "dimension below 1"):
      xloop_lib.run_execution(
          [_item("sum_sq")], self._config(tpu_topology="-2x2")
      )
    self.run_task.assert_not_called()

  def test_each_task_gets_its_own_dump_dir_and_no_flag_variables(self):
    dump_root = self.create_tempdir().full_path
    dump_options = object()
    item = _item("dumps", configs={"small": _INPUTS, "large": _INPUTS})
    xloop_lib.run_execution(
        [item],
        self._config(
            dump_dir=dump_root,
            llo_debug_info=True,
            llo_analysis=True,
            dump_options=dump_options,
        ),
    )
    options = self._options()
    self.assertLen(options, 2)
    expected = {
        dump_lib.task_dump_dir(
            dump_root,
            self.output_dir,
            xloop_lib.task_dir(self.output_dir, "dumps", name),
        )
        for name in ("small", "large")
    }
    self.assertEqual({o.dump_dir for o in options}, expected)
    for task_options in options:
      # The worker splits the task's directory per role, block and rank, and
      # builds each child's flags from its own environment.
      self.assertEqual(task_options.roles, ("reference", "custom"))
      self.assertTrue(task_options.llo_debug_info)
      self.assertTrue(task_options.llo_analysis)
      self.assertIs(task_options.dump_options, dump_options)
      self.assertNotIn(dump_lib.XLA_FLAGS_ENV, task_options.extra_env)
      self.assertNotIn(dump_lib.LIBTPU_INIT_ARGS_ENV, task_options.extra_env)

  def test_a_dump_dir_with_whitespace_fails_before_any_work(self):
    dump_root = os.path.join(self.create_tempdir().full_path, "has space")
    with self.assertRaisesRegex(ValueError, "holds whitespace"):
      xloop_lib.run_execution(
          [_item("sum_sq")], self._config(dump_dir=dump_root)
      )
    self.run_task.assert_not_called()

  def test_the_tpu_topology_reaches_the_worker(self):
    xloop_lib.run_execution([_item("sum_sq")], self._config(tpu_topology="2x2"))
    [options] = self._options()
    self.assertEqual(options.tpu_topology, "2x2")

  def _cross_platform_runs(
      self, b_device_us: list[float]
  ) -> tuple[xloop_item_pb2.XLoopItem, xloop_item_pb2.XLoopItem]:
    """Runs configs a and b against a baseline, lenient and then strict."""
    self.outcome_from_results.side_effect = _trace_timed_outcome
    record = xloop_item_pb2.BaselineRecord(
        platform=xloop_item_pb2.XLoopRequest.PLATFORM_GPU, accelerator="h100"
    )
    record.configs.add(name="a", device_us=[10.0] * 3)
    record.configs.add(name="b", device_us=b_device_us)
    baselines = {0: baseline_lib.LoadedBaseline(record, "s" * 64, {})}
    item = _item("cross", configs={"a": _INPUTS, "b": _INPUTS})
    [lenient] = xloop_lib.run_execution(
        [item], self._config(baselines=baselines)
    )
    [strict] = xloop_lib.run_execution(
        [item],
        self._config(
            output_dir=self.create_tempdir().full_path,
            baselines=baselines,
            strict_cross_platform=True,
        ),
    )
    return lenient, strict

  def test_a_strict_run_needs_baseline_times_of_every_config(self):
    with self.assertLogs(xloop_lib.logger, "INFO") as logs:
      lenient, strict = self._cross_platform_runs(b_device_us=[])
    # The lenient run drops config b and compares config a only.
    self.assertAlmostEqual(lenient.execution_report.cross_platform.ratio, 2.0)
    self.assertFalse(strict.execution_report.HasField("cross_platform"))
    self.assertTrue(
        any("'b' has no baseline times" in line for line in logs.output),
        logs.output,
    )

  def test_a_strict_run_keeps_the_ratio_when_every_config_has_times(self):
    lenient, strict = self._cross_platform_runs(b_device_us=[20.0] * 3)
    self.assertTrue(strict.execution_report.HasField("cross_platform"))
    self.assertEqual(
        strict.execution_report.cross_platform,
        lenient.execution_report.cross_platform,
    )

  def test_an_in_process_run_sets_the_dump_flags_once(self):
    dump_root = self.create_tempdir().full_path
    # The caller already exported the debug-info flag.
    os.environ[dump_lib.LIBTPU_INIT_ARGS_ENV] = dump_lib.LLO_DEBUG_INFO_FLAG
    os.environ.pop(dump_lib.XLA_FLAGS_ENV, None)
    seen_env = []

    def record_env(*args, **kwargs) -> dict[str, Any]:
      del args, kwargs  # Unused.
      seen_env.append(dict(os.environ))
      return {}

    self.run_task.side_effect = record_env
    apply_in_process_flags = self.enter_context(
        mock.patch.object(
            dump_lib, "apply_in_process_flags", autospec=True, return_value=[]
        )
    )
    item = _item("in_proc", configs={"a": _INPUTS, "b": _INPUTS})
    xloop_lib.run_execution(
        [item],
        self._config(in_process=True, dump_dir=dump_root, llo_debug_info=True),
    )
    self.assertLen(seen_env, 2)
    for env in seen_env:
      self.assertEqual(
          env[dump_lib.LIBTPU_INIT_ARGS_ENV]
          .split()
          .count(dump_lib.LLO_DEBUG_INFO_FLAG),
          1,
      )
      self.assertIn(dump_root, env[dump_lib.XLA_FLAGS_ENV])
    # A compiler linked into this process gets the same flags, once.
    apply_in_process_flags.assert_called_once()
    [flags] = apply_in_process_flags.call_args.args
    self.assertEqual(flags.count(dump_lib.LLO_DEBUG_INFO_FLAG), 1)
    self.assertTrue(any(dump_root in flag for flag in flags), flags)
    for task_options in self._options():
      # The worker adds nothing of its own in one process.
      self.assertEqual(task_options.dump_dir, "")
      self.assertFalse(task_options.llo_debug_info)
      self.assertNotIn(dump_lib.LIBTPU_INIT_ARGS_ENV, task_options.extra_env)
    # The run restores the caller's flags.
    self.assertEqual(
        os.environ[dump_lib.LIBTPU_INIT_ARGS_ENV], dump_lib.LLO_DEBUG_INFO_FLAG
    )
    self.assertNotIn(dump_lib.XLA_FLAGS_ENV, os.environ)

  def test_in_process_run_with_preset_env_flags_sets_linked_flags(self):
    dump_root = self.create_tempdir().full_path
    os.environ.pop(dump_lib.LIBTPU_INIT_ARGS_ENV, None)
    os.environ.pop(dump_lib.XLA_FLAGS_ENV, None)
    apply_in_process_flags = self.enter_context(
        mock.patch.object(
            dump_lib, "apply_in_process_flags", autospec=True, return_value=[]
        )
    )
    config = self._config(
        in_process=True, dump_dir=dump_root, llo_debug_info=True
    )
    # As the CLI does: the flag variables are set around the whole run.
    with dump_lib.applied(os.environ, dump_root, True):
      xloop_lib.run_execution([_item("in_proc")], config)
    apply_in_process_flags.assert_called_once()
    [flags] = apply_in_process_flags.call_args.args
    self.assertTrue(flags)
    self.assertTrue(any(dump_root in flag for flag in flags), flags)
    self.assertEqual(flags.count(dump_lib.LLO_DEBUG_INFO_FLAG), 1)

  def test_an_in_process_run_holds_one_lease_and_restores_the_environment(
      self,
  ):
    self._use_synthetic_chips(2)
    before = dict(os.environ)
    lease_fds = []

    def record_lease_fds(*args, **kwargs) -> dict[str, Any]:
      del args, kwargs  # Unused.
      lease_fds.append(os.environ.get(chip_broker.LEASE_FDS_ENV))
      return {}

    self.run_task.side_effect = record_lease_fds
    acquire = self.enter_context(
        mock.patch.object(
            chip_broker.ChipBroker,
            "acquire",
            autospec=True,
            side_effect=chip_broker.ChipBroker.acquire,
        )
    )
    item = _item("pinned", configs={"a": _INPUTS, "b": _INPUTS})
    [executed] = xloop_lib.run_execution(
        [item], self._config(in_process=True, use_chip_broker=True)
    )
    # One lease for the whole run, so the framework stays on its chip.
    acquire.assert_called_once()
    chips = {tuple(r.leased_chips) for r in executed.execution_results.values()}
    self.assertLen(chips, 1)
    [chip] = chips.pop()
    self.assertIn(chip, ("synthetic:0", "synthetic:1"))
    # Every task ran pinned to the same lease.
    self.assertLen(lease_fds, 2)
    self.assertIsNotNone(lease_fds[0])
    self.assertEqual(lease_fds[0], lease_fds[1])
    # Nothing of the lease is left in this process.
    self.assertEqual(dict(os.environ), before)

  @parameterized.named_parameters(
      dict(testcase_name="foreign_manager", setting="foreign"),
      dict(testcase_name="unsafe_lease_dir", setting="lease_dir"),
  )
  def test_a_broker_error_other_than_no_chips_fails_the_run(self, setting):
    self._use_synthetic_chips(1)
    if setting == "foreign":
      marker = self.create_tempfile().full_path
      os.environ["XLOOP_FOREIGN_MANAGER_PATHS"] = marker
    else:
      # A regular file where the lease directory should be.
      os.environ[chip_broker.LEASE_DIR_ENV] = self.create_tempfile().full_path
    with self.assertRaises(chip_broker.ChipBrokerError):
      xloop_lib.run_execution(
          [_item("sum_sq")], self._config(use_chip_broker=True)
      )
    self.run_task.assert_not_called()

  def test_a_host_without_chips_runs_without_a_broker(self):
    # Defined here, not taken from chip_broker, so that this test does not
    # depend on the broker's discovery of real chips.
    self.enter_context(
        mock.patch.object(
            chip_broker,
            "NoChipsFoundError",
            _FakeNoChipsFoundError,
            create=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            chip_broker,
            "ChipBroker",
            autospec=True,
            side_effect=_FakeNoChipsFoundError("no accelerators found"),
        )
    )
    [item] = xloop_lib.run_execution(
        [_item("sum_sq")], self._config(use_chip_broker=True)
    )
    result = item.execution_results["default"]
    self.assertEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    self.assertEmpty(result.leased_chips)
    self.assertEqual(self.run_task.call_args.args[4], {})

  def test_the_run_record_lists_every_task(self):
    self.run_task.side_effect = [{}, RuntimeError("boom")]
    item = _item("record", configs={"a": _INPUTS, "b": _INPUTS})
    outcome = xloop_lib.run_execution_with_outcome([item], self._config())
    self.assertEqual(outcome.process_id, 0)
    self.write_run_record.assert_called_once()
    call = self.write_run_record.call_args
    self.assertEqual(call.args, (self.output_dir,))
    self.assertEqual(call.kwargs["status"], failure_record.STATUS_FAILED)
    self.assertEqual(
        [
            (t["config"], t["status"], t["execution_status"])
            for t in call.kwargs["tasks"]
        ],
        [
            ("a", "succeeded", "EXECUTE_SUCCESS"),
            ("b", failure_record.STATUS_FAILED, "EXECUTE_ERROR"),
        ],
    )
    self.assertIn("boom", call.kwargs["tasks"][1]["error_message"])
    self.assertLessEqual(call.kwargs["started"], call.kwargs["finished"])

  def _run_multihost(self, process_id: int) -> xloop_lib.RunOutcome:
    """Runs one task as one host of a two-host run, with a fake session."""
    session = mock.create_autospec(
        multihost_lib.MultihostSession, instance=True
    )
    session.cluster = multihost_lib.Cluster(
        process_id=process_id, num_processes=2, coordinator_host="host0"
    )
    self.enter_context(
        mock.patch.object(
            xloop_lib, "_multihost_session", autospec=True, return_value=session
        )
    )
    if process_id:
      self.run_task.return_value = {
          xloop_worker_lib.RESULTS_ON_PROCESS_0_KEY: True
      }
    return xloop_lib.run_execution_with_outcome(
        [_item("mh")], self._config(multihost=True)
    )

  def test_a_multihost_run_reports_the_rank_of_this_host(self):
    outcome = self._run_multihost(process_id=1)
    self.assertEqual(outcome.process_id, 1)
    # Only process 0 holds the results, so only it writes the run record.
    self.write_run_record.assert_not_called()

  def _failing_multihost_run(self, error: BaseException) -> Any:
    """Makes the task loop of a two-host run raise `error`.

    Args:
      error: What the task loop raises.

    Returns:
      The fake session of the run.
    """
    session = mock.create_autospec(
        multihost_lib.MultihostSession, instance=True
    )
    session.cluster = multihost_lib.Cluster(
        process_id=1, num_processes=2, coordinator_host="host0"
    )
    self.enter_context(
        mock.patch.object(
            xloop_lib, "_multihost_session", autospec=True, return_value=session
        )
    )
    self.enter_context(
        mock.patch.object(
            xloop_lib, "_run_concurrently", autospec=True, side_effect=error
        )
    )
    return session

  def test_a_failing_host_tells_the_other_hosts_to_stop(self):
    session = self._failing_multihost_run(RuntimeError("boom"))
    with self.assertRaisesRegex(RuntimeError, "boom"):
      xloop_lib.run_execution_with_outcome(
          [_item("mh")], self._config(multihost=True)
      )
    session.abort.assert_called_once_with("RuntimeError: boom")
    session.close.assert_called_once()

  def test_a_host_that_never_joined_stops_the_run_at_the_start(self):
    session = mock.create_autospec(
        multihost_lib.MultihostSession, instance=True
    )
    session.join.side_effect = multihost_lib.ControlTimeoutError(
        "hosts [1] did not join the run within 1830s", missing=(1,)
    )
    self.enter_context(
        mock.patch.object(
            multihost_lib.MultihostSession,
            "from_options",
            autospec=True,
            return_value=session,
        )
    )
    with self.assertRaisesRegex(
        multihost_lib.ControlTimeoutError, "did not join"
    ):
      xloop_lib.run_execution_with_outcome(
          [_item("mh")], self._config(multihost=True)
      )
    # The abort reaches the hosts that join later, and closing the service
    # frees the control port.
    session.abort.assert_called_once_with(
        "ControlTimeoutError: hosts [1] did not join the run within 1830s"
    )
    session.close.assert_called_once()
    self.run_task.assert_not_called()

  def test_a_host_stopped_by_another_host_sends_no_abort(self):
    session = self._failing_multihost_run(
        multihost_lib.RunAbortedError("rank 0 stopped the run: x", 0)
    )
    with self.assertRaisesRegex(
        multihost_lib.RunAbortedError, "rank 0 stopped the run"
    ):
      xloop_lib.run_execution_with_outcome(
          [_item("mh")], self._config(multihost=True)
      )
    session.abort.assert_not_called()
    session.close.assert_called_once()

  def test_a_failing_host_stops_a_host_that_waits_for_it(self):
    # Two real sessions on this machine: process 1 fails, and process 0, which
    # waits for it at a rendezvous, stops long before its own deadline.
    output_uri = self.create_tempdir().full_path
    coordinator = multihost_lib.MultihostSession(
        multihost_lib.Cluster(
            process_id=0, num_processes=2, coordinator_host="localhost"
        ),
        0,
        output_uri,
        bind_host="127.0.0.1",
    )
    self.addCleanup(coordinator.close)
    peer = multihost_lib.MultihostSession(
        multihost_lib.Cluster(
            process_id=1, num_processes=2, coordinator_host="localhost"
        ),
        coordinator.client.port,
        output_uri,
    )
    self.enter_context(
        mock.patch.object(
            xloop_lib, "_multihost_session", autospec=True, return_value=peer
        )
    )
    self.enter_context(
        mock.patch.object(
            xloop_lib,
            "_run_concurrently",
            autospec=True,
            side_effect=RuntimeError("boom"),
        )
    )
    waited = {}

    def wait():
      start = time.monotonic()
      try:
        coordinator.allgather("results", 0, 60.0)
      except multihost_lib.MultihostError as e:
        waited["error"] = e
      waited["seconds"] = time.monotonic() - start

    waiter = threading.Thread(target=wait)
    waiter.start()
    with self.assertRaisesRegex(RuntimeError, "boom"):
      xloop_lib.run_execution_with_outcome(
          [_item("mh")], self._config(multihost=True)
      )
    waiter.join()
    self.assertIn("RuntimeError: boom", str(waited.get("error")))
    # Far below the 60 seconds that process 0 waits without the abort.
    self.assertLess(waited["seconds"], 20.0)

  def test_a_failing_coordinator_stops_a_host_that_comes_later(self):
    # Process 0 fails and closes its service while process 1 still runs its
    # block. Process 1 fails at once at its next rendezvous.
    output_uri = self.create_tempdir().full_path
    coordinator = multihost_lib.MultihostSession(
        multihost_lib.Cluster(
            process_id=0, num_processes=2, coordinator_host="localhost"
        ),
        0,
        output_uri,
        bind_host="127.0.0.1",
    )
    self.addCleanup(coordinator.close)
    peer = multihost_lib.MultihostSession(
        multihost_lib.Cluster(
            process_id=1, num_processes=2, coordinator_host="localhost"
        ),
        coordinator.client.port,
        output_uri,
    )
    self.addCleanup(peer.close)
    # Both hosts reach the service once, as at the start of every run.
    hello = threading.Thread(target=peer.allgather, args=("hello", 1, 30.0))
    hello.start()
    coordinator.allgather("hello", 0, 30.0)
    hello.join()
    self.enter_context(
        mock.patch.object(
            xloop_lib,
            "_multihost_session",
            autospec=True,
            return_value=coordinator,
        )
    )
    self.enter_context(
        mock.patch.object(
            xloop_lib,
            "_run_concurrently",
            autospec=True,
            side_effect=RuntimeError("boom"),
        )
    )
    with self.assertRaisesRegex(RuntimeError, "boom"):
      xloop_lib.run_execution_with_outcome(
          [_item("mh")], self._config(multihost=True)
      )
    start = time.monotonic()
    with self.assertRaisesRegex(multihost_lib.MultihostError, "is gone"):
      peer.allgather("results", 1, 15.0)
    # Far below the 15 seconds that process 1 would wait without the check.
    self.assertLess(time.monotonic() - start, 5.0)

  def _run_two_real_hosts(
      self, children: dict[int, Any], task_sec: float
  ) -> tuple[dict[int, xloop_item_pb2.ExecutionResult], float, int]:
    """Runs one task on two hosts with real sessions and real block steps.

    The worker of each host runs one block of the custom role through
    `xloop_worker_lib._run_block_children` and `_record_block`, with a fake
    child.

    Args:
      children: The `run_child_now(spec, env, deadline)` of each rank.
      task_sec: The task deadline of every host, from the start of its task.

    Returns:
      The task result of each rank, the seconds until both runs ended, and
      the control port of process 0.
    """
    output_uri = self.create_tempdir().full_path
    coordinator = multihost_lib.MultihostSession(
        multihost_lib.Cluster(
            process_id=0, num_processes=2, coordinator_host="localhost"
        ),
        0,
        output_uri,
        bind_host="127.0.0.1",
    )
    self.addCleanup(coordinator.close)
    port = coordinator.client.port
    peer = multihost_lib.MultihostSession(
        multihost_lib.Cluster(
            process_id=1, num_processes=2, coordinator_host="localhost"
        ),
        port,
        output_uri,
    )
    self.addCleanup(peer.close)
    sessions = {"host0": coordinator, "host1": peer}
    self.enter_context(
        mock.patch.object(
            xloop_lib,
            "_multihost_session",
            autospec=True,
            side_effect=lambda _: sessions[threading.current_thread().name],
        )
    )

    def run_task(item, config_name, output_dir, options, lease_env, session):
      del item, config_name, options, lease_env  # Unused.
      rank = session.cluster.process_id
      deadline = time.monotonic() + task_sec
      run = mock.MagicMock(spec=xloop_worker_lib._TaskRun)
      run.options = xloop_worker_lib.TaskOptions()
      run.output_dir = output_dir
      run.cache_key = "cache"
      run.item_bytes = b""
      run.child_env = lambda env, tmp_dir: dict(env)
      run.session = session
      run.torch_ranks = 1
      run.task_key = "task"
      run.deadline = deadline
      run.input_cache = ""
      run.run_child_now = lambda spec, env: children[rank](spec, env, deadline)
      spec = mock.MagicMock(spec=xloop_worker_lib.ChildSpec)
      spec.role = "custom"
      spec.block = 0
      spec.work_dir = os.path.join(output_dir, "work")
      spec.trace_dir = os.path.join(output_dir, "trace")
      spec.item_path = os.path.join(output_dir, "item.json")
      spec.keep_output_positions = ()
      spec.result_limit_bytes = 0
      header, arrays, traces, ranks = xloop_worker_lib._run_block_children(
          run, spec, os.path.join(output_dir, "child")
      )
      xloop_worker_lib._record_block(
          run, spec, [], header, arrays, traces, ranks
      )
      return {}

    self.run_task.side_effect = run_task
    results: dict[int, Any] = {}

    def host(rank: int) -> None:
      try:
        outcome = xloop_lib.run_execution_with_outcome(
            [_item("mh")],
            self._config(
                output_dir=os.path.join(self.output_dir, f"host{rank}"),
                multihost=True,
                worker_timeout_sec=60,
            ),
        )
        results[rank] = outcome.items[0].execution_results["default"]
      # A host thread keeps its error, so that the test can check both hosts.
      except Exception as e:  # pylint: disable=broad-exception-caught
        results[rank] = e

    start = time.monotonic()
    threads = [
        threading.Thread(target=host, args=(rank,), name=f"host{rank}")
        for rank in (0, 1)
    ]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()
    for rank, result in results.items():
      self.assertIsInstance(
          result, xloop_item_pb2.ExecutionResult, f"rank {rank}: {result}"
      )
    return results, time.monotonic() - start, port

  def test_hosts_fail_together_when_one_child_dies_with_no_result(self):
    # As on a TPU slice: the child of process 0 dies with no result when the
    # JAX coordination service aborts it, and the child of process 1 reports
    # the error that started it.
    def died(spec, env, deadline):
      del spec, env, deadline  # Unused.
      raise xloop_worker_lib.WorkerError(
          "custom block 0: the child exited with code -6 and sent no result"
      )

    def failed(spec, env, deadline):
      del spec, env, deadline  # Unused.
      header = {"status": "EXECUTE_ERROR", "error_message": "planted"}
      return header, [], 0.1

    results, seconds, _ = self._run_two_real_hosts(
        {0: died, 1: failed}, task_sec=30.0
    )

    # Far below the 30 s task deadline: no host waits at a rendezvous that
    # the other host never reaches.
    self.assertLess(seconds, 15.0)
    for result in results.values():
      self.assertEqual(
          result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_ERROR
      )
    self.assertIn("exited with code -6", results[0].error_message)
    self.assertIn("planted", results[1].error_message)

  def test_a_child_that_never_ends_is_killed_by_its_host(self):
    # Process 1's child hangs, as in a transfer from a host that has failed.
    # Its host kills it at the task deadline, and both hosts end the task.
    def failed(spec, env, deadline):
      del spec, env, deadline  # Unused.
      header = {"status": "EXECUTE_ERROR", "error_message": "planted"}
      return header, [], 0.1

    hung: list[subprocess.Popen[bytes]] = []

    def hangs(spec, env, deadline):
      del env  # Unused.
      read_fd, write_fd = os.pipe()
      # The child keeps the write end, so the pipe never ends.
      proc = subprocess.Popen(
          ["sleep", "600"], pass_fds=(write_fd,), start_new_session=True
      )
      os.close(write_fd)
      hung.append(proc)
      started = xloop_worker_lib._StartedChild(spec, proc, read_fd, os.devnull)
      header, arrays = xloop_worker_lib._collect_child(
          started, deadline, verbose=False
      )
      return header, arrays, 0.0

    results, seconds, port = self._run_two_real_hosts(
        {0: failed, 1: hangs}, task_sec=5.0
    )

    self.assertLess(seconds, 30.0)
    self.assertEqual(
        results[0].execution_status, xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    )
    self.assertEqual(
        results[1].execution_status, xloop_item_pb2.CodeStatus.TIMEOUT
    )
    self.assertLen(hung, 1)
    proc = hung[0]
    self.assertEqual(proc.returncode, -signal.SIGKILL)
    with self.assertRaises(ProcessLookupError):
      os.killpg(proc.pid, 0)
    # Process 0 closed its control service, so a new service can listen on its
    # port. `SO_REUSEADDR`, as the service sets it, lets the probe bind over
    # connections that wait in TIME_WAIT, but not over a listener.
    with socket.socket() as probe:
      probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
      probe.bind(("127.0.0.1", port))
      probe.listen()

  def test_process_0_of_a_multihost_run_writes_the_run_record(self):
    outcome = self._run_multihost(process_id=0)
    self.assertEqual(outcome.process_id, 0)
    self.write_run_record.assert_called_once()
    self.assertEqual(
        self.write_run_record.call_args.kwargs["status"], "succeeded"
    )


if __name__ == "__main__":
  absltest.main()
