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
"""The device oracle (`ORACLE_DEVICE_F32_HIGHEST`) on a real TPU.

The unit tests run the device oracle child on the CPU backend only. This test
runs it on the chip that the roles use, through the whole engine: a worker
process, the role children, the oracle child after the last block, and the
SQNR of each role against the oracle.

Two items share one bfloat16 matrix product with float32 outputs:

  * Both roles run the reference. Their outputs are close to the float32
    oracle, so both have a high SQNR.
  * The candidate scales its outputs by 1.004. Its SQNR against the oracle is
    then near -20 * log10(0.004), about 48 dB, well below the reference's.

Requires a TPU, so it skips elsewhere rather than failing.
"""

import json
import os

from absl.testing import absltest

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import chip_broker
from xprof.xloop import xloop_lib

_MATMUL = """
import jax.numpy as jnp


def _matmul(x, w):
  return jnp.dot(x, w, preferred_element_type=jnp.float32)


def get_model_identifier():
  return _matmul
"""

# The same product, with every output 0.4% too large.
_SCALED_MATMUL = """
import jax.numpy as jnp


def _matmul(x, w):
  return jnp.dot(x, w, preferred_element_type=jnp.float32) * 1.004


def get_model_identifier():
  return _matmul
"""

_INPUTS = """
import jax
import jax.numpy as jnp


def get_input_generator():
  def generate(key):
    k1, k2 = jax.random.split(key)
    x = jax.random.normal(k1, (1024, 1024), jnp.bfloat16)
    w = jax.random.normal(k2, (1024, 1024), jnp.bfloat16)
    return (x, w), {}
  return generate
"""

_CONFIG = "m1024_k1024_n1024"

_WARMUPS = 3
_SAMPLES = 10

# The outputs of both roles of the honest item differ from the oracle only by
# the order of the float32 sums.
_MIN_HONEST_SQNR_DB = 80.0

# -20 * log10(0.004) = 47.96 dB, with room for the float32 rounding.
_SCALED_SQNR_RANGE_DB = (44.0, 52.0)


def _worker_binary() -> str | None:
  """Returns the worker binary beside this test, or None if it is absent."""
  candidate = os.path.join(os.path.dirname(__file__), "xloop_worker")
  return candidate if os.path.exists(candidate) else None


def _has_tpu() -> bool:
  # Ask sysfs, not JAX: initializing JAX in this process would claim every
  # chip on the host, and each worker would then fail to open its own.
  return bool(chip_broker.discover_chips())


def _worker_env() -> dict[str, str]:
  """Returns the environment that points the engine at the worker binary."""
  worker = _worker_binary()
  return {} if worker is None else {"XLOOP_WORKER_CMD": worker}


def _item(name: str, custom_code: str) -> xloop_item_pb2.XLoopItem:
  item = xloop_item_pb2.XLoopItem(name=name, id=name)
  item.reference_code = _MATMUL
  item.custom_code = custom_code
  item.oracle_device = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST
  config = item.input_generation_configs[_CONFIG]
  config.input_generation_code = _INPUTS
  config.atol = 1e-1
  config.rtol = 1e-1
  return item


class DeviceOracleTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    if not _has_tpu():
      raise absltest.SkipTest("the device oracle test requires a TPU")
    cls.enter_context(absltest.mock.patch.dict(os.environ, _worker_env()))
    cls.output_dir = os.path.join(absltest.TEST_TMPDIR.value, "device_oracle")
    executed = xloop_lib.run_execution(
        [_item("honest", _MATMUL), _item("scaled", _SCALED_MATMUL)],
        xloop_lib.XLoopConfig(
            output_dir=cls.output_dir,
            num_warmups=_WARMUPS,
            num_executions=_SAMPLES,
            float64_oracle=True,
        ),
    )
    cls.results = {
        item.name: item.execution_results[_CONFIG] for item in executed
    }

  def _task_results(self, name: str) -> dict[str, object]:
    with open(
        os.path.join(self.output_dir, name, _CONFIG, "results.json")
    ) as f:
      return json.load(f)

  def _oracle_error(self, name: str, role: str) -> xloop_item_pb2.OracleError:
    return getattr(self.results[name], f"{role}_role_result").oracle_error

  def test_every_item_ran(self):
    for name, result in self.results.items():
      self.assertEqual(
          result.execution_status,
          xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
          f"{name}: {result.error_message}",
      )

  def test_the_oracle_ran_on_the_device(self):
    for name in self.results:
      results = self._task_results(name)
      self.assertEqual(
          results.get("oracle_device"), "ORACLE_DEVICE_F32_HIGHEST", name
      )
      # A note means that the oracle child did not run or was refused.
      self.assertNotIn("oracle_note", results, name)
      for role in ("reference", "custom"):
        error = self._oracle_error(name, role)
        self.assertEqual(
            error.device,
            xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST,
            f"{name}/{role}",
        )
        self.assertTrue(error.HasField("sqnr_db"), f"{name}/{role}")

  def test_honest_roles_are_close_to_the_oracle(self):
    for role in ("reference", "custom"):
      self.assertGreater(
          self._oracle_error("honest", role).sqnr_db,
          _MIN_HONEST_SQNR_DB,
          role,
      )

  def test_a_scaled_candidate_is_far_from_the_oracle(self):
    low, high = _SCALED_SQNR_RANGE_DB
    candidate = self._oracle_error("scaled", "custom").sqnr_db
    self.assertBetween(candidate, low, high)
    self.assertGreater(
        self._oracle_error("scaled", "reference").sqnr_db,
        _MIN_HONEST_SQNR_DB,
    )


if __name__ == "__main__":
  absltest.main()
