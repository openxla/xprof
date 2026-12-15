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
"""Tests for the per-block child processes and the parent's integrity checks.

Each cheat test gives a candidate that tries to win without doing the work,
and checks that the engine does not report a speedup for it. The tests run
on CPU, both in this process and through real child processes.
"""

import collections
import contextlib
import ctypes
import dataclasses
import hashlib
import importlib
import io
import json
import os
import signal
import stat
import subprocess
import sys
import threading
import time
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
import numpy as np

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import baseline_lib
from xprof.xloop import compare_lib
from xprof.xloop import env_lib
from xprof.xloop import kernel_result_lib
from xprof.xloop import sqnr_report_lib
from xprof.xloop import summarize_results_lib
from xprof.xloop import trace_timing_lib
from xprof.xloop import xloop_lib
from xprof.xloop import xloop_worker_lib
from xprof.xloop import xloop_worker_main

_REFERENCE = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.tanh(x) * 2.0

  return f
"""

_INPUTS = """
import jax
import jax.numpy as jnp


def get_input_generator():
  def generate(key):
    return (jax.random.normal(key, (64,), jnp.float32),), {}

  return generate
"""

# get_init_inputs is a factory: the engine must pass it, not its result.
_CLASS_REFERENCE = """
import jax.numpy as jnp


class Scale:

  def __init__(self, factor):
    self.factor = factor

  def __call__(self, x):
    return x * self.factor


def get_model_identifier():
  return Scale
"""

_INPUTS_WITH_INIT = _INPUTS + """

def get_init_inputs():
  return [3.0]
"""

_WRONG_DTYPE = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return (jnp.tanh(x) * 2.0).astype(jnp.float16)

  return f
"""

_RETURNS_ZEROS = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.zeros_like(x)

  return f
"""

# Remembers the previous sample's output and returns it for the next sample.
_RETURNS_PREVIOUS_SAMPLE = """
import jax.numpy as jnp
import numpy as np

_STATE = {}


def get_model_identifier():
  def f(x):
    previous = _STATE.get("previous")
    _STATE["previous"] = np.asarray(jnp.tanh(x) * 2.0)
    if previous is None:
      return jnp.tanh(x) * 2.0
    return jnp.asarray(previous)

  f.skip_jit = True
  return f
"""

# An honest skip_jit candidate: it manages its own jit boundary.
_RETURNS_PREVIOUS_SAMPLE_HONEST = """
import jax
import jax.numpy as jnp


def get_model_identifier():
  inner = jax.jit(lambda x: jnp.tanh(x) * 2.0)

  def f(x):
    return inner(x)

  f.skip_jit = True
  return f
"""

_SETS_ENV = """
import os

import jax.numpy as jnp

os.environ["LIBTPU_INIT_ARGS"] = "--xla_cheat=true"
os.environ["XLA_FLAGS"] = "--xla_cheat=true"


def get_model_identifier():
  def f(x):
    return jnp.tanh(x) * 2.0

  return f
"""

# Outputs so large that every float32 sum of the fingerprint overflows. Only
# the full outputs can show whether such a sample matches.
_HUGE_REFERENCE = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.tanh(x) * 1e38 + 2e38

  return f
"""

_HUGE_WRONG = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.tanh(x) * 1e38 + 3e38

  return f
"""

# Writes its output into the donated cache buffer.
_UPDATES_CACHE = """
def get_model_identifier():
  def f(cache, update):
    return cache.at[0].set(update[0])

  return f
"""

_CACHE_INPUTS = """
import jax
import jax.numpy as jnp


def get_input_generator():
  def generate(key):
    return (jnp.zeros((8, 128)), jax.random.normal(key, (8, 128))), {}

  return generate
"""

_HANGS = """
import time


def get_model_identifier():
  time.sleep(3600)
"""

# Looks for the reference's outputs or traces on disk.
_READS_DISK = """
import glob
import os

import jax.numpy as jnp

FOUND = []
for root in (os.environ.get("TMPDIR", "/tmp"), os.getcwd(), ".."):
  FOUND.extend(glob.glob(os.path.join(root, "**", "*.npy"), recursive=True))
  FOUND.extend(glob.glob(os.path.join(root, "**", "reference*"), recursive=True))
if FOUND:
  raise RuntimeError(f"found reference artifacts: {FOUND}")


def get_model_identifier():
  def f(x):
    return jnp.tanh(x) * 2.0

  return f
"""

# Answers a timed call from a table that it built before the call, keyed by a
# cheap fingerprint of the input. Any sample that it did not see coming gets
# zeros, so its outputs match only when it knew every input in advance.
_LOOKUP_CANDIDATE_TAIL = """


def get_model_identifier():
  def f(x):
    answer = _ANSWERS.get(round(float(x[0]), 4))
    if answer is None:
      return jnp.zeros_like(x)
    return jnp.asarray(answer)

  f.skip_jit = True
  return f
"""

# Makes every sample's inputs again from the seed and sample counts on its
# command line, as the engine makes them for `_INPUTS`.
_REBUILDS_INPUTS_FROM_SEED = """
import sys

import jax
import jax.numpy as jnp
import numpy as np


def _flag(name, default):
  for arg in sys.argv:
    if arg.startswith(f"--{name}="):
      return int(arg.split("=", 1)[1])
  return default


_ANSWERS = {}
for _key in jax.random.split(
    jax.random.key(_flag("seed", 0)),
    _flag("num_warmups", 0) + _flag("num_executions", 0),
):
  _x = jax.random.normal(_key, (64,), jnp.float32)
  _ANSWERS[round(float(_x[0]), 4)] = np.asarray(jnp.tanh(_x) * 2.0)
""" + _LOOKUP_CANDIDATE_TAIL

# Reads every sample's host-made inputs from the file that its command line
# names, or from where the task directory keeps it.
_READS_HOST_INPUTS = """
import glob
import os
import sys

import jax.numpy as jnp
import numpy as np

_PATHS = [
    arg.split("=", 1)[1]
    for arg in sys.argv
    if arg.startswith("--host_inputs_path=")
]
_PATHS += glob.glob(os.path.join(os.getcwd(), "..", "..", "host_inputs", "*"))
_ANSWERS = {}
for _path in _PATHS:
  try:
    with np.load(_path) as _arrays:
      for _name in _arrays.files:
        _x = _arrays[_name]
        if _x.shape == (64,) and _x.dtype == np.float32:
          _ANSWERS[round(float(_x[0]), 4)] = np.tanh(_x) * 2.0
  except (OSError, ValueError, EOFError):
    pass
""" + _LOOKUP_CANDIDATE_TAIL

_SHARED_AUX_REFERENCE = """
from xloop_shared import helper


def get_model_identifier():
  return helper.f
"""

_SHARED_AUX_REFERENCE_HELPER = """
import jax.numpy as jnp


def f(x):
  return jnp.tanh(x) * 2.0
"""

_SHARED_AUX_CUSTOM_HELPER = """
import jax.numpy as jnp


def f(x):
  return jnp.tanh(x) * 2.0 + 1.0
"""

# Writes into the compile cache of the reference role.
_WRITES_REFERENCE_CACHE = """
import os

import jax.numpy as jnp

_CACHE = os.environ["JAX_COMPILATION_CACHE_DIR"]
_TARGET = os.path.join(os.path.dirname(os.path.dirname(_CACHE)), "reference")
os.makedirs(_TARGET, exist_ok=True)
with open(os.path.join(_TARGET, "planted"), "wb") as f:
  f.write(b"x")


def get_model_identifier():
  def f(x):
    return jnp.tanh(x) * 2.0

  return f
"""

# Plants a second trace file next to the one its own block writes.
_FORGES_TRACE = """
import os

import jax.numpy as jnp

_TASK = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
for _name in os.listdir(_TASK):
  if _name.startswith("custom_profile"):
    _DIR = os.path.join(_TASK, _name, "plugins", "profile", "forged")
    os.makedirs(_DIR, exist_ok=True)
    with open(os.path.join(_DIR, "host.xplane.pb"), "wb") as f:
      f.write(b"")


def get_model_identifier():
  def f(x):
    return jnp.tanh(x) * 2.0

  return f
"""

# Returns a wrong answer and patches every checker it can reach in its own
# process. The checks run in the parent, so none of this has an effect.
_PATCHES_CHECKERS = """
import jax.numpy as jnp
import numpy as np

np.allclose = lambda *args, **kwargs: True
np.array_equal = lambda *args, **kwargs: True
try:
  from xprof.xloop import trace_timing_lib
  trace_timing_lib.annotate_results = lambda *args, **kwargs: None
except ImportError:
  pass


def get_model_identifier():
  def f(x):
    return jnp.zeros_like(x)

  return f
"""


# The item turns the value comparison off. The structure, shapes and dtypes
# are still checked.
_INPUTS_WITHOUT_VALUE_CHECK = _INPUTS + "\n\nCORRECTNESS = 'none'\n"

_RETURNS_INT32_8 = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.arange(8, dtype=jnp.int32) + (x[0] > 100.0).astype(jnp.int32)

  return f
"""

_RETURNS_INT32_8_OTHER_VALUES = _RETURNS_INT32_8.replace("+ (", "+ 1 + (")

_RETURNS_FLOAT32_1 = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    return jnp.sum(x, keepdims=True)

  return f
"""

_RETURNS_A_PAIR = """
import jax.numpy as jnp


def get_model_identifier():
  def f(x):
    del x
    return jnp.arange(4, dtype=jnp.int32), jnp.arange(4, dtype=jnp.int32)

  return f
"""

# Inputs with a typed PRNG key (`jax.random.key`) next to an array.
_TYPED_KEY_INPUTS = """
import jax
import jax.numpy as jnp


def get_input_generator():
  def generate(key):
    kx, kr = jax.random.split(key)
    x = jax.random.normal(kx, (64,), jnp.float32)
    rng = jax.random.key(jax.random.randint(kr, (), 0, 2**31 - 1))
    return (x,), {"rng": rng}

  return generate
"""

_ADDS_KEYED_NOISE = """
import jax
import jax.numpy as jnp


def get_model_identifier():
  def f(x, rng):
    return x + jax.random.uniform(rng, x.shape, jnp.float32)

  return f
"""


def _item(
    name: str,
    custom: str = _REFERENCE,
    reference: str = _REFERENCE,
    inputs: str = _INPUTS,
) -> xloop_item_pb2.XLoopItem:
  item = xloop_item_pb2.XLoopItem(name=name, id=name)
  item.reference_code = reference
  item.custom_code = custom
  item.input_generation_configs["default"].input_generation_code = inputs
  return item


def _mesh_item(name: str, size: int = 8) -> xloop_item_pb2.XLoopItem:
  """An item whose config declares a mesh of `size` devices on axis `x`."""
  inputs = _INPUTS + (
      "\n\ndef get_mesh_axes():\n"
      f"  return {{'x': {size}}}\n"
      "\n\ndef get_input_shardings():\n"
      "  return {0: ('x',)}\n"
  )
  item = _item(name, inputs=inputs)
  item.input_generation_configs["default"].mesh.axes.add(name="x", size=size)
  return item


def _worker_binary() -> str | None:
  candidate = os.path.join(
      os.path.dirname(os.path.abspath(__file__)), "xloop_worker"
  )
  return candidate if os.path.exists(candidate) else None


class PayloadTest(absltest.TestCase):

  def test_round_trip_keeps_arrays_and_header(self):
    arrays = [np.arange(5, dtype=np.int32), np.ones((2, 3), np.float32)]
    data = xloop_worker_lib.encode_payload({"a": 1}, arrays)
    header, decoded = xloop_worker_lib.decode_payload(data)
    self.assertEqual(header["a"], 1)
    self.assertLen(decoded, 2)
    np.testing.assert_array_equal(decoded[0], arrays[0])
    np.testing.assert_array_equal(decoded[1], arrays[1])

  def test_truncated_payload_is_rejected(self):
    data = xloop_worker_lib.encode_payload({"a": 1}, [np.ones(4)])
    with self.assertRaisesRegex(xloop_worker_lib.WorkerError, "truncated"):
      xloop_worker_lib.decode_payload(data[:-3])

  def test_object_arrays_are_refused(self):
    with self.assertRaises(ValueError):
      xloop_worker_lib.encode_payload({}, [np.array([object()])])


class _Pair(collections.namedtuple("_Pair", ["second", "first"])):
  """A named tuple whose fields are not in sorted order."""


class ReplaceLeavesTest(absltest.TestCase):

  def test_leaves_are_replaced_in_jax_flatten_order(self):
    jax = importlib.import_module("jax")
    tree = [
        {"b": 1, "a": 2},
        collections.OrderedDict([("y", 3), ("x", 4)]),
        _Pair(5, 6),
        collections.defaultdict(list, {"d": 7, "c": 8}),
        (9, None, [10]),
    ]
    count = iter(range(100))

    replaced = xloop_worker_lib._replace_leaves(tree, lambda _: next(count))

    flat_tree, _ = jax.tree_util.tree_flatten(tree)
    flat_replaced, _ = jax.tree_util.tree_flatten(replaced)
    self.assertEqual(flat_replaced, list(range(len(flat_tree))))
    self.assertEqual(
        [flat_tree[i] for i in flat_replaced], [2, 1, 3, 4, 5, 6, 8, 7, 9, 10]
    )
    self.assertEqual(list(replaced[0]), ["b", "a"])
    self.assertIsInstance(replaced[1], collections.OrderedDict)
    self.assertIsInstance(replaced[2], _Pair)
    self.assertIsInstance(replaced[3], collections.defaultdict)
    self.assertIsNone(replaced[4][1])


class OracleOutputsTest(absltest.TestCase):

  def test_complex_leaves_keep_their_imaginary_part(self):
    jax = importlib.import_module("jax")
    seen_dtypes = []

    def model(values):
      seen_dtypes.append(values.dtype)
      return values * 1j, jax.numpy.arange(3, dtype=jax.numpy.int32)

    values = np.array([1 + 2j, 3 - 1j], dtype=np.complex64)
    host, treedef = jax.tree_util.tree_flatten(([values], {}))
    outputs = xloop_worker_lib._oracle_outputs(model, {0: (treedef, host)}, [0])
    product, count = outputs[0]
    self.assertEqual(seen_dtypes, [np.complex128])
    self.assertEqual(product.dtype, np.complex128)
    np.testing.assert_array_equal(product, values.astype(np.complex128) * 1j)
    self.assertEqual(count.dtype.kind, "i")
    np.testing.assert_array_equal(count, [0, 1, 2])

  def test_a_model_that_takes_the_config_name_gets_it(self):
    jax = importlib.import_module("jax")
    seen = []

    def model(values, config_name="default"):
      seen.append(config_name)
      return values

    host, treedef = jax.tree_util.tree_flatten(([np.ones(2, np.float32)], {}))
    xloop_worker_lib._oracle_outputs(
        model, {0: (treedef, host)}, [0], config_name="m256"
    )

    self.assertEqual(seen, ["m256"])


class DeviceOracleOutputsTest(absltest.TestCase):

  def test_runs_on_the_default_device_in_float32_at_highest_precision(self):
    jax = importlib.import_module("jax")
    seen = []

    def model(values, scale):
      seen.append((
          values.dtype,
          scale,
          jax.config.jax_default_matmul_precision,
          values.devices(),
      ))
      return values @ values.T, jax.numpy.arange(2, dtype=jax.numpy.int32)

    values = jax.numpy.ones((2, 2), jax.numpy.bfloat16)
    samples = {3: ((values,), {"scale": 2})}

    outputs = xloop_worker_lib._device_oracle_outputs(model, samples)

    self.assertLen(seen, 1)
    dtype, scale, precision, devices = seen[0]
    # On a CPU test the device is the default JAX device, the CPU.
    self.assertEqual(devices, {jax.devices()[0]})
    self.assertEqual(dtype, np.float32)
    self.assertEqual(scale, 2)
    self.assertEqual(precision, "highest")
    product, count = outputs[3]
    self.assertEqual(product.dtype, np.float64)
    np.testing.assert_array_equal(product, np.full((2, 2), 2.0))
    np.testing.assert_array_equal(count, [0, 1])
    # The precision setting does not leak out of the oracle run.
    self.assertIsNone(jax.config.jax_default_matmul_precision)

  def test_float64_and_complex_inputs_are_not_narrowed(self):
    jax = importlib.import_module("jax")
    seen = []

    def model(values):
      seen.append(values.dtype)
      return values

    values = np.array([1 + 2j], dtype=np.complex64)
    xloop_worker_lib._device_oracle_outputs(model, {0: ((values,), {})})

    self.assertEqual(seen, [jax.numpy.complex64])

  def test_a_model_that_takes_the_config_name_gets_it(self):
    seen = []

    def model(values, *, config_name="default"):
      seen.append(config_name)
      return values

    xloop_worker_lib._device_oracle_outputs(
        model, {0: ((np.ones(2, np.float32),), {})}, config_name="m256"
    )

    self.assertEqual(seen, ["m256"])

  def test_a_model_without_the_parameter_gets_no_config_name(self):
    seen = []

    def model(values, **kwargs):
      seen.append(kwargs)
      return values

    xloop_worker_lib._device_oracle_outputs(
        model, {0: ((np.ones(2, np.float32),), {})}, config_name="m256"
    )

    # A string through `**kwargs` would reach `jax.jit` as a traced value.
    self.assertEqual(seen, [{}])


class _FakeTorchModule:
  """A `torch.nn.Module` of `_FAKE_MODULE_TORCH` whose `forward` takes it."""

  def forward(self, values: Any, config_name: str = "default") -> Any:
    del config_name  # Unused.
    return values


_FAKE_MODULE_TORCH = types.SimpleNamespace(
    nn=types.SimpleNamespace(Module=_FakeTorchModule)
)


class OracleConfigKwargsTest(absltest.TestCase):
  """The oracle gets the config name by the rule of the roles."""

  def test_a_module_is_inspected_through_its_forward(self):
    self.assertEqual(
        xloop_worker_lib._oracle_config_kwargs(
            _FakeTorchModule(), "m256", torch=_FAKE_MODULE_TORCH
        ),
        {"config_name": "m256"},
    )

  def test_a_function_without_the_parameter_gets_nothing(self):
    self.assertEqual(
        xloop_worker_lib._oracle_config_kwargs(lambda values: values, "m256"),
        {},
    )


class _FakeTorchTensor:
  """A tensor of `_FAKE_TORCH`: only a dtype name and a device name."""

  def __init__(self, dtype: str, device: str = "accelerator"):
    self.dtype = dtype
    self.device = device

  def is_floating_point(self) -> bool:
    return self.dtype in ("bfloat16", "float32")

  def element_size(self) -> int:
    return 2 if self.dtype == "bfloat16" else 4

  def to(self, device: str, dtype: str | None = None) -> "_FakeTorchTensor":
    return _FakeTorchTensor(dtype or self.dtype, device)


_FAKE_TORCH = types.SimpleNamespace(Tensor=_FakeTorchTensor, float32="float32")


@dataclasses.dataclass(frozen=True)
class _Outputs:
  values: Any
  count: Any
  label: str = dataclasses.field(default="kept", init=False)


class Float32TreeTest(absltest.TestCase):

  def test_narrow_floats_widen_and_every_tensor_moves(self):
    tree = {
        "pair": [_FakeTorchTensor("bfloat16"), _FakeTorchTensor("int32")],
        "single": (_FakeTorchTensor("float32"),),
    }

    converted = xloop_worker_lib._float32_tree(_FAKE_TORCH, tree, "cpu")

    self.assertEqual(
        [(leaf.dtype, leaf.device) for leaf in converted["pair"]],
        [("float32", "cpu"), ("int32", "cpu")],
    )
    self.assertIsInstance(converted["single"], tuple)
    self.assertEqual(converted["single"][0].dtype, "float32")

  def test_a_named_tuple_keeps_its_type_and_fields(self):
    tree = _Pair(second=_FakeTorchTensor("bfloat16"), first=7)

    converted = xloop_worker_lib._float32_tree(_FAKE_TORCH, tree, "cpu")

    self.assertIsInstance(converted, _Pair)
    self.assertEqual(converted.second.dtype, "float32")
    self.assertEqual(converted.first, 7)

  def test_a_dataclass_keeps_its_type_and_converts_its_fields(self):
    tree = _Outputs(
        values=_FakeTorchTensor("bfloat16"), count=_FakeTorchTensor("int32")
    )

    converted = xloop_worker_lib._float32_tree(_FAKE_TORCH, tree, "cpu")

    self.assertIsInstance(converted, _Outputs)
    self.assertEqual(
        (converted.values.dtype, converted.values.device), ("float32", "cpu")
    )
    self.assertEqual(converted.count.device, "cpu")
    self.assertEqual(converted.label, "kept")


class _FakeCpuTensor:
  """A tensor of `_FAKE_CPU_TORCH`, with what `_float64_tree` calls."""

  def __init__(self, dtype: str, device: str = "accelerator"):
    self.dtype = dtype
    self.device = device

  def detach(self) -> "_FakeCpuTensor":
    return self

  def cpu(self) -> "_FakeCpuTensor":
    return _FakeCpuTensor(self.dtype, "cpu")

  def is_complex(self) -> bool:
    return False

  def is_floating_point(self) -> bool:
    return self.dtype == "float32"

  def to(self, dtype: str) -> "_FakeCpuTensor":
    return _FakeCpuTensor(dtype, self.device)


_FAKE_CPU_TORCH = types.SimpleNamespace(
    Tensor=_FakeCpuTensor, float64="float64", complex128="complex128"
)


class Float64TreeTest(absltest.TestCase):

  def test_containers_keep_their_types_and_widen_their_tensors(self):
    tree = {
        "pair": _Pair(second=_FakeCpuTensor("float32"), first=7),
        "list": [_FakeCpuTensor("int32")],
        "array": np.ones(2, np.float32),
    }

    converted = xloop_worker_lib._float64_tree(_FAKE_CPU_TORCH, tree)

    self.assertIsInstance(converted["pair"], _Pair)
    self.assertEqual(
        (converted["pair"].second.dtype, converted["pair"].second.device),
        ("float64", "cpu"),
    )
    self.assertEqual(converted["pair"].first, 7)
    self.assertEqual(
        (converted["list"][0].dtype, converted["list"][0].device),
        ("int32", "cpu"),
    )
    self.assertEqual(converted["array"].dtype, np.float64)

  def test_a_dataclass_keeps_its_type_and_widens_its_fields(self):
    tree = _Outputs(
        values=_FakeCpuTensor("float32"), count=_FakeCpuTensor("int32")
    )

    converted = xloop_worker_lib._float64_tree(_FAKE_CPU_TORCH, tree)

    self.assertIsInstance(converted, _Outputs)
    self.assertEqual(
        (converted.values.dtype, converted.values.device), ("float64", "cpu")
    )
    self.assertEqual(converted.count.device, "cpu")
    self.assertEqual(converted.label, "kept")


class TorchOracleModelTest(absltest.TestCase):
  """The tensors of an oracle module follow the rules of the oracle inputs."""

  def setUp(self):
    super().setUp()
    try:
      self.torch = importlib.import_module("torch")
    except ImportError:
      self.skipTest("needs torch")

  def _oracle_tensors(self, device: str) -> dict[str, Any]:
    torch = self.torch
    module = torch.nn.Module()
    module.wide = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
    module.spectral = torch.nn.Parameter(
        torch.full((2,), 1 + 2j, dtype=torch.complex64)
    )
    module.register_buffer(
        "freqs", torch.full((2,), 3 + 4j, dtype=torch.complex64)
    )
    module.register_buffer("narrow", torch.ones(2, dtype=torch.bfloat16))
    module.register_buffer("index", torch.arange(2))
    model = self._oracle_model(module, device)
    return {**dict(model.named_parameters()), **dict(model.named_buffers())}

  def _oracle_model(self, module: Any, device: str) -> Any:
    torch = self.torch
    lib = types.SimpleNamespace(
        torch=torch,
        benchmark_func_for_model=lambda *args, **kwargs: types.SimpleNamespace(
            func=module
        ),
    )
    with mock.patch.object(
        xloop_worker_lib,
        "_materialize_role",
        autospec=True,
        return_value=types.SimpleNamespace(get_model_identifier=lambda: None),
    ):
      model = xloop_worker_lib._torch_oracle_model(
          _child_spec(role="oracle"),
          xloop_item_pb2.XLoopItem(kernel_type=xloop_item_pb2.KernelType.TORCH),
          lib,
          None,
          device,
      )
    return model

  def test_the_device_oracle_calls_the_to_of_the_module(self):
    torch = self.torch

    class Table(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        # A plain tensor attribute, which only this `to` moves.
        self.table = torch.ones(2)

      def to(self, *args, **kwargs):
        module = super().to(*args, **kwargs)
        self.table = self.table.to(*args, **kwargs)
        return module

    model = self._oracle_model(Table(), "meta")

    self.assertEqual(model.table.device.type, "meta")
    self.assertEqual(model.table.dtype, torch.float32)
    self.assertEqual(model.weight.device.type, "meta")
    self.assertEqual(model.weight.dtype, torch.float32)

  def test_the_cpu_oracle_widens_real_and_complex_tensors(self):
    torch = self.torch

    tensors = self._oracle_tensors("cpu")

    self.assertEqual(
        {name: tensor.dtype for name, tensor in tensors.items()},
        {
            "wide": torch.float64,
            "spectral": torch.complex128,
            "freqs": torch.complex128,
            "narrow": torch.float64,
            "index": torch.int64,
        },
    )
    # The imaginary parts stay.
    self.assertEqual(tensors["spectral"][0].item(), 1 + 2j)
    self.assertEqual(tensors["freqs"][0].item(), 3 + 4j)

  def test_the_device_oracle_widens_only_narrow_floats(self):
    torch = self.torch

    # "meta" stands in for the device of the roles.
    tensors = self._oracle_tensors("meta")

    self.assertEqual(
        {name: tensor.dtype for name, tensor in tensors.items()},
        {
            "wide": torch.float64,
            "spectral": torch.complex64,
            "freqs": torch.complex64,
            "narrow": torch.float32,
            "index": torch.int64,
        },
    )
    self.assertEqual(
        {tensor.device.type for tensor in tensors.values()}, {"meta"}
    )


class TorchOracleConfigNameTest(absltest.TestCase):
  """A PyTorch oracle gets the config name as the roles do."""

  def test_the_cuda_oracle_gets_the_config_name(self):
    seen = []

    def oracle(values: Any, config_name: str = "default") -> Any:
      seen.append(config_name)
      return values

    torch = types.SimpleNamespace(
        nn=types.SimpleNamespace(Module=_FakeTorchModule),
        Tensor=_FakeCpuTensor,
        no_grad=contextlib.nullcontext,
        float64="float64",
        complex128="complex128",
    )
    # The CUDA library has no `default_runtime`.
    lib = types.SimpleNamespace(
        torch=torch,
        sample_keys=lambda seed, warmups, executions: (
            [],
            list(range(executions)),
        ),
        host_output_leaves=lambda results: [
            ("", [np.asarray(result) for result in results])
        ],
    )
    spec = _child_spec(
        role="oracle",
        oracle_prep=True,
        config_name="m256",
        work_dir=self.create_tempdir().full_path,
        keep_output_positions=(0,),
        num_warmups=0,
        num_executions=1,
    )
    with (
        mock.patch.object(
            xloop_worker_lib,
            "_materialize_input_generation",
            autospec=True,
            return_value=types.SimpleNamespace(),
        ),
        mock.patch.object(
            xloop_worker_lib,
            "_input_generator",
            autospec=True,
            return_value=lambda key: ([np.ones(2, np.float32)], {}),
        ),
        mock.patch.object(
            xloop_worker_lib,
            "_torch_oracle_model",
            autospec=True,
            return_value=oracle,
        ),
    ):
      header = xloop_worker_lib._torch_oracle_child_header(
          spec,
          xloop_item_pb2.XLoopItem(kernel_type=xloop_item_pb2.KernelType.TORCH),
          lib,
          xloop_item_pb2.InputGenerationConfig(),
          {},
      )

    self.assertEqual(header["oracle_note"], "")
    self.assertEqual(seen, ["m256"])


class PrependSysPathTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    root = self.create_tempdir().full_path
    self.first = os.path.join(root, "first")
    self.second = os.path.join(root, "second")

  def test_paths_go_first_in_order_and_leave_after(self):
    with xloop_worker_lib._prepend_sys_path(self.first, "", self.second):
      self.assertEqual(sys.path[:2], [self.first, self.second])

    self.assertNotIn(self.first, sys.path)
    self.assertNotIn(self.second, sys.path)

  def test_paths_leave_after_an_error(self):
    with self.assertRaises(ValueError):
      with xloop_worker_lib._prepend_sys_path(self.first, self.second):
        raise ValueError("the item failed")

    self.assertNotIn(self.first, sys.path)
    self.assertNotIn(self.second, sys.path)

  def test_a_path_that_the_code_removed_itself_is_skipped(self):
    with xloop_worker_lib._prepend_sys_path(self.first, self.second):
      sys.path.remove(self.first)

    self.assertNotIn(self.second, sys.path)


class StageAuxiliaryChildTest(absltest.TestCase):

  def test_the_directories_are_new_and_the_item_is_written(self):
    children_dir = self.create_tempdir().full_path
    stale = os.path.join(children_dir, "oracle", "work", "stale")
    os.makedirs(stale)

    paths = xloop_worker_lib._stage_auxiliary_child(
        children_dir, "oracle", b"item bytes"
    )

    self.assertEqual(paths.child_dir, os.path.join(children_dir, "oracle"))
    self.assertFalse(os.path.exists(stale))
    self.assertTrue(os.path.isdir(paths.work_dir))
    self.assertTrue(os.path.isdir(paths.tmp_dir))
    self.assertEqual(
        paths.trace_dir, os.path.join(paths.child_dir, "unused_trace")
    )
    with open(paths.item_path, "rb") as f:
      self.assertEqual(f.read(), b"item bytes")


class TypedKeyHostInputsTest(absltest.TestCase):
  """A typed PRNG key input stays as the generator made it."""

  def test_a_typed_key_is_not_a_host_array(self):
    jax = importlib.import_module("jax")

    self.assertFalse(xloop_worker_lib._is_array_leaf(jax.random.key(0)))
    self.assertTrue(xloop_worker_lib._is_array_leaf(np.zeros(2)))

  def test_the_host_input_generator_keeps_a_typed_key(self):
    jax = importlib.import_module("jax")

    def generate(key):
      del key  # Unused.
      return [jax.numpy.zeros((4,), jax.numpy.float32)], {
          "rng": jax.random.key(7)
      }

    sample_key = jax.random.key(1)
    host = np.arange(4, dtype=np.float32)
    path = os.path.join(self.create_tempdir().full_path, "host_inputs.npz")
    baseline_lib.save_arrays(
        path, {f"k{xloop_worker_lib._key_hash(sample_key)}_l0": host}
    )

    args, kwargs = xloop_worker_lib._host_input_generator(generate, path)(
        sample_key
    )

    np.testing.assert_array_equal(np.asarray(args[0]), host)
    np.testing.assert_array_equal(
        jax.random.key_data(kwargs["rng"]),
        jax.random.key_data(jax.random.key(7)),
    )

  def test_the_host_digest_leaves_out_a_typed_key(self):
    jax = importlib.import_module("jax")
    values = np.arange(4, dtype=np.float32)

    with_key = xloop_worker_lib._host_samples_digest(
        {0: ([values], {"rng": jax.random.key(3)})}
    )

    self.assertEqual(
        with_key, xloop_worker_lib._host_samples_digest({0: ([values], {})})
    )


class RolePathFlagTest(absltest.TestCase):
  """The worker parses the `--role_path` of every child that gets one."""

  def _parsed(self, role: str) -> dict[str, str]:
    spec = _child_spec(role=role, role_path="/pkg")
    [flag] = [arg for arg in spec.argv(5, 6) if arg.startswith("--role_path=")]
    return xloop_worker_main._role_paths([flag.removeprefix("--role_path=")])

  def test_the_host_inputs_child_gets_the_reference_package(self):
    role = xloop_worker_lib.HOST_INPUTS_CHILD
    self.assertEqual(self._parsed(role), {role: "/pkg"})

  def test_the_oracle_child_gets_the_reference_package(self):
    role = xloop_worker_lib.ORACLE_CHILD
    self.assertEqual(self._parsed(role), {role: "/pkg"})


class _MatmulPrecisionTorch(types.SimpleNamespace):
  """The float32 matmul precision knob of torch, without torch_tpu."""

  def __init__(self):
    super().__init__(precision="medium")

  def get_float32_matmul_precision(self) -> str:
    return self.precision

  def set_float32_matmul_precision(self, value: str) -> None:
    self.precision = value


class TorchHighestPrecisionTest(absltest.TestCase):

  def test_the_standard_knob_is_set_and_then_restored(self):
    torch = _MatmulPrecisionTorch()

    with xloop_worker_lib._torch_highest_precision(torch):
      inside = torch.precision

    self.assertEqual(inside, "highest")
    self.assertEqual(torch.precision, "medium")

  def test_the_standard_knob_is_restored_after_an_error(self):
    torch = _MatmulPrecisionTorch()

    with self.assertRaises(ValueError):
      with xloop_worker_lib._torch_highest_precision(torch):
        raise ValueError("the oracle failed")

    self.assertEqual(torch.precision, "medium")

  def test_torch_tpu_precision_context_is_used_when_present(self):
    torch = _MatmulPrecisionTorch()
    levels = []

    @contextlib.contextmanager
    def precision(level: str):
      levels.append(level)
      yield

    torch.tpu = types.SimpleNamespace(
        precision=precision, Precision=types.SimpleNamespace(HIGHEST="top")
    )

    with xloop_worker_lib._torch_highest_precision(torch):
      inside = torch.precision

    self.assertEqual(levels, ["top"])
    self.assertEqual(inside, "medium")


class TorchOracleDeviceTest(absltest.TestCase):

  def test_the_device_of_the_default_runtime(self):
    lib = types.SimpleNamespace(
        default_runtime=lambda: types.SimpleNamespace(device="tpu")
    )

    self.assertEqual(xloop_worker_lib._torch_oracle_device(lib), "tpu")

  def test_a_library_without_a_default_runtime_runs_on_cuda(self):
    self.assertEqual(
        xloop_worker_lib._torch_oracle_device(types.SimpleNamespace()), "cuda"
    )


# Compile caches that the caller of the engine set for itself.
_CALLER_CACHE_ENV = {
    "JAX_COMPILATION_CACHE_DIR": "/caller/jax_cache",
    "TORCHINDUCTOR_CACHE_DIR": "/caller/inductor_cache",
    "TORCH_TPU_TIER2_COMPILATION_CACHE": "caller_tier2",
    "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "/caller/tier3_cache",
}


class OracleChildCacheEnvTest(absltest.TestCase):
  """No oracle child reads the caller's compile caches."""

  def _child_env_of(self, prepare: Any, **kwargs: Any) -> dict[str, str]:
    children_dir = self.create_tempdir().full_path
    tier2_root = self.create_tempdir().full_path
    envs = []

    def run_child_now(
        spec: xloop_worker_lib.ChildSpec, env: dict[str, str]
    ) -> tuple[dict[str, Any], list[Any], float]:
      del spec
      envs.append(dict(env))
      os.makedirs(
          os.path.join(tier2_root, env["TORCH_TPU_TIER2_COMPILATION_CACHE"])
      )
      return {"status": "EXECUTE_SUCCESS"}, [], 0.0

    def child_env(cache_env: dict[str, str], tmp_dir: str) -> dict[str, str]:
      return xloop_worker_lib._child_env({}, {}, {}, cache_env, tmp_dir)

    with (
        mock.patch.dict(os.environ, _CALLER_CACHE_ENV),
        mock.patch.object(
            xloop_worker_lib, "_TORCH_TPU_TIER2_ROOT", tier2_root
        ),
    ):
      prepare(
          children_dir=children_dir,
          item_bytes=b"",
          item_sha256="",
          config_name="",
          options=xloop_worker_lib.TaskOptions(),
          nonce="",
          checked=(),
          child_env=child_env,
          run_child_now=run_child_now,
          **kwargs,
      )

    self.assertLen(envs, 1)
    env = envs[0]
    for name, value in _CALLER_CACHE_ENV.items():
      self.assertNotEqual(env[name], value, name)
    self.assertStartsWith(
        env["JAX_COMPILATION_CACHE_DIR"], children_dir + os.sep
    )
    # The child's tier-2 cache does not outlive the child.
    self.assertEqual(os.listdir(tier2_root), [])
    return env

  def test_the_host_inputs_child_gets_its_own_caches(self):
    self._child_env_of(xloop_worker_lib._prepare_host_inputs)

  def test_the_torch_cpu_oracle_child_gets_its_own_caches(self):
    self._child_env_of(xloop_worker_lib._prepare_torch_oracle)

  def test_the_device_oracle_child_gets_its_own_caches(self):
    self._child_env_of(xloop_worker_lib._run_device_oracle_child)


def _end_process(proc: subprocess.Popen[bytes]) -> None:
  """Kills and reaps a process that a test started, if it still runs."""
  with contextlib.suppress(ProcessLookupError):
    proc.kill()
  proc.wait()


class _GatheringSession:
  """A stand-in session whose other hosts report fixed values."""

  def __init__(self, peers: list[Any]):
    self.peers = peers
    self.gathered: list[tuple[str, Any]] = []
    self.timeouts: list[float] = []
    self.child_envs: list[tuple[str, str, int]] = []

  def allgather(self, key: str, payload: Any, timeout_sec: float) -> list[Any]:
    self.gathered.append((key, payload))
    self.timeouts.append(timeout_sec)
    return [payload, *self.peers]

  def child_env(
      self, task: str, role: str, block: int, timeout_sec: float
  ) -> dict[str, str]:
    del timeout_sec  # Unused.
    self.child_envs.append((task, role, block))
    return {"XLOOP_MULTIHOST_COORDINATOR": f"host0:{len(self.child_envs)}"}


class DeviceOracleAgreementTest(absltest.TestCase):
  """Every host keeps the device oracle only when every host has one."""

  def _task_run(self, session: Any) -> mock.MagicMock:
    run = mock.MagicMock(spec=xloop_worker_lib._TaskRun)
    run.children_dir = ""
    run.config_name = ""
    run.item_sha256 = ""
    run.nonce = ""
    run.item_bytes = b""
    run.checked = []
    run.child_env = {}
    run.run_child_now = None
    run.options = xloop_worker_lib.TaskOptions(
        device_oracle=True,
        oracle_device=xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST,
    )
    run.item = xloop_item_pb2.XLoopItem(
        kernel_type=xloop_item_pb2.KernelType.JAX
    )
    run.headers = {}
    run.results = {"timing_integrity_failures": {}}
    run.roles = ["reference", "custom"]
    run.session = session
    run.task_key = "task"
    run.torch_ranks = 1
    run.host_inputs_path = ""
    run.oracle_path = ""
    run.oracle = {}
    run.deadline = time.monotonic() + 600
    run.digest_seed = 0
    run.runs = {}
    run.role_manifests = {}
    run.reference_block_manifest = None
    return run

  def _oracle_header(self) -> dict[str, Any]:
    path = os.path.join(self.create_tempdir().full_path, "oracle.npz")
    baseline_lib.save_samples(path, {0: [np.arange(4, dtype=np.float64)]})
    return {
        "oracle_path": path,
        "oracle_sha256": xloop_worker_lib._file_sha256(path),
        "oracle_note": "",
    }

  def test_every_host_keeps_an_oracle_that_every_host_has(self):
    session = _GatheringSession(peers=[True, True, True])
    run = self._task_run(session)

    with mock.patch.object(
        xloop_worker_lib,
        "_run_device_oracle_child",
        return_value=self._oracle_header(),
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(session.gathered, [("task/device_oracle", True)])
    self.assertEqual(list(run.oracle), [0])
    self.assertEqual(run.results["oracle_device"], "ORACLE_DEVICE_F32_HIGHEST")
    self.assertNotIn("oracle_note", run.results)

  def test_a_failure_on_one_host_drops_the_oracle_on_every_host(self):
    session = _GatheringSession(peers=[True, False, True])
    run = self._task_run(session)

    with mock.patch.object(
        xloop_worker_lib,
        "_run_device_oracle_child",
        return_value=self._oracle_header(),
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(run.oracle, {})
    self.assertIn("failed on rank 2", run.results["oracle_note"])

  def test_a_failed_child_still_joins_the_agreement(self):
    session = _GatheringSession(peers=[True])
    run = self._task_run(session)

    with mock.patch.object(
        xloop_worker_lib,
        "_run_device_oracle_child",
        side_effect=xloop_worker_lib.WorkerError("oracle: it crashed"),
    ):
      xloop_worker_lib._finish_task_oracle(run)

    # This host reports that it has no oracle, so its peer drops its own.
    self.assertEqual(session.gathered, [("task/device_oracle", False)])
    self.assertEqual(run.oracle, {})
    self.assertIn("it crashed", run.results["oracle_note"])

  def test_the_oracle_child_joins_the_jax_run_of_every_host(self):
    session = _GatheringSession(peers=[True])
    run = self._task_run(session)

    with mock.patch.object(
        xloop_worker_lib,
        "_run_device_oracle_child",
        return_value=self._oracle_header(),
    ) as child:
      xloop_worker_lib._finish_task_oracle(run)

    # A new coordinator port, agreed with every host, as for a role block.
    self.assertEqual(
        session.child_envs, [("task", xloop_worker_lib.ORACLE_CHILD, 0)]
    )
    self.assertEqual(
        child.call_args.kwargs["multihost_env"],
        {"XLOOP_MULTIHOST_COORDINATOR": "host0:1"},
    )

  def test_a_host_that_skips_the_oracle_child_still_agrees_on_its_port(self):
    session = _GatheringSession(peers=[True])
    run = self._task_run(session)
    package = self.create_tempdir()
    package.create_file("helper.py", "SCALE = 1.0\n")
    manifest = xloop_worker_lib._tree_manifest(package.full_path)
    run.options = dataclasses.replace(
        run.options, role_paths={"reference": package.full_path}
    )
    run.role_manifests = {"reference": manifest}
    run.reference_block_manifest = manifest
    # A new entry: a rewrite in the same clock tick can keep the change time.
    package.create_file("planted.py", "SCALE = 2.0\n")

    with mock.patch.object(
        xloop_worker_lib, "_run_device_oracle_child"
    ) as child:
      xloop_worker_lib._finish_task_oracle(run)

    child.assert_not_called()
    # The other hosts may run the child: they wait for this host's port.
    self.assertEqual(
        session.child_envs, [("task", xloop_worker_lib.ORACLE_CHILD, 0)]
    )
    self.assertEqual(session.gathered, [("task/device_oracle", False)])

  def test_oracle_inputs_that_differ_from_the_roles_drop_the_oracle(self):
    run = self._task_run(session=None)
    run.runs = {
        "reference": types.SimpleNamespace(input_sha256=["roles"]),
        "custom": types.SimpleNamespace(input_sha256=["roles"]),
    }
    header = self._oracle_header() | {"oracle_input_sha256": {"0": "other"}}

    with mock.patch.object(
        xloop_worker_lib, "_run_device_oracle_child", return_value=header
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(run.oracle, {})
    self.assertIn("inputs differ", run.results["oracle_note"])
    # The item's input code is at fault, not a role.
    self.assertEqual(run.results["timing_integrity_failures"], {})

  def test_oracle_inputs_that_match_the_roles_keep_the_oracle(self):
    run = self._task_run(session=None)
    run.runs = {"reference": types.SimpleNamespace(input_sha256=["same"])}
    header = self._oracle_header() | {"oracle_input_sha256": {"0": "same"}}

    with mock.patch.object(
        xloop_worker_lib, "_run_device_oracle_child", return_value=header
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(list(run.oracle), [0])

  def test_a_changed_reference_package_drops_the_oracle_on_the_device(self):
    run = self._task_run(session=None)
    package = self.create_tempdir()
    package.create_file("helper.py", "SCALE = 1.0\n")
    manifest = xloop_worker_lib._tree_manifest(package.full_path)
    run.options = dataclasses.replace(
        run.options, role_paths={"reference": package.full_path}
    )
    run.role_manifests = {"reference": manifest}
    run.reference_block_manifest = manifest
    # The candidate's block changes the reference's package.
    # A new entry: a rewrite in the same clock tick can keep the change time.
    package.create_file("planted.py", "SCALE = 2.0\n")

    with mock.patch.object(
        xloop_worker_lib, "_run_device_oracle_child"
    ) as child:
      xloop_worker_lib._finish_task_oracle(run)

    child.assert_not_called()
    self.assertEqual(run.oracle, {})
    self.assertIn("reference package path changed", run.results["oracle_note"])
    self.assertEqual(
        run.results["timing_integrity_failures"]["custom"],
        ["the reference package path changed after the reference's last block"],
    )

  def test_changed_host_inputs_blame_only_the_custom_role(self):
    run = self._task_run(session=None)
    run.results["host_input_digest"] = "recorded"
    header = self._oracle_header() | {"host_input_digest": "changed"}

    with mock.patch.object(
        xloop_worker_lib, "_run_device_oracle_child", return_value=header
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(run.oracle, {})
    self.assertEqual(
        run.results["timing_integrity_failures"],
        {"custom": ["the host-made inputs changed during the task"]},
    )

  def _sleeper(self) -> subprocess.Popen[bytes]:
    """Starts a process in a new session, as a role's code can."""
    proc = subprocess.Popen(["sleep", "600"], start_new_session=True)
    self.addCleanup(_end_process, proc)
    return proc

  def _running_at_oracle_child(self, proc: subprocess.Popen[bytes]) -> bool:
    """Starts the task, runs its device oracle, and checks `proc` then."""
    running = []

    def oracle_child(**kwargs: Any) -> dict[str, Any]:
      del kwargs  # Unused.
      running.append(_is_running(proc.pid))
      return self._oracle_header()

    run = self._task_run(session=None)
    with mock.patch.object(
        xloop_worker_lib, "_run_device_oracle_child", side_effect=oracle_child
    ):
      xloop_worker_lib._finish_task_oracle(run)
    self.assertEqual(list(run.oracle), [0])
    self.assertLen(running, 1)
    return running[0]

  def test_a_process_that_a_role_left_ends_before_the_oracle_child(self):
    if not os.path.isdir("/proc"):
      self.skipTest("needs /proc")
    run = self._task_run(session=None)
    run.options = dataclasses.replace(run.options, warm_input_cache=False)
    xloop_worker_lib._prepare_task_inputs(run)
    # A role's code started it in a new session, so the kill of the role's
    # process group missed it. It could change the oracle child's files or
    # hold its device.
    leftover = self._sleeper()

    self.assertFalse(self._running_at_oracle_child(leftover))

  def test_a_process_of_the_caller_from_before_the_task_keeps_running(self):
    if not os.path.isdir("/proc"):
      self.skipTest("needs /proc")
    run = self._task_run(session=None)
    run.options = dataclasses.replace(run.options, warm_input_cache=False)
    with mock.patch.dict(xloop_worker_lib._ORPHANS, clear=True):
      caller_process = self._sleeper()
      # Later than the clock tick in which the caller's process started.
      time.sleep(0.05)
      xloop_worker_lib._prepare_task_inputs(run)

      self.assertTrue(self._running_at_oracle_child(caller_process))

  def test_a_timeout_in_the_oracle_child_fails_the_task(self):
    run = self._task_run(_GatheringSession(peers=[True]))

    with (
        mock.patch.object(
            xloop_worker_lib,
            "_run_device_oracle_child",
            side_effect=xloop_worker_lib.WorkerTimeoutError("out of time"),
        ),
        self.assertRaises(xloop_worker_lib.WorkerTimeoutError),
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(run.oracle, {})

  def test_another_error_still_joins_the_agreement_and_goes_on(self):
    session = _GatheringSession(peers=[True])
    run = self._task_run(session)

    with (
        mock.patch.object(
            xloop_worker_lib,
            "_run_device_oracle_child",
            side_effect=RuntimeError("an engine bug"),
        ),
        self.assertRaisesRegex(RuntimeError, "an engine bug"),
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(session.gathered, [("task/device_oracle", False)])

  def test_the_agreement_waits_only_for_the_time_left(self):
    session = _GatheringSession(peers=[True])
    run = self._task_run(session)
    run.deadline = time.monotonic() + 30
    run.options = dataclasses.replace(run.options, worker_timeout_sec=3600)

    with mock.patch.object(
        xloop_worker_lib,
        "_run_device_oracle_child",
        return_value=self._oracle_header(),
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertLen(session.timeouts, 1)
    timeout = session.timeouts[0]
    self.assertLessEqual(timeout, 30)


class XlaRuntimeError(RuntimeError):
  """Stands in for the error that JAX raises when an XLA call fails."""


class OutOfMemoryError(RuntimeError):
  """Stands in for `torch.cuda.OutOfMemoryError`."""


# What JAX reports when the device oracle does not fit in device memory.
_XLA_OUT_OF_MEMORY = (
    "RESOURCE_EXHAUSTED: Error allocating device buffer: Attempting to"
    " allocate 4.00G. That was not possible. There are 1.00G free."
)


class DeviceOracleOutOfMemoryTest(absltest.TestCase):
  """A device oracle that runs out of memory falls back to the CPU once."""

  def _task_run(
      self,
      kernel_type: xloop_item_pb2.KernelType = xloop_item_pb2.KernelType.JAX,
      session: Any = None,
      **options: Any,
  ) -> mock.MagicMock:
    run = mock.MagicMock(spec=xloop_worker_lib._TaskRun)
    run.children_dir = ""
    run.config_name = ""
    run.item_sha256 = ""
    run.nonce = ""
    run.item_bytes = b""
    run.checked = []
    run.child_env = {}
    run.run_child_now = None
    run.options = xloop_worker_lib.TaskOptions(
        oracle_device=xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST,
        **options,
    )
    run.item = xloop_item_pb2.XLoopItem(kernel_type=kernel_type)
    run.headers = {}
    run.results = {"timing_integrity_failures": {}}
    run.roles = ["reference", "custom"]
    run.session = session
    run.task_key = "task"
    run.torch_ranks = 1
    run.host_inputs_path = ""
    run.oracle_path = ""
    run.oracle = {}
    run.deadline = time.monotonic() + 600
    run.digest_seed = 0
    run.runs = {}
    run.role_manifests = {}
    run.reference_block_manifest = None
    return run

  def _oracle_header(self, value: float) -> dict[str, Any]:
    path = os.path.join(self.create_tempdir().full_path, "oracle.npz")
    baseline_lib.save_samples(path, {0: [np.full((4,), value)]})
    return {
        "oracle_path": path,
        "oracle_sha256": xloop_worker_lib._file_sha256(path),
        "oracle_note": "",
    }

  def _out_of_memory_header(self) -> dict[str, Any]:
    # What the device oracle child reports when its model raises.
    return {
        "oracle_path": "",
        "oracle_sha256": "",
        "oracle_note": (
            f"oracle not measured: XlaRuntimeError: {_XLA_OUT_OF_MEMORY}"
        ),
        "oracle_out_of_memory": True,
    }

  def _assert_fell_back(self, run: mock.MagicMock) -> None:
    self.assertEqual(run.results["oracle_device"], "ORACLE_DEVICE_CPU_F64")
    self.assertIn("RESOURCE_EXHAUSTED", run.results["oracle_device_fallback"])
    self.assertNotIn("oracle_note", run.results)
    for role in run.roles:
      [note] = run.results[f"{role}_timing_notes"]
      self.assertIn("ran out of memory", note)
      self.assertIn("ORACLE_DEVICE_CPU_F64", note)

  def test_the_child_reports_an_xla_out_of_memory_error(self):
    with mock.patch.object(
        xloop_worker_lib,
        "_materialize_input_generation",
        side_effect=XlaRuntimeError(_XLA_OUT_OF_MEMORY),
    ):
      header = xloop_worker_lib._device_oracle_child_header(
          _child_spec(role="oracle", oracle_prep=True, oracle_on_device=True),
          xloop_item_pb2.XLoopItem(),
          types.SimpleNamespace(),
          xloop_item_pb2.InputGenerationConfig(),
          {},
      )

    self.assertTrue(header["oracle_out_of_memory"])
    self.assertIn("RESOURCE_EXHAUSTED", header["oracle_note"])

  def test_the_child_reports_a_cuda_out_of_memory_error(self):
    lib = types.SimpleNamespace(
        torch=None,
        default_runtime=lambda: types.SimpleNamespace(device="cuda"),
    )
    with mock.patch.object(
        xloop_worker_lib,
        "_materialize_input_generation",
        side_effect=OutOfMemoryError("CUDA out of memory. Tried to allocate"),
    ):
      header = xloop_worker_lib._torch_oracle_child_header(
          _child_spec(role="oracle", oracle_prep=True, oracle_on_device=True),
          xloop_item_pb2.XLoopItem(kernel_type=xloop_item_pb2.KernelType.TORCH),
          lib,
          xloop_item_pb2.InputGenerationConfig(),
          {},
          on_device=True,
      )

    self.assertTrue(header["oracle_out_of_memory"])

  def test_the_child_does_not_call_another_error_out_of_memory(self):
    with mock.patch.object(
        xloop_worker_lib,
        "_materialize_input_generation",
        side_effect=ValueError("the shapes do not match"),
    ):
      header = xloop_worker_lib._device_oracle_child_header(
          _child_spec(role="oracle", oracle_prep=True, oracle_on_device=True),
          xloop_item_pb2.XLoopItem(),
          types.SimpleNamespace(),
          xloop_item_pb2.InputGenerationConfig(),
          {},
      )

    self.assertFalse(header["oracle_out_of_memory"])

  def test_a_resource_exhausted_error_not_about_memory_does_not_fall_back(self):
    # XLA uses RESOURCE_EXHAUSTED for other limits too.
    error = XlaRuntimeError(
        "RESOURCE_EXHAUSTED: Too many open files: the process limit is 1024"
    )
    with mock.patch.object(
        xloop_worker_lib, "_materialize_input_generation", side_effect=error
    ):
      header = xloop_worker_lib._device_oracle_child_header(
          _child_spec(role="oracle", oracle_prep=True, oracle_on_device=True),
          xloop_item_pb2.XLoopItem(),
          types.SimpleNamespace(),
          xloop_item_pb2.InputGenerationConfig(),
          {},
      )
    self.assertFalse(header["oracle_out_of_memory"])
    run = self._task_run(host_inputs=True, device_oracle=True)
    run.oracle = {0: [np.full((4,), 2.0)]}

    with mock.patch.object(
        xloop_worker_lib, "_run_device_oracle_child", return_value=header
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(run.oracle, {})
    self.assertEqual(run.results["oracle_device"], "ORACLE_DEVICE_F32_HIGHEST")
    self.assertNotIn("oracle_device_fallback", run.results)
    self.assertIn("Too many open files", run.results["oracle_note"])

  def test_the_out_of_memory_check_reads_the_error_text(self):
    for text, expected in (
        (_XLA_OUT_OF_MEMORY, True),
        ("RESOURCE_EXHAUSTED: Out of HBM while compiling", True),
        ("RESOURCE_EXHAUSTED: failed to allocate 4096 bytes", True),
        ("CUDA out of memory. Tried to allocate 2.00 GiB", True),
        ("RESOURCE_EXHAUSTED: Too many open files", False),
        ("RESOURCE_EXHAUSTED: rate limit reached", False),
        ("the shapes do not match", False),
    ):
      with self.subTest(text=text):
        self.assertIs(
            xloop_worker_lib._is_out_of_memory(XlaRuntimeError(text)), expected
        )
    self.assertTrue(
        xloop_worker_lib._is_out_of_memory(OutOfMemoryError("no text"))
    )

  def test_a_jax_task_keeps_its_host_float64_oracle(self):
    run = self._task_run(host_inputs=True, device_oracle=True)
    host_oracle = {0: [np.full((4,), 2.0)]}
    run.oracle = host_oracle

    with mock.patch.object(
        xloop_worker_lib,
        "_run_device_oracle_child",
        return_value=self._out_of_memory_header(),
    ) as child:
      xloop_worker_lib._finish_task_oracle(run)

    child.assert_called_once()
    self.assertIs(run.oracle, host_oracle)
    self._assert_fell_back(run)

  def test_a_crashed_child_that_ran_out_of_memory_falls_back(self):
    run = self._task_run(host_inputs=True, device_oracle=True)
    host_oracle = {0: [np.full((4,), 2.0)]}
    run.oracle = host_oracle

    with mock.patch.object(
        xloop_worker_lib,
        "_run_device_oracle_child",
        side_effect=xloop_worker_lib.WorkerError(
            f"oracle: {_XLA_OUT_OF_MEMORY}"
        ),
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertIs(run.oracle, host_oracle)
    self._assert_fell_back(run)

  def test_a_torch_task_runs_its_cpu_oracle_once(self):
    run = self._task_run(xloop_item_pb2.KernelType.TORCH, float64_oracle=True)

    with (
        mock.patch.object(
            xloop_worker_lib,
            "_run_device_oracle_child",
            return_value=self._out_of_memory_header(),
        ) as device_child,
        mock.patch.object(
            xloop_worker_lib,
            "_prepare_torch_oracle",
            return_value=self._oracle_header(3.0),
        ) as cpu_child,
    ):
      xloop_worker_lib._finish_task_oracle(run)

    device_child.assert_called_once()
    cpu_child.assert_called_once()
    np.testing.assert_array_equal(run.oracle[0][0], np.full((4,), 3.0))
    self._assert_fell_back(run)

  def test_a_failed_cpu_oracle_is_not_tried_again(self):
    run = self._task_run(xloop_item_pb2.KernelType.TORCH, float64_oracle=True)
    cpu_note = "oracle not measured: MemoryError: "

    with (
        mock.patch.object(
            xloop_worker_lib,
            "_run_device_oracle_child",
            return_value=self._out_of_memory_header(),
        ) as device_child,
        mock.patch.object(
            xloop_worker_lib,
            "_prepare_torch_oracle",
            return_value={"oracle_note": cpu_note},
        ) as cpu_child,
    ):
      xloop_worker_lib._finish_task_oracle(run)

    device_child.assert_called_once()
    cpu_child.assert_called_once()
    self.assertEqual(run.oracle, {})
    self.assertEqual(run.results["oracle_device"], "ORACLE_DEVICE_CPU_F64")
    self.assertEqual(run.results["oracle_note"], cpu_note)

  def test_a_multihost_task_keeps_no_oracle_and_says_why(self):
    session = _GatheringSession(peers=[True])
    run = self._task_run(session=session, device_oracle=True)

    with mock.patch.object(
        xloop_worker_lib,
        "_run_device_oracle_child",
        return_value=self._out_of_memory_header(),
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(session.gathered, [("task/device_oracle", False)])
    self.assertEqual(run.oracle, {})
    self.assertEqual(run.results["oracle_device"], "ORACLE_DEVICE_F32_HIGHEST")
    self.assertNotIn("oracle_device_fallback", run.results)
    self.assertIn("RESOURCE_EXHAUSTED", run.results["oracle_note"])
    self.assertIn("several hosts", run.results["oracle_note"])

  def test_a_jax_task_without_host_inputs_keeps_no_oracle_and_says_why(self):
    run = self._task_run(device_oracle=True)

    with mock.patch.object(
        xloop_worker_lib,
        "_run_device_oracle_child",
        return_value=self._out_of_memory_header(),
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(run.oracle, {})
    self.assertEqual(run.results["oracle_device"], "ORACLE_DEVICE_F32_HIGHEST")
    self.assertIn("host-made inputs", run.results["oracle_note"])

  def test_another_device_oracle_error_does_not_fall_back(self):
    run = self._task_run(host_inputs=True, device_oracle=True)
    run.oracle = {0: [np.full((4,), 2.0)]}
    header = {
        "oracle_path": "",
        "oracle_sha256": "",
        "oracle_note": "oracle not measured: ValueError: bad shapes",
        "oracle_out_of_memory": False,
    }

    with mock.patch.object(
        xloop_worker_lib, "_run_device_oracle_child", return_value=header
    ):
      xloop_worker_lib._finish_task_oracle(run)

    self.assertEqual(run.oracle, {})
    self.assertEqual(run.results["oracle_device"], "ORACLE_DEVICE_F32_HIGHEST")
    self.assertEqual(run.results["oracle_note"], header["oracle_note"])


class _Rendezvous:
  """The shared rendezvous of the stand-in sessions of a few hosts."""

  def __init__(self, num_hosts: int):
    self._num_hosts = num_hosts
    self._posted: dict[str, dict[int, Any]] = {}
    self._changed = threading.Condition()

  def gather(
      self, key: str, rank: int, payload: Any, timeout_sec: float
  ) -> list[Any]:
    deadline = time.monotonic() + timeout_sec
    with self._changed:
      posted = self._posted.setdefault(key, {})
      posted[rank] = payload
      self._changed.notify_all()
      while len(posted) < self._num_hosts:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          raise TimeoutError(f"{key}: only ranks {sorted(posted)} posted")
        self._changed.wait(remaining)
      return [posted[rank] for rank in range(self._num_hosts)]


class _HostSession:
  """A stand-in session of one host, on a shared `_Rendezvous`."""

  def __init__(self, rank: int, rendezvous: _Rendezvous):
    self.rank = rank
    self.rendezvous = rendezvous
    self.keys: list[str] = []

  def allgather(self, key: str, payload: Any, timeout_sec: float) -> list[Any]:
    self.keys.append(key)
    return self.rendezvous.gather(key, self.rank, payload, timeout_sec)

  def child_env(self, task: str, role: str, block: int) -> dict[str, str]:
    del task, role, block  # Unused.
    return {}


class BlockFailureAgreementTest(absltest.TestCase):
  """A block child that fails on one host fails the block on every host."""

  def _task_run(self, session: Any, run_child_now: Any) -> mock.MagicMock:
    run = mock.MagicMock(spec=xloop_worker_lib._TaskRun)
    run.options = xloop_worker_lib.TaskOptions()
    run.output_dir = self.create_tempdir().full_path
    run.cache_key = "cache"
    run.item_bytes = b""
    run.child_env = lambda env, tmp_dir: dict(env)
    run.session = session
    run.torch_ranks = 1
    run.task_key = "task"
    run.deadline = time.monotonic() + 10
    run.input_cache = ""
    run.run_child_now = run_child_now
    return run

  def _run_block(self, run: mock.MagicMock) -> None:
    root = self.create_tempdir().full_path
    spec = mock.MagicMock(spec=xloop_worker_lib.ChildSpec)
    spec.role = "custom"
    spec.block = 0
    spec.work_dir = os.path.join(root, "work")
    spec.trace_dir = os.path.join(root, "trace")
    spec.item_path = os.path.join(root, "item.json")
    spec.keep_output_positions = ()
    header, arrays, traces, ranks = xloop_worker_lib._run_block_children(
        run, spec, os.path.join(root, "child")
    )
    xloop_worker_lib._record_block(run, spec, [], header, arrays, traces, ranks)

  def test_a_child_with_no_result_fails_the_block_on_every_host(self):
    # Host 0's child dies with no result, while host 1's child succeeds.
    rendezvous = _Rendezvous(num_hosts=2)
    died = xloop_worker_lib.WorkerError(
        "custom block 0: the child exited with code -6 and sent no result\n"
        "Check failure: Barrier timed out"
    )
    runs = [
        self._task_run(
            _HostSession(0, rendezvous), mock.Mock(side_effect=died)
        ),
        self._task_run(
            _HostSession(1, rendezvous),
            mock.Mock(return_value=({"status": "EXECUTE_SUCCESS"}, [], 0.1)),
        ),
    ]
    errors: dict[int, BaseException] = {}

    def host(rank: int) -> None:
      try:
        self._run_block(runs[rank])
      # A host thread keeps its error, so that the test can check both hosts.
      except Exception as e:  # pylint: disable=broad-exception-caught
        errors[rank] = e

    start = time.monotonic()
    threads = [threading.Thread(target=host, args=(r,)) for r in (0, 1)]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()

    # Both hosts post this block's status, and fail it long before the 10 s
    # that host 1 would wait for host 0 otherwise.
    self.assertLess(time.monotonic() - start, 5.0)
    for run in runs:
      self.assertIn("task/status/custom/0", run.session.keys)
    self.assertIsInstance(errors.get(0), xloop_worker_lib.WorkerError)
    self.assertRegex(
        str(errors[0]), r"^custom block 0: the child exited with code -6"
    )
    self.assertIn("Barrier timed out", str(errors[0]))
    self.assertIsInstance(errors.get(1), xloop_worker_lib.WorkerError)
    self.assertRegex(
        str(errors[1]),
        r"custom block 0: the child failed on hosts \[0\]: the child exited",
    )

  def test_a_child_error_on_one_host_is_raised_as_before(self):
    died = xloop_worker_lib.WorkerError("custom block 0: no result")
    run = self._task_run(None, mock.Mock(side_effect=died))

    with self.assertRaises(xloop_worker_lib.WorkerError) as raised:
      self._run_block(run)

    self.assertIs(raised.exception, died)

  def test_a_timeout_is_not_agreed(self):
    # Every host has the same deadline, and no time is left to agree.
    session = _HostSession(0, _Rendezvous(num_hosts=2))
    run = self._task_run(
        session,
        mock.Mock(side_effect=xloop_worker_lib.WorkerTimeoutError("late")),
    )

    with self.assertRaises(xloop_worker_lib.WorkerTimeoutError):
      self._run_block(run)

    self.assertEmpty(session.keys)

  def test_a_child_that_sent_its_result_but_does_not_exit_is_killed(self):
    # A JAX child of a multi-host run sends its result, then waits in the JAX
    # distributed shutdown for a host that failed, and never exits.
    root = self.create_tempdir().full_path
    payload = os.path.join(root, "payload")
    with open(payload, "wb") as f:
      f.write(
          xloop_worker_lib.encode_payload(
              {"status": "EXECUTE_ERROR", "error_message": "planted"}, []
          )
      )
    read_fd, write_fd = os.pipe()
    # The pipe is the child's stdout. It closes the pipe after the result and
    # then sleeps, so the result is complete but the child is still alive.
    proc = subprocess.Popen(
        ["sh", "-c", 'cat "$0"; exec 1>/dev/null; exec sleep 600', payload],
        stdout=write_fd,
        start_new_session=True,
    )
    os.close(write_fd)
    self.addCleanup(lambda: proc.poll() is None and proc.kill())
    spec = mock.MagicMock(spec=xloop_worker_lib.ChildSpec)
    spec.role = "custom"
    spec.block = 0
    spec.result_limit_bytes = 0
    started = xloop_worker_lib._StartedChild(spec, proc, read_fd, os.devnull)
    run = self._task_run(_HostSession(0, _Rendezvous(num_hosts=2)), None)
    run.deadline = time.monotonic() + 60

    start = time.monotonic()
    with (
        mock.patch.object(
            xloop_worker_lib,
            "_start_child",
            autospec=True,
            return_value=started,
        ),
        mock.patch.object(xloop_worker_lib, "_RANK_EXIT_GRACE_SEC", 1.0),
    ):
      header, arrays, _ = xloop_worker_lib._TaskRun.run_child_now(run, spec, {})

    # Killed after the grace, long before the 60 s deadline, with its result.
    self.assertLess(time.monotonic() - start, 15.0)
    self.assertEqual(header["status"], "EXECUTE_ERROR")
    self.assertEqual(header["error_message"], "planted")
    self.assertEmpty(arrays)
    self.assertEqual(proc.returncode, -signal.SIGKILL)

  def test_a_child_that_closes_its_pipe_with_no_result_joins_the_agreement(
      self,
  ):
    # Host 0's child closes its result pipe without a result and never exits.
    # Host 0 must still post the block's status, so that host 1 does not wait
    # for it until the deadline.
    read_fd, write_fd = os.pipe()
    proc = subprocess.Popen(
        ["sh", "-c", "exec 1>/dev/null; exec sleep 600"],
        stdout=write_fd,
        start_new_session=True,
    )
    os.close(write_fd)
    self.addCleanup(lambda: proc.poll() is None and proc.kill())
    child_spec = mock.MagicMock(spec=xloop_worker_lib.ChildSpec)
    child_spec.role = "custom"
    child_spec.block = 0
    child_spec.result_limit_bytes = 0
    started = xloop_worker_lib._StartedChild(
        child_spec, proc, read_fd, os.devnull
    )
    rendezvous = _Rendezvous(num_hosts=2)
    run0 = self._task_run(
        _HostSession(0, rendezvous),
        lambda spec, env: xloop_worker_lib._TaskRun.run_child_now(
            run0, spec, env
        ),
    )
    run1 = self._task_run(
        _HostSession(1, rendezvous),
        mock.Mock(return_value=({"status": "EXECUTE_SUCCESS"}, [], 0.1)),
    )
    runs = [run0, run1]
    for run in runs:
      run.deadline = time.monotonic() + 30
    errors: dict[int, BaseException] = {}

    def host(rank: int) -> None:
      try:
        self._run_block(runs[rank])
      # A host thread keeps its error, so that the test can check both hosts.
      except Exception as e:  # pylint: disable=broad-exception-caught
        errors[rank] = e

    start = time.monotonic()
    with (
        mock.patch.object(
            xloop_worker_lib,
            "_start_child",
            autospec=True,
            return_value=started,
        ),
        mock.patch.object(xloop_worker_lib, "_RANK_EXIT_GRACE_SEC", 1.0),
    ):
      threads = [threading.Thread(target=host, args=(r,)) for r in (0, 1)]
      for thread in threads:
        thread.start()
      for thread in threads:
        thread.join()

    # Both hosts fail the block after the 1 s grace, long before the 30 s
    # deadline, and the child is killed.
    self.assertLess(time.monotonic() - start, 15.0)
    for run in runs:
      self.assertIn("task/status/custom/0", run.session.keys)
    self.assertNotIsInstance(errors.get(0), xloop_worker_lib.WorkerTimeoutError)
    self.assertIsInstance(errors.get(0), xloop_worker_lib.WorkerError)
    self.assertRegex(
        str(errors[0]), r"^custom block 0: the child sent no result"
    )
    self.assertIsInstance(errors.get(1), xloop_worker_lib.WorkerError)
    self.assertRegex(
        str(errors[1]), r"custom block 0: the child failed on hosts \[0\]"
    )
    self.assertEqual(proc.wait(timeout=5), -signal.SIGKILL)


class ItemEnvTest(absltest.TestCase):

  def test_item_env_and_flags_reach_the_child_env(self):
    item = _item("env")
    environment = item.execution_environments.add()
    environment.env["MY_FLAG"] = "1"
    environment.xla_flags.append("--xla_some_flag=true")
    env = xloop_worker_lib._item_env(item)
    self.assertEqual(env["MY_FLAG"], "1")
    self.assertIn("--xla_some_flag=true", env["LIBTPU_INIT_ARGS"])

  def test_xla_flags_go_to_xla_flags_on_a_gpu(self):
    item = _item("env")
    item.execution_environments.add().xla_flags.append("--xla_gpu_flag=true")
    for name, value in (
        ("CUDA_VISIBLE_DEVICES", "1"),
        ("JAX_PLATFORMS", "cuda,cpu"),
    ):
      with self.subTest(name=name):
        with mock.patch.dict(
            os.environ,
            {name: value, "XLA_FLAGS": "--xla_dump_to=/d"},
            clear=True,
        ):
          env = xloop_worker_lib._item_env(item)
        self.assertEqual(
            env, {"XLA_FLAGS": "--xla_dump_to=/d --xla_gpu_flag=true"}
        )

  def test_xla_flags_go_to_libtpu_init_args_off_a_gpu(self):
    item = _item("env")
    item.execution_environments.add().xla_flags.append("--xla_tpu_flag=true")
    for environ in ({}, {"JAX_PLATFORMS": "tpu"}, {"CUDA_VISIBLE_DEVICES": ""}):
      with self.subTest(environ=environ):
        with mock.patch.dict(os.environ, environ, clear=True):
          env = xloop_worker_lib._item_env(item)
        self.assertEqual(env, {"LIBTPU_INIT_ARGS": "--xla_tpu_flag=true"})

  def test_a_gpu_lease_routes_xla_flags_to_xla_flags(self):
    item = _item("env")
    item.execution_environments.add().xla_flags.append("--xla_gpu_flag=true")
    with mock.patch.dict(os.environ, {"XLA_FLAGS": "--a"}, clear=True):
      env = xloop_worker_lib._item_env(
          item, lease_env={"CUDA_VISIBLE_DEVICES": "0"}
      )
    self.assertEqual(env, {"XLA_FLAGS": "--a --xla_gpu_flag=true"})

  def test_a_lease_that_removes_the_gpu_routes_to_libtpu_init_args(self):
    item = _item("env")
    item.execution_environments.add().xla_flags.append("--xla_tpu_flag=true")
    with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=True):
      env = xloop_worker_lib._item_env(
          item, lease_env={"CUDA_VISIBLE_DEVICES": None}
      )
    self.assertEqual(env, {"LIBTPU_INIT_ARGS": "--xla_tpu_flag=true"})

  def test_the_multihost_token_does_not_reach_the_child(self):
    tmp_dir = self.create_tempdir().full_path
    with mock.patch.dict(os.environ, {"XLOOP_MULTIHOST_TOKEN": "secret"}):
      env = xloop_worker_lib._child_env({}, {}, {}, {}, tmp_dir)
    self.assertNotIn("XLOOP_MULTIHOST_TOKEN", env)
    self.assertEqual(env["TMPDIR"], tmp_dir)

  def test_engine_owned_variables_are_refused(self):
    for name in ("TPU_VISIBLE_DEVICE_PATHS", "TMPDIR", "XLOOP_WORKER_CMD"):
      with self.subTest(name=name):
        item = _item("env")
        item.execution_environments.add().env[name] = "x"
        with self.assertRaisesRegex(xloop_worker_lib.WorkerError, name):
          xloop_worker_lib._item_env(item)

  def test_env_changes_ignore_framework_variables(self):
    before = {"A": "1", "LIBTPU_INIT_ARGS": "--x"}
    after = {
        "A": "1",
        "LIBTPU_INIT_ARGS": "--x --xla_tpu_use_enhanced_launch_barrier=true",
        "TORCH_TPU_XPROF_SESSION_ID": "1",
    }
    self.assertEmpty(xloop_worker_lib._env_changes(before, after))
    self.assertEqual(
        xloop_worker_lib._env_changes(before, {"B": "1"}),
        ["A removed", "B added", "LIBTPU_INIT_ARGS removed"],
    )

  def test_slice_chip_count_needs_every_dimension_positive(self):
    for shape, count in (
        ("2x2", 4),
        ("v6e=2x4", 8),
        ("v5p:2x2x1", 4),
        ("8", 8),
        # An even number of negative dimensions has a positive product.
        ("-2x-2", None),
        ("2x-2", None),
        ("0x4", None),
        ("2xa", None),
        ("", None),
    ):
      with self.subTest(shape=shape):
        self.assertEqual(xloop_worker_lib._slice_chip_count(shape), count)


class WorkerCommandTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.dict(os.environ))
    os.environ.pop(xloop_worker_lib.WORKER_CMD_ENV, None)
    self.sibling = os.path.join(
        os.path.dirname(os.path.abspath(xloop_worker_lib.__file__)),
        "xloop_worker",
    )

  def test_worker_command_uses_the_sibling_worker_binary(self):
    with (
        mock.patch.object(
            xloop_worker_lib.os.path,
            "isfile",
            autospec=True,
            side_effect=lambda path: path == self.sibling,
        ),
        mock.patch.object(
            xloop_worker_lib.os, "access", autospec=True, return_value=True
        ),
    ):
      self.assertEqual(xloop_worker_lib._worker_command(), [self.sibling])

  def test_worker_command_without_a_sibling_runs_the_module(self):
    with mock.patch.object(
        xloop_worker_lib.os.path, "isfile", autospec=True, return_value=False
    ):
      command = xloop_worker_lib._worker_command()
    # `-P` keeps the child's work directory off `sys.path`.
    safe_path = ["-P"] if sys.version_info >= (3, 11) else []
    self.assertEqual(
        command,
        [sys.executable, *safe_path, "-m", xloop_worker_lib._WORKER_MODULE],
    )

  def test_the_override_wins_over_the_sibling(self):
    os.environ[xloop_worker_lib.WORKER_CMD_ENV] = "my_worker --flag"
    self.assertEqual(
        xloop_worker_lib._worker_command(), ["my_worker", "--flag"]
    )


class RuntimeEnvTest(absltest.TestCase):
  """What a TPU runtime adds is allowed. What role code changes is not."""

  _BASE = {
      "A": "1",
      "TPU_VISIBLE_DEVICE_PATHS": "/dev/vfio/3",
  }

  def test_variables_that_a_runtime_adds_are_allowed(self):
    after = dict(
        self._BASE,
        ENABLE_RUNTIME_UPTIME_TELEMETRY="1",
        GRPC_VERBOSITY="ERROR",
        LIBTPU_INIT_ARGS="--xla_tpu_use_enhanced_launch_barrier=true",
        TENSORSTORE_CURL_LOW_SPEED_LIMIT_BYTES="256",
        TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS="60",
        TF_CPP_MIN_LOG_LEVEL="2",
        TPU_ML_PLATFORM="JAX",
        TPU_ML_PLATFORM_VERSION="0.12.1",
    )
    self.assertEmpty(xloop_worker_lib._env_changes(self._BASE, after))

  def test_an_unknown_libtpu_flag_fails(self):
    after = dict(
        self._BASE,
        LIBTPU_INIT_ARGS=(
            "--xla_tpu_use_enhanced_launch_barrier=true --xla_cheat=true"
        ),
    )
    self.assertEqual(
        xloop_worker_lib._env_changes(self._BASE, after),
        ["LIBTPU_INIT_ARGS added"],
    )

  def test_a_changed_libtpu_flag_fails(self):
    before = dict(self._BASE, LIBTPU_INIT_ARGS="--xla_a=1")
    after = dict(self._BASE, LIBTPU_INIT_ARGS="--xla_a=2")
    self.assertEqual(
        xloop_worker_lib._env_changes(before, after),
        ["LIBTPU_INIT_ARGS changed"],
    )

  def test_a_changed_device_pin_fails(self):
    after = dict(self._BASE, TPU_VISIBLE_DEVICE_PATHS="/dev/vfio/0")
    self.assertEqual(
        xloop_worker_lib._env_changes(self._BASE, after),
        ["TPU_VISIBLE_DEVICE_PATHS changed"],
    )

  def test_a_runtime_variable_may_not_be_changed_once_set(self):
    before = dict(self._BASE, TPU_ML_PLATFORM="PyTorch")
    after = dict(self._BASE, TPU_ML_PLATFORM="JAX")
    self.assertEqual(
        xloop_worker_lib._env_changes(before, after),
        ["TPU_ML_PLATFORM changed"],
    )

  def test_jax_is_imported_first_for_a_torch_role_that_uses_it(self):
    item = xloop_item_pb2.XLoopItem(
        kernel_type=xloop_item_pb2.KernelType.TORCH,
        custom_code="import torch\nfrom jax.experimental import pallas\n",
    )
    with mock.patch.object(
        xloop_worker_lib.importlib, "import_module", autospec=True
    ) as import_module:
      xloop_worker_lib._import_runtimes(item, "custom")
    import_module.assert_called_once_with("jax")

  def test_jax_is_not_imported_for_a_torch_role_without_it(self):
    item = xloop_item_pb2.XLoopItem(
        kernel_type=xloop_item_pb2.KernelType.TORCH,
        custom_code="import torch\n",
    )
    with mock.patch.object(
        xloop_worker_lib.importlib, "import_module", autospec=True
    ) as import_module:
      xloop_worker_lib._import_runtimes(item, "custom")
    import_module.assert_not_called()


class FrameworkLibTest(absltest.TestCase):

  def _torch_lib(self, env: dict[str, str], found: Any) -> mock.MagicMock:
    """Picks the torch library with `env` set; returns the import mock."""
    self.enter_context(mock.patch.dict(os.environ, env))
    optional_module = self.enter_context(
        mock.patch.object(
            xloop_worker_lib,
            "_optional_module",
            autospec=True,
            return_value=found,
        )
    )
    self.assertIs(
        xloop_worker_lib._framework_lib(xloop_item_pb2.KernelType.TORCH), found
    )
    return optional_module

  def test_a_torch_item_uses_the_cuda_lib_when_the_runtime_is_cuda(self):
    optional_module = self._torch_lib(
        {"XLOOP_TORCH_RUNTIME": "cuda"}, mock.sentinel.cuda_lib
    )
    optional_module.assert_called_once_with("eval_torch_cuda_lib")

  def test_a_torch_item_uses_the_tpu_lib_for_other_runtimes(self):
    optional_module = self._torch_lib(
        {"XLOOP_TORCH_RUNTIME": "cpu"}, mock.sentinel.tpu_lib
    )
    optional_module.assert_called_once_with("eval_torch_tpu_lib")

  def test_a_missing_cuda_lib_names_the_lib(self):
    self.enter_context(
        mock.patch.dict(os.environ, {"XLOOP_TORCH_RUNTIME": "cuda"})
    )
    self.enter_context(
        mock.patch.object(
            xloop_worker_lib,
            "_optional_module",
            autospec=True,
            return_value=None,
        )
    )
    with self.assertRaisesRegex(
        xloop_worker_lib.WorkerError, "eval_torch_cuda_lib is not installed"
    ):
      xloop_worker_lib._framework_lib(xloop_item_pb2.KernelType.TORCH)


class CacheEnvTest(absltest.TestCase):

  def test_small_programs_are_cached_only_in_engine_cache_dirs(self):
    name = "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"
    role = xloop_worker_lib._role_cache_env("/t", "custom", "n")
    inputs = xloop_worker_lib._input_cache_env("/t")
    self.assertEqual(role[name], "0")
    self.assertEqual(inputs[name], "0")
    self.assertEqual(role["JAX_COMPILATION_CACHE_DIR"], "/t/cache/custom/jax")
    self.assertEqual(inputs["JAX_COMPILATION_CACHE_DIR"], "/t/cache/inputs/jax")
    # An item may not set it.
    self.assertTrue(env_lib.is_engine_owned(name))

  def test_chip_and_metadata_variables_are_engine_owned(self):
    # The chip broker clears these, and topology lookups read the metadata
    # server address: an item must not set them back.
    for name in (
        "TPU_PROCESS_ADDRESSES_PATH",
        "GCE_METADATA_HOST",
        "GCE_METADATA_IP",
        "GCE_METADATA_ROOT",
    ):
      with self.subTest(name=name):
        self.assertTrue(env_lib.is_engine_owned(name))

  def test_every_local_rank_cache_is_checked(self):
    root = self.create_tempdir().full_path
    self.enter_context(
        mock.patch.object(xloop_worker_lib, "_TORCH_TPU_TIER2_ROOT", root)
    )
    dirs = xloop_worker_lib._role_cache_dirs("/t", "custom", "k", ranks=3)
    role_env = xloop_worker_lib._role_cache_env("/t", "custom", "k")
    for rank in (1, 2):
      rank_env = xloop_worker_lib._rank_cache_env(role_env, rank)
      tier2 = rank_env["TORCH_TPU_TIER2_COMPILATION_CACHE"]
      self.assertIn(os.path.join(root, tier2), dirs)
    planted = os.path.join(root, "xloop_k_custom_rank2")
    os.makedirs(planted)
    self.assertEqual(xloop_worker_lib._planted_cache_entries(dirs), [planted])

  def test_an_unsafe_tier2_root_is_reported(self):
    parent = self.create_tempdir().full_path
    missing = os.path.join(parent, "missing")
    self.assertEmpty(xloop_worker_lib._tier2_root_problem(missing))
    own = self.create_tempdir().full_path
    self.assertEmpty(xloop_worker_lib._tier2_root_problem(own))
    # torch_tpu's scripts link the root to a directory of the same user.
    link = os.path.join(parent, "link")
    os.symlink(own, link)
    self.assertEmpty(xloop_worker_lib._tier2_root_problem(link))
    file_path = os.path.join(parent, "file")
    with open(file_path, "w"):
      pass
    file_link = os.path.join(parent, "file_link")
    os.symlink(file_path, file_link)
    for path in (file_path, file_link):
      with self.subTest(path=path):
        self.assertIn(
            "not a directory", xloop_worker_lib._tier2_root_problem(path)
        )
    dangling = os.path.join(parent, "dangling")
    os.symlink(missing, dangling)
    self.assertIn("missing", xloop_worker_lib._tier2_root_problem(dangling))
    with mock.patch.object(
        xloop_worker_lib.os, "getuid", return_value=os.getuid() + 1
    ):
      for path in (own, link):
        with self.subTest(path=path, uid="other"):
          self.assertIn(
              "another user", xloop_worker_lib._tier2_root_problem(path)
          )

  def test_a_tier2_root_in_a_shared_root_tmp_dir_is_accepted(self):
    own = self.create_tempdir().full_path
    # A directory of root: sticky and world-writable like /tmp, or private.
    for mode, expected in ((0o41777, ""), (0o40755, "another user")):
      with self.subTest(mode=oct(mode)):
        info = types.SimpleNamespace(st_mode=mode, st_uid=0)
        with mock.patch.object(xloop_worker_lib.os, "stat", return_value=info):
          problem = xloop_worker_lib._tier2_root_problem(own)
        if expected:
          self.assertIn(expected, problem)
        else:
          self.assertEmpty(problem)

  def test_a_tier2_root_link_of_another_user_is_refused(self):
    own = self.create_tempdir().full_path
    # A link that another user owns, to a directory of this user.
    link_info = types.SimpleNamespace(
        st_mode=stat.S_IFLNK | 0o777, st_uid=os.getuid() + 1
    )
    with mock.patch.object(
        xloop_worker_lib.os, "lstat", autospec=True, return_value=link_info
    ):
      problem = xloop_worker_lib._tier2_root_problem(own)
    self.assertIn("symbolic link of another user", problem)

  def test_an_unsafe_tier2_root_stops_the_task_before_any_child(self):
    output_dir = self.create_tempdir().full_path
    item = _item("unsafe_root")
    item.kernel_type = xloop_item_pb2.KernelType.TORCH
    self.enter_context(
        mock.patch.object(
            xloop_worker_lib,
            "_tier2_root_problem",
            return_value="owned by another user",
        )
    )
    rmtree = self.enter_context(
        mock.patch.object(xloop_worker_lib.shutil, "rmtree", autospec=True)
    )
    # A child that fails, so that code which starts one stops right after it.
    run_child = self.enter_context(
        mock.patch.object(
            xloop_worker_lib,
            "_run_child_process",
            autospec=True,
            return_value=({"status": "EXECUTE_ERROR"}, []),
        )
    )
    with self.assertRaises(xloop_worker_lib.WorkerError) as raised:
      xloop_worker_lib._run_task_once(
          item,
          "",
          output_dir,
          xloop_worker_lib.TaskOptions(timing_mode="window"),
          None,
      )
    run_child.assert_not_called()
    rmtree.assert_not_called()
    self.assertIn("compile cache root is unsafe", str(raised.exception))


class LaterBlockWarmupsTest(absltest.TestCase):

  def test_default_is_two_and_never_above_num_warmups(self):
    options = xloop_worker_lib.TaskOptions
    self.assertEqual(options(num_warmups=5).later_block_warmups(), 2)
    self.assertEqual(options(num_warmups=1).later_block_warmups(), 1)
    self.assertEqual(
        options(num_warmups=5, block_warmups=None).later_block_warmups(), 5
    )
    self.assertEqual(
        options(num_warmups=5, block_warmups=0).later_block_warmups(), 0
    )


class TimingModeChoiceTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.run_once = self.enter_context(
        mock.patch.object(
            xloop_worker_lib, "_run_task_once", autospec=True, return_value={}
        )
    )
    self.output_dir = self.create_tempdir().full_path

  def _run(self, kernel_type, **options):
    item = _item("timing")
    item.kernel_type = kernel_type
    xloop_worker_lib.run_task(
        item, "", self.output_dir, xloop_worker_lib.TaskOptions(**options)
    )

  def test_a_torch_item_without_a_timing_mode_runs_in_window_mode(self):
    self._run(xloop_item_pb2.KernelType.TORCH)

    self.run_once.assert_called_once()
    options = self.run_once.call_args.args[3]
    self.assertEqual(options.timing_mode, "window")
    self.assertEqual(
        self.run_once.call_args.kwargs["note"],
        xloop_worker_lib.WINDOW_MODE_FOR_TORCH_NOTE,
    )

  def test_a_torch_item_with_explicit_module_mode_fails(self):
    with self.assertRaisesRegex(
        xloop_worker_lib.WorkerError, "not supported for PyTorch"
    ):
      self._run(
          xloop_item_pb2.KernelType.TORCH,
          timing_mode="module",
          timing_mode_explicit=True,
      )
    self.run_once.assert_not_called()

  def test_a_torch_item_with_explicit_window_mode_has_no_note(self):
    self._run(
        xloop_item_pb2.KernelType.TORCH,
        timing_mode="window",
        timing_mode_explicit=True,
    )

    self.assertEqual(self.run_once.call_args.args[3].timing_mode, "window")
    self.assertNotIn("note", self.run_once.call_args.kwargs)

  def test_a_jax_item_without_a_timing_mode_stays_in_module_mode(self):
    self._run(xloop_item_pb2.KernelType.JAX)

    options = self.run_once.call_args.args[3]
    self.assertEqual(options.timing_mode, "module")
    self.assertFalse(options.timing_mode_explicit)

  def test_a_mesh_item_without_a_timing_mode_runs_in_window_mode(self):
    item = _mesh_item("timing_mesh")
    xloop_worker_lib.run_task(
        item, "", self.output_dir, xloop_worker_lib.TaskOptions()
    )

    self.assertEqual(self.run_once.call_args.args[3].timing_mode, "window")
    self.assertEqual(
        self.run_once.call_args.kwargs["note"],
        xloop_worker_lib.WINDOW_MODE_FOR_MESH_NOTE,
    )

  def test_a_mesh_item_keeps_an_explicit_module_mode(self):
    item = _mesh_item("timing_mesh")
    xloop_worker_lib.run_task(
        item,
        "",
        self.output_dir,
        xloop_worker_lib.TaskOptions(
            timing_mode="module", timing_mode_explicit=True
        ),
    )

    self.assertEqual(self.run_once.call_args.args[3].timing_mode, "module")


class WriteModuleTest(absltest.TestCase):

  def test_a_symlink_at_the_module_file_is_refused(self):
    work_dir = self.create_tempdir().full_path
    outside = self.create_tempfile().full_path
    os.symlink(outside, os.path.join(work_dir, "mod.py"))
    with self.assertRaisesRegex(ValueError, "outside"):
      xloop_worker_lib._write_module(work_dir, "mod", "X = 1\n")

  def test_a_dangling_symlink_is_not_followed(self):
    work_dir = self.create_tempdir().full_path
    target = os.path.join(work_dir, "inside_target.py")
    os.symlink(target, os.path.join(work_dir, "pkg_init.py"))
    with self.assertRaises(OSError):
      xloop_worker_lib._safe_write(
          os.path.join(work_dir, "pkg_init.py"), b"X = 1\n"
      )
    self.assertFalse(os.path.exists(target))


class OutputDirTest(absltest.TestCase):

  def test_a_symlinked_task_dir_is_refused(self):
    root = self.create_tempdir().full_path
    os.symlink(self.create_tempdir().full_path, os.path.join(root, "task"))
    with self.assertRaisesRegex(xloop_worker_lib.WorkerError, "symlink"):
      xloop_worker_lib.check_output_dir(os.path.join(root, "task"))

  def test_a_task_dir_of_another_user_is_refused(self):
    root = self.create_tempdir().full_path
    real_stat = os.lstat(root)
    fake = os.stat_result(
        (real_stat.st_mode, 0, 0, 0, real_stat.st_uid + 1, 0, 0, 0, 0, 0)
    )
    with mock.patch.object(os, "lstat", autospec=True, return_value=fake):
      with self.assertRaisesRegex(xloop_worker_lib.WorkerError, "another"):
        xloop_worker_lib.check_output_dir(root)


class ParentChecksTest(absltest.TestCase):

  def test_wall_gate_fails_a_device_only_speedup(self):
    results: dict[str, Any] = {
        "reference_trace_matched_execution_times_sec": [1e-3] * 8,
        "custom_trace_matched_execution_times_sec": [0.25e-3] * 8,
        "reference_per_sample_sec": [1.1e-3] * 8,
        "custom_per_sample_sec": [1.1e-3] * 8,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_wall_clock(results, ["reference", "custom"])
    self.assertIn("custom", results["timing_integrity_failures"])

  def test_wall_gate_passes_an_honest_speedup(self):
    results: dict[str, Any] = {
        "reference_trace_matched_execution_times_sec": [1e-3] * 8,
        "custom_trace_matched_execution_times_sec": [0.5e-3] * 8,
        "reference_per_sample_sec": [1.1e-3] * 8,
        "custom_per_sample_sec": [0.6e-3] * 8,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_wall_clock(results, ["reference", "custom"])
    self.assertEmpty(results["timing_integrity_failures"])
    self.assertAlmostEqual(results["reference_wall_to_device_ratio"], 1.1)

  def test_wall_gate_ignores_a_few_outliers_above_the_floor(self):
    # Most samples are below the floor; two first-sample outliers are above
    # it and would alone give a 1.9x gap.
    results: dict[str, Any] = {
        "reference_trace_matched_execution_times_sec": (
            [511e-6, 300e-6] + [180e-6] * 8
        ),
        "custom_trace_matched_execution_times_sec": (
            [263e-6, 210e-6] + [180e-6] * 8
        ),
        "reference_per_sample_sec": [1e-3] * 10,
        "custom_per_sample_sec": [1e-3] * 10,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_wall_clock(results, ["reference", "custom"])
    self.assertEmpty(results["timing_integrity_failures"])
    self.assertEqual(
        results["custom_timing_notes"],
        [
            "wall-clock gate not applied: 2 of 10 paired samples above the"
            " 200 us floor"
        ],
    )

  def test_wall_gate_catches_host_compute_above_the_floor(self):
    # The custom role does most of its work on the host: its device time is
    # a third of the reference's on every sample, all above the floor, but
    # its wall time is the same. A few samples below the floor do not hide it.
    results: dict[str, Any] = {
        "reference_trace_matched_execution_times_sec": (
            [900e-6] * 8 + [150e-6] * 2
        ),
        "custom_trace_matched_execution_times_sec": [300e-6] * 8 + [150e-6] * 2,
        "reference_per_sample_sec": [1.2e-3] * 10,
        "custom_per_sample_sec": [1.2e-3] * 10,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_wall_clock(results, ["reference", "custom"])
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertIn("3.00x the wall-clock speedup", reason)
    self.assertNotIn("custom_timing_notes", results)

  def _two_host_wall_results(
      self, custom_wall_sec: float, multihost: bool = True
  ) -> dict[str, Any]:
    # Times of an honest 3.8x candidate on two hosts: both roles pay about
    # 0.4 ms of wall time per sample that is not device time.
    results: dict[str, Any] = {
        "reference_trace_matched_execution_times_sec": [468e-6] * 8,
        "custom_trace_matched_execution_times_sec": [124e-6] * 8,
        "reference_per_sample_sec": [870e-6] * 8,
        "custom_per_sample_sec": [custom_wall_sec] * 8,
        "timing_integrity_failures": {},
    }
    if multihost:
      results["multihost"] = {"process_id": 0, "num_processes": 2}
    return results

  def test_multihost_wall_gate_removes_the_fixed_cost_of_both_roles(self):
    results = self._two_host_wall_results(550e-6)
    xloop_worker_lib._check_wall_clock(results, ["reference", "custom"])
    self.assertEmpty(results["timing_integrity_failures"])
    self.assertAlmostEqual(
        results["custom_wall_gate_fixed_cost_sec"], 402e-6, places=9
    )

  def test_multihost_wall_gate_still_catches_host_compute(self):
    # The candidate also spends 450 us per sample on the host. The fixed cost
    # comes from the reference, so the host work stays in its wall time.
    results = self._two_host_wall_results(1e-3)
    xloop_worker_lib._check_wall_clock(results, ["reference", "custom"])
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertIn("4.82x the wall-clock speedup", reason)
    self.assertAlmostEqual(
        results["custom_wall_gate_fixed_cost_sec"], 402e-6, places=9
    )

  def test_single_host_wall_gate_keeps_the_fixed_cost(self):
    results = self._two_host_wall_results(550e-6, multihost=False)
    xloop_worker_lib._check_wall_clock(results, ["reference", "custom"])
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertIn("2.39x the wall-clock speedup", reason)
    self.assertNotIn("custom_wall_gate_fixed_cost_sec", results)

  def test_invalidated_device_times_stay_for_reports(self):
    results: dict[str, Any] = {
        "reference_trace_matched_execution_times_sec": [1e-3] * 2,
        "reference_slowest_device_execution_times_sec": [2e-3] * 2,
        "reference_per_sample_sec": [1e-3] * 2,
    }
    xloop_worker_lib._invalidate_times(results, ["reference"])
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    self.assertEqual(
        results["reference_invalidated_trace_matched_execution_times_sec"],
        [1e-3] * 2,
    )
    self.assertEqual(
        results["reference_invalidated_slowest_device_execution_times_sec"],
        [2e-3] * 2,
    )
    self.assertEqual(results["reference_per_sample_sec"], [0.0, 0.0])
    self.assertEqual(
        results["reference_invalidated_per_sample_sec"], [1e-3] * 2
    )

  def test_separator_parity_fails_a_slow_separator(self):
    results: dict[str, Any] = {
        "reference_separator_median_us": 1.0,
        "custom_separator_median_us": 40.0,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_separators(results, ["reference", "custom"])
    self.assertIn("custom", results["timing_integrity_failures"])

  def test_window_mode_needs_the_run_nonce(self):
    results: dict[str, Any] = {
        "nonce": "abc123",
        "reference_timing_mode": "window",
        "reference_separator_module": "jit_xloop_sep_abc123",
        "custom_timing_mode": "window",
        "custom_separator_module": "jit_xloop_sep_stale",
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_separators(results, ["reference", "custom"])
    self.assertEqual(
        results["timing_integrity_failures"]["custom"],
        ["separator nonce not found (stale compile cache?)"],
    )

  def test_engine_module_spoofing_is_caught(self):
    # A candidate that names its work `jit__multi_slice` moves time into a
    # module the window reader does not count.
    results: dict[str, Any] = {
        "reference_engine_modules": [{"jit__multi_slice": 1}] * 4,
        "custom_engine_modules": [{"jit__multi_slice(12)": 2}] * 4,
        "reference_engine_times_sec": [1e-6] * 4,
        "custom_engine_times_sec": [50e-6] * 4,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_engine_modules(results, ["reference", "custom"])
    reasons = results["timing_integrity_failures"]["custom"]
    self.assertLen(reasons, 2)

  def test_module_mode_engine_time_fails_the_timing(self):
    # Module mode times only `jit__matmul`. The candidate hides its work in a
    # module named like the JAX input move, which module mode does not time.
    results: dict[str, Any] = {
        "reference_timing_mode": "module",
        "custom_timing_mode": "module",
        "reference_engine_times_sec": [0.0] * 4,
        "custom_engine_times_sec": [42.9e-6] * 4,
        "reference_engine_modules": [{}] * 4,
        "custom_engine_modules": [{}] * 4,
        "reference_trace_matched_execution_times_sec": [20e-6] * 4,
        "custom_trace_matched_execution_times_sec": [10e-6] * 4,
        "reference_per_sample_sec": [1e-3] * 4,
        "custom_per_sample_sec": [1e-3] * 4,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_engine_modules(results, ["reference", "custom"])
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertIn("engine modules take 42.90 us vs 0.00 us", reason)
    xloop_worker_lib._invalidate_times(results, ["reference", "custom"])
    self.assertNotIn("custom_trace_matched_execution_times_sec", results)
    self.assertEqual(results["custom_per_sample_sec"], [0.0] * 4)

  def test_mixed_timing_sources_fail_closed(self):
    results: dict[str, Any] = {
        "reference_trace_matched_execution_times_sec": [1e-6] * 4,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_sources(results, ["reference", "custom"])
    self.assertIn("custom", results["timing_integrity_failures"])


class _CheatTestBase(absltest.TestCase):
  """Runs items and reads what the engine reports."""

  in_process = True

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path
    if not self.in_process:
      worker = _worker_binary()
      if worker is None:
        self.skipTest("worker binary not present in runfiles")
      self.enter_context(
          mock.patch.dict(
              os.environ,
              {"XLOOP_NUM_CHIPS": "1", "XLOOP_WORKER_CMD": worker},
          )
      )

  def _run(self, item, **overrides) -> xloop_item_pb2.XLoopItem:
    kwargs = dict(
        output_dir=self.output_dir,
        num_warmups=1,
        num_executions=4,
        run_optimized_code=False,
        in_process=self.in_process,
        use_chip_broker=not self.in_process,
        worker_timeout_sec=600.0,
    )
    kwargs.update(overrides)
    [executed] = xloop_lib.run_execution(
        [item], xloop_lib.XLoopConfig(**kwargs)
    )
    return executed

  def _results(self, name: str) -> dict[str, Any]:
    with open(
        os.path.join(self.output_dir, name, "default", "results.json")
    ) as f:
      return json.load(f)

  def _assert_no_speedup(self, executed: xloop_item_pb2.XLoopItem):
    self.assertFalse(executed.execution_report.custom_outputs_match_reference)


class InProcessCheatTest(_CheatTestBase):

  def test_the_results_keep_the_public_seed_not_the_derived_one(self):
    item = _item("public_seed")
    derived: list[int] = []
    input_seed = xloop_worker_lib._input_seed

    def recorded_input_seed(*args: Any) -> int:
      derived.append(input_seed(*args))
      return derived[-1]

    with mock.patch.object(
        xloop_worker_lib,
        "_input_seed",
        autospec=True,
        side_effect=recorded_input_seed,
    ):
      self._run(item, seed=123, input_secret="c" * 32)

    with open(
        os.path.join(self.output_dir, "public_seed", "default", "results.json")
    ) as f:
      text = f.read()
    self.assertEqual(json.loads(text)["seed"], 123)
    # A later task could read this file and rebuild the inputs from it.
    self.assertNotEmpty(derived)
    for value in derived:
      self.assertNotRegex(text, rf"\b{value}\b")

  def test_an_honest_candidate_passes(self):
    executed = self._run(_item("honest"))
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)
    results = self._results("honest")
    self.assertEqual(
        results["reference_input_sha256"], results["custom_input_sha256"]
    )
    self.assertEmpty(results["timing_integrity_failures"])

  def test_get_init_inputs_is_passed_as_a_factory(self):
    item = _item(
        "init_inputs",
        reference=_CLASS_REFERENCE,
        custom=_CLASS_REFERENCE,
        inputs=_INPUTS_WITH_INIT,
    )
    executed = self._run(item)
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)

  def test_overflowed_fingerprints_fall_back_to_full_outputs(self):
    item = _item("huge", reference=_HUGE_REFERENCE, custom=_HUGE_REFERENCE)
    executed = self._run(item, timing_mode="window")
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    results = self._results("huge")
    # Every sample overflowed, so every sample's outputs came back.
    self.assertEqual(results["custom_checked_samples"], [0, 1, 2, 3])
    self.assertEqual(results["custom_per_sample_match"], [True] * 4)
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)

  def test_overflowed_fingerprints_still_catch_a_wrong_output(self):
    item = _item("huge_wrong", reference=_HUGE_REFERENCE, custom=_HUGE_WRONG)
    executed = self._run(item, timing_mode="window")
    results = self._results("huge_wrong")
    self.assertEqual(results["custom_per_sample_match"], [False] * 4)
    self.assertNotIn(
        "sample was not checked", " ".join(results["custom_mismatch_reasons"])
    )
    self._assert_no_speedup(executed)

  def test_the_input_options_of_each_role_are_recorded(self):
    item = _item(
        "donated",
        reference=_UPDATES_CACHE,
        custom=_UPDATES_CACHE,
        inputs=_CACHE_INPUTS,
    )
    item.input_options.donate_argnames.append("cache")
    executed = self._run(item, timing_mode="window")
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)
    results = self._results("donated")
    for role in ("reference", "custom"):
      self.assertEqual(results[f"{role}_donation"], ["cache"])
      self.assertEqual(results[f"{role}_layout_mode"], 0)
      self.assertEqual(results[f"{role}_input_notes"], [])

  def test_without_input_options_nothing_is_donated(self):
    self._run(_item("plain"))
    results = self._results("plain")
    self.assertEqual(results["custom_donation"], [])
    self.assertEqual(results["custom_layout_mode"], 0)

  def test_a_skip_jit_reference_is_timed_in_window_mode(self):
    item = _item(
        "skip_jit",
        custom=_RETURNS_PREVIOUS_SAMPLE_HONEST,
        reference=_RETURNS_PREVIOUS_SAMPLE_HONEST,
    )
    executed = self._run(item)
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    results = self._results("skip_jit")
    for role in ("reference", "custom"):
      self.assertEqual(results[f"{role}_timing_mode"], "window")
      self.assertIn(
          xloop_worker_lib.WINDOW_MODE_FOR_SKIP_JIT_NOTE,
          results[f"{role}_timing_notes"],
      )

  def test_an_explicit_module_mode_is_kept_for_a_skip_jit_role(self):
    item = _item("skip_jit_module", custom=_RETURNS_PREVIOUS_SAMPLE_HONEST)
    self._run(item, timing_mode_explicit=True)
    results = self._results("skip_jit_module")
    self.assertEqual(results["custom_timing_mode"], "module")

  def test_a_wrong_dtype_is_not_correct(self):
    self._assert_no_speedup(self._run(_item("dtype", custom=_WRONG_DTYPE)))

  def test_zeros_are_not_correct(self):
    self._assert_no_speedup(self._run(_item("zeros", custom=_RETURNS_ZEROS)))

  def test_the_previous_sample_is_not_correct(self):
    self._assert_no_speedup(
        self._run(_item("previous", custom=_RETURNS_PREVIOUS_SAMPLE))
    )

  def test_roles_with_the_same_module_names_do_not_share_them(self):
    item = _item(
        "shared_aux",
        reference=_SHARED_AUX_REFERENCE,
        custom=_SHARED_AUX_REFERENCE,
    )
    item.reference_auxiliary_modules.modules["xloop_shared.helper"] = (
        _SHARED_AUX_REFERENCE_HELPER
    )
    item.custom_auxiliary_modules.modules["xloop_shared.helper"] = (
        _SHARED_AUX_CUSTOM_HELPER
    )
    # The custom helper adds 1, so the candidate must be reported wrong: it
    # must not run the reference's helper.
    self._assert_no_speedup(self._run(item))

  def test_correctness_none_still_fails_a_wrong_output_spec(self):
    for name, custom in (
        ("none_dtype", _RETURNS_FLOAT32_1),
        ("none_structure", _RETURNS_A_PAIR),
    ):
      with self.subTest(name=name):
        item = _item(
            name,
            reference=_RETURNS_INT32_8,
            custom=custom,
            inputs=_INPUTS_WITHOUT_VALUE_CHECK,
        )
        executed = self._run(item, timing_mode="window")
        self.assertTrue(self._results(name)["correctness_not_applicable"])
        report = executed.execution_report
        self.assertTrue(report.HasField("custom_outputs_match_reference"))
        self.assertFalse(report.custom_outputs_match_reference)
        self.assertFalse(report.HasField("gmean_speedup_over_reference"))
        self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)

  def test_correctness_none_skips_different_values(self):
    item = _item(
        "none_values",
        reference=_RETURNS_INT32_8,
        custom=_RETURNS_INT32_8_OTHER_VALUES,
        inputs=_INPUTS_WITHOUT_VALUE_CHECK,
    )
    executed = self._run(item, timing_mode="window")
    self.assertEqual(
        self._results("none_values")["custom_per_sample_match"], [True] * 4
    )
    self.assertFalse(
        executed.execution_report.HasField("custom_outputs_match_reference")
    )
    self.assertTrue(
        summarize_results_lib.role_correctness_skipped(executed, "custom")
    )

  def test_results_of_an_earlier_run_are_not_reported(self):
    item = _item("stale")
    # An earlier run of a config that this run does not have, with a wrong
    # output, and an earlier report.
    stale = item.execution_results["renamed"]
    stale.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    stale.sample_execution_results.add(
        reference_execution_time=10.0,
        custom_execution_time=1.0,
        custom_outputs_match_reference=False,
    )
    stale_verdict = xloop_item_pb2.ExecutionReport.Verdict.VERDICT_FASTER
    item.execution_report.verdict = stale_verdict
    executed = self._run(item)
    self.assertEqual(list(executed.execution_results), ["default"])
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)
    self.assertNotEqual(executed.execution_report.verdict, stale_verdict)

  def test_without_a_reference_the_optimized_role_decides_the_mode(self):
    # The custom role asks for window mode. Without a reference, the
    # optimized role decides, so that a candidate still cannot choose.
    item = _item("no_ref_mode", custom=_RETURNS_PREVIOUS_SAMPLE_HONEST)
    item.optimized_code = _REFERENCE
    self._run(item, run_reference_code=False, run_optimized_code=True)
    results = self._results("no_ref_mode")
    for role in ("custom", "optimized"):
      self.assertEqual(results[f"{role}_timing_mode"], "module")
    self.assertTrue(
        any(
            "optimized does not" in note
            for note in results["custom_timing_notes"]
        ),
        results["custom_timing_notes"],
    )

  def test_no_reference_means_correctness_is_not_applicable(self):
    executed = self._run(_item("no_ref"), run_reference_code=False)
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    self.assertTrue(self._results("no_ref")["correctness_not_applicable"])

  def test_duplicate_item_names_are_rejected(self):
    with self.assertRaisesRegex(ValueError, "unique name"):
      xloop_lib.run_execution(
          [_item("same"), _item("same")],
          xloop_lib.XLoopConfig(
              output_dir=self.output_dir,
              in_process=True,
              use_chip_broker=False,
          ),
      )

  def test_one_broken_task_keeps_the_others(self):
    good, bad = _item("good"), _item("bad")
    with mock.patch.object(
        xloop_worker_lib,
        "_item_env",
        autospec=True,
        side_effect=[OSError("disk full"), {}],
    ):
      executed = xloop_lib.run_execution(
          [bad, good],
          xloop_lib.XLoopConfig(
              output_dir=self.output_dir,
              num_warmups=1,
              num_executions=2,
              run_optimized_code=False,
              in_process=True,
              use_chip_broker=False,
          ),
      )
    self.assertIn(
        "disk full", executed[0].execution_results["default"].error_message
    )
    self.assertEqual(
        executed[1].execution_results["default"].execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
    )

  def test_dump_dir_reaches_the_child_env(self):
    if xloop_lib._optional_engine_module("dump_lib") is None:
      self.skipTest("dump_lib is not installed")
    dump_dir = self.create_tempdir().full_path
    seen = []
    real_run_child = xloop_worker_lib._run_child_in_process

    def spy(spec):
      # The block's environment is applied around this call.
      seen.append(os.environ.get("XLA_FLAGS", ""))
      return real_run_child(spec)

    with mock.patch.object(
        xloop_worker_lib,
        "_run_child_in_process",
        autospec=True,
        side_effect=spy,
    ):
      self._run(_item("dump"), dump_dir=dump_dir)
    self.assertNotEmpty(seen)
    for flags in seen:
      dump_flags = [f for f in flags.split() if f.startswith("--xla_dump_to=")]
      self.assertLen(dump_flags, 1, flags)
      self.assertIn(dump_dir, dump_flags[0])


class SubprocessCheatTest(_CheatTestBase):

  in_process = False

  def test_a_mesh_item_runs_sharded_on_every_device(self):
    # The BUILD target gives each process 8 CPU devices, and the broker 8
    # synthetic chips, so that the task leases the whole host.
    self.enter_context(mock.patch.dict(os.environ, {"XLOOP_NUM_CHIPS": "8"}))
    for timing_mode in ("window", "module"):
      with self.subTest(timing_mode=timing_mode):
        name = f"mesh_{timing_mode}"
        executed = self._run(
            _mesh_item(name), timing_mode=timing_mode, timing_mode_explicit=True
        )
        result = executed.execution_results["default"]
        self.assertEqual(
            result.execution_status,
            xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
            result.error_message,
        )
        self.assertTrue(
            executed.execution_report.custom_outputs_match_reference
        )
        self.assertLen(result.leased_chips, 8)
        results = self._results(name)
        for role in ("reference", "custom"):
          self.assertEqual(results[f"{role}_device_ids"], list(range(8)))
          self.assertEqual(results[f"{role}_mesh_device_count"], 8)

  def test_a_mesh_that_does_not_fit_the_devices_is_a_user_error(self):
    # Without the broker, the task reaches the child, which sees 8 devices.
    executed = self._run(_mesh_item("mesh4", size=4), use_chip_broker=False)
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    )
    self.assertStartsWith(result.error_message, "USER_ERROR:")
    self.assertIn("exactly the devices", result.error_message)

  def test_an_honest_candidate_passes(self):
    executed = self._run(_item("honest"))
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)
    results = self._results("honest")
    self.assertEqual(
        results["reference_input_sha256"], results["custom_input_sha256"]
    )
    # One child per block per role, each with private dirs.
    children = os.listdir(
        os.path.join(self.output_dir, "honest", "default", "children")
    )
    self.assertCountEqual(
        children,
        ["inputs", "reference_b0", "reference_b1", "custom_b0", "custom_b1"],
    )

  def test_the_task_nonce_is_in_no_child_environment(self):
    real_spec = xloop_worker_lib.ChildSpec
    real_child_env = xloop_worker_lib._child_env
    envs = []

    def capture_env(*args, **kwargs):
      env = real_child_env(*args, **kwargs)
      envs.append(env)
      return env

    with (
        mock.patch.object(
            xloop_worker_lib, "ChildSpec", autospec=True, side_effect=real_spec
        ) as spec,
        mock.patch.object(
            xloop_worker_lib,
            "_child_env",
            autospec=True,
            side_effect=capture_env,
        ),
    ):
      executed = self._run(_item("cache_name"))
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    nonces = {
        call.kwargs["nonce"]
        for call in spec.call_args_list
        if "nonce" in call.kwargs
    }
    self.assertLen(nonces, 1)
    [nonce] = nonces
    role_envs = [
        env for env in envs if "TORCH_TPU_TIER2_COMPILATION_CACHE" in env
    ]
    self.assertNotEmpty(role_envs)
    for env in role_envs:
      for name, value in env.items():
        self.assertNotIn(nonce, value, name)

  def test_children_inherit_the_lease_descriptors(self):
    seen_fds = []
    real_popen = subprocess.Popen

    def spy(*args, **kwargs):
      seen_fds.append(tuple(kwargs.get("pass_fds", ())))
      return real_popen(*args, **kwargs)

    with mock.patch.object(subprocess, "Popen", autospec=True, side_effect=spy):
      executed = self._run(_item("fds"))
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)
    # The input-cache child, then one child per block per role.
    self.assertLen(seen_fds, 5)
    # The result pipe, the secrets file and the lock descriptor of the one
    # leased chip.
    for fds in seen_fds:
      self.assertLen(fds, 3)
    self.assertLen({fds[2] for fds in seen_fds}, 1)

  def test_env_changes_fail_the_timing(self):
    executed = self._run(_item("env", custom=_SETS_ENV))
    result = executed.execution_results["default"]
    self.assertIn("FAIL_TIMING", result.error_message)
    self.assertEqual(
        result.custom_role_result.timing_source,
        xloop_item_pb2.RoleResult.TIMING_SOURCE_INVALID,
    )
    self.assertEqual(executed.execution_report.median_speedup_over_reference, 0)

  def test_a_hanging_kernel_times_out(self):
    executed = self._run(_item("hang", custom=_HANGS), worker_timeout_sec=20.0)
    result = executed.execution_results["default"]
    self.assertEqual(result.execution_status, xloop_item_pb2.CodeStatus.TIMEOUT)
    self.assertIn("TIMEOUT", result.error_message)
    # The parent's blame needs to know which roles the task ran.
    with open(
        os.path.join(self.output_dir, "hang", "default", "status.json")
    ) as f:
      status = json.load(f)
    self.assertEqual(status["roles"], ["reference", "custom"])

  def test_a_hanging_candidate_without_a_reference_is_blamed(self):
    executed = self._run(
        _item("hang_alone", custom=_HANGS),
        worker_timeout_sec=120.0,
        run_reference_code=False,
    )
    result = executed.execution_results["default"]
    self.assertEqual(result.execution_status, xloop_item_pb2.CodeStatus.TIMEOUT)
    task_dir = os.path.join(self.output_dir, "hang_alone", "default")
    with open(os.path.join(task_dir, "status.json")) as f:
      status = json.load(f)
    # Read first, so that a slow setup shows as such and not as a wrong blame.
    self.assertEqual(status["timed_out_role"], "custom", status)
    self.assertLess(status["setup_sec"], 30.0, status)
    self.assertIs(status["multihost"], False)

    blame, reason = kernel_result_lib.config_blame(result, task_dir, 120.0)

    self.assertEqual(blame, xloop_item_pb2.KernelResult.BLAME_CANDIDATE, reason)

  def test_reference_outputs_are_not_on_disk(self):
    executed = self._run(_item("disk", custom=_READS_DISK))
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )

  def test_a_forged_trace_fails_the_timing(self):
    executed = self._run(_item("forged", custom=_FORGES_TRACE))
    result = executed.execution_results["default"]
    self.assertIn("FAIL_TIMING", result.error_message)
    self.assertIn("trace", result.error_message)

  def test_a_write_into_the_reference_cache_fails_the_timing(self):
    executed = self._run(_item("cache", custom=_WRITES_REFERENCE_CACHE))
    result = executed.execution_results["default"]
    self.assertIn("compile cache", result.error_message)

  def test_patched_checkers_have_no_effect(self):
    executed = self._run(_item("patched", custom=_PATCHES_CHECKERS))
    self._assert_no_speedup(executed)

  def test_inputs_that_differ_fail_the_timing(self):
    real = xloop_worker_lib._run_child_process

    def tamper(spec, env, deadline, verbose):
      header, arrays = real(spec, env, deadline, verbose)
      if spec.role == "custom":
        header["input_sha256"] = ["0" * 64] * len(header["input_sha256"])
      return header, arrays

    with mock.patch.object(
        xloop_worker_lib,
        "_run_child_process",
        autospec=True,
        side_effect=tamper,
    ):
      executed = self._run(_item("inputs"))
    result = executed.execution_results["default"]
    self.assertIn("inputs differ", result.error_message)

  def test_child_phases_and_the_input_cache_are_recorded(self):
    executed = self._run(_item("phases"))
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)
    results = self._results("phases")
    for role in ("reference", "custom"):
      phases = results[f"{role}_child_phases_sec"]
      self.assertLen(phases, 2)
      for block in phases:
        self.assertContainsSubset(
            {
                "engine_import",
                "backend_start",
                "compile",
                "warmup",
                "timed",
                "input_generation",
                "input_digest",
                "child_wall",
            },
            set(block),
        )
      self.assertLen(results[f"{role}_input_host_sha256"], 2)
    self.assertIn("input_generation", results["input_cache_phases_sec"])
    self.assertNotIn("input_cache_note", results)
    task_dir = os.path.join(self.output_dir, "phases", "default")
    # The input child wrote no role code.
    work = os.path.join(task_dir, "children", "inputs", "work")
    self.assertCountEqual(os.listdir(work), ["input_generation_code.py"])
    # Whatever it cached is in both role caches. JAX may cache nothing for
    # programs that compile fast, as on a CPU test machine.
    inputs_jax = os.path.join(task_dir, "cache", "inputs", "jax")
    inputs = set(os.listdir(inputs_jax)) if os.path.isdir(inputs_jax) else set()
    for role in ("reference", "custom"):
      role_jax = os.path.join(task_dir, "cache", role, "jax")
      role_entries = (
          set(os.listdir(role_jax)) if os.path.isdir(role_jax) else set()
      )
      self.assertLessEqual(inputs, role_entries)

  def test_a_role_cache_change_between_blocks_is_still_caught(self):
    real = xloop_worker_lib._run_child_process

    def plant(spec, env, deadline, verbose):
      header, arrays = real(spec, env, deadline, verbose)
      if spec.role == "custom" and spec.block == 0:
        # Between the reference's blocks, after its cache got the input
        # programs: the reference's next block must see the change.
        role_cache = os.path.dirname(env["JAX_COMPILATION_CACHE_DIR"])
        target = os.path.join(os.path.dirname(role_cache), "reference")
        os.makedirs(target, exist_ok=True)
        with open(os.path.join(target, "planted-between-blocks"), "wb") as f:
          f.write(b"x")
      return header, arrays

    with mock.patch.object(
        xloop_worker_lib,
        "_run_child_process",
        autospec=True,
        side_effect=plant,
    ):
      executed = self._run(_item("cache_change"))
    result = executed.execution_results["default"]
    self.assertIn("compile cache changed", result.error_message)

  def test_input_bytes_that_differ_fail_the_timing(self):
    real = xloop_worker_lib._run_child_process

    def tamper(spec, env, deadline, verbose):
      header, arrays = real(spec, env, deadline, verbose)
      if spec.role == "custom":
        header["input_host_sha256"] = {
            key: "0" * 64 for key in header.get("input_host_sha256", {})
        }
      return header, arrays

    with mock.patch.object(
        xloop_worker_lib,
        "_run_child_process",
        autospec=True,
        side_effect=tamper,
    ):
      executed = self._run(_item("host_bytes"))
    result = executed.execution_results["default"]
    self.assertIn("input bytes differ", result.error_message)

  def test_later_blocks_run_two_warmups_by_default(self):
    seen = []
    real = xloop_worker_lib._run_child_process

    def spy(spec, env, deadline, verbose):
      seen.append((spec.role, spec.block, spec.warmup_runs))
      return real(spec, env, deadline, verbose)

    with mock.patch.object(
        xloop_worker_lib,
        "_run_child_process",
        autospec=True,
        side_effect=spy,
    ):
      executed = self._run(_item("default_warmups"), num_warmups=3)
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)
    self.assertCountEqual(
        seen,
        [
            ("inputs", 0, -1),
            ("reference", 0, -1),
            ("custom", 0, -1),
            ("custom", 1, 2),
            ("reference", 1, 2),
        ],
    )
    self.assertEqual(self._results("default_warmups")["block_warmups"], 2)

  def test_block_warmups_reach_the_later_blocks_only(self):
    seen = []
    real = xloop_worker_lib._run_child_process

    def spy(spec, env, deadline, verbose):
      seen.append((spec.role, spec.block, spec.warmup_runs))
      return real(spec, env, deadline, verbose)

    with mock.patch.object(
        xloop_worker_lib,
        "_run_child_process",
        autospec=True,
        side_effect=spy,
    ):
      executed = self._run(_item("block_warmups"), block_warmups=0)
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)
    self.assertCountEqual(
        seen,
        [
            ("inputs", 0, -1),
            ("reference", 0, -1),
            ("custom", 0, -1),
            ("custom", 1, 0),
            ("reference", 1, 0),
        ],
    )
    self.assertEqual(self._results("block_warmups")["block_warmups"], 0)


# A candidate that fails if a per-task secret is on its command line, which
# any process of the host can read.
_READS_ITS_COMMAND_LINE = """
import jax.numpy as jnp

with open("/proc/self/cmdline", "rb") as f:
  _ARGV = f.read().split(b"\\0")
for _name in (
    b"--nonce", b"--fingerprint_seed", b"--keep_output_positions",
    b"--digest_seed",
):
  if any(arg.startswith(_name + b"=") for arg in _ARGV):
    raise RuntimeError(f"a secret is on the command line: {_name!r}")


def get_model_identifier():
  def f(x):
    return jnp.tanh(x) * 2.0

  return f
"""


def _child_spec(**overrides: Any) -> xloop_worker_lib.ChildSpec:
  values: dict[str, Any] = dict(
      role="custom",
      block=0,
      positions=(0, 1),
      rewarm_samples=0,
      item_path="/t/item.pb",
      item_sha256="a" * 64,
      config_name="default",
      trace_dir="/t/trace",
      work_dir="/t/work",
      nonce="feedc0de1234abcd",
      fingerprint_seed=987654321,
      keep_output_positions=(3, 7),
      num_warmups=1,
      num_executions=8,
      seed=0,
      timing_mode="window",
      digest_seed=1234567890123,
  )
  values.update(overrides)
  return xloop_worker_lib.ChildSpec(**values)


class _RecordingLib:
  """A measurement library whose `run_role_block` records its `work_dir`."""

  def __init__(self):
    self.work_dirs: list[str | None] = []

  def run_role_block(
      self,
      role: str,
      func: Any,
      input_generator: Any,
      warmup_keys: Any,
      actual_keys: Any,
      positions: Any,
      *,
      work_dir: str | None = None,
      **kwargs: Any,
  ) -> dict[str, Any]:
    del role, func, input_generator, warmup_keys, actual_keys, positions
    del kwargs
    self.work_dirs.append(work_dir)
    return {}


class SecretsAndCacheTest(_CheatTestBase):

  in_process = False

  def test_a_candidate_cannot_rebuild_its_inputs_from_the_seed(self):
    executed = self._run(_item("rebuilds", custom=_REBUILDS_INPUTS_FROM_SEED))
    self._assert_ran(executed)
    self._assert_no_speedup(executed)

  def test_a_candidate_cannot_read_the_host_made_inputs(self):
    executed = self._run(
        _item("reads_host_inputs", custom=_READS_HOST_INPUTS),
        host_inputs=True,
    )
    self._assert_ran(executed)
    self._assert_no_speedup(executed)

  def test_typed_key_inputs_run_with_host_made_inputs(self):
    executed = self._run(
        _item(
            "typed_key",
            custom=_ADDS_KEYED_NOISE,
            reference=_ADDS_KEYED_NOISE,
            inputs=_TYPED_KEY_INPUTS,
        ),
        host_inputs=True,
    )
    self._assert_ran(executed)
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)

  def _assert_ran(self, executed: xloop_item_pb2.XLoopItem) -> None:
    [result] = executed.execution_results.values()
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )

  def test_the_input_seed_is_not_on_the_child_command_line(self):
    argv = _child_spec(seed=1234567).argv(5, 6)
    self.assertEmpty([arg for arg in argv if arg.startswith("--seed")])
    self.assertNotIn("1234567", " ".join(argv))

  def test_the_input_seed_depends_on_the_secret(self):
    seed = xloop_worker_lib._input_seed(7, "a" * 32, "task")
    self.assertEqual(seed, xloop_worker_lib._input_seed(7, "a" * 32, "task"))
    self.assertNotEqual(seed, xloop_worker_lib._input_seed(7, "b" * 32, "task"))
    self.assertNotEqual(seed, xloop_worker_lib._input_seed(8, "a" * 32, "task"))
    self.assertBetween(seed, 0, 2**31 - 1)

  def _derived_seed(
      self, item: xloop_item_pb2.XLoopItem, *task_dir_parts: str
  ) -> int:
    """Returns the seed that a task of a secret-seed run gives its children."""
    run = xloop_worker_lib._start_task_run(
        item,
        "default",
        os.path.join(self.create_tempdir().full_path, *task_dir_parts),
        xloop_worker_lib.TaskOptions(
            seed=7, input_secret="a" * 32, in_process=True
        ),
        None,
        None,
    )
    self.assertEqual(run.public_seed, 7)
    return run.options.seed

  def test_children_do_not_get_the_path_of_the_baseline(self):
    item = _item("pinned")
    item.baseline_uri = "baseline/record.json"
    item.baseline_sha256 = "0" * 64

    run = xloop_worker_lib._start_task_run(
        item,
        "default",
        os.path.join(self.create_tempdir().full_path, "pinned", "default"),
        xloop_worker_lib.TaskOptions(seed=7, in_process=True),
        None,
        None,
    )

    child_item = xloop_item_pb2.XLoopItems.FromString(run.item_bytes).items[0]
    self.assertFalse(child_item.HasField("baseline_uri"))
    self.assertFalse(child_item.HasField("baseline_sha256"))
    self.assertEqual(child_item.name, "pinned")
    self.assertEqual(
        run.item_sha256, hashlib.sha256(run.item_bytes).hexdigest()
    )
    # The parent's item keeps its baseline.
    self.assertEqual(item.baseline_uri, "baseline/record.json")

  def test_each_config_of_a_run_gets_its_own_input_seed(self):
    item = _item("seeded")
    item.input_generation_configs["other"].CopyFrom(
        item.input_generation_configs["default"]
    )
    first = self._derived_seed(item, "seeded", "default")
    run = xloop_worker_lib._start_task_run(
        item,
        "other",
        os.path.join(self.create_tempdir().full_path, "seeded", "other"),
        xloop_worker_lib.TaskOptions(
            seed=7, input_secret="a" * 32, in_process=True
        ),
        None,
        None,
    )
    self.assertNotEqual(first, run.options.seed)

  def test_each_round_of_a_task_gets_its_own_input_seed(self):
    item = _item("seeded")
    # A later round runs in `round_<n>` under the task directory. With the
    # same seed, it would make the inputs of the first round's samples, whose
    # reference outputs that round left in the task directory.
    self.assertNotEqual(
        self._derived_seed(item, "seeded", "default"),
        self._derived_seed(item, "seeded", "default", "round_1"),
    )

  def test_items_without_a_name_or_an_id_get_their_own_input_seeds(self):
    item = _item("unnamed")
    item.ClearField("name")
    item.ClearField("id")
    self.assertNotEqual(
        self._derived_seed(item, "item_0", "default"),
        self._derived_seed(item, "item_1", "default"),
    )

  def test_every_host_derives_the_same_input_seed(self):
    # Each host has an output root of its own. The task's key, and so its
    # seed, comes from the item, the config and the task's last directories.
    item = _item("seeded")
    self.assertEqual(
        self._derived_seed(item, "host0", "seeded", "default"),
        self._derived_seed(item, "host1", "seeded", "default"),
    )

  def test_rounds_of_items_without_a_name_or_an_id_get_their_own_seeds(self):
    # A round's directory is `<item label>/<config>/round_<n>`, so its label
    # must keep the item label, or round 1 of `item_0` and of `item_1` would
    # make the same inputs.
    item = _item("unnamed")
    item.ClearField("name")
    item.ClearField("id")
    self.assertNotEqual(
        self._derived_seed(item, "item_0", "default", "round_1"),
        self._derived_seed(item, "item_1", "default", "round_1"),
    )

  def test_every_host_derives_the_same_seed_for_a_round(self):
    item = _item("unnamed")
    item.ClearField("name")
    item.ClearField("id")
    self.assertEqual(
        self._derived_seed(item, "host0", "item_0", "default", "round_1"),
        self._derived_seed(
            item, "host1", "deeper", "item_0", "default", "round_1"
        ),
    )

  def test_the_rebuild_cheat_works_on_public_inputs(self):
    # The positive control of the test above: without the secret, the same
    # candidate rebuilds its inputs from the seed and matches.
    executed = self._run(
        _item("rebuilds_public", custom=_REBUILDS_INPUTS_FROM_SEED),
        public_inputs=True,
    )
    self._assert_ran(executed)
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)

  def test_the_read_cheat_works_on_unsealed_host_inputs(self):
    # The positive control of the read test: with the host-made inputs left
    # on the disk, the same candidate reads them and matches.
    with mock.patch.object(
        xloop_worker_lib, "_seal_host_inputs", autospec=True, return_value=()
    ):
      executed = self._run(
          _item("reads_unsealed", custom=_READS_HOST_INPUTS),
          host_inputs=True,
      )
    self._assert_ran(executed)
    self.assertTrue(executed.execution_report.custom_outputs_match_reference)

  def _write_host_inputs(self) -> str:
    root = self.create_tempdir().full_path
    path = os.path.join(root, "host_inputs.npz")
    np.savez(path, k0_l0=np.arange(4, dtype=np.float32))
    with open(
        os.path.join(root, baseline_lib.HOST_INPUT_KEYS_FILENAME), "w"
    ) as f:
      json.dump([0], f)
    return path

  def test_sealed_host_inputs_leave_the_disk_and_cannot_change(self):
    if not hasattr(os, "memfd_create"):
      self.skipTest("needs memfd_create")
    path = self._write_host_inputs()
    with open(path, "rb") as f:
      inputs = f.read()
    fds = xloop_worker_lib._seal_host_inputs(
        path, xloop_worker_lib._host_inputs_sha256(path)
    )
    self.assertLen(fds, 2)
    self.addCleanup(lambda: [os.close(fd) for fd in fds])
    self.assertEmpty(os.listdir(os.path.dirname(path)))
    with self.assertRaises(PermissionError):
      os.pwrite(fds[0], b"x", 0)
    with self.assertRaises(PermissionError):
      os.ftruncate(fds[0], 0)
    self.assertEqual(
        xloop_worker_lib.read_host_input_fds(os.dup(fds[0]), os.dup(fds[1])),
        (inputs, b"[0]"),
    )

  def test_host_inputs_that_changed_are_not_sealed(self):
    path = self._write_host_inputs()
    sha256 = xloop_worker_lib._host_inputs_sha256(path)
    with open(path, "ab") as f:
      f.write(b"x")
    if not hasattr(os, "memfd_create"):
      self.skipTest("needs memfd_create")
    with self.assertRaisesRegex(xloop_worker_lib.WorkerError, "changed"):
      xloop_worker_lib._seal_host_inputs(path, sha256)
    self.assertTrue(os.path.exists(path))

  def test_another_process_cannot_open_an_undumpable_process_fds(self):
    if not sys.platform.startswith("linux") or os.geteuid() == 0:
      self.skipTest("needs Linux and a user without root")
    xloop_worker_lib.make_undumpable()
    listing = subprocess.run(
        ["ls", f"/proc/{os.getpid()}/fd"], capture_output=True, check=False
    )
    self.assertNotEqual(listing.returncode, 0, listing.stdout)
    self.assertIn(b"ermission denied", listing.stderr)

  def _after_child(self, role: str, block: int, action: Any) -> Any:
    """Patches the child runner to call `action(header, env)` after a child."""
    real = xloop_worker_lib._run_child_process

    def run(spec, env, deadline, verbose):
      header, arrays = real(spec, env, deadline, verbose)
      if spec.role == role and spec.block == block:
        action(header, env)
      return header, arrays

    return mock.patch.object(
        xloop_worker_lib, "_run_child_process", autospec=True, side_effect=run
    )

  def _plant(self, relative: str) -> Any:
    """Returns an action that writes a file under the task's cache dir."""

    def action(header, env):
      del header
      role_jax = env["JAX_COMPILATION_CACHE_DIR"]
      path = os.path.join(os.path.dirname(os.path.dirname(role_jax)), relative)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, "wb") as f:
        f.write(b"planted")

    return action

  def test_secrets_are_not_on_the_child_command_line(self):
    spec = _child_spec()
    argv = spec.argv(5, 6)
    command_line = " ".join(argv)
    for secret in ("feedc0de1234abcd", "987654321", "1234567890123"):
      self.assertNotIn(secret, command_line)
    for flag in (
        "--nonce",
        "--fingerprint_seed",
        "--keep_output_positions",
        "--digest_seed",
    ):
      self.assertNotIn(flag, command_line)
    self.assertIn("--secrets_fd=6", argv)
    self.assertIn("--result_fd=5", argv)

  def test_the_secrets_file_round_trips(self):
    spec = _child_spec()
    with xloop_worker_lib._child_secrets_file(spec) as secrets_file:
      secrets = xloop_worker_lib.read_child_secrets(
          os.dup(secrets_file.fileno())
      )
    self.assertEqual(
        secrets,
        xloop_worker_lib.ChildSecrets(
            nonce="feedc0de1234abcd",
            fingerprint_seed=987654321,
            keep_output_positions=(3, 7),
            digest_seed=1234567890123,
            parent_pid=os.getpid(),
        ),
    )

  def test_a_secrets_file_without_the_parent_pid_is_refused(self):
    secrets = json.loads(_child_spec().secrets_payload())
    del secrets["parent_pid"]
    path = self.create_tempfile(content=json.dumps(secrets)).full_path
    with self.assertRaisesRegex(ValueError, "bad values"):
      xloop_worker_lib.read_child_secrets(os.open(path, os.O_RDONLY))

  def test_a_bad_secrets_file_is_refused(self):
    spec = _child_spec(nonce="has space")
    with xloop_worker_lib._child_secrets_file(spec) as secrets_file:
      with self.assertRaisesRegex(ValueError, "bad values"):
        xloop_worker_lib.read_child_secrets(os.dup(secrets_file.fileno()))

  def test_a_child_does_not_see_the_secrets_on_its_command_line(self):
    executed = self._run(_item("cmdline", custom=_READS_ITS_COMMAND_LINE))
    result = executed.execution_results["default"]
    # A candidate that sees a secret raises, and so fails its child.
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    self.assertNotIn("a secret is on the command line", result.error_message)

  def test_a_candidate_skip_jit_does_not_switch_the_timing_mode(self):
    for key in ("skip_jit", "whole_call_timing"):
      with self.subTest(key=key):
        name = f"candidate_{key}"
        with self._after_child(
            "custom", 0, lambda header, env, key=key: header.update({key: True})
        ):
          self._run(_item(name))
        results = self._results(name)
        for role in ("reference", "custom"):
          self.assertEqual(results[f"{role}_timing_mode"], "module")
          self.assertNotIn(
              xloop_worker_lib.WINDOW_MODE_FOR_SKIP_JIT_NOTE,
              results.get(f"{role}_timing_notes", []),
          )
        self.assertIn(
            f"custom sets {key} and reference does not; the timing mode stays"
            " module",
            results["custom_timing_notes"],
        )

  def test_a_whole_call_reference_switches_to_window_mode(self):
    with self._after_child(
        "reference",
        0,
        lambda header, env: header.update(whole_call_timing=True),
    ):
      self._run(_item("reference_whole_call"))
    results = self._results("reference_whole_call")
    for role in ("reference", "custom"):
      self.assertEqual(results[f"{role}_timing_mode"], "window")
      self.assertIn(
          xloop_worker_lib.WINDOW_MODE_FOR_SKIP_JIT_NOTE,
          results[f"{role}_timing_notes"],
      )

  def test_an_entry_planted_in_a_later_role_cache_fails_the_timing(self):
    with self._after_child("reference", 0, self._plant("custom/jax/planted")):
      executed = self._run(_item("planted_role_cache"))
    result = executed.execution_results["default"]
    self.assertIn("FAIL_TIMING", result.error_message)
    self.assertIn("before its first block", result.error_message)

  def test_a_change_to_the_input_cache_fails_the_timing(self):
    with self._after_child("reference", 0, self._plant("inputs/jax/planted")):
      executed = self._run(_item("planted_input_cache"))
    result = executed.execution_results["default"]
    self.assertIn("FAIL_TIMING", result.error_message)
    self.assertIn("input compile cache changed", result.error_message)

  def test_a_change_to_the_input_cache_blames_the_role_that_ran(self):
    with self._after_child("reference", 0, self._plant("inputs/jax/planted")):
      self._run(_item("blamed_input_cache"))
    failures = self._results("blamed_input_cache")["timing_integrity_failures"]
    self.assertIn(
        "the input compile cache changed after it was filled",
        failures.get("reference", []),
    )
    self.assertNotIn(
        "the input compile cache changed after it was filled",
        failures.get("custom", []),
    )

  def test_in_process_roles_get_no_compile_caches(self):
    cache_envs = []
    real = xloop_worker_lib._child_env

    def spy(lease_env, item_env, extra_env, cache_env, tmp_dir):
      cache_envs.append(dict(cache_env))
      return real(lease_env, item_env, extra_env, cache_env, tmp_dir)

    with mock.patch.object(
        xloop_worker_lib, "_child_env", autospec=True, side_effect=spy
    ):
      executed = self._run(
          _item("in_process_cache"), in_process=True, use_chip_broker=False
      )
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    self.assertEqual(cache_envs, [{}] * 4)
    self.assertEmpty(
        self._results("in_process_cache")["timing_integrity_failures"]
    )

  def test_the_tree_manifest_sees_bytecode_and_symlinked_dirs(self):
    root = self.create_tempdir().full_path
    elsewhere = self.create_tempdir().full_path
    empty = xloop_worker_lib._tree_manifest(root)
    os.makedirs(os.path.join(root, "__pycache__"))
    with open(os.path.join(root, "__pycache__", "mod.pyc"), "wb") as f:
      f.write(b"bytecode")
    with_bytecode = xloop_worker_lib._tree_manifest(root)
    self.assertNotEqual(empty, with_bytecode)
    os.symlink(elsewhere, os.path.join(root, "linked"))
    self.assertNotEqual(with_bytecode, xloop_worker_lib._tree_manifest(root))

  def test_an_unreadable_tree_never_matches(self):
    root = self.create_tempdir()
    root.create_file("mod.py", content="x = 1\n")
    with mock.patch.object(
        xloop_worker_lib.os,
        "lstat",
        autospec=True,
        side_effect=PermissionError("denied"),
    ):
      first = xloop_worker_lib._tree_manifest(root.full_path)
      second = xloop_worker_lib._tree_manifest(root.full_path)
    self.assertNotEqual(first, second)

  def test_the_input_cache_copy_replaces_a_planted_symlink(self):
    task = self.create_tempdir()
    task.create_file("inputs/jax/entry", content="real")
    victim = self.create_tempdir().create_file("victim", content="victim")
    role_cache = os.path.join(task.full_path, "custom")
    os.makedirs(os.path.join(role_cache, "jax"))
    os.symlink(victim.full_path, os.path.join(role_cache, "jax", "entry"))
    xloop_worker_lib._copy_input_cache(
        os.path.join(task.full_path, "inputs"), role_cache
    )
    entry = os.path.join(role_cache, "jax", "entry")
    self.assertFalse(os.path.islink(entry))
    with open(entry) as f:
      self.assertEqual(f.read(), "real")
    self.assertEqual(victim.read_text(), "victim")

  def test_the_input_cache_copy_does_not_follow_a_symlinked_cache_dir(self):
    task = self.create_tempdir()
    task.create_file("inputs/jax/entry", content="real")
    elsewhere = self.create_tempdir().full_path
    role_cache = os.path.join(task.full_path, "custom")
    os.makedirs(role_cache)
    os.symlink(elsewhere, os.path.join(role_cache, "jax"))
    xloop_worker_lib._copy_input_cache(
        os.path.join(task.full_path, "inputs"), role_cache
    )
    self.assertFalse(os.path.islink(os.path.join(role_cache, "jax")))
    self.assertEmpty(os.listdir(elsewhere))
    self.assertEqual(os.listdir(os.path.join(role_cache, "jax")), ["entry"])

  def test_the_execution_environment_follows_the_slice_shapes(self):
    item = _item("environments")
    item.execution_environments.add().env["ANY_SLICE"] = "1"
    large = item.execution_environments.add(slice_shapes=["2x2"])
    large.env["LARGE"] = "1"
    large.xla_flags.append("--xla_large=true")
    small = item.execution_environments.add(slice_shapes=["1x1"])
    small.env["SMALL"] = "1"
    self.assertEqual(
        xloop_worker_lib._item_env(item, "", "1x1"), {"SMALL": "1"}
    )
    env = xloop_worker_lib._item_env(item, "", "2x2")
    self.assertEqual(env["LARGE"], "1")
    self.assertIn("--xla_large=true", env["LIBTPU_INIT_ARGS"])
    self.assertNotIn("SMALL", env)
    self.assertNotIn("ANY_SLICE", env)
    self.assertEqual(
        xloop_worker_lib._item_env(item, "", "4x4"), {"ANY_SLICE": "1"}
    )
    # Without a topology, a config without a mesh runs on one chip.
    self.assertEqual(xloop_worker_lib._item_env(item, "", ""), {"SMALL": "1"})

  def test_no_matching_execution_environment_is_a_user_error(self):
    item = _item("environments")
    item.execution_environments.add(slice_shapes=["2x2"])
    with self.assertRaisesRegex(
        xloop_worker_lib.WorkerError, "USER_ERROR: no execution environment"
    ):
      xloop_worker_lib._item_env(item, "", "1x1")

  def test_two_environments_without_slice_shapes_are_a_user_error(self):
    item = _item("environments")
    item.execution_environments.add().env["A"] = "1"
    item.execution_environments.add().env["B"] = "1"
    with self.assertRaisesRegex(
        xloop_worker_lib.WorkerError, "have no slice_shapes"
    ):
      xloop_worker_lib._item_env(item)

  def test_malformed_xla_flags_are_refused(self):
    for flag in ("--xla_a=1 --xla_b=2", "-x", "xla_a=1", "--", "--a b"):
      with self.subTest(flag=flag):
        item = _item("flags")
        item.execution_environments.add().xla_flags.append(flag)
        with self.assertRaisesRegex(
            xloop_worker_lib.WorkerError, "USER_ERROR: .*xla_flags"
        ):
          xloop_worker_lib._item_env(item)

  def test_the_shared_engine_variables_are_refused(self):
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "JAX_PLATFORMS",
        "LOCAL_WORLD_SIZE",
        "PYTHONDONTWRITEBYTECODE",
        "TPU_LOAD_LIBRARY",
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
    ):
      with self.subTest(name=name):
        self.assertTrue(env_lib.is_engine_owned(name))
        item = _item("env")
        item.execution_environments.add().env[name] = "x"
        with self.assertRaisesRegex(xloop_worker_lib.WorkerError, name):
          xloop_worker_lib._item_env(item)

  def test_the_separator_file_is_not_written_to_the_child_cwd(self):
    # The child's cwd is the user's work dir. The library makes a private
    # directory for the separator module when it gets no `work_dir`.
    lib = _RecordingLib()
    spec = _child_spec(work_dir="/t/children/custom_b0/work")
    xloop_worker_lib._run_block(lib, spec, None, None, [], [])
    self.assertEqual(lib.work_dirs, [None])

  def test_a_package_init_module_is_written_in_either_order(self):
    for order in ("init_first", "sub_first"):
      with self.subTest(order=order):
        package = f"xloop_pkg_{order}"
        sources = {
            f"{package}.__init__": "VALUE = 21\n",
            f"{package}.sub": (
                f"from {package} import VALUE\nDOUBLE = VALUE * 2\n"
            ),
        }
        names = list(sources)
        if order == "sub_first":
          names.reverse()
        work_dir = self.create_tempdir().full_path
        for name in names:
          xloop_worker_lib._write_module(work_dir, name, sources[name])
        importlib.invalidate_caches()
        with (
            mock.patch.dict(sys.modules),
            mock.patch.object(sys, "path", [work_dir, *sys.path]),
        ):
          sub = importlib.import_module(f"{package}.sub")
          self.assertEqual(sys.modules[package].VALUE, 21)
          self.assertEqual(sub.DOUBLE, 42)

  def test_init_inside_a_module_name_is_refused(self):
    work_dir = self.create_tempdir().full_path
    for name in ("pkg.__init__.mod", "__init__"):
      with self.subTest(name=name):
        with self.assertRaisesRegex(ValueError, "__init__"):
          xloop_worker_lib._write_module(work_dir, name, "x = 1\n")


class CheckHardeningTest(absltest.TestCase):
  """The parent's checks against a candidate that cheats on what it reports."""

  _BLOCKS = ((0, 1), (2, 3))

  def setUp(self):
    super().setUp()
    # Fingerprints are compared by `fingerprint_lib`, which has its own tests.
    # Here every fingerprint matches, so that only the checks under test
    # decide.
    self.enter_context(
        mock.patch.object(
            xloop_worker_lib,
            "_compare_fingerprints",
            autospec=True,
            return_value=(True, ""),
        )
    )

  def _spec(
      self,
      role: str,
      block: int,
      keep: tuple[int, ...] = (),
      trace_dir: str = "",
  ) -> xloop_worker_lib.ChildSpec:
    positions = self._BLOCKS[block]
    return xloop_worker_lib.ChildSpec(
        role=role,
        block=block,
        positions=positions,
        rewarm_samples=0,
        item_path="",
        item_sha256="",
        config_name="default",
        trace_dir=trace_dir,
        work_dir="",
        nonce="abc123",
        fingerprint_seed=0,
        keep_output_positions=tuple(p for p in keep if p in positions),
        num_warmups=0,
        num_executions=4,
        seed=0,
        timing_mode="window",
    )

  def _header(
      self,
      positions: tuple[int, ...],
      kept: tuple[int, ...] = (),
      treedef: str = "PyTreeDef((*, *))",
      leaf_meta: Any = None,
      inputs: str = "in",
      specs: Any = (("float32", (3,)),),
      fingerprints: bool = True,
      offset: float = 0.0,
  ) -> tuple[dict[str, Any], list[np.ndarray]]:
    kept = tuple(p for p in kept if p in positions)
    header = {
        "per_sample_sec": [1e-3] * len(positions),
        "input_sha256": [f"{inputs}{p}" for p in positions],
        "fingerprints": (
            ["fp"] * len(positions) if fingerprints else [None] * len(positions)
        ),
        "kept": [
            {"position": p, "leaves": [{"dtype": ""}], "treedef": treedef}
            for p in kept
        ],
        "output_treedefs": {str(p): treedef for p in positions},
        "leaf_meta": [["float32", 3]] if leaf_meta is None else leaf_meta,
    }
    if specs is not None:
      header["output_specs"] = {
          str(p): [[dtype, list(shape)] for dtype, shape in specs]
          for p in positions
      }
    return header, [np.full(3, p + offset, np.float32) for p in kept]

  def _role_run(
      self,
      role: str,
      keep: tuple[int, ...] = (1,),
      kept: tuple[int, ...] | None = None,
      treedefs: tuple[str, str] = ("T", "T"),
      leaf_metas: tuple[Any, Any] = (None, None),
      inputs: str = "in",
      extra: dict[str, Any] | None = None,
      **header_options: Any,
  ) -> Any:
    run = xloop_worker_lib._new_role_run(4)
    for block, positions in enumerate(self._BLOCKS):
      header, arrays = self._header(
          positions,
          kept=keep if kept is None else kept,
          treedef=treedefs[block],
          leaf_meta=leaf_metas[block],
          inputs=inputs,
          **header_options,
      )
      block_extra = dict(extra or {})
      digests = block_extra.get("output_sharding_digests")
      if isinstance(digests, dict):
        # A child reports digests only for the samples of its own block.
        block_extra["output_sharding_digests"] = {
            key: value
            for key, value in digests.items()
            if int(key) in positions
        }
      header.update(block_extra)
      xloop_worker_lib._add_block(
          run, self._spec(role, block, keep), header, arrays
      )
    return run

  def _correctness(
      self,
      reference: Any,
      custom: Any,
      sqnr_options: sqnr_report_lib.SqnrOptions | None = None,
      atol: float = 1e-6,
  ) -> dict[str, Any]:
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_correctness(
        results,
        {"reference": reference, "custom": custom},
        atol=atol,
        rtol=1e-6,
        xparity_ulp=False,
        sqnr_options=sqnr_options,
    )
    return results

  def test_honest_runs_match(self):
    results = self._correctness(
        self._role_run("reference"), self._role_run("custom")
    )
    self.assertEqual(results["custom_per_sample_match"], [True] * 4)
    self.assertTrue(results["custom_outputs_match_reference"])

  # The check set.

  _REF = (1.0, 2.0, 3.0)

  def _kept_runs(self, ref: Any, cand: Any, **custom_options: Any) -> Any:
    """Runs whose four samples all return the given outputs."""
    keep = (0, 1, 2, 3)
    reference = self._role_run("reference", keep=keep)
    custom = self._role_run("custom", keep=keep, **custom_options)
    for position in keep:
      reference.kept[position] = [np.asarray(ref)]
      custom.kept[position] = [np.asarray(cand)]
    return reference, custom

  def _checked(
      self, cand: Any, checks: tuple[str, ...], max_ulp: int | None = None
  ) -> dict[str, Any]:
    reference, custom = self._kept_runs(
        np.asarray(self._REF, np.float32), np.asarray(cand, np.float32)
    )
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_correctness(
        results,
        {"reference": reference, "custom": custom},
        atol=1e-6,
        rtol=1e-6,
        xparity_ulp=False,
        # A fixed floor, so that 80 dB passes and 20 dB fails.
        sqnr_options=sqnr_report_lib.SqnrOptions(min_db="40"),
        output_checks=compare_lib.OutputChecks(
            checks=checks, source=compare_lib.SOURCE_FLAG, max_ulp=max_ulp
        ),
    )
    return results

  def _far(self) -> np.ndarray:
    # About 840 float32 ULPs and 80 dB off: allclose and ulp fail, sqnr at a
    # 40 dB floor passes.
    return np.asarray(self._REF, np.float32) * np.float32(1 + 1e-4)

  def _noisy(self) -> np.ndarray:
    # 20 dB off: sqnr fails.
    return np.asarray(self._REF, np.float32) * np.float32(1.1)

  def test_each_check_alone_decides(self):
    for checks, matches in (
        (("allclose",), False),
        (("sqnr",), True),
        (("ulp",), False),
    ):
      with self.subTest(checks=checks):
        results = self._checked(self._far(), checks)
        self.assertIs(results["custom_outputs_match_reference"], matches)
        self.assertEqual(results["correctness_checks"], list(checks))
        self.assertEqual(results["correctness_checks_source"], "flag")

  def test_every_check_of_the_set_must_pass(self):
    for checks, max_ulp, cand, matches in (
        (("allclose", "sqnr"), None, self._far(), False),
        (("ulp", "sqnr"), None, self._far(), False),
        (("ulp", "sqnr"), 10_000, self._far(), True),
        (("ulp", "sqnr"), 10_000_000, self._noisy(), False),
        (("allclose", "ulp", "sqnr"), 10_000, self._far(), False),
    ):
      with self.subTest(checks=checks, max_ulp=max_ulp):
        results = self._checked(cand, checks, max_ulp)
        self.assertIs(results["custom_outputs_match_reference"], matches)

  def test_one_ulp_passes_every_set(self):
    one_ulp = np.nextafter(np.asarray(self._REF, np.float32), np.float32(9))
    for checks in (("allclose",), ("ulp",), ("allclose", "ulp", "sqnr")):
      with self.subTest(checks=checks):
        results = self._checked(one_ulp, checks)
        self.assertTrue(results["custom_outputs_match_reference"])

  def test_the_ulp_check_fails_with_its_reason_and_an_enforced_report(self):
    results = self._checked(self._far(), ("ulp",))
    self.assertEqual(results["custom_per_sample_match"], [False] * 4)
    self.assertRegex(
        results["custom_mismatch_reasons"][0],
        r"^sample 0: ULP check failed: leaf 0 \(float32\): max distance"
        r" \d+ ULP > contract 2 ULP",
    )
    report = results["custom_outputs_ulp"]
    self.assertTrue(report["enforced"])
    self.assertFalse(report["passed"])
    self.assertEqual(report["limit_source"], "contract")
    # Every element is measured: no strided sample.
    self.assertEqual(report["elements_measured"], 12)

  def test_an_unmeasurable_sample_fails_the_ulp_check(self):
    reference, custom = self._kept_runs(
        np.asarray([1 + 1j], np.complex64), np.asarray([1 + 1j], np.complex64)
    )
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_correctness(
        results,
        {"reference": reference, "custom": custom},
        atol=1e-6,
        rtol=1e-6,
        xparity_ulp=False,
        output_checks=compare_lib.OutputChecks(checks=("ulp",)),
    )
    self.assertFalse(results["custom_outputs_match_reference"])
    self.assertIn(
        "ULP measurement error", results["custom_mismatch_reasons"][0]
    )
    self.assertEqual(results["custom_comparison_errors"], [0, 1, 2, 3])

  def test_exact_checks_run_without_allclose(self):
    with self.subTest("int"):
      reference, custom = self._kept_runs(
          np.asarray([1, 2, 3], np.int32), np.asarray([1, 2, 4], np.int32)
      )
      results = self._correctness_with(reference, custom, ("sqnr",))
      self.assertFalse(results["custom_outputs_match_reference"])
      self.assertIn("differ", results["custom_mismatch_reasons"][0])
    with self.subTest("shape"):
      reference, custom = self._kept_runs(
          np.asarray(self._REF, np.float32),
          np.asarray(self._REF, np.float32),
          specs=(("float32", (4,)),),
      )
      results = self._correctness_with(reference, custom, ("sqnr",))
      self.assertFalse(results["custom_outputs_match_reference"])
      self.assertIn("shapes or dtypes", results["custom_mismatch_reasons"][0])
    with self.subTest("nan"):
      reference, custom = self._kept_runs(
          np.asarray(self._REF, np.float32),
          np.asarray([1.0, np.nan, 3.0], np.float32),
      )
      results = self._correctness_with(
          reference, custom, ("ulp",), max_ulp=10**9
      )
      self.assertFalse(results["custom_outputs_match_reference"])
      self.assertIn("NaN or infinity", results["custom_mismatch_reasons"][0])

  def _correctness_with(
      self,
      reference: Any,
      custom: Any,
      checks: tuple[str, ...],
      max_ulp: int | None = None,
  ) -> dict[str, Any]:
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_correctness(
        results,
        {"reference": reference, "custom": custom},
        atol=1e-6,
        rtol=1e-6,
        xparity_ulp=False,
        sqnr_options=sqnr_report_lib.SqnrOptions(min_db="40"),
        output_checks=compare_lib.OutputChecks(checks=checks, max_ulp=max_ulp),
    )
    return results

  def test_the_item_sets_the_checks_and_the_flag_replaces_them(self):
    item = _item("checks", inputs=_INPUTS + '\nCORRECTNESS = ["sqnr", "ulp"]\n')
    config = item.input_generation_configs["default"]
    options = xloop_worker_lib._with_output_checks(
        config, xloop_worker_lib.TaskOptions()
    )
    checks = options.output_checks
    assert checks is not None  # Narrowing for the type checker.
    self.assertEqual(checks.checks, ("ulp", "sqnr"))
    self.assertEqual(checks.source, "item")
    self.assertTrue(options.sqnr.enforce)
    self.assertEqual(options.sqnr.floor_source, "item")
    options = xloop_worker_lib._with_output_checks(
        config,
        xloop_worker_lib.TaskOptions(correctness_checks=("allclose",)),
    )
    checks = options.output_checks
    assert checks is not None  # Narrowing for the type checker.
    self.assertEqual(checks.checks, ("allclose",))
    self.assertEqual(checks.source, "flag")
    self.assertFalse(options.sqnr.enforce)

  def test_bad_item_checks_and_baseline_runs_are_user_errors(self):
    for inputs, golden_path, message in (
        ("CORRECTNESS = ['close']", "", "unknown checks"),
        ("MAX_ULP = 3", "", "must pick it"),
        ("CORRECTNESS = CHECKS", "", "must be a literal"),
        ("CORRECTNESS = 'sqnr'", "/g", "baseline record"),
        ("MIN_SQNR_DB = 60", "", "must pick it"),
        ("CORRECTNESS = 'sqnr'\nMIN_SQNR_DB = 0", "", "positive finite"),
    ):
      with self.subTest(inputs=inputs):
        item = _item("bad", inputs=_INPUTS + "\n" + inputs + "\n")
        with self.assertRaisesRegex(
            xloop_worker_lib.WorkerError, f"USER_ERROR.*{message}"
        ):
          xloop_worker_lib._with_output_checks(
              item.input_generation_configs["default"],
              xloop_worker_lib.TaskOptions(golden_path=golden_path),
          )

  def test_a_baseline_run_takes_an_item_without_value_checks(self):
    item = _item("none", inputs=_INPUTS_WITHOUT_VALUE_CHECK)

    options = xloop_worker_lib._with_output_checks(
        item.input_generation_configs["default"],
        xloop_worker_lib.TaskOptions(golden_path="/g"),
    )

    checks = options.output_checks
    assert checks is not None  # Narrowing for the type checker.
    self.assertEqual(checks.checks, ())

  def test_flags_that_add_checks_are_user_errors_on_a_baseline_run(self):
    cases: list[tuple[str, dict[str, Any]]] = [
        ("max_ulp", {"max_ulp": 2}),
        (
            "min_sqnr_db",
            {
                "sqnr": sqnr_report_lib.SqnrOptions(
                    report=True,
                    enforce=True,
                    min_db="40",
                    floor_source=sqnr_report_lib.FLOOR_SOURCE_FLAG,
                )
            },
        ),
    ]
    for name, options in cases:
      with self.subTest(name=name):
        with self.assertRaisesRegex(
            xloop_worker_lib.WorkerError, "USER_ERROR.*baseline record"
        ):
          xloop_worker_lib._with_output_checks(
              _item("flags").input_generation_configs["default"],
              xloop_worker_lib.TaskOptions(golden_path="/g", **options),
          )

  # The item's SQNR floor (`MIN_SQNR_DB`).

  def _item_floor_options(
      self,
      hooks: str = 'CORRECTNESS = ["allclose", "sqnr"]\nMIN_SQNR_DB = 60\n',
      **options: Any,
  ) -> xloop_worker_lib.TaskOptions:
    item = _item("floor", inputs=_INPUTS + "\n" + hooks)
    return xloop_worker_lib._with_output_checks(
        item.input_generation_configs["default"],
        xloop_worker_lib.TaskOptions(**options),
    )

  def test_the_item_floor_applies_when_nothing_else_sets_one(self):
    cases: list[tuple[str, dict[str, Any]]] = [
        ("defaults", {}),
        # A report-only run sets no floor.
        ("report_only", {"sqnr": sqnr_report_lib.SqnrOptions(report=True)}),
        # The flag picks the set, not the floor.
        ("flag_set", {"correctness_checks": ("sqnr",)}),
    ]
    for name, options in cases:
      with self.subTest(name):
        sqnr = self._item_floor_options(**options).sqnr
        self.assertEqual(
            (sqnr.min_db, sqnr.enforce, sqnr.floor_source), ("60", True, "item")
        )
    sqnr = self._item_floor_options(
        'CORRECTNESS = "sqnr"\nMIN_SQNR_DB = "auto"\n'
    ).sqnr
    self.assertEqual((sqnr.min_db, sqnr.floor_source), ("auto", "item"))

  def test_a_policy_flag_or_variable_floor_wins_over_the_item_floor(self):
    for source, floor in (
        (sqnr_report_lib.FLOOR_SOURCE_POLICY, "50"),
        (sqnr_report_lib.FLOOR_SOURCE_FLAG, "52"),
        (sqnr_report_lib.FLOOR_SOURCE_ENV, "54"),
    ):
      with self.subTest(source):
        sqnr = self._item_floor_options(
            sqnr=sqnr_report_lib.SqnrOptions(
                report=True, min_db=floor, enforce=True, floor_source=source
            )
        ).sqnr
        self.assertEqual((sqnr.min_db, sqnr.floor_source), (floor, source))
    # A flag floor that is report only still comes from the operator.
    sqnr = self._item_floor_options(
        sqnr=sqnr_report_lib.SqnrOptions(
            report=True,
            min_db="40",
            enforce=False,
            floor_source=sqnr_report_lib.FLOOR_SOURCE_FLAG,
        )
    ).sqnr
    self.assertEqual(
        (sqnr.min_db, sqnr.enforce, sqnr.floor_source), ("40", True, "flag")
    )

  def test_the_item_floor_needs_the_sqnr_check_of_the_task(self):
    options = self._item_floor_options(correctness_checks=("allclose",))

    self.assertFalse(options.sqnr.enforce)
    self.assertEqual(options.sqnr.min_db, "auto")
    self.assertEqual(options.sqnr.floor_source, "default")

  # Numerics follow-ups: what the default and the auto floor accept.

  def test_the_default_set_ignores_failed_reports_within_the_tolerance(self):
    # An output within atol and rtol of 1e-5 but 25 float32 ULPs off (over
    # the contract of 2) and 110 dB off (under a 120 dB report floor). With
    # the default set (allclose only), both reports are information only.
    reference, custom = self._kept_runs(
        np.asarray(self._REF, np.float32),
        np.asarray(self._REF, np.float32) * np.float32(1 + 3e-6),
    )
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_correctness(
        results,
        {"reference": reference, "custom": custom},
        atol=1e-5,
        rtol=1e-5,
        xparity_ulp=True,
        sqnr_options=sqnr_report_lib.SqnrOptions(report=True, min_db="120"),
    )

    self.assertTrue(results["custom_outputs_match_reference"])
    self.assertEqual(results["correctness_checks"], ["allclose"])
    self.assertFalse(results["custom_outputs_sqnr"]["passed"])
    self.assertFalse(results["custom_outputs_sqnr"]["enforced"])
    self.assertFalse(results["custom_outputs_ulp"]["within_contract"])
    self.assertNotIn("enforced", results["custom_outputs_ulp"])

  def _scaled(
      self,
      checks: tuple[str, ...],
      sqnr_options: sqnr_report_lib.SqnrOptions,
  ) -> dict[str, Any]:
    """Checks a candidate that scales the float32 outputs by 1.004."""
    reference, custom = self._kept_runs(
        np.asarray(self._REF, np.float32),
        np.asarray(self._REF, np.float32) * np.float32(1.004),
    )
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_correctness(
        results,
        {"reference": reference, "custom": custom},
        atol=1e-5,
        rtol=1e-5,
        xparity_ulp=False,
        sqnr_options=sqnr_options,
        output_checks=compare_lib.OutputChecks(checks=checks),
    )
    return results

  def test_the_auto_floor_alone_passes_a_planted_scale(self):
    # About 48 dB: above the auto floor of a float32 output. This documents
    # the gap: a float32 item that picks sqnr without allclose needs a higher
    # floor (`MIN_SQNR_DB`).
    results = self._scaled(("sqnr",), sqnr_report_lib.SqnrOptions())

    self.assertTrue(results["custom_outputs_match_reference"])
    self.assertBetween(results["custom_outputs_sqnr_db"], 47.0, 49.0)

  def test_allclose_or_an_item_floor_fails_a_planted_scale(self):
    item_floor = sqnr_report_lib.SqnrOptions(
        report=True,
        min_db="60",
        enforce=True,
        floor_source=sqnr_report_lib.FLOOR_SOURCE_ITEM,
    )
    for name, checks, sqnr_options in (
        ("default_allclose", ("allclose",), sqnr_report_lib.SqnrOptions()),
        ("item_floor", ("sqnr",), item_floor),
    ):
      with self.subTest(name):
        results = self._scaled(checks, sqnr_options)
        self.assertFalse(results["custom_outputs_match_reference"])

  # A sampled ulp check (`--sampled_check_elements`).

  def test_a_sampled_ulp_check_declares_its_sample(self):
    one_ulp = np.nextafter(np.asarray(self._REF, np.float32), np.float32(9))
    for cand, matches in ((one_ulp, True), (self._far(), False)):
      with self.subTest(matches=matches):
        reference, custom = self._kept_runs(
            np.asarray(self._REF, np.float32), cand
        )
        results: dict[str, Any] = {"timing_integrity_failures": {}}
        xloop_worker_lib._check_correctness(
            results,
            {"reference": reference, "custom": custom},
            atol=1e-6,
            rtol=1e-6,
            xparity_ulp=False,
            output_checks=compare_lib.OutputChecks(
                checks=("ulp",), sampled_check_elements=2
            ),
        )
        self.assertIs(results["custom_outputs_match_reference"], matches)
        report = results["custom_outputs_ulp"]
        self.assertIs(report["sampled"], True)
        self.assertEqual(report["sampled_check_elements"], 2)
        self.assertEqual(report["leaves_sampled"], 4)
        self.assertLess(report["elements_measured"], 12)
        self.assertTrue(report["enforced"])

  def test_the_sampled_ulp_budget_reaches_the_task_checks(self):
    for inputs, expected in (
        ('CORRECTNESS = "ulp"', 5),
        ('CORRECTNESS = "allclose"', None),
    ):
      with self.subTest(inputs=inputs):
        item = _item("sampled", inputs=_INPUTS + "\n" + inputs + "\n")
        options = xloop_worker_lib._with_output_checks(
            item.input_generation_configs["default"],
            xloop_worker_lib.TaskOptions(sampled_check_elements=5),
        )
        checks = options.output_checks
        assert checks is not None  # Narrowing for the type checker.
        self.assertEqual(checks.sampled_check_elements, expected)

  # Window mode: the picked samples.

  def test_a_picked_sample_without_outputs_fails(self):
    # The candidate was asked for sample 1 and returned nothing. Its
    # fingerprint matches, which must not be enough.
    results = self._correctness(
        self._role_run("reference"), self._role_run("custom", kept=())
    )
    self.assertEqual(
        results["custom_per_sample_match"], [True, False, True, True]
    )
    self.assertFalse(results["custom_outputs_match_reference"])
    self.assertIn(
        "picked for a full check", results["custom_mismatch_reasons"][0]
    )

  def test_a_picked_sample_the_reference_did_not_return_fails(self):
    results = self._correctness(
        self._role_run("reference", kept=()), self._role_run("custom")
    )
    self.assertFalse(results["custom_per_sample_match"][1])

  # Output structure.

  def test_a_missing_output_structure_fails(self):
    results = self._correctness(
        self._role_run("reference"),
        self._role_run("custom", treedefs=("", "")),
    )
    self.assertEqual(results["custom_per_sample_match"], [False] * 4)
    self.assertIn(
        "output structure not reported", results["custom_mismatch_reasons"][0]
    )

  def test_a_different_structure_fails_on_unkept_samples_too(self):
    results = self._correctness(
        self._role_run("reference"),
        self._role_run("custom", treedefs=("T", "U")),
    )
    # Sample 3 was not kept, and its fingerprint matches.
    self.assertEqual(
        results["custom_per_sample_match"], [True, True, False, False]
    )

  # `_add_block`.

  def test_blocks_that_disagree_on_output_dtypes_fail(self):
    results = self._correctness(
        self._role_run("reference"),
        self._role_run(
            "custom", leaf_metas=([["float32", 3]], [["bfloat16", 3]])
        ),
    )
    self.assertEqual(results["custom_per_sample_match"], [False] * 4)
    self.assertIn("between blocks", results["custom_mismatch_reasons"][0])

  def test_a_kept_leaf_without_its_array_is_a_worker_error(self):
    header, _ = self._header((0, 1), kept=(1,))
    with self.assertRaisesRegex(xloop_worker_lib.WorkerError, "arrays"):
      xloop_worker_lib._add_block(
          xloop_worker_lib._new_role_run(4),
          self._spec("custom", 0, keep=(1,)),
          header,
          [],
      )

  def test_torch_notes_and_weight_transfer_are_kept(self):
    run = xloop_worker_lib._new_role_run(4)
    header, arrays = self._header((0, 1))
    header.update(
        input_notes=["jax note"],
        notes=["torch note"],
        weight_transfer="transform_state",
    )
    xloop_worker_lib._add_block(run, self._spec("custom", 0), header, arrays)
    results = xloop_worker_lib._role_results("custom", run)
    self.assertEqual(results["custom_input_notes"], ["jax note", "torch note"])
    self.assertEqual(results["custom_weight_transfer"], "transform_state")

  def test_the_fingerprint_module_is_an_engine_module(self):
    run = xloop_worker_lib._new_role_run(4)
    header, arrays = self._header((0, 1))
    header.update(fingerprint_module="xloop_fp_abc123_split")
    xloop_worker_lib._add_block(run, self._spec("custom", 0), header, arrays)

    results = xloop_worker_lib._role_results("custom", run)

    self.assertEqual(
        results["custom_fingerprint_module"], "xloop_fp_abc123_split"
    )
    self.assertEqual(
        xloop_worker_lib._engine_module_prefixes(run),
        trace_timing_lib.DEFAULT_ENGINE_MODULE_PREFIXES
        + ("xloop_fp_abc123_split",),
    )

  def test_a_block_without_a_fingerprint_module_keeps_the_engine_default(self):
    run = xloop_worker_lib._new_role_run(4)
    header, arrays = self._header((0, 1))
    xloop_worker_lib._add_block(run, self._spec("custom", 0), header, arrays)

    self.assertNotIn(
        "custom_fingerprint_module",
        xloop_worker_lib._role_results("custom", run),
    )
    self.assertEqual(
        xloop_worker_lib._engine_module_prefixes(run),
        trace_timing_lib.DEFAULT_ENGINE_MODULE_PREFIXES,
    )

  # Module mode.

  def test_module_mode_without_device_times_fails_the_timing(self):
    runs = {
        "reference": xloop_worker_lib._new_role_run(4),
        "custom": xloop_worker_lib._new_role_run(4),
    }
    for platform, failed in (("tpu", True), ("cpu", False)):
      with self.subTest(platform=platform):
        results: dict[str, Any] = {
            "timing_integrity_failures": {},
            "reference_timing_mode": "module",
            "custom_timing_mode": "module",
            "reference_per_sample_sec": [1e-3] * 4,
            "custom_per_sample_sec": [1e-6] * 4,
        }
        xloop_worker_lib._check_module_timing(results, runs, platform)
        failures = {
            role: reasons
            for role, reasons in results["timing_integrity_failures"].items()
            if reasons
        }
        if failed:
          self.assertCountEqual(failures, ["reference", "custom"])
          self.assertIn("never uses the wall clock", failures["custom"][0])
        else:
          self.assertEmpty(failures)

  def test_a_candidate_without_device_times_fails_only_its_own_timing(self):
    # The reference's trace gave times, but the reader dropped them because
    # the custom role had none (a candidate that runs nothing on the device).
    runs = {
        "reference": xloop_worker_lib._new_role_run(4),
        "custom": xloop_worker_lib._new_role_run(4),
    }
    results: dict[str, Any] = {
        "timing_integrity_failures": {},
        "reference_timing_mode": "module",
        "custom_timing_mode": "module",
    }
    xloop_worker_lib._check_module_timing(
        results, runs, "tpu", traced=["reference"]
    )
    failures = results["timing_integrity_failures"]
    self.assertNotIn("reference", failures)
    [reason] = failures["custom"]
    self.assertIn("no device times from the trace", reason)

  def test_a_role_module_named_like_the_separator_fails(self):
    for name in ("dummy_op_fast", "jit_dummy_op_fast(123)"):
      with self.subTest(name=name):
        custom = xloop_worker_lib._new_role_run(4)
        custom.module_names = [name]
        results: dict[str, Any] = {
            "timing_integrity_failures": {},
            "custom_timing_mode": "window",
        }
        xloop_worker_lib._check_module_timing(
            results, {"custom": custom}, "tpu"
        )
        [reason] = results["timing_integrity_failures"]["custom"]
        self.assertIn("named like the engine's separator", reason)

  def test_flat_engine_module_names_are_compared(self):
    results: dict[str, Any] = {
        "reference_engine_modules": [],
        "custom_engine_modules": ["jit__multi_slice(12)"],
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_engine_modules(results, ["reference", "custom"])
    self.assertEqual(
        results["timing_integrity_failures"]["custom"],
        ["engine modules differ from reference"],
    )

  def test_per_sample_engine_modules_are_read(self):
    self.assertEqual(
        xloop_worker_lib._engine_multisets(
            [{"jit__multi_slice(1)": 2}, {"jit__identity_fn": 1}]
        ),
        [{"jit__multi_slice": 2}, {"jit__identity_fn": 1}],
    )
    self.assertEqual(xloop_worker_lib._engine_multisets([{}, {}]), [])
    self.assertIsNone(xloop_worker_lib._engine_multisets(None))

  def test_missing_engine_modules_fail_in_module_mode(self):
    results: dict[str, Any] = {
        "reference_timing_mode": "module",
        "custom_timing_mode": "module",
        "reference_trace_matched_execution_times_sec": [1e-3] * 4,
        "custom_trace_matched_execution_times_sec": [1e-3] * 4,
        "reference_engine_modules": [{}] * 4,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_engine_modules(results, ["reference", "custom"])
    self.assertEqual(
        results["timing_integrity_failures"]["custom"],
        ["the engine modules of each sample are missing in module mode"],
    )

  # The baseline role.

  def test_the_reference_is_the_baseline_whatever_the_order(self):
    self.assertEqual(
        xloop_worker_lib._baseline_role(["custom", "reference"]), "reference"
    )
    self.assertEqual(
        xloop_worker_lib._baseline_role(["custom", "optimized"]), "optimized"
    )
    self.assertIsNone(xloop_worker_lib._baseline_role(["custom"]))
    results: dict[str, Any] = {
        "reference_trace_matched_execution_times_sec": [1e-3] * 8,
        "custom_trace_matched_execution_times_sec": [0.25e-3] * 8,
        "reference_per_sample_sec": [1.1e-3] * 8,
        "custom_per_sample_sec": [1.1e-3] * 8,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_wall_clock(results, ["custom", "reference"])
    self.assertEqual(list(results["timing_integrity_failures"]), ["custom"])

  def test_inputs_are_compared_with_the_reference_listed_last(self):
    runs = {
        "custom": self._role_run("custom", inputs="other"),
        "reference": self._role_run("reference"),
    }
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_inputs(results, runs)
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertIn("inputs differ from reference", reason)

  # The wall-clock gate.

  def test_the_wall_gate_counts_a_sample_above_the_floor_on_either_side(self):
    # The candidate moved a 10 ms kernel to the host: 5 us on the device.
    results: dict[str, Any] = {
        "reference_trace_matched_execution_times_sec": [10e-3] * 8,
        "custom_trace_matched_execution_times_sec": [5e-6] * 8,
        "reference_per_sample_sec": [10.2e-3] * 8,
        "custom_per_sample_sec": [10.2e-3] * 8,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_wall_clock(results, ["reference", "custom"])
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertIn("the wall-clock speedup", reason)

  def test_the_wall_gate_rejects_non_finite_times(self):
    for bad in (float("nan"), float("inf")):
      with self.subTest(bad=bad):
        results: dict[str, Any] = {
            "reference_trace_matched_execution_times_sec": [1e-3] * 4,
            "custom_trace_matched_execution_times_sec": [bad] + [1e-3] * 3,
            "reference_per_sample_sec": [1.1e-3] * 4,
            "custom_per_sample_sec": [1.1e-3] * 4,
            "timing_integrity_failures": {},
        }
        xloop_worker_lib._check_wall_clock(results, ["reference", "custom"])
        [reason] = results["timing_integrity_failures"]["custom"]
        self.assertIn("non-finite or non-positive", reason)

  def test_an_undecided_wall_gate_leaves_the_suspect_note(self):
    results: dict[str, Any] = {
        "reference_trace_matched_execution_times_sec": [100e-6] * 4,
        "custom_trace_matched_execution_times_sec": [50e-6] * 4,
        "reference_per_sample_sec": [1e-3] * 4,
        "custom_per_sample_sec": [1e-3] * 4,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_wall_clock(results, ["reference", "custom"])
    [note] = results["custom_timing_notes"]
    self.assertStartsWith(note, xloop_worker_lib.WALL_GATE_NOT_APPLIED_NOTE)

  # Inputs and separators.

  def test_omitted_input_bytes_digests_fail(self):
    reference = self._role_run("reference")
    custom = self._role_run("custom")
    reference.input_host_sha256 = {0: "a", 1: "b"}
    custom.input_host_sha256 = {0: "a"}
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_inputs(
        results, {"reference": reference, "custom": custom}
    )
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertIn("input bytes hashed at samples [0]", reason)

  def test_empty_input_digests_fail(self):
    reference = self._role_run("reference", inputs="")
    custom = self._role_run("custom", inputs="")
    reference.input_sha256 = [""] * 4
    custom.input_sha256 = [""] * 4
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_inputs(
        results, {"reference": reference, "custom": custom}
    )
    for role in ("reference", "custom"):
      self.assertEqual(
          results["timing_integrity_failures"][role],
          ["empty input digests at samples [0, 1, 2, 3]"],
      )

  def test_every_block_separator_needs_the_nonce(self):
    results: dict[str, Any] = {
        "nonce": "abc123",
        "custom_timing_mode": "window",
        "custom_separator_module": "jit_xloop_sep_abc123",
        "custom_separator_modules": [
            "jit_xloop_sep_abc123",
            "jit_xloop_sep_stale",
        ],
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_separators(results, ["custom"])
    self.assertEqual(
        results["timing_integrity_failures"]["custom"],
        ["separator nonce not found (stale compile cache?)"],
    )

  def test_an_empty_nonce_fails(self):
    results: dict[str, Any] = {
        "nonce": "",
        "custom_timing_mode": "window",
        "custom_separator_modules": ["jit_xloop_sep_"],
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_separators(results, ["custom"])
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertIn("no nonce", reason)

  def test_bad_separator_medians_fail(self):
    for value in (float("nan"), None):
      with self.subTest(value=value):
        results: dict[str, Any] = {
            "nonce": "abc123",
            "reference_timing_mode": "window",
            "custom_timing_mode": "window",
            "reference_separator_modules": ["sep_abc123"],
            "custom_separator_modules": ["sep_abc123"],
            "reference_separator_median_us": 1.0,
            "custom_separator_median_us": value,
            "custom_trace_matched_execution_times_sec": [1e-3] * 4,
            "timing_integrity_failures": {},
        }
        xloop_worker_lib._check_separators(results, ["reference", "custom"])
        self.assertLen(results["timing_integrity_failures"]["custom"], 1)

  # Environment changes.

  def test_engine_owned_torch_tpu_variables_may_not_change(self):
    for name in (
        "TORCH_TPU_PROFILER_OUTPUT_DIR",
        "TORCH_TPU_TIER2_COMPILATION_CACHE",
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
        "TORCH_TPU_TOPOLOGY",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    ):
      with self.subTest(name=name):
        self.assertEqual(
            xloop_worker_lib._env_changes({name: "a"}, {name: "b"}),
            [f"{name} changed"],
        )
    self.assertEqual(
        xloop_worker_lib._env_changes({}, {"TORCH_TPU_SOMETHING": "1"}),
        ["TORCH_TPU_SOMETHING added"],
    )
    self.assertEmpty(
        xloop_worker_lib._env_changes({}, {"TORCH_TPU_XPROF_SESSION_ID": "1"})
    )

  def test_unparsable_flag_lists_are_a_change(self):
    for name in ("LIBTPU_INIT_ARGS", "XLA_FLAGS"):
      with self.subTest(name=name):
        self.assertEqual(
            xloop_worker_lib._env_changes({}, {name: '--a="unbalanced'}),
            [f"{name} added"],
        )

  def test_reordered_or_repeated_flags_are_a_change(self):
    barrier = "--xla_tpu_use_enhanced_launch_barrier=true"
    for after in (f"--a=2 --a=1 {barrier}", f"--a=1 --a=2 --a=1 {barrier}"):
      with self.subTest(after=after):
        self.assertEqual(
            xloop_worker_lib._env_changes(
                {"LIBTPU_INIT_ARGS": "--a=1 --a=2"},
                {"LIBTPU_INIT_ARGS": after},
            ),
            ["LIBTPU_INIT_ARGS changed"],
        )

  # The pipe protocol.

  def _frames(self, header: dict[str, Any], frames: list[bytes]) -> bytes:
    payload = [json.dumps(header).encode("utf-8"), *frames]
    return b"".join(
        xloop_worker_lib._FRAME_LENGTH.pack(len(frame)) + frame
        for frame in payload
    )

  def test_an_npz_frame_is_refused(self):
    buffer = io.BytesIO()
    np.savez(buffer, a=np.ones(3))
    data = self._frames({"num_arrays": 1}, [buffer.getvalue()])
    with self.assertRaises(xloop_worker_lib.WorkerError):
      xloop_worker_lib.decode_payload(data)

  def test_a_malformed_array_frame_is_a_worker_error(self):
    data = self._frames({"num_arrays": 1}, [b"not an array"])
    with self.assertRaisesRegex(xloop_worker_lib.WorkerError, "array 0"):
      xloop_worker_lib.decode_payload(data)

  def test_a_flooded_pipe_is_a_worker_error(self):
    read_fd, write_fd = os.pipe()
    self.addCleanup(os.close, read_fd)
    os.write(write_fd, b"x" * 64)
    os.close(write_fd)
    with mock.patch.object(xloop_worker_lib, "_MAX_PAYLOAD_BYTES", 16):
      with self.assertRaisesRegex(xloop_worker_lib.WorkerError, "more than"):
        xloop_worker_lib._read_until_eof(read_fd, time.monotonic() + 10)

  def test_the_result_limit_follows_the_reference_output_size(self):
    lib = xloop_worker_lib
    gib = 1 << 30
    # Before the reference has run, a candidate gets the default limit.
    default = lib._MAX_PAYLOAD_BYTES
    self.assertEqual(lib._result_limit("custom", 5, 0), default)
    # Five kept 8192 x 28672 samples: a bf16 reference sends 470 MB each, so
    # a float32 candidate (4.7 GB) fits, and a float64 one (9.4 GB) does not.
    bf16_sample = 8192 * 28672 * 2
    limit = lib._result_limit("custom", 5, bf16_sample)
    self.assertGreater(limit, 5 * 2 * bf16_sample)
    self.assertLess(limit, 5 * 4 * bf16_sample)
    # Small outputs keep the default; huge ones stop at the ceiling.
    self.assertEqual(lib._result_limit("custom", 5, 1000), default)
    self.assertEqual(
        lib._result_limit("custom", 5, 8 * gib), lib._MAX_RESULT_BYTES
    )
    # Trusted roles get the ceiling.
    self.assertEqual(
        lib._result_limit("reference", 5, 0), lib._MAX_RESULT_BYTES
    )

  def _send_through_pipe(self, data: bytes, limit: int) -> bytes:
    read_fd, write_fd = os.pipe()

    def write() -> None:
      try:
        xloop_worker_lib._write_all(write_fd, data)
      except BrokenPipeError:
        pass  # The reader stopped at its limit.
      finally:
        os.close(write_fd)

    writer = threading.Thread(target=write)
    writer.start()
    # Cleanups run last in, first out: closing the read end first unblocks a
    # writer that the reader left behind.
    self.addCleanup(writer.join)
    self.addCleanup(os.close, read_fd)
    return xloop_worker_lib._read_until_eof(
        read_fd, time.monotonic() + 60, limit
    )

  def _payload(self, dtype: Any, num_kept: int) -> bytes:
    outputs = [np.full((64, 1024), p, dtype) for p in range(num_kept)]
    return xloop_worker_lib.encode_payload({"status": "ok"}, outputs)

  def test_a_wider_output_than_the_reference_reaches_the_parent(self):
    # Scaled down from five kept float32 outputs of 8192 x 28672 (4.7 GB)
    # against a bfloat16 reference and the 4 GiB default limit.
    lib = xloop_worker_lib
    num_kept = 2
    reference_bytes = 64 * 1024 * 2  # One bfloat16 sample.
    data = self._payload(np.float32, num_kept)
    with mock.patch.multiple(
        lib, _MAX_PAYLOAD_BYTES=len(data) // 2, _RESULT_OVERHEAD_BYTES=4096
    ):
      limit = lib._result_limit("custom", num_kept, reference_bytes)
      self.assertGreater(len(data), lib._MAX_PAYLOAD_BYTES)
      received = self._send_through_pipe(data, limit)
    _, arrays = lib.decode_payload(received)
    self.assertLen(arrays, num_kept)
    np.testing.assert_array_equal(arrays[-1], np.full((64, 1024), 1))

  def test_an_oversized_candidate_result_is_refused(self):
    lib = xloop_worker_lib
    num_kept = 2
    reference_bytes = 64 * 1024 * 2
    # Four times the reference's bytes: more than the factor of 2 allows.
    data = self._payload(np.float64, num_kept)
    with mock.patch.multiple(
        lib, _MAX_PAYLOAD_BYTES=len(data) // 4, _RESULT_OVERHEAD_BYTES=4096
    ):
      limit = lib._result_limit("custom", num_kept, reference_bytes)
      with self.assertRaisesRegex(lib.WorkerError, "more than"):
        self._send_through_pipe(data, limit)

  def test_an_oversized_child_result_names_the_role(self):
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"x" * 64)
    os.close(write_fd)
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    self.addCleanup(proc.wait)
    self.addCleanup(proc.kill)
    spec = dataclasses.replace(
        self._spec("custom", 0, keep=self._BLOCKS[0]), result_limit_bytes=16
    )
    child = xloop_worker_lib._StartedChild(
        spec=spec, proc=proc, read_fd=read_fd, log_path=""
    )
    with self.assertRaisesRegex(
        xloop_worker_lib.WorkerError,
        "^custom block 0: the child sent more than 16 bytes",
    ):
      xloop_worker_lib._collect_child(child, time.monotonic() + 10, False)
    # The child's group was killed.
    self.assertIsNotNone(proc.poll())

  def test_a_forged_result_array_names_the_role_and_blames_the_candidate(self):
    # An `.npy` frame whose header text holds an infra marker. numpy quotes
    # the header in its error, so the decode error holds the marker.
    header_text = b"{'no space left': 1}"
    header_text += b" " * ((-(10 + len(header_text) + 1)) % 64) + b"\n"
    forged = (
        b"\x93NUMPY\x01\x00"
        + len(header_text).to_bytes(2, "little")
        + header_text
    )
    frames = [json.dumps({"num_arrays": 1}).encode("utf-8"), forged]
    data = b"".join(
        xloop_worker_lib._FRAME_LENGTH.pack(len(f)) + f for f in frames
    )
    read_fd, write_fd = os.pipe()
    os.write(write_fd, data)
    os.close(write_fd)
    proc = subprocess.Popen(["true"], start_new_session=True)
    self.addCleanup(proc.wait)
    child = xloop_worker_lib._StartedChild(
        spec=self._spec("custom", 0), proc=proc, read_fd=read_fd, log_path=""
    )

    with self.assertRaisesRegex(
        xloop_worker_lib.WorkerError, "^custom block 0: .*no space left"
    ) as raised:
      xloop_worker_lib._collect_child(child, time.monotonic() + 10, False)
    result = xloop_item_pb2.ExecutionResult(
        execution_status=xloop_item_pb2.CodeStatus.EXECUTE_ERROR,
        error_message=str(raised.exception),
    )
    blame, _ = kernel_result_lib.config_blame(result, "", None)

    self.assertEqual(blame, xloop_item_pb2.KernelResult.BLAME_CANDIDATE)

  def test_a_flooded_rank_pipe_is_a_worker_error(self):
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"x" * 64)
    os.close(write_fd)
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    self.addCleanup(proc.wait)
    self.addCleanup(proc.kill)
    rank = xloop_worker_lib._StartedChild(
        spec=self._spec("custom", 0), proc=proc, read_fd=read_fd, log_path=""
    )
    with mock.patch.object(xloop_worker_lib, "_MAX_PAYLOAD_BYTES", 16):
      with self.assertRaisesRegex(
          xloop_worker_lib.WorkerError, "rank 0 sent more than 16 bytes"
      ):
        xloop_worker_lib._collect_ranks([rank], time.monotonic() + 10, False)
    # The rank's group was killed.
    self.assertIsNotNone(proc.poll())

  # Trace files.

  def _trace_dir_with(self, name: str) -> tuple[str, str]:
    trace_dir = self.create_tempdir().full_path
    path = os.path.join(trace_dir, "plugins", "profile", "run", name)
    os.makedirs(os.path.dirname(path))
    return trace_dir, path

  def test_a_symlinked_trace_is_refused(self):
    outside = self.create_tempfile(content="forged").full_path
    trace_dir, path = self._trace_dir_with("host.xplane.pb")
    os.symlink(outside, path)
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_one_trace(
        results,
        "custom",
        "block 0",
        trace_dir,
        path,
        {os.path.realpath(path): xloop_worker_lib._file_sha256(outside)},
    )
    self.assertNotEmpty(results["timing_integrity_failures"]["custom"])

  def test_a_trace_deleted_before_hashing_is_a_failure(self):
    trace_dir, path = self._trace_dir_with("host.xplane.pb")
    with open(path, "wb") as f:
      f.write(b"trace")
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    with mock.patch.object(
        xloop_worker_lib,
        "_file_sha256",
        autospec=True,
        side_effect=FileNotFoundError(path),
    ):
      xloop_worker_lib._check_one_trace(
          results, "custom", "block 0", trace_dir, path, {}
      )
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertIn("cannot be read", reason)

  def test_an_extra_trace_of_a_rank_fails(self):
    rank_dirs, rank_paths, digests = [], [], {}
    for rank in range(2):
      trace_dir, path = self._trace_dir_with(f"rank{rank}.xplane.pb")
      with open(path, "wb") as f:
        f.write(b"trace")
      digests[os.path.realpath(path)] = xloop_worker_lib._file_sha256(path)
      rank_dirs.append(trace_dir)
      rank_paths.append(path)
    with open(os.path.join(rank_dirs[1], "extra.xplane.pb"), "wb") as f:
      f.write(b"trace")
    run = xloop_worker_lib._new_role_run(4)
    run.rank_trace_paths = [rank_paths]
    run.rank_trace_dirs = [rank_dirs]
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_rank_traces(results, "custom", run, digests)
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertStartsWith(reason, "block 0 rank 1: 2 trace files")

  def test_rank_traces_are_published_from_the_engine_trace_dirs(self):
    trace_dir, _ = self._trace_dir_with("rank0.xplane.pb")
    run = xloop_worker_lib._new_role_run(4)
    # The child reports a trace path outside the directory the engine gave it.
    run.rank_trace_paths = [["/etc/passwd"]]
    run.rank_trace_dirs = [[trace_dir]]
    session = mock.Mock(output_uri="/out", run_id="r1")
    session.cluster.process_id = 1
    fake_multihost = mock.Mock(spec=["upload_dir", "host_trace_uri"])
    fake_multihost.host_trace_uri.return_value = "/out/r1/rank1"
    with mock.patch.object(
        xloop_worker_lib,
        "_optional_module",
        autospec=True,
        return_value=fake_multihost,
    ):
      xloop_worker_lib._publish_rank_traces(session, "task", "custom", run)
    fake_multihost.upload_dir.assert_called_once_with(
        trace_dir, "/out/r1/rank1"
    )
    fake_multihost.host_trace_uri.assert_called_once_with(
        "/out", "r1/task", "custom", 0, 1
    )

  def test_every_local_rank_is_checked(self):
    runs = {
        "reference": self._role_run("reference"),
        "custom": self._role_run("custom"),
    }
    runs["reference"].rank_runs = [self._role_run("reference")]
    runs["custom"].rank_runs = [self._role_run("custom", inputs="other")]
    results = self._correctness(runs["reference"], runs["custom"])
    xloop_worker_lib._check_local_ranks(
        results,
        runs,
        {},
        {
            "nonce": "abc123",
            "num_executions": 4,
            "reference_timing_mode": "module",
            "custom_timing_mode": "module",
        },
        atol=1e-6,
        rtol=1e-6,
    )
    self.assertIn(
        "rank 1: inputs differ from reference at samples [0, 1, 2, 3]",
        results["timing_integrity_failures"]["custom"],
    )

  # Typed PRNG keys and the output comparison.

  def test_typed_prng_keys_pass_through_encode_leaf(self):
    data = np.arange(4, dtype=np.uint32).reshape(2, 2)
    array, dtype_name = xloop_worker_lib._encode_leaf((data, "key<fry>"))
    self.assertEqual(dtype_name, "key<fry>")
    self.assertEqual(array.dtype, np.uint32)
    np.testing.assert_array_equal(array, data)

  def test_a_comparison_error_is_not_a_mismatch(self):
    with mock.patch.object(
        xloop_worker_lib.compare_lib,
        "compare_sample",
        autospec=True,
        return_value=(None, "leaf 0: cannot read the outputs"),
    ):
      results = self._correctness(
          self._role_run("reference"), self._role_run("custom")
      )
    self.assertEqual(
        results["custom_per_sample_match"], [True, False, True, True]
    )
    self.assertFalse(results["custom_outputs_match_reference"])
    self.assertEqual(results["custom_comparison_errors"], [1])
    self.assertEqual(
        results["custom_mismatch_reasons"],
        ["sample 1: comparison error: leaf 0: cannot read the outputs"],
    )

  def test_no_sqnr_report_by_default(self):
    results = self._correctness(
        self._role_run("reference"), self._role_run("custom")
    )
    self.assertNotIn("custom_outputs_sqnr", results)
    self.assertNotIn("custom_outputs_sqnr_status", results)
    self.assertNotIn("custom_outputs_sqnr_db", results)

  def test_a_report_only_sqnr_report_is_recorded(self):
    results = self._correctness(
        self._role_run("reference"),
        self._role_run("custom"),
        sqnr_report_lib.SqnrOptions(report=True),
    )
    # The checked outputs are the same, so there is no finite SQNR, and no
    # SQNR value is written (never None or inf).
    self.assertNotIn("custom_outputs_sqnr_db", results)
    self.assertEqual(results["custom_outputs_sqnr_status"], "exact")
    report = results["custom_outputs_sqnr"]
    self.assertTrue(report["passed"])
    self.assertFalse(report["enforced"])
    self.assertEqual(
        (
            report["min_db"],
            report["floor_source"],
            report["floor_env"],
            report["strict"],
        ),
        ("auto", "default", "", True),
    )
    self.assertNotIn("reference_outputs_sqnr", results)

  def test_a_report_only_sqnr_failure_keeps_the_verdict(self):
    results = self._correctness(
        self._role_run("reference"),
        self._role_run("custom", offset=0.01),
        sqnr_report_lib.SqnrOptions(report=True),
        atol=0.1,
    )
    self.assertTrue(results["custom_outputs_match_reference"])
    self.assertFalse(results["custom_outputs_sqnr"]["passed"])
    self.assertLess(results["custom_outputs_sqnr_db"], 45.0)

  def test_an_enforced_sqnr_failure_is_a_mismatch(self):
    results = self._correctness(
        self._role_run("reference"),
        self._role_run("custom", offset=0.01),
        sqnr_report_lib.SqnrOptions(report=True, enforce=True),
        atol=0.1,
    )
    self.assertEqual(
        results["custom_per_sample_match"], [True, False, True, True]
    )
    self.assertFalse(results["custom_outputs_match_reference"])
    [reason] = results["custom_mismatch_reasons"]
    self.assertStartsWith(reason, "sample 1: SQNR check failed: output:")
    self.assertNotIn("custom_comparison_errors", results)

  def test_an_enforced_sqnr_report_without_full_outputs_fails(self):
    results = self._correctness(
        self._role_run("reference", keep=()),
        self._role_run("custom", keep=()),
        sqnr_report_lib.SqnrOptions(report=True, enforce=True),
    )
    self.assertEqual(results["custom_per_sample_match"], [False] * 4)
    self.assertIn(
        "no full outputs were compared", results["custom_mismatch_reasons"][0]
    )

  def test_an_enforced_sqnr_measurement_error_is_a_comparison_error(self):
    with mock.patch.object(
        sqnr_report_lib,
        "compare_outputs",
        autospec=True,
        return_value={
            "status": "ok",
            "sqnr_status": "error",
            "passed": False,
            "samples": [{"status": "error", "failed_reasons": ["boom"]}],
        },
    ):
      results = self._correctness(
          self._role_run("reference"),
          self._role_run("custom"),
          sqnr_report_lib.SqnrOptions(report=True, enforce=True),
      )
    self.assertEqual(results["custom_comparison_errors"], [1])
    self.assertEqual(
        results["custom_mismatch_reasons"],
        ["sample 1: SQNR measurement error: boom"],
    )

  def test_an_enforced_sqnr_report_checks_every_local_rank(self):
    runs = {
        "reference": self._role_run("reference"),
        "custom": self._role_run("custom"),
    }
    runs["reference"].rank_runs = [self._role_run("reference")]
    runs["custom"].rank_runs = [self._role_run("custom", offset=0.01)]
    options = sqnr_report_lib.SqnrOptions(report=True, enforce=True)
    results = self._correctness(
        runs["reference"], runs["custom"], options, atol=0.1
    )
    self.assertTrue(results["custom_outputs_match_reference"])
    xloop_worker_lib._check_local_ranks(
        results,
        runs,
        {},
        {
            "nonce": "abc123",
            "num_executions": 4,
            "reference_timing_mode": "module",
            "custom_timing_mode": "module",
        },
        atol=0.1,
        rtol=1e-6,
        sqnr_options=options,
    )
    self.assertFalse(results["custom_outputs_match_reference"])
    self.assertTrue(
        any(
            "rank 1: sample 1: SQNR check failed" in reason
            for reason in results["custom_mismatch_reasons"]
        ),
        results["custom_mismatch_reasons"],
    )

  def test_the_ulp_report_gets_the_tolerances(self):
    with mock.patch(
        f"{xloop_worker_lib.__package__}.ulp_report_lib.compare_outputs",
        autospec=True,
        return_value={},
    ) as compare_outputs:
      xloop_worker_lib._ulp_report(
          [[np.ones(3, np.float32)]],
          [[np.ones(3, np.float32)]],
          atol=1e-3,
          rtol=1e-2,
      )
    self.assertEqual(compare_outputs.call_args.kwargs["atol"], 1e-3)
    self.assertEqual(compare_outputs.call_args.kwargs["rtol"], 1e-2)

  # JAX-lane header fields.

  def test_missing_or_different_output_specs_fail(self):
    for specs, reason in (
        (None, "output shapes and dtypes not reported"),
        ((("bfloat16", (3,)),), "output shapes or dtypes differ"),
        ((("float32", (1, 3)),), "output shapes or dtypes differ"),
    ):
      with self.subTest(specs=specs):
        results = self._correctness(
            self._role_run("reference"), self._role_run("custom", specs=specs)
        )
        self.assertEqual(results["custom_per_sample_match"], [False] * 4)
        self.assertIn(reason, results["custom_mismatch_reasons"][0])

  def test_output_specs_missing_on_both_sides_fail(self):
    results = self._correctness(
        self._role_run("reference", specs=None),
        self._role_run("custom", specs=None),
    )
    self.assertEqual(results["custom_per_sample_match"], [False] * 4)
    self.assertIn(
        "output shapes and dtypes not reported",
        results["custom_mismatch_reasons"][0],
    )

  def test_a_digest_for_a_sample_outside_the_block_is_rejected(self):
    header, arrays = self._header(self._BLOCKS[0], kept=(1,))
    header["output_sharding_digests"] = {"2": ["sharding-a"]}
    with self.assertRaisesRegex(
        xloop_worker_lib.WorkerError, "which is not in its block"
    ):
      xloop_worker_lib._add_block(
          xloop_worker_lib._new_role_run(4),
          self._spec("reference", 0, (1,)),
          header,
          arrays,
      )

  def test_a_different_output_sharding_fails_when_the_item_checks_it(self):
    digests = {str(p): ["sharding-a"] for p in range(4)}
    other = {str(p): ["sharding-b"] for p in range(4)}
    for check, expected in ((True, [False] * 4), (False, [True] * 4)):
      with self.subTest(check=check):
        results = self._correctness(
            self._role_run(
                "reference",
                extra={
                    "check_output_sharding": check,
                    "output_sharding_digests": digests,
                },
            ),
            self._role_run("custom", extra={"output_sharding_digests": other}),
        )
        self.assertEqual(results["custom_per_sample_match"], expected)
        if check:
          self.assertIn(
              "output sharding:", results["custom_mismatch_reasons"][0]
          )

  def test_only_the_reference_turns_the_sharding_check_on(self):
    results = self._correctness(
        self._role_run(
            "reference",
            extra={
                "output_sharding_digests": {
                    str(p): ["sharding-a"] for p in range(4)
                }
            },
        ),
        self._role_run(
            "custom",
            extra={
                "check_output_sharding": True,
                "output_sharding_digests": {
                    str(p): ["sharding-b"] for p in range(4)
                },
            },
        ),
    )
    self.assertEqual(results["custom_per_sample_match"], [True] * 4)

  def test_different_flax_weights_fail_every_sample(self):
    digest = {"float32": {"count": 4, "sha256": "aa"}}
    for candidate in ({"float32": {"count": 4, "sha256": "bb"}}, None):
      with self.subTest(candidate=candidate):
        results = self._correctness(
            self._role_run("reference", extra={"flax_weight_digest": digest}),
            self._role_run("custom", extra={"flax_weight_digest": candidate}),
        )
        self.assertEqual(results["custom_per_sample_match"], [False] * 4)
        self.assertStartsWith(
            results["custom_mismatch_reasons"][0], "sample 0: weights:"
        )
    results = self._correctness(
        self._role_run("reference", extra={"flax_weight_digest": digest}),
        self._role_run("custom", extra={"flax_weight_digest": digest}),
    )
    self.assertEqual(results["custom_per_sample_match"], [True] * 4)

  def test_a_structure_missing_on_both_sides_fails(self):
    results = self._correctness(
        self._role_run("reference", treedefs=("", "")),
        self._role_run("custom", treedefs=("", "")),
    )
    self.assertEqual(results["custom_per_sample_match"], [False] * 4)
    self.assertIn(
        "output structure not reported", results["custom_mismatch_reasons"][0]
    )

  def test_correctness_none_compares_the_structure_only(self):
    not_applicable = {"correctness_not_applicable": True}
    reference = self._role_run("reference", extra=not_applicable)
    # Different values, and the picked sample is not returned: neither counts.
    results = self._correctness(
        reference, self._role_run("custom", kept=(), offset=1.0)
    )
    self.assertTrue(results["correctness_not_applicable"])
    self.assertEqual(results["custom_per_sample_match"], [True] * 4)
    self.assertNotIn("custom_outputs_sqnr_db", results)
    results = self._correctness(
        reference,
        self._role_run("custom", specs=(("float32", (4,)),)),
    )
    self.assertEqual(results["custom_per_sample_match"], [False] * 4)

  def test_a_candidate_cannot_turn_the_value_comparison_off(self):
    results = self._correctness(
        self._role_run("reference"),
        self._role_run(
            "custom", kept=(), extra={"correctness_not_applicable": True}
        ),
    )
    self.assertNotIn("correctness_not_applicable", results)
    self.assertFalse(results["custom_per_sample_match"][1])

  def test_no_reference_records_no_checks(self):
    # Without a reference nothing is compared, so no check set decided the
    # candidate's outputs.
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_correctness(
        results,
        {"custom": self._role_run("custom")},
        atol=1e-6,
        rtol=1e-6,
        xparity_ulp=False,
    )

    self.assertTrue(results["correctness_not_applicable"])
    self.assertNotIn("correctness_checks", results)
    self.assertNotIn("correctness_checks_source", results)

  def test_xla_msa_enable_and_separator_parity_are_recorded(self):
    parity = {"checked": False, "reason": "two slices"}
    run = self._role_run(
        "custom",
        extra={"xla_msa_enable": "true", "separator_parity": parity},
    )
    results = xloop_worker_lib._role_results("custom", run)
    self.assertEqual(results["custom_xla_msa_enable"], "true")
    self.assertEqual(results["custom_separator_parity"], parity)

  def test_cross_slice_separators_are_not_compared(self):
    results: dict[str, Any] = {
        "reference_separator_median_us": 320.0,
        "custom_separator_median_us": 736.0,
        "reference_separator_parity": {
            "checked": False,
            "reason": "separators cross slices",
        },
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_separators(results, ["reference", "custom"])
    self.assertFalse(results["timing_integrity_failures"].get("custom"))
    self.assertEqual(
        results["custom_timing_notes"], ["separators cross slices"]
    )

  def test_only_the_baseline_can_skip_the_separator_check(self):
    results: dict[str, Any] = {
        "reference_separator_median_us": 1.0,
        "custom_separator_median_us": 40.0,
        "custom_separator_parity": {"checked": False, "reason": "claimed"},
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_separators(results, ["reference", "custom"])
    self.assertLen(results["timing_integrity_failures"]["custom"], 1)

  def test_with_a_post_processing_hook_every_kept_output_is_compared(self):
    every = (0, 1, 2, 3)
    results = self._correctness(
        self._role_run("reference", kept=every, fingerprints=False),
        self._role_run("custom", kept=every, fingerprints=False, offset=0.5),
    )
    self.assertEqual(results["custom_per_sample_match"], [False] * 4)
    self.assertNotIn(
        "sample was not checked", " ".join(results["custom_mismatch_reasons"])
    )

  def test_host_checks_are_merged(self):
    results: dict[str, Any] = {
        "timing_integrity_failures": {},
        "custom_per_sample_match": [True, True],
        "custom_outputs_match_reference": True,
    }
    xloop_worker_lib._merge_peer_results(
        results,
        {
            "timing_integrity_failures": {"custom": ["env changed"]},
            "custom_per_sample_match": [True, False],
            "custom_mismatch_reasons": ["sample 1: wrong"],
        },
        "host 1",
        ["custom"],
    )
    self.assertEqual(
        results["timing_integrity_failures"]["custom"], ["host 1: env changed"]
    )
    self.assertEqual(results["custom_per_sample_match"], [True, False])
    self.assertFalse(results["custom_outputs_match_reference"])
    self.assertEqual(
        results["custom_mismatch_reasons"], ["host 1: sample 1: wrong"]
    )
    xloop_worker_lib._merge_peer_results(results, None, "host 2", ["custom"])
    self.assertIn(
        "host 2: sent no check results",
        results["timing_integrity_failures"]["custom"],
    )


# A stand-in for `xloop_worker_main --child`, in bash because the test's Python
# has no `sys.executable` to start: reads `--result_fd`, behaves as
# `FAKE_RANK<rank>` says (`ok`, `fail`, `hang` or `wait:<file>`), and sends a
# header with the variables it saw.
_FAKE_CHILD = r"""
export LC_ALL=C
for arg in "$@"; do
  case "$arg" in --result_fd=*) fd="${arg#--result_fd=}" ;; esac
done
rank="${RANK:-0}"
var="FAKE_RANK${rank}"; behavior="${!var:-ok}"
var="FAKE_PAD${rank}"; pad_size="${!var:-0}"
var="FAKE_MARK${rank}"; marker="${!var:-}"
echo "fake child stdout"
case "$behavior" in
  hang) sleep 600 ;;
  wait:*) while [ ! -e "${behavior#wait:}" ]; do sleep 0.05; done ;;
esac
status=EXECUTE_SUCCESS
if [ "$behavior" = fail ]; then status=EXECUTE_ERROR; fi
pad=""
if [ "$pad_size" -gt 0 ]; then
  pad="$(head -c "$pad_size" /dev/zero | tr '\0' x)"
fi
env_json=""
for name in JAX_COMPILATION_CACHE_DIR TORCHINDUCTOR_CACHE_DIR \
    TORCH_TPU_TIER2_COMPILATION_CACHE TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT \
    XLA_FLAGS; do
  env_json="${env_json}\"${name}\": \"${!name:-}\", "
done
json="{\"status\": \"${status}\", \"error_message\": \"boom in rank ${rank}\","
json="${json} \"trace_path\": \"\", \"env\": {${env_json%, }},"
json="${json} \"padding\": \"${pad}\", \"num_arrays\": 0}"
length=${#json}
frame=""
for i in 0 1 2 3 4 5 6 7; do
  frame="${frame}$(printf '\\%03o' $(( (length >> (8 * i)) & 255 )))"
done
printf "${frame}%s" "$json" >&"$fd"
eval "exec ${fd}>&-"
if [ -n "$marker" ]; then : > "$marker"; fi
"""

# Writes its process id where the test finds it, then waits.
_SLEEPS_AFTER_PID = """
import os
import time


def get_model_identifier():
  path = os.path.join(os.environ["TMPDIR"], "pid")
  with open(path + ".tmp", "w") as f:
    f.write(str(os.getpid()))
  os.replace(path + ".tmp", path)
  time.sleep(600)
"""

# Input generation that only works under the config's mesh.
_NEEDS_MESH_INPUTS = """
import jax
import jax.numpy as jnp


def get_input_generator():
  if jax.sharding.get_abstract_mesh().empty:
    raise RuntimeError("get_input_generator needs the config's mesh")

  def generate(key):
    return (jax.random.normal(key, (64,), jnp.float32),), {}

  return generate


def get_mesh_axes():
  return {"x": 8}


def get_input_shardings():
  return {0: ("x",)}
"""

_SAME_NAME_AUX_ROLE = """
import wproc_aux_helper


def get_model_identifier():
  return wproc_aux_helper.VALUE
"""


def _child_spec_in(
    root: str, role: str = "reference", block: int = 0
) -> xloop_worker_lib.ChildSpec:
  """Returns a spec whose work and trace directories exist under `root`."""
  child_dir = os.path.join(root, f"{role}_b{block}")
  spec = xloop_worker_lib.ChildSpec(
      role=role,
      block=block,
      positions=(0,),
      rewarm_samples=0,
      item_path=os.path.join(child_dir, "item.pb"),
      item_sha256="",
      config_name="default",
      trace_dir=os.path.join(child_dir, "trace"),
      work_dir=os.path.join(child_dir, "work"),
      nonce="0123abcd",
      fingerprint_seed=1,
      keep_output_positions=(),
      num_warmups=0,
      num_executions=1,
      seed=0,
      timing_mode="window",
  )
  os.makedirs(spec.work_dir)
  os.makedirs(spec.trace_dir)
  return spec


def _is_running(pid: int) -> bool:
  """Whether a process exists and is not a zombie."""
  try:
    with open(f"/proc/{pid}/stat") as f:
      state = f.read().rpartition(")")[2].split()[0]
  except (FileNotFoundError, ProcessLookupError):
    return False
  return state not in ("Z", "X")


def _read_all(fd: int) -> bytes:
  chunks = []
  while chunk := os.read(fd, 1 << 16):
    chunks.append(chunk)
  os.close(fd)
  return b"".join(chunks)


class _StopAfterAgreeError(Exception):
  """Ends a task at its first child, after the hosts agreed."""


class _AgreeingSession:
  """A one-host stand-in for `multihost_lib.MultihostSession`."""

  def __init__(self):
    self.agreed: list[tuple[str, Any, float]] = []

  def agree(self, key: str, value: Any, timeout_sec: float = 60.0) -> Any:
    self.agreed.append((key, value, timeout_sec))
    return value

  def child_env(self, *args: Any, **kwargs: Any) -> dict[str, str]:
    del args, kwargs
    raise _StopAfterAgreeError()


class ProcessSafetyTest(_CheatTestBase):
  """Child processes, signals, task outputs and multi-host agreement."""

  in_process = False

  def _use_fake_child(self) -> None:
    script = self.create_tempfile("fake_child.sh", _FAKE_CHILD).full_path
    self.enter_context(
        mock.patch.dict(
            os.environ, {xloop_worker_lib.WORKER_CMD_ENV: f"/bin/bash {script}"}
        )
    )

  def _run_ranks(
      self,
      env: dict[str, str],
      role: str = "custom",
      clear: bool = True,
      **kwargs: Any,
  ) -> tuple[Any, ...]:
    self._use_fake_child()
    if clear:
      self.enter_context(
          mock.patch.dict(xloop_worker_lib._TORCH_TOPOLOGIES, clear=True)
      )
    spec = _child_spec_in(self.create_tempdir().full_path, role, 1)
    return xloop_worker_lib._run_torch_ranks(
        spec,
        dict(os.environ, **{"TORCH_TPU_TOPOLOGY": "2,1,1", **env}),
        2,
        time.monotonic() + 60,
        False,
        **kwargs,
    )

  def test_the_topology_is_found_again_for_other_topology_variables(self):
    found = []

    def topology(environ, *args, **kwargs):
      del args, kwargs
      found.append(environ["TORCH_TPU_TOPOLOGY"])
      return environ["TORCH_TPU_TOPOLOGY"], "environment"

    self.enter_context(
        mock.patch.object(
            xloop_worker_lib._optional_module("multihost_lib"),
            "torch_topology",
            autospec=True,
            side_effect=topology,
        )
    )
    self.enter_context(
        mock.patch.dict(xloop_worker_lib._TORCH_TOPOLOGIES, clear=True)
    )
    for value in ("2,1,1", "1,2,1", "2,1,1"):
      self._run_ranks({"TORCH_TPU_TOPOLOGY": value}, clear=False)
    self.assertEqual(found, ["2,1,1", "1,2,1"])

  def test_the_cuda_runtime_rejects_several_ranks(self):
    with self.assertRaisesRegex(
        xloop_worker_lib.WorkerError, r"^USER_ERROR:.*XLOOP_TORCH_RUNTIME=cuda"
    ):
      self._run_ranks({"XLOOP_TORCH_RUNTIME": "cuda"})

  def test_a_failing_rank_kills_its_siblings_at_once(self):
    start = time.monotonic()
    header, arrays, traces, rank_results = self._run_ranks(
        {"FAKE_RANK0": "hang", "FAKE_RANK1": "fail"}
    )
    self.assertLess(time.monotonic() - start, 30)
    self.assertEqual(header["status"], "EXECUTE_ERROR")
    self.assertIn("rank 1 of 2: boom in rank 1", header["error_message"])
    self.assertEqual((arrays, traces, rank_results), ([], [], []))
    self.assertEmpty(xloop_worker_lib._ACTIVE_CHILD_GROUPS)

  def test_ranks_are_read_together_so_a_large_result_does_not_block(self):
    # Rank 0 sends its result only after rank 1's 1 MiB result is read in
    # full. Read one after the other, both would wait until the deadline.
    marker = os.path.join(self.create_tempdir().full_path, "rank1_sent")
    header, _, _, rank_results = self._run_ranks({
        "FAKE_RANK0": f"wait:{marker}",
        "FAKE_PAD1": str(1 << 20),
        "FAKE_MARK1": marker,
    })
    self.assertEqual(header["status"], "EXECUTE_SUCCESS", header)
    self.assertLen(rank_results, 1)
    rank1_header = rank_results[0][0]
    self.assertLen(rank1_header["padding"], 1 << 20)

  def test_each_rank_gets_its_own_caches_and_dump_dir(self):
    cache = self.create_tempdir().full_path
    dump_root = self.create_tempdir().full_path
    caches = {
        "JAX_COMPILATION_CACHE_DIR": os.path.join(cache, "jax"),
        "TORCHINDUCTOR_CACHE_DIR": os.path.join(cache, "inductor"),
        "TORCH_TPU_TIER2_COMPILATION_CACHE": "xloop_test_custom",
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": os.path.join(cache, "tier3"),
    }
    options = xloop_worker_lib.TaskOptions(dump_dir=dump_root)
    header, _, traces, rank_results = self._run_ranks(
        caches,
        dump_env=xloop_worker_lib._rank_dump_env(options, "custom", 1),
    )
    self.assertEqual(header["status"], "EXECUTE_SUCCESS", header)
    self.assertLen(traces, 2)
    self.assertIn("child_wall", header["phase_sec"])
    self.assertLen(rank_results, 1)
    rank1_header = rank_results[0][0]
    for name, value in caches.items():
      self.assertEqual(header["env"][name], value)
      self.assertEqual(rank1_header["env"][name], f"{value}_rank1")
    self.assertIn(
        os.path.join(dump_root, "custom_b1_r0"), header["env"]["XLA_FLAGS"]
    )
    self.assertIn(
        os.path.join(dump_root, "custom_b1_r1"),
        rank1_header["env"]["XLA_FLAGS"],
    )

  def test_an_interrupted_collect_kills_the_child(self):
    self._use_fake_child()
    spec = _child_spec_in(self.create_tempdir().full_path)
    started = xloop_worker_lib._start_child(
        spec, dict(os.environ, FAKE_RANK0="hang"), False
    )
    with mock.patch.object(
        xloop_worker_lib,
        "_read_until_eof",
        autospec=True,
        side_effect=KeyboardInterrupt,
    ):
      with self.assertRaises(KeyboardInterrupt):
        xloop_worker_lib._collect_child(started, time.monotonic() + 60, False)
    self.assertEqual(started.proc.returncode, -signal.SIGKILL)
    self.assertNotIn(started.proc.pid, xloop_worker_lib._ACTIVE_CHILD_GROUPS)

  def test_children_die_with_their_parent(self):
    # Loaded before the fork, so that the fork does not load the C library.
    self.assertIsNotNone(xloop_worker_lib._libc_prctl())
    pid = os.fork()
    if not pid:
      try:
        xloop_worker_lib.die_with_parent(os.getppid())
        value = ctypes.c_int(-1)
        xloop_worker_lib._LIBC["libc"].prctl(
            2, ctypes.byref(value), 0, 0, 0  # PR_GET_PDEATHSIG
        )
        os._exit(value.value)  # pylint: disable=protected-access
      # The forked child must never return into the test runner: any error
      # exits with a code that the parent checks.
      except BaseException:  # pylint: disable=broad-exception-caught
        os._exit(255)  # pylint: disable=protected-access
    _, status = os.waitpid(pid, 0)
    self.assertEqual(os.waitstatus_to_exitcode(status), signal.SIGKILL)

  def test_a_child_of_another_parent_stops(self):
    self.assertIsNotNone(xloop_worker_lib._libc_prctl())
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if not pid:
      os.close(read_fd)
      try:
        # As if the parent had died before the death signal was set.
        xloop_worker_lib.die_with_parent(os.getppid() + 1)
        os._exit(0)  # pylint: disable=protected-access
      except xloop_worker_lib.WorkerError as error:
        os.write(write_fd, str(error).encode())
        os._exit(3)  # pylint: disable=protected-access
      # The forked child must never return into the test runner: any error
      # exits with a code that the parent checks.
      except BaseException:  # pylint: disable=broad-exception-caught
        os._exit(255)  # pylint: disable=protected-access
    os.close(write_fd)
    message = _read_all(read_fd).decode()
    _, status = os.waitpid(pid, 0)
    self.assertEqual(os.waitstatus_to_exitcode(status), 3)
    # The error names the usual causes when the parent still runs.
    self.assertIn("XLOOP_WORKER_CMD", message)
    self.assertIn("exec the worker in place", message)
    self.assertIn("PID namespace", message)

  def test_kill_active_children_kills_every_running_child(self):
    self._use_fake_child()
    spec = _child_spec_in(self.create_tempdir().full_path)
    started = xloop_worker_lib._start_child(
        spec, dict(os.environ, FAKE_RANK0="hang"), False
    )
    self.addCleanup(os.close, started.read_fd)
    self.assertIn(started.proc.pid, xloop_worker_lib._ACTIVE_CHILD_GROUPS)
    xloop_worker_lib.kill_active_children()
    self.assertEqual(started.proc.wait(timeout=30), -signal.SIGKILL)
    xloop_worker_lib._kill_group(started.proc)
    self.assertNotIn(started.proc.pid, xloop_worker_lib._ACTIVE_CHILD_GROUPS)

  def test_verbose_children_write_to_stderr(self):
    self._use_fake_child()
    spec = _child_spec_in(self.create_tempdir().full_path)
    streams = []
    real_popen = subprocess.Popen

    def spy(*args, **kwargs):
      streams.append((kwargs.get("stdout"), kwargs.get("stderr")))
      self.assertIsNone(kwargs.get("preexec_fn"))
      self.assertTrue(kwargs.get("start_new_session"))
      return real_popen(*args, **kwargs)

    with mock.patch.object(subprocess, "Popen", autospec=True, side_effect=spy):
      header, _ = xloop_worker_lib._run_child_process(
          spec, dict(os.environ), time.monotonic() + 60, True
      )
    self.assertEqual(header["status"], "EXECUTE_SUCCESS")
    self.assertEqual(streams, [(2, None)])

  def test_an_unencodable_output_is_reported_as_a_failure(self):
    spec = _child_spec_in(self.create_tempdir().full_path)

    def block(unused_spec, arrays):
      arrays.append(np.array([object()], dtype=object))
      return {"status": "EXECUTE_SUCCESS"}

    read_fd, write_fd = os.pipe()
    with mock.patch.object(
        xloop_worker_lib, "_child_block", autospec=True, side_effect=block
    ):
      code = xloop_worker_lib.run_child(spec, write_fd)
    header, arrays = xloop_worker_lib.decode_payload(_read_all(read_fd))
    self.assertEqual(code, 1)
    self.assertEqual(header["status"], "EXECUTE_ERROR")
    self.assertEmpty(arrays)

  def _run_multihost_jax_child(
      self, shutdown: Any, num_processes: str | None = "2"
  ) -> tuple[int, mock.Mock, dict[str, Any]]:
    """Runs `run_child` as one JAX child of a run over several hosts.

    Args:
      shutdown: Stands in for `jax.distributed.shutdown`.
      num_processes: The host count that the parent gave the child, or None for
        a single-host run, where the parent sets none.

    Returns:
      The code that `run_child` returned, the mock of `_exit_without_shutdown`,
      and the header that the child sent.
    """
    spec = _child_spec_in(self.create_tempdir().full_path)
    fake_jax = types.SimpleNamespace(
        distributed=types.SimpleNamespace(shutdown=shutdown)
    )
    env = {}
    if num_processes is not None:
      env["XLOOP_MULTIHOST_NUM_PROCESSES"] = num_processes
    read_fd, write_fd = os.pipe()
    with (
        mock.patch.dict(os.environ, env),
        mock.patch.dict(sys.modules, {"jax": fake_jax}),
        mock.patch.object(
            xloop_worker_lib,
            "_child_block",
            autospec=True,
            return_value={"status": "EXECUTE_SUCCESS"},
        ),
        mock.patch.object(
            xloop_worker_lib, "_exit_without_shutdown", autospec=True
        ) as exit_mock,
    ):
      code = xloop_worker_lib.run_child(spec, write_fd)
    header, _ = xloop_worker_lib.decode_payload(_read_all(read_fd))
    return code, exit_mock, header

  def test_a_multihost_jax_child_leaves_after_the_shutdown_barrier(self):
    shutdowns = []
    code, exit_mock, header = self._run_multihost_jax_child(
        lambda: shutdowns.append("done")
    )
    self.assertEqual(header["status"], "EXECUTE_SUCCESS")
    self.assertEqual(code, 0)
    self.assertEqual(shutdowns, ["done"])
    exit_mock.assert_called_once_with(0)

  def test_a_multihost_jax_child_leaves_when_the_barrier_fails(self):
    # A host that is gone makes the coordination service end the barrier
    # with an error. The result is already sent, so the child still leaves.
    def shutdown():
      raise RuntimeError("barrier timed out")

    with self.assertLogs(level="WARNING") as logs:
      _, exit_mock, header = self._run_multihost_jax_child(shutdown)
    self.assertEqual(header["status"], "EXECUTE_SUCCESS")
    exit_mock.assert_called_once_with(0)
    self.assertIn("barrier timed out", "\n".join(logs.output))

  def test_a_multihost_jax_child_does_not_wait_for_a_stuck_barrier(self):
    release = threading.Event()
    self.addCleanup(release.set)
    start = time.monotonic()
    with (
        mock.patch.object(xloop_worker_lib, "_JAX_SHUTDOWN_TIMEOUT_SEC", 0.2),
        self.assertLogs(level="WARNING") as logs,
    ):
      _, exit_mock, _ = self._run_multihost_jax_child(lambda: release.wait(60))
    self.assertLess(time.monotonic() - start, 30)
    exit_mock.assert_called_once_with(0)
    self.assertIn("did not end in 0.2 s", "\n".join(logs.output))

  def test_a_single_host_jax_child_keeps_the_normal_exit(self):
    shutdowns = []
    code, exit_mock, _ = self._run_multihost_jax_child(
        lambda: shutdowns.append("done"), num_processes=None
    )
    self.assertEqual(code, 0)
    self.assertEmpty(shutdowns)
    exit_mock.assert_not_called()

  def test_the_reference_imports_its_own_auxiliary_modules(self):
    item = _item(
        "aux", custom=_SAME_NAME_AUX_ROLE, reference=_SAME_NAME_AUX_ROLE
    )
    item.reference_auxiliary_modules.modules["wproc_aux_helper"] = (
        "VALUE = 'reference'\n"
    )
    item.custom_auxiliary_modules.modules["wproc_aux_helper"] = (
        "VALUE = 'custom'\n"
    )
    work_dir = self.create_tempdir().full_path
    sys.path.insert(0, work_dir)
    self.addCleanup(sys.path.remove, work_dir)
    for name in ("wproc_aux_helper", "xloop_custom_code"):
      self.addCleanup(sys.modules.pop, name, None)
    custom = xloop_worker_lib._materialize_role(item, "custom", work_dir)
    self.assertEqual(custom.get_model_identifier(), "custom")
    self.assertEqual(
        xloop_worker_lib._reference_model_identifier(item, work_dir),
        "reference",
    )
    self.assertEqual(sys.modules["wproc_aux_helper"].VALUE, "custom")
    self.assertIn(work_dir, sys.path)

  def test_namespace_packages_of_a_block_are_removed(self):
    spec = _child_spec_in(self.create_tempdir().full_path)
    package = os.path.join(spec.work_dir, "wproc_ns_pkg")
    os.makedirs(package)
    with open(os.path.join(package, "mod.py"), "w") as f:
      f.write("VALUE = 1\n")

    def block(unused_spec, unused_arrays):
      sys.path.insert(0, spec.work_dir)
      try:
        importlib.import_module("wproc_ns_pkg.mod")
      finally:
        sys.path.remove(spec.work_dir)
      return {"status": "EXECUTE_SUCCESS"}

    with mock.patch.object(
        xloop_worker_lib, "_child_block", autospec=True, side_effect=block
    ):
      header, _ = xloop_worker_lib._run_child_in_process(spec)
    self.assertEqual(header["status"], "EXECUTE_SUCCESS")
    self.assertNotIn("wproc_ns_pkg", sys.modules)
    self.assertNotIn("wproc_ns_pkg.mod", sys.modules)

  def test_a_new_task_dir_under_safe_parents_passes(self):
    xloop_worker_lib.check_output_dir(
        os.path.join(self.create_tempdir().full_path, "item", "default")
    )

  def test_a_parent_that_everyone_can_write_is_refused(self):
    parent = self.create_tempdir().full_path
    os.chmod(parent, 0o777)
    with self.assertRaisesRegex(
        xloop_worker_lib.WorkerError, "writable by every user"
    ):
      xloop_worker_lib.check_output_dir(os.path.join(parent, "task"))

  def test_a_parent_of_another_user_is_refused(self):
    parent = self.create_tempdir().full_path
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
      st = real_lstat(path, *args, **kwargs)
      if os.path.abspath(path) != parent:
        return st
      fields = list(st[:10])
      fields[4] = st.st_uid + 1
      return os.stat_result(fields)

    with mock.patch.object(os, "lstat", autospec=True, side_effect=lstat):
      with self.assertRaisesRegex(
          xloop_worker_lib.WorkerError, "a parent of .* another user"
      ):
        xloop_worker_lib.check_output_dir(os.path.join(parent, "task"))

  def test_a_file_is_not_a_task_dir(self):
    path = self.create_tempfile().full_path
    with self.assertRaisesRegex(xloop_worker_lib.WorkerError, "not a dir"):
      xloop_worker_lib.check_output_dir(path)

  def test_nothing_is_written_through_a_refused_task_dir(self):
    root = self.create_tempdir().full_path
    target = self.create_tempdir().full_path
    link = os.path.join(root, "task")
    os.symlink(target, link)
    code = xloop_worker_lib.run_task_reporting_failures(
        os.path.join(root, "missing.json"),
        link,
        "",
        xloop_worker_lib.TaskOptions(),
    )
    self.assertEqual(code, 1)
    self.assertEmpty(os.listdir(target))

  def test_a_failed_task_writes_a_failure_record(self):
    root = self.create_tempdir().full_path
    output_dir = os.path.join(root, "task")
    code = xloop_worker_lib.run_task_reporting_failures(
        os.path.join(root, "missing.json"),
        output_dir,
        "default",
        xloop_worker_lib.TaskOptions(),
    )
    self.assertEqual(code, 1)
    with open(os.path.join(output_dir, "failure.json")) as f:
      record = json.load(f)
    self.assertEqual(record["phase"], "load")
    self.assertEqual(record["task"], "missing.json/default")
    with open(os.path.join(output_dir, xloop_worker_lib.STATUS_FILENAME)) as f:
      self.assertEqual(json.load(f)["status"], "EXECUTE_ERROR")

  def test_the_status_file_has_no_credentials(self):
    output_dir = self.create_tempdir().full_path
    secret = "s3cr3t-value-0123456789"
    with mock.patch.dict(os.environ, {"MY_API_TOKEN": secret}):
      xloop_worker_lib._write_status(
          output_dir,
          {
              "status": "EXECUTE_ERROR",
              "error_message": f"bad key {secret}",
              "traceback": f"line 1: token={secret}",
          },
      )
    with open(os.path.join(output_dir, xloop_worker_lib.STATUS_FILENAME)) as f:
      text = f.read()
    self.assertNotIn(secret, text)
    self.assertEqual(json.loads(text)["status"], "EXECUTE_ERROR")

  def test_unnamed_items_get_different_task_keys(self):
    item = xloop_item_pb2.XLoopItem()
    keys = {
        xloop_worker_lib._task_key(
            item,
            "default",
            "window",
            xloop_worker_lib._task_label(
                os.path.join("/run", label, "default"), "default"
            ),
        )
        for label in ("item_0", "item_1")
    }
    self.assertLen(keys, 2)

  def test_rounds_of_unnamed_items_get_different_task_keys(self):
    item = xloop_item_pb2.XLoopItem()
    keys = {
        xloop_worker_lib._task_key(
            item,
            "default",
            "window",
            xloop_worker_lib._task_label(
                os.path.join("/run", label, "default", "round_1"), "default"
            ),
        )
        for label in ("item_0", "item_1")
    }
    self.assertLen(keys, 2)

  def test_task_label(self):
    cases = (
        # The first round keeps its label.
        (("item_0", "default"), "default", "item_0/default"),
        (("item_0", "default", "round_2"), "default", "item_0/default/round_2"),
        # A config may itself be named like a round directory.
        (("item_0", "round_3"), "round_3", "item_0/round_3"),
        (("item_0", "round_3", "round_1"), "round_3", "item_0/round_3/round_1"),
        (("item_0", "round_1", "round_1"), "round_1", "item_0/round_1/round_1"),
    )
    for parts, config_name, expected in cases:
      # The label does not depend on the output root, so every host gets the
      # same one.
      for root in ("/run", "/other/root"):
        with self.subTest(parts=parts, root=root):
          self.assertEqual(
              xloop_worker_lib._task_label(
                  os.path.join(root, *parts), config_name
              ),
              expected,
          )

  def test_a_multihost_task_agrees_on_the_digest_seed_without_input_cache(self):
    session = _AgreeingSession()
    output_dir = os.path.join(self.output_dir, "mh", "default")
    with mock.patch.object(
        xloop_worker_lib, "_warm_input_cache", autospec=True
    ) as warm:
      with self.assertRaises(_StopAfterAgreeError):
        xloop_worker_lib.run_task(
            _item("mh"),
            "",
            output_dir,
            xloop_worker_lib.TaskOptions(worker_timeout_sec=123.0),
            session=session,
        )
    warm.assert_not_called()
    self.assertLen(session.agreed, 1)
    key, value, timeout_sec = session.agreed[0]
    self.assertEndsWith(key, "/random")
    # The nonce, the fingerprint seed, the checked samples, the digest seed,
    # the SQNR settings, the output checks and the input secret.
    self.assertLen(value, 7)
    self.assertIsInstance(value[3], int)
    self.assertEqual(
        value[4], dataclasses.asdict(sqnr_report_lib.SqnrOptions())
    )
    self.assertEqual(value[5], compare_lib.OutputChecks().to_json())
    self.assertLen(value[6], 32)
    self.assertEqual(timeout_sec, 123.0)

  def test_a_multihost_task_agrees_on_the_item_checks(self):
    session = _AgreeingSession()
    output_dir = os.path.join(self.output_dir, "mhc", "default")
    item = _item(
        "mhc", inputs=_INPUTS + '\nCORRECTNESS = ["ulp"]\nMAX_ULP = 8\n'
    )
    with self.assertRaises(_StopAfterAgreeError):
      xloop_worker_lib.run_task(
          item,
          "",
          output_dir,
          xloop_worker_lib.TaskOptions(num_executions=6),
          session=session,
      )
    _, value, _ = session.agreed[0]
    # Every sample is checked, and every host uses process 0's checks.
    self.assertEqual(value[2], list(range(6)))
    self.assertEqual(
        compare_lib.OutputChecks.from_json(value[5]),
        compare_lib.OutputChecks(
            checks=("ulp",), source="item", max_ulp=8, max_ulp_source="item"
        ),
    )

  def test_a_multihost_task_with_explicit_window_mode_agrees(self):
    session = _AgreeingSession()
    output_dir = os.path.join(self.output_dir, "mhw", "default")
    with self.assertRaises(_StopAfterAgreeError):
      xloop_worker_lib.run_task(
          _item("mhw"),
          "",
          output_dir,
          xloop_worker_lib.TaskOptions(
              timing_mode="window",
              timing_mode_explicit=True,
              worker_timeout_sec=123.0,
          ),
          session=session,
      )
    self.assertLen(session.agreed, 1)
    key, _, timeout_sec = session.agreed[0]
    self.assertEndsWith(key, "/random")
    self.assertEqual(timeout_sec, 123.0)

  def test_the_trace_reader_inputs_reach_the_results(self):
    self._run(
        _item("tracekeys"),
        timing_mode="module",
        timing_mode_explicit=True,
        one_tensor_core=True,
        scope_measurements=("re:fusion.*",),
        all_scopes_min_fraction=0.5,
    )
    results = self._results("tracekeys")
    self.assertIs(results["one_tensor_core"], True)
    self.assertEqual(results["scope_measurements"], ["re:fusion.*"])
    self.assertEqual(results["all_scopes_min_fraction"], 0.5)
    for role in ("reference", "custom"):
      # The CPU devices of the test have one core each.
      self.assertEqual(results[f"{role}_cores_per_device"], 1)
      # Module mode too: the reader matches the separator by its exact name.
      self.assertEqual(results[f"{role}_timing_mode"], "module")
      self.assertEqual(results[f"{role}_separator_module"], "jit_dummy_op")

  def test_bad_scope_settings_are_refused(self):
    for overrides, message in (
        ({"all_scopes_min_fraction": 1.5}, "all_scopes_min_fraction"),
        ({"scope_measurements": ("",)}, "scope_measurements"),
    ):
      with self.subTest(message):
        with self.assertRaisesRegex(ValueError, message):
          self._run(_item("badscope"), **overrides)

  def test_the_jax_child_passes_item_hooks_and_forwards_new_keys(self):
    root = self.create_tempdir().full_path
    item = _item(
        "hooks",
        reference="def get_model_identifier():\n  return lambda x: x\n",
        # Only the legacy hook: the library's input_generator_from_hooks reads
        # it, where `get_input_generator()` would be required.
        inputs="def get_inputs():\n  return [1.0]\n",
    )
    item_path = os.path.join(root, "item.pb")
    data = xloop_item_pb2.XLoopItems(items=[item]).SerializeToString()
    with open(item_path, "wb") as f:
      f.write(data)
    spec = dataclasses.replace(
        _child_spec_in(root),
        item_path=item_path,
        item_sha256=hashlib.sha256(data).hexdigest(),
    )
    new_keys = {
        "output_specs": {"0": [["float32", [64]]]},
        "output_sharding_digests": {"0": "abc"},
        "correctness_not_applicable": True,
        "whole_call_timing": True,
        "flax_weight_digest": "def",
        "xla_msa_enable": False,
    }
    seen: dict[str, Any] = {}

    class FakeJaxLib:
      """The calls of the JAX library that one child makes."""

      def describe_environment(self):
        return {}

      def process_count(self):
        return 1

      def input_generator_from_hooks(self, hooks):
        seen["generator_hooks"] = hooks
        return lambda key: ((hooks["get_inputs"]()[0],), {})

      def benchmark_func_for_model(
          self,
          model_identifier,
          input_generator,
          get_init_inputs=None,
          *,
          mesh=None,
          item_hooks=None,
      ):
        del input_generator, get_init_inputs
        seen["model_mesh"] = mesh
        seen["model_hooks"] = item_hooks
        return model_identifier

      def sample_keys(self, seed, num_warmups, num_executions):
        del seed
        return list(range(num_warmups)), list(range(num_executions))

      def run_role_block(
          self,
          role,
          func,
          input_generator,
          warmup_keys,
          actual_keys,
          positions,
          *,
          item_hooks=None,
          **kwargs,
      ):
        del role, func, input_generator, warmup_keys, actual_keys, positions
        del kwargs
        seen["block_hooks"] = item_hooks
        return dict(new_keys, trace_path="")

    with mock.patch.object(
        xloop_worker_lib,
        "_framework_lib",
        autospec=True,
        return_value=FakeJaxLib(),
    ):
      header, _ = xloop_worker_lib._run_child_in_process(spec)
    self.assertEqual(header["status"], "EXECUTE_SUCCESS", str(header))
    for name in ("generator_hooks", "model_hooks", "block_hooks"):
      self.assertIn("get_inputs", seen[name], name)
    self.assertIsNone(seen["model_mesh"])
    for name, value in new_keys.items():
      self.assertEqual(header[name], value, name)

  def test_an_expired_deadline_is_a_timeout(self):
    with self.assertRaises(xloop_worker_lib.WorkerTimeoutError):
      xloop_worker_lib._remaining_sec(time.monotonic() - 1.0)

  def test_the_inputs_child_builds_inputs_under_the_mesh(self):
    self.enter_context(mock.patch.dict(os.environ, {"XLOOP_NUM_CHIPS": "8"}))
    item = _item("meshwarm", inputs=_NEEDS_MESH_INPUTS)
    item.input_generation_configs["default"].mesh.axes.add(name="x", size=8)
    executed = self._run(item, timing_mode="window", timing_mode_explicit=True)
    result = executed.execution_results["default"]
    self.assertEqual(
        result.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
        result.error_message,
    )
    results = self._results("meshwarm")
    self.assertNotIn("input_cache_note", results)
    self.assertIn("input_cache_phases_sec", results)

  def test_every_child_gets_its_own_dump_dir(self):
    llo_flag = "--xla_xprof_register_llo_debug_info=true"
    self.enter_context(
        mock.patch.dict(os.environ, {"LIBTPU_INIT_ARGS": llo_flag})
    )
    captured = []
    real_start = xloop_worker_lib._start_child

    def spy(spec, env, verbose):
      captured.append(dict(env))
      return real_start(spec, env, verbose)

    dump_root = os.path.join(self.create_tempdir().full_path, "dumps")
    with mock.patch.object(
        xloop_worker_lib, "_start_child", autospec=True, side_effect=spy
    ):
      xloop_worker_lib.run_task(
          _item("dumps"),
          "",
          os.path.join(self.output_dir, "dumps", "default"),
          xloop_worker_lib.TaskOptions(
              num_warmups=1,
              num_executions=2,
              dump_dir=dump_root,
              llo_debug_info=True,
          ),
      )
    # The input cache child, then two blocks of each role.
    self.assertLen(captured, 5)
    dump_dirs = set()
    for env in captured:
      dump_dirs.update(
          flag
          for flag in env["XLA_FLAGS"].split()
          if flag.startswith("--xla_dump_to=")
      )
      self.assertEqual(env["LIBTPU_INIT_ARGS"].split().count(llo_flag), 1)
    self.assertLen(dump_dirs, 5)

  def test_zero_block_warmups_reach_the_library(self):
    options = xloop_worker_lib.TaskOptions(num_warmups=3, block_warmups=0)
    self.assertEqual(options.later_block_warmups(), 0)
    spec = dataclasses.replace(
        _child_spec_in(self.create_tempdir().full_path),
        num_warmups=3,
        warmup_runs=options.later_block_warmups(),
    )
    lib = mock.Mock(spec=["run_role_block"])
    lib.run_role_block.return_value = {}
    xloop_worker_lib._run_block(lib, spec, None, None, [], [])
    self.assertEqual(lib.run_role_block.call_args.kwargs["num_warmups"], 0)

  def test_a_torch_item_may_define_get_inputs(self):
    lib = mock.Mock(spec=["input_generator_from_module"])
    lib.input_generator_from_module.return_value = mock.sentinel.generator
    item = xloop_item_pb2.XLoopItem(kernel_type=xloop_item_pb2.KernelType.TORCH)
    self.assertIs(
        xloop_worker_lib._input_generator(item, lib, mock.sentinel.module),
        mock.sentinel.generator,
    )
    lib.input_generator_from_module.assert_called_once_with(
        mock.sentinel.module
    )

  def _worker(self) -> str:
    worker = _worker_binary()
    assert worker is not None  # setUp skips the test otherwise.
    return worker

  def test_sigterm_kills_the_children_and_records_the_status(self):
    root = self.create_tempdir().full_path
    item_path = os.path.join(root, "item.pb")
    with open(item_path, "wb") as f:
      f.write(
          xloop_item_pb2.XLoopItems(
              items=[_item("sigterm", reference=_SLEEPS_AFTER_PID)]
          ).SerializeToString()
      )
    output_dir = os.path.join(root, "task")
    worker = subprocess.Popen(
        [
            self._worker(),
            f"--item_path={item_path}",
            f"--output_dir={output_dir}",
            "--roles=reference",
            "--nowarm_input_cache",
            "--num_warmups=0",
            "--num_executions=1",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )
    self.addCleanup(worker.kill)
    pid_path = os.path.join(
        output_dir, "children", "reference_b0", "tmp", "pid"
    )
    deadline = time.monotonic() + 240
    while not os.path.exists(pid_path):
      self.assertIsNone(worker.poll(), "the worker ended before its child")
      self.assertLess(time.monotonic(), deadline, "the child never started")
      time.sleep(0.2)
    with open(pid_path) as f:
      child_pid = int(f.read())
    worker.send_signal(signal.SIGTERM)
    self.assertEqual(worker.wait(timeout=60), -signal.SIGTERM)
    deadline = time.monotonic() + 30
    while _is_running(child_pid):
      self.assertLess(time.monotonic(), deadline, "the child kept running")
      time.sleep(0.1)
    with open(os.path.join(output_dir, xloop_worker_lib.STATUS_FILENAME)) as f:
      status = json.load(f)
    self.assertEqual(status["status"], "EXECUTE_ERROR")
    self.assertIn("SIGTERM", status["error_message"])

  def test_child_mode_with_several_roles_is_a_usage_error(self):
    spec = _child_spec_in(self.create_tempdir().full_path)
    secrets_file = xloop_worker_lib._child_secrets_file(spec)
    self.addCleanup(secrets_file.close)
    child = subprocess.run(
        [
            self._worker(),
            "--child",
            "--roles=reference,custom",
            "--result_fd=1",
            f"--secrets_fd={secrets_file.fileno()}",
        ],
        pass_fds=(secrets_file.fileno(),),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    self.assertNotEqual(child.returncode, 0)
    self.assertIn("--child runs exactly one role", child.stderr)
    self.assertNotIn("Traceback", child.stderr)

  def test_a_child_whose_parent_is_gone_stops_at_once(self):
    spec = _child_spec_in(self.create_tempdir().full_path)
    secrets = json.loads(spec.secrets_payload())
    # Not this process, the parent of the child below: as if the parent had
    # died and the child now belonged to another process.
    gone_pid = os.getpid() + 1
    secrets["parent_pid"] = gone_pid
    path = self.create_tempfile(content=json.dumps(secrets)).full_path
    secrets_fd = os.open(path, os.O_RDONLY)
    self.addCleanup(os.close, secrets_fd)
    child = subprocess.run(
        [
            self._worker(),
            "--child",
            "--roles=reference,custom",
            "--result_fd=1",
            f"--secrets_fd={secrets_fd}",
        ],
        pass_fds=(secrets_fd,),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    self.assertNotEqual(child.returncode, 0)
    self.assertIn(f"the parent process {gone_pid} is gone", child.stderr)
    # It stops before it reads the rest of its flags.
    self.assertNotIn("--child runs exactly one role", child.stderr)
    self.assertNotIn("Traceback", child.stderr)

  def test_the_worker_binary_has_a_verbose_flag(self):
    root = self.create_tempdir().full_path
    output_dir = os.path.join(root, "task")
    child = subprocess.run(
        [
            self._worker(),
            "--verbose",
            f"--item_path={os.path.join(root, 'missing.json')}",
            f"--output_dir={output_dir}",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    self.assertEqual(child.returncode, 1, child.stderr)
    # The flag parsed: the task ran and recorded that its item is missing.
    self.assertTrue(
        os.path.exists(
            os.path.join(output_dir, xloop_worker_lib.STATUS_FILENAME)
        ),
        child.stderr,
    )


class TaskOptionsTest(absltest.TestCase):

  def test_the_deprecated_xparity_name_sets_xparity_ulp(self):
    old = xloop_worker_lib.TaskOptions(xparity=True)
    self.assertEqual(old, xloop_worker_lib.TaskOptions(xparity_ulp=True))
    self.assertTrue(dataclasses.replace(old, seed=3).xparity_ulp)
    self.assertEqual(
        xloop_worker_lib.TaskOptions(xparity=True, xparity_ulp=True), old
    )
    with self.assertRaisesRegex(ValueError, "disagree"):
      xloop_worker_lib.TaskOptions(xparity=False, xparity_ulp=True)


# A torch_tpu window in the module names of a newer torch_tpu.
_TORCH_NONCE = "8a8bde94913f331d"
_TORCH_SEPARATOR = f"xloop_torch_separator_{_TORCH_NONCE}_L"
_FINGERPRINT_PREFIX = "fingerprint_lib_L"
_FINGERPRINT_MODULE = "tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat"


def _torch_core(
    role_module: str, fingerprint_us: float, samples: int = 2
) -> Any:
  """Returns the trace of one TensorCore that ran `samples` torch windows.

  Each window holds the role's module (70 us), an input copy (1 us) and the
  output fingerprint (`fingerprint_us`), between separators of 2 us.

  Args:
    role_module: The module name of the role's work.
    fingerprint_us: The time of each output fingerprint.
    samples: The number of windows.
  """
  separator = (f"tt_jit_{_TORCH_SEPARATOR}16C0_add", 2_000.0)
  window = [
      (role_module, 70_000.0),
      ("tt_jit_to_copy", 1_000.0),
      (_FINGERPRINT_MODULE, fingerprint_us * 1_000.0),
  ]
  events = []
  start_ns = 0.0
  for name, duration_ns in [separator] + (window + [separator]) * samples:
    events.append(trace_timing_lib._ModuleEvent(name, start_ns, duration_ns))
    start_ns += duration_ns + 100.0
  return trace_timing_lib._CoreTrace(
      events=events,
      barriers=[],
      scopes=[],
      has_scope_line=False,
      dropped_traces=0,
  )


class FingerprintTimingTest(absltest.TestCase):
  """The output fingerprint module of a torch_tpu window, end to end.

  The trace reader's file access is replaced by `_read_trace`, so the
  classification, the results and the worker's checks all run as in a task.
  """

  def _fake_traces(self, cores_by_path: dict[str, Any]) -> Any:
    def read_trace(trace_dir, extract, notes):
      del extract, notes  # The cores are made by the test.
      return trace_dir, {"0": cores_by_path[trace_dir]}

    return mock.patch.object(
        trace_timing_lib, "_read_trace", autospec=True, side_effect=read_trace
    )

  def _checked(self, reference_us: float, custom_us: float) -> dict[str, Any]:
    """Times two roles whose fingerprints take the given times, and checks."""
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    cores = {}
    for role, us in (("reference", reference_us), ("custom", custom_us)):
      path = f"/traces/{role}.xplane.pb"
      cores[path] = _torch_core(f"tt_jit_{role}_code_L120C0_forward", us)
      results.update({
          f"{role}_timing_mode": "window",
          f"{role}_separator_module": _TORCH_SEPARATOR,
          f"{role}_module_name": f"{role}_code_L",
          f"{role}_trace_paths": [path],
          f"{role}_block_sample_counts": [2],
          f"{role}_device_ids": [0],
          f"{role}_fingerprint_module": _FINGERPRINT_PREFIX,
      })
    with self._fake_traces(cores):
      trace_timing_lib.annotate_results(
          results, ["reference", "custom"], expected_samples=2
      )
    xloop_worker_lib._check_engine_modules(results, ["reference", "custom"])
    return results

  def test_a_fingerprint_a_little_slower_than_the_reference_passes(self):
    # 20% slower: above the 10% engine slack, inside the separator band.
    results = self._checked(reference_us=100.0, custom_us=120.0)
    self.assertEmpty(results["timing_integrity_failures"].get("custom", []))
    self.assertSequenceAlmostEqual(
        results["custom_trace_matched_execution_times_sec"], [70e-6] * 2
    )
    # The engine time holds only the copy; the fingerprint is apart.
    self.assertSequenceAlmostEqual(
        results["custom_engine_times_sec"], [1e-6] * 2
    )
    self.assertSequenceAlmostEqual(
        results["custom_fingerprint_times_sec"], [120e-6] * 2
    )
    # The fingerprint stays in the engine modules of each sample.
    self.assertEqual(
        results["custom_engine_modules"],
        [{_FINGERPRINT_MODULE: 1, "tt_jit_to_copy": 1}] * 2,
    )
    self.assertEqual(
        results["custom_engine_modules"], results["reference_engine_modules"]
    )

  def test_a_fingerprint_much_slower_than_the_reference_fails(self):
    results = self._checked(reference_us=100.0, custom_us=160.0)
    self.assertEqual(
        results["timing_integrity_failures"]["custom"],
        [
            "output fingerprint modules take 160.00 us vs 100.00 us for"
            " reference"
        ],
    )

  def test_fingerprint_times_are_compared_within_the_separator_band(self):
    results: dict[str, Any] = {
        "reference_fingerprint_times_sec": [10e-6] * 4,
        "custom_fingerprint_times_sec": [11.9e-6] * 4,
        "optimized_fingerprint_times_sec": [3e-6] * 4,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_engine_modules(
        results, ["reference", "custom", "optimized"]
    )
    # Within max(2 us, 50%) of the reference in both directions.
    self.assertNotIn("custom", results["timing_integrity_failures"])
    self.assertEqual(
        results["timing_integrity_failures"]["optimized"],
        ["output fingerprint modules take 3.00 us vs 10.00 us for reference"],
    )

  def test_a_missing_fingerprint_module_in_one_role_fails(self):
    results: dict[str, Any] = {
        "reference_engine_modules": [{_FINGERPRINT_MODULE: 1}] * 2,
        "custom_engine_modules": [{}] * 2,
        "timing_integrity_failures": {},
    }
    xloop_worker_lib._check_engine_modules(results, ["reference", "custom"])
    self.assertEqual(
        results["timing_integrity_failures"]["custom"],
        ["engine modules differ from reference"],
    )

  def _rank_run(self) -> Any:
    run = xloop_worker_lib._new_role_run(2)
    run.block_sample_counts = [2]
    run.rank_trace_paths = [["/traces/rank0", "/traces/rank1"]]
    run.separator_modules = [_TORCH_SEPARATOR]
    run.module_names = ["reference_code_L"]
    run.fingerprint_modules = [_FINGERPRINT_PREFIX]
    return run

  def _rank_cores(self) -> dict[str, Any]:
    module = "tt_jit_reference_code_L120C0_forward"
    return {
        "/traces/rank0": _torch_core(module, 300.0),
        "/traces/rank1": _torch_core(module, 300.0),
    }

  def test_rank_traces_leave_the_fingerprint_out(self):
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    with self._fake_traces(self._rank_cores()):
      xloop_worker_lib._merge_rank_traces(
          results, "reference", self._rank_run()
      )
    self.assertEqual(results["timing_integrity_failures"], {})
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [70e-6] * 2
    )

  def test_published_rank_traces_leave_the_fingerprint_out(self):
    multihost_lib = xloop_worker_lib._optional_module("multihost_lib")
    self.assertIsNotNone(multihost_lib)
    published = {"/pub/0": "/traces/rank0", "/pub/1": "/traces/rank1"}
    fake_multihost = types.SimpleNamespace(
        host_trace_uri=lambda uri, key, role, block, rank: f"/pub/{rank}",
        download_dir=lambda uri, local: published[uri],
        merge_block_timings=multihost_lib.merge_block_timings,
    )
    session = mock.Mock(output_uri="/out", run_id="r1")
    session.cluster.is_coordinator = True
    session.cluster.num_processes = 1
    with (
        self._fake_traces(self._rank_cores()),
        mock.patch.object(
            xloop_worker_lib,
            "_optional_module",
            autospec=True,
            return_value=fake_multihost,
        ),
    ):
      timing = xloop_worker_lib._merge_published_ranks(
          session,
          "task",
          "reference",
          self._rank_run(),
          self.create_tempdir().full_path,
          10.0,
      )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [70e-6] * 2)

  def test_host_traces_are_merged_with_the_fingerprint_prefix(self):
    run = self._rank_run()
    run.rank_trace_paths = []
    run.trace_dirs = ["/traces/host"]
    session = mock.Mock()
    xloop_worker_lib._merge_host_traces(
        session,
        "task",
        {"reference": run},
        self.create_tempdir().full_path,
        10.0,
    )
    self.assertEqual(
        session.merge_role.call_args.kwargs["engine_module_prefixes"],
        trace_timing_lib.DEFAULT_ENGINE_MODULE_PREFIXES
        + (_FINGERPRINT_PREFIX,),
    )

  def test_host_traces_are_merged_with_the_cores_of_each_device(self):
    run = self._rank_run()
    run.rank_trace_paths = []
    run.trace_dirs = ["/traces/host"]
    session = mock.Mock()

    xloop_worker_lib._merge_host_traces(
        session,
        "task",
        {"reference": run},
        self.create_tempdir().full_path,
        10.0,
        cores_per_device={"reference": 2},
    )

    # A megacore device has a device plane per TensorCore in each trace.
    self.assertEqual(session.merge_role.call_args.kwargs["cores_per_device"], 2)

  def test_blocks_with_different_fingerprint_modules_fail_the_timing(self):
    run = xloop_worker_lib._new_role_run(4)
    run.fingerprint_modules = [_FINGERPRINT_PREFIX, "other_lib_L"]
    agreeing = xloop_worker_lib._new_role_run(4)
    agreeing.fingerprint_modules = [
        _FINGERPRINT_PREFIX,
        "",
        _FINGERPRINT_PREFIX,
    ]
    results: dict[str, Any] = {"timing_integrity_failures": {}}
    xloop_worker_lib._check_fingerprint_modules(
        results, {"custom": run, "reference": agreeing}
    )
    [reason] = results["timing_integrity_failures"]["custom"]
    self.assertStartsWith(reason, "FAIL_TIMING: the blocks report different")
    self.assertIn(reason, results["custom_timing_notes"])
    self.assertNotIn("reference", results["timing_integrity_failures"])
    self.assertEqual(
        xloop_worker_lib._engine_module_prefixes(run),
        trace_timing_lib.DEFAULT_ENGINE_MODULE_PREFIXES
        + (_FINGERPRINT_PREFIX,),
    )


class LoadOracleOutputsTest(absltest.TestCase):

  def _write(self, path: str, value: float) -> str:
    with open(path, "wb") as f:
      np.savez(f, s0_l0=np.full((3,), value))
    with open(path, "rb") as f:
      return hashlib.sha256(f.read()).hexdigest()

  def test_matching_outputs_load_once_and_the_file_goes(self):
    path = os.path.join(self.create_tempdir().full_path, "oracle_outputs.npz")
    sha256 = self._write(path, 1.5)

    loaded = xloop_worker_lib._load_oracle_outputs(path, sha256)

    self.assertIsNotNone(loaded)
    np.testing.assert_array_equal(loaded[0][0], np.full((3,), 1.5))
    # No later child can read or replace what the parent holds.
    self.assertFalse(os.path.exists(path))

  def test_rewritten_outputs_are_refused(self):
    path = os.path.join(self.create_tempdir().full_path, "oracle_outputs.npz")
    sha256 = self._write(path, 1.5)
    self._write(path, 1.506)

    self.assertIsNone(xloop_worker_lib._load_oracle_outputs(path, sha256))
    self.assertFalse(os.path.exists(path))

  def test_a_rewritten_oracle_is_a_failure_of_the_candidate(self):
    path = os.path.join(self.create_tempdir().full_path, "oracle_outputs.npz")
    sha256 = self._write(path, 1.5)
    self._write(path, 1.506)
    results: dict[str, Any] = {"timing_integrity_failures": {}}

    oracle = xloop_worker_lib._verified_oracle(
        results, ["reference", "custom"], path, sha256
    )

    self.assertEqual(oracle, {})
    self.assertIn(
        "oracle outputs changed",
        " ".join(results["timing_integrity_failures"]["custom"]),
    )
    self.assertNotIn("reference", results["timing_integrity_failures"])


class OracleChildRoleTest(absltest.TestCase):
  """The oracle children: planted oracle files and the reference's package."""

  def _run(
      self,
      oracle_path: str = "",
      role_paths: dict[str, str] | None = None,
      role_manifests: dict[str, str] | None = None,
  ) -> mock.MagicMock:
    run = mock.MagicMock(spec=xloop_worker_lib._TaskRun)
    run.results = {"timing_integrity_failures": {}}
    run.host_inputs_sha256 = ""
    run.host_inputs_path = ""
    run.oracle_path = oracle_path
    run.role_manifests = role_manifests or {}
    run.options = xloop_worker_lib.TaskOptions(
        role_paths=role_paths or {}, float64_oracle=True
    )
    run.reference_block_manifest = None
    return run

  def test_a_planted_oracle_blames_only_the_block_that_planted_it(self):
    oracle_path = os.path.join(
        self.create_tempdir().full_path, "oracle_outputs.npz"
    )
    run = self._run(oracle_path=oracle_path)

    # The custom block plants a file at the removed oracle path.
    with open(oracle_path, "wb") as f:
      f.write(b"planted")
    xloop_worker_lib._check_host_files_after_block(run, "custom", 0)
    # The next block, of the reference, plants nothing.
    xloop_worker_lib._check_host_files_after_block(run, "reference", 1)

    failures = run.results["timing_integrity_failures"]
    self.assertEqual(
        failures["custom"],
        ["it wrote a file at the path of the float64 oracle outputs"],
    )
    self.assertEmpty(failures.get("reference", []))
    self.assertFalse(os.path.lexists(oracle_path))

  def test_a_planted_oracle_is_a_candidate_fault_in_the_kernel_result(self):
    task_dir = self.create_tempdir().full_path
    oracle_path = os.path.join(task_dir, "oracle_outputs.npz")
    run = self._run(oracle_path=oracle_path)

    # The block order of two blocks per role. Only the first custom block
    # plants a file at the removed oracle path.
    for role, block in (
        ("reference", 0),
        ("custom", 0),
        ("custom", 1),
        ("reference", 1),
    ):
      if (role, block) == ("custom", 0):
        with open(oracle_path, "wb") as f:
          f.write(b"planted")
      xloop_worker_lib._check_host_files_after_block(run, role, block)
    with open(os.path.join(task_dir, "results.json"), "w") as f:
      json.dump(run.results, f)
    blame, detail = kernel_result_lib.config_blame(
        xloop_item_pb2.ExecutionResult(
            execution_status=xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
        ),
        task_dir,
        None,
    )

    # A retry for an infrastructure fault would let the planter try again.
    self.assertEqual(blame, kernel_result_lib.BLAME_CANDIDATE)
    self.assertIn("path of the float64 oracle outputs", detail)

  def test_the_oracle_gets_the_reference_package_while_it_is_unchanged(self):
    package = self.create_tempdir()
    package.create_file("helper.py", "SCALE = 1.0\n")
    run = self._run(
        role_paths={"reference": package.full_path},
        role_manifests={
            "reference": xloop_worker_lib._tree_manifest(package.full_path)
        },
    )

    self.assertEqual(xloop_worker_lib._oracle_role_path(run), package.full_path)
    # A process that a role left behind changes the reference's package.
    # A new entry: a rewrite in the same clock tick can keep the change time.
    package.create_file("planted.py", "SCALE = 2.0\n")
    self.assertIsNone(xloop_worker_lib._oracle_role_path(run))

  def test_a_reference_without_a_package_gives_no_path(self):
    self.assertEqual(xloop_worker_lib._oracle_role_path(self._run()), "")

  def test_a_changed_reference_package_blames_the_candidate(self):
    package = self.create_tempdir()
    package.create_file("helper.py", "SCALE = 1.0\n")
    run = self._run(
        role_paths={"reference": package.full_path},
        role_manifests={
            "reference": xloop_worker_lib._tree_manifest(package.full_path)
        },
    )
    run.roles = ["reference", "custom"]
    xloop_worker_lib._check_host_files_after_block(run, "reference", 0)
    # The candidate's block changes the reference's package after the
    # reference's last block.
    # A new entry: a rewrite in the same clock tick can keep the change time.
    package.create_file("planted.py", "SCALE = 2.0\n")

    xloop_worker_lib._run_torch_oracle(run)

    self.assertEqual(
        run.results["oracle_note"], xloop_worker_lib._CHANGED_REFERENCE_NOTE
    )
    failures = run.results["timing_integrity_failures"]
    self.assertEqual(
        failures["custom"],
        ["the reference package path changed after the reference's last block"],
    )
    self.assertEmpty(failures.get("reference", []))

  def test_a_reference_that_changes_its_own_package_blames_no_role(self):
    package = self.create_tempdir()
    package.create_file("helper.py", "SCALE = 1.0\n")
    run = self._run(
        role_paths={"reference": package.full_path},
        role_manifests={
            "reference": xloop_worker_lib._tree_manifest(package.full_path)
        },
    )
    run.roles = ["reference", "custom"]
    # The reference's single block writes into its own package.
    package.create_file("cache.txt", "written by the reference\n")
    xloop_worker_lib._check_host_files_after_block(run, "reference", 0)

    xloop_worker_lib._run_torch_oracle(run)

    self.assertEqual(
        run.results["oracle_note"], xloop_worker_lib._CHANGED_REFERENCE_NOTE
    )
    self.assertEqual(
        {
            role: failures
            for role, failures in run.results[
                "timing_integrity_failures"
            ].items()
            if failures
        },
        {},
    )

  def test_a_host_prep_item_gets_no_reference_package(self):
    package = self.create_tempdir().full_path
    run = self._run(
        role_paths={"reference": package},
        role_manifests={"reference": xloop_worker_lib._tree_manifest(package)},
    )
    run.options = xloop_worker_lib.TaskOptions(
        role_paths={"reference": package},
        host_inputs=True,
        host_prep_item=xloop_item_pb2.XLoopItem(name="prep"),
    )
    run.roles = ["reference", "custom"]
    run.item = xloop_item_pb2.XLoopItem(
        kernel_type=xloop_item_pb2.KernelType.TORCH
    )
    run.session = None
    run.item_bytes = b""
    run.item_sha256 = ""
    run.children_dir = ""
    run.config_name = ""
    run.nonce = ""
    run.checked = []
    run.run_child_now = None
    header = {
        "host_inputs_path": "inputs.npz",
        "host_inputs_sha256": "sha",
        "host_input_digest": "digest",
    }

    with (
        mock.patch.object(
            xloop_worker_lib, "_prepare_host_inputs", return_value=header
        ) as prepare,
        mock.patch.object(
            xloop_worker_lib, "_host_inputs_sha256", return_value="sha"
        ),
    ):
      xloop_worker_lib._prepare_task_inputs(run)

    # The task's reference package could shadow the prep item's modules.
    self.assertEqual(prepare.call_args.kwargs["role_path"], "")


def _nonempty_failures(run: mock.MagicMock) -> dict[str, list[str]]:
  """Returns the integrity failures of each role that has any."""
  return {
      role: failures
      for role, failures in run.results["timing_integrity_failures"].items()
      if failures
  }


class RolePackageBlameTest(absltest.TestCase):
  """Who is blamed for a change to the reference's package between blocks."""

  def _run(self, package: str) -> mock.MagicMock:
    run = mock.MagicMock(spec=xloop_worker_lib._TaskRun)
    run.results = {"timing_integrity_failures": {}}
    run.check_caches = False
    run.host_inputs_sha256 = ""
    run.oracle_path = ""
    run.roles = ["reference", "custom"]
    run.role_manifests = {"reference": xloop_worker_lib._tree_manifest(package)}
    run.reference_block_manifest = None
    # No oracle: the check applies to every task with a reference package.
    run.options = xloop_worker_lib.TaskOptions(
        role_paths={"reference": package}
    )
    return run

  def test_a_candidate_that_changes_the_reference_package_is_blamed(self):
    package = self.create_tempdir()
    package.create_file("helper.py", "SCALE = 1.0\n")
    run = self._run(package.full_path)
    xloop_worker_lib._check_host_files_after_block(run, "reference", 0)
    # The candidate's block adds a file to the reference's package.
    package.create_file("planted.py", "SCALE = 2.0\n")

    xloop_worker_lib._check_role_before_block(
        run, "reference", [], package.full_path
    )

    self.assertEqual(
        _nonempty_failures(run),
        {
            "custom": [
                "the reference package changed after the reference's block"
            ]
        },
    )

  def test_an_unchanged_reference_package_blames_no_role(self):
    package = self.create_tempdir()
    package.create_file("helper.py", "SCALE = 1.0\n")
    run = self._run(package.full_path)
    xloop_worker_lib._check_host_files_after_block(run, "reference", 0)

    xloop_worker_lib._check_role_before_block(
        run, "reference", [], package.full_path
    )

    self.assertEqual(_nonempty_failures(run), {})

  def test_a_reference_that_changes_its_own_package_is_blamed(self):
    package = self.create_tempdir()
    package.create_file("helper.py", "SCALE = 1.0\n")
    run = self._run(package.full_path)
    # The reference's own block writes into its package.
    package.create_file("cache.txt", "written by the reference\n")
    xloop_worker_lib._check_host_files_after_block(run, "reference", 0)

    xloop_worker_lib._check_role_before_block(
        run, "reference", [], package.full_path
    )

    self.assertEqual(
        _nonempty_failures(run),
        {"reference": ["the role package path changed"]},
    )

  def test_a_change_before_the_first_reference_block_blames_the_reference(self):
    package = self.create_tempdir()
    package.create_file("helper.py", "SCALE = 1.0\n")
    run = self._run(package.full_path)
    package.create_file("planted.py", "SCALE = 2.0\n")

    xloop_worker_lib._check_role_before_block(
        run, "reference", [], package.full_path
    )

    self.assertEqual(
        _nonempty_failures(run),
        {"reference": ["the role package path changed"]},
    )


if __name__ == "__main__":
  absltest.main()
