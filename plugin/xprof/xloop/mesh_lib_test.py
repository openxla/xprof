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
"""Tests for mesh_lib on 8 CPU devices in one process.

The BUILD target forces 8 host devices. Runs over several processes, and the
hybrid mesh over real devices, are in multihost_lib_test.
"""

import dataclasses
import functools
import os
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import compare_lib
from xprof.xloop import eval_jax_lib
from xprof.xloop import fingerprint_lib
from xprof.xloop import mesh_lib
from xprof.xloop import multihost_lib

_UNSET = xloop_item_pb2.MeshAxis.TYPE_UNSPECIFIED
_AUTO = xloop_item_pb2.MeshAxis.TYPE_AUTO
_EXPLICIT = xloop_item_pb2.MeshAxis.TYPE_EXPLICIT

# Before any device is used: the tests need 8 devices.
jax.config.update("jax_num_cpu_devices", 8)


def _spec(*axes) -> xloop_item_pb2.MeshSpec:
  """Builds a `MeshSpec` from `(name, size, type, dcn_size)` tuples."""
  spec = xloop_item_pb2.MeshSpec()
  for name, size, axis_type, dcn_size in axes:
    spec.axes.add(name=name, size=size, type=axis_type, dcn_size=dcn_size)
  return spec


def _declare(*axes) -> mesh_lib.MeshDeclaration:
  """Reads `_spec(*axes)`, which must declare a mesh."""
  declaration = mesh_lib.from_mesh_spec(_spec(*axes))
  if declaration is None:
    raise AssertionError(f"no mesh declared by {axes}")
  return declaration


def _present(
    declaration: mesh_lib.MeshDeclaration | None,
) -> mesh_lib.MeshDeclaration:
  if declaration is None:
    raise AssertionError("no mesh declared")
  return declaration


def _present_mesh(mesh: jax.sharding.Mesh | None) -> jax.sharding.Mesh:
  if mesh is None:
    raise AssertionError("no mesh built")
  return mesh


@dataclasses.dataclass(frozen=True)
class _FakeDevice:
  """Stands in for a device of another process, which this test cannot own."""

  id: int
  process_index: int
  platform: str = "cpu"
  device_kind: str = "cpu"


class DeclarationTest(parameterized.TestCase):

  def test_reads_a_mesh_spec(self):
    declaration = _declare(
        ("data", 4, xloop_item_pb2.MeshAxis.TYPE_AUTO, 2),
        ("model", 2, xloop_item_pb2.MeshAxis.TYPE_UNSPECIFIED, 0),
    )
    self.assertEqual(declaration.names, ("data", "model"))
    self.assertEqual(declaration.sizes, (4, 2))
    self.assertEqual(
        declaration.axis_types,
        (jax.sharding.AxisType.Auto, jax.sharding.AxisType.Explicit),
    )
    self.assertEqual(declaration.device_count, 8)
    self.assertEqual(declaration.ici_shape, (2, 2))
    self.assertEqual(declaration.dcn_shape, (2, 1))
    self.assertEqual(declaration.slice_count, 2)

  def test_an_empty_mesh_spec_means_one_device(self):
    self.assertIsNone(mesh_lib.from_mesh_spec(xloop_item_pb2.MeshSpec()))
    self.assertIsNone(mesh_lib.from_mesh_spec(None))

  @parameterized.named_parameters(
      ("dcn_does_not_divide", (("x", 6, _UNSET, 4),), "must divide"),
      ("zero_size", (("x", 0, _UNSET, 0),), "must be positive"),
      ("no_name", (("", 2, _UNSET, 0),), "unique"),
      (
          "repeated_name",
          (("x", 2, _UNSET, 0), ("x", 2, _UNSET, 0)),
          "unique",
      ),
      ("negative_dcn_size", (("x", 8, _UNSET, -2),), "DCN size -2"),
      ("unknown_axis_type", (("x", 8, 7, 0),), "unknown MeshAxis.Type 7"),
  )
  def test_rejects_bad_axes(self, axes, message):
    with self.assertRaisesRegex(mesh_lib.MeshError, message):
      mesh_lib.from_mesh_spec(_spec(*axes))

  def test_reads_the_hooks(self):
    namespace = {
        "get_mesh_axes": lambda: {"x": 2, "y": 4},
        "get_mesh_axis_types": lambda: (
            jax.sharding.AxisType.Auto,
            jax.sharding.AxisType.Explicit,
        ),
        "get_input_shardings": lambda: {0: ("x", "y")},
    }
    declaration = _present(mesh_lib.from_hooks(namespace))
    self.assertEqual(declaration.names, ("x", "y"))
    self.assertEqual(declaration.sizes, (2, 4))
    self.assertEqual(
        mesh_lib.input_shardings_from_hooks(namespace), {0: ("x", "y")}
    )

  def test_no_hooks_means_no_mesh(self):
    self.assertIsNone(mesh_lib.from_hooks({}))
    self.assertEmpty(mesh_lib.input_shardings_from_hooks({}))

  def test_shardings_without_axes_are_rejected(self):
    with self.assertRaisesRegex(mesh_lib.MeshError, "get_mesh_axes"):
      mesh_lib.from_hooks({"get_input_shardings": lambda: {0: ("x",)}})

  def test_types_must_match_the_axes(self):
    with self.assertRaisesRegex(mesh_lib.MeshError, "1 types for the 2"):
      mesh_lib.from_hooks({
          "get_mesh_axes": lambda: {"x": 2, "y": 4},
          "get_mesh_axis_types": lambda: (jax.sharding.AxisType.Auto,),
      })

  @parameterized.named_parameters(
      ("bool_size", {"get_mesh_axes": lambda: {"x": True}}, "positive int"),
      ("float_size", {"get_mesh_axes": lambda: {"x": 8.0}}, "positive int"),
      ("not_a_mapping", {"get_mesh_axes": lambda: ["x"]}, "must return a"),
      ("not_callable", {"get_mesh_axes": {"x": 8}}, "must be a function"),
      (
          "types_not_callable",
          {
              "get_mesh_axes": lambda: {"x": 8},
              "get_mesh_axis_types": (jax.sharding.AxisType.Auto,),
          },
          "must be a function",
      ),
      (
          "type_is_a_string",
          {
              "get_mesh_axes": lambda: {"x": 8},
              "get_mesh_axis_types": lambda: ("Auto",),
          },
          "jax.sharding.AxisType",
      ),
      (
          "hook_raises",
          {"get_mesh_axes": lambda: {}["x"]},
          "get_mesh_axes\\(\\) raised KeyError",
      ),
  )
  def test_rejects_bad_hooks(self, namespace, message):
    with self.assertRaisesRegex(mesh_lib.MeshError, message):
      mesh_lib.from_hooks(namespace)

  def test_shardings_hook_must_be_callable(self):
    with self.assertRaisesRegex(mesh_lib.MeshError, "must be a function"):
      mesh_lib.input_shardings_from_hooks({"get_input_shardings": {0: None}})

  def test_resolve_takes_dcn_sizes_from_the_proto(self):
    declaration = _present(
        mesh_lib.resolve(
            _spec(("x", 8, _UNSET, 2)), {"get_mesh_axes": lambda: {"x": 8}}
        )
    )
    self.assertEqual(declaration.dcn_shape, (2,))

  def test_resolve_rejects_a_mismatch(self):
    with self.assertRaisesRegex(mesh_lib.MeshError, "Make them the same"):
      mesh_lib.resolve(
          _spec(("x", 4, _UNSET, 0)), {"get_mesh_axes": lambda: {"x": 8}}
      )

  def test_resolve_keeps_the_proto_type_without_a_types_hook(self):
    declaration = _present(
        mesh_lib.resolve(
            _spec(("x", 8, _AUTO, 0)), {"get_mesh_axes": lambda: {"x": 8}}
        )
    )
    self.assertEqual(declaration.axis_types, (jax.sharding.AxisType.Auto,))

  def test_resolve_rejects_an_axis_type_mismatch(self):
    with self.assertRaisesRegex(mesh_lib.MeshError, "axis types"):
      mesh_lib.resolve(
          _spec(("x", 8, _AUTO, 0)),
          {
              "get_mesh_axes": lambda: {"x": 8},
              "get_mesh_axis_types": lambda: (jax.sharding.AxisType.Explicit,),
          },
      )

  def test_resolve_takes_the_hook_type_when_the_proto_has_none(self):
    declaration = _present(
        mesh_lib.resolve(
            _spec(("x", 8, _UNSET, 0)),
            {
                "get_mesh_axes": lambda: {"x": 8},
                "get_mesh_axis_types": lambda: (jax.sharding.AxisType.Auto,),
            },
        )
    )
    self.assertEqual(declaration.axis_types, (jax.sharding.AxisType.Auto,))

  def test_resolve_uses_either_source_alone(self):
    self.assertEqual(
        _present(mesh_lib.resolve(_spec(("x", 8, _UNSET, 0)), {})).sizes, (8,)
    )
    self.assertEqual(
        _present(
            mesh_lib.resolve(None, {"get_mesh_axes": lambda: {"y": 8}})
        ).names,
        ("y",),
    )
    self.assertIsNone(mesh_lib.resolve(None, {}))


class BuildMeshTest(parameterized.TestCase):

  def test_has_eight_devices(self):
    self.assertLen(jax.devices(), 8)

  @parameterized.named_parameters(
      ("one_axis", (("x", 8, _UNSET, 0),), {"x": 8}),
      (
          "two_axes",
          (("x", 2, _AUTO, 0), ("y", 4, _EXPLICIT, 0)),
          {"x": 2, "y": 4},
      ),
  )
  def test_builds_the_declared_mesh(self, axes, shape):
    mesh = mesh_lib.build_mesh(_declare(*axes))
    self.assertEqual(dict(mesh.shape), shape)
    self.assertCountEqual(mesh.devices.flat, jax.devices())

  @parameterized.named_parameters(
      ("too_few_devices", ("x", 4, _UNSET, 0), "exactly the devices"),
      ("dcn_axis_on_one_slice", ("x", 8, _UNSET, 2), "1 slices"),
  )
  def test_rejects_a_mesh_that_does_not_fit(self, axis, message):
    with self.assertRaisesRegex(mesh_lib.MeshError, message):
      mesh_lib.build_mesh(_declare(axis))

  def test_hybrid_layout_keeps_each_slice_contiguous(self):
    # Two processes of 4 devices stand in for two slices. Along the DCN axis
    # "data", the first half of the mesh is process 0 and the second half is
    # process 1.
    devices = [_FakeDevice(id=i, process_index=i // 4) for i in range(8)]
    declaration = _declare(("data", 4, _UNSET, 2), ("model", 2, _UNSET, 0))
    array = mesh_lib.hybrid_device_array(declaration, devices)
    self.assertEqual(array.shape, (4, 2))
    processes = np.vectorize(lambda device: device.process_index)(array)
    np.testing.assert_array_equal(processes, [[0, 0], [0, 0], [1, 1], [1, 1]])

  def test_device_order_is_kept_when_the_link_order_differs(self):
    # On CPU, `create_device_mesh` keeps the order of the devices, so a
    # reversed link order stands in for the torus order of a TPU host.
    devices = jax.devices()
    linked_order = np.asarray(devices[::-1], dtype=object)
    declaration = _declare(("x", 8, _UNSET, 0))
    with mock.patch.object(
        mesh_lib.mesh_utils,
        "create_device_mesh",
        autospec=True,
        return_value=linked_order,
    ):
      kept = mesh_lib.build_mesh(declaration, physical_order=False)
      linked = mesh_lib.build_mesh(declaration, physical_order=True)
    self.assertEqual(list(kept.devices.flat), devices)
    self.assertEqual(list(linked.devices.flat), devices[::-1])

  def test_hybrid_layout_needs_one_slice_per_dcn_step(self):
    devices = [_FakeDevice(id=i, process_index=0) for i in range(8)]
    declaration = _declare(("data", 8, _UNSET, 2))
    with self.assertRaisesRegex(mesh_lib.MeshError, "1 slices"):
      mesh_lib.hybrid_device_array(declaration, devices)


class PlaceInputsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.mesh = mesh_lib.build_mesh(
        _declare(
            ("x", 2, _EXPLICIT, 0),
            ("y", 4, _AUTO, 0),
        )
    )

  def test_places_named_inputs_eagerly(self):
    args, kwargs = mesh_lib.place_inputs(
        self.mesh,
        {0: ("x", "y"), "bias": None},
        [np.ones((4, 8), np.float32), 3],
        {"bias": np.zeros(8, np.float32)},
    )
    self.assertEqual(
        args[0].sharding.spec, jax.sharding.PartitionSpec("x", "y")
    )
    self.assertLen(args[0].sharding.device_set, 8)
    self.assertEqual(args[1], 3)
    self.assertIsInstance(kwargs["bias"], np.ndarray)

  def test_places_inputs_under_jit(self):
    generator = mesh_lib.with_placed_inputs(
        lambda key: ((jax.random.normal(key, (4, 8)),), {}),
        self.mesh,
        {0: ("x", "y")},
    )
    with jax.set_mesh(self.mesh):
      (placed,), _ = jax.jit(generator)(jax.random.key(0))
    self.assertLen(placed.sharding.device_set, 8)
    self.assertEqual(placed.addressable_shards[0].data.shape, (2, 2))

  def test_passes_the_sample_index(self):
    seen = []

    def generator(key, *, sample_index):
      seen.append(sample_index)
      return (jax.random.normal(key, (2, 4)),), {}

    placed = mesh_lib.with_placed_inputs(generator, self.mesh, {0: ("x",)})
    placed(jax.random.key(0), sample_index=5)
    self.assertEqual(seen, [5])

  def test_rejects_an_unknown_input(self):
    with self.assertRaisesRegex(mesh_lib.MeshError, "does not return"):
      mesh_lib.place_inputs(self.mesh, {"missing": ("x",)}, [], {})

  def test_rejects_a_bool_input_index(self):
    with self.assertRaisesRegex(mesh_lib.MeshError, "True"):
      mesh_lib.place_inputs(
          self.mesh, {True: ("x",)}, [np.ones(2), np.ones(2)], {}
      )

  def test_eager_placement_compiles_once_per_sharding(self):
    real_jit = jax.jit
    with mock.patch.object(
        jax, "jit", autospec=True, side_effect=real_jit
    ) as jit:
      for _ in range(3):
        placed = mesh_lib.place(np.ones((4, 8), np.float32), self.mesh, ("x",))
    # 0 when an earlier test already placed an input on this sharding.
    self.assertLessEqual(jit.call_count, 1)
    self.assertEqual(placed.sharding.spec, jax.sharding.PartitionSpec("x"))

  def test_a_generator_with_a_positional_only_index_gets_no_index(self):
    def generator(key, sample_index=0, /):
      del sample_index  # Unused.
      return (jax.random.normal(key, (2, 4)),), {}

    placed = mesh_lib.with_placed_inputs(generator, self.mesh, {0: ("x",)})
    (value,), _ = placed(jax.random.key(0))
    self.assertLen(value.sharding.device_set, 8)
    # Typed as Any on purpose: the call breaks the wrapper's signature.
    call_with_index: Any = placed
    with self.assertRaises(TypeError):
      call_with_index(jax.random.key(0), sample_index=1)

  def test_a_callable_instance_and_a_partial_get_the_index(self):
    seen = []

    class Generator:

      def __call__(self, key, *, sample_index, scale):
        seen.append(sample_index)
        return (scale * jax.random.normal(key, (2, 4)),), {}

    generator = functools.partial(Generator(), scale=2.0)
    placed = mesh_lib.with_placed_inputs(generator, self.mesh, {0: ("x",)})
    placed(jax.random.key(0), sample_index=4)
    self.assertEqual(seen, [4])

  def test_rejects_auto_before_explicit_in_one_dimension(self):
    with self.assertRaisesRegex(mesh_lib.MeshError, "Explicit axes"):
      mesh_lib.place(np.ones((8, 2)), self.mesh, [("y", "x")])

  def test_rejects_multi_device_inputs_without_a_mesh(self):
    args, _ = mesh_lib.place_inputs(
        self.mesh, {0: ("x",)}, [np.ones((4, 2))], {}
    )
    with self.assertRaisesRegex(mesh_lib.MeshError, "declares no mesh"):
      mesh_lib.check_no_undeclared_multi_device_inputs(args, {})
    mesh_lib.check_no_undeclared_multi_device_inputs([np.ones(2)], {})

  def test_gathers_sharded_outputs_to_the_host(self):
    value = np.arange(32, dtype=np.float32).reshape(4, 8)
    args, _ = mesh_lib.place_inputs(self.mesh, {0: ("x", "y")}, [value], {})
    host = mesh_lib.gather_to_host({"out": args[0], "n": 1})
    np.testing.assert_array_equal(host["out"], value)
    self.assertEqual(host["n"], 1)

  def test_gathers_typed_keys_with_their_implementation(self):
    keys = jax.random.split(jax.random.key(3), 8)
    host = mesh_lib.gather_to_host(keys)
    self.assertIsInstance(host, compare_lib.HostKeys)
    self.assertEqual(host.dtype_name, str(keys.dtype))
    np.testing.assert_array_equal(host.data, jax.random.key_data(keys))

  def test_allgather_json_in_one_process(self):
    self.assertEqual(
        mesh_lib.process_allgather_json({"sha": "abc", "ok": True}),
        [{"ok": True, "sha": "abc"}],
    )


_INPUT_CODE = """
import jax


def get_input_generator():
  def generate(key):
    return (jax.random.normal(key, (16, 4)),), {}

  return generate
"""

_MESH_HOOKS = """

def get_mesh_axes():
  return {"x": 8}


def get_input_shardings():
  return {0: ("x", None)}
"""


def _namespace(code: str) -> dict[str, Any]:
  namespace: dict[str, Any] = {}
  exec(code, namespace)  # pylint: disable=exec-used
  return namespace


class ChildMeshTest(absltest.TestCase):
  """What a JAX child of the engine does with the declaration of a config."""

  def test_no_declaration_means_no_mesh(self):
    self.assertIsNone(mesh_lib.mesh_for_config(None, _namespace(_INPUT_CODE)))

  def test_the_hooks_give_a_mesh_over_every_device(self):
    mesh = mesh_lib.mesh_for_config(
        _spec(("x", 8, _UNSET, 0)), _namespace(_INPUT_CODE + _MESH_HOOKS)
    )
    self.assertIsNotNone(mesh)
    self.assertEqual(dict(mesh.shape), {"x": 8})

  def test_a_mesh_of_part_of_the_devices_is_a_user_error(self):
    with self.assertRaisesRegex(mesh_lib.MeshError, "exactly the devices"):
      mesh_lib.mesh_for_config(
          _spec(("x", 4, _UNSET, 0)), _namespace(_INPUT_CODE)
      )

  def test_hooks_without_the_proto_name_the_proto_field(self):
    code = _INPUT_CODE + _MESH_HOOKS.replace('"x": 8', '"x": 4')
    with self.assertRaisesRegex(mesh_lib.MeshError, "InputGenerationConfig"):
      mesh_lib.mesh_for_config(None, _namespace(code))

  def test_the_inputs_are_placed_on_the_mesh(self):
    namespace = _namespace(_INPUT_CODE + _MESH_HOOKS)
    mesh = mesh_lib.mesh_for_config(_spec(("x", 8, _UNSET, 0)), namespace)
    generator = mesh_lib.inputs_for_mesh(
        mesh, namespace, namespace["get_input_generator"]()
    )
    (placed,), _ = generator(jax.random.key(0))
    self.assertLen(placed.sharding.device_set, 8)

  def test_without_a_mesh_inputs_on_several_devices_are_rejected(self):
    mesh = mesh_lib.build_mesh(_declare(("x", 8, _UNSET, 0)))

    def generator(key):
      del key  # Unused.
      return mesh_lib.place_inputs(mesh, {0: ("x",)}, [np.ones(8)], {})

    checked = mesh_lib.inputs_for_mesh(None, {}, generator)
    with self.assertRaisesRegex(mesh_lib.MeshError, "declares no mesh"):
      checked(jax.random.key(0))

  def test_without_shardings_the_mesh_keeps_the_device_order(self):
    # A reversed link order stands in for the torus order of a TPU host,
    # which CPU devices do not have.
    with mock.patch.object(
        mesh_lib.mesh_utils,
        "create_device_mesh",
        autospec=True,
        return_value=np.asarray(jax.devices()[::-1], dtype=object),
    ):
      mesh = mesh_lib.mesh_for_config(
          _spec(("x", 8, _UNSET, 0)), _namespace(_INPUT_CODE)
      )
    self.assertIsNotNone(mesh)
    self.assertEqual(list(mesh.devices.flat), jax.devices())

  def test_inputs_on_a_mesh_with_other_axis_types_are_moved(self):
    mesh = mesh_lib.build_mesh(_declare(("x", 8, _EXPLICIT, 0)))
    own = jax.sharding.Mesh(
        mesh.devices, ("x",), axis_types=(jax.sharding.AxisType.Auto,)
    )
    value = np.arange(32, dtype=np.float32).reshape(8, 4)
    placed = jax.device_put(
        value,
        jax.sharding.NamedSharding(own, jax.sharding.PartitionSpec("x", None)),
    )
    (moved,), _ = mesh_lib.move_inputs_to_mesh([placed], {}, mesh)
    self.assertEqual(moved.sharding.mesh.axis_types, mesh.axis_types)
    np.testing.assert_array_equal(np.asarray(moved), value)

  def test_inputs_on_a_permuted_mesh_are_moved_to_the_item_mesh(self):
    mesh = mesh_lib.build_mesh(_declare(("x", 8, _AUTO, 0)))
    own = jax.sharding.Mesh(np.array(jax.devices()[::-1]), ("x",))
    value = np.arange(32, dtype=np.float32).reshape(8, 4)
    placed = jax.device_put(
        value,
        jax.sharding.NamedSharding(own, jax.sharding.PartitionSpec("x", None)),
    )
    (moved,), _ = mesh_lib.move_inputs_to_mesh([placed], {}, mesh)
    self.assertEqual(
        list(moved.sharding.mesh.devices.flat), list(mesh.devices.flat)
    )
    self.assertEqual(moved.sharding.spec, jax.sharding.PartitionSpec("x", None))
    np.testing.assert_array_equal(np.asarray(moved), value)

  def test_a_generator_with_hooks_may_use_its_own_mesh(self):
    # The item's mesh orders the devices otherwise than `jax.devices()`, as
    # the chip links do on a TPU host; the generator builds a mesh of its own
    # over `jax.devices()`, and the config also has the hooks.
    devices = jax.devices()
    item_mesh = jax.sharding.Mesh(
        np.array([devices[i] for i in (0, 1, 2, 3, 7, 6, 5, 4)]), ("x",)
    )
    code = _MESH_HOOKS + """
import jax
import numpy as np


def get_input_generator():
  def generate(key):
    own = jax.sharding.Mesh(np.array(jax.devices()), ("x",))
    value = jax.random.normal(key, (16, 4))
    return (
        jax.device_put(
            value,
            jax.sharding.NamedSharding(own, jax.sharding.PartitionSpec("x")),
        ),
    ), {}

  return generate
"""
    namespace = _namespace(code)
    with eval_jax_lib.mesh_context(item_mesh):
      generator = mesh_lib.inputs_for_mesh(
          item_mesh, namespace, namespace["get_input_generator"]()
      )
      (placed,), _ = generator(jax.random.key(0))
    self.assertEqual(
        list(placed.sharding.mesh.devices.flat), list(item_mesh.devices.flat)
    )
    np.testing.assert_array_equal(
        np.asarray(placed),
        np.asarray(jax.random.normal(jax.random.key(0), (16, 4))),
    )

  def test_the_device_order_mesh_follows_jax_devices(self):
    devices = jax.devices()
    item_mesh = jax.sharding.Mesh(np.array(devices[::-1]), ("x",))
    ordered = mesh_lib.device_order_mesh(item_mesh)
    self.assertIsNotNone(ordered)
    self.assertEqual(list(ordered.devices.flat), devices)
    self.assertIsNone(
        mesh_lib.device_order_mesh(jax.sharding.Mesh(np.array(devices), ("x",)))
    )

  def test_inputs_on_a_mesh_with_other_axes_are_rejected(self):
    mesh = mesh_lib.build_mesh(_declare(("x", 8, _AUTO, 0)))
    own = jax.sharding.Mesh(np.array(jax.devices()).reshape(2, 4), ("a", "b"))
    placed = jax.device_put(
        np.ones((8, 4)),
        jax.sharding.NamedSharding(own, jax.sharding.PartitionSpec("a", "b")),
    )
    with self.assertRaisesRegex(mesh_lib.MeshError, "cannot map"):
      mesh_lib.move_inputs_to_mesh([placed], {}, mesh)


class EngineOnMeshTest(absltest.TestCase):
  """`eval_jax_lib.run_role_block` with a mesh, on 8 CPU devices."""

  def _run(
      self, func, timing_mode: str, *, mesh_types=(_AUTO,), shardings=True
  ):
    hooks = _MESH_HOOKS if shardings else _MESH_HOOKS.split("def get_input")[0]
    namespace = _namespace(_INPUT_CODE + hooks)
    mesh = mesh_lib.mesh_for_config(
        _spec(*[("x", 8, axis_type, 0) for axis_type in mesh_types]),
        namespace,
    )
    mesh = _present_mesh(mesh)
    expected_types = {
        _AUTO: jax.sharding.AxisType.Auto,
        _EXPLICIT: jax.sharding.AxisType.Explicit,
    }
    # The hooks set no types, so the proto decides them.
    self.assertEqual(
        mesh.axis_types, tuple(expected_types[t] for t in mesh_types)
    )
    generator = mesh_lib.inputs_for_mesh(
        mesh, namespace, namespace["get_input_generator"]()
    )
    warmup_keys, actual_keys = eval_jax_lib.sample_keys(0, 1, 3)
    return eval_jax_lib.run_role_block(
        "custom",
        func,
        generator,
        warmup_keys,
        actual_keys,
        range(0, 3),
        config_name="default",
        trace_dir=os.path.join(self.create_tempdir().full_path, "trace"),
        timing_mode=timing_mode,
        nonce="feed42",
        fingerprint_seed=7,
        keep_output_positions=[0, 1, 2],
        mesh=mesh,
    )

  def test_both_modes_record_every_mesh_device(self):
    for timing_mode in ("window", "module"):
      with self.subTest(timing_mode=timing_mode):
        result = self._run(lambda x: x * 2.0, timing_mode)
        self.assertEqual(result["device_ids"], list(range(8)))
        self.assertEqual(result["mesh_device_count"], 8)

  def test_window_mode_fingerprints_sharded_outputs(self):
    for axis_type in (_AUTO, _EXPLICIT):
      with self.subTest(axis_type=axis_type):
        result = self._run(lambda x: x * 2.0, "window", mesh_types=(axis_type,))
        self.assertEqual(result["leaf_meta"], [("float32", 64, (16, 4))])
        for position, fingerprint in enumerate(result["fingerprints"]):
          [(_, output)] = result["kept_outputs"][position]
          expected = fingerprint_lib.to_host(
              fingerprint_lib.device_fingerprint([output], 7)
          )
          np.testing.assert_allclose(
              fingerprint["float"], expected["float"], rtol=1e-5
          )

  def test_the_kernel_sees_the_context_mesh(self):
    def kernel(x):
      return jax.shard_map(
          lambda block: block * 2.0,
          in_specs=jax.sharding.PartitionSpec("x", None),
          out_specs=jax.sharding.PartitionSpec("x", None),
      )(x)

    result = self._run(kernel, "window")
    self.assertEqual(result["device_ids"], list(range(8)))

  def test_a_kernel_off_the_mesh_fails(self):
    def on_one_device(x):
      del x  # Unused: the output does not depend on the mesh inputs.
      return jax.device_put(np.ones(4, np.float32), jax.devices()[0])

    # Manages its own jit boundary, so that JAX does not place the output.
    kernel: Any = on_one_device
    kernel.skip_jit = True
    with self.assertRaisesRegex(ValueError, "USER_ERROR: .* 1 devices"):
      self._run(kernel, "window")

  def test_the_separator_is_an_all_reduce_over_the_mesh(self):
    mesh = mesh_lib.build_mesh(_declare(("x", 8, _AUTO, 0)))
    separator = eval_jax_lib.make_separator("feed42", 0, mesh=mesh)
    token = jax.device_put(
        np.zeros(8, np.int32), eval_jax_lib.mesh_token_sharding(mesh)
    )
    hlo = separator.lower(token, None).compile().as_text()
    self.assertIn("all-reduce", hlo)
    self.assertIn(
        "jit_xloop_sep_feed42", separator.lower(token, None).as_text()
    )
    new_token, _ = separator(token, None)
    self.assertLen(new_token.sharding.device_set, 8)
    np.testing.assert_array_equal(np.asarray(new_token), np.zeros(8))

  def test_the_input_digest_does_not_depend_on_the_sharding(self):
    values = np.arange(16 * 64, dtype=np.float32).reshape(16, 64)
    expected = eval_jax_lib.inputs_digest([values], {}, seed=5)
    spec = jax.sharding.PartitionSpec
    for axis_type in (_AUTO, _EXPLICIT):
      mesh = mesh_lib.build_mesh(
          _declare(("a", 2, axis_type, 0), ("b", 4, axis_type, 0))
      )
      for partition in (
          spec("a", "b"),
          spec(None, "a"),
          spec(("a", "b"), None),
          spec(),
      ):
        with self.subTest(axis_type=axis_type, partition=str(partition)):
          leaf = jax.device_put(
              values, jax.sharding.NamedSharding(mesh, partition)
          )
          with eval_jax_lib.mesh_context(mesh):
            self.assertEqual(
                eval_jax_lib.inputs_digest([leaf], {}, seed=5), expected
            )
          self.assertEqual(
              eval_jax_lib.inputs_digest([leaf], {}, seed=5), expected
          )


class InitializeDistributedTest(absltest.TestCase):

  def test_does_nothing_without_a_coordinator(self):
    self.assertFalse(mesh_lib.initialize_distributed({}))

  def test_names_the_missing_variables(self):
    with self.assertRaisesRegex(
        mesh_lib.MeshError, multihost_lib.NUM_PROCESSES_ENV
    ):
      mesh_lib.initialize_distributed(
          {multihost_lib.COORDINATOR_ENV: "host0:9000"}
      )

  def test_rejects_a_variable_that_is_not_an_integer(self):
    with self.assertRaisesRegex(
        mesh_lib.MeshError, multihost_lib.PROCESS_ID_ENV
    ):
      mesh_lib.initialize_distributed({
          multihost_lib.COORDINATOR_ENV: "host0:9000",
          multihost_lib.NUM_PROCESSES_ENV: "2",
          multihost_lib.PROCESS_ID_ENV: "one",
      })

  def test_the_child_env_names_the_variables_it_reads(self):
    cluster = multihost_lib.Cluster(
        process_id=1, num_processes=2, coordinator_host="host0"
    )
    env = multihost_lib.jax_child_env(cluster, 9000, init_timeout_sec=30)
    self.assertEqual(
        env,
        {
            multihost_lib.COORDINATOR_ENV: "host0:9000",
            multihost_lib.PROCESS_ID_ENV: "1",
            multihost_lib.NUM_PROCESSES_ENV: "2",
            multihost_lib.INIT_TIMEOUT_ENV: "30",
        },
    )
    self.assertNotIn(multihost_lib.COORDINATOR_ENV, os.environ)


if __name__ == "__main__":
  absltest.main()
