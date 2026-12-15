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
"""Tests of pack_lib, the item builder behind `xloop pack`."""

import os
import pathlib

from absl.testing import absltest
from absl.testing import parameterized

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import input_utils
from xprof.xloop import pack_lib

_REFERENCE = "def get_model_identifier():\n  return lambda x: x * 2\n"
_CUSTOM = "def get_model_identifier():\n  return lambda x: x + x\n"
_INPUTS = (
    "import torch\n\n"
    "def get_input_generator():\n"
    "  def generate(seed):\n"
    "    return (torch.ones(4) * seed,), {}\n"
    "  return generate\n"
)


class PackTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    root = self.create_tempdir()
    self.reference = root.create_file("rmsnorm_ref.py", _REFERENCE).full_path
    self.custom = root.create_file("rmsnorm_pallas.py", _CUSTOM).full_path
    self.inputs = root.create_file("inputs.py", _INPUTS).full_path
    self.root = root.full_path

  def _pack(self, **overrides):
    arguments = dict(
        kernel_type=xloop_item_pb2.KernelType.TORCH,
        reference_path=self.reference,
        custom_path=self.custom,
        optimized_path="",
        inputs={"t4096_h8192": self.inputs},
        aux_dirs={},
        env={},
        atol=None,
        rtol=None,
    )
    arguments.update(overrides)
    return pack_lib.pack(**arguments)

  def test_torch_item_from_files(self):
    item = self._pack(atol=1e-2, rtol=2e-2)
    self.assertEqual(item.kernel_type, xloop_item_pb2.KernelType.TORCH)
    self.assertEqual(item.name, "rmsnorm_ref_vs_rmsnorm_pallas")
    self.assertEqual(item.reference_code, _REFERENCE)
    self.assertEqual(item.custom_code, _CUSTOM)
    self.assertEqual(item.optimized_code, "")
    config = item.input_generation_configs["t4096_h8192"]
    self.assertEqual(config.name, "t4096_h8192")
    self.assertEqual(config.input_generation_code, _INPUTS)
    self.assertAlmostEqual(config.atol, 1e-2)
    self.assertAlmostEqual(config.rtol, 2e-2)
    self.assertEmpty(item.execution_environments)
    self.assertEqual(input_utils.present_roles(item), ("reference", "custom"))

  def test_unset_tolerances_stay_unset(self):
    config = self._pack().input_generation_configs["t4096_h8192"]
    self.assertFalse(config.HasField("atol"))
    self.assertFalse(config.HasField("rtol"))
    self.assertEqual(input_utils.tolerances(config), (None, None))

  def test_jax_item(self):
    item = self._pack(kernel_type=xloop_item_pb2.KernelType.JAX)
    self.assertEqual(item.kernel_type, xloop_item_pb2.KernelType.JAX)

  def test_aux_dirs_become_modules_per_role(self):
    custom_dir = self.create_tempdir()
    custom_dir.create_file("pallas/__init__.py", "")
    custom_dir.create_file("pallas/rmsnorm.py", "KERNEL = 1\n")
    custom_dir.create_file("helpers.py", "X = 2\n")
    custom_dir.create_file("README.md", "not a module\n")
    custom_dir.create_file("__pycache__/helpers.cpython-312.py", "stale\n")
    inputs_dir = self.create_tempdir()
    inputs_dir.create_file("shapes.py", "SHAPE = (8, 16)\n")
    item = self._pack(
        aux_dirs={
            "custom": custom_dir.full_path,
            "inputs": inputs_dir.full_path,
        }
    )
    self.assertEqual(
        dict(item.custom_auxiliary_modules.modules),
        {
            "pallas.__init__": "",
            "pallas.rmsnorm": "KERNEL = 1\n",
            "helpers": "X = 2\n",
        },
    )
    self.assertEmpty(item.reference_auxiliary_modules.modules)
    self.assertEqual(
        dict(
            item.input_generation_configs[
                "t4096_h8192"
            ].auxiliary_modules.modules
        ),
        {"shapes": "SHAPE = (8, 16)\n"},
    )

  def test_env_goes_into_one_execution_environment(self):
    item = self._pack(env={"TPU_PREMAPPED_BUFFER_SIZE": "4294967296"})
    self.assertLen(item.execution_environments, 1)
    self.assertEqual(
        dict(item.execution_environments[0].env),
        {"TPU_PREMAPPED_BUFFER_SIZE": "4294967296"},
    )

  @parameterized.parameters(
      "TPU_VISIBLE_DEVICE_PATHS",
      "TORCHINDUCTOR_CACHE_DIR",
      "WORLD_SIZE",
      # Engine-owned in the worker, but not in the old pack list.
      "XLA_FLAGS",
      "LIBTPU_INIT_ARGS",
      "LD_PRELOAD",
      "XLOOP_ANYTHING",
      "MEGASCALE_COORDINATOR_ADDRESS",
  )
  def test_engine_owned_env_is_rejected(self, name):
    with self.assertRaisesRegex(ValueError, f"{name} is set by the engine"):
      self._pack(env={name: "x"})

  def test_bad_env_name_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "not a valid variable name"):
      self._pack(env={"A-B": "1"})

  def test_round_trips_through_every_item_format(self):
    item = self._pack(env={"FOO": "1"}, atol=1e-3)
    for extension in (".json", ".jsonl", ".txtpb", ".pb"):
      path = os.path.join(self.root, f"item{extension}")
      input_utils.save_output_items([item], path)
      [loaded] = input_utils.load_input_items(path)
      self.assertEqual(loaded, item, msg=extension)

  def test_unknown_aux_role_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "unknown role 'weights'"):
      self._pack(aux_dirs={"weights": self.root})

  def test_missing_reference_file_is_rejected(self):
    with self.assertRaisesRegex(FileNotFoundError, "reference code"):
      self._pack(reference_path=os.path.join(self.root, "missing.py"))

  def test_empty_source_is_rejected(self):
    empty = self.create_tempfile("empty.py", "\n").full_path
    with self.assertRaisesRegex(ValueError, "is empty"):
      self._pack(custom_path=empty)

  def test_needs_a_candidate(self):
    with self.assertRaisesRegex(ValueError, "custom or an optimized"):
      self._pack(custom_path="")

  def test_needs_a_config(self):
    with self.assertRaisesRegex(ValueError, "input-generation config"):
      self._pack(inputs={})

  def test_unknown_kernel_type_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "JAX or TORCH"):
      self._pack(kernel_type=xloop_item_pb2.KernelType.UNKNOWN_TYPE)

  def test_file_name_that_is_not_a_module_is_rejected(self):
    aux = self.create_tempdir()
    aux.create_file("my-kernel.py", "X = 1\n")
    with self.assertRaisesRegex(ValueError, "not a Python identifier"):
      pack_lib.read_aux_dir(aux.full_path)

  def test_missing_aux_dir_is_rejected(self):
    with self.assertRaises(FileNotFoundError):
      pack_lib.read_aux_dir(str(pathlib.Path(self.root, "missing")))

  def test_package_init_keeps_its_suffix(self):
    aux = self.create_tempdir()
    aux.create_file("pkg/__init__.py", "from pkg.sub import VALUE\n")
    aux.create_file("pkg/sub.py", "VALUE = 3\n")
    self.assertEqual(
        pack_lib.read_aux_dir(aux.full_path),
        {
            "pkg.__init__": "from pkg.sub import VALUE\n",
            "pkg.sub": "VALUE = 3\n",
        },
    )

  @parameterized.parameters("class.py", "for/mod.py", "pkg/import/mod.py")
  def test_keyword_module_part_is_rejected(self, file_name):
    aux = self.create_tempdir()
    aux.create_file(file_name, "X = 1\n")
    with self.assertRaisesRegex(ValueError, "keyword"):
      pack_lib.read_aux_dir(aux.full_path)

  def test_file_symlink_out_of_aux_dir_is_rejected(self):
    aux = self.create_tempdir()
    outside = self.create_tempfile("secret.py", "SECRET = 1\n")
    os.symlink(outside.full_path, os.path.join(aux.full_path, "secret.py"))
    with self.assertRaisesRegex(ValueError, "outside"):
      pack_lib.read_aux_dir(aux.full_path)

  def test_dir_symlink_out_of_aux_dir_is_rejected(self):
    aux = self.create_tempdir()
    outside = self.create_tempdir()
    outside.create_file("mod.py", "X = 1\n")
    os.symlink(outside.full_path, os.path.join(aux.full_path, "linked"))
    with self.assertRaisesRegex(ValueError, "outside"):
      pack_lib.read_aux_dir(aux.full_path)

  def test_file_symlink_inside_aux_dir_is_read(self):
    aux = self.create_tempdir()
    aux.create_file("real.py", "X = 1\n")
    os.symlink(
        os.path.join(aux.full_path, "real.py"),
        os.path.join(aux.full_path, "alias.py"),
    )
    self.assertEqual(
        pack_lib.read_aux_dir(aux.full_path),
        {"alias": "X = 1\n", "real": "X = 1\n"},
    )

  def _pack_custom(self, files, custom_source, **overrides):
    """Packs a candidate written next to `files`, with the setUp reference."""
    work = self.create_tempdir()
    for file_name, text in files.items():
      work.create_file(file_name, text)
    custom = work.create_file("cand.py", custom_source).full_path
    return self._pack(custom_path=custom, **overrides)

  def test_follows_imports_to_local_modules(self):
    files = {
        "helpers.py": "from pkg import deep\n",
        "pkg/__init__.py": "X = 1\n",
        "pkg/deep.py": (
            "import os\nfrom . import sibling\nfrom .sub import thing\n"
        ),
        "pkg/sibling.py": "S = 1\n",
        "pkg/sub/__init__.py": "thing = 2\n",
        "unused.py": "U = 1\n",
        # A local file with a standard library name is not packed.
        "json.py": "J = 1\n",
    }
    item = self._pack_custom(
        files, "import helpers\nimport json\nimport numpy\n"
    )
    self.assertEqual(
        dict(item.custom_auxiliary_modules.modules),
        {
            "helpers": files["helpers.py"],
            "pkg.__init__": files["pkg/__init__.py"],
            "pkg.deep": files["pkg/deep.py"],
            "pkg.sibling": files["pkg/sibling.py"],
            "pkg.sub.__init__": files["pkg/sub/__init__.py"],
        },
    )
    self.assertEmpty(item.reference_auxiliary_modules.modules)

  def test_symbol_import_packs_its_module(self):
    item = self._pack_custom(
        {"helpers.py": "def f():\n  return 1\n"}, "from helpers import f\n"
    )
    self.assertEqual(list(item.custom_auxiliary_modules.modules), ["helpers"])

  def test_follows_imports_deeper_than_ten_levels(self):
    files = {f"m{i}.py": f"import m{i + 1}\n" for i in range(15)}
    files["m15.py"] = "LAST = 1\n"
    item = self._pack_custom(files, "import m0\n")
    self.assertLen(item.custom_auxiliary_modules.modules, 16)

  def test_import_depth_limit(self):
    root = self.create_tempdir()
    for i in range(4):
      root.create_file(f"m{i}.py", f"import m{i + 1}\n")
    with self.assertLogs(level="WARNING") as logs:
      found = pack_lib.follow_imports(
          {None: "import m0\n"}, [root.full_path], max_depth=2
      )
    self.assertEqual(sorted(found), ["m0", "m1"])
    self.assertIn("depth limit", logs.output[0])

  def test_cyclic_imports_end(self):
    item = self._pack_custom(
        {"a.py": "import b\n", "b.py": "import a\n"}, "import a\n"
    )
    self.assertEqual(sorted(item.custom_auxiliary_modules.modules), ["a", "b"])

  def test_follow_false_packs_no_imports(self):
    item = self._pack_custom(
        {"helpers.py": "X = 1\n"}, "import helpers\n", follow=False
    )
    self.assertEmpty(item.custom_auxiliary_modules.modules)

  def test_relative_import_in_role_source_is_not_followed(self):
    item = self._pack_custom(
        {"helpers.py": "X = 1\n"}, "from . import helpers\n"
    )
    self.assertEmpty(item.custom_auxiliary_modules.modules)

  def test_aux_dir_wins_over_source_dir(self):
    aux = self.create_tempdir()
    aux.create_file("helpers.py", "FROM_AUX = 1\n")
    aux.create_file("kernel.py", "import shared\n")
    item = self._pack_custom(
        {"helpers.py": "FROM_SOURCE_DIR = 1\n", "shared.py": "S = 1\n"},
        "import helpers\n",
        aux_dirs={"custom": aux.full_path},
    )
    self.assertEqual(
        dict(item.custom_auxiliary_modules.modules),
        {
            "helpers": "FROM_AUX = 1\n",
            "kernel": "import shared\n",
            # Imported by an auxiliary module, found in the source dir.
            "shared": "S = 1\n",
        },
    )

  def test_module_file_wins_over_namespace_dir(self):
    aux = self.create_tempdir()
    aux.create_file("utils/notes.txt", "not a module\n")
    item = self._pack_custom(
        {"utils.py": "U = 1\n"},
        "import utils\n",
        aux_dirs={"custom": aux.full_path},
    )
    self.assertEqual(
        dict(item.custom_auxiliary_modules.modules), {"utils": "U = 1\n"}
    )

  def test_unparsable_source_still_packs(self):
    item = self._pack_custom({"helpers.py": "X = 1\n"}, "def broken(:\n")
    self.assertEqual(item.custom_code, "def broken(:\n")
    self.assertEmpty(item.custom_auxiliary_modules.modules)

  def test_followed_symlink_out_of_source_dir_is_rejected(self):
    outside = self.create_tempfile("helpers.py", "X = 1\n")
    work = self.create_tempdir()
    os.symlink(outside.full_path, os.path.join(work.full_path, "helpers.py"))
    custom = work.create_file("cand.py", "import helpers\n").full_path
    with self.assertRaisesRegex(ValueError, "outside"):
      self._pack(custom_path=custom)

  def test_input_imports_are_followed(self):
    work = self.create_tempdir()
    work.create_file("shapes.py", "SHAPE = (8, 16)\n")
    inputs = work.create_file("inputs.py", "import shapes\n" + _INPUTS)
    item = self._pack(inputs={"t": inputs.full_path})
    self.assertEqual(
        dict(item.input_generation_configs["t"].auxiliary_modules.modules),
        {"shapes": "SHAPE = (8, 16)\n"},
    )

  def test_mesh_is_read_from_input_code(self):
    inputs = self.create_tempfile(
        "mesh_inputs.py",
        "import jax\n"
        "ROWS = 4\n"
        "def get_mesh_axes():\n"
        "  return {'x': 2, 'y': ROWS}\n"
        "def get_mesh_axis_types():\n"
        "  return (jax.sharding.AxisType.Auto,\n"
        "          jax.sharding.AxisType.Explicit)\n"
        + _INPUTS,
    )
    config = self._pack(
        inputs={"t": inputs.full_path}
    ).input_generation_configs["t"]
    self.assertEqual(
        [(axis.name, axis.size, axis.type) for axis in config.mesh.axes],
        [
            ("x", 2, xloop_item_pb2.MeshAxis.TYPE_AUTO),
            ("y", 4, xloop_item_pb2.MeshAxis.TYPE_EXPLICIT),
        ],
    )

  def test_mesh_axis_types_default_to_explicit(self):
    mesh = pack_lib.read_mesh("def get_mesh_axes():\n  return {'x': 8}\n")
    self.assertEqual(
        [(axis.name, axis.size, axis.type) for axis in mesh.axes],
        [("x", 8, xloop_item_pb2.MeshAxis.TYPE_EXPLICIT)],
    )

  def test_no_mesh_hooks_leave_mesh_unset(self):
    config = self._pack().input_generation_configs["t4096_h8192"]
    self.assertFalse(config.HasField("mesh"))

  @parameterized.named_parameters(
      (
          "dynamic_size",
          (
              "import jax\n"
              "def get_mesh_axes():\n"
              "  return {'x': jax.device_count()}\n"
          ),
          "not a literal",
      ),
      (
          "types_without_axes",
          "def get_mesh_axis_types():\n  return ()\n",
          "but not get_mesh_axes",
      ),
      (
          "type_count",
          (
              "from jax.sharding import AxisType\n"
              "def get_mesh_axes():\n  return {'x': 2, 'y': 2}\n"
              "def get_mesh_axis_types():\n  return (AxisType.Auto,)\n"
          ),
          "one type per axis",
      ),
      (
          "zero_size",
          "def get_mesh_axes():\n  return {'x': 0}\n",
          "positive integers",
      ),
      (
          "parameters",
          "def get_mesh_axes(n):\n  return {'x': n}\n",
          "no parameters",
      ),
  )
  def test_malformed_mesh_is_rejected(self, code, message):
    inputs = self.create_tempfile("bad_mesh.py", code + _INPUTS)
    with self.assertRaisesRegex(ValueError, f"malformed mesh.*{message}"):
      self._pack(inputs={"t": inputs.full_path})

  def test_xla_flags_and_env_share_one_environment(self):
    item = self._pack(
        env={"FOO": "1"}, xla_flags=["--xla_tpu_a=true", "--xla_tpu_b"]
    )
    self.assertLen(item.execution_environments, 1)
    environment = item.execution_environments[0]
    self.assertEqual(dict(environment.env), {"FOO": "1"})
    self.assertEqual(
        list(environment.xla_flags), ["--xla_tpu_a=true", "--xla_tpu_b"]
    )

  def test_xla_flags_alone_make_an_environment(self):
    item = self._pack(xla_flags=["--xla_tpu_a=1"])
    self.assertEqual(
        list(item.execution_environments[0].xla_flags), ["--xla_tpu_a=1"]
    )
    self.assertEmpty(item.execution_environments[0].env)

  @parameterized.parameters("xla_tpu_a=1", "--xla_tpu_a=1 --b=2", "--", "-a")
  def test_bad_xla_flag_is_rejected(self, flag):
    with self.assertRaisesRegex(ValueError, "xla_flags"):
      self._pack(xla_flags=[flag])

  def test_input_options(self):
    item = self._pack(
        donate_argnames=["x", "cache"],
        input_layout=xloop_item_pb2.INPUT_LAYOUT_AUTO,
    )
    self.assertEqual(list(item.input_options.donate_argnames), ["x", "cache"])
    self.assertEqual(
        item.input_options.layout, xloop_item_pb2.INPUT_LAYOUT_AUTO
    )

  @parameterized.parameters((["1x"],), (["a", "a"],), (["class"],))
  def test_bad_donate_argnames_are_rejected(self, names):
    with self.assertRaisesRegex(ValueError, "donate_argnames"):
      self._pack(donate_argnames=names)

  def test_bad_input_layout_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "InputLayout"):
      self._pack(input_layout=7)  # pyrefly: ignore[bad-argument-type]

  def test_torch_options(self):
    item = self._pack(
        torch_compile_mode="eager",
        torch_fullgraph=True,
        min_torch_tpu_version="0.3.0",
        weight_transfer="same_seed",
    )
    self.assertEqual(
        item.torch_options,
        xloop_item_pb2.TorchOptions(
            compile_mode=xloop_item_pb2.TorchOptions.COMPILE_MODE_EAGER,
            fullgraph=True,
            min_torch_tpu_version="0.3.0",
            weight_transfer=xloop_item_pb2.TorchOptions.WEIGHT_TRANSFER_SAME_SEED,
        ),
    )

  def test_torch_options_leave_unset_fields_unset(self):
    item = self._pack(torch_fullgraph=False)
    self.assertTrue(item.torch_options.HasField("fullgraph"))
    self.assertFalse(item.torch_options.fullgraph)
    self.assertFalse(item.torch_options.HasField("compile_mode"))
    self.assertFalse(item.torch_options.HasField("weight_transfer"))

  @parameterized.parameters(
      ("compiled", xloop_item_pb2.TorchOptions.COMPILE_MODE_COMPILED),
      ("eager", xloop_item_pb2.TorchOptions.COMPILE_MODE_EAGER),
  )
  def test_torch_compile_mode_names_map_to_enums(self, name, value):
    item = self._pack(torch_compile_mode=name)
    self.assertEqual(item.torch_options.compile_mode, value)

  @parameterized.parameters(
      ("strict_load", xloop_item_pb2.TorchOptions.WEIGHT_TRANSFER_STRICT_LOAD),
      (
          "transform_state",
          xloop_item_pb2.TorchOptions.WEIGHT_TRANSFER_TRANSFORM_STATE,
      ),
      ("same_seed", xloop_item_pb2.TorchOptions.WEIGHT_TRANSFER_SAME_SEED),
  )
  def test_weight_transfer_names_map_to_enums(self, name, value):
    item = self._pack(weight_transfer=name)
    self.assertEqual(item.torch_options.weight_transfer, value)

  def test_torch_options_need_a_torch_item(self):
    with self.assertRaisesRegex(ValueError, "only to TORCH items"):
      self._pack(
          kernel_type=xloop_item_pb2.KernelType.JAX, torch_fullgraph=True
      )

  @parameterized.parameters(
      ({"torch_compile_mode": "jit"}, "compile_mode"),
      ({"weight_transfer": "copy"}, "weight_transfer"),
      ({"min_torch_tpu_version": "latest"}, "min_torch_tpu_version"),
  )
  def test_bad_torch_option_is_rejected(self, overrides, message):
    with self.assertRaisesRegex(ValueError, message):
      self._pack(**overrides)

  def test_default_options_stay_unset(self):
    item = self._pack()
    self.assertFalse(item.HasField("input_options"))
    self.assertFalse(item.HasField("torch_options"))

  def test_per_config_tolerances(self):
    item = self._pack(
        inputs={"a": self.inputs, "b": self.inputs},
        atol=1e-2,
        config_atol={"b": 0.5},
        config_rtol={"a": 0.25},
    )
    config_a = item.input_generation_configs["a"]
    config_b = item.input_generation_configs["b"]
    self.assertAlmostEqual(config_a.atol, 1e-2)
    self.assertEqual(config_b.atol, 0.5)
    self.assertEqual(config_a.rtol, 0.25)
    self.assertFalse(config_b.HasField("rtol"))

  def test_per_config_tolerance_of_unknown_config_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "no config named 'other'"):
      self._pack(config_rtol={"other": 0.1})

  @parameterized.product(
      field=("atol", "rtol"),
      value=(
          float("nan"),
          float("inf"),
          float("-inf"),
          -1e-3,
          1e39,
          True,
      ),
  )
  def test_bad_tolerance_is_rejected(self, field, value):
    with self.assertRaisesRegex(ValueError, "finite, non-negative"):
      self._pack(**{field: value})
    with self.assertRaisesRegex(ValueError, "finite, non-negative"):
      self._pack(**{f"config_{field}": {"t4096_h8192": value}})

  def test_zero_tolerance_is_kept(self):
    config = self._pack(atol=0.0).input_generation_configs["t4096_h8192"]
    self.assertTrue(config.HasField("atol"))
    self.assertEqual(config.atol, 0.0)

  def test_name_uses_the_optimized_module(self):
    optimized = self.create_tempfile("rmsnorm_opt.py", _CUSTOM).full_path
    self.assertEqual(
        self._pack(custom_path="", optimized_path=optimized).name,
        "rmsnorm_ref_vs_rmsnorm_opt",
    )
    self.assertEqual(
        self._pack(optimized_path=optimized).name,
        "rmsnorm_ref_vs_rmsnorm_pallas_vs_rmsnorm_opt",
    )


if __name__ == "__main__":
  absltest.main()
