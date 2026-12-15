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
import os
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized

from xprof.xloop import dump_lib

_TEST_BOOL = flags.DEFINE_bool(
    "xloop_dump_lib_test_bool", False, "Set by apply_in_process_flags tests."
)
_TEST_INT = flags.DEFINE_integer(
    "xloop_dump_lib_test_int", 1, "Set by apply_in_process_flags tests."
)


class FlagEnvTest(parameterized.TestCase):

  def test_nothing_requested_sets_nothing(self):
    self.assertEqual(dump_lib.flag_env("", False, {}), {})

  def test_dump_dir_sets_one_directory_per_layer(self):
    env = dump_lib.flag_env("/tmp/d", False, {})
    self.assertEqual(env["XLA_FLAGS"], "--xla_dump_to=/tmp/d/hlo")
    self.assertEqual(
        env["LIBTPU_INIT_ARGS"],
        "--xla_jf_dump_to=/tmp/d/llo --xla_mosaic_dump_to=/tmp/d/mosaic",
    )

  def test_relative_dump_dir_becomes_absolute(self):
    env = dump_lib.flag_env("rel", False, {})
    self.assertEqual(
        env["XLA_FLAGS"],
        f"--xla_dump_to={os.path.join(os.getcwd(), 'rel', 'hlo')}",
    )

  def test_llo_debug_info_goes_to_the_runtime_only(self):
    env = dump_lib.flag_env("", True, {})
    self.assertEqual(
        env, {"LIBTPU_INIT_ARGS": " ".join(dump_lib.LLO_DEBUG_INFO_FLAGS)}
    )

  def test_llo_debug_info_tracks_bundle_dependency_indices(self):
    env = dump_lib.flag_env("", True, {})
    self.assertIn(
        "--xla_jf_track_bundle_dependency_indices=true",
        env["LIBTPU_INIT_ARGS"].split(),
    )
    self.assertIn(
        "--xla_xprof_register_llo_debug_info=true",
        env["LIBTPU_INIT_ARGS"].split(),
    )

  def test_exported_flags_are_kept(self):
    base = {"XLA_FLAGS": "--xla_a=1", "LIBTPU_INIT_ARGS": "--xla_b"}
    env = dump_lib.flag_env("/d", True, base)
    self.assertTrue(env["XLA_FLAGS"].startswith("--xla_a=1 --xla_dump_to="))
    self.assertTrue(env["LIBTPU_INIT_ARGS"].startswith("--xla_b --xla_jf_"))
    self.assertTrue(
        env["LIBTPU_INIT_ARGS"].endswith(dump_lib.LLO_DEBUG_INFO_FLAG)
    )

  def test_a_flag_already_present_is_not_repeated(self):
    base = {"LIBTPU_INIT_ARGS": dump_lib.LLO_DEBUG_INFO_FLAG}
    env = dump_lib.flag_env("", True, base)
    self.assertEqual(
        env["LIBTPU_INIT_ARGS"],
        f"{dump_lib.LLO_DEBUG_INFO_FLAG}"
        f" {dump_lib.TRACK_BUNDLE_DEPENDENCY_INDICES_FLAG}",
    )
    base = {"LIBTPU_INIT_ARGS": " ".join(dump_lib.LLO_DEBUG_INFO_FLAGS)}
    self.assertEqual(dump_lib.flag_env("", True, base), {})

  def test_a_flag_with_an_equal_value_in_another_spelling_is_kept(self):
    base = {
        "LIBTPU_INIT_ARGS": (
            "--xla_xprof_register_llo_debug_info=True"
            ' --xla_jf_track_bundle_dependency_indices="true"'
        )
    }
    self.assertEqual(dump_lib.flag_env("", True, base), {})

  def test_a_flag_with_another_value_is_replaced_and_logged(self):
    base = {
        "LIBTPU_INIT_ARGS": (
            "--xla_b --xla_xprof_register_llo_debug_info=false --xla_c=1"
        )
    }
    with self.assertLogs(level="WARNING") as logs:
      env = dump_lib.flag_env("", True, base)
    self.assertEqual(
        env["LIBTPU_INIT_ARGS"],
        "--xla_b --xla_xprof_register_llo_debug_info=true --xla_c=1"
        " --xla_jf_track_bundle_dependency_indices=true",
    )
    self.assertIn("register_llo_debug_info=false", logs.output[0])

  def test_a_space_separated_flag_is_recognized(self):
    options = dump_lib.DumpOptions(layers={"hlo"})
    same = {"XLA_FLAGS": "--xla_dump_to /d/hlo --xla_a=1"}
    self.assertEqual(dump_lib.flag_env("/d", False, same, options=options), {})
    other = {"XLA_FLAGS": "--xla_dump_to /old --xla_a=1"}
    with self.assertLogs(level="WARNING"):
      env = dump_lib.flag_env("/d", False, other, options=options)
    self.assertEqual(env, {"XLA_FLAGS": "--xla_dump_to=/d/hlo --xla_a=1"})

  def test_whitespace_alone_is_not_a_change(self):
    options = dump_lib.DumpOptions(layers={"hlo"})
    base = {"XLA_FLAGS": "  --xla_dump_to=/d/hlo  "}
    self.assertEqual(dump_lib.flag_env("/d", False, base, options=options), {})

  def test_duplicate_conflicting_flags_collapse_to_the_engine_value(self):
    base = {"XLA_FLAGS": "--xla_dump_to=/a --xla_x=1 --xla_dump_to=/b"}
    with self.assertLogs(level="WARNING"):
      env = dump_lib.flag_env(
          "/d", False, base, options=dump_lib.DumpOptions(layers={"hlo"})
      )
    self.assertEqual(env, {"XLA_FLAGS": "--xla_dump_to=/d/hlo --xla_x=1"})

  def test_a_quoted_value_with_spaces_stays_one_flag(self):
    base = {"XLA_FLAGS": '--xla_a="x y" --xla_b=2'}
    env = dump_lib.flag_env(
        "/d", False, base, options=dump_lib.DumpOptions(layers={"hlo"})
    )
    self.assertEqual(
        env, {"XLA_FLAGS": '--xla_a="x y" --xla_b=2 --xla_dump_to=/d/hlo'}
    )

  @parameterized.parameters("/tmp/my dumps", "/tmp/tab\tdir", "/tmp/nl\ndir")
  def test_a_dump_dir_with_whitespace_is_rejected(self, dump_dir):
    with self.assertRaisesRegex(ValueError, "whitespace"):
      dump_lib.flag_env(dump_dir, False, {})

  def test_llo_analysis_turns_on_the_full_flag_set(self):
    env = dump_lib.flag_env("", False, {}, llo_analysis=True)
    self.assertEqual(env["XLA_FLAGS"], "--xla_dump_hlo_as_proto=true")
    self.assertCountEqual(
        env["LIBTPU_INIT_ARGS"].split(),
        [
            "--xla_tpu_enable_llo_profiling=true",
            "--xla_tpu_emit_tracing_vwaits=true",
            "--xla_xprof_enable_custom_call_tracing=true",
            "--xla_jf_debug_level=2",
            "--xla_xprof_register_llo_debug_info=true",
            "--xla_jf_track_bundle_dependency_indices=true",
        ],
    )

  def test_llo_analysis_does_not_repeat_hlo_as_proto(self):
    env = dump_lib.flag_env(
        "/d",
        True,
        {},
        options=dump_lib.DumpOptions(layers={"hlo"}, hlo_as_proto=True),
        llo_analysis=True,
    )
    self.assertEqual(
        env["XLA_FLAGS"], "--xla_dump_to=/d/hlo --xla_dump_hlo_as_proto=true"
    )
    self.assertLen(env["LIBTPU_INIT_ARGS"].split(), 6)

  def test_dump_options_select_layers_and_filters(self):
    options = dump_lib.DumpOptions(
        layers=frozenset({"llo"}),
        llo_use_subdirectories=True,
        llo_filter="jit_kernel",
        llo_pass_label_regex="final",
        llo_only_matching_hlo="fusion",
        llo_category_filter="bundles,schedule",
        hlo_as_text=True,
    )
    env = dump_lib.flag_env("/d", False, {}, options=options)
    self.assertNotIn("XLA_FLAGS", env)
    self.assertEqual(
        env["LIBTPU_INIT_ARGS"].split(),
        [
            "--xla_jf_dump_to=/d/llo",
            "--xla_jf_dump_use_subdirectories=true",
            "--xla_jf_dump_to_filter=jit_kernel",
            "--xla_jf_dump_llo_pass_label_regex=final",
            "--xla_jf_dump_only_matching_hlo=fusion",
            "--xla_jf_dump_category_filter=bundles,schedule",
        ],
    )

  def test_dump_options_hlo_and_mosaic(self):
    options = dump_lib.DumpOptions(
        layers={"hlo", "mosaic"},
        hlo_as_text=True,
        hlo_as_proto=True,
        hlo_pass_re="spmd.*",
        mosaic_debug_info=True,
    )
    env = dump_lib.flag_env("/d", False, {}, options=options)
    self.assertEqual(
        env["XLA_FLAGS"].split(),
        [
            "--xla_dump_to=/d/hlo",
            "--xla_dump_hlo_as_text=true",
            "--xla_dump_hlo_as_proto=true",
            "--xla_dump_hlo_pass_re=spmd.*",
        ],
    )
    self.assertEqual(
        env["LIBTPU_INIT_ARGS"].split(),
        [
            "--xla_mosaic_dump_to=/d/mosaic",
            "--xla_mosaic_enable_dump_debug_info=true",
            "--xla_mosaic_enable_llo_source_annotations=true",
        ],
    )

  def test_dump_options_without_a_dump_dir_set_nothing(self):
    options = dump_lib.DumpOptions(hlo_as_text=True, mosaic_debug_info=True)
    self.assertEqual(dump_lib.flag_env("", False, {}, options=options), {})

  def test_dump_options_reject_unknown_layers_and_whitespace(self):
    with self.assertRaisesRegex(ValueError, "unknown dump layers"):
      dump_lib.DumpOptions(layers={"hlo", "ptx"})
    with self.assertRaisesRegex(ValueError, "llo_filter holds whitespace"):
      dump_lib.DumpOptions(llo_filter="a b")


class TaskDumpDirTest(absltest.TestCase):

  def test_mirrors_the_task_path(self):
    self.assertEqual(
        dump_lib.task_dump_dir("/dump", "/out", "/out/item/cfg"),
        "/dump/item/cfg",
    )

  def test_empty_root_means_no_dumps(self):
    self.assertEqual(dump_lib.task_dump_dir("", "/out", "/out/item"), "")

  def test_task_outside_the_run_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "is not under"):
      dump_lib.task_dump_dir("/dump", "/out", "/elsewhere/item")

  def test_a_symlink_out_of_the_run_is_rejected(self):
    output_root = self.create_tempdir().full_path
    outside = self.create_tempdir().full_path
    os.symlink(outside, os.path.join(output_root, "link"))
    with self.assertRaisesRegex(ValueError, "is not under"):
      dump_lib.task_dump_dir(
          "/dump", output_root, os.path.join(output_root, "link", "item")
      )

  def test_the_run_root_itself_maps_to_the_dump_root(self):
    self.assertEqual(dump_lib.task_dump_dir("/dump", "/out", "/out"), "/dump")
    self.assertEqual(dump_lib.task_dump_dir("/dump/", "/out", "/out/"), "/dump")


class BlockDumpDirTest(parameterized.TestCase):

  def test_each_role_block_and_rank_gets_its_own_directory(self):
    dirs = []
    for role in ("reference", "custom"):
      for block in (0, 1):
        for rank in (None, 0, 1):
          dirs.append(dump_lib.block_dump_dir("/dump/item", role, block, rank))
    self.assertLen(set(dirs), len(dirs))
    self.assertNotIn(dump_lib.inputs_dump_dir("/dump/item"), dirs)

  def test_names(self):
    self.assertEqual(
        dump_lib.block_dump_dir("/dump/item", "custom", 2),
        "/dump/item/custom_b2",
    )
    self.assertEqual(
        dump_lib.block_dump_dir("/dump/item", "custom", 2, rank=3),
        "/dump/item/custom_b2_r3",
    )
    self.assertEqual(
        dump_lib.inputs_dump_dir("/dump/item"), "/dump/item/inputs"
    )
    self.assertEqual(dump_lib.INPUTS_ROLE, "inputs")

  def test_no_task_dump_dir_means_no_dumps(self):
    self.assertEqual(dump_lib.block_dump_dir("", "custom", 0), "")
    self.assertEqual(dump_lib.inputs_dump_dir(""), "")

  @parameterized.parameters(
      "", ".", "..", "../x", "a/b", ".hidden", "-x", "_x", "a b", "a\\b"
  )
  def test_unsafe_roles_are_rejected(self, role):
    with self.assertRaisesRegex(ValueError, "not a safe directory name"):
      dump_lib.block_dump_dir("/dump/item", role, 0)

  @parameterized.parameters((-1, None), (0, -1), (True, None), (0, False))
  def test_bad_block_or_rank_is_rejected(self, block, rank):
    with self.assertRaisesRegex(ValueError, "non-negative integer"):
      dump_lib.block_dump_dir("/dump/item", "custom", block, rank)


class ApplyInProcessFlagsTest(absltest.TestCase):

  @flagsaver.flagsaver
  def test_sets_only_the_flags_this_process_defines(self):
    applied = dump_lib.apply_in_process_flags([
        "--xloop_dump_lib_test_bool",
        "--xloop_dump_lib_test_int=5",
        "--xla_not_defined_here=true",
    ])
    self.assertEqual(
        applied, ["--xloop_dump_lib_test_bool", "--xloop_dump_lib_test_int=5"]
    )
    self.assertTrue(_TEST_BOOL.value)
    self.assertEqual(_TEST_INT.value, 5)

  @flagsaver.flagsaver
  def test_a_bad_value_is_skipped(self):
    with self.assertLogs(level="WARNING"):
      applied = dump_lib.apply_in_process_flags(
          ["--xloop_dump_lib_test_int=many"]
      )
    self.assertEqual(applied, [])
    self.assertEqual(_TEST_INT.value, 1)

  def test_without_absl_nothing_is_set(self):
    with mock.patch.object(
        dump_lib.importlib, "import_module", side_effect=ImportError
    ):
      self.assertEqual(
          dump_lib.apply_in_process_flags(["--xloop_dump_lib_test_bool"]), []
      )
    self.assertFalse(_TEST_BOOL.value)


class AppliedTest(absltest.TestCase):

  def test_restores_the_environment(self):
    environ = {"XLA_FLAGS": "--xla_a=1"}
    with dump_lib.applied(environ, "/d", True) as changes:
      self.assertIn("--xla_dump_to=/d/hlo", environ["XLA_FLAGS"])
      self.assertIn("LIBTPU_INIT_ARGS", environ)
      self.assertEqual(set(changes), {"XLA_FLAGS", "LIBTPU_INIT_ARGS"})
    self.assertEqual(environ, {"XLA_FLAGS": "--xla_a=1"})

  def test_passes_the_options_through(self):
    environ: dict[str, str] = {}
    options = dump_lib.DumpOptions(layers={"llo"})
    with dump_lib.applied(
        environ, "/d", False, options=options, llo_analysis=True
    ):
      self.assertIn("--xla_jf_dump_to=/d/llo", environ["LIBTPU_INIT_ARGS"])
      self.assertNotIn("--xla_dump_to=", environ["XLA_FLAGS"])
      self.assertIn(
          "--xla_tpu_enable_llo_profiling=true", environ["LIBTPU_INIT_ARGS"]
      )
    self.assertEqual(environ, {})


if __name__ == "__main__":
  absltest.main()
