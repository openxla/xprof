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
import functools
import os
import sys
from typing import Any
from unittest import mock

from absl.testing import absltest

from xprof.xloop import harness_utils


def _double(x):
  return x * 2


def _with_config_name(scale, x, config_name="default"):
  del config_name  # Accepted, not used.
  return x * scale


class _Forwarding:
  """A stand-in for a module whose real signature is on `forward`."""

  def forward(self, x, config_name="default"):
    del config_name  # Accepted, not used.
    return x

  def __call__(self, *args, **kwargs):
    return self.forward(*args, **kwargs)


def _forward_of(target: Any) -> Any:
  """Returns the `forward` of a `_Forwarding`, or None."""
  return target.forward if isinstance(target, _Forwarding) else None


class ImportTest(absltest.TestCase):

  def test_import_loads_no_ml_framework(self):
    self.assertEqual(
        [name for name in ("jax", "torch") if name in sys.modules], []
    )


class BlockOrderTest(absltest.TestCase):

  def test_one_role_runs_its_blocks_in_order(self):
    self.assertEqual(
        harness_utils.block_order(["reference"], 2),
        [("reference", 0), ("reference", 1)],
    )

  def test_two_roles_run_a_b_b_a(self):
    self.assertEqual(
        harness_utils.block_order(["reference", "custom"], 2),
        [("reference", 0), ("custom", 0), ("custom", 1), ("reference", 1)],
    )

  def test_three_roles_run_a_b_c_c_b_a(self):
    self.assertEqual(
        [role for role, _ in harness_utils.block_order(["a", "b", "c"], 2)],
        ["a", "b", "c", "c", "b", "a"],
    )

  def test_more_blocks_keep_alternating(self):
    self.assertEqual(
        [role for role, _ in harness_utils.block_order(["a", "b"], 3)],
        ["a", "b", "b", "a", "a", "b"],
    )

  def test_the_blocks_of_a_role_are_in_increasing_order(self):
    order = harness_utils.block_order(["a", "b", "c"], 4)
    for role in ("a", "b", "c"):
      self.assertEqual(
          [block for name, block in order if name == role], [0, 1, 2, 3]
      )

  def test_the_default_is_two_blocks(self):
    self.assertEqual(harness_utils.block_order(["a"]), [("a", 0), ("a", 1)])


class SampleBlocksTest(absltest.TestCase):

  def test_splits_into_contiguous_blocks_of_near_equal_size(self):
    self.assertEqual(
        harness_utils.sample_blocks(5, 2), [range(0, 2), range(2, 5)]
    )
    self.assertEqual(
        harness_utils.sample_blocks(50, 2), [range(0, 25), range(25, 50)]
    )

  def test_never_makes_more_blocks_than_samples(self):
    self.assertEqual(harness_utils.sample_blocks(1, 2), [range(0, 1)])

  def test_always_makes_one_block(self):
    self.assertEqual(harness_utils.sample_blocks(0, 2), [range(0, 0)])
    self.assertEqual(harness_utils.sample_blocks(3, 0), [range(0, 3)])


class BlockTraceDirTest(absltest.TestCase):

  def test_block_zero_uses_the_role_directory(self):
    self.assertEqual(
        harness_utils.block_trace_dir("/task", "custom", 0),
        os.path.join("/task", "custom_profile"),
    )

  def test_later_blocks_use_siblings(self):
    self.assertEqual(
        harness_utils.block_trace_dir("/task", "custom", 2),
        os.path.join("/task", "custom_profile_block2"),
    )


class TraceFilesTest(absltest.TestCase):

  def test_finds_only_trace_files_at_any_depth(self):
    root = self.create_tempdir()
    nested = root.create_file("plugins/profile/run/host.xplane.pb")
    root.create_file("plugins/profile/run/host.trace.json.gz")
    top = root.create_file("other.xplane.pb")
    self.assertEqual(
        harness_utils.trace_files(root.full_path),
        {nested.full_path, top.full_path},
    )

  def test_a_missing_directory_has_no_trace_files(self):
    missing = os.path.join(self.create_tempdir().full_path, "missing")
    self.assertEmpty(harness_utils.trace_files(missing))


class EnvironmentTest(absltest.TestCase):

  def test_flags_come_from_both_variables_in_order(self):
    env = {"XLA_FLAGS": "--a=1 '--b=x y'", "LIBTPU_INIT_ARGS": "--c"}
    with mock.patch.dict(os.environ, env):
      self.assertEqual(
          harness_utils.flags_from_env(), ["--a=1", "--b=x y", "--c"]
      )

  def test_unbalanced_quotes_fall_back_to_whitespace_split(self):
    env = {"XLA_FLAGS": "--a='x", "LIBTPU_INIT_ARGS": ""}
    with mock.patch.dict(os.environ, env):
      self.assertEqual(harness_utils.flags_from_env(), ["--a='x"])

  def test_a_missing_distribution_has_an_empty_version(self):
    self.assertEqual(
        harness_utils.package_version("no-such-distribution-xloop"), ""
    )


class AcceptsKwargTest(absltest.TestCase):

  def test_a_partial_is_unwrapped_to_its_function(self):
    # Regression: the partial was replaced by its `__call__` first, whose
    # signature is `(*args, **kwargs)`, so partials never got config_name.
    partial = functools.partial(_with_config_name, 2)
    self.assertTrue(harness_utils.accepts_kwarg(partial, "config_name"))
    self.assertFalse(harness_utils.accepts_kwarg(partial, "sample_index"))

  def test_a_partial_of_a_callable_instance_is_unwrapped(self):
    class Kernel:

      def __call__(self, x, config_name="default"):
        del config_name  # Accepted, not used.
        return x

    partial = functools.partial(Kernel(), 2)
    self.assertTrue(harness_utils.accepts_kwarg(partial, "config_name"))

  def test_a_keyword_the_partial_binds_counts(self):
    partial = functools.partial(_with_config_name, config_name="fixed")
    self.assertTrue(harness_utils.accepts_kwarg(partial, "config_name"))

  def test_var_keyword_does_not_count(self):
    # A string passed through **kwargs reaches jax.jit as a traced argument.
    self.assertFalse(
        harness_utils.accepts_kwarg(lambda x, **kw: x, "config_name")
    )
    self.assertFalse(
        harness_utils.accepts_kwarg(lambda *a, **kw: a[0], "config_name")
    )

  def test_keyword_only_and_positional_or_keyword_count(self):
    self.assertTrue(
        harness_utils.accepts_kwarg(_with_config_name, "config_name")
    )
    self.assertTrue(
        harness_utils.accepts_kwarg(lambda x, *, config_name: x, "config_name")
    )
    self.assertFalse(
        harness_utils.accepts_kwarg(lambda config_name, /: 0, "config_name")
    )

  def test_a_callable_instance_is_inspected_through_call(self):
    class Kernel:

      def __call__(self, x, config_name="default"):
        del config_name  # Accepted, not used.
        return x

    class Wrapper:

      def __call__(self, *args, **kwargs):
        return args[0]

    self.assertTrue(harness_utils.accepts_kwarg(Kernel(), "config_name"))
    self.assertFalse(harness_utils.accepts_kwarg(Wrapper(), "config_name"))

  def test_a_wraps_chain_is_unwrapped(self):
    @functools.wraps(_with_config_name)
    def wrapper(*args, **kwargs):
      return _with_config_name(*args, **kwargs)

    @functools.wraps(_double)
    def plain_wrapper(*args, **kwargs):
      return _double(*args, **kwargs)

    self.assertTrue(harness_utils.accepts_kwarg(wrapper, "config_name"))
    self.assertFalse(harness_utils.accepts_kwarg(plain_wrapper, "config_name"))

  def test_the_unwrap_hook_picks_the_callable_to_inspect(self):
    self.assertEqual(
        [
            harness_utils.accepts_kwarg(_Forwarding(), "config_name"),
            harness_utils.accepts_kwarg(
                _Forwarding(), "config_name", unwrap=_forward_of
            ),
        ],
        [False, True],
    )

  def test_without_follow_call_an_instance_is_inspected_as_it_is(self):
    class Decorated:

      @functools.wraps(_with_config_name)
      def __call__(self, *args, **kwargs):
        return _with_config_name(*args, **kwargs)

    self.assertEqual(
        [
            harness_utils.accepts_kwarg(Decorated(), "config_name"),
            harness_utils.accepts_kwarg(
                Decorated(), "config_name", follow_call=False
            ),
        ],
        [True, False],
    )

  def test_a_non_callable_does_not_accept(self):
    self.assertFalse(harness_utils.accepts_kwarg(3, "config_name"))


class VersionTest(absltest.TestCase):

  def test_versions_follow_pep_440_order_and_ignore_the_local_label(self):
    ordered = ["0.3.0.dev1", "0.3.0rc1", "0.3.0", "0.3.0.post1", "0.3.1"]
    parsed = [harness_utils.parse_version(text) for text in ordered]
    versions = [version for version in parsed if version is not None]

    self.assertEqual(versions, parsed)
    self.assertEqual(sorted(versions), versions)
    self.assertEqual(
        harness_utils.parse_version("0.3.0+git1"),
        harness_utils.parse_version("0.3.0"),
    )
    self.assertIsNone(harness_utils.parse_version("latest"))


if __name__ == "__main__":
  absltest.main()
