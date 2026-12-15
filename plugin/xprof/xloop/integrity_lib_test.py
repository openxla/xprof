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
import sys

from absl.testing import absltest

from xprof.xloop import integrity_lib

# Read right after the imports, before any test runs.
_HEAVY_MODULES_AFTER_IMPORT = [
    name for name in ("jax", "numpy") if name in sys.modules
]


def _digest(**counts: int) -> dict[str, dict[str, object]]:
  return {
      dtype: {"count": count, "sha256": f"{dtype}-{count}"}
      for dtype, count in counts.items()
  }


class ShardingMismatchTest(absltest.TestCase):

  def test_equal_digests_match(self):
    self.assertIsNone(integrity_lib.sharding_mismatch(["a", None], ["a", "b"]))

  def test_another_sharding_is_reported_with_its_leaf(self):
    reason = integrity_lib.sharding_mismatch(["a", "b"], ["a", "c"])
    self.assertIsNotNone(reason)
    self.assertIn("output leaf 1", str(reason))

  def test_another_leaf_count_is_reported(self):
    reason = integrity_lib.sharding_mismatch(["a"], ["a", "b"])
    self.assertIsNotNone(reason)
    self.assertIn("2 output leaves", str(reason))


class CheckSameWeightDigestTest(absltest.TestCase):

  def test_equal_digests_pass(self):
    integrity_lib.check_same_weight_digest(
        _digest(float32=6), _digest(float32=6), "custom"
    )

  def test_neither_flax_passes(self):
    integrity_lib.check_same_weight_digest(None, None, "custom")

  def test_another_count_fails(self):
    with self.assertRaisesRegex(ValueError, "holds 7 float32"):
      integrity_lib.check_same_weight_digest(
          _digest(float32=6), _digest(float32=7), "custom"
      )

  def test_other_bits_fail(self):
    candidate = _digest(float32=6)
    candidate["float32"]["sha256"] = "changed"
    with self.assertRaisesRegex(ValueError, "bits differ"):
      integrity_lib.check_same_weight_digest(
          _digest(float32=6), candidate, "custom"
      )

  def test_only_one_flax_model_fails(self):
    with self.assertRaisesRegex(ValueError, "both be Flax models"):
      integrity_lib.check_same_weight_digest(_digest(float32=6), None, "custom")


class ImportTest(absltest.TestCase):

  def test_importing_does_not_import_jax_or_numpy(self):
    # A test binary is a fresh process, and this file imports nothing else
    # that needs them, so the modules were loaded by `integrity_lib` if at
    # all.
    self.assertEmpty(_HEAVY_MODULES_AFTER_IMPORT)


if __name__ == "__main__":
  absltest.main()
