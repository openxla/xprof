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
"""Tests for the formal check API and its result types."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp

from xprof.xparity.formal import api
from xprof.xparity.formal import findings

_M = _N = _K = 256


def _args(dtype):
  return (
      jax.ShapeDtypeStruct((_M, _K), dtype),
      jax.ShapeDtypeStruct((_K, _N), dtype),
  )


class ApiTest(absltest.TestCase):

  def test_unknown_check_raises(self):
    with self.assertRaisesRegex(ValueError, "unknown checks"):
      api.check(jnp.dot, _args(jnp.float32), checks=("no_such_check",))


class FindingsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="finding_wins",
          verdicts=["BOUNDED_PASS", "FINDING", "UNKNOWN"],
          expected="FINDING",
      ),
      dict(
          testcase_name="unknown_over_pass",
          verdicts=["BOUNDED_PASS", "UNKNOWN"],
          expected="UNKNOWN",
      ),
      dict(
          testcase_name="pass_over_out_of_scope",
          verdicts=["OUT_OF_SCOPE", "BOUNDED_PASS"],
          expected="BOUNDED_PASS",
      ),
      dict(testcase_name="empty", verdicts=[], expected="OUT_OF_SCOPE"),
  )
  def test_combine_verdicts(self, verdicts, expected):
    combined = findings.combine_verdicts(
        [findings.Verdict(v) for v in verdicts]
    )
    self.assertEqual(combined, findings.Verdict(expected))

  def test_finding_verdict_needs_findings(self):
    scope = findings.Scope(shapes=(), target="tpu7x")
    with self.assertRaisesRegex(ValueError, "no findings"):
      findings.CheckResult(
          check="x", verdict=findings.Verdict.FINDING, scope=scope
      )


if __name__ == "__main__":
  absltest.main()
