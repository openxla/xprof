"""Tests for the sqnr_baseline parity tool."""

import os

from absl import app
from absl.testing import absltest
from absl.testing import flagsaver
import numpy as np

from xprof.xparity.tests import sqnr_baseline

# 6 cases for each of the 11 shapes, plus 12 fixed cases.
_NUM_CASES = 78
_NUM_CONFIGS = 3


class CasesTest(absltest.TestCase):

  def test_case_count_and_unique_names(self):
    names = [name for name, _, _ in sqnr_baseline.cases()]
    self.assertLen(names, _NUM_CASES)
    self.assertLen(set(names), len(names))

  def test_cases_are_deterministic(self):
    first = list(sqnr_baseline.cases())
    second = list(sqnr_baseline.cases())
    for (name_a, pairs_a, kw_a), (name_b, pairs_b, kw_b) in zip(first, second):
      self.assertEqual(name_a, name_b)
      self.assertEqual(kw_a.keys(), kw_b.keys())
      for (ref_a, cand_a), (ref_b, cand_b) in zip(pairs_a, pairs_b):
        np.testing.assert_array_equal(ref_a, ref_b)
        np.testing.assert_array_equal(cand_a, cand_b)


class MainTest(absltest.TestCase):

  def test_main_writes_one_line_per_case_and_config(self):
    out = os.path.join(self.create_tempdir().full_path, "baseline.txt")
    with flagsaver.flagsaver(out=out):
      sqnr_baseline.main(["sqnr_baseline"])
    with open(out) as f:
      lines = f.read().splitlines()
    self.assertLen(lines, _NUM_CASES * _NUM_CONFIGS)
    self.assertTrue(lines[0].startswith("bf16(7,) v1 "))

  def test_main_needs_out(self):
    with flagsaver.flagsaver(out=""):
      with self.assertRaisesRegex(app.UsageError, "--out"):
        sqnr_baseline.main(["sqnr_baseline"])


if __name__ == "__main__":
  absltest.main()
