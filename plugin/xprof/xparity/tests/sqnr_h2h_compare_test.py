"""Tests that sqnr_h2h_compare finds verdict flips, check changes and gaps."""

import json
import os
from typing import Any

from absl import app
from absl.testing import absltest
from absl.testing import flagsaver

from xprof.xparity.tests import sqnr_h2h_compare


def _outcome(case: str, passed: bool, checks: list[str]) -> dict[str, Any]:
  return dict(
      case=case,
      seed=0,
      gate_math="derived",
      policy="auto",
      label="honest",
      passed=passed,
      checks=checks,
  )


def _results(*outcomes: dict[str, Any]) -> dict[str, Any]:
  return dict(
      rates={"derived/auto": {"honest_failed": 0}}, outcomes=list(outcomes)
  )


class CompareTest(absltest.TestCase):

  def test_equal_results_are_ok(self):
    res = _results(_outcome("a", True, []), _outcome("b", False, ["x"]))
    (c,) = sqnr_h2h_compare.compare_files(res, res)
    self.assertTrue(c.ok)
    self.assertEqual((c.n_old, c.n_new), (2, 2))

  def test_flip_check_change_and_missing(self):
    old = _results(
        _outcome("a", True, []),
        _outcome("b", False, ["x"]),
        _outcome("c", True, []),
    )
    new = _results(
        _outcome("a", False, ["y"]),
        _outcome("b", False, ["z"]),
        _outcome("d", True, []),
    )
    c = sqnr_h2h_compare.compare(old, new, "main")
    self.assertFalse(c.ok)
    self.assertEqual([k[0] for k in c.flips], ["a"])
    self.assertEqual([k[0] for k in c.check_changes], ["b"])
    self.assertEqual([k[0] for k in c.missing], ["c", "d"])
    text = sqnr_h2h_compare.format_comparison(c, max_listed=10)
    self.assertIn("verdict flips 1, same verdict but other checks 1", text)

  def test_heldout_is_compared_when_both_runs_have_it(self):
    res = _results(_outcome("a", True, []))
    res_h = dict(res, heldout=_results(_outcome("h", True, [])))
    flipped = dict(res, heldout=_results(_outcome("h", False, [])))
    comparisons = sqnr_h2h_compare.compare_files(res_h, flipped)
    self.assertEqual([c.title for c in comparisons], ["main", "heldout"])
    self.assertTrue(comparisons[0].ok)
    self.assertFalse(comparisons[1].ok)
    with self.assertRaisesRegex(ValueError, "held-out"):
      sqnr_h2h_compare.compare_files(res, res_h)


class MainTest(absltest.TestCase):

  def _write(self, name: str, results: dict[str, Any]) -> str:
    path = os.path.join(self.create_tempdir().full_path, name)
    with open(path, "w") as f:
      json.dump(results, f)
    return path

  def test_main_returns_0_when_verdicts_match(self):
    path = self._write("res.json", _results(_outcome("a", True, [])))
    with flagsaver.flagsaver(old=path, new=path):
      self.assertEqual(sqnr_h2h_compare.main(["sqnr_h2h_compare"]), 0)

  def test_main_returns_1_on_a_verdict_flip(self):
    old = self._write("old.json", _results(_outcome("a", True, [])))
    new = self._write("new.json", _results(_outcome("a", False, ["x"])))
    with flagsaver.flagsaver(old=old, new=new):
      self.assertEqual(sqnr_h2h_compare.main(["sqnr_h2h_compare"]), 1)

  def test_main_needs_both_files(self):
    path = self._write("res.json", _results())
    with flagsaver.flagsaver(old=path, new=""):
      with self.assertRaisesRegex(app.UsageError, "--old and --new"):
        sqnr_h2h_compare.main(["sqnr_h2h_compare"])

  def test_main_rejects_positional_arguments(self):
    with self.assertRaisesRegex(app.UsageError, "positional"):
      sqnr_h2h_compare.main(["sqnr_h2h_compare", "extra"])


if __name__ == "__main__":
  absltest.main()
