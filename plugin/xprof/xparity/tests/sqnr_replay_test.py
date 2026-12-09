"""Runs sqnr_replay on small synthetic leaves with known verdicts per gate."""

import contextlib
import io
import json
import os
from typing import Any

from absl.testing import absltest
from absl.testing import flagsaver
import ml_dtypes
import numpy as np

from xprof.xparity import dump_format
from xprof.xparity import sqnr_replay


def _bf16(x: np.ndarray) -> np.ndarray:
  return x.astype(ml_dtypes.bfloat16).astype(x.dtype)


def _verdicts(row: dict[str, Any]) -> dict[str, Any]:
  return {g: row["gates"][g]["passed"] for g in sqnr_replay.GATES}


class SqnrReplayTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ref = (
        np.random.default_rng(3).standard_normal((64, 256)).astype(np.float32)
    )

  def _leaf(self, cand: np.ndarray) -> dump_format.Leaf:
    return dump_format.Leaf(path="['out']", reference=self.ref, candidate=cand)

  def test_exact_output_passes_every_gate(self):
    row = sqnr_replay.replay_leaf(self._leaf(self.ref.copy()), (), 1e-5, 1e-5)
    self.assertEqual(_verdicts(row), {g: True for g in sqnr_replay.GATES})
    self.assertEqual(row["gates"]["ulp"]["max_ulp"], 0)

  def test_bf16_rounding_passes_sqnr_and_allclose_but_not_ulp(self):
    row = sqnr_replay.replay_leaf(self._leaf(_bf16(self.ref)), (), 1e-2, 1e-2)
    verdicts = _verdicts(row)
    for gate in sqnr_replay.SQNR_GATES:
      self.assertTrue(verdicts[gate], msg=(gate, row["gates"][gate]))
    self.assertTrue(verdicts["allclose"])
    self.assertFalse(verdicts["ulp"])
    self.assertGreater(
        row["gates"]["ulp"]["max_ulp"], row["gates"]["ulp"]["contract_ulp"]
    )
    self.assertBetween(row["gates"]["derived"]["sqnr_db"], 50.0, 60.0)

  def test_mean_only_output_fails_every_gate(self):
    cand = np.full_like(self.ref, self.ref.mean())
    row = sqnr_replay.replay_leaf(self._leaf(cand), (), 1e-2, 1e-2)
    self.assertEqual(_verdicts(row), {g: False for g in sqnr_replay.GATES})
    self.assertNotEmpty(row["gates"]["derived"]["failed_reasons"])

  def test_input_passthrough_fails_the_sqnr_gates(self):
    # The kernel adds a small term to its input. A candidate that returns the
    # input clears the global floor, and only the input-delta check sees it.
    x = self.ref
    work = np.random.default_rng(4).standard_normal(x.shape).astype(np.float32)
    ref = (x + np.float32(0.003) * work).astype(np.float32)
    leaf = dump_format.Leaf(path="", reference=ref, candidate=x.copy())
    row = sqnr_replay.replay_leaf(leaf, (x,), None, None)
    self.assertGreater(row["gates"]["six_gate_v1"]["sqnr_db"], 45.0)
    for gate in sqnr_replay.SQNR_GATES:
      self.assertFalse(row["gates"][gate]["passed"], msg=row["gates"][gate])
    self.assertIsNone(row["gates"]["allclose"]["passed"])

  def test_ulp_measures_in_the_reference_dtype_and_matches_non_finite(self):
    ref = self.ref.copy()
    ref[0, 0] = np.inf
    cand = ref.copy()
    leaf = dump_format.Leaf(path="", reference=ref, candidate=cand)
    self.assertTrue(sqnr_replay.replay_leaf(leaf)["gates"]["ulp"]["passed"])
    cand[0, 0] = np.nan
    gate = sqnr_replay.replay_leaf(leaf)["gates"]["ulp"]
    self.assertFalse(gate["passed"])
    self.assertEqual(gate["non_finite_mismatches"], 1)

  def test_complex_against_real_is_a_dtype_mismatch(self):
    ref = np.array([1 + 1j, 2 - 1j], np.complex64)
    leaf = dump_format.Leaf(path="", reference=ref, candidate=ref.real.copy())
    gates = sqnr_replay.replay_leaf(leaf, (), 1e-2, 1e-2)["gates"]
    for gate in ("ulp", "allclose"):
      self.assertEqual(gates[gate]["status"], "dtype_mismatch", msg=gate)
      self.assertFalse(gates[gate]["passed"], msg=gate)

  def test_sub_byte_integers_must_match_exactly(self):
    ref = np.arange(-4, 4).astype(ml_dtypes.int4)
    cand = ref.copy()
    cand[0] = ml_dtypes.int4(-3)
    gate = sqnr_replay.replay_leaf(
        dump_format.Leaf(path="", reference=ref, candidate=cand)
    )["gates"]["ulp"]
    self.assertFalse(gate["passed"])
    self.assertEqual(gate["contract_ulp"], 0)
    self.assertEqual(gate["max_ulp"], 1)

  def test_ulp_does_not_cast_the_candidate_first(self):
    # A cast to float16 would turn 1e5 into inf and match the reference.
    ref = np.array([np.inf, 1.0], np.float16)
    cand = np.array([1e5, 1.0], np.float32)
    gate = sqnr_replay.replay_leaf(
        dump_format.Leaf(path="", reference=ref, candidate=cand)
    )["gates"]["ulp"]
    self.assertFalse(gate["passed"])
    self.assertEqual(gate["non_finite_mismatches"], 1)
    # An int8 candidate does not wrap into an int4 reference.
    ref = np.zeros(3, ml_dtypes.int4)
    cand = np.array([16, 0, 0], np.int8)
    gate = sqnr_replay.replay_leaf(
        dump_format.Leaf(path="", reference=ref, candidate=cand)
    )["gates"]["ulp"]
    self.assertFalse(gate["passed"])
    self.assertEqual(gate["max_ulp"], 16)

  def test_ulp_fails_finite_candidates_out_of_the_reference_range(self):
    # A cast to the reference dtype would turn 1e5 into inf, NaN or the
    # saturated maximum, within one ULP of the reference.
    for ref_dtype, top in (
        (np.float16, 65504.0),
        (ml_dtypes.float8_e4m3fn, 448.0),
    ):
      ref = np.array([top, 1.0], ref_dtype)
      cand = np.array([1e5, 1.0], np.float32)
      gate = sqnr_replay.replay_leaf(
          dump_format.Leaf(path="", reference=ref, candidate=cand)
      )["gates"]["ulp"]
      self.assertFalse(gate["passed"], msg=ref_dtype)
      self.assertEqual(gate["out_of_range"], 1, msg=ref_dtype)
      self.assertRegex("; ".join(gate["failed_reasons"]), "out of the .* range")

  def test_ulp_float64_opposite_sign_saturates_and_keeps_near_zero_scale(self):
    # Opposite-sign float64 values 2**63 or more ULPs apart count as the
    # largest distance.
    top = np.finfo(np.float64).max
    for ref, cand in (
        ([-2.0, 1.0], [2.0, 1.0]),
        ([-4.0, 1.0], [4.0, 1.0]),
        ([-top, 1.0], [top, 1.0]),
    ):
      gate = sqnr_replay.replay_leaf(
          dump_format.Leaf(
              path="",
              reference=np.array(ref, np.float64),
              candidate=np.array(cand, np.float64),
          )
      )["gates"]["ulp"]
      self.assertFalse(gate["passed"], msg=ref)
      self.assertEqual(gate["max_ulp"], np.iinfo(np.int64).max, msg=ref)
    # Next to 1e300, +-1.9, +-2.0 and +-4.0 are all near zero, and the
    # near-zero scale of compute_ulp_distance measures each as 1 ULP.
    for x in (1.9, 2.0, 4.0):
      gate = sqnr_replay.replay_leaf(
          dump_format.Leaf(
              path="",
              reference=np.array([1e300, -x]),
              candidate=np.array([1e300, x]),
          )
      )["gates"]["ulp"]
      self.assertEqual(gate["max_ulp"], 1, msg=x)

  def test_allclose_requires_exact_discrete_values(self):
    cases = (
        (np.array([100, 7], np.int32), np.array([101, 7], np.int32), 1e-2),
        # float64 rounds both values to 2**54.
        (np.array([2**54], np.int64), np.array([2**54 + 1], np.int64), 0.0),
        (np.array([True, False]), np.array([False, False]), 1.0),
        (np.array([2**63], np.uint64), np.array([2**63 - 1], np.int64), 0.0),
        (np.array([7, 3], np.int32), np.array([7, 4], np.int64), 0.0),
    )
    for ref, cand, tol in cases:
      leaf = dump_format.Leaf(path="", reference=ref, candidate=cand)
      gate = sqnr_replay.replay_leaf(leaf, (), tol, tol)["gates"]["allclose"]
      self.assertFalse(gate["passed"], msg=(ref, cand))
      self.assertEqual(gate["mismatches"], 1, msg=(ref, cand))
    ref = np.arange(-4, 4).astype(ml_dtypes.int4)
    leaf = dump_format.Leaf(path="", reference=ref, candidate=ref.copy())
    gate = sqnr_replay.replay_leaf(leaf, (), 0.0, 0.0)["gates"]["allclose"]
    self.assertTrue(gate["passed"])

  def test_allclose_keeps_json_safe_ratio_and_rejects_non_numeric(self):
    # Zero tolerances with a nonzero error give an infinite ratio.
    gate = sqnr_replay.replay_leaf(self._leaf(_bf16(self.ref)), (), 0.0, 0.0)[
        "gates"
    ]["allclose"]
    self.assertFalse(gate["passed"])
    self.assertIsNone(gate["tolerance_ratio"])
    self.assertRegex(gate["failed_reasons"][0], "tolerance_ratio inf > 1")
    # Byte strings of numbers must not parse as floats and pass.
    text = np.array([b"1.0", b"2.0"])
    for cand in (text.copy(), np.array([1.0, 2.0], np.float32)):
      leaf = dump_format.Leaf(path="", reference=text, candidate=cand)
      gates = sqnr_replay.replay_leaf(leaf, (), 1e-2, 1e-2)["gates"]
      for name in ("ulp", "allclose"):
        self.assertEqual(
            gates[name]["status"], "unsupported_dtype", msg=(cand, name)
        )
        self.assertFalse(gates[name]["passed"], msg=(cand, name))

  def test_failed_ulp_and_allclose_gates_give_their_reasons(self):
    row = sqnr_replay.replay_leaf(
        self._leaf(np.full_like(self.ref, self.ref.mean())), (), 1e-2, 1e-2
    )
    self.assertRegex(
        "; ".join(row["gates"]["ulp"]["failed_reasons"]), "max_ulp .* > "
    )
    self.assertRegex(
        "; ".join(row["gates"]["allclose"]["failed_reasons"]),
        "tolerance_ratio .* > 1",
    )

  def test_replay_counts_gates_per_kernel(self):
    records = [
        dump_format.Record(
            name=f"k_custom_{i}",
            kernel="k",
            model="custom",
            sample=i,
            leaves=(self._leaf(cand),),
            atol=1e-2,
            rtol=1e-2,
        )
        for i, cand in enumerate(
            (_bf16(self.ref), np.full_like(self.ref, self.ref.mean()))
        )
    ]
    summary = sqnr_replay.replay(records)
    (entry,) = summary["kernels"]
    self.assertEqual(entry["leaves"], 2)
    self.assertEqual(entry["ulp"], {"passed": 0, "failed": 2, "not_run": 0})
    self.assertEqual(
        entry["allclose"], {"passed": 1, "failed": 1, "not_run": 0}
    )
    self.assertEqual(
        entry["six_gate_v1"], {"passed": 1, "failed": 1, "not_run": 0}
    )
    self.assertLess(entry["min_sqnr_db"], 10.0)

  def test_replay_keeps_min_sqnr_and_max_ulp_per_kernel(self):
    # Records of two kernels, interleaved: each entry keeps only its own leaves.
    cands = {
        "a": (self.ref.copy(), _bf16(self.ref)),
        "b": (np.full_like(self.ref, self.ref.mean()), self.ref.copy()),
    }
    records = []
    for i in (0, 1):
      for k in ("a", "b"):
        records.append(
            dump_format.Record(
                name=f"{k}_custom_{i}",
                kernel=k,
                model="custom",
                sample=i,
                leaves=(self._leaf(cands[k][i]),),
            )
        )
    summary = sqnr_replay.replay(iter(records))
    self.assertEqual(summary["records"], 4)
    rows = {r["record"]: r for r in summary["leaves"]}
    for entry in summary["kernels"]:
      k = entry["kernel"]
      own = [rows[f"{k}_custom_{i}"]["gates"] for i in (0, 1)]
      sqnr_dbs = [g["derived"]["sqnr_db"] for g in own]
      self.assertEqual(
          entry["min_sqnr_db"],
          min(v for v in sqnr_dbs if v is not None and np.isfinite(v)),
          msg=k,
      )
      self.assertEqual(
          entry["max_ulp"], max(g["ulp"]["max_ulp"] for g in own), msg=k
      )
    self.assertEqual([e["kernel"] for e in summary["kernels"]], ["a", "b"])

  def test_table_prints_max_ulp_as_an_exact_integer(self):
    rec = dump_format.Record(
        name="k_custom_0",
        kernel="k",
        model="custom",
        sample=0,
        leaves=(
            dump_format.Leaf(
                path="",
                reference=np.array([-2.0, 1.0]),
                candidate=np.array([2.0, 1.0]),
            ),
        ),
    )
    table = sqnr_replay.format_table(sqnr_replay.replay([rec]))
    self.assertIn(str(np.iinfo(np.int64).max), table.splitlines()[1])

  def test_main_prints_table_and_writes_json(self):
    d = self.create_tempdir().full_path
    for i, cand in enumerate((self.ref.copy(), _bf16(self.ref))):
      dump_format.write_record(
          d,
          f"matmul_custom_{i}",
          kernel="matmul",
          model="custom",
          sample=i,
          leaves=[("", self.ref, cand)],
          atol=1e-5,
          rtol=1e-5,
          skipped=["['aux']: over the cap"],
      )
    out = os.path.join(self.create_tempdir().full_path, "summary.json")
    with flagsaver.flagsaver(dump_dir=d, json_out=out):
      with contextlib.redirect_stdout(io.StringIO()) as stdout:
        sqnr_replay.main(["sqnr_replay"])
    table = stdout.getvalue()
    self.assertIn("matmul  custom  2", table)
    self.assertIn("Failed gates:", table)
    self.assertIn("Skipped by the harness:", table)
    with open(out) as f:
      # Strict JSON: Infinity or NaN would call parse_constant.
      summary = json.load(f, parse_constant=self.fail)
    self.assertEqual(summary["records"], 2)
    self.assertLen(summary["leaves"], 2)
    self.assertEqual(summary["kernels"][0]["derived"]["passed"], 2)


if __name__ == "__main__":
  absltest.main()
