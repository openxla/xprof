"""Round trips of dump records, and the load errors for bad manifests."""

import json
import os

from absl.testing import absltest
import ml_dtypes
import numpy as np

from xprof.xparity import dump_format


class DumpFormatTest(absltest.TestCase):

  def test_round_trip_keeps_dtypes_shapes_and_bits(self):
    d = self.create_tempdir().full_path
    rng = np.random.default_rng(0)
    r = rng.standard_normal((4, 6)).astype(np.float32)
    leaves = [
        ("['f32']", r, r + np.float32(1e-3)),
        (
            "['bf16']",
            r.astype(ml_dtypes.bfloat16),
            r.astype(ml_dtypes.bfloat16),
        ),
        ("['f8']", r.astype(ml_dtypes.float8_e4m3fn), r.astype(np.float32)),
        (
            "['i4']",
            np.arange(-4, 4).astype(ml_dtypes.int4),
            np.zeros(8, np.int8),
        ),
        ("['c64']", (r + 1j * r).astype(np.complex64), (r - 1j * r)),
        ("['mask']", r > 0, r < 0),
    ]
    inputs = [("x", r.astype(ml_dtypes.bfloat16)), ("idx", np.arange(5))]
    dump_format.write_record(
        d,
        "k_custom_0",
        kernel="k",
        model="custom",
        sample=0,
        leaves=leaves,
        inputs=inputs,
        atol=1e-2,
        rtol=float("nan"),
        note="replicated",
        skipped=["['big']: over the cap"],
    )

    (rec,) = dump_format.load_records(d)

    self.assertEqual(rec.name, "k_custom_0")
    self.assertEqual((rec.kernel, rec.model, rec.sample), ("k", "custom", 0))
    self.assertEqual(rec.atol, 1e-2)
    self.assertIsNone(rec.rtol)
    self.assertEqual(rec.note, "replicated")
    self.assertEqual(rec.skipped, ("['big']: over the cap",))
    self.assertLen(rec.leaves, len(leaves))
    for got, (path, ref, cand) in zip(rec.leaves, leaves):
      self.assertEqual(got.path, path)
      for loaded, written in ((got.reference, ref), (got.candidate, cand)):
        written = np.asarray(written)
        self.assertEqual(loaded.dtype, written.dtype)
        self.assertEqual(loaded.shape, written.shape)
        self.assertEqual(loaded.tobytes(), written.tobytes())
    self.assertEqual(rec.inputs[0].dtype, ml_dtypes.bfloat16)
    np.testing.assert_array_equal(rec.inputs[1], np.arange(5))

  def test_round_trip_keeps_zero_dim_ml_dtypes_arrays(self):
    d = self.create_tempdir().full_path
    scalar = np.asarray(ml_dtypes.bfloat16(1.5))
    dump_format.write_record(
        d,
        "r",
        kernel="k",
        model="m",
        sample=0,
        leaves=[("", scalar, scalar)],
        inputs=[("x", scalar)],
    )
    (rec,) = dump_format.load_records(d)
    self.assertEqual(rec.leaves[0].reference.shape, ())
    self.assertEqual(rec.leaves[0].reference.dtype, ml_dtypes.bfloat16)
    self.assertEqual(float(rec.inputs[0]), 1.5)

  def test_rejects_a_stem_that_is_not_a_file_name(self):
    d = self.create_tempdir().full_path
    for stem in ("", ".", "..", "a/b", "/tmp/x"):
      with self.subTest(stem=stem):
        with self.assertRaisesRegex(ValueError, "plain file name"):
          dump_format.write_record(
              d, stem, kernel="k", model="m", sample=0, leaves=[]
          )

  def test_ignores_other_json_files(self):
    d = self.create_tempdir().full_path
    with open(os.path.join(d, "results.json"), "w") as f:
      json.dump({"format": "other"}, f)
    with open(os.path.join(d, "list.json"), "w") as f:
      json.dump([1, 2], f)
    self.assertEqual(dump_format.load_records(d), [])

  def test_iter_records_reads_one_record_at_a_time(self):
    d = self.create_tempdir().full_path
    x = np.arange(4, dtype=np.float32)
    for i in (1, 0):
      dump_format.write_record(
          d, f"k_m_{i}", kernel="k", model="m", sample=i, leaves=[("", x, x)]
      )
    records = dump_format.iter_records(d)
    self.assertNotIsInstance(records, list)
    self.assertEqual(next(records).name, "k_m_0")
    self.assertEqual(next(records).name, "k_m_1")
    self.assertIsNone(next(records, None))

  def test_rejects_other_version(self):
    d = self.create_tempdir().full_path
    path = dump_format.write_record(
        d, "r", kernel="k", model="m", sample=0, leaves=[]
    )
    with open(path) as f:
      manifest = json.load(f)
    manifest["version"] = dump_format.VERSION + 1
    with open(path, "w") as f:
      json.dump(manifest, f)
    with self.assertRaisesRegex(ValueError, "dump version"):
      dump_format.load_records(d)

  def test_rejects_arrays_that_do_not_match_the_manifest(self):
    d = self.create_tempdir().full_path
    x = np.ones((2, 3), np.float32)
    path = dump_format.write_record(
        d, "r", kernel="k", model="m", sample=0, leaves=[("", x, x)]
    )
    with open(path) as f:
      manifest = json.load(f)
    manifest["leaves"][0]["shape"] = [3, 2]
    with open(path, "w") as f:
      json.dump(manifest, f)
    with self.assertRaisesRegex(ValueError, "shape"):
      dump_format.load_records(d)

  def test_rejects_stored_bits_of_another_dtype(self):
    # The manifest says bfloat16, but the npz holds float16 values of the same
    # size, not the uint16 bits that write_record stores.
    d = self.create_tempdir().full_path
    x = np.ones(3, ml_dtypes.bfloat16)
    dump_format.write_record(
        d, "r", kernel="k", model="m", sample=0, leaves=[("", x, x)]
    )
    y = np.ones(3, np.float16)
    with open(os.path.join(d, "r.npz"), "wb") as f:
      np.savez(f, reference_0=y, candidate_0=y)
    with self.assertRaisesRegex(ValueError, "does not hold bfloat16"):
      dump_format.load_records(d)

  def test_rejects_dtypes_it_does_not_store(self):
    d = self.create_tempdir().full_path
    for x in (np.array([b"abc"]), np.array(["xyz"]), np.array([None])):
      with self.subTest(dtype=str(x.dtype)):
        with self.assertRaisesRegex(ValueError, "does not store dtype"):
          dump_format.write_record(
              d, "r", kernel="k", model="m", sample=0, leaves=[("", x, x)]
          )

  def test_rejects_manifest_dtypes_it_does_not_store(self):
    d = self.create_tempdir().full_path
    x = np.ones(2, np.float32)
    path = dump_format.write_record(
        d, "r", kernel="k", model="m", sample=0, leaves=[("", x, x)]
    )
    with open(path) as f:
      manifest = json.load(f)
    for name in (None, "S4", "V4", "V3", "M8[ns]", "i4,i4"):
      with self.subTest(name=name):
        manifest["leaves"][0]["dtype"] = name
        with open(path, "w") as f:
          json.dump(manifest, f)
        with self.assertRaises(ValueError):
          dump_format.load_records(d)

  def test_round_trip_stores_native_byte_order(self):
    d = self.create_tempdir().full_path
    x = np.array([1.5, -2.0], np.dtype(np.float32).newbyteorder("S"))
    dump_format.write_record(
        d, "r", kernel="k", model="m", sample=0, leaves=[("", x, x)]
    )
    (leaf,) = dump_format.load_records(d)[0].leaves
    self.assertEqual(leaf.reference.dtype, np.dtype(np.float32))
    np.testing.assert_array_equal(leaf.reference, [1.5, -2.0])


if __name__ == "__main__":
  absltest.main()
