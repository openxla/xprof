from collections.abc import Mapping
import contextlib
import os
import sqlite3
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal.oss import llo_parser

try:
  from tensorflow.tsl.profiler.protobuf import xplane_pb2  # pylint: disable=g-direct-tensorflow-import,g-import-not-at-top
except ImportError:
  xplane_pb2 = None


def _instruction_xspace(stats: Mapping[str, str]) -> Any:
  """Builds one `VALU Instructions` event with reference stats.

  The profiler writes each stat of an LLO instruction event as a reference to
  a stat metadata entry whose name is the value.

  Args:
    stats: Stat values by stat name, such as `{"instruction_ordinal": "%12"}`.

  Returns:
    An XSpace with one TPU plane that holds the event.
  """
  assert xplane_pb2 is not None
  xspace = xplane_pb2.XSpace()
  plane = xspace.planes.add()
  plane.name = "/device:TPU:0"
  plane.event_metadata[1].id = 1
  plane.event_metadata[1].name = "vadd.f32"
  event = plane.lines.add(name="VALU Instructions").events.add(
      metadata_id=1, offset_ps=1000, duration_ps=500
  )
  for name, value in stats.items():
    name_id = len(plane.stat_metadata) + 1
    plane.stat_metadata[name_id].id = name_id
    plane.stat_metadata[name_id].name = name
    value_id = name_id + 1
    plane.stat_metadata[value_id].id = value_id
    plane.stat_metadata[value_id].name = value
    event.stats.add(metadata_id=name_id, ref_value=value_id)
  return xspace


class OssLloParserTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if xplane_pb2 is None:
      self.skipTest("tensorflow.tsl.profiler.protobuf.xplane_pb2 not installed")
    self.db_path = os.path.join(self.create_tempdir().full_path, "t.db")

  def _load_one_row(
      self, stats: Mapping[str, str], columns: str
  ) -> tuple[Any, ...]:
    """Loads `_instruction_xspace(stats)` and returns its one row."""
    llo_parser.parse_and_load_llo_events(
        _instruction_xspace(stats), self.db_path
    )
    with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
      rows = conn.execute(f"SELECT {columns} FROM llo_events").fetchall()
    self.assertLen(rows, 1)
    return rows[0]

  def test_reads_source_stat_and_percent_ordinal(self):
    row = self._load_one_row(
        {
            "details": "vadd.f32 %10 %11",
            "instruction_ordinal": "%12",
            "bundle_number": "7",
            "source": "kernel.py:42,kernel.py:43",
        },
        "details, instruction_ordinal, bundle_number, source_info",
    )

    self.assertEqual(
        row, ("vadd.f32 %10 %11", 12, 7, "kernel.py:42,kernel.py:43")
    )

  @parameterized.named_parameters(
      dict(testcase_name="percent_form", value="%12", expected=12),
      dict(testcase_name="plain_number", value="12", expected=12),
      dict(testcase_name="double_percent", value="%%12", expected=None),
      dict(testcase_name="not_a_number", value="%abc", expected=None),
      dict(testcase_name="fraction", value="%1.9", expected=None),
      dict(testcase_name="infinity", value="%inf", expected=None),
      dict(testcase_name="above_int64", value=f"%{1 << 63}", expected=None),
      dict(testcase_name="huge", value="%" + "9" * 4301, expected=None),
  )
  def test_instruction_ordinal_forms(self, value, expected):
    row = self._load_one_row(
        {"instruction_ordinal": value}, "instruction_ordinal"
    )

    self.assertEqual(row, (expected,))

  @parameterized.named_parameters(
      dict(
          testcase_name="source_wins_over_source_info",
          stats={"source_info": "old.py:1", "source": "new.py:2"},
          expected="new.py:2",
      ),
      dict(
          testcase_name="source_info_is_still_read",
          stats={"source_info": "old.py:1"},
          expected="old.py:1",
      ),
  )
  def test_source_stat_names(self, stats, expected):
    row = self._load_one_row(stats, "source_info")

    self.assertEqual(row, (expected,))


if __name__ == "__main__":
  absltest.main()
