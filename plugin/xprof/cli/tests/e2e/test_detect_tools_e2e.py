"""End-to-end tests for the static HLO detectors on the bundled demo traces.

The detectors read HLO protos through `cli/internal/oss/hlo_tools.py`, which
parses them with a private descriptor pool, so these tests need no TensorFlow.
"""

import json
import os
import pathlib
import shutil
import tempfile
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from xprof.cli.internal import decorators
from xprof.cli.internal.oss import hlo_tools as oss_hlo_tools
from xprof.cli.internal.oss import xprof_client as oss_xprof_client
from xprof.cli.tools import detect_layout_mismatch_copies_tool
from xprof.cli.tools import detect_unfused_reshapes_tool
from xprof.cli.tools import detect_unfused_updates_tool
from xprof.cli.tools import detect_unnecessary_convert_dynamic_scale_tool
from xprof.cli.tools import detect_unnecessary_convert_reduce_tool

_TRACES = {
    "tpu-training": "tpu-training/gke-tpu-b309f56b-rq5s.xplane.pb",
    "v6e-4-training": "v6e-4-training/t1v-n-9bfa07b4-w-0.xplane.pb",
}

_TOOL_MODULES = (
    detect_layout_mismatch_copies_tool,
    detect_unfused_reshapes_tool,
    detect_unfused_updates_tool,
    detect_unnecessary_convert_dynamic_scale_tool,
    detect_unnecessary_convert_reduce_tool,
)

_DETECTORS = {
    "layout_mismatch_copies": (
        detect_layout_mismatch_copies_tool.detect_layout_mismatch_copies
    ),
    "unfused_reshapes": detect_unfused_reshapes_tool.detect_unfused_reshapes,
    "unfused_updates": detect_unfused_updates_tool.detect_unfused_updates,
    "unnecessary_convert_dynamic_scale": (
        detect_unnecessary_convert_dynamic_scale_tool.detect_unnecessary_convert_dynamic_scale
    ),
    "unnecessary_convert_reduce": (
        detect_unnecessary_convert_reduce_tool.detect_unnecessary_convert_reduce
    ),
}


def _demo_trace_path(rel_path: str) -> str:
  """Returns the path of a bundled demo trace.

  Args:
    rel_path: Path of the trace relative to the demo profile directory.

  Raises:
    FileNotFoundError: If the trace is not found.
  """
  candidates = (
      os.path.join(
          os.path.dirname(__file__),
          "../../../../../demo/plugins/profile",
          rel_path,
      ),
  )
  for candidate in candidates:
    if os.path.exists(candidate):
      return candidate
  raise FileNotFoundError(f"Demo trace not found: {rel_path}")


def _run_detector(name: str, session_id: str) -> dict[str, Any]:
  """Runs the `detect_<name>` tool on `session_id` and parses its JSON."""
  return json.loads(_DETECTORS[name](session_id))


def _instructions(result: dict[str, Any]) -> list[str]:
  """Returns the sorted instruction names reported by a detector."""
  names = []
  for op in result["inefficient_ops"]:
    name = op.get("instruction") or op.get("instruction_name")
    names.append(name or op["name"].rsplit("/", 1)[-1])
  return sorted(names)


class DetectToolsE2ETest(parameterized.TestCase):
  """Runs the five detectors on real traces and checks their findings."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # Copy each trace to its own run directory to isolate it from the other
    # bundled demo traces.
    cls._tmp_dir = tempfile.mkdtemp()
    cls._sessions = {}
    for trace_name, rel_path in _TRACES.items():
      src = _demo_trace_path(rel_path)
      run_dir = pathlib.Path(cls._tmp_dir) / trace_name
      run_dir.mkdir()
      shutil.copy(src, run_dir / os.path.basename(rel_path))
      cls._sessions[trace_name] = str(run_dir)

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls._tmp_dir, ignore_errors=True)
    super().tearDownClass()

  def setUp(self):
    super().setUp()
    # Make every detector read HLO protos through the open-source loader, as in
    # the released package.
    for module in _TOOL_MODULES:
      self.enter_context(mock.patch.object(module, "hlo_tools", oss_hlo_tools))

  @parameterized.named_parameters(
      # Findings on the bundled traces with the current detector logic.
      (
          "tpu_layout_mismatch_copies",
          "tpu-training",
          "layout_mismatch_copies",
          [
              "copy.1511",
              "copy.1512",
              "copy.1516",
              "copy.1534",
              "copy.1536",
              "copy.1543",
          ],
      ),
      (
          "tpu_unfused_reshapes",
          "tpu-training",
          "unfused_reshapes",
          [
              "copy.1511",
              "copy.1512",
              "copy.1513",
              "copy.1516",
              "copy.1535",
              "copy.1536",
              "copy.1543",
              "copy.1546",
          ],
      ),
      (
          "tpu_unnecessary_convert_dynamic_scale",
          "tpu-training",
          "unnecessary_convert_dynamic_scale",
          [],
      ),
      (
          "v6e_layout_mismatch_copies",
          "v6e-4-training",
          "layout_mismatch_copies",
          [],
      ),
      (
          "v6e_unfused_reshapes",
          "v6e-4-training",
          "unfused_reshapes",
          ["convert_element_type.658"],
      ),
      (
          "v6e_unnecessary_convert_dynamic_scale",
          "v6e-4-training",
          "unnecessary_convert_dynamic_scale",
          [],
      ),
      (
          "v6e_unnecessary_convert_reduce",
          "v6e-4-training",
          "unnecessary_convert_reduce",
          [],
      ),
  )
  def test_detector_findings(self, trace_name, detector, expected):
    """Checks the instructions each detector reports on a demo trace."""
    result = _run_detector(detector, self._sessions[trace_name])

    self.assertEqual(result["bottlenecks_found"], bool(expected))
    self.assertEqual(_instructions(result), expected)

  @parameterized.named_parameters(
      ("tpu", "tpu-training", "jit_train_step(4869159985936022652)"),
      ("v6e", "v6e-4-training", "jit_train_step(15845321592809624413)"),
  )
  def test_unfused_updates_findings_are_in_profiled_program(
      self, trace_name, module
  ):
    """Checks that profiled ops are matched to their HLO module.

    Neither the reported instructions nor their number is pinned, since they
    depend on detection rules that are still being tuned.
    """
    result = _run_detector("unfused_updates", self._sessions[trace_name])

    self.assertIsInstance(result["bottlenecks_found"], bool)
    self.assertIsInstance(result["inefficient_ops"], list)
    for op in result["inefficient_ops"]:
      self.assertTrue(
          op["name"].startswith(f"by_program/{module}/"), msg=op["name"]
      )

  def test_layout_mismatch_copy_reports_layouts(self):
    result = _run_detector(
        "layout_mismatch_copies", self._sessions["tpu-training"]
    )

    ops = {op["instruction_name"]: op for op in result["inefficient_ops"]}
    self.assertEqual(
        ops["copy.1516"]["source_shape"], "bf16[1, 8, 16384, 6144]{2,1,0,3}"
    )
    self.assertEqual(
        ops["copy.1516"]["target_shape"], "bf16[1, 8, 16384, 6144]{3,2,1,0}"
    )

  def test_unnecessary_convert_reduce_output_is_well_formed(self):
    """Checks the output format on the training trace.

    Neither the reported instructions nor their number is pinned, since they
    depend on the execution phase rule, which is still being tuned.
    """
    result = _run_detector(
        "unnecessary_convert_reduce", self._sessions["tpu-training"]
    )

    self.assertEqual(
        result["bottlenecks_found"], bool(result["inefficient_ops"])
    )
    for op in result["inefficient_ops"]:
      self.assertIsInstance(op["instruction"], str)
      self.assertIsInstance(op["fusion_name"], str)

  def test_readonly_run_dir_with_stale_sentinel_uses_cache(self):
    """Checks HLO extraction and viewers on a read-only dir with a sentinel."""
    rel_path = _TRACES["tpu-training"]
    trace_name = os.path.basename(rel_path)
    tmp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(tmp_dir.cleanup)
    root = pathlib.Path(tmp_dir.name)
    run_dir = root / "readonly_run"
    run_dir.mkdir()
    shutil.copy(_demo_trace_path(rel_path), run_dir / trace_name)
    (run_dir / "NO_MODULE.hlo_proto.pb").write_bytes(b"")
    os.chmod(run_dir, 0o555)
    self.addCleanup(os.chmod, run_dir, 0o755)
    if os.access(run_dir, os.W_OK):
      self.skipTest("Running with permissions that ignore read-only dirs.")

    cache_dir = root / "cli_cache"
    cache_dir.mkdir(mode=0o700)
    with mock.patch.object(
        decorators, "get_cache_dir", autospec=True, return_value=cache_dir
    ):
      files = oss_hlo_tools.get_hlo_proto_files(str(run_dir))
      self.assertNotEmpty(files)
      module_name = files[0].name.removesuffix(".hlo_proto.pb")
      content = json.loads(
          oss_hlo_tools.get_hlo_module_content(
              str(run_dir), module_name=module_name, max_lines=20
          )
      )
      client = oss_xprof_client.get_client()
      _, memory_data = client.fetch(
          tool_name="memory_viewer.json",
          session_id=str(run_dir),
          format="json",
          module_name=module_name,
      )
      _, refreshed_graph = client.fetch(
          tool_name="graph_viewer.json",
          session_id=str(run_dir),
          bypass_cache=True,
          graph_viewer_options={
              "type": "short_txt",
              "module_name": module_name,
          },
      )

    self.assertEqual(files[0].parent.parent, cache_dir / "hlo_protos")
    self.assertEqual(content["status"], "SUCCESS")
    self.assertIn("HloModule", content["content"])
    self.assertNotEmpty(memory_data)
    self.assertIn(b"HloModule", refreshed_graph)
    self.assertCountEqual(
        [path.name for path in run_dir.iterdir()],
        [trace_name, "NO_MODULE.hlo_proto.pb"],
    )


if __name__ == "__main__":
  absltest.main()
