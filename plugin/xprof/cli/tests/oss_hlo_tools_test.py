"""Unit tests for OSS hlo_tools in XProf CLI."""

import errno
import json
import os
import pathlib
import shutil
import tempfile
from unittest import mock

from google.protobuf import descriptor_pb2
from google.protobuf import descriptor_pool

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal.oss import hlo_tools
from xprof.cli.internal.oss import xprof_client


class OssHloToolsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.test_dir = tempfile.TemporaryDirectory()
    self.session_dir = pathlib.Path(self.test_dir.name)

  def tearDown(self):
    self.test_dir.cleanup()
    super().tearDown()

  def test_list_hlo_modules_empty(self):
    """Verifies list_hlo_modules returns JSON with count 0 when no files exist."""
    with mock.patch.object(hlo_tools, "_get_hlo_proto_files", return_value=[]):
      result = hlo_tools.list_hlo_modules("empty_session")
      parsed = json.loads(result)
      self.assertEqual(parsed["status"], "SUCCESS")
      self.assertEqual(parsed["count"], 0)
      self.assertEqual(parsed["modules"], [])

  def test_list_hlo_modules_success(self):
    """Verifies list_hlo_modules lists module names cleanly in JSON."""
    f1 = self.session_dir / "module_0001.jit_compute.hlo_proto.pb"
    f2 = self.session_dir / "module_0002.jit_eval.hlo_proto.pb"
    with mock.patch.object(
        hlo_tools, "_get_hlo_proto_files", return_value=[f1, f2]
    ):
      result = hlo_tools.list_hlo_modules(str(self.session_dir))
      parsed = json.loads(result)
      self.assertEqual(parsed["status"], "SUCCESS")
      self.assertEqual(parsed["count"], 2)
      self.assertEqual(
          parsed["modules"],
          ["module_0001.jit_compute", "module_0002.jit_eval"],
      )

  def test_get_hlo_module_content_success(self):
    """Verifies get_hlo_module_content retrieves and wraps text in JSON."""
    f1 = self.session_dir / "module_0001.jit_compute.hlo_proto.pb"
    mock_client = mock.MagicMock()
    sample_hlo = (
        "HloModule jit_compute\n\n%entry (\n  %x = f32[10] parameter(0)\n  ROOT"
        " %neg = f32[10] negate(%x)\n)\n"
    )
    mock_client.fetch.return_value = (None, sample_hlo.encode("utf-8"))

    with (
        mock.patch.object(hlo_tools, "_get_hlo_proto_files", return_value=[f1]),
        mock.patch.object(xprof_client, "get_client", return_value=mock_client),
    ):
      content = hlo_tools.get_hlo_module_content(
          str(self.session_dir), module_name="module_0001.jit_compute"
      )
      parsed = json.loads(content)
      self.assertEqual(parsed["status"], "SUCCESS")
      self.assertEqual(parsed["module_name"], "module_0001.jit_compute")
      self.assertIn("HloModule jit_compute", parsed["content"])
      self.assertIn("%neg = f32[10] negate(%x)", parsed["content"])

  def test_get_hlo_module_content_missing_module_raises_value_error(self):
    """Verifies missing module raises ValueError."""
    f1 = self.session_dir / "module_0001.jit_compute.hlo_proto.pb"
    with mock.patch.object(
        hlo_tools, "_get_hlo_proto_files", return_value=[f1]
    ):
      with self.assertRaisesRegex(ValueError, "Module 'nonexistent' not found"):
        hlo_tools.get_hlo_module_content(
            str(self.session_dir), module_name="nonexistent"
        )

  def test_get_hlo_neighborhood_bfs(self):
    """Verifies get_hlo_neighborhood traverses operands and users."""
    f1 = self.session_dir / "module_0001.jit_compute.hlo_proto.pb"
    mock_client = mock.MagicMock()
    hlo_graph = (
        "%entry (\n"
        "  %x = f32[10] parameter(0)\n"
        "  %w = f32[10] parameter(1)\n"
        "  %mul = f32[10] multiply(%x, %w)\n"
        "  %add = f32[10] add(%mul, %x)\n"
        "  ROOT %neg = f32[10] negate(%add)\n"
        ")\n"
    )
    mock_client.fetch.return_value = (None, hlo_graph.encode("utf-8"))

    with (
        mock.patch.object(hlo_tools, "_get_hlo_proto_files", return_value=[f1]),
        mock.patch.object(xprof_client, "get_client", return_value=mock_client),
    ):
      neighborhood = hlo_tools.get_hlo_neighborhood(
          str(self.session_dir), instruction_name="mul", radius=1
      )
      self.assertIn("%mul", neighborhood)
      self.assertIn("%x", neighborhood)
      self.assertIn("%w", neighborhood)

  def test_get_hlo_neighborhood_op_name_alias(self):
    """Verifies get_hlo_neighborhood supports op_name alias."""
    f1 = self.session_dir / "module_0001.jit_compute.hlo_proto.pb"
    mock_client = mock.MagicMock()
    hlo_graph = (
        "%entry (\n"
        "  %x = f32[10] parameter(0)\n"
        "  %w = f32[10] parameter(1)\n"
        "  %mul = f32[10] multiply(%x, %w)\n"
        "  %add = f32[10] add(%mul, %x)\n"
        "  ROOT %neg = f32[10] negate(%add)\n"
        ")\n"
    )
    mock_client.fetch.return_value = (None, hlo_graph.encode("utf-8"))

    with (
        mock.patch.object(hlo_tools, "_get_hlo_proto_files", return_value=[f1]),
        mock.patch.object(xprof_client, "get_client", return_value=mock_client),
    ):
      neighborhood = hlo_tools.get_hlo_neighborhood(
          str(self.session_dir), op_name="mul", radius=1
      )
      self.assertIn("%mul", neighborhood)
      self.assertIn("%x", neighborhood)

  def test_get_hlo_neighborhood_missing_name_raises_value_error(self):
    """Verifies ValueError when neither instruction_name nor op_name given."""
    with self.assertRaises(ValueError):
      hlo_tools.get_hlo_neighborhood(str(self.session_dir))

  def test_get_hlo_neighborhood_conflicting_names_raises_value_error(self):
    """Verifies ValueError when instruction_name and op_name conflict."""
    with self.assertRaisesRegex(ValueError, "Conflicting arguments"):
      hlo_tools.get_hlo_neighborhood(
          str(self.session_dir), instruction_name="mul", op_name="add"
      )

  def test_get_hlo_text_file_export(self):
    """Verifies get_hlo_text saves output to file path when requested."""
    f1 = self.session_dir / "module_0001.jit_compute.hlo_proto.pb"
    mock_client = mock.MagicMock()
    mock_client.fetch.return_value = (None, b"HloModule test_export\n")
    out_file = self.session_dir / "exported_hlo.txt"

    with (
        mock.patch.object(hlo_tools, "_get_hlo_proto_files", return_value=[f1]),
        mock.patch.object(xprof_client, "get_client", return_value=mock_client),
    ):
      content = hlo_tools.get_hlo_text(
          str(self.session_dir), path=str(out_file)
      )
      parsed = json.loads(content)
      self.assertEqual(parsed["status"], "SUCCESS")
      self.assertEqual(parsed["content"], "HloModule test_export\n")
      self.assertTrue(out_file.exists())
      self.assertEqual(
          out_file.read_text(encoding="utf-8"), "HloModule test_export\n"
      )

  def test_get_hlo_proto_files_finds_nested_hlo_protos(self):
    """Verifies _get_hlo_proto_files discovers HLO protos in nested subdirs."""
    nested_dir = (
        self.session_dir / "plugins" / "profile" / "2026_08_18_01_02_03"
    )
    nested_dir.mkdir(parents=True, exist_ok=True)
    f1 = nested_dir / "module_nested.hlo_proto.pb"
    f1.write_bytes(b"dummy")

    mock_client = mock.MagicMock()
    mock_client.get_run_dir.return_value = self.session_dir

    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=mock_client
    ):
      files = hlo_tools._get_hlo_proto_files(str(self.session_dir))
      self.assertEqual(files, [f1])

  def test_resolve_module_name_base_and_prefix(self):
    f1 = self.session_dir / "jit_train_step(7216021599878099202).hlo_proto.pb"
    f2 = self.session_dir / "eval_step(1111111111).hlo_proto.pb"
    f1.write_bytes(b"dummy")
    f2.write_bytes(b"dummy")

    with mock.patch.object(
        hlo_tools, "_get_hlo_proto_files", return_value=[f1, f2]
    ):
      self.assertEqual(
          hlo_tools.resolve_module_name(
              str(self.session_dir), "jit_train_step"
          ),
          "jit_train_step(7216021599878099202)",
      )
      self.assertEqual(
          hlo_tools.resolve_module_name(str(self.session_dir), "eval"),
          "eval_step(1111111111)",
      )
      with self.assertRaises(ValueError):
        hlo_tools.resolve_module_name(str(self.session_dir), "missing_mod")

  def test_get_hlo_text_truncation_metadata(self):
    f1 = self.session_dir / "module_1.hlo_proto.pb"
    f1.write_bytes(b"dummy")
    full_hlo = "\n".join(f"line_{i}" for i in range(100))
    mock_client = mock.MagicMock()
    mock_client.get_run_dir.return_value = self.session_dir
    mock_client.fetch.return_value = (None, full_hlo.encode("utf-8"))

    with (
        mock.patch.object(hlo_tools, "_get_hlo_proto_files", return_value=[f1]),
        mock.patch.object(xprof_client, "get_client", return_value=mock_client),
    ):
      content = hlo_tools.get_hlo_text(str(self.session_dir), max_lines=25)
      parsed = json.loads(content)
      self.assertEqual(parsed["status"], "SUCCESS")
      self.assertTrue(parsed["truncated"])
      self.assertEqual(parsed["line_count"], 100)
      self.assertEqual(parsed["returned_line_count"], 25)
      expected_bytes = len(full_hlo.encode("utf-8"))
      self.assertEqual(parsed["byte_count"], expected_bytes)
      self.assertIn("[Truncated to 25 of 100 lines", parsed["content"])

  def test_oss_query_hlo_graph_and_directional_neighborhood(self):
    f1 = self.session_dir / "module_0001.jit_compute.hlo_proto.pb"
    mock_client = mock.MagicMock()
    hlo_graph = (
        "%fused_comp (\n"
        "  %p0 = bf16[4,128] parameter(0)\n"
        "  ROOT %sub_add = bf16[4,128] add(bf16[4,128] %p0, bf16[4,128] %p0)\n"
        ")\n\n"
        "ENTRY %main (\n"
        "  %x = bf16[4,128] parameter(0)\n"
        "  %bc = bf16[4,128] bitcast(bf16[4,128] %x)\n"
        "  %fus = bf16[4,128] fusion(bf16[4,128] %bc),"
        " kind=kLoop, calls=%fused_comp\n"
        "  ROOT %out = bf16[4,128] custom-call(bf16[4,128] %fus)\n"
        ")\n"
    )
    mock_client.fetch.return_value = (None, hlo_graph.encode("utf-8"))

    with (
        mock.patch.object(hlo_tools, "_get_hlo_proto_files", return_value=[f1]),
        mock.patch.object(xprof_client, "get_client", return_value=mock_client),
    ):
      blockers = json.loads(
          hlo_tools.query_hlo_graph(
              str(self.session_dir), mode="fusion_blockers"
          )
      )
      self.assertEqual(blockers["status"], "SUCCESS")
      self.assertEqual(blockers["fusion_blockers"][0]["blocker_name"], "bc")

      path_res = json.loads(
          hlo_tools.query_hlo_graph(
              str(self.session_dir),
              mode="shortest_path",
              src_op="x",
              dst_op="out",
          )
      )
      self.assertTrue(path_res["found"])
      self.assertEqual(path_res["distance"], 3)

      nb_up = hlo_tools.get_hlo_neighborhood(
          str(self.session_dir),
          instruction_name="fus",
          radius=1,
          direction="operands",
          detect_fusion_blockers=True,
          follow_calls=True,
      )
      self.assertIn("[FUSION_BLOCKER: bitcast]", nb_up)
      self.assertIn("sub_add", nb_up)
      self.assertNotIn("%out =", nb_up)

      transitions = json.loads(
          hlo_tools.query_hlo_graph(
              str(self.session_dir), mode="layout_transitions"
          )
      )
      self.assertEqual(transitions["status"], "SUCCESS")
      self.assertGreaterEqual(transitions["count"], 1)

      # Finding #1: fusion FLOPs are not double-counted in opcode_stats
      stats = json.loads(
          hlo_tools.query_hlo_graph(
              str(self.session_dir), mode="opcode_stats"
          )
      )
      total_flops = sum(r["total_flops"] for r in stats["rows"])
      self.assertAlmostEqual(total_flops, 512.0)

      # Finding #2: SQL guard rejects PRAGMA and write CTEs
      with self.assertRaises(ValueError):
        hlo_tools.query_hlo_graph(
            str(self.session_dir), mode="sql", sql="PRAGMA query_only(0)"
        )
      with self.assertRaises(ValueError):
        hlo_tools.query_hlo_graph(
            str(self.session_dir),
            mode="sql",
            sql="WITH x AS (SELECT 1) DELETE FROM instructions",
        )

      # Finding #3: invalid direction raises ValueError
      with self.assertRaises(ValueError):
        hlo_tools.get_hlo_neighborhood(
            str(self.session_dir), instruction_name="fus", direction="forward"
        )

      # Finding #4: max_nodes truncation appends notice
      nb_trunc = hlo_tools.get_hlo_neighborhood(
          str(self.session_dir), instruction_name="fus", radius=2, max_nodes=2
      )
      self.assertIn("[truncated at max_nodes=2;", nb_trunc)


class OssFetchDebugInfoTest(absltest.TestCase):
  """Tests for loading HloProto messages via the private descriptor pool."""

  # pylint: disable=protected-access

  def setUp(self):
    super().setUp()
    self.test_dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.test_dir.cleanup)
    self.session_dir = pathlib.Path(self.test_dir.name)

  def _write_hlo_proto(self, filename: str) -> pathlib.Path:
    """Writes a small HloProto with a while loop and returns its path."""
    hlo = hlo_tools._hlo_proto_class()()
    module = hlo.hlo_module
    module.name = "jit_step"
    module.computations.add(name="body", id=1)
    module.computations.add(name="cond", id=2)
    entry = module.computations.add(name="main", id=3)
    module.entry_computation_id = 3
    param = entry.instructions.add(
        name="p0", opcode="parameter", id=10, parameter_number=0
    )
    param.shape.element_type = 11  # F32
    param.shape.dimensions.extend([2, 4])
    param.shape.layout.minor_to_major.extend([0, 1])
    entry.instructions.add(
        name="gte", opcode="get-tuple-element", id=11, tuple_index=1
    )
    entry.instructions.add(
        name="while.1", opcode="while", id=12, called_computation_ids=[1, 2]
    )
    path = self.session_dir / filename
    path.write_bytes(hlo.SerializeToString())
    return path

  def test_fetch_debug_info_parses_fields(self):
    path = self._write_hlo_proto("jit_step(123).hlo_proto.pb")
    with mock.patch.object(
        hlo_tools, "_get_hlo_proto_files", return_value=[path]
    ):
      debug_info = hlo_tools.fetch_debug_info("session")

    self.assertEqual(debug_info.program_id, [123])
    self.assertLen(debug_info.hlo_proto, 1)
    module = debug_info.hlo_proto[0].hlo_module
    self.assertEqual(module.name, "jit_step")
    instrs = {}
    for computation in module.computations:
      for instr in computation.instructions:
        instrs[instr.name] = instr
    self.assertEqual(instrs["p0"].parameter_number, 0)
    self.assertEqual(instrs["p0"].shape.element_type, 11)
    self.assertEqual(list(instrs["p0"].shape.dimensions), [2, 4])
    self.assertEqual(list(instrs["p0"].shape.layout.minor_to_major), [0, 1])
    self.assertEqual(instrs["gte"].tuple_index, 1)
    # While loops list [body, condition].
    self.assertEqual(list(instrs["while.1"].called_computation_ids), [1, 2])

  def test_parse_program_id(self):
    for name, expected in [
        ("jit_step(123).hlo_proto.pb", 123),
        ("jit_f(x)(42).hlo_proto.pb", 42),
        ("jit_step(0).hlo_proto.pb", 0),
        ("jit_step.hlo_proto.pb", None),
        ("jit_step(abc).hlo_proto.pb", None),
    ]:
      with self.subTest(name=name):
        self.assertEqual(
            hlo_tools._parse_program_id(pathlib.Path(name)), expected
        )

  def test_fetch_debug_info_no_files_raises(self):
    with mock.patch.object(hlo_tools, "_get_hlo_proto_files", return_value=[]):
      with self.assertRaises(FileNotFoundError):
        hlo_tools.fetch_debug_info("session")

  def test_fetch_debug_info_skips_corrupt_file(self):
    good = self._write_hlo_proto("jit_step(1).hlo_proto.pb")
    bad = self.session_dir / "jit_bad(2).hlo_proto.pb"
    bad.write_bytes(b"\xff\xff\xff")
    with mock.patch.object(
        hlo_tools, "_get_hlo_proto_files", return_value=[bad, good]
    ):
      debug_info = hlo_tools.fetch_debug_info("session")

    self.assertEqual(debug_info.program_id, [1])
    self.assertEqual(debug_info.hlo_proto[0].hlo_module.name, "jit_step")

  def test_fetch_debug_info_all_corrupt_raises(self):
    bad = self.session_dir / "jit_bad(2).hlo_proto.pb"
    bad.write_bytes(b"\xff\xff\xff")
    with mock.patch.object(
        hlo_tools, "_get_hlo_proto_files", return_value=[bad]
    ):
      with self.assertRaises(ValueError):
        hlo_tools.fetch_debug_info("session")

  def test_missing_descriptor_set_raises(self):
    hlo_tools._hlo_proto_class.cache_clear()
    self.addCleanup(hlo_tools._hlo_proto_class.cache_clear)
    with mock.patch.object(
        hlo_tools,
        "_HLO_DESCRIPTOR_SET_FILENAME",
        "missing.pb",
    ):
      with self.assertRaises(FileNotFoundError):
        hlo_tools._hlo_proto_class()

  def test_hlo_proto_class_handles_unordered_descriptor_set(self):
    fds = descriptor_pb2.FileDescriptorSet.FromString(  # pyrefly: ignore[missing-attribute]
        hlo_tools._read_hlo_descriptor_set()
    )
    reversed_fds = descriptor_pb2.FileDescriptorSet(  # pyrefly: ignore[missing-attribute]
        file=reversed(fds.file)
    )
    hlo_tools._hlo_proto_class.cache_clear()
    self.addCleanup(hlo_tools._hlo_proto_class.cache_clear)
    with mock.patch.object(
        hlo_tools,
        "_read_hlo_descriptor_set",
        return_value=reversed_fds.SerializeToString(),
    ):
      hlo_proto_class = hlo_tools._hlo_proto_class()
    self.assertEqual(hlo_proto_class.DESCRIPTOR.full_name, "xla.HloProto")

  def test_hlo_proto_class_uses_private_pool(self):
    hlo_proto_class = hlo_tools._hlo_proto_class()
    self.assertEqual(hlo_proto_class.DESCRIPTOR.full_name, "xla.HloProto")
    self.assertIsNot(
        hlo_proto_class.DESCRIPTOR.file.pool, descriptor_pool.Default()
    )


def _patch_tool_names(
    filenames: tuple[str, ...] = (),
    tool_names: tuple[str, ...] = ("overview_page", "graph_viewer"),
):
  """Patches `xspace_to_tool_names` to write `filenames` into the trace dir."""

  def fake_tool_names(xspace_paths):
    target_dir = pathlib.Path(xspace_paths[0]).parent
    for filename in filenames:
      (target_dir / filename).write_bytes(b"hlo")
    return list(tool_names)

  return mock.patch.object(
      xprof_client.convert,
      "xspace_to_tool_names",
      autospec=True,
      side_effect=fake_tool_names,
  )


class OssHloProtoCacheTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.test_dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.test_dir.cleanup)
    root = pathlib.Path(self.test_dir.name)
    self.run_dir = root / "run"
    self.run_dir.mkdir()
    self.cache_dir = root / "cli_cache"
    self.cache_dir.mkdir(mode=0o700)
    self.mock_get_cache_dir = self.enter_context(
        mock.patch.object(
            decorators,
            "get_cache_dir",
            autospec=True,
            return_value=self.cache_dir,
        )
    )
    self.enter_context(
        mock.patch.object(
            xprof_client,
            "get_client",
            autospec=True,
            return_value=xprof_client.LocalXprofClient(),
        )
    )

  def _make_read_only(self, directory: pathlib.Path) -> None:
    os.chmod(directory, 0o555)
    self.addCleanup(os.chmod, directory, 0o755)
    if os.access(directory, os.W_OK):
      self.skipTest("Running with permissions that ignore read-only dirs.")

  def test_existing_top_level_hlo_protos_read_without_cache(self):
    top_file = self.run_dir / "module_top.hlo_proto.pb"
    top_file.write_bytes(b"hlo")
    (self.run_dir / "NO_MODULE.hlo_proto.pb").write_bytes(b"")
    (self.run_dir / "not_a_file.hlo_proto.pb").mkdir()
    (self.run_dir / "sub").mkdir()
    (self.run_dir / "sub" / "module_nested.hlo_proto.pb").write_bytes(b"hlo")

    with _patch_tool_names() as mock_tool_names:
      status = hlo_tools.generate_hlo_protos(str(self.run_dir))
      files = hlo_tools.get_hlo_proto_files(str(self.run_dir))

    self.assertEqual(status, "Skipped: Already exist.")
    self.assertEqual(files, [top_file])
    mock_tool_names.assert_not_called()
    self.assertFalse((self.cache_dir / "hlo_protos").exists())

  def test_top_level_sentinel_does_not_hide_nested_hlo_proto(self):
    (self.run_dir / "NO_MODULE.hlo_proto.pb").write_bytes(b"")
    (self.run_dir / "not_a_file.hlo_proto.pb").mkdir()
    (self.run_dir / "sub").mkdir()
    nested_file = self.run_dir / "sub" / "module_nested.hlo_proto.pb"
    nested_file.write_bytes(b"hlo")

    with _patch_tool_names() as mock_tool_names:
      files = hlo_tools.get_hlo_proto_files(str(self.run_dir))

    self.assertEqual(files, [nested_file])
    self.assertEmpty(
        xprof_client.find_hlo_proto_files(self.run_dir, recursive=False)
    )
    mock_tool_names.assert_not_called()
    self.assertFalse((self.cache_dir / "hlo_protos").exists())

  def test_writable_run_dir_generates_into_cache_and_reuses(self):
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_v1")
    with _patch_tool_names(
        ("mod_a.hlo_proto.pb", "mod_b.hlo_proto.pb")
    ) as mock_tool_names:
      first_status = hlo_tools.generate_hlo_protos(str(self.run_dir))
      second_status = hlo_tools.generate_hlo_protos(str(self.run_dir))
      files = hlo_tools.get_hlo_proto_files(str(self.run_dir))

    self.assertEqual(first_status, "Generated HLO protos.")
    self.assertEqual(second_status, "Skipped: Already exist.")
    mock_tool_names.assert_called_once()
    self.assertEqual(
        [path.name for path in files],
        ["mod_a.hlo_proto.pb", "mod_b.hlo_proto.pb"],
    )
    self.assertEqual(files[0].parent.parent, self.cache_dir / "hlo_protos")
    self.assertEqual(
        [path.name for path in self.run_dir.iterdir()], ["host.xplane.pb"]
    )

  @parameterized.named_parameters(
      ("without_sentinel", ("host.xplane.pb",)),
      ("with_stale_sentinel", ("NO_MODULE.hlo_proto.pb", "host.xplane.pb")),
  )
  def test_readonly_run_dir_generates_into_cache(
      self, initial_names: tuple[str, ...]
  ):
    for name in initial_names:
      (self.run_dir / name).write_bytes(b"data")
    self._make_read_only(self.run_dir)

    with _patch_tool_names(("jit_step.hlo_proto.pb",)) as mock_tool_names:
      files = hlo_tools.get_hlo_proto_files(str(self.run_dir))

    mock_tool_names.assert_called_once()
    self.assertEqual([path.name for path in files], ["jit_step.hlo_proto.pb"])
    self.assertEqual(files[0].parent.parent, self.cache_dir / "hlo_protos")
    self.assertCountEqual(
        [path.name for path in self.run_dir.iterdir()], initial_names
    )

  def test_cache_local_sentinel_skips_repeat_generation(self):
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_no_hlo")
    with _patch_tool_names(
        ("NO_MODULE.hlo_proto.pb",), ("overview_page",)
    ) as mock_tool_names:
      first_files = hlo_tools.get_hlo_proto_files(str(self.run_dir))
      second_status = hlo_tools.generate_hlo_protos(str(self.run_dir))
      second_files = hlo_tools.get_hlo_proto_files(str(self.run_dir))

    self.assertEmpty(first_files)
    self.assertEqual(second_status, "Skipped: Already exist.")
    self.assertEmpty(second_files)
    mock_tool_names.assert_called_once()
    self.assertFalse((self.run_dir / "NO_MODULE.hlo_proto.pb").exists())

  @parameterized.named_parameters(
      ("empty_output_on_failure", (), ()),
      ("partial_output_on_failure", ("partial.hlo_proto.pb",), ()),
      ("missing_marker_on_success", (), ("overview_page",)),
  )
  def test_incomplete_converter_output_is_not_cached_and_retries(
      self, filenames: tuple[str, ...], tool_names: tuple[str, ...]
  ):
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_v1")
    with (
        _patch_tool_names(filenames, tool_names),
        self.assertLogs(level="WARNING") as log_context,
    ):
      status = hlo_tools.generate_hlo_protos(str(self.run_dir))
      with self.assertRaisesRegex(
          xprof_client.HloProtoCacheError, "no complete output"
      ):
        hlo_tools.get_hlo_proto_files(str(self.run_dir))

    self.assertStartsWith(status, "Skipped: HLO proto cache unavailable.")
    self.assertIn("no complete output", status)
    self.assertIn("no complete output", "\n".join(log_context.output))
    hlo_root = self.cache_dir / "hlo_protos"
    self.assertEmpty([path for path in hlo_root.iterdir() if path.is_dir()])

    with _patch_tool_names(("complete.hlo_proto.pb",)):
      second_files = hlo_tools.get_hlo_proto_files(str(self.run_dir))
    self.assertEqual(
        [path.name for path in second_files], ["complete.hlo_proto.pb"]
    )

  def test_fingerprint_change_uses_new_cache_key(self):
    trace = self.run_dir / "host.xplane.pb"
    trace.write_bytes(b"trace_version_1")
    with _patch_tool_names(("mod_v1.hlo_proto.pb",)):
      first_files = hlo_tools.get_hlo_proto_files(str(self.run_dir))

    trace.write_bytes(b"trace_version_2_with_different_size")
    with _patch_tool_names(("mod_v2.hlo_proto.pb",)):
      second_files = hlo_tools.get_hlo_proto_files(str(self.run_dir))

    self.assertEqual(
        [path.name for path in first_files], ["mod_v1.hlo_proto.pb"]
    )
    self.assertEqual(
        [path.name for path in second_files], ["mod_v2.hlo_proto.pb"]
    )
    self.assertNotEqual(first_files[0].parent, second_files[0].parent)

  def test_symlink_oserror_does_not_write_run_dir(self):
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_v1")
    with (
        mock.patch.object(
            pathlib.Path,
            "symlink_to",
            autospec=True,
            side_effect=OSError(errno.EOPNOTSUPP, "symlinks unsupported"),
        ),
        _patch_tool_names() as mock_tool_names,
        self.assertLogs(level="WARNING") as log_context,
    ):
      with self.assertRaisesRegex(
          xprof_client.HloProtoCacheError,
          r"Could not prepare HLO proto cache.*TMPDIR",
      ) as raised:
        hlo_tools.get_hlo_proto_files(str(self.run_dir))

    cause = raised.exception.__cause__
    self.assertIsInstance(cause, xprof_client.HloProtoCacheError)
    root_cause = cause.__cause__
    self.assertIsInstance(root_cause, OSError)
    self.assertEqual(root_cause.errno, errno.EOPNOTSUPP)
    mock_tool_names.assert_not_called()
    self.assertIn(
        "Could not prepare HLO proto cache", "\n".join(log_context.output)
    )
    self.assertEqual(
        [path.name for path in self.run_dir.iterdir()], ["host.xplane.pb"]
    )
    hlo_root = self.cache_dir / "hlo_protos"
    self.assertEmpty([path for path in hlo_root.iterdir() if path.is_dir()])

  def test_readonly_cache_dir_does_not_write_run_dir(self):
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_v1")
    self._make_read_only(self.cache_dir)
    with (
        _patch_tool_names() as mock_tool_names,
        self.assertLogs(level="WARNING") as log_context,
    ):
      with self.assertRaisesRegex(
          xprof_client.HloProtoCacheError,
          r"Could not create HLO proto cache directory.*TMPDIR",
      ):
        hlo_tools.get_hlo_proto_files(str(self.run_dir))

    mock_tool_names.assert_not_called()
    self.assertIn(
        "Could not create HLO proto cache directory",
        "\n".join(log_context.output),
    )
    self.assertEqual(
        [path.name for path in self.run_dir.iterdir()], ["host.xplane.pb"]
    )

  def test_get_cache_dir_oserror_does_not_write_run_dir(self):
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_v1")
    self.mock_get_cache_dir.side_effect = PermissionError("no cache root")
    with (
        _patch_tool_names() as mock_tool_names,
        self.assertLogs(level="WARNING") as log_context,
    ):
      with self.assertRaisesRegex(
          xprof_client.HloProtoCacheError,
          r"Could not resolve HLO proto cache directory.*TMPDIR",
      ):
        hlo_tools.get_hlo_proto_files(str(self.run_dir))

    mock_tool_names.assert_not_called()
    self.assertIn(
        "Could not resolve HLO proto cache directory",
        "\n".join(log_context.output),
    )
    self.assertEqual(
        [path.name for path in self.run_dir.iterdir()], ["host.xplane.pb"]
    )

  def test_other_owned_cache_dir_raises_and_does_not_cache_empty(self):
    if os.name != "posix":
      self.skipTest("POSIX ownership checks are unavailable.")
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_v1")
    tool_cache = decorators.Cache(pathlib.Path(self.test_dir.name) / "db_cache")
    self.addCleanup(tool_cache.close)
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache", autospec=True, return_value=tool_cache
        )
    )

    with (
        mock.patch.object(
            os, "geteuid", autospec=True, return_value=os.geteuid() + 1
        ),
        _patch_tool_names() as mock_tool_names,
        self.assertLogs(level="WARNING") as log_context,
    ):
      status = hlo_tools.generate_hlo_protos(str(self.run_dir))
      with self.assertRaisesRegex(
          xprof_client.HloProtoCacheError,
          r"HLO proto cache unavailable.*owned by the current user.*TMPDIR",
      ) as raised:
        hlo_tools.list_hlo_modules(str(self.run_dir))

    self.assertIsInstance(raised.exception, OSError)
    self.assertStartsWith(status, "Skipped: HLO proto cache unavailable.")
    self.assertIn("owned by the current user", status)
    self.assertIn(
        "Skipping HLO proto cache directory", "\n".join(log_context.output)
    )
    mock_tool_names.assert_not_called()
    self.assertFalse((self.cache_dir / "hlo_protos").exists())
    self.assertEqual(
        [path.name for path in self.run_dir.iterdir()], ["host.xplane.pb"]
    )

    with _patch_tool_names(("jit_step.hlo_proto.pb",)):
      parsed = json.loads(hlo_tools.list_hlo_modules(str(self.run_dir)))
    self.assertEqual(parsed["status"], "SUCCESS")
    self.assertEqual(parsed["count"], 1)
    self.assertEqual(parsed["modules"], ["jit_step"])
    self.assertNotIn("__cached__", parsed)

  @parameterized.named_parameters(
      ("get_hlo_proto_files", hlo_tools.get_hlo_proto_files, ()),
      ("fetch_debug_info", hlo_tools.fetch_debug_info, ()),
      ("get_hlo_module_content", hlo_tools.get_hlo_module_content, ()),
      ("get_hlo_text", hlo_tools.get_hlo_text, ()),
      ("get_hlo_neighborhood", hlo_tools.get_hlo_neighborhood, ("x",)),
      ("query_hlo_graph", hlo_tools.query_hlo_graph, ()),
  )
  def test_hlo_tools_propagate_cache_unavailable_error(
      self, tool_fn, extra_args: tuple[str, ...]
  ):
    if os.name != "posix":
      self.skipTest("POSIX ownership checks are unavailable.")
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_v1")
    tool_cache = decorators.Cache(pathlib.Path(self.test_dir.name) / "db_cache")
    self.addCleanup(tool_cache.close)
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache", autospec=True, return_value=tool_cache
        )
    )

    with (
        mock.patch.object(
            os, "geteuid", autospec=True, return_value=os.geteuid() + 1
        ),
        _patch_tool_names() as mock_tool_names,
        self.assertLogs(level="WARNING"),
    ):
      with self.assertRaisesRegex(
          xprof_client.HloProtoCacheError,
          r"HLO proto cache unavailable.*owned by the current user",
      ):
        tool_fn(str(self.run_dir), *extra_args)

    mock_tool_names.assert_not_called()

  def test_get_hlo_proto_files_ignores_sibling_session_subdir(self):
    session_a = self.run_dir / "session_a"
    session_b = self.run_dir / "session_b"
    session_a.mkdir()
    session_b.mkdir()
    (session_a / "host_a.xplane.pb").write_bytes(b"trace_a")
    mod_a = session_a / "mod_a.hlo_proto.pb"
    mod_a.write_bytes(b"hlo_a")
    (session_b / "host_b.xplane.pb").write_bytes(b"trace_b")
    (session_b / "mod_b.hlo_proto.pb").write_bytes(b"hlo_b")

    with _patch_tool_names() as mock_tool_names:
      files = hlo_tools.get_hlo_proto_files(str(self.run_dir))

    self.assertEqual(files, [mod_a])
    mock_tool_names.assert_not_called()

  def test_get_hlo_proto_files_runs_single_pass(self):
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_v1")
    with (
        _patch_tool_names(("jit_step.hlo_proto.pb",)),
        mock.patch.object(
            decorators,
            "compute_path_fingerprint",
            autospec=True,
            side_effect=decorators.compute_path_fingerprint,
        ) as mock_fingerprint,
        mock.patch.object(
            xprof_client,
            "find_session_hlo_proto_files",
            autospec=True,
            side_effect=xprof_client.find_session_hlo_proto_files,
        ) as mock_find_session,
    ):
      files = hlo_tools.get_hlo_proto_files(str(self.run_dir))

    self.assertEqual([path.name for path in files], ["jit_step.hlo_proto.pb"])
    mock_find_session.assert_called_once()
    mock_fingerprint.assert_called_once()

  def test_get_hlo_proto_files_blocks_eviction_while_listing(self):
    if xprof_client.fcntl is None:
      self.skipTest("fcntl is unavailable on this platform.")
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_a")
    other_run = pathlib.Path(self.test_dir.name) / "other_run"
    other_run.mkdir()
    other_trace = other_run / "other.xplane.pb"
    other_trace.write_bytes(b"trace_b")
    real_find = xprof_client.find_hlo_proto_files
    other_results: list[xprof_client.HloProtoCacheResult | None] = []

    def publish_other_then_find(
        directory: pathlib.Path, *, recursive: bool = True
    ):
      if not other_results:
        # Mark the entry expired and publish another run to force pruning.
        other_results.append(None)
        os.utime(directory, (1, 1))
        other_results[0] = xprof_client.ensure_hlo_proto_cache(
            other_run, [str(other_trace)]
        )
      return real_find(directory, recursive=recursive)

    with (
        _patch_tool_names(("jit_step.hlo_proto.pb",)),
        mock.patch.object(xprof_client, "_HLO_PROTO_CACHE_MAX_ENTRIES", new=1),
        mock.patch.object(
            xprof_client,
            "find_hlo_proto_files",
            autospec=True,
            side_effect=publish_other_then_find,
        ),
    ):
      files = hlo_tools.get_hlo_proto_files(str(self.run_dir))

    self.assertLen(other_results, 1)
    other_result = other_results[0]
    self.assertIsNotNone(other_result)
    self.assertEqual([path.name for path in files], ["jit_step.hlo_proto.pb"])
    self.assertNotEqual(other_result.cache_dir, files[0].parent)
    self.assertTrue(files[0].is_file())

  def test_get_hlo_proto_files_raises_when_cache_removed_after_publish(self):
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_v1")
    with (
        _patch_tool_names(("jit_step.hlo_proto.pb",)),
        mock.patch.object(
            xprof_client,
            "_prune_hlo_proto_cache",
            autospec=True,
            side_effect=lambda hlo_root, *, keep_key: shutil.rmtree(
                hlo_root / keep_key
            ),
        ),
        self.assertLogs(level="WARNING") as log_context,
    ):
      with self.assertRaisesRegex(
          xprof_client.HloProtoCacheError,
          r"HLO proto cache unavailable.*no longer ready",
      ):
        hlo_tools.get_hlo_proto_files(str(self.run_dir))

    self.assertIn("no longer ready", "\n".join(log_context.output))

  def test_list_hlo_modules_raises_when_cache_disappears_before_listing(self):
    (self.run_dir / "host.xplane.pb").write_bytes(b"trace_v1")
    tool_cache = decorators.Cache(pathlib.Path(self.test_dir.name) / "db_cache")
    self.addCleanup(tool_cache.close)
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache", autospec=True, return_value=tool_cache
        )
    )
    real_find = xprof_client.find_hlo_proto_files

    def remove_then_find(directory: pathlib.Path, *, recursive: bool = True):
      shutil.rmtree(directory)
      return real_find(directory, recursive=recursive)

    with (
        _patch_tool_names(("jit_step.hlo_proto.pb",)),
        mock.patch.object(
            xprof_client,
            "find_hlo_proto_files",
            autospec=True,
            side_effect=remove_then_find,
        ),
        self.assertLogs(level="WARNING"),
    ):
      with self.assertRaisesRegex(
          xprof_client.HloProtoCacheError,
          r"HLO proto cache unavailable.*no longer ready",
      ):
        hlo_tools.list_hlo_modules(str(self.run_dir))

    with _patch_tool_names(("jit_step.hlo_proto.pb",)):
      parsed = json.loads(hlo_tools.list_hlo_modules(str(self.run_dir)))
    self.assertEqual(parsed["status"], "SUCCESS")
    self.assertEqual(parsed["count"], 1)
    self.assertEqual(parsed["modules"], ["jit_step"])
    self.assertNotIn("__cached__", parsed)


if __name__ == "__main__":
  absltest.main()
