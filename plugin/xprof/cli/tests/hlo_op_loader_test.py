"""Unit tests for hlo_op_loader."""

from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal.oss import xprof_client
try:
  from xprof.cli.tests import op_category_test_utils as test_utils
except ImportError:  # A wheel install: pytest puts tests/ on sys.path.
  import op_category_test_utils as test_utils


def _make_mock_client() -> Any:
  return mock.create_autospec(xprof_client.LocalXprofClient, instance=True)


def _make_gpu_hlo(module_id: int, opcode: str, sub_name: str = ""):
  proto = test_utils.new_hlo("jit_gpu", module_id=module_id)
  main = proto.hlo_module.computations.add(id=1, name="main")
  main.instructions.add(id=10, name="fusion.1", opcode=opcode)
  if sub_name:
    sub = proto.hlo_module.computations.add(id=2, name="cb_body")
    sub_inst = sub.instructions.add(id=20, name=sub_name, opcode="custom-call")
    sub_inst.metadata.op_name = "jit(f)/shared"
    main.instructions.add(
        id=11, name="command_buffer", opcode="call", called_computation_ids=[2]
    )
  return proto


class HloOpLoaderTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="paren_id",
          raw="jit_step(12345)",
          expected=("jit_step", "12345"),
      ),
      dict(
          testcase_name="paren_with_salt",
          raw="jit_step(12345).0123abcd",
          expected=("jit_step", "12345"),
      ),
      dict(
          testcase_name="long_underscore",
          raw="jit_step_1234567890",
          expected=("jit_step", "1234567890"),
      ),
      dict(
          testcase_name="short_underscore",
          raw="step_123",
          expected=("step_123", None),
      ),
  )
  def test_parse_module_name(self, raw: str, expected: tuple[str, str | None]):
    self.assertEqual(expected, hlo_op_loader.parse_module_name(raw))

  def test_clean_op_name_and_backend_fusion_kind(self):
    self.assertEmpty(hlo_op_loader.clean_op_name("XlaModule:"))
    self.assertEqual(
        "jit(f)/norm",
        hlo_op_loader.clean_op_name(" XlaModule: jit(f)/norm:: "),
    )
    self.assertEqual(
        "__triton_gemm",
        hlo_op_loader.backend_fusion_kind(
            b'{"fusion_backend_config": {"kind": "__triton_gemm"}}'
        ),
    )
    self.assertEmpty(hlo_op_loader.backend_fusion_kind(b"{\x00not-json"))
    self.assertEmpty(
        hlo_op_loader.backend_fusion_kind(
            b' {"fusion_backend_config": {"kind": "__triton"}}'
        )
    )

  def test_hlo_index_skips_no_module_and_empty_and_scans_nested_fusion(self):
    sentinel = test_utils.new_hlo("jit_step")
    sentinel.hlo_module.computations.add(id=1, name="main")
    empty = test_utils.new_hlo("jit_step")
    self.assertFalse(
        hlo_op_loader.HloIndex(
            {"NO_MODULE": sentinel, "jit_step(9)": empty}
        ).has_protos
    )

    proto = test_utils.new_hlo("jit_step", module_id=7)
    inner = proto.hlo_module.computations.add(id=3, name="inner", root_id=30)
    inner.instructions.add(
        id=30,
        name="cc.1",
        opcode="custom-call",
        custom_call_target="__cudnn$fmhaFwd",
    )
    fused = proto.hlo_module.computations.add(id=2, name="fused", root_id=20)
    fused.instructions.add(
        id=20, name="t.1", opcode="transpose", called_computation_ids=[]
    )
    fused.instructions.add(
        id=21, name="nested.1", opcode="fusion", called_computation_ids=[3]
    )
    entry = proto.hlo_module.computations.add(id=1, name="main", root_id=10)
    fusion = entry.instructions.add(
        id=10,
        name="%fusion.1",
        opcode="fusion",
        fusion_kind="kCustom",
        called_computation_ids=[2],
        backend_config=b'{"fusion_backend_config":{"kind":"__triton"}}',
    )
    fusion.metadata.op_name = "XlaModule:jit(f)/block:"

    index = hlo_op_loader.HloIndex(
        {"NO_MODULE": sentinel, "jit_step(9)": empty, "jit_step(7)": proto}
    )
    self.assertTrue(index.has_protos)
    self.assertTrue(index.has_module(None, "jit_step"))
    info = index.lookup(None, "jit_step", "fusion.1")
    self.assertIsNotNone(info)
    self.assertEqual("transpose", info.fused_root_opcode)
    self.assertEqual("__triton", info.backend_fusion_kind)
    self.assertEqual("jit(f)/block", info.op_name)
    self.assertIn("custom-call", info.fused_opcodes)
    self.assertEqual(
        frozenset({"__cudnn$fmhaFwd"}), info.fused_custom_call_targets
    )

  def test_load_positive_op_events_handles_num_occurrences_and_raw_bytes(self):
    space = test_utils.new_space("h0")
    builder = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
    ops = builder.line("XLA Ops", timestamp_ns=2)
    builder.event(
        ops,
        "%a = f32[] add(%x, %y)",
        offset_ps=None,
        duration_ps=100,
        meta_stats={"hlo_category": "old", "blob": b"\x01\x02"},
        stats={"hlo_category": "new"},
    )
    builder.event(ops, "%b = f32[] add()", num_occurrences=0, duration_ps=50)
    builder.event(ops, "%c = f32[] add()", num_occurrences=1, duration_ps=50)
    builder.event(ops, "%d = f32[] add()", num_occurrences=5, duration_ps=50)
    builder.event(ops, "%e = f32[] add()", offset_ps=10, duration_ps=0)

    events = hlo_op_loader.load_positive_op_events(
        builder.plane,
        frozenset({"hlo_category"}),
        raw_bytes_stats=frozenset({"blob"}),
    )
    self.assertLen(events, 1)
    self.assertEqual(2000, events[0].start_ps)
    self.assertEqual("new", events[0].stats["hlo_category"])
    self.assertEqual(b"\x01\x02", events[0].stats["blob"])

  def test_gpu_virtual_stream_attribution_and_non_nesting(self):
    proto = test_utils.new_hlo("jit_gpu", module_id=5)
    sub = proto.hlo_module.computations.add(id=2, name="cb_body")
    sub_inst = sub.instructions.add(
        id=20, name="custom-call.1", opcode="custom-call"
    )
    sub_inst.metadata.op_name = "jit(f)/dense"
    main = proto.hlo_module.computations.add(id=1, name="main")
    main.instructions.add(id=10, name="fusion.2", opcode="fusion")
    main.instructions.add(
        id=11, name="command_buffer", opcode="call", called_computation_ids=[2]
    )
    table = hlo_op_loader.build_gpu_instruction_table({"jit_gpu(5)": proto})

    space = test_utils.new_space("g0")
    builder = test_utils.PlaneBuilder(space.planes.add(name="/device:GPU:0"))
    s1 = builder.line("Stream #1(Compute)")
    builder.event(
        s1,
        "fusion_2",
        offset_ps=0,
        duration_ps=1000,
        stats={"hlo_module": "jit_gpu", "program_id": 5},
    )
    builder.event(
        s1,
        "ampere_sgemm",
        offset_ps=100,
        duration_ps=200,
        stats={
            "hlo_op": "command_buffer",
            "hlo_module": "jit_gpu",
            "program_id": 5,
            "tf_op": "XlaModule:jit(f)/dense",
        },
    )
    s2 = builder.line("Stream #2(MemcpyH2D)")
    builder.event(s2, "MemcpyHtoD", offset_ps=0, duration_ps=500)

    events = hlo_op_loader.load_positive_op_events(
        builder.plane, frozenset(), gpu_table=table
    )
    self.assertLen(events, 2)
    self.assertEqual("fusion.2", events[0].display_name)
    self.assertEqual("custom-call.1", events[1].display_name)
    self.assertEqual("ampere_sgemm", events[1].kernel)
    self.assertEqual([1000, 200], hlo_op_loader.compute_self_times(events))

    modules = hlo_op_loader.load_module_events(builder.plane, gpu_ops=events)
    finder = hlo_op_loader.ModuleFinder(modules)
    self.assertEqual(
        ("jit_gpu", "5"),
        hlo_op_loader.resolve_event_program(events[0], finder),
    )

  def test_gpu_instruction_table_resolves_colliding_module_names(self):
    table = hlo_op_loader.build_gpu_instruction_table({
        "jit_gpu_1234567890": _make_gpu_hlo(11, "dot", sub_name="sub_a"),
        "jit_gpu(55).0123abcd": _make_gpu_hlo(12, "reduce"),
        "jit_gpu_plain": _make_gpu_hlo(77, "transpose"),
        "jit_gpu(88)": _make_gpu_hlo(88, "copy"),
        "jit_gpu(88).deadbeef": _make_gpu_hlo(89, "select"),
        "jit_gpu(91).deadbeef": _make_gpu_hlo(90, "negate"),
        "jit_gpu(91)": _make_gpu_hlo(91, "multiply"),
        "jit_gpu_9876543210": _make_gpu_hlo(99, "add", sub_name="sub_b"),
    })
    space = test_utils.new_space("g0")
    builder = test_utils.PlaneBuilder(space.planes.add(name="/device:GPU:0"))
    stream = builder.line("Stream #1(Compute)")
    for idx, pid in enumerate((1234567890, 55, 77, 88, 91, 9876543210)):
      builder.event(
          stream,
          "fusion_1",
          offset_ps=idx * 100,
          duration_ps=50,
          stats={"hlo_module": "jit_gpu", "program_id": pid},
      )
    builder.event(
        stream,
        "ampere_sgemm",
        offset_ps=600,
        duration_ps=50,
        stats={
            "hlo_op": "command_buffer",
            "hlo_module": "jit_gpu",
            "program_id": 1234567890,
            "tf_op": "XlaModule:jit(f)/shared",
        },
    )

    events = hlo_op_loader.load_positive_op_events(
        builder.plane, frozenset(), gpu_table=table
    )
    self.assertEqual(
        [
            "%fusion.1 = dot()",
            "%fusion.1 = reduce()",
            "%fusion.1 = transpose()",
            "%fusion.1 = copy()",
            "%fusion.1 = multiply()",
            "%fusion.1 = add()",
            "%sub_a = custom-call()",
        ],
        [event.name for event in events],
    )

  def test_gpu_instruction_table_skips_empty_module_name_and_key(self):
    unnamed = test_utils.new_hlo("", module_id=4)
    main = unnamed.hlo_module.computations.add(id=1, name="main")
    main.instructions.add(id=10, name="fusion.1", opcode="dot")
    table = hlo_op_loader.build_gpu_instruction_table(
        {"anon(4)": unnamed, "": unnamed}
    )
    self.assertNotIn("", table.instruction_map)
    self.assertNotIn("", table.call_subcomps)
    self.assertIn("anon(4)", table.instruction_map)

    space = test_utils.new_space("g0")
    builder = test_utils.PlaneBuilder(space.planes.add(name="/device:GPU:0"))
    stream = builder.line("Stream #1(Compute)")
    builder.event(stream, "fusion_1", offset_ps=0, duration_ps=50)
    events = hlo_op_loader.load_positive_op_events(
        builder.plane, frozenset(), gpu_table=table
    )
    self.assertEqual(["fusion_1"], [event.name for event in events])

  def test_gpu_attribution_wraps_signed_pid_and_keeps_empty_subcomps(self):
    signed_pid = -42
    unsigned_pid = str(signed_pid % (1 << 64))
    other = _make_gpu_hlo(99, "add", sub_name="sub_b")
    other.hlo_module.computations[1].instructions.add(
        id=21, name="", opcode="parameter"
    )
    table = hlo_op_loader.build_gpu_instruction_table({
        f"jit_gpu({unsigned_pid})": _make_gpu_hlo(11, "dot"),
        "jit_gpu(99)": other,
    })
    space = test_utils.new_space("g0")
    builder = test_utils.PlaneBuilder(space.planes.add(name="/device:GPU:0"))
    stream = builder.line("Stream #1(Compute)")
    builder.event(
        stream,
        "fusion_1",
        offset_ps=0,
        duration_ps=50,
        stats={"hlo_module": "jit_gpu", "program_id": signed_pid},
    )
    builder.event(
        stream,
        "ampere_sgemm",
        offset_ps=100,
        duration_ps=50,
        stats={
            "hlo_op": "command_buffer",
            "hlo_module": "jit_gpu",
            "program_id": signed_pid,
            "tf_op": "XlaModule:jit(f)/shared",
        },
    )
    builder.event(
        stream,
        "fusion_1",
        offset_ps=200,
        duration_ps=50,
        stats={"hlo_module": "jit_gpu", "program_id": "not-a-number"},
    )
    builder.event(
        stream,
        "ampere_sgemm",
        offset_ps=300,
        duration_ps=50,
        stats={
            "hlo_op": "command_buffer",
            "hlo_module": "jit_gpu",
            "program_id": 99,
            "tf_op": "XlaModule:jit(f)/shared",
        },
    )

    events = hlo_op_loader.load_positive_op_events(
        builder.plane, frozenset(), gpu_table=table
    )
    self.assertEqual(
        [
            "%fusion.1 = dot()",
            "ampere_sgemm",
            "%fusion.1 = add()",
            "%sub_b = custom-call()",
        ],
        [event.name for event in events],
    )
    modules = hlo_op_loader.load_module_events(builder.plane, gpu_ops=events)
    self.assertEqual(
        [f"jit_gpu({unsigned_pid})"], [mod.name for mod in modules]
    )
    finder = hlo_op_loader.ModuleFinder(modules)
    self.assertEqual(
        ("jit_gpu", unsigned_pid),
        hlo_op_loader.resolve_event_program(events[2], finder),
    )

  def test_list_device_planes_multihost_and_core_details_collision(self):
    s_a = test_utils.new_space("host_a")
    s_a.planes.add(name="/device:TPU:0")
    s_b = test_utils.new_space("host_b")
    s_b.planes.add(name="/device:TPU:0")
    planes = hlo_op_loader.list_device_planes(
        [("a.xplane.pb", s_a), ("b.xplane.pb", s_b)]
    )
    self.assertEqual(
        ["host_a//device:TPU:0", "host_b//device:TPU:0"],
        [dp.core_key for dp in planes],
    )

    r0 = test_utils.new_space("same")
    b0 = test_utils.PlaneBuilder(r0.planes.add(name="/device:TPU:0"))
    b0.set_stat(b0.plane.stats, "core_details", bytes([6 << 3, 2]))
    r1 = test_utils.new_space("same")
    b1 = test_utils.PlaneBuilder(r1.planes.add(name="/device:TPU:0"))
    b1.set_stat(b1.plane.stats, "core_details", bytes([6 << 3, 5]))
    collided = hlo_op_loader.list_device_planes(
        [("r0.xplane.pb", r0), ("r1.xplane.pb", r1)]
    )
    self.assertEqual(
        ["/device:TPU:2", "/device:TPU:5"],
        [dp.core_key for dp in collided],
    )

  def test_drop_suspect_events_removes_over_window_tail(self):
    space = test_utils.new_space("h0")
    env = test_utils.PlaneBuilder(space.planes.add(name="Task Environment"))
    env.set_stat(env.plane.stats, "profile_start_time", 100)
    env.set_stat(env.plane.stats, "profile_stop_time", 200)
    dev = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
    ops = dev.line("XLA Ops")
    dev.event(ops, "ok", offset_ps=0, duration_ps=1000)
    dev.event(ops, "bad", offset_ps=0, duration_ps=2_000_000_000_000)
    self.assertEqual(1, hlo_op_loader.drop_suspect_events(space))
    self.assertLen(ops.events, 1)

  def test_load_session_skips_empty_standalone_and_loads_embedded_hlo(self):
    run_dir = self.create_tempdir()
    space = test_utils.new_space("h0")
    embedded = _make_gpu_hlo(7, "dot")
    meta_plane = test_utils.PlaneBuilder(
        space.planes.add(name="/host:metadata")
    )
    entry = meta_plane.plane.event_metadata[1]
    entry.id = 1
    entry.name = "jit_gpu(7)"
    meta_plane.set_stat(entry.stats, "Hlo Proto", embedded.SerializeToString())
    run_dir.create_file(
        "h0.xplane.pb", content=space.SerializeToString(), mode="wb"
    )
    run_dir.create_file("empty_mod.hlo_proto.pb", content=b"", mode="wb")
    inactive = test_utils.new_hlo("inactive_mod", module_id=3)
    run_dir.create_file(
        "inactive_mod.hlo_proto.pb",
        content=inactive.SerializeToString(),
        mode="wb",
    )

    session = hlo_op_loader.load_session(run_dir.full_path)
    self.assertTrue(session.is_local)
    self.assertLen(session.traces, 1)
    self.assertEqual(["jit_gpu(7)"], list(session.hlo_protos))
    stream_hlos, fallback_stream = hlo_op_loader.open_session_stream(
        run_dir.full_path
    )
    self.assertEqual(["jit_gpu(7)"], list(stream_hlos))
    self.assertLen(list(fallback_stream), 1)

    standalone = _make_gpu_hlo(9, "add")
    run_dir.create_file(
        "jit_gpu(9).hlo_proto.pb",
        content=standalone.SerializeToString(),
        mode="wb",
    )
    hlo_protos, stream = hlo_op_loader.open_session_stream(run_dir.full_path)
    self.assertEqual(["inactive_mod", "jit_gpu(9)"], list(hlo_protos))
    self.assertLen(list(stream), 1)

  def test_load_session_remote_reads_sorted_hosts_once(self):
    space = test_utils.new_space("h0")
    client = _make_mock_client()
    client.is_local_session.return_value = False
    client.get_hosts.return_value = ["h1", "h0"]
    client.get_serialized_xspace.return_value = space.SerializeToString()
    with mock.patch.object(
        xprof_client, "get_client", autospec=True, return_value=client
    ):
      session = hlo_op_loader.load_session("remote-eager")

    self.assertFalse(session.is_local)
    self.assertEqual(
        ["h0.xplane.pb", "h1.xplane.pb"], [name for name, _ in session.traces]
    )
    self.assertEmpty(session.hlo_protos)
    self.assertEqual(2, client.get_serialized_xspace.call_count)


if __name__ == "__main__":
  absltest.main()
