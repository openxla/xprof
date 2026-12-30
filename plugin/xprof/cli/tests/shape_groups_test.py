"""Unit tests for proto-only shape-grouped self-time distributions."""

from collections.abc import Callable, Iterator, MutableSequence, Sequence
import gc
import math
import pathlib
from typing import Any
import weakref

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import shape_groups
from xprof.cli.internal.oss import xplane_proto

_F32 = 11
_TUPLE = 13
_BF16 = 16
_TOKEN = 17
_UNKNOWN_TYPE = 999


class _TrackedXSpace:
  """Weak-referenceable wrapper exposing only an XSpace's planes."""

  def __init__(self, inner: Any):
    self.planes = inner.planes


def _set_array_shape(
    shape: Any, element_type: int, dims: Sequence[int]
) -> None:
  shape.element_type = element_type
  shape.dimensions.extend(dims)


def _make_hlo_proto(module_name: str, *, with_comp: bool = True) -> Any:
  proto = shape_groups.hlo_proto_class()()
  proto.hlo_module.name = module_name
  if with_comp:
    comp = proto.hlo_module.computations.add()
    comp.id = 1
    comp.name = "main"
  return proto


def _add_inst(
    comp: Any,
    *,
    inst_id: int,
    name: str,
    opcode: str,
    operand_ids: Sequence[int] = (),
) -> Any:
  inst = comp.instructions.add()
  inst.id = inst_id
  inst.name = name
  inst.opcode = opcode
  inst.operand_ids.extend(operand_ids)
  return inst


def _embed_hlo(xspace: Any, key: str, proto: Any, *, meta_id: int = 1) -> None:
  meta_plane = None
  for plane in xspace.planes:
    if plane.name == "/host:metadata":
      meta_plane = plane
      break
  if meta_plane is None:
    meta_plane = xspace.planes.add()
    meta_plane.name = "/host:metadata"
    stat_meta = meta_plane.stat_metadata[1]
    stat_meta.id = 1
    stat_meta.name = "Hlo Proto"
  event_meta = meta_plane.event_metadata[meta_id]
  event_meta.id = meta_id
  event_meta.name = key
  stat = event_meta.stats.add()
  stat.metadata_id = 1
  stat.bytes_value = proto.SerializeToString()


def _add_event_meta(
    plane: Any, meta_id: int, name: str, *, display_name: str = ""
) -> Any:
  meta = plane.event_metadata[meta_id]
  meta.id = meta_id
  meta.name = name
  meta.display_name = display_name
  return meta


def _add_stat_meta(plane: Any, stat_id: int, name: str) -> None:
  meta = plane.stat_metadata[stat_id]
  meta.id = stat_id
  meta.name = name


def _make_single_op_xspace(
    durations_ps: Sequence[int], *, module_name: str = "jit_step(42)"
) -> Any:
  xspace = xplane_proto.xspace_class()()
  plane = xspace.planes.add()
  plane.name = "/device:TPU:0"
  _add_event_meta(plane, 1, module_name)
  _add_event_meta(plane, 2, "%dot.1 = bf16[4,4] dot(%p0, %p1)")
  ops_line = plane.lines.add()
  ops_line.name = "XLA Ops"
  cursor = 0
  for duration_ps in durations_ps:
    event = ops_line.events.add()
    event.metadata_id = 2
    event.offset_ps = cursor
    event.duration_ps = duration_ps
    cursor += max(duration_ps, 1) + 10
  mod_line = plane.lines.add()
  mod_line.name = "XLA Modules"
  mod_event = mod_line.events.add()
  mod_event.metadata_id = 1
  mod_event.offset_ps = 0
  mod_event.duration_ps = cursor + 10
  return xspace


def _make_dot_proto(module_name: str = "jit_step") -> Any:
  proto = _make_hlo_proto(module_name)
  comp = proto.hlo_module.computations[0]
  p0 = _add_inst(comp, inst_id=1, name="p0", opcode="parameter")
  _set_array_shape(p0.shape, _BF16, (4, 8))
  p1 = _add_inst(comp, inst_id=2, name="p1", opcode="parameter")
  _set_array_shape(p1.shape, _BF16, (8, 4))
  dot = _add_inst(
      comp, inst_id=3, name="dot.1", opcode="dot", operand_ids=(1, 2)
  )
  _set_array_shape(dot.shape, _BF16, (4, 4))
  return proto


def _make_fusion_proto(
    module_name: str, inst_name: str, width: int, *, module_id: int = 0
) -> Any:
  proto = _make_hlo_proto(module_name)
  proto.hlo_module.id = module_id
  comp = proto.hlo_module.computations[0]
  inst = _add_inst(comp, inst_id=1, name=inst_name, opcode="fusion")
  _set_array_shape(inst.shape, _F32, (width,))
  return proto


def _make_gpu_kernel_xspace(
    kernel_name: str,
    *,
    program_id: int | str | None = None,
    hlo_module: str | None = None,
    hlo_op: str | None = None,
) -> Any:
  xspace = xplane_proto.xspace_class()()
  plane = xspace.planes.add()
  plane.name = "/device:GPU:0"
  _add_stat_meta(plane, 1, "hlo_module")
  _add_stat_meta(plane, 2, "program_id")
  _add_stat_meta(plane, 3, "hlo_op")
  meta = _add_event_meta(plane, 1, kernel_name)
  if hlo_module is not None:
    stat = meta.stats.add()
    stat.metadata_id = 1
    stat.str_value = hlo_module
  if program_id is not None:
    pid_stat = meta.stats.add()
    pid_stat.metadata_id = 2
    if isinstance(program_id, str):
      pid_stat.str_value = program_id
    elif program_id < 0:
      pid_stat.int64_value = program_id
    else:
      pid_stat.uint64_value = program_id
  if hlo_op is not None:
    op_stat = meta.stats.add()
    op_stat.metadata_id = 3
    op_stat.str_value = hlo_op
  stream = plane.lines.add()
  stream.name = "Stream #1"
  event = stream.events.add()
  event.metadata_id = 1
  event.offset_ps = 0
  event.duration_ps = 100
  return xspace


class ShapeGroupsTest(parameterized.TestCase):

  def test_empty_session_sets_all_null_reasons(self):
    result = shape_groups.compute_shape_groups([])
    self.assertEqual(0, result["group_count"])
    self.assertEmpty(result["groups"])
    self.assertFalse(result["has_hlo_proto"])
    self.assertIsNone(result["unshaped_fraction"])
    self.assertIsNone(result["top_by_cov"])
    self.assertIsNone(result["top_by_cov_all"])
    self.assertEqual(
        {
            "null_reasons": {
                "unshaped_fraction": (
                    "no_busy_time: no XLA Ops event has positive self time"
                ),
                "top_by_cov": (
                    "no_shaped_groups: no event resolved to an HLO proto shape"
                ),
                "top_by_cov_all": (
                    "no_shaped_groups: no event resolved to an HLO proto shape"
                ),
            }
        },
        result.get("meta"),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="count_10_high_cov_not_flagged",
          durations_ps=[1] * 9 + [11],
          expected_cov=1.5,
          expected_high_variance=False,
          expect_top_by_cov=False,
      ),
      dict(
          testcase_name="count_11_high_cov_flagged",
          durations_ps=[1] * 10 + [100],
          expected_cov=math.sqrt(8.1),
          expected_high_variance=True,
          expect_top_by_cov=True,
      ),
      dict(
          testcase_name="exact_cov_1_not_flagged",
          durations_ps=[1] * 12 + [6] * 3,
          expected_cov=1.0,
          expected_high_variance=False,
          expect_top_by_cov=True,
      ),
      dict(
          testcase_name="just_above_cov_1_flagged",
          durations_ps=[1] * 12 + [6, 6, 7],
          expected_cov=math.sqrt(1034 / 961),
          expected_high_variance=True,
          expect_top_by_cov=True,
      ),
  )
  def test_variance_thresholds_are_strict(
      self,
      durations_ps: Sequence[int],
      expected_cov: float,
      expected_high_variance: bool,
      expect_top_by_cov: bool,
  ):
    xspace = _make_single_op_xspace(durations_ps)
    _embed_hlo(xspace, "jit_step(42)", _make_dot_proto())
    result = shape_groups.compute_shape_groups([xspace])
    self.assertLen(result["groups"], 1)
    row = result["groups"][0]
    self.assertEqual(expected_high_variance, row["high_variance"])
    self.assertEqual(int(expected_high_variance), result["high_variance_count"])
    self.assertEqual(expected_cov, row["cov"])
    self.assertEqual(expect_top_by_cov, result["top_by_cov"] is not None)
    self.assertIsNotNone(result["top_by_cov_all"])

  def test_count_10_sets_no_eligible_null_reason_and_omits_when_eligible(self):
    xspace_10 = _make_single_op_xspace([1] * 9 + [11])
    _embed_hlo(xspace_10, "jit_step(42)", _make_dot_proto())
    res_10 = shape_groups.compute_shape_groups([xspace_10])
    self.assertEqual(
        {
            "null_reasons": {
                "top_by_cov": (
                    "no_group_above_min_count: no shape group has count > 10"
                )
            }
        },
        res_10.get("meta"),
    )

    xspace_15 = _make_single_op_xspace([1] * 12 + [6] * 3)
    _embed_hlo(xspace_15, "jit_step(42)", _make_dot_proto())
    res_15 = shape_groups.compute_shape_groups([xspace_15])
    self.assertNotIn("meta", res_15)
    self.assertEqual(2e-9, res_15["groups"][0]["mean_ms"])
    self.assertEqual(2e-9, res_15["groups"][0]["std_ms"])
    self.assertEqual(1e-9, res_15["groups"][0]["median_ms"])

  def test_tuple_formatting_and_no_space_between_operands(self):
    proto = _make_hlo_proto("jit_step")
    comp = proto.hlo_module.computations[0]
    p0 = _add_inst(comp, inst_id=1, name="p0", opcode="parameter")
    _set_array_shape(p0.shape, _F32, (2, 3))
    p1 = _add_inst(comp, inst_id=2, name="p1", opcode="parameter")
    _set_array_shape(p1.shape, _TOKEN, ())
    tup = _add_inst(
        comp, inst_id=3, name="tup.1", opcode="tuple", operand_ids=(1, 2)
    )
    tup.shape.element_type = _TUPLE
    _set_array_shape(tup.shape.tuple_shapes.add(), _F32, (2, 3))
    _set_array_shape(tup.shape.tuple_shapes.add(), _TOKEN, ())
    empty_tup = _add_inst(comp, inst_id=4, name="empty.1", opcode="tuple")
    empty_tup.shape.element_type = _TUPLE

    xspace = xplane_proto.xspace_class()()
    plane = xspace.planes.add()
    plane.name = "/device:TPU:0"
    _add_event_meta(plane, 1, "jit_step(7)")
    _add_event_meta(plane, 2, "%%tup.1 = wrong[9] tuple()")
    _add_event_meta(plane, 3, "empty.1")
    mod_line = plane.lines.add()
    mod_line.name = "XLA Modules"
    mod_ev = mod_line.events.add()
    mod_ev.metadata_id = 1
    mod_ev.offset_ps = 0
    mod_ev.duration_ps = 1000
    ops_line = plane.lines.add()
    ops_line.name = "XLA Ops"
    ev1 = ops_line.events.add()
    ev1.metadata_id = 2
    ev1.offset_ps = 0
    ev1.duration_ps = 200
    ev2 = ops_line.events.add()
    ev2.metadata_id = 3
    ev2.offset_ps = 300
    ev2.duration_ps = 100

    result = shape_groups.compute_shape_groups(
        [xspace], hlo_protos={"jit_step(7)": proto}
    )
    self.assertLen(result["groups"], 2)
    self.assertEqual(
        "f32[2,3],token[]->(f32[2,3], token[])",
        result["groups"][0]["shape_signature"],
    )
    self.assertEqual("tuple", result["groups"][0]["dtype"])
    self.assertEqual("tup.1", result["groups"][0]["example_instruction"])
    self.assertEqual("->()", result["groups"][1]["shape_signature"])
    self.assertEqual("tuple", result["groups"][1]["dtype"])

  def test_unshaped_reasons_and_no_module_sentinel(self):
    proto = _make_hlo_proto("jit_step")
    comp = proto.hlo_module.computations[0]
    _add_inst(comp, inst_id=1, name="no_shape", opcode="copy")
    bad_dtype = _add_inst(comp, inst_id=2, name="bad_dtype", opcode="copy")
    _set_array_shape(bad_dtype.shape, _UNKNOWN_TYPE, (4,))
    bad_op = _add_inst(
        comp, inst_id=3, name="bad_op", opcode="copy", operand_ids=(99,)
    )
    _set_array_shape(bad_op.shape, _F32, (4,))
    bad_tup = _add_inst(comp, inst_id=4, name="bad_tup", opcode="tuple")
    bad_tup.shape.element_type = _TUPLE
    bad_tup.shape.tuple_shapes.add()  # PRIMITIVE_TYPE_INVALID leaf.

    xspace = xplane_proto.xspace_class()()
    plane = xspace.planes.add()
    plane.name = "/device:TPU:0"
    _add_event_meta(plane, 1, "jit_step(1)")
    _add_event_meta(plane, 2, "other_mod(2)")
    _add_event_meta(plane, 3, "no_shape")
    _add_event_meta(plane, 4, "bad_dtype")
    _add_event_meta(plane, 5, "bad_op")
    _add_event_meta(plane, 6, "bad_tup")
    _add_event_meta(plane, 7, "absent_inst")
    mod_line = plane.lines.add()
    mod_line.name = "XLA Modules"
    m1 = mod_line.events.add()
    m1.metadata_id = 1
    m1.offset_ps = 0
    m1.duration_ps = 600
    m2 = mod_line.events.add()
    m2.metadata_id = 2
    m2.offset_ps = 700
    m2.duration_ps = 200
    ops_line = plane.lines.add()
    ops_line.name = "XLA Ops"
    for idx, meta_id in enumerate((3, 4, 5, 6, 7)):
      ev = ops_line.events.add()
      ev.metadata_id = meta_id
      ev.offset_ps = idx * 100
      ev.duration_ps = 50
    ev_other = ops_line.events.add()
    ev_other.metadata_id = 7
    ev_other.offset_ps = 750
    ev_other.duration_ps = 50

    result = shape_groups.compute_shape_groups(
        [xspace],
        hlo_protos={
            "jit_step(1)": proto,
            "NO_MODULE": _make_dot_proto("NO_MODULE"),
            "empty(9)": _make_hlo_proto("other_mod", with_comp=False),
        },
    )
    self.assertTrue(result["has_hlo_proto"])
    self.assertEqual(
        list(shape_groups.UNSHAPED_REASON_ORDER),
        list(result["unshaped_reasons"]),
    )
    self.assertEqual(
        0, result["unshaped_reasons"]["no_hlo_proto"]["event_count"]
    )
    self.assertEqual(1, result["unshaped_reasons"]["no_module"]["event_count"])
    self.assertEqual(
        1, result["unshaped_reasons"]["instruction_not_found"]["event_count"]
    )
    self.assertEqual(
        4, result["unshaped_reasons"]["missing_shape"]["event_count"]
    )
    self.assertEqual(1.0, result["unshaped_fraction"])

    # A zero-byte NO_MODULE.hlo_proto.pb sidecar keeps has_hlo_proto False.
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    (temp_dir / "NO_MODULE.hlo_proto.pb").write_bytes(b"")
    sentinel_res = shape_groups.compute_shape_groups(
        [xspace], session_dir=temp_dir
    )
    self.assertFalse(sentinel_res["has_hlo_proto"])
    self.assertEqual(
        6, sentinel_res["unshaped_reasons"]["no_hlo_proto"]["event_count"]
    )
    self.assertEqual(
        0, sentinel_res["unshaped_reasons"]["no_module"]["event_count"]
    )

  def test_num_occurrences_and_data_not_set_and_nesting(self):
    xspace = xplane_proto.xspace_class()()
    plane = xspace.planes.add()
    plane.name = "/device:TPU:0"
    _add_event_meta(plane, 1, "jit_step(42)")
    _add_event_meta(plane, 2, "dot.1")
    _add_event_meta(plane, 3, "p0")
    mod_line = plane.lines.add()
    mod_line.name = "XLA Modules"
    mod_ev = mod_line.events.add()
    mod_ev.metadata_id = 1
    mod_ev.offset_ps = 0
    mod_ev.duration_ps = 1000
    ops_line = plane.lines.add()
    ops_line.name = "XLA Ops"

    # DATA_NOT_SET event at implicit offset 0 stays in self time.
    data_not_set = ops_line.events.add()
    data_not_set.metadata_id = 2
    data_not_set.duration_ps = 100
    # Nested child inside [0, 100] reduces parent self time to 60.
    child = ops_line.events.add()
    child.metadata_id = 3
    child.offset_ps = 10
    child.duration_ps = 40
    # Aggregated events (0, 1, 4) are excluded from self time. Only 4 counts.
    for count, duration_ps in ((0, 50), (1, 50), (4, 50), (4, 0)):
      agg = ops_line.events.add()
      agg.metadata_id = 2
      agg.num_occurrences = count
      agg.duration_ps = duration_ps
    # Negative and zero duration events are dropped.
    neg = ops_line.events.add()
    neg.metadata_id = 2
    neg.offset_ps = 20
    neg.duration_ps = -10

    _embed_hlo(xspace, "jit_step(42)", _make_dot_proto())
    result = shape_groups.compute_shape_groups([xspace])
    self.assertEqual(1, result["num_occurrences_gt1_count"])
    self.assertEqual(2, result["shaped_event_count"])
    self.assertEqual(100 / 1e9, result["total_self_time_ms"])
    self.assertEqual(60 / 1e9, result["groups"][0]["sum_ms"])
    self.assertEqual(40 / 1e9, result["groups"][1]["sum_ms"])

  def test_gpu_streams_do_not_nest_and_count_memcpy_multi_occurrence(self):
    proto = _make_hlo_proto("gpu_mod")
    comp = proto.hlo_module.computations[0]
    p0 = _add_inst(comp, inst_id=1, name="p0", opcode="parameter")
    _set_array_shape(p0.shape, _F32, (8,))
    fus = _add_inst(
        comp, inst_id=2, name="fusion.1", opcode="fusion", operand_ids=(1,)
    )
    _set_array_shape(fus.shape, _F32, (8,))

    xspace = xplane_proto.xspace_class()()
    plane = xspace.planes.add()
    plane.name = "/device:GPU:0"
    _add_stat_meta(plane, 1, "hlo_module")
    _add_stat_meta(plane, 2, "program_id")
    k_meta = _add_event_meta(plane, 1, "fusion_1")
    s_mod = k_meta.stats.add()
    s_mod.metadata_id = 1
    s_mod.str_value = "gpu_mod"
    s_pid = k_meta.stats.add()
    s_pid.metadata_id = 2
    s_pid.uint64_value = 9
    _add_event_meta(plane, 2, "MemcpyHtoD")

    s1 = plane.lines.add()
    s1.name = "Stream #1"
    e1 = s1.events.add()
    e1.metadata_id = 1
    e1.offset_ps = 0
    e1.duration_ps = 100
    s2 = plane.lines.add()
    s2.name = "Stream #2"
    e2 = s2.events.add()
    e2.metadata_id = 1
    e2.offset_ps = 10
    e2.duration_ps = 40
    s3 = plane.lines.add()
    s3.name = "Stream #3(MemcpyH2D)"
    xfer = s3.events.add()
    xfer.metadata_id = 2
    xfer.offset_ps = 0
    xfer.duration_ps = 500
    xfer_agg = s3.events.add()
    xfer_agg.metadata_id = 2
    xfer_agg.num_occurrences = 4
    xfer_agg.duration_ps = 20

    _embed_hlo(xspace, "gpu_mod(9)", proto)
    result = shape_groups.compute_shape_groups([xspace])
    self.assertEqual(1, result["num_occurrences_gt1_count"])
    self.assertEqual(2, result["shaped_event_count"])
    self.assertEqual(0, result["unshaped_event_count"])
    self.assertEqual(140 / 1e9, result["total_self_time_ms"])
    self.assertEqual("fusion.1", result["groups"][0]["example_instruction"])

  @parameterized.named_parameters(
      dict(
          testcase_name="underscore_stem",
          first_key="gpu_mod_1000000001",
          second_key="gpu_mod_2000000002",
      ),
      dict(
          testcase_name="salted_key",
          first_key="gpu_mod(1000000001).deadbeef",
          second_key="gpu_mod(2000000002).cafebabe",
      ),
  )
  def test_gpu_name_collision_uses_fingerprint_alias(
      self, first_key: str, second_key: str
  ):
    xspace = _make_gpu_kernel_xspace(
        "fusion_1", program_id=1000000001, hlo_module="gpu_mod"
    )
    result = shape_groups.compute_shape_groups(
        [xspace],
        hlo_protos={
            first_key: _make_fusion_proto("gpu_mod", "fusion.1", 4),
            second_key: _make_fusion_proto("gpu_mod", "fusion.2", 8),
        },
    )
    self.assertEqual(1, result["shaped_event_count"])
    self.assertEqual("fusion.1", result["groups"][0]["example_instruction"])
    self.assertEqual("f32[4]", result["groups"][0]["result_shape"])

  def test_gpu_module_id_alias_yields_to_exact_key(self):
    # Module id alias resolves a short stem after a later same-name module.
    id_xspace = _make_gpu_kernel_xspace(
        "fusion_1", program_id=7, hlo_module="gpu_mod"
    )
    id_result = shape_groups.compute_shape_groups(
        [id_xspace],
        hlo_protos={
            "gpu_mod_7": _make_fusion_proto(
                "gpu_mod", "fusion.1", 4, module_id=7
            ),
            "gpu_mod_8": _make_fusion_proto(
                "gpu_mod", "fusion.2", 8, module_id=8
            ),
            "ref(7)": _make_fusion_proto("ref", "fusion.1", 4, module_id=7),
        },
    )
    self.assertEqual(1, id_result["shaped_event_count"])
    self.assertEqual("fusion.1", id_result["groups"][0]["example_instruction"])

    # Exact key wins over derived module id aliases in both sort orders.
    exact_xspace = _make_gpu_kernel_xspace(
        "fusion_2", program_id=20, hlo_module="gpu_mod"
    )
    exact_result = shape_groups.compute_shape_groups(
        [exact_xspace],
        hlo_protos={
            "a_mod": _make_fusion_proto("gpu_mod", "fusion.1", 4, module_id=20),
            "gpu_mod(20)": _make_fusion_proto(
                "gpu_mod", "fusion.2", 8, module_id=99
            ),
            "z_mod": _make_fusion_proto("gpu_mod", "fusion.1", 4, module_id=20),
        },
    )
    self.assertEqual(1, exact_result["shaped_event_count"])
    self.assertEqual(
        "fusion.2", exact_result["groups"][0]["example_instruction"]
    )

  def test_gpu_skips_empty_module_keys(self):
    # Empty key and empty hlo_module.name do not match a missing hlo_module.
    unmod_xspace = _make_gpu_kernel_xspace(
        "raw_kernel", program_id=9, hlo_op="other_op"
    )
    unmod_result = shape_groups.compute_shape_groups(
        [unmod_xspace],
        hlo_protos={
            "": _make_fusion_proto("", "fusion.1", 4),
            "unnamed(5)": _make_fusion_proto("", "fusion.1", 4),
            "real(9)": _make_fusion_proto("real", "other_op", 2),
        },
    )
    self.assertEqual(1, unmod_result["shaped_event_count"])
    self.assertEqual(
        "other_op", unmod_result["groups"][0]["example_instruction"]
    )

  def test_multi_host_paths_and_unique_bare_name_fallback(self):
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    xs0 = _make_single_op_xspace([100], module_name="jit_step")
    _embed_hlo(xs0, "jit_step(42)", _make_dot_proto())
    xs1 = _make_single_op_xspace([300], module_name="jit_step(42)")
    p0 = temp_dir / "host0.xplane.pb"
    p1 = temp_dir / "host1.xplane.pb"
    p0.write_bytes(xs0.SerializeToString())
    p1.write_bytes(xs1.SerializeToString())

    result = shape_groups.compute_shape_groups_from_paths(
        [p0, p1],
        session_dir=temp_dir,
        xspace_cls=xplane_proto.xspace_class(),
        hlo_proto_cls=shape_groups.hlo_proto_class(),
    )
    self.assertEqual(1, result["group_count"])
    self.assertEqual(2, result["groups"][0]["count"])
    self.assertEqual(2, result["groups"][0]["instruction_count"])
    self.assertEqual(400 / 1e9, result["total_self_time_ms"])

    # Duplicate bare module names disable the bare-name fallback.
    dup_res = shape_groups.compute_shape_groups(
        [xs0],
        hlo_protos={
            "jit_step(42)": _make_dot_proto(),
            "jit_step(43)": _make_dot_proto(),
        },
    )
    self.assertEqual(1, dup_res["unshaped_reasons"]["no_module"]["event_count"])

  def test_suspect_event_is_excluded(self):
    xspace = _make_single_op_xspace([1_000_000, 10_000_000_000_000])
    env_plane = xspace.planes.add()
    env_plane.name = "Task Environment"
    _add_stat_meta(env_plane, 1, "profile_start_time")
    _add_stat_meta(env_plane, 2, "profile_stop_time")
    s_start = env_plane.stats.add()
    s_start.metadata_id = 1
    s_start.uint64_value = 1_000_000_000
    s_stop = env_plane.stats.add()
    s_stop.metadata_id = 2
    s_stop.uint64_value = 2_000_000_000  # 1 s window -> 2 s limit.
    # Keep the module span within the window for the first event.
    xspace.planes[0].lines[1].events[0].duration_ps = 2_000_000
    _embed_hlo(xspace, "jit_step(42)", _make_dot_proto())

    result = shape_groups.compute_shape_groups([xspace])
    self.assertEqual(1, result["shaped_event_count"])
    self.assertEqual(0.001, result["total_self_time_ms"])

  def test_program_id_ignores_infinite_float_and_non_ascii_digits(self):
    inf_xspace = _make_single_op_xspace([100], module_name="jit_step(42)")
    plane = inf_xspace.planes[0]
    _add_stat_meta(plane, 1, "program_id")
    pid_stat = plane.lines[0].events[0].stats.add()
    pid_stat.metadata_id = 1
    pid_stat.double_value = float("inf")
    inf_result = shape_groups.compute_shape_groups(
        [inf_xspace],
        hlo_protos={
            "jit_step(42)": _make_dot_proto(),
            "jit_step(43)": _make_dot_proto(),
        },
    )
    self.assertEqual(1, inf_result["shaped_event_count"])

    unicode_xspace = _make_single_op_xspace(
        [100], module_name="jit_step(\u0661\u0662)"
    )
    unicode_result = shape_groups.compute_shape_groups(
        [unicode_xspace],
        hlo_protos={
            "jit_step(12)": _make_dot_proto(),
            "jit_step(13)": _make_dot_proto(),
        },
    )
    self.assertEqual(0, unicode_result["shaped_event_count"])
    self.assertEqual(
        1, unicode_result["unshaped_reasons"]["no_module"]["event_count"]
    )

  def test_primitive_dtype_labels_match_descriptor_enum(self):
    enum_desc = (
        shape_groups.hlo_proto_class().DESCRIPTOR.file.pool.FindEnumTypeByName(
            "xla.PrimitiveType"
        )
    )
    proto = _make_hlo_proto("jit_dtypes")
    comp = proto.hlo_module.computations[0]
    xspace = xplane_proto.xspace_class()()
    plane = xspace.planes.add()
    plane.name = "/device:TPU:0"
    _add_event_meta(plane, 1, "jit_dtypes(99)")
    ops_line = plane.lines.add()
    ops_line.name = "XLA Ops"

    expected_by_name: dict[str, tuple[str, str]] = {}
    entries = [(entry.name, entry.number) for entry in enum_desc.values]
    entries.append(("UNKNOWN", _UNKNOWN_TYPE))
    cursor = 0
    for idx, (enum_name, enum_number) in enumerate(entries, start=1):
      inst_name = f"op_{idx}"
      inst = _add_inst(comp, inst_id=idx, name=inst_name, opcode="parameter")
      inst.shape.element_type = enum_number
      if enum_name == "TUPLE":
        expected_by_name[inst_name] = ("tuple", "()")
      elif enum_name == "OPAQUE_TYPE":
        expected_by_name[inst_name] = ("opaque", "opaque[]")
      elif enum_name not in ("PRIMITIVE_TYPE_INVALID", "UNKNOWN"):
        label = enum_name.lower()
        inst.shape.dimensions.append(2)
        expected_by_name[inst_name] = (label, f"{label}[2]")
      _add_event_meta(plane, idx + 1, inst_name)
      event = ops_line.events.add()
      event.metadata_id = idx + 1
      event.offset_ps = cursor
      event.duration_ps = 100
      cursor += 110

    mod_line = plane.lines.add()
    mod_line.name = "XLA Modules"
    mod_event = mod_line.events.add()
    mod_event.metadata_id = 1
    mod_event.offset_ps = 0
    mod_event.duration_ps = cursor + 10

    result = shape_groups.compute_shape_groups(
        [xspace], hlo_protos={"jit_dtypes(99)": proto}
    )
    actual_by_name = {
        row["example_instruction"]: (row["dtype"], row["result_shape"])
        for row in result["groups"]
    }
    self.assertIn(("opaque", "opaque[]"), actual_by_name.values())
    self.assertIn(("tuple", "()"), actual_by_name.values())
    self.assertEqual(expected_by_name, actual_by_name)
    self.assertEqual(
        2, result["unshaped_reasons"]["missing_shape"]["event_count"]
    )

  def test_streaming_helpers_release_each_xspace_before_next(self):
    xs0 = _make_single_op_xspace([100], module_name="jit_step(42)")
    xs1 = _make_single_op_xspace([300], module_name="jit_step(42)")
    _embed_hlo(xs1, "jit_step(42)", _make_dot_proto())
    raw_hosts = (xs0.SerializeToString(), xs1.SerializeToString())
    xspace_cls = xplane_proto.xspace_class()

    def _make_stream(
        live_before_yield: MutableSequence[int],
    ) -> Iterator[_TrackedXSpace]:
      refs: list[weakref.ref[_TrackedXSpace]] = []
      for raw in raw_hosts:
        gc.collect()
        live_before_yield.append(sum(ref() is not None for ref in refs))
        wrapped = _TrackedXSpace(xspace_cls.FromString(raw))
        refs.append(weakref.ref(wrapped))
        yield wrapped
        del wrapped

    collect_live: list[int] = []
    embedded = shape_groups.collect_embedded_hlo_protos(
        _make_stream(collect_live),
        hlo_proto_cls=shape_groups.hlo_proto_class(),
    )
    fold_live: list[int] = []
    streamed = shape_groups.compute_shape_groups_from_stream(
        _make_stream(fold_live), hlo_protos=embedded
    )
    self.assertEqual([0, 0], collect_live)
    self.assertEqual([0, 0], fold_live)
    self.assertEqual(shape_groups.compute_shape_groups([xs0, xs1]), streamed)

    empty_result = shape_groups.compute_shape_groups_from_stream(
        (xspace_cls.FromString(raw) for raw in raw_hosts), hlo_protos={}
    )
    self.assertFalse(empty_result["has_hlo_proto"])
    self.assertEqual(
        2, empty_result["unshaped_reasons"]["no_hlo_proto"]["event_count"]
    )

  def test_tpu_core_details_skips_sparse_core_planes(self):
    xspace = xplane_proto.xspace_class()()

    def _add_tpu(index: int, *, with_agg: bool = False) -> Any:
      plane = xspace.planes.add()
      plane.name = f"/device:TPU:{index}"
      _add_stat_meta(plane, 1, "core_details")
      _add_event_meta(plane, 1, "jit_step(42)")
      _add_event_meta(plane, 2, "dot.1")
      ops_line = plane.lines.add()
      ops_line.name = "XLA Ops"
      event = ops_line.events.add()
      event.metadata_id = 2
      event.offset_ps = 0
      event.duration_ps = 100
      if with_agg:
        agg = ops_line.events.add()
        agg.metadata_id = 2
        agg.num_occurrences = 4
        agg.duration_ps = 50
      mod_line = plane.lines.add()
      mod_line.name = "XLA Modules"
      mod_event = mod_line.events.add()
      mod_event.metadata_id = 1
      mod_event.offset_ps = 0
      mod_event.duration_ps = 200
      return plane

    # CoreDetails field 7 (is_sparse_core) is varint tag 0x38.
    tpu0 = _add_tpu(0, with_agg=True)
    _add_stat_meta(tpu0, 3, "other")
    tpu0.stats.add().metadata_id = 3
    st0 = tpu0.stats.add()
    st0.metadata_id = 1
    st0.bytes_value = b"\x38\x01"

    st1 = _add_tpu(1).stats.add()
    st1.metadata_id = 1
    st1.str_value = "\x38\x01"

    tpu2 = _add_tpu(2)
    _add_stat_meta(tpu2, 2, "\x38\x01")
    st2 = tpu2.stats.add()
    st2.metadata_id = 1
    st2.ref_value = 2

    st3 = _add_tpu(3, with_agg=True).stats.add()
    st3.metadata_id = 1
    st3.bytes_value = b"\x38\x00"

    tpu4 = _add_tpu(4)
    st4_a = tpu4.stats.add()
    st4_a.metadata_id = 1
    st4_a.bytes_value = b"\x38\x01"
    st4_b = tpu4.stats.add()
    st4_b.metadata_id = 1
    st4_b.ref_value = 99

    st5 = _add_tpu(5).stats.add()
    st5.metadata_id = 1
    st5.int64_value = 1

    st6 = _add_tpu(6).stats.add()
    st6.metadata_id = 1
    st6.bytes_value = b"\x38"

    with self.assertLogs(level="WARNING") as logs:
      result = shape_groups.compute_shape_groups(
          [xspace], hlo_protos={"jit_step(42)": _make_dot_proto()}
      )
    self.assertIn("core_details", "\n".join(logs.output))
    self.assertEqual(4, result["shaped_event_count"])
    self.assertEqual(1, result["num_occurrences_gt1_count"])
    self.assertEqual(400 / 1e9, result["total_self_time_ms"])

  @parameterized.named_parameters(
      dict(
          testcase_name="empty_proto_name_matches_bare_key",
          proto_key="gpu_mod(42)",
          proto_name="",
          event_module="gpu_mod",
      ),
      dict(
          testcase_name="suffixed_proto_name_matches_bare_event",
          proto_key="alias_key(42)",
          proto_name="gpu_mod(42)",
          event_module="gpu_mod",
      ),
      dict(
          testcase_name="suffixed_event_matches_bare_proto",
          proto_key="gpu_mod",
          proto_name="gpu_mod",
          event_module="gpu_mod(42)",
      ),
  )
  def test_gpu_bare_module_fallback(
      self, proto_key: str, proto_name: str, event_module: str
  ):
    xspace = _make_gpu_kernel_xspace("fusion_1", hlo_module=event_module)
    result = shape_groups.compute_shape_groups(
        [xspace],
        hlo_protos={proto_key: _make_fusion_proto(proto_name, "fusion.1", 4)},
    )
    self.assertEqual(1, result["shaped_event_count"])
    self.assertEqual("fusion.1", result["groups"][0]["example_instruction"])

  def test_gpu_unsigned_program_id_and_non_numeric_token(self):
    u64_key = f"gpu_mod({(-5) % (1 << 64)})"
    neg_xspace = _make_gpu_kernel_xspace(
        "fusion_1", program_id=-5, hlo_module="gpu_mod"
    )
    neg_result = shape_groups.compute_shape_groups(
        [neg_xspace],
        hlo_protos={
            u64_key: _make_fusion_proto("gpu_mod", "fusion.1", 4),
            "gpu_mod(2)": _make_fusion_proto("gpu_mod", "fusion.2", 8),
        },
    )
    self.assertEqual(1, neg_result["shaped_event_count"])
    self.assertEqual("fusion.1", neg_result["groups"][0]["example_instruction"])
    self.assertEqual("f32[4]", neg_result["groups"][0]["result_shape"])

    # Non-digit parens and non-numeric program_id tokens stay intact.
    tag_xspace = _make_gpu_kernel_xspace(
        "fusion_1", program_id="tag", hlo_module="f(x)"
    )
    tag_result = shape_groups.compute_shape_groups(
        [tag_xspace],
        hlo_protos={
            "f(x)": _make_fusion_proto("other", "fusion.2", 8),
            "f(x)(tag)": _make_fusion_proto("f", "fusion.1", 6),
        },
    )
    self.assertEqual(1, tag_result["shaped_event_count"])
    self.assertEqual("fusion.1", tag_result["groups"][0]["example_instruction"])

  def test_gpu_call_subcomps_skip_empty_name_and_stay_in_matched_module(self):
    proto_with_call = _make_hlo_proto("gpu_mod")
    main_comp = proto_with_call.hlo_module.computations[0]
    call_inst = _add_inst(main_comp, inst_id=1, name="call_op", opcode="call")
    call_inst.called_computation_ids.append(2)
    _set_array_shape(call_inst.shape, _F32, (4,))
    sub_comp = proto_with_call.hlo_module.computations.add()
    sub_comp.id = 2
    sub_comp.name = "body"
    unnamed = _add_inst(sub_comp, inst_id=10, name="", opcode="copy")
    unnamed.metadata.op_name = "scope"
    _set_array_shape(unnamed.shape, _F32, (1,))
    inner = _add_inst(sub_comp, inst_id=11, name="inner.1", opcode="fusion")
    _set_array_shape(inner.shape, _F32, (8,))

    call_xspace = _make_gpu_kernel_xspace(
        "prefix_inner.1_suffix",
        program_id=2,
        hlo_module="gpu_mod",
        hlo_op="call_op",
    )
    call_result = shape_groups.compute_shape_groups(
        [call_xspace], hlo_protos={"gpu_mod(2)": proto_with_call}
    )
    self.assertEqual(1, call_result["shaped_event_count"])
    self.assertEqual("inner.1", call_result["groups"][0]["example_instruction"])

    # An empty call_subcomps map on gpu_mod(1) must not fall through to
    # gpu_mod(2) via the shared bare "gpu_mod" key.
    proto_no_call = _make_hlo_proto("gpu_mod")
    no_call_comp = proto_no_call.hlo_module.computations[0]
    plain_call = _add_inst(
        no_call_comp, inst_id=1, name="call_op", opcode="call"
    )
    _set_array_shape(plain_call.shape, _F32, (4,))
    plain_inner = _add_inst(
        no_call_comp, inst_id=2, name="inner.1", opcode="fusion"
    )
    _set_array_shape(plain_inner.shape, _F32, (8,))

    leak_xspace = _make_gpu_kernel_xspace(
        "prefix_inner.1_suffix",
        program_id=1,
        hlo_module="gpu_mod",
        hlo_op="call_op",
    )
    leak_result = shape_groups.compute_shape_groups(
        [leak_xspace],
        hlo_protos={
            "gpu_mod(1)": proto_no_call,
            "gpu_mod(2)": proto_with_call,
        },
    )
    self.assertEqual(1, leak_result["shaped_event_count"])
    self.assertEqual("call_op", leak_result["groups"][0]["example_instruction"])
    self.assertEqual("f32[4]", leak_result["groups"][0]["result_shape"])

  def test_gpu_suffixed_module_coalesces_same_pid_and_splits_distinct(self):
    xspace = xplane_proto.xspace_class()()
    plane = xspace.planes.add()
    plane.name = "/device:GPU:0"
    _add_stat_meta(plane, 1, "hlo_module")
    _add_stat_meta(plane, 2, "program_id")
    stream = plane.lines.add()
    stream.name = "Stream #1"
    events = (
        ("gpu_mod(42)", 42, 0),
        ("gpu_mod", None, 200),
        ("gpu_mod(42)", None, 400),
        ("gpu_mod(99)", None, 600),
        ("gpu_mod", None, 20_000_000_000),
        ("gpu_mod(99)", None, 20_000_000_200),
    )
    for idx, (mod_label, pid, offset_ps) in enumerate(events, start=1):
      meta = _add_event_meta(plane, idx, "fusion_1")
      mod_stat = meta.stats.add()
      mod_stat.metadata_id = 1
      mod_stat.str_value = mod_label
      if pid is not None:
        pid_stat = meta.stats.add()
        pid_stat.metadata_id = 2
        pid_stat.uint64_value = pid
      event = stream.events.add()
      event.metadata_id = idx
      event.offset_ps = offset_ps
      event.duration_ps = 100

    result = shape_groups.compute_shape_groups(
        [xspace],
        hlo_protos={
            "gpu_mod(42)": _make_fusion_proto("gpu_mod", "fusion.1", 4),
            "gpu_mod(99)": _make_fusion_proto("gpu_mod", "fusion.1", 8),
        },
    )
    self.assertEqual(0, result["unshaped_event_count"])
    by_shape = {
        row["result_shape"]: (row["count"], row["instruction_count"])
        for row in result["groups"]
    }
    self.assertEqual({"f32[4]": (3, 1), "f32[8]": (3, 1)}, by_shape)

  @parameterized.named_parameters(
      dict(
          testcase_name="no_module_sentinel",
          filename="NO_MODULE.hlo_proto.pb",
          make_payload=lambda: b"",
      ),
      dict(
          testcase_name="corrupt_proto",
          filename="jit_step(42).hlo_proto.pb",
          make_payload=lambda: b"\xff\xff\xff",
      ),
      dict(
          testcase_name="empty_computations",
          filename="jit_step(42).hlo_proto.pb",
          make_payload=lambda: _make_hlo_proto(
              "jit_step", with_comp=False
          ).SerializeToString(),
      ),
  )
  def test_unusable_standalone_hlo_falls_back_to_embedded(
      self, filename: str, make_payload: Callable[[], bytes]
  ):
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    (temp_dir / filename).write_bytes(make_payload())
    xspace = _make_single_op_xspace([100])
    _embed_hlo(xspace, "jit_step(42)", _make_dot_proto())
    result = shape_groups.compute_shape_groups([xspace], session_dir=temp_dir)
    self.assertTrue(result["has_hlo_proto"])
    self.assertEqual(1, result["shaped_event_count"])

  def test_usable_standalone_hlo_wins_over_embedded(self):
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    standalone = _make_fusion_proto("jit_step", "dot.1", 4)
    (temp_dir / "jit_step(42).hlo_proto.pb").write_bytes(
        standalone.SerializeToString()
    )
    xspace = _make_single_op_xspace([100])
    _embed_hlo(
        xspace, "jit_step(42)", _make_fusion_proto("jit_step", "dot.1", 8)
    )
    result = shape_groups.compute_shape_groups([xspace], session_dir=temp_dir)
    self.assertEqual(1, result["shaped_event_count"])
    self.assertEqual("f32[4]", result["groups"][0]["result_shape"])


if __name__ == "__main__":
  absltest.main()
