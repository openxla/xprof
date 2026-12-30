# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
"""Unit tests for trace_diff_coverage_loader and OSS ordered diff_sessions."""

from collections.abc import Iterator, Sequence
import gc
import json
from typing import Any
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import parameterized

from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import trace_diff_coverage_loader
from xprof.cli.internal.oss import xplane_proto
try:
  from xprof.cli.tests import op_category_test_utils as test_utils
except ImportError:  # A wheel install: pytest puts tests/ on sys.path.
  import op_category_test_utils as test_utils
from xprof.cli.tools.oss import diff_sessions_tool

_F32 = 11
_MS = 1_000_000_000
_EPOCH_NS = 1_700_000_000_000_000_000
_ONE_SEC_NS = 1_000_000_000


class _FakeRpcError(Exception):
  pass


_FakeRpcError.__name__ = "RPCException"


class _TrackedSpace:
  """Weak-referenceable wrapper around an XSpace message's planes."""

  def __init__(self, space: Any):
    self.planes = space.planes


def _build_dot_hlo_bytes(
    *,
    dot_name: str,
    dot_dims: Sequence[int] | None,
    dot_scope: str,
    add_scope: str = "jit(f)/bias",
) -> bytes:
  """Serializes an HloProto with two parameters, one dot, and one add."""
  proto = test_utils.new_hlo("jit_step", module_id=7)
  comp = proto.hlo_module.computations.add(id=1, name="main")
  for param_id in (1, 2):
    param = comp.instructions.add(
        id=param_id, name=f"p{param_id}", opcode="parameter"
    )
    if dot_dims is not None:
      param.shape.element_type = _F32
      param.shape.dimensions.extend(dot_dims)
  dot = comp.instructions.add(id=3, name=dot_name, opcode="dot")
  dot.operand_ids.extend([1, 2])
  dot.metadata.op_name = dot_scope
  if dot_dims is not None:
    dot.shape.element_type = _F32
    dot.shape.dimensions.extend(dot_dims)
  add = comp.instructions.add(id=4, name="add.1", opcode="add")
  add.metadata.op_name = add_scope
  return proto.SerializeToString()


def _build_tpu_space_bytes(
    *,
    dot_name: str,
    dot_ms: int,
    add_ms: int = 0,
    include_container: bool = False,
    include_aggregated: bool = False,
) -> bytes:
  """Serializes a single-core TPU XSpace with one module, a dot, and an add."""
  space = test_utils.new_space("host0")
  builder = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
  total_ps = (dot_ms + add_ms) * _MS
  modules = builder.line("XLA Modules")
  builder.event(modules, "jit_step(7)", offset_ps=0, duration_ps=total_ps)
  ops = builder.line("XLA Ops")
  if include_container:
    builder.event(
        ops,
        "%while.1 = () while()",
        display_name="while.1",
        offset_ps=0,
        duration_ps=total_ps,
    )
  builder.event(
      ops,
      f"%{dot_name} = f32[] dot(%p1, %p2)",
      display_name=dot_name,
      offset_ps=0,
      duration_ps=dot_ms * _MS,
  )
  if add_ms > 0:
    builder.event(
        ops,
        "%add.1 = f32[] add(%p1, %p2)",
        display_name="add.1",
        offset_ps=dot_ms * _MS,
        duration_ps=add_ms * _MS,
    )
  if include_aggregated:
    builder.event(
        ops,
        f"%{dot_name} = f32[] dot(%p1, %p2)",
        display_name=dot_name,
        duration_ps=9 * _MS,
        num_occurrences=4,
    )
  return space.SerializeToString()


def _build_gpu_space_bytes(
    *, collective_kernel: str, gemm_ms: int, include_aggregated: bool = False
) -> bytes:
  """Serializes a GPU XSpace with one NCCL kernel and one GEMM kernel."""
  space = test_utils.new_space("gpu0")
  builder = test_utils.PlaneBuilder(space.planes.add(name="/device:GPU:0"))
  stream = builder.line("Stream #1(Compute)")
  builder.event(
      stream,
      collective_kernel,
      offset_ps=0,
      duration_ps=_MS,
      stats={"tf_op": "XlaModule:"},
  )
  builder.event(
      stream,
      "ampere_sgemm_128",
      offset_ps=_MS,
      duration_ps=gemm_ms * _MS,
      stats={"hlo_op": "fusion.1", "tf_op": "XlaModule:"},
  )
  if include_aggregated:
    builder.event(
        stream,
        "ampere_sgemm_128",
        duration_ps=5 * _MS,
        num_occurrences=3,
    )
  return space.SerializeToString()


def _build_dot_planes_bytes(
    hostname: str,
    planes: Sequence[tuple[str, str, int, int]],
    *,
    profile_start_ns: int | None = None,
    timestamp_ns: int = 0,
    empty_primary: bool = False,
) -> bytes:
  """Serializes a TPU XSpace with one dot event per (plane, name, ps, ms)."""
  space = test_utils.new_space(hostname)
  if profile_start_ns is not None:
    env = test_utils.PlaneBuilder(space.planes.add(name="Task Environment"))
    env.set_stat(env.plane.stats, "profile_start_time", profile_start_ns)
  if empty_primary:
    space.planes.add(name="/device:TPU:0")
  for plane_name, dot_name, offset_ps, duration_ms in planes:
    builder = test_utils.PlaneBuilder(space.planes.add(name=plane_name))
    builder.event(
        builder.line("XLA Ops", timestamp_ns=timestamp_ns),
        "%x = f32[] dot(%a, %b)",
        display_name=dot_name,
        offset_ps=offset_ps,
        duration_ps=duration_ms * _MS,
    )
  return space.SerializeToString()


def _build_two_dot_candidate_bytes() -> bytes:
  """Serializes a single-plane TPU candidate with dot.c1 (2 ms), dot.c2 (10)."""
  space = test_utils.new_space("cand0")
  builder = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
  ops = builder.line("XLA Ops")
  builder.event(
      ops,
      "%x = f32[] dot(%a, %b)",
      display_name="dot.c1",
      offset_ps=10,
      duration_ps=2 * _MS,
  )
  builder.event(
      ops,
      "%y = f32[] dot(%a, %b)",
      display_name="dot.c2",
      offset_ps=3 * _MS,
      duration_ps=10 * _MS,
  )
  return space.SerializeToString()


def _anchor_order_rows(
    side: Any,
) -> list[tuple[str, int, int]]:
  """Returns (name, plane_rank, first_start_ps) for each anchor in `side`."""
  rows: list[tuple[str, int, int]] = []
  for anchor in side.anchors:
    rank, first_ps, _, _, _ = anchor.order_key
    rows.append((anchor.name, rank, first_ps))
  return rows


class TraceDiffCoverageLoaderTest(parameterized.TestCase):

  def _write_tpu_dir(
      self,
      *,
      dot_name: str,
      dot_dims: Sequence[int] | None,
      dot_scope: str,
      dot_ms: int,
      add_ms: int = 0,
      include_container: bool = False,
      include_aggregated: bool = False,
  ) -> str:
    run_dir = self.create_tempdir()
    run_dir.create_file(
        "host0.xplane.pb",
        content=_build_tpu_space_bytes(
            dot_name=dot_name,
            dot_ms=dot_ms,
            add_ms=add_ms,
            include_container=include_container,
            include_aggregated=include_aggregated,
        ),
        mode="wb",
    )
    run_dir.create_file(
        "jit_step(7).hlo_proto.pb",
        content=_build_dot_hlo_bytes(
            dot_name=dot_name, dot_dims=dot_dims, dot_scope=dot_scope
        ),
        mode="wb",
    )
    run_dir.create_file("NO_MODULE.hlo_proto.pb", content=b"", mode="wb")
    return run_dir.full_path

  def test_tpu_ordered_diff_matches_scope_shape_and_drops_noise(self):
    base_dir = self._write_tpu_dir(
        dot_name="dot.1",
        dot_dims=(4, 4),
        dot_scope="jit(f)/mlp",
        dot_ms=6,
        add_ms=2,
        include_container=True,
        include_aggregated=True,
    )
    opt_dir = self._write_tpu_dir(
        dot_name="dot.9",
        dot_dims=(4, 4),
        dot_scope="jit(f)/mlp",
        dot_ms=4,
        add_ms=2,
    )

    payload = json.loads(
        diff_sessions_tool.diff_sessions(
            baseline_session_id=base_dir,
            optimized_session_id=opt_dir,
            align="ordered",
        )
    )

    self.assertEqual(1, payload["matched_anchor_count"])
    self.assertEqual(0, payload["unmatched_baseline_anchor_count"])
    self.assertEqual(0, payload["unmatched_candidate_anchor_count"])
    self.assertLen(payload["anchor_pairs"], 1)
    pair = payload["anchor_pairs"][0]
    self.assertEqual("scope+shape", pair["tier"])
    self.assertAlmostEqual(-2.0, pair["delta_ms"], places=12)
    self.assertLen(payload["scope_regions"], 1)
    self.assertEqual("jit(f)/bias", payload["scope_regions"][0]["scope"])
    self.assertEqual("scope_rollup", payload["scope_regions"][0]["tier"])
    summary = payload["summary"]
    self.assertIsNotNone(summary)
    self.assertAlmostEqual(14.0, summary["combined_total_ms"], places=12)
    self.assertAlmostEqual(10.0 / 14.0, summary["scope_shape_share"], places=12)
    self.assertAlmostEqual(4.0 / 14.0, summary["scope_rollup_share"], places=12)

  def test_tpu_shaped_mismatch_stays_unmatched(self):
    base_dir = self._write_tpu_dir(
        dot_name="dot.1", dot_dims=(4, 4), dot_scope="jit(f)/a", dot_ms=3
    )
    opt_dir = self._write_tpu_dir(
        dot_name="dot.2", dot_dims=(8, 8), dot_scope="jit(f)/b", dot_ms=5
    )

    payload = json.loads(
        diff_sessions_tool.diff_sessions(
            baseline_session_id=base_dir,
            optimized_session_id=opt_dir,
            align="ordered",
        )
    )

    self.assertEqual(0, payload["matched_anchor_count"])
    self.assertEqual(1, payload["unmatched_baseline_anchor_count"])
    self.assertEqual(1, payload["unmatched_candidate_anchor_count"])
    self.assertAlmostEqual(
        1.0, payload["summary"]["unmatched_share"], places=12
    )

  def test_tpu_unset_shape_field_allows_class_tier(self):
    base_dir = self._write_tpu_dir(
        dot_name="dot.1", dot_dims=None, dot_scope="jit(f)/a", dot_ms=3
    )
    opt_dir = self._write_tpu_dir(
        dot_name="dot.2", dot_dims=(8, 8), dot_scope="jit(f)/b", dot_ms=5
    )

    payload = json.loads(
        diff_sessions_tool.diff_sessions(
            baseline_session_id=base_dir,
            optimized_session_id=opt_dir,
            align="ordered",
        )
    )

    self.assertEqual(1, payload["matched_anchor_count"])
    self.assertEqual("class", payload["anchor_pairs"][0]["tier"])
    self.assertAlmostEqual(1.0, payload["summary"]["class_share"], places=12)

  def test_primary_plane_skips_sparse_core(self):
    space = test_utils.new_space("host0")
    sc = test_utils.PlaneBuilder(
        space.planes.add(name="/device:TPU:0 SparseCore 0")
    )
    sc.event(sc.line("XLA Ops"), "%dot.sc = f32[] dot()", duration_ps=_MS)
    tpu0 = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
    tpu0.event(
        tpu0.line("XLA Ops"),
        "%dot.primary = f32[] dot()",
        offset_ps=500,
        duration_ps=_MS,
    )
    tpu1 = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:1"))
    tpu1.event(
        tpu1.line("XLA Ops"),
        "%dot.secondary = f32[] dot()",
        offset_ps=10,
        duration_ps=_MS,
    )
    side = trace_diff_coverage_loader.extract_side_from_traces(
        [("host0.xplane.pb", space)]
    )
    self.assertEqual(
        ["dot.primary", "dot.secondary"],
        [anchor.name for anchor in side.anchors],
    )
    self.assertEqual(0, side.anchors[0].order_key[0])
    self.assertEqual(1, side.anchors[1].order_key[0])

  def test_primary_plane_keeps_empty_leading_core(self):
    empty_lead = test_utils.new_space("host0")
    empty_lead.planes.add(name="/device:TPU:0")
    second = test_utils.PlaneBuilder(
        empty_lead.planes.add(name="/device:TPU:1")
    )
    second.event(
        second.line("XLA Ops"), "%dot.only = f32[] dot()", duration_ps=_MS
    )
    lead_side = trace_diff_coverage_loader.extract_side_from_traces(
        [("host0.xplane.pb", empty_lead)]
    )
    self.assertLen(lead_side.anchors, 1)
    self.assertEqual(1, lead_side.anchors[0].order_key[0])

  def test_primary_plane_follows_unsorted_xspace_plane_order(self):
    base_dir = self.create_tempdir()
    base_dir.create_file(
        "host0.xplane.pb",
        content=_build_dot_planes_bytes(
            "host0",
            (
                ("/device:TPU:1", "dot.tpu1", 500, 1),
                ("/device:TPU:0", "dot.tpu0", 10, 4),
            ),
        ),
        mode="wb",
    )
    cand_dir = self.create_tempdir()
    cand_dir.create_file(
        "host0.xplane.pb", content=_build_two_dot_candidate_bytes(), mode="wb"
    )
    session = hlo_op_loader.load_session(base_dir.full_path)
    side = trace_diff_coverage_loader.extract_side_from_traces(session.traces)
    self.assertEqual(
        [("dot.tpu1", 0), ("dot.tpu0", 1)],
        [(anchor.name, anchor.order_key[0]) for anchor in side.anchors],
    )
    payload = json.loads(
        diff_sessions_tool.diff_sessions(
            baseline_session_id=base_dir.full_path,
            optimized_session_id=cand_dir.full_path,
            align="ordered",
        )
    )
    self.assertEqual(
        [("dot.tpu0", "dot.c2", 6.0), ("dot.tpu1", "dot.c1", 1.0)],
        [
            (row["baseline_name"], row["candidate_name"], row["delta_ms"])
            for row in payload["anchor_pairs"]
        ],
    )

  def test_primary_plane_follows_file_name_order_over_hostname(self):
    base_dir = self.create_tempdir()
    base_dir.create_file(
        "rank0.xplane.pb",
        content=_build_dot_planes_bytes(
            "z_host", (("/device:TPU:0", "dot.rank0", 500, 1),)
        ),
        mode="wb",
    )
    base_dir.create_file(
        "rank1.xplane.pb",
        content=_build_dot_planes_bytes(
            "a_host", (("/device:TPU:0", "dot.rank1", 10, 4),)
        ),
        mode="wb",
    )
    cand_dir = self.create_tempdir()
    cand_dir.create_file(
        "host0.xplane.pb", content=_build_two_dot_candidate_bytes(), mode="wb"
    )
    session = hlo_op_loader.load_session(base_dir.full_path)
    side = trace_diff_coverage_loader.extract_side_from_traces(session.traces)
    self.assertEqual(
        [("dot.rank0", 0), ("dot.rank1", 1)],
        [(anchor.name, anchor.order_key[0]) for anchor in side.anchors],
    )
    payload = json.loads(
        diff_sessions_tool.diff_sessions(
            baseline_session_id=base_dir.full_path,
            optimized_session_id=cand_dir.full_path,
            align="ordered",
        )
    )
    self.assertEqual(
        [("dot.rank1", "dot.c2", 6.0), ("dot.rank0", "dot.c1", 1.0)],
        [
            (row["baseline_name"], row["candidate_name"], row["delta_ms"])
            for row in payload["anchor_pairs"]
        ],
    )

  def _write_two_host_wall_dir(
      self,
      *,
      host0_pst_ns: int | None,
      host0_ts_ns: int,
      host1_pst_ns: int | None,
      host1_ts_ns: int,
  ) -> str:
    base_dir = self.create_tempdir()
    base_dir.create_file(
        "host0.xplane.pb",
        content=_build_dot_planes_bytes(
            "host0",
            (("/device:TPU:1", "dot.early", 500 * _MS, 1),),
            profile_start_ns=host0_pst_ns,
            timestamp_ns=host0_ts_ns,
            empty_primary=True,
        ),
        mode="wb",
    )
    base_dir.create_file(
        "host1.xplane.pb",
        content=_build_dot_planes_bytes(
            "host1",
            (("/device:TPU:0", "dot.late", 10 * _MS, 4),),
            profile_start_ns=host1_pst_ns,
            timestamp_ns=host1_ts_ns,
        ),
        mode="wb",
    )
    return base_dir.full_path

  @parameterized.named_parameters(
      dict(
          testcase_name="epoch_with_profile_start",
          host0_pst_ns=_EPOCH_NS,
          host0_ts_ns=_EPOCH_NS,
          host1_pst_ns=_EPOCH_NS + _ONE_SEC_NS,
          host1_ts_ns=_EPOCH_NS + _ONE_SEC_NS,
      ),
      dict(
          testcase_name="epoch_without_profile_start",
          host0_pst_ns=None,
          host0_ts_ns=_EPOCH_NS,
          host1_pst_ns=None,
          host1_ts_ns=_EPOCH_NS + _ONE_SEC_NS,
      ),
      dict(
          testcase_name="relative_with_profile_start",
          host0_pst_ns=_EPOCH_NS,
          host0_ts_ns=0,
          host1_pst_ns=_EPOCH_NS + _ONE_SEC_NS,
          host1_ts_ns=0,
      ),
  )
  def test_non_primary_anchors_order_by_wall_time_across_files(
      self,
      host0_pst_ns: int | None,
      host0_ts_ns: int,
      host1_pst_ns: int | None,
      host1_ts_ns: int,
  ):
    base_path = self._write_two_host_wall_dir(
        host0_pst_ns=host0_pst_ns,
        host0_ts_ns=host0_ts_ns,
        host1_pst_ns=host1_pst_ns,
        host1_ts_ns=host1_ts_ns,
    )
    cand_dir = self.create_tempdir()
    cand_dir.create_file(
        "host0.xplane.pb", content=_build_two_dot_candidate_bytes(), mode="wb"
    )
    session = hlo_op_loader.load_session(base_path)
    side = trace_diff_coverage_loader.extract_side_from_traces(session.traces)
    self.assertEqual(
        [("dot.early", 1, 500 * _MS), ("dot.late", 1, 1010 * _MS)],
        _anchor_order_rows(side),
    )
    payload = json.loads(
        diff_sessions_tool.diff_sessions(
            baseline_session_id=base_path,
            optimized_session_id=cand_dir.full_path,
            align="ordered",
        )
    )
    self.assertEqual(
        [("dot.late", "dot.c2", 6.0), ("dot.early", "dot.c1", 1.0)],
        [
            (row["baseline_name"], row["candidate_name"], row["delta_ms"])
            for row in payload["anchor_pairs"]
        ],
    )

  def test_wall_basis_mixes_walled_and_unwalled_traces_in_one_pass(self):
    xspace_cls = xplane_proto.xspace_class()
    h0_planes = (
        ("/device:TPU:0", "dot.primary", 20 * _MS, 1),
        ("/device:TPU:1", "dot.shared", 10 * _MS, 1),
    )
    h1_planes = (("/device:TPU:0", "dot.early", 500 * _MS, 1),)
    h2_planes = (
        ("/device:TPU:0", "dot.shared", 700 * _MS, 1),
        ("/device:TPU:1", "dot.raw", 800 * _MS, 1),
    )
    specs = (
        ("h0.xplane.pb", "host0", h0_planes, _EPOCH_NS + _ONE_SEC_NS),
        ("h1.xplane.pb", "host1", h1_planes, _EPOCH_NS),
        ("h2.xplane.pb", "host2", h2_planes, None),
    )
    traces = (
        (
            name,
            xspace_cls.FromString(
                _build_dot_planes_bytes(host, planes, profile_start_ns=pst_ns)
            ),
        )
        for name, host, planes, pst_ns in specs
    )
    side = trace_diff_coverage_loader.extract_side_from_traces(traces)
    self.assertEqual(
        [
            ("dot.primary", 0, 1020 * _MS),
            ("dot.early", 1, 500 * _MS),
            ("dot.shared", 1, 700 * _MS),
            ("dot.raw", 1, 800 * _MS),
        ],
        _anchor_order_rows(side),
    )

  def test_wall_basis_uses_last_positive_stat_and_device_clock_majority(self):
    xspace_cls = xplane_proto.xspace_class()
    host0 = xspace_cls.FromString(
        _build_dot_planes_bytes(
            "host0",
            (("/device:TPU:1", "dot.early", 500 * _MS, 1),),
            profile_start_ns=_EPOCH_NS,
            empty_primary=True,
        )
    )
    host1 = test_utils.new_space("host1")
    env = test_utils.PlaneBuilder(host1.planes.add(name="Task Environment"))
    env.set_stat(env.plane.stats, "profile_start_time", "ignored")
    env.set_stat(env.plane.stats, "profile_start_time", _EPOCH_NS)
    signed = env.plane.stats.add(metadata_id=env.stat_id("profile_start_time"))
    signed.int64_value = _EPOCH_NS + _ONE_SEC_NS
    env.set_stat(env.plane.stats, "profile_start_time", (1 << 63) + 5)
    env.set_stat(env.plane.stats, "other", 1)
    # Device line stays relative (base 0) despite an epoch-stamped host line.
    cpu = test_utils.PlaneBuilder(host1.planes.add(name="/host:CPU"))
    cpu.event(cpu.line("host", timestamp_ns=_EPOCH_NS), "op", duration_ps=_MS)
    tpu = test_utils.PlaneBuilder(host1.planes.add(name="/device:TPU:0"))
    tpu.event(
        tpu.line("XLA Ops", timestamp_ns=0),
        "%x = f32[] dot(%a, %b)",
        display_name="dot.late",
        offset_ps=10 * _MS,
        duration_ps=_MS,
    )
    side = trace_diff_coverage_loader.extract_side_from_traces(
        [("h0.xplane.pb", host0), ("h1.xplane.pb", host1)]
    )
    self.assertEqual(
        [("dot.early", 1, 500 * _MS), ("dot.late", 1, 1010 * _MS)],
        _anchor_order_rows(side),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu",
          plane_name="/device:TPU:0",
          line_name="XLA Ops",
          unset_name="%dot.unset = f32[] dot(%a, %b)",
          single_name="%dot.one = f32[] dot(%a, %b)",
          expected_name="dot.unset",
      ),
      dict(
          testcase_name="gpu",
          plane_name="/device:GPU:0",
          line_name="Stream #1(Compute)",
          unset_name="ampere_sgemm_128",
          single_name="ncclDevKernel_AllReduce",
          expected_name="ampere_sgemm_128",
      ),
  )
  def test_keeps_data_not_set_and_drops_single_occurrence(
      self,
      plane_name: str,
      line_name: str,
      unset_name: str,
      single_name: str,
      expected_name: str,
  ):
    space = test_utils.new_space("host0")
    builder = test_utils.PlaneBuilder(space.planes.add(name=plane_name))
    line = builder.line(line_name)
    unset = builder.event(line, unset_name, offset_ps=None, duration_ps=2 * _MS)
    single = builder.event(
        line, single_name, duration_ps=5 * _MS, num_occurrences=1
    )
    self.assertIsNone(unset.WhichOneof("data"))
    self.assertEqual("num_occurrences", single.WhichOneof("data"))
    side = trace_diff_coverage_loader.extract_side_from_traces(
        [("host0.xplane.pb", space)]
    )
    self.assertLen(side.anchors, 1)
    self.assertEqual(expected_name, side.anchors[0].name)
    self.assertEqual(2 * _MS, side.anchors[0].self_time_ps)
    self.assertEqual(0, side.anchors[0].order_key[1])
    self.assertEqual(1, side.anchors[0].event_count)

  def test_gpu_ordered_diff_uses_kernel_names_and_drops_aggregated(self):
    base_dir = self.create_tempdir()
    base_dir.create_file(
        "gpu0.xplane.pb",
        content=_build_gpu_space_bytes(
            collective_kernel="ncclDevKernel_AllReduce",
            gemm_ms=2,
            include_aggregated=True,
        ),
        mode="wb",
    )
    base_dir.create_file("NO_MODULE.hlo_proto.pb", content=b"", mode="wb")
    opt_dir = self.create_tempdir()
    opt_dir.create_file(
        "gpu0.xplane.pb",
        content=_build_gpu_space_bytes(
            collective_kernel="ncclDevKernel_AllGather", gemm_ms=3
        ),
        mode="wb",
    )

    payload = json.loads(
        diff_sessions_tool.diff_sessions(
            baseline_session_id=base_dir.full_path,
            optimized_session_id=opt_dir.full_path,
            align="ordered",
        )
    )

    self.assertEqual(1, payload["matched_anchor_count"])
    self.assertEqual(1, payload["unmatched_baseline_anchor_count"])
    self.assertEqual(1, payload["unmatched_candidate_anchor_count"])
    self.assertEmpty(payload["scope_regions"])
    self.assertAlmostEqual(7.0, payload["summary"]["combined_total_ms"])
    self.assertAlmostEqual(5.0 / 7.0, payload["summary"]["class_share"])
    self.assertAlmostEqual(2.0 / 7.0, payload["summary"]["unmatched_share"])

  def test_self_diff_loads_session_once(self):
    run_dir = self._write_tpu_dir(
        dot_name="dot.1", dot_dims=(4, 4), dot_scope="jit(f)/mlp", dot_ms=2
    )
    with (
        mock.patch.object(
            hlo_op_loader,
            "open_session_stream",
            autospec=True,
            wraps=hlo_op_loader.open_session_stream,
        ) as mock_open,
        mock.patch.object(
            hlo_op_loader, "load_session", autospec=True
        ) as mock_load,
    ):
      payload = json.loads(
          diff_sessions_tool.diff_sessions(
              baseline_session_id=run_dir,
              optimized_session_id=run_dir,
              bypass_cache=True,
              align="ordered",
          )
      )

    mock_open.assert_called_once_with(run_dir, bypass_cache=True)
    mock_load.assert_not_called()
    self.assertEqual(1, payload["matched_anchor_count"])
    self.assertAlmostEqual(0.0, payload["anchor_pairs"][0]["delta_ms"])

  def test_streams_and_releases_each_trace_before_next(self):
    xspace_cls = xplane_proto.xspace_class()
    released_before_next: list[bool] = []

    def stream_traces() -> Iterator[tuple[str, _TrackedSpace]]:
      first = _TrackedSpace(
          xspace_cls.FromString(
              _build_tpu_space_bytes(dot_name="d.1", dot_ms=2)
          )
      )
      first_ref = weakref.ref(first)
      yield "h0.xplane.pb", first
      del first
      gc.collect()
      released_before_next.append(first_ref() is None)
      second = _TrackedSpace(
          xspace_cls.FromString(
              _build_tpu_space_bytes(dot_name="d.2", dot_ms=3)
          )
      )
      yield "h1.xplane.pb", second

    with mock.patch.object(
        hlo_op_loader,
        "open_session_stream",
        autospec=True,
        return_value=({}, stream_traces()),
    ):
      payload = json.loads(
          diff_sessions_tool.diff_sessions(
              baseline_session_id="multi",
              optimized_session_id="multi",
              align="ordered",
          )
      )

    self.assertEqual([True], released_before_next)
    self.assertEqual(2, payload["matched_anchor_count"])
    self.assertAlmostEqual(10.0, payload["summary"]["combined_total_ms"])

  def test_stream_primary_plane_skips_leading_sparse_core_trace(self):
    xspace_cls = xplane_proto.xspace_class()
    sc_only = test_utils.new_space("h0")
    sc_only.planes.add(name="/device:TPU:0 SparseCore 0")
    first = xspace_cls.FromString(
        _build_dot_planes_bytes("h1", (("/device:TPU:0", "dot.p", 500, 1),))
    )
    second = xspace_cls.FromString(
        _build_dot_planes_bytes("h2", (("/device:TPU:0", "dot.s", 10, 2),))
    )
    traces = iter([
        ("h0.xplane.pb", sc_only),
        ("h1.xplane.pb", first),
        ("h2.xplane.pb", second),
    ])
    with mock.patch.object(
        hlo_op_loader, "build_gpu_instruction_table", autospec=True
    ) as mock_gpu_table:
      side = trace_diff_coverage_loader.extract_side_from_traces(traces)

    mock_gpu_table.assert_not_called()
    self.assertEqual(
        [("dot.p", 0), ("dot.s", 1)],
        [(anchor.name, anchor.order_key[0]) for anchor in side.anchors],
    )

  def test_stream_builds_gpu_table_lazily_once_on_first_gpu_plane(self):
    xspace_cls = xplane_proto.xspace_class()
    order: list[str] = []
    real_build = hlo_op_loader.build_gpu_instruction_table

    def record_build(protos: Any) -> hlo_op_loader.GpuInstructionTable:
      order.append("build_gpu_table")
      return real_build(protos)

    def stream_traces() -> Iterator[tuple[str, Any]]:
      order.append("yield:tpu")
      yield "h0.xplane.pb", xspace_cls.FromString(
          _build_tpu_space_bytes(dot_name="dot.1", dot_ms=1)
      )
      for idx in (1, 2):
        order.append(f"yield:gpu{idx}")
        yield f"h{idx}.xplane.pb", xspace_cls.FromString(
            _build_gpu_space_bytes(
                collective_kernel="ncclDevKernel_AllReduce", gemm_ms=1
            )
        )

    with mock.patch.object(
        hlo_op_loader,
        "build_gpu_instruction_table",
        autospec=True,
        side_effect=record_build,
    ):
      side = trace_diff_coverage_loader.extract_side_from_traces(
          stream_traces()
      )

    self.assertEqual(
        ["yield:tpu", "yield:gpu1", "build_gpu_table", "yield:gpu2"], order
    )
    self.assertLen(side.anchors, 3)

  @parameterized.named_parameters(
      dict(testcase_name="unknown_mode", align="bogus"),
      dict(testcase_name="empty_string", align=""),
  )
  def test_invalid_align_raises_value_error(self, align: str):
    with self.assertRaisesRegex(ValueError, "ordered"):
      diff_sessions_tool.diff_sessions(
          baseline_session_id="base",
          optimized_session_id="opt",
          align=align,
      )

  def test_missing_descriptor_set_propagates_file_not_found(self):
    with mock.patch.object(
        xplane_proto,
        "xspace_class",
        autospec=True,
        side_effect=FileNotFoundError("missing xplane_descriptor_set.pb"),
    ):
      with self.assertRaisesRegex(
          FileNotFoundError, "xplane_descriptor_set.pb"
      ):
        diff_sessions_tool.diff_sessions(
            baseline_session_id="base",
            optimized_session_id="opt",
            align="ordered",
        )

  def test_invalid_xspace_raises_value_error(self):
    bad_file = self.create_tempfile(
        file_path="bad.xplane.pb", content=b"\xff\xff\xff", mode="wb"
    )
    with self.assertRaisesRegex(ValueError, "not a valid XSpace"):
      diff_sessions_tool.diff_sessions(
          baseline_session_id=bad_file.full_path,
          optimized_session_id=bad_file.full_path,
          align="ordered",
      )

  def test_corrupt_gpu_xspace_in_dir_raises_value_error(self):
    bad_dir = self.create_tempdir()
    bad_dir.create_file(
        "gpu0.xplane.pb", content=b"\xff\xff\xff\xff", mode="wb"
    )
    with self.assertRaisesRegex(ValueError, "not a valid XSpace"):
      diff_sessions_tool.diff_sessions(
          baseline_session_id=bad_dir.full_path,
          optimized_session_id=bad_dir.full_path,
          align="ordered",
      )

  def test_rpc_error_wraps_in_runtime_error_with_cause(self):
    rpc_error = _FakeRpcError("deadline exceeded")
    with mock.patch.object(
        hlo_op_loader,
        "open_session_stream",
        autospec=True,
        side_effect=rpc_error,
    ):
      with self.assertRaisesRegex(
          RuntimeError, "Could not read session 'base'"
      ) as caught:
        diff_sessions_tool.diff_sessions(
            baseline_session_id="base",
            optimized_session_id="opt",
            align="ordered",
        )
    self.assertIs(rpc_error, caught.exception.__cause__)

  def test_mid_stream_rpc_error_wraps_in_runtime_error_with_cause(self):
    rpc_error = _FakeRpcError("stream reset")

    def failing_stream() -> Iterator[tuple[str, Any]]:
      yield "h0.xplane.pb", test_utils.new_space("h0")
      raise rpc_error

    with mock.patch.object(
        hlo_op_loader,
        "open_session_stream",
        autospec=True,
        return_value=({}, failing_stream()),
    ):
      with self.assertRaisesRegex(
          RuntimeError, "Could not read session 'base'"
      ) as caught:
        diff_sessions_tool.diff_sessions(
            baseline_session_id="base",
            optimized_session_id="opt",
            align="ordered",
        )
    self.assertIs(rpc_error, caught.exception.__cause__)

  @parameterized.named_parameters(
      dict(testcase_name="os_error", error_cls=OSError),
      dict(testcase_name="value_error", error_cls=ValueError),
      dict(
          testcase_name="invalid_trace",
          error_cls=hlo_op_loader.InvalidTraceError,
      ),
  )
  def test_mid_stream_local_error_propagates_unwrapped(
      self, error_cls: type[Exception]
  ):
    def failing_stream() -> Iterator[tuple[str, Any]]:
      yield "h0.xplane.pb", test_utils.new_space("h0")
      raise error_cls("bad second trace")

    with mock.patch.object(
        hlo_op_loader,
        "open_session_stream",
        autospec=True,
        return_value=({}, failing_stream()),
    ):
      with self.assertRaisesRegex(error_cls, "bad second trace"):
        diff_sessions_tool.diff_sessions(
            baseline_session_id="base",
            optimized_session_id="opt",
            align="ordered",
        )

  def test_fold_error_propagates_unwrapped(self):
    space = test_utils.new_space("h0")
    space.planes.add(name="/device:TPU:0")
    with (
        mock.patch.object(
            hlo_op_loader,
            "open_session_stream",
            autospec=True,
            return_value=({}, iter([("h0.xplane.pb", space)])),
        ),
        mock.patch.object(
            hlo_op_loader,
            "load_positive_op_events",
            autospec=True,
            side_effect=_FakeRpcError("fold bug"),
        ),
    ):
      with self.assertRaisesRegex(_FakeRpcError, "fold bug"):
        diff_sessions_tool.diff_sessions(
            baseline_session_id="base",
            optimized_session_id="opt",
            align="ordered",
        )

  def test_non_rpc_error_propagates_unwrapped(self):
    with mock.patch.object(
        hlo_op_loader,
        "open_session_stream",
        autospec=True,
        side_effect=KeyError("unexpected"),
    ):
      with self.assertRaisesRegex(KeyError, "unexpected"):
        diff_sessions_tool.diff_sessions(
            baseline_session_id="base",
            optimized_session_id="opt",
            align="ordered",
        )


if __name__ == "__main__":
  absltest.main()
