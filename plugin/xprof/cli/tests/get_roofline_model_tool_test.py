from collections.abc import Iterable, Iterator, Mapping, Sequence
import dataclasses
import json
from typing import Any
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import roofline_impact_loader
from xprof.cli.internal.oss import xprof_client
from xprof.cli.internal.oss import xplane_proto
from xprof.cli.tools import get_roofline_model_tool

_OCCURRENCE_SCALING_CASES = (
    ("single_occurrence", 1.0, 1.0),
    ("two_occurrences", 2.0, 2.0),
    ("eight_occurrences", 8.0, 8.0),
    ("missing_occurrences_defaults_to_one", None, 1.0),
    ("zero_occurrences_defaults_to_one", 0.0, 1.0),
)


@dataclasses.dataclass(frozen=True)
class _MixedCustomCallMetrics:
  """Expected metrics for the mixed costed/uncosted custom-call fixture.

  Attributes:
    expected_prog_rate: Expected recomputed program measured FLOP rate
      (GFLOP/s).
    expected_prog_oi: Expected recomputed program operational intensity
      (FLOP/byte).
    expected_prog_eff: Expected recomputed program compute efficiency ratio.
    expected_derived_fraction: Expected fraction of program FLOPs derived from
      shapes.
    costed_eff: Expected compute efficiency ratio for the backend-costed op.
    uncosted_eff: Expected compute efficiency ratio for the uncosted op.
  """

  expected_prog_rate: float
  expected_prog_oi: float
  expected_prog_eff: float
  expected_derived_fraction: float
  costed_eff: float
  uncosted_eff: float


def _select_fields(
    mapping: Mapping[str, Any], keys: Iterable[str]
) -> Mapping[str, Any]:
  """Returns a subset mapping containing only the keys present in `mapping`.

  Args:
    mapping: Source mapping to project.
    keys: Keys to include in the returned mapping.

  Returns:
    A new mapping with every requested key that exists in `mapping`.
  """
  return {key: mapping[key] for key in keys if key in mapping}


class GetRooflineModelToolTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    mock_cache = mock.create_autospec(
        decorators.Cache, instance=True, spec_set=True
    )
    mock_cache.get.return_value = decorators.Cache.UNKNOWN
    self.enter_context(
        mock.patch.object(
            decorators,
            "get_cache",
            return_value=mock_cache,
            autospec=True,
            spec_set=True,
        )
    )
    self.mock_client = mock.create_autospec(xprof_client.CachedXprofClient)
    self.enter_context(
        mock.patch.object(
            xprof_client,
            "get_client",
            return_value=self.mock_client,
            autospec=True,
        )
    )

  def test_get_roofline_model_success(self):
    roofline_raw_data = [{
        "cols": [
            {"id": "step", "type": "string"},
            {"id": "rank", "type": "number"},
            {"id": "category", "type": "string"},
            {"id": "operation", "type": "string"},
            {"id": "occurrences", "type": "number"},
            {"id": "total_time", "type": "number"},
            {"id": "total_self_time", "type": "number"},
            {"id": "total_self_time_percent", "type": "number"},
            {"id": "measured_flop_rate", "type": "number"},
            {"id": "model_flop_rate", "type": "number"},
            {"id": "measured_memory_bw", "type": "number"},
            {"id": "hbm_bw", "type": "number"},
            {"id": "operational_intensity", "type": "number"},
            {"id": "bound_by", "type": "string"},
            {"id": "roofline_efficiency", "type": "number"},
            {"id": "compute_efficiency", "type": "number"},
            {"id": "max_mem_bw_utilization", "type": "number"},
            {"id": "hlo_module_id", "type": "string"},
            {"id": "source_info", "type": "string"},
        ],
        "p": {
            "device_type": "TPU v6 Lite",
            "peak_flop_rate": "946700",
            "peak_hbm_bw": "1525.5",
            "hbm_ridge_point": "577.96",
        },
        "rows": [
            {
                "c": [
                    {"v": "Total"},
                    {"v": 0.0},
                    {"v": "Program"},
                    {"v": "Program"},
                    {"v": 1.0},
                    {"v": 100000.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 7181.72},
                    {"v": 6440.89},
                    {"v": 258.31},
                    {"v": 205.79},
                    {"v": 25.89},
                    {"v": "HBM"},
                    {"v": 0.1349},
                    {"v": 0.0076},
                    {"v": 0.1349},
                    {"v": "0"},
                    {"v": ""},
                ]
            },
            {
                "c": [
                    {"v": "Total"},
                    {"v": 1.0},
                    {"v": "all-reduce"},
                    {"v": "psum.118"},
                    {"v": 10.0},
                    {"v": 50000.0},
                    {"v": 50000.0},
                    {"v": 0.50},
                    {"v": 100.0},
                    {"v": 90.0},
                    {"v": 200.0},
                    {"v": 180.0},
                    {"v": 0.25},
                    {"v": "HBM"},
                    {"v": 0.1631},
                    {"v": 0.0001},
                    {"v": 0.1631},
                    {"v": "12345"},
                    {"v": "<div title='file.py:10'>file.py:10</div>"},
                ]
            },
        ],
    }]

    roofline_json = json.dumps(roofline_raw_data).encode("utf-8")
    self.mock_client.fetch.return_value = ("application/json", roofline_json)

    result = get_roofline_model_tool.get_roofline_model("test_session", top_n=5)
    parsed = json.loads(result)

    self.assertEqual(parsed["program"]["bound_by"], "HBM")
    self.assertEqual(parsed["program"]["roofline_efficiency_percent"], "13.49%")
    self.assertEqual(parsed["program"]["compute_efficiency_percent"], "0.76%")
    self.assertEqual(
        parsed["program"]["max_mem_bw_utilization_percent"], "13.49%"
    )
    self.assertEqual(
        parsed["program"]["operational_intensity_flop_per_byte"], 25.89
    )
    self.assertEqual(parsed["program"]["measured_flop_rate_gflops"], 7181.72)
    self.assertEqual(parsed["program"]["hbm_bw_gibs"], 205.79)
    self.assertEqual(parsed["program"]["flops_provenance"], "xla_cost_model")
    self.assertEqual(parsed["program"]["derived_flops_fraction"], 0.0)
    self.assertFalse(parsed["program"]["has_opaque_custom_calls"])

    self.assertEqual(parsed["device_info"]["device_type"], "TPU v6 Lite")
    self.assertEqual(parsed["device_info"]["peak_flop_rate"], 946700.0)
    self.assertEqual(parsed["device_info"]["peak_hbm_bw_gibs"], 1525.5)
    self.assertNotIn("peak_hbm_bw", parsed["device_info"])
    self.assertEqual(
        parsed["device_info"]["units"]["peak_hbm_bw_gibs"], "GiB/s"
    )
    self.assertNotIn("peak_hbm_bw", parsed["device_info"]["units"])

    self.assertLen(parsed["top_operations"], 1)
    op = parsed["top_operations"][0]
    self.assertEqual(op["name"], "psum.118")
    self.assertEqual(op["category"], "all-reduce")
    self.assertEqual(op["total_self_time_ms"], 50.0)
    self.assertEqual(op["bound_by"], "HBM")
    self.assertEqual(op["roofline_efficiency_percent"], "16.31%")
    self.assertEqual(op["source_info"], "file.py:10")

  def test_get_roofline_model_custom_call_opaque(self):
    roofline_raw_data = [{
        "cols": [
            {"id": "step", "type": "string"},
            {"id": "rank", "type": "number"},
            {"id": "category", "type": "string"},
            {"id": "operation", "type": "string"},
            {"id": "occurrences", "type": "number"},
            {"id": "total_time", "type": "number"},
            {"id": "total_self_time", "type": "number"},
            {"id": "total_self_time_percent", "type": "number"},
            {"id": "measured_flop_rate", "type": "number"},
            {"id": "model_flop_rate", "type": "number"},
            {"id": "measured_memory_bw", "type": "number"},
            {"id": "hbm_bw", "type": "number"},
            {"id": "operational_intensity", "type": "number"},
            {"id": "bound_by", "type": "string"},
            {"id": "roofline_efficiency", "type": "number"},
            {"id": "compute_efficiency", "type": "number"},
            {"id": "max_mem_bw_utilization", "type": "number"},
            {"id": "hlo_module_id", "type": "string"},
            {"id": "source_info", "type": "string"},
        ],
        "p": {
            "device_type": "TPU v6 Lite",
            "peak_flop_rate": "946700",
            "peak_hbm_bw": "1525.5",
            "hbm_ridge_point": "577.96",
        },
        "rows": [
            {
                "c": [
                    {"v": "Total"},
                    {"v": 0.0},
                    {"v": "Program"},
                    {"v": "Program"},
                    {"v": 1.0},
                    {"v": 100000.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": "Unknown"},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": "0"},
                    {"v": ""},
                ]
            },
            {
                "c": [
                    {"v": "Total"},
                    {"v": 1.0},
                    {"v": "custom-call"},
                    {"v": "custom-call.1"},
                    {"v": 1.0},
                    {"v": 50000.0},
                    {"v": 50000.0},
                    {"v": 1.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": "Unknown"},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": "12345"},
                    {"v": ""},
                ]
            },
        ],
    }]

    roofline_json = json.dumps(roofline_raw_data).encode("utf-8")
    self.mock_client.fetch.return_value = ("application/json", roofline_json)

    result = get_roofline_model_tool.get_roofline_model("test_session", top_n=5)
    parsed = json.loads(result)

    self.assertEqual(parsed["program"]["bound_by"], "CustomCall (opaque)")
    self.assertEqual(
        parsed["program"]["flops_provenance"], "opaque_custom_call"
    )
    self.assertEqual(parsed["program"]["derived_flops_fraction"], 0.0)
    self.assertTrue(parsed["program"]["has_opaque_custom_calls"])
    self.assertLen(parsed["top_operations"], 1)
    self.assertEqual(
        parsed["top_operations"][0]["bound_by"], "CustomCall (opaque)"
    )
    self.assertEqual(parsed["custom_call_share_pct"], 100.0)
    self.assertIn("custom_call_warning", parsed)
    self.assertIn("0 FLOPs", parsed["custom_call_warning"])
    self.assertIn("guidance", parsed)
    self.assertIn("Pallas kernels", parsed["guidance"])

  def test_get_roofline_model_no_data(self):
    self.mock_client.fetch.return_value = ("application/json", None)
    result = get_roofline_model_tool.get_roofline_model("test_session")
    parsed = json.loads(result)
    self.assertEqual(parsed["status"], "NO_DATA")

  def test_get_roofline_model_invalid_data(self):
    self.mock_client.fetch.return_value = ("application/json", b"{}")
    with self.assertRaises(ValueError):
      get_roofline_model_tool.get_roofline_model("test_session")

  def test_get_roofline_model_bypass_cache(self):
    self.mock_client.fetch.return_value = ("application/json", None)
    get_roofline_model_tool.get_roofline_model(
        "test_session", bypass_cache=True
    )
    self.mock_client.fetch.assert_any_call(
        tool_name="roofline_model.json",
        session_id="test_session",
        bypass_cache=True,
    )

  def test_get_roofline_model_derives_custom_call_flops_from_shapes(self):
    roofline_raw_data = [{
        "cols": [
            {"id": "step_id", "type": "string"},
            {"id": "rank", "type": "number"},
            {"id": "category", "type": "string"},
            {"id": "operation", "type": "string"},
            {"id": "occurrences", "type": "number"},
            {"id": "total_time", "type": "number"},
            {"id": "total_self_time", "type": "number"},
            {"id": "total_self_time_percent", "type": "number"},
            {"id": "measured_flop_rate", "type": "number"},
            {"id": "model_flop_rate", "type": "number"},
            {"id": "measured_memory_bw", "type": "number"},
            {"id": "hbm_bw", "type": "number"},
            {"id": "operational_intensity", "type": "number"},
            {"id": "bound_by", "type": "string"},
            {"id": "roofline_efficiency", "type": "number"},
            {"id": "compute_efficiency", "type": "number"},
            {"id": "max_mem_bw_utilization", "type": "number"},
            {"id": "hlo_module_id", "type": "string"},
            {"id": "source_info", "type": "string"},
        ],
        "p": {
            "device_type": "TPU v7x",
            "peak_flop_rate": "918000",
            "peak_hbm_bw": "1638.0",
            "hbm_ridge_point": "560.44",
        },
        "rows": [
            {
                "c": [
                    {"v": "Total"},
                    {"v": 0.0},
                    {"v": "Program"},
                    {"v": "Program"},
                    {"v": 1.0},
                    {"v": 396.32},
                    {"v": 396.32},
                    {"v": 1.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 77.15},
                    {"v": 77.15},
                    {"v": 0.0},
                    {"v": "HBM"},
                    {"v": 0.0471},
                    {"v": 0.0},
                    {"v": 0.0471},
                    {"v": "0"},
                    {"v": ""},
                ]
            },
            {
                "c": [
                    {"v": "Total"},
                    {"v": 1.0},
                    {"v": "custom-call"},
                    {"v": "custom-call.1"},
                    {"v": 1.0},
                    {"v": 396.32},
                    {"v": 396.32},
                    {"v": 1.0},
                    {"v": 0.0},
                    {"v": 0.0},
                    {"v": 77.15},
                    {"v": 77.15},
                    {"v": 0.0},
                    {"v": "Unknown"},
                    {"v": 0.0471},
                    {"v": 0.0},
                    {"v": 0.0471},
                    {"v": "12345"},
                    {"v": ""},
                ]
            },
        ],
    }]
    op_profile_json = json.dumps({
        "by_program": {
            "name": "main",
            "children": [{
                "name": "custom-call.1",
                "xla": {
                    "expression": (
                        "%custom-call.1 = bf16[4,4096,4096] custom-call("
                        "bf16[4,4096,2048] %p0, bf16[2048,4096] %p1)"
                    )
                },
            }],
        }
    }).encode("utf-8")

    def fake_fetch(tool_name, session_id, bypass_cache=False):
      del session_id, bypass_cache
      if tool_name == "roofline_model.json":
        return (
            "application/json",
            json.dumps(roofline_raw_data).encode("utf-8"),
        )
      if tool_name == "hlo_op_profile.json":
        return ("application/json", op_profile_json)
      return ("application/json", None)

    self.mock_client.fetch.side_effect = fake_fetch

    result = get_roofline_model_tool.get_roofline_model(
        "test_session", bypass_cache=True
    )
    parsed = json.loads(result)

    self.assertEqual(
        parsed["program"]["flops_provenance"], "derived_from_shapes"
    )
    self.assertEqual(parsed["program"]["bound_by"], "Compute")
    self.assertEqual(parsed["program"]["compute_efficiency_percent"], "75.55%")
    self.assertEqual(parsed["program"]["roofline_efficiency_percent"], "75.55%")
    self.assertLen(parsed["top_operations"], 1)
    op = parsed["top_operations"][0]
    self.assertEqual(op["flops_provenance"], "derived_from_shapes")
    self.assertEqual(op["bound_by"], "Compute")
    self.assertEqual(op["compute_efficiency_percent"], "75.55%")
    self.assertEqual(op["roofline_efficiency_percent"], "75.55%")
    self.assertEqual(parsed["program"]["derived_flops_fraction"], 1.0)

  def _mock_roofline_session(
      self,
      program_row: Mapping[str, Any],
      op_rows: Sequence[Mapping[str, Any]],
      *,
      op_profile_children: Sequence[Mapping[str, Any]] | None = None,
  ) -> None:
    """Mocks a session from rows keyed by roofline column id.

    By default, only custom-call.1 has an op_profile expression. It computes
    bf16[4,4096,2048] x bf16[2048,4096], which is 2 * 4 * 4096 * 4096 * 2048
    = 2**38 shape-derived FLOPs per execution. Any other custom call is opaque
    unless listed in op_profile_children.

    Args:
      program_row: Program row values by column id. Missing columns are None.
      op_rows: Per-op row values by column id. Missing columns are None.
      op_profile_children: Optional op_profile child nodes overriding the
        default custom-call.1 expression. If None, uses a default single
        custom-call.1 matmul child node.
    """
    cols = [
        "step_id",
        "rank",
        "category",
        "operation",
        "occurrences",
        "total_time",
        "total_self_time",
        "total_self_time_percent",
        "measured_flop_rate",
        "model_flop_rate",
        "measured_memory_bw",
        "hbm_bw",
        "operational_intensity",
        "hbm_operational_intensity",
        "bottleneck_operational_intensity",
        "bound_by",
        "roofline_efficiency",
        "compute_efficiency",
        "max_mem_bw_utilization",
        "optimal_flop_rate",
    ]

    def row(values: Mapping[str, Any]) -> dict[str, Any]:
      return {"c": [{"v": values.get(c)} for c in cols]}

    program: dict[str, Any] = {
        "step_id": "Total",
        "rank": 0.0,
        "category": "Program",
        "operation": "Program",
    }
    program.update(program_row)
    roofline_raw_data = [{
        "cols": [{"id": c} for c in cols],
        "p": {
            "device_type": "TPU v6 Lite",
            "peak_flop_rate": "946700.0",
            "peak_hbm_bw": "1525.5",
            "hbm_ridge_point": "577.963",
        },
        "rows": (
            [row(program)] + [row({"step_id": "Total", **op}) for op in op_rows]
        ),
    }]
    if op_profile_children is None:
      children: list[dict[str, Any]] = [{
          "name": "custom-call.1",
          "xla": {
              "expression": (
                  "%custom-call.1 = bf16[4,4096,4096] custom-call("
                  "bf16[4,4096,2048] %p0, bf16[2048,4096] %p1)"
              )
          },
      }]
    else:
      children = [dict(child) for child in op_profile_children]
    op_profile_json = json.dumps(
        {
            "by_program": {
                "name": "main",
                "children": children,
            }
        }
    ).encode("utf-8")

    def fake_fetch(tool_name, session_id, bypass_cache=False):
      del session_id, bypass_cache
      if tool_name == "roofline_model.json":
        return (
            "application/json",
            json.dumps(roofline_raw_data).encode("utf-8"),
        )
      if tool_name == "hlo_op_profile.json":
        return ("application/json", op_profile_json)
      return ("application/json", None)

    self.mock_client.fetch.side_effect = fake_fetch

  def _mock_derived_custom_call_session(
      self,
      prog_total_time_us: float,
      prog_flop_rate: float,
      prog_mem_bw_gibs: float,
      custom_call_flop_rate: float,
      *,
      prog_model_flop_rate: float = 0.0,
      custom_call_model_flop_rate: float = 0.0,
      prog_operational_intensity: float = 0.0,
      custom_call_occurrences: float | None = 1.0,
      custom_call_time_us: float = 396.32,
  ) -> None:
    """Mocks a session whose only custom call has shape-derived FLOPs.

    Args:
      prog_total_time_us: Program total time in microseconds.
      prog_flop_rate: Program measured FLOP rate in GFLOP/s.
      prog_mem_bw_gibs: Program measured memory bandwidth in GiB/s.
      custom_call_flop_rate: XLA cost-model measured FLOP rate of the custom
        call in GFLOP/s.
      prog_model_flop_rate: Program model FLOP rate in GFLOP/s.
      custom_call_model_flop_rate: Model FLOP rate of the custom call in
        GFLOP/s.
      prog_operational_intensity: Backend program operational intensity.
      custom_call_occurrences: Number of occurrences for the custom call row. If
        None, writes a null (missing) `occurrences` cell in the roofline table
        to exercise the missing-occurrences fallback.
      custom_call_time_us: Total self time for the custom call in microseconds.
    """
    self._mock_roofline_session(
        program_row={
            "occurrences": 1.0,
            "total_time": prog_total_time_us,
            "total_self_time": prog_total_time_us,
            "total_self_time_percent": 1.0,
            "measured_flop_rate": prog_flop_rate,
            "model_flop_rate": prog_model_flop_rate,
            "measured_memory_bw": prog_mem_bw_gibs,
            "hbm_bw": 752.54,
            "operational_intensity": prog_operational_intensity,
            "bound_by": "HBM",
            "roofline_efficiency": 0.4933,
            "compute_efficiency": 0.0,
            "max_mem_bw_utilization": 0.4933,
        },
        op_rows=[{
            "rank": 1.0,
            "category": "custom-call",
            "operation": "custom-call.1",
            "occurrences": custom_call_occurrences,
            "total_time": custom_call_time_us,
            "total_self_time": custom_call_time_us,
            "total_self_time_percent": custom_call_time_us / prog_total_time_us,
            "measured_flop_rate": custom_call_flop_rate,
            "model_flop_rate": custom_call_model_flop_rate,
            "measured_memory_bw": 77.15,
            "hbm_bw": 77.15,
            "bound_by": "Unknown",
            "roofline_efficiency": 0.0471,
            "compute_efficiency": 0.0,
            "max_mem_bw_utilization": 0.0471,
        }],
    )

  def _get_program(self, top_n: int = 15) -> Mapping[str, Any]:
    return json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", top_n=top_n, bypass_cache=True
        )
    )["program"]

  def _run_mixed_costed_and_uncosted_session(
      self,
  ) -> tuple[Mapping[str, Any], _MixedCustomCallMetrics]:
    """Mocks and runs a session mixing costed and uncosted custom calls.

    Returns:
      A pair of (parsed_roofline_response, expected_metrics).
    """
    prog_time_us = 10000.0
    attn_per_exec_flops = float(4 * 32 * 1024 * 1024 * 128)
    attn_occ = 2.0
    attn_time_us = 104.0
    attn_rate = (attn_per_exec_flops * attn_occ) / (attn_time_us * 1e3)
    attn_eff = attn_rate / 946700.0

    uncosted_per_exec_flops = float(4 * 8 * 512 * 512 * 64)
    uncosted_occ = 4.0
    uncosted_time_us = 20.0
    uncosted_total_flops = uncosted_per_exec_flops * uncosted_occ
    uncosted_rate = uncosted_total_flops / (uncosted_time_us * 1e3)
    uncosted_eff = uncosted_rate / 946700.0

    other_ops_flops = 1e12
    backend_prog_flops = other_ops_flops + attn_per_exec_flops * attn_occ
    backend_prog_rate = backend_prog_flops / (prog_time_us * 1e3)
    prog_mem_bw_gibs = 100.0

    self._mock_roofline_session(
        program_row={
            "occurrences": 1.0,
            "total_time": prog_time_us,
            "measured_flop_rate": backend_prog_rate,
            "measured_memory_bw": prog_mem_bw_gibs,
            "hbm_bw": 80.0,
            "operational_intensity": (
                backend_prog_rate / (prog_mem_bw_gibs * 2**30 / 1e9)
            ),
            "bound_by": "Compute",
            "roofline_efficiency": backend_prog_rate / 946700.0,
            "compute_efficiency": backend_prog_rate / 946700.0,
            "max_mem_bw_utilization": 80.0 / 1525.5,
        },
        op_rows=[
            {
                "rank": 1.0,
                "category": "custom-call",
                "operation": "flash_attention_costed.1",
                "occurrences": attn_occ,
                "total_self_time": attn_time_us,
                "total_self_time_percent": attn_time_us / prog_time_us,
                "measured_flop_rate": attn_rate,
                "operational_intensity": 882.6397,
                "bottleneck_operational_intensity": 882.6397,
                "bound_by": "Compute",
                "roofline_efficiency": attn_eff,
                "compute_efficiency": attn_eff,
                "max_mem_bw_utilization": 0.1,
                "optimal_flop_rate": 946700.0,
            },
            {
                "rank": 2.0,
                "category": "custom-call",
                "operation": "flash_attention_uncosted.1",
                "occurrences": uncosted_occ,
                "total_self_time": uncosted_time_us,
                "total_self_time_percent": uncosted_time_us / prog_time_us,
                "measured_flop_rate": 0.0,
                "bound_by": "Unknown",
                "roofline_efficiency": 0.0,
                "compute_efficiency": 0.0,
                "max_mem_bw_utilization": 0.02,
            },
        ],
        op_profile_children=[
            {
                "name": "flash_attention_costed.1",
                "xla": {
                    "expression": (
                        "%flash_attention_costed.1 = bf16[32,1024,128]"
                        " custom-call(bf16[32,1024,128] %q,"
                        " bf16[32,1024,128] %k, bf16[32,1024,128] %v),"
                        ' custom_call_target="tpu_custom_call"'
                    )
                },
            },
            {
                "name": "flash_attention_uncosted.1",
                "xla": {
                    "expression": (
                        "%flash_attention_uncosted.1 = bf16[8,512,64]"
                        " custom-call(bf16[8,512,64] %q,"
                        " bf16[8,512,64] %k, bf16[8,512,64] %v),"
                        ' custom_call_target="tpu_custom_call"'
                    )
                },
            },
        ],
    )
    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )
    expected_new_flops = backend_prog_flops + uncosted_total_flops
    expected_new_rate = expected_new_flops / (prog_time_us * 1e3)
    metrics = _MixedCustomCallMetrics(
        expected_prog_rate=expected_new_rate,
        expected_prog_oi=expected_new_rate / (prog_mem_bw_gibs * 2**30 / 1e9),
        expected_prog_eff=expected_new_rate / 946700.0,
        expected_derived_fraction=uncosted_total_flops / expected_new_flops,
        costed_eff=attn_eff,
        uncosted_eff=uncosted_eff,
    )
    return parsed, metrics

  def test_program_operational_intensity_converts_gibs_to_gb(self):
    # Pick the cost-model remainder so the recomputed program rate is
    # 312,992.93 GFLOP/s over 1000 us: 312992.93e6 - 2**38 FLOPs.
    cost_model_flops = 312992.93e6 - 2**38
    self._mock_derived_custom_call_session(
        prog_total_time_us=1000.0,
        prog_flop_rate=cost_model_flops / 1e6,
        prog_mem_bw_gibs=1011.98,
        custom_call_flop_rate=0.0,
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )

    program = parsed["program"]
    self.assertAlmostEqual(
        program["measured_flop_rate_gflops"], 312992.93, places=2
    )
    # 312992.93 GFLOP/s / (1011.98 GiB/s * 2**30 / 1e9) = 288.04 FLOP/byte.
    # Dividing by GiB/s directly would give 309.29 (7.37 % too high).
    self.assertAlmostEqual(
        program["operational_intensity_flop_per_byte"], 288.04, delta=0.01
    )

  def test_program_flops_provenance_is_mixed_with_cost_model_remainder(self):
    cost_model_flops = 312992.93e6 - 2**38
    self._mock_derived_custom_call_session(
        prog_total_time_us=1000.0,
        prog_flop_rate=cost_model_flops / 1e6,
        prog_mem_bw_gibs=1011.98,
        custom_call_flop_rate=0.0,
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )

    program = parsed["program"]
    self.assertEqual(program["flops_provenance"], "mixed")
    self.assertAlmostEqual(
        program["derived_flops_fraction"], 2**38 / 312992.93e6, places=4
    )
    self.assertEqual(
        parsed["top_operations"][0]["flops_provenance"], "derived_from_shapes"
    )

  def test_program_flops_provenance_is_derived_when_backend_flops_are_zero(
      self,
  ):
    self._mock_derived_custom_call_session(
        prog_total_time_us=396.32,
        prog_flop_rate=0.0,
        prog_mem_bw_gibs=77.15,
        custom_call_flop_rate=0.0,
    )

    program = self._get_program()

    self.assertEqual(program["flops_provenance"], "derived_from_shapes")
    self.assertEqual(program["derived_flops_fraction"], 1.0)

  def test_replaced_flops_use_program_rate_column(self):
    # The program has measured FLOPs, so the custom call is checked against
    # measured_flop_rate (0 here), not its model_flop_rate. Its shape-derived
    # FLOPs are added on top of the other ops' measured FLOPs.
    self._mock_derived_custom_call_session(
        prog_total_time_us=396.32,
        prog_flop_rate=1000.0,
        prog_mem_bw_gibs=77.15,
        custom_call_flop_rate=0.0,
        prog_model_flop_rate=1000.0,
        custom_call_model_flop_rate=1000.0,
    )

    program = self._get_program()

    cost_model_flops = 1000.0 * 396.32e3
    self.assertEqual(program["flops_provenance"], "mixed")
    self.assertAlmostEqual(
        program["measured_flop_rate_gflops"],
        (cost_model_flops + 2**38) / 396.32e3,
        places=2,
    )

  def test_program_without_measured_flops_uses_model_column(self):
    self._mock_derived_custom_call_session(
        prog_total_time_us=396.32,
        prog_flop_rate=0.0,
        prog_mem_bw_gibs=77.15,
        custom_call_flop_rate=0.0,
        prog_model_flop_rate=1000.0,
        custom_call_model_flop_rate=0.0,
    )

    program = self._get_program()

    cost_model_flops = 1000.0 * 396.32e3
    self.assertEqual(program["flops_provenance"], "mixed")
    self.assertAlmostEqual(
        program["derived_flops_fraction"],
        2**38 / (2**38 + cost_model_flops),
        places=4,
    )

  def test_opaque_and_derived_custom_calls_are_mixed_for_any_top_n(self):
    self._mock_roofline_session(
        program_row={
            "total_time": 1000.0,
            "measured_flop_rate": 0.0,
            "measured_memory_bw": 77.15,
            "hbm_bw": 77.15,
            "bound_by": "HBM",
            "max_mem_bw_utilization": 0.0471,
        },
        op_rows=[
            {
                "rank": 1.0,
                "category": "custom-call",
                "operation": "custom-call.1",
                "occurrences": 1.0,
                "total_self_time": 600.0,
                "total_self_time_percent": 0.6,
                "bound_by": "Unknown",
                "max_mem_bw_utilization": 0.0471,
            },
            {
                "rank": 2.0,
                "category": "custom-call",
                "operation": "custom-call.2",
                "occurrences": 1.0,
                "total_self_time": 400.0,
                "total_self_time_percent": 0.4,
                "bound_by": "Unknown",
            },
        ],
    )

    program_top_1 = self._get_program(top_n=1)
    program_top_5 = self._get_program(top_n=5)

    self.assertEqual(program_top_1["flops_provenance"], "mixed")
    self.assertTrue(program_top_1["has_opaque_custom_calls"])
    self.assertEqual(program_top_1, program_top_5)

  def test_bottleneck_intensity_recomputed_for_hbm_bound_program(self):
    prog_time_us = 1000.0
    # Adding 2**38 shape-derived FLOPs to 1e11 cost-model FLOPs raises compute
    # efficiency to 39.6%, still below the 49.33% HBM utilization.
    self._mock_roofline_session(
        program_row={
            "total_time": prog_time_us,
            "measured_flop_rate": 100000.0,
            "measured_memory_bw": 1011.98,
            "hbm_bw": 752.54,
            "operational_intensity": 92.0,
            "hbm_operational_intensity": 123.7,
            "bottleneck_operational_intensity": 123.7,
            "bound_by": "HBM",
            "compute_efficiency": 100000.0 / 946700.0,
            "max_mem_bw_utilization": 0.4933,
            "optimal_flop_rate": 202716.4,
        },
        op_rows=[{
            "rank": 1.0,
            "category": "custom-call",
            "operation": "custom-call.1",
            "occurrences": 1.0,
            "total_self_time": 396.32,
            "total_self_time_percent": 0.39632,
            "measured_flop_rate": 0.0,
            "measured_memory_bw": 77.15,
            "hbm_bw": 77.15,
            "bottleneck_operational_intensity": 0.0,
            "bound_by": "Unknown",
            "max_mem_bw_utilization": 0.0471,
            "optimal_flop_rate": 0.0,
        }],
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )
    program = parsed["program"]

    new_rate = (1e11 + 2**38) / (prog_time_us * 1e3)
    peak_hbm_gb = 1525.5 * 2**30 / 1e9
    self.assertEqual(program["bound_by"], "HBM")
    self.assertEqual(program["bound_by_ridge_point_flop_per_byte"], 577.963)
    self.assertAlmostEqual(
        program["bottleneck_operational_intensity_flop_per_byte"],
        new_rate / (752.54 * 2**30 / 1e9),
        places=3,
    )
    self.assertLess(
        program["bottleneck_operational_intensity_flop_per_byte"],
        program["bound_by_ridge_point_flop_per_byte"],
    )
    self.assertAlmostEqual(
        program["optimal_flop_rate_gflops"], new_rate / 0.4933, places=1
    )
    # optimal_flop_rate = bottleneck_OI x peak_hbm_bw_GB, to within the
    # rounding of max_mem_bw_utilization (752.54 / 1525.5 = 0.49331).
    self.assertAlmostEqual(
        program["optimal_flop_rate_gflops"]
        / (
            program["bottleneck_operational_intensity_flop_per_byte"]
            * peak_hbm_gb
        ),
        1.0,
        places=3,
    )
    op = parsed["top_operations"][0]
    self.assertEqual(op["bound_by"], "Compute")
    self.assertEqual(
        op["bottleneck_operational_intensity_flop_per_byte"],
        op["operational_intensity_flop_per_byte"],
    )
    self.assertAlmostEqual(op["optimal_flop_rate_gflops"], 946700.0, places=1)

  def test_intensity_fallback_scales_backend_value_without_memory_bw(self):
    self._mock_derived_custom_call_session(
        prog_total_time_us=1000.0,
        prog_flop_rate=1000.0,
        prog_mem_bw_gibs=0.0,
        custom_call_flop_rate=0.0,
        prog_operational_intensity=100.0,
    )

    program = self._get_program()

    orig_flops = 1000.0 * 1000.0e3
    new_flops = orig_flops + 2**38
    self.assertEqual(program["flops_provenance"], "mixed")
    self.assertAlmostEqual(
        program["operational_intensity_flop_per_byte"],
        100.0 * new_flops / orig_flops,
        places=3,
    )

  def test_intensity_fallback_uses_derived_bytes_when_fully_derived(self):
    self._mock_derived_custom_call_session(
        prog_total_time_us=396.32,
        prog_flop_rate=0.0,
        prog_mem_bw_gibs=0.0,
        custom_call_flop_rate=0.0,
    )

    program = self._get_program()

    # Operand and result bytes: 2 * (4*4096*2048 + 2048*4096 + 4*4096*4096).
    derived_bytes = 2 * (4 * 4096 * 2048 + 2048 * 4096 + 4 * 4096 * 4096)
    self.assertEqual(program["flops_provenance"], "derived_from_shapes")
    self.assertAlmostEqual(
        program["operational_intensity_flop_per_byte"],
        2**38 / derived_bytes,
        places=3,
    )

  def test_intensity_fallback_keeps_backend_value_when_mixed(self):
    # Mixed program, no memory bandwidth and no backend intensity: the
    # custom call's bytes are not the program bytes, so keep the backend 0.
    self._mock_derived_custom_call_session(
        prog_total_time_us=1000.0,
        prog_flop_rate=1000.0,
        prog_mem_bw_gibs=0.0,
        custom_call_flop_rate=0.0,
    )

    program = self._get_program()

    self.assertEqual(program["flops_provenance"], "mixed")
    self.assertEqual(program["operational_intensity_flop_per_byte"], 0.0)

  @parameterized.named_parameters(
      dict(
          testcase_name="multi_occurrence_contraction",
          op_name="grouped_matmul.1",
          occurrences=3464.0,
          op_expr=(
              "%grouped_matmul.1 = bf16[4,4096,4096] custom-call("
              "bf16[4,4096,2048] %lhs, bf16[2048,4096] %rhs),"
              ' custom_call_target="tpu_custom_call"'
          ),
          prog_measured_rate=2628.58,
          prog_model_rate=2628.58,
          op_measured_rate=35541.46,
          op_model_rate=35541.46,
          op_compute_eff=0.1502,
          op_roofline_eff=0.45,
          op_oi=31.03,
          op_bound_by="HBM",
      ),
      dict(
          testcase_name="multi_occurrence_attention",
          op_name="flash_attention_fwd.1",
          occurrences=2.0,
          op_expr=(
              "%flash_attention_fwd.1 = bf16[32,1024,128] custom-call("
              "bf16[32,1024,128] %q, bf16[32,1024,128] %k,"
              ' bf16[32,1024,128] %v), custom_call_target="tpu_custom_call"'
          ),
          prog_measured_rate=9669.53,
          prog_model_rate=18145.19,
          op_measured_rate=331400.0,
          op_model_rate=331400.0,
          op_compute_eff=0.3501,
          op_roofline_eff=0.3501,
          op_oi=882.6397,
          op_bound_by="Compute",
      ),
      dict(
          testcase_name="opaque_shapes_with_backend_flops",
          op_name="custom_norm.1",
          occurrences=10.0,
          op_expr=(
              "%custom_norm.1 = bf16[1024] custom-call(bf16[1024] %x),"
              ' custom_call_target="tpu_custom_call"'
          ),
          prog_measured_rate=5000.0,
          prog_model_rate=5000.0,
          op_measured_rate=2000.0,
          op_model_rate=2000.0,
          op_compute_eff=0.0021,
          op_roofline_eff=0.12,
          op_oi=12.5,
          op_bound_by="HBM",
      ),
      dict(
          testcase_name="model_flop_rate_column_only",
          op_name="custom-call.1",
          occurrences=4.0,
          op_expr=(
              "%custom-call.1 = bf16[4,4096,4096] custom-call("
              "bf16[4,4096,2048] %p0, bf16[2048,4096] %p1)"
          ),
          prog_measured_rate=0.0,
          prog_model_rate=4000.0,
          op_measured_rate=0.0,
          op_model_rate=2500.0,
          op_compute_eff=0.0026,
          op_roofline_eff=0.25,
          op_oi=45.0,
          op_bound_by="HBM",
      ),
  )
  def test_preserves_backend_flops_when_custom_call_has_positive_flops(
      self,
      op_name: str,
      occurrences: float,
      op_expr: str,
      prog_measured_rate: float,
      prog_model_rate: float,
      op_measured_rate: float,
      op_model_rate: float,
      op_compute_eff: float,
      op_roofline_eff: float,
      op_oi: float,
      op_bound_by: str,
  ):
    self._mock_roofline_session(
        program_row={
            "occurrences": 1.0,
            "total_time": 10000.0,
            "total_self_time": 10000.0,
            "total_self_time_percent": 1.0,
            "measured_flop_rate": prog_measured_rate,
            "model_flop_rate": prog_model_rate,
            "measured_memory_bw": 25.84,
            "hbm_bw": 12.22,
            "operational_intensity": 348.4733,
            "bottleneck_operational_intensity": 348.4733,
            "bound_by": "Compute",
            "roofline_efficiency": 0.0094,
            "compute_efficiency": 0.0094,
            "max_mem_bw_utilization": 0.0036,
            "optimal_flop_rate": 946700.0,
        },
        op_rows=[{
            "rank": 1.0,
            "category": "custom-call",
            "operation": op_name,
            "occurrences": occurrences,
            "total_time": 200.0,
            "total_self_time": 200.0,
            "total_self_time_percent": 0.02,
            "measured_flop_rate": op_measured_rate,
            "model_flop_rate": op_model_rate,
            "measured_memory_bw": 100.0,
            "hbm_bw": 100.0,
            "operational_intensity": op_oi,
            "bottleneck_operational_intensity": op_oi,
            "bound_by": op_bound_by,
            "roofline_efficiency": op_roofline_eff,
            "compute_efficiency": op_compute_eff,
            "max_mem_bw_utilization": 0.0656,
            "optimal_flop_rate": 500000.0,
        }],
        op_profile_children=[{
            "name": op_name,
            "xla": {"expression": op_expr},
        }],
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )
    with self.subTest("program"):
      expected_program = {
          "flops_provenance": "xla_cost_model",
          "derived_flops_fraction": 0.0,
          "has_opaque_custom_calls": False,
          "operational_intensity_flop_per_byte": 348.4733,
          "measured_flop_rate_gflops": prog_measured_rate,
          "compute_efficiency_percent": "0.94%",
      }
      self.assertEqual(
          _select_fields(parsed["program"], expected_program),
          expected_program,
      )
    with self.subTest("program_bound_by_provenance"):
      self.assertNotIn("bound_by_provenance", parsed["program"])
    with self.subTest("top_operations"):
      expected_op = {
          "flops_provenance": "xla_cost_model",
          "bound_by": op_bound_by,
          "operational_intensity_flop_per_byte": op_oi,
          "compute_efficiency_percent": f"{op_compute_eff * 100.0:.2f}%",
          "roofline_efficiency_percent": f"{op_roofline_eff * 100.0:.2f}%",
      }
      self.assertEqual(
          [_select_fields(op, expected_op) for op in parsed["top_operations"]],
          [expected_op],
      )

  @parameterized.named_parameters(*_OCCURRENCE_SCALING_CASES)
  def test_scales_program_metrics_by_occurrences_when_backend_flops_zero(
      self,
      occurrences: float | None,
      effective_occurrences: float,
  ):
    op_time_us = 1000.0 * effective_occurrences
    prog_time_us = 2000.0 * effective_occurrences
    prog_mem_bw_gibs = 500.0
    self._mock_derived_custom_call_session(
        prog_total_time_us=prog_time_us,
        prog_flop_rate=10000.0,
        prog_mem_bw_gibs=prog_mem_bw_gibs,
        custom_call_flop_rate=0.0,
        custom_call_occurrences=occurrences,
        custom_call_time_us=op_time_us,
    )

    program = self._get_program()
    total_derived_flops = float(2**38) * effective_occurrences
    cost_model_flops = 10000.0 * prog_time_us * 1e3
    expected_prog_flops = cost_model_flops + total_derived_flops
    expected_prog_rate = expected_prog_flops / (prog_time_us * 1e3)
    expected_prog_oi = expected_prog_rate / (prog_mem_bw_gibs * 2**30 / 1e9)

    with self.subTest("flops_provenance"):
      self.assertEqual(program["flops_provenance"], "mixed")
    with self.subTest("measured_flop_rate_gflops"):
      self.assertAlmostEqual(
          program["measured_flop_rate_gflops"], expected_prog_rate, places=2
      )
    with self.subTest("operational_intensity_flop_per_byte"):
      self.assertAlmostEqual(
          program["operational_intensity_flop_per_byte"],
          expected_prog_oi,
          places=3,
      )
    with self.subTest("derived_flops_fraction"):
      self.assertAlmostEqual(
          program["derived_flops_fraction"],
          total_derived_flops / expected_prog_flops,
          places=4,
      )

  @parameterized.named_parameters(*_OCCURRENCE_SCALING_CASES)
  def test_scales_op_metrics_by_occurrences_when_backend_flops_zero(
      self,
      occurrences: float | None,
      effective_occurrences: float,
  ):
    op_time_us = 1000.0 * effective_occurrences
    prog_time_us = 2000.0 * effective_occurrences
    self._mock_derived_custom_call_session(
        prog_total_time_us=prog_time_us,
        prog_flop_rate=10000.0,
        prog_mem_bw_gibs=500.0,
        custom_call_flop_rate=0.0,
        custom_call_occurrences=occurrences,
        custom_call_time_us=op_time_us,
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )
    per_exec_flops = float(2**38)
    per_exec_bytes = float(
        2 * (4 * 4096 * 2048 + 2048 * 4096 + 4 * 4096 * 4096)
    )
    expected_op_rate = (per_exec_flops * effective_occurrences) / (
        op_time_us * 1e3
    )
    expected_op_eff = expected_op_rate / 946700.0

    with self.subTest("summary"):
      expected_op = {
          "flops_provenance": "derived_from_shapes",
          "compute_efficiency_percent": f"{expected_op_eff * 100.0:.2f}%",
      }
      self.assertEqual(
          [_select_fields(op, expected_op) for op in parsed["top_operations"]],
          [expected_op],
      )
    with self.subTest("operational_intensity_flop_per_byte"):
      # Operational intensity is FLOPs/bytes so occurrences cancel out.
      self.assertAlmostEqual(
          parsed["top_operations"][0]["operational_intensity_flop_per_byte"],
          per_exec_flops / per_exec_bytes,
          places=4,
      )

  def test_scales_derived_bytes_by_occurrences_for_pure_derived_program(self):
    self._mock_roofline_session(
        program_row={
            "occurrences": 1.0,
            "total_time": 1000.0,
            "measured_flop_rate": 0.0,
            "measured_memory_bw": 0.0,
            "hbm_bw": 0.0,
            "bound_by": "Unknown",
            "max_mem_bw_utilization": 0.0,
        },
        op_rows=[
            {
                "rank": 1.0,
                "category": "custom-call",
                "operation": "matmul_small.1",
                "occurrences": 10.0,
                "total_self_time": 500.0,
                "total_self_time_percent": 0.5,
                "measured_flop_rate": 0.0,
                "bound_by": "Unknown",
                "max_mem_bw_utilization": 0.0,
            },
            {
                "rank": 2.0,
                "category": "custom-call",
                "operation": "matmul_large.1",
                "occurrences": 2.0,
                "total_self_time": 500.0,
                "total_self_time_percent": 0.5,
                "measured_flop_rate": 0.0,
                "bound_by": "Unknown",
                "max_mem_bw_utilization": 0.0,
            },
        ],
        op_profile_children=[
            {
                "name": "matmul_small.1",
                "xla": {
                    "expression": (
                        "%matmul_small.1 = bf16[64,64] custom-call("
                        "bf16[64,64] %a, bf16[64,64] %b)"
                    )
                },
            },
            {
                "name": "matmul_large.1",
                "xla": {
                    "expression": (
                        "%matmul_large.1 = bf16[512,512] custom-call("
                        "bf16[512,512] %c, bf16[512,512] %d)"
                    )
                },
            },
        ],
    )

    program = self._get_program()

    small_flops = 2 * 64 * 64 * 64 * 10
    small_bytes = 2 * (3 * 64 * 64) * 10
    large_flops = 2 * 512 * 512 * 512 * 2
    large_bytes = 2 * (3 * 512 * 512) * 2
    expected_oi = (small_flops + large_flops) / (small_bytes + large_bytes)
    self.assertEqual(program["flops_provenance"], "derived_from_shapes")
    self.assertEqual(program["derived_flops_fraction"], 1.0)
    self.assertAlmostEqual(
        program["operational_intensity_flop_per_byte"], expected_oi, places=4
    )

  def test_annotation_custom_call_not_marked_opaque(self):
    self._mock_roofline_session(
        program_row={
            "occurrences": 1.0,
            "total_time": 1000.0,
            "measured_flop_rate": 5000.0,
            "measured_memory_bw": 100.0,
            "hbm_bw": 100.0,
            "operational_intensity": 46.5661,
            "bound_by": "HBM",
            "roofline_efficiency": 0.0656,
            "compute_efficiency": 0.0053,
            "max_mem_bw_utilization": 0.0656,
        },
        op_rows=[{
            "rank": 1.0,
            "category": "custom-call",
            "operation": "sharding_annotation.1",
            "occurrences": 4.0,
            "total_self_time": 10.0,
            "total_self_time_percent": 0.01,
            "measured_flop_rate": 0.0,
            "bound_by": "HBM",
            "max_mem_bw_utilization": 0.01,
        }],
        op_profile_children=[{
            "name": "sharding_annotation.1",
            "xla": {
                "expression": (
                    "%sharding_annotation.1 = bf16[4,128] custom-call("
                    'bf16[4,128] %p0), custom_call_target="Sharding"'
                )
            },
        }],
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )
    with self.subTest("program"):
      expected_program = {
          "flops_provenance": "xla_cost_model",
          "has_opaque_custom_calls": False,
      }
      self.assertEqual(
          _select_fields(parsed["program"], expected_program),
          expected_program,
      )
    with self.subTest("top_operations"):
      expected_op = {
          "flops_provenance": "xla_cost_model",
          "bound_by": "HBM",
      }
      self.assertEqual(
          [_select_fields(op, expected_op) for op in parsed["top_operations"]],
          [expected_op],
      )

  def test_mixed_custom_calls_updates_program_metrics(self):
    parsed, metrics = self._run_mixed_costed_and_uncosted_session()
    program = parsed["program"]

    with self.subTest("summary"):
      expected_summary = {
          "flops_provenance": "mixed",
          "has_opaque_custom_calls": False,
          "compute_efficiency_percent": (
              f"{metrics.expected_prog_eff * 100.0:.2f}%"
          ),
      }
      self.assertEqual(
          _select_fields(program, expected_summary), expected_summary
      )
    with self.subTest("measured_flop_rate_gflops"):
      self.assertAlmostEqual(
          program["measured_flop_rate_gflops"],
          metrics.expected_prog_rate,
          places=2,
      )
    with self.subTest("operational_intensity_flop_per_byte"):
      self.assertAlmostEqual(
          program["operational_intensity_flop_per_byte"],
          metrics.expected_prog_oi,
          places=3,
      )
    with self.subTest("derived_flops_fraction"):
      self.assertAlmostEqual(
          program["derived_flops_fraction"],
          metrics.expected_derived_fraction,
          places=4,
      )

  def test_mixed_custom_calls_preserves_costed_and_derives_uncosted_ops(self):
    parsed, metrics = self._run_mixed_costed_and_uncosted_session()
    ops_by_name = {op["name"]: op for op in parsed["top_operations"]}

    with self.subTest("operation_names"):
      self.assertCountEqual(
          ops_by_name,
          ["flash_attention_costed.1", "flash_attention_uncosted.1"],
      )
    with self.subTest("costed_op"):
      expected_costed = {
          "flops_provenance": "xla_cost_model",
          "compute_efficiency_percent": f"{metrics.costed_eff * 100.0:.2f}%",
          "operational_intensity_flop_per_byte": 882.6397,
      }
      self.assertEqual(
          _select_fields(
              ops_by_name.get("flash_attention_costed.1", {}), expected_costed
          ),
          expected_costed,
      )
    with self.subTest("uncosted_op"):
      expected_uncosted = {
          "flops_provenance": "derived_from_shapes",
          "compute_efficiency_percent": f"{metrics.uncosted_eff * 100.0:.2f}%",
          "bound_by": "Compute",
      }
      self.assertEqual(
          _select_fields(
              ops_by_name.get("flash_attention_uncosted.1", {}),
              expected_uncosted,
          ),
          expected_uncosted,
      )

  def test_zero_backend_flops_with_positive_cost_estimate_is_opaque(self):
    self._mock_roofline_session(
        program_row={
            "occurrences": 1.0,
            "total_time": 1000.0,
            "measured_flop_rate": 5000.0,
            "measured_memory_bw": 100.0,
            "hbm_bw": 100.0,
            "operational_intensity": 46.5661,
            "bound_by": "HBM",
            "roofline_efficiency": 0.0656,
            "compute_efficiency": 0.0053,
            "max_mem_bw_utilization": 0.0656,
        },
        op_rows=[{
            "rank": 1.0,
            "category": "custom-call",
            "operation": "kernel_with_est.1",
            "occurrences": 2.0,
            "total_self_time": 100.0,
            "total_self_time_percent": 0.1,
            "measured_flop_rate": 0.0,
            "bound_by": "HBM",
            "max_mem_bw_utilization": 0.05,
        }],
        op_profile_children=[{
            "name": "kernel_with_est.1",
            "xla": {
                "expression": (
                    "%kernel_with_est.1 = bf16[1024] custom-call("
                    'bf16[1024] %p0), custom_call_target="tpu_custom_call",'
                    ' backend_config={"custom_call_config":'
                    '{"cost_estimate":{"flops":"1000000",'
                    '"bytes_accessed":"4096"}}}'
                )
            },
        }],
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )
    self.assertTrue(parsed["program"]["has_opaque_custom_calls"])
    self.assertEqual(
        parsed["top_operations"][0]["flops_provenance"], "opaque_custom_call"
    )
    self.assertEqual(
        parsed["top_operations"][0]["bound_by"], "CustomCall (opaque)"
    )

  def test_program_bound_flips_from_hbm_to_compute_with_derived_flops(self):
    # Adding 4 occurrences of 2**38 FLOPs over 1000 us raises compute
    # efficiency above the 49.33% HBM utilization, flipping bound_by to Compute.
    self._mock_derived_custom_call_session(
        prog_total_time_us=1000.0,
        prog_flop_rate=10000.0,
        prog_mem_bw_gibs=1011.98,
        custom_call_flop_rate=0.0,
        custom_call_occurrences=4.0,
        custom_call_time_us=1000.0,
    )

    program = self._get_program()

    self.assertEqual(program["bound_by"], "Compute")
    self.assertEqual(
        program["bottleneck_operational_intensity_flop_per_byte"],
        program["operational_intensity_flop_per_byte"],
    )

  def test_derived_flop_rate_uses_total_time_when_different_from_self_time(
      self,
  ):
    # Backend measured_flop_rate and shape-derived FLOP rates divide by
    # total_time (1000 us), not total_self_time (400 us).
    self._mock_roofline_session(
        program_row={
            "total_time": 1000.0,
            "total_self_time": 1000.0,
            "total_self_time_percent": 1.0,
            "measured_flop_rate": 0.0,
            "measured_memory_bw": 100.0,
            "hbm_bw": 100.0,
            "bound_by": "HBM",
            "max_mem_bw_utilization": 0.1,
        },
        op_rows=[{
            "rank": 1.0,
            "category": "custom-call",
            "operation": "custom-call.1",
            "total_time": 1000.0,
            "total_self_time": 400.0,
            "total_self_time_percent": 0.4,
            "measured_flop_rate": 0.0,
            "measured_memory_bw": 100.0,
            "hbm_bw": 100.0,
            "bound_by": "Unknown",
            "max_mem_bw_utilization": 0.1,
        }],
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )
    program = parsed["program"]
    op = parsed["top_operations"][0]

    self.assertEqual(program["flops_provenance"], "derived_from_shapes")
    self.assertEqual(program["derived_flops_fraction"], 1.0)
    self.assertEqual(op["compute_efficiency_percent"], "29.04%")

  def test_nonzero_backend_flops_preserved_across_self_and_total_time(self):
    self._mock_roofline_session(
        program_row={
            "total_time": 1000.0,
            "total_self_time": 1000.0,
            "total_self_time_percent": 1.0,
            "measured_flop_rate": 500.0,
            "measured_memory_bw": 100.0,
            "hbm_bw": 100.0,
            "bound_by": "HBM",
            "max_mem_bw_utilization": 0.1,
        },
        op_rows=[{
            "rank": 1.0,
            "category": "custom-call",
            "operation": "custom-call.1",
            "total_time": 1000.0,
            "total_self_time": 400.0,
            "total_self_time_percent": 0.4,
            "measured_flop_rate": 500.0,
            "measured_memory_bw": 100.0,
            "hbm_bw": 100.0,
            "bound_by": "Unknown",
            "max_mem_bw_utilization": 0.1,
        }],
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )

    self.assertEqual(parsed["program"]["flops_provenance"], "xla_cost_model")
    self.assertEqual(parsed["program"]["derived_flops_fraction"], 0.0)
    self.assertEqual(
        parsed["top_operations"][0]["flops_provenance"], "xla_cost_model"
    )

  def test_negative_total_time_falls_back_to_self_time(self):
    # A malformed negative total_time must fall back to total_self_time when
    # deriving custom-call FLOP rates.
    self._mock_roofline_session(
        program_row={
            "total_time": 396.32,
            "total_self_time": 396.32,
            "total_self_time_percent": 1.0,
            "measured_flop_rate": 0.0,
            "measured_memory_bw": 77.15,
            "hbm_bw": 77.15,
            "bound_by": "HBM",
            "max_mem_bw_utilization": 0.0471,
        },
        op_rows=[{
            "rank": 1.0,
            "category": "custom-call",
            "operation": "custom-call.1",
            "total_time": -5.0,
            "total_self_time": 396.32,
            "total_self_time_percent": 1.0,
            "measured_flop_rate": 0.0,
            "measured_memory_bw": 77.15,
            "hbm_bw": 77.15,
            "bound_by": "Unknown",
            "max_mem_bw_utilization": 0.0471,
        }],
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )
    program = parsed["program"]
    op = parsed["top_operations"][0]

    self.assertEqual(program["flops_provenance"], "derived_from_shapes")
    self.assertEqual(program["derived_flops_fraction"], 1.0)
    self.assertAlmostEqual(
        program["measured_flop_rate_gflops"], 2**38 / 396.32e3, places=2
    )
    self.assertEqual(op["compute_efficiency_percent"], "73.26%")

  def test_custom_call_share_matches_name_case_and_expression(self):
    self._mock_roofline_session(
        program_row={
            "total_time": 1000.0,
            "total_self_time": 1000.0,
            "total_self_time_percent": 1.0,
            "bound_by": "HBM",
        },
        op_rows=[
            {
                "rank": 1.0,
                "category": "other",
                "operation": "my_flash_attn",
                "total_time": 300.0,
                "total_self_time": 300.0,
                "total_self_time_percent": 0.3,
                "bound_by": "Unknown",
            },
            {
                "rank": 2.0,
                "category": "other",
                "operation": "CUSTOM_CALL.3",
                "total_time": 200.0,
                "total_self_time": 200.0,
                "total_self_time_percent": 0.2,
                "bound_by": "Unknown",
            },
            {
                "rank": 3.0,
                "category": "loop fusion",
                "operation": "fusion.1",
                "total_time": 500.0,
                "total_self_time": 500.0,
                "total_self_time_percent": 0.5,
                "bound_by": "HBM",
            },
        ],
    )
    self.enter_context(
        mock.patch.object(
            get_roofline_model_tool,
            "fetch_op_profile_expressions",
            autospec=True,
            return_value={
                "my_flash_attn": (
                    "%my_flash_attn = f32[8] custom-call(f32[8] %p0)"
                ),
            },
        )
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )

    self.assertEqual(parsed["custom_call_share_pct"], 50.0)
    self.assertIn("custom_call_warning", parsed)

  def test_custom_call_share_fetches_op_profile_when_self_time_rows_skipped(
      self,
  ):
    self._mock_roofline_session(
        program_row={
            "total_time": 1000.0,
            "total_self_time": 1000.0,
            "total_self_time_percent": 1.0,
            "bound_by": "HBM",
        },
        op_rows=[
            {
                "rank": 1.0,
                "category": "other",
                "operation": "my_flash_attn",
                "total_time": 0.0,
                "total_self_time": 0.0,
                "total_self_time_percent": 0.5,
                "bound_by": "Unknown",
            },
        ],
    )
    mock_fetch = self.enter_context(
        mock.patch.object(
            get_roofline_model_tool,
            "fetch_op_profile_expressions",
            autospec=True,
            return_value={
                "my_flash_attn": (
                    "%my_flash_attn = f32[8] custom-call(f32[8] %p0)"
                ),
            },
        )
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )

    self.assertEqual(parsed["custom_call_share_pct"], 50.0)
    mock_fetch.assert_called_once()

  def test_custom_call_share_skips_op_profile_for_known_categories_and_zero_time(
      self,
  ):
    self._mock_roofline_session(
        program_row={
            "total_time": 1000.0,
            "total_self_time": 1000.0,
            "total_self_time_percent": 1.0,
            "bound_by": "HBM",
        },
        op_rows=[
            {
                "rank": 1.0,
                "category": "loop fusion",
                "operation": "fusion.1",
                "total_time": 700.0,
                "total_self_time": 700.0,
                "total_self_time_percent": 0.7,
                "bound_by": "HBM",
            },
            {
                "rank": 2.0,
                "category": "all-reduce",
                "operation": "psum.1",
                "total_time": 300.0,
                "total_self_time": 300.0,
                "total_self_time_percent": 0.3,
                "bound_by": "HBM",
            },
            {
                "rank": 3.0,
                "category": "other",
                "operation": "zero_op",
                "total_time": 0.0,
                "total_self_time": 0.0,
                "total_self_time_percent": 0.0,
                "bound_by": "Unknown",
            },
        ],
    )
    mock_fetch = self.enter_context(
        mock.patch.object(
            get_roofline_model_tool,
            "fetch_op_profile_expressions",
            autospec=True,
            return_value={},
        )
    )

    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "test_session", bypass_cache=True
        )
    )

    self.assertNotIn("custom_call_share_pct", parsed)
    mock_fetch.assert_not_called()

  def _run_program_time_session(
      self,
      *,
      prog_total_time_us: float,
      prog_time_per_core_us: float,
      op_self_times_us: Sequence[float],
  ) -> dict[str, Any]:
    """Runs get_roofline_model on a session with one Program row and its ops.

    Args:
      prog_total_time_us: Total time of the Program row in microseconds.
      prog_time_per_core_us: Per-core time of the Program row in microseconds.
      op_self_times_us: Self time of each fusion op row in microseconds.

    Returns:
      The parsed JSON response of `get_roofline_model`.
    """
    cols = [
        "step",
        "rank",
        "category",
        "operation",
        "total_time",
        "total_self_time",
        "total_self_time_percent",
        "total_time_per_core",
        "bound_by",
    ]
    rows = [[
        "Total",
        0.0,
        "Program",
        "Program",
        prog_total_time_us,
        0.0,
        0.0,
        prog_time_per_core_us,
        "HBM",
    ]]
    for i, self_time in enumerate(op_self_times_us):
      rows.append([
          "Total",
          float(i + 1),
          "fusion",
          f"fusion.{i}",
          self_time,
          self_time,
          self_time / prog_total_time_us,
          self_time,
          "HBM",
      ])
    raw = [{
        "cols": [{"id": c} for c in cols],
        "p": {"peak_flop_rate": "1000", "peak_hbm_bw": "1000"},
        "rows": [{"c": [{"v": v} for v in row]} for row in rows],
    }]
    self.mock_client.fetch.return_value = (
        "application/json",
        json.dumps(raw).encode("utf-8"),
    )
    return json.loads(get_roofline_model_tool.get_roofline_model("sid"))

  def test_program_time_consistent_has_no_warning(self):
    parsed = self._run_program_time_session(
        prog_total_time_us=80e6,
        prog_time_per_core_us=10e6,
        op_self_times_us=[30e6, 20e6],
    )

    self.assertFalse(parsed["program"]["total_time_suspect"])
    self.assertEqual(parsed["program"]["total_time_per_core_ms"], 10000.0)
    self.assertNotIn("program_time_warning", parsed)

  @parameterized.named_parameters(
      dict(
          # 6.4e12 us over 64 cores is about 27.8 h per core.
          testcase_name="per_core_longer_than_a_capture",
          prog_total_time_us=6.4e12,
          prog_time_per_core_us=6.4e12 / 64,
          op_self_times_us=[600e6, 500e6],
          expected_ops_self_time_ms=1_100_000.0,
          expected_warning="longer than any single capture",
      ),
      dict(
          # 6.4e12 us over 128 cores is about 13.9 h per core, below the
          # per-core bound, but 1,600x the summed op self time.
          testcase_name="far_above_op_self_time",
          prog_total_time_us=6.4e12,
          prog_time_per_core_us=6.4e12 / 128,
          op_self_times_us=[2.5e9, 1.5e9],
          expected_ops_self_time_ms=4_000_000.0,
          expected_warning="1600x the summed op self",
      ),
      dict(
          testcase_name="below_op_self_time",
          prog_total_time_us=1000.0,
          prog_time_per_core_us=1000.0,
          op_self_times_us=[800.0, 700.0],
          expected_ops_self_time_ms=1.5,
          expected_warning="smaller than the summed op self",
      ),
  )
  def test_inconsistent_program_time_is_flagged(
      self,
      prog_total_time_us,
      prog_time_per_core_us,
      op_self_times_us,
      expected_ops_self_time_ms,
      expected_warning,
  ):
    parsed = self._run_program_time_session(
        prog_total_time_us=prog_total_time_us,
        prog_time_per_core_us=prog_time_per_core_us,
        op_self_times_us=op_self_times_us,
    )

    self.assertTrue(parsed["program"]["total_time_suspect"])
    self.assertEqual(
        parsed["program"]["ops_self_time_ms"], expected_ops_self_time_ms
    )
    self.assertIn(expected_warning, parsed["program_time_warning"])

  def test_default_group_by_skips_xspace_load(self):
    self.mock_client.fetch.return_value = (
        "application/json",
        _make_step_table_json(include_steps=False),
    )
    with (
        mock.patch.object(xplane_proto, "xspace_class", autospec=True) as xcls,
        mock.patch.object(
            hlo_op_loader, "open_session_stream", autospec=True
        ) as open_stream,
    ):
      raw = get_roofline_model_tool.get_roofline_model("sess-default")

    parsed = json.loads(raw)
    xcls.assert_not_called()
    open_stream.assert_not_called()
    self.assertNotIn("roofline_impact", parsed)
    self.assertNotIn("group_by", parsed)
    self.assertIn("top_operations", parsed)

  def test_group_by_step_returns_average_and_per_step_rows(self):
    self.mock_client.fetch.return_value = (
        "application/json",
        _make_step_table_json(include_steps=True),
    )
    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model("sess-step", group_by="step")
    )

    self.assertEqual("step", parsed["group_by"])
    self.assertNotIn("top_operations", parsed)
    self.assertEqual(2, parsed["step_count"])
    self.assertEqual("Average", parsed["average_step"]["step"])
    self.assertEqual(1.2345, parsed["average_step"]["total_time_ms"])
    self.assertEqual(0.61725, parsed["average_step"]["total_time_per_core_ms"])
    self.assertEqual(
        100.0, parsed["average_step"]["bound_by_ridge_point_flop_per_byte"]
    )
    self.assertEqual(["1", "2"], [row["step"] for row in parsed["steps"]])
    self.assertEqual(1.5, parsed["steps"][0]["total_time_ms"])
    self.assertEqual(
        "50.00%", parsed["steps"][0]["roofline_efficiency_percent"]
    )
    self.assertEqual("Compute", parsed["steps"][1]["bound_by"])

  def test_group_by_step_deduplicates_repeated_rank_zero_rows(self):
    self.mock_client.fetch.return_value = (
        "application/json",
        _make_step_table_json(include_steps=True, repeat_steps=True),
    )
    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "sess-step-dup", group_by="step"
        )
    )

    self.assertEqual(2, parsed["step_count"])
    self.assertEqual(["1", "2"], [row["step"] for row in parsed["steps"]])
    # First rank-0 row wins across repeated blocks and padded labels.
    self.assertEqual(1.2345, parsed["average_step"]["total_time_ms"])
    self.assertEqual(1.5, parsed["steps"][0]["total_time_ms"])
    self.assertEqual("HBM", parsed["steps"][0]["bound_by"])
    self.assertEqual(1.5, parsed["steps"][1]["total_time_ms"])
    self.assertEqual("Compute", parsed["steps"][1]["bound_by"])

  def test_group_by_step_without_step_rows_is_empty(self):
    self.mock_client.fetch.return_value = (
        "application/json",
        _make_step_table_json(include_steps=False),
    )
    parsed = json.loads(
        get_roofline_model_tool.get_roofline_model(
            "sess-no-step", group_by="step"
        )
    )

    self.assertEqual("step", parsed["group_by"])
    self.assertIsNone(parsed["average_step"])
    self.assertEmpty(parsed["steps"])
    self.assertEqual(0, parsed["step_count"])

  def test_group_by_semantic_category_skips_client_fetch(self):
    stub_impact = {"anomaly_count": 0, "has_above_peak": None}
    with (
        mock.patch.object(xplane_proto, "xspace_class", autospec=True) as xcls,
        mock.patch.object(
            hlo_op_loader,
            "open_session_stream",
            return_value=({}, iter(())),
            autospec=True,
        ) as open_stream,
        mock.patch.object(
            roofline_impact_loader,
            "compute_roofline_impact_from_traces",
            return_value=stub_impact,
            autospec=True,
        ) as compute_impact,
    ):
      parsed = json.loads(
          get_roofline_model_tool.get_roofline_model(
              "sess-sem", group_by="semantic_category"
          )
      )

    xcls.assert_called_once()
    open_stream.assert_called_once_with("sess-sem", host="", bypass_cache=False)
    compute_impact.assert_called_once()
    self.mock_client.fetch.assert_not_called()
    self.assertEqual(
        {
            "group_by": "semantic_category",
            "session_id": "sess-sem",
            "roofline_impact": stub_impact,
        },
        parsed,
    )

  def test_group_by_semantic_category_forwards_bypass_cache(self):
    with (
        mock.patch.object(xplane_proto, "xspace_class", autospec=True),
        mock.patch.object(
            hlo_op_loader,
            "open_session_stream",
            return_value=({}, iter(())),
            autospec=True,
        ) as open_stream,
    ):
      parsed = json.loads(
          get_roofline_model_tool.get_roofline_model(
              "sess-bypass",
              group_by="semantic_category",
              bypass_cache=True,
          )
      )

    open_stream.assert_called_once_with(
        "sess-bypass", host="", bypass_cache=True
    )
    self.assertFalse(parsed["roofline_impact"]["anomalies_truncated"])

  @parameterized.named_parameters(
      dict(testcase_name="normal", payload_kind="normal"),
      dict(testcase_name="empty_data", payload_kind="empty_data"),
      dict(testcase_name="empty_rows", payload_kind="empty_rows"),
  )
  def test_include_impact_attaches_payload_before_fetch(self, payload_kind):
    call_order: list[str] = []
    stub_impact = {"anomaly_count": 1, "has_above_peak": True}
    if payload_kind == "normal":
      raw_payload = _make_step_table_json(include_steps=False)
    elif payload_kind == "empty_rows":
      raw_payload = json.dumps([{"cols": [], "rows": [], "p": {}}])
    else:
      raw_payload = ""

    def fake_compute(
        traces: Iterable[tuple[str, Any]],
        hlo_protos: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
      del hlo_protos
      list(traces)
      call_order.append("impact")
      return stub_impact

    def fake_fetch(**kwargs: Any) -> tuple[str, str]:
      del kwargs
      call_order.append("fetch")
      return ("application/json", raw_payload)

    self.mock_client.fetch.side_effect = fake_fetch
    with (
        mock.patch.object(xplane_proto, "xspace_class", autospec=True),
        mock.patch.object(
            hlo_op_loader,
            "open_session_stream",
            return_value=({}, iter(())),
            autospec=True,
        ),
        mock.patch.object(
            roofline_impact_loader,
            "compute_roofline_impact_from_traces",
            side_effect=fake_compute,
            autospec=True,
        ),
    ):
      parsed = json.loads(
          get_roofline_model_tool.get_roofline_model(
              "sess-inc", include_impact=True
          )
      )

    self.assertEqual("impact", call_order[0])
    self.assertEqual(stub_impact, parsed["roofline_impact"])
    if payload_kind == "normal":
      self.assertIn("top_operations", parsed)
    else:
      self.assertEqual("NO_DATA", parsed["status"])

  def test_invalid_group_by_raises_value_error(self):
    with self.assertRaisesRegex(ValueError, "Unsupported group_by 'category'"):
      get_roofline_model_tool.get_roofline_model(
          "sess-bad", group_by="category"
      )
    self.mock_client.fetch.assert_not_called()

  def test_missing_descriptor_set_propagates_file_not_found(self):
    with mock.patch.object(
        xplane_proto,
        "xspace_class",
        side_effect=FileNotFoundError("missing descriptor"),
        autospec=True,
    ):
      with self.assertRaisesRegex(FileNotFoundError, "missing descriptor"):
        get_roofline_model_tool.get_roofline_model(
            "sess-desc", include_impact=True
        )
    self.mock_client.fetch.assert_not_called()

  @parameterized.named_parameters(
      dict(
          testcase_name="invalid_trace",
          error_kind="invalid_trace",
          expected_reason="invalid_trace_file",
      ),
      dict(
          testcase_name="os_error",
          error_kind="os_error",
          expected_reason="session_fetch_failed",
      ),
      dict(
          testcase_name="rpc_error",
          error_kind="rpc_error",
          expected_reason="session_fetch_failed",
      ),
  )
  def test_impact_load_errors_return_error_status(
      self, error_kind, expected_reason
  ):
    if error_kind == "invalid_trace":
      exc: Exception = hlo_op_loader.InvalidTraceError("bad wire bytes")
    elif error_kind == "os_error":
      exc = OSError("unreadable")
    else:
      rpc_error_cls = type("RPCException", (Exception,), {})
      exc = rpc_error_cls("deadline exceeded")
    with (
        mock.patch.object(xplane_proto, "xspace_class", autospec=True),
        mock.patch.object(
            hlo_op_loader,
            "open_session_stream",
            side_effect=exc,
            autospec=True,
        ),
    ):
      parsed = json.loads(
          get_roofline_model_tool.get_roofline_model(
              "sess-err", group_by="semantic_category"
          )
      )

    self.assertEqual("ERROR", parsed["status"])
    self.assertEqual(expected_reason, parsed["null_reason"])
    self.assertEqual("sess-err", parsed["session_id"])
    self.assertIn(str(exc), parsed["note"])
    self.mock_client.fetch.assert_not_called()

  @parameterized.named_parameters(
      dict(
          testcase_name="stream_invalid_trace",
          exc=hlo_op_loader.InvalidTraceError("truncated host1"),
          expected_reason="invalid_trace_file",
      ),
      dict(
          testcase_name="stream_os_error",
          exc=OSError("host1 read failed"),
          expected_reason="session_fetch_failed",
      ),
  )
  def test_impact_stream_step_error_returns_error_status(
      self, exc: Exception, expected_reason: str
  ):
    def failing_stream() -> Iterator[tuple[str, Any]]:
      yield "host0.xplane.pb", xplane_proto.xspace_class()()
      raise exc

    with mock.patch.object(
        hlo_op_loader,
        "open_session_stream",
        return_value=({}, failing_stream()),
        autospec=True,
    ):
      parsed = json.loads(
          get_roofline_model_tool.get_roofline_model(
              "sess-stream-err", group_by="semantic_category"
          )
      )

    self.assertEqual("ERROR", parsed["status"])
    self.assertEqual(expected_reason, parsed["null_reason"])
    self.assertIn(str(exc), parsed["note"])

  def test_impact_compute_value_error_propagates(self):
    with (
        mock.patch.object(xplane_proto, "xspace_class", autospec=True),
        mock.patch.object(
            hlo_op_loader,
            "open_session_stream",
            return_value=({}, iter(())),
            autospec=True,
        ),
        mock.patch.object(
            roofline_impact_loader,
            "compute_roofline_impact_from_traces",
            side_effect=ValueError("invariant mismatch"),
            autospec=True,
        ),
    ):
      with self.assertRaisesRegex(ValueError, "invariant mismatch"):
        get_roofline_model_tool.get_roofline_model(
            "sess-bug", group_by="semantic_category"
        )


def _make_step_table_json(
    *, include_steps: bool, repeat_steps: bool = False
) -> str:
  """Builds a minimal roofline DataTable JSON with optional step rows."""
  col_ids = (
      "step",
      "rank",
      "category",
      "operation",
      "total_time",
      "total_time_per_core",
      "total_self_time",
      "total_self_time_percent",
      "roofline_efficiency",
      "bound_by",
  )

  def make_row(values: Sequence[Any]) -> dict[str, Any]:
    return {"c": [{"v": value} for value in values]}

  rows = [
      make_row(
          ("Total", 0, "Program", "Total", 3000.0, 1500.0, 0.0, 1.0, 0.6, "HBM")
      ),
      make_row((
          "Total",
          1,
          "loop fusion",
          "fusion.1",
          1000.0,
          500.0,
          1000.0,
          0.5,
          0.4,
          "HBM",
      )),
  ]
  if include_steps:
    rows.extend([
        make_row((
            "Total (HW)",
            0,
            "Program",
            "HW",
            2900.0,
            1450.0,
            0.0,
            0.0,
            0.7,
            "HBM",
        )),
        make_row((
            "Average",
            0,
            "Program",
            "Avg",
            1234.5,
            617.25,
            0.0,
            0.0,
            0.55,
            "HBM",
        )),
        make_row((
            "Average",
            0,
            "Program",
            "Avg2",
            9999.0,
            4999.5,
            0.0,
            0.0,
            0.9,
            "HBM",
        )),
        make_row(
            ("1", 0, "Program", "Step 1", 1500.0, 750.0, 0.0, 0.0, 0.5, "HBM")
        ),
        make_row((
            "1",
            1,
            "loop fusion",
            "fusion.1",
            1000.0,
            500.0,
            1000.0,
            0.5,
            0.4,
            "HBM",
        )),
        make_row((
            "2",
            0,
            "Program",
            "Step 2",
            1500.0,
            750.0,
            0.0,
            0.0,
            0.7,
            "Compute",
        )),
        make_row((
            "3",
            None,
            "loop fusion",
            "no_rank",
            500.0,
            250.0,
            0.0,
            0.0,
            0.1,
            "HBM",
        )),
    ])
  if repeat_steps:
    rows.extend([
        make_row((
            " 1 ",
            0,
            "Program",
            "Step 1 host1",
            8888.0,
            4444.0,
            0.0,
            0.0,
            0.9,
            "Compute",
        )),
        make_row((
            "2",
            0,
            "Program",
            "Step 2 host1",
            7777.0,
            3888.5,
            0.0,
            0.0,
            0.2,
            "HBM",
        )),
        make_row((
            "2",
            2,
            "loop fusion",
            "fusion.2",
            400.0,
            200.0,
            400.0,
            0.2,
            0.3,
            "HBM",
        )),
    ])
  return json.dumps([{
      "cols": [{"id": col_id} for col_id in col_ids],
      "rows": rows,
      "p": {"hbm_ridge_point": 100.0, "peak_flop_rate": 100000.0},
  }])


if __name__ == "__main__":
  absltest.main()
