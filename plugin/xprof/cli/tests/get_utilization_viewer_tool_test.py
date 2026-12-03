import json
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools import get_utilization_viewer_tool

# Two cores whose HBM rows are both on node 0, as the backend emits them.
_PER_CORE_PAYLOAD = """Host,Device,Sample,Node,Name,Achieved,Peak,Unit
0,0,0,0,HBM Rd+Wr - core 0,8.0,16.0,bytes
0,0,0,0,HBM Rd+Wr - core 1,4.0,16.0,bytes
0,0,0,0,MXU0,6.0,12.0,instructions
0,0,0,1,MXU0,3.0,12.0,instructions
"""


class GetUtilizationViewerToolTest(parameterized.TestCase):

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

  @parameterized.named_parameters(
      dict(
          testcase_name="success_csv",
          payload="""Host,Device,Sample,Node,Name,Achieved,Peak,Unit
0,0,0,0,Vector ALUs,1.0,2.0,instructions
0,0,0,0,Scalar Unit,2.0,4.0,instructions
0,0,0,0,Vmem/Cmem Stores,3.0,6.0,instructions
0,0,0,0,Vmem Loads,4.0,8.0,instructions
0,0,0,0,Cmem Loads,5.0,10.0,instructions
0,0,0,0,MXU0,6.0,12.0,instructions
0,0,0,0,XLU0,7.0,14.0,instructions
0,0,0,0,HBM Rd+Wr,8.0,16.0,bytes
0,0,0,0,ICI (Read),9.0,18.0,bytes
0,0,0,0,ICI (Write),10.0,20.0,bytes
0,0,0,0,MXU_BF16,2.0,5.0,instructions
0,0,0,0,MXU_I8,3.0,10.0,instructions
0,0,0,0,Avg MXU Busy,4.0,10.0,instructions
""",
          kwargs={},
          expected_result={
              "vector_alu_utilization_percent": 50.0,
              "scalar_unit_utilization_percent": 50.0,
              "vmem_cmem_stores_utilization_percent": 50.0,
              "vmem_loads_utilization_percent": 50.0,
              "cmem_loads_utilization_percent": 50.0,
              "hbm_bandwidth_utilization_percent": 50.0,
              "ici_read_utilization_percent": 50.0,
              "ici_write_utilization_percent": 50.0,
              "xlu_utilization_percent": 50.0,
              "mxu_utilization_percent": 40.0,
              "idleness_percent": 50.0,
              "metrics": {
                  "Vector ALUs": 50.0,
                  "Scalar Unit": 50.0,
                  "Vmem/Cmem Stores": 50.0,
                  "Vmem Loads": 50.0,
                  "Cmem Loads": 50.0,
                  "MXU0": 50.0,
                  "XLU0": 50.0,
                  "HBM Rd+Wr": 50.0,
                  "ICI (Read)": 50.0,
                  "ICI (Write)": 50.0,
                  "MXU_BF16": 40.0,
                  "MXU_I8": 30.0,
                  "Avg MXU Busy": 40.0,
              },
          },
      ),
      dict(
          testcase_name="success_datatable_json",
          payload=json.dumps({
              "cols": [
                  {"id": "host", "label": "Host", "type": "number"},
                  {"id": "device", "label": "Device", "type": "number"},
                  {"id": "sample", "label": "Sample", "type": "number"},
                  {"id": "node", "label": "Node", "type": "number"},
                  {"id": "name", "label": "Name", "type": "string"},
                  {"id": "achieved", "label": "Achieved", "type": "number"},
                  {"id": "peak", "label": "Peak", "type": "number"},
                  {"id": "unit", "label": "Unit", "type": "string"},
              ],
              "rows": [
                  {
                      "c": [
                          {"v": 0},
                          {"v": 0},
                          {"v": 0},
                          {"v": 0},
                          {"v": "Vector ALUs"},
                          {"v": 1.0},
                          {"v": 2.0},
                          {"v": "instructions"},
                      ]
                  },
                  {
                      "c": [
                          {"v": 0},
                          {"v": 0},
                          {"v": 0},
                          {"v": 0},
                          {"v": "Scalar Unit"},
                          {"v": 2.0},
                          {"v": 4.0},
                          {"v": "instructions"},
                      ]
                  },
                  {
                      "c": [
                          {"v": 0},
                          {"v": 0},
                          {"v": 0},
                          {"v": 0},
                          {"v": "MXU0"},
                          {"v": 6.0},
                          {"v": 12.0},
                          {"v": "instructions"},
                      ]
                  },
                  {
                      "c": [
                          {"v": 0},
                          {"v": 0},
                          {"v": 0},
                          {"v": 0},
                          {"v": "HBM Rd+Wr (per chip)"},
                          {"v": 8.0},
                          {"v": 16.0},
                          {"v": "bytes"},
                      ]
                  },
              ],
          }),
          kwargs={},
          expected_result={
              "vector_alu_utilization_percent": 50.0,
              "scalar_unit_utilization_percent": 50.0,
              "mxu_utilization_percent": 50.0,
              "hbm_bandwidth_utilization_percent": 50.0,
              "idleness_percent": 50.0,
              "metrics": {
                  "Vector ALUs": 50.0,
                  "Scalar Unit": 50.0,
                  "MXU0": 50.0,
                  "HBM Rd+Wr (per chip)": 50.0,
              },
          },
      ),
      dict(
          testcase_name="no_data_none",
          payload=None,
          kwargs={},
          expected_result={
              "status": "NO_DATA",
              "message": "No data returned for session test-session",
          },
      ),
      dict(
          testcase_name="no_data_empty_datatable",
          payload=json.dumps({"cols": [], "rows": []}),
          kwargs={},
          expected_result={
              "status": "NO_DATA",
              "message": (
                  "No hardware performance counter events found in trace"
              ),
          },
      ),
      dict(
          testcase_name="no_node0_data",
          payload="""Host,Device,Sample,Node,Name,Achieved,Peak,Unit
1,0,0,0,Vector ALUs,1.0,2.0,instructions
""",
          kwargs={},
          expected_result={
              "status": "NO_DATA",
              "message": "No data found for Host 0 Device 0 Node 0",
          },
      ),
      dict(
          testcase_name="success_non_zero_parameters",
          payload="""Host,Device,Sample,Node,Name,Achieved,Peak,Unit
1,2,0,3,Vector ALUs,1.0,2.0,instructions
1,2,0,3,Scalar Unit,2.0,4.0,instructions
1,2,0,3,MXU0,6.0,12.0,instructions
""",
          kwargs={"host": 1, "device": 2, "node": 3},
          expected_result={
              "vector_alu_utilization_percent": 50.0,
              "scalar_unit_utilization_percent": 50.0,
              "mxu_utilization_percent": 50.0,
              "idleness_percent": 50.0,
              "metrics": {
                  "Vector ALUs": 50.0,
                  "Scalar Unit": 50.0,
                  "MXU0": 50.0,
              },
          },
      ),
      dict(
          testcase_name="missing_parameters",
          payload="""Host,Device,Sample,Node,Name,Achieved,Peak,Unit
1,2,0,3,Vector ALUs,1.0,2.0,instructions
""",
          kwargs={"host": 1, "device": 2, "node": 4},
          expected_result={
              "status": "NO_DATA",
              "message": "No data found for Host 1 Device 2 Node 4",
          },
      ),
      dict(
          testcase_name="type_coercion",
          payload="""Host,Device,Sample,Node,Name,Achieved,Peak,Unit
1,2,0,3,Vector ALUs,1.0,2.0,instructions
1,2,0,3,Scalar Unit,2.0,4.0,instructions
1,2,0,3,MXU0,6.0,12.0,instructions
""",
          kwargs={"host": "1", "device": "2", "node": "3"},
          expected_result={
              "vector_alu_utilization_percent": 50.0,
              "scalar_unit_utilization_percent": 50.0,
              "mxu_utilization_percent": 50.0,
              "idleness_percent": 50.0,
              "metrics": {
                  "Vector ALUs": 50.0,
                  "Scalar Unit": 50.0,
                  "MXU0": 50.0,
              },
          },
      ),
      dict(
          testcase_name="with_no_mxu_busy",
          payload="""Host,Device,Sample,Node,Name,Achieved,Peak,Unit
0,0,0,0,No MXU Busy,30.0,100.0,instructions
""",
          kwargs={},
          expected_result={
              "idleness_percent": 30.0,
              "metrics": {
                  "No MXU Busy": 30.0,
              },
          },
      ),
      dict(
          testcase_name="missing_node_column_warning",
          payload="""Host,Device,Sample,Name,Achieved,Peak,Unit
0,0,0,Vector ALUs,1.0,2.0,instructions
""",
          kwargs={"node": 1},
          expected_result={
              "vector_alu_utilization_percent": 50.0,
              "metrics": {
                  "Vector ALUs": 50.0,
              },
              "warnings": [
                  "Node column missing; ignoring node=1 filter",
              ],
          },
      ),
      dict(
          # One busy sample against one long idle sample with a much larger
          # peak. Cycle-weighted: 90 / 1000 = 9%.
          testcase_name="cycle_weighted_across_samples",
          payload="""Host,Device,Sample,Node,Name,Achieved,Peak,Unit
0,0,0,0,Vector ALUs,90.0,100.0,instructions
0,0,1,0,Vector ALUs,0.0,900.0,instructions
""",
          kwargs={},
          # Unweighted mean of the per-sample ratios would be 45%.
          expected_result={
              "vector_alu_utilization_percent": 9.0,
              "metrics": {"Vector ALUs": 9.0},
              "peak_sample_percent": {"Vector ALUs": 90.0},
          },
      ),
      dict(
          # Unreadable counters come back as all-ones and must not be
          # reported as a literal 100%.
          testcase_name="sentinel_counters_filtered",
          payload="""Host,Device,Sample,Node,Name,Achieved,Peak,Unit
0,0,0,0,No MXU Busy,18446744073709551615,18446744073709551615,instructions
0,0,1,0,No MXU Busy,10.0,100.0,instructions
""",
          kwargs={},
          expected_result={
              "idleness_percent": 10.0,
              "metrics": {"No MXU Busy": 10.0},
              "peak_sample_percent": {"No MXU Busy": 10.0},
          },
      ),
      dict(
          # The backend suffixes HBM with the core it belongs to, and emits
          # "Vmem Stores" rather than "Vmem/Cmem Stores".
          testcase_name="per_core_and_corrected_metric_names",
          payload="""Host,Device,Sample,Node,Name,Achieved,Peak,Unit
0,0,0,0,HBM Rd+Wr - core 0,8.0,16.0,bytes
0,0,0,0,Vmem Stores,3.0,6.0,instructions
""",
          kwargs={},
          expected_result={
              "hbm_bandwidth_utilization_percent": 50.0,
              "vmem_cmem_stores_utilization_percent": 50.0,
              "metrics": {
                  "HBM Rd+Wr - core 0": 50.0,
                  "Vmem Stores": 50.0,
              },
              "peak_sample_percent": {
                  "HBM Rd+Wr - core 0": 50.0,
                  "Vmem Stores": 50.0,
              },
          },
      ),
      dict(
          # Idleness is derived from MXU counters only; without them it is
          # unmeasurable and must be omitted rather than reported as 100%.
          testcase_name="no_mxu_rows_omits_idleness",
          payload="""Host,Device,Sample,Node,Name,Achieved,Peak,Unit
0,0,0,0,Scalar Unit,1.0,4.0,instructions
""",
          kwargs={},
          expected_result={
              "scalar_unit_utilization_percent": 25.0,
              "metrics": {"Scalar Unit": 25.0},
          },
      ),
      dict(
          # The backend emits every core's HBM row on node 0; the core in
          # the metric name selects the node.
          testcase_name="per_core_hbm_selected_by_core_for_node_0",
          payload=_PER_CORE_PAYLOAD,
          kwargs={"node": 0},
          expected_result={
              "hbm_bandwidth_utilization_percent": 50.0,
              "mxu_utilization_percent": 50.0,
              "idleness_percent": 50.0,
              "metrics": {"HBM Rd+Wr - core 0": 50.0, "MXU0": 50.0},
          },
      ),
      dict(
          testcase_name="per_core_hbm_selected_by_core_for_node_1",
          payload=_PER_CORE_PAYLOAD,
          kwargs={"node": 1},
          expected_result={
              "hbm_bandwidth_utilization_percent": 25.0,
              "mxu_utilization_percent": 25.0,
              "idleness_percent": 75.0,
              "metrics": {"HBM Rd+Wr - core 1": 25.0, "MXU0": 25.0},
          },
      ),
      dict(
          testcase_name="all_sentinel_no_mxu_busy_omits_idleness",
          payload=(
              "Host,Device,Sample,Node,Name,Achieved,Peak,Unit\n"
              "0,0,0,0,No MXU Busy,18446744073709551615,"
              "18446744073709551615,instructions\n"
          ),
          kwargs={},
          expected_result={},
      ),
      dict(
          testcase_name="sentinel_no_mxu_busy_falls_back_to_mxu",
          payload=(
              "Host,Device,Sample,Node,Name,Achieved,Peak,Unit\n"
              "0,0,0,0,No MXU Busy,18446744073709551615,"
              "18446744073709551615,instructions\n"
              "0,0,0,0,MXU0,4.0,10.0,instructions\n"
          ),
          kwargs={},
          expected_result={
              "mxu_utilization_percent": 40.0,
              "idleness_percent": 60.0,
              "metrics": {"MXU0": 40.0},
          },
      ),
      dict(
          testcase_name="zero_mxu_utilization_reports_100_idleness",
          payload=(
              "Host,Device,Sample,Node,Name,Achieved,Peak,Unit\n"
              "0,0,0,0,MXU0,0.0,10.0,instructions\n"
          ),
          kwargs={},
          expected_result={
              "mxu_utilization_percent": 0.0,
              "idleness_percent": 100.0,
              "metrics": {"MXU0": 0.0},
          },
      ),
      dict(
          testcase_name="per_core_hbm_only_row_for_node_1",
          payload=(
              "Host,Device,Sample,Node,Name,Achieved,Peak,Unit\n"
              "0,0,0,0,HBM Rd+Wr - core 1,60.0,100.0,bytes\n"
          ),
          kwargs={"node": 1},
          expected_result={
              "hbm_bandwidth_utilization_percent": 60.0,
              "metrics": {"HBM Rd+Wr - core 1": 60.0},
          },
      ),
      dict(
          testcase_name="malformed_node_value_ignored",
          payload=(
              "Host,Device,Sample,Node,Name,Achieved,Peak,Unit\n"
              "0,0,0,null,Scalar Unit,10.0,100.0,instructions\n"
              "0,0,0,bad,Scalar Unit,20.0,100.0,instructions\n"
          ),
          kwargs={"node": -1},
          expected_result={
              "status": "NO_DATA",
              "message": "No data found for Host 0 Device 0 Node -1",
          },
      ),
  )
  def test_get_utilization_viewer(self, payload, kwargs, expected_result):
    if payload is None:
      self.mock_client.fetch.return_value = (None, b"")
    else:
      self.mock_client.fetch.return_value = (None, payload.encode("utf-8"))

    result_str = get_utilization_viewer_tool.get_utilization_viewer(
        "test-session", **kwargs
    )
    result = json.loads(result_str)

    window = result.pop("measurement_window", None)
    if expected_result.get("status") != "NO_DATA":
      self.assertIsNotNone(window)
      self.assertEqual(window["basis"], "whole_capture")
      self.assertEqual(
          window["for_per_kernel_utilization_use"], "get_kernel_utilization"
      )
      if "metrics" in expected_result:
        expected_result = dict(expected_result)
        # Most fixtures carry a single counter sample per metric, so the
        # busiest sample equals the capture-wide average.
        expected_result.setdefault(
            "peak_sample_percent", expected_result["metrics"]
        )
    else:
      self.assertIsNone(window)

    self.assertEqual(result, expected_result)


if __name__ == "__main__":
  absltest.main()
