import json
import re
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal import kernel_utilization_utils
from xprof.cli.internal.oss import kernel_stats_tools
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools.oss import get_kernel_utilization_tool
from xprof.convert import raw_to_tool_data

try:
  from tensorflow.tsl.profiler.protobuf import xplane_pb2  # pylint: disable=g-direct-tensorflow-import,g-import-not-at-top
except ImportError:
  xplane_pb2 = None


def _create_sample_xspace() -> Any:
  assert xplane_pb2 is not None
  space = xplane_pb2.XSpace()
  plane = space.planes.add()
  plane.name = "/device:TPU:0"

  # Stat metadata
  stat_dev_id = plane.stat_metadata[0]
  stat_dev_id.name = "device_id"
  stat_dev_id.id = 0
  stat_dev_type = plane.stat_metadata[1]
  stat_dev_type.name = "device_type_string"
  stat_dev_type.id = 1
  stat_counter_id = plane.stat_metadata[2]
  stat_counter_id.name = "performance_counter_id"
  stat_counter_id.id = 2
  stat_counter_val = plane.stat_metadata[3]
  stat_counter_val.name = "counter_value"
  stat_counter_val.id = 3

  # Plane stats
  s0 = plane.stats.add()
  s0.metadata_id = 0
  s0.int64_value = 0
  s1 = plane.stats.add()
  s1.metadata_id = 1
  s1.str_value = "TPU v7x"

  # Line and events
  line = plane.lines.add()
  line.id = 0
  line.name = "counters_matmul"

  # Event 0: CYCLES (UNPRIVILEGED_CYCLE_COUNT)
  ev0 = line.events.add()
  ev0.metadata_id = 0
  ev_s0 = ev0.stats.add()
  ev_s0.metadata_id = 2
  ev_s0.uint64_value = 2847490056
  ev_s1 = ev0.stats.add()
  ev_s1.metadata_id = 3
  ev_s1.double_value = 2000.0

  # Event 1: MXU_BUSY_1
  ev1 = line.events.add()
  ev1.metadata_id = 1
  ev_mxu_0 = ev1.stats.add()
  ev_mxu_0.metadata_id = 2
  ev_mxu_0.uint64_value = 2791875024
  ev_mxu_1 = ev1.stats.add()
  ev_mxu_1.metadata_id = 3
  ev_mxu_1.double_value = 800.0

  # Event 2: MATMUL_VREG_BF16_MXU_0
  ev2 = line.events.add()
  ev2.metadata_id = 2
  ev_bf16_0 = ev2.stats.add()
  ev_bf16_0.metadata_id = 2
  ev_bf16_0.uint64_value = 2791874968
  ev_bf16_1 = ev2.stats.add()
  ev_bf16_1.metadata_id = 3
  ev_bf16_1.double_value = 400.0

  return space


class OssKernelUtilizationToolTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if xplane_pb2 is None:
      self.skipTest("tensorflow.tsl.profiler.protobuf.xplane_pb2 not installed")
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
    self.mock_client = mock.create_autospec(
        xprof_client.CachedXprofClient, instance=True, spec_set=True
    )
    self.enter_context(
        mock.patch.object(
            xprof_client,
            "get_client",
            return_value=self.mock_client,
            autospec=True,
            spec_set=True,
        )
    )

  def test_get_kernel_utilization_from_raw_bytes(self):
    space = _create_sample_xspace()
    raw_bytes = space.SerializeToString()

    result = get_kernel_utilization_tool.get_kernel_utilization(
        session_id="",
        raw_bytes=raw_bytes,
        output_format="json",
        bypass_cache=True,
    )
    self.assertIsInstance(result, str)
    assert isinstance(result, str)
    parsed = json.loads(result)
    self.assertEqual(parsed["status"], "SUCCESS")
    self.assertIn("devices", parsed)
    self.assertLen(parsed["devices"], 1)
    device = parsed["devices"][0]
    self.assertEqual(device["device_type"], "TPU v7x")
    self.assertEqual(device["device_id"], 0)
    self.assertLen(device["kernels"], 1)
    kernel = device["kernels"][0]
    self.assertEqual(kernel["kernel_name"], "matmul")
    self.assertGreater(kernel["mxu_utilization"], 0.0)
    self.assertEqual(kernel["mxu_cycles_breakdown"]["BF16"], 100.0)
    self.assertFalse(kernel["mxu_is_anomaly"])

  def test_get_kernel_utilization_from_local_file(self):
    space = _create_sample_xspace()
    temp_file = self.create_tempfile(
        "test_trace.xplane.pb", content=space.SerializeToString()
    )

    result = get_kernel_utilization_tool.get_kernel_utilization(
        session_id=temp_file.full_path,
        output_format="dict",
        bypass_cache=True,
    )
    self.assertIsInstance(result, dict)
    self.assertEqual(result["status"], "SUCCESS")
    self.assertIn("devices", result)
    self.assertEqual(
        result["devices"][0]["kernels"][0]["kernel_name"], "matmul"
    )

  def test_get_kernel_utilization_from_local_directory(self):
    space = _create_sample_xspace()
    temp_dir = self.create_tempdir()
    temp_dir.create_file(
        "test.xplane.pb", content=space.SerializeToString()
    )

    result = get_kernel_utilization_tool.get_kernel_utilization(
        session_id=temp_dir.full_path,
        output_format="dict",
        bypass_cache=True,
    )
    self.assertIsInstance(result, dict)
    self.assertEqual(result["status"], "SUCCESS")
    self.assertIn("devices", result)
    self.assertEqual(
        result["devices"][0]["kernels"][0]["kernel_name"], "matmul"
    )

  def test_get_kernel_utilization_from_empty_directory_raises_file_not_found(
      self,
  ):
    temp_dir = self.create_tempdir()
    with self.assertRaises(FileNotFoundError):
      get_kernel_utilization_tool.get_kernel_utilization(
          session_id=temp_dir.full_path,
          bypass_cache=True,
      )

  def test_get_kernel_utilization_from_session_id_with_client(self):
    mock_json_response = json.dumps({
        "status": "SUCCESS",
        "devices": [{
            "device_id": 0,
            "device_type": "TPU v7x",
            "kernels": [{
                "kernel_name": "matmul",
                "mxu_utilization": 25.0,
                "mxu_is_anomaly": False,
                "mxu_cycles_breakdown": {
                    "BF16": 100.0,
                    "Int8": 0.0,
                    "Int4": 0.0,
                    "FP8": 0.0,
                },
                "other_metrics": {},
            }],
        }],
    })
    self.mock_client.fetch.return_value = (
        None,
        mock_json_response.encode("utf-8"),
    )

    result = get_kernel_utilization_tool.get_kernel_utilization(
        session_id="session_12345",
        kernel_name="matmul",
        output_format="dict",
        bypass_cache=True,
    )
    self.mock_client.fetch.assert_called_once_with(
        tool_name="kernel_utilization.json",
        session_id="session_12345",
        bypass_cache=True,
        kernel="matmul",
    )
    self.assertIsInstance(result, dict)
    assert isinstance(result, dict)
    self.assertEqual(result["status"], "SUCCESS")
    self.assertEqual(
        result["devices"][0]["kernels"][0]["kernel_name"], "matmul"
    )

  def test_get_kernel_utilization_duration_override(self):
    space = _create_sample_xspace()
    result = get_kernel_utilization_tool.get_kernel_utilization(
        session_id="",
        raw_bytes=space.SerializeToString(),
        duration_us=20.0,
        force_duration=True,
        output_format="dict",
        bypass_cache=True,
    )
    self.assertIsInstance(result, dict)
    assert isinstance(result, dict)
    self.assertEqual(result["status"], "SUCCESS")
    self.assertAlmostEqual(
        result["devices"][0]["kernels"][0]["duration_us"], 20.0, places=3
    )

  def test_get_kernel_utilization_empty_session_and_raw_bytes_raises_value_error(
      self,
  ):
    with self.assertRaises(ValueError):
      get_kernel_utilization_tool.get_kernel_utilization(
          session_id="",
          raw_bytes=None,
          bypass_cache=True,
      )

  def test_get_kernel_utilization_client_no_data_raises_file_not_found_error(
      self,
  ):
    self.mock_client.fetch.return_value = (None, None)
    with self.assertRaises(FileNotFoundError):
      get_kernel_utilization_tool.get_kernel_utilization(
          session_id="non_existent_session",
          bypass_cache=True,
      )

  def test_get_kernel_utilization_client_error_raises_runtime_error(self):
    self.mock_client.fetch.side_effect = ConnectionError("Network error")
    with self.assertRaises(RuntimeError):
      get_kernel_utilization_tool.get_kernel_utilization(
          session_id="session_err",
          bypass_cache=True,
      )

  @mock.patch.object(
      kernel_stats_tools,
      "get_kernel_stats",
      autospec=True,
      spec_set=True,
  )
  def test_get_kernel_utilization_auto_fallback_to_kernel_stats(
      self, mock_get_kernel_stats
  ):
    zero_response = json.dumps({
        "status": "SUCCESS",
        "devices": [{
            "device_id": 0,
            "device_type": "TPU v7x",
            "kernels": [{
                "kernel_name": "matmul_optimized.1",
                "duration_us": 0.0,
                "mxu_utilization": 0.01,
                "other_metrics": {},
            }],
        }],
    })
    nonzero_response = json.dumps({
        "status": "SUCCESS",
        "devices": [{
            "device_id": 0,
            "device_type": "TPU v7x",
            "kernels": [{
                "kernel_name": "matmul_optimized.1",
                "duration_us": 88.445,
                "mxu_utilization": 25.0,
                "other_metrics": {},
            }],
        }],
    })
    self.mock_client.fetch.side_effect = [
        (None, zero_response.encode("utf-8")),
        (None, nonzero_response.encode("utf-8")),
    ]
    mock_get_kernel_stats.return_value = json.dumps([{
        "kernel_name": "matmul_optimized.1",
        "total_duration_us": 88.445,
        "avg_duration_us": 88.445,
        "execution_count": 1,
    }])

    result = get_kernel_utilization_tool.get_kernel_utilization(
        session_id="session_v7x",
        output_format="dict",
        bypass_cache=True,
    )
    self.assertIsInstance(result, dict)
    assert isinstance(result, dict)
    self.assertEqual(
        result["devices"][0]["kernels"][0]["mxu_utilization"], 25.0
    )
    self.assertEqual(self.mock_client.fetch.call_count, 2)
    mock_get_kernel_stats.assert_called_once_with(
        "session_v7x",
        kernel_name="matmul_optimized.1",
        limit=0,
        device_to_use=None,
        bypass_cache=True,
    )

  @parameterized.named_parameters(
      dict(testcase_name="first_chip", device=None, expected_device=None),
      dict(testcase_name="device_filter", device=3, expected_device="TPU:3"),
  )
  @mock.patch.object(
      kernel_stats_tools,
      "get_kernel_stats",
      autospec=True,
      spec_set=True,
  )
  def test_get_kernel_utilization_fallback_reads_one_chip(
      self, mock_get_kernel_stats, device, expected_device
  ):
    # The viewer applies the fallback duration to each chip, so the lookup
    # must not sum the kernel time of every chip.
    def response(duration_us):
      return json.dumps({
          "status": "SUCCESS",
          "devices": [
              {
                  "device_id": device_id,
                  "device_type": "TPU v7x",
                  "kernels": [{
                      "kernel_name": "matmul",
                      "duration_us": duration_us,
                      "mxu_utilization": 10.0,
                      "other_metrics": {},
                  }],
              }
              for device_id in (2, 3)
          ],
      }).encode("utf-8")

    self.mock_client.fetch.side_effect = [
        (None, response(0.0)),
        (None, response(50.0)),
    ]
    mock_get_kernel_stats.return_value = json.dumps([{
        "kernel_name": "matmul",
        "total_duration_us": 50.0,
        "avg_duration_us": 50.0,
        "execution_count": 1,
    }])

    get_kernel_utilization_tool.get_kernel_utilization(
        session_id="session_multi_chip",
        kernel_name="matmul",
        device=device,
        bypass_cache=True,
    )

    mock_get_kernel_stats.assert_called_once_with(
        "session_multi_chip",
        kernel_name="matmul",
        limit=0,
        device_to_use=expected_device,
        bypass_cache=True,
    )
    _, second_fetch_kwargs = self.mock_client.fetch.call_args
    self.assertEqual(second_fetch_kwargs["duration_us"], "50.0")

  @mock.patch.object(
      kernel_stats_tools,
      "get_kernel_stats",
      autospec=True,
      spec_set=True,
  )
  @mock.patch.object(
      get_kernel_utilization_tool,
      "_load_local_trace_files",
      autospec=True,
      return_value=([b"trace_bytes"], ["/tmp/mock.xplane.pb"]),
  )
  @mock.patch.object(
      kernel_utilization_utils,
      "fetch_utilization_dict",
      autospec=True,
  )
  def test_mode2_reuses_loaded_trace_bytes_across_per_kernel_recomputes(
      self, mock_fetch_dict, mock_load_files, mock_get_kernel_stats
  ):
    mixed = {
        "status": "SUCCESS",
        "devices": [{
            "device_id": 0,
            "kernels": [
                {"kernel_name": "k1", "duration_us": 0.0},
                {"kernel_name": "k2", "duration_us": 0.0},
            ],
        }],
    }
    p1 = {
        "status": "SUCCESS",
        "devices": [{
            "device_id": 0,
            "kernels": [{"kernel_name": "k1", "duration_us": 10.0}],
        }],
    }
    p2 = {
        "status": "SUCCESS",
        "devices": [{
            "device_id": 0,
            "kernels": [{"kernel_name": "k2", "duration_us": 20.0}],
        }],
    }
    mock_fetch_dict.side_effect = [mixed, p1, p2]
    mock_get_kernel_stats.return_value = json.dumps([
        {"kernel_name": "k1", "avg_duration_us": 10.0},
        {"kernel_name": "k2", "avg_duration_us": 20.0},
    ])

    result = get_kernel_utilization_tool.get_kernel_utilization(
        session_id="/tmp/mock.xplane.pb",
        output_format="dict",
        bypass_cache=True,
    )
    assert isinstance(result, dict)
    self.assertEqual(
        [k["duration_us"] for k in result["devices"][0]["kernels"]],
        [10.0, 20.0],
    )
    mock_load_files.assert_called_once_with("/tmp/mock.xplane.pb")
    mock_get_kernel_stats.assert_called_once_with(
        b"trace_bytes",
        kernel_name=None,
        limit=0,
        device_to_use=None,
        bypass_cache=True,
    )
    self.assertEqual(mock_fetch_dict.call_count, 3)
    for call in mock_fetch_dict.call_args_list:
      self.assertEqual(
          call.kwargs["loaded_files"],
          ([b"trace_bytes"], ["/tmp/mock.xplane.pb"]),
      )

  def test_mode2_no_data_from_directory_names_the_directory(self):
    temp_dir = self.create_tempdir()
    temp_dir.create_file("a.xplane.pb", content=b"a")
    temp_dir.create_file("b.xplane.pb", content=b"b")
    self.enter_context(
        mock.patch.object(
            raw_to_tool_data,
            "xspace_to_tools_data_from_byte_string",
            autospec=True,
            return_value=(b"", None),
        )
    )

    with self.assertRaisesRegex(
        RuntimeError,
        re.escape(f"from file {temp_dir.full_path!r}: no data returned"),
    ):
      get_kernel_utilization_tool.get_kernel_utilization(
          session_id=temp_dir.full_path,
          bypass_cache=True,
      )


if __name__ == "__main__":
  absltest.main()
