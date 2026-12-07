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
"""Unit tests for shared kernel utilization fallback and clamping helpers."""

import json
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import kernel_utilization_utils


def _payload(*kernels: dict[str, Any], device_id: int = 0) -> dict[str, Any]:
  """Builds a minimal parsed kernel_utilization payload."""
  return {
      "status": "SUCCESS",
      "devices": [{"device_id": device_id, "kernels": list(kernels)}],
  }


def _encoded(*kernels: dict[str, Any]) -> tuple[bytes, None]:
  """Encodes a minimal kernel_utilization payload as converter output."""
  return (json.dumps(_payload(*kernels)).encode("utf-8"), None)


def _kernel(
    name: str, duration_us: float | None = None, **extra: Any
) -> dict[str, Any]:
  """Builds a kernel entry dict."""
  entry: dict[str, Any] = {"kernel_name": name, **extra}
  if duration_us is not None:
    entry["duration_us"] = duration_us
  return entry


def _stat(
    name: str, avg_duration_us: float = 0.0, **extra: Any
) -> dict[str, Any]:
  """Builds a kernel_stats record dict."""
  return {"kernel_name": name, "avg_duration_us": avg_duration_us, **extra}


def _pct(value: Any) -> dict[str, Any]:
  """Builds a nested utilization_percent metric dict."""
  return {"utilization_percent": value}


def _apply(
    parsed: dict[str, Any],
    get_stats: Any,
    recompute: Any,
    *,
    kernel_name: str | None = None,
    device: int | None = None,
    source: Any = "session",
) -> dict[str, Any]:
  """Invokes apply_duration_fallback_and_clamp with test defaults."""
  return kernel_utilization_utils.apply_duration_fallback_and_clamp(
      parsed,
      kernel_name=kernel_name,
      duration_us=None,
      source=source,
      bypass_cache=True,
      get_kernel_stats_fn=get_stats,
      recompute_fn=recompute,
      device=device,
  )


class KernelUtilizationUtilsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="avg_mxu_number_raises_active_mxu",
          mxu=20.0,
          other={"Avg MXU Busy": 70.0, "No MXU Busy": 5.0},
          expected_mxu=20.0,
          expected_other={"Avg MXU Busy": 70.0, "No MXU Busy": 30.0},
      ),
      dict(
          testcase_name="avg_mxu_dict_and_idle_dict",
          mxu=20.0,
          other={"Avg MXU Busy": _pct(180.0), "No MXU Busy": _pct(7.0)},
          expected_mxu=20.0,
          expected_other={"Avg MXU Busy": _pct(100.0), "No MXU Busy": _pct(0)},
      ),
      dict(
          testcase_name="overflow_clamped_and_idle_complements_normalized",
          mxu=150.0,
          other={
              "Avg XLU Busy": _pct(3021.66),
              "No MXU Busy": 343327.68,
              "No XLU Busy": 9999.0,
              "Raw Counter Ratio": 250.0,
          },
          expected_mxu=100.0,
          expected_other={
              "Avg XLU Busy": _pct(100.0),
              "No MXU Busy": 0.0,
              "No XLU Busy": 0.0,
              "Raw Counter Ratio": 100.0,
          },
      ),
      dict(
          testcase_name="partial_idle_complements_normalized",
          mxu=39.0,
          other={"Avg XLU Busy": 10.0, "No MXU Busy": 343327, "No XLU Busy": 5},
          expected_mxu=39.0,
          expected_other={
              "Avg XLU Busy": 10.0,
              "No MXU Busy": 61.0,
              "No XLU Busy": 90.0,
          },
      ),
      dict(
          testcase_name="unreadable_avg_mxu_is_ignored",
          mxu=20.0,
          other={"Avg MXU Busy": _pct("n/a"), "No MXU Busy": 5.0},
          expected_mxu=20.0,
          expected_other={"Avg MXU Busy": _pct("n/a"), "No MXU Busy": 80.0},
      ),
      dict(
          testcase_name="xlu_counters",
          other={"1 XLU Busy": 40.0, "2 XLUs Busy": 10.0, "No XLU Busy": 5.0},
          expected_other={
              "1 XLU Busy": 40.0,
              "2 XLUs Busy": 10.0,
              "No XLU Busy": 70.0,
          },
      ),
      dict(
          testcase_name="zero_two_xlus_busy_falls_back_to_two_xlu_busy",
          other={
              "2 XLUs Busy": 0.0,
              "2 XLU Busy": 25.0,
              "No XLU Busy": _pct(5.0),
          },
          expected_other={
              "2 XLUs Busy": 0.0,
              "2 XLU Busy": 25.0,
              "No XLU Busy": _pct(75.0),
          },
      ),
      dict(
          testcase_name="unreadable_avg_xlu_skips_xlu_counters",
          other={"Avg XLU Busy": _pct("x"), "1 XLU Busy": 40, "No XLU Busy": 5},
          expected_other={
              "Avg XLU Busy": _pct("x"),
              "1 XLU Busy": 40.0,
              "No XLU Busy": 100.0,
          },
      ),
      dict(
          testcase_name="non_numeric_avg_xlu_skips_xlu_counters",
          other={"Avg XLU Busy": "12", "1 XLU Busy": 40.0, "No XLU Busy": 5.0},
          expected_other={
              "Avg XLU Busy": "12",
              "1 XLU Busy": 40.0,
              "No XLU Busy": 100.0,
          },
      ),
      dict(
          testcase_name="unreadable_mxu_utilization_is_kept",
          mxu="bad",
          other={"No MXU Busy": 5.0},
          expected_mxu="bad",
          expected_other={"No MXU Busy": 100.0},
      ),
      dict(
          testcase_name="non_dict_other_metrics_is_kept",
          mxu=-5.0,
          other=["x"],
          expected_mxu=0.0,
          expected_other=["x"],
      ),
      dict(
          testcase_name="non_numeric_metrics_are_kept",
          other={
              "Label": "abc",
              "Nested": {"value": 500},
              "Bad": _pct(None),
              "Flag": True,
              "Negative": -3,
          },
          expected_other={
              "Label": "abc",
              "Nested": {"value": 500},
              "Bad": _pct(None),
              "Flag": 1.0,
              "Negative": 0.0,
          },
      ),
  )
  def test_clamp_utilization_metrics(
      self,
      other: Any,
      expected_other: Any,
      mxu: Any = None,
      expected_mxu: Any = None,
  ):
    kernel: dict[str, Any] = {"other_metrics": other}
    expected: dict[str, Any] = {"other_metrics": expected_other}
    if mxu is not None:
      kernel["mxu_utilization"] = mxu
      expected["mxu_utilization"] = expected_mxu
    parsed = {"devices": [{"kernels": [kernel]}]}
    self.assertEqual(
        kernel_utilization_utils.clamp_utilization_metrics(parsed),
        {"devices": [{"kernels": [expected]}]},
    )

  def test_index_records_by_name_keeps_first_valid_record(self):
    records: list[Any] = [
        "not_a_dict",
        {"kernel_name": 123, "avg_duration_us": 5.0},
        _stat("matmul", 10.0),
        _stat("matmul", 99.0),
        _stat("conv", 20.0),
    ]
    self.assertEqual(
        kernel_utilization_utils._index_records_by_name(records),
        {"matmul": _stat("matmul", 10.0), "conv": _stat("conv", 20.0)},
    )

  def test_replace_kernels_by_occurrence_advances_index_past_timed_entries(
      self,
  ):
    parsed = _payload(
        _kernel("dup_k", 50.0, mxu_util=1.0),
        _kernel("dup_k", 0.0, mxu_util=0.0),
        _kernel("other_k", 0.0, mxu_util=0.0),
    )
    patched = _payload(
        _kernel("dup_k", 10.0, mxu_util=11.0),
        _kernel("dup_k", 10.0, mxu_util=22.0),
        _kernel("other_k", 10.0, mxu_util=99.0),
    )
    kernel_utilization_utils._replace_kernels_by_occurrence(
        parsed, patched, "dup_k"
    )
    # First dup_k stays untouched and advances the index to patched[1].
    self.assertEqual(
        parsed["devices"][0]["kernels"],
        [
            _kernel("dup_k", 50.0, mxu_util=1.0),
            _kernel("dup_k", 10.0, mxu_util=22.0),
            _kernel("other_k", 0.0, mxu_util=0.0),
        ],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="prefers_average_over_total",
          kernel=_kernel("matmul", 0.0),
          stats_by_filter={
              "matmul": [_stat("matmul", 100.0, total_duration_us=400.0,
                               execution_count=4)]
          },
          expected_filters=["matmul"],
          expected_duration=100.0,
      ),
      dict(
          testcase_name="divides_total_by_execution_count",
          kernel=_kernel("matmul", 0.0),
          stats_by_filter={
              "matmul": [_stat("matmul", 0.0, total_duration_us=400.0,
                               execution_count=4)]
          },
          expected_filters=["matmul"],
          expected_duration=100.0,
      ),
      dict(
          testcase_name="reads_kernel_records_dict_payload",
          kernel=_kernel("matmul", 0.0),
          stats_by_filter={
              "matmul": {"kernel_records": [_stat("matmul", 25.0)]}
          },
          expected_filters=["matmul"],
          expected_duration=25.0,
      ),
      dict(
          testcase_name="unmatched_single_kernel_falls_back_to_unfiltered",
          kernel=_kernel("matmul_optimized.1", 0.0),
          stats_by_filter={
              "matmul_optimized.1": [],
              None: [_stat("jit(f)/matmul", 42.5)],
          },
          expected_filters=["matmul_optimized.1", None],
          expected_duration=42.5,
      ),
      dict(
          testcase_name="unnamed_default_with_substring_filter",
          kernel=_kernel("default_kernel", 0.0),
          kernel_name="default",
          stats_by_filter={None: [_stat("top_k", 30.0)]},
          expected_filters=[None],
          expected_duration=30.0,
      ),
  )
  def test_fallback_single_kernel(
      self,
      kernel: dict[str, Any],
      stats_by_filter: dict[str | None, Any],
      expected_filters: list[str | None],
      expected_duration: float,
      kernel_name: str | None = None,
  ):
    def fake_get_stats(src, *, kernel_name, limit, device_to_use, bypass_cache):
      del src, limit, device_to_use, bypass_cache
      return json.dumps(stats_by_filter.get(kernel_name, []))

    get_stats = mock.Mock(side_effect=fake_get_stats)
    recompute = mock.Mock(
        return_value=_payload(_kernel(kernel["kernel_name"], expected_duration))
    )

    result = _apply(
        _payload(kernel), get_stats, recompute, kernel_name=kernel_name
    )

    self.assertEqual(
        result["devices"][0]["kernels"][0]["duration_us"], expected_duration
    )
    self.assertEqual(
        get_stats.call_args_list,
        [
            mock.call(
                "session",
                kernel_name=f,
                limit=0,
                device_to_use=None,
                bypass_cache=True,
            )
            for f in expected_filters
        ],
    )
    recompute.assert_called_once_with(kernel_name, expected_duration)

  @parameterized.named_parameters(
      ("device_none", None, None),
      ("device_zero", 0, "TPU:0"),
      ("device_three", 3, "TPU:3"),
  )
  def test_fallback_propagates_device_to_use(
      self, device: int | None, expected_device: str | None
  ):
    get_stats = mock.Mock(return_value=json.dumps([_stat("matmul", 50.0)]))
    recompute = mock.Mock(return_value=_payload(_kernel("matmul", 50.0)))

    result = _apply(
        _payload(_kernel("matmul", 0.0)), get_stats, recompute, device=device
    )

    self.assertEqual(result["devices"][0]["kernels"][0]["duration_us"], 50.0)
    get_stats.assert_called_once_with(
        "session",
        kernel_name="matmul",
        limit=0,
        device_to_use=expected_device,
        bypass_cache=True,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="mixed_trace_patches_only_zero_kernel",
          kernels=[
              _kernel("untimed", mxu_utilization=5.0),
              _kernel("healthy", 500.0, mxu_utilization=40.0),
              _kernel("zero_k", 0.0, mxu_utilization=0.01),
          ],
          device=2,
          stats_records=[_stat("zero_k", 10.0)],
          recompute_overrides={
              "zero_k": _payload(_kernel("zero_k", 10.0, mxu_utilization=30.0))
          },
          expected_calls=[mock.call("zero_k", 10.0)],
          expected_kernels=[
              _kernel("untimed", mxu_utilization=5.0),
              _kernel("healthy", 500.0, mxu_utilization=40.0),
              _kernel("zero_k", 10.0, mxu_utilization=30.0),
          ],
      ),
      dict(
          testcase_name="substring_filter_preserves_timed_kernel",
          kernels=[
              _kernel("mm_a", 500.0),
              _kernel("mm_b", 0.0),
              _kernel("mm_c", 0.0),
          ],
          kernel_name="mm",
          stats_records=[
              _stat("mm_a", 500.0),
              _stat("mm_b", 20.0),
              _stat("mm_c", 30.0),
          ],
          expected_calls=[mock.call("mm_b", 20.0), mock.call("mm_c", 30.0)],
          expected_kernels=[
              _kernel("mm_a", 500.0),
              _kernel("mm_b", 20.0),
              _kernel("mm_c", 30.0),
          ],
      ),
      dict(
          testcase_name="duplicate_entries_preserved_in_order",
          kernels=[
              _kernel("dup_k", 0.0, mxu_util=0.0),
              _kernel("dup_k", 0.0, mxu_util=0.0),
              _kernel("timed_k", 50.0),
          ],
          stats_records=[_stat("dup_k", 10.0)],
          recompute_overrides={
              "dup_k": _payload(
                  _kernel("dup_k", 10.0, mxu_util=11.0),
                  _kernel("dup_k", 10.0, mxu_util=22.0),
              )
          },
          expected_calls=[mock.call("dup_k", 10.0)],
          expected_kernels=[
              _kernel("dup_k", 10.0, mxu_util=11.0),
              _kernel("dup_k", 10.0, mxu_util=22.0),
              _kernel("timed_k", 50.0),
          ],
      ),
      dict(
          testcase_name="named_and_default_kernels_patched_separately",
          kernels=[
              _kernel("matmul", 0.0),
              _kernel("default_kernel", 0.0),
              _kernel("timed_k", 50.0),
          ],
          stats_records=[_stat("top_k", 40.0), _stat("matmul", 15.0)],
          expected_calls=[
              mock.call("matmul", 15.0),
              mock.call("default_kernel", 40.0),
          ],
          expected_kernels=[
              _kernel("matmul", 15.0),
              _kernel("default_kernel", 40.0),
              _kernel("timed_k", 50.0),
          ],
      ),
      dict(
          testcase_name="default_recompute_keeps_substring_named_kernel",
          kernels=[
              _kernel("my_default_kernel", 0.0),
              _kernel("default_kernel", 0.0),
          ],
          stats_records=[
              _stat("top_k", 40.0),
              _stat("my_default_kernel", 12.0),
          ],
          recompute_overrides={
              "default_kernel": _payload(
                  _kernel("my_default_kernel", 40.0),
                  _kernel("default_kernel", 40.0),
              )
          },
          expected_calls=[
              mock.call("my_default_kernel", 12.0),
              mock.call("default_kernel", 40.0),
          ],
          expected_kernels=[
              _kernel("my_default_kernel", 12.0),
              _kernel("default_kernel", 40.0),
          ],
      ),
  )
  def test_fallback_patches_zero_duration_kernels(
      self,
      kernels: list[dict[str, Any]],
      stats_records: list[dict[str, Any]],
      expected_calls: list[Any],
      expected_kernels: list[dict[str, Any]],
      kernel_name: str | None = None,
      device: int | None = None,
      recompute_overrides: dict[str, dict[str, Any]] | None = None,
  ):
    overrides = recompute_overrides or {}
    get_stats = mock.Mock(return_value=json.dumps(stats_records))
    recompute = mock.Mock(
        side_effect=lambda name, dur: overrides.get(
            name, _payload(_kernel(name, dur))
        )
    )

    result = _apply(
        _payload(*kernels),
        get_stats,
        recompute,
        kernel_name=kernel_name,
        device=device,
    )

    self.assertEqual(result["devices"][0]["kernels"], expected_kernels)
    expected_device = None if device is None else f"TPU:{device}"
    get_stats.assert_called_once_with(
        "session",
        kernel_name=None,
        limit=0,
        device_to_use=expected_device,
        bypass_cache=True,
    )
    self.assertEqual(recompute.call_args_list, expected_calls)

  @parameterized.named_parameters(
      dict(
          testcase_name="single_empty",
          kernels=[_kernel("missing", 0.0)],
          stats_payload=[],
      ),
      dict(
          testcase_name="single_info_dict",
          kernels=[_kernel("matmul", 0.0)],
          stats_payload={"info": "No kernel stats found"},
      ),
      dict(
          testcase_name="filtered_unmatched_multi_stats",
          kernels=[_kernel("zero_k", 0.0)],
          kernel_name="zero_k",
          stats_payload=[_stat("healthy", 500.0), _stat("other", 120.0)],
      ),
      dict(
          testcase_name="mixed_unmatched_zero_kernel",
          kernels=[_kernel("healthy", 500.0), _kernel("missing", 0.0)],
          stats_payload=[_stat("healthy", 500.0)],
      ),
      dict(
          testcase_name="named_without_record_alongside_default",
          kernels=[
              _kernel("my_default_kernel", 0.0),
              _kernel("default_kernel", 0.0),
          ],
          stats_payload=[_stat("top_k", 40.0)],
          recompute_return=_payload(
              _kernel("my_default_kernel", 40.0),
              _kernel("default_kernel", 40.0),
          ),
          expected_calls=[mock.call("default_kernel", 40.0)],
      ),
  )
  def test_fallback_raises_when_zero_duration_unresolved(
      self,
      kernels: list[dict[str, Any]],
      stats_payload: Any,
      kernel_name: str | None = None,
      recompute_return: dict[str, Any] | None = None,
      expected_calls: list[Any] | None = None,
  ):
    def fake_get_stats(src, *, kernel_name, limit, device_to_use, bypass_cache):
      del src, limit, device_to_use, bypass_cache
      return json.dumps(stats_payload if kernel_name is None else [])

    get_stats = mock.Mock(side_effect=fake_get_stats)
    recompute = mock.Mock(return_value=recompute_return)

    with self.assertRaisesRegex(
        RuntimeError, "Hardware counter duration is 0.0 us"
    ):
      _apply(_payload(*kernels), get_stats, recompute, kernel_name=kernel_name)
    self.assertEqual(recompute.call_args_list, expected_calls or [])

  def test_fallback_handles_kernel_stats_exception(self):
    get_stats = mock.Mock(side_effect=RuntimeError("stats backend down"))
    recompute = mock.Mock()

    with self.assertLogs(level="ERROR") as logs:
      with self.assertRaisesRegex(
          RuntimeError, "Hardware counter duration is 0.0 us"
      ):
        _apply(_payload(_kernel("matmul", 0.0)), get_stats, recompute)
    self.assertIn("Failed to look up fallback duration", "\n".join(logs.output))
    recompute.assert_not_called()

  def test_patch_zero_duration_kernels_caps_recomputes(self):
    parsed = _payload(
        _kernel("k1", 0.0), _kernel("k2", 0.0), _kernel("k3", 0.0)
    )
    records = [_stat("k1", 10.0), _stat("k2", 20.0), _stat("k3", 30.0)]
    recompute = mock.Mock(
        side_effect=lambda name, dur: _payload(_kernel(name, dur))
    )

    kernel_utilization_utils.patch_zero_duration_kernels(
        parsed,
        ["k1", "k2", "k3"],
        records=records,
        recompute_fn=recompute,
        max_recomputes=2,
    )

    self.assertEqual(recompute.call_count, 2)
    self.assertEqual(
        [k["duration_us"] for k in parsed["devices"][0]["kernels"]],
        [10.0, 20.0, 0.0],
    )
    self.assertTrue(kernel_utilization_utils.needs_duration_fallback(parsed))

  @parameterized.named_parameters(
      dict(
          testcase_name="mode1_raw_bytes",
          raw_bytes=b"raw_bytes",
          expected_stats_source=b"raw_bytes",
          expected_convert_bytes=[b"raw_bytes"],
          expected_convert_paths=["trace.pb"],
      ),
      dict(
          testcase_name="mode2_single_file_passes_loaded_bytes",
          session_id="/traces/a.xplane.pb",
          loaded_files=([b"trace_bytes"], ["/traces/a.xplane.pb"]),
          device=3,
          expected_stats_source=b"trace_bytes",
          expected_convert_bytes=[b"trace_bytes"],
          expected_convert_paths=["/traces/a.xplane.pb"],
      ),
      dict(
          testcase_name="mode2_multi_file_guard_falls_back_to_session_id",
          session_id="/tmp/traces",
          loaded_files=([b"a", b"b"], ["/tmp/traces/a.pb", "/tmp/traces/b.pb"]),
          expected_stats_source="/tmp/traces",
          expected_convert_bytes=[b"a", b"b"],
          expected_convert_paths=["/tmp/traces/a.pb", "/tmp/traces/b.pb"],
      ),
  )
  def test_compute_kernel_utilization_stats_source_and_reuse(
      self,
      expected_stats_source: Any,
      expected_convert_bytes: list[bytes],
      expected_convert_paths: list[str],
      session_id: str = "",
      raw_bytes: bytes | None = None,
      loaded_files: tuple[list[bytes], list[str]] | None = None,
      device: int | None = None,
  ):
    convert_fn = mock.Mock(
        side_effect=[
            _encoded(_kernel("k1", 0.0), _kernel("k2", 0.0)),
            _encoded(_kernel("k1", 10.0)),
            _encoded(_kernel("k2", 20.0)),
        ]
    )
    get_stats = mock.Mock(
        return_value=json.dumps([_stat("k1", 10.0), _stat("k2", 20.0)])
    )
    get_client = mock.Mock()

    result = kernel_utilization_utils.compute_kernel_utilization(
        session_id,
        kernel_name=None,
        duration_us=None,
        force_duration=False,
        device=device,
        raw_bytes=raw_bytes,
        bypass_cache=True,
        loaded_files=loaded_files,
        file_error_label=session_id,
        convert_fn=convert_fn,
        get_client_fn=get_client,
        get_kernel_stats_fn=get_stats,
    )

    self.assertEqual(
        [k["duration_us"] for k in result["devices"][0]["kernels"]],
        [10.0, 20.0],
    )
    get_client.assert_not_called()
    expected_device = None if device is None else f"TPU:{device}"
    get_stats.assert_called_once_with(
        expected_stats_source,
        kernel_name=None,
        limit=0,
        device_to_use=expected_device,
        bypass_cache=True,
    )
    self.assertEqual(convert_fn.call_count, 3)
    for call in convert_fn.call_args_list:
      self.assertEqual(call.args[0], expected_convert_bytes)
      self.assertEqual(call.args[1], expected_convert_paths)


if __name__ == "__main__":
  absltest.main()
