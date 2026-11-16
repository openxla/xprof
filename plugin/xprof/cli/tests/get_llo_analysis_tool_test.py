"""Unit tests for get_llo_analysis and get_llo_debug_string on gs:// paths."""

import json
import pathlib
from unittest import mock

from absl.testing import absltest
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools import get_llo_analysis_tool
from xprof.cli.tools import get_llo_debug_string_tool


class GetLloAnalysisToolTest(absltest.TestCase):

  def _setup_shared_host_gcs_client(self):
    client = xprof_client.LocalXprofClient()
    self.enterContext(
        mock.patch.object(
            xprof_client.profile_io,
            "gcs_blob_exists",
            return_value=True,
        )
    )
    self.enterContext(
        mock.patch.object(
            xprof_client.profile_io,
            "gcs_find_traces",
            return_value=[
                "gs://my-bucket/shared_run/a.h0.xplane.pb",
                "gs://my-bucket/shared_run/b.h0.xplane.pb",
            ],
        )
    )
    self.enterContext(
        mock.patch.object(
            xprof_client.profile_io,
            "gcs_read_bytes",
            side_effect=lambda p: (
                b"trace_a_bytes" if p.endswith("a.h0.xplane.pb") else b"trace_b"
            ),
        )
    )
    return client

  def test_get_llo_analysis_gcs_uri_with_shared_host_sibling(self):
    client = self._setup_shared_host_gcs_client()
    seen_paths: list[tuple[str, bytes]] = []

    def fake_analyze_llo(path: str, kernel: str | None = None):
      del kernel
      seen_paths.append((path, pathlib.Path(path).read_bytes()))
      return {"success": True, "kernels": ["k0"]}

    with (
        mock.patch.object(
            get_llo_analysis_tool.xprof_client,
            "get_client",
            return_value=client,
        ),
        mock.patch.object(
            get_llo_analysis_tool, "_pywrap_profiler_plugin"
        ) as mock_pywrap,
    ):
      mock_pywrap.analyze_llo.side_effect = fake_analyze_llo
      res = json.loads(
          get_llo_analysis_tool.get_llo_analysis(
              "gs://my-bucket/shared_run/a.h0.xplane.pb",
              bypass_cache=True,
          )
      )

    self.assertTrue(res["success"])
    self.assertEqual(res["kernels"], ["k0"])
    self.assertLen(seen_paths, 1)
    self.assertFalse(seen_paths[0][0].startswith("gs://"))
    self.assertEqual(seen_paths[0][1], b"trace_a_bytes")

  def test_get_llo_debug_string_gcs_uri_with_shared_host_sibling(self):
    client = self._setup_shared_host_gcs_client()
    seen_paths: list[tuple[str, bytes]] = []

    def fake_debug_string(path: str):
      seen_paths.append((path, pathlib.Path(path).read_bytes()))
      return "llo debug output"

    with (
        mock.patch.object(
            get_llo_debug_string_tool.xprof_client,
            "get_client",
            return_value=client,
        ),
        mock.patch.object(
            get_llo_debug_string_tool, "_pywrap_profiler_plugin"
        ) as mock_pywrap,
    ):
      mock_pywrap.get_llo_debug_string.side_effect = fake_debug_string
      res = json.loads(
          get_llo_debug_string_tool.get_llo_debug_string(
              "gs://my-bucket/shared_run/a.h0.xplane.pb",
              bypass_cache=True,
          )
      )

    self.assertEqual(res["debug_string"], "llo debug output")
    self.assertLen(seen_paths, 1)
    self.assertFalse(seen_paths[0][0].startswith("gs://"))
    self.assertEqual(seen_paths[0][1], b"trace_a_bytes")


if __name__ == "__main__":
  absltest.main()
