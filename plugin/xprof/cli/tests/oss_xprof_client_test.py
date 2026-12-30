"""Unit tests for OSS LocalXprofClient logdir configuration and caching."""

from concurrent import futures
import errno
import hashlib
import os
import pathlib
import shutil
import stat
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

# pylint: disable=g-import-not-at-top
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal.oss import xprof_client


def _xspace_to_tool_names_spec(xspace_paths):
  del xspace_paths


def _xspace_to_tool_data_spec(
    xspace_paths, tool, params, xspace_wrapper_func=None
):
  del xspace_paths, tool, params, xspace_wrapper_func


def _patch_convert(attr: str, **kwargs):
  """Patches an attribute on `xprof_client.convert` with a signature spec."""
  if not isinstance(xprof_client.convert, mock.Mock):
    return mock.patch.object(
        xprof_client.convert, attr, autospec=True, **kwargs
    )
  # unittest.mock rejects autospec on an already-mocked module target.
  spec = (
      _xspace_to_tool_names_spec
      if attr == 'xspace_to_tool_names'
      else _xspace_to_tool_data_spec
  )
  return mock.patch.object(
      xprof_client.convert, attr, new=mock.create_autospec(spec, **kwargs)
  )


def _patch_hlo_tool_names(filename: str = 'mod.hlo_proto.pb'):
  """Patches `xspace_to_tool_names` to write `filename` into the trace dir."""

  def fake_tool_names(xspace_paths):
    (pathlib.Path(xspace_paths[0]).parent / filename).write_bytes(b'hlo')
    return ['overview_page', 'graph_viewer', 'memory_viewer']

  return _patch_convert('xspace_to_tool_names', side_effect=fake_tool_names)


class OssXprofClientTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = tempfile.mkdtemp()
    self.addCleanup(lambda: shutil.rmtree(self.temp_dir, ignore_errors=True))
    self.cache_dir = pathlib.Path(self.temp_dir) / 'cli_cache'
    self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    mock.patch.object(
        decorators, '_get_cache_dir', return_value=self.cache_dir
    ).start()
    mock.patch.object(
        decorators, 'get_cache_dir', return_value=self.cache_dir
    ).start()
    if hasattr(xprof_client.convert, 'xspace_to_tool_data'):
      self.mock_converter = mock.patch.object(
          xprof_client.convert,
          'xspace_to_tool_data',
          return_value=(b'{}', 'application/json'),
      ).start()
    else:
      self.mock_converter = mock.patch.object(
          xprof_client.convert,
          'raw_to_tool_data',
          return_value=('application/json', b'{}'),
      ).start()
    self.addCleanup(mock.patch.stopall)

  def test_set_logdir_none(self):
    client = xprof_client.LocalXprofClient()
    client.set_logdir(None)
    self.assertIsNone(client.logdir)

  def test_set_logdir_str(self):
    client = xprof_client.LocalXprofClient()
    client.set_logdir('/tmp/test')
    self.assertIsNotNone(client.logdir)

  def test_get_run_dir_with_direct_dir(self):
    client = xprof_client.LocalXprofClient()
    run_dir = client.get_run_dir('/tmp')
    self.assertEqual(str(run_dir), '/tmp')

  def test_get_xspace_paths_single_file(self):
    client = xprof_client.LocalXprofClient()
    with mock.patch('pathlib.Path.is_file', return_value=True):
      paths = client.get_xspace_paths('/tmp/test.xplane.pb')
      self.assertEqual(paths, ['/tmp/test.xplane.pb'])

  def test_fetch_unknown_tool_raises_value_error(self):
    client = xprof_client.LocalXprofClient()
    with self.assertRaisesRegex(ValueError, 'Unknown XProf tool name'):
      client.fetch('non_existent_tool', 'test_session')

  def test_compute_fingerprint_uses_exact_xspace_paths(self):
    """Verifies fingerprint covers input traces only and ignores generated artifacts."""
    run_dir = pathlib.Path(self.temp_dir) / 'run1'
    nested_dir = run_dir / 'nested'
    nested_dir.mkdir(parents=True, exist_ok=True)

    trace1 = run_dir / 'host.xplane.pb'
    trace1.write_bytes(b'trace_bytes_1')
    trace2 = nested_dir / 'worker.xspace.pb'
    trace2.write_bytes(b'trace_bytes_2')

    client = xprof_client.LocalXprofClient()
    xspace_paths = client.get_xspace_paths(run_dir)
    self.assertEqual(len(xspace_paths), 2)

    fp1 = decorators._compute_path_fingerprint(
        run_dir, xspace_paths=xspace_paths
    )
    self.assertNotEqual(fp1, 'NO_TRACE_INPUTS')

    # Simulate C++ converter generating artifacts in run_dir
    (run_dir / 'ALL_HOSTS.op_stats_v2.pb').write_bytes(b'generated_op_stats')
    (run_dir / 'summary.json').write_text('{"status": "ok"}', encoding='utf-8')
    (run_dir / '.xprof_trace_fingerprint').write_text('stale', encoding='utf-8')

    xspace_paths_after = client.get_xspace_paths(run_dir)
    fp2 = decorators._compute_path_fingerprint(
        run_dir, xspace_paths=xspace_paths_after
    )

    self.assertEqual(
        fp1,
        fp2,
        msg='Fingerprint must remain identical when generated files appear',
    )

  def test_compute_fingerprint_nested_layout_sensitivity(self):
    """Verifies modifying trace files in nested directory hierarchy updates fingerprint."""
    run_dir = pathlib.Path(self.temp_dir) / 'run_nested'
    nested_dir = run_dir / 'plugins' / 'profile' / '2026_08_20'
    nested_dir.mkdir(parents=True, exist_ok=True)

    trace = nested_dir / 'worker.xspace.pb'
    trace.write_bytes(b'original_trace')

    client = xprof_client.LocalXprofClient()
    xspace_paths = client.get_xspace_paths(run_dir)
    fp1 = decorators._compute_path_fingerprint(
        run_dir, xspace_paths=xspace_paths
    )

    # Modify nested trace content and mtime
    trace.write_bytes(b'modified_trace_longer_content')
    trace_stat = trace.stat()
    os.utime(trace, (trace_stat.st_atime + 10, trace_stat.st_mtime + 10))

    fp2 = decorators._compute_path_fingerprint(
        run_dir, xspace_paths=client.get_xspace_paths(run_dir)
    )
    self.assertNotEqual(
        fp1, fp2, msg='Modifying nested trace must alter fingerprint'
    )

  def test_compute_fingerprint_no_trace_inputs_sentinel(self):
    """Verifies empty directories return explicit NO_TRACE_INPUTS sentinel."""
    empty_dir = pathlib.Path(self.temp_dir) / 'empty'
    empty_dir.mkdir()

    fp = decorators._compute_path_fingerprint(empty_dir)
    self.assertEqual(fp, 'NO_TRACE_INPUTS')

    # Directory with non-trace files only
    (empty_dir / 'notes.txt').write_text('not a trace', encoding='utf-8')
    fp_non_trace = decorators._compute_path_fingerprint(empty_dir)
    self.assertEqual(fp_non_trace, 'NO_TRACE_INPUTS')

  def test_external_atomic_fingerprint_storage(self):
    """Verifies fingerprint is stored in /tmp/.../fingerprints/ and not in run_dir."""
    run_dir = pathlib.Path(self.temp_dir) / 'run_external'
    run_dir.mkdir()
    trace = run_dir / 'host.xplane.pb'
    trace.write_bytes(b'trace_data')

    client = xprof_client.LocalXprofClient()
    client.fetch('overview_page.json', str(run_dir))

    # Assert no .xprof_trace_fingerprint in run_dir
    self.assertFalse(
        (run_dir / '.xprof_trace_fingerprint').exists(),
        msg='Trace directory must not contain .xprof_trace_fingerprint',
    )

    # Assert external fingerprint file exists, keyed on the resolved scope.
    scope_key = '|'.join([str(run_dir), str(trace)])
    scope_hash = hashlib.sha256(scope_key.encode('utf-8')).hexdigest()[:16]
    fp_file = decorators._get_cache_dir() / 'fingerprints' / f'{scope_hash}.fp'
    self.assertTrue(
        fp_file.exists(), msg='External fingerprint file must exist'
    )

  def test_sibling_ranks_do_not_share_fingerprint_state(self):
    """Verifies each rank in a shared directory gets its own freshness key."""
    run_dir = pathlib.Path(self.temp_dir) / 'multi_host_fp'
    run_dir.mkdir()
    rank0 = run_dir / 'rank0.xplane.pb'
    rank0.write_bytes(b'rank0_trace_data')
    rank2 = run_dir / 'rank2.xplane.pb'
    rank2.write_bytes(b'rank2_trace_data')

    client = xprof_client.LocalXprofClient()
    client.fetch('overview_page.json', str(rank0))
    client.fetch('overview_page.json', str(rank2))

    fp_dir = decorators._get_cache_dir() / 'fingerprints'
    hashes = set()
    for trace in (rank0, rank2):
      scope_key = '|'.join([str(run_dir), str(trace)])
      hashes.add(hashlib.sha256(scope_key.encode('utf-8')).hexdigest()[:16])
    self.assertEqual(len(hashes), 2)
    for scope_hash in hashes:
      self.assertTrue((fp_dir / f'{scope_hash}.fp').exists())

  def test_fetch_readonly_trace_dir(self):
    """Verifies fetch() succeeds on read-only trace directories."""
    run_dir = pathlib.Path(self.temp_dir) / 'run_readonly'
    run_dir.mkdir()
    trace = run_dir / 'host.xplane.pb'
    trace.write_bytes(b'trace_data')

    # Set directory permissions to read-only (0o555)
    os.chmod(run_dir, 0o555)
    try:
      client = xprof_client.LocalXprofClient()
      content_type, data = client.fetch('overview_page.json', str(run_dir))
      self.assertEqual(content_type, 'application/json')
      self.assertEqual(data, b'{}')
    finally:
      os.chmod(run_dir, 0o755)

  def test_fetch_bypass_cache_flag_forwarded(self):
    """Verifies bypass_cache=True unlinks op_stats and sets use_saved_result='0'."""
    run_dir = pathlib.Path(self.temp_dir) / 'run_bypass'
    run_dir.mkdir()
    trace = run_dir / 'host.xplane.pb'
    trace.write_bytes(b'trace_data')
    op_stats = run_dir / 'ALL_HOSTS.op_stats_v2.pb'
    op_stats.write_bytes(b'existing_op_stats')

    client = xprof_client.LocalXprofClient()
    client.fetch('overview_page.json', str(run_dir), bypass_cache=True)

    # Assert op_stats was unlinked
    self.assertFalse(op_stats.exists(), msg='op_stats should be unlinked')
    # Assert use_saved_result='0' was passed to converter
    call_kwargs = self.mock_converter.call_args[1]
    self.assertEqual(call_kwargs['params']['use_saved_result'], '0')

  def test_single_file_in_multi_host_dir_preserves_file_scope(self):
    """Verifies passing a single .xplane.pb file in a multi-host dir does not glob siblings."""
    run_dir = pathlib.Path(self.temp_dir) / 'multi_host_run'
    run_dir.mkdir()
    rank0 = run_dir / 'rank0_node0.xplane.pb'
    rank0.write_bytes(b'rank0_trace_data')
    rank2 = run_dir / 'rank2_node0.xplane.pb'
    rank2.write_bytes(b'rank2_trace_data')

    client = xprof_client.LocalXprofClient()
    hosts = client.get_hosts(str(rank0), with_metadata=True)
    self.assertEqual(hosts, [{'hostname': 'rank0_node0'}])

    client.fetch('overview_page.json', str(rank0))
    call_kwargs = self.mock_converter.call_args[1]
    self.assertEqual(call_kwargs['xspace_paths'], [str(rank0)])

  def test_logdir_root_resolves_to_latest_run_only(self):
    """Verifies a logdir root selects its latest run instead of merging runs."""
    logdir = pathlib.Path(self.temp_dir) / 'logs'
    profile_dir = logdir / 'plugins' / 'profile'
    old_run = profile_dir / '2026_09_16_21_05_30'
    latest_run = profile_dir / '2026_09_17_09_12_44'
    old_run.mkdir(parents=True)
    latest_run.mkdir(parents=True)
    (old_run / 'host.xplane.pb').write_bytes(b'old_trace')
    latest_trace = latest_run / 'host.xplane.pb'
    latest_trace.write_bytes(b'latest_trace')

    client = xprof_client.LocalXprofClient()
    self.assertEqual(client.get_xspace_paths(str(logdir)), [str(latest_trace)])

    client.fetch('overview_page.json', str(logdir))
    call_kwargs = self.mock_converter.call_args[1]
    self.assertEqual(call_kwargs['xspace_paths'], [str(latest_trace)])

  def _make_two_rank_run(self) -> tuple[pathlib.Path, str, str]:
    run_dir = pathlib.Path(self.temp_dir) / 'two_rank_run'
    run_dir.mkdir()
    rank0 = run_dir / 'rank0_node0.xplane.pb'
    rank0.write_bytes(b'rank0')
    rank2 = run_dir / 'rank2_node0.xplane.pb'
    rank2.write_bytes(b'rank2')
    return run_dir, str(rank0), str(rank2)

  def test_describe_capture_file_lists_siblings_without_warning(self):
    run_dir, rank0, _ = self._make_two_rank_run()
    client = xprof_client.LocalXprofClient()
    capture = client.describe_capture(rank0, combine='summed')
    self.assertEqual(capture['run'], run_dir.name)
    self.assertEqual(capture['files_used'], ['rank0_node0'])
    self.assertEqual(capture['files_available'], ['rank0_node0', 'rank2_node0'])
    self.assertFalse(capture['combined'])
    self.assertEqual(capture['warnings'], [])

  def test_describe_capture_dir_warns_per_combine_mode(self):
    run_dir, _, _ = self._make_two_rank_run()
    client = xprof_client.LocalXprofClient()
    summed = client.describe_capture(str(run_dir), combine='summed')
    self.assertTrue(summed['combined'])
    self.assertEqual(len(summed['warnings']), 1)
    self.assertIn('summed for counts and durations', summed['warnings'][0])
    merged = client.describe_capture(str(run_dir), combine='merged')
    self.assertIn('all-hosts view', merged['warnings'][0])
    none = client.describe_capture(str(run_dir), combine='none')
    self.assertEqual(none['warnings'], [])

  def test_describe_capture_logdir_root_warns_about_ignored_runs(self):
    logdir = pathlib.Path(self.temp_dir) / 'logs'
    profile_dir = logdir / 'plugins' / 'profile'
    for run in ('2026_09_16_21_05_30', '2026_09_17_09_12_44'):
      (profile_dir / run).mkdir(parents=True)
      (profile_dir / run / 'host.xplane.pb').write_bytes(b'trace')
    client = xprof_client.LocalXprofClient()
    capture = client.describe_capture(str(logdir))
    self.assertEqual(capture['run'], '2026_09_17_09_12_44')
    self.assertEqual(len(capture['warnings']), 1)
    self.assertIn("'2026_09_16_21_05_30'", capture['warnings'][0])

  def test_resolve_host_path_matches_stem_and_host_name(self):
    run_dir, rank0, _ = self._make_two_rank_run()
    client = xprof_client.LocalXprofClient()
    self.assertEqual(
        client.resolve_host_path(str(run_dir), 'rank0_node0'), rank0
    )
    self.assertEqual(client.resolve_host_path(rank0, 'rank0_node0'), rank0)

  def test_resolve_host_path_unknown_lists_available(self):
    run_dir, _, _ = self._make_two_rank_run()
    client = xprof_client.LocalXprofClient()
    with self.assertRaisesRegex(ValueError, r'(?s)nope.*rank0_node0.*rank2'):
      client.resolve_host_path(str(run_dir), 'nope')

  def test_resolve_host_path_conflicting_file_raises(self):
    _, rank0, _ = self._make_two_rank_run()
    client = xprof_client.LocalXprofClient()
    with self.assertRaisesRegex(ValueError, 'Conflicting selection'):
      client.resolve_host_path(rank0, 'rank2_node0')

  def test_fetch_filters_by_host_and_hosts(self):
    run_dir, rank0, rank2 = self._make_two_rank_run()
    client = xprof_client.LocalXprofClient()
    client.fetch('overview_page.json', str(run_dir), host='rank2_node0')
    self.assertEqual(self.mock_converter.call_args[1]['xspace_paths'], [rank2])
    client.fetch(
        'overview_page.json', str(run_dir), hosts='rank0_node0,rank2_node0'
    )
    self.assertEqual(
        self.mock_converter.call_args[1]['xspace_paths'], [rank0, rank2]
    )
    with self.assertRaisesRegex(ValueError, 'Unknown host'):
      client.fetch('overview_page.json', str(run_dir), host='nope')

  def test_fetch_single_host_tool_rejects_multiple_traces(self):
    run_dir, _, _ = self._make_two_rank_run()
    client = xprof_client.LocalXprofClient()
    with self.assertRaisesRegex(
        ValueError, r'(?s)memory_profile needs exactly one trace.*rank2_node0'
    ):
      client.fetch('memory_profile.json', str(run_dir))
    self.mock_converter.assert_not_called()

  def test_get_xspace_paths_collapses_symlinked_duplicates(self):
    run_dir, rank0, _ = self._make_two_rank_run()
    os.symlink(rank0, run_dir / 'zz_link.xplane.pb')
    client = xprof_client.LocalXprofClient()
    self.assertEqual(len(client.get_xspace_paths(str(run_dir))), 2)

  def test_get_serialized_xspace_multi_trace_raises_value_error(self):
    run_dir, _, _ = self._make_two_rank_run()
    client = xprof_client.LocalXprofClient()
    with self.assertRaisesRegex(ValueError, 'needs exactly one trace'):
      client.get_serialized_xspace(str(run_dir))
    self.assertEqual(
        client.get_serialized_xspace(str(run_dir), host='rank2_node0'),
        b'rank2',
    )

  def _save_op_stats_like_converter(
      self, run_dir: pathlib.Path | None = None
  ) -> None:
    """Makes the mock converter save op_stats in Dirname(xspace_paths[0])."""
    del run_dir  # SessionSnapshot uses Dirname(xspace_paths[0]).

    def convert(xspace_paths, tool, params):
      del tool  # Unused.
      op_stats = (
          pathlib.Path(xspace_paths[0]).parent / 'ALL_HOSTS.op_stats_v2.pb'
      )
      if params['use_saved_result'] == '0' or not op_stats.exists():
        op_stats.write_text(','.join(xspace_paths), encoding='utf-8')
      return op_stats.read_bytes(), 'application/json'

    self.mock_converter.side_effect = convert

  def _use_saved_result(self) -> str:
    return self.mock_converter.call_args[1]['params']['use_saved_result']

  def test_host_switch_does_not_reuse_other_scope_op_stats(self):
    """Verifies H0, H1, combined, H1 recomputes instead of reusing combined."""
    run_dir, rank0, rank2 = self._make_two_rank_run()
    self._save_op_stats_like_converter(run_dir)
    client = xprof_client.LocalXprofClient()

    client.fetch('overview_page.json', str(run_dir), host='rank0_node0')
    client.fetch('overview_page.json', str(run_dir), host='rank2_node0')
    _, combined = client.fetch('overview_page.json', str(run_dir))
    self.assertEqual(combined, f'{rank0},{rank2}'.encode())

    with mock.patch.object(
        pathlib.Path, 'unlink', autospec=True, side_effect=pathlib.Path.unlink
    ) as mock_unlink:
      _, data = client.fetch(
          'hlo_stats.json', str(run_dir), host='rank2_node0'
      )
    self.assertEqual(self._use_saved_result(), '0')
    self.assertIn(
        run_dir / 'ALL_HOSTS.op_stats_v2.pb',
        [c.args[0] for c in mock_unlink.call_args_list],
    )
    self.assertEqual(data, rank2.encode())

  def test_repeated_same_scope_reuses_saved_op_stats(self):
    """Verifies a scope that wrote the op_stats files reuses them."""
    run_dir, _, rank2 = self._make_two_rank_run()
    self._save_op_stats_like_converter(run_dir)
    client = xprof_client.LocalXprofClient()

    client.fetch('overview_page.json', str(run_dir), host='rank2_node0')
    self.assertEqual(self._use_saved_result(), '0')
    _, data = client.fetch('hlo_stats.json', str(run_dir), host='rank2_node0')
    self.assertEqual(self._use_saved_result(), '1')
    self.assertEqual(data, rank2.encode())

  def test_unowned_op_stats_file_is_not_reused(self):
    """Verifies op_stats written outside this CLI scope are recomputed."""
    run_dir, _, rank2 = self._make_two_rank_run()
    op_stats = run_dir / 'ALL_HOSTS.op_stats_v2.pb'
    op_stats.write_bytes(b'written_by_tensorboard')
    # An older CLI stored a matching fingerprint but no owner marker.
    scope_key = '|'.join([str(run_dir), rank2])
    scope_hash = hashlib.sha256(scope_key.encode('utf-8')).hexdigest()[:16]
    fp_dir = decorators._get_cache_dir() / 'fingerprints'
    fp_dir.mkdir(parents=True, exist_ok=True)
    (fp_dir / f'{scope_hash}.fp').write_text(
        decorators.compute_path_fingerprint(run_dir, xspace_paths=[rank2]),
        encoding='utf-8',
    )

    client = xprof_client.LocalXprofClient()
    client.fetch('hlo_stats.json', str(run_dir), host='rank2_node0')

    self.assertEqual(self._use_saved_result(), '0')
    self.assertFalse(op_stats.exists())

  def test_readonly_dir_with_foreign_op_stats_never_reuses(self):
    """Verifies an undeletable foreign op_stats file is never claimed."""
    run_dir, _, _ = self._make_two_rank_run()
    op_stats = run_dir / 'ALL_HOSTS.op_stats_v2.pb'
    op_stats.write_bytes(b'written_by_tensorboard')
    os.chmod(run_dir, 0o555)
    self.addCleanup(os.chmod, run_dir, 0o755)
    if os.access(run_dir, os.W_OK):
      self.skipTest('Running with permissions that ignore read-only dirs.')

    client = xprof_client.LocalXprofClient()
    for _ in range(2):
      content_type, _ = client.fetch(
          'overview_page.json', str(run_dir), host='rank2_node0'
      )
      self.assertEqual(content_type, 'application/json')
      self.assertEqual(self._use_saved_result(), '0')
    self.assertTrue(op_stats.exists())

  def test_same_run_dir_via_symlink_and_relpath_shares_owner(self):
    """Verifies relative, symlink, and absolute paths share one owner record."""
    run_dir, rank0, _ = self._make_two_rank_run()
    self._save_op_stats_like_converter(run_dir)
    alias_dir = pathlib.Path(self.temp_dir) / 'run_alias'
    os.symlink(run_dir, alias_dir)
    rel_dir = os.path.relpath(run_dir, os.getcwd())
    client = xprof_client.LocalXprofClient()

    client.fetch('overview_page.json', str(alias_dir), host='rank0_node0')
    client.fetch('overview_page.json', str(run_dir), host='rank2_node0')
    _, data = client.fetch('hlo_stats.json', rel_dir, host='rank0_node0')
    self.assertEqual(self._use_saved_result(), '0')
    self.assertEqual(data, os.path.relpath(rank0, os.getcwd()).encode())

  def test_external_rewrite_of_op_stats_invalidates_owner(self):
    """Verifies an external rewrite of ALL_HOSTS.op_stats_v2.pb is detected."""
    run_dir, _, rank2 = self._make_two_rank_run()
    self._save_op_stats_like_converter(run_dir)
    client = xprof_client.LocalXprofClient()

    client.fetch('overview_page.json', str(run_dir), host='rank2_node0')
    self.assertEqual(self._use_saved_result(), '0')

    # Simulate TensorBoard or the XProf UI rewriting op_stats after the CLI.
    (run_dir / 'ALL_HOSTS.op_stats_v2.pb').write_bytes(
        b'overwritten_by_tensorboard_all_hosts'
    )

    _, data = client.fetch('hlo_stats.json', str(run_dir), host='rank2_node0')
    self.assertEqual(self._use_saved_result(), '0')
    self.assertEqual(data, rank2.encode())

  def test_non_op_stats_tool_preserves_saved_op_stats_and_owner(self):
    """Verifies tools like trace_viewer do not delete op_stats or steal owner."""
    run_dir, rank0, rank2 = self._make_two_rank_run()
    op_stats = run_dir / 'ALL_HOSTS.op_stats_v2.pb'

    def convert(xspace_paths, tool, params):
      if tool in ('overview_page', 'hlo_stats'):
        if params['use_saved_result'] == '0' or not op_stats.exists():
          op_stats.write_text(','.join(xspace_paths), encoding='utf-8')
        return op_stats.read_bytes(), 'application/json'
      return b'{"traceEvents": []}', 'application/json'

    self.mock_converter.side_effect = convert
    client = xprof_client.LocalXprofClient()

    client.fetch('overview_page.json', str(run_dir))
    self.assertEqual(self._use_saved_result(), '0')
    self.assertTrue(op_stats.exists())

    # Running trace_viewer and memory_profile on a single host must not delete
    # the combined op_stats file or claim ownership for rank0_node0.
    client.fetch('trace_viewer.json', str(run_dir), host='rank0_node0')
    self.assertEqual(self._use_saved_result(), '1')
    self.assertTrue(op_stats.exists())

    client.fetch('memory_profile.json', str(run_dir), host='rank0_node0')
    self.assertEqual(self._use_saved_result(), '1')
    self.assertTrue(op_stats.exists())

    # Combined hlo_stats still reuses the combined op_stats file.
    _, combined = client.fetch('hlo_stats.json', str(run_dir))
    self.assertEqual(self._use_saved_result(), '1')
    self.assertEqual(combined, f'{rank0},{rank2}'.encode())

    # And single-host hlo_stats for rank0_node0 still knows it does not own
    # the combined op_stats file, so it recomputes.
    _, single = client.fetch(
        'hlo_stats.json', str(run_dir), host='rank0_node0'
    )
    self.assertEqual(self._use_saved_result(), '0')
    self.assertEqual(single, rank0.encode())

  def test_get_owned_op_stats_path_tracks_scope_and_subdirectories(self):
    """Verifies get_owned_op_stats_path checks scope ownership and subdirs."""
    run_dir = pathlib.Path(self.temp_dir) / 'nested_run'
    sub0 = run_dir / 'sub0'
    sub1 = run_dir / 'sub1'
    sub0.mkdir(parents=True)
    sub1.mkdir(parents=True)
    rank0 = sub0 / 'rank0_node0.xplane.pb'
    rank2 = sub1 / 'rank2_node0.xplane.pb'
    rank0.write_bytes(b'rank0')
    rank2.write_bytes(b'rank2')
    self._save_op_stats_like_converter()

    client = xprof_client.LocalXprofClient()
    all_paths = [str(rank0), str(rank2)]
    self.assertIsNone(client.get_owned_op_stats_path(str(run_dir), all_paths))
    self.assertIsNone(client.read_owned_op_stats_bytes(str(run_dir), all_paths))

    client.fetch('overview_page.json', str(run_dir))
    self.assertEqual(
        client.get_owned_op_stats_path(str(run_dir), all_paths),
        sub0 / 'ALL_HOSTS.op_stats_v2.pb',
    )
    self.assertEqual(
        client.read_owned_op_stats_bytes(str(run_dir), all_paths),
        f'{rank0},{rank2}'.encode('utf-8'),
    )
    self.assertIsNone(
        client.get_owned_op_stats_path(str(run_dir), [str(rank0)])
    )
    self.assertIsNone(
        client.read_owned_op_stats_bytes(str(run_dir), [str(rank0)])
    )

    client.fetch('overview_page.json', str(run_dir), host='rank2_node0')
    self.assertFalse((sub0 / 'ALL_HOSTS.op_stats_v2.pb').exists())
    self.assertIsNone(client.get_owned_op_stats_path(str(run_dir), all_paths))
    self.assertIsNone(client.read_owned_op_stats_bytes(str(run_dir), all_paths))
    self.assertEqual(
        client.get_owned_op_stats_path(str(run_dir), [str(rank2)]),
        sub1 / 'ALL_HOSTS.op_stats_v2.pb',
    )
    self.assertEqual(
        client.read_owned_op_stats_bytes(str(run_dir), [str(rank2)]),
        str(rank2).encode('utf-8'),
    )


class OssXprofClientHloCacheTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    tmp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(tmp_dir.cleanup)
    self.temp_dir = tmp_dir.name
    self.cache_dir = pathlib.Path(self.temp_dir) / 'cli_cache'
    self.cache_dir.mkdir(mode=0o700)
    self.enter_context(
        mock.patch.object(
            decorators,
            'get_cache_dir',
            autospec=True,
            return_value=self.cache_dir,
        )
    )
    self.mock_converter = self.enter_context(
        _patch_convert(
            'xspace_to_tool_data', return_value=(b'{}', 'application/json')
        )
    )

  def _make_single_trace_run(
      self, name: str, trace_rel: str = 'host.xplane.pb'
  ) -> tuple[pathlib.Path, pathlib.Path]:
    run_dir = pathlib.Path(self.temp_dir) / name
    trace = run_dir / trace_rel
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_bytes(b'trace')
    return run_dir, trace

  def test_hlo_cache_empty_paths_returns_none(self):
    run_dir = pathlib.Path(self.temp_dir) / 'empty_hlo_run'
    run_dir.mkdir()
    self.assertIsNone(xprof_client.ensure_hlo_proto_cache(run_dir, []))
    self.assertIsNone(xprof_client.get_hlo_proto_cache_dir(run_dir, []))

  def test_hlo_cache_rejects_symlinked_cache_root(self):
    run_dir, trace = self._make_single_trace_run('symlink_root')
    external = pathlib.Path(self.temp_dir) / 'external_hlo'
    external.mkdir(mode=0o700)
    (self.cache_dir / 'hlo_protos').symlink_to(external)

    with (
        _patch_hlo_tool_names() as mock_tool_names,
        self.assertLogs(level='WARNING') as log_context,
    ):
      result = xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])

    self.assertIsNone(result)
    self.assertIsNone(
        xprof_client.get_hlo_proto_cache_dir(run_dir, [str(trace)])
    )
    mock_tool_names.assert_not_called()
    self.assertEmpty(list(external.iterdir()))
    self.assertIn(
        'Skipping HLO proto cache directory', '\n'.join(log_context.output)
    )

  @parameterized.named_parameters(
      ('writable_parent', '.', 0o777),
      ('readable_hlo_root', 'hlo_protos', 0o755),
  )
  def test_hlo_cache_rejects_permissive_root_directory(
      self, rel_dir: str, mode: int
  ):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, trace = self._make_single_trace_run('private_root')
    with _patch_hlo_tool_names():
      self.assertIsNotNone(
          xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
      )
    target_dir = self.cache_dir / rel_dir
    os.chmod(target_dir, mode)
    self.addCleanup(os.chmod, target_dir, 0o700)

    with (
        _patch_hlo_tool_names() as mock_tool_names,
        self.assertLogs(level='WARNING'),
    ):
      self.assertIsNone(
          xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
      )
    self.assertIsNone(
        xprof_client.get_hlo_proto_cache_dir(run_dir, [str(trace)])
    )
    mock_tool_names.assert_not_called()

  def test_hlo_cache_rejects_permissive_entry_and_other_owner(self):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, trace = self._make_single_trace_run('private_entry')
    with _patch_hlo_tool_names():
      ready = xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
    self.assertIsNotNone(ready)

    os.chmod(ready.cache_dir, 0o755)
    self.assertIsNone(
        xprof_client.get_hlo_proto_cache_dir(run_dir, [str(trace)])
    )
    os.chmod(ready.cache_dir, 0o700)

    with (
        mock.patch.object(
            os, 'geteuid', autospec=True, return_value=os.geteuid() + 1
        ),
        _patch_hlo_tool_names() as mock_tool_names,
        self.assertLogs(level='WARNING'),
    ):
      self.assertIsNone(
          xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
      )
      self.assertIsNone(
          xprof_client.get_hlo_proto_cache_dir(run_dir, [str(trace)])
      )
    mock_tool_names.assert_not_called()

  def test_hlo_cache_does_not_follow_symlinked_lock(self):
    if os.name != 'posix':
      self.skipTest('POSIX lock-file checks are unavailable.')
    run_dir, trace = self._make_single_trace_run('symlink_lock')
    with _patch_hlo_tool_names():
      ready = xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
    self.assertIsNotNone(ready)

    lock_path = self.cache_dir / 'hlo_protos' / f'{ready.cache_dir.name}.lock'
    lock_target = pathlib.Path(self.temp_dir) / 'untouched_lock_target'
    lock_path.unlink(missing_ok=True)
    lock_path.symlink_to(lock_target)
    with self.assertLogs(level='ERROR'):
      self.assertIsNotNone(
          xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
      )
    self.assertFalse(lock_target.exists())

  def test_op_stats_lock_skips_writable_parent_and_symlink(self):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, trace = self._make_single_trace_run('lock_dir_check')
    client = xprof_client.LocalXprofClient()
    owner_dir = self.cache_dir / 'op_stats_owners'
    self.addCleanup(os.chmod, self.cache_dir, 0o700)

    os.chmod(self.cache_dir, 0o777)
    with self.assertLogs(level='WARNING') as log_context:
      self.assertIsNone(
          client.get_owned_op_stats_path(str(run_dir), [str(trace)])
      )
    self.assertIn('Skipping cache directory', '\n'.join(log_context.output))
    self.assertFalse(owner_dir.exists())
    os.chmod(self.cache_dir, 0o700)

    external = pathlib.Path(self.temp_dir) / 'external_locks'
    external.mkdir(mode=0o700)
    os.chmod(external, 0o775)
    owner_dir.symlink_to(external)
    with self.assertLogs(level='WARNING') as log_context:
      self.assertIsNone(
          client.get_owned_op_stats_path(str(run_dir), [str(trace)])
      )
    self.assertIn('Skipping cache directory', '\n'.join(log_context.output))
    self.assertEqual(stat.S_IMODE(os.lstat(external).st_mode), 0o775)
    self.assertEmpty(list(external.iterdir()))

  @parameterized.named_parameters(
      ('group_writable', 0o775),
      ('world_writable', 0o777),
  )
  def test_op_stats_lock_skips_writable_dir_under_traversable_parent(
      self, mode: int
  ):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, trace = self._make_single_trace_run('lock_dir_traversable')
    client = xprof_client.LocalXprofClient()
    owner_dir = self.cache_dir / 'op_stats_owners'
    owner_dir.mkdir(mode=0o700)
    os.chmod(self.cache_dir, 0o755)
    self.addCleanup(os.chmod, self.cache_dir, 0o700)
    os.chmod(owner_dir, mode)

    with self.assertLogs(level='WARNING') as log_context:
      self.assertIsNone(
          client.get_owned_op_stats_path(str(run_dir), [str(trace)])
      )
    self.assertIn('Skipping cache directory', '\n'.join(log_context.output))
    self.assertEqual(stat.S_IMODE(os.lstat(owner_dir).st_mode), mode)
    self.assertEmpty(list(owner_dir.iterdir()))

    os.chmod(owner_dir, 0o755)
    self.assertIsNone(
        client.get_owned_op_stats_path(str(run_dir), [str(trace)])
    )
    self.assertLen(list(owner_dir.glob('*.lock')), 1)

  @parameterized.named_parameters(
      ('group_writable', 0o775),
      ('world_writable', 0o777),
  )
  def test_op_stats_lock_tightens_writable_dir_under_private_parent(
      self, mode: int
  ):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, trace = self._make_single_trace_run('lock_dir_tighten')
    owner_dir = self.cache_dir / 'op_stats_owners'
    owner_dir.mkdir(mode=0o700)
    os.chmod(owner_dir, mode)

    with self.assertNoLogs(level='WARNING'):
      self.assertIsNone(
          xprof_client.LocalXprofClient().get_owned_op_stats_path(
              str(run_dir), [str(trace)]
          )
      )

    self.assertEqual(stat.S_IMODE(os.lstat(owner_dir).st_mode), 0o700)
    self.assertLen(list(owner_dir.glob('*.lock')), 1)

  def test_op_stats_lock_does_not_tighten_other_owned_dir(self):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, trace = self._make_single_trace_run('lock_dir_other_owner')
    owner_dir = self.cache_dir / 'op_stats_owners'
    owner_dir.mkdir(mode=0o700)
    os.chmod(owner_dir, 0o775)
    owner_stat = os.lstat(owner_dir)
    real_fstat = os.fstat

    def fake_fstat(fd: int) -> os.stat_result:
      result = real_fstat(fd)
      if not os.path.samestat(result, owner_stat):
        return result
      return os.stat_result((
          result.st_mode,
          result.st_ino,
          result.st_dev,
          result.st_nlink,
          os.geteuid() + 1,
          result.st_gid,
          result.st_size,
          result.st_atime,
          result.st_mtime,
          result.st_ctime,
      ))

    with (
        mock.patch.object(os, 'fstat', autospec=True, side_effect=fake_fstat),
        mock.patch.object(os, 'fchmod', autospec=True) as mock_fchmod,
        self.assertLogs(level='WARNING') as log_context,
    ):
      self.assertIsNone(
          xprof_client.LocalXprofClient().get_owned_op_stats_path(
              str(run_dir), [str(trace)]
          )
      )

    mock_fchmod.assert_not_called()
    self.assertIn('Skipping cache directory', '\n'.join(log_context.output))
    self.assertEqual(stat.S_IMODE(os.lstat(owner_dir).st_mode), 0o775)
    self.assertEmpty(list(owner_dir.iterdir()))

  def test_op_stats_owner_dir_created_private_without_fcntl(self):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, _ = self._make_single_trace_run('owner_dir_umask')

    def fake_convert(xspace_paths, tool, params):
      del xspace_paths, tool, params
      (run_dir / 'ALL_HOSTS.op_stats_v2.pb').write_bytes(b'stats')
      return b'{}', 'application/json'

    self.mock_converter.side_effect = fake_convert
    previous_umask = os.umask(0o002)
    try:
      with mock.patch.object(xprof_client, 'fcntl', new=None):
        xprof_client.LocalXprofClient().fetch(
            'overview_page.json', str(run_dir)
        )
    finally:
      os.umask(previous_umask)

    owner_dir = self.cache_dir / 'op_stats_owners'
    fp_dir = self.cache_dir / 'fingerprints'
    self.assertEqual(stat.S_IMODE(os.lstat(owner_dir).st_mode), 0o700)
    self.assertEqual(stat.S_IMODE(os.lstat(fp_dir).st_mode), 0o700)
    self.assertLen(list(owner_dir.glob('*.owner')), 1)
    self.assertLen(list(fp_dir.glob('*.fp')), 1)

  def test_fetch_skips_metadata_in_symlinked_cache_subdirs(self):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, trace = self._make_single_trace_run('symlink_meta')
    payload = b'stats_v1'

    def fake_convert(xspace_paths, tool, params):
      del xspace_paths, tool, params
      (run_dir / 'ALL_HOSTS.op_stats_v2.pb').write_bytes(payload)
      return b'{}', 'application/json'

    self.mock_converter.side_effect = fake_convert
    client = xprof_client.LocalXprofClient()
    client.fetch('overview_page.json', str(run_dir))

    external_owners = pathlib.Path(self.temp_dir) / 'external_owners'
    external_fps = pathlib.Path(self.temp_dir) / 'external_fps'
    (self.cache_dir / 'op_stats_owners').rename(external_owners)
    (self.cache_dir / 'fingerprints').rename(external_fps)
    (self.cache_dir / 'op_stats_owners').symlink_to(external_owners)
    (self.cache_dir / 'fingerprints').symlink_to(external_fps)
    for fp_file in external_fps.glob('*.fp'):
      fp_file.write_bytes(b'keep_fp')
    before_owners = {
        entry.name: entry.read_bytes() for entry in external_owners.iterdir()
    }
    before_fps = {
        entry.name: entry.read_bytes() for entry in external_fps.iterdir()
    }

    with self.assertLogs(level='WARNING') as log_context:
      self.assertIsNone(
          client.get_owned_op_stats_path(str(run_dir), [str(trace)])
      )
      payload = b'stats_v2'
      client.fetch('hlo_stats.json', str(run_dir))

    self.assertIn('Skipping cache directory', '\n'.join(log_context.output))
    self.assertEqual(
        self.mock_converter.call_args.kwargs['params']['use_saved_result'], '0'
    )
    self.assertEqual(
        {entry.name: entry.read_bytes() for entry in external_owners.iterdir()},
        before_owners,
    )
    self.assertEqual(
        {entry.name: entry.read_bytes() for entry in external_fps.iterdir()},
        before_fps,
    )

  def test_fetch_skips_metadata_under_writable_cache_root(self):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, _ = self._make_single_trace_run('writable_meta_root')

    def fake_convert(xspace_paths, tool, params):
      del xspace_paths, tool, params
      (run_dir / 'ALL_HOSTS.op_stats_v2.pb').write_bytes(b'stats')
      return b'{}', 'application/json'

    self.mock_converter.side_effect = fake_convert
    os.chmod(self.cache_dir, 0o777)
    self.addCleanup(os.chmod, self.cache_dir, 0o700)

    with self.assertLogs(level='WARNING') as log_context:
      xprof_client.LocalXprofClient().fetch('overview_page.json', str(run_dir))

    self.assertIn('Skipping cache directory', '\n'.join(log_context.output))
    self.assertEqual(
        self.mock_converter.call_args.kwargs['params']['use_saved_result'], '0'
    )
    self.assertFalse((self.cache_dir / 'fingerprints').exists())
    self.assertFalse((self.cache_dir / 'op_stats_owners').exists())

  def test_fetch_reuses_and_tightens_legacy_metadata_dirs(self):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, _ = self._make_single_trace_run('legacy_meta')

    def fake_convert(xspace_paths, tool, params):
      del xspace_paths, tool, params
      (run_dir / 'ALL_HOSTS.op_stats_v2.pb').write_bytes(b'stats')
      return b'{}', 'application/json'

    self.mock_converter.side_effect = fake_convert
    client = xprof_client.LocalXprofClient()
    client.fetch('overview_page.json', str(run_dir))
    owner_dir = self.cache_dir / 'op_stats_owners'
    fp_dir = self.cache_dir / 'fingerprints'
    os.chmod(owner_dir, 0o775)
    os.chmod(fp_dir, 0o775)

    with self.assertNoLogs(level='WARNING'):
      client.fetch('hlo_stats.json', str(run_dir))

    self.assertEqual(
        self.mock_converter.call_args.kwargs['params']['use_saved_result'], '1'
    )
    self.assertEqual(stat.S_IMODE(os.lstat(owner_dir).st_mode), 0o700)
    self.assertEqual(stat.S_IMODE(os.lstat(fp_dir).st_mode), 0o700)

  def test_op_stats_owner_rejects_symlinked_file(self):
    if os.name != 'posix':
      self.skipTest('POSIX ownership and mode checks are unavailable.')
    run_dir, trace = self._make_single_trace_run('symlink_owner_file')

    def fake_convert(xspace_paths, tool, params):
      del xspace_paths, tool, params
      (run_dir / 'ALL_HOSTS.op_stats_v2.pb').write_bytes(b'stats')
      return b'{}', 'application/json'

    self.mock_converter.side_effect = fake_convert
    client = xprof_client.LocalXprofClient()
    client.fetch('overview_page.json', str(run_dir))
    owner_files = list((self.cache_dir / 'op_stats_owners').glob('*.owner'))
    self.assertLen(owner_files, 1)
    owner_file = owner_files[0]
    external_owner = pathlib.Path(self.temp_dir) / 'external.owner'
    owner_file.rename(external_owner)
    owner_file.symlink_to(external_owner)

    with self.assertLogs(level='ERROR'):
      self.assertIsNone(
          client.get_owned_op_stats_path(str(run_dir), [str(trace)])
      )
    self.assertTrue(external_owner.is_file())

  def test_hlo_cache_duplicate_basenames_are_distinct_and_deterministic(self):
    run_dir = pathlib.Path(self.temp_dir) / 'dup_names'
    paths = []
    for rel in (
        'sub0/host.xplane.pb',
        'sub1/host.xplane.pb',
        'sub2/0_host.xplane.pb',
    ):
      trace = run_dir / rel
      trace.parent.mkdir(parents=True)
      trace.write_bytes(rel.encode('utf-8'))
      paths.append(str(trace))

    with _patch_hlo_tool_names() as mock_tool_names:
      first = xprof_client.ensure_hlo_proto_cache(run_dir, paths)
      second = xprof_client.ensure_hlo_proto_cache(run_dir, paths)

    self.assertIsNotNone(first)
    self.assertIsNotNone(second)
    self.assertTrue(first.generated)
    self.assertFalse(second.generated)
    self.assertEqual(first.xspace_paths, second.xspace_paths)
    mock_tool_names.assert_called_once()
    linked = [pathlib.Path(path) for path in first.xspace_paths]
    self.assertEqual(
        [path.name for path in linked],
        ['1_host.xplane.pb', '2_host.xplane.pb', '0_host.xplane.pb'],
    )
    self.assertEqual({path.parent for path in linked}, {first.cache_dir})
    self.assertEqual(
        [os.path.realpath(path) for path in linked],
        [os.path.realpath(path) for path in paths],
    )
    stale_time = time.time() - 200
    os.utime(first.cache_dir, (stale_time, stale_time))
    stale_mtime_ns = os.lstat(first.cache_dir).st_mtime_ns
    self.assertEqual(
        xprof_client.get_hlo_proto_cache_dir(run_dir, paths), first.cache_dir
    )
    self.assertGreater(os.lstat(first.cache_dir).st_mtime_ns, stale_mtime_ns)

  def test_hlo_cache_concurrent_writers_share_single_generation(self):
    if xprof_client.fcntl is None:
      self.skipTest('fcntl is unavailable on this platform.')
    run_dir, trace = self._make_single_trace_run('concurrent_hlo')
    barrier = threading.Barrier(4)
    lock = threading.Lock()
    calls = 0

    def fake_tool_names(xspace_paths):
      nonlocal calls
      with lock:
        calls += 1
      (pathlib.Path(xspace_paths[0]).parent / 'mod.hlo_proto.pb').write_bytes(
          b'hlo'
      )
      return ['overview_page', 'graph_viewer']

    def worker():
      barrier.wait(timeout=10)
      return xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])

    with (
        _patch_convert('xspace_to_tool_names', side_effect=fake_tool_names),
        futures.ThreadPoolExecutor(max_workers=4) as pool,
    ):
      submitted = [pool.submit(worker) for _ in range(4)]
      results = [future.result() for future in submitted]

    self.assertEqual(calls, 1)
    self.assertEqual(sum(result.generated for result in results), 1)
    self.assertLen({result.cache_dir for result in results}, 1)
    hlo_root = self.cache_dir / 'hlo_protos'
    self.assertEmpty(
        [path for path in hlo_root.iterdir() if path.name.startswith('.')]
    )

  def test_get_cached_hlo_proto_files_waits_for_concurrent_refresh(self):
    if xprof_client.fcntl is None:
      self.skipTest('fcntl is unavailable on this platform.')
    run_dir, trace = self._make_single_trace_run('locked_read')
    with _patch_hlo_tool_names('mod_v1.hlo_proto.pb'):
      first = xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
    self.assertIsNotNone(first)
    real_rename = os.rename
    in_gap = threading.Event()
    release = threading.Event()
    reader_done = threading.Event()

    def pausing_rename(src, dst):
      result = real_rename(src, dst)
      if pathlib.Path(dst).name == 'backup':
        in_gap.set()
        release.wait(timeout=10)
      return result

    def read_cached():
      try:
        return xprof_client.get_cached_hlo_proto_files(run_dir, [str(trace)])
      finally:
        reader_done.set()

    with (
        _patch_hlo_tool_names('mod_v2.hlo_proto.pb'),
        mock.patch.object(
            os, 'rename', autospec=True, side_effect=pausing_rename
        ),
        futures.ThreadPoolExecutor(max_workers=2) as pool,
    ):
      refresh = pool.submit(
          xprof_client.ensure_hlo_proto_cache,
          run_dir,
          [str(trace)],
          force_refresh=True,
      )
      try:
        self.assertTrue(in_gap.wait(timeout=10))
        self.assertFalse(first.cache_dir.exists())
        reader = pool.submit(read_cached)
        self.assertFalse(reader_done.wait(timeout=0.05))
      finally:
        release.set()
      self.assertIsNotNone(refresh.result(timeout=10))
      files = reader.result(timeout=10)

    self.assertEqual([path.name for path in files], ['mod_v2.hlo_proto.pb'])

  def test_hlo_cache_prunes_lru_by_size_ignoring_symlink_targets(self):
    run_a, trace_a = self._make_single_trace_run('lru_a')
    run_b, trace_b = self._make_single_trace_run('lru_b')
    run_c, trace_c = self._make_single_trace_run('lru_c')
    run_d, trace_d = self._make_single_trace_run('lru_d')
    for trace in (trace_a, trace_b, trace_c, trace_d):
      trace.write_bytes(b'x' * 100)
    with _patch_hlo_tool_names():
      entry_a = xprof_client.ensure_hlo_proto_cache(run_a, [str(trace_a)])
      entry_b = xprof_client.ensure_hlo_proto_cache(run_b, [str(trace_b)])
    self.assertIsNotNone(entry_a)
    self.assertIsNotNone(entry_b)
    now = time.time()
    os.utime(entry_a.cache_dir, (now - 200, now - 200))
    os.utime(entry_b.cache_dir, (now - 100, now - 100))
    self.assertLen(
        xprof_client.get_cached_hlo_proto_files(run_a, [str(trace_a)]), 1
    )

    with (
        _patch_hlo_tool_names(),
        mock.patch.object(xprof_client, '_HLO_PROTO_CACHE_MAX_BYTES', new=6),
    ):
      entry_c = xprof_client.ensure_hlo_proto_cache(run_c, [str(trace_c)])
    self.assertIsNotNone(entry_c)
    hlo_root = self.cache_dir / 'hlo_protos'
    self.assertFalse(entry_b.cache_dir.exists())
    self.assertFalse((hlo_root / f'{entry_b.cache_dir.name}.lock').exists())
    self.assertTrue(entry_a.cache_dir.exists())
    self.assertTrue(entry_c.cache_dir.exists())
    self.assertTrue(trace_b.exists())

    with (
        _patch_hlo_tool_names(),
        mock.patch.object(xprof_client, '_HLO_PROTO_CACHE_MAX_BYTES', new=1),
    ):
      entry_d = xprof_client.ensure_hlo_proto_cache(run_d, [str(trace_d)])
    self.assertIsNotNone(entry_d)
    self.assertTrue(entry_d.cache_dir.exists())
    self.assertFalse(entry_a.cache_dir.exists())
    self.assertFalse(entry_c.cache_dir.exists())

  def test_hlo_cache_prunes_over_max_entries(self):
    run_a, trace_a = self._make_single_trace_run('cap_a')
    run_b, trace_b = self._make_single_trace_run('cap_b')
    run_c, trace_c = self._make_single_trace_run('cap_c')
    with _patch_hlo_tool_names():
      entry_a = xprof_client.ensure_hlo_proto_cache(run_a, [str(trace_a)])
      entry_b = xprof_client.ensure_hlo_proto_cache(run_b, [str(trace_b)])
      self.assertIsNotNone(entry_a)
      self.assertIsNotNone(entry_b)
      now = time.time()
      os.utime(entry_a.cache_dir, (now - 200, now - 200))
      os.utime(entry_b.cache_dir, (now - 100, now - 100))
      xprof_client.ensure_hlo_proto_cache(run_a, [str(trace_a)])
      with mock.patch.object(
          xprof_client, '_HLO_PROTO_CACHE_MAX_ENTRIES', new=2
      ):
        entry_c = xprof_client.ensure_hlo_proto_cache(run_c, [str(trace_c)])

    self.assertIsNotNone(entry_c)
    self.assertFalse(entry_b.cache_dir.exists())
    self.assertTrue(entry_a.cache_dir.exists())
    self.assertTrue(entry_c.cache_dir.exists())

  def test_hlo_cache_prunes_expired_and_orphan_locks_skips_busy(self):
    if xprof_client.fcntl is None:
      self.skipTest('fcntl is unavailable on this platform.')
    run_old, trace_old = self._make_single_trace_run('age_old')
    run_busy, trace_busy = self._make_single_trace_run('age_busy')
    run_fresh, trace_fresh = self._make_single_trace_run('age_fresh')
    with _patch_hlo_tool_names():
      old = xprof_client.ensure_hlo_proto_cache(run_old, [str(trace_old)])
      busy = xprof_client.ensure_hlo_proto_cache(run_busy, [str(trace_busy)])
    self.assertIsNotNone(old)
    self.assertIsNotNone(busy)
    stale_time = time.time() - 100_000
    os.utime(old.cache_dir, (stale_time, stale_time))
    os.utime(busy.cache_dir, (stale_time, stale_time))
    hlo_root = self.cache_dir / 'hlo_protos'
    orphan_lock = hlo_root / 'orphan.lock'
    orphan_lock.write_bytes(b'')
    busy_lock = hlo_root / f'{busy.cache_dir.name}.lock'

    with open(busy_lock, 'r+', encoding='utf-8') as lock_file:
      xprof_client.fcntl.flock(lock_file.fileno(), xprof_client.fcntl.LOCK_EX)
      with _patch_hlo_tool_names():
        fresh = xprof_client.ensure_hlo_proto_cache(
            run_fresh, [str(trace_fresh)]
        )

    self.assertIsNotNone(fresh)
    self.assertFalse(old.cache_dir.exists())
    self.assertFalse((hlo_root / f'{old.cache_dir.name}.lock').exists())
    self.assertFalse(orphan_lock.exists())
    self.assertTrue(busy.cache_dir.exists())
    self.assertTrue(busy_lock.exists())
    self.assertTrue(fresh.cache_dir.exists())

  def test_hlo_cache_without_fcntl_reuses_winning_rename(self):
    run_dir, trace = self._make_single_trace_run('race_hlo')
    real_rename = os.rename

    def racing_rename(src, dst):
      dst_path = pathlib.Path(dst)
      dst_path.mkdir(mode=0o700)
      (dst_path / 'host.xplane.pb').symlink_to(os.path.realpath(trace))
      (dst_path / 'winner.hlo_proto.pb').write_bytes(b'winner')
      return real_rename(src, dst)

    with (
        mock.patch.object(xprof_client, 'fcntl', new=None),
        _patch_hlo_tool_names('loser.hlo_proto.pb'),
        mock.patch.object(
            os, 'rename', autospec=True, side_effect=racing_rename
        ),
    ):
      result = xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])

    self.assertIsNotNone(result)
    self.assertFalse(result.generated)
    self.assertEqual(
        [
            path.name
            for path in xprof_client.find_hlo_proto_files(result.cache_dir)
        ],
        ['winner.hlo_proto.pb'],
    )
    hlo_root = self.cache_dir / 'hlo_protos'
    self.assertEmpty(
        [path for path in hlo_root.iterdir() if path.name.startswith('.')]
    )

  def test_hlo_cache_rebuilds_on_wrong_symlink_or_no_trace_fingerprint(self):
    run_dir, trace = self._make_single_trace_run('stale_hlo')
    other = run_dir / 'other.xplane.pb'
    other.write_bytes(b'other')

    with _patch_hlo_tool_names() as mock_tool_names:
      first = xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
      self.assertIsNotNone(first)
      link_path = pathlib.Path(first.xspace_paths[0])
      link_path.unlink()
      link_path.symlink_to(os.path.realpath(other))
      self.assertIsNone(
          xprof_client.get_hlo_proto_cache_dir(run_dir, [str(trace)])
      )
      rebuilt = xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
      with mock.patch.object(
          decorators,
          'compute_path_fingerprint',
          autospec=True,
          return_value='NO_TRACE_INPUTS',
      ):
        no_fp_1 = xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
        no_fp_2 = xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])

    self.assertIsNotNone(rebuilt)
    self.assertIsNotNone(no_fp_1)
    self.assertIsNotNone(no_fp_2)
    self.assertTrue(rebuilt.generated)
    self.assertEqual(os.readlink(link_path), os.path.realpath(trace))
    self.assertTrue(no_fp_1.generated)
    self.assertTrue(no_fp_2.generated)
    self.assertEqual(mock_tool_names.call_count, 4)

  @parameterized.named_parameters(
      ('graph_viewer', 'graph_viewer.json'),
      ('memory_viewer', 'memory_viewer.json'),
  )
  def test_fetch_hlo_tool_routes_to_cache_and_ignores_stale_sentinel(
      self, tool_name: str
  ):
    run_dir, _ = self._make_single_trace_run('fetch_hlo')
    (run_dir / 'NO_MODULE.hlo_proto.pb').write_bytes(b'')

    with _patch_hlo_tool_names() as mock_tool_names:
      xprof_client.LocalXprofClient().fetch(tool_name, str(run_dir))

    mock_tool_names.assert_called_once()
    call_kwargs = self.mock_converter.call_args.kwargs
    self.assertEqual(call_kwargs['params']['use_saved_result'], '1')
    passed_dir = pathlib.Path(call_kwargs['xspace_paths'][0]).parent
    self.assertEqual(passed_dir.parent, self.cache_dir / 'hlo_protos')
    self.assertTrue((passed_dir / 'mod.hlo_proto.pb').is_file())
    self.assertCountEqual(
        [path.name for path in run_dir.iterdir()],
        ['host.xplane.pb', 'NO_MODULE.hlo_proto.pb'],
    )

  @parameterized.named_parameters(
      ('graph_viewer', 'graph_viewer.json'),
      ('memory_viewer', 'memory_viewer.json'),
  )
  def test_fetch_hlo_tool_reads_existing_in_session_dir_directly(
      self, tool_name: str
  ):
    run_dir, trace = self._make_single_trace_run('existing_hlo')
    (run_dir / 'mod.hlo_proto.pb').write_bytes(b'hlo')

    with _patch_hlo_tool_names() as mock_tool_names:
      xprof_client.LocalXprofClient().fetch(tool_name, str(run_dir))

    mock_tool_names.assert_not_called()
    call_kwargs = self.mock_converter.call_args.kwargs
    self.assertEqual(call_kwargs['xspace_paths'], [str(trace)])
    self.assertEqual(call_kwargs['params']['use_saved_result'], '1')
    self.assertFalse((self.cache_dir / 'hlo_protos').exists())

  @parameterized.named_parameters(
      ('hlo_at_root_trace_in_subdir', 'sub/host.xplane.pb', 'mod.hlo_proto.pb'),
      ('hlo_in_subdir_trace_at_root', 'host.xplane.pb', 'sub/mod.hlo_proto.pb'),
  )
  def test_fetch_hlo_tool_symlinks_existing_hlo_outside_session_dir(
      self, trace_rel: str, hlo_rel: str
  ):
    run_dir, _ = self._make_single_trace_run('split_hlo', trace_rel)
    hlo = run_dir / hlo_rel
    hlo.parent.mkdir(parents=True, exist_ok=True)
    hlo.write_bytes(b'hlo_bytes')

    with _patch_hlo_tool_names() as mock_tool_names:
      xprof_client.LocalXprofClient().fetch('graph_viewer.json', str(run_dir))

    mock_tool_names.assert_not_called()
    call_kwargs = self.mock_converter.call_args.kwargs
    passed_dir = pathlib.Path(call_kwargs['xspace_paths'][0]).parent
    self.assertEqual(passed_dir.parent, self.cache_dir / 'hlo_protos')
    self.assertEqual(
        os.readlink(passed_dir / 'mod.hlo_proto.pb'), os.path.realpath(hlo)
    )
    self.assertEqual(call_kwargs['params']['use_saved_result'], '1')

  def test_fetch_hlo_tool_ignores_sibling_session_hlo(self):
    run_dir, trace_a = self._make_single_trace_run(
        'sibling_hlo', 'session_a/host_a.xplane.pb'
    )
    mod_a = run_dir / 'session_a' / 'mod_a.hlo_proto.pb'
    mod_a.write_bytes(b'hlo_a')
    session_b = run_dir / 'session_b'
    session_b.mkdir()
    (session_b / 'host_b.xplane.pb').write_bytes(b'trace_b')
    (session_b / 'mod_b.hlo_proto.pb').write_bytes(b'hlo_b')

    client = xprof_client.LocalXprofClient()
    with _patch_hlo_tool_names() as mock_tool_names:
      client.fetch('graph_viewer.json', str(run_dir), host='host_a')
      self.assertEqual(
          self.mock_converter.call_args.kwargs['xspace_paths'], [str(trace_a)]
      )
      self.assertFalse((self.cache_dir / 'hlo_protos').exists())

      client.fetch(
          'graph_viewer.json', str(run_dir), host='host_a', bypass_cache=True
      )

    mock_tool_names.assert_not_called()
    passed_dir = pathlib.Path(
        self.mock_converter.call_args.kwargs['xspace_paths'][0]
    ).parent
    self.assertEqual(
        [path.name for path in xprof_client.find_hlo_proto_files(passed_dir)],
        ['mod_a.hlo_proto.pb'],
    )
    self.assertEqual(
        os.readlink(passed_dir / 'mod_a.hlo_proto.pb'),
        os.path.realpath(mod_a),
    )

  def test_fetch_hlo_tool_generates_instead_of_linking_other_sessions(self):
    run_dir, _ = self._make_single_trace_run(
        'other_sessions', 'session_a/host_a.xplane.pb'
    )
    (run_dir / 'host_root.xplane.pb').write_bytes(b'trace_root')
    (run_dir / 'mod_root.hlo_proto.pb').write_bytes(b'hlo_root')
    session_b = run_dir / 'session_b'
    session_b.mkdir()
    (session_b / 'mod_b.hlo_proto.pb').write_bytes(b'hlo_b')
    session_c = run_dir / 'session_c'
    session_c.mkdir()
    (session_c / 'host_c.xplane.pb').write_bytes(b'trace_c')
    (session_c / 'mod_c.hlo_proto.pb').write_bytes(b'hlo_c')
    (run_dir / 'session_a' / 'linked_b').symlink_to(session_b)
    nested_session = run_dir / 'session_a' / 'nested_session'
    nested_session.mkdir()
    (nested_session / 'host_d.xplane.pb').write_bytes(b'trace_d')
    (nested_session / 'mod_d.hlo_proto.pb').write_bytes(b'hlo_d')
    (nested_session / 'hlo').mkdir()
    (nested_session / 'hlo' / 'mod_e.hlo_proto.pb').write_bytes(b'hlo_e')

    with _patch_hlo_tool_names('generated.hlo_proto.pb') as mock_tool_names:
      xprof_client.LocalXprofClient().fetch(
          'graph_viewer.json', str(run_dir), host='host_a'
      )

    mock_tool_names.assert_called_once()
    passed_dir = pathlib.Path(
        self.mock_converter.call_args.kwargs['xspace_paths'][0]
    ).parent
    self.assertEqual(
        [path.name for path in xprof_client.find_hlo_proto_files(passed_dir)],
        ['generated.hlo_proto.pb'],
    )

  def test_fetch_hlo_tool_keeps_nested_hlo_and_skips_nested_session(self):
    run_dir, _ = self._make_single_trace_run('nested_mix', 'host_a.xplane.pb')
    hlo_dir = run_dir / 'hlo'
    hlo_dir.mkdir()
    mod_a = hlo_dir / 'mod_a.hlo_proto.pb'
    mod_a.write_bytes(b'hlo_a')
    nested_session = run_dir / 'other_session'
    nested_session.mkdir()
    (nested_session / 'host_b.xplane.pb').write_bytes(b'trace_b')
    (nested_session / 'mod_b.hlo_proto.pb').write_bytes(b'hlo_b')

    with _patch_hlo_tool_names() as mock_tool_names:
      xprof_client.LocalXprofClient().fetch(
          'graph_viewer.json', str(run_dir / 'host_a.xplane.pb')
      )

    mock_tool_names.assert_not_called()
    passed_dir = pathlib.Path(
        self.mock_converter.call_args.kwargs['xspace_paths'][0]
    ).parent
    self.assertEqual(
        [path.name for path in xprof_client.find_hlo_proto_files(passed_dir)],
        ['mod_a.hlo_proto.pb'],
    )
    self.assertEqual(
        os.readlink(passed_dir / 'mod_a.hlo_proto.pb'),
        os.path.realpath(mod_a),
    )

  def test_hlo_cache_links_duplicate_existing_hlo_keeping_first(self):
    run_dir, trace = self._make_single_trace_run('dup_hlo')
    (run_dir / 'sub0').mkdir()
    (run_dir / 'sub1').mkdir()
    first_hlo = run_dir / 'sub0' / 'mod.hlo_proto.pb'
    second_hlo = run_dir / 'sub1' / 'mod.hlo_proto.pb'
    first_hlo.write_bytes(b'first')
    second_hlo.write_bytes(b'second')

    with self.assertLogs(level='WARNING') as log_context:
      result = xprof_client.ensure_hlo_proto_cache(
          run_dir, [str(trace)], existing_hlo_files=[first_hlo, second_hlo]
      )

    self.assertIsNotNone(result)
    self.assertFalse(result.generated)
    self.assertIn(
        'Skipping duplicate HLO proto filename', '\n'.join(log_context.output)
    )
    self.assertEqual(
        os.readlink(result.cache_dir / 'mod.hlo_proto.pb'),
        os.path.realpath(first_hlo),
    )

  @parameterized.named_parameters(
      ('graph_viewer', 'graph_viewer.json'),
      ('memory_viewer', 'memory_viewer.json'),
  )
  def test_fetch_hlo_tool_bypass_cache_scopes_clear_to_cache_dir(
      self, tool_name: str
  ):
    run_dir, trace = self._make_single_trace_run('bypass_hlo')
    run_op_stats = run_dir / 'ALL_HOSTS.op_stats_v2.pb'
    generation = 0

    def fake_tool_names(xspace_paths):
      nonlocal generation
      generation += 1
      target_dir = pathlib.Path(xspace_paths[0]).parent
      (target_dir / f'mod_v{generation}.hlo_proto.pb').write_bytes(b'hlo')
      (target_dir / 'ALL_HOSTS.op_stats_v2.pb').write_bytes(b'cached_stats')
      return ['overview_page', 'graph_viewer', 'memory_viewer']

    def fake_convert(xspace_paths, tool, params):
      del params
      if tool in ('overview_page', 'hlo_stats'):
        run_op_stats.write_bytes(b'owned_run_stats')
        return run_op_stats.read_bytes(), 'application/json'
      target_dir = pathlib.Path(xspace_paths[0]).parent
      self.assertFalse((target_dir / 'ALL_HOSTS.op_stats_v2.pb').exists())
      return b'{}', 'application/json'

    self.mock_converter.side_effect = fake_convert
    client = xprof_client.LocalXprofClient()
    client.fetch('overview_page.json', str(run_dir))

    with _patch_convert('xspace_to_tool_names', side_effect=fake_tool_names):
      xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
      client.fetch(tool_name, str(run_dir), bypass_cache=True)

    call_kwargs = self.mock_converter.call_args.kwargs
    self.assertEqual(call_kwargs['params']['use_saved_result'], '0')
    passed_dir = pathlib.Path(call_kwargs['xspace_paths'][0]).parent
    self.assertEqual(passed_dir.parent, self.cache_dir / 'hlo_protos')
    self.assertEqual(
        [path.name for path in xprof_client.find_hlo_proto_files(passed_dir)],
        ['mod_v2.hlo_proto.pb'],
    )
    self.assertEqual(run_op_stats.read_bytes(), b'owned_run_stats')
    # Owner record in the cache stays valid for the run directory.
    client.fetch('hlo_stats.json', str(run_dir))
    self.assertEqual(
        self.mock_converter.call_args.kwargs['params']['use_saved_result'], '1'
    )

  def test_fetch_hlo_tool_bypass_cache_keeps_existing_run_dir_hlo(self):
    run_dir, _ = self._make_single_trace_run('bypass_existing_hlo')
    existing_hlo = run_dir / 'user_mod.hlo_proto.pb'
    existing_hlo.write_bytes(b'user_hlo')
    run_op_stats = run_dir / 'ALL_HOSTS.op_stats_v2.pb'
    run_op_stats.write_bytes(b'keep_me')

    with _patch_hlo_tool_names() as mock_tool_names:
      xprof_client.LocalXprofClient().fetch(
          'graph_viewer.json', str(run_dir), bypass_cache=True
      )

    mock_tool_names.assert_not_called()
    call_kwargs = self.mock_converter.call_args.kwargs
    self.assertEqual(call_kwargs['params']['use_saved_result'], '0')
    passed_dir = pathlib.Path(call_kwargs['xspace_paths'][0]).parent
    self.assertEqual(passed_dir.parent, self.cache_dir / 'hlo_protos')
    self.assertEqual(
        os.readlink(passed_dir / 'user_mod.hlo_proto.pb'),
        os.path.realpath(existing_hlo),
    )
    self.assertEqual(existing_hlo.read_bytes(), b'user_hlo')
    self.assertEqual(run_op_stats.read_bytes(), b'keep_me')

  def test_fetch_hlo_tool_bypass_cache_fallback_is_readonly_on_oserror(self):
    run_dir, trace = self._make_single_trace_run('bypass_oserror')
    run_op_stats = run_dir / 'ALL_HOSTS.op_stats_v2.pb'
    run_op_stats.write_bytes(b'keep_me')

    with (
        mock.patch.object(
            pathlib.Path,
            'symlink_to',
            autospec=True,
            side_effect=OSError(errno.EOPNOTSUPP, 'no symlinks'),
        ),
        self.assertLogs(level='WARNING'),
    ):
      xprof_client.LocalXprofClient().fetch(
          'graph_viewer.json', str(run_dir), bypass_cache=True
      )

    call_kwargs = self.mock_converter.call_args.kwargs
    self.assertEqual(call_kwargs['xspace_paths'], [str(trace)])
    self.assertEqual(call_kwargs['params']['use_saved_result'], '1')
    self.assertTrue(run_op_stats.exists())

  def test_fetch_hlo_tool_bypass_cache_failure_keeps_prior_cache(self):
    run_dir, trace = self._make_single_trace_run('bypass_fail')
    with _patch_hlo_tool_names('prior.hlo_proto.pb'):
      prior = xprof_client.ensure_hlo_proto_cache(run_dir, [str(trace)])
    self.assertIsNotNone(prior)

    with (
        _patch_convert('xspace_to_tool_names', return_value=[]),
        self.assertLogs(level='WARNING'),
    ):
      xprof_client.LocalXprofClient().fetch(
          'graph_viewer.json', str(run_dir), bypass_cache=True
      )

    call_kwargs = self.mock_converter.call_args.kwargs
    self.assertEqual(call_kwargs['xspace_paths'], [str(trace)])
    self.assertEqual(call_kwargs['params']['use_saved_result'], '1')
    self.assertTrue((prior.cache_dir / 'prior.hlo_proto.pb').is_file())


if __name__ == '__main__':
  unittest.main()
