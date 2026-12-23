# -*- coding: utf-8 -*-
# Copyright 2017 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for the Profile plugin."""

# pylint: disable=missing-function-docstring

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import atexit
import concurrent.futures
import dataclasses
import gzip
import inspect
import io
import json
import logging
import ntpath
import os
import shutil
import stat
import tempfile
import threading
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from google.protobuf import descriptor_pb2
from google.protobuf import descriptor_pool
from google.protobuf import message_factory
from google.protobuf import text_format
from werkzeug import test as werkzeug_test
from werkzeug import wrappers

from xprof import profile_io
from xprof import profile_plugin
from xprof import profile_plugin_test_utils as utils
from xprof import version
from xprof.convert import raw_to_tool_data as convert
from xprof.protobuf import trace_events_pb2
from xprof.standalone.tensorboard_shim import plugin_asset_util
from xprof.standalone.tensorboard_shim import plugin_event_multiplexer

RUN_TO_TOOLS = {
    'foo': ['trace_viewer', 'trace_viewer@'],
    'bar': ['unsupported'],
    'baz': ['overview_page', 'op_profile', 'trace_viewer', 'trace_viewer@'],
    'qux': [
        'overview_page',
        'input_pipeline_analyzer',
        'trace_viewer',
        'trace_viewer@',
    ],
    'abc': ['xplane'],
    'empty': [],
}

RUN_TO_HOSTS = {
    'foo': ['host0', 'host1'],
    'bar': ['host1'],
    'baz': ['host2'],
    'qux': [None],
    'abc': ['host1', 'host2'],
    'empty': [],
}

EXPECTED_TRACE_DATA = dict(
    displayTimeUnit='ns',
    metadata={'highres-ticks': True},
    traceEvents=[
        dict(ph='M', pid=0, name='process_name', args=dict(name='foo')),
        dict(ph='M', pid=0, name='process_sort_index', args=dict(sort_index=0)),
        dict(),
    ],
)

# Suffix for the empty eventfile to write. Should be kept in sync with TF
# profiler kProfileEmptySuffix constant defined in:
#   tensorflow/core/profiler/rpc/client/capture_profile.cc.
EVENT_FILE_SUFFIX = '.profile-empty'

# Generous timeout for synchronization primitives in concurrency tests so slow
# test runners do not flake while deadlocks still fail promptly.
_LOCK_TEST_TIMEOUT_S = 30.0


@dataclasses.dataclass
class MockBlob:

  def __init__(self, name):
    self.name = name

  def __repr__(self):
    return f'MockBlob(name={self.name!r})'


# TODO(muditgokhale): Add support for xplane test generation.
def generate_testdata(logdir):
  plugin_logdir = plugin_asset_util.PluginDirectory(
      logdir, profile_plugin.ProfilePlugin.plugin_name
  )
  os.makedirs(plugin_logdir)
  for run in RUN_TO_TOOLS:
    run_dir = os.path.join(plugin_logdir, run)
    os.mkdir(run_dir)
    for tool in RUN_TO_TOOLS[run]:
      if (
          tool not in profile_plugin.XPLANE_TOOLS
          and tool not in profile_plugin.HLO_TOOLS
          and tool not in profile_plugin.TOOLS
      ):
        continue
      for host in RUN_TO_HOSTS[run]:
        filename = profile_plugin.make_filename(host, tool)
        tool_file = os.path.join(run_dir, filename)
        if tool in ('trace_viewer', 'trace_viewer@'):
          trace = trace_events_pb2.Trace()
          trace.devices[0].name = run
          data = trace.SerializeToString()
        else:
          data = tool.encode('utf-8')
        with open(tool_file, 'wb') as f:
          f.write(data)
  with open(os.path.join(plugin_logdir, 'noise'), 'w') as f:
    f.write('Not a dir, not a run.')


def write_empty_event_file(logdir):
  os.makedirs(logdir, exist_ok=True)
  open(os.path.join(logdir, 'events.out.tfevents.profile-empty'), 'a').close()


class _FakeHloOpsWriter:
  """In-memory fake for `pywrap_events_db_c_api.HloOpsParquetWriter`."""

  def __init__(
      self,
      output_path: str,
      *,
      record_count: int = 0,
      fail_on_finalize: Exception | None = None,
      events: list[tuple[str, ...]] | None = None,
  ) -> None:
    self.output_path = output_path
    self.record_count = record_count
    self.fail_on_finalize = fail_on_finalize
    self.events = events
    self.closed = False

  def __enter__(self) -> '_FakeHloOpsWriter':
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    del exc_type, exc_val, exc_tb  # Unused.
    self.closed = True
    if self.events is not None:
      self.events.append(('close', self.output_path))

  def finalize(self) -> int:
    if self.events is not None:
      self.events.append(('finalize', self.output_path))
    if self.fail_on_finalize is not None:
      raise self.fail_on_finalize
    if self.record_count > 0:
      epath.Path(self.output_path).write_bytes(b'hlo-ops-parquet')
    return self.record_count


def _write_fake_parquet(
    input_path: str,
    events_path: str,
    perf_counters_path: str,
    hlo_ops_writer: _FakeHloOpsWriter | None = None,
) -> int:
  del input_path, perf_counters_path, hlo_ops_writer  # Unused.
  epath.Path(events_path).write_bytes(b'parquet')
  return 0


def _write_fake_parquet_with_counters(
    input_path: str,
    events_path: str,
    perf_counters_path: str,
    hlo_ops_writer: _FakeHloOpsWriter | None = None,
) -> int:
  del input_path, hlo_ops_writer  # Unused.
  epath.Path(events_path).write_bytes(b'events-parquet')
  epath.Path(perf_counters_path).write_bytes(b'counters-parquet')
  return 3


class EventsDbPluginTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.logdir = self.create_tempdir().full_path
    plugin_logdir = plugin_asset_util.PluginDirectory(
        self.logdir, profile_plugin.ProfilePlugin.plugin_name
    )
    self.run_dir = os.path.join(plugin_logdir, 'xplane_run')
    os.makedirs(self.run_dir, exist_ok=True)
    for host in ('host0', 'host1'):
      with open(os.path.join(self.run_dir, f'{host}.xplane.pb'), 'wb') as f:
        f.write(b'xplane-bytes')
    self.multiplexer = plugin_event_multiplexer.EventMultiplexer()
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.plugin = utils.create_profile_plugin(self.logdir, self.multiplexer)
    self.enter_context(
        mock.patch.object(
            convert,
            'xspace_to_tool_names',
            autospec=True,
            return_value=['overview_page', 'trace_viewer@'],
        )
    )
    self.mock_convert = self.enter_context(
        mock.patch.object(
            profile_plugin,
            '_convert_xspace_to_parquet',
            autospec=True,
            side_effect=_write_fake_parquet,
        )
    )
    self.opened_hlo_writers: list[_FakeHloOpsWriter] = []
    self.hlo_ops_record_count = 0

    def open_fake_hlo_writer(output_path: str) -> _FakeHloOpsWriter:
      writer = _FakeHloOpsWriter(
          output_path, record_count=self.hlo_ops_record_count
      )
      self.opened_hlo_writers.append(writer)
      return writer

    self.mock_open_hlo_writer = self.enter_context(
        mock.patch.object(
            profile_plugin,
            '_open_hlo_ops_writer',
            autospec=True,
            side_effect=open_fake_hlo_writer,
        )
    )
    self.mock_append_hlo_ops = self.enter_context(
        mock.patch.object(
            profile_plugin,
            '_append_hlo_ops_to_writer',
            autospec=True,
        )
    )

  def _make_request(self, path: str, query_string: str) -> wrappers.Request:
    builder = werkzeug_test.EnvironBuilder(
        path=path, query_string=query_string, method='GET'
    )
    return wrappers.Request(builder.get_environ())

  def _events_db_request(self, *extra_args: str) -> wrappers.Request:
    return self._make_request(
        '/data', '&'.join(['run=xplane_run', 'tag=events_db', *extra_args])
    )

  def _make_run_dir_read_only(self) -> None:
    real_access = os.access

    def fake_access(path: str, mode: int) -> bool:
      if os.path.abspath(path) == os.path.abspath(self.run_dir) and (
          mode & os.W_OK
      ):
        return False
      return real_access(path, mode)

    self.enter_context(
        mock.patch.object(os, 'access', autospec=True, side_effect=fake_access)
    )

  def _parquet_files(self, directory: str) -> list[str]:
    pattern = f'*{profile_plugin._EVENTS_PARQUET_SUFFIX}'
    return sorted(p.name for p in epath.Path(directory).glob(pattern))

  def _perf_counter_parquet_files(self, directory: str) -> list[str]:
    pattern = f'*{profile_plugin._PERF_COUNTERS_PARQUET_SUFFIX}'
    return sorted(p.name for p in epath.Path(directory).glob(pattern))

  def _hlo_ops_path(self) -> str:
    return os.path.join(self.run_dir, profile_plugin._HLO_OPS_PARQUET_FILE)

  def _hlo_ops_meta_path(self) -> str:
    return os.path.join(self.run_dir, profile_plugin._HLO_OPS_META_FILE)

  def _seed_cached_events(
      self,
      *,
      hosts: tuple[str, ...] = ('host0', 'host1'),
      marker_bytes: bytes | None = None,
      has_hlo_ops_parquet: bool = False,
  ) -> None:
    epath.Path(self.run_dir, profile_plugin.CACHE_VERSION_FILE).write_text(
        profile_plugin.version.__version__
    )
    epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    ).write_text(str(profile_plugin._EVENTS_DB_CACHE_VERSION))
    for host in hosts:
      epath.Path(self.run_dir, f'{host}.events.parquet').write_bytes(b'cached')
    if marker_bytes is not None:
      epath.Path(self._hlo_ops_meta_path()).write_bytes(marker_bytes)
    if has_hlo_ops_parquet:
      epath.Path(self._hlo_ops_path()).write_bytes(b'existing-hlo-ops')

  def _wait_for_events_db_lock_users(self, users: int) -> None:
    key = os.path.normcase(os.path.realpath(self.run_dir))
    deadline = time.monotonic() + _LOCK_TEST_TIMEOUT_S
    while time.monotonic() < deadline:
      with self.plugin._events_db_locks_guard:
        entry = self.plugin._events_db_locks.get(key)
      if entry is not None and entry[1] == users:
        return
      time.sleep(0.01)
    self.fail(f'Timed out waiting for {users} users of the Events DB lock')

  def testRunTools_includesEventsDb(self):
    tools = self.plugin.run_tools_imp(
        'xplane_run',
        self._make_request('/run_tools', 'run=xplane_run'),
    )
    self.assertIn('events_db', tools)

  def testRunTools_includesEventsDbWhenOlderVersionCachedToolList(self):
    request = self._make_request('/run_tools', 'run=xplane_run')
    # Cache a tool list the way a version without events_db would have.
    with (
        mock.patch.object(profile_plugin.ToolsCache, 'CACHE_VERSION', 1),
        mock.patch.object(
            profile_plugin.ProfilePlugin,
            '_get_active_tools',
            autospec=True,
            return_value=['overview_page', 'trace_viewer@'],
        ),
    ):
      self.plugin.run_tools_imp('xplane_run', request)

    tools = self.plugin.run_tools_imp('xplane_run', request)

    self.assertIn('events_db', tools)

  def testHostImpl_returnsOnlyAllHosts(self):
    hosts = self.plugin.host_impl('xplane_run', 'events_db')
    self.assertEqual(hosts, [{'hostname': profile_plugin.ALL_HOSTS}])

  def testDataImpl_returnsParquetFilesLocation(self):
    data, content_type, content_encoding = self.plugin.data_impl(
        self._events_db_request()
    )

    run_dir = os.path.abspath(self.run_dir)
    self.assertEqual(
        (json.loads(data), content_type, content_encoding),
        (
            {
                'session_path': os.path.join(run_dir, '*.events.parquet'),
                'session_root': run_dir,
                'total_hosts': 2,
            },
            'application/json',
            None,
        ),
    )

  def testDataImpl_writesOneParquetFilePerHost(self):
    self.plugin.data_impl(self._events_db_request())

    self.assertEqual(
        self._parquet_files(self.run_dir),
        ['host0.events.parquet', 'host1.events.parquet'],
    )

  def testDataImpl_reusesParquetFilesByDefault(self):
    self.plugin.data_impl(self._events_db_request())
    self.mock_convert.reset_mock()

    self.plugin.data_impl(self._events_db_request())

    self.mock_convert.assert_not_called()

  def testDataImpl_regeneratesParquetFilesWhenUseSavedResultIsFalse(self):
    self.plugin.data_impl(self._events_db_request())
    self.mock_convert.reset_mock()

    self.plugin.data_impl(self._events_db_request('use_saved_result=false'))

    self.assertEqual(self.mock_convert.call_count, 2)

  def testDataImpl_writesToTempDirWhenRunDirIsNotWritable(self):
    self._make_run_dir_read_only()

    data, _, _ = self.plugin.data_impl(self._events_db_request())

    session_root = json.loads(data)['session_root']
    self.assertEqual(
        (self._parquet_files(self.run_dir), self._parquet_files(session_root)),
        ([], ['host0.events.parquet', 'host1.events.parquet']),
    )

  def testDataImpl_reusesTempDirParquetFilesWhenRunDirIsNotWritable(self):
    self._make_run_dir_read_only()
    self.plugin.data_impl(self._events_db_request())
    self.mock_convert.reset_mock()

    self.plugin.data_impl(self._events_db_request())

    self.mock_convert.assert_not_called()

  def testDataImpl_raisesValueErrorWhenConversionFails(self):
    self.mock_convert.side_effect = RuntimeError('corrupt XSpace')

    with self.assertRaisesRegex(ValueError, 'host0.*corrupt XSpace'):
      self.plugin.data_impl(self._events_db_request())

  def testDataImpl_skipsRiegeliFiles(self):
    epath.Path(self.run_dir, 'host2.xplane.riegeli').write_bytes(b'riegeli')

    self.plugin.data_impl(self._events_db_request())

    self.assertEqual(
        self._parquet_files(self.run_dir),
        ['host0.events.parquet', 'host1.events.parquet'],
    )

  @parameterized.named_parameters(
      ('WithRunDir', '/logs/plugins/profile/run'),
      ('WithoutRunDir', ''),
  )
  def testGetActiveTools_excludesEventsDbForRiegeliFiles(self, profile_run_dir):
    tools = self.plugin._get_active_tools(
        ['host0.xplane.riegeli'], profile_run_dir
    )

    self.assertNotIn('events_db', tools)

  def testGenerateCacheTask_regeneratesParquetFilesWithOutdatedCacheVersion(
      self,
  ):
    self.plugin.data_impl(self._events_db_request())
    epath.Path(self.run_dir, profile_plugin.CACHE_VERSION_FILE).write_text(
        '0.0.0'
    )
    self.mock_convert.reset_mock()

    self.plugin._generate_cache_task(
        asset_paths=[
            os.path.join(self.run_dir, f'{host}.xplane.pb')
            for host in ('host0', 'host1')
        ],
        tool_list=['events_db'],
        params={},
        session_path=self.run_dir,
    )

    self.assertEqual(self.mock_convert.call_count, 2)

  def testGenerateCacheTask_mixedToolsRegenerateStaleEventsDbBeforeStamping(
      self,
  ):
    self.plugin.data_impl(self._events_db_request())
    version_path = epath.Path(self.run_dir, profile_plugin.CACHE_VERSION_FILE)
    version_path.write_text('0.0.0')
    self.mock_convert.reset_mock()

    observed_during_tools: list[tuple[str, bool | None, str]] = []

    def fake_xspace_to_tool_data(asset_paths, tool, params):
      del asset_paths  # Unused.
      observed_during_tools.append((
          tool,
          params.get('use_saved_result'),
          version_path.read_text().strip(),
      ))
      return ('{}', 'application/json')

    with mock.patch.object(
        self.plugin,
        '_xspace_to_tool_data',
        side_effect=fake_xspace_to_tool_data,
        autospec=True,
    ):
      self.plugin._generate_cache_task(
          asset_paths=[
              os.path.join(self.run_dir, f'{host}.xplane.pb')
              for host in ('host0', 'host1')
          ],
          tool_list=['overview_page', 'events_db', 'trace_viewer@'],
          params={},
          session_path=self.run_dir,
      )

    self.assertEqual(self.mock_convert.call_count, 2)
    self.assertEqual(
        observed_during_tools,
        [
            ('overview_page', False, '0.0.0'),
            ('trace_viewer@', True, version.__version__),
        ],
    )
    self.assertEqual(version_path.read_text().strip(), version.__version__)

  def testResolveEventsDbOutputDir_ignoresTrailingSlashOfRemoteRunDir(self):
    self.assertEqual(
        self.plugin._resolve_events_db_output_dir('gs://bucket/run1/'),
        self.plugin._resolve_events_db_output_dir('gs://bucket/run1'),
    )

  def testWriteEventsParquet_passesGcsPathToConverter(self):
    xplane_path = epath.Path('gs://bucket/run1/host0.xplane.pb')

    profile_plugin._write_events_parquet(
        'host0',
        xplane_path,
        os.path.join(self.run_dir, 'host0.events.parquet'),
        os.path.join(self.run_dir, 'host0.perf_counters.parquet'),
    )

    self.mock_convert.assert_called_once_with(
        str(xplane_path), mock.ANY, mock.ANY, hlo_ops_writer=None
    )

  def testDataImpl_writesPerfCounterFilesAndReturnsGlobWhenPresent(self):
    self.mock_convert.side_effect = _write_fake_parquet_with_counters

    data, _, _ = self.plugin.data_impl(self._events_db_request())
    run_dir = os.path.abspath(self.run_dir)
    self.assertEqual(
        json.loads(data)['perf_counter_session_path'],
        os.path.join(run_dir, '*.perf_counters.parquet'),
    )
    self.assertEqual(
        self._perf_counter_parquet_files(self.run_dir),
        ['host0.perf_counters.parquet', 'host1.perf_counters.parquet'],
    )

    # Cached reuse preserves perf_counter_session_path without reconverting.
    self.mock_convert.reset_mock()
    cached_data, _, _ = self.plugin.data_impl(self._events_db_request())
    self.mock_convert.assert_not_called()
    self.assertEqual(
        json.loads(cached_data)['perf_counter_session_path'],
        os.path.join(run_dir, '*.perf_counters.parquet'),
    )

  def testDataImpl_returnsPerfCounterGlobWhenOnlySomeHostsHaveCounters(self):
    def write_counters_for_host0_only(
        input_path: str,
        events_path: str,
        perf_counters_path: str,
        hlo_ops_writer: _FakeHloOpsWriter | None = None,
    ) -> int:
      del hlo_ops_writer  # Unused.
      epath.Path(events_path).write_bytes(b'events-parquet')
      if os.path.basename(input_path) != 'host0.xplane.pb':
        return 0
      epath.Path(perf_counters_path).write_bytes(b'counters-parquet')
      return 3

    self.mock_convert.side_effect = write_counters_for_host0_only
    expected_glob = os.path.join(
        os.path.abspath(self.run_dir), '*.perf_counters.parquet'
    )

    data, _, _ = self.plugin.data_impl(self._events_db_request())
    self.assertEqual(
        json.loads(data)['perf_counter_session_path'], expected_glob
    )
    self.assertEqual(
        self._perf_counter_parquet_files(self.run_dir),
        ['host0.perf_counters.parquet'],
    )

    # Cached reuse still returns the glob although host1, the last host
    # checked, has no performance counter file.
    self.mock_convert.reset_mock()
    cached_data, _, _ = self.plugin.data_impl(self._events_db_request())
    self.mock_convert.assert_not_called()
    self.assertEqual(
        json.loads(cached_data)['perf_counter_session_path'], expected_glob
    )

  def testDataImpl_omitsPerfCounterFileWhenCountZero(self):
    preexisting_paths = []

    def write_empty_counters(
        input_path: str,
        events_path: str,
        perf_counters_path: str,
        hlo_ops_writer: _FakeHloOpsWriter | None = None,
    ) -> int:
      del input_path, hlo_ops_writer  # Unused.
      preexisting_paths.append(
          (os.path.exists(events_path), os.path.exists(perf_counters_path))
      )
      epath.Path(events_path).write_bytes(b'events-parquet')
      epath.Path(perf_counters_path).write_bytes(b'empty-counters')
      return 0

    self.mock_convert.side_effect = write_empty_counters
    data, _, _ = self.plugin.data_impl(self._events_db_request())
    self.assertEqual(preexisting_paths, [(False, False), (False, False)])
    self.assertNotIn('perf_counter_session_path', json.loads(data))
    self.assertEqual(self._perf_counter_parquet_files(self.run_dir), [])
    self.assertEqual(list(epath.Path(self.run_dir).glob('.*')), [])

  def testDataImpl_removesStalePerfCounterFileOnRegenerationWhenEmpty(self):
    self.mock_convert.side_effect = _write_fake_parquet_with_counters
    self.plugin.data_impl(self._events_db_request())
    self.assertEqual(
        self._perf_counter_parquet_files(self.run_dir),
        ['host0.perf_counters.parquet', 'host1.perf_counters.parquet'],
    )

    self.mock_convert.side_effect = _write_fake_parquet
    data, _, _ = self.plugin.data_impl(
        self._events_db_request('use_saved_result=false')
    )
    self.assertNotIn('perf_counter_session_path', json.loads(data))
    self.assertEqual(self._perf_counter_parquet_files(self.run_dir), [])

  @parameterized.named_parameters(
      ('Missing', None),
      ('Outdated', str(profile_plugin._EVENTS_DB_CACHE_VERSION - 1)),
      ('Malformed', 'invalid'),
  )
  def testDataImpl_regeneratesOnceThenReusesWhenEventsDbCacheStampIs(
      self, stamp
  ):
    # Simulate an older cache directory that has cache_version.txt and
    # *.events.parquet, but a missing, outdated, or malformed
    # events_db_cache_version.txt.
    epath.Path(self.run_dir, profile_plugin.CACHE_VERSION_FILE).write_text(
        profile_plugin.version.__version__
    )
    if stamp is not None:
      epath.Path(
          self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
      ).write_text(stamp)
    for host in ('host0', 'host1'):
      epath.Path(self.run_dir, f'{host}.events.parquet').write_bytes(b'old')

    self.mock_convert.side_effect = _write_fake_parquet_with_counters
    data, _, _ = self.plugin.data_impl(self._events_db_request())
    self.assertEqual(self.mock_convert.call_count, 2)
    self.assertIsNotNone(json.loads(data)['perf_counter_session_path'])
    self.assertEqual(
        epath.Path(
            self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
        ).read_text(),
        str(profile_plugin._EVENTS_DB_CACHE_VERSION),
    )

    # Second call reuses the regenerated cache.
    self.mock_convert.reset_mock()
    self.plugin.data_impl(self._events_db_request())
    self.mock_convert.assert_not_called()

  def testDataImpl_failedConversionLeavesNoPartialOrTempFiles(self):
    def fail_after_writing(
        input_path: str,
        events_path: str,
        perf_counters_path: str,
        hlo_ops_writer: _FakeHloOpsWriter | None = None,
    ) -> int:
      del input_path, hlo_ops_writer  # Unused.
      epath.Path(events_path).write_bytes(b'partial-events')
      epath.Path(perf_counters_path).write_bytes(b'partial-counters')
      raise RuntimeError('corrupt XSpace')

    self.mock_convert.side_effect = fail_after_writing
    with self.assertRaisesRegex(ValueError, 'host0.*corrupt XSpace'):
      self.plugin.data_impl(self._events_db_request())

    self.assertEqual(self._parquet_files(self.run_dir), [])
    self.assertEqual(self._perf_counter_parquet_files(self.run_dir), [])
    self.assertEqual(list(epath.Path(self.run_dir).glob('.*')), [])

  @absltest.skipUnless(hasattr(os, 'symlink'), 'Requires symlink support.')
  def testEventsDbCacheVersion_rejectsSymlinkReadAndReplacesWithoutClobbering(
      self,
  ):
    target_path = os.path.join(self.create_tempdir().full_path, 'target.txt')
    epath.Path(target_path).write_text('999')
    version_path = os.path.join(
        self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    )
    os.symlink(target_path, version_path)

    self.assertFalse(
        self.plugin._has_valid_events_db_cache_version(self.run_dir)
    )

    self.plugin._write_events_db_cache_version_file(self.run_dir)

    self.assertEqual(epath.Path(target_path).read_text(), '999')
    self.assertFalse(os.path.islink(version_path))
    self.assertEqual(
        epath.Path(version_path).read_text(),
        str(profile_plugin._EVENTS_DB_CACHE_VERSION),
    )
    self.assertEqual(list(epath.Path(self.run_dir).glob('.*')), [])

  @parameterized.named_parameters(
      ('ParentDirectory', '../escape'),
      ('CurrentDirectoryPrefix', './escape'),
      ('NestedPath', 'sub/escape'),
  )
  def testDataImpl_rejectsUnsafeHostName(self, host_name):
    self.enter_context(
        mock.patch.object(
            profile_plugin,
            '_parse_filename',
            autospec=True,
            spec_set=True,
            return_value=(host_name, 'xplane.pb'),
        )
    )
    with self.assertRaisesRegex(ValueError, 'Invalid host name'):
      self.plugin.data_impl(self._events_db_request())

    self.mock_convert.assert_not_called()
    self.mock_open_hlo_writer.assert_not_called()

  def testDataImpl_rejectsUnsafeLaterHostWithoutModifyingHloMarker(self):
    marker_bytes = json.dumps({
        'version': 1,
        'hosts': ['host0', 'host1'],
        'record_count': 2,
    }).encode('utf-8')
    self._seed_cached_events(
        marker_bytes=marker_bytes, has_hlo_ops_parquet=True
    )

    def parse_with_unsafe_host1(basename: str) -> tuple[str, str]:
      if basename == 'host1.xplane.pb':
        return 'host1/escape', 'xplane.pb'
      return 'host0', 'xplane.pb'

    self.enter_context(
        mock.patch.object(
            profile_plugin,
            '_parse_filename',
            autospec=True,
            spec_set=True,
            side_effect=parse_with_unsafe_host1,
        )
    )
    with self.assertRaisesRegex(ValueError, 'Invalid host name'):
      self.plugin.data_impl(self._events_db_request('use_saved_result=false'))

    self.mock_convert.assert_not_called()
    self.mock_open_hlo_writer.assert_not_called()
    self.assertEqual(
        epath.Path(self._hlo_ops_meta_path()).read_bytes(), marker_bytes
    )

  def testDataImpl_writesHloOpsParquetAndMarkerOnColdCache(self):
    lifecycle: list[tuple[str, ...]] = []

    def open_recording_writer(output_path: str) -> _FakeHloOpsWriter:
      writer = _FakeHloOpsWriter(output_path, record_count=7, events=lifecycle)
      self.opened_hlo_writers.append(writer)
      return writer

    real_replace = os.replace

    tracked_paths = frozenset((
        os.path.abspath(self._hlo_ops_path()),
        os.path.abspath(self._hlo_ops_meta_path()),
    ))

    def recording_replace(src: str, dst: str) -> None:
      if os.path.abspath(dst) in tracked_paths:
        lifecycle.append(('replace', os.path.basename(dst)))
      real_replace(src, dst)

    self.mock_open_hlo_writer.side_effect = open_recording_writer
    self.enter_context(
        mock.patch.object(
            os, 'replace', autospec=True, side_effect=recording_replace
        )
    )

    data, _, _ = self.plugin.data_impl(self._events_db_request())
    run_dir = os.path.abspath(self.run_dir)
    expected_path = os.path.join(run_dir, 'all-hosts.hlo_ops.parquet')

    self.assertLen(self.opened_hlo_writers, 1)
    writer = self.opened_hlo_writers[0]
    self.assertTrue(writer.closed)
    self.assertEqual(
        os.path.dirname(os.path.dirname(os.path.abspath(writer.output_path))),
        run_dir,
    )
    self.assertEqual(
        lifecycle,
        [
            ('finalize', writer.output_path),
            ('close', writer.output_path),
            ('replace', 'all-hosts.hlo_ops.parquet'),
            ('replace', 'all-hosts.hlo_ops.meta.json'),
        ],
    )
    self.assertEqual(
        [
            (convert_call.args[0], convert_call.kwargs)
            for convert_call in self.mock_convert.call_args_list
        ],
        [
            (
                os.path.join(self.run_dir, 'host0.xplane.pb'),
                {
                    'hlo_ops_writer': writer,
                },
            ),
            (
                os.path.join(self.run_dir, 'host1.xplane.pb'),
                {
                    'hlo_ops_writer': writer,
                },
            ),
        ],
    )
    self.mock_append_hlo_ops.assert_not_called()
    self.assertEqual(json.loads(data)['hlo_ops_session_path'], expected_path)
    self.assertEqual(
        epath.Path(self._hlo_ops_path()).read_bytes(), b'hlo-ops-parquet'
    )
    self.assertEqual(
        json.loads(epath.Path(self._hlo_ops_meta_path()).read_text()),
        {'version': 1, 'hosts': ['host0', 'host1'], 'record_count': 7},
    )
    self.assertEmpty(list(epath.Path(self.run_dir).glob('.*')))

  @parameterized.named_parameters(
      ('NonEmpty', 5, True),
      ('Empty', 0, False),
  )
  def testDataImpl_reusesWarmHloOpsCache(
      self, record_count: int, expect_path: bool
  ):
    self.hlo_ops_record_count = record_count
    self.plugin.data_impl(self._events_db_request())
    self.mock_convert.reset_mock()
    self.mock_open_hlo_writer.reset_mock()
    self.mock_append_hlo_ops.reset_mock()

    data, _, _ = self.plugin.data_impl(self._events_db_request())
    payload = json.loads(data)
    expected_path = (
        os.path.join(os.path.abspath(self.run_dir), 'all-hosts.hlo_ops.parquet')
        if expect_path
        else None
    )

    self.mock_convert.assert_not_called()
    self.mock_open_hlo_writer.assert_not_called()
    self.mock_append_hlo_ops.assert_not_called()
    self.assertEqual('hlo_ops_session_path' in payload, expect_path)
    self.assertEqual(payload.get('hlo_ops_session_path'), expected_path)

  @parameterized.named_parameters(
      ('MissingMarker', None, False),
      ('CorruptJson', b'{not-json', False),
      ('InvalidUtf8', b'\xff\xfe', False),
      ('NonDictJson', b'[]', False),
      (
          'WrongVersion',
          b'{"version": 2, "hosts": ["host0", "host1"], "record_count": 0}',
          False,
      ),
      (
          'BoolVersion',
          b'{"version": true, "hosts": ["host0", "host1"], "record_count": 0}',
          False,
      ),
      (
          'WrongHosts',
          b'{"version": 1, "hosts": ["host0"], "record_count": 0}',
          False,
      ),
      (
          'UnsortedHosts',
          b'{"version": 1, "hosts": ["host1", "host0"], "record_count": 0}',
          False,
      ),
      (
          'BoolRecordCount',
          b'{"version": 1, "hosts": ["host0", "host1"], "record_count": true}',
          True,
      ),
      (
          'NegativeRecordCount',
          b'{"version": 1, "hosts": ["host0", "host1"], "record_count": -1}',
          False,
      ),
      (
          'MissingParquetWhenPositive',
          b'{"version": 1, "hosts": ["host0", "host1"], "record_count": 3}',
          False,
      ),
      (
          'StrayParquetWhenZero',
          b'{"version": 1, "hosts": ["host0", "host1"], "record_count": 0}',
          True,
      ),
  )
  def testDataImpl_rebuildsHloOpsWhenMarkerOrFileInvalid(
      self, marker_bytes: bytes | None, has_parquet: bool
  ):
    self._seed_cached_events(
        marker_bytes=marker_bytes, has_hlo_ops_parquet=has_parquet
    )
    self.hlo_ops_record_count = 4

    data, _, _ = self.plugin.data_impl(self._events_db_request())

    self.mock_convert.assert_not_called()
    self.assertEqual(self.mock_open_hlo_writer.call_count, 1)
    self.assertEqual(self.mock_append_hlo_ops.call_count, 2)
    self.assertEqual(
        epath.Path(self._hlo_ops_path()).read_bytes(), b'hlo-ops-parquet'
    )
    self.assertEqual(
        json.loads(epath.Path(self._hlo_ops_meta_path()).read_text()),
        {'version': 1, 'hosts': ['host0', 'host1'], 'record_count': 4},
    )
    self.assertEqual(
        json.loads(data)['hlo_ops_session_path'],
        os.path.join(
            os.path.abspath(self.run_dir), 'all-hosts.hlo_ops.parquet'
        ),
    )

  @absltest.skipUnless(hasattr(os, 'symlink'), 'Requires symlink support.')
  def testDataImpl_rebuildsHloOpsWhenMarkerIsSymlink(self):
    target_path = os.path.join(self.create_tempdir().full_path, 'marker.json')
    original = '{"version": 1, "hosts": ["host0", "host1"], "record_count": 2}'
    epath.Path(target_path).write_text(original)
    self._seed_cached_events(has_hlo_ops_parquet=True)
    os.symlink(target_path, self._hlo_ops_meta_path())
    self.hlo_ops_record_count = 6

    self.plugin.data_impl(self._events_db_request())

    self.assertEqual(self.mock_open_hlo_writer.call_count, 1)
    self.assertEqual(epath.Path(target_path).read_text(), original)
    self.assertFalse(os.path.islink(self._hlo_ops_meta_path()))
    self.assertEqual(
        json.loads(epath.Path(self._hlo_ops_meta_path()).read_text())[
            'record_count'
        ],
        6,
    )
    self.assertEmpty(list(epath.Path(self.run_dir).glob('.*')))

  @absltest.skipUnless(
      hasattr(os, 'symlink') and hasattr(os, 'O_NOFOLLOW'),
      'Requires symlink and O_NOFOLLOW support.',
  )
  def testReadHloOpsMeta_rejectsSymlinkViaONofollow(self):
    target_path = os.path.join(self.create_tempdir().full_path, 'marker.json')
    epath.Path(target_path).write_text(
        '{"version": 1, "hosts": ["host0"], "record_count": 1}'
    )
    link_path = self._hlo_ops_meta_path()
    os.symlink(target_path, link_path)
    self.enter_context(
        mock.patch.object(os.path, 'islink', autospec=True, return_value=False)
    )

    self.assertIsNone(profile_plugin._read_hlo_ops_meta(link_path, ['host0']))

  @absltest.skipUnless(hasattr(os, 'symlink'), 'Requires symlink support.')
  def testDataImpl_rebuildsHloOpsWhenParquetIsSymlink(self):
    target_path = os.path.join(self.create_tempdir().full_path, 'hlo.parquet')
    epath.Path(target_path).write_bytes(b'external')
    marker_bytes = json.dumps({
        'version': 1,
        'hosts': ['host0', 'host1'],
        'record_count': 3,
    }).encode('utf-8')
    self._seed_cached_events(marker_bytes=marker_bytes)
    os.symlink(target_path, self._hlo_ops_path())
    self.hlo_ops_record_count = 8

    self.plugin.data_impl(self._events_db_request())

    self.assertEqual(self.mock_open_hlo_writer.call_count, 1)
    self.assertEqual(epath.Path(target_path).read_bytes(), b'external')
    self.assertFalse(os.path.islink(self._hlo_ops_path()))
    self.assertEqual(
        epath.Path(self._hlo_ops_path()).read_bytes(), b'hlo-ops-parquet'
    )
    self.assertEmpty(list(epath.Path(self.run_dir).glob('.*')))

  @absltest.skipUnless(hasattr(os, 'symlink'), 'Requires symlink support.')
  def testDataImpl_removesBrokenHloOpsParquetSymlinkWhenEmpty(self):
    marker_bytes = json.dumps({
        'version': 1,
        'hosts': ['host0', 'host1'],
        'record_count': 0,
    }).encode('utf-8')
    self._seed_cached_events(marker_bytes=marker_bytes)
    os.symlink(
        os.path.join(self.create_tempdir().full_path, 'missing.parquet'),
        self._hlo_ops_path(),
    )
    self.hlo_ops_record_count = 0

    data, _, _ = self.plugin.data_impl(self._events_db_request())

    self.assertEqual(self.mock_open_hlo_writer.call_count, 1)
    self.assertFalse(os.path.lexists(self._hlo_ops_path()))
    self.assertNotIn('hlo_ops_session_path', json.loads(data))

  def testDataImpl_partialCacheRebuildsUncachedBeforeCached(self):
    self._seed_cached_events(hosts=('host0',))
    call_order: list[tuple[str, ...]] = []

    def open_writer(output_path: str) -> _FakeHloOpsWriter:
      writer = _FakeHloOpsWriter(output_path, record_count=3, events=call_order)
      self.opened_hlo_writers.append(writer)
      return writer

    def record_convert(
        input_path: str,
        events_path: str,
        perf_counters_path: str,
        hlo_ops_writer: _FakeHloOpsWriter | None = None,
    ) -> int:
      del perf_counters_path  # Unused.
      call_order.append(('convert', os.path.basename(input_path)))
      epath.Path(events_path).write_bytes(b'events')
      self.assertIs(hlo_ops_writer, self.opened_hlo_writers[0])
      return 0

    def record_append(
        input_path: epath.PathLike,
        writer: _FakeHloOpsWriter,
        *,
        staging_dir: str | None = None,
    ) -> None:
      del staging_dir  # Unused.
      call_order.append(('append', os.path.basename(str(input_path))))
      self.assertIs(writer, self.opened_hlo_writers[0])

    self.mock_open_hlo_writer.side_effect = open_writer
    self.mock_convert.side_effect = record_convert
    self.mock_append_hlo_ops.side_effect = record_append

    self.plugin.data_impl(self._events_db_request())

    writer = self.opened_hlo_writers[0]
    self.assertEqual(
        call_order,
        [
            ('convert', 'host1.xplane.pb'),
            ('append', 'host0.xplane.pb'),
            ('finalize', writer.output_path),
            ('close', writer.output_path),
        ],
    )

  def testDataImpl_partialCacheWithValidAggregateOmitsHloWriter(self):
    marker_bytes = json.dumps({
        'version': 1,
        'hosts': ['host0', 'host1'],
        'record_count': 2,
    }).encode('utf-8')
    self._seed_cached_events(
        hosts=('host0',), marker_bytes=marker_bytes, has_hlo_ops_parquet=True
    )

    data, _, _ = self.plugin.data_impl(self._events_db_request())

    self.mock_open_hlo_writer.assert_not_called()
    self.mock_append_hlo_ops.assert_not_called()
    self.mock_convert.assert_called_once_with(
        os.path.join(self.run_dir, 'host1.xplane.pb'),
        mock.ANY,
        mock.ANY,
        hlo_ops_writer=None,
    )
    self.assertEqual(
        json.loads(data)['hlo_ops_session_path'],
        os.path.join(
            os.path.abspath(self.run_dir), 'all-hosts.hlo_ops.parquet'
        ),
    )

  def testDataImpl_useSavedResultFalseUnlinksMarkerBeforeRebuildAndRecovers(
      self,
  ):
    self.hlo_ops_record_count = 5
    self.plugin.data_impl(self._events_db_request())
    marker_existed_during_convert: list[bool] = []

    def fail_on_convert(
        input_path: str,
        events_path: str,
        perf_counters_path: str,
        hlo_ops_writer: _FakeHloOpsWriter | None = None,
    ) -> int:
      del input_path, events_path, perf_counters_path, hlo_ops_writer
      marker_existed_during_convert.append(
          os.path.exists(self._hlo_ops_meta_path())
      )
      raise RuntimeError('boom')

    self.mock_convert.side_effect = fail_on_convert
    with self.assertRaisesRegex(ValueError, 'host0.*boom'):
      self.plugin.data_impl(self._events_db_request('use_saved_result=false'))

    self.assertEqual(marker_existed_during_convert, [False])
    self.assertFalse(os.path.exists(self._hlo_ops_meta_path()))
    self.assertEmpty(list(epath.Path(self.run_dir).glob('.*')))
    self.assertTrue(self.opened_hlo_writers[-1].closed)

    self.mock_convert.side_effect = _write_fake_parquet
    self.hlo_ops_record_count = 9
    data, _, _ = self.plugin.data_impl(self._events_db_request())

    self.assertEqual(
        json.loads(epath.Path(self._hlo_ops_meta_path()).read_text())[
            'record_count'
        ],
        9,
    )
    self.assertEqual(
        json.loads(data)['hlo_ops_session_path'],
        os.path.join(
            os.path.abspath(self.run_dir), 'all-hosts.hlo_ops.parquet'
        ),
    )

  def testDataImpl_removesStaleHloOpsFileOnRebuildWhenCountZero(self):
    self.hlo_ops_record_count = 5
    self.plugin.data_impl(self._events_db_request())
    self.assertTrue(os.path.exists(self._hlo_ops_path()))

    self.hlo_ops_record_count = 0
    data, _, _ = self.plugin.data_impl(
        self._events_db_request('use_saved_result=false')
    )

    self.assertFalse(os.path.exists(self._hlo_ops_path()))
    self.assertEqual(
        json.loads(epath.Path(self._hlo_ops_meta_path()).read_text())[
            'record_count'
        ],
        0,
    )
    self.assertNotIn('hlo_ops_session_path', json.loads(data))

  def testDataImpl_raisesValueErrorWhenHloOpsAppendFails(self):
    self._seed_cached_events()
    self.mock_append_hlo_ops.side_effect = RuntimeError('bad hlo')

    with self.assertRaisesRegex(ValueError, 'host0.*bad hlo'):
      self.plugin.data_impl(self._events_db_request())

    self.assertFalse(os.path.exists(self._hlo_ops_meta_path()))
    self.assertEmpty(list(epath.Path(self.run_dir).glob('.*')))
    self.assertTrue(self.opened_hlo_writers[0].closed)

  def testDataImpl_raisesValueErrorWhenHloOpsFinalizeFails(self):
    def open_failing_writer(output_path: str) -> _FakeHloOpsWriter:
      writer = _FakeHloOpsWriter(
          output_path, fail_on_finalize=RuntimeError('disk full')
      )
      self.opened_hlo_writers.append(writer)
      return writer

    self.mock_open_hlo_writer.side_effect = open_failing_writer
    with self.assertRaisesRegex(ValueError, 'disk full'):
      self.plugin.data_impl(self._events_db_request())

    self.assertFalse(os.path.exists(self._hlo_ops_path()))
    self.assertFalse(os.path.exists(self._hlo_ops_meta_path()))
    self.assertEmpty(list(epath.Path(self.run_dir).glob('.*')))
    self.assertTrue(self.opened_hlo_writers[0].closed)

  def testDataImpl_serializesConcurrentColdRequestsForSameOutputDir(self):
    self.hlo_ops_record_count = 5
    first_entered = threading.Event()
    release_first = threading.Event()
    state_lock = threading.Lock()
    active = 0
    max_active = 0
    blocked_first = False

    def convert_with_gate(
        input_path: str,
        events_path: str,
        perf_counters_path: str,
        hlo_ops_writer: _FakeHloOpsWriter | None = None,
    ) -> int:
      nonlocal active, max_active, blocked_first
      with state_lock:
        active += 1
        max_active = max(max_active, active)
        should_block = not blocked_first
        blocked_first = True
      try:
        if should_block:
          first_entered.set()
          if not release_first.wait(timeout=_LOCK_TEST_TIMEOUT_S):
            raise TimeoutError('Timed out waiting to release first conversion')
        return _write_fake_parquet(
            input_path, events_path, perf_counters_path, hlo_ops_writer
        )
      finally:
        with state_lock:
          active -= 1

    self.mock_convert.side_effect = convert_with_gate
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
      first = pool.submit(self.plugin.data_impl, self._events_db_request())
      second = pool.submit(self.plugin.data_impl, self._events_db_request())
      try:
        self.assertTrue(first_entered.wait(timeout=_LOCK_TEST_TIMEOUT_S))
        self._wait_for_events_db_lock_users(2)
        self.assertFalse(first.done())
        self.assertFalse(second.done())
        self.assertEqual(self.mock_open_hlo_writer.call_count, 1)
      finally:
        release_first.set()
      first_data, _, _ = first.result(timeout=_LOCK_TEST_TIMEOUT_S)
      second_data, _, _ = second.result(timeout=_LOCK_TEST_TIMEOUT_S)

    self.assertEqual(max_active, 1)
    self.assertEqual(self.mock_convert.call_count, 2)
    self.assertEqual(self.mock_open_hlo_writer.call_count, 1)
    self.mock_append_hlo_ops.assert_not_called()
    first_payload = json.loads(first_data)
    self.assertEqual(first_payload, json.loads(second_data))
    self.assertEqual(
        first_payload['hlo_ops_session_path'],
        os.path.abspath(self._hlo_ops_path()),
    )
    self.assertEmpty(self.plugin._events_db_locks)

  def testDataImpl_releasesLockOnFailureSoWaiterRebuildsCleanly(self):
    marker_bytes = json.dumps({
        'version': 1,
        'hosts': ['host0', 'host1'],
        'record_count': 2,
    }).encode('utf-8')
    self._seed_cached_events(
        marker_bytes=marker_bytes, has_hlo_ops_parquet=True
    )
    self.hlo_ops_record_count = 9
    first_entered = threading.Event()
    release_first = threading.Event()
    state_lock = threading.Lock()
    call_count = 0

    def convert_then_fail(
        input_path: str,
        events_path: str,
        perf_counters_path: str,
        hlo_ops_writer: _FakeHloOpsWriter | None = None,
    ) -> int:
      nonlocal call_count
      with state_lock:
        call_count += 1
        call_index = call_count
      if call_index == 1:
        first_entered.set()
        if not release_first.wait(timeout=_LOCK_TEST_TIMEOUT_S):
          raise TimeoutError('Timed out waiting to release first conversion')
      elif call_index == 2:
        raise RuntimeError('boom')
      return _write_fake_parquet(
          input_path, events_path, perf_counters_path, hlo_ops_writer
      )

    self.mock_convert.side_effect = convert_then_fail
    waiter_entry_present: list[bool] = []

    def record_entry_present(
        input_path: epath.PathLike,
        writer: _FakeHloOpsWriter,
        *,
        staging_dir: str | None = None,
    ) -> None:
      del input_path, writer, staging_dir  # Unused.
      with self.plugin._events_db_locks_guard:
        waiter_entry_present.append(bool(self.plugin._events_db_locks))

    self.mock_append_hlo_ops.side_effect = record_entry_present
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
      first = pool.submit(
          self.plugin.data_impl,
          self._events_db_request('use_saved_result=false'),
      )
      second = None
      try:
        self.assertTrue(first_entered.wait(timeout=_LOCK_TEST_TIMEOUT_S))
        second = pool.submit(
            self.plugin.data_impl,
            self._events_db_request('use_saved_result=true'),
        )
        self._wait_for_events_db_lock_users(2)
        self.assertFalse(os.path.exists(self._hlo_ops_meta_path()))
      finally:
        release_first.set()
      with self.assertRaisesRegex(ValueError, 'boom'):
        first.result(timeout=_LOCK_TEST_TIMEOUT_S)
      self.assertIsNotNone(second)
      second_data, _, _ = second.result(timeout=_LOCK_TEST_TIMEOUT_S)

    self.assertEqual(
        json.loads(second_data)['hlo_ops_session_path'],
        os.path.abspath(self._hlo_ops_path()),
    )
    self.assertEqual(
        json.loads(epath.Path(self._hlo_ops_meta_path()).read_text())[
            'record_count'
        ],
        9,
    )
    # The failed caller's exit must keep the waiter's entry registered.
    self.assertEqual(waiter_entry_present, [True, True])
    self.assertEmpty(self.plugin._events_db_locks)

  def testDataImpl_allowsConcurrentRequestsForDifferentOutputDirs(self):
    plugin_logdir = plugin_asset_util.PluginDirectory(
        self.logdir, profile_plugin.ProfilePlugin.plugin_name
    )
    other_run_dir = os.path.join(plugin_logdir, 'other_run')
    os.makedirs(other_run_dir, exist_ok=True)
    epath.Path(other_run_dir, 'host0.xplane.pb').write_bytes(b'xplane-bytes')

    entered_both = threading.Barrier(2, timeout=_LOCK_TEST_TIMEOUT_S)
    seen_runs: set[str] = set()
    seen_lock = threading.Lock()

    def convert_with_barrier(
        input_path: str,
        events_path: str,
        perf_counters_path: str,
        hlo_ops_writer: _FakeHloOpsWriter | None = None,
    ) -> int:
      run_dir = os.path.dirname(input_path)
      with seen_lock:
        should_wait = run_dir not in seen_runs
        seen_runs.add(run_dir)
      if should_wait:
        entered_both.wait()
      return _write_fake_parquet(
          input_path, events_path, perf_counters_path, hlo_ops_writer
      )

    self.mock_convert.side_effect = convert_with_barrier
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
      first = pool.submit(self.plugin.data_impl, self._events_db_request())
      second = pool.submit(
          self.plugin.data_impl,
          self._make_request('/data', 'run=other_run&tag=events_db'),
      )
      first.result()
      second.result()

    self.assertEqual(seen_runs, {self.run_dir, other_run_dir})
    self.assertEmpty(self.plugin._events_db_locks)

  def testEventsDbDirLock_sharesEntryAcrossSymlinkAliases(self):
    alias_dir = os.path.join(self.create_tempdir().full_path, 'alias')
    os.symlink(self.run_dir, alias_dir)

    with self.plugin._events_db_dir_lock(alias_dir):
      with self.plugin._events_db_locks_guard:
        keys = list(self.plugin._events_db_locks)

    self.assertEqual(keys, [os.path.normcase(os.path.realpath(self.run_dir))])
    self.assertEmpty(self.plugin._events_db_locks)


class ConvertXSpaceToParquetTest(absltest.TestCase):

  def test_converts_both_tables_with_zstd_level_3(self):
    events_db_api = profile_plugin.pywrap_events_db_c_api
    mock_xspace_to_parquet_tables = self.enter_context(
        mock.patch.object(
            events_db_api,
            'xspace_to_parquet_tables',
            autospec=True,
            spec_set=True,
            return_value=(10, 4),
        )
    )

    perf_count = profile_plugin._convert_xspace_to_parquet(
        'host0.xplane.pb',
        'host0.events.parquet',
        'host0.perf_counters.parquet',
    )

    self.assertEqual(perf_count, 4)
    mock_xspace_to_parquet_tables.assert_called_once_with(
        input_path='host0.xplane.pb',
        tables=(
            events_db_api.TableExport(
                table_name=events_db_api.EVENTS_TABLE,
                output_path='host0.events.parquet',
            ),
            events_db_api.TableExport(
                table_name=events_db_api.PERF_COUNTERS_TABLE,
                output_path='host0.perf_counters.parquet',
                skip_if_empty=True,
            ),
        ),
        options=events_db_api.ParquetExportOptions(
            compression_type=events_db_api.ArrowCompressionType.ZSTD,
            compression_level=3,
        ),
        hlo_ops_writer=None,
    )

  def test_forwards_hlo_ops_writer_when_provided(self):
    events_db_api = profile_plugin.pywrap_events_db_c_api
    mock_xspace_to_parquet_tables = self.enter_context(
        mock.patch.object(
            events_db_api,
            'xspace_to_parquet_tables',
            autospec=True,
            spec_set=True,
            return_value=(10, 4),
        )
    )
    writer = mock.create_autospec(
        events_db_api.HloOpsParquetWriter, instance=True, spec_set=True
    )

    perf_count = profile_plugin._convert_xspace_to_parquet(
        'host0.xplane.pb',
        'host0.events.parquet',
        'host0.perf_counters.parquet',
        hlo_ops_writer=writer,
    )

    self.assertEqual(perf_count, 4)
    mock_xspace_to_parquet_tables.assert_called_once_with(
        input_path='host0.xplane.pb',
        tables=(
            events_db_api.TableExport(
                table_name=events_db_api.EVENTS_TABLE,
                output_path='host0.events.parquet',
            ),
            events_db_api.TableExport(
                table_name=events_db_api.PERF_COUNTERS_TABLE,
                output_path='host0.perf_counters.parquet',
                skip_if_empty=True,
            ),
        ),
        options=events_db_api.ParquetExportOptions(
            compression_type=events_db_api.ArrowCompressionType.ZSTD,
            compression_level=3,
        ),
        hlo_ops_writer=writer,
    )

  def test_open_hlo_ops_writer_uses_zstd_level_3_and_skip_if_empty(self):
    events_db_api = profile_plugin.pywrap_events_db_c_api
    mock_writer_cls = self.enter_context(
        mock.patch.object(
            events_db_api, 'HloOpsParquetWriter', autospec=True, spec_set=True
        )
    )

    writer = profile_plugin._open_hlo_ops_writer('all-hosts.hlo_ops.parquet')

    self.assertIs(writer, mock_writer_cls.return_value)
    mock_writer_cls.assert_called_once_with(
        output_path='all-hosts.hlo_ops.parquet',
        skip_if_empty=True,
        options=events_db_api.ParquetExportOptions(
            compression_type=events_db_api.ArrowCompressionType.ZSTD,
            compression_level=3,
        ),
    )

  def test_append_hlo_ops_to_writer_passes_gcs_path_directly(self):
    events_db_api = profile_plugin.pywrap_events_db_c_api
    mock_xspace_to_parquet_tables = self.enter_context(
        mock.patch.object(
            events_db_api,
            'xspace_to_parquet_tables',
            autospec=True,
            spec_set=True,
            return_value=(),
        )
    )
    writer = mock.create_autospec(
        events_db_api.HloOpsParquetWriter, instance=True, spec_set=True
    )

    profile_plugin._append_hlo_ops_to_writer(
        'gs://bucket/run1/host0.xplane.pb', writer
    )

    mock_xspace_to_parquet_tables.assert_called_once_with(
        input_path='gs://bucket/run1/host0.xplane.pb',
        tables=(),
        hlo_ops_writer=writer,
    )

  def test_append_hlo_ops_to_writer_stages_non_gcs_remote_path(self):
    events_db_api = profile_plugin.pywrap_events_db_c_api
    staging_dir = self.create_tempdir().full_path
    remote_path = mock.create_autospec(epath.Path, instance=True)
    remote_path.__str__.return_value = 's3://bucket/run1/host0.xplane.pb'
    remote_path.open.return_value = io.BytesIO(b'remote-xplane')
    writer = mock.create_autospec(
        events_db_api.HloOpsParquetWriter, instance=True, spec_set=True
    )
    observed: list[tuple[str, bytes]] = []

    def capture_staged(*, input_path, tables, hlo_ops_writer):
      self.assertEqual(tables, ())
      self.assertIs(hlo_ops_writer, writer)
      observed.append((str(input_path), epath.Path(input_path).read_bytes()))
      return ()

    self.enter_context(
        mock.patch.object(
            events_db_api,
            'xspace_to_parquet_tables',
            autospec=True,
            spec_set=True,
            side_effect=capture_staged,
        )
    )

    profile_plugin._append_hlo_ops_to_writer(
        remote_path, writer, staging_dir=staging_dir
    )

    self.assertLen(observed, 1)
    staged_path, staged_bytes = observed[0]
    self.assertEqual(
        os.path.commonpath([staging_dir, staged_path]), staging_dir
    )
    self.assertEqual(staged_bytes, b'remote-xplane')
    self.assertEmpty(list(epath.Path(staging_dir).iterdir()))


class IsDemoRunDirTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('demo_run', '/repo/demo/plugins/profile/run', True),
      ('relative_demo_run', 'demo/plugins/profile/run', True),
      ('regular_run', '/logs/plugins/profile/run', False),
      ('similar_dir_name', '/repo/my_demo/plugins/profile/run', False),
  )
  def test_is_demo_run_dir(self, run_dir, expected):
    self.assertEqual(profile_plugin._is_demo_run_dir(run_dir), expected)


@absltest.skipUnless(hasattr(os, 'getuid'), 'Requires user IDs.')
class UserTempDirTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_root = self.create_tempdir().full_path
    self.enter_context(
        mock.patch.object(
            tempfile,
            'gettempdir',
            autospec=True,
            spec_set=True,
            return_value=self.temp_root,
        )
    )
    self.user_temp_dir = os.path.join(self.temp_root, f'xprof_{os.getuid()}')

  def test_restricts_existing_directory_to_owner(self):
    os.mkdir(self.user_temp_dir)
    os.chmod(self.user_temp_dir, 0o755)

    path = profile_plugin._user_temp_dir()

    self.assertEqual(
        (os.fspath(path), stat.S_IMODE(os.lstat(path).st_mode)),
        (self.user_temp_dir, 0o700),
    )

  def test_raises_when_path_is_symlink(self):
    target_dir = os.path.join(self.temp_root, 'target')
    os.mkdir(target_dir)
    os.symlink(target_dir, self.user_temp_dir)

    with self.assertRaisesRegex(OSError, 'Unsafe XProf temp directory'):
      profile_plugin._user_temp_dir()

  @parameterized.named_parameters(
      ('group_writable', 0o770),
      ('world_writable', 0o707),
  )
  def test_raises_when_directory_is_writable_by_others(self, mode):
    os.mkdir(self.user_temp_dir)
    os.chmod(self.user_temp_dir, mode)

    with self.assertRaisesRegex(OSError, 'Unsafe XProf temp directory'):
      profile_plugin._user_temp_dir()

  def test_tools_cache_skips_caching_when_temp_dir_is_unsafe(self):
    os.mkdir(self.user_temp_dir)
    os.chmod(self.user_temp_dir, 0o775)
    run_dir = epath.Path(self.temp_root, 'demo', 'plugins', 'profile', 'run')
    cache = profile_plugin.ToolsCache(
        run_dir, profile_io.get_file_system(str(run_dir))
    )

    cache.save(['overview_page'])

    self.assertIsNone(cache.load())


class ProfilePluginTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._temp_dir = None
    self.logdir = self.get_temp_dir()
    self.multiplexer = plugin_event_multiplexer.EventMultiplexer()
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.plugin = utils.create_profile_plugin(self.logdir, self.multiplexer)

  def get_temp_dir(self):
    """Return a temporary directory for tests to use."""
    if not self._temp_dir:
      # If the test runner sets TEST_UNDECLARED_OUTPUTS_DIR, keep the
      # temporary directory there so that it is saved as a test output.
      if os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR'):
        temp_dir = tempfile.mkdtemp(
            dir=os.environ['TEST_UNDECLARED_OUTPUTS_DIR']
        )
      else:
        frame = inspect.stack()[-1]
        filename = frame.filename
        base_filename = os.path.basename(filename)
        temp_dir_prefix = os.path.join(
            tempfile.gettempdir(), base_filename.removesuffix('.py')
        )
        temp_dir = tempfile.mkdtemp(prefix=temp_dir_prefix)

      def delete_temp_dir(dirname=temp_dir):
        try:
          shutil.rmtree(dirname)
        except OSError as e:
          logging.error('Error removing %s: %s', dirname, e)

      atexit.register(delete_temp_dir)

      self._temp_dir = temp_dir

    return self._temp_dir

  def _set_up_side_effect(self):  # pylint: disable=g-unreachable-test-method
    # Fail if we call PluginDirectory with a non-normalized logdir path, since
    # that won't work on GCS, as a regression test for b/235606632.
    original_plugin_directory = plugin_asset_util.PluginDirectory
    plugin_directory_patcher = mock.patch.object(
        plugin_asset_util, 'PluginDirectory'
    )
    mock_plugin_directory = plugin_directory_patcher.start()
    self.addCleanup(plugin_directory_patcher.stop)

    def plugin_directory_spy(logdir, plugin_name):
      if os.path.normpath(logdir) != logdir:
        self.fail(
            'PluginDirectory called with a non-normalized logdir path: %r'
            % logdir
        )
      return original_plugin_directory(logdir, plugin_name)

    mock_plugin_directory.side_effect = plugin_directory_spy

  def testRuns_logdirWithoutEventFile(self):
    generate_testdata(self.logdir)
    self.multiplexer.Reload()
    all_runs = list(self.plugin.generate_runs())
    self.assertSetEqual(frozenset(all_runs), frozenset(RUN_TO_HOSTS.keys()))

    self.assertEmpty(list(self.plugin.run_tools_imp('bar')))
    self.assertEmpty(list(self.plugin.run_tools_imp('empty')))

  def testRuns_logdirWithEventFIle(self):
    write_empty_event_file(self.logdir)
    generate_testdata(self.logdir)
    self.multiplexer.Reload()
    all_runs = self.plugin.generate_runs()
    self.assertSetEqual(frozenset(all_runs), frozenset(RUN_TO_HOSTS.keys()))

  def testRuns_withSubdirectories(self):
    subdir_a = os.path.join(self.logdir, 'a')
    subdir_b = os.path.join(self.logdir, 'b')
    subdir_b_c = os.path.join(subdir_b, 'c')
    generate_testdata(self.logdir)
    generate_testdata(subdir_a)
    generate_testdata(subdir_b)
    generate_testdata(subdir_b_c)
    write_empty_event_file(self.logdir)
    write_empty_event_file(subdir_a)
    # Skip writing an event file for subdir_b, so that we can test that it is
    # included in the runs regardless of tfevents file presence.
    write_empty_event_file(subdir_b_c)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    all_runs = list(self.plugin.generate_runs())
    # Expect runs for the logdir root, 'a', and 'b/c' but not for 'b'
    # because it doesn't contain a tfevents file.
    expected = set(RUN_TO_TOOLS.keys())
    expected.update(set('a/' + run for run in RUN_TO_TOOLS.keys()))
    expected.update(set('b/' + run for run in RUN_TO_TOOLS.keys()))
    expected.update(set('b/c/' + run for run in RUN_TO_TOOLS.keys()))
    self.assertSetEqual(frozenset(all_runs), expected)

  def testRuns_withoutEvents(self):
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    all_runs = list(self.plugin.generate_runs())
    expected = set(RUN_TO_TOOLS.keys())
    self.assertSetEqual(frozenset(all_runs), expected)

  def testRuns_withNestedRuns(self):
    subdir_date = os.path.join(self.logdir, '2024-12-19')
    subdir_train = os.path.join(subdir_date, 'train')
    subdir_validation = os.path.join(subdir_date, 'validation')
    # Write the plugin directory for the subdir_date directory.
    generate_testdata(subdir_date)
    # Write events files for the subdir_train and subdir_validation directories.
    write_empty_event_file(subdir_train)
    write_empty_event_file(subdir_validation)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    all_runs = list(self.plugin.generate_runs())
    # Expect runs for the subdir_date because it contains the plugin directory
    # and is the parent directory of the subdir_train and subdir_validation
    # directories.
    expected = set(set('2024-12-19/' + run for run in RUN_TO_TOOLS.keys()))
    self.assertSetEqual(frozenset(all_runs), expected)

  def testHosts(self):
    generate_testdata(self.logdir)
    subdir_a = os.path.join(self.logdir, 'a')
    generate_testdata(subdir_a)
    write_empty_event_file(subdir_a)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    expected_hosts_abc = [{'hostname': 'host1'}, {'hostname': 'host2'}]
    expected_all_hosts_only = [{'hostname': 'ALL_HOSTS'}]
    hosts_q = self.plugin.host_impl('qux', 'framework_op_stats')
    self.assertEmpty(hosts_q)
    hosts_abc_tf_stats = self.plugin.host_impl('abc', 'framework_op_stats')
    self.assertListEqual(
        expected_all_hosts_only + expected_hosts_abc, hosts_abc_tf_stats
    )
    # TraceViewer and MemoryProfile does not support all hosts.
    hosts_abc_trace_viewer = self.plugin.host_impl('abc', 'trace_viewer')
    self.assertListEqual(expected_hosts_abc, hosts_abc_trace_viewer)
    hosts_abc_memory_profile = self.plugin.host_impl('abc', 'memory_profile')
    self.assertListEqual(expected_hosts_abc, hosts_abc_memory_profile)
    # OverviewPage supports all hosts only.
    hosts_abc_overview_page = self.plugin.host_impl('abc', 'overview_page')
    self.assertListEqual(expected_all_hosts_only, hosts_abc_overview_page)
    # PodViewer supports all hosts only.
    hosts_abc_pod_viewer = self.plugin.host_impl('abc', 'pod_viewer')
    self.assertListEqual(expected_all_hosts_only, hosts_abc_pod_viewer)

  def testParseFilename_Riegeli(self):
    # Test standard .pb file
    host, tool = profile_plugin._parse_filename('host0.xplane.pb')
    self.assertEqual(host, 'host0')
    self.assertEqual(tool, 'xplane')

    # Test new .riegeli file
    host, tool = profile_plugin._parse_filename('host1.xplane.riegeli')
    self.assertEqual(host, 'host1')
    self.assertEqual(tool, 'xplane')

    # Test file without host
    host, tool = profile_plugin._parse_filename('xplane.pb')
    self.assertIsNone(host)
    self.assertEqual(tool, 'xplane')

  def testData(self):
    generate_testdata(self.logdir)
    subdir_a = os.path.join(self.logdir, 'a')
    generate_testdata(subdir_a)
    write_empty_event_file(subdir_a)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()

    # Invalid tool/run/host.
    data, _, _ = self.plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='foo', tool='invalid_tool', host='host0'
            )
        )
    )
    self.assertIsNone(data)
    data, _, _ = self.plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='foo', tool='memory_viewer', host='host0'
            )
        )
    )
    self.assertIsNone(data)
    with self.assertRaises(FileNotFoundError):
      self.plugin.data_impl(
          utils.make_data_request(
              utils.DataRequestOptions(
                  run='foo', tool='trace_viewer', host='invalid_host'
              )
          )
      )
    data, _, _ = self.plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='bar', tool='unsupported', host='host1'
            )
        )
    )
    self.assertIsNone(data)
    with self.assertRaises(FileNotFoundError):
      self.plugin.data_impl(
          utils.make_data_request(
              utils.DataRequestOptions(
                  run='bar', tool='trace_viewer', host='host0'
              )
          )
      )
    with self.assertRaises(FileNotFoundError):
      self.plugin.data_impl(
          utils.make_data_request(
              utils.DataRequestOptions(
                  run='qux', tool='trace_viewer', host='host'
              )
          )
      )
    with self.assertRaises(FileNotFoundError):
      self.plugin.data_impl(
          utils.make_data_request(
              utils.DataRequestOptions(
                  run='empty', tool='trace_viewer', host=''
              )
          )
      )
    with self.assertRaises(FileNotFoundError):
      self.plugin.data_impl(
          utils.make_data_request(
              utils.DataRequestOptions(
                  run='a/foo', tool='trace_viewer', host='invalid_host'
              )
          )
      )

  def testDataNamesOnly_HappyPath(self):
    data, content_type, _ = self.plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                tool='perf_counters', names_only='1', device_type='v7x'
            )
        )
    )
    self.assertEqual(content_type, 'application/json')
    names = json.loads(data)
    self.assertIsInstance(names, list)
    self.assertNotEmpty(names)
    self.assertIn('name', names[0])
    self.assertIn('val', names[0])

  def testDataNamesOnly_MissingDeviceType(self):
    with self.assertRaisesRegex(ValueError, 'device_type is required'):
      self.plugin.data_impl(
          utils.make_data_request(
              utils.DataRequestOptions(tool='perf_counters', names_only='1')
          )
      )

  def testDataNamesOnly_FileNotFoundFallback(self):
    with mock.patch.object(
        profile_plugin.counter_extractor, 'get_all_counters'
    ) as mock_get_counters:
      mock_get_counters.side_effect = FileNotFoundError(
          'Simulated missing file'
      )
      data, content_type, _ = self.plugin.data_impl(
          utils.make_data_request(
              utils.DataRequestOptions(
                  tool='perf_counters', names_only='1', device_type='v7x'
              )
          )
      )
      self.assertEqual(content_type, 'application/json')
      names = json.loads(data)
      self.assertEqual(names, [])

  def test_run_dir_returns_none_when_run_missing_or_empty(self):
    session_path = os.path.join(self.logdir, 'session_run')
    os.mkdir(session_path)
    with open(os.path.join(session_path, 'host.xplane.pb'), 'w') as f:
      f.write('dummy xplane data')
    session_request = utils.make_data_request(
        utils.DataRequestOptions(session_path=session_path)
    )

    self.assertIsNone(self.plugin._run_dir(None))
    self.assertIsNone(self.plugin._run_dir(''))
    self.assertIsNone(self.plugin._run_dir(None, session_request))
    self.assertIsNone(self.plugin._run_dir('', session_request))

  def test_routes_return_400_when_run_missing(self):
    run_tools_client = werkzeug_test.Client(
        self.plugin.run_tools_route, wrappers.Response
    )
    hosts_client = werkzeug_test.Client(
        self.plugin.hosts_route, wrappers.Response
    )
    module_list_client = werkzeug_test.Client(
        self.plugin.hlo_module_list_route, wrappers.Response
    )
    data_client = werkzeug_test.Client(
        self.plugin.data_route, wrappers.Response
    )
    data_csv_client = werkzeug_test.Client(
        self.plugin.data_csv_route, wrappers.Response
    )

    for client, query in (
        (run_tools_client, ''),
        (run_tools_client, '?run='),
        (hosts_client, '?tag=trace_viewer'),
        (hosts_client, '?run=&tag=trace_viewer'),
        (module_list_client, ''),
        (module_list_client, '?run='),
        (data_client, '?tag=overview_page'),
        (data_client, '?run=&tag=overview_page'),
        (data_csv_client, '?tag=overview_page'),
        (data_csv_client, '?run=&tag=overview_page'),
    ):
      with self.subTest(client=client.application.__name__, query=query):
        response = client.get(query)
        self.assertEqual(response.status_code, 400)
        self.assertIn(b'Missing "run" parameter', _get_response_data(response))

  def test_data_route_allows_perf_counters_names_only_without_run(self):
    data_client = werkzeug_test.Client(
        self.plugin.data_route, wrappers.Response
    )
    response = data_client.get(
        '?tag=perf_counters&names_only=1&device_type=v7x'
    )
    self.assertEqual(response.status_code, 200)
    names = json.loads(_get_response_data(response))
    self.assertIsInstance(names, list)
    self.assertNotEmpty(names)

  def testDataWithCache(self):
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    run_dir = os.path.join(
        plugin_asset_util.PluginDirectory(
            self.logdir, profile_plugin.ProfilePlugin.plugin_name
        ),
        'baz',
    )
    cache_version_file_path = os.path.join(
        run_dir, profile_plugin.CACHE_VERSION_FILE
    )

    # Check if the cache_version.txt file doesn't exist.
    self.assertFalse(os.path.exists(cache_version_file_path))

    # Check if first run generates a cache file.
    _, _, _ = self.plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='baz', tool='overview_page', host='host2'
            )
        )
    )
    self.assertTrue(os.path.exists(cache_version_file_path))
    with open(cache_version_file_path, 'r') as f:
      self.assertEqual(f.read(), version.__version__)
    cache_file_first_run_timestamp = os.path.getmtime(cache_version_file_path)

    # Check if the second run generates a cache file.
    _, _, _ = self.plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='baz', tool='overview_page', host='host2'
            )
        )
    )
    self.assertTrue(os.path.exists(cache_version_file_path))
    with open(cache_version_file_path, 'r') as f:
      self.assertEqual(f.read(), version.__version__)
    self.assertEqual(
        cache_file_first_run_timestamp,
        os.path.getmtime(cache_version_file_path),
    )

    # Check if the use_saved_result=False generates a cache file.
    _, _, _ = self.plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='baz',
                tool='overview_page',
                host='host2',
                use_saved_result='False',
            )
        )
    )
    self.assertTrue(os.path.exists(cache_version_file_path))
    with open(cache_version_file_path, 'r') as f:
      self.assertEqual(f.read(), version.__version__)
    self.assertLess(
        cache_file_first_run_timestamp,
        os.path.getmtime(cache_version_file_path),
    )

    # Overwrite the cache_version.txt file with an old version.
    with open(cache_version_file_path, 'w') as f:
      f.write('1.0.0')
    _, _, _ = self.plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='baz', tool='overview_page', host='host2'
            )
        )
    )
    self.assertTrue(os.path.exists(cache_version_file_path))
    with open(cache_version_file_path, 'r') as f:
      self.assertEqual(f.read(), version.__version__)

  def testGenerateCacheConcurrentDataRequestDoesNotWipeCache(self):
    """Verifies /data during trace_viewer@ does not trigger ClearCacheFiles."""
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').write_bytes(b'')
    version_path = os.path.join(session_path, profile_plugin.CACHE_VERSION_FILE)

    trace_viewer_started = threading.Event()
    allow_trace_viewer_finish = threading.Event()
    trace_viewer_released = False
    data_call_use_saved_result: list[bool] = []
    real_convert = convert.xspace_to_tool_data

    def hooked_xspace_to_tool_data(asset_paths, tool, params):
      nonlocal trace_viewer_released
      if tool == 'trace_viewer@':
        trace_viewer_started.set()
        trace_viewer_released = allow_trace_viewer_finish.wait(
            timeout=_LOCK_TEST_TIMEOUT_S
        )
      if 'use_saved_result' in params:
        data_call_use_saved_result.append(bool(params['use_saved_result']))
      return real_convert(asset_paths, tool, params)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
      plugin = utils.create_profile_plugin(
          self.logdir,
          self.multiplexer,
          xspace_to_tool_data_fn=hooked_xspace_to_tool_data,
          cache_generation_executor=pool,
      )
      run_name = os.path.basename(session_path)
      try:
        post_req = wrappers.Request.from_values(
            method='POST', query_string=f'session_path={session_path}'
        )
        # Keep `run_tools_imp` unmocked so real C++ `xspace_to_tool_names`
        # runs (writing `NO_MODULE.hlo_proto.pb` into `session_path`) and
        # verifies clean sessions still pre-write `cache_version.txt`.
        resp = plugin._generate_cache_impl(post_req)
        self.assertEqual(resp.status_code, 202)
        version_exists_after_202 = os.path.exists(version_path)
        self.assertNotEmpty(
            list(epath.Path(session_path).glob('*.hlo_proto.pb')),
            'Expected unmocked run_tools_imp to write HLO proto marker.',
        )

        # Wait until overview_page finished writing OpStats and trace_viewer@
        # is in flight.
        self.assertTrue(
            trace_viewer_started.wait(timeout=_LOCK_TEST_TIMEOUT_S),
            'Timed out waiting for trace_viewer@ to start',
        )
        op_stats_before = list(epath.Path(session_path).glob('*op_stats*.pb'))
        self.assertNotEmpty(
            op_stats_before,
            'Expected overview_page cache generation to create OpStats file.',
        )
        op_stats_inodes_before = {
            p.name: (os.stat(p).st_ino, os.stat(p).st_mtime_ns)
            for p in op_stats_before
        }

        # Simulate a concurrent /data request arriving while trace_viewer@ is
        # still running.
        data_req = wrappers.Request.from_values(
            method='GET',
            query_string=(
                f'run={run_name}&tag=overview_page'
                f'&session_path={session_path}'
            ),
        )
        plugin.data_impl(data_req)
      finally:
        allow_trace_viewer_finish.set()

      pool.shutdown(wait=True)

      self.assertTrue(
          trace_viewer_released,
          'Timed out waiting to release trace_viewer@',
      )
      self.assertTrue(
          version_exists_after_202,
          'cache_version.txt must exist before POST /generate_cache returns'
          ' 202 so concurrent /data calls do not trigger ClearCacheFiles().',
      )
      self.assertEqual(
          data_call_use_saved_result,
          [True],
          'Concurrent /data call must keep use_saved_result=True instead of'
          ' triggering ClearCacheFiles().',
      )
      op_stats_after = {
          p.name: (os.stat(p).st_ino, os.stat(p).st_mtime_ns)
          for p in epath.Path(session_path).glob('*op_stats*.pb')
      }
      self.assertEqual(
          op_stats_after,
          op_stats_inodes_before,
          'Existing OpStats cache file was wiped and recreated by'
          ' ClearCacheFiles().',
      )

  def testWriteCacheVersionFileDoesNotFollowSymlink(self):
    run_dir = self.create_tempdir().full_path
    victim_dir = self.create_tempdir().full_path
    victim_path = os.path.join(victim_dir, 'victim.txt')
    epath.Path(victim_path).write_text('keep-me')
    version_path = os.path.join(run_dir, profile_plugin.CACHE_VERSION_FILE)
    os.symlink(victim_path, version_path)

    plugin = utils.create_profile_plugin(self.logdir, self.multiplexer)
    plugin._write_cache_version_file(run_dir)

    self.assertEqual(epath.Path(victim_path).read_text(), 'keep-me')
    self.assertFalse(os.path.islink(version_path))
    self.assertEqual(epath.Path(version_path).read_text(), version.__version__)

  def testHasValidCacheVersionRefusesSymlink(self):
    run_dir = self.create_tempdir().full_path
    external_dir = self.create_tempdir().full_path
    external_path = os.path.join(external_dir, 'fake_version.txt')
    epath.Path(external_path).write_text('999.0.0')
    version_path = os.path.join(run_dir, profile_plugin.CACHE_VERSION_FILE)
    os.symlink(external_path, version_path)

    plugin = utils.create_profile_plugin(self.logdir, self.multiplexer)
    self.assertFalse(plugin._has_valid_cache_version(run_dir))

  def _make_in_memory_epath(self, storage: dict[str, str]):
    """Returns an autospecced `epath` module backed by `storage`."""

    class _FakePath:

      def __init__(self, path_str: str):
        self._path_str = path_str

      def open(self, mode: str):
        if mode == 'w':
          buf = io.StringIO()
          orig_close = buf.close

          def _close():
            storage[self._path_str] = buf.getvalue()
            orig_close()

          buf.close = _close
          return buf
        if self._path_str not in storage:
          raise FileNotFoundError(self._path_str)
        return io.StringIO(storage[self._path_str])

    fake_epath = mock.create_autospec(epath, spec_set=True)
    fake_epath.Path.side_effect = _FakePath
    return fake_epath, _FakePath

  def testWriteAndReadCacheVersionFileRemoteEpath(self):
    storage: dict[str, str] = {}
    fake_epath, _ = self._make_in_memory_epath(storage)
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, epath_module=fake_epath
    )
    remote_dir = 'gs://bucket/session'
    self.assertFalse(plugin._has_valid_cache_version(remote_dir))
    plugin._write_cache_version_file(remote_dir)
    self.assertEqual(
        storage[f'{remote_dir}/{profile_plugin.CACHE_VERSION_FILE}'],
        version.__version__,
    )
    self.assertTrue(plugin._has_valid_cache_version(remote_dir))

  def testWriteAndReadCacheVersionFileLocalPathWithCustomEpath(self):
    storage: dict[str, str] = {}
    fake_epath, _ = self._make_in_memory_epath(storage)
    local_dir = self.create_tempdir().full_path
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, epath_module=fake_epath
    )
    expected_key = os.path.join(local_dir, profile_plugin.CACHE_VERSION_FILE)
    self.assertFalse(plugin._has_valid_cache_version(local_dir))
    plugin._write_cache_version_file(local_dir)
    self.assertFalse(os.path.exists(expected_key))
    self.assertEqual(storage[expected_key], version.__version__)
    self.assertTrue(plugin._has_valid_cache_version(local_dir))

  def testWriteAndReadCacheVersionFileRemotePathWithDefaultEpath(self):
    storage: dict[str, str] = {}
    _, fake_path_cls = self._make_in_memory_epath(storage)
    plugin = utils.create_profile_plugin(self.logdir, self.multiplexer)
    remote_dir = 'gs://bucket/session'
    with mock.patch.object(
        epath, 'Path', side_effect=fake_path_cls, autospec=True
    ):
      self.assertFalse(plugin._has_valid_cache_version(remote_dir))
      plugin._write_cache_version_file(remote_dir)
      self.assertEqual(
          storage[f'{remote_dir}/{profile_plugin.CACHE_VERSION_FILE}'],
          version.__version__,
      )
      self.assertTrue(plugin._has_valid_cache_version(remote_dir))

  def testHasValidCacheVersionHandlesRemoteNonOsError(self):
    fake_epath = mock.create_autospec(epath, spec_set=True)
    fake_epath.Path.side_effect = RuntimeError('remote backend failure')
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, epath_module=fake_epath
    )
    self.assertFalse(plugin._has_valid_cache_version('gs://bucket/session'))

  @mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
  def testDataImplTraceViewerOptions(self, mock_xspace_to_tool_data):
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    # Mock the return value to avoid errors during the call
    mock_xspace_to_tool_data.return_value = ('mocked_data', 'application/json')
    # Create a plugin instance with the mocked dependency injected.
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )
    run_dir = os.path.join(
        plugin_asset_util.PluginDirectory(
            self.logdir, profile_plugin.ProfilePlugin.plugin_name
        ),
        'foo',
    )
    expected_asset_path = os.path.join(
        run_dir,
        profile_plugin.make_filename('host1', 'trace_viewer@'),
    )
    expected_params = {
        'graph_viewer_options': {
            'node_name': None,
            'module_name': None,
            'program_id': None,
            'graph_width': 3,
            'show_metadata': 0,
            'merge_fusion': 0,
            'format': None,
            'type': None,
        },
        'tqx': None,
        'perfetto': False,
        'host': 'host1',
        'module_name': None,
        'program_id': None,
        'use_saved_result': False,
        'memory_space': '0',
        'trace_viewer_options': {
            'resolution': '10000',
            'full_dma': True,
            'start_time_ms': '100',
            'end_time_ms': '200',
            'search_metadata': False,
        },
        'hosts': ['host1'],
    }

    _, _, _ = plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='foo',
                tool='trace_viewer@',
                host='host1',
                full_dma='true',
                resolution='10000',
                start_time_ms='100',
                end_time_ms='200',
                search_metadata='false',
            )
        )
    )

    mock_xspace_to_tool_data.assert_called_once_with(
        [mock.ANY], 'trace_viewer@', expected_params
    )
    args, _ = mock_xspace_to_tool_data.call_args
    actual_path_list = args[0]
    self.assertLen(actual_path_list, 1)
    self.assertEqual(str(actual_path_list[0]), expected_asset_path)

  def test_data_impl_trace_viewer_format_pb_returns_octet_stream(self):
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_data.return_value = (
        'mocked_data',
        'application/octet-stream',
    )
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )

    _, content_type, _ = plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='foo',
                tool='trace_viewer',
                host='host1',
                format='pb',
            )
        )
    )

    self.assertEqual(content_type, 'application/octet-stream')
    mock_xspace_to_tool_data.assert_called_once()
    args, _ = mock_xspace_to_tool_data.call_args
    self.assertEqual(args[2]['trace_viewer_options']['format'], 'pb')

  def test_data_impl_trace_viewer_streaming_pb_returns_octet_stream(self):
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_data.return_value = (
        'mocked_data',
        'application/octet-stream',
    )
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )

    _, content_type, _ = plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='foo',
                tool='trace_viewer@',
                host='host1',
                format='pb',
            )
        )
    )

    self.assertEqual(content_type, 'application/octet-stream')
    mock_xspace_to_tool_data.assert_called_once()
    args, _ = mock_xspace_to_tool_data.call_args
    self.assertEqual(args[2]['trace_viewer_options']['format'], 'pb')

  def test_data_impl_megascale_stats_group_tiny_events(self):
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_data.return_value = (
        b'perfetto_bytes',
        'application/octet-stream',
    )
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )
    request = utils.make_data_request(
        utils.DataRequestOptions(
            run='foo',
            tool='megascale_stats',
            host='host1',
        )
    )
    request.args['perfetto'] = 'true'
    request.args['group_tiny_events'] = 'false'

    _, content_type, _ = plugin.data_impl(request)

    self.assertEqual(content_type, 'application/octet-stream')
    mock_xspace_to_tool_data.assert_called_once()
    args, _ = mock_xspace_to_tool_data.call_args
    self.assertIs(args[2]['perfetto'], True)
    self.assertIs(args[2]['group_tiny_events'], False)

  def test_data_impl_trace_viewer_event_name_fallback_to_json(self):
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_data.return_value = (
        'mocked_data',
        'application/json',
    )
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )

    req = utils.make_data_request(
        utils.DataRequestOptions(
            run='foo',
            tool='trace_viewer',
            host='host1',
            format='pb',
            event_name='mock_event',
        )
    )

    _, content_type, _ = plugin.data_impl(req)

    self.assertEqual(content_type, 'application/json')
    mock_xspace_to_tool_data.assert_called_once()
    args, _ = mock_xspace_to_tool_data.call_args
    self.assertEqual(args[2]['trace_viewer_options']['format'], 'json')

  def testData_AllHostsOnlyToolsIgnoreSingleAndStaleHost(self):
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_data.return_value = ('mocked_data', 'application/json')
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )

    for tool in ('overview_page', 'pod_viewer', 'smart_suggestion'):
      for host in ('host1', 'stale_host', 'ALL_HOSTS', ''):
        mock_xspace_to_tool_data.reset_mock()
        data, content_type, _ = plugin.data_impl(
            utils.make_data_request(
                utils.DataRequestOptions(run='abc', tool=tool, host=host)
            )
        )
        self.assertEqual(data, 'mocked_data')
        self.assertEqual(content_type, 'application/json')
        mock_xspace_to_tool_data.assert_called_once()
        asset_paths, actual_tool, params = (
            mock_xspace_to_tool_data.call_args.args
        )
        self.assertEqual(actual_tool, tool)
        self.assertLen(asset_paths, 2)
        self.assertSetEqual(set(params['hosts']), {'host1', 'host2'})

  def testData_SingleHostToolResolvesDefaultHostOnAllHostsOrEmptyHost(self):
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    mock_xspace_to_tool_data.return_value = ('mocked_data', 'application/json')
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )
    run_dir = os.path.join(
        plugin_asset_util.PluginDirectory(
            self.logdir, profile_plugin.ProfilePlugin.plugin_name
        ),
        'abc',
    )
    expected_host1_path = os.path.join(run_dir, 'host1.xplane.pb')

    single_host_tools = (
        'trace_viewer',
        'memory_profile',
        'utilization_viewer',
        'kernel_utilization',
        'kernel_viewer',
    )
    self.assertLen(single_host_tools, len(set(single_host_tools)))
    self.assertSetEqual(
        set(single_host_tools), profile_plugin.XPLANE_TOOLS_SINGLE_HOST_ONLY
    )
    self.assertEmpty(
        set(single_host_tools) & profile_plugin.XPLANE_TOOLS_ALL_HOSTS_ONLY
    )

    for tool in single_host_tools:
      for host in ('ALL_HOSTS', '', None):
        with self.subTest(tool=tool, host=host):
          mock_xspace_to_tool_data.reset_mock()
          data, content_type, _ = plugin.data_impl(
              utils.make_data_request(
                  utils.DataRequestOptions(run='abc', tool=tool, host=host)
              )
          )
          self.assertEqual(data, 'mocked_data')
          self.assertEqual(content_type, 'application/json')
          mock_xspace_to_tool_data.assert_called_once()
          asset_paths, actual_tool, params = (
              mock_xspace_to_tool_data.call_args.args
          )
          self.assertEqual(actual_tool, tool)
          self.assertEqual([str(p) for p in asset_paths], [expected_host1_path])
          self.assertEqual(params['hosts'], ['host1'])

    for host in ('', None):
      with self.subTest(host=host):
        mock_xspace_to_tool_data.reset_mock()
        req = utils.make_data_request(
            utils.DataRequestOptions(
                run='abc', tool='memory_profile', host=host
            )
        )
        req.args['hosts'] = 'host1,host2'
        data, content_type, _ = plugin.data_impl(req)
        self.assertEqual(data, 'mocked_data')
        self.assertEqual(content_type, 'application/json')
        mock_xspace_to_tool_data.assert_called_once()
        asset_paths, actual_tool, params = (
            mock_xspace_to_tool_data.call_args.args
        )
        self.assertEqual(actual_tool, 'memory_profile')
        self.assertEqual([str(p) for p in asset_paths], [expected_host1_path])
        self.assertEqual(params['hosts'], ['host1'])

    client = werkzeug_test.Client(plugin.data_route, wrappers.Response)
    for query in (
        '?run=abc&tag=memory_profile&host=ALL_HOSTS',
        '?run=abc&tag=memory_profile',
        '?run=abc&tag=memory_profile&hosts=host1,host2',
    ):
      with self.subTest(query=query):
        response = client.get(query)
        self.assertEqual(response.status_code, 200)

  def test_data_multi_host_tools_and_megascale_perfetto_resolve_hosts(self):
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    mock_xspace_to_tool_data.return_value = ('mocked_data', 'application/json')
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )
    run_dir = os.path.join(
        plugin_asset_util.PluginDirectory(
            self.logdir, profile_plugin.ProfilePlugin.plugin_name
        ),
        'abc',
    )
    expected_host1_path = os.path.join(run_dir, 'host1.xplane.pb')
    expected_host2_path = os.path.join(run_dir, 'host2.xplane.pb')

    multi_host_tools = (
        'op_profile',
        'hlo_stats',
        'roofline_model',
        'inference_profile',
        'perf_counters',
        'framework_op_stats',
        'input_pipeline_analyzer',
        'kernel_stats',
        'graph_viewer',
        'memory_viewer',
        'trace_viewer@',
        'megascale_stats',
    )
    self.assertLen(multi_host_tools, len(set(multi_host_tools)))
    self.assertEmpty(
        set(multi_host_tools) & profile_plugin.XPLANE_TOOLS_SINGLE_HOST_ONLY
    )
    self.assertEmpty(
        set(multi_host_tools) & profile_plugin.XPLANE_TOOLS_ALL_HOSTS_ONLY
    )
    self.assertEmpty(
        profile_plugin.XPLANE_TOOLS_SINGLE_HOST_ONLY
        & profile_plugin.XPLANE_TOOLS_ALL_HOSTS_ONLY
    )
    self.assertSetEqual(
        profile_plugin.XPLANE_TOOLS_SINGLE_HOST_ONLY
        | set(multi_host_tools)
        | profile_plugin.XPLANE_TOOLS_ALL_HOSTS_ONLY,
        profile_plugin.XPLANE_TOOLS_SET,
    )

    for tool in multi_host_tools:
      for host in ('ALL_HOSTS', '', None):
        with self.subTest(tool=tool, host=host):
          mock_xspace_to_tool_data.reset_mock()
          plugin.data_impl(
              utils.make_data_request(
                  utils.DataRequestOptions(run='abc', tool=tool, host=host)
              )
          )
          mock_xspace_to_tool_data.assert_called_once()
          asset_paths, actual_tool, params = (
              mock_xspace_to_tool_data.call_args.args
          )
          self.assertEqual(actual_tool, tool)
          self.assertSetEqual(
              {str(p) for p in asset_paths},
              {expected_host1_path, expected_host2_path},
          )
          self.assertSetEqual(set(params['hosts']), {'host1', 'host2'})
          if tool == 'megascale_stats':
            self.assertEqual(params['host'], 'ALL_HOSTS')

    for host in ('ALL_HOSTS', '', None):
      with self.subTest(host=host):
        mock_xspace_to_tool_data.reset_mock()
        req = utils.make_data_request(
            utils.DataRequestOptions(
                run='abc', tool='megascale_stats', host=host
            )
        )
        req.args['perfetto'] = 'true'
        plugin.data_impl(req)
        mock_xspace_to_tool_data.assert_called_once()
        asset_paths, actual_tool, params = (
            mock_xspace_to_tool_data.call_args.args
        )
        self.assertEqual(actual_tool, 'megascale_stats')
        self.assertEqual([str(p) for p in asset_paths], [expected_host1_path])
        self.assertEqual(params['hosts'], ['host1'])
        self.assertEqual(params['host'], 'host1')

  def test_data_impl_kernel_viewer_forwards_params_and_sentinel_hosts(self):
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_data.return_value = (
        '{"hlo_modules":[]}',
        'application/json',
    )
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )

    req = utils.make_data_request(
        utils.DataRequestOptions(
            run='abc',
            tool='kernel_viewer',
            host='host2',
        )
    )
    req.args['request_type'] = 'trace'
    req.args['kernel_name'] = 'fusion.1'
    req.args['hlo_module'] = 'jit_step'

    data, content_type, _ = plugin.data_impl(req)

    self.assertEqual(data, '{"hlo_modules":[]}')
    self.assertEqual(content_type, 'application/json')
    mock_xspace_to_tool_data.assert_called_once()
    args, _ = mock_xspace_to_tool_data.call_args
    self.assertLen(args[0], 1)
    self.assertTrue(str(args[0][0]).endswith('host2.xplane.pb'))
    self.assertEqual(args[1], 'kernel_viewer')
    self.assertEqual(args[2]['host'], 'host2')
    self.assertEqual(args[2]['hosts'], ['host2'])
    self.assertEqual(args[2]['request_type'], 'trace')
    self.assertEqual(args[2]['kernel_name'], 'fusion.1')
    self.assertEqual(args[2]['hlo_module'], 'jit_step')
    self.assertIs(args[2]['use_saved_result'], False)

    # Missing, empty, and sentinel (`default`, `ALL_HOSTS`) host values resolve
    # deterministically to the first sorted host (`host1`), even when `hosts` is
    # populated from a multi-host tool.
    for sentinel_host in ('default', profile_plugin.ALL_HOSTS, '', None):
      for hosts_param in (None, 'host2'):
        mock_xspace_to_tool_data.reset_mock()
        sentinel_req = utils.make_data_request(
            utils.DataRequestOptions(
                run='abc',
                tool='kernel_viewer',
            )
        )
        if sentinel_host is not None:
          sentinel_req.args['host'] = sentinel_host
        if hosts_param is not None:
          sentinel_req.args['hosts'] = hosts_param
        plugin.data_impl(sentinel_req)
        mock_xspace_to_tool_data.assert_called_once()
        args, _ = mock_xspace_to_tool_data.call_args
        self.assertLen(args[0], 1)
        self.assertTrue(str(args[0][0]).endswith('host1.xplane.pb'))
        self.assertEqual(args[2]['host'], 'host1')
        self.assertEqual(args[2]['hosts'], ['host1'])
        self.assertEqual(args[2]['request_type'], '')
        self.assertEqual(args[2]['kernel_name'], '')
        self.assertEqual(args[2]['hlo_module'], '')
        self.assertIs(args[2]['use_saved_result'], True)

  def test_data_impl_kernel_viewer_preserves_literal_default_host(self):
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    plugin_logdir = plugin_asset_util.PluginDirectory(
        self.logdir, profile_plugin.ProfilePlugin.plugin_name
    )
    run_dir = os.path.join(plugin_logdir, 'literal_default_run')
    os.makedirs(run_dir)
    for host in ('default', 'host1'):
      with open(os.path.join(run_dir, f'{host}.xplane.pb'), 'wb') as f:
        f.write(b'xplane')
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_data.return_value = ('{}', 'application/json')
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )

    req = utils.make_data_request(
        utils.DataRequestOptions(
            run='literal_default_run',
            tool='kernel_viewer',
            host='default',
        )
    )
    plugin.data_impl(req)

    mock_xspace_to_tool_data.assert_called_once()
    args, _ = mock_xspace_to_tool_data.call_args
    self.assertLen(args[0], 1)
    self.assertTrue(str(args[0][0]).endswith('default.xplane.pb'))
    self.assertEqual(args[2]['host'], 'default')
    self.assertEqual(args[2]['hosts'], ['default'])

  def test_data_impl_kernel_viewer_unknown_host_returns_not_found(self):
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()

    req = utils.make_data_request(
        utils.DataRequestOptions(
            run='abc',
            tool='kernel_viewer',
            host='missing_host',
        )
    )
    with self.assertRaises(FileNotFoundError):
      self.plugin.data_impl(req)

    server = werkzeug_test.Client(self.plugin.data_route, wrappers.Response)
    response = server.get('?run=abc&tag=kernel_viewer&host=missing_host')
    self.assertEqual(response.status_code, 404)

  def test_run_tools_imp_sorts_xplane_files_by_parsed_hostname(self):
    mock_xspace_to_tool_names = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_names', autospec=True)
    )
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    plugin_logdir = plugin_asset_util.PluginDirectory(
        self.logdir, profile_plugin.ProfilePlugin.plugin_name
    )
    run_dir = os.path.join(plugin_logdir, 'multi_host_run')
    os.makedirs(run_dir)
    unsorted_basenames = [
        'host2.xplane.pb',
        'host-1.xplane.pb',
        'host.xplane.pb',
        'xplane.pb',
    ]
    for basename in unsorted_basenames:
      with open(os.path.join(run_dir, basename), 'wb') as f:
        f.write(b'xplane')
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_names.return_value = ['overview_page', 'kernel_viewer']
    mock_xspace_to_tool_data.return_value = ('{}', 'application/json')
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )

    with mock.patch.object(
        plugin,
        '_get_all_basenames',
        return_value=unsorted_basenames,
        autospec=True,
    ):
      tools = plugin.run_tools_imp('multi_host_run')

    self.assertEqual(tools, ['overview_page', 'kernel_viewer', 'events_db'])
    mock_xspace_to_tool_names.assert_called_once_with([
        os.path.join(run_dir, 'host.xplane.pb'),
        os.path.join(run_dir, 'host-1.xplane.pb'),
        os.path.join(run_dir, 'host2.xplane.pb'),
        os.path.join(run_dir, 'xplane.pb'),
    ])

    req = utils.make_data_request(
        utils.DataRequestOptions(run='multi_host_run', tool='kernel_viewer')
    )
    plugin.data_impl(req)
    mock_xspace_to_tool_data.assert_called_once()
    args, _ = mock_xspace_to_tool_data.call_args
    self.assertEqual(
        [str(path) for path in args[0]],
        [os.path.join(run_dir, 'host.xplane.pb')],
    )
    self.assertEqual(args[2]['host'], 'host')

  def testActive(self):

    def wait_for_thread():
      with self.plugin._is_active_lock:
        pass

    # Launch thread to check if active.
    self.plugin.is_active()
    wait_for_thread()
    # Should be false since there's no data yet.
    self.assertFalse(self.plugin.is_active())
    wait_for_thread()
    generate_testdata(self.logdir)
    self.multiplexer.Reload()
    # Launch a new thread to check if active.
    self.plugin.is_active()
    wait_for_thread()
    # Now that there's data, this should be active.
    self.assertTrue(self.plugin.is_active())

  def testActive_subdirectoryOnly(self):

    def wait_for_thread():
      with self.plugin._is_active_lock:
        pass

    # Launch thread to check if active.
    self.plugin.is_active()
    wait_for_thread()
    # Should be false since there's no data yet.
    self.assertFalse(self.plugin.is_active())
    wait_for_thread()
    subdir_a = os.path.join(self.logdir, 'a')
    generate_testdata(subdir_a)
    write_empty_event_file(subdir_a)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    # Launch a new thread to check if active.
    self.plugin.is_active()
    wait_for_thread()
    # Now that there's data, this should be active.
    self.assertTrue(self.plugin.is_active())

  def test_generate_runs_no_logdir(self):
    self.plugin.logdir = None
    runs = list(self.plugin.generate_runs())
    self.assertEmpty(runs)

  def test_runs_impl_with_session(self):
    session_path = os.path.join(self.logdir, 'session_run')
    os.mkdir(session_path)
    with open(os.path.join(session_path, 'host.xplane.pb'), 'w') as f:
      f.write('dummy xplane data')
    request = utils.make_data_request(
        utils.DataRequestOptions(session_path=session_path)
    )
    runs = self.plugin.runs_imp(request)
    self.assertListEqual(['session_run'], runs)

  def test_runs_impl_with_run_path(self):
    run_path = os.path.join(self.logdir, 'base')
    os.mkdir(run_path)
    run1_path = os.path.join(run_path, 'run1')
    os.mkdir(run1_path)
    with open(os.path.join(run1_path, 'host.xplane.pb'), 'w') as f:
      f.write('dummy xplane data')
    request = utils.make_data_request(
        utils.DataRequestOptions(run_path=run_path)
    )
    runs = self.plugin.runs_imp(request)
    self.assertListEqual(['run1'], runs)

  @mock.patch.object(profile_io, 'storage', autospec=True)
  def test_session_dir_by_run_name_from_request_gcs_session_path(
      self, mock_storage
  ):
    profile_io.get_storage_client.cache_clear()
    mock_client = mock_storage.Client.return_value
    blobs = [MockBlob('run1/host0.xplane.pb')]
    iterator = mock.MagicMock()
    iterator.__iter__.return_value = iter(blobs)
    iterator.prefixes = set()
    mock_client.list_blobs.return_value = iterator

    request = utils.make_data_request(
        utils.DataRequestOptions(session_path='gs://bucket/run1')
    )
    run_map = self.plugin._session_dir_by_run_name_from_request(request)
    self.assertEqual({'run1': 'gs://bucket/run1'}, run_map)

  @mock.patch.object(profile_io, 'storage', autospec=True)
  def test_session_dir_by_run_name_from_request_gcs_run_path(
      self, mock_storage
  ):
    profile_io.get_storage_client.cache_clear()
    mock_client = mock_storage.Client.return_value

    def list_blobs_side_effect(_, prefix, delimiter):
      iterator = mock.MagicMock()
      if not prefix:
        iterator.__iter__.return_value = iter([])
        iterator.prefixes = {f'run1{delimiter}', f'run2{delimiter}'}
        return iterator
      elif prefix == f'run1{delimiter}':
        iterator.__iter__.return_value = iter(
            [MockBlob(f'run1{delimiter}host0.xplane.pb')]
        )
        iterator.prefixes = set()
        return iterator
      elif prefix == f'run2{delimiter}':
        iterator.__iter__.return_value = iter([])
        iterator.prefixes = set()
        return iterator
      else:
        iterator.__iter__.return_value = iter([])
        iterator.prefixes = set()
        return iterator

    mock_client.list_blobs.side_effect = list_blobs_side_effect

    request = utils.make_data_request(
        utils.DataRequestOptions(run_path='gs://bucket/')
    )
    run_map = self.plugin._session_dir_by_run_name_from_request(request)
    self.assertEqual({'run1': 'gs://bucket/run1/'}, run_map)

  @mock.patch.object(profile_io, 'storage', autospec=True)
  def test_hosts_gcs(self, mock_storage):
    profile_io.get_storage_client.cache_clear()
    mock_client = mock_storage.Client.return_value
    blobs = [
        MockBlob('run1/host0.xplane.pb'),
        MockBlob('run1/host1.xplane.pb'),
    ]
    iterator = mock.MagicMock()
    iterator.__iter__.return_value = iter(blobs)
    iterator.prefixes = set()
    mock_client.list_blobs.return_value = iterator
    self.plugin.logdir = 'gs://bucket'
    self.plugin._run_to_profile_run_dir['gcs_run'] = 'gs://bucket/run1'

    hosts = self.plugin.host_impl('gcs_run', 'trace_viewer@')
    self.assertEqual(
        [{'hostname': 'host0'}, {'hostname': 'host1'}],
        hosts,
    )

  @mock.patch.object(profile_plugin, 'ToolsCache', autospec=True)
  @mock.patch.object(profile_io, 'storage', autospec=True)
  def test_run_tools_imp_gcs(self, mock_storage, mock_tools_cache):
    mock_tools_cache.return_value.load.return_value = None
    profile_io.get_storage_client.cache_clear()
    mock_client = mock_storage.Client.return_value
    blobs = [MockBlob('run1/host0.xplane.pb')]
    iterator = mock.MagicMock()
    iterator.__iter__.return_value = iter(blobs)
    iterator.prefixes = set()
    mock_client.list_blobs.return_value = iterator
    self.plugin.logdir = 'gs://bucket'
    self.plugin._run_to_profile_run_dir['gcs_run'] = 'gs://bucket/run1'
    with mock.patch.object(
        convert, 'xspace_to_tool_names', return_value={'overview_page'}
    ):
      tools = self.plugin.run_tools_imp('gcs_run')
      self.assertIn('overview_page', tools)

  def test_read_static_file_with_xprof_static_dir_success(self):
    """Verifies reading a static file when XPROF_STATIC_DIR is set to a valid directory."""
    temp_dir = self.create_tempdir().full_path
    test_file = os.path.join(temp_dir, 'bundle.js')
    with open(test_file, 'wb') as f:
      f.write(b'console.log("xprof");')
    with mock.patch.dict(os.environ, {'XPROF_STATIC_DIR': temp_dir}):
      contents = self.plugin._read_static_file_impl('bundle.js')
      self.assertEqual(contents, b'console.log("xprof");')

  def test_read_static_file_serves_symlinked_asset(self):
    """Verifies static assets symlinked outside the serving directory are served."""
    temp_dir = self.create_tempdir().full_path
    source_dir = os.path.join(temp_dir, 'source')
    serving_dir = os.path.join(temp_dir, 'runfiles', 'static')
    os.makedirs(source_dir)
    os.makedirs(serving_dir)

    source_file = os.path.join(source_dir, 'bundle.js')
    with open(source_file, 'wb') as f:
      f.write(b'console.log("symlinked");')
    os.symlink(source_file, os.path.join(serving_dir, 'bundle.js'))

    with mock.patch.dict(os.environ, {'XPROF_STATIC_DIR': serving_dir}):
      contents = self.plugin._read_static_file_impl('bundle.js')
      self.assertEqual(contents, b'console.log("symlinked");')

  def test_read_static_file_path_traversal_rejected(self):
    """Verifies path traversal attempts raise IOError with access denied message."""
    temp_dir = self.create_tempdir().full_path
    sibling_dir = temp_dir + '_sibling'
    os.makedirs(sibling_dir, exist_ok=True)
    secret_file = os.path.join(sibling_dir, 'secret.txt')
    with open(secret_file, 'wb') as f:
      f.write(b'sensitive_data')

    parent_secret = os.path.join(os.path.dirname(temp_dir), 'parent_secret.txt')
    with open(parent_secret, 'wb') as f:
      f.write(b'top_secret')

    with mock.patch.dict(os.environ, {'XPROF_STATIC_DIR': temp_dir}):
      # Sibling directory sharing same prefix string must be rejected
      with self.assertRaisesRegex(
          IOError, 'Access denied: path traversal detected.'
      ):
        self.plugin._read_static_file_impl(
            '../' + os.path.basename(sibling_dir) + '/secret.txt'
        )

      # Parent directory escape must be rejected
      with self.assertRaisesRegex(
          IOError, 'Access denied: path traversal detected.'
      ):
        self.plugin._read_static_file_impl('../parent_secret.txt')

      # Multi-level traversal must be rejected
      with self.assertRaisesRegex(
          IOError, 'Access denied: path traversal detected.'
      ):
        self.plugin._read_static_file_impl('../../etc/passwd')

      # Absolute path outside base directory must be rejected
      with self.assertRaisesRegex(
          IOError, 'Access denied: path traversal detected.'
      ):
        self.plugin._read_static_file_impl('/etc/passwd')

    # Traversal must also be rejected when XPROF_STATIC_DIR is unset
    # (default static directory).
    with mock.patch.dict(os.environ, {'XPROF_STATIC_DIR': ''}):
      with self.assertRaisesRegex(
          IOError, 'Access denied: path traversal detected.'
      ):
        self.plugin._read_static_file_impl('../../etc/passwd')

  def test_read_static_file_fallback_when_env_unset(self):
    """Verifies falling back to default static directory when XPROF_STATIC_DIR is unset."""
    with mock.patch.dict(os.environ, {'XPROF_STATIC_DIR': ''}):
      with mock.patch(
          'builtins.open', mock.mock_open(read_data=b'<html>index</html>')
      ) as mock_file:
        contents = self.plugin._read_static_file_impl('index.html')
        self.assertEqual(contents, b'<html>index</html>')
        expected_path = os.path.join(
            os.path.dirname(profile_plugin.__file__), 'static', 'index.html'
        )
        mock_file.assert_called_once_with(expected_path, 'rb')

  def test_read_static_file_fallback_when_env_not_a_directory(self):
    """Verifies falling back to default static directory when XPROF_STATIC_DIR is invalid."""
    temp_dir = self.create_tempdir().full_path
    non_existent = os.path.join(temp_dir, 'does_not_exist')
    with mock.patch.dict(os.environ, {'XPROF_STATIC_DIR': non_existent}):
      with mock.patch(
          'builtins.open', mock.mock_open(read_data=b'<html>fallback</html>')
      ) as mock_file:
        contents = self.plugin._read_static_file_impl('index.html')
        self.assertEqual(contents, b'<html>fallback</html>')
        expected_path = os.path.join(
            os.path.dirname(profile_plugin.__file__), 'static', 'index.html'
        )
        mock_file.assert_called_once_with(expected_path, 'rb')

  def test_data_impl_op_profile_program_serving_metadata(self):
    """Verifies data_impl populates programServingMetadata only when opted in."""
    xplane_file_descriptor = text_format.Parse(
        """
        name: "xplane.proto"
        package: "tensorflow.profiler"
        syntax: "proto3"
        message_type {
          name: "XSpace"
          field {
            name: "planes"
            number: 1
            label: LABEL_REPEATED
            type: TYPE_MESSAGE
            type_name: ".tensorflow.profiler.XPlane"
          }
        }
        message_type {
          name: "XPlane"
          field { name: "id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
          field {
            name: "name"
            number: 2
            label: LABEL_OPTIONAL
            type: TYPE_STRING
          }
          field {
            name: "lines"
            number: 3
            label: LABEL_REPEATED
            type: TYPE_MESSAGE
            type_name: ".tensorflow.profiler.XLine"
          }
          field {
            name: "event_metadata"
            number: 4
            label: LABEL_REPEATED
            type: TYPE_MESSAGE
            type_name: ".tensorflow.profiler.XPlane.EventMetadataEntry"
          }
          field {
            name: "stat_metadata"
            number: 5
            label: LABEL_REPEATED
            type: TYPE_MESSAGE
            type_name: ".tensorflow.profiler.XPlane.StatMetadataEntry"
          }
          field {
            name: "stats"
            number: 6
            label: LABEL_REPEATED
            type: TYPE_MESSAGE
            type_name: ".tensorflow.profiler.XStat"
          }
          nested_type {
            name: "EventMetadataEntry"
            field {
              name: "key"
              number: 1
              label: LABEL_OPTIONAL
              type: TYPE_INT64
            }
            field {
              name: "value"
              number: 2
              label: LABEL_OPTIONAL
              type: TYPE_MESSAGE
              type_name: ".tensorflow.profiler.XEventMetadata"
            }
            options { map_entry: true }
          }
          nested_type {
            name: "StatMetadataEntry"
            field {
              name: "key"
              number: 1
              label: LABEL_OPTIONAL
              type: TYPE_INT64
            }
            field {
              name: "value"
              number: 2
              label: LABEL_OPTIONAL
              type: TYPE_MESSAGE
              type_name: ".tensorflow.profiler.XStatMetadata"
            }
            options { map_entry: true }
          }
        }
        message_type {
          name: "XLine"
          field { name: "id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
          field {
            name: "name"
            number: 2
            label: LABEL_OPTIONAL
            type: TYPE_STRING
          }
          field {
            name: "events"
            number: 4
            label: LABEL_REPEATED
            type: TYPE_MESSAGE
            type_name: ".tensorflow.profiler.XEvent"
          }
        }
        message_type {
          name: "XEvent"
          field {
            name: "metadata_id"
            number: 1
            label: LABEL_OPTIONAL
            type: TYPE_INT64
          }
          field {
            name: "offset_ps"
            number: 2
            label: LABEL_OPTIONAL
            type: TYPE_INT64
          }
          field {
            name: "duration_ps"
            number: 3
            label: LABEL_OPTIONAL
            type: TYPE_INT64
          }
          field {
            name: "stats"
            number: 4
            label: LABEL_REPEATED
            type: TYPE_MESSAGE
            type_name: ".tensorflow.profiler.XStat"
          }
        }
        message_type {
          name: "XEventMetadata"
          field { name: "id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
          field {
            name: "name"
            number: 2
            label: LABEL_OPTIONAL
            type: TYPE_STRING
          }
          field {
            name: "stats"
            number: 5
            label: LABEL_REPEATED
            type: TYPE_MESSAGE
            type_name: ".tensorflow.profiler.XStat"
          }
        }
        message_type {
          name: "XStatMetadata"
          field { name: "id" number: 1 label: LABEL_OPTIONAL type: TYPE_INT64 }
          field {
            name: "name"
            number: 2
            label: LABEL_OPTIONAL
            type: TYPE_STRING
          }
        }
        message_type {
          name: "XStat"
          field {
            name: "metadata_id"
            number: 1
            label: LABEL_OPTIONAL
            type: TYPE_INT64
          }
          field {
            name: "double_value"
            number: 2
            label: LABEL_OPTIONAL
            type: TYPE_DOUBLE
          }
          field {
            name: "uint64_value"
            number: 3
            label: LABEL_OPTIONAL
            type: TYPE_UINT64
          }
          field {
            name: "int64_value"
            number: 4
            label: LABEL_OPTIONAL
            type: TYPE_INT64
          }
          field {
            name: "str_value"
            number: 5
            label: LABEL_OPTIONAL
            type: TYPE_STRING
          }
        }
        """,
        descriptor_pb2.FileDescriptorProto(),
    )
    pool = descriptor_pool.DescriptorPool()
    pool.Add(xplane_file_descriptor)
    xspace_cls = message_factory.GetMessageClass(
        pool.FindMessageTypeByName('tensorflow.profiler.XSpace')
    )
    serving_xspace = text_format.Parse(
        """
        planes {
          id: 1
          name: "/host:CPU"
          lines {
            id: 1
            name: "RequestThread"
            events {
              metadata_id: 1
              offset_ps: 100
              duration_ps: 20000
              stats { metadata_id: 1 int64_value: 1 }
              stats { metadata_id: 2 str_value: "/models/ranking_model:1" }
            }
            events {
              metadata_id: 2
              offset_ps: 200
              duration_ps: 200
              stats { metadata_id: 3 int64_value: 4 }
              stats { metadata_id: 4 int64_value: 1 }
              stats { metadata_id: 5 int64_value: 8 }
            }
          }
          lines {
            id: 2
            name: "BatchThread"
            events {
              metadata_id: 3
              offset_ps: 500
              duration_ps: 15000
              stats { metadata_id: 6 int64_value: 4 }
              stats { metadata_id: 7 int64_value: 1 }
              stats { metadata_id: 1 int64_value: 2 }
              stats { metadata_id: 3 int64_value: 12 }
              stats { metadata_id: 4 int64_value: 42 }
            }
            events {
              metadata_id: 4
              offset_ps: 600
              duration_ps: 100
              stats { metadata_id: 8 int64_value: 0 }
              stats { metadata_id: 9 int64_value: 8 }
            }
          }
          event_metadata { key: 1 value { id: 1 name: "SessionRun" } }
          event_metadata {
            key: 2
            value { id: 2 name: "ScheduleWithoutSplit" }
          }
          event_metadata { key: 3 value { id: 3 name: "ProcessBatch" } }
          event_metadata { key: 4 value { id: 4 name: "ConcatInputTensors" } }
          stat_metadata { key: 1 value { id: 1 name: "_r" } }
          stat_metadata { key: 2 value { id: 2 name: "model_id" } }
          stat_metadata { key: 3 value { id: 3 name: "_pt" } }
          stat_metadata { key: 4 value { id: 4 name: "_p" } }
          stat_metadata {
            key: 5
            value { id: 5 name: "batching_input_task_size" }
          }
          stat_metadata { key: 6 value { id: 6 name: "_ct" } }
          stat_metadata { key: 7 value { id: 7 name: "_c" } }
          stat_metadata { key: 8 value { id: 8 name: "padding_amount" } }
          stat_metadata {
            key: 9
            value { id: 9 name: "batch_size_after_padding" }
          }
        }
        planes {
          id: 2
          name: "/device:TPU:0"
          lines {
            id: 1
            name: "XLA Modules"
            events {
              metadata_id: 1
              offset_ps: 1000
              duration_ps: 10000
              stats { metadata_id: 4 int64_value: 12 }
              stats { metadata_id: 5 int64_value: 42 }
            }
          }
          lines {
            id: 2
            name: "XLA Ops"
            events {
              metadata_id: 2
              offset_ps: 2000
              duration_ps: 8000
            }
          }
          event_metadata {
            key: 1
            value { id: 1 name: "jit_serve(5621224425449793704)" }
          }
          event_metadata {
            key: 2
            value {
              id: 2
              name: "fusion.1"
              stats { metadata_id: 6 int64_value: 5621224425449793704 }
              stats { metadata_id: 7 int64_value: 1 }
              stats { metadata_id: 8 str_value: "fusion" }
              stats { metadata_id: 9 int64_value: 1000000 }
              stats { metadata_id: 10 int64_value: 100000 }
            }
          }
          stat_metadata {
            key: 1
            value { id: 1 name: "peak_teraflops_per_second" }
          }
          stat_metadata {
            key: 2
            value { id: 2 name: "peak_hbm_bw_gigabytes_per_second" }
          }
          stat_metadata { key: 3 value { id: 3 name: "device_type_string" } }
          stat_metadata { key: 4 value { id: 4 name: "_ct" } }
          stat_metadata { key: 5 value { id: 5 name: "_c" } }
          stat_metadata { key: 6 value { id: 6 name: "program_id" } }
          stat_metadata { key: 7 value { id: 7 name: "symbol_id" } }
          stat_metadata { key: 8 value { id: 8 name: "hlo_category" } }
          stat_metadata { key: 9 value { id: 9 name: "flops" } }
          stat_metadata { key: 10 value { id: 10 name: "bytes_accessed" } }
          stats { metadata_id: 1 double_value: 275.0 }
          stats { metadata_id: 2 double_value: 1200.0 }
          stats { metadata_id: 3 str_value: "TPU v4" }
        }
        """,
        xspace_cls(),
    )
    session_dir = epath.Path(
        self.logdir, 'plugins', 'profile', 'serving_run'
    )
    session_dir.mkdir(parents=True)
    (session_dir / 'host1.xplane.pb').write_bytes(
        serving_xspace.SerializeToString()
    )

    request_true = wrappers.Request.from_values(
        query_string=(
            'run=serving_run&tag=op_profile&group_by=program'
            '&program_serving_metadata=true'
        )
    )
    data_true, content_type, _ = self.plugin.data_impl(request_true)
    self.assertEqual(content_type, 'application/json')
    payload_true = json.loads(data_true)
    program_node = payload_true['byProgram']['children'][0]
    self.assertEqual(
        program_node['programServingMetadata'],
        {
            'modelId': '/models/ranking_model:1',
            'batchSize': 8,
            'numBatches': 1,
        },
    )

    for query in (
        'run=serving_run&tag=op_profile&group_by=program',
        'run=serving_run&tag=op_profile&group_by=program&program_serving_metadata=false',
    ):
      request = wrappers.Request.from_values(query_string=query)
      data, _, _ = self.plugin.data_impl(request)
      payload = json.loads(data)
      node = payload['byProgram']['children'][0]
      self.assertNotIn('programServingMetadata', node)

  def test_capture_route_rejects_non_post_methods(self):
    for method in ('GET', 'PUT', 'DELETE', 'HEAD'):
      with self.subTest(method=method):
        request = wrappers.Request.from_values(
            method=method, query_string='service_addr=localhost:50051'
        )
        response = self.plugin.capture_route_impl(request)
        self.assertEqual(response.status_code, 405)
        self.assertEqual(response.headers.get('Allow'), 'POST')
        self.assertIn(b'Method Not Allowed', _get_response_data(response))

  def test_capture_route_rejects_cross_origin_request(self):
    for headers, environ_overrides in (
        ({'Sec-Fetch-Site': 'cross-site'}, None),
        ({'Sec-Fetch-Site': 'same-site'}, None),
        (
            {'Host': 'localhost:8791', 'Origin': 'https://evil.example.com'},
            None,
        ),
        ({'Host': 'localhost:8791', 'Origin': 'null'}, None),
        (
            {
                'Host': 'localhost:8791',
                'Origin': 'null',
                'Sec-Fetch-Site': 'same-origin',
            },
            None,
        ),
        (
            {
                'Host': 'localhost:8791',
                'Referer': 'https://evil.example.com/pwn',
            },
            None,
        ),
        ({'Host': 'localhost:8791', 'Origin': 'http://[::1'}, None),
        ({'Host': 'localhost:8791', 'Referer': 'http://[not-an-ip]'}, None),
        (
            {'Origin': 'http://[::1'},
            {'HTTP_HOST': '', 'SERVER_NAME': ''},
        ),
        (
            {'Referer': 'http://[not-an-ip]'},
            {'HTTP_HOST': '', 'SERVER_NAME': ''},
        ),
        (
            {'Origin': 'http://evil.example.com'},
            {'HTTP_HOST': '', 'SERVER_NAME': ''},
        ),
        ({'Origin': 'http://evil.example.com@127.0.0.1:8791'}, None),
        ({'Origin': 'http://127.0.0.1:notaport'}, None),
        (
            {
                'Host': 'localhost:8791',
                'Origin': 'http://localhost:8791/path?q=1',
            },
            None,
        ),
        (
            {
                'Host': 'xprof.example.com',
                'Origin': 'http://xprof.example.com',
            },
            {'wsgi.url_scheme': 'https'},
        ),
        (
            {
                'Host': 'xprof.example.com',
                'Origin': 'http://xprof.example.com',
                'X-Forwarded-Proto': 'https',
            },
            None,
        ),
    ):
      with self.subTest(headers=headers, environ_overrides=environ_overrides):
        request = wrappers.Request.from_values(
            method='POST',
            query_string='service_addr=localhost:50051',
            headers=headers,
            environ_overrides=environ_overrides,
        )
        response = self.plugin.capture_route_impl(request)
        self.assertEqual(response.status_code, 403)
        self.assertIn(b'Forbidden', _get_response_data(response))

  def test_capture_route_rejects_missing_service_addr_or_bad_int_params(self):
    for query_string in (
        '',
        'service_addr=',
        'service_addr=%20%20',
        'service_addr=localhost:50051&duration=abc',
        'service_addr=localhost:50051&num_retry=abc',
        'service_addr=localhost:50051&host_tracer_level=abc',
        'service_addr=localhost:50051&device_tracer_level=abc',
        'service_addr=localhost:50051&python_tracer_level=abc',
        'service_addr=localhost:50051&delay=abc',
    ):
      with self.subTest(query_string=query_string):
        request = wrappers.Request.from_values(
            method='POST', query_string=query_string
        )
        response = self.plugin.capture_route_impl(request)
        self.assertEqual(response.status_code, 400)

  def test_capture_route_accepts_same_origin_post_request(self):
    with mock.patch.object(
        profile_plugin._pywrap_profiler_plugin, 'trace', autospec=True
    ) as mock_trace:
      request = wrappers.Request.from_values(
          method='POST',
          query_string='service_addr=localhost:50051&duration=1000',
          headers={
              'Host': 'localhost:8791',
              'Origin': 'http://localhost:8791',
              'Sec-Fetch-Site': 'same-origin',
          },
      )

      response = self.plugin.capture_route_impl(request)

    self.assertEqual(response.status_code, 200)
    mock_trace.assert_called_once_with(
        'localhost:50051',
        str(self.logdir),
        None,
        True,
        1000,
        1,
        {
            'host_tracer_level': 2,
            'device_tracer_level': 1,
            'python_tracer_level': 0,
            'delay_ms': 0,
        },
    )
    payload = json.loads(_get_response_data(response))
    self.assertEqual(
        payload, {'result': 'Capture profile successfully. Please refresh.'}
    )

  def test_capture_route_wsgi_contract_post_allowed_and_get_rejected(self):
    client = werkzeug_test.Client(self.plugin.capture_route, wrappers.Response)
    with mock.patch.object(
        profile_plugin._pywrap_profiler_plugin, 'trace', autospec=True
    ) as mock_trace:
      post_response = client.post(
          '/capture_profile?service_addr=localhost:50051&duration=1000'
      )
      self.assertEqual(post_response.status_code, 200)
      self.assertEqual(
          json.loads(_get_response_data(post_response)),
          {'result': 'Capture profile successfully. Please refresh.'},
      )
      self.assertEqual(mock_trace.call_count, 1)

      get_response = client.get(
          '/capture_profile?service_addr=localhost:50051&duration=1000'
      )
      self.assertEqual(get_response.status_code, 405)
      self.assertEqual(get_response.headers.get('Allow'), 'POST')
      self.assertIn(b'Method Not Allowed', _get_response_data(get_response))
      self.assertEqual(mock_trace.call_count, 1)

  def test_capture_route_enforces_post_and_origin_for_overriding_subclass(self):
    class SubclassPlugin(profile_plugin.ProfilePlugin):

      def capture_route_impl(self, request):
        del request
        return profile_plugin.respond({'result': 'sub'}, 'application/json')

    context = utils.base_plugin.TBContext(
        logdir=self.logdir,
        multiplexer=self.multiplexer,
        data_provider=None,
        flags=utils._FakeFlags(self.logdir),
    )
    sub_plugin = SubclassPlugin(context)
    client = werkzeug_test.Client(sub_plugin.capture_route, wrappers.Response)

    get_resp = client.get('/capture_profile?service_addr=worker0')
    self.assertEqual(get_resp.status_code, 405)
    self.assertEqual(get_resp.headers.get('Allow'), 'POST')

    cross_resp = client.post(
        '/capture_profile?service_addr=worker0',
        headers={'Sec-Fetch-Site': 'cross-site'},
    )
    self.assertEqual(cross_resp.status_code, 403)

    ok_resp = client.post('/capture_profile?service_addr=worker0')
    self.assertEqual(ok_resp.status_code, 200)

  def test_is_cross_origin_request_server_name_and_proxy_cases(self):
    self.assertFalse(
        profile_plugin.is_cross_origin_request({
            'SERVER_NAME': '::1',
            'SERVER_PORT': '8791',
            'HTTP_ORIGIN': 'http://[::1]:8791',
        })
    )
    self.assertFalse(
        profile_plugin.is_cross_origin_request({
            'SERVER_NAME': 'Cheroot/11.1.2',
            'SERVER_PORT': '8791',
            'HTTP_ORIGIN': 'http://127.0.0.1:8791',
        })
    )
    self.assertFalse(
        profile_plugin.is_cross_origin_request({
            'SERVER_NAME': 'Cheroot/11.1.2',
            'SERVER_PORT': '8791',
            'HTTP_ORIGIN': 'http://127.0.0.2:8791',
        })
    )
    self.assertFalse(
        profile_plugin.is_cross_origin_request({
            'SERVER_NAME': '0.0.0.0',
            'SERVER_PORT': '6006',
            'HTTP_ORIGIN': 'http://localhost:6006',
        })
    )
    self.assertFalse(
        profile_plugin.is_cross_origin_request({
            'SERVER_NAME': '::',
            'SERVER_PORT': '6006',
            'HTTP_ORIGIN': 'http://[::ffff:127.0.0.1]:6006',
        })
    )
    self.assertFalse(
        profile_plugin.is_cross_origin_request({
            'HTTP_HOST': '127.0.0.1:6006',
            'HTTP_SEC_FETCH_SITE': 'same-origin',
            'HTTP_ORIGIN': 'https://proxy.googleusercontent.com',
            'HTTP_REFERER': 'https://proxy.googleusercontent.com/overview',
        })
    )
    self.assertFalse(
        profile_plugin.is_cross_origin_request({
            'HTTP_HOST': 'localhost.:8791',
            'HTTP_ORIGIN': 'http://localhost:8791',
        })
    )
    self.assertFalse(
        profile_plugin.is_cross_origin_request({
            'HTTP_HOST': '[0:0:0:0:0:0:0:1]:8791',
            'HTTP_ORIGIN': 'http://[::1]:8791',
        })
    )
    self.assertTrue(
        profile_plugin.is_cross_origin_request({
            'SERVER_NAME': 'Cheroot/11.1.2',
            'SERVER_PORT': '8791',
            'HTTP_ORIGIN': 'http://evil.example.com:8791',
        })
    )
    self.assertTrue(
        profile_plugin.is_cross_origin_request({
            'SERVER_NAME': '0.0.0.0',
            'SERVER_PORT': '6006',
            'HTTP_ORIGIN': 'http://evil.example.com:6006',
        })
    )

  def test_embedded_plugin_apps_block_cross_origin_api_but_allow_static(self):
    apps = self.plugin.get_plugin_apps()
    for api_route in (
        profile_plugin.RUNS_ROUTE,
        profile_plugin.RUN_TOOLS_ROUTE,
        profile_plugin.HOSTS_ROUTE,
        profile_plugin.DATA_ROUTE,
        profile_plugin.DATA_CSV_ROUTE,
        profile_plugin.VERSION_ROUTE,
        profile_plugin.HLO_MODULE_LIST_ROUTE,
        profile_plugin.CONFIG_ROUTE,
    ):
      with self.subTest(api_route=api_route):
        client = werkzeug_test.Client(apps[api_route], wrappers.Response)
        resp = client.get(
            api_route, headers={'Sec-Fetch-Site': 'cross-site'}
        )
        self.assertEqual(resp.status_code, 403)
        self.assertEqual(
            resp.headers.get('Vary'),
            profile_plugin.CROSS_ORIGIN_VARY_HEADER,
        )

    with mock.patch.object(
        self.plugin,
        self.plugin._read_static_file_impl.__name__,
        return_value=b'<html>index</html>',
    ):
      for static_route in (
          profile_plugin.BASE_ROUTE,
          profile_plugin.INDEX_HTML_ROUTE,
          profile_plugin.INDEX_JS_ROUTE,
          profile_plugin.BUNDLE_JS_ROUTE,
      ):
        with self.subTest(static_route=static_route):
          client = werkzeug_test.Client(apps[static_route], wrappers.Response)
          resp = client.get(
              static_route, headers={'Sec-Fetch-Site': 'cross-site'}
          )
          self.assertEqual(resp.status_code, 200)
          self.assertEqual(
              resp.headers.get('Vary'),
              profile_plugin.CROSS_ORIGIN_VARY_HEADER,
          )


class GenerateCacheTaskTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.logdir = self.create_tempdir().full_path
    self.multiplexer = plugin_event_multiplexer.EventMultiplexer()
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(
            convert, 'xspace_to_tool_data', autospec=True, spec_set=True
        )
    )
    self.mock_write_cache_version_file = self.enter_context(
        mock.patch.object(
            profile_plugin.ProfilePlugin,
            '_write_cache_version_file',
            autospec=True,
            spec_set=True,
        )
    )
    self.plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=self.mock_xspace_to_tool_data,
    )

  def test_generate_cache_task_generates_cache(self):
    session_path = self.create_tempdir().full_path
    asset_paths = [
        os.path.join(session_path, 'host1.xplane.pb'),
    ]
    epath.Path(asset_paths[0]).touch()
    tool_list = ['overview_page', 'trace_viewer@']
    params = {'session_path': session_path}
    self.mock_xspace_to_tool_data.return_value = ('data', 'application/json')

    with self.assertLogs(profile_plugin.logger, level='INFO') as cm:
      self.plugin._generate_cache_task(
          asset_paths=asset_paths,
          tool_list=tool_list,
          params=params,
          session_path=session_path,
      )

    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )
    expected_calls = [
        mock.call(mock.ANY, 'overview_page', mock.ANY),
        mock.call(mock.ANY, 'trace_viewer@', mock.ANY),
    ]
    self.assertLen(
        expected_calls,
        self.mock_xspace_to_tool_data.call_count,
    )
    self.mock_xspace_to_tool_data.assert_has_calls(
        expected_calls, any_order=True
    )
    completion_logs = [
        log
        for log in cm.output
        if 'Completed cache generation for session' in log
    ]
    self.assertLen(completion_logs, 1)
    self.assertRegex(
        completion_logs[0],
        r'Completed cache generation for session .* in [0-9]+\.[0-9]+s for'
        r' tools:.*overview_page.*trace_viewer@',
    )

  def test_generate_cache_task_continues_on_tool_error(self):
    session_path = self.create_tempdir().full_path
    asset_paths = [
        os.path.join(session_path, 'host1.xplane.pb'),
    ]
    epath.Path(asset_paths[0]).touch()
    tool_list = ['overview_page', 'trace_viewer@']
    params = {'session_path': session_path}
    # Simulate an error for the first tool, 'overview_page'
    self.mock_xspace_to_tool_data.side_effect = [
        ValueError('Failed to generate overview'),
        ('trace_data', 'application/json'),
    ]

    self.plugin._generate_cache_task(
        asset_paths=asset_paths,
        tool_list=tool_list,
        params=params,
        session_path=session_path,
    )

    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )
    self.assertEqual(
        2,
        self.mock_xspace_to_tool_data.call_count,
        msg='Expect 2 calls despite the first one failing',
    )
    self.mock_xspace_to_tool_data.assert_has_calls([
        mock.call(mock.ANY, 'overview_page', mock.ANY),
        mock.call(mock.ANY, 'trace_viewer@', mock.ANY),
    ])

  def test_generate_cache_task_generates_events_db_parquet_files(self):
    session_path = self.create_tempdir().full_path
    asset_paths = [
        os.path.join(session_path, f'{host}.xplane.pb')
        for host in ('host1', 'host2')
    ]
    for asset_path in asset_paths:
      epath.Path(asset_path).touch()

    with (
        mock.patch.object(
            profile_plugin,
            '_convert_xspace_to_parquet',
            autospec=True,
            side_effect=_write_fake_parquet,
        ),
        mock.patch.object(
            profile_plugin,
            '_open_hlo_ops_writer',
            autospec=True,
            side_effect=_FakeHloOpsWriter,
        ),
        mock.patch.object(
            profile_plugin,
            '_append_hlo_ops_to_writer',
            autospec=True,
        ),
    ):
      self.plugin._generate_cache_task(
          asset_paths=asset_paths,
          tool_list=['events_db'],
          params={'session_path': session_path},
          session_path=session_path,
      )

    self.mock_xspace_to_tool_data.assert_not_called()
    self.assertCountEqual(
        [p.name for p in epath.Path(session_path).glob('*.events.parquet')],
        ['host1.events.parquet', 'host2.events.parquet'],
    )

  def test_generate_cache_task_writes_cache_version_before_non_events_db_tools(
      self,
  ):
    session_path = self.create_tempdir().full_path
    asset_paths = [os.path.join(session_path, 'host1.xplane.pb')]
    epath.Path(asset_paths[0]).touch()
    call_order: list[str] = []

    def fake_write_version(plugin, run_dir):
      del plugin, run_dir  # Unused.
      call_order.append('write_cache_version')

    def fake_convert(paths, tool, params):
      del paths, params  # Unused.
      call_order.append(tool)
      return ('data', 'application/json')

    self.mock_write_cache_version_file.side_effect = fake_write_version
    self.mock_xspace_to_tool_data.side_effect = fake_convert

    self.plugin._generate_cache_task(
        asset_paths=asset_paths,
        tool_list=['overview_page', 'trace_viewer@'],
        params={'session_path': session_path},
        session_path=session_path,
    )

    self.assertEqual(
        call_order,
        ['write_cache_version', 'overview_page', 'trace_viewer@'],
    )

  def test_generate_cache_task_runs_events_db_before_writing_cache_version(
      self,
  ):
    session_path = self.create_tempdir().full_path
    asset_paths = [os.path.join(session_path, 'host1.xplane.pb')]
    epath.Path(asset_paths[0]).touch()
    call_order: list[str] = []

    def fake_events_db(**kwargs):
      del kwargs  # Unused.
      call_order.append('events_db')

    def fake_write_version(plugin, run_dir):
      del plugin, run_dir  # Unused.
      call_order.append('write_cache_version')

    def fake_convert(paths, tool, params):
      del paths, params  # Unused.
      call_order.append(tool)
      return ('data', 'application/json')

    self.mock_write_cache_version_file.side_effect = fake_write_version
    self.mock_xspace_to_tool_data.side_effect = fake_convert

    with mock.patch.object(
        self.plugin,
        '_events_db_data_impl',
        side_effect=fake_events_db,
        autospec=True,
    ):
      self.plugin._generate_cache_task(
          asset_paths=asset_paths,
          tool_list=['overview_page', 'events_db', 'trace_viewer@'],
          params={'session_path': session_path},
          session_path=session_path,
      )

    self.assertEqual(
        call_order,
        ['events_db', 'write_cache_version', 'overview_page', 'trace_viewer@'],
    )

  def test_generate_cache_task_events_db_only_skips_direct_version_write(self):
    session_path = self.create_tempdir().full_path
    asset_paths = [os.path.join(session_path, 'host1.xplane.pb')]
    epath.Path(asset_paths[0]).touch()

    with mock.patch.object(
        self.plugin,
        '_events_db_data_impl',
        autospec=True,
    ) as mock_events_db:
      self.plugin._generate_cache_task(
          asset_paths=asset_paths,
          tool_list=['events_db'],
          params={'session_path': session_path},
          session_path=session_path,
      )

    mock_events_db.assert_called_once()
    self.mock_write_cache_version_file.assert_not_called()

  def test_generate_cache_task_clears_stale_cache_before_stamping(self):
    session_path = self.create_tempdir().full_path
    asset_paths = [os.path.join(session_path, 'host1.xplane.pb')]
    epath.Path(asset_paths[0]).touch()
    epath.Path(session_path, profile_plugin.CACHE_VERSION_FILE).write_text(
        '0.0.0'
    )
    events: list[tuple[str, bool | None]] = []

    def fake_write_version(plugin, run_dir):
      del plugin, run_dir  # Unused.
      events.append(('write_cache_version', None))

    def fake_convert(asset_paths, tool, params):
      del asset_paths  # Unused.
      events.append((tool, params.get('use_saved_result')))
      return ('data', 'application/json')

    self.mock_write_cache_version_file.side_effect = fake_write_version
    self.mock_xspace_to_tool_data.side_effect = fake_convert

    self.plugin._generate_cache_task(
        asset_paths=asset_paths,
        tool_list=['overview_page', 'trace_viewer@'],
        params={'session_path': session_path},
        session_path=session_path,
    )

    self.assertEqual(
        events,
        [
            ('overview_page', False),
            ('write_cache_version', None),
            ('trace_viewer@', True),
        ],
    )

  def test_generate_cache_task_rechecks_cache_version_on_precomputed_invalidation(
      self,
  ):
    session_path = self.create_tempdir().full_path
    asset_paths = [os.path.join(session_path, 'host1.xplane.pb')]
    epath.Path(asset_paths[0]).touch()
    epath.Path(session_path, profile_plugin.CACHE_VERSION_FILE).write_text(
        version.__version__
    )
    observed_use_saved_result: list[bool | None] = []

    def fake_convert(paths, tool, params):
      del paths, tool  # Unused.
      observed_use_saved_result.append(params.get('use_saved_result'))
      return ('data', 'application/json')

    self.mock_xspace_to_tool_data.side_effect = fake_convert

    self.plugin._generate_cache_task(
        asset_paths=asset_paths,
        tool_list=['overview_page', 'trace_viewer@'],
        params={'session_path': session_path},
        session_path=session_path,
        needs_cache_invalidation=True,
    )

    self.assertEqual(observed_use_saved_result, [None, None])
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )

  def test_generate_cache_task_stamps_version_and_invalidates_events_db_on_failure(
      self,
  ):
    session_path = self.create_tempdir().full_path
    asset_paths = [os.path.join(session_path, 'host1.xplane.pb')]
    epath.Path(asset_paths[0]).touch()
    events_db_stamp = os.path.join(
        session_path, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    )
    epath.Path(events_db_stamp).write_text(
        str(profile_plugin._EVENTS_DB_CACHE_VERSION)
    )
    self.mock_xspace_to_tool_data.return_value = ('data', 'application/json')

    with mock.patch.object(
        self.plugin,
        '_events_db_data_impl',
        side_effect=OSError('parquet write failed'),
        autospec=True,
    ):
      self.plugin._generate_cache_task(
          asset_paths=asset_paths,
          tool_list=['events_db', 'overview_page'],
          params={'session_path': session_path},
          session_path=session_path,
      )

    self.assertFalse(os.path.exists(events_db_stamp))
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )

  def test_generate_cache_task_releases_pending_events_db_key(self):
    session_path = self.create_tempdir().full_path
    asset_paths = [os.path.join(session_path, 'host1.xplane.pb')]
    epath.Path(asset_paths[0]).touch()
    pending_key = profile_plugin._events_db_session_key(session_path)
    self.plugin._pending_events_db_sessions[pending_key] = 2

    with mock.patch.object(
        self.plugin,
        '_events_db_data_impl',
        side_effect=[None, OSError('parquet write failed')],
        autospec=True,
    ):
      self.plugin._generate_cache_task(
          asset_paths=asset_paths,
          tool_list=['events_db'],
          params={'session_path': session_path},
          session_path=session_path,
          events_db_pending_key=pending_key,
      )
      self.assertTrue(
          self.plugin._has_active_or_pending_events_db(session_path)
      )

      self.plugin._generate_cache_task(
          asset_paths=asset_paths,
          tool_list=['events_db'],
          params={'session_path': session_path},
          session_path=session_path,
          events_db_pending_key=pending_key,
      )
      self.assertFalse(
          self.plugin._has_active_or_pending_events_db(session_path)
      )

  def test_generate_cache_task_defers_events_db_version_write_on_invalidation(
      self,
  ):
    session_path = self.create_tempdir().full_path
    asset_paths = [os.path.join(session_path, 'host1.xplane.pb')]
    epath.Path(asset_paths[0]).touch()
    epath.Path(session_path, 'ALL_HOSTS.op_stats_v2.pb').write_text('stale')
    self.mock_xspace_to_tool_data.side_effect = OSError('conversion failed')

    with mock.patch.object(
        self.plugin,
        '_events_db_data_impl',
        autospec=True,
    ) as mock_events_db:
      self.plugin._generate_cache_task(
          asset_paths=asset_paths,
          tool_list=['events_db', 'overview_page'],
          params={'session_path': session_path},
          session_path=session_path,
      )

    mock_events_db.assert_called_once_with(
        run_dir=session_path,
        run=session_path,
        use_saved_result=True,
        defer_session_cache_version=True,
    )
    self.mock_write_cache_version_file.assert_not_called()

  def test_events_db_data_impl_defers_session_cache_version_on_local_dir(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').write_bytes(b'')
    epath.Path(session_path, 'ALL_HOSTS.op_stats_v2.pb').write_text('stale')

    with mock.patch.object(
        profile_plugin, '_rebuild_hlo_ops_aggregate', autospec=True
    ):
      self.plugin._events_db_data_impl(
          run_dir=session_path,
          run=session_path,
          use_saved_result=True,
          defer_session_cache_version=True,
      )

    self.mock_write_cache_version_file.assert_not_called()
    self.assertTrue(
        os.path.exists(
            os.path.join(
                session_path, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
            )
        )
    )


def _get_response_data(response: wrappers.Response) -> bytes:
  try:
    return gzip.decompress(response.get_data())
  except OSError:
    return response.get_data()


class GenerateCacheImplTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.logdir = self.create_tempdir().full_path
    self.multiplexer = plugin_event_multiplexer.EventMultiplexer()
    self.multiplexer.AddRunsFromDirectory(self.logdir)

    # Patch dependencies
    self.mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(
            convert, 'xspace_to_tool_data', autospec=True, spec_set=True
        )
    )
    self.mock_write_cache_version_file = self.enter_context(
        mock.patch.object(
            profile_plugin.ProfilePlugin,
            '_write_cache_version_file',
            autospec=True,
            spec_set=True,
        )
    )
    self.mock_runs_imp = self.enter_context(
        mock.patch.object(
            profile_plugin.ProfilePlugin,
            'runs_imp',
            autospec=True,
            spec_set=True,
        )
    )
    self.mock_run_tools_imp = self.enter_context(
        mock.patch.object(
            profile_plugin.ProfilePlugin,
            'run_tools_imp',
            autospec=True,
            spec_set=True,
        )
    )
    self.mock_executor = mock.create_autospec(
        concurrent.futures.ThreadPoolExecutor, instance=True, spec_set=True
    )
    self.mock_submit = self.mock_executor.submit

    # Instance of the plugin to test
    self.plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=self.mock_xspace_to_tool_data,
        cache_generation_executor=self.mock_executor,
    )

    # Default mock behaviors
    self.mock_runs_imp.return_value = ['test_run']
    self.mock_run_tools_imp.return_value = ['overview_page', 'trace_viewer@']

  def test_generate_cache_rejects_get_request(self):
    request = wrappers.Request.from_values(method='GET')

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 405)
    self.assertEqual(response.headers.get('Allow'), 'POST')

    client = werkzeug_test.Client(
        self.plugin.generate_cache_route, wrappers.Response
    )
    route_resp = client.get('/generate_cache?session_path=/tmp/session')
    self.assertEqual(route_resp.status_code, 405)
    self.assertEqual(route_resp.headers.get('Allow'), 'POST')

  def test_generate_cache_route_enforces_post_and_origin_for_subclass(self):
    class SubclassPlugin(profile_plugin.ProfilePlugin):

      def _generate_cache_impl(self, request):
        del request
        return profile_plugin.respond(
            {'status': 'ACCEPTED'}, 'application/json', code=202
        )

    context = utils.base_plugin.TBContext(
        logdir=self.logdir,
        multiplexer=self.multiplexer,
        data_provider=None,
        flags=utils._FakeFlags(self.logdir),
    )
    sub_plugin = SubclassPlugin(context)
    client = werkzeug_test.Client(
        sub_plugin.generate_cache_route, wrappers.Response
    )

    get_response = client.get('/generate_cache?session_path=/tmp/session')
    self.assertEqual(get_response.status_code, 405)
    self.assertEqual(get_response.headers.get('Allow'), 'POST')

    cross_response = client.post(
        '/generate_cache?session_path=/tmp/session',
        headers={'Sec-Fetch-Site': 'cross-site'},
    )
    self.assertEqual(cross_response.status_code, 403)

    ok_response = client.post('/generate_cache?session_path=/tmp/session')
    self.assertEqual(ok_response.status_code, 202)

  @parameterized.named_parameters(
      dict(
          testcase_name='sec_fetch_site_cross_site',
          headers={'Sec-Fetch-Site': 'cross-site'},
      ),
      dict(
          testcase_name='cross_origin_header',
          headers={
              'Host': 'localhost:8791',
              'Origin': 'https://evil.example.com',
          },
      ),
      dict(
          testcase_name='malformed_ipv6_origin',
          headers={'Host': 'localhost:8791', 'Origin': 'http://[::1'},
      ),
      dict(
          testcase_name='malformed_ipv6_referer',
          headers={'Host': 'localhost:8791', 'Referer': 'http://[not-an-ip]'},
      ),
  )
  def test_generate_cache_rejects_cross_origin_request(self, headers):
    session_path = self.create_tempdir().full_path
    request = wrappers.Request.from_values(
        method='POST',
        query_string=f'session_path={session_path}',
        headers=headers,
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 403)
    self.mock_submit.assert_not_called()

  def test_generate_cache_fails_if_session_path_missing(self):
    request = wrappers.Request.from_values(method='POST', query_string='')

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 400)
    self.assertIn(
        b'Missing "session_path" parameter', _get_response_data(response)
    )

  def test_generate_cache_fails_if_no_xplane_files_found(self):
    session_path = self.create_tempdir().full_path
    request = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 404)
    self.assertIn(b'No XPlane files found', _get_response_data(response))

  @parameterized.named_parameters(
      dict(
          testcase_name='no_runs',
          runs_imp_return=[],
          expected_message=(
              b'Expected exactly one run for the provided session_path, but'
              b' found 0: [].'
          ),
      ),
      dict(
          testcase_name='multiple_runs',
          runs_imp_return=['run1', 'run2'],
          expected_message=(
              b'Expected exactly one run for the provided session_path, but'
              b" found 2: ['run1', 'run2']."
          ),
      ),
  )
  def test_generate_cache_fails_if_runs_is_not_one(
      self, runs_imp_return, expected_message
  ):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_runs_imp.return_value = runs_imp_return
    request = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 400)
    self.assertIn(expected_message, _get_response_data(response))

  def test_generate_cache_fails_if_no_valid_tools_to_cache(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = ['unsupported_tool']
    request = wrappers.Request.from_values(
        method='POST',
        query_string=f'session_path={session_path}&tools=unsupported_tool',
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 400)
    self.assertIn(b'No valid XPlane tools', _get_response_data(response))

  def test_generate_cache_maps_run_not_found_to_404(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.side_effect = profile_plugin.RunNotFoundError(
        'Run not found'
    )
    request = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 404)
    self.assertEqual(_get_response_data(response), b'Run not found')
    self.mock_submit.assert_not_called()

  def test_generate_cache_fails_on_thread_pool_error(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_submit.side_effect = RuntimeError('Pool closed')
    request = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 500)
    self.assertIn(b'Failed to schedule task', _get_response_data(response))

  @parameterized.named_parameters(
      dict(
          testcase_name='complex_host_and_run',
          run_param='my/run/123',
          tag_param='roofline_model',
          host_param='worker-pool-1-x2y3',
          expected_filename='roofline_model_my_run_123_x2y3.csv',
      ),
      dict(
          testcase_name='simple_host_and_run',
          run_param='clean_run',
          tag_param='trace_viewer',
          host_param='localhost',
          expected_filename='trace_viewer_clean_run_localhost.csv',
      ),
  )
  @mock.patch.object(
      convert, 'json_to_csv_string', return_value='col1\nval1', autospec=True
  )
  def testDataCsvRoute_ContentDisposition(
      self,
      _,
      run_param,
      tag_param,
      host_param,
      expected_filename,
  ):
    """Tests that the CSV download route sets the correct filename."""
    self.plugin.data_impl = mock.create_autospec(
        self.plugin.data_impl, return_value=({}, 'application/json', None)
    )

    server = werkzeug_test.Client(self.plugin.data_csv_route, wrappers.Response)
    response = server.get(f'?run={run_param}&tag={tag_param}&host={host_param}')

    self.assertEqual(response.status_code, 200)
    self.assertEqual(response.headers.get('Content-Type'), 'text/csv')

    self.assertIn(
        f'filename="{expected_filename}"',
        response.headers.get('Content-Disposition', ''),
    )

  def test_generate_cache_fails_on_os_error(self):
    """Verifies that an OSError during file listing returns a 500 status code."""
    session_path = self.create_tempdir().full_path
    request = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )

    with mock.patch.object(
        self.plugin,
        '_get_xplane_basenames',
        side_effect=OSError('Disk error'),
        autospec=True,
    ):
      response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 500)
    self.assertIn(b'Error listing files', _get_response_data(response))

  @parameterized.named_parameters(
      dict(
          testcase_name='default_tools',
          tools_param=None,
          available_tools=['overview_page', 'trace_viewer@'],
          expected_submitted_tools=['overview_page', 'trace_viewer@'],
      ),
      dict(
          testcase_name='whitespace_tools',
          tools_param=' overview_page , trace_viewer@ ',
          available_tools=['overview_page', 'trace_viewer@'],
          expected_submitted_tools=['overview_page', 'trace_viewer@'],
      ),
      dict(
          testcase_name='unavailable_tools_are_skipped',
          tools_param='overview_page,trace_viewer@,graph_viewer',
          available_tools=['overview_page', 'graph_viewer'],
          expected_submitted_tools=['overview_page', 'graph_viewer'],
      ),
      dict(
          testcase_name='specific_tools_are_submitted',
          tools_param='overview_page',
          available_tools=[
              'overview_page',
              'trace_viewer@',
              'input_pipeline_analyzer',
          ],
          expected_submitted_tools=['overview_page'],
      ),
  )
  def test_generate_cache_impl_submits_correct_tools(
      self,
      tools_param: str | None,
      available_tools: list[str],
      expected_submitted_tools: list[str],
  ):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = available_tools
    query = f'session_path={session_path}'
    if tools_param:
      query += f'&tools={tools_param}'
    request = wrappers.Request.from_values(method='POST', query_string=query)

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 202)
    response_data = json.loads(_get_response_data(response))
    self.assertEqual(response_data['status'], 'ACCEPTED')
    self.mock_submit.assert_called_once()
    _, kwargs = self.mock_submit.call_args
    self.assertEqual(kwargs['session_path'], session_path)
    self.assertCountEqual(kwargs['tool_list'], expected_submitted_tools)

  def test_generate_cache_e2e_execution_and_completion_logging(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_runs_imp.return_value = ['test_run']
    self.mock_run_tools_imp.return_value = ['overview_page', 'trace_viewer@']
    self.mock_xspace_to_tool_data.return_value = ('data', 'application/json')

    # Run with a real ThreadPoolExecutor to verify true end-to-end background
    # execution.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
      self.plugin._cache_generation_pool = pool
      request = wrappers.Request.from_values(
          method='POST', query_string=f'session_path={session_path}'
      )
      with self.assertLogs(profile_plugin.logger, level='INFO') as cm:
        response = self.plugin._generate_cache_impl(request)
        self.assertEqual(response.status_code, 202)
        pool.shutdown(wait=True)

      completion_logs = [
          log
          for log in cm.output
          if 'Completed cache generation for session' in log
      ]
      self.assertLen(completion_logs, 1)
      self.assertRegex(
          completion_logs[0],
          r'Completed cache generation for session .* in [0-9]+\.[0-9]+s for'
          r' tools:.*overview_page.*trace_viewer@',
      )
      self.mock_write_cache_version_file.assert_called_once_with(
          self.plugin, session_path
      )

  def test_generate_cache_impl_writes_cache_version_before_returning_202(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = ['overview_page', 'trace_viewer@']
    request = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 202)
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )
    self.mock_submit.assert_called_once()
    kwargs = self.mock_submit.call_args.kwargs
    self.assertIsNotNone(kwargs['write_cache_version_fn'])
    # Invoking the shared stamper from the worker is a no-op once stamped.
    kwargs['write_cache_version_fn']()
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )

  def test_generate_cache_impl_defers_cache_version_when_events_db_included(
      self,
  ):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = [
        'events_db',
        'overview_page',
        'trace_viewer@',
    ]
    request = wrappers.Request.from_values(
        method='POST',
        query_string=(
            f'session_path={session_path}&tools=events_db,overview_page'
        ),
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 202)
    self.mock_write_cache_version_file.assert_not_called()
    self.mock_submit.assert_called_once()
    kwargs = self.mock_submit.call_args.kwargs
    self.assertIsNone(kwargs['write_cache_version_fn'])
    self.assertIsNotNone(kwargs['events_db_pending_key'])

  def test_generate_cache_impl_defers_when_use_saved_result_false(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = ['overview_page', 'trace_viewer@']
    request = wrappers.Request.from_values(
        method='POST',
        query_string=f'session_path={session_path}&use_saved_result=false',
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 202)
    self.mock_write_cache_version_file.assert_not_called()
    self.mock_submit.assert_called_once()
    self.assertIsNone(
        self.mock_submit.call_args.kwargs['write_cache_version_fn']
    )

  @parameterized.named_parameters(
      ('outdated_version_file', profile_plugin.CACHE_VERSION_FILE, '0.0.0'),
      ('unversioned_op_stats', 'ALL_HOSTS.op_stats_v2.pb', 'stale'),
      ('unversioned_sstable', 'host1.SSTABLE', 'stale'),
      ('unversioned_llo_xplane', 'host1.llo_xplane.pb', 'stale'),
  )
  def test_generate_cache_impl_defers_when_stale_artifacts_exist(
      self, stale_filename, content
  ):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    epath.Path(session_path, stale_filename).write_text(content)
    self.mock_run_tools_imp.return_value = ['overview_page', 'trace_viewer@']
    request = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 202)
    self.mock_write_cache_version_file.assert_not_called()
    self.mock_submit.assert_called_once()
    kwargs = self.mock_submit.call_args.kwargs
    self.assertIsNone(kwargs['write_cache_version_fn'])
    self.assertTrue(kwargs['needs_cache_invalidation'])

  def test_generate_cache_impl_prewrites_when_run_tools_writes_hlo_and_llo(
      self,
  ):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()

    def _run_tools_writing_discovery_files(plugin, run, request):
      del plugin, run, request  # Unused.
      epath.Path(session_path, 'NO_MODULE.hlo_proto.pb').write_bytes(b'')
      epath.Path(session_path, 'host1.llo_xplane.pb').write_bytes(b'')
      return ['overview_page', 'trace_viewer@']

    self.mock_run_tools_imp.side_effect = _run_tools_writing_discovery_files
    request = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 202)
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )
    self.mock_submit.assert_called_once()
    kwargs = self.mock_submit.call_args.kwargs
    self.assertIsNotNone(kwargs['write_cache_version_fn'])
    self.assertFalse(kwargs['needs_cache_invalidation'])

  def test_generate_cache_impl_defers_when_directory_listing_fails(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = ['overview_page', 'trace_viewer@']
    request = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )

    with mock.patch.object(
        self.plugin,
        '_get_all_basenames',
        side_effect=OSError('permission denied'),
        autospec=True,
    ):
      response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 202)
    self.mock_write_cache_version_file.assert_not_called()
    self.mock_submit.assert_called_once()
    kwargs = self.mock_submit.call_args.kwargs
    self.assertIsNone(kwargs['write_cache_version_fn'])
    self.assertTrue(kwargs['needs_cache_invalidation'])

  def test_needs_cache_invalidation_fails_closed_on_listing_error(self):
    session_path = self.create_tempdir().full_path
    mock_fs = mock.create_autospec(
        profile_io.LocalFileSystem, instance=True, spec_set=True
    )
    mock_fs.get_all_basenames.side_effect = OSError('unreadable dir')
    with mock.patch.object(
        profile_io, 'get_file_system', return_value=mock_fs, autospec=True
    ):
      self.assertTrue(self.plugin._needs_cache_invalidation(session_path))
    mock_fs.get_all_basenames.assert_called_once_with(
        session_path, raise_on_error=True
    )

  def test_generate_cache_impl_defers_when_events_db_pending(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = [
        'events_db',
        'overview_page',
        'trace_viewer@',
    ]
    events_db_req = wrappers.Request.from_values(
        method='POST',
        query_string=f'session_path={session_path}&tools=events_db',
    )
    self.assertEqual(
        self.plugin._generate_cache_impl(events_db_req).status_code, 202
    )

    default_req = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )
    self.assertEqual(
        self.plugin._generate_cache_impl(default_req).status_code, 202
    )
    self.mock_write_cache_version_file.assert_not_called()
    self.assertEqual(self.mock_submit.call_count, 2)
    self.assertIsNone(
        self.mock_submit.call_args.kwargs['write_cache_version_fn']
    )

  def test_generate_cache_impl_does_not_write_cache_version_on_submit_error(
      self,
  ):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_submit.side_effect = RuntimeError('Pool closed')
    request = wrappers.Request.from_values(
        method='POST', query_string=f'session_path={session_path}'
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 500)
    self.mock_write_cache_version_file.assert_not_called()

  def test_generate_cache_impl_releases_pending_events_db_on_submit_error(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = ['events_db', 'overview_page']
    self.mock_submit.side_effect = RuntimeError('Pool closed')
    request = wrappers.Request.from_values(
        method='POST',
        query_string=f'session_path={session_path}&tools=events_db',
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 500)
    self.assertFalse(self.plugin._has_active_or_pending_events_db(session_path))


class HloModuleListImplTest(absltest.TestCase):
  """Tests the ordering of the HLO module list returned to the frontend."""

  def test_hlo_module_list_impl_sorts_module_names(self):
    plugin = utils.create_profile_plugin(
        self.create_tempdir().full_path,
        plugin_event_multiplexer.EventMultiplexer(),
    )
    # Mimics a directory listing that is not in lexicographic order.
    basenames = [
        'jit_train_step(4869159985936022652).hlo_proto.pb',
        'jit_add(8254229641153238180).hlo_proto.pb',
        'jit__where(2141868631891211743).hlo_proto.pb',
        'jit_add(3326385976583000095).hlo_proto.pb',
    ]

    with mock.patch.object(
        plugin, '_run_dir', return_value='/fake/run_dir', autospec=True
    ), mock.patch.object(
        plugin, '_get_all_basenames', return_value=basenames, autospec=True
    ):
      request = wrappers.Request.from_values(query_string='run=test_run')
      response = plugin.hlo_module_list_impl(request)

    self.assertEqual(
        response,
        'jit__where(2141868631891211743),'
        'jit_add(3326385976583000095),'
        'jit_add(8254229641153238180),'
        'jit_train_step(4869159985936022652)',
    )


class RespondCspTest(absltest.TestCase):
  """Tests Content-Security-Policy headers emitted by profile_plugin.respond."""

  def test_respond_includes_blob_worker_src_in_csp(self):
    response = profile_plugin.respond('<html></html>', 'text/html')
    csp = response.headers.get('Content-Security-Policy', '')
    self.assertIn("worker-src 'self' blob:", csp)


class NormalizeAuthorityTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('ipv4_loopback', '127.0.0.1', 'http', ('127.0.0.1', '127.0.0.1')),
      (
          'ipv4_with_port',
          '127.0.0.1:8791',
          'http',
          ('127.0.0.1', '127.0.0.1:8791'),
      ),
      ('bare_ipv6_loopback', '::1', 'http', ('::1', '[::1]')),
      (
          'bare_ipv4_mapped_ipv6',
          '::ffff:127.0.0.1',
          'http',
          ('::ffff:127.0.0.1', '[::ffff:127.0.0.1]'),
      ),
      (
          'bracketed_expanded_ipv6',
          '[0:0:0:0:0:0:0:1]',
          'http',
          ('::1', '[::1]'),
      ),
      (
          'bracketed_ipv6_with_port',
          '[::1]:8791',
          'http',
          ('::1', '[::1]:8791'),
      ),
      (
          'bracketed_ipv4_mapped_ipv6_with_port',
          '[::ffff:127.0.0.1]:8791',
          'http',
          ('::ffff:127.0.0.1', '[::ffff:127.0.0.1]:8791'),
      ),
      (
          'localhost_uppercase',
          '  LocalHost  ',
          'http',
          ('localhost', 'localhost'),
      ),
      (
          'localhost_trailing_dot',
          'localhost.',
          'http',
          ('localhost', 'localhost'),
      ),
      (
          'localhost_with_port',
          'localhost:8791',
          'http',
          ('localhost', 'localhost:8791'),
      ),
      (
          'default_http_port_80',
          'localhost:80',
          'http',
          ('localhost', 'localhost'),
      ),
      (
          'default_https_port_443',
          'localhost:443',
          'https',
          ('localhost', 'localhost'),
      ),
      (
          'port_443_on_http_kept',
          'localhost:443',
          'http',
          ('localhost', 'localhost:443'),
      ),
  )
  def test_normalizes_valid_authorities(self, authority, scheme, expected):
    self.assertEqual(
        profile_plugin.normalize_authority(authority, scheme), expected
    )

  def test_defaults_scheme_to_http(self):
    self.assertEqual(
        profile_plugin.normalize_authority('localhost:80'),
        ('localhost', 'localhost'),
    )

  @parameterized.named_parameters(
      ('empty', ''),
      ('whitespace_only', '   '),
      ('unbracketed_expanded_ipv6_with_port', '0:0:0:0:0:0:0:1:8791'),
      ('unbracketed_ipv4_mapped_ipv6_with_port', '::ffff:127.0.0.1:8791'),
      ('bracketed_ipv4_with_port', '[127.0.0.1]:8791'),
      ('bracketed_ipv4_without_port', '[127.0.0.1]'),
      ('bracketed_hostname', '[localhost]:8791'),
      ('trailing_colon', 'localhost:'),
      ('userinfo', 'user@localhost:8791'),
      ('non_numeric_port', '127.0.0.1:notaport'),
      ('bool_true', True),
      ('bool_false', False),
      ('none_input', None),
      ('int_input', 8791),
  )
  def test_rejects_invalid_authorities(self, authority):
    self.assertIsNone(profile_plugin.normalize_authority(authority))


class CaptureRouteAndToolNormalizationTest(absltest.TestCase):
  """Tests capture_route_impl validation/forwarding and tool normalization."""

  def setUp(self):
    super().setUp()
    self.logdir = self.create_tempdir().full_path
    self.multiplexer = plugin_event_multiplexer.EventMultiplexer()
    self.plugin = utils.create_profile_plugin(self.logdir, self.multiplexer)

  def test_capture_route_rejects_missing_service_addr_with_json_400(self):
    """Verifies empty service_addr returns HTTP 400 JSON error."""
    request = wrappers.Request.from_values(
        method='POST',
        query_string='service_addr=%20%20&duration=1000',
    )
    response = self.plugin.capture_route_impl(request)
    self.assertEqual(response.status_code, 400)
    payload = json.loads(_get_response_data(response))
    self.assertIn('service_addr is required', payload['error'])

  def test_capture_route_rejects_invalid_or_nonpositive_numbers_with_400(self):
    """Verifies malformed, non-positive, or out-of-int32 params return 400."""
    for query in (
        'service_addr=localhost:8466&duration=null',
        'service_addr=localhost:8466&duration=0',
        'service_addr=localhost:8466&duration=-5',
        'service_addr=localhost:8466&duration=3000000000',
        'service_addr=localhost:8466&num_retry=-1',
        'service_addr=localhost:8466&num_retry=2147483647',
        'service_addr=localhost:8466&host_tracer_level=-1',
        'service_addr=localhost:8466&device_tracer_level=-1',
        'service_addr=localhost:8466&python_tracer_level=-1',
        'service_addr=localhost:8466&host_tracer_level=3000000000',
        'service_addr=localhost:8466&delay=-10',
        'service_addr=localhost:8466&tracemark_upper=3000000000',
    ):
      with self.subTest(query=query):
        request = wrappers.Request.from_values(
            method='POST', query_string=query
        )
        response = self.plugin.capture_route_impl(request)
        self.assertEqual(response.status_code, 400)
        payload = json.loads(_get_response_data(response))
        self.assertIn('error', payload)

  def test_capture_route_rejects_path_traversal_options_with_400(self):
    """Verifies session_id and override_hostnames reject path traversal."""
    for query in (
        'service_addr=localhost:8466&session_id=../escape',
        'service_addr=localhost:8466&session_id=a/b',
        'service_addr=localhost:8466&session_id=..',
        'service_addr=localhost:8466&session_id=.',
        'service_addr=localhost:8466&session_id=',
        'service_addr=localhost:8466&override_hostnames=w0,../escape',
        'service_addr=localhost:8466&override_hostnames=w0,a%5Cb',
        'service_addr=localhost:8466&override_hostnames=w0,',
        'service_addr=localhost:8466&override_hostname=../escape',
    ):
      with self.subTest(query=query):
        request = wrappers.Request.from_values(
            method='POST', query_string=query
        )
        response = self.plugin.capture_route_impl(request)
        self.assertEqual(response.status_code, 400)
        payload = json.loads(_get_response_data(response))
        self.assertIn('error', payload)

  def test_capture_route_forwards_extra_options_and_defaults_blank_numbers(
      self,
  ):
    """Verifies defaults, string-option preservation, and delay_ms guard."""
    request = wrappers.Request.from_values(
        method='POST',
        query_string=(
            'service_addr=grpc://127.0.0.1:8466&duration=&num_retry=&delay='
            '&delay_ms=-5&session_id=20261118&tpu_trace_mode=1'
            '&tpu_tc_perf_counter_sampling_options=123'
            '&override_hostname=worker0&override_hostnames=worker0,worker1'
            '&enable_hlo_proto=true&disable_flag=false&custom_level=3'
        ),
    )
    with mock.patch.object(
        profile_plugin,
        '_pywrap_profiler_plugin',
        autospec=True,
    ) as mock_pywrap:
      response = self.plugin.capture_route_impl(request)

    self.assertEqual(response.status_code, 200)
    payload = json.loads(_get_response_data(response))
    self.assertIn('result', payload)
    mock_pywrap.trace.assert_called_once_with(
        '127.0.0.1:8466',
        str(self.logdir),
        None,
        True,
        1000,
        1,
        {
            'host_tracer_level': 2,
            'device_tracer_level': 1,
            'python_tracer_level': 0,
            'delay_ms': 0,
            'session_id': '20261118',
            'tpu_trace_mode': '1',
            'tpu_tc_perf_counter_sampling_options': '123',
            'override_hostname': 'worker0',
            'override_hostnames': 'worker0,worker1',
            'enable_hlo_proto': True,
            'disable_flag': False,
            'custom_level': 3,
        },
    )

  def test_data_impl_normalizes_hlo_op_stats_and_forwards_show_zeros(self):
    """Verifies hlo_op_stats maps to hlo_stats and show_zeros is forwarded."""
    generate_testdata(self.logdir)
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace = mock.MagicMock(
        return_value=('{"rows":[]}', 'application/json')
    )
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace,
    )

    hlo_req = utils.make_data_request(
        utils.DataRequestOptions(run='foo', tool='hlo_op_stats', host='host1')
    )
    data, _, _ = plugin.data_impl(hlo_req)
    self.assertEqual(data, '{"rows":[]}')
    self.assertEqual(mock_xspace.call_args.args[1], 'hlo_stats')

    mock_xspace.reset_mock()
    pc_req = utils.make_data_request(
        utils.DataRequestOptions(run='foo', tool='perf_counters', host='host1')
    )
    pc_req.args['show_zeros'] = '1'
    plugin.data_impl(pc_req)
    self.assertIs(mock_xspace.call_args.args[2]['show_zeros'], True)

    mock_xspace.reset_mock()
    pc_req.args['show_zeros'] = '0'
    plugin.data_impl(pc_req)
    self.assertIs(mock_xspace.call_args.args[2]['show_zeros'], False)


class _FakeFs:
  """Minimal fsspec-like filesystem fake for generate_runs() tests."""

  def __init__(self, glob_paths):
    self._glob_paths = tuple(glob_paths)
    self.glob_patterns = []

  def glob(self, pattern):
    self.glob_patterns.append(pattern)
    return list(self._glob_paths)

  def isdir(self, path):
    del path
    return True


class RunAndModulePathValidationTest(parameterized.TestCase):

  def _patch_remote_gcs_fs(
      self, gcs_logdir, relative_plugin_dirs, existing_paths, list_assets_fn
  ):
    logdir_path = epath.Path(gcs_logdir)
    glob_prefix = str(logdir_path)
    if '://' in glob_prefix:
      glob_prefix = glob_prefix.split('://', 1)[1]
    existing_epaths = {epath.Path(path) for path in existing_paths}
    fake_fs = _FakeFs(
        [f'{glob_prefix}/{rel_dir}' for rel_dir in relative_plugin_dirs]
    )
    self.enter_context(
        mock.patch.object(
            type(logdir_path),
            'is_dir',
            autospec=True,
            side_effect=lambda path: path in existing_epaths,
        )
    )
    self.enter_context(
        mock.patch.object(
            profile_plugin.etils.epath.backend.fsspec_backend,
            'fs',
            autospec=True,
            return_value=fake_fs,
        )
    )
    self.enter_context(
        mock.patch.object(
            profile_plugin.plugin_asset_util,
            'ListAssets',
            autospec=True,
            side_effect=list_assets_fn,
        )
    )
    return fake_fs

  def _create_all_route_clients(self, plugin):
    return (
        (
            'run_tools',
            werkzeug_test.Client(plugin.run_tools_route, wrappers.Response),
            {},
        ),
        (
            'hosts',
            werkzeug_test.Client(plugin.hosts_route, wrappers.Response),
            {'tag': 'overview_page'},
        ),
        (
            'module_list',
            werkzeug_test.Client(
                plugin.hlo_module_list_route, wrappers.Response
            ),
            {},
        ),
        (
            'data',
            werkzeug_test.Client(plugin.data_route, wrappers.Response),
            {'tag': 'overview_page'},
        ),
        (
            'data_csv',
            werkzeug_test.Client(plugin.data_csv_route, wrappers.Response),
            {'tag': 'overview_page'},
        ),
    )

  def _write_xplane(self, directory, filename='host0.xplane.pb'):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, filename), 'wb') as f:
      f.write(b'xplane')

  def test_run_dir_rejects_invalid_run_parameters(self):
    base_dir = self.create_tempdir().full_path
    logdir = os.path.join(base_dir, 'logs')
    outside = os.path.join(base_dir, 'outside')
    outside_run = os.path.join(base_dir, 'plugins', 'profile', 'outside_run')
    os.makedirs(logdir)
    self._write_xplane(os.path.join(outside, 'plugins', 'profile', 'r1'))
    self._write_xplane(outside_run)

    plugin = utils.create_profile_plugin(logdir)
    invalid_runs = (
        '..',
        '.',
        '../outside_run',
        'a/../b',
        '/etc/probe',
        '//etc/probe',
        f'{outside}/r1',
        'a\\b',
        'run\x00evil',
        'gs://bucket/r1',
        'file:///etc',
        'C:',
        'C:evil',
        'C:/evil',
        'a//b',
    )

    for bad_run in invalid_runs:
      with self.subTest(bad_run=bad_run):
        with self.assertRaisesRegex(
            profile_plugin.InvalidParameterError, 'Invalid "run" parameter'
        ):
          plugin._run_dir(bad_run)
        self._assert_all_routes_return_status(
            plugin,
            {'run': bad_run},
            400,
            expected_body_substr=b'Invalid "run" parameter',
        )

    for external_dir in (
        os.path.join(outside, 'plugins', 'profile', 'r1'),
        outside_run,
    ):
      self.assertFalse(
          os.path.exists(
              os.path.join(external_dir, profile_plugin.CACHE_VERSION_FILE)
          )
      )
      self.assertFalse(
          os.path.exists(
              os.path.join(
                  external_dir, profile_plugin.ToolsCache.CACHE_FILE_NAME
              )
          )
      )

  def _setup_symlink_escape_fixture(self):
    base_dir = self.create_tempdir().full_path
    logdir = os.path.join(base_dir, 'logs')
    outside = os.path.join(base_dir, 'outside')
    outside_run_dir = os.path.join(outside, 'secret_run')
    outside_tb_dir = os.path.join(outside, 'secret_tb')
    self._write_xplane(outside_run_dir)
    self._write_xplane(os.path.join(outside_tb_dir, 'plugins', 'profile', 'r1'))

    plugin_dir = os.path.join(logdir, 'plugins', 'profile')
    valid_run_dir = os.path.join(plugin_dir, 'valid_run')
    os.makedirs(valid_run_dir)
    os.symlink(
        os.path.join(outside_run_dir, 'host0.xplane.pb'),
        os.path.join(valid_run_dir, 'host0.xplane.pb'),
    )
    os.symlink(outside_run_dir, os.path.join(plugin_dir, 'symlink_run'))
    os.symlink(
        os.path.join(outside, 'missing_run'),
        os.path.join(plugin_dir, 'dangling_run'),
    )
    os.symlink(outside_tb_dir, os.path.join(logdir, 'tb_sub'))
    return logdir, valid_run_dir, outside_run_dir

  def _assert_all_routes_return_status(
      self,
      plugin,
      query_params,
      expected_status,
      *,
      expected_body=None,
      expected_body_substr=None,
      forbidden_body_substr=None,
  ):
    for route_name, client, extra_query in self._create_all_route_clients(
        plugin
    ):
      with self.subTest(route=route_name):
        resp = client.get('/', query_string={**query_params, **extra_query})
        self.assertEqual(resp.status_code, expected_status)
        body = _get_response_data(resp)
        if expected_body is not None:
          self.assertEqual(body, expected_body)
        if expected_body_substr is not None:
          self.assertIn(expected_body_substr, body)
        if forbidden_body_substr is not None:
          self.assertNotIn(forbidden_body_substr, body)

  def test_generate_runs_skips_symlink_escapes_and_allows_symlinked_files(self):
    logdir, _, _ = self._setup_symlink_escape_fixture()
    plugin = utils.create_profile_plugin(logdir)

    self.assertEqual(list(plugin.generate_runs()), ['valid_run'])

    hosts_client = werkzeug_test.Client(plugin.hosts_route, wrappers.Response)
    valid_resp = hosts_client.get(
        '/', query_string={'run': 'valid_run', 'tag': 'overview_page'}
    )
    self.assertEqual(valid_resp.status_code, 200)
    self.assertEqual(
        json.loads(_get_response_data(valid_resp)), [{'hostname': 'host0'}]
    )

  @parameterized.named_parameters(
      ('symlink_run', 'symlink_run'),
      ('dangling_run', 'dangling_run'),
      ('symlink_tb_subdir', 'tb_sub/r1'),
  )
  def test_run_dir_rejects_symlink_escapes(self, escaped_run):
    logdir, _, _ = self._setup_symlink_escape_fixture()
    plugin = utils.create_profile_plugin(logdir)

    with self.assertRaisesRegex(
        profile_plugin.InvalidParameterError, 'Invalid "run" parameter'
    ):
      plugin._run_dir(escaped_run)
    self._assert_all_routes_return_status(
        plugin,
        {'run': escaped_run},
        400,
        expected_body_substr=b'Invalid "run" parameter',
    )

  def test_run_dir_rejects_symlinked_plugin_directory(self):
    base_dir = self.create_tempdir().full_path
    outside_profile_dir = os.path.join(base_dir, 'outside', 'secret_profile')
    self._write_xplane(os.path.join(outside_profile_dir, 'r1'))
    logdir = os.path.join(base_dir, 'logs_symlink_profile')
    os.makedirs(os.path.join(logdir, 'plugins'))
    os.symlink(outside_profile_dir, os.path.join(logdir, 'plugins', 'profile'))

    plugin = utils.create_profile_plugin(logdir)
    self.assertEmpty(list(plugin.generate_runs()))
    with self.assertRaisesRegex(
        profile_plugin.InvalidParameterError, 'Invalid "run" parameter'
    ):
      plugin._run_dir('r1')
    self._assert_all_routes_return_status(
        plugin,
        {'run': 'r1'},
        400,
        expected_body_substr=b'Invalid "run" parameter',
    )

  def test_run_dir_rejects_post_cache_symlink_swap(self):
    logdir, valid_run_dir, outside_run_dir = (
        self._setup_symlink_escape_fixture()
    )
    plugin = utils.create_profile_plugin(logdir)

    self.assertEqual(list(plugin.generate_runs()), ['valid_run'])
    self.assertIn('valid_run', plugin._run_to_profile_run_dir)

    shutil.rmtree(valid_run_dir)
    os.symlink(outside_run_dir, valid_run_dir)
    with self.assertRaisesRegex(
        profile_plugin.InvalidParameterError, 'Invalid "run" parameter'
    ):
      plugin._run_dir('valid_run')
    self._assert_all_routes_return_status(
        plugin,
        {'run': 'valid_run'},
        400,
        expected_body_substr=b'Invalid "run" parameter',
    )

  @parameterized.named_parameters(
      ('gcs_uri', 'gs://other-bucket/r1'),
      ('file_localhost', 'file://localhost/etc'),
      ('file_outside_local', 'file:///tmp/other'),
  )
  def test_run_dir_rejects_cached_uri_under_local_logdir(self, cached_uri):
    logdir = self.create_tempdir().full_path
    plugin = utils.create_profile_plugin(logdir)
    plugin._run_to_profile_run_dir['cached_run'] = cached_uri

    with self.assertRaisesRegex(
        profile_plugin.InvalidParameterError, 'Invalid "run" parameter'
    ):
      plugin._run_dir('cached_run')

  @parameterized.named_parameters(
      ('file_uri', 'file:///tmp/other'),
      ('file_localhost', 'file://localhost/etc'),
      ('local_path', '/tmp/other'),
  )
  def test_run_dir_rejects_unsafe_cached_entries_without_logdir(
      self, cached_path
  ):
    plugin = utils.create_profile_plugin(
        '', plugin_event_multiplexer.EventMultiplexer()
    )
    plugin._run_to_profile_run_dir['cached_run'] = cached_path

    with self.assertRaisesRegex(
        profile_plugin.InvalidParameterError, 'Invalid "run" parameter'
    ):
      plugin._run_dir('cached_run')

  def test_run_dir_allows_cached_remote_uri_without_logdir(self):
    plugin = utils.create_profile_plugin(
        '', plugin_event_multiplexer.EventMultiplexer()
    )
    plugin._run_to_profile_run_dir['gcs_run'] = 'gs://bucket/run1'
    self.assertEqual(plugin._run_dir('gcs_run'), 'gs://bucket/run1')

  def test_file_uri_logdir_normalizes_and_enforces_symlink_containment(self):
    logdir, valid_run_dir, _ = self._setup_symlink_escape_fixture()
    plugin = utils.create_profile_plugin(
        f'file://{logdir}', plugin_event_multiplexer.EventMultiplexer()
    )

    self.assertEqual(list(plugin.generate_runs()), ['valid_run'])
    self.assertEqual(plugin._run_dir('valid_run'), valid_run_dir)

    plugin._run_to_profile_run_dir.clear()
    self.assertEqual(plugin._run_dir('valid_run'), valid_run_dir)
    with self.assertRaisesRegex(
        profile_plugin.InvalidParameterError, 'Invalid "run" parameter'
    ):
      plugin._run_dir('symlink_run')
    self._assert_all_routes_return_status(
        plugin,
        {'run': 'symlink_run'},
        400,
        expected_body_substr=b'Invalid "run" parameter',
    )

  @parameterized.named_parameters(
      ('remote_host', 'file://evilhost/path'),
      ('localhost_host', 'file://localhost/tmp/logs'),
      ('unc_authority', 'file:////server/share'),
      ('backslash', 'file:///tmp/logs\\bad'),
      ('nul_byte', 'file:///tmp/logs\x00bad'),
  )
  def test_invalid_file_uri_logdir_rejected(self, bad_logdir):
    plugin = utils.create_profile_plugin(
        bad_logdir, plugin_event_multiplexer.EventMultiplexer()
    )

    self.assertEmpty(list(plugin.generate_runs()))
    with self.assertRaisesRegex(
        profile_plugin.InvalidParameterError, 'Invalid "run" parameter'
    ):
      plugin._run_dir('r1')

  def test_run_dir_accepts_valid_run_names(self):
    logdir = self.create_tempdir().full_path
    valid_runs = (
        'r1',
        'train/r1',
        'new_job/tensorboard/r1',
        'run_2026-11-20_09:00:00',
        '9:00:00',
        'run_v1.0',
        'run with spaces',
        '..leading_dots',
    )
    expected_dirs = {}
    for run_name in valid_runs:
      parts = run_name.split('/')
      tb_dir = os.path.join(logdir, *parts[:-1]) if len(parts) > 1 else logdir
      run_dir = os.path.join(tb_dir, 'plugins', 'profile', parts[-1])
      self._write_xplane(run_dir)
      expected_dirs[run_name] = run_dir

    plugin = utils.create_profile_plugin(logdir)
    for run_name, expected_dir in expected_dirs.items():
      with self.subTest(valid_run=run_name):
        self.assertEqual(plugin._run_dir(run_name), expected_dir)
    self.assertEqual(plugin._run_dir('r1/'), expected_dirs['r1'])

  @parameterized.named_parameters(
      ('root_missing', 'missing_run'),
      ('existing_subdir_missing_run', 'existing_sub/missing_run'),
      ('missing_subdir_missing_run', 'missing_sub/missing_run'),
  )
  def test_run_dir_missing_run_returns_404_without_oracle(self, missing_run):
    logdir = self.create_tempdir().full_path
    os.makedirs(os.path.join(logdir, 'existing_sub'))
    plugin = utils.create_profile_plugin(logdir)

    with self.assertRaisesRegex(
        profile_plugin.RunNotFoundError, '^Run not found$'
    ) as exc_ctx:
      plugin._run_dir(missing_run)
    self.assertIsInstance(exc_ctx.exception, FileNotFoundError)
    self.assertIsInstance(exc_ctx.exception, RuntimeError)
    self._assert_all_routes_return_status(
        plugin,
        {'run': missing_run},
        404,
        expected_body=b'Run not found',
        forbidden_body_substr=logdir.encode('utf-8'),
    )

  @parameterized.named_parameters(
      ('session_path', 'session_path'),
      ('run_path', 'run_path'),
  )
  def test_run_dir_missing_run_in_request_run_map_returns_404(
      self, query_param
  ):
    logdir = self.create_tempdir().full_path
    run_root = self.create_tempdir().full_path
    session_dir = os.path.join(run_root, 'session_a')
    self._write_xplane(session_dir)
    param_val = session_dir if query_param == 'session_path' else run_root

    plugin = utils.create_profile_plugin(logdir)
    req = wrappers.Request.from_values(
        query_string={'run': 'other_run', query_param: param_val}
    )
    with self.assertRaisesRegex(
        profile_plugin.RunNotFoundError, '^Run not found$'
    ) as exc_ctx:
      plugin._run_dir('other_run', req)
    self.assertIsInstance(exc_ctx.exception, FileNotFoundError)
    self.assertIsInstance(exc_ctx.exception, RuntimeError)
    self.assertNotIn(param_val, str(exc_ctx.exception))
    self._assert_all_routes_return_status(
        plugin,
        {'run': 'other_run', query_param: param_val},
        404,
        expected_body=b'Run not found',
        forbidden_body_substr=param_val.encode('utf-8'),
    )

  @parameterized.named_parameters(
      ('standard_gcs', 'gs://my-bucket/logs'),
      ('repeated_slash_gcs', 'gs://my-bucket//logs'),
  )
  def test_gcs_generate_runs_round_trip_with_real_epath(self, gcs_logdir):
    def fake_list_assets(run_path, plugin_name):
      del plugin_name
      if run_path == gcs_logdir:
        return ['r1', '../escaped']
      if run_path == f'{gcs_logdir}/train':
        return ['r2']
      return []

    self._patch_remote_gcs_fs(
        gcs_logdir,
        ['plugins/profile', 'train/plugins/profile'],
        {
            gcs_logdir,
            f'{gcs_logdir}/plugins/profile/r1',
            f'{gcs_logdir}/train',
            f'{gcs_logdir}/train/plugins/profile/r2',
        },
        fake_list_assets,
    )
    plugin = utils.create_profile_plugin(
        gcs_logdir, plugin_event_multiplexer.EventMultiplexer()
    )
    self.assertCountEqual(list(plugin.generate_runs()), ['r1', 'train/r2'])
    self.assertEqual(
        plugin._run_to_profile_run_dir['r1'],
        f'{gcs_logdir}/plugins/profile/r1',
    )
    self.assertEqual(
        plugin._run_to_profile_run_dir['train/r2'],
        f'{gcs_logdir}/train/plugins/profile/r2',
    )
    # Cached round-trip from generate_runs() -> _run_dir() must succeed.
    self.assertEqual(plugin._run_dir('r1'), f'{gcs_logdir}/plugins/profile/r1')
    self.assertEqual(
        plugin._run_dir('train/r2'),
        f'{gcs_logdir}/train/plugins/profile/r2',
    )
    # Collapsed-slash cached URI under a repeated-slash root is also valid.
    plugin._run_to_profile_run_dir['collapsed'] = (
        'gs://my-bucket/logs/plugins/profile/r1'
    )
    self.assertEqual(
        plugin._run_dir('collapsed'),
        'gs://my-bucket/logs/plugins/profile/r1',
    )
    # Uncached resolution must also succeed with real epath.Path.
    plugin._run_to_profile_run_dir.clear()
    self.assertEqual(plugin._run_dir('r1'), f'{gcs_logdir}/plugins/profile/r1')
    self.assertEqual(
        plugin._run_dir('train/r2'),
        f'{gcs_logdir}/train/plugins/profile/r2',
    )
    with self.assertRaisesRegex(
        profile_plugin.RunNotFoundError, '^Run not found$'
    ):
      plugin._run_dir('missing_run')

  @parameterized.named_parameters(
      ('standard_root', 'gs://my-bucket/logs', 'gs://my-bucket/logs'),
      ('trailing_slash_root', 'gs://my-bucket/logs/', 'gs://my-bucket/logs'),
      (
          'multiple_trailing_slashes_root',
          'gs://my-bucket/logs//',
          'gs://my-bucket/logs',
      ),
      ('repeated_slash_root', 'gs://my-bucket//logs', 'gs://my-bucket//logs'),
      (
          'repeated_and_trailing_slash_root',
          'gs://my-bucket//logs/',
          'gs://my-bucket//logs',
      ),
      (
          'repeated_and_multiple_trailing_slashes_root',
          'gs://my-bucket//logs//',
          'gs://my-bucket//logs',
      ),
  )
  def test_gcs_cache_hit_and_cache_miss_produce_identical_uris(
      self, gcs_logdir, expected_prefix
  ):
    def fake_list_assets(run_path, plugin_name):
      del plugin_name
      if run_path == gcs_logdir:
        return ['r1']
      if run_path == f'{expected_prefix}/train/sub':
        return ['r2']
      return []

    self._patch_remote_gcs_fs(
        gcs_logdir,
        ['plugins/profile', 'train/sub/plugins/profile'],
        {
            gcs_logdir,
            f'{expected_prefix}/plugins/profile/r1',
            f'{expected_prefix}/train/sub',
            f'{expected_prefix}/train/sub/plugins/profile/r2',
        },
        fake_list_assets,
    )
    plugin = utils.create_profile_plugin(
        gcs_logdir, plugin_event_multiplexer.EventMultiplexer()
    )
    self.assertCountEqual(list(plugin.generate_runs()), ['r1', 'train/sub/r2'])

    expected_uris = {
        'r1': f'{expected_prefix}/plugins/profile/r1',
        'train/sub/r2': f'{expected_prefix}/train/sub/plugins/profile/r2',
    }
    cached_uris = {
        run_name: plugin._run_dir(run_name) for run_name in expected_uris
    }
    plugin._run_to_profile_run_dir.clear()
    for run_name, expected_uri in expected_uris.items():
      with self.subTest(run_name=run_name):
        self.assertEqual(cached_uris[run_name], expected_uri)
        self.assertEqual(plugin._run_dir(run_name), cached_uris[run_name])

  @parameterized.named_parameters(
      ('standard_gcs', 'gs://my-bucket/logs'),
      ('repeated_slash_gcs', 'gs://my-bucket//logs'),
  )
  def test_gcs_logdir_prevents_local_and_cross_bucket_pivots(self, gcs_logdir):
    plugin = utils.create_profile_plugin(
        gcs_logdir, plugin_event_multiplexer.EventMultiplexer()
    )
    path_cls = type(epath.Path(gcs_logdir))
    with mock.patch.object(
        path_cls, 'is_dir', autospec=True, return_value=True
    ) as mock_is_dir:
      for bad_run in (
          '/tmp/outside',
          '/tmp/outside/r1',
          '../other_logs/r1',
          'file:///tmp/outside',
      ):
        with self.subTest(bad_run=bad_run):
          with self.assertRaisesRegex(
              profile_plugin.InvalidParameterError, 'Invalid "run" parameter'
          ):
            plugin._run_dir(bad_run)
      mock_is_dir.assert_not_called()

    # Cached entries outside the GCS logdir must also be rejected.
    plugin._run_to_profile_run_dir['outside_gcs'] = 'gs://other-bucket/r1'
    plugin._run_to_profile_run_dir['scheme_pivot'] = (
        's3://my-bucket/logs/plugins/profile/r1'
    )
    plugin._run_to_profile_run_dir['local_pivot'] = '/tmp/outside'
    plugin._run_to_profile_run_dir['file_pivot'] = 'file:///tmp/outside'
    for key in ('outside_gcs', 'scheme_pivot', 'local_pivot', 'file_pivot'):
      with self.subTest(cached_key=key):
        with self.assertRaisesRegex(
            profile_plugin.InvalidParameterError, 'Invalid "run" parameter'
        ):
          plugin._run_dir(key)

  def test_module_name_validation_rejects_invalid_names(self):
    logdir = self.create_tempdir().full_path
    self._write_xplane(os.path.join(logdir, 'plugins', 'profile', 'r1'))
    mock_xspace_to_tool_data = mock.create_autospec(
        convert.xspace_to_tool_data,
        return_value=('{"ok": true}', 'application/json'),
    )
    plugin = utils.create_profile_plugin(
        logdir,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )
    data_client = werkzeug_test.Client(plugin.data_route, wrappers.Response)
    data_csv_client = werkzeug_test.Client(
        plugin.data_csv_route, wrappers.Response
    )

    invalid_modules = (
        '../victim',
        'a/b',
        'a\\b',
        '..',
        '.',
        'mod\x00bad',
        'C:',
        'C:victim',
    )
    with mock.patch.object(
        plugin, '_run_dir', wraps=plugin._run_dir, autospec=True
    ) as spy_run_dir:
      for bad_module in invalid_modules:
        with self.subTest(bad_module=bad_module):
          req = wrappers.Request.from_values(
              query_string={
                  'run': 'r1',
                  'tag': 'graph_viewer',
                  'module_name': bad_module,
              }
          )
          with self.assertRaisesRegex(
              profile_plugin.InvalidParameterError,
              'Invalid "module_name" parameter',
          ):
            plugin._get_graph_viewer_options(req)
          with self.assertRaisesRegex(
              profile_plugin.InvalidParameterError,
              'Invalid "module_name" parameter',
          ):
            plugin.data_impl(req)
          for tool in ('graph_viewer', 'memory_viewer'):
            for route_name, client in (
                ('data', data_client),
                ('data_csv', data_csv_client),
            ):
              with self.subTest(route=route_name, tool=tool):
                resp = client.get(
                    '/',
                    query_string={
                        'run': 'r1',
                        'tag': tool,
                        'module_name': bad_module,
                    },
                )
                self.assertEqual(resp.status_code, 400)
                self.assertIn(
                    b'Invalid "module_name" parameter', _get_response_data(resp)
                )
      spy_run_dir.assert_not_called()
      mock_xspace_to_tool_data.assert_not_called()

  @parameterized.named_parameters(
      ('jit_with_parens', 'jit_add(3326385976583000095)'),
      ('dotted_module', 'pjit__step.1(42)'),
      ('hyphenated_module', 'my-module_v1(0)'),
      ('numeric_colon_prefix', '1:jit_add'),
      ('timestamp_colon', '9:00:00'),
      ('leading_double_colon', '::main'),
      ('empty_string', ''),
      ('omitted', None),
  )
  def test_module_name_validation_accepts_valid_names(self, valid_module):
    logdir = self.create_tempdir().full_path
    self._write_xplane(os.path.join(logdir, 'plugins', 'profile', 'r1'))
    mock_xspace_to_tool_data = mock.create_autospec(
        convert.xspace_to_tool_data,
        return_value=('{"ok": true}', 'application/json'),
    )
    plugin = utils.create_profile_plugin(
        logdir,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )
    query = {'run': 'r1', 'tag': 'graph_viewer'}
    if valid_module is not None:
      query['module_name'] = valid_module
    req = wrappers.Request.from_values(query_string=query)
    opts = plugin._get_graph_viewer_options(req)
    self.assertEqual(opts['module_name'], valid_module)
    data, content_type, _ = plugin.data_impl(req)
    self.assertEqual(data, '{"ok": true}')
    self.assertEqual(content_type, 'application/json')
    mock_xspace_to_tool_data.assert_called_once()
    self.assertEqual(
        mock_xspace_to_tool_data.call_args.args[2]['module_name'],
        valid_module,
    )

  def test_generate_runs_round_trips_nested_local_runs(self):
    logdir = self.create_tempdir().full_path
    nested_run_dir = os.path.join(
        logdir, 'new_job', 'tensorboard', 'plugins', 'profile', 'r1'
    )
    self._write_xplane(nested_run_dir)
    plugin = utils.create_profile_plugin(logdir)

    discovered = list(plugin.generate_runs())
    self.assertEqual(discovered, ['new_job/tensorboard/r1'])
    self.assertEqual(
        profile_plugin._validate_run_name(discovered[0]),
        ('new_job', 'tensorboard', 'r1'),
    )
    self.assertEqual(plugin._run_dir(discovered[0]), nested_run_dir)
    plugin._run_to_profile_run_dir.clear()
    self.assertEqual(plugin._run_dir(discovered[0]), nested_run_dir)

  def test_generate_runs_normalizes_local_windows_sep_to_posix(self):
    win_logdir = self.create_tempdir().full_path
    # Create a literal backslash directory on POSIX so relative_to() emits a
    # Windows-style tb_run name while remaining a valid local directory.
    win_tb_dir = os.path.join(win_logdir, 'new_job\\tensorboard')
    win_plugin_dir = os.path.join(win_tb_dir, 'plugins', 'profile')
    win_run_dir = os.path.join(win_plugin_dir, 'r2')
    self._write_xplane(win_run_dir)
    win_plugin = utils.create_profile_plugin(win_logdir)
    with (
        mock.patch.object(profile_plugin.os, 'sep', '\\'),
        mock.patch.object(
            profile_plugin.etils.epath.backend.fsspec_backend,
            'fs',
            autospec=True,
            return_value=_FakeFs([win_plugin_dir]),
        ),
        mock.patch.object(
            profile_plugin.plugin_asset_util,
            'ListAssets',
            autospec=True,
            side_effect=lambda run_path, plugin_name: (
                ['r2'] if run_path == win_tb_dir else []
            ),
        ),
    ):
      win_discovered = list(win_plugin.generate_runs())
      self.assertEqual(win_discovered, ['new_job/tensorboard/r2'])
      self.assertEqual(
          profile_plugin._validate_run_name(win_discovered[0]),
          ('new_job', 'tensorboard', 'r2'),
      )
      # Verifies the cached mapping populated by generate_runs().
      self.assertEqual(win_plugin._run_dir(win_discovered[0]), win_run_dir)

  def test_generate_runs_skips_invalid_list_assets_entries(self):
    logdir = self.create_tempdir().full_path
    valid_run_dir = os.path.join(logdir, 'plugins', 'profile', 'valid_run')
    nested_valid_dir = os.path.join(
        logdir, 'train', 'plugins', 'profile', 'nested_valid'
    )
    self._write_xplane(valid_run_dir)
    self._write_xplane(nested_valid_dir)
    self._write_xplane(os.path.join(logdir, 'plugins', 'profile', 'a', 'b'))
    self._write_xplane(os.path.join(logdir, 'plugins', 'escape'))

    invalid_entries = ['', '/', '.', '..', 'C:evil', '../escape', 'a/b']

    def fake_list_assets(run_path, plugin_name):
      del plugin_name
      if run_path == logdir:
        return [*invalid_entries, 'valid_run']
      if run_path == os.path.join(logdir, 'train'):
        return [*invalid_entries, 'nested_valid']
      return []

    plugin = utils.create_profile_plugin(logdir)
    with mock.patch.object(
        profile_plugin.plugin_asset_util,
        'ListAssets',
        autospec=True,
        side_effect=fake_list_assets,
    ):
      discovered = list(plugin.generate_runs())

    self.assertCountEqual(discovered, ['valid_run', 'train/nested_valid'])
    self.assertDictEqual(
        plugin._run_to_profile_run_dir,
        {
            'valid_run': valid_run_dir,
            'train/nested_valid': nested_valid_dir,
        },
    )
    self.assertEqual(plugin._run_dir('valid_run'), valid_run_dir)
    self.assertEqual(plugin._run_dir('train/nested_valid'), nested_valid_dir)

  def test_generate_runs_skips_unsafe_tb_run_without_listing_assets(self):
    gcs_logdir = 'gs://my-bucket/logs'
    seen_run_paths = []

    def fake_gcs_list_assets(run_path, plugin_name):
      del plugin_name
      seen_run_paths.append(run_path)
      if run_path == f'{gcs_logdir}/train':
        return ['nested_valid']
      return []

    self._patch_remote_gcs_fs(
        gcs_logdir,
        ['C:bad_tb/plugins/profile', 'train/plugins/profile'],
        {
            gcs_logdir,
            f'{gcs_logdir}/C:bad_tb/plugins/profile/r1',
            f'{gcs_logdir}/train/plugins/profile/nested_valid',
        },
        fake_gcs_list_assets,
    )
    gcs_plugin = utils.create_profile_plugin(
        gcs_logdir, plugin_event_multiplexer.EventMultiplexer()
    )
    self.assertEqual(list(gcs_plugin.generate_runs()), ['train/nested_valid'])
    self.assertNotIn(f'{gcs_logdir}/C:bad_tb', seen_run_paths)
    self.assertCountEqual(seen_run_paths, [gcs_logdir, f'{gcs_logdir}/train'])
    self.assertDictEqual(
        gcs_plugin._run_to_profile_run_dir,
        {
            'train/nested_valid': (
                f'{gcs_logdir}/train/plugins/profile/nested_valid'
            ),
        },
    )

  @parameterized.named_parameters(
      ('root_run', 'gs://my-bucket/logs', '.', 'gs://my-bucket/logs'),
      (
          'trailing_slash_root',
          'gs://my-bucket/logs/',
          'train',
          'gs://my-bucket/logs/train',
      ),
      (
          'repeated_slash_nested_windows_sep',
          'gs://my-bucket//logs',
          'new_job\\tensorboard',
          'gs://my-bucket//logs/new_job/tensorboard',
      ),
  )
  def test_tb_run_directory_normalizes_remote_uris_with_windows_sep(
      self, session_dir, run, expected
  ):
    with (
        mock.patch.object(profile_plugin.os, 'sep', '\\'),
        mock.patch.object(profile_plugin.os.path, 'join', ntpath.join),
    ):
      self.assertEqual(
          profile_plugin._tb_run_directory(session_dir, run), expected
      )

  def test_plugin_assets_uses_posix_slashes_for_remote_uris_with_windows_sep(
      self,
  ):
    gcs_logdir = 'gs://my-bucket/logs'
    seen_run_paths = []

    def fake_list_assets(run_path, plugin_name):
      del plugin_name
      seen_run_paths.append(run_path)
      if run_path == f'{gcs_logdir}/new_job/tensorboard':
        return ['r2']
      return []

    with (
        mock.patch.object(profile_plugin.os, 'sep', '\\'),
        mock.patch.object(profile_plugin.os.path, 'join', ntpath.join),
        mock.patch.object(
            profile_plugin.plugin_asset_util,
            'ListAssets',
            autospec=True,
            side_effect=fake_list_assets,
        ),
    ):
      assets = profile_plugin._plugin_assets(
          gcs_logdir,
          ['.', 'new_job\\tensorboard'],
          profile_plugin.PLUGIN_NAME,
      )

    self.assertEqual(
        seen_run_paths,
        [gcs_logdir, f'{gcs_logdir}/new_job/tensorboard'],
    )
    self.assertEqual(assets, {'.': [], 'new_job\\tensorboard': ['r2']})

  def test_generate_runs_normalizes_remote_uri_with_windows_sep(self):
    # Capture both join functions before patching os.path.join to avoid
    # recursion on Windows where os.path is ntpath; scope nt_join to '://'
    # URIs so internal epath path handling on POSIX stays unaffected.
    nt_join = ntpath.join
    real_join = os.path.join
    gcs_logdir = 'gs://my-bucket/logs'
    generated_seen_paths = []

    def windows_uri_join(first, *rest):
      if '://' in str(first):
        return nt_join(first, *rest)
      return real_join(first, *rest)

    def fake_generate_list_assets(run_path, plugin_name):
      del plugin_name
      generated_seen_paths.append(run_path)
      if run_path == f'{gcs_logdir}/new_job/tensorboard':
        return ['r2']
      return []

    fake_fs = self._patch_remote_gcs_fs(
        gcs_logdir,
        ['new_job\\tensorboard/plugins/profile'],
        {
            gcs_logdir,
            f'{gcs_logdir}/new_job/tensorboard/plugins/profile/r2',
        },
        fake_generate_list_assets,
    )
    plugin = utils.create_profile_plugin(
        gcs_logdir, plugin_event_multiplexer.EventMultiplexer()
    )
    with (
        mock.patch.object(profile_plugin.os, 'sep', '\\'),
        mock.patch.object(profile_plugin.os.path, 'join', windows_uri_join),
    ):
      self.assertEqual(list(plugin.generate_runs()), ['new_job/tensorboard/r2'])

    self.assertEqual(
        fake_fs.glob_patterns,
        [f'{gcs_logdir}/**/{profile_plugin.PLUGIN_NAME}'],
    )
    self.assertCountEqual(
        generated_seen_paths,
        [gcs_logdir, f'{gcs_logdir}/new_job/tensorboard'],
    )
    self.assertEqual(
        plugin._run_to_profile_run_dir['new_job/tensorboard/r2'],
        f'{gcs_logdir}/new_job/tensorboard/plugins/profile/r2',
    )

  def test_generate_cache_returns_400_for_invalid_session_path_run_name(self):
    base_dir = self.create_tempdir().full_path
    session_dir = os.path.join(base_dir, 't:20261130')
    self._write_xplane(session_dir)
    plugin = utils.create_profile_plugin(
        self.create_tempdir().full_path,
        plugin_event_multiplexer.EventMultiplexer(),
    )
    client = werkzeug_test.Client(
        plugin.generate_cache_route, wrappers.Response
    )

    response = client.post('/', query_string={'session_path': session_dir})

    self.assertEqual(response.status_code, 400)
    self.assertIn(b'Invalid "run" parameter', _get_response_data(response))

  def test_generate_cache_returns_404_when_run_not_found(self):
    session_dir = self.create_tempdir().full_path
    self._write_xplane(session_dir)
    plugin = utils.create_profile_plugin(
        self.create_tempdir().full_path,
        plugin_event_multiplexer.EventMultiplexer(),
    )
    client = werkzeug_test.Client(
        plugin.generate_cache_route, wrappers.Response
    )
    with mock.patch.object(
        plugin,
        'run_tools_imp',
        autospec=True,
        side_effect=profile_plugin.RunNotFoundError('Run not found'),
    ):
      response = client.post('/', query_string={'session_path': session_dir})

    self.assertEqual(response.status_code, 404)
    self.assertEqual(_get_response_data(response), b'Run not found')

  @parameterized.named_parameters(
      dict(
          testcase_name='data_route',
          route_fn=lambda p: p.data_route,
          expected_log_prefix='Failed to read profile data',
      ),
      dict(
          testcase_name='data_csv_route',
          route_fn=lambda p: p.data_csv_route,
          expected_log_prefix='CSV conversion error',
      ),
  )
  def test_data_routes_sanitize_ioerror_and_log_server_side(
      self, route_fn, expected_log_prefix
  ):
    logdir = self.create_tempdir().full_path
    run_dir = os.path.join(logdir, 'plugins', 'profile', 'r1')
    self._write_xplane(run_dir)
    plugin = utils.create_profile_plugin(logdir)
    client = werkzeug_test.Client(route_fn(plugin), wrappers.Response)

    with (
        mock.patch.object(
            plugin,
            '_get_xplane_basenames',
            autospec=True,
            side_effect=PermissionError('Permission denied'),
        ),
        self.assertLogs(profile_plugin.logger, level='ERROR') as log_ctx,
    ):
      resp = client.get('/', query_string={'run': 'r1', 'tag': 'overview_page'})

    self.assertEqual(resp.status_code, 500)
    self.assertEqual(resp.mimetype, 'text/plain')
    body = _get_response_data(resp)
    self.assertEqual(body, b'Failed to read profile data.')
    self.assertNotIn(logdir.encode('utf-8'), body)
    self.assertNotIn(run_dir.encode('utf-8'), body)
    self.assertNotIn(b'Cannot read asset directory', body)
    logged = '\n'.join(log_ctx.output)
    self.assertIn(expected_log_prefix, logged)
    self.assertIn('Cannot read asset directory', logged)
    self.assertIn(run_dir, logged)

  @parameterized.named_parameters(
      dict(
          testcase_name='data_route_value_error',
          route_fn=lambda p: p.data_route,
          error_cls=ValueError,
          error_message='Invalid module option',
          expected_status=500,
      ),
      dict(
          testcase_name='data_csv_route_value_error',
          route_fn=lambda p: p.data_csv_route,
          error_cls=ValueError,
          error_message='Invalid module option',
          expected_status=500,
      ),
      dict(
          testcase_name='data_route_timeout_error',
          route_fn=lambda p: p.data_route,
          error_cls=TimeoutError,
          error_message='Conversion timed out',
          expected_status=500,
      ),
      dict(
          testcase_name='data_csv_route_timeout_error',
          route_fn=lambda p: p.data_csv_route,
          error_cls=TimeoutError,
          error_message='Conversion timed out',
          expected_status=500,
      ),
      dict(
          testcase_name='data_route_file_not_found_error',
          route_fn=lambda p: p.data_route,
          error_cls=FileNotFoundError,
          error_message='Missing HLO file',
          expected_status=404,
      ),
      dict(
          testcase_name='data_csv_route_file_not_found_error',
          route_fn=lambda p: p.data_csv_route,
          error_cls=FileNotFoundError,
          error_message='Missing HLO file',
          expected_status=404,
      ),
  )
  def test_data_routes_preserve_non_ioerror_exception_precedence(
      self, route_fn, error_cls, error_message, expected_status
  ):
    logdir = self.create_tempdir().full_path
    self._write_xplane(os.path.join(logdir, 'plugins', 'profile', 'r1'))
    mock_xspace_to_tool_data = mock.create_autospec(
        convert.xspace_to_tool_data,
        side_effect=error_cls(error_message),
    )
    plugin = utils.create_profile_plugin(
        logdir, xspace_to_tool_data_fn=mock_xspace_to_tool_data
    )
    client = werkzeug_test.Client(route_fn(plugin), wrappers.Response)

    resp = client.get('/', query_string={'run': 'r1', 'tag': 'overview_page'})

    self.assertEqual(resp.status_code, expected_status)
    self.assertEqual(resp.mimetype, 'text/plain')
    self.assertEqual(_get_response_data(resp), error_message.encode('utf-8'))


if __name__ == '__main__':
  absltest.main()
