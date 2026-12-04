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
import json
import logging
import ntpath
import os
import shutil
import stat
import tempfile
import types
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
from xprof.convert import _pywrap_profiler_plugin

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


def _write_fake_parquet(
    input_path: str, events_path: str, perf_counters_path: str
) -> int:
  del input_path, perf_counters_path  # Unused.
  epath.Path(events_path).write_bytes(b'parquet')
  return 0


def _write_fake_parquet_with_counters(
    input_path: str, events_path: str, perf_counters_path: str
) -> int:
  del input_path  # Unused.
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

  @parameterized.named_parameters(
      ('BareXplanePb', 'xplane.pb'),
      ('DotXplanePb', '.xplane.pb'),
  )
  def testHostlessXplanePb_discoveredAndConvertedAsDefaultHost(self, filename):
    plugin_logdir = plugin_asset_util.PluginDirectory(
        self.logdir, profile_plugin.ProfilePlugin.plugin_name
    )
    hostless_dir = os.path.join(plugin_logdir, 'hostless_run')
    os.makedirs(hostless_dir)
    epath.Path(hostless_dir, filename).write_bytes(b'xplane')
    epath.Path(hostless_dir, 'xplane.riegeli').write_bytes(b'riegeli')

    tools = self.plugin.run_tools_imp(
        'hostless_run',
        self._make_request('/run_tools', 'run=hostless_run'),
    )
    self.assertIn('events_db', tools)

    data, _, _ = self.plugin.data_impl(
        self._make_request('/data', 'run=hostless_run&tag=events_db')
    )
    self.assertEqual(json.loads(data)['total_hosts'], 1)
    self.assertEqual(
        self._parquet_files(hostless_dir), ['default.events.parquet']
    )
    self.mock_convert.assert_called_once_with(
        os.path.join(hostless_dir, filename), mock.ANY, mock.ANY
    )

  def testHostlessXplanePb_explicitDefaultHostTakesPrecedence(self):
    plugin_logdir = plugin_asset_util.PluginDirectory(
        self.logdir, profile_plugin.ProfilePlugin.plugin_name
    )
    mixed_dir = os.path.join(plugin_logdir, 'mixed_default_run')
    os.makedirs(mixed_dir)
    epath.Path(mixed_dir, 'default.xplane.pb').write_bytes(b'explicit')
    epath.Path(mixed_dir, 'xplane.pb').write_bytes(b'hostless')

    self.plugin.data_impl(
        self._make_request('/data', 'run=mixed_default_run&tag=events_db')
    )

    self.mock_convert.assert_called_once_with(
        os.path.join(mixed_dir, 'default.xplane.pb'), mock.ANY, mock.ANY
    )

  def testGenerateCacheTask_regeneratesParquetFilesWithOutdatedCacheVersion(
      self,
  ):
    self.plugin.data_impl(self._events_db_request())
    epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
    ).write_text('0.0.0')
    plugin_stamp = epath.Path(self.run_dir, profile_plugin.CACHE_VERSION_FILE)
    plugin_stamp.write_text('0.0.0')
    self.mock_convert.reset_mock()

    self.plugin._generate_cache_task(
        tool_list=['events_db'],
        params={},
        base_tool_params=profile_plugin._build_base_tool_params({}),
        session_path=self.run_dir,
        run_name='xplane_run',
        hosts_by_tool={
            'events_db': (
                [profile_plugin.ALL_HOSTS],
                [
                    epath.Path(self.run_dir, f'{host}.xplane.pb')
                    for host in ('host0', 'host1')
                ],
            )
        },
    )

    self.assertEqual(self.mock_convert.call_count, 2)
    self.assertEqual(
        epath.Path(
            self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
        ).read_text(),
        str(profile_plugin._EVENTS_DB_CACHE_VERSION),
    )
    self.assertEqual(
        epath.Path(
            self.run_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
        ).read_text(),
        profile_plugin.version.__version__,
    )
    # Events DB must not overwrite the shared C++ cache_version.txt stamp.
    self.assertEqual(plugin_stamp.read_text(), '0.0.0')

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
        str(xplane_path), mock.ANY, mock.ANY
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
        input_path: str, events_path: str, perf_counters_path: str
    ) -> int:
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
        input_path: str, events_path: str, perf_counters_path: str
    ) -> int:
      del input_path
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
      ('MissingBoth', None, None),
      (
          'MissingPluginStamp',
          str(profile_plugin._EVENTS_DB_CACHE_VERSION),
          None,
      ),
      (
          'OutdatedSchema',
          str(profile_plugin._EVENTS_DB_CACHE_VERSION - 1),
          profile_plugin.version.__version__,
      ),
      (
          'OutdatedPluginVersion',
          str(profile_plugin._EVENTS_DB_CACHE_VERSION),
          '0.0.1',
      ),
      ('MalformedSchema', 'invalid', profile_plugin.version.__version__),
  )
  def testDataImpl_regeneratesOnceThenReusesWhenEventsDbCacheStampIs(
      self, schema_stamp, plugin_stamp
  ):
    # Simulate an older cache directory that has cache_version.txt and
    # *.events.parquet, but a missing, outdated, or malformed Events DB stamp.
    epath.Path(self.run_dir, profile_plugin.CACHE_VERSION_FILE).write_text(
        profile_plugin.version.__version__
    )
    if schema_stamp is not None:
      epath.Path(
          self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
      ).write_text(schema_stamp)
    if plugin_stamp is not None:
      epath.Path(
          self.run_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
      ).write_text(plugin_stamp)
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
    self.assertEqual(
        epath.Path(
            self.run_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
        ).read_text(),
        profile_plugin.version.__version__,
    )

    # Second call reuses the regenerated cache.
    self.mock_convert.reset_mock()
    self.plugin.data_impl(self._events_db_request())
    self.mock_convert.assert_not_called()

  def testDataImpl_failedConversionLeavesNoPartialOrTempFiles(self):
    def fail_after_writing(
        input_path: str, events_path: str, perf_counters_path: str
    ) -> int:
      del input_path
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
            return_value=(host_name, 'xplane'),
        )
    )
    with self.assertRaisesRegex(ValueError, 'Invalid host name'):
      self.plugin.data_impl(self._events_db_request())

    self.mock_convert.assert_not_called()

  def testDataImpl_fullReusePreservesNewerCacheVersions(self):
    newer_plugin_version = '999.0.0'
    newer_schema_version = str(profile_plugin._EVENTS_DB_CACHE_VERSION + 1)
    plugin_stamp = epath.Path(self.run_dir, profile_plugin.CACHE_VERSION_FILE)
    events_db_schema_stamp = epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    )
    events_db_plugin_stamp = epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
    )
    plugin_stamp.write_text(newer_plugin_version)
    events_db_schema_stamp.write_text(newer_schema_version)
    events_db_plugin_stamp.write_text(newer_plugin_version)
    host0_parquet = epath.Path(self.run_dir, 'host0.events.parquet')
    host1_parquet = epath.Path(self.run_dir, 'host1.events.parquet')
    host0_parquet.write_bytes(b'existing0')
    host1_parquet.write_bytes(b'existing1')

    self.plugin.data_impl(self._events_db_request())

    self.mock_convert.assert_not_called()
    self.assertEqual(host0_parquet.read_bytes(), b'existing0')
    self.assertEqual(host1_parquet.read_bytes(), b'existing1')
    self.assertEqual(plugin_stamp.read_text(), newer_plugin_version)
    self.assertEqual(events_db_schema_stamp.read_text(), newer_schema_version)
    self.assertEqual(events_db_plugin_stamp.read_text(), newer_plugin_version)

  def testDataImpl_missingHostFillUpdatesEventsDbStampsOnly(self):
    newer_plugin_version = '999.0.0'
    newer_schema_version = str(profile_plugin._EVENTS_DB_CACHE_VERSION + 1)
    plugin_stamp = epath.Path(self.run_dir, profile_plugin.CACHE_VERSION_FILE)
    events_db_schema_stamp = epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    )
    events_db_plugin_stamp = epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
    )
    plugin_stamp.write_text(newer_plugin_version)
    events_db_schema_stamp.write_text(newer_schema_version)
    events_db_plugin_stamp.write_text(newer_plugin_version)
    host0_parquet = epath.Path(self.run_dir, 'host0.events.parquet')
    host0_parquet.write_bytes(b'existing')

    self.plugin.data_impl(self._events_db_request())

    self.mock_convert.assert_called_once_with(
        os.path.join(self.run_dir, 'host1.xplane.pb'), mock.ANY, mock.ANY
    )
    self.assertEqual(host0_parquet.read_bytes(), b'existing')
    # Shared C++ cache_version.txt remains untouched; both Events DB stamps
    # match the writing replica so newer replicas self-heal mixed versions.
    self.assertEqual(plugin_stamp.read_text(), newer_plugin_version)
    self.assertEqual(
        events_db_schema_stamp.read_text(),
        str(profile_plugin._EVENTS_DB_CACHE_VERSION),
    )
    self.assertEqual(
        events_db_plugin_stamp.read_text(),
        profile_plugin.version.__version__,
    )

  def testDataImpl_explicitUseSavedResultFalseUpdatesEventsDbStampOnly(self):
    plugin_stamp = epath.Path(self.run_dir, profile_plugin.CACHE_VERSION_FILE)
    events_db_schema_stamp = epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    )
    events_db_plugin_stamp = epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
    )
    plugin_stamp.write_text('999.0.0')
    events_db_schema_stamp.write_text(
        str(profile_plugin._EVENTS_DB_CACHE_VERSION + 1)
    )
    events_db_plugin_stamp.write_text('999.0.0')
    epath.Path(self.run_dir, 'host0.events.parquet').write_bytes(b'existing')

    self.plugin.data_impl(self._events_db_request('use_saved_result=false'))

    self.assertEqual(self.mock_convert.call_count, 2)
    # Shared C++ cache_version.txt must remain untouched by events_db.
    self.assertEqual(plugin_stamp.read_text(), '999.0.0')
    self.assertEqual(
        events_db_schema_stamp.read_text(),
        str(profile_plugin._EVENTS_DB_CACHE_VERSION),
    )
    self.assertEqual(
        events_db_plugin_stamp.read_text(),
        profile_plugin.version.__version__,
    )

  def testDataImpl_eventsDbDoesNotMaskStalePluginCacheVersion(self):
    plugin_stamp = epath.Path(self.run_dir, profile_plugin.CACHE_VERSION_FILE)
    events_db_schema_stamp = epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    )
    events_db_plugin_stamp = epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
    )
    plugin_stamp.write_text('0.0.1')
    events_db_schema_stamp.write_text(
        str(profile_plugin._EVENTS_DB_CACHE_VERSION)
    )
    events_db_plugin_stamp.write_text('0.0.1')
    epath.Path(self.run_dir, 'host0.events.parquet').write_bytes(b'existing')

    self.plugin.data_impl(self._events_db_request())

    self.assertEqual(self.mock_convert.call_count, 2)
    self.assertEqual(plugin_stamp.read_text(), '0.0.1')
    self.assertEqual(
        events_db_schema_stamp.read_text(),
        str(profile_plugin._EVENTS_DB_CACHE_VERSION),
    )
    self.assertEqual(
        events_db_plugin_stamp.read_text(),
        profile_plugin.version.__version__,
    )

    # Repeat events_db request reuses freshly generated Parquet even though
    # cache_version.txt is still stale for C++ tools.
    self.mock_convert.reset_mock()
    self.plugin.data_impl(self._events_db_request())
    self.mock_convert.assert_not_called()
    self.assertEqual(plugin_stamp.read_text(), '0.0.1')

  @parameterized.named_parameters(
      (
          'missing_schema_with_newer_plugin',
          None,
          '999.0.0',
      ),
      (
          'stale_plugin_with_newer_schema',
          str(profile_plugin._EVENTS_DB_CACHE_VERSION + 1),
          '0.0.1',
      ),
  )
  def testDataImpl_regeneratingEventsDbRewritesBothStampsToCurrentReplica(
      self, initial_schema, initial_plugin
  ):
    events_db_schema_stamp = epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    )
    events_db_plugin_stamp = epath.Path(
        self.run_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
    )
    if initial_schema is not None:
      events_db_schema_stamp.write_text(initial_schema)
    if initial_plugin is not None:
      events_db_plugin_stamp.write_text(initial_plugin)
    epath.Path(self.run_dir, 'host0.events.parquet').write_bytes(b'existing')

    self.plugin.data_impl(self._events_db_request())

    self.assertEqual(self.mock_convert.call_count, 2)
    self.assertEqual(
        events_db_schema_stamp.read_text(),
        str(profile_plugin._EVENTS_DB_CACHE_VERSION),
    )
    self.assertEqual(
        events_db_plugin_stamp.read_text(),
        profile_plugin.version.__version__,
    )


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
    )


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
    self.assertListEqual([{'hostname': 'default'}], hosts_q)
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

  def test_data_impl_kernel_viewer_mixed_named_and_hostless_prefers_named_host(
      self,
  ):
    mock_xspace_to_tool_data = self.enter_context(
        mock.patch.object(convert, 'xspace_to_tool_data', autospec=True)
    )
    plugin_logdir = plugin_asset_util.PluginDirectory(
        self.logdir, profile_plugin.ProfilePlugin.plugin_name
    )
    mixed_dir = os.path.join(plugin_logdir, 'mixed_hostless_run')
    os.makedirs(mixed_dir)
    for filename in ('.xplane.pb', 'z_host.xplane.pb'):
      with open(os.path.join(mixed_dir, filename), 'wb') as f:
        f.write(b'xplane')
    hostless_only_dir = os.path.join(plugin_logdir, 'hostless_only_run')
    os.makedirs(hostless_only_dir)
    with open(os.path.join(hostless_only_dir, '.xplane.pb'), 'wb') as f:
      f.write(b'xplane')
    self.multiplexer.AddRunsFromDirectory(self.logdir)
    self.multiplexer.Reload()
    mock_xspace_to_tool_data.return_value = ('{}', 'application/json')
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace_to_tool_data,
    )

    for sentinel_host in ('default', '', None):
      mock_xspace_to_tool_data.reset_mock()
      req = utils.make_data_request(
          utils.DataRequestOptions(
              run='mixed_hostless_run',
              tool='kernel_viewer',
          )
      )
      if sentinel_host is not None:
        req.args['host'] = sentinel_host
      plugin.data_impl(req)
      mock_xspace_to_tool_data.assert_called_once()
      args, _ = mock_xspace_to_tool_data.call_args
      self.assertLen(args[0], 1)
      self.assertTrue(str(args[0][0]).endswith('z_host.xplane.pb'))
      self.assertEqual(args[2]['host'], 'z_host')
      self.assertEqual(args[2]['hosts'], ['z_host'])

    # Hostless-only runs still resolve sentinel `default` to the synthetic host.
    mock_xspace_to_tool_data.reset_mock()
    hostless_req = utils.make_data_request(
        utils.DataRequestOptions(
            run='hostless_only_run',
            tool='kernel_viewer',
            host='default',
        )
    )
    plugin.data_impl(hostless_req)
    mock_xspace_to_tool_data.assert_called_once()
    args, _ = mock_xspace_to_tool_data.call_args
    self.assertLen(args[0], 1)
    self.assertTrue(str(args[0][0]).endswith('.xplane.pb'))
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
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    tool_list = ['overview_page', 'trace_viewer@']
    params = {'session_path': session_path}
    hosts_by_tool = {tool: (['host1'], [host1_path]) for tool in tool_list}
    self.mock_xspace_to_tool_data.return_value = ('data', 'application/json')

    with self.assertLogs(profile_plugin.logger, level='INFO') as cm:
      self.plugin._generate_cache_task(
          tool_list=tool_list,
          params=params,
          base_tool_params=profile_plugin._build_base_tool_params(params),
          session_path=session_path,
          run_name='test_run',
          hosts_by_tool=hosts_by_tool,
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
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    tool_list = ['overview_page', 'trace_viewer@']
    params = {'session_path': session_path}
    hosts_by_tool = {tool: (['host1'], [host1_path]) for tool in tool_list}
    # Simulate an error for the first tool, 'overview_page'
    self.mock_xspace_to_tool_data.side_effect = [
        ValueError('Failed to generate overview'),
        ('trace_data', 'application/json'),
    ]

    self.plugin._generate_cache_task(
        tool_list=tool_list,
        params=params,
        base_tool_params=profile_plugin._build_base_tool_params(params),
        session_path=session_path,
        run_name='test_run',
        hosts_by_tool=hosts_by_tool,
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
        epath.Path(session_path, f'{host}.xplane.pb')
        for host in ('host1', 'host2')
    ]
    for asset_path in asset_paths:
      asset_path.touch()
    params = {'session_path': session_path}

    with mock.patch.object(
        profile_plugin,
        '_convert_xspace_to_parquet',
        autospec=True,
        side_effect=_write_fake_parquet,
    ):
      self.plugin._generate_cache_task(
          tool_list=['events_db'],
          params=params,
          base_tool_params=profile_plugin._build_base_tool_params(params),
          session_path=session_path,
          run_name='test_run',
          hosts_by_tool={
              'events_db': ([profile_plugin.ALL_HOSTS], asset_paths)
          },
      )

    self.mock_xspace_to_tool_data.assert_not_called()
    self.assertCountEqual(
        [p.name for p in epath.Path(session_path).glob('*.events.parquet')],
        ['host1.events.parquet', 'host2.events.parquet'],
    )
    self.mock_write_cache_version_file.assert_not_called()
    self.assertEqual(
        epath.Path(
            session_path, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
        ).read_text(),
        str(profile_plugin._EVENTS_DB_CACHE_VERSION),
    )
    self.assertEqual(
        epath.Path(
            session_path, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
        ).read_text(),
        version.__version__,
    )

  def test_generate_cache_task_runs_xspace_before_events_db_on_stale_session(
      self,
  ):
    session_path = self.create_tempdir().full_path
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    parquet_path = epath.Path(session_path, 'host1.events.parquet')
    parquet_path.write_bytes(b'stale')
    cache_version_file = epath.Path(
        session_path, profile_plugin.CACHE_VERSION_FILE
    )
    cache_version_file.write_text('2.9.0')

    events = []

    def fake_xspace(_, tool, tool_params):
      events.append((f'xspace:{tool}', tool_params['use_saved_result']))
      return 'ok', 'application/json'

    def fake_write(plugin_self, run_dir):
      del plugin_self
      events.append(('write_version', os.path.abspath(run_dir)))
      epath.Path(run_dir, profile_plugin.CACHE_VERSION_FILE).write_text(
          version.__version__
      )

    def fake_parquet(input_path, events_path, perf_counters_path):
      events.append(('events_db', os.path.basename(input_path)))
      return _write_fake_parquet(input_path, events_path, perf_counters_path)

    self.mock_xspace_to_tool_data.side_effect = fake_xspace
    self.mock_write_cache_version_file.side_effect = fake_write
    params = {'session_path': session_path}

    with mock.patch.object(
        profile_plugin,
        '_convert_xspace_to_parquet',
        autospec=True,
        side_effect=fake_parquet,
    ):
      self.plugin._generate_cache_task(
          tool_list=['events_db', 'overview_page'],
          params=params,
          base_tool_params=profile_plugin._build_base_tool_params(params),
          session_path=session_path,
          run_name='test_run',
          hosts_by_tool={
              'events_db': ([profile_plugin.ALL_HOSTS], [host1_path]),
              'overview_page': (['host1'], [host1_path]),
          },
      )

    self.assertEqual(
        events[:3],
        [
            ('xspace:overview_page', False),
            ('write_version', os.path.abspath(session_path)),
            ('events_db', 'host1.xplane.pb'),
        ],
    )
    self.assertEqual(parquet_path.read_bytes(), b'parquet')
    self.assertEqual(cache_version_file.read_text(), version.__version__)

  def test_generate_cache_task_events_db_skips_session_stamp_on_xspace_failure(
      self,
  ):
    for failure_case, side_effect in (
        ('returns_none', lambda *_: (None, 'application/json')),
        ('raises_error', ValueError('conversion failed')),
    ):
      with self.subTest(failure_case=failure_case):
        session_path = self.create_tempdir().full_path
        host1_path = epath.Path(session_path, 'host1.xplane.pb')
        host1_path.touch()
        parquet_path = epath.Path(session_path, 'host1.events.parquet')
        parquet_path.write_bytes(b'stale')
        cache_version_file = epath.Path(
            session_path, profile_plugin.CACHE_VERSION_FILE
        )
        cache_version_file.write_text('2.9.0')

        self.mock_xspace_to_tool_data.reset_mock()
        self.mock_write_cache_version_file.reset_mock()
        self.mock_xspace_to_tool_data.side_effect = side_effect
        params = {'session_path': session_path}

        with mock.patch.object(
            profile_plugin,
            '_convert_xspace_to_parquet',
            autospec=True,
            side_effect=_write_fake_parquet,
        ):
          self.plugin._generate_cache_task(
              tool_list=['events_db', 'overview_page'],
              params=params,
              base_tool_params=profile_plugin._build_base_tool_params(params),
              session_path=session_path,
              run_name='test_run',
              hosts_by_tool={
                  'events_db': ([profile_plugin.ALL_HOSTS], [host1_path]),
                  'overview_page': (['host1'], [host1_path]),
              },
          )

        self.mock_xspace_to_tool_data.assert_called_once()
        self.assertIs(
            self.mock_xspace_to_tool_data.call_args.args[2][
                'use_saved_result'
            ],
            False,
        )
        self.assertEqual(parquet_path.read_bytes(), b'parquet')
        self.mock_write_cache_version_file.assert_not_called()
        self.assertEqual(cache_version_file.read_text(), '2.9.0')

  def test_generate_cache_task_events_db_stamps_fallback_dir_on_xspace_failure(
      self,
  ):
    session_path = self.create_tempdir().full_path
    fallback_dir = os.path.abspath(self.create_tempdir().full_path)
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    epath.Path(session_path, profile_plugin.CACHE_VERSION_FILE).write_text(
        '2.9.0'
    )
    self.mock_xspace_to_tool_data.return_value = (None, 'application/json')
    params = {'session_path': session_path}

    with mock.patch.object(
        self.plugin,
        '_resolve_events_db_output_dir',
        return_value=fallback_dir,
        autospec=True,
    ), mock.patch.object(
        profile_plugin,
        '_convert_xspace_to_parquet',
        autospec=True,
        side_effect=_write_fake_parquet,
    ):
      self.plugin._generate_cache_task(
          tool_list=['events_db', 'overview_page'],
          params=params,
          base_tool_params=profile_plugin._build_base_tool_params(params),
          session_path=session_path,
          run_name='test_run',
          hosts_by_tool={
              'events_db': ([profile_plugin.ALL_HOSTS], [host1_path]),
              'overview_page': (['host1'], [host1_path]),
          },
      )

    self.mock_write_cache_version_file.assert_not_called()
    self.assertEqual(
        epath.Path(
            fallback_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
        ).read_text(),
        str(profile_plugin._EVENTS_DB_CACHE_VERSION),
    )
    self.assertEqual(
        epath.Path(
            fallback_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
        ).read_text(),
        version.__version__,
    )

  def test_generate_cache_task_preserves_newer_events_db_when_xspace_stale(
      self,
  ):
    session_path = self.create_tempdir().full_path
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    epath.Path(session_path, profile_plugin.CACHE_VERSION_FILE).write_text(
        '2.9.0'
    )
    newer_schema = str(profile_plugin._EVENTS_DB_CACHE_VERSION + 1)
    schema_stamp = epath.Path(
        session_path, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    )
    plugin_stamp = epath.Path(
        session_path, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
    )
    schema_stamp.write_text(newer_schema)
    plugin_stamp.write_text('999.0.0')
    parquet_path = epath.Path(session_path, 'host1.events.parquet')
    parquet_path.write_bytes(b'newer-parquet')
    self.mock_xspace_to_tool_data.return_value = ('ok', 'application/json')
    params = {'session_path': session_path}

    with mock.patch.object(
        profile_plugin,
        '_convert_xspace_to_parquet',
        autospec=True,
        side_effect=_write_fake_parquet,
    ) as mock_convert:
      self.plugin._generate_cache_task(
          tool_list=['events_db', 'overview_page'],
          params=params,
          base_tool_params=profile_plugin._build_base_tool_params(params),
          session_path=session_path,
          run_name='test_run',
          hosts_by_tool={
              'events_db': ([profile_plugin.ALL_HOSTS], [host1_path]),
              'overview_page': (['host1'], [host1_path]),
          },
      )

    mock_convert.assert_not_called()
    self.assertEqual(parquet_path.read_bytes(), b'newer-parquet')
    self.assertEqual(schema_stamp.read_text(), newer_schema)
    self.assertEqual(plugin_stamp.read_text(), '999.0.0')
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )

  def test_generate_cache_task_preserves_valid_fallback_events_db_cache(self):
    session_path = self.create_tempdir().full_path
    fallback_dir = os.path.abspath(self.create_tempdir().full_path)
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    epath.Path(session_path, profile_plugin.CACHE_VERSION_FILE).write_text(
        '2.9.0'
    )
    epath.Path(
        fallback_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    ).write_text(str(profile_plugin._EVENTS_DB_CACHE_VERSION))
    epath.Path(
        fallback_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
    ).write_text(version.__version__)
    fallback_parquet = epath.Path(fallback_dir, 'host1.events.parquet')
    fallback_parquet.write_bytes(b'fresh-fallback')
    self.mock_xspace_to_tool_data.return_value = ('ok', 'application/json')
    params = {'session_path': session_path}

    with (
        mock.patch.object(
            self.plugin,
            '_resolve_events_db_output_dir',
            return_value=fallback_dir,
            autospec=True,
        ),
        mock.patch.object(
            profile_plugin,
            '_convert_xspace_to_parquet',
            autospec=True,
            side_effect=_write_fake_parquet,
        ) as mock_convert,
    ):
      self.plugin._generate_cache_task(
          tool_list=['events_db', 'overview_page'],
          params=params,
          base_tool_params=profile_plugin._build_base_tool_params(params),
          session_path=session_path,
          run_name='test_run',
          hosts_by_tool={
              'events_db': ([profile_plugin.ALL_HOSTS], [host1_path]),
              'overview_page': (['host1'], [host1_path]),
          },
      )

    mock_convert.assert_not_called()
    self.assertEqual(fallback_parquet.read_bytes(), b'fresh-fallback')
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )

  def test_generate_cache_task_explicit_use_saved_false_regenerates_fallback(
      self,
  ):
    session_path = self.create_tempdir().full_path
    fallback_dir = os.path.abspath(self.create_tempdir().full_path)
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    epath.Path(
        fallback_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    ).write_text(str(profile_plugin._EVENTS_DB_CACHE_VERSION))
    epath.Path(
        fallback_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
    ).write_text(version.__version__)
    fallback_parquet = epath.Path(fallback_dir, 'host1.events.parquet')
    fallback_parquet.write_bytes(b'old-fallback')
    self.mock_xspace_to_tool_data.return_value = ('ok', 'application/json')
    params = {'session_path': session_path, 'use_saved_result': 'false'}

    with (
        mock.patch.object(
            self.plugin,
            '_resolve_events_db_output_dir',
            return_value=fallback_dir,
            autospec=True,
        ),
        mock.patch.object(
            profile_plugin,
            '_convert_xspace_to_parquet',
            autospec=True,
            side_effect=_write_fake_parquet,
        ) as mock_convert,
    ):
      self.plugin._generate_cache_task(
          tool_list=['events_db', 'overview_page'],
          params=params,
          base_tool_params=profile_plugin._build_base_tool_params(params),
          session_path=session_path,
          run_name='test_run',
          hosts_by_tool={
              'events_db': ([profile_plugin.ALL_HOSTS], [host1_path]),
              'overview_page': (['host1'], [host1_path]),
          },
      )

    mock_convert.assert_called_once()
    self.assertEqual(fallback_parquet.read_bytes(), b'parquet')
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )
    self.assertEqual(
        epath.Path(
            fallback_dir, profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
        ).read_text(),
        str(profile_plugin._EVENTS_DB_CACHE_VERSION),
    )
    self.assertEqual(
        epath.Path(
            fallback_dir, profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
        ).read_text(),
        version.__version__,
    )

  def test_generate_cache_task_clears_stale_cache_and_skips_stamp_on_failure(
      self,
  ):
    session_path = self.create_tempdir().full_path
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    cache_version_file = epath.Path(
        session_path, profile_plugin.CACHE_VERSION_FILE
    )
    cache_version_file.write_text('2.9.0')
    params = {'session_path': session_path}
    base_tool_params = profile_plugin._build_base_tool_params(params)
    hosts_by_tool = {
        'overview_page': (['host1'], [host1_path]),
        'trace_viewer@': (['host1'], [host1_path]),
    }

    # If all tools return None, warn, do not claim success, and do not stamp.
    self.mock_xspace_to_tool_data.return_value = (None, 'application/json')
    with self.assertLogs(profile_plugin.logger, level='INFO') as cm:
      self.plugin._generate_cache_task(
          tool_list=['overview_page', 'trace_viewer@'],
          params=params,
          base_tool_params=base_tool_params,
          session_path=session_path,
          run_name='test_run',
          hosts_by_tool=hosts_by_tool,
      )
    self.mock_write_cache_version_file.assert_not_called()
    self.assertTrue(
        any('returned no data' in log and 'WARNING' in log for log in cm.output)
    )
    self.assertFalse(
        any('Successfully generated cache' in log for log in cm.output)
    )
    for call in self.mock_xspace_to_tool_data.call_args_list:
      self.assertIs(call.args[2]['use_saved_result'], False)

    # Once a tool succeeds, clear happens once, subsequent tools reuse cache,
    # and cache_version.txt is stamped after generation.
    self.mock_xspace_to_tool_data.reset_mock()
    self.mock_xspace_to_tool_data.return_value = ('ok', 'application/json')
    self.plugin._generate_cache_task(
        tool_list=['overview_page', 'trace_viewer@'],
        params=params,
        base_tool_params=base_tool_params,
        session_path=session_path,
        run_name='test_run',
        hosts_by_tool=hosts_by_tool,
    )
    self.assertEqual(self.mock_xspace_to_tool_data.call_count, 2)
    self.assertIs(
        self.mock_xspace_to_tool_data.call_args_list[0].args[2][
            'use_saved_result'
        ],
        False,
    )
    self.assertIs(
        self.mock_xspace_to_tool_data.call_args_list[1].args[2][
            'use_saved_result'
        ],
        True,
    )
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )

    # Matching cache_version.txt reuses saved results without rewriting stamp.
    self.mock_xspace_to_tool_data.reset_mock()
    self.mock_write_cache_version_file.reset_mock()
    cache_version_file.write_text(version.__version__)
    self.plugin._generate_cache_task(
        tool_list=['overview_page'],
        params=params,
        base_tool_params=base_tool_params,
        session_path=session_path,
        run_name='test_run',
        hosts_by_tool=hosts_by_tool,
    )
    self.assertIs(
        self.mock_xspace_to_tool_data.call_args.args[2]['use_saved_result'],
        True,
    )
    self.mock_write_cache_version_file.assert_not_called()

  def test_generate_cache_task_use_saved_result_false_clears_fresh_cache(self):
    session_path = self.create_tempdir().full_path
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    cache_version_file = epath.Path(
        session_path, profile_plugin.CACHE_VERSION_FILE
    )
    cache_version_file.write_text(version.__version__)
    self.mock_xspace_to_tool_data.return_value = ('ok', 'application/json')
    tool_list = ['overview_page', 'trace_viewer@']
    params = {'session_path': session_path, 'use_saved_result': 'false'}

    self.plugin._generate_cache_task(
        tool_list=tool_list,
        params=params,
        base_tool_params=profile_plugin._build_base_tool_params(params),
        session_path=session_path,
        run_name='test_run',
        hosts_by_tool={tool: (['host1'], [host1_path]) for tool in tool_list},
    )

    self.assertEqual(self.mock_xspace_to_tool_data.call_count, 2)
    self.assertIs(
        self.mock_xspace_to_tool_data.call_args_list[0].args[2][
            'use_saved_result'
        ],
        False,
    )
    self.assertIs(
        self.mock_xspace_to_tool_data.call_args_list[1].args[2][
            'use_saved_result'
        ],
        True,
    )
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
    )

  def test_generate_cache_task_stamps_immediately_after_first_clear(self):
    session_path = self.create_tempdir().full_path
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    epath.Path(session_path, profile_plugin.CACHE_VERSION_FILE).write_text(
        '2.9.0'
    )

    events = []

    def fake_xspace(_, tool, tool_params):
      events.append((f'tool:{tool}', tool_params['use_saved_result']))
      return 'ok', 'application/json'

    def fake_write(plugin_self, run_dir):
      del plugin_self, run_dir
      events.append(('write_version', None))

    self.mock_xspace_to_tool_data.side_effect = fake_xspace
    self.mock_write_cache_version_file.side_effect = fake_write
    tool_list = ['overview_page', 'trace_viewer@']
    params = {'session_path': session_path}

    self.plugin._generate_cache_task(
        tool_list=tool_list,
        params=params,
        base_tool_params=profile_plugin._build_base_tool_params(params),
        session_path=session_path,
        run_name='test_run',
        hosts_by_tool={tool: (['host1'], [host1_path]) for tool in tool_list},
    )

    self.assertEqual(
        events,
        [
            ('tool:overview_page', False),
            ('write_version', None),
            ('tool:trace_viewer@', True),
        ],
    )

  def test_generate_cache_task_use_saved_result_false_skips_stale_read(self):
    session_path = self.create_tempdir().full_path
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    self.mock_xspace_to_tool_data.return_value = ('ok', 'application/json')
    params = {'session_path': session_path, 'use_saved_result': 'false'}

    with mock.patch.object(
        self.plugin, '_is_cache_stale', autospec=True
    ) as mock_is_stale:
      self.plugin._generate_cache_task(
          tool_list=['overview_page'],
          params=params,
          base_tool_params=profile_plugin._build_base_tool_params(params),
          session_path=session_path,
          run_name='test_run',
          hosts_by_tool={'overview_page': (['host1'], [host1_path])},
      )

    mock_is_stale.assert_not_called()
    self.assertIs(
        self.mock_xspace_to_tool_data.call_args.args[2]['use_saved_result'],
        False,
    )

  def test_generate_cache_task_allowlists_and_normalizes_params(self):
    session_path = self.create_tempdir().full_path
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    epath.Path(session_path, profile_plugin.CACHE_VERSION_FILE).write_text(
        version.__version__
    )
    self.mock_xspace_to_tool_data.return_value = ('ok', 'application/json')
    tool_list = [
        'trace_viewer@',
        'graph_viewer',
        'memory_viewer',
        'kernel_utilization',
    ]
    params = {
        'session_path': session_path,
        'tools': 'trace_viewer@,graph_viewer',
        'unexpected_param': 'ignored',
        'resolution': '4000',
        'full_dma': 'true',
        'graph_width': '5',
        'view_memory_allocation_timeline': 'false',
        'show_zeros': 'false',
        'group_tiny_events': '0',
    }

    self.plugin._generate_cache_task(
        tool_list=tool_list,
        params=params,
        base_tool_params=profile_plugin._build_base_tool_params(params),
        session_path=session_path,
        run_name='test_run',
        hosts_by_tool={tool: (['host1'], [host1_path]) for tool in tool_list},
    )

    calls_by_tool = {
        call.args[1]: call.args[2]
        for call in self.mock_xspace_to_tool_data.call_args_list
    }
    self.assertEqual(
        calls_by_tool['trace_viewer@']['trace_viewer_options'],
        {'resolution': '4000', 'full_dma': True},
    )
    self.assertEqual(
        calls_by_tool['graph_viewer']['graph_viewer_options']['graph_width'],
        5,
    )
    self.assertNotIn(
        'view_memory_allocation_timeline', calls_by_tool['memory_viewer']
    )
    ku_params = calls_by_tool['kernel_utilization']
    self.assertNotIn('session_path', ku_params)
    self.assertNotIn('tools', ku_params)
    self.assertNotIn('unexpected_param', ku_params)
    self.assertIs(ku_params['show_zeros'], False)
    self.assertIs(ku_params['group_tiny_events'], False)

  def test_generate_cache_task_accepts_numeric_bool_strings(self):
    session_path = self.create_tempdir().full_path
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    epath.Path(session_path, profile_plugin.CACHE_VERSION_FILE).write_text(
        version.__version__
    )
    self.mock_xspace_to_tool_data.return_value = (
        b'perfetto',
        'application/octet-stream',
    )
    params = {
        'session_path': session_path,
        'use_saved_result': '1',
        'perfetto': '1',
    }

    self.plugin._generate_cache_task(
        tool_list=['megascale_stats'],
        params=params,
        base_tool_params=profile_plugin._build_base_tool_params(params),
        session_path=session_path,
        run_name='test_run',
        hosts_by_tool={'megascale_stats': (['host1'], [host1_path])},
    )

    _, _, tool_params = self.mock_xspace_to_tool_data.call_args.args
    self.assertIs(tool_params['use_saved_result'], True)
    self.assertIs(tool_params['perfetto'], True)
    self.mock_write_cache_version_file.assert_not_called()

  def test_generate_cache_task_preserves_newer_cache_during_rolling_update(
      self,
  ):
    session_path = self.create_tempdir().full_path
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    cache_version_path = epath.Path(
        session_path, profile_plugin.CACHE_VERSION_FILE
    )
    cache_version_path.write_text('2.25.0')
    self.mock_xspace_to_tool_data.return_value = ('{}', 'application/json')
    params = {'session_path': session_path}
    older_plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=self.mock_xspace_to_tool_data,
        version_module=types.SimpleNamespace(__version__='2.24.2'),
    )

    older_plugin._generate_cache_task(
        tool_list=['overview_page'],
        params=params,
        base_tool_params=profile_plugin._build_base_tool_params(params),
        session_path=session_path,
        run_name='test_run',
        hosts_by_tool={'overview_page': (['host1'], [host1_path])},
    )

    _, _, tool_params = self.mock_xspace_to_tool_data.call_args.args
    self.assertIs(tool_params['use_saved_result'], True)
    self.mock_write_cache_version_file.assert_not_called()
    self.assertEqual(cache_version_path.read_text(), '2.25.0')

  def test_generate_cache_task_logs_and_continues_on_staleness_check_error(
      self,
  ):
    session_path = self.create_tempdir().full_path
    host1_path = epath.Path(session_path, 'host1.xplane.pb')
    host1_path.touch()
    self.mock_xspace_to_tool_data.return_value = ('{}', 'application/json')
    params = {'session_path': session_path}

    with (
        mock.patch.object(
            self.plugin,
            '_is_cache_stale',
            side_effect=RuntimeError('transient backend error'),
            autospec=True,
        ),
        self.assertLogs(profile_plugin.logger, level='ERROR') as logs,
    ):
      self.plugin._generate_cache_task(
          tool_list=['overview_page'],
          params=params,
          base_tool_params=profile_plugin._build_base_tool_params(params),
          session_path=session_path,
          run_name='test_run',
          hosts_by_tool={'overview_page': (['host1'], [host1_path])},
      )

    self.assertIn(
        'Unexpected error checking cache staleness', '\n'.join(logs.output)
    )
    _, _, tool_params = self.mock_xspace_to_tool_data.call_args.args
    self.assertIs(tool_params['use_saved_result'], False)
    self.mock_write_cache_version_file.assert_called_once_with(
        self.plugin, session_path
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
      dict(
          testcase_name='tool_aliases_are_normalized',
          tools_param='input_pipeline,hlo_op_profile',
          available_tools=['input_pipeline_analyzer', 'op_profile'],
          expected_submitted_tools=['input_pipeline_analyzer', 'op_profile'],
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

  def test_generate_cache_impl_orders_events_db_after_other_tools(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = [
        'events_db',
        'framework_op_stats',
        'overview_page',
    ]
    request = wrappers.Request.from_values(
        method='POST',
        query_string=(
            f'session_path={session_path}'
            '&tools=events_db,framework_op_stats,overview_page'
        ),
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 202)
    self.mock_submit.assert_called_once()
    _, kwargs = self.mock_submit.call_args
    self.assertEqual(
        kwargs['tool_list'],
        ['framework_op_stats', 'overview_page', 'events_db'],
    )

  def test_generate_cache_rejects_unsafe_module_name(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    request = wrappers.Request.from_values(
        method='POST',
        query_string=f'session_path={session_path}&module_name=../secret',
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 400)
    self.mock_submit.assert_not_called()

  @parameterized.named_parameters(
      ('unknown_host', 'host=missing_host'),
      ('unknown_hosts_entry', 'hosts=host1,missing_host'),
      (
          'single_host_tool_ignores_hosts_and_validates_host',
          'tools=memory_profile&hosts=host1&host=missing_host',
      ),
  )
  def test_generate_cache_rejects_unknown_host_with_404(self, host_query):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    epath.Path(session_path, 'host2.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = [
        'overview_page',
        'trace_viewer@',
        'memory_profile',
    ]
    request = wrappers.Request.from_values(
        method='POST',
        query_string=f'session_path={session_path}&{host_query}',
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 404)
    self.assertIn(b'missing_host', _get_response_data(response))
    self.mock_submit.assert_not_called()

  def test_generate_cache_rejects_too_many_hosts_with_400(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    request = wrappers.Request.from_values(
        method='POST',
        query_string=f'session_path={session_path}&hosts=host1,host1',
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 400)
    self.mock_submit.assert_not_called()

  @parameterized.named_parameters(
      ('valid_host', 'host=host1', ['overview_page', 'trace_viewer@']),
      (
          'all_hosts',
          f'host={profile_plugin.ALL_HOSTS}',
          ['overview_page', 'trace_viewer@'],
      ),
      ('valid_hosts_list', 'hosts=host1', ['overview_page', 'trace_viewer@']),
      (
          'kernel_viewer_default_sentinel',
          'tools=kernel_viewer&host=default',
          ['kernel_viewer'],
      ),
      (
          'all_hosts_only_tool_ignores_stale_host',
          'tools=overview_page&host=stale_host',
          ['overview_page'],
      ),
  )
  def test_generate_cache_accepts_valid_host_parameters(
      self, host_query, available_tools
  ):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_run_tools_imp.return_value = available_tools
    request = wrappers.Request.from_values(
        method='POST',
        query_string=f'session_path={session_path}&{host_query}',
    )

    response = self.plugin._generate_cache_impl(request)

    self.assertEqual(response.status_code, 202)
    self.mock_submit.assert_called_once()

  def test_generate_cache_reuses_run_name_and_validated_hosts(self):
    session_path = self.create_tempdir().full_path
    epath.Path(session_path, 'host1.xplane.pb').touch()
    self.mock_runs_imp.return_value = ['authoritative_run_name']
    self.mock_run_tools_imp.return_value = ['inference_profile']
    self.mock_xspace_to_tool_data.return_value = ('{}', 'application/json')

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
      self.plugin._cache_generation_pool = pool
      with mock.patch.object(
          self.plugin, '_get_valid_hosts', wraps=self.plugin._get_valid_hosts
      ) as spy_valid_hosts:
        request = wrappers.Request.from_values(
            method='POST',
            query_string=f'session_path={session_path}&tools=inference_profile',
        )
        response = self.plugin._generate_cache_impl(request)
        self.assertEqual(response.status_code, 202)
        pool.shutdown(wait=True)

    spy_valid_hosts.assert_called_once()
    self.mock_xspace_to_tool_data.assert_called_once()
    tool_params = self.mock_xspace_to_tool_data.call_args.args[2]
    self.assertEqual(tool_params['session_id'], 'authoritative_run_name')

  def test_generate_cache_multihost_routing_and_options(self):
    session_path = self.create_tempdir().full_path
    host1_path = os.path.join(session_path, 'host1.xplane.pb')
    host2_path = os.path.join(session_path, 'host2.xplane.pb')
    epath.Path(host1_path).touch()
    epath.Path(host2_path).touch()
    tools = [
        'memory_profile',
        'trace_viewer',
        'kernel_utilization',
        'utilization_viewer',
        'trace_viewer@',
        'megascale_stats',
    ]
    self.mock_run_tools_imp.return_value = tools
    self.mock_xspace_to_tool_data.return_value = ('data', 'application/json')

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
      self.plugin._cache_generation_pool = pool
      request = wrappers.Request.from_values(
          method='POST',
          query_string=f'session_path={session_path}&tools={",".join(tools)}',
      )
      response = self.plugin._generate_cache_impl(request)
      self.assertEqual(response.status_code, 202)
      pool.shutdown(wait=True)

    calls_by_tool = {
        call.args[1]: (call.args[0], call.args[2])
        for call in self.mock_xspace_to_tool_data.call_args_list
    }
    for single_host_tool in (
        'memory_profile',
        'trace_viewer',
        'kernel_utilization',
        'utilization_viewer',
    ):
      paths, tool_params = calls_by_tool[single_host_tool]
      self.assertEqual([str(p) for p in paths], [host1_path])
      self.assertEqual(tool_params['hosts'], ['host1'])

    tv_paths, tv_params = calls_by_tool['trace_viewer@']
    self.assertEqual([str(p) for p in tv_paths], [host1_path, host2_path])
    self.assertEqual(tv_params['hosts'], ['host1', 'host2'])
    self.assertEqual(
        tv_params['trace_viewer_options'],
        {'resolution': 8000, 'full_dma': False},
    )

    ms_paths, ms_params = calls_by_tool['megascale_stats']
    self.assertEqual([str(p) for p in ms_paths], [host1_path, host2_path])
    self.assertEqual(ms_params['hosts'], ['host1', 'host2'])
    self.assertEqual(ms_params['host'], profile_plugin.ALL_HOSTS)
    self.assertIs(ms_params['perfetto'], False)

  def test_generate_cache_megascale_perfetto_selects_first_sorted_host(self):
    session_path = self.create_tempdir().full_path
    host1_path = os.path.join(session_path, 'host1.xplane.pb')
    host2_path = os.path.join(session_path, 'host2.xplane.pb')
    epath.Path(host1_path).touch()
    epath.Path(host2_path).touch()
    self.mock_run_tools_imp.return_value = ['megascale_stats']
    self.mock_xspace_to_tool_data.return_value = (
        b'perfetto',
        'application/octet-stream',
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
      self.plugin._cache_generation_pool = pool
      request = wrappers.Request.from_values(
          method='POST',
          query_string=(
              f'session_path={session_path}&tools=megascale_stats&perfetto=true'
          ),
      )
      response = self.plugin._generate_cache_impl(request)
      self.assertEqual(response.status_code, 202)
      pool.shutdown(wait=True)

    paths, tool_name, tool_params = self.mock_xspace_to_tool_data.call_args.args
    self.assertEqual(tool_name, 'megascale_stats')
    self.assertEqual([str(p) for p in paths], [host1_path])
    self.assertEqual(tool_params['hosts'], ['host1'])
    self.assertEqual(tool_params['host'], 'host1')
    self.assertIs(tool_params['perfetto'], True)

  def test_generate_cache_deduplicates_repeated_hosts(self):
    session_path = self.create_tempdir().full_path
    host1_path = os.path.join(session_path, 'host1.xplane.pb')
    host2_path = os.path.join(session_path, 'host2.xplane.pb')
    epath.Path(host1_path).touch()
    epath.Path(host2_path).touch()
    self.mock_run_tools_imp.return_value = ['trace_viewer@']
    self.mock_xspace_to_tool_data.return_value = ('ok', 'application/json')

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
      self.plugin._cache_generation_pool = pool
      request = wrappers.Request.from_values(
          method='POST',
          query_string=(
              f'session_path={session_path}'
              '&tools=trace_viewer@&hosts=host1,host1'
          ),
      )
      response = self.plugin._generate_cache_impl(request)
      self.assertEqual(response.status_code, 202)
      pool.shutdown(wait=True)

    paths, _, tool_params = self.mock_xspace_to_tool_data.call_args.args
    self.assertEqual([str(p) for p in paths], [host1_path])
    self.assertEqual(tool_params['hosts'], ['host1'])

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

  def test_respond_allows_gstatic_cn_fallback_and_https_connect_src(self):
    response = profile_plugin.respond('<html></html>', 'text/html')
    csp = response.headers.get('Content-Security-Policy', '')
    directives = {
        parts[0]: parts[1:]
        for entry in csp.split(';')
        if (parts := entry.strip().split())
    }
    for directive in (
        'script-src',
        'script-src-elem',
        'style-src',
        'connect-src',
    ):
      with self.subTest(directive=directive):
        self.assertIn('https://www.gstatic.com', directives[directive])
        self.assertIn('https://www.gstatic.cn/charts/', directives[directive])
        self.assertNotIn('https://www.gstatic.cn', directives[directive])
    self.assertNotIn('www.gstatic.com', directives['connect-src'])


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


class _FakeTextFile:
  """Lightweight text-file context manager for epath.Path.open tests."""

  def __init__(self, read_text: str, written: list[str] | None = None):
    self._read_text = read_text
    self._written = written

  def __enter__(self) -> '_FakeTextFile':
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    del exc_type, exc_val, exc_tb

  def read(self, size: int = -1) -> str:
    if size < 0:
      return self._read_text
    return self._read_text[:size]

  def write(self, data: str) -> int:
    if self._written is not None:
      self._written.append(data)
    return len(data)


class ServerDiscoveryCacheAndParamsTest(parameterized.TestCase):
  """Tests server run discovery edge cases."""

  def setUp(self):
    super().setUp()
    self.logdir = self.create_tempdir().full_path
    self.multiplexer = plugin_event_multiplexer.EventMultiplexer()

  def _make_fake_epath_path(
      self, read_text: str = '2.24.2', written: list[str] | None = None
  ):
    fake_file = _FakeTextFile(read_text, written=written)
    fake_path = mock.create_autospec(epath.Path, instance=True)
    fake_path.open.return_value = fake_file
    return fake_path

  @parameterized.named_parameters(
      ('older_major', '1.0.0', '2.24.2', False, '2.24.2'),
      ('single_digit_minor_3', '2.3.0', '2.24.2', False, '2.24.2'),
      ('single_digit_minor_9', '2.9.0', '2.24.2', False, '2.24.2'),
      ('nightly_to_release', '2.24.2a20261001', '2.24.2', False, '2.24.2'),
      ('double_digit_patch_from_2', '2.24.2', '2.24.10', False, '2.24.10'),
      ('double_digit_patch_from_9', '2.24.9', '2.24.10', False, '2.24.10'),
      (
          'nightly_to_post',
          '2.25.2a20261120',
          '2.25.2a20261120.post1',
          False,
          '2.25.2a20261120.post1',
      ),
      ('rolling_update_newer_minor', '2.25.0', '2.24.2', True, '2.25.0'),
      ('rolling_update_newer_patch', '2.24.10', '2.24.2', True, '2.24.10'),
      (
          'rolling_update_newer_nightly',
          '2.25.2a20261120',
          '2.24.2',
          True,
          '2.25.2a20261120',
      ),
      (
          'rolling_update_nightly_seeing_release',
          '2.24.2',
          '2.24.2a20261001',
          True,
          '2.24.2',
      ),
      (
          'rolling_update_newer_post',
          '2.24.2.post1',
          '2.24.2',
          True,
          '2.24.2.post1',
      ),
      ('corrupt_string', 'corrupt', '2.24.2', False, '2.24.2'),
      (
          'unparseable_non_matching',
          'custom-v1',
          'custom-v2',
          False,
          'custom-v2',
      ),
      ('unparseable_matching', 'custom-v1', 'custom-v1', True, 'custom-v1'),
      ('unparseable_unicode_digit', '2.24.²', '2.24.2', False, '2.24.2'),
      ('empty_string', '', '2.24.2', False, '2.24.2'),
      ('empty_both', '', '', False, ''),
      ('whitespace_only', '   \n', '2.24.2', False, '2.24.2'),
      ('exact_release_match', '2.24.2', '2.24.2', True, '2.24.2'),
      ('trailing_zero_short_to_long', '2.24', '2.24.0', True, '2.24'),
      ('trailing_zero_long_to_short', '2.24.0', '2.24', True, '2.24.0'),
      ('all_zero_release_equivalent', '0.0', '0', True, '0.0'),
      ('epoch_0_to_epoch_1', '2.0.0', '1!1.0.0', False, '1!1.0.0'),
      ('epoch_1_newer_than_epoch_0', '1!1.0.0', '2.0.0', True, '1!1.0.0'),
      ('implicit_epoch_0_equals_explicit_0', '2.0.0', '0!2.0.0', True, '2.0.0'),
      (
          'dev_to_dev_numeric',
          '2.24.2.dev2',
          '2.24.2.dev10',
          False,
          '2.24.2.dev10',
      ),
      ('dev_to_alpha', '2.24.2.dev1', '2.24.2a1', False, '2.24.2a1'),
      ('dev_to_release', '2.24.2.dev1', '2.24.2', False, '2.24.2'),
      (
          'dev_to_alpha_dev',
          '2.24.2.dev2',
          '2.24.2a1.dev1',
          False,
          '2.24.2a1.dev1',
      ),
      ('alpha_dev_to_alpha', '2.24.2a1.dev1', '2.24.2a1', False, '2.24.2a1'),
      (
          'release_to_post_dev',
          '2.24.2',
          '2.24.2.post1.dev1',
          False,
          '2.24.2.post1.dev1',
      ),
      (
          'post_dev_to_post',
          '2.24.2.post1.dev1',
          '2.24.2.post1',
          False,
          '2.24.2.post1',
      ),
      ('alpha_to_beta', '2.24.2a1', '2.24.2b1', False, '2.24.2b1'),
      ('beta_to_rc', '2.24.2b1', '2.24.2rc1', False, '2.24.2rc1'),
      ('rc_to_release', '2.24.2rc1', '2.24.2', False, '2.24.2'),
      (
          'uppercase_prerelease_equivalent',
          '2.24.2RC1',
          '2.24.2rc1',
          True,
          '2.24.2RC1',
      ),
      ('release_to_local', '2.24.2', '2.24.2+a', False, '2.24.2+a'),
      ('local_newer_than_release', '2.24.2+a', '2.24.2', True, '2.24.2+a'),
      (
          'local_case_insensitive_match',
          '2.24.2+Build.1',
          '2.24.2+build.1',
          True,
          '2.24.2+Build.1',
      ),
      (
          'local_version_match',
          '2.24.3+local',
          '2.24.3+local',
          True,
          '2.24.3+local',
      ),
      (
          'local_numeric_2_vs_10_stale',
          '2.24.2+2',
          '2.24.2+10',
          False,
          '2.24.2+10',
      ),
      (
          'local_numeric_10_vs_2_rolling_update',
          '2.24.2+10',
          '2.24.2+2',
          True,
          '2.24.2+10',
      ),
      (
          'local_string_vs_int_stale',
          '2.24.2+a',
          '2.24.2+1',
          False,
          '2.24.2+1',
      ),
      (
          'local_int_vs_string_rolling_update',
          '2.24.2+1',
          '2.24.2+a',
          True,
          '2.24.2+1',
      ),
      (
          'local_separator_dot_vs_hyphen_equivalent',
          '2.24.2+build.1',
          '2.24.2+build-1',
          True,
          '2.24.2+build.1',
      ),
      (
          'local_separator_hyphen_vs_dot_equivalent',
          '2.24.2+build-1',
          '2.24.2+build.1',
          True,
          '2.24.2+build-1',
      ),
      (
          'local_malformed_trailing_dot',
          '2.24.2+.',
          '2.24.2',
          False,
          '2.24.2',
      ),
      (
          'local_malformed_double_separator',
          '2.24.2+1..2',
          '2.24.2',
          False,
          '2.24.2',
      ),
      (
          'local_malformed_empty',
          '2.24.2+',
          '2.24.2',
          False,
          '2.24.2',
      ),
      ('two_segment_match', '2.24', '2.24', True, '2.24'),
      (
          'exact_nightly_match',
          '2.25.2a20261120',
          '2.25.2a20261120',
          True,
          '2.25.2a20261120',
      ),
      (
          'exact_nightly_post_match',
          '2.25.2a20261120.post1',
          '2.25.2a20261120.post1',
          True,
          '2.25.2a20261120.post1',
      ),
      ('release_with_newline', '2.24.2\n', '2.24.2', True, '2.24.2\n'),
  )
  def test_data_impl_cache_version_staleness(
      self,
      cached_version,
      current_version,
      expected_use_saved_result,
      expected_written_version,
  ):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'ver_run')
    run_dir.mkdir(parents=True)
    (run_dir / 'host1.xplane.pb').write_bytes(b'xplane')
    cache_version_path = run_dir / profile_plugin.CACHE_VERSION_FILE
    cache_version_path.write_text(cached_version)

    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, return_value=('{}', 'application/json')
    )
    fake_version = types.SimpleNamespace(__version__=current_version)
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace,
        version_module=fake_version,
    )

    plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='ver_run', tool='overview_page', host='host1'
            )
        )
    )

    mock_xspace.assert_called_once()
    self.assertIs(
        mock_xspace.call_args.args[2]['use_saved_result'],
        expected_use_saved_result,
    )
    self.assertEqual(cache_version_path.read_text(), expected_written_version)

  @parameterized.named_parameters(
      ('bool_true', True, 3),
      ('non_ascii_digit', '²', 3),
      ('oversized_digits', '9' * 5000, 3),
      ('int32_max', str(profile_plugin._INT32_MAX), profile_plugin._INT32_MAX),
      ('int32_overflow', str(2**31), 3),
      ('valid_width', '12', 12),
  )
  def test_build_graph_viewer_options_validates_graph_width(
      self, raw_width, expected_width
  ):
    options = profile_plugin._build_graph_viewer_options(
        {'graph_width': raw_width}
    )
    self.assertEqual(options['graph_width'], expected_width)

  @parameterized.named_parameters(
      ('int_one', 1, 1),
      ('str_one', '1', 1),
      ('str_title_true', 'True', 1),
      ('bool_true', True, 1),
      ('str_false', 'false', 0),
      ('int_zero', 0, 0),
  )
  def test_build_graph_viewer_options_parses_bool_flags(
      self, raw_flag, expected
  ):
    options = profile_plugin._build_graph_viewer_options(
        {'show_metadata': raw_flag, 'merge_fusion': raw_flag}
    )
    self.assertEqual(options['show_metadata'], expected)
    self.assertEqual(options['merge_fusion'], expected)

  @parameterized.named_parameters(
      ('non_utf8_bytes', b'\xff\xfe\x80'),
      ('oversized_file', b'2.24.2' + b' ' * 512),
  )
  def test_data_impl_corrupt_or_oversized_cache_version_is_stale(
      self, raw_bytes
  ):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'corrupt_ver_run')
    run_dir.mkdir(parents=True)
    (run_dir / 'host1.xplane.pb').write_bytes(b'xplane')
    cache_version_path = run_dir / profile_plugin.CACHE_VERSION_FILE
    cache_version_path.write_bytes(raw_bytes)

    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, return_value=('{}', 'application/json')
    )
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace,
        version_module=types.SimpleNamespace(__version__='2.24.2'),
    )

    plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='corrupt_ver_run', tool='overview_page', host='host1'
            )
        )
    )

    mock_xspace.assert_called_once()
    self.assertIs(mock_xspace.call_args.args[2]['use_saved_result'], False)
    self.assertEqual(cache_version_path.read_text(), '2.24.2')

  def test_is_cache_stale_catches_tf_op_error_from_epath(self):
    class FakeOpError(Exception):
      pass

    fake_path = mock.create_autospec(epath.Path, instance=True)
    fake_path.open.side_effect = FakeOpError('gs unavailable')
    fake_epath = types.SimpleNamespace(Path=lambda _: fake_path)
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, epath_module=fake_epath
    )

    with (
        mock.patch.object(
            profile_plugin,
            '_plugin_assets_exceptions',
            return_value=(OSError, FakeOpError),
            autospec=True,
        ),
        self.assertLogs(profile_plugin.logger, level='WARNING') as logs,
    ):
      self.assertTrue(plugin._is_cache_stale('gs://bucket/run'))

    self.assertIn('Cannot read cache version file', '\n'.join(logs.output))

  def test_cache_version_file_helpers_join_remote_uris_with_posix_slash(self):
    seen_paths = []
    fake_path = self._make_fake_epath_path('2.24.2')

    def record_path(path):
      seen_paths.append(path)
      return fake_path

    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        epath_module=types.SimpleNamespace(Path=record_path),
        version_module=types.SimpleNamespace(__version__='2.24.2'),
    )

    self.assertFalse(plugin._is_cache_stale('gs://bucket/run/'))
    plugin._write_cache_version_file('gs://bucket/run/')
    self.assertEqual(
        seen_paths,
        [
            'gs://bucket/run/cache_version.txt',
            'gs://bucket/run/cache_version.txt',
        ],
    )

  def test_is_cache_stale_rejects_local_symlink(self):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'symlink_read_run')
    run_dir.mkdir(parents=True)
    target = epath.Path(self.logdir, 'external_version.txt')
    target.write_text('2.24.2')
    version_path = os.path.join(str(run_dir), profile_plugin.CACHE_VERSION_FILE)
    os.symlink(str(target), version_path)

    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        version_module=types.SimpleNamespace(__version__='2.24.2'),
    )

    with self.assertLogs(profile_plugin.logger, level='WARNING') as logs:
      self.assertTrue(plugin._is_cache_stale(str(run_dir)))

    self.assertIn(
        'Refusing to read symlink cache version file', '\n'.join(logs.output)
    )

  def test_write_cache_version_file_replaces_local_symlink_atomically(self):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'symlink_write_run')
    run_dir.mkdir(parents=True)
    target = epath.Path(self.logdir, 'external_target.txt')
    target.write_text('sentinel')
    version_path = os.path.join(str(run_dir), profile_plugin.CACHE_VERSION_FILE)
    os.symlink(str(target), version_path)

    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        version_module=types.SimpleNamespace(__version__='2.24.2'),
    )

    plugin._write_cache_version_file(str(run_dir))

    self.assertEqual(target.read_text(), 'sentinel')
    self.assertFalse(os.path.islink(version_path))
    self.assertEqual(epath.Path(version_path).read_text(), '2.24.2')

  @absltest.skipUnless(hasattr(os, 'mkfifo'), 'Requires POSIX mkfifo support.')
  def test_cache_version_readers_reject_local_fifo_without_blocking(self):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'fifo_read_run')
    run_dir.mkdir(parents=True)
    cache_fifo = os.path.join(str(run_dir), profile_plugin.CACHE_VERSION_FILE)
    events_fifo = os.path.join(
        str(run_dir), profile_plugin.EVENTS_DB_CACHE_VERSION_FILE
    )
    events_plugin_fifo = os.path.join(
        str(run_dir), profile_plugin.EVENTS_DB_PLUGIN_VERSION_FILE
    )
    os.mkfifo(cache_fifo)
    os.mkfifo(events_fifo)
    os.mkfifo(events_plugin_fifo)

    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        version_module=types.SimpleNamespace(__version__='2.24.2'),
    )

    with self.assertLogs(profile_plugin.logger, level='WARNING') as logs:
      self.assertTrue(plugin._is_cache_stale(str(run_dir)))
      self.assertFalse(plugin._has_valid_events_db_cache_version(str(run_dir)))
      self.assertFalse(plugin._has_valid_events_db_plugin_version(str(run_dir)))

    log_output = '\n'.join(logs.output)
    self.assertIn('Refusing to read non-regular cache version file', log_output)
    self.assertIn(
        'Refusing to read non-regular Events DB cache version file', log_output
    )
    self.assertIn(
        'Refusing to read non-regular Events DB plugin version file', log_output
    )

  @absltest.skipUnless(
      hasattr(os, 'fchmod') and hasattr(os, 'chmod'),
      'Requires POSIX chmod/fchmod support.',
  )
  @parameterized.named_parameters(
      ('owner_only_dir', 0o700, 0o600),
      ('group_readable_dir', 0o750, 0o640),
      ('world_readable_dir', 0o755, 0o644),
      ('group_writable_dir_no_write_leak', 0o775, 0o644),
  )
  def test_write_cache_version_file_preserves_directory_read_permissions(
      self, dir_mode, expected_file_mode
  ):
    run_dir = epath.Path(
        self.logdir, 'plugins', 'profile', f'perms_{oct(dir_mode)}'
    )
    run_dir.mkdir(parents=True)
    os.chmod(str(run_dir), dir_mode)

    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        version_module=types.SimpleNamespace(__version__='2.24.2'),
    )

    plugin._write_cache_version_file(str(run_dir))

    version_path = os.path.join(str(run_dir), profile_plugin.CACHE_VERSION_FILE)
    self.assertEqual(
        stat.S_IMODE(os.stat(version_path).st_mode), expected_file_mode
    )

  def test_cache_version_helpers_use_epath_for_virtual_fs_and_custom_epath(
      self,
  ):
    local_dir = epath.Path(self.logdir, 'plugins', 'profile', 'custom_epath')
    local_dir.mkdir(parents=True)

    def assert_routes_via_custom_epath(run_dir: str) -> None:
      seen_paths = []
      written = []
      fake_path = self._make_fake_epath_path('2.24.2', written=written)

      def record_path(path: str):
        seen_paths.append(path)
        return fake_path

      plugin = utils.create_profile_plugin(
          self.logdir,
          self.multiplexer,
          epath_module=types.SimpleNamespace(Path=record_path),
          version_module=types.SimpleNamespace(__version__='2.24.2'),
      )

      self.assertFalse(plugin._is_cache_stale(run_dir))
      plugin._write_cache_version_file(run_dir)
      expected = os.path.join(run_dir, profile_plugin.CACHE_VERSION_FILE)
      self.assertEqual(seen_paths, [expected, expected])
      self.assertEqual(written, ['2.24.2'])

    for run_dir in ('/virtual_fs/nonexistent/run', str(local_dir)):
      with self.subTest(run_dir=run_dir):
        assert_routes_via_custom_epath(run_dir)

  def test_cache_version_helpers_fallback_to_default_epath_for_virtual_fs_path(
      self,
  ):
    seen_paths = []
    written = []
    fake_path = self._make_fake_epath_path('2.24.2', written=written)

    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        version_module=types.SimpleNamespace(__version__='2.24.2'),
    )
    virtual_run_dir = '/virtual_fs/nonexistent/run'
    with mock.patch.object(
        epath,
        'Path',
        side_effect=lambda path: seen_paths.append(path) or fake_path,
    ):
      self.assertFalse(plugin._is_cache_stale(virtual_run_dir))
      plugin._write_cache_version_file(virtual_run_dir)

    expected = os.path.join(virtual_run_dir, profile_plugin.CACHE_VERSION_FILE)
    self.assertEqual(seen_paths, [expected, expected])
    self.assertEqual(written, ['2.24.2'])

  def test_get_valid_hosts_joins_remote_uris_with_posix_slash(self):
    seen_paths = []
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        epath_module=types.SimpleNamespace(
            Path=lambda path: seen_paths.append(path) or path
        ),
    )

    with mock.patch.object(
        os.path, 'join', side_effect=lambda *parts: '\\'.join(parts)
    ):
      hosts, asset_paths = plugin._get_valid_hosts(
          'gs://bucket/run',
          'run',
          'overview_page',
          hosts_param=None,
          host='host1',
          xplane_basenames=['host1.xplane.pb'],
      )

    self.assertEqual(hosts, ['host1'])
    self.assertEqual(asset_paths, ['gs://bucket/run/host1.xplane.pb'])
    self.assertEqual(seen_paths, ['gs://bucket/run/host1.xplane.pb'])

  def test_data_impl_does_not_stamp_cache_version_when_data_is_none(self):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'none_run')
    run_dir.mkdir(parents=True)
    (run_dir / 'host1.xplane.pb').write_bytes(b'xplane')
    cache_version_path = run_dir / profile_plugin.CACHE_VERSION_FILE
    cache_version_path.write_text('2.9.0')

    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, return_value=(None, 'application/json')
    )
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=mock_xspace,
        version_module=types.SimpleNamespace(__version__='2.24.2'),
    )

    data, _, _ = plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='none_run', tool='overview_page', host='host1'
            )
        )
    )

    self.assertIsNone(data)
    self.assertEqual(cache_version_path.read_text(), '2.9.0')

  @parameterized.named_parameters(
      ('true_str', 'true', False, True),
      ('one_str', '1', False, True),
      ('false_str', 'false', True, False),
      ('zero_str', '0', True, False),
      ('bool_true', True, False, True),
      ('bool_false', False, True, False),
      ('missing_uses_default', None, True, True),
  )
  def test_get_bool_arg(self, raw_value, default, expected):
    args = {} if raw_value is None else {'flag': raw_value}
    self.assertIs(profile_plugin._get_bool_arg(args, 'flag', default), expected)

  @parameterized.named_parameters(
      ('memory_viewer', 'memory_viewer'),
      ('megascale_stats', 'megascale_stats'),
  )
  def test_data_impl_stale_cache_forwards_use_saved_result_false_to_wrapper(
      self, tool
  ):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'stale_run')
    run_dir.mkdir(parents=True)
    (run_dir / 'host1.xplane.pb').write_bytes(b'xplane')
    (run_dir / profile_plugin.CACHE_VERSION_FILE).write_text('2.9.0')

    mock_wrapper = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=(b'{}', True, _pywrap_profiler_plugin.StatusCode.OK),
    )
    plugin = utils.create_profile_plugin(
        self.logdir,
        self.multiplexer,
        xspace_to_tool_data_fn=lambda paths, t, params: (
            convert.xspace_to_tool_data(
                paths, t, params, xspace_wrapper_func=mock_wrapper
            )
        ),
        version_module=types.SimpleNamespace(__version__='2.24.2'),
    )

    plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(run='stale_run', tool=tool, host='host1')
        )
    )

    mock_wrapper.assert_called_once()
    self.assertIs(mock_wrapper.call_args.args[2]['use_saved_result'], False)

  def test_generate_runs_skips_unreadable_dir_and_keeps_siblings(self):
    os.makedirs(
        os.path.join(self.logdir, 'good_team', 'plugins', 'profile', 'run_ok')
    )
    os.makedirs(
        os.path.join(self.logdir, 'bad_team', 'plugins', 'profile', 'run_bad')
    )
    plugin = utils.create_profile_plugin(self.logdir, self.multiplexer)
    original_list_assets = plugin_asset_util.ListAssets

    def flaky_list_assets(run_path, plugin_name):
      if run_path.endswith('bad_team'):
        raise PermissionError('Permission denied')
      return original_list_assets(run_path, plugin_name)

    with mock.patch.object(
        plugin_asset_util,
        'ListAssets',
        side_effect=flaky_list_assets,
        autospec=True,
    ):
      runs = list(plugin.generate_runs())

    self.assertEqual(runs, ['good_team/run_ok'])

  def test_generate_runs_handles_trailing_double_slash_relative_and_file_plugins(
      self,
  ):
    os.makedirs(os.path.join(self.logdir, 'plugins', 'profile', 'root_run'))
    os.makedirs(
        os.path.join(self.logdir, 'sub', 'plugins', 'profile', 'nested_run')
    )

    # Trailing '//' must still discover nested runs via fs.glob.
    trailing_plugin = utils.create_profile_plugin(
        self.logdir + '//', self.multiplexer
    )
    self.assertCountEqual(
        list(trailing_plugin.generate_runs()), ['root_run', 'sub/nested_run']
    )

    # Relative '.' logdir must discover nested runs without ValueError fallback.
    orig_cwd = os.getcwd()
    self.addCleanup(os.chdir, orig_cwd)
    os.chdir(self.logdir)
    rel_plugin = utils.create_profile_plugin('.', self.multiplexer)
    with mock.patch.object(
        type(epath.Path(self.logdir)),
        'walk',
        side_effect=AssertionError('unexpected fallback walk'),
        autospec=True,
    ):
      self.assertCountEqual(
          list(rel_plugin.generate_runs()), ['root_run', 'sub/nested_run']
      )

    # File-typed 'plugins' must not crash generate_runs().
    file_plugins_dir = self.create_tempdir().full_path
    with open(os.path.join(file_plugins_dir, 'plugins'), 'w') as f:
      f.write('not a dir')
    file_plugin = utils.create_profile_plugin(
        file_plugins_dir, self.multiplexer
    )
    self.assertEmpty(list(file_plugin.generate_runs()))

  @parameterized.named_parameters(
      ('bare_pb', 'xplane.pb'),
      ('dot_pb', '.xplane.pb'),
      ('bare_riegeli', 'xplane.riegeli'),
      ('dot_riegeli', '.xplane.riegeli'),
  )
  def test_hostless_xplane_files_supported_end_to_end(self, filename):
    session_dir = epath.Path(self.create_tempdir().full_path, 'hostless_run')
    session_dir.mkdir()
    (session_dir / filename).write_bytes(b'xplane')
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data,
        return_value=('{"ok":true}', 'application/json'),
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )

    runs_req = utils.make_data_request(
        utils.DataRequestOptions(session_path=str(session_dir))
    )
    self.assertEqual(plugin.runs_imp(runs_req), ['hostless_run'])

    hosts = plugin.host_impl('hostless_run', 'overview_page', runs_req)
    self.assertEqual(hosts, [{'hostname': 'default'}])

    for requested_host in ('default', None):
      mock_xspace.reset_mock()
      data_req = utils.make_data_request(
          utils.DataRequestOptions(
              run='hostless_run',
              tool='overview_page',
              host=requested_host,
              session_path=str(session_dir),
          )
      )
      data, content_type, _ = plugin.data_impl(data_req)
      self.assertEqual(data, '{"ok":true}')
      self.assertEqual(content_type, 'application/json')
      paths, _, params = mock_xspace.call_args.args
      self.assertEqual([str(p) for p in paths], [str(session_dir / filename)])
      self.assertEqual(params['hosts'], ['default'])

  def test_explicit_default_xplane_takes_precedence_over_hostless(self):
    session_dir = epath.Path(self.create_tempdir().full_path, 'collision_run')
    session_dir.mkdir()
    (session_dir / 'default.xplane.pb').write_bytes(b'explicit')
    (session_dir / 'xplane.pb').write_bytes(b'hostless')
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, return_value=('{}', 'application/json')
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )

    req = utils.make_data_request(
        utils.DataRequestOptions(
            run='collision_run',
            tool='overview_page',
            host='default',
            session_path=str(session_dir),
        )
    )
    plugin.data_impl(req)
    paths, _, params = mock_xspace.call_args.args
    self.assertEqual(
        [str(p) for p in paths], [str(session_dir / 'default.xplane.pb')]
    )
    self.assertEqual(params['hosts'], ['default'])

  def test_hosts_from_xplane_filenames_hostless_opt_in_default(self):
    self.assertEqual(
        profile_plugin.hosts_from_xplane_filenames(
            ['.xplane.pb'], 'overview_page'
        ),
        [],
    )
    self.assertEqual(
        profile_plugin.hosts_from_xplane_filenames(
            ['.xplane.pb'], 'overview_page', include_hostless_default=True
        ),
        ['default'],
    )
    self.assertEqual(
        profile_plugin.hosts_from_xplane_filenames(
            ['host1.hlo_proto.pb'], 'graph_viewer'
        ),
        ['host1'],
    )

  def test_single_host_tool_prefers_named_host_over_synthetic_but_keeps_explicit_default(
      self,
  ):
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, return_value=('{}', 'application/json')
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )

    # Mixed hostless + named ('z_host' > 'default'): prefer named 'z_host'.
    synth_dir = epath.Path(self.create_tempdir().full_path, 'synth_mixed')
    synth_dir.mkdir()
    (synth_dir / 'xplane.pb').write_bytes(b'hostless')
    (synth_dir / 'z_host.xplane.pb').write_bytes(b'named')
    plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='synth_mixed',
                tool='memory_profile',
                session_path=str(synth_dir),
            )
        )
    )
    self.assertEqual(mock_xspace.call_args.args[2]['hosts'], ['z_host'])

    # Explicit 'default.xplane.pb' + 'z_host.xplane.pb': keep 'default'.
    mock_xspace.reset_mock()
    explicit_dir = epath.Path(self.create_tempdir().full_path, 'explicit_mixed')
    explicit_dir.mkdir()
    (explicit_dir / 'default.xplane.pb').write_bytes(b'explicit')
    (explicit_dir / 'z_host.xplane.pb').write_bytes(b'named')
    plugin.data_impl(
        utils.make_data_request(
            utils.DataRequestOptions(
                run='explicit_mixed',
                tool='memory_profile',
                session_path=str(explicit_dir),
            )
        )
    )
    self.assertEqual(mock_xspace.call_args.args[2]['hosts'], ['default'])

  def test_get_tools_sorts_mixed_hostless_xplane_variants_without_type_error(
      self,
  ):
    with mock.patch.object(
        convert,
        'xspace_to_tool_names',
        return_value=['overview_page'],
        autospec=True,
    ) as mock_tool_names:
      tools = profile_plugin._get_tools(
          ['xplane.pb', '.xplane.pb', 'host0.xplane.pb'], '/tmp/run'
      )
    self.assertEqual(tools, {'overview_page'})
    mock_tool_names.assert_called_once_with([
        '/tmp/run/host0.xplane.pb',
        '/tmp/run/.xplane.pb',
        '/tmp/run/xplane.pb',
    ])

  def test_data_csv_route_returns_404_on_missing_xplane_file(self):
    os.makedirs(os.path.join(self.logdir, 'plugins', 'profile', 'empty_run'))
    plugin = utils.create_profile_plugin(self.logdir, self.multiplexer)
    client = werkzeug_test.Client(plugin.data_csv_route, wrappers.Response)
    response = client.get('?run=empty_run&tag=overview_page')
    self.assertEqual(response.status_code, 404)

  @parameterized.named_parameters(
      ('hlo_op_profile', 'hlo_op_profile', 'op_profile'),
      ('input_pipeline', 'input_pipeline', 'input_pipeline_analyzer'),
      ('tensorflow_stats', 'tensorflow_stats', 'framework_op_stats'),
      ('hlo_op_stats', 'hlo_op_stats', 'hlo_stats'),
  )
  def test_data_impl_normalizes_tool_aliases(self, alias_tool, canonical_tool):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'alias_run')
    run_dir.mkdir(parents=True)
    (run_dir / 'host1.xplane.pb').write_bytes(b'xplane')
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data,
        return_value=('{}', 'application/json'),
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )

    req = utils.make_data_request(
        utils.DataRequestOptions(run='alias_run', tool=alias_tool, host='host1')
    )
    data, content_type, _ = plugin.data_impl(req)

    self.assertEqual(data, '{}')
    self.assertEqual(content_type, 'application/json')
    mock_xspace.assert_called_once()
    self.assertEqual(mock_xspace.call_args.args[1], canonical_tool)

  @parameterized.named_parameters(
      ('missing_tag', {'run': 'alias_run'}),
      ('empty_tag', {'run': 'alias_run', 'tag': ''}),
  )
  def test_data_impl_missing_or_empty_tag_returns_early(self, query_string):
    plugin = utils.create_profile_plugin(self.logdir, self.multiplexer)
    req = wrappers.Request.from_values(query_string=query_string)
    with mock.patch.object(
        plugin, '_run_dir', wraps=plugin._run_dir, autospec=True
    ) as spy_run_dir:
      data, content_type, encoding = plugin.data_impl(req)

    self.assertIsNone(data)
    self.assertEqual(content_type, 'application/json')
    self.assertIsNone(encoding)
    spy_run_dir.assert_not_called()

  def test_hosts_from_xplane_filenames_handles_aliases(self):
    filenames = ['host1.xplane.pb', 'host2.xplane.pb']
    self.assertEqual(
        profile_plugin.hosts_from_xplane_filenames(filenames, 'input_pipeline'),
        ['ALL_HOSTS', 'host1', 'host2'],
    )
    self.assertEqual(
        profile_plugin.hosts_from_xplane_filenames(
            filenames, 'tensorflow_stats'
        ),
        ['ALL_HOSTS', 'host1', 'host2'],
    )

  @parameterized.named_parameters(
      ('true_str', 'true', True),
      ('upper_true_str', 'True', True),
      ('one_str', '1', True),
      ('false_str', 'false', False),
      ('zero_str', '0', False),
      ('empty_str', '', False),
      ('invalid_str', 'invalid', False),
      ('omitted', None, None),
  )
  def test_data_impl_forwards_apply_time_scale_multiplier(
      self, raw_arg, expected_value
  ):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'roofline_run')
    run_dir.mkdir(parents=True)
    (run_dir / 'host1.xplane.pb').write_bytes(b'xplane')
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, return_value=('{}', 'application/json')
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )

    req = utils.make_data_request(
        utils.DataRequestOptions(
            run='roofline_run', tool='roofline_model', host='host1'
        )
    )
    if raw_arg is not None:
      req.args['apply_time_scale_multiplier'] = raw_arg
    plugin.data_impl(req)

    mock_xspace.assert_called_once()
    params = mock_xspace.call_args.args[2]
    self.assertNotIn('session_id', params)
    self.assertIs(params.get('apply_time_scale_multiplier'), expected_value)

  @parameterized.named_parameters(
      ('one_is_true', '1', True),
      ('zero_is_false', '0', False),
      ('true_is_true', 'true', True),
      ('upper_true_is_true', 'True', True),
      ('false_is_false', 'false', False),
      ('empty_is_false', '', False),
      ('invalid_is_false', 'invalid', False),
  )
  def test_data_impl_boolean_args_parse_consistently(
      self, raw_arg, expected_value
  ):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'bool_args_run')
    run_dir.mkdir(parents=True)
    (run_dir / 'host1.xplane.pb').write_bytes(b'xplane')
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, return_value=('{}', 'application/json')
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )

    req = utils.make_data_request(
        utils.DataRequestOptions(
            run='bool_args_run', tool='roofline_model', host='host1'
        )
    )
    req.args['program_serving_metadata'] = raw_arg
    req.args['show_zeros'] = raw_arg
    plugin.data_impl(req)

    mock_xspace.assert_called_once()
    params = mock_xspace.call_args.args[2]
    self.assertIs(params['program_serving_metadata'], expected_value)
    self.assertIs(params['show_zeros'], expected_value)

  def test_data_impl_forwards_inference_profile_session_and_columns(self):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'inference_run')
    run_dir.mkdir(parents=True)
    (run_dir / 'host1.xplane.pb').write_bytes(b'xplane')
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, return_value=('{}', 'application/json')
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )

    req = utils.make_data_request(
        utils.DataRequestOptions(
            run='inference_run', tool='inference_profile', host='host1'
        )
    )
    req.args['request_column'] = 'Total Latency'
    req.args['batch_column'] = 'Batch Latency'
    data, content_type, _ = plugin.data_impl(req)

    self.assertEqual(data, '{}')
    self.assertEqual(content_type, 'application/json')
    mock_xspace.assert_called_once()
    params = mock_xspace.call_args.args[2]
    self.assertEqual(params['session_id'], 'inference_run')
    self.assertEqual(params['request_column'], 'Total Latency')
    self.assertEqual(params['batch_column'], 'Batch Latency')
    self.assertNotIn('show_zeros', params)

  @parameterized.named_parameters(
      ('true_str', 'true', True),
      ('upper_true_str', 'True', True),
      ('one_str', '1', True),
      ('false_str', 'false', False),
      ('zero_str', '0', False),
      ('empty_str', '', False),
      ('invalid_str', 'invalid', False),
      ('omitted', None, False),
  )
  def test_data_impl_memory_viewer_timeline_flag(self, raw_arg, expected_set):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'mem_viewer_run')
    run_dir.mkdir(parents=True)
    (run_dir / 'host1.xplane.pb').write_bytes(b'xplane')
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, return_value=('{}', 'application/json')
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )

    req = utils.make_data_request(
        utils.DataRequestOptions(
            run='mem_viewer_run', tool='memory_viewer', host='host1'
        )
    )
    if raw_arg is not None:
      req.args['view_memory_allocation_timeline'] = raw_arg
    plugin.data_impl(req)

    mock_xspace.assert_called_once()
    params = mock_xspace.call_args.args[2]
    self.assertEqual(
        params.get('view_memory_allocation_timeline', False), expected_set
    )
    self.assertEqual('view_memory_allocation_timeline' in params, expected_set)

  @parameterized.named_parameters(
      ('true_str', 'true', 1),
      ('upper_true_str', 'True', 1),
      ('one_str', '1', 1),
      ('false_str', 'false', 0),
      ('zero_str', '0', 0),
      ('empty_str', '', 0),
      ('invalid_str', 'invalid', 0),
      ('omitted', None, 0),
  )
  def test_data_impl_graph_viewer_boolean_options(self, raw_arg, expected_int):
    run_dir = epath.Path(self.logdir, 'plugins', 'profile', 'graph_viewer_run')
    run_dir.mkdir(parents=True)
    (run_dir / 'host1.xplane.pb').write_bytes(b'xplane')
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, return_value=('{}', 'application/json')
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )

    req = utils.make_data_request(
        utils.DataRequestOptions(
            run='graph_viewer_run', tool='graph_viewer', host='host1'
        )
    )
    if raw_arg is not None:
      req.args['show_metadata'] = raw_arg
      req.args['merge_fusion'] = raw_arg
    plugin.data_impl(req)

    mock_xspace.assert_called_once()
    graph_opts = mock_xspace.call_args.args[2]['graph_viewer_options']
    self.assertEqual(graph_opts['show_metadata'], expected_int)
    self.assertEqual(graph_opts['merge_fusion'], expected_int)


class HttpHeadersErrorsAndCsvTest(parameterized.TestCase):
  """Tests font MIME types and HTTP response header negotiation."""

  def setUp(self):
    super().setUp()
    self.logdir = self.create_tempdir().full_path
    self.multiplexer = plugin_event_multiplexer.EventMultiplexer()
    self.plugin = utils.create_profile_plugin(self.logdir, self.multiplexer)

  @parameterized.named_parameters(
      ('materialicons', profile_plugin.MATERIALICONS_WOFF2_ROUTE),
      ('material_symbols', profile_plugin.MATERIAL_SYMBOLS_WOFF2_ROUTE),
  )
  def test_static_file_route_serves_woff2_uncompressed(self, route):
    font_bytes = b'wOF2' + b'\x00' * 512
    client = werkzeug_test.Client(
        self.plugin.static_file_route, wrappers.Response
    )
    with mock.patch.object(
        self.plugin,
        '_read_static_file_impl',
        return_value=font_bytes,
        autospec=True,
    ):
      resp = client.get(route, headers={'Accept-Encoding': 'gzip'})

    self.assertEqual(resp.status_code, 200)
    self.assertEqual(resp.headers.get('Content-Type'), 'font/woff2')
    self.assertNotIn('Content-Encoding', resp.headers)
    self.assertEqual(
        resp.headers.get('Vary'), profile_plugin.CROSS_ORIGIN_VARY_HEADER
    )
    self.assertEqual(resp.get_data(), font_bytes)

  def test_respond_without_request_preserves_legacy_gzip_for_small_body(self):
    resp = profile_plugin.respond({'ok': True}, 'application/json')
    self.assertEqual(resp.headers.get('Content-Encoding'), 'gzip')
    self.assertEqual(
        json.loads(gzip.decompress(resp.get_data()).decode('utf-8')),
        {'ok': True},
    )

  @parameterized.named_parameters(
      ('gzip', 'gzip', True),
      ('x_gzip', 'x-gzip', True),
      ('gzip_in_list', 'br, gzip, deflate', True),
      ('gzip_partial_q', 'gzip;q=0.5, identity;q=0.2', True),
      ('wildcard', '*', True),
      ('wildcard_partial_q', '*;q=0.5', True),
      ('absent', None, False),
      ('identity', 'identity', False),
      ('br_only', 'br', False),
      ('gzip_q0', 'gzip;q=0', False),
      ('gzip_q0_identity', 'gzip;q=0, identity', False),
      ('gzip_q0_wildcard', 'gzip;q=0, *', False),
      ('x_gzip_q0_wildcard', 'x-gzip;q=0, *', False),
      ('wildcard_q0', '*;q=0', False),
  )
  def test_respond_accept_encoding_negotiation(
      self, accept_encoding, expect_gzip
  ):
    headers = (
        {'Accept-Encoding': accept_encoding}
        if accept_encoding is not None
        else {}
    )
    request = wrappers.Request.from_values(headers=headers)
    payload = b'x' * 512
    resp = profile_plugin.respond(payload, 'text/plain', request=request)

    self.assertEqual(
        resp.headers.get('Vary'),
        f'{profile_plugin.CROSS_ORIGIN_VARY_HEADER}, Accept-Encoding',
    )
    if expect_gzip:
      self.assertEqual(resp.headers.get('Content-Encoding'), 'gzip')
      self.assertEqual(gzip.decompress(resp.get_data()), payload)
    else:
      self.assertNotIn('Content-Encoding', resp.headers)
      self.assertEqual(resp.get_data(), payload)

  def test_respond_skips_gzip_for_small_bodies_and_merges_custom_vary(self):
    request = wrappers.Request.from_values(headers={'Accept-Encoding': 'gzip'})
    short_resp = profile_plugin.respond(
        'short body',
        'text/plain',
        extra_headers={'Vary': 'Accept-Language'},
        request=request,
    )
    self.assertNotIn('Content-Encoding', short_resp.headers)
    self.assertEqual(short_resp.get_data(), b'short body')
    self.assertEqual(short_resp.headers.get('Vary'), 'Accept-Language')

    large_resp = profile_plugin.respond(
        'x' * 512,
        'text/plain',
        extra_headers={'Vary': 'Accept-Language'},
        request=request,
    )
    self.assertEqual(large_resp.headers.get('Content-Encoding'), 'gzip')
    self.assertEqual(
        large_resp.headers.get('Vary'), 'Accept-Language, Accept-Encoding'
    )

  def test_respond_non_vary_extra_headers_keeps_default_vary(self):
    request = wrappers.Request.from_values(headers={'Accept-Encoding': 'gzip'})
    short_resp = profile_plugin.respond(
        'short body',
        'text/plain',
        extra_headers={'Cache-Control': 'no-cache'},
        request=request,
    )
    self.assertEqual(short_resp.headers.get('Cache-Control'), 'no-cache')
    self.assertEqual(
        short_resp.headers.get('Vary'), profile_plugin.CROSS_ORIGIN_VARY_HEADER
    )

    large_resp = profile_plugin.respond(
        'x' * 512,
        'text/plain',
        extra_headers={'Cache-Control': 'no-cache'},
        request=request,
    )
    self.assertEqual(large_resp.headers.get('Cache-Control'), 'no-cache')
    self.assertEqual(
        large_resp.headers.get('Vary'), profile_plugin._RESPONSE_VARY_HEADER
    )

  def test_respond_preencoded_payload_not_double_compressed_or_varied(self):
    compressed = gzip.compress(b'x' * 512)
    request = wrappers.Request.from_values(headers={'Accept-Encoding': 'gzip'})

    default_vary_resp = profile_plugin.respond(
        compressed,
        'application/json',
        content_encoding='gzip',
        request=request,
    )
    self.assertEqual(default_vary_resp.headers.get('Content-Encoding'), 'gzip')
    self.assertEqual(default_vary_resp.get_data(), compressed)
    self.assertEqual(
        default_vary_resp.headers.get('Vary'),
        profile_plugin.CROSS_ORIGIN_VARY_HEADER,
    )

    custom_vary_resp = profile_plugin.respond(
        compressed,
        'application/json',
        content_encoding='gzip',
        extra_headers={'Vary': 'Accept-Language'},
        request=request,
    )
    self.assertEqual(custom_vary_resp.headers.get('Content-Encoding'), 'gzip')
    self.assertEqual(custom_vary_resp.get_data(), compressed)
    self.assertEqual(custom_vary_resp.headers.get('Vary'), 'Accept-Language')

  def test_version_route_honors_identity_accept_encoding(self):
    client = werkzeug_test.Client(
        profile_plugin.version_route, wrappers.Response
    )
    resp = client.get('/version', headers={'Accept-Encoding': 'identity'})
    self.assertEqual(resp.status_code, 200)
    self.assertNotIn('Content-Encoding', resp.headers)
    self.assertEqual(
        resp.headers.get('Vary'), profile_plugin.CROSS_ORIGIN_VARY_HEADER
    )
    self.assertEqual(resp.get_data().decode('utf-8'), version.__version__)

  @parameterized.named_parameters(
      ('data_route', lambda p: p.data_route),
      ('data_csv_route', lambda p: p.data_csv_route),
  )
  def test_data_routes_404_error_honors_identity_accept_encoding(
      self, route_fn
  ):
    client = werkzeug_test.Client(route_fn(self.plugin), wrappers.Response)
    resp = client.get(
        '/?run=missing_run&tag=overview_page',
        headers={'Accept-Encoding': 'identity'},
    )
    self.assertEqual(resp.status_code, 404)
    self.assertNotIn('Content-Encoding', resp.headers)

  @parameterized.named_parameters(
      ('too_many_hosts_400', 'hosts=host1,host1', 400),
      ('missing_host_404', 'host=missing_host', 404),
  )
  def test_generate_cache_host_errors_honor_identity_accept_encoding(
      self, host_query, expected_status
  ):
    session_dir = epath.Path(self.create_tempdir().full_path)
    (session_dir / 'host1.xplane.pb').touch()
    with mock.patch.object(
        self.plugin,
        'run_tools_imp',
        return_value=['trace_viewer@'],
        autospec=True,
    ):
      request = wrappers.Request.from_values(
          method='POST',
          query_string=f'session_path={session_dir}&{host_query}',
          headers={'Accept-Encoding': 'identity'},
      )
      resp = self.plugin._generate_cache_impl(request)
    self.assertEqual(resp.status_code, expected_status)
    self.assertNotIn('Content-Encoding', resp.headers)

  @parameterized.named_parameters(
      ('missing_device_type', '', b'device_type is required'),
      (
          'unsupported_device_type',
          '&device_type=invalid_tpu',
          b'Unsupported device_type: invalid_tpu',
      ),
  )
  def test_perf_counters_names_only_invalid_device_type_returns_400(
      self, device_query, expected_message
  ):
    data_client = werkzeug_test.Client(
        self.plugin.data_route, wrappers.Response
    )
    resp = data_client.get(f'?tag=perf_counters&names_only=1{device_query}')
    self.assertEqual(resp.status_code, 400)
    self.assertIn(expected_message, _get_response_data(resp))

    csv_client = werkzeug_test.Client(
        self.plugin.data_csv_route, wrappers.Response
    )
    csv_resp = csv_client.get(
        f'?run=any_run&tag=perf_counters&names_only=1{device_query}'
    )
    self.assertEqual(csv_resp.status_code, 400)
    self.assertIn(expected_message, _get_response_data(csv_resp))

  def test_trace_viewer_filesystem_errors_do_not_leak_logdir(self):
    run_dir = os.path.join(self.logdir, 'plugins', 'profile', 'tv_err_run')
    os.makedirs(run_dir)
    xplane_path = os.path.join(run_dir, 'host0.xplane.pb')
    with open(xplane_path, 'wb') as f:
      f.write(b'\xff\xff\xff\xff')
    client = werkzeug_test.Client(self.plugin.data_route, wrappers.Response)
    for tool in ('trace_viewer', 'trace_viewer@'):
      with self.subTest(tool=tool):
        resp = client.get(f'?run=tv_err_run&tag={tool}')
        body = _get_response_data(resp).decode('utf-8')
        self.assertEqual(resp.status_code, 500)
        self.assertNotIn(self.logdir, body)
        self.assertNotIn('host0.xplane.pb', body)

    # Client validation errors pass through as HTTP 400 with details intact.
    valid_run_dir = os.path.join(
        self.logdir, 'plugins', 'profile', 'tv_valid_run'
    )
    os.makedirs(valid_run_dir)
    with open(os.path.join(valid_run_dir, 'host0.xplane.pb'), 'wb') as f:
      f.write(b'')
    resp = client.get('?run=tv_valid_run&tag=trace_viewer@&resolution=abc')
    self.assertEqual(resp.status_code, 400)
    self.assertIn(b'resolution must be a number', _get_response_data(resp))

  @parameterized.named_parameters(
      (
          'trace_viewer_bad_request',
          'trace_viewer@',
          convert.BadRequestError('resolution must be a number'),
          400,
      ),
      (
          'graph_viewer_not_found',
          'graph_viewer',
          convert.NotFoundError('Unknown HLO node'),
          404,
      ),
      (
          'graph_viewer_bad_request',
          'graph_viewer',
          convert.BadRequestError('Can not load hlo proto from options.'),
          400,
      ),
      (
          'megascale_stats_not_found',
          'megascale_stats',
          convert.NotFoundError('No profile for missing_host'),
          404,
      ),
      (
          'internal_value_error',
          'graph_viewer',
          ValueError('Unexpected converter failure'),
          500,
      ),
  )
  def test_data_and_csv_routes_map_converter_exceptions_to_http_status(
      self, tool, error, expected_status
  ):
    run_dir = os.path.join(self.logdir, 'plugins', 'profile', 'err_run')
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, 'host0.xplane.pb'), 'wb') as f:
      f.write(b'xplane')
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data, side_effect=error
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )

    for route_name, route_app in (
        ('data', plugin.data_route),
        ('data_csv', plugin.data_csv_route),
    ):
      with self.subTest(route=route_name):
        client = werkzeug_test.Client(route_app, wrappers.Response)
        resp = client.get(f'?run=err_run&tag={tool}')
        self.assertEqual(resp.status_code, expected_status)
        self.assertIn(str(error).encode('utf-8'), _get_response_data(resp))

  def test_invalid_parameter_error_inherits_from_bad_request_error(self):
    self.assertTrue(
        issubclass(
            profile_plugin.InvalidParameterError, convert.BadRequestError
        )
    )
    self.assertEqual(profile_plugin.InvalidParameterError.http_status, 400)
    with self.assertRaises(convert.BadRequestError):
      raise profile_plugin.InvalidParameterError('bad param')

  def _make_csv_route_client(self, payload_json: str) -> werkzeug_test.Client:
    run_dir = os.path.join(self.logdir, 'plugins', 'profile', 'csv_run')
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, 'host0.xplane.pb'), 'wb') as f:
      f.write(b'xplane')
    mock_xspace = mock.create_autospec(
        convert.xspace_to_tool_data,
        return_value=(payload_json, 'application/json'),
    )
    plugin = utils.create_profile_plugin(
        self.logdir, self.multiplexer, xspace_to_tool_data_fn=mock_xspace
    )
    return werkzeug_test.Client(plugin.data_csv_route, wrappers.Response)

  @parameterized.named_parameters(
      ('default_table', '', '"Op"\n"IDLE"\n"Add"\n'),
      ('second_table', '&table_index=1', '"Op"\n"Add"\n'),
  )
  def test_data_csv_route_selects_table_by_index(
      self, query_suffix, expected_csv
  ):
    multi_table_json = json.dumps([
        {
            'cols': [{'label': 'Op'}],
            'rows': [{'c': [{'v': 'IDLE'}]}, {'c': [{'v': 'Add'}]}],
        },
        {
            'cols': [{'label': 'Op'}],
            'rows': [{'c': [{'v': 'Add'}]}],
        },
    ])
    client = self._make_csv_route_client(multi_table_json)

    resp = client.get(f'?run=csv_run&tag=framework_op_stats{query_suffix}')

    self.assertEqual(resp.status_code, 200)
    self.assertEqual(_get_response_data(resp).decode('utf-8'), expected_csv)

  def test_data_csv_route_out_of_range_table_index_returns_400(self):
    multi_table_json = json.dumps([
        {'cols': [{'label': 'Op'}], 'rows': [{'c': [{'v': 'IDLE'}]}]},
        {'cols': [{'label': 'Op'}], 'rows': [{'c': [{'v': 'Add'}]}]},
    ])
    client = self._make_csv_route_client(multi_table_json)

    resp = client.get('?run=csv_run&tag=framework_op_stats&table_index=2')

    self.assertEqual(resp.status_code, 400)
    self.assertEqual(resp.mimetype, 'text/plain')
    self.assertIn(b'table_index 2 out of range', _get_response_data(resp))

  def test_data_csv_route_non_tabular_payload_returns_400(self):
    client = self._make_csv_route_client('{"byProgram": {}}')

    resp = client.get('?run=csv_run&tag=op_profile')

    self.assertEqual(resp.status_code, 400)
    self.assertEqual(resp.mimetype, 'text/plain')
    self.assertIn(b'Data format not suitable for CSV', _get_response_data(resp))

  @parameterized.named_parameters(
      ('omitted', '', 0),
      ('empty', 'table_index=', 0),
      ('zero', 'table_index=0', 0),
      ('positive', 'table_index=2', 2),
      (
          'int32_max',
          f'table_index={profile_plugin._INT32_MAX}',
          profile_plugin._INT32_MAX,
      ),
  )
  def test_get_validated_table_index_valid(self, query, expected):
    req = wrappers.Request.from_values(query_string=query)
    self.assertEqual(profile_plugin._get_validated_table_index(req), expected)

  @parameterized.named_parameters(
      ('alpha', 'table_index=abc'),
      ('negative', 'table_index=-1'),
      ('underscore', 'table_index=1_0'),
      ('non_ascii_digit', 'table_index=\u0661'),
      ('int32_overflow', f'table_index={profile_plugin._INT32_MAX + 1}'),
      ('oversized', f'table_index={"9" * 5000}'),
  )
  def test_get_validated_table_index_invalid_raises(self, query):
    req = wrappers.Request.from_values(query_string=query)
    with self.assertRaisesRegex(
        profile_plugin.InvalidParameterError,
        profile_plugin._INVALID_TABLE_INDEX_ERROR,
    ):
      profile_plugin._get_validated_table_index(req)


if __name__ == '__main__':
  absltest.main()
