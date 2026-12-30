import dataclasses
import inspect
import io
import json
import os
import pathlib
import sys
import tempfile
import types
from typing import Any
from unittest import mock

import fire

from absl.testing import absltest
from absl.testing import parameterized
from xprof import server
from xprof.cli import xprof_cli
from xprof.cli.internal import remote_trace
from xprof.cli.internal import trace_selection
from xprof.cli.tools import get_hlo_stats_tool
from xprof.cli.tools import get_kernel_stats_tool
from xprof.cli.tools import get_kpi_metrics_tool
from xprof.cli.tools import install_skills_tool
from xprof.cli.tools.oss import diff_sessions_tool


def _trace_only_tool(session_id: str):
  """A tool that is not marked as accepting a compiler dump directory."""
  return {'session_id': session_id}


@dataclasses.dataclass
class _SampleResult:
  status: str
  count: int


def _sample_dataclass_tool():
  return _SampleResult(status='ok', count=3)


def _sample_dict_tool():
  return {'status': 'success', 'items': [1, 2]}


def _sample_list_tool():
  return [{'name': 'a'}, {'name': 'b'}]


def _dummy_tool_with_limit(session_id: str, limit: int = 10):
  """A tool with a required session arg followed by a defaulted positional."""
  return {'session_id': session_id, 'limit': limit}


def _dummy_tool_session_only(session_id: str):
  """A tool whose only parameter is a required session arg."""
  return {'session_id': session_id}


_LLO_DATA_ABSENT_PAYLOAD = {
    'status': 'UNAVAILABLE',
    'reason': 'LLO_DATA_ABSENT',
    'error': 'LLO trace data is not available in this session.',
}


def _payload_tool(session_id: str, status: str = '') -> str:
  """A tool that returns a JSON payload with the given `status`."""
  del session_id
  if status == 'UNAVAILABLE':
    return json.dumps(_LLO_DATA_ABSENT_PAYLOAD, indent=2)
  payload: dict[str, Any] = {'rows': [1, 2]}
  if status:
    payload['status'] = status
  return json.dumps(payload, indent=2)


class XProfCliTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.cli: Any = xprof_cli.XProfCli

  @mock.patch.object(xprof_cli.XProfCli, 'get_hlo_module_content')
  def test_get_hlo_module_content(self, mock_get_content):
    self.cli.get_hlo_module_content(
        'session_123', fmt='text', module_name=None, max_lines=2000
    )
    mock_get_content.assert_called_with(
        'session_123', fmt='text', module_name=None, max_lines=2000
    )

  @mock.patch.object(xprof_cli.XProfCli, 'get_hlo_neighborhood')
  def test_get_hlo_neighborhood(self, mock_get_neighborhood):
    self.cli.get_hlo_neighborhood('session_123', 'instr_name', 2, None)
    mock_get_neighborhood.assert_called_with(
        'session_123', 'instr_name', 2, None
    )

  @mock.patch.object(xprof_cli.XProfCli, 'get_hlo_neighborhood')
  def test_get_hlo_neighborhood_with_op_name(self, mock_get_neighborhood):
    self.cli.get_hlo_neighborhood('session_123', op_name='instr_name')
    mock_get_neighborhood.assert_called_with(
        'session_123', op_name='instr_name'
    )

  @mock.patch.object(xprof_cli.XProfCli, 'get_hlo_text')
  def test_get_hlo_text(self, mock_get_hlo_text):
    self.cli.get_hlo_text('session_123', 'path', 'module_name', 'op_name')
    mock_get_hlo_text.assert_called_with(
        'session_123', 'path', 'module_name', 'op_name'
    )

  @mock.patch.object(xprof_cli.XProfCli, 'list_hlo_modules')
  def test_list_hlo_modules(self, mock_list_modules):
    self.cli.list_hlo_modules('session_123')
    mock_list_modules.assert_called_with('session_123')

  @mock.patch.object(xprof_cli.XProfCli, 'get_hlo_op_profile')
  def test_get_hlo_op_profile(self, mock_get_op_profile):
    self.cli.get_hlo_op_profile('session_123', 15)
    mock_get_op_profile.assert_called_with('session_123', 15)

  @mock.patch.object(xprof_cli.XProfCli, 'list_xplane_events')
  def test_list_xplane_events(self, mock_list_events):
    self.cli.list_xplane_events('session_123', '.*', '.*', None, None, 100, 0)
    mock_list_events.assert_called_with(
        'session_123', '.*', '.*', None, None, 100, 0
    )

  @mock.patch.object(xprof_cli.XProfCli, 'aggregate_xplane_events')
  def test_aggregate_xplane_events(self, mock_agg_events):
    self.cli.aggregate_xplane_events('session_123', '.*', '.*')
    mock_agg_events.assert_called_with('session_123', '.*', '.*')

  @mock.patch.object(xprof_cli.XProfCli, 'analyze_async_overlap')
  def test_analyze_async_overlap(self, mock_analyze_overlap):
    self.cli.analyze_async_overlap('session_123')
    mock_analyze_overlap.assert_called_with('session_123')

  @mock.patch.object(xprof_cli.XProfCli, 'get_xspace_proto')
  def test_get_xspace_proto(self, mock_get_xspace):
    self.cli.get_xspace_proto('session_123')
    mock_get_xspace.assert_called_with('session_123')

  @mock.patch.object(xprof_cli.XProfCli, 'get_overview')
  def test_get_overview(self, mock_get_overview):
    mock_get_overview.return_value = {'status': 'success'}
    result = self.cli.get_overview('session_123')
    mock_get_overview.assert_called_with('session_123')
    self.assertEqual(result, {'status': 'success'})

  @mock.patch.object(xprof_cli.XProfCli, 'get_profile_summary')
  def test_get_profile_summary(self, mock_get_summary):
    self.cli.get_profile_summary('session_123')
    mock_get_summary.assert_called_with('session_123')

  @mock.patch.object(xprof_cli.XProfCli, 'get_hosts')
  def test_get_hosts(self, mock_get_hosts):
    self.cli.get_hosts('session_123')
    mock_get_hosts.assert_called_with('session_123')

  @mock.patch.object(xprof_cli.XProfCli, 'get_roofline_model')
  def test_get_roofline_model(self, mock_get_roofline):
    self.cli.get_roofline_model('session_123')
    mock_get_roofline.assert_called_with('session_123')

  @mock.patch.object(xprof_cli.XProfCli, 'get_kpi_metrics')
  def test_get_kpi_metrics(self, mock_get_kpi):
    self.cli.get_kpi_metrics('session_123')
    mock_get_kpi.assert_called_with('session_123')

  @mock.patch.object(
      xprof_cli.XProfCli, 'get_kernel_utilization', autospec=True
  )
  def test_get_kernel_utilization(self, mock_get_kernel_util):
    self.cli.get_kernel_utilization('session_123', kernel_name='matmul')
    mock_get_kernel_util.assert_called_with('session_123', kernel_name='matmul')

  @mock.patch.object(xprof_cli.XProfCli, 'upload_trace', autospec=True)
  def test_upload_trace(self, mock_upload):
    self.cli.upload_trace('/path/to/trace.xplane.pb')
    mock_upload.assert_called_with('/path/to/trace.xplane.pb')

  def test_get_time_breakdown_is_registered(self):
    cli_dict = xprof_cli.cli_main()
    self.assertIn('get_time_breakdown', cli_dict)
    self.assertTrue(callable(cli_dict['get_time_breakdown']))

  @mock.patch.object(fire, 'Fire')
  def test_main(self, mock_fire):
    xprof_cli.main([])
    mock_fire.assert_called_once_with(mock.ANY, command=None, name='xprof')
    self.assertIsInstance(mock_fire.call_args[0][0], xprof_cli.XProfCli)

  @parameterized.named_parameters(
      ('unset', {}, '3'),
      ('user_value_kept', {'TF_CPP_MIN_LOG_LEVEL': '0'}, '0'),
  )
  def test_native_log_level_default(self, environ, expected_level):
    xprof_cli._set_native_log_level_default(environ)
    self.assertEqual(environ['TF_CPP_MIN_LOG_LEVEL'], expected_level)

  @parameterized.named_parameters(
      ('tool', ['get_overview', 'session_1'], True),
      ('dashed_tool', ['get-overview', 'session_1'], True),
      ('server', ['server', '--logdir=/tmp'], False),
      ('bare_flags', ['--logdir=/tmp'], False),
      ('no_args', [], False),
  )
  def test_is_tool_command(self, command, expected):
    self.assertEqual(
        xprof_cli._is_tool_command(command, {'get_overview'}), expected
    )

  def test_registration_does_not_load_tool_modules(self):
    tool = mock.MagicMock(__name__='lazy_tool')
    type(tool).__doc__ = mock.PropertyMock(side_effect=AssertionError('loaded'))

    lazy_tool = xprof_cli._LazyWrappedTool(tool)
    cli_class = type('Cli', (), {'lazy_tool': lazy_tool})

    self.assertEqual(
        (
            getattr(cli_class, 'lazy_tool'),
            getattr(cli_class(), 'lazy_tool'),
        ),
        (lazy_tool, lazy_tool),
    )

  def test_tools_are_registered_as_lazy_descriptors(self):
    # Read the class dict directly so that no descriptor runs and no tool
    # module loads. A `staticmethod` wrapper here would read each tool's
    # `__doc__` at import time.
    for name in xprof_cli._TOOLS:
      with self.subTest(name=name):
        self.assertIsInstance(
            xprof_cli.XProfCli.__dict__[name], xprof_cli._LazyWrappedTool
        )

  @parameterized.named_parameters(
      ('tool', ['xprof', 'get_llo_analysis', 'session_1'], '3'),
      (
          'alias_before_tool',
          ['xprof', '--session_dir=/tmp/trace', 'get_llo_analysis'],
          '3',
      ),
  )
  def test_main_sets_native_log_level_before_tool_runs(self, argv, expected):
    levels_seen_by_tool = []

    def recording_tool(session_id: str = ''):
      del session_id
      levels_seen_by_tool.append(os.environ.get('TF_CPP_MIN_LOG_LEVEL'))
      return '{}'

    clean_environ = {
        key: value
        for key, value in os.environ.items()
        if key != 'TF_CPP_MIN_LOG_LEVEL'
    }
    with (
        mock.patch.dict(os.environ, clean_environ, clear=True),
        mock.patch.object(
            xprof_cli.XProfCli, 'get_llo_analysis', staticmethod(recording_tool)
        ),
        mock.patch.object(sys, 'stdout', io.StringIO()),
    ):
      xprof_cli.main(argv)

    self.assertEqual(levels_seen_by_tool, [expected])

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=False)
  @mock.patch.object(server, server.start_server.__name__, autospec=True)
  def test_main_server_keeps_native_log_level(self, mock_start_server, _):
    clean_environ = {
        key: value
        for key, value in os.environ.items()
        if key != 'TF_CPP_MIN_LOG_LEVEL'
    }
    with mock.patch.dict(os.environ, clean_environ, clear=True):
      xprof_cli.main(['xprof', 'server', '--logdir=/tmp/log'])
      level = os.environ.get('TF_CPP_MIN_LOG_LEVEL')

    mock_start_server.assert_called_once()
    self.assertIsNone(level)

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=False)
  @mock.patch.object(server, server.start_server.__name__, autospec=True)
  def test_server_default_env_and_custom_host(self, mock_start_server, _):
    with mock.patch.dict(os.environ, {'XPROF_HOST': ''}, clear=False):
      self.cli.server('/tmp/log')
    self.assertEqual(mock_start_server.call_args.kwargs['host'], '127.0.0.1')
    self.assertEqual(mock_start_server.call_args.kwargs['logdir'], '/tmp/log')
    self.assertNotIn('default_logdir', mock_start_server.call_args.kwargs)

    mock_start_server.reset_mock()
    with mock.patch.dict(os.environ, {'XPROF_HOST': '0.0.0.0'}, clear=False):
      self.cli.server('/tmp/log')
    self.assertEqual(mock_start_server.call_args.kwargs['host'], '0.0.0.0')

    mock_start_server.reset_mock()
    with mock.patch.dict(os.environ, {'XPROF_HOST': '127.0.0.1'}, clear=False):
      self.cli.server('/tmp/log', host='0.0.0.0')
    self.assertEqual(mock_start_server.call_args.kwargs['host'], '0.0.0.0')

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=False)
  @mock.patch.object(server, server.start_server.__name__, autospec=True)
  def test_server_allowed_hosts_env_and_cli_override(
      self, mock_start_server, _
  ):
    with mock.patch.dict(
        os.environ, {'XPROF_ALLOWED_HOSTS': ''}, clear=False
    ):
      self.cli.server('/tmp/log')
    self.assertIsNone(mock_start_server.call_args.kwargs['allowed_hosts'])

    mock_start_server.reset_mock()
    with mock.patch.dict(
        os.environ,
        {'XPROF_ALLOWED_HOSTS': 'proxy.example.com,*.svc.cluster.local'},
        clear=False,
    ):
      self.cli.server('/tmp/log')
    self.assertEqual(
        mock_start_server.call_args.kwargs['allowed_hosts'],
        'proxy.example.com,*.svc.cluster.local',
    )

    mock_start_server.reset_mock()
    with mock.patch.dict(
        os.environ, {'XPROF_ALLOWED_HOSTS': 'proxy.example.com'}, clear=False
    ):
      xprof_cli.main([
          'xprof',
          'server',
          '--logdir=/tmp/log',
          '--allowed_hosts=a.example.com,*.b.example.com',
      ])
    self.assertEqual(
        mock_start_server.call_args.kwargs['allowed_hosts'],
        'a.example.com,*.b.example.com',
    )

    mock_start_server.reset_mock()
    with mock.patch.dict(
        os.environ, {'XPROF_ALLOWED_HOSTS': ''}, clear=False
    ):
      xprof_cli.main([
          'xprof',
          'server',
          '--logdir=/tmp/log',
          '--allowed_hosts=host1,host2',
      ])
    self.assertEqual(
        mock_start_server.call_args.kwargs['allowed_hosts'],
        ('host1', 'host2'),
    )

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  @mock.patch.object(server, server.start_server.__name__, autospec=True)
  def test_server_oss_sets_client_logdir_and_default_logdir(
      self, mock_start_server, _
  ):
    client = xprof_cli.xprof_client.get_client()
    self.addCleanup(client.set_logdir, None)
    with mock.patch.object(
        client, client.set_logdir.__name__, wraps=client.set_logdir
    ) as spy_set_logdir:
      with mock.patch.dict(os.environ, {'XPROF_HOST': ''}, clear=False):
        self.cli.server('/tmp/oss_log')
    spy_set_logdir.assert_called_once_with('/tmp/oss_log')
    mock_start_server.assert_called_once()
    self.assertEqual(
        mock_start_server.call_args.kwargs['default_logdir'], '/tmp/oss_log'
    )
    self.assertNotIn('logdir', mock_start_server.call_args.kwargs)
    self.assertEqual(mock_start_server.call_args.kwargs['host'], '127.0.0.1')

    mock_start_server.reset_mock()
    self.cli.server('/tmp/oss_log', host='0.0.0.0')
    self.assertEqual(
        mock_start_server.call_args.kwargs['default_logdir'], '/tmp/oss_log'
    )
    self.assertNotIn('logdir', mock_start_server.call_args.kwargs)
    self.assertEqual(mock_start_server.call_args.kwargs['host'], '0.0.0.0')

  @parameterized.named_parameters(
      (
          'server_subcommand_short_h',
          ['server', '--logdir=/tmp/log', '-h'],
          ['server', '--logdir=/tmp/log', '--hide_capture_profile_button=True'],
      ),
      (
          'positional_logdir_short_h',
          ['/tmp/log', '-h'],
          ['/tmp/log', '--hide_capture_profile_button=True'],
      ),
      (
          'short_h_before_positional_logdir',
          ['-h', '/tmp/log'],
          ['--hide_capture_profile_button=True', '/tmp/log'],
      ),
      (
          'server_short_h_before_positional_logdir',
          ['server', '-h', '/tmp/log'],
          ['server', '--hide_capture_profile_button=True', '/tmp/log'],
      ),
      (
          'short_h_space_false_before_positional_logdir',
          ['-h', 'false', '/tmp/log'],
          ['--hide_capture_profile_button=False', '/tmp/log'],
      ),
      (
          'server_short_h_space_true_before_positional_logdir',
          ['server', '-h', 'true', '/tmp/log'],
          ['server', '--hide_capture_profile_button=True', '/tmp/log'],
      ),
      (
          'flag_first_short_h_equals',
          ['--logdir=/tmp/log', '-h=False'],
          ['--logdir=/tmp/log', '--hide_capture_profile_button=False'],
      ),
      (
          'lowercase_short_h_equals_false',
          ['server', '--logdir=/tmp/log', '-h=false'],
          [
              'server',
              '--logdir=/tmp/log',
              '--hide_capture_profile_button=False',
          ],
      ),
      (
          'lowercase_short_h_equals_true',
          ['server', '--logdir=/tmp/log', '-h=true'],
          ['server', '--logdir=/tmp/log', '--hide_capture_profile_button=True'],
      ),
      (
          'invalid_short_h_equals_forwarded_for_validation',
          ['server', '--logdir=/tmp/log', '-h=invalid'],
          [
              'server',
              '--logdir=/tmp/log',
              '--hide_capture_profile_button=invalid',
          ],
      ),
      (
          'host_flag_value_short_h_preserved',
          ['server', '--host', '-h'],
          ['server', '--host', '-h'],
      ),
      (
          'allowed_hosts_flag_value_short_h_preserved',
          ['server', '--allowed_hosts', '-h'],
          ['server', '--allowed_hosts', '-h'],
      ),
      (
          'allowed_hosts_short_a_flag_value_short_h_preserved',
          ['server', '-a', '-h'],
          ['server', '-a', '-h'],
      ),
      (
          'implicit_server_host_flag_value_short_h_preserved',
          ['--host', '-h'],
          ['--host', '-h'],
      ),
      (
          'logdir_flag_value_short_h_preserved',
          ['server', '--logdir', '-h'],
          ['server', '--logdir', '-h'],
      ),
      (
          'port_flag_value_short_h_preserved',
          ['server', '--port', '-h'],
          ['server', '--port', '-h'],
      ),
      (
          'grpc_port_flag_value_short_h_preserved',
          ['server', '--grpc_port', '-h'],
          ['server', '--grpc_port', '-h'],
      ),
      (
          'worker_service_address_flag_value_short_h_preserved',
          ['server', '--worker_service_address', '-h'],
          ['server', '--worker_service_address', '-h'],
      ),
      (
          'src_prefix_flag_value_short_h_preserved',
          ['server', '--src_prefix', '-h'],
          ['server', '--src_prefix', '-h'],
      ),
      (
          'max_concurrent_worker_requests_flag_value_short_h_preserved',
          ['server', '--max_concurrent_worker_requests', '-h'],
          ['server', '--max_concurrent_worker_requests', '-h'],
      ),
      (
          'standalone_short_h_preserved',
          ['-h'],
          ['-h'],
      ),
      (
          'leading_double_dash_short_h_preserved',
          ['--', '-h'],
          ['--', '-h'],
      ),
      (
          'server_double_dash_short_h_preserved',
          ['server', '--', '-h'],
          ['server', '--', '-h'],
      ),
      (
          'tool_subcommand_short_h_preserved',
          ['get_overview', '-h'],
          ['get_overview', '-h'],
      ),
      (
          'hyphenated_tool_subcommand_short_h_preserved',
          ['get-overview', '-h'],
          ['get-overview', '-h'],
      ),
  )
  def test_preprocess_argv_server_short_h_flag(self, raw_argv, expected):
    self.assertEqual(xprof_cli._preprocess_argv(raw_argv), expected)

  @parameterized.named_parameters(
      (
          'server_flag_then_short_h',
          ['xprof', 'server', '--logdir=/tmp/log', '-h'],
          '/tmp/log',
          True,
      ),
      (
          'implicit_server_short_h_before_positional_logdir',
          ['xprof', '-h', '/tmp/log'],
          '/tmp/log',
          True,
      ),
      (
          'explicit_server_short_h_before_positional_logdir',
          ['xprof', 'server', '-h', '/tmp/log'],
          '/tmp/log',
          True,
      ),
      (
          'lowercase_short_h_equals_false',
          ['xprof', 'server', '--logdir=/tmp/log', '-h=false'],
          '/tmp/log',
          False,
      ),
      (
          'lowercase_short_h_equals_true',
          ['xprof', 'server', '--logdir=/tmp/log', '-h=true'],
          '/tmp/log',
          True,
      ),
      (
          'short_h_space_false_before_positional_logdir',
          ['xprof', '-h', 'false', '/tmp/log'],
          '/tmp/log',
          False,
      ),
  )
  @mock.patch.object(server, server.start_server.__name__, autospec=True)
  def test_main_server_with_short_h_flag_sets_hide_capture_profile_button(
      self, argv, expected_logdir, expected_hide, mock_start_server
  ):
    with (
        mock.patch.object(
            xprof_cli, xprof_cli._is_oss.__name__, return_value=False
        ),
        mock.patch.dict(os.environ, {'XPROF_HOST': ''}, clear=False),
    ):
      xprof_cli.main(argv)
    mock_start_server.assert_called_once()
    self.assertEqual(
        mock_start_server.call_args.kwargs['logdir'], expected_logdir
    )
    self.assertIs(
        mock_start_server.call_args.kwargs['hide_capture_profile_button'],
        expected_hide,
    )
    self.assertEqual(mock_start_server.call_args.kwargs['host'], '127.0.0.1')

  @parameterized.named_parameters(
      (
          'invalid_short_h_value',
          ['xprof', 'server', '-h=invalid'],
          '--hide_capture_profile_button',
      ),
      (
          'bare_host_flag',
          ['xprof', 'server', '--host'],
          '--host flag requires a non-empty string',
      ),
      (
          'numeric_host_flag',
          ['xprof', 'server', '--host=0'],
          '--host flag requires a non-empty string',
      ),
      (
          'whitespace_host_flag',
          ['xprof', 'server', '--host=   '],
          '--host flag requires a non-empty string',
      ),
      (
          'host_flag_followed_by_short_h',
          ['xprof', 'server', '--host', '-h'],
          "argument '-h' is ambiguous",
      ),
      (
          'bare_logdir_flag',
          ['xprof', 'server', '--logdir'],
          '--logdir flag requires a value',
      ),
      (
          'bare_allowed_hosts_flag',
          ['xprof', 'server', '--allowed_hosts'],
          '--allowed_hosts flag requires a non-empty host string',
      ),
      (
          'numeric_allowed_hosts_flag',
          ['xprof', 'server', '--allowed_hosts=0'],
          '--allowed_hosts flag requires a non-empty host string',
      ),
      (
          'whitespace_allowed_hosts_flag',
          ['xprof', 'server', '--allowed_hosts=   '],
          '--allowed_hosts flag requires a non-empty host string',
      ),
  )
  @mock.patch.object(server, server.start_server.__name__, autospec=True)
  def test_main_server_invalid_flags_exit_with_usage_error(
      self, argv, expected_error_substr, mock_start_server
  ):
    stderr_buf = io.StringIO()
    with (
        mock.patch.object(sys, 'stderr', stderr_buf),
        self.assertRaises(fire.core.FireExit) as cm,
    ):
      xprof_cli.main(argv)
    self.assertEqual(cm.exception.code, xprof_cli.EXIT_CODE_USAGE_ERROR)
    self.assertTrue(cm.exception.trace.HasError())
    self.assertIn(
        expected_error_substr, cm.exception.trace.elements[-1].ErrorAsStr()
    )
    self.assertNotEmpty(stderr_buf.getvalue())
    mock_start_server.assert_not_called()

  @parameterized.named_parameters(
      ('bare_logdir_1p', False, {'logdir': True}, '--logdir'),
      ('bare_logdir_oss', True, {'logdir': True}, '--logdir'),
      (
          'non_bool_hide_button_1p',
          False,
          {'hide_capture_profile_button': 'invalid'},
          '--hide_capture_profile_button',
      ),
      (
          'non_bool_hide_button_oss',
          True,
          {'hide_capture_profile_button': 'invalid'},
          '--hide_capture_profile_button',
      ),
      ('bool_host_1p', False, {'host': True}, '--host'),
      ('int_host_1p', False, {'host': 0}, '--host'),
      ('whitespace_host_oss', True, {'host': '   '}, '--host'),
      (
          'bool_allowed_hosts_1p',
          False,
          {'allowed_hosts': True},
          '--allowed_hosts',
      ),
      (
          'empty_seq_allowed_hosts_1p',
          False,
          {'allowed_hosts': ()},
          '--allowed_hosts',
      ),
      (
          'non_str_seq_allowed_hosts_oss',
          True,
          {'allowed_hosts': ('example.com', 123)},
          '--allowed_hosts',
      ),
  )
  @mock.patch.object(server, server.get_default_host.__name__, autospec=True)
  @mock.patch.object(server, server.start_server.__name__, autospec=True)
  def test_server_invalid_arguments_raise_fire_error(
      self,
      is_oss,
      kwargs,
      expected_msg,
      mock_start_server,
      mock_get_default_host,
  ):
    with mock.patch.object(
        xprof_cli, xprof_cli._is_oss.__name__, return_value=is_oss
    ):
      with self.assertRaisesRegex(fire.core.FireError, expected_msg):
        self.cli.server(**kwargs)
    mock_get_default_host.assert_not_called()
    mock_start_server.assert_not_called()

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=False)
  @mock.patch.object(
      server,
      server.start_server.__name__,
      autospec=True,
      side_effect=ValueError('Invalid host'),
  )
  def test_server_converts_start_server_value_error_to_fire_error(
      self, mock_start_server, _
  ):
    with self.assertRaisesRegex(fire.core.FireError, 'Invalid host'):
      self.cli.server('/tmp/log', host='invalid host')
    mock_start_server.assert_called_once()

  def test_all_tool_modules_registered_in_cli_main(self):
    """Ensures every *_tool.py file in cli/tools/ is registered in cli_main."""
    cli_module_dir = pathlib.Path(xprof_cli.__file__).parent
    tools_dir = cli_module_dir / 'tools'
    tool_files = [
        f
        for f in tools_dir.rglob('*_tool.py')
        if f.name != '__init__.py'
        and not f.name.startswith('test_')
        and 'google' not in f.parts
    ]

    cli_dict = xprof_cli.cli_main()

    for tool_file in tool_files:
      tool_name = tool_file.stem
      if tool_name.endswith('_tool'):
        tool_name = tool_name[:-5]
      self.assertIn(
          tool_name,
          cli_dict,
          msg=(
              f"Tool '{tool_name}' from '{tool_file.name}' is missing"
              ' registration in cli_main()!'
          ),
      )

  @mock.patch.object(xprof_cli, '_is_oss', return_value=True)
  def test_wrap_with_logdir_preserves_valid_signature_in_oss(self, _):
    """Ensures _wrap_with_logdir creates valid inspect signatures in OSS."""
    # Test on all real registered tools.
    for tool_name, tool_func in xprof_cli.cli_main().items():
      wrapped = xprof_cli._wrap_with_logdir(tool_func)
      self.assertTrue(callable(wrapped), msg=f'Failed wrapping {tool_name}')
      sig = inspect.signature(wrapped)
      self.assertIn('logdir', sig.parameters)

    # Test on a synthetic function with kwargs to prevent invalid parameter
    # ordering.
    def sample_func_with_kwargs(session_id: str, limit: int = 10, **kwargs):
      del session_id, limit, kwargs
      return 'ok'

    wrapped_sample = xprof_cli._wrap_with_logdir(sample_func_with_kwargs)
    sig_sample = inspect.signature(wrapped_sample)
    params = list(sig_sample.parameters.values())
    self.assertEqual(params[-1].kind, inspect.Parameter.VAR_KEYWORD)
    self.assertIn('logdir', sig_sample.parameters)
    self.assertIn('bypass_cache', sig_sample.parameters)
    self.assertEqual(
        sig_sample.parameters['logdir'].kind, inspect.Parameter.KEYWORD_ONLY
    )
    self.assertEqual(
        sig_sample.parameters['bypass_cache'].kind,
        inspect.Parameter.KEYWORD_ONLY,
    )

  @mock.patch.object(
      fire,
      'Fire',
      side_effect=fire.core.FireError('Invalid flag'),
  )
  @mock.patch('sys.stdout')
  @mock.patch('sys.stderr')
  def test_main_fire_usage_error_exit_2(self, mock_stderr, mock_stdout, _):
    with self.assertRaises(SystemExit) as cm:
      xprof_cli.main(['xprof', '--unknown'])
    self.assertEqual(cm.exception.code, 2)
    mock_stdout.write.assert_called()
    payload = json.loads(mock_stdout.write.call_args_list[0][0][0])
    self.assertEqual(payload['status'], 'ERROR')
    self.assertEqual(payload['reason'], 'USAGE_ERROR')
    self.assertNotIn('traceback', payload)
    mock_stderr.write.assert_called()
    self.assertIn('USAGE_ERROR', mock_stderr.write.call_args[0][0])

  @mock.patch.object(
      fire, 'Fire', side_effect=FileNotFoundError('Trace not found')
  )
  @mock.patch('sys.stdout')
  @mock.patch('sys.stderr')
  def test_main_file_not_found_exit_3(self, mock_stderr, mock_stdout, _):
    with self.assertRaises(SystemExit) as cm:
      xprof_cli.main(['xprof', 'get_overview', 'non_existent_dir'])
    self.assertEqual(cm.exception.code, 3)
    mock_stdout.write.assert_called()
    payload = json.loads(mock_stdout.write.call_args_list[0][0][0])
    self.assertEqual(payload['status'], 'ERROR')
    self.assertEqual(payload['reason'], 'PATH_ERROR')
    self.assertNotIn('traceback', payload)
    mock_stderr.write.assert_called()
    self.assertIn('PATH_ERROR', mock_stderr.write.call_args[0][0])

  @mock.patch.object(
      fire,
      'Fire',
      side_effect=PermissionError('Permission denied'),
  )
  @mock.patch('sys.stdout')
  @mock.patch('sys.stderr')
  def test_main_permission_error_exit_3(self, mock_stderr, mock_stdout, _):
    with self.assertRaises(SystemExit) as cm:
      xprof_cli.main(['xprof', 'upload_trace', 'trace.xplane.pb'])
    self.assertEqual(cm.exception.code, 3)
    mock_stdout.write.assert_called()
    payload = json.loads(mock_stdout.write.call_args_list[0][0][0])
    self.assertEqual(payload['status'], 'ERROR')
    self.assertEqual(payload['reason'], 'PATH_ERROR')
    self.assertNotIn('traceback', payload)
    mock_stderr.write.assert_called()
    self.assertIn('PATH_ERROR', mock_stderr.write.call_args[0][0])

  @mock.patch.object(
      fire,
      'Fire',
      side_effect=OSError(28, 'No space left on device'),
  )
  @mock.patch('sys.stdout')
  @mock.patch('sys.stderr')
  def test_main_os_error_disk_full_exit_3(self, mock_stderr, mock_stdout, _):
    with self.assertRaises(SystemExit) as cm:
      xprof_cli.main(['xprof', 'upload_trace', 'trace.xplane.pb'])
    self.assertEqual(cm.exception.code, 3)
    mock_stdout.write.assert_called()
    payload = json.loads(mock_stdout.write.call_args_list[0][0][0])
    self.assertEqual(payload['status'], 'ERROR')
    self.assertEqual(payload['reason'], 'PATH_ERROR')
    self.assertNotIn('traceback', payload)
    mock_stderr.write.assert_called()
    self.assertIn('PATH_ERROR', mock_stderr.write.call_args[0][0])

  @mock.patch.object(
      fire, 'Fire', side_effect=IsADirectoryError('Is a directory')
  )
  @mock.patch('sys.stdout')
  @mock.patch('sys.stderr')
  def test_main_is_a_directory_exit_3(self, mock_stderr, mock_stdout, _):
    with self.assertRaises(SystemExit) as cm:
      xprof_cli.main(['xprof', 'get_kernel_utilization', '/tmp/some_dir'])
    self.assertEqual(cm.exception.code, 3)
    mock_stdout.write.assert_called()
    payload = json.loads(mock_stdout.write.call_args_list[0][0][0])
    self.assertEqual(payload['status'], 'ERROR')
    self.assertEqual(payload['reason'], 'PATH_ERROR')
    mock_stderr.write.assert_called()
    self.assertIn('PATH_ERROR', mock_stderr.write.call_args[0][0])

  @mock.patch.object(
      fire, 'Fire', side_effect=ValueError('Corrupt data')
  )
  @mock.patch('sys.stdout')
  @mock.patch('sys.stderr')
  def test_main_value_error_exit_4(self, mock_stderr, mock_stdout, _):
    with self.assertRaises(SystemExit) as cm:
      xprof_cli.main(['xprof', 'get_overview', 'corrupt_dir'])
    self.assertEqual(cm.exception.code, 4)
    mock_stdout.write.assert_called()
    payload = json.loads(mock_stdout.write.call_args_list[0][0][0])
    self.assertEqual(payload['status'], 'ERROR')
    self.assertEqual(payload['reason'], 'INVALID_VALUE')
    self.assertNotIn('traceback', payload)
    mock_stderr.write.assert_called()
    self.assertIn('INVALID_VALUE', mock_stderr.write.call_args[0][0])

  @mock.patch.object(
      fire, 'Fire', side_effect=RuntimeError('Unexpected failure')
  )
  @mock.patch('sys.stdout')
  @mock.patch('sys.stderr')
  def test_main_internal_error_exit_1(self, mock_stderr, mock_stdout, _):
    with self.assertRaises(SystemExit) as cm:
      xprof_cli.main(['xprof', 'get_overview', 'broken_dir'])
    self.assertEqual(cm.exception.code, 1)
    mock_stdout.write.assert_called()
    payload = json.loads(mock_stdout.write.call_args_list[0][0][0])
    self.assertEqual(payload['status'], 'ERROR')
    self.assertEqual(payload['reason'], 'INTERNAL_ERROR')
    expected_bug_target = 'https://github.com/openxla/xprof/issues'
    self.assertIn(expected_bug_target, payload['error'])
    self.assertIn('traceback', payload)
    self.assertIn('RuntimeError: Unexpected failure', payload['traceback'])
    mock_stderr.write.assert_called()
    stderr_output = ''.join(c[0][0] for c in mock_stderr.write.call_args_list)
    self.assertIn('INTERNAL_ERROR', stderr_output)
    self.assertIn('RuntimeError: Unexpected failure', stderr_output)

  @mock.patch.object(
      xprof_cli.XProfCli,
      'upload_trace',
      side_effect=ValueError("Unsupported file format 'trace.txt'"),
  )
  @mock.patch('sys.stdout')
  @mock.patch('sys.stderr')
  def test_main_upload_trace_value_error_exit_4(
      self, mock_stderr, mock_stdout, _
  ):
    with self.assertRaises(SystemExit) as cm:
      xprof_cli.main(['xprof', 'upload_trace', 'trace.txt'])
    self.assertEqual(cm.exception.code, 4)
    payload = json.loads(mock_stdout.write.call_args_list[0][0][0])
    self.assertEqual(payload['status'], 'ERROR')
    self.assertEqual(payload['reason'], 'INVALID_VALUE')
    mock_stderr.write.assert_called()

  @mock.patch.object(
      xprof_cli.XProfCli,
      'upload_trace',
      side_effect=FileNotFoundError('Source trace file does not exist.'),
  )
  @mock.patch('sys.stdout')
  @mock.patch('sys.stderr')
  def test_main_upload_trace_file_not_found_exit_3(
      self, mock_stderr, mock_stdout, _
  ):
    with self.assertRaises(SystemExit) as cm:
      xprof_cli.main(['xprof', 'upload_trace', 'missing.xplane.pb'])
    self.assertEqual(cm.exception.code, 3)
    payload = json.loads(mock_stdout.write.call_args_list[0][0][0])
    self.assertEqual(payload['status'], 'ERROR')
    self.assertEqual(payload['reason'], 'PATH_ERROR')
    mock_stderr.write.assert_called()

  @mock.patch.object(
      xprof_cli.XProfCli,
      'upload_trace',
      side_effect=RuntimeError(
          'Failed to upload trace: Unexpected internal state'
      ),
  )
  @mock.patch('sys.stdout')
  @mock.patch('sys.stderr')
  def test_main_upload_trace_runtime_error_exit_1(
      self, mock_stderr, mock_stdout, _
  ):
    with self.assertRaises(SystemExit) as cm:
      xprof_cli.main(['xprof', 'upload_trace', 'trace.xplane.pb'])
    self.assertEqual(cm.exception.code, 1)
    payload = json.loads(mock_stdout.write.call_args_list[0][0][0])
    self.assertEqual(payload['status'], 'ERROR')
    self.assertEqual(payload['reason'], 'INTERNAL_ERROR')
    mock_stderr.write.assert_called()

  @parameterized.named_parameters(
      ('unavailable', 'UNAVAILABLE'),
      ('error', 'ERROR'),
      ('lowercase_error', 'error'),
  )
  @mock.patch.object(
      xprof_cli.XProfCli, 'get_llo_analysis', staticmethod(_payload_tool)
  )
  def test_main_failed_payload_exits_failed_precondition(self, status):
    stdout_buf = io.StringIO()
    with mock.patch.object(sys, 'stdout', stdout_buf):
      with self.assertRaises(SystemExit) as cm:
        xprof_cli.main(
            ['xprof', 'get_llo_analysis', 'session_1', f'--status={status}']
        )
    self.assertEqual(cm.exception.code, xprof_cli.EXIT_CODE_FAILED_PRECONDITION)
    self.assertEqual(json.loads(stdout_buf.getvalue())['status'], status)

  @mock.patch.object(
      xprof_cli.XProfCli, 'get_llo_analysis', staticmethod(_payload_tool)
  )
  def test_main_llo_data_absent_prints_full_payload(self):
    stdout_buf = io.StringIO()
    with mock.patch.object(sys, 'stdout', stdout_buf):
      with self.assertRaises(SystemExit):
        xprof_cli.main(
            ['xprof', 'get_llo_analysis', 'session_1', '--status=UNAVAILABLE']
        )
    self.assertEqual(
        json.loads(stdout_buf.getvalue()), _LLO_DATA_ABSENT_PAYLOAD
    )

  @parameterized.named_parameters(
      ('no_status', []),
      ('success', ['--status=success']),
      ('saved_to_file', ['--status=SAVED_TO_FILE']),
      ('no_data', ['--status=NO_DATA']),
      ('non_string_status', ['--status=[1]']),
  )
  @mock.patch.object(
      xprof_cli.XProfCli, 'get_llo_analysis', staticmethod(_payload_tool)
  )
  def test_main_other_payload_does_not_exit(self, status_flags):
    stdout_buf = io.StringIO()
    with mock.patch.object(sys, 'stdout', stdout_buf):
      xprof_cli.main(['xprof', 'get_llo_analysis', 'session_1', *status_flags])
    self.assertEqual(json.loads(stdout_buf.getvalue())['rows'], [1, 2])

  def test_empty_session_id_raises_value_error(self):
    """Ensures empty session_id is rejected with ValueError."""
    def dummy_tool(session_id: str):
      return session_id

    wrapped = xprof_cli._wrap_with_logdir(dummy_tool)
    with self.assertRaises(ValueError):
      wrapped('')
    with self.assertRaises(ValueError):
      wrapped(session_id='')

  def test_empty_optional_session_id_is_passed_through(self):
    """A tool whose session_id has a default runs without one."""

    def dummy_tool(session_id: str = '', llo_file: str = ''):
      return f'{session_id}|{llo_file}'

    wrapped = xprof_cli._wrap_with_logdir(dummy_tool)
    # Fire passes defaults positionally.
    self.assertEqual(wrapped('', '/tmp/x.pb'), '|/tmp/x.pb')
    self.assertEqual(wrapped(session_id='', llo_file='y'), '|y')

  def test_session_id_not_required_in_synthesized_signature(self):
    """`--logdir` alone must not be rejected by Fire's signature binding.

    Fire validates against `wrapper.__signature__` before the wrapper body
    derives `session_id` from `logdir`, so a required `session_id` there made
    `xprof <tool> --logdir=<path>` fail with a misleading "received no value
    for the required argument: session_id".
    """
    wrapped = xprof_cli._wrap_with_logdir(_dummy_tool_with_limit)
    session_param = wrapped.__signature__.parameters['session_id']
    self.assertIsNot(session_param.default, inspect.Parameter.empty)
    self.assertIsNone(session_param.default)

  def test_logdir_only_derives_session_id(self):
    """`--logdir=<path>` alone resolves the session from the logdir."""
    logdir = self.create_tempdir()
    logdir.create_file('plugins/profile/run1/worker0.xplane.pb')

    wrapped = xprof_cli._wrap_with_logdir(_dummy_tool_session_only)
    # `xprof_cli.xprof_client` is a lazy module proxy, so patch the method on
    # the shared client rather than autospeccing the proxy.
    client = xprof_cli.xprof_client.get_client()
    with mock.patch.object(
        client, 'set_logdir', autospec=True
    ) as mock_set_logdir:
      result = wrapped(logdir=logdir.full_path)

    # The wrapper serializes dict results to JSON.
    self.assertEqual(json.loads(result)['session_id'], logdir.full_path)
    mock_set_logdir.assert_called_once_with(logdir.full_path)

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  def test_oss_remote_session_uses_staged_local_copy(self, _):
    local_run = self.create_tempdir()
    local_run.create_file('host.xplane.pb')
    staged = remote_trace.StagedInputs(logdir=None, session=local_run.full_path)
    wrapped = xprof_cli._wrap_with_logdir(_dummy_tool_session_only)
    with mock.patch.object(
        remote_trace, 'stage_inputs', autospec=True, return_value=staged
    ) as mock_stage:
      result = wrapped('gs://bucket/run/')

    mock_stage.assert_called_once_with(None, 'gs://bucket/run/')
    self.assertEqual(json.loads(result)['session_id'], local_run.full_path)

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  def test_oss_session_in_later_positional_slot_is_staged(self, _):
    local_run = self.create_tempdir()
    local_run.create_file('host.xplane.pb')

    def tool_with_two_sessions(source: Any = None, session_id: Any = None):
      return json.dumps({'source': source, 'session_id': session_id})

    staged = remote_trace.StagedInputs(logdir=None, session=local_run.full_path)
    wrapped = xprof_cli._wrap_with_logdir(tool_with_two_sessions)
    with mock.patch.object(
        remote_trace, 'stage_inputs', autospec=True, return_value=staged
    ) as mock_stage:
      # Fire passes `--session_id=...` positionally, after a None `source`.
      result = wrapped(None, 'gs://bucket/run/')

    mock_stage.assert_called_once_with(None, 'gs://bucket/run/')
    payload = json.loads(result)
    self.assertEqual(
        (payload['source'], payload['session_id']),
        (None, local_run.full_path),
    )

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  def test_oss_keyword_run_name_with_remote_logdir_is_kept(self, _):
    local_logdir = self.create_tempdir()
    local_logdir.create_file('plugins/profile/run_a/host.xplane.pb')

    def tool_with_default_session(session_id: str = '', limit: int = 10):
      del limit
      return json.dumps({'session_id': session_id})

    staged = remote_trace.StagedInputs(
        logdir=local_logdir.full_path, session='run_a'
    )
    wrapped = xprof_cli._wrap_with_logdir(tool_with_default_session)
    client = xprof_cli.xprof_client.get_client()
    with (
        mock.patch.object(
            remote_trace, 'stage_inputs', autospec=True, return_value=staged
        ) as mock_stage,
        mock.patch.object(client, 'set_logdir', autospec=True),
    ):
      result = wrapped(session_id='run_a', logdir='gs://bucket/logs/')

    mock_stage.assert_called_once_with('gs://bucket/logs/', 'run_a')
    self.assertEqual(json.loads(result)['session_id'], 'run_a')

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  def test_oss_source_is_staged_before_session_id(self, _):
    local_run = self.create_tempdir()
    local_run.create_file('host.xplane.pb')

    def tool_with_two_sessions(source: Any = None, session_id: Any = None):
      return json.dumps({'source': source, 'session_id': session_id})

    staged = remote_trace.StagedInputs(logdir=None, session=local_run.full_path)
    wrapped = xprof_cli._wrap_with_logdir(tool_with_two_sessions)
    with mock.patch.object(
        remote_trace, 'stage_inputs', autospec=True, return_value=staged
    ) as mock_stage:
      result = wrapped(source='gs://bucket/run/', session_id='run_a')

    mock_stage.assert_called_once_with(None, 'gs://bucket/run/')
    self.assertEqual(json.loads(result)['source'], local_run.full_path)

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  def test_oss_secondary_session_with_remote_logdir_stages_that_run(self, _):
    local_logdir = self.create_tempdir()
    local_logdir.create_file('plugins/profile/run_a/host.xplane.pb')

    def tool_with_required_source(source: str, session_id: Any = None):
      return json.dumps({'source': source, 'session_id': session_id})

    staged = remote_trace.StagedInputs(
        logdir=local_logdir.full_path, session='run_a'
    )
    wrapped = xprof_cli._wrap_with_logdir(tool_with_required_source)
    client = xprof_cli.xprof_client.get_client()
    with (
        mock.patch.object(
            remote_trace, 'stage_inputs', autospec=True, return_value=staged
        ) as mock_stage,
        mock.patch.object(client, 'set_logdir', autospec=True),
    ):
      # Fire passes the unset required `source` as None and `--session_id`
      # positionally after it.
      result = wrapped(None, 'run_a', logdir='gs://bucket/logs/')

    mock_stage.assert_called_once_with('gs://bucket/logs/', 'run_a')
    self.assertEqual(json.loads(result)['session_id'], 'run_a')

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  def test_oss_session_after_non_session_parameter_is_staged(self, _):
    local_run = self.create_tempdir()
    local_run.create_file('host.xplane.pb')

    def tool_with_limit_first(limit: int = 10, session_id: str = ''):
      return json.dumps({'limit': limit, 'session_id': session_id})

    staged = remote_trace.StagedInputs(logdir=None, session=local_run.full_path)
    wrapped = xprof_cli._wrap_with_logdir(tool_with_limit_first)
    with mock.patch.object(
        remote_trace, 'stage_inputs', autospec=True, return_value=staged
    ) as mock_stage:
      result = wrapped(5, 'gs://bucket/run/')

    mock_stage.assert_called_once_with(None, 'gs://bucket/run/')
    payload = json.loads(result)
    self.assertEqual(
        (payload['limit'], payload['session_id']), (5, local_run.full_path)
    )

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  def test_oss_non_session_first_argument_is_not_staged(self, _):
    local_logdir = self.create_tempdir()
    local_logdir.create_file('plugins/profile/run_a/host.xplane.pb')

    def tool_with_limit_first(limit: Any = 10, session_id: str = ''):
      return json.dumps({'limit': limit, 'session_id': session_id})

    staged = remote_trace.StagedInputs(
        logdir=local_logdir.full_path, session=None
    )
    wrapped = xprof_cli._wrap_with_logdir(tool_with_limit_first)
    client = xprof_cli.xprof_client.get_client()
    with (
        mock.patch.object(
            remote_trace, 'stage_inputs', autospec=True, return_value=staged
        ) as mock_stage,
        mock.patch.object(client, 'set_logdir', autospec=True),
    ):
      result = wrapped('gs://bucket/other', '', logdir='gs://bucket/logs/')

    mock_stage.assert_called_once_with('gs://bucket/logs/', None)
    self.assertEqual(json.loads(result)['limit'], 'gs://bucket/other')

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  def test_oss_remote_logdir_sets_staged_local_logdir(self, _):
    local_logdir = self.create_tempdir()
    local_logdir.create_file('run1/host.xplane.pb')
    staged = remote_trace.StagedInputs(
        logdir=local_logdir.full_path, session='run1'
    )
    wrapped = xprof_cli._wrap_with_logdir(_dummy_tool_session_only)
    client = xprof_cli.xprof_client.get_client()
    with (
        mock.patch.object(
            remote_trace, 'stage_inputs', autospec=True, return_value=staged
        ),
        mock.patch.object(
            client, 'set_logdir', autospec=True
        ) as mock_set_logdir,
    ):
      result = wrapped(session_id='run1', logdir='gs://bucket/traces/')

    mock_set_logdir.assert_called_once_with(local_logdir.full_path)
    self.assertEqual(json.loads(result)['session_id'], 'run1')

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  def test_oss_numeric_run_name_is_staged_as_string(self, _):
    local_logdir = self.create_tempdir()
    local_logdir.create_file('20260824/host.xplane.pb')
    staged = remote_trace.StagedInputs(
        logdir=local_logdir.full_path, session='20260824'
    )
    wrapped = xprof_cli._wrap_with_logdir(_dummy_tool_session_only)
    client = xprof_cli.xprof_client.get_client()
    with (
        mock.patch.object(
            remote_trace, 'stage_inputs', autospec=True, return_value=staged
        ) as mock_stage,
        mock.patch.object(client, 'set_logdir', autospec=True),
    ):
      wrapped(session_id=20260824, logdir='gs://bucket/traces/')

    mock_stage.assert_called_once_with('gs://bucket/traces/', '20260824')

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=True)
  def test_oss_keyword_session_with_default_is_staged(self, _):
    local_run = self.create_tempdir()
    local_run.create_file('host.xplane.pb')

    def tool_with_default_session(session_id: str = '', limit: int = 10):
      del limit
      return json.dumps({'session_id': session_id})

    staged = remote_trace.StagedInputs(logdir=None, session=local_run.full_path)
    wrapped = xprof_cli._wrap_with_logdir(tool_with_default_session)
    with mock.patch.object(
        remote_trace, 'stage_inputs', autospec=True, return_value=staged
    ) as mock_stage:
      result = wrapped(session_id='gs://bucket/run/')

    mock_stage.assert_called_once_with(None, 'gs://bucket/run/')
    self.assertEqual(json.loads(result)['session_id'], local_run.full_path)

  @mock.patch.object(xprof_cli, xprof_cli._is_oss.__name__, return_value=False)
  def test_internal_build_does_not_stage_remote_paths(self, _):
    wrapped = xprof_cli._wrap_with_logdir(_dummy_tool_session_only)
    with mock.patch.object(
        remote_trace, 'stage_inputs', autospec=True
    ) as mock_stage:
      result = wrapped('gs://bucket/run/')

    mock_stage.assert_not_called()
    self.assertEqual(json.loads(result)['session_id'], 'gs://bucket/run/')

  def test_missing_session_and_logdir_raises_fire_error(self):
    """A bare `xprof <tool>` still fails, and names the missing argument."""
    wrapped = xprof_cli._wrap_with_logdir(_dummy_tool_session_only)
    with self.assertRaises(fire.core.FireError) as cm:
      wrapped()
    self.assertIn('session_id', str(cm.exception))

  @parameterized.named_parameters(
      # Already optional: nothing to relax.
      ('already_defaulted', lambda session_id='': None, 'session_id', ''),
      # A required positional *after* the session arg would make the
      # synthesized signature invalid, so it must be left alone.
      (
          'required_trailing_positional',
          lambda source, destination: None,
          'source',
          inspect.Parameter.empty,
      ),
  )
  def test_signature_relaxation_is_conservative(
      self, tool_func, param_name, expected_default
  ):
    """Only a trailing-safe, required session arg is relaxed."""
    wrapped = xprof_cli._wrap_with_logdir(tool_func)
    self.assertIs(
        wrapped.__signature__.parameters[param_name].default, expected_default
    )

  def test_preprocess_argv_quotes_timestamp_tokens(self):
    """Ensures timestamp tokens with underscores are quoted for PEP 515."""
    raw_args = [
        'get_kernel_stats',
        '2026_08_24_06_33_12',
        '--logdir=/tmp/trace',
        '--session_id=2026_08_28_05_52_00',
    ]
    processed = xprof_cli._preprocess_argv(raw_args)
    self.assertEqual(
        processed,
        [
            'get_kernel_stats',
            '"2026_08_24_06_33_12"',
            '--logdir=/tmp/trace',
            '--session_id="2026_08_28_05_52_00"',
        ],
    )

  def test_preprocess_argv_preserves_numeric_and_standard_flags(self):
    """Ensures standard numeric flags without underscores are not quoted."""
    raw_args = ['list_xplane_events', 'sess1', '--limit=10', '-k=5']
    processed = xprof_cli._preprocess_argv(raw_args)
    self.assertEqual(
        processed, ['list_xplane_events', 'sess1', '--limit=10', '-k=5']
    )

  @parameterized.named_parameters(
      (
          'session_dir_equals',
          ['get_overview', '--session_dir=/tmp/trace'],
          ['get_overview', '/tmp/trace'],
      ),
      (
          'session_path_equals_with_trailing_flags',
          ['get_top_hlo_ops', '--session_path=/tmp/trace', '--limit=10'],
          ['get_top_hlo_ops', '/tmp/trace', '--limit=10'],
      ),
      (
          'source_space_separated',
          ['get_overview', '--source', '/tmp/trace'],
          ['get_overview', '/tmp/trace'],
      ),
      (
          'alias_before_subcommand',
          ['--session_dir=/tmp/trace', 'get_overview'],
          ['get_overview', '/tmp/trace'],
      ),
  )
  def test_d25_cli_argument_aliases(self, raw_argv, expected):
    """b/555254723: session-dir aliases normalize to the first positional."""
    self.assertEqual(xprof_cli._preprocess_argv(raw_argv), expected)

  @mock.patch.object(fire, 'Fire', autospec=True, spec_set=True)
  def test_d25_cli_argument_aliases_reach_fire(self, mock_fire):
    """b/555254723: aliased invocations reach Fire without usage errors."""
    xprof_cli.main(['xprof', 'get_overview', '--session_dir=/tmp/trace'])
    mock_fire.assert_called_once_with(
        mock.ANY, command=['get_overview', '/tmp/trace'], name='xprof'
    )

  @mock.patch.object(fire, 'Fire', autospec=True, spec_set=True)
  def test_d25_cli_argument_aliases_console_script_argv_none(self, mock_fire):
    """b/555254723: console_scripts entry point (argv=None) preprocesses sys.argv."""
    with mock.patch.object(
        sys, 'argv', ['xprof', 'get_overview', '--session_dir=/tmp/trace']
    ):
      xprof_cli.main(None)
    mock_fire.assert_called_once_with(
        mock.ANY, command=['get_overview', '/tmp/trace'], name='xprof'
    )

  def test_wrap_with_logdir_coerces_int_to_str(self):
    """Ensures int session_id and source parameters are coerced to string."""
    def dummy_tool(source: str, limit: int = 10):
      return {'source': source, 'limit': limit}

    wrapped = xprof_cli._wrap_with_logdir(dummy_tool)
    res = json.loads(wrapped(20260824063312, limit=5))
    self.assertEqual(res['source'], '20260824063312')
    self.assertEqual(res['limit'], 5)

  def test_wrap_with_logdir_serializes_dataclass_and_dict_to_json(self):
    wrapped_dc = xprof_cli._wrap_with_logdir(_sample_dataclass_tool)
    self.assertEqual(
        wrapped_dc(),
        json.dumps({'status': 'ok', 'count': 3}, indent=2),
    )

    wrapped_dict = xprof_cli._wrap_with_logdir(_sample_dict_tool)
    self.assertEqual(
        wrapped_dict(),
        json.dumps({'status': 'success', 'items': [1, 2]}, indent=2),
    )

    wrapped_list = xprof_cli._wrap_with_logdir(_sample_list_tool)
    self.assertEqual(
        wrapped_list(),
        json.dumps([{'name': 'a'}, {'name': 'b'}], indent=2),
    )

  def _make_compiler_dump_dir(self):
    """Creates a --xla_jf_dump_to style dir holding only text artifacts."""
    dump_dir = self.create_tempdir()
    dump_dir.create_file('mod-register-pressure.txt', content='Peak VREG: 64\n')
    dump_dir.create_file(
        'mod-per-bundle-utilization.txt', content='Bundle 0: MXU 100%\n'
    )
    return dump_dir.full_path

  def test_get_llo_dump_analysis_cli_accepts_compiler_dump_dir(self):
    """Compiler dump dirs hold no XPlane protos, so the CLI must not reject."""
    dump_dir = self._make_compiler_dump_dir()

    raw = self.cli.get_llo_dump_analysis(dump_dir, mode='register_pressure')

    self.assertEqual(json.loads(raw)['mode'], 'register_pressure')

  def test_get_llo_static_analysis_cli_accepts_compiler_dump_dir(self):
    """The `get_llo_static_analysis` alias behaves like `get_llo_dump_analysis`."""
    dump_dir = self._make_compiler_dump_dir()

    raw = self.cli.get_llo_static_analysis(dump_dir, mode='register_pressure')

    self.assertEqual(json.loads(raw)['mode'], 'register_pressure')

  def test_get_llo_dump_analysis_cli_rejects_empty_dir(self):
    """A directory with neither traces nor dump artifacts is still an error."""
    empty_dir = self.create_tempdir().full_path

    with self.assertRaisesRegex(FileNotFoundError, 'DATA_ABSENT'):
      self.cli.get_llo_dump_analysis(empty_dir, mode='register_pressure')

  def test_wrap_with_logdir_rejects_dump_dir_for_unmarked_tools(self):
    """Tools without the marker keep requiring an XPlane or XSpace file."""
    dump_dir = self._make_compiler_dump_dir()

    wrapped = xprof_cli._wrap_with_logdir(_trace_only_tool)

    with self.assertRaisesRegex(FileNotFoundError, 'DATA_ABSENT'):
      wrapped(dump_dir)

  def test_install_skills(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      target = pathlib.Path(tmp_dir) / 'skills' / 'xprof'
      missing_src = pathlib.Path(tmp_dir) / 'missing_src'
      res_missing = json.loads(
          install_skills_tool.install_skills(
              target_dir=str(target), source_dir=str(missing_src)
          )
      )
      self.assertEqual(res_missing['status'], 'ERROR')

      src_dir = pathlib.Path(tmp_dir) / 'bundled_skills'
      src_dir.mkdir(parents=True, exist_ok=True)
      (src_dir / 'SKILL.md').write_text('# Test Skill', encoding='utf-8')

      res_json = install_skills_tool.install_skills(
          target_dir=str(target), source_dir=str(src_dir)
      )
      res = json.loads(res_json)
      self.assertEqual(res['status'], 'SUCCESS')
      self.assertTrue(res['installed_files'])

      # Second run without force should skip
      res2_json = install_skills_tool.install_skills(
          target_dir=str(target), source_dir=str(src_dir)
      )
      res2 = json.loads(res2_json)
      self.assertTrue(res2['skipped_files'])

      # Force run overwrites
      res3 = json.loads(
          install_skills_tool.install_skills(
              target_dir=str(target), source_dir=str(src_dir), force=True
          )
      )
      self.assertTrue(res3['installed_files'])
      self.assertEmpty(res3['skipped_files'])

  def test_server_cli_subcommands_cover_oss_tools(self):
    registered_tools = set(xprof_cli.cli_main().keys())
    self.assertContainsSubset(server._CLI_SUBCOMMANDS, registered_tools)

  def test_get_avg_step_time_is_removed(self):
    self.assertNotIn('get_avg_step_time', xprof_cli.cli_main())
    self.assertNotIn('get_avg_step_time', server._CLI_SUBCOMMANDS)
    self.assertFalse(hasattr(get_kernel_stats_tool, 'get_avg_step_time'))
    self.assertFalse(hasattr(get_kernel_stats_tool, 'compute_avg_step_time'))

  @mock.patch.object(
      get_hlo_stats_tool,
      'get_hlo_stats',
      autospec=True,
      spec_set=True,
  )
  @mock.patch.object(
      get_kernel_stats_tool,
      'get_kernel_stats',
      autospec=True,
      spec_set=True,
  )
  def test_oss_diff_sessions(self, mock_get_kernel_stats, mock_get_hlo_stats):
    mock_get_kernel_stats.side_effect = [
        json.dumps({
            'total_device_duration_us': 100.0,
            'kernel_records': [
                {'kernel_name': 'matmul', 'total_duration_us': 60.0}
            ],
        }),
        json.dumps({
            'total_device_duration_us': 80.0,
            'kernel_records': [
                {'kernel_name': 'matmul', 'total_duration_us': 40.0}
            ],
        }),
    ]
    mock_get_hlo_stats.side_effect = [
        json.dumps({
            'records': [{'op_name': 'matmul.1', 'total_self_time_us': 60.0}],
            'truncated': False,
            'total_records': 1,
            'top_level_records': 1,
            'returned_records': 1,
            'total_self_time_ms_all_records': 0.06,
        }),
        json.dumps({
            'records': [{'op_name': 'matmul.1', 'total_self_time_us': 40.0}],
            'truncated': False,
            'total_records': 1,
            'top_level_records': 1,
            'returned_records': 1,
            'total_self_time_ms_all_records': 0.04,
        }),
    ]
    res_json = diff_sessions_tool.diff_sessions(
        baseline_session_id='/tmp/base',
        optimized_session_id='/tmp/opt',
    )
    res = json.loads(res_json)
    self.assertEqual(res['total_device_duration_delta_us'], -20.0)
    self.assertEqual(res['total_device_duration_delta_pct'], -20.0)
    self.assertLen(res['kernel_diffs'], 1)
    self.assertEqual(res['kernel_diffs'][0]['delta_duration_us'], -20.0)
    self.assertEqual(
        res['hlo_stats']['baseline']['total_self_time_ms_all_records'], 0.06
    )
    self.assertEqual(
        res['hlo_stats']['optimized']['total_self_time_ms_all_records'], 0.04
    )
    for call in mock_get_kernel_stats.call_args_list:
      self.assertEqual(call.kwargs['device_to_use'], 'all')

  def test_device_time_attribution_sums_every_device(self):
    with mock.patch.object(
        xprof_cli.get_kernel_stats_tool,
        'get_kernel_stats',
        return_value='{}',
    ) as mock_get_kernel_stats:
      xprof_cli._get_device_time_attribution('sess1')
    mock_get_kernel_stats.assert_called_once_with(
        session_id='sess1', include_summary=True, device_to_use='all'
    )

  @mock.patch.object(
      get_kpi_metrics_tool,
      'get_kpi_metrics',
      autospec=True,
      spec_set=True,
  )
  @mock.patch.object(
      get_hlo_stats_tool,
      'get_hlo_stats',
      autospec=True,
      spec_set=True,
  )
  @mock.patch.object(
      get_kernel_stats_tool,
      'get_kernel_stats',
      autospec=True,
      spec_set=True,
  )
  def test_oss_diff_sessions_sums_duplicates_and_tolerates_nulls(
      self, mock_get_kernel_stats, mock_get_hlo_stats, mock_get_kpi_metrics
  ):
    mock_get_kernel_stats.side_effect = [
        json.dumps({
            'total_device_duration_us': 100.0,
            'kernel_records': [
                {'kernel_name': 'matmul', 'total_duration_us': 30.0},
                {'kernel_name': 'matmul', 'total_duration_us': 30.0},
                {'kernel_name': 'conv', 'total_duration_us': None},
                None,
            ],
        }),
        json.dumps({
            'total_device_duration_us': None,
            'kernel_records': None,
        }),
    ]
    mock_get_hlo_stats.return_value = json.dumps({})
    mock_get_kpi_metrics.return_value = json.dumps({})

    res = json.loads(
        diff_sessions_tool.diff_sessions(
            baseline_session_id='/tmp/base',
            optimized_session_id='/tmp/opt',
        )
    )

    for kernel_stats_call in mock_get_kernel_stats.call_args_list:
      self.assertEqual(kernel_stats_call.kwargs['limit'], 0)
    self.assertEqual(res['total_device_duration_delta_us'], -100.0)
    kernel_diffs = {d['kernel_name']: d for d in res['kernel_diffs']}
    self.assertCountEqual(kernel_diffs, ['matmul', 'conv'])
    self.assertEqual(kernel_diffs['matmul']['baseline_duration_us'], 60.0)
    self.assertEqual(kernel_diffs['matmul']['optimized_duration_us'], 0.0)
    self.assertEqual(kernel_diffs['conv']['baseline_duration_us'], 0.0)

  def test_sum_kernel_durations_accepts_non_dict_mappings(self):
    summary = types.MappingProxyType({
        'kernel_records': [
            types.MappingProxyType({
                'kernel_name': 'matmul',
                'total_duration_us': 12.5,
            }),
            types.MappingProxyType({
                'kernel_name': 'matmul',
                'total_duration_us': 7.5,
            }),
            'not-a-mapping',
        ]
    })
    self.assertEqual(
        diff_sessions_tool._sum_kernel_durations(summary),
        {'matmul': 20.0},
    )


class MultiTraceSelectionTest(absltest.TestCase):
  """Tests capture reporting and host selection for multi-trace runs."""

  def setUp(self):
    super().setUp()
    self.run_dir = pathlib.Path(self.create_tempdir().full_path) / 'run'
    self.run_dir.mkdir()
    self.rank0 = self.run_dir / 'rank0_node0.xplane.pb'
    self.rank0.write_bytes(b'rank0')
    self.rank2 = self.run_dir / 'rank2_node0.xplane.pb'
    self.rank2.write_bytes(b'rank2')
    self.calls: list[dict[str, Any]] = []

  def _tool(self, name: str, native_host: bool = False, result: Any = None):
    """Builds a fake tool named `name` that records its arguments."""
    calls = self.calls
    payload = result if result is not None else json.dumps({'value': 1})

    if native_host:

      def tool(session_id: str, host: str = '') -> Any:
        calls.append({'session_id': session_id, 'host': host})
        return payload

    else:

      def tool(session_id: str) -> Any:
        calls.append({'session_id': session_id})
        return payload

    tool.__name__ = name
    return xprof_cli._wrap_with_logdir(tool)

  def test_signature_exposes_host(self):
    sig = inspect.signature(self._tool('get_overview'))
    self.assertEqual(
        sig.parameters['host'].kind, inspect.Parameter.KEYWORD_ONLY
    )

  def test_directory_attaches_capture_with_sum_warning(self):
    out = json.loads(self._tool('aggregate_xplane_events')(str(self.run_dir)))
    self.assertEqual(out['value'], 1)
    capture = out['capture']
    self.assertEqual(capture['files_used'], ['rank0_node0', 'rank2_node0'])
    self.assertTrue(capture['combined'])
    self.assertLen(capture['warnings'], 1)
    self.assertIn('summed', capture['warnings'][0])

  def _kernel_stats_tool(self):
    """Builds a fake `get_kernel_stats` that records `device_to_use`."""
    calls = self.calls

    def get_kernel_stats(
        session_id: str, device_to_use: str | None = None
    ) -> Any:
      calls.append({'session_id': session_id, 'device_to_use': device_to_use})
      return json.dumps({'value': 1})

    return xprof_cli._wrap_with_logdir(get_kernel_stats)

  def test_kernel_stats_directory_capture_lists_first_trace_only(self):
    out = json.loads(self._kernel_stats_tool()(str(self.run_dir)))
    capture = out['capture']
    self.assertEqual(capture['files_used'], ['rank0_node0'])
    self.assertFalse(capture['combined'])
    self.assertLen(capture['warnings'], 1)
    self.assertIn(
        'read only rank0_node0 (trace 1 of 2)', capture['warnings'][0]
    )
    self.assertIn('--device_to_use=all', capture['warnings'][0])
    self.assertEqual(self.calls[0]['session_id'], str(self.run_dir))

  def test_kernel_stats_all_devices_capture_sums_every_trace(self):
    out = json.loads(
        self._kernel_stats_tool()(str(self.run_dir), device_to_use='ALL')
    )
    capture = out['capture']
    self.assertEqual(capture['files_used'], ['rank0_node0', 'rank2_node0'])
    self.assertTrue(capture['combined'])
    self.assertLen(capture['warnings'], 1)
    self.assertIn('summed', capture['warnings'][0])

  def test_file_attaches_capture_without_warning(self):
    out = json.loads(self._tool('get_overview')(str(self.rank0)))
    capture = out['capture']
    self.assertEqual(capture['files_used'], ['rank0_node0'])
    self.assertEqual(capture['files_available'], ['rank0_node0', 'rank2_node0'])
    self.assertEqual(capture['warnings'], [])

  def test_host_routes_directory_to_one_file(self):
    out = json.loads(
        self._tool('get_kernel_stats')(str(self.run_dir), host='rank0_node0')
    )
    self.assertEqual(self.calls, [{'session_id': str(self.rank0)}])
    self.assertEqual(out['capture']['files_used'], ['rank0_node0'])
    self.assertEqual(out['capture']['warnings'], [])

  def test_unknown_host_raises(self):
    with self.assertRaisesRegex(ValueError, r'(?s)nope.*rank0_node0'):
      self._tool('get_kernel_stats')(str(self.run_dir), host='nope')
    self.assertEqual(self.calls, [])

  def test_single_host_tool_rejects_directory(self):
    with self.assertRaisesRegex(
        ValueError,
        r'(?s)get_memory_profile needs exactly one trace.*rank0_node0'
        r'.*rank2_node0.*--host',
    ):
      self._tool('get_memory_profile')(str(self.run_dir))
    self.assertEqual(self.calls, [])

  def test_single_host_tool_accepts_host(self):
    self._tool('get_memory_profile')(str(self.run_dir), host='rank2_node0')
    self.assertEqual(self.calls, [{'session_id': str(self.rank2)}])

  def test_native_host_is_normalized(self):
    self._tool('get_llo_analysis', native_host=True)(
        str(self.run_dir), host='rank2_node0'
    )
    self.assertEqual(
        self.calls, [{'session_id': str(self.rank2), 'host': 'rank2_node0'}]
    )

  @mock.patch('sys.stderr')
  def test_non_json_result_writes_capture_to_stderr(self, mock_stderr):
    res = self._tool('get_hlo_text', result='HloModule m')(str(self.rank0))
    self.assertEqual(res, 'HloModule m')
    written = ''.join(c[0][0] for c in mock_stderr.write.call_args_list)
    self.assertIn('xprof-capture: ', written)
    self.assertIn('rank0_node0', written)

  @mock.patch('sys.stderr')
  def test_source_and_session_id_alias_signature(self, mock_stderr):
    calls = self.calls

    def get_kernel_stats(
        source: Any = None, session_id: str | None = None, *, limit: int = 10
    ) -> str:
      calls.append({'source': source, 'session_id': session_id})
      del limit
      return json.dumps([{'kernel': 'k'}])

    wrapped = xprof_cli._wrap_with_logdir(get_kernel_stats)
    res = wrapped(str(self.run_dir), host='rank0_node0')
    self.assertEqual(json.loads(res), [{'kernel': 'k'}])
    self.assertEqual(
        self.calls, [{'source': str(self.rank0), 'session_id': None}]
    )
    written = ''.join(c[0][0] for c in mock_stderr.write.call_args_list)
    self.assertIn('"files_used": ["rank0_node0"]', written)

  def test_host_rejected_for_remote_session(self):
    client = xprof_cli.xprof_client.get_client()
    with mock.patch.object(
        type(client), 'is_local_session', return_value=False
    ):
      with self.assertRaisesRegex(ValueError, 'only for local trace paths'):
        self._tool('get_overview')('remote-session-1', host='h1')
      res = self._tool('get_overview')('remote-session-1')
    self.assertNotIn('capture', json.loads(res))

  def _fire(self, wrapped: Any, *command: str) -> Any:
    """Runs `wrapped` through Fire, as the CLI does."""
    with mock.patch('sys.stdout'):
      return fire.Fire(wrapped, command=list(command))

  def test_fire_native_host_bogus_is_rejected(self):
    wrapped = self._tool('get_llo_analysis', native_host=True)
    with self.assertRaisesRegex(ValueError, r'(?s)bogus.*rank0_node0'):
      self._fire(wrapped, str(self.run_dir), '--host=bogus')
    self.assertEqual(self.calls, [])

  def test_fire_native_host_conflicting_file_is_rejected(self):
    wrapped = self._tool('get_llo_analysis', native_host=True)
    with self.assertRaisesRegex(ValueError, 'Conflicting selection'):
      self._fire(wrapped, str(self.rank0), '--host=rank2_node0')
    self.assertEqual(self.calls, [])

  def test_fire_native_host_selects_file(self):
    wrapped = self._tool('get_llo_analysis', native_host=True)
    self._fire(wrapped, str(self.run_dir), '--host=rank2_node0')
    self.assertEqual(
        self.calls, [{'session_id': str(self.rank2), 'host': 'rank2_node0'}]
    )

  def test_fire_analyze_async_overlap_host_shared_by_a_sibling(self):
    # `--host=a.h0` selects `a.h0.xplane.pb`, whose `get_hosts` name "h0" is
    # also the name of `b.h0.xplane.pb`; the tool must not resolve it again.
    run_dir = pathlib.Path(self.create_tempdir().full_path)
    a_path = run_dir / 'a.h0.xplane.pb'
    a_path.write_bytes(b'')
    (run_dir / 'b.h0.xplane.pb').write_bytes(b'')
    wrapped = xprof_cli._wrap_with_logdir(
        xprof_cli.analyze_async_overlap_tool.analyze_async_overlap
    )
    res = self._fire(wrapped, str(run_dir), '--host=a.h0', '--bypass_cache')
    out = json.loads(res)
    self.assertEqual(out['session_id'], str(a_path))
    self.assertEqual(out['host'], 'h0')
    self.assertEqual(out['status'], 'NO_DEVICE_TIMELINE_EVENTS')
    self.assertEqual(out['capture']['files_used'], ['a.h0'])

  def test_fire_omitted_native_host_uses_tool_default(self):
    wrapped = self._tool('get_llo_analysis', native_host=True)
    self._fire(wrapped, str(self.rank0))
    self.assertEqual(self.calls, [{'session_id': str(self.rank0), 'host': ''}])

  def test_fire_empty_host_is_rejected(self):
    for native in (True, False):
      wrapped = self._tool('get_llo_analysis', native_host=native)
      with self.assertRaises(SystemExit):
        with mock.patch('sys.stderr'):
          self._fire(wrapped, str(self.rank0), '--host=')
    self.assertEqual(self.calls, [])

  @mock.patch('sys.stderr')
  def test_fire_hosts_list_selects_files(self, mock_stderr):
    del mock_stderr
    calls = self.calls

    def get_perf_counters(
        session_id: str, hosts: list[str] | None = None
    ) -> str:
      calls.append({'session_id': session_id, 'hosts': hosts})
      return json.dumps({'rows': []})

    wrapped = xprof_cli._wrap_with_logdir(get_perf_counters)
    res = self._fire(wrapped, str(self.run_dir), '--hosts=[rank2_node0]')
    self.assertEqual(json.loads(res)['capture']['files_used'], ['rank2_node0'])
    self.assertEqual(calls[0]['hosts'], ['rank2_node0'])

  def test_hosts_unparsed_list_string_is_accepted(self):
    # Fire leaves `--hosts=[a-b,c]` as a string when names contain hyphens.
    client = xprof_cli.xprof_client.get_client()
    paths = client.select_paths(
        str(self.run_dir), hosts='[rank2_node0, "rank0_node0"]'
    )
    self.assertEqual(
        [pathlib.Path(p).name for p in paths],
        [self.rank0.name, self.rank2.name],
    )

  def test_capture_is_first_key(self):
    out = json.loads(self._tool('get_overview')(str(self.rank0)))
    self.assertEqual(next(iter(out)), 'capture')

  def test_merged_warning_says_totals(self):
    out = json.loads(self._tool('get_overview')(str(self.run_dir)))
    self.assertIn('totals across hosts', out['capture']['warnings'][0])

  def test_directory_marks_step_time_per_step_max_across_hosts(self):
    overview_capture = json.loads(
        self._tool('get_overview')(str(self.run_dir))
    )['capture']
    self.assertTrue(overview_capture['combined'])
    self.assertEqual(
        overview_capture['step_time_scope'], 'per_step_max_across_hosts'
    )
    self.assertNotIn('step_time_host', overview_capture)
    self.assertLen(overview_capture['warnings'], 2)
    overview_warning = overview_capture['warnings'][1]
    self.assertIn('steptime_ms_average', overview_warning)
    self.assertIn('steptime_ms_standard_deviation', overview_warning)
    self.assertIn('tc_idle_ms_average', overview_warning)
    self.assertNotIn('steptime_ms_minimum', overview_warning)
    self.assertNotIn('steptime_ms_maximum', overview_warning)
    self.assertNotRegex(overview_warning, r'(?<!per_host_)\bstep_time_ms\b')
    self.assertIn('per_host_step_time_ms', overview_warning)
    self.assertIn('--host=<name>', overview_warning)
    self.assertIn('pod_viewer', overview_warning)

    kpi_capture = json.loads(self._tool('get_kpi_metrics')(str(self.run_dir)))[
        'capture'
    ]
    self.assertTrue(kpi_capture['combined'])
    self.assertEqual(
        kpi_capture['step_time_scope'], 'per_step_max_across_hosts'
    )
    self.assertNotIn('step_time_host', kpi_capture)
    self.assertLen(kpi_capture['warnings'], 2)
    kpi_warning = kpi_capture['warnings'][1]
    self.assertRegex(kpi_warning, r'(?<!per_host_)\bstep_time_ms\b')
    self.assertNotIn('steptime_ms_average', kpi_warning)
    self.assertNotIn('steptime_ms_minimum', kpi_warning)
    self.assertIn('per_host_step_time_ms', kpi_warning)
    self.assertIn('--host=<name>', kpi_warning)

  def test_single_file_has_no_step_time_scope(self):
    for name in ('get_overview', 'get_kpi_metrics'):
      for kwargs in ({}, {'host': 'rank2_node0'}):
        with self.subTest(name=name, kwargs=kwargs):
          session = str(self.rank0) if not kwargs else str(self.run_dir)
          capture = json.loads(self._tool(name)(session, **kwargs))['capture']
          self.assertFalse(capture['combined'])
          self.assertNotIn('step_time_scope', capture)
          self.assertNotIn('step_time_host', capture)
          self.assertEqual(capture['warnings'], [])

  def test_other_merged_tool_has_no_step_time_scope(self):
    capture = json.loads(self._tool('get_hlo_stats')(str(self.run_dir)))[
        'capture'
    ]
    self.assertTrue(capture['combined'])
    self.assertNotIn('step_time_scope', capture)
    self.assertLen(capture['warnings'], 1)

  def test_add_step_time_scope_ignores_single_trace_capture(self):
    capture = {'files_used': ['h0'], 'combined': False, 'warnings': []}
    self.assertEqual(
        trace_selection.add_step_time_scope(dict(capture)), capture
    )

  def test_list_events_warning_says_listed(self):
    out = json.loads(self._tool('list_xplane_events')(str(self.run_dir)))
    self.assertIn('Events listed from 2', out['capture']['warnings'][0])

  @mock.patch('sys.stderr')
  def test_hlo_text_has_no_combine_warning(self, mock_stderr):
    self._tool('get_hlo_text', result='HloModule m')(str(self.run_dir))
    written = ''.join(c[0][0] for c in mock_stderr.write.call_args_list)
    self.assertIn('"warnings": []', written)


class CheckXprofVersionTest(parameterized.TestCase):

  @parameterized.parameters('2.23.3', '2.22.0', '1.99.0')
  def test_warns_below_minimum_version(self, version_str):
    with mock.patch(
        'importlib.metadata.version', return_value=version_str
    ), mock.patch.object(sys, 'stderr') as mock_stderr:
      xprof_cli._check_xprof_version()  # pylint: disable=protected-access

    written = ''.join(call.args[0] for call in mock_stderr.write.call_args_list)
    self.assertIn(f'xprof version {version_str} is installed', written)
    self.assertIn('xprof >= 2.24.0 is recommended', written)

  @parameterized.parameters('2.24.0', '2.24.1', '2.25.0', '3.0.0')
  def test_silent_at_or_above_minimum_version(self, version_str):
    with mock.patch(
        'importlib.metadata.version', return_value=version_str
    ), mock.patch.object(sys, 'stderr') as mock_stderr:
      xprof_cli._check_xprof_version()  # pylint: disable=protected-access

    mock_stderr.write.assert_not_called()


if __name__ == '__main__':
  absltest.main()
