from collections.abc import Mapping
import json
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.tools import get_llo_analysis_tool
from xprof.convert import _pywrap_profiler_plugin


def _module(name: str, instructions: int, opcodes: int) -> dict[str, Any]:
  """Builds one `modules` entry with `opcodes` opcodes and 2 source lines."""
  return {
      'kernel_name': f'jit_fn::{name}',
      'hlo_instruction_name': name,
      'total_instructions': instructions,
      'unique_registers': 3,
      'opcode_histogram': {f'OP_{i}': i + 1 for i in range(opcodes)},
      'execution_unit_summary': {'VALU': instructions},
      'source_map': {
          str(i): 'kernel.py:10' if i % 3 else 'kernel.py:20'
          for i in range(instructions)
      },
  }


def _full_analysis(num_modules: int, opcodes: int) -> dict[str, Any]:
  """Builds a successful analyze_llo result with `num_modules` modules."""
  modules = [
      _module(f'fusion.{i}', instructions=10 * (i + 1), opcodes=opcodes)
      for i in range(num_modules)
  ]
  return {
      'success': True,
      'total_modules': num_modules,
      'total_instructions': sum(m['total_instructions'] for m in modules),
      'unique_registers': 3,
      'opcode_histogram': {f'OP_{i}': i + 1 for i in range(opcodes)},
      'execution_unit_summary': {'VALU': 1},
      'modules': modules,
      'source_map_by_kernel': {
          m['kernel_name']: m['source_map'] for m in modules
      },
  }


class GetLloAnalysisTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.trace_path = self.create_tempfile(
        'host.xplane.pb', content=b'xspace'
    ).full_path
    self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            'built_with_embedded',
            autospec=True,
            return_value=True,
        )
    )
    self.mock_analyze = self.enter_context(
        mock.patch.object(_pywrap_profiler_plugin, 'analyze_llo', autospec=True)
    )

  def _run(self, analysis: Mapping[str, Any], **kwargs: Any) -> Any:
    self.mock_analyze.return_value = analysis
    return json.loads(
        get_llo_analysis_tool.get_llo_analysis(
            self.trace_path, bypass_cache=True, **kwargs
        )
    )

  def test_summary_is_default_and_cuts_tables(self):
    result = self._run(_full_analysis(num_modules=5, opcodes=8), limit=3)
    self.assertEqual(
        [m['hlo_instruction_name'] for m in result['modules']],
        ['fusion.4', 'fusion.3', 'fusion.2'],
    )
    self.assertEqual(list(result['opcode_histogram']), ['OP_7', 'OP_6', 'OP_5'])
    self.assertEqual(
        (
            result['truncated'],
            result['total_records'],
            result['returned_records'],
        ),
        (True, 5, 3),
    )

  def test_summary_replaces_source_maps_with_top_source_lines(self):
    result = self._run(_full_analysis(num_modules=1, opcodes=2))
    self.assertNotIn('source_map_by_kernel', result)
    self.assertEqual(
        result['modules'][0]['top_source_lines'],
        [
            {'location': 'kernel.py:10', 'instructions': 6},
            {'location': 'kernel.py:20', 'instructions': 4},
        ],
    )
    self.assertNotIn('source_map', result['modules'][0])
    self.assertEqual(result['modules'][0]['source_lines_total'], 2)

  def test_source_lines_beyond_limit_are_cut(self):
    # One module and one opcode, so only the source lines exceed `limit`.
    result = self._run(_full_analysis(num_modules=1, opcodes=1), limit=1)
    self.assertEqual(
        (
            result['modules'][0]['top_source_lines'],
            result['modules'][0]['source_lines_total'],
            result['truncated'],
        ),
        ([{'location': 'kernel.py:10', 'instructions': 6}], 2, True),
    )

  def test_summary_counts_modules_with_source_map(self):
    analysis = _full_analysis(num_modules=3, opcodes=2)
    del analysis['modules'][0]['source_map']
    result = self._run(analysis)
    self.assertEqual(result['source_map_modules'], '2 of 3')

  def test_kernel_filter_result_is_bounded(self):
    # With a kernel filter the native analysis also has a top-level
    # per-instruction `source_map`.
    analysis = _full_analysis(num_modules=1, opcodes=40)
    analysis['source_map'] = analysis['modules'][0]['source_map']

    result = self._run(analysis, kernel='fusion.0')

    self.assertEqual(
        (
            'source_map' in result,
            'source_map_by_kernel' in result,
            len(result['modules'][0]['opcode_histogram']),
            result['truncated'],
        ),
        (False, False, 20, True),
    )
    self.mock_analyze.assert_called_once_with(
        self.trace_path, kernel='fusion.0'
    )

  def test_summary_without_cut_is_not_truncated(self):
    result = self._run(_full_analysis(num_modules=2, opcodes=2))
    self.assertFalse(result['truncated'])
    self.assertEqual(result['detail'], 'summary')

  def test_limit_zero_keeps_all_rows(self):
    result = self._run(_full_analysis(num_modules=25, opcodes=30), limit=0)
    self.assertLen(result['modules'], 25)
    self.assertLen(result['opcode_histogram'], 30)
    self.assertFalse(result['truncated'])

  def test_full_detail_returns_complete_analysis(self):
    analysis = _full_analysis(num_modules=25, opcodes=30)
    result = self._run(analysis, detail='full')
    self.assertEqual(result, analysis)

  def test_llo_data_absent_payload_is_unchanged(self):
    result = self._run({'success': False})
    self.assertEqual(
        (result['status'], result['reason']),
        ('UNAVAILABLE', 'LLO_DATA_ABSENT'),
    )

  @parameterized.named_parameters(
      ('negative_limit', {'limit': -1}, 'limit must be'),
      ('bool_limit', {'limit': True}, 'limit must be'),
      ('unknown_detail', {'detail': 'compact'}, 'detail must be'),
  )
  def test_invalid_arguments_raise(self, kwargs, message):
    with self.assertRaisesRegex(ValueError, message):
      get_llo_analysis_tool.get_llo_analysis(self.trace_path, **kwargs)


if __name__ == '__main__':
  absltest.main()
