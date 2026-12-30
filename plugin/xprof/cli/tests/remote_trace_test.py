import os
import pathlib
import stat
import time
from typing import Any
from unittest import mock

from etils import epath

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import remote_trace

_BUCKET = 'gs://bucket'


def _local_logdir(staged: remote_trace.StagedInputs) -> pathlib.Path:
  """Returns the staged local log directory, which must be set."""
  if staged.logdir is None:
    raise AssertionError('stage_inputs returned no logdir.')
  return pathlib.Path(staged.logdir)


class RemoteTraceTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # The fake bucket is a local directory that `_open` maps gs://bucket to.
    self.bucket_dir = pathlib.Path(self.create_tempdir('bucket').full_path)
    self.cache_root = pathlib.Path(self.create_tempdir('cache').full_path)
    self.opened: list[str] = []

  def _open(self, uri: str) -> epath.Path:
    self.opened.append(uri)
    return epath.Path(uri.replace(_BUCKET, str(self.bucket_dir), 1))

  def _write(self, relative_path: str, content: bytes = b'trace') -> None:
    path = self.bucket_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

  def _stage(
      self, logdir: str | None, session: Any
  ) -> remote_trace.StagedInputs:
    return remote_trace.stage_inputs(
        logdir, session, cache_root=self.cache_root, path_factory=self._open
    )

  def test_session_directory_copies_trace_files_only(self):
    self._write('run/host.xplane.pb')
    self._write('run/jit_fn(1).hlo_proto.pb')
    self._write('run/notes.txt')

    staged = self._stage(None, f'{_BUCKET}/run/')

    local = pathlib.Path(staged.session)
    self.assertEqual(
        sorted(p.name for p in local.iterdir()),
        ['host.xplane.pb', 'jit_fn(1).hlo_proto.pb'],
    )

  def test_session_file_returns_local_file(self):
    self._write('run/host.xplane.pb', b'abc')

    staged = self._stage(None, f'{_BUCKET}/run/host.xplane.pb')

    self.assertEqual(pathlib.Path(staged.session).read_bytes(), b'abc')

  def test_logdir_with_run_name_copies_that_run_only(self):
    self._write('logs/plugins/profile/run_a/a.xplane.pb')
    self._write('logs/plugins/profile/run_b/b.xplane.pb')

    staged = self._stage(f'{_BUCKET}/logs/', 'run_a')

    logdir = _local_logdir(staged)
    self.assertEqual(
        (
            staged.session,
            (logdir / 'plugins/profile/run_a/a.xplane.pb').is_file(),
            (logdir / 'plugins/profile/run_b').exists(),
        ),
        ('run_a', True, False),
    )

  def test_logdir_with_run_directly_below(self):
    self._write('traces/v6e-4-training/host.xplane.pb')

    staged = self._stage(f'{_BUCKET}/traces/', 'v6e-4-training')

    self.assertTrue(
        (_local_logdir(staged) / 'v6e-4-training/host.xplane.pb').is_file()
    )

  def test_logdir_without_session_copies_whole_logdir(self):
    self._write('logs/plugins/profile/run_a/a.xplane.pb')

    staged = self._stage(f'{_BUCKET}/logs', None)

    self.assertTrue(
        (_local_logdir(staged) / 'plugins/profile/run_a/a.xplane.pb').is_file()
    )

  def test_second_call_does_not_copy_again(self):
    self._write('run/host.xplane.pb')
    first = self._stage(None, f'{_BUCKET}/run')

    with mock.patch.object(
        remote_trace.shutil, 'copyfileobj', autospec=True
    ) as mock_copy:
      second = self._stage(None, f'{_BUCKET}/run')

    self.assertEqual(second.session, first.session)
    mock_copy.assert_not_called()

  def test_cache_hit_marks_the_copy_as_used(self):
    self._write('run/host.xplane.pb')
    first = self._stage(None, f'{_BUCKET}/run')
    local_file = pathlib.Path(first.session) / 'host.xplane.pb'
    six_days_ago = time.time() - 6 * 24 * 60 * 60
    os.utime(local_file, (six_days_ago, six_days_ago))

    self._stage(None, f'{_BUCKET}/run')

    self.assertGreater(local_file.stat().st_mtime, six_days_ago + 60)

  def test_copy_deleted_during_cache_hit_is_copied_again(self):
    self._write('run/host.xplane.pb', b'abc')
    first = self._stage(None, f'{_BUCKET}/run')
    local_file = pathlib.Path(first.session) / 'host.xplane.pb'

    # Another process deletes the copy between the size check and the refresh.
    with mock.patch.object(
        remote_trace.os,
        'utime',
        autospec=True,
        side_effect=FileNotFoundError('deleted'),
    ):
      second = self._stage(None, f'{_BUCKET}/run')

    self.assertEqual(
        (second.session, local_file.read_bytes()), (first.session, b'abc')
    )

  def test_remote_session_and_logdir_stage_the_session_only(self):
    self._write('logs/plugins/profile/run_a/a.xplane.pb')
    self._write('logs/plugins/profile/run_b/b.xplane.pb')

    staged = self._stage(
        f'{_BUCKET}/logs/', f'{_BUCKET}/logs/plugins/profile/run_a/'
    )

    self.assertEqual(
        (
            staged.logdir,
            pathlib.Path(staged.session).name,
            (self.cache_root / 'bucket/logs/plugins/profile/run_b').exists(),
        ),
        (None, 'run_a', False),
    )

  @parameterized.named_parameters(
      ('no_bucket', 'gs://'),
      ('bucket_parent', f'{_BUCKET}/..'),
      ('nested_parent', f'{_BUCKET}/a/../..'),
  )
  def test_paths_outside_a_bucket_raise_file_not_found(self, session):
    with self.assertRaisesRegex(FileNotFoundError, 'Invalid remote trace'):
      self._stage(None, session)

    self.assertEqual(self.opened, [])

  def test_local_values_are_unchanged(self):
    staged = self._stage('/local/logs', 'run_a')

    self.assertEqual(
        (staged.logdir, staged.session, self.opened),
        ('/local/logs', 'run_a', []),
    )

  @parameterized.named_parameters(
      ('missing_path', None, f'{_BUCKET}/missing', 'does not exist'),
      ('missing_run', f'{_BUCKET}/logs', 'run_x', 'Run directory not found'),
      ('no_trace_files', None, f'{_BUCKET}/empty', 'DATA_ABSENT'),
      ('hlo_protos_only', None, f'{_BUCKET}/hlo_only', 'DATA_ABSENT'),
  )
  def test_missing_inputs_raise_file_not_found(self, logdir, session, message):
    self._write('logs/plugins/profile/run_a/a.xplane.pb')
    self._write('empty/readme.txt')
    self._write('hlo_only/jit_fn(1).hlo_proto.pb')

    with self.assertRaisesRegex(FileNotFoundError, message):
      self._stage(logdir, session)

  def test_cache_root_is_private(self):
    self._write('run/host.xplane.pb')

    self._stage(None, f'{_BUCKET}/run')

    self.assertEqual(stat.S_IMODE(self.cache_root.stat().st_mode), 0o700)

  def test_symlinked_cache_root_raises_permission_error(self):
    self._write('run/host.xplane.pb')
    link = pathlib.Path(self.create_tempdir('links').full_path) / 'cache'
    link.symlink_to(self.cache_root, target_is_directory=True)

    with self.assertRaises(PermissionError):
      remote_trace.stage_inputs(
          None, f'{_BUCKET}/run', cache_root=link, path_factory=self._open
      )

  def test_failed_copy_leaves_no_partial_file(self):
    self._write('run/host.xplane.pb')

    with mock.patch.object(
        remote_trace.shutil,
        'copyfileobj',
        autospec=True,
        side_effect=OSError('read failed'),
    ):
      with self.assertRaises(OSError):
        self._stage(None, f'{_BUCKET}/run')

    self.assertEqual(list(self.cache_root.rglob('*.partial')), [])

  def test_failed_rename_leaves_no_partial_file(self):
    self._write('run/host.xplane.pb')

    with mock.patch.object(
        remote_trace.os,
        'replace',
        autospec=True,
        side_effect=IsADirectoryError('is a directory'),
    ):
      with self.assertRaises(IsADirectoryError):
        self._stage(None, f'{_BUCKET}/run')

    self.assertEqual(list(self.cache_root.rglob('*.partial')), [])

  @parameterized.named_parameters(('dot', '.'), ('dot_dot', '..'))
  def test_dot_session_is_not_a_run_name(self, session):
    self._write('logs/plugins/profile/run_a/a.xplane.pb')

    staged = self._stage(f'{_BUCKET}/logs', session)

    logdir = _local_logdir(staged)
    self.assertEqual(
        (
            logdir,
            (logdir / 'plugins/profile/run_a/a.xplane.pb').is_file(),
        ),
        (self.cache_root / 'bucket' / 'logs', True),
    )

  def test_session_directory_keeps_its_name(self):
    self._write('traces/v6e-4-training/host.xplane.pb')

    staged = self._stage(None, f'{_BUCKET}/traces/v6e-4-training/')

    self.assertEqual(pathlib.Path(staged.session).name, 'v6e-4-training')

  def test_all_forms_share_one_copy(self):
    self._write('traces/v6e-4-training/host.xplane.pb')
    by_dir = self._stage(None, f'{_BUCKET}/traces/v6e-4-training')
    local_file = pathlib.Path(by_dir.session) / 'host.xplane.pb'

    with mock.patch.object(
        remote_trace.shutil, 'copyfileobj', autospec=True
    ) as mock_copy:
      by_file = self._stage(
          None, f'{_BUCKET}/traces/v6e-4-training/host.xplane.pb'
      )
      by_logdir = self._stage(f'{_BUCKET}/traces/', 'v6e-4-training')

    self.assertEqual(
        (
            pathlib.Path(by_file.session),
            _local_logdir(by_logdir) / 'v6e-4-training/host.xplane.pb',
        ),
        (local_file, local_file),
    )
    mock_copy.assert_not_called()

  def test_stale_copies_are_deleted(self):
    stale = self.cache_root / 'bucket' / 'old' / 'old.xplane.pb'
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b'old')
    eight_days_ago = time.time() - 8 * 24 * 60 * 60
    os.utime(stale, (eight_days_ago, eight_days_ago))
    self._write('run/host.xplane.pb')

    self._stage(None, f'{_BUCKET}/run')

    self.assertFalse(stale.exists())

  @parameterized.named_parameters(
      ('gs', 'gs://bucket/run', True),
      ('local', '/tmp/run', False),
      ('not_a_string', 7, False),
  )
  def test_is_remote_path(self, path, expected):
    self.assertEqual(remote_trace.is_remote_path(path), expected)


if __name__ == '__main__':
  absltest.main()
