import os
from unittest import mock

import fsspec
from fsspec import spec

from absl.testing import absltest
from absl.testing import parameterized
from xprof.standalone import plugin_asset_util


class _FakeTreeFileSystem(spec.AbstractFileSystem):
  """Minimal in-memory AbstractFileSystem for testing walk/listdir edge cases."""

  protocol = "gs"

  def __init__(self, tree, error_paths=None):
    super().__init__(skip_instance_cache=True)
    self._tree = tree
    self._error_paths = set(error_paths or ())

  @classmethod
  def _strip_protocol(cls, path):
    if isinstance(path, str) and path.startswith("gs://"):
      return path[len("gs://") :].rstrip("/")
    return str(path).rstrip("/")

  def ls(self, path, detail=True, **kwargs):
    norm = self._strip_protocol(path)
    if norm in self._error_paths:
      raise PermissionError(f"Permission denied: {norm}")
    if norm not in self._tree:
      raise FileNotFoundError(norm)
    entries = self._tree[norm]
    return entries if detail else [e["name"] for e in entries]

  def isdir(self, path):
    norm = self._strip_protocol(path)
    return norm in self._tree or norm in self._error_paths


class PluginAssetUtilTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="No_Scheme",
          scheme="",
          expected="file",
      ),
      dict(
          testcase_name="GCS_Scheme",
          scheme="gs",
          expected="gs",
      ),
      dict(
          testcase_name="Windows_Path_C_Drive",
          scheme="C",
          expected="file",
      ),
      dict(
          testcase_name="Windows_path_T_Drive",
          scheme="T",
          expected="file",
      ),
  )
  def test_get_protocol_from_parsed_url_scheme(self, scheme, expected):
    got = plugin_asset_util._get_protocol_from_parsed_url_scheme(scheme=scheme)
    self.assertEqual(expected, got)

  def test_walk_with_fsspec_continues_past_unreadable_sibling(self):
    root = self.create_tempdir().full_path
    bad_dir = os.path.join(root, "a_bad")
    good_dir = os.path.join(root, "z_good")
    os.makedirs(bad_dir)
    os.makedirs(good_dir)
    with open(os.path.join(good_dir, "events.out.tfevents.1"), "w") as f:
      f.write("ok")

    real_fs = fsspec.filesystem("file")
    original_ls = real_fs.ls

    def flaky_ls(path, *args, **kwargs):
      if os.path.normpath(str(path)) == os.path.normpath(bad_dir):
        raise PermissionError("Permission denied")
      return original_ls(path, *args, **kwargs)

    with (
        mock.patch.object(
            plugin_asset_util,
            "get_fs_protocol",
            return_value=real_fs,
            autospec=True,
        ),
        mock.patch.object(real_fs, "ls", side_effect=flaky_ls, autospec=True),
    ):
      walked = list(plugin_asset_util.walk_with_fsspec(root))

    visited_dirs = {dirpath: files for dirpath, _, files in walked}
    self.assertIn(good_dir, visited_dirs)
    self.assertEqual(visited_dirs[good_dir], ["events.out.tfevents.1"])
    self.assertNotIn(bad_dir, visited_dirs)

  def test_walk_with_fsspec_skips_symlinks_and_cycles(self):
    root = self.create_tempdir().full_path
    sub = os.path.join(root, "sub")
    os.makedirs(sub)
    real_file = os.path.join(sub, "real.txt")
    with open(real_file, "w") as f:
      f.write("data")
    os.symlink(root, os.path.join(sub, "loop_dir"))
    os.symlink(real_file, os.path.join(sub, "events.out.tfevents.link"))

    walked = list(plugin_asset_util.walk_with_fsspec(root))
    by_dir = {dirpath: (dirs, files) for dirpath, dirs, files in walked}
    self.assertIn(sub, by_dir)
    dirs, files = by_dir[sub]
    self.assertNotIn("loop_dir", dirs)
    self.assertNotIn("loop_dir", files)
    self.assertNotIn("events.out.tfevents.link", files)
    self.assertEqual(files, ["real.txt"])

  def test_walk_with_fsspec_handles_mock_cycles_symlinks_and_gcs_paths(self):
    fake_fs = _FakeTreeFileSystem({
        "bucket/a": [
            {"name": "bucket/a", "type": "directory"},  # self-entry
            {"name": "bucket/a/sub", "type": "directory"},
            {
                "name": "bucket/a/link_dir",
                "type": "directory",
                "islink": True,
            },
            {"name": "bucket/a/file1.txt", "type": "file"},
        ],
        "bucket/a/sub": [
            {"name": "bucket/a", "type": "directory"},  # cycle back to root
            {"name": "bucket/a/sub/file2.txt", "type": "file"},
        ],
        "bucket/a/link_dir": [
            {"name": "bucket/a/link_dir/should_skip.txt", "type": "file"},
        ],
    })

    with mock.patch.object(
        plugin_asset_util,
        "get_fs_protocol",
        return_value=fake_fs,
        autospec=True,
    ):
      walked = list(plugin_asset_util.walk_with_fsspec("gs://bucket/a"))

    self.assertEqual(
        walked,
        [
            ("gs://bucket/a", ["sub"], ["file1.txt"]),
            ("gs://bucket/a/sub", [], ["file2.txt"]),
        ],
    )

  def test_walk_with_fsspec_windows_drive_uses_get_fs_protocol(self):
    fake_fs = _FakeTreeFileSystem({})
    with mock.patch.object(
        plugin_asset_util,
        "get_fs_protocol",
        return_value=fake_fs,
        autospec=True,
    ) as mock_get_fs:
      walked = list(plugin_asset_util.walk_with_fsspec(r"C:\Users\logs"))

    mock_get_fs.assert_called_once_with(r"C:\Users\logs")
    self.assertEmpty(walked)

  def test_list_assets_handles_relative_tilde_file_uri_and_gcs_paths(self):
    root = self.create_tempdir().full_path
    os.makedirs(os.path.join(root, "plugins", "profile", "run1"))
    os.makedirs(os.path.join(root, "plugins", "profile", "run_long_name"))

    orig_cwd = os.getcwd()
    self.addCleanup(os.chdir, orig_cwd)
    os.chdir(root)

    for candidate in (".", "./", f"file://{root}"):
      with self.subTest(logdir=candidate):
        self.assertCountEqual(
            plugin_asset_util.ListAssets(candidate, "profile"),
            ["run1", "run_long_name"],
        )

    with mock.patch.dict(os.environ, {"HOME": root}):
      self.assertCountEqual(
          plugin_asset_util.ListAssets("~", "profile"),
          ["run1", "run_long_name"],
      )

    fake_gcs_fs = _FakeTreeFileSystem({
        "bucket//exp/plugins/profile": [
            {"name": "bucket/exp/plugins/profile/", "type": "directory"},
            {"name": "bucket//exp/plugins/profile/", "type": "directory"},
            {"name": "bucket//exp/plugins/profile/run_a/", "type": "directory"},
            {"name": "bucket//exp/plugins/profile/run_b", "type": "directory"},
        ]
    })
    with mock.patch.object(
        plugin_asset_util,
        "get_fs_protocol",
        return_value=fake_gcs_fs,
        autospec=True,
    ):
      self.assertCountEqual(
          plugin_asset_util.ListAssets("gs://bucket//exp", "profile"),
          ["run_a", "run_b"],
      )

  def test_list_assets_handles_unreadable_and_file_typed_plugin_dirs(self):
    root = self.create_tempdir().full_path
    # Case 1: plugins is a regular file.
    plugins_as_file = os.path.join(root, "plugins_file_case")
    os.makedirs(plugins_as_file)
    with open(os.path.join(plugins_as_file, "plugins"), "w") as f:
      f.write("not a dir")
    self.assertEmpty(plugin_asset_util.ListAssets(plugins_as_file, "profile"))

    # Case 2: plugins/profile is a regular file (must not return [""]).
    profile_as_file = os.path.join(root, "profile_file_case")
    os.makedirs(os.path.join(profile_as_file, "plugins"))
    with open(os.path.join(profile_as_file, "plugins", "profile"), "w") as f:
      f.write("not a dir")
    self.assertEmpty(plugin_asset_util.ListAssets(profile_as_file, "profile"))

    # Case 3: plugins/profile raises PermissionError.
    unreadable_case = os.path.join(root, "unreadable_case")
    os.makedirs(os.path.join(unreadable_case, "plugins", "profile"))
    real_fs = fsspec.filesystem("file")
    with (
        mock.patch.object(
            plugin_asset_util,
            "get_fs_protocol",
            return_value=real_fs,
            autospec=True,
        ),
        mock.patch.object(
            real_fs,
            "listdir",
            side_effect=PermissionError("Permission denied"),
            autospec=True,
        ),
    ):
      self.assertEmpty(plugin_asset_util.ListAssets(unreadable_case, "profile"))


if __name__ == "__main__":
  absltest.main()
