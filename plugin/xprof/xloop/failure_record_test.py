# Copyright 2026 The XProf Authors. All Rights Reserved.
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
import json
import multiprocessing
import os
import time
from unittest import mock

from absl.testing import absltest

from xprof.xloop import failure_record


def _raise_chain():
  try:
    raise KeyError("missing input")
  except KeyError as e:
    raise ValueError("compile failed") from e


def _recurse(depth):
  if depth == 0:
    raise RuntimeError("deep")
  _recurse(depth - 1)


class _BrokenStrError(Exception):

  def __str__(self):
    raise TypeError("no str")


def _caught(function, *args):
  """Returns what `function` raises, with its traceback.

  assertRaises drops the traceback, and these tests read its frames.

  Args:
    function: Raises an exception when called with `args`.
    *args: The arguments of `function`.
  """
  try:
    function(*args)
  except Exception as e:  # pylint: disable=broad-exception-caught
    return e
  raise AssertionError(f"{function.__name__} raised nothing.")


def _read(path):
  with open(path, encoding="utf-8") as f:
    return json.load(f)


class WriteTaskFailureTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.out = self.create_tempdir().full_path

  def test_record_holds_the_task_and_the_exception_chain(self):
    error = _caught(_raise_chain)
    path = failure_record.write_task_failure(
        self.out,
        task="matmul/default",
        phase="compile",
        error=error,
        role="candidate",
        block=3,
        exit_code=1,
        log_path="/logs/task.log",
    )

    self.assertEqual(path, os.path.join(self.out, "failure.json"))
    record = _read(path)
    self.assertEqual(record["status"], "failed")
    self.assertEqual(record["task"], "matmul/default")
    self.assertEqual(record["phase"], "compile")
    self.assertEqual(record["role"], "candidate")
    self.assertEqual(record["block"], 3)
    self.assertEqual(record["error_class"], "ValueError")
    self.assertEqual(record["message"], "compile failed")
    self.assertEqual(record["exit_code"], 1)
    self.assertEqual(record["signal"], "")
    self.assertEqual(record["log_path"], "/logs/task.log")
    self.assertEqual(record["engine_version"], failure_record.ENGINE_VERSION)
    self.assertEqual(record["version"], failure_record.RECORD_VERSION)
    self.assertIsInstance(record["time"], float)
    self.assertTrue(record["time_utc"].endswith("+00:00"))
    self.assertEqual(
        [e["type"] for e in record["exceptions"]], ["KeyError", "ValueError"]
    )
    functions = [f["function"] for f in record["exceptions"][1]["frames"]]
    self.assertIn("_raise_chain", functions)

  def test_string_error_has_no_error_class(self):
    path = failure_record.write_task_failure(
        self.out, task="t", phase="run", error="worker exited with code 2"
    )

    record = _read(path)
    self.assertEqual(record["error_class"], "")
    self.assertEqual(record["message"], "worker exited with code 2")
    self.assertEqual(record["exceptions"], [])
    self.assertIsNone(record["block"])

  def test_negative_exit_code_names_the_signal(self):
    path = failure_record.write_task_failure(
        self.out, task="t", phase="run", error="killed", exit_code=-9
    )

    self.assertEqual(_read(path)["signal"], "SIGKILL")

  def test_explicit_signal_name_wins(self):
    path = failure_record.write_task_failure(
        self.out,
        task="t",
        phase="run",
        error="killed",
        exit_code=-9,
        signal_name="SIGTERM",
    )

    self.assertEqual(_read(path)["signal"], "SIGTERM")

  def test_secrets_and_environment_values_are_left_out(self):
    secret = "s3cr3t-value-0123456789"
    plain = "plain-env-value-424242"
    message = (
        f"auth failed with {secret}; header Authorization: Bearer abcdef123456;"
        " flag --api_key=hunter2hunter2"
    )
    with mock.patch.dict(
        os.environ, {"MY_SERVICE_TOKEN": secret, "SOME_SETTING": plain}
    ):
      path = failure_record.write_task_failure(
          self.out, task="t", phase="auth", error=RuntimeError(message)
      )
    with open(path, encoding="utf-8") as f:
      text = f.read()

    self.assertNotIn(secret, text)
    self.assertNotIn("abcdef123456", text)
    self.assertNotIn("hunter2hunter2", text)
    self.assertNotIn(plain, text)
    self.assertIn("<redacted>", _read(path)["message"])

  def test_long_message_and_traceback_are_cut(self):
    error = _caught(_recurse, 60)
    error.args = ("x" * 10000,)
    path = failure_record.write_task_failure(
        self.out, task="t", phase="run", error=error
    )

    exception = _read(path)["exceptions"][0]
    self.assertLess(len(exception["message"]), 2100)
    self.assertGreater(exception["frames_omitted"], 0)
    self.assertLen(exception["frames"], 24)

  def test_exception_with_broken_str_is_recorded(self):
    path = failure_record.write_task_failure(
        self.out, task="t", phase="run", error=_BrokenStrError()
    )

    self.assertEqual(_read(path)["message"], "<str() of the exception failed>")

  def test_output_dir_is_created(self):
    out = os.path.join(self.out, "a", "b")

    path = failure_record.write_task_failure(
        out, task="t", phase="run", error="x"
    )

    self.assertTrue(os.path.isfile(path))

  def test_write_failure_returns_empty_and_logs(self):
    not_a_dir = self.create_tempfile().full_path

    with self.assertLogs(failure_record.logger, "WARNING"):
      path = failure_record.write_task_failure(
          not_a_dir, task="t", phase="run", error="x"
      )

    self.assertEqual(path, "")

  def test_symlink_at_record_path_is_replaced_not_followed(self):
    outside = self.create_tempfile(content="keep me").full_path
    os.symlink(outside, os.path.join(self.out, "failure.json"))

    path = failure_record.write_task_failure(
        self.out, task="t", phase="run", error="x"
    )

    self.assertFalse(os.path.islink(path))
    with open(outside, encoding="utf-8") as f:
      self.assertEqual(f.read(), "keep me")
    self.assertEqual(os.listdir(self.out), ["failure.json"])


class WriteRunRecordTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.out = self.create_tempdir().full_path

  def test_record_holds_the_run_and_its_tasks(self):
    tasks = [
        {"task": "a", "status": "succeeded"},
        {"task": "b", "status": "failed", "failure": "/out/b/failure.json"},
    ]

    path = failure_record.write_run_record(
        self.out,
        status="failed",
        tasks=tasks,
        started=1000.0,
        finished=1012.5,
        argv=["xloop", "run", "--token=abcdefgh12345", "item.textproto"],
    )

    self.assertEqual(path, os.path.join(self.out, "xloop_run.json"))
    record = _read(path)
    self.assertEqual(record["status"], "failed")
    self.assertEqual(record["tasks"], tasks)
    self.assertEqual(record["num_tasks"], 2)
    self.assertEqual(record["num_failed_tasks"], 1)
    self.assertEqual(record["duration_sec"], 12.5)
    self.assertEqual(record["started_utc"], "1970-01-01T00:16:40+00:00")
    self.assertEqual(record["engine_version"], failure_record.ENGINE_VERSION)
    self.assertEqual(
        record["argv"],
        ["xloop", "run", "--token=<redacted>", "item.textproto"],
    )
    self.assertEqual(os.listdir(self.out), ["xloop_run.json"])

  def test_values_that_are_not_json_are_written_as_text(self):
    path = failure_record.write_run_record(
        self.out,
        status="succeeded",
        tasks=[{"task": "a", "extra": {1, 2}, "obj": object}],
        started=0.0,
        finished=1.0,
    )

    task = _read(path)["tasks"][0]
    self.assertEqual(task["task"], "a")
    self.assertIsInstance(task["obj"], str)

  def test_write_failure_returns_empty_and_logs(self):
    not_a_dir = self.create_tempfile().full_path

    with self.assertLogs(failure_record.logger, "WARNING"):
      path = failure_record.write_run_record(
          not_a_dir, status="failed", tasks=[], started=0.0, finished=1.0
      )

    self.assertEqual(path, "")

  def test_a_symlinked_output_dir_is_not_followed(self):
    outside = self.create_tempdir().full_path
    link = os.path.join(self.out, "link")
    os.symlink(outside, link)

    with self.assertLogs(failure_record.logger, "WARNING"):
      path = failure_record.write_run_record(
          link, status="failed", tasks=[], started=0.0, finished=1.0
      )

    self.assertEqual(path, "")
    self.assertEmpty(os.listdir(outside))

  def test_values_under_secret_named_keys_are_redacted(self):
    tasks = [{
        "task": "a",
        "api_key": "k1",
        "env": {"PLAIN": "p", "MY_TOKEN": "short"},
        "steps": [{"name": "s", "auth": {"user": "u", "pass": "x"}}],
    }]

    path = failure_record.write_run_record(
        self.out, status="failed", tasks=tasks, started=0.0, finished=1.0
    )

    task = _read(path)["tasks"][0]
    self.assertEqual(task["task"], "a")
    self.assertEqual(task["api_key"], "<redacted>")
    self.assertEqual(task["env"], {"PLAIN": "p", "MY_TOKEN": "<redacted>"})
    self.assertEqual(task["steps"], [{"name": "s", "auth": "<redacted>"}])


class HelpersTest(absltest.TestCase):

  def test_signal_to_name(self):
    self.assertEqual(failure_record.signal_to_name(9), "SIGKILL")
    self.assertEqual(failure_record.signal_to_name(999), "signal 999")

  def test_redact_keeps_ordinary_text(self):
    text = "shape mismatch: (8, 128) vs (8, 256) at key=value"

    self.assertEqual(failure_record.redact(text, environ={}), text)


class RedactTest(absltest.TestCase):

  def test_a_secret_inside_a_longer_secret_is_fully_redacted(self):
    environ = {"A_TOKEN": "abcdefgh", "B_TOKEN": "abcdefgh12345678"}

    text = failure_record.redact("value abcdefgh12345678 end", environ)

    self.assertEqual(text, "value <redacted> end")

  def test_secret_values_are_longest_first_and_skip_short_values(self):
    environ = {
        "A_TOKEN": "abcdefgh",
        "DB_PASSWORD": "abcdefgh12345678",
        "SHORT_SECRET": "abc",
        "PLAIN": "abcdefgh123456789",
    }

    self.assertEqual(
        failure_record.secret_values(environ),
        ("abcdefgh12345678", "abcdefgh"),
    )
    self.assertEqual(
        failure_record.secret_values(environ, min_chars=3),
        ("abcdefgh12345678", "abcdefgh", "abc"),
    )

  def test_is_secret_name(self):
    for name in (
        "XLOOP_MULTIHOST_TOKEN",
        "db_password",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "SSH_KEY",
        "HTTP_AUTH",
        "client_secret",
    ):
      with self.subTest(name=name):
        self.assertTrue(failure_record.is_secret_name(name))
    self.assertFalse(failure_record.is_secret_name("TPU_VISIBLE_CHIPS"))

  def test_basic_authorization_is_redacted(self):
    text = failure_record.redact(
        "header Authorization: Basic dXNlcjpwYXNzd29yZA== sent", environ={}
    )

    self.assertEqual(text, "header Authorization: Basic <redacted> sent")

  def test_url_credentials_are_redacted_and_the_host_stays(self):
    text = failure_record.redact(
        "GET https://alice:hunter2@example.com/path failed;"
        " see https://example.com/doc",
        environ={},
    )

    self.assertEqual(
        text,
        "GET https://<redacted>@example.com/path failed;"
        " see https://example.com/doc",
    )

  def test_basic_authorization_in_a_dict_repr_or_json_is_redacted(self):
    for text, expected in (
        (
            "headers={'Authorization': 'Basic dXNlcjpwYXNz'}",
            "headers={'Authorization': 'Basic <redacted>'}",
        ),
        (
            '{"authorization": "Basic dXNlcjpwYXNz"}',
            '{"authorization": "Basic <redacted>"}',
        ),
    ):
      with self.subTest(text=text):
        self.assertEqual(failure_record.redact(text, environ={}), expected)

  def test_overlapping_secrets_leave_no_part_of_either(self):
    environ = {"A_TOKEN": "abcdefgh1234", "B_TOKEN": "1234wxyz5678"}

    text = failure_record.redact("x abcdefgh1234wxyz5678 y", environ)

    self.assertEqual(text, "x <redacted> y")

  def test_quoted_secret_keys_in_text_are_redacted(self):
    for text, expected in (
        (
            "config={'password': 'hunter2', 'user': 'bob'}",
            "config={'password': '<redacted>', 'user': 'bob'}",
        ),
        (
            '{"api_key": "abc123", "region": "us"}',
            '{"api_key": "<redacted>", "region": "us"}',
        ),
    ):
      with self.subTest(text=text):
        self.assertEqual(failure_record.redact(text, environ={}), expected)

  def test_an_empty_secret_value_redacts_nothing(self):
    self.assertEqual(
        failure_record.redact_value("plain text", {"E_TOKEN": ""}, min_chars=0),
        "plain text",
    )

  def test_redact_value_walks_nested_values_with_one_rule(self):
    environ = {"MY_TOKEN": "abcd1234"}
    value = {
        "msg": "used abcd1234 with Authorization: Bearer xyz.987",
        1: ["https://u:p@host/x", ("--api_key=hunter2",)],
        "nested": {"db_password": "short", "n": 3, "ok": None},
    }

    self.assertEqual(
        failure_record.redact_value(value, environ, min_chars=4),
        {
            "msg": "used <redacted> with Authorization: Bearer <redacted>",
            "1": ["https://<redacted>@host/x", ["--api_key=<redacted>"]],
            "nested": {"db_password": "<redacted>", "n": 3, "ok": None},
        },
    )
    # The default minimum keeps 8-char values only.
    self.assertEqual(
        failure_record.redact_value("abcd1234 abc", {"T_TOKEN": "abc"}),
        "abcd1234 abc",
    )

  def test_long_adversarial_text_is_redacted_in_linear_time(self):
    text = "".join((
        "a." * 20000,
        "token" * 8000,
        "token_x" * 6000,
        "a://" + "x" * 40000,
        "a=" * 20000,
        "x:" * 20000,
        "'token': '" * 4000,
        "a'" * 20000,
    ))
    self.assertGreater(len(text), 280000)
    # In a child process, so that a slow regular expression ends the test
    # instead of hanging it.
    receiver, sender = multiprocessing.get_context("fork").Pipe(duplex=False)

    def _time_redact():
      start = time.monotonic()
      failure_record.redact(text, environ={})
      sender.send(time.monotonic() - start)

    child = multiprocessing.get_context("fork").Process(target=_time_redact)
    child.start()
    child.join(10.0)
    if child.is_alive():
      child.kill()
      child.join()
      self.fail("redact did not finish in 10 s")

    self.assertLess(receiver.recv(), 1.0)


if __name__ == "__main__":
  absltest.main()
