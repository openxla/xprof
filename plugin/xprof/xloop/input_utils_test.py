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
"""Unit tests for XLoopItem loading, saving, and wire compatibility."""

import json
import os
import threading
import types
from unittest import mock

from absl.testing import absltest
from google.protobuf import json_format

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import input_utils


def _item(name: str = "matmul") -> xloop_item_pb2.XLoopItem:
  item = xloop_item_pb2.XLoopItem(
      id="item-1",
      name=name,
      kernel_type=xloop_item_pb2.KernelType.JAX,
      reference_code="def get_model_identifier(): return lambda x: x",
      custom_code="def get_model_identifier(): return lambda x: x + 0",
  )
  config = item.input_generation_configs["default"]
  config.name = "default"
  config.input_generation_code = "def get_input_generator(): ..."
  config.atol = 1e-4
  return item


class RoleHelpersTest(absltest.TestCase):

  def test_code_for_role_returns_source(self):
    item = _item()
    self.assertEqual(
        input_utils.code_for_role(item, "reference"), item.reference_code
    )
    self.assertEqual(
        input_utils.code_for_role(item, "custom"), item.custom_code
    )

  def test_code_for_role_returns_empty_for_absent_role(self):
    self.assertEmpty(input_utils.code_for_role(_item(), "optimized"))

  def test_code_for_role_rejects_unknown_role(self):
    with self.assertRaises(KeyError):
      input_utils.code_for_role(_item(), "baseline")

  def test_present_roles_reports_only_populated_roles(self):
    self.assertEqual(
        input_utils.present_roles(_item()), ("reference", "custom")
    )

  def test_present_roles_preserves_canonical_order(self):
    item = xloop_item_pb2.XLoopItem(optimized_code="o", reference_code="r")
    self.assertEqual(
        input_utils.present_roles(item), ("reference", "optimized")
    )

  def test_auxiliary_modules_for_role(self):
    item = _item()
    item.custom_auxiliary_modules.modules["pkg.helper"] = "X = 1"
    self.assertEqual(
        input_utils.auxiliary_modules_for_role(item, "custom"),
        {"pkg.helper": "X = 1"},
    )
    self.assertEmpty(input_utils.auxiliary_modules_for_role(item, "reference"))

  def test_role_result_returns_only_a_set_result(self):
    result = xloop_item_pb2.ExecutionResult()
    result.custom_role_result.timing_source = (
        xloop_item_pb2.RoleResult.TIMING_SOURCE_TRACE
    )

    self.assertIs(
        input_utils.role_result(result, input_utils.CUSTOM_ROLE),
        result.custom_role_result,
    )
    self.assertIsNone(
        input_utils.role_result(result, input_utils.REFERENCE_ROLE)
    )
    with self.assertRaises(KeyError):
      input_utils.role_result(result, "baseline")


class ToleranceTest(absltest.TestCase):

  def test_set_tolerance_is_returned(self):
    config = xloop_item_pb2.InputGenerationConfig(atol=1e-4)
    atol, rtol = input_utils.tolerances(config)
    self.assertIsNotNone(atol)
    assert atol is not None  # Narrowing for the type checker.
    self.assertAlmostEqual(atol, 1e-4)
    self.assertIsNone(rtol)

  def test_explicit_zero_is_distinguished_from_unset(self):
    # Presence matters: an explicit 0.0 means "require exactness", whereas
    # unset means "defer to the input module".
    config = xloop_item_pb2.InputGenerationConfig(atol=0.0)
    atol, _ = input_utils.tolerances(config)
    self.assertEqual(atol, 0.0)
    self.assertIsNotNone(atol)

  def test_the_default_tolerances_are_1e_5(self):
    self.assertEqual(
        (input_utils.DEFAULT_ATOL, input_utils.DEFAULT_RTOL), (1e-5, 1e-5)
    )

  def test_unset_tolerances_are_none(self):
    atol, rtol = input_utils.tolerances(xloop_item_pb2.InputGenerationConfig())
    self.assertIsNone(atol)
    self.assertIsNone(rtol)


class RoundTripTest(absltest.TestCase):

  def _round_trip(self, filename: str) -> list[xloop_item_pb2.XLoopItem]:
    path = os.path.join(self.create_tempdir().full_path, filename)
    original = [_item("a"), _item("b")]
    input_utils.save_output_items(original, path)
    loaded = input_utils.load_input_items(path)
    self.assertEqual(loaded, original)
    return loaded

  def test_json_round_trip(self):
    self._round_trip("items.json")

  def test_jsonl_round_trip(self):
    self._round_trip("items.jsonl")

  def test_textproto_round_trip(self):
    self._round_trip("items.txtpb")

  def test_binary_round_trip(self):
    self._round_trip("items.pb")

  def test_json_uses_snake_case_field_names(self):
    # Snake_case keeps hand-written JSON identical to the .proto source.
    text = input_utils.to_json(_item())
    self.assertIn('"reference_code"', text)
    self.assertNotIn('"referenceCode"', text)

  def test_json_accepts_lower_camel_case(self):
    path = os.path.join(self.create_tempdir().full_path, "item.json")
    with open(path, "wt") as f:
      f.write('{"name": "m", "referenceCode": "code"}')
    (loaded,) = input_utils.load_input_items(path)
    self.assertEqual(loaded.reference_code, "code")

  def test_bare_item_loads_without_batch_wrapper(self):
    path = os.path.join(self.create_tempdir().full_path, "item.json")
    with open(path, "wt") as f:
      f.write(input_utils.to_json(_item()))
    self.assertLen(input_utils.load_input_items(path), 1)

  def test_binary_single_item_is_not_read_as_a_batch(self):
    # XLoopItems.items and XLoopItem.id share field number 1. These id bytes
    # are also a valid item (field 2, "m"), so the item used to load as a
    # batch holding one item named "m".
    item = _item()
    item.id = "\x12\x01m"
    path = os.path.join(self.create_tempdir().full_path, "item.pb")
    with open(path, "wb") as f:
      f.write(item.SerializeToString())
    (loaded,) = input_utils.load_input_items(path)
    self.assertEqual(loaded, item)

  def test_binary_batch_of_one_item_loads_as_a_batch(self):
    path = os.path.join(self.create_tempdir().full_path, "items.pb")
    batch = xloop_item_pb2.XLoopItems(items=[_item()])
    with open(path, "wb") as f:
      f.write(batch.SerializeToString())
    self.assertEqual(input_utils.load_input_items(path), [_item()])

  def test_binary_accepts_bare_item(self):
    path = os.path.join(self.create_tempdir().full_path, "item.pb")
    with open(path, "wb") as f:
      f.write(_item().SerializeToString())
    (loaded,) = input_utils.load_input_items(path)
    self.assertEqual(loaded, _item())


class WireCompatibilityTest(absltest.TestCase):
  """XLoopItem wire layout and reserved field numbers are pinned."""

  def test_reserved_field_numbers_are_not_reused(self):
    fields_by_number = {
        f.number for f in xloop_item_pb2.XLoopItem.DESCRIPTOR.fields
    }
    self.assertEmpty(fields_by_number & {12, 13, 41})
    result_numbers = {
        f.number for f in xloop_item_pb2.ExecutionResult.DESCRIPTOR.fields
    }
    self.assertEmpty(result_numbers & {3, 4})
    environment_numbers = {
        f.number for f in xloop_item_pb2.ExecutionEnvironment.DESCRIPTOR.fields
    }
    self.assertNotIn(1, environment_numbers)

  def test_field_numbers_are_pinned(self):
    # Pinning these makes an accidental renumbering a test failure rather than
    # a silent cross-version data corruption.
    expected = {
        "id": 1,
        "name": 2,
        "kernel_type": 3,
        "reference_code": 4,
        "custom_code": 5,
        "split": 6,
        "model_server": 7,
        "optimized_code": 23,
        "task_specific_metadata": 26,
        "input_generation_configs": 27,
        "execution_report": 32,
        "execution_results": 33,
        "task_type": 36,
        "reference_auxiliary_modules": 42,
        "custom_auxiliary_modules": 43,
        "optimized_auxiliary_modules": 44,
        "execution_environments": 47,
        "input_options": 48,
        "torch_options": 49,
    }
    actual = {
        f.name: f.number for f in xloop_item_pb2.XLoopItem.DESCRIPTOR.fields
    }
    for name, number in expected.items():
      self.assertEqual(actual[name], number, name)

  def test_result_field_numbers_are_pinned(self):
    result_fields = {
        f.name: f.number
        for f in xloop_item_pb2.ExecutionResult.DESCRIPTOR.fields
    }
    self.assertEqual(result_fields["environment"], 12)
    self.assertEqual(result_fields["reference_role_result"], 26)
    self.assertEqual(result_fields["custom_role_result"], 27)
    self.assertEqual(result_fields["optimized_role_result"], 28)
    self.assertEqual(result_fields["leased_chips"], 29)
    self.assertEqual(result_fields["leased_device_paths"], 30)
    self.assertEmpty(set(result_fields.values()) & ({11} | set(range(13, 26))))
    report_fields = {
        f.name: f.number
        for f in xloop_item_pb2.ExecutionReport.DESCRIPTOR.fields
    }
    self.assertEqual(report_fields["speedup_noise_band"], 10)
    self.assertEqual(report_fields["verdict"], 18)
    self.assertEqual(report_fields["custom_outputs_min_sqnr_db"], 21)
    self.assertEmpty(set(report_fields.values()) & {11, 15, 17})
    sample_fields = {
        f.name: f.number
        for f in xloop_item_pb2.SampleExecutionResult.DESCRIPTOR.fields
    }
    self.assertEqual(sample_fields["reference_execution_time"], 1)
    self.assertEqual(sample_fields["reference_device_execution_times"], 12)

  def test_unknown_fields_survive_parsing(self):
    item = _item()
    raw = bytearray(item.SerializeToString())
    # Append field 41 (a reserved field), varint wire type.
    raw.extend(b"\xc8\x02\x04")
    parsed = xloop_item_pb2.XLoopItem()
    parsed.ParseFromString(bytes(raw))
    self.assertEqual(parsed.name, item.name)
    self.assertEqual(parsed.reference_code, item.reference_code)
    self.assertEqual(parsed.SerializeToString(), bytes(raw))


class OlderNamesTest(absltest.TestCase):
  """Inputs written with older names still load, with a warning."""

  def _load_json(self, raw: dict[str, object]) -> xloop_item_pb2.XLoopItem:
    path = os.path.join(self.create_tempdir().full_path, "item.json")
    with open(path, "wt") as f:
      json.dump(raw, f)
    with self.assertLogs(level="WARNING") as logs:
      (loaded,) = input_utils.load_input_items(path)
    self.assertIn("older names", "\n".join(logs.output))
    return loaded

  def test_old_enum_value_names_load(self):
    loaded = self._load_json({
        "name": "m",
        "kernel_type": "KERNEL_TYPE_JAX",
        "execution_report": {"execution_status": "CODE_STATUS_BUSY"},
        "execution_results": {
            "a": {"execution_status": "CODE_STATUS_EXECUTE_SUCCESS"}
        },
    })
    self.assertEqual(loaded.kernel_type, xloop_item_pb2.KernelType.JAX)
    self.assertEqual(
        loaded.execution_report.execution_status,
        xloop_item_pb2.CodeStatus.BUSY,
    )
    self.assertEqual(
        loaded.execution_results["a"].execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
    )

  def test_unspecified_enum_values_map_to_unknown(self):
    loaded = self._load_json(
        {"name": "m", "kernel_type": "KERNEL_TYPE_UNSPECIFIED"}
    )
    self.assertEqual(loaded.kernel_type, xloop_item_pb2.KernelType.UNKNOWN_TYPE)

  def test_old_enum_names_in_code_are_left_alone(self):
    path = os.path.join(self.create_tempdir().full_path, "item.json")
    with open(path, "wt") as f:
      json.dump({"name": "m", "reference_code": "CODE_STATUS_BUSY = 1"}, f)
    (loaded,) = input_utils.load_input_items(path)
    self.assertEqual(loaded.reference_code, "CODE_STATUS_BUSY = 1")

  def test_seconds_fields_are_converted_to_microseconds(self):
    loaded = self._load_json({
        "name": "m",
        "execution_results": {
            "a": {
                "sample_execution_results": [{
                    "reference_execution_time_sec": 2.5e-6,
                    "customExecutionTimeSec": 1e-3,
                    "reference_trace_matched_execution_times_sec": {
                        "total_exec_time": 4e-6
                    },
                    "reference_device_execution_times_sec": {"1": 5e-6},
                }]
            }
        },
        "execution_report": {
            "reference_trace_matched_execution_times_sec": {
                "total_exec_time": 3e-6
            }
        },
    })
    sample = loaded.execution_results["a"].sample_execution_results[0]
    self.assertAlmostEqual(sample.reference_execution_time, 2.5, places=5)
    self.assertAlmostEqual(sample.custom_execution_time, 1000.0, places=3)
    self.assertAlmostEqual(
        sample.reference_trace_matched_execution_times["total_exec_time"],
        4.0,
        places=5,
    )
    self.assertAlmostEqual(
        sample.reference_device_execution_times["1"], 5.0, places=5
    )
    self.assertAlmostEqual(
        loaded.execution_report.reference_trace_matched_execution_times[
            "total_exec_time"
        ],
        3.0,
        places=5,
    )

  def test_old_enum_value_names_load_from_text(self):
    path = os.path.join(self.create_tempdir().full_path, "items.txtpb")
    with open(path, "wt") as f:
      f.write(
          'items { name: "m" kernel_type: KERNEL_TYPE_TORCH '
          "execution_report { execution_status: CODE_STATUS_EXECUTE_ERROR } "
          "reference_code: \"x = 'CODE_STATUS_BUSY'\" }"
      )
    with self.assertLogs(level="WARNING"):
      (loaded,) = input_utils.load_input_items(path)
    self.assertEqual(loaded.kernel_type, xloop_item_pb2.KernelType.TORCH)
    self.assertEqual(
        loaded.execution_report.execution_status,
        xloop_item_pb2.CodeStatus.EXECUTE_ERROR,
    )
    self.assertEqual(loaded.reference_code, "x = 'CODE_STATUS_BUSY'")

  def test_current_names_load_without_a_warning(self):
    path = os.path.join(self.create_tempdir().full_path, "item.json")
    with open(path, "wt") as f:
      f.write(input_utils.to_json(_item()))
    with self.assertNoLogs(level="WARNING"):
      (loaded,) = input_utils.load_input_items(path)
    self.assertEqual(loaded, _item())

  def test_json_output_uses_current_enum_names(self):
    text = input_utils.to_json(_item())
    self.assertIn('"kernel_type": "JAX"', text)


class ErrorTest(absltest.TestCase):

  def test_missing_file_raises(self):
    with self.assertRaisesRegex(input_utils.InputError, "no such input file"):
      input_utils.load_input_items("/nonexistent/items.json")

  def test_malformed_json_raises(self):
    path = os.path.join(self.create_tempdir().full_path, "items.json")
    with open(path, "wt") as f:
      f.write("{not json")
    with self.assertRaises(input_utils.InputError):
      input_utils.load_input_items(path)

  def test_unknown_json_field_raises(self):
    path = os.path.join(self.create_tempdir().full_path, "items.json")
    with open(path, "wt") as f:
      f.write('{"name": "m", "no_such_field": 1}')
    with self.assertRaises(input_utils.InputError):
      input_utils.load_input_items(path)

  def test_malformed_wire_proto_raises(self):
    path = os.path.join(self.create_tempdir().full_path, "item.pb")
    with open(path, "wb") as f:
      # Field 1 claims 127 bytes, but the file ends after one.
      f.write(b"\x0a\x7fx")
    with self.assertRaisesRegex(input_utils.InputError, "wire proto"):
      input_utils.load_input_items(path)

  def test_jsonl_error_reports_line_number(self):
    path = os.path.join(self.create_tempdir().full_path, "items.jsonl")
    with open(path, "wt") as f:
      f.write(input_utils.to_json(_item(), indent=None) + "\n")
      f.write("{oops\n")
    with self.assertRaisesRegex(input_utils.InputError, r":2:"):
      input_utils.load_input_items(path)

  def test_jsonl_skips_blank_lines(self):
    path = os.path.join(self.create_tempdir().full_path, "items.jsonl")
    with open(path, "wt") as f:
      f.write("\n")
      f.write(input_utils.to_json(_item(), indent=None) + "\n")
      f.write("\n")
    self.assertLen(input_utils.load_input_items(path), 1)

  def test_record_files_are_rejected(self):
    path = os.path.join(self.create_tempdir().full_path, "items.recordio")
    with open(path, "wb") as f:
      f.write(_item().SerializeToString())
    with self.assertRaisesRegex(input_utils.InputError, "record files"):
      input_utils.load_input_items(path)
    with self.assertRaisesRegex(input_utils.InputError, "record files"):
      input_utils.save_output_items([_item()], path)

  def test_unsupported_output_extension_raises(self):
    path = os.path.join(self.create_tempdir().full_path, "items.yaml")
    with self.assertRaisesRegex(input_utils.InputError, "unsupported output"):
      input_utils.save_output_items([_item()], path)

  def test_save_creates_parent_directories(self):
    path = os.path.join(
        self.create_tempdir().full_path, "nested", "deeper", "items.json"
    )
    input_utils.save_output_items([_item()], path)
    self.assertTrue(os.path.exists(path))


class LoaderFixesTest(absltest.TestCase):

  def _path(self, name: str) -> str:
    return os.path.join(self.create_tempdir().full_path, name)

  def test_an_item_with_only_a_printable_id_is_not_a_batch(self):
    path = self._path("item.pb")
    item = xloop_item_pb2.XLoopItem(id="item_0001")
    with open(path, "wb") as f:
      f.write(item.SerializeToString())
    self.assertEqual(input_utils.load_input_items(path), [item])

  def test_an_empty_batch_round_trips(self):
    for name in ("items.pb", "items.json", "items.txtpb", "items.jsonl"):
      with self.subTest(name=name):
        path = self._path(name)
        input_utils.save_output_items([], path)
        self.assertEqual(input_utils.load_input_items(path), [])

  def test_a_symlink_in_place_of_the_output_is_refused(self):
    directory = self.create_tempdir().full_path
    other = os.path.join(directory, "other.txt")
    with open(other, "wt", encoding="utf-8") as f:
      f.write("keep")
    for name in ("items.pb", "items.json"):
      with self.subTest(name=name):
        path = os.path.join(directory, name)
        os.symlink(other, path)
        with self.assertRaises(OSError):
          input_utils.save_output_items([_item()], path)
    with open(other, encoding="utf-8") as f:
      self.assertEqual(f.read(), "keep")

  def test_an_unknown_top_level_field_of_a_batch_is_named(self):
    path = self._path("items.json")
    with open(path, "wt", encoding="utf-8") as f:
      json.dump({"items": [], "extra": 1}, f)
    with self.assertRaisesRegex(input_utils.InputError, "extra"):
      input_utils.load_input_items(path)

  def test_user_maps_are_not_rewritten(self):
    path = self._path("item.json")
    with open(path, "wt", encoding="utf-8") as f:
      json.dump(
          {
              "name": "m",
              "task_specific_metadata": {
                  "t": {"metadata": {"start_execution_time_sec": "5"}}
              },
              "critique_report": {"kernel_type": "KERNEL_TYPE_JAX"},
          },
          f,
      )
    (loaded,) = input_utils.load_input_items(path)
    self.assertEqual(
        dict(loaded.task_specific_metadata["t"].metadata),
        {"start_execution_time_sec": "5"},
    )
    self.assertEqual(
        dict(loaded.critique_report), {"kernel_type": "KERNEL_TYPE_JAX"}
    )

  def test_seconds_given_as_strings_are_converted(self):
    path = self._path("item.json")
    with open(path, "wt", encoding="utf-8") as f:
      json.dump(
          {
              "execution_results": {
                  "a": {
                      "sample_execution_results": [
                          {"reference_execution_time_sec": "2.5e-6"}
                      ]
                  }
              }
          },
          f,
      )
    with self.assertLogs(level="WARNING"):
      (loaded,) = input_utils.load_input_items(path)
    sample = loaded.execution_results["a"].sample_execution_results[0]
    self.assertAlmostEqual(sample.reference_execution_time, 2.5, places=5)

  def test_older_names_in_quoted_text_are_left_alone(self):
    path = self._path("item.txtpb")
    code = "kernel_type: KERNEL_TYPE_JAX"
    item = xloop_item_pb2.XLoopItem(name="m", reference_code=code)
    with open(path, "wt", encoding="utf-8") as f:
      f.write(str(item))
    (loaded,) = input_utils.load_input_items(path)
    self.assertEqual(loaded.reference_code, code)

  def test_an_unclosed_bracket_at_the_end_fails_the_load(self):
    for text in ('name: "a" [ext', 'name: "a" tags: ["x"'):
      with self.subTest(text=text):
        path = self._path("item.txtpb")
        with open(path, "wt", encoding="utf-8") as f:
          f.write(text)
        outcome = []

        def load(load_path: str, errors: list[Exception]) -> None:
          try:
            input_utils.load_input_items(load_path)
          except input_utils.InputError as e:
            errors.append(e)

        # A daemon thread, so that a load that never ends cannot hang the
        # test process.
        thread = threading.Thread(
            target=load, args=(path, outcome), daemon=True
        )
        thread.start()
        thread.join(timeout=30)
        self.assertFalse(thread.is_alive(), "the load did not end")
        self.assertLen(outcome, 1)

  def test_a_batch_text_error_is_reported_for_the_batch(self):
    path = self._path("items.txtpb")
    with open(path, "wt", encoding="utf-8") as f:
      f.write('items { name: "a" } items { unknown_field: "b" }')
    with self.assertRaisesRegex(
        input_utils.InputError,
        r"XLoopItems text proto.*XLoopItem\.unknown_field",
    ):
      input_utils.load_input_items(path)

  def test_internal_only_fields_are_dropped_with_a_warning(self):
    path = self._path("item.json")
    with open(path, "wt", encoding="utf-8") as f:
      json.dump(
          {
              "name": "m",
              "base_changelist_number": "1036000000",
              "executeCodeRequest": {"code": "x"},
              "execution_environments": [
                  {"tpu_compilation_environment": {"flag": True}}
              ],
          },
          f,
      )
    with self.assertLogs(level="WARNING") as logs:
      (loaded,) = input_utils.load_input_items(path)
    self.assertEqual(loaded.name, "m")
    self.assertLen(loaded.execution_environments, 1)
    output = "\n".join(logs.output)
    for name in (
        "base_changelist_number",
        "executeCodeRequest",
        "tpu_compilation_environment",
    ):
      self.assertIn(name, output)

  def test_internal_only_text_fields_are_dropped_with_a_warning(self):
    path = self._path("item.txtpb")
    with open(path, "wt", encoding="utf-8") as f:
      f.write(
          'name: "m"\n'
          "base_changelist_number: 1036000000\n"
          'execute_code_request { code: "x" nested { a: [1, 2] } }\n'
          "execution_environments { tpu_compilation_environment { f: 1 } "
          'xla_flags: "--a" }\n'
      )
    with self.assertLogs(level="WARNING") as logs:
      (loaded,) = input_utils.load_input_items(path)
    self.assertEqual(list(loaded.execution_environments[0].xla_flags), ["--a"])
    self.assertIn("XLoopItem.base_changelist_number", "\n".join(logs.output))

  def test_an_unknown_text_field_is_not_dropped(self):
    path = self._path("item.txtpb")
    with open(path, "wt", encoding="utf-8") as f:
      f.write('name: "m" base_changelist_number: 1 typo_field: 2')
    with self.assertRaisesRegex(input_utils.InputError, "typo_field"):
      input_utils.load_input_items(path)

  def test_save_checks_the_extension_before_creating_directories(self):
    parent = self._path("new_dir")
    with self.assertRaises(input_utils.InputError):
      input_utils.save_output_items([_item()], os.path.join(parent, "x.yaml"))
    self.assertFalse(os.path.exists(parent))

  def test_sharded_and_compressed_files_are_rejected(self):
    for name, message in (
        ("items.recordio-00000-of-00004", "record files"),
        ("items.tfrecord.gz", "record files"),
        ("items.riegeli@4", "record files"),
        ("items.json.gz", "compressed"),
    ):
      with self.subTest(name=name):
        path = self._path(name)
        with open(path, "wb") as f:
          f.write(b"x")
        with self.assertRaisesRegex(input_utils.InputError, message):
          input_utils.load_input_items(path)

  def test_json_is_written_on_an_old_protobuf(self):
    # protobuf 3.19 has no `always_print_fields_with_no_presence` keyword.
    real = json_format.MessageToJson

    def old_message_to_json(
        message,
        including_default_value_fields=False,
        preserving_proto_field_name=False,
        indent=2,
        sort_keys=False,
        use_integers_for_enums=False,
        descriptor_pool=None,
        float_precision=None,
        ensure_ascii=True,
    ):
      del including_default_value_fields, sort_keys, use_integers_for_enums
      del descriptor_pool, float_precision, ensure_ascii
      return real(
          message,
          preserving_proto_field_name=preserving_proto_field_name,
          indent=indent,
      )

    with mock.patch.object(
        json_format,
        "MessageToJson",
        autospec=True,
        side_effect=old_message_to_json,
    ):
      text = input_utils.to_json(_item())
    self.assertIn('"reference_code"', text)

  def test_explicit_zero_values_survive_json(self):
    item = _item()
    item.execution_report.custom_outputs_match_reference = False
    path = self._path("items.json")
    input_utils.save_output_items([item], path)
    (loaded,) = input_utils.load_input_items(path)
    self.assertTrue(
        loaded.execution_report.HasField("custom_outputs_match_reference")
    )


class IsRepeatedTest(absltest.TestCase):

  def test_repeated_fields_are_found_without_the_label_attribute(self):
    # Newer protobuf releases have no `FieldDescriptor.label`.
    self.assertTrue(
        input_utils.is_repeated(types.SimpleNamespace(is_repeated=True))
    )
    self.assertFalse(
        input_utils.is_repeated(types.SimpleNamespace(is_repeated=False))
    )

  def test_repeated_fields_are_found_with_only_the_label_attribute(self):
    # Older protobuf releases have no `is_repeated`.
    field = types.SimpleNamespace(label=3, LABEL_REPEATED=3)
    self.assertTrue(input_utils.is_repeated(field))
    field = types.SimpleNamespace(label=1, LABEL_REPEATED=3)
    self.assertFalse(input_utils.is_repeated(field))


class RoleImportRootsTest(absltest.TestCase):

  def _torch_item(self, **roots: str) -> xloop_item_pb2.XLoopItem:
    item = xloop_item_pb2.XLoopItem(kernel_type=xloop_item_pb2.TORCH)
    item.torch_options.role_import_roots.update(roots)
    return item

  def test_a_torch_item_gives_its_roots(self):
    item = self._torch_item(reference="/srv/tree", custom="/srv/candidate")

    self.assertEqual(
        input_utils.role_import_roots(item),
        {"reference": "/srv/tree", "custom": "/srv/candidate"},
    )

  def test_a_jax_item_has_no_roots(self):
    item = self._torch_item(reference="/srv/tree")
    item.kernel_type = xloop_item_pb2.JAX

    self.assertEmpty(input_utils.role_import_roots(item))

  def test_an_unknown_role_is_refused(self):
    with self.assertRaisesRegex(ValueError, "unknown role 'oracle'"):
      input_utils.role_import_roots(self._torch_item(oracle="/srv/tree"))

  def test_a_relative_root_is_refused(self):
    with self.assertRaisesRegex(ValueError, "must be an absolute path"):
      input_utils.role_import_roots(self._torch_item(reference="tree"))

  def test_the_new_fields_survive_json(self):
    item = self._torch_item(reference="/srv/tree")
    item.torch_options.weight_seed = 1234
    item.oracle_code = "def get_model_identifier():\n  return None\n"
    path = self.create_tempfile(
        "item.json", content=input_utils.to_json(item)
    ).full_path

    [loaded] = input_utils.load_input_items(path)

    self.assertEqual(loaded, item)


class MeshDeviceCountTest(absltest.TestCase):

  def test_an_unset_axis_counts_as_one(self):
    mesh = xloop_item_pb2.MeshSpec()
    mesh.axes.add(name="unset")
    mesh.axes.add(name="x", size=2)
    mesh.axes.add(name="y", size=4)

    self.assertEqual(input_utils.mesh_device_count(mesh), 8)

  def test_no_mesh_is_one_device(self):
    self.assertEqual(input_utils.mesh_device_count(None), 1)
    self.assertEqual(
        input_utils.mesh_device_count(xloop_item_pb2.MeshSpec()), 1
    )


if __name__ == "__main__":
  absltest.main()
