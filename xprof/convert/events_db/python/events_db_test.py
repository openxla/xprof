# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for events_db Python bindings."""

from collections.abc import Callable, Sequence
import copy
import functools
import operator
import os

from absl.testing import absltest
from absl.testing import parameterized

from python.runfiles import runfiles

from xprof.convert.events_db.python import events_db

_TEST_DATA_PATH = (
    "org_xprof/xprof/convert/events_db/python/test_data/test.xplane.pb"
)
_HLO_OPS_TEST_DATA_PATH = (
    "org_xprof/xprof/convert/events_db/python/test_data/hlo_ops.xplane.pb"
)
_HLO_OPS_GPU_TEST_DATA_PATH = (
    "org_xprof/xprof/convert/events_db/python/test_data/hlo_ops_gpu.xplane.pb"
)
_PERF_COUNTERS_TEST_DATA_PATH = (
    "org_xprof/xprof/convert/events_db/python/test_data/"
    "perf_counters.xplane.pb"
)


class EventsDbSchemaAndRecordTest(parameterized.TestCase):

  def test_schema_initial_state(self):
    schema = events_db.Schema()
    self.assertEqual((len(schema), schema.size), (0, 0))

  def test_schema_register_duplicate_returns_same_index(self):
    schema = events_db.Schema()
    fn1 = schema.register_field_name("name")
    fn2 = schema.register_field_name("name")
    self.assertEqual((fn1, len(schema)), (fn2, 1))

  @parameterized.named_parameters(
      ("name", "name", "name"),
      ("duration", "duration_ns", "duration_ns"),
  )
  def test_schema_get_field_name(self, field_name, expected):
    schema = events_db.Schema()
    fn = schema.register_field_name(field_name)
    self.assertEqual(schema.get_field_name(fn), expected)

  def test_schema_get_field_name_invalid(self):
    schema = events_db.Schema()
    self.assertIsNone(schema.get_field_name(events_db.FieldIndex()))

  @parameterized.named_parameters(
      ("existing", "name", True),
      ("missing", "missing", False),
  )
  def test_schema_lookup_field_index(self, lookup_name, should_exist):
    schema = events_db.Schema()
    registered = schema.register_field_name("name")
    result = schema.lookup_field_index(lookup_name)
    if should_exist:
      self.assertEqual(result, registered)
    else:
      self.assertIsNone(result)

  def test_schema_max_field_count(self):
    schema = events_db.Schema(max_field_count=2)
    f1 = schema.register_field_name("f1")
    f2 = schema.register_field_name("f2")
    f3 = schema.register_field_name("f3")
    self.assertEqual(
        (schema.max_field_count, f1.is_valid(), f2.is_valid(), f3.is_valid()),
        (2, True, True, False),
    )

  @parameterized.named_parameters(
      ("equal_self", operator.eq, True, True),
      ("equal_distinct", operator.eq, False, False),
      ("not_equal", operator.ne, False, True),
      ("less", operator.lt, False, True),
      ("less_equal", operator.le, False, True),
      ("greater", operator.gt, False, False),
      ("greater_equal", operator.ge, False, False),
  )
  def test_field_index_comparison(self, op, compare_self, expected):
    schema = events_db.Schema()
    f1 = schema.register_field_name("f1")
    f2 = schema.register_field_name("f2")
    other = f1 if compare_self else f2
    self.assertEqual(op(f1, other), expected)

  @parameterized.named_parameters(
      ("valid", True, "valid"),
      ("invalid", False, "invalid"),
  )
  def test_field_index_validity_and_repr(self, make_valid, expected_substr):
    schema = events_db.Schema()
    field = (
        schema.register_field_name("f")
        if make_valid
        else events_db.FieldIndex()
    )
    self.assertEqual(
        (field.is_valid(), expected_substr in repr(field)),
        (make_valid, True),
    )

  def test_field_index_usable_as_dict_key(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("name")
    test_dict = {fn: "name_val"}
    self.assertEqual(test_dict[fn], "name_val")

  def test_record_empty_initial_state(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("name")
    record = events_db.Record()
    self.assertEqual(
        (len(record), record.has_field(fn), fn in record, record.get(fn)),
        (0, False, False, None),
    )

  def test_record_get_default_value(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("name")
    record = events_db.Record()
    self.assertEqual(record.get(fn, default="fallback"), "fallback")

  def test_record_getitem_missing_field_raises_key_error(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("name")
    record = events_db.Record()
    with self.assertRaisesRegex(KeyError, "Field not found in Record"):
      _ = record[fn]

  def test_record_setitem_invalid_field_raises_value_error(self):
    record = events_db.Record()
    invalid_field = events_db.FieldIndex()
    with self.assertRaisesRegex(
        ValueError, "Cannot set field on invalid FieldIndex"
    ):
      record[invalid_field] = "value"

  @parameterized.named_parameters(
      ("bool", "is_kernel", True),
      ("str", "kernel_name", "matmul_kernel"),
      ("int", "duration_ns", 5000),
      ("float", "utilization", 0.85),
  )
  def test_record_scalar_roundtrip(self, field_name, value):
    schema = events_db.Schema()
    fn = schema.register_field_name(field_name)
    record = events_db.Record()
    record[fn] = value
    self.assertEqual(
        (record.has_field(fn), record.get(fn), record[fn]),
        (True, value, value),
    )

  def test_record_overwrite_field(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("device")
    record = events_db.Record()
    record[fn] = "/device:TPU:0"
    record[fn] = "/device:GPU:0"
    self.assertEqual(record[fn], "/device:GPU:0")

  def test_record_clear(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("name")
    record = events_db.Record()
    record[fn] = "kernel"
    record.clear()
    self.assertEqual((len(record), record.has_field(fn)), (0, False))

  @parameterized.named_parameters(
      ("string_tuple", ("tensor_x", "tensor_y"), ["tensor_x", "tensor_y"]),
      ("int_list", [10, 20, 30], [10, 20, 30]),
      ("range_sequence", range(4), [0, 1, 2, 3]),
  )
  def test_record_repeated_field_roundtrip(self, input_val, expected_list):
    schema = events_db.Schema()
    fn = schema.register_field_name("repeated_field")
    record = events_db.Record()
    record[fn] = input_val
    self.assertEqual(
        (isinstance(record[fn], Sequence), list(record[fn])),
        (True, expected_list),
    )

  @parameterized.named_parameters(
      ("equal_to_list", [10, 20, 30], True),
      ("equal_to_tuple", (10, 20, 30), True),
      ("equal_to_float_list", [10.0, 20.0, 30.0], True),
      ("unequal_float_list", [10.5, 20.0, 30.0], False),
      ("unequal_str_list", ["10", "20", "30"], False),
      ("unequal_other_type", "not_a_seq", False),
  )
  def test_sequence_equality(self, compare_target, should_equal):
    schema = events_db.Schema()
    fn = schema.register_field_name("counts")
    record = events_db.Record()
    record[fn] = [10, 20, 30]
    if should_equal:
      self.assertEqual(record[fn], compare_target)
    else:
      self.assertNotEqual(record[fn], compare_target)

  def test_cross_sequence_view_equality(self):
    schema = events_db.Schema()
    fn_counts = schema.register_field_name("counts")
    fn_ratios = schema.register_field_name("ratios")
    record = events_db.Record()
    record[fn_counts] = [10, 20, 30]
    record[fn_ratios] = [10.0, 20.0, 30.0]
    self.assertEqual(record[fn_counts], record[fn_ratios])

  def test_cross_sequence_view_inequality(self):
    schema = events_db.Schema()
    fn_counts = schema.register_field_name("counts")
    fn_tensors = schema.register_field_name("tensors")
    record = events_db.Record()
    record[fn_counts] = [10, 20, 30]
    record[fn_tensors] = ["tensor_x", "tensor_y", "tensor_z"]
    self.assertNotEqual(record[fn_counts], record[fn_tensors])

  def test_record_equality_same_fields(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("name")
    r1, r2 = events_db.Record(), events_db.Record()
    r1[fn] = "op_a"
    r2[fn] = "op_a"
    self.assertEqual(r1, r2)

  def test_record_equality_different_values(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("name")
    r1, r2 = events_db.Record(), events_db.Record()
    r1[fn] = "op_a"
    r2[fn] = "op_b"
    self.assertNotEqual(r1, r2)

  def test_sequence_views_are_abc_sequences(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    record.set_int32_sequence(fn, [1, 2, 3])
    seq = record[fn]
    self.assertIsInstance(seq, Sequence)
    self.assertEqual(list(seq), [1, 2, 3])

  def test_bytes_rejected_with_type_error(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("bytes_field")
    record = events_db.Record()
    with self.assertRaisesRegex(
        TypeError, "bytes is not a supported FieldValue; use str"
    ):
      record[fn] = b"abc"

  def test_unsupported_type_rejected_with_type_error(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("unsupported_field")
    record = events_db.Record()
    with self.assertRaisesRegex(
        TypeError, "Unsupported value type for FieldValue"
    ):
      record[fn] = object()

  @parameterized.named_parameters(
      ("schema", events_db.Schema, "mapping between string names and indices"),
      ("record", events_db.Record, "row-oriented record"),
      (
          "field_index",
          events_db.FieldIndex,
          "Opaque token representing a field",
      ),
      (
          "record_consumer_ref",
          events_db.RecordConsumerRef,
          "Wrapper and adapter for a record consumer",
      ),
  )
  def test_class_docstrings(self, cls, expected_phrase):
    self.assertIn(expected_phrase, cls.__doc__)

  def test_module_docstring_contains_record_consumer_lifecycle(self):
    self.assertIn("Record Consumer Semantics & Lifecycle", events_db.__doc__)

  @parameterized.named_parameters(
      ("bool", "set_bool", True, True),
      ("int32", "set_int32", -42, -42),
      ("uint32", "set_uint32", 100, 100),
      ("int64", "set_int64", -100000, -100000),
      ("uint64", "set_uint64", 18446744073709551615, 18446744073709551615),
      ("double", "set_double", 3.14159, 3.14159),
      ("string", "set_string", "test_str", "test_str"),
      ("int32_seq", "set_int32_sequence", [-1, 0, 1], [-1, 0, 1]),
      ("int32_seq_range", "set_int32_sequence", range(3), [0, 1, 2]),
      ("uint32_seq", "set_uint32_sequence", [10, 20], [10, 20]),
      ("int64_seq", "set_int64_sequence", [-100, 200], [-100, 200]),
      (
          "uint64_seq",
          "set_uint64_sequence",
          [1000, 18446744073709551615],
          [1000, 18446744073709551615],
      ),
      ("double_seq", "set_double_sequence", [0.1, 0.2], [0.1, 0.2]),
      ("string_seq", "set_string_sequence", ["a", "b"], ["a", "b"]),
  )
  def test_typed_setter_methods(self, method_name, input_val, expected_val):
    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    getattr(record, method_name)(fn, input_val)
    if isinstance(expected_val, float):
      self.assertAlmostEqual(record[fn], expected_val, places=5)
    elif isinstance(expected_val, list):
      self.assertEqual(list(record[fn]), expected_val)
    else:
      self.assertEqual(record[fn], expected_val)

  def test_typed_setter_overwrite_different_types(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()

    record.set_int32(fn, 123)
    self.assertEqual(record[fn], 123)

    record.set_string(fn, "hello")
    self.assertEqual(record[fn], "hello")

    record.set_int32_sequence(fn, [1, 2, 3])
    self.assertEqual(list(record[fn]), [1, 2, 3])

  @parameterized.named_parameters(
      ("set_bool", "set_bool", True),
      ("set_int32", "set_int32", 1),
      ("set_uint32", "set_uint32", 1),
      ("set_int64", "set_int64", 1),
      ("set_uint64", "set_uint64", 1),
      ("set_double", "set_double", 1.0),
      ("set_string", "set_string", "a"),
      ("set_int32_sequence", "set_int32_sequence", [1]),
      ("set_uint32_sequence", "set_uint32_sequence", [1]),
      ("set_int64_sequence", "set_int64_sequence", [1]),
      ("set_uint64_sequence", "set_uint64_sequence", [1]),
      ("set_double_sequence", "set_double_sequence", [1.0]),
      ("set_string_sequence", "set_string_sequence", ["a"]),
  )
  def test_typed_setter_invalid_field_raises_value_error(
      self, method_name, val
  ):
    record = events_db.Record()
    invalid_field = events_db.FieldIndex()
    with self.assertRaisesRegex(
        ValueError, "Cannot set field on invalid FieldIndex"
    ):
      getattr(record, method_name)(invalid_field, val)

  @parameterized.named_parameters(
      ("set_string", "set_string"),
      ("set_int32_sequence", "set_int32_sequence"),
      ("set_string_sequence", "set_string_sequence"),
  )
  def test_typed_setter_bytes_rejected_with_type_error(self, method_name):
    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    with self.assertRaisesRegex(
        TypeError, "bytes is not a supported FieldValue; use str"
    ):
      getattr(record, method_name)(fn, b"abc")

  @parameterized.named_parameters(
      ("set_int32_sequence", "set_int32_sequence", {1, 2}),
      ("set_uint32_sequence", "set_uint32_sequence", {1, 2}),
      ("set_int64_sequence", "set_int64_sequence", {1, 2}),
      ("set_uint64_sequence", "set_uint64_sequence", {1, 2}),
      ("set_double_sequence", "set_double_sequence", {1.0, 2.0}),
      ("set_string_sequence", "set_string_sequence", {"a", "b"}),
  )
  def test_typed_sequence_setter_rejects_set_with_type_error(
      self, method_name, val
  ):
    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    with self.assertRaisesRegex(TypeError, "Expected a sequence"):
      getattr(record, method_name)(fn, val)

  def test_typed_sequence_setter_rejects_string_with_type_error(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    with self.assertRaisesRegex(
        TypeError, "str is not a supported sequence; use list or tuple"
    ):
      record.set_string_sequence(fn, "hello")

  @parameterized.named_parameters(
      ("empty_int", "set_int32_sequence", [], "[]"),
      ("int_sequence", "set_int32_sequence", [1, 2], "[1, 2]"),
      ("string_sequence", "set_string_sequence", ["a", "b"], '["a", "b"]'),
  )
  def test_sequence_view_repr(self, setter, val, expected_repr):
    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    getattr(record, setter)(fn, val)
    self.assertEqual(repr(record[fn]), expected_repr)

  def test_sequence_view_direct_equality(self):
    schema = events_db.Schema()
    fn1 = schema.register_field_name("fn1")
    fn2 = schema.register_field_name("fn2")
    r1, r2 = events_db.Record(), events_db.Record()
    r1.set_int32_sequence(fn1, [1, 2, 3])
    r2.set_int32_sequence(fn2, [1, 2, 3])
    self.assertEqual(r1[fn1], r2[fn2])

    r2.set_int32_sequence(fn2, [1, 2, 4])
    self.assertNotEqual(r1[fn1], r2[fn2])

  def test_sequence_view_equality_exception_returns_false(self):
    class ErrorOnEq:

      def __eq__(self, other: object) -> bool:
        raise RuntimeError("comparison error")

    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    record.set_int32_sequence(fn, [1])
    self.assertNotEqual(record[fn], [ErrorOnEq()])

  def test_sequence_view_equality_keyboard_interrupt_propagates(self):
    class InterruptOnEq:

      def __eq__(self, other: object) -> bool:
        raise KeyboardInterrupt()

    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    record.set_int32_sequence(fn, [1])
    with self.assertRaises(KeyboardInterrupt):
      _ = record[fn] == [InterruptOnEq()]

  def test_sequence_view_slicing(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("seq")
    record = events_db.Record()
    record.set_int32_sequence(fn, [0, 1, 2, 3, 4, 5])
    seq = record[fn]

    with self.subTest(name="basic_slice"):
      sliced = seq[1:4]
      self.assertIs(type(sliced), type(seq))
      self.assertEqual(sliced, [1, 2, 3])

    with self.subTest(name="open_bounds_and_step"):
      self.assertEqual(seq[:3], [0, 1, 2])
      self.assertEqual(seq[3:], [3, 4, 5])
      self.assertEqual(seq[:], [0, 1, 2, 3, 4, 5])
      self.assertEqual(seq[::2], [0, 2, 4])

    with self.subTest(name="negative_indices_and_reversed_slice"):
      self.assertEqual(seq[-3:-1], [3, 4])
      self.assertEqual(seq[::-1], [5, 4, 3, 2, 1, 0])

    with self.subTest(name="empty_slice"):
      self.assertEqual(seq[4:2], [])
      self.assertEmpty(seq[4:2])

    with self.subTest(name="reassign_sliced_sequence"):
      fn2 = schema.register_field_name("seq2")
      record2 = events_db.Record()
      record2[fn2] = sliced
      self.assertEqual(record2[fn2], [1, 2, 3])

  def test_large_uint64_via_generic_setter(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    record[fn] = 18446744073709551615
    self.assertEqual(record[fn], 18446744073709551615)

  @parameterized.named_parameters(
      ("int32", "set_int32_sequence", [1, 2]),
      ("uint32", "set_uint32_sequence", [10, 20]),
      ("int64", "set_int64_sequence", [-100, 200]),
      ("uint64", "set_uint64_sequence", [1000, 2000]),
      ("double", "set_double_sequence", [1.5, 2.5]),
      ("string", "set_string_sequence", ["a", "b"]),
  )
  def test_assign_existing_sequence_view_to_record(self, setter, val):
    schema = events_db.Schema()
    fn1 = schema.register_field_name("fn1")
    fn2 = schema.register_field_name("fn2")
    r1, r2 = events_db.Record(), events_db.Record()
    getattr(r1, setter)(fn1, val)
    r2[fn2] = r1[fn1]
    if isinstance(val[0], float):
      for actual, expected in zip(r2[fn2], val):
        self.assertAlmostEqual(actual, expected)
    else:
      self.assertEqual(list(r2[fn2]), val)

  def test_record_set_method(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    record.set(fn, 123)
    self.assertEqual(record[fn], 123)

  def test_record_set_invalid_field_raises_value_error(self):
    record = events_db.Record()
    invalid_field = events_db.FieldIndex()
    with self.assertRaisesRegex(
        ValueError, "Cannot set field on invalid FieldIndex"
    ):
      record.set(invalid_field, 123)

  def test_set_string_non_string_raises_type_error(self):
    schema = events_db.Schema()
    fn = schema.register_field_name("field")
    record = events_db.Record()
    with self.assertRaisesRegex(TypeError, "Expected str"):
      record.set_string(fn, 123)


class StepControlTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("continue", events_db.StepControl.CONTINUE, "CONTINUE", 0),
      ("stop", events_db.StepControl.STOP, "STOP", 1),
  )
  def test_member_properties_and_lookup(
      self,
      member: events_db.StepControl,
      expected_name: str,
      expected_value: int,
  ):
    self.assertEqual(member.name, expected_name)
    self.assertEqual(member.value, expected_value)
    self.assertIs(events_db.StepControl[expected_name], member)
    self.assertIs(events_db.StepControl(expected_value), member)

  def test_members_are_distinct(self):
    self.assertNotEqual(
        events_db.StepControl.CONTINUE, events_db.StepControl.STOP
    )

  def test_usable_in_set(self):
    control_set = {events_db.StepControl.CONTINUE, events_db.StepControl.STOP}
    self.assertIn(events_db.StepControl.CONTINUE, control_set)
    self.assertIn(events_db.StepControl.STOP, control_set)


class ParseStatusTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("complete", events_db.ParseStatus.COMPLETE, "COMPLETE", 0),
      (
          "stopped_early",
          events_db.ParseStatus.STOPPED_EARLY,
          "STOPPED_EARLY",
          1,
      ),
  )
  def test_member_properties_and_lookup(
      self,
      member: events_db.ParseStatus,
      expected_name: str,
      expected_value: int,
  ):
    self.assertEqual(member.name, expected_name)
    self.assertEqual(member.value, expected_value)
    self.assertIs(events_db.ParseStatus[expected_name], member)
    self.assertIs(events_db.ParseStatus(expected_value), member)

  def test_members_are_distinct(self):
    self.assertNotEqual(
        events_db.ParseStatus.COMPLETE, events_db.ParseStatus.STOPPED_EARLY
    )

  def test_usable_in_dict(self):
    status_dict = {
        events_db.ParseStatus.COMPLETE: "complete",
        events_db.ParseStatus.STOPPED_EARLY: "stopped_early",
    }
    self.assertEqual(status_dict[events_db.ParseStatus.COMPLETE], "complete")
    self.assertEqual(
        status_dict[events_db.ParseStatus.STOPPED_EARLY], "stopped_early"
    )


class RecordConsumerRefTest(parameterized.TestCase):

  def test_construct_from_callable_function(self):
    def consumer(record: events_db.Record) -> events_db.StepControl:
      del record  # Unused.
      return events_db.StepControl.CONTINUE

    ref = events_db.RecordConsumerRef(consumer)
    record = events_db.Record()
    self.assertEqual(ref.consume(record), events_db.StepControl.CONTINUE)
    self.assertEqual(ref(record), events_db.StepControl.CONTINUE)

  def test_construct_from_lambda(self):
    ref = events_db.RecordConsumerRef(lambda r: events_db.StepControl.STOP)
    record = events_db.Record()
    self.assertEqual(ref(record), events_db.StepControl.STOP)

  def test_construct_from_consumer_method(self):
    class MethodConsumer:

      def __init__(self):
        self.call_count = 0

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del record  # Unused.
        self.call_count += 1
        return events_db.StepControl.CONTINUE

    consumer = MethodConsumer()
    ref = events_db.RecordConsumerRef(consumer)
    record = events_db.Record()
    self.assertEqual(ref(record), events_db.StepControl.CONTINUE)
    self.assertEqual(consumer.call_count, 1)

  def test_prioritizes_consume_over_call(self):
    class DualConsumer:

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del self, record  # Unused.
        return events_db.StepControl.CONTINUE

      def __call__(self, record: events_db.Record) -> events_db.StepControl:
        del self, record  # Unused.
        return events_db.StepControl.STOP

    ref = events_db.RecordConsumerRef(DualConsumer())
    record = events_db.Record()
    self.assertEqual(ref(record), events_db.StepControl.CONTINUE)

  @parameterized.named_parameters(
      ("return_none", lambda r: None, events_db.StepControl.CONTINUE),
      ("return_true", lambda r: True, events_db.StepControl.CONTINUE),
      ("return_false", lambda r: False, events_db.StepControl.STOP),
      (
          "return_continue",
          lambda r: events_db.StepControl.CONTINUE,
          events_db.StepControl.CONTINUE,
      ),
      (
          "return_stop",
          lambda r: events_db.StepControl.STOP,
          events_db.StepControl.STOP,
      ),
  )
  def test_consumer_return_values(self, callback, expected_control):
    ref = events_db.RecordConsumerRef(callback)
    record = events_db.Record()
    self.assertEqual(ref(record), expected_control)

  @parameterized.named_parameters(
      ("int", 42),
      ("string", "unexpected"),
      ("list", [1, 2, 3]),
  )
  def test_invalid_return_type_raises_type_error(self, return_value):
    ref = events_db.RecordConsumerRef(lambda r: return_value)
    record = events_db.Record()
    with self.assertRaisesRegex(
        TypeError, "Record consumer must return StepControl, bool, or None"
    ):
      ref(record)

  @parameterized.named_parameters(
      ("int", 123),
      ("none", None),
      ("string", "not_callable"),
      ("object_without_consume", object()),
  )
  def test_invalid_target_raises_type_error(self, target):
    with self.assertRaisesRegex(
        TypeError,
        "RecordConsumerRef target must be callable or provide a callable"
        " 'consume' method",
    ):
      events_db.RecordConsumerRef(target)

  def test_target_property(self):
    def my_fn(record: events_db.Record) -> None:
      del record  # Unused.

    ref = events_db.RecordConsumerRef(my_fn)
    self.assertIs(ref.target, my_fn)

  def test_repr(self):
    def custom_target(record: events_db.Record) -> None:
      del record  # Unused.

    ref = events_db.RecordConsumerRef(custom_target)
    self.assertIn("RecordConsumerRef(target=", repr(ref))
    self.assertIn("custom_target", repr(ref))

  def test_copy_constructor(self):
    ref1 = events_db.RecordConsumerRef(lambda r: events_db.StepControl.STOP)
    ref2 = events_db.RecordConsumerRef(ref1)
    self.assertIs(ref2.target, ref1.target)
    ref3 = copy.copy(ref1)
    self.assertIs(ref3.target, ref1.target)
    record = events_db.Record()
    self.assertEqual(ref2(record), events_db.StepControl.STOP)
    self.assertEqual(ref3(record), events_db.StepControl.STOP)

  def test_finalize_signature_inspection_failure_falls_back_to_taking_arg(self):
    class UninspectableFinalize:

      def __init__(self) -> None:
        self.called_with: events_db.ParseStatus | None = None

      @property
      def __signature__(self) -> None:
        raise ValueError("Cannot inspect signature")

      def __call__(self, arg: events_db.ParseStatus) -> None:
        self.called_with = arg

    class Target:

      def __init__(self, finalize_fn: UninspectableFinalize) -> None:
        self.finalize = finalize_fn

      def consume(self, record: events_db.Record) -> None:
        del self, record  # Unused.

    fin = UninspectableFinalize()
    ref = events_db.RecordConsumerRef(Target(fin))
    ref.finalize(events_db.ParseStatus.COMPLETE)
    self.assertEqual(fin.called_with, events_db.ParseStatus.COMPLETE)

  def test_unhandled_finalize_attribute_raises_type_error(self):
    class BadFinalize:

      def consume(self, record: events_db.Record) -> None:
        del self, record  # Unused.

      finalize = 123

    with self.assertRaisesRegex(
        TypeError, "'finalize' attribute must be callable"
    ):
      events_db.RecordConsumerRef(BadFinalize())

  def test_noop_finalize_when_target_has_no_finalize(self):
    ref = events_db.RecordConsumerRef(lambda r: events_db.StepControl.CONTINUE)
    ref.finalize()
    ref.finalize(events_db.ParseStatus.STOPPED_EARLY)

  @parameterized.named_parameters(
      ("default", None, events_db.ParseStatus.COMPLETE),
      (
          "complete",
          events_db.ParseStatus.COMPLETE,
          events_db.ParseStatus.COMPLETE,
      ),
      (
          "stopped_early",
          events_db.ParseStatus.STOPPED_EARLY,
          events_db.ParseStatus.STOPPED_EARLY,
      ),
  )
  def test_finalize_with_status_argument(self, pass_status, expected_received):
    class FinalizeConsumer:

      def __init__(self):
        self.received = None

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del self, record  # Unused.
        return events_db.StepControl.CONTINUE

      def finalize(self, status: events_db.ParseStatus) -> None:
        self.received = status

    consumer = FinalizeConsumer()
    ref = events_db.RecordConsumerRef(consumer)
    if pass_status is None:
      ref.finalize()
    else:
      ref.finalize(pass_status)
    self.assertEqual(consumer.received, expected_received)

  @parameterized.named_parameters(
      ("default", None),
      ("complete", events_db.ParseStatus.COMPLETE),
      ("stopped_early", events_db.ParseStatus.STOPPED_EARLY),
  )
  def test_parameterless_finalize(self, pass_status):
    class ParameterlessFinalizeConsumer:

      def __init__(self):
        self.finalize_calls = 0

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del self, record  # Unused.
        return events_db.StepControl.CONTINUE

      def finalize(self) -> None:
        self.finalize_calls += 1

    consumer = ParameterlessFinalizeConsumer()
    ref = events_db.RecordConsumerRef(consumer)
    if pass_status is None:
      ref.finalize()
    else:
      ref.finalize(pass_status)
    self.assertEqual(consumer.finalize_calls, 1)

  def test_consume_exception_propagates(self):
    def faulty_consumer(record: events_db.Record) -> None:
      del record  # Unused.
      raise ValueError("custom consume failure")

    ref = events_db.RecordConsumerRef(faulty_consumer)
    with self.assertRaisesRegex(ValueError, "custom consume failure"):
      ref(events_db.Record())

  def test_finalize_exception_propagates(self):
    class FaultyFinalizeConsumer:

      def consume(self, record: events_db.Record) -> None:
        del self, record  # Unused.

      def finalize(self) -> None:
        raise RuntimeError("custom finalize failure")

    ref = events_db.RecordConsumerRef(FaultyFinalizeConsumer())
    with self.assertRaisesRegex(RuntimeError, "custom finalize failure"):
      ref.finalize()

  def test_finalize_with_exception_argument(self):
    class FinalizeWithOutcomeConsumer:

      def __init__(self):
        self.received = None

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del self, record  # Unused.
        return events_db.StepControl.CONTINUE

      def finalize(self, outcome: Exception | events_db.ParseStatus) -> None:
        self.received = outcome

    consumer = FinalizeWithOutcomeConsumer()
    ref = events_db.RecordConsumerRef(consumer)
    err = RuntimeError("worker thread failed")
    ref.finalize(err)
    self.assertIs(consumer.received, err)

  def test_parameterless_finalize_skipped_on_exception(self):
    class ParameterlessFinalizeConsumer:

      def __init__(self):
        self.finalize_calls = 0

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del self, record  # Unused.
        return events_db.StepControl.CONTINUE

      def finalize(self) -> None:
        self.finalize_calls += 1

    consumer = ParameterlessFinalizeConsumer()
    ref = events_db.RecordConsumerRef(consumer)
    ref.finalize(RuntimeError("worker failed"))
    self.assertEqual(consumer.finalize_calls, 0)

  @parameterized.named_parameters(
      ("int", 123),
      ("str", "invalid"),
      ("dict", {}),
  )
  def test_invalid_finalize_argument_raises_type_error(self, arg):
    ref = events_db.RecordConsumerRef(lambda r: events_db.StepControl.CONTINUE)
    with self.assertRaisesRegex(
        TypeError,
        "finalize argument must be a ParseStatus, an Exception, or None",
    ):
      ref.finalize(arg)

  def test_record_mutation_in_consumer(self):
    schema = events_db.Schema()
    tag_field = schema.register_field_name("tag")

    def mutating_consumer(record: events_db.Record) -> events_db.StepControl:
      record[tag_field] = "mutated"
      return events_db.StepControl.CONTINUE

    ref = events_db.RecordConsumerRef(mutating_consumer)
    record = events_db.Record()
    self.assertEqual(ref(record), events_db.StepControl.CONTINUE)
    self.assertEqual(record[tag_field], "mutated")


class EventsDbParseXSpaceFileTest(absltest.TestCase):

  def test_success(self):
    file_path = runfiles.Create().Rlocation(_TEST_DATA_PATH)
    schema = events_db.Schema()
    record_count = 0

    def consumer(record: events_db.Record) -> events_db.StepControl:
      nonlocal record_count
      del record  # Unused.
      record_count += 1
      return events_db.StepControl.CONTINUE

    status = events_db.parse_xspace_file(file_path, schema, consumer)

    self.assertEqual(status, events_db.ParseStatus.COMPLETE)
    self.assertGreater(record_count, 0)

  def test_file_not_found(self):
    schema = events_db.Schema()
    with self.assertRaisesRegex(
        RuntimeError, r"/non_existent/path/trace\.xplane\.pb"
    ):
      events_db.parse_xspace_file(
          "/non_existent/path/trace.xplane.pb",
          schema,
          lambda r: events_db.StepControl.CONTINUE,
      )


class EventsDbParseXSpaceBytesTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    file_path = runfiles.Create().Rlocation(_TEST_DATA_PATH)
    with open(file_path, "rb") as f:
      cls._xspace = f.read()

  def test_success(self):
    schema = events_db.Schema()
    record_count = 0

    def consumer(record: events_db.Record) -> events_db.StepControl:
      nonlocal record_count
      del record  # Unused.
      record_count += 1
      return events_db.StepControl.CONTINUE

    status = events_db.parse_xspace_bytes(self._xspace, schema, consumer)

    self.assertEqual(status, events_db.ParseStatus.COMPLETE)
    self.assertGreater(record_count, 0)

  def test_bytes_corrupt(self):
    schema = events_db.Schema()
    with self.assertRaisesRegex(
        RuntimeError, "Failed to parse binary XSpace protobuf"
    ):
      events_db.parse_xspace_bytes(
          b"corrupt non-proto bytes",
          schema,
          lambda r: events_db.StepControl.CONTINUE,
      )

  def test_early_stop(self):
    schema = events_db.Schema()
    status = events_db.parse_xspace_bytes(
        self._xspace,
        schema,
        lambda r: events_db.StepControl.STOP,
    )
    self.assertEqual(status, events_db.ParseStatus.STOPPED_EARLY)

  @parameterized.named_parameters(
      (
          "continue",
          events_db.StepControl.CONTINUE,
          events_db.ParseStatus.COMPLETE,
      ),
      ("stop", events_db.StepControl.STOP, events_db.ParseStatus.STOPPED_EARLY),
  )
  def test_finalizes_consumer(
      self,
      step_control: events_db.StepControl,
      expected_status: events_db.ParseStatus,
  ):
    class FinalizingConsumer:

      def __init__(self):
        self.finalized = False
        self.status = None

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del self, record  # Unused.
        return step_control

      def finalize(self, result: events_db.ParseStatus) -> None:
        self.finalized = True
        self.status = result

    consumer = FinalizingConsumer()
    status = events_db.parse_xspace_bytes(
        self._xspace, events_db.Schema(), consumer
    )
    self.assertEqual(status, expected_status)
    self.assertTrue(consumer.finalized)
    self.assertEqual(consumer.status, expected_status)

  def test_consumer_raises_exception(self):
    def faulty_consumer(record: events_db.Record) -> events_db.StepControl:
      del record  # Unused.
      raise ValueError("custom consumer failure")

    with self.assertRaisesRegex(RuntimeError, "custom consumer failure"):
      events_db.parse_xspace_bytes(
          self._xspace,
          events_db.Schema(),
          faulty_consumer,
      )

  def test_record_consumer_ref_instance(self):
    schema = events_db.Schema()
    record_count = 0

    def consumer(record: events_db.Record) -> events_db.StepControl:
      nonlocal record_count
      del record  # Unused.
      record_count += 1
      return events_db.StepControl.CONTINUE

    status = events_db.parse_xspace_bytes(
        self._xspace,
        schema,
        events_db.RecordConsumerRef(consumer),
    )

    self.assertEqual(status, events_db.ParseStatus.COMPLETE)
    self.assertGreater(record_count, 0)

  def test_parameterless_finalize(self):
    class ParameterlessFinalizeConsumer:

      def __init__(self):
        self.finalized = False

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del self, record  # Unused.
        return events_db.StepControl.CONTINUE

      def finalize(self) -> None:
        self.finalized = True

    consumer = ParameterlessFinalizeConsumer()
    status = events_db.parse_xspace_bytes(
        self._xspace,
        events_db.Schema(),
        consumer,
    )
    self.assertEqual(status, events_db.ParseStatus.COMPLETE)
    self.assertTrue(consumer.finalized)

  def test_finalize_called_on_consumer_failure(self):
    class FinalizeOnFailureConsumer:

      def __init__(self):
        self.outcome = None

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del self, record  # Unused.
        raise ValueError("consume failure")

      def finalize(self, outcome: Exception) -> None:
        self.outcome = outcome

    consumer = FinalizeOnFailureConsumer()
    with self.assertRaisesRegex(RuntimeError, "consume failure"):
      events_db.parse_xspace_bytes(
          self._xspace,
          events_db.Schema(),
          consumer,
      )

    self.assertIsInstance(consumer.outcome, RuntimeError)
    self.assertIn("consume failure", str(consumer.outcome))

  def test_finalize_raises_exception_propagates(self):
    class FaultyFinalizeConsumer:

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del self, record  # Unused.
        return events_db.StepControl.CONTINUE

      def finalize(self, result: events_db.ParseStatus) -> None:
        del result  # Unused.
        raise RuntimeError("custom finalize failure")

    with self.assertRaisesRegex(RuntimeError, "custom finalize failure"):
      events_db.parse_xspace_bytes(
          self._xspace,
          events_db.Schema(),
          FaultyFinalizeConsumer(),
      )

  @parameterized.named_parameters(
      ("consume", "consume"),
      ("finalize", "finalize"),
  )
  def test_uncallable_attribute(self, name: str):
    class InvalidConsumer:

      def __init__(self):
        setattr(self, name, 123)

    with self.assertRaisesRegex(TypeError, "incompatible function arguments"):
      events_db.parse_xspace_bytes(
          self._xspace,
          events_db.Schema(),
          InvalidConsumer(),
      )


class ArrowCompressionTypeCasterTest(parameterized.TestCase):

  @parameterized.parameters(*events_db.ArrowCompressionType)
  def test_roundtrip_all_codecs(self, codec: events_db.ArrowCompressionType):
    self.assertEqual(
        events_db.pywrap_events_db._test_roundtrip_arrow_compression(codec),
        codec,
    )

  def test_rejects_string(self):
    with self.assertRaisesRegex(TypeError, "Invoked with types: str"):
      events_db.pywrap_events_db._test_roundtrip_arrow_compression("SNAPPY")

  def test_rejects_arbitrary_object(self):
    with self.assertRaisesRegex(TypeError, "Invoked with types: int"):
      events_db.pywrap_events_db._test_roundtrip_arrow_compression(123)


class ParquetExportOptionsCasterTest(parameterized.TestCase):

  def test_roundtrip_default_options(self):
    opts = events_db.ParquetExportOptions()
    self.assertEqual(
        events_db.pywrap_events_db._test_roundtrip_parquet_export_options(opts),
        opts,
    )

  def test_roundtrip_custom_options(self):
    opts = events_db.ParquetExportOptions(
        max_record_count=1000,
        batch_size=1024,
        compression_type=events_db.ArrowCompressionType.SNAPPY,
        compression_level=3,
    )
    self.assertEqual(
        events_db.pywrap_events_db._test_roundtrip_parquet_export_options(opts),
        opts,
    )

  def test_rejects_invalid_type(self):
    with self.assertRaisesRegex(TypeError, "incompatible function arguments"):
      events_db.pywrap_events_db._test_roundtrip_parquet_export_options(
          {"batch_size": 1024}
      )


class ParquetRecordConsumerTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    file_path = runfiles.Create().Rlocation(_TEST_DATA_PATH)
    cls._xspace_path = file_path
    with open(file_path, "rb") as f:
      cls._xspace = f.read()

  def test_invalid_path_raises(self):
    schema = events_db.Schema()
    with self.assertRaisesRegex(
        RuntimeError, r"/nonexistent_directory_12345/test\.parquet"
    ):
      events_db.ParquetRecordConsumer(
          schema, "/nonexistent_directory_12345/test.parquet"
      )

  def test_empty_consumer_finalize_creates_valid_parquet(self):
    temp_path = self.create_tempfile("empty.parquet").full_path
    schema = events_db.Schema()
    consumer = events_db.ParquetRecordConsumer(schema, temp_path)
    consumer.finalize(events_db.ParseStatus.COMPLETE)
    self.assertTrue(os.path.exists(temp_path))
    self.assertGreater(os.path.getsize(temp_path), 0)
    with open(temp_path, "rb") as f:
      content = f.read()
      self.assertTrue(content.startswith(b"PAR1"))
      self.assertTrue(content.endswith(b"PAR1"))

  def test_manual_consume_and_finalize(self):
    temp_path = self.create_tempfile("manual.parquet").full_path
    schema = events_db.Schema()
    kernel_name_field = schema.register_field_name("kernel_name")
    consumer = events_db.ParquetRecordConsumer(schema, temp_path)

    record = events_db.Record()
    record[kernel_name_field] = "matmul_kernel"
    step = consumer.consume(record)
    self.assertEqual(step, events_db.StepControl.CONTINUE)

    consumer.finalize(events_db.ParseStatus.COMPLETE)
    self.assertTrue(os.path.exists(temp_path))
    self.assertGreater(os.path.getsize(temp_path), 0)
    with open(temp_path, "rb") as f:
      content = f.read()
      self.assertTrue(content.startswith(b"PAR1"))
      self.assertTrue(content.endswith(b"PAR1"))

  def test_parse_xspace_file_streaming(self):
    temp_path = self.create_tempfile("trace.parquet").full_path
    schema = events_db.Schema()
    options = events_db.ParquetExportOptions(
        batch_size=1024,
        compression_type=events_db.ArrowCompressionType.SNAPPY,
    )
    consumer = events_db.ParquetRecordConsumer(schema, temp_path, options)
    status = events_db.parse_xspace_file(self._xspace_path, schema, consumer)
    self.assertEqual(status, events_db.ParseStatus.COMPLETE)
    self.assertTrue(os.path.exists(temp_path))
    self.assertGreater(os.path.getsize(temp_path), 0)
    with open(temp_path, "rb") as f:
      content = f.read()
      self.assertTrue(content.startswith(b"PAR1"))
      self.assertTrue(content.endswith(b"PAR1"))

  def test_parse_xspace_bytes_streaming(self):
    temp_path = self.create_tempfile("trace_bytes.parquet").full_path
    schema = events_db.Schema()
    consumer = events_db.ParquetRecordConsumer(schema, temp_path)
    status = events_db.parse_xspace_bytes(self._xspace, schema, consumer)
    self.assertEqual(status, events_db.ParseStatus.COMPLETE)
    self.assertTrue(os.path.exists(temp_path))
    self.assertGreater(os.path.getsize(temp_path), 0)
    with open(temp_path, "rb") as f:
      content = f.read()
      self.assertTrue(content.startswith(b"PAR1"))
      self.assertTrue(content.endswith(b"PAR1"))

  def test_max_record_count_stops_early(self):
    temp_path = self.create_tempfile("early_stop.parquet").full_path
    schema = events_db.Schema()
    kernel_name_field = schema.register_field_name("kernel_name")
    options = events_db.ParquetExportOptions(batch_size=2, max_record_count=2)
    consumer = events_db.ParquetRecordConsumer(schema, temp_path, options)

    record = events_db.Record()
    record[kernel_name_field] = "k0"
    self.assertEqual(consumer.consume(record), events_db.StepControl.CONTINUE)

    record[kernel_name_field] = "k1"
    self.assertEqual(consumer.consume(record), events_db.StepControl.CONTINUE)

    record[kernel_name_field] = "k2"
    self.assertEqual(consumer.consume(record), events_db.StepControl.STOP)

    consumer.finalize(events_db.ParseStatus.STOPPED_EARLY)
    self.assertTrue(os.path.exists(temp_path))
    self.assertGreater(os.path.getsize(temp_path), 0)
    with open(temp_path, "rb") as f:
      content = f.read()
      self.assertTrue(content.startswith(b"PAR1"))
      self.assertTrue(content.endswith(b"PAR1"))

  def test_finalize_without_argument_raises(self):
    temp_path = self.create_tempfile("no_arg.parquet").full_path
    schema = events_db.Schema()
    consumer = events_db.ParquetRecordConsumer(schema, temp_path)
    with self.assertRaisesRegex(
        TypeError, r"finalize\(\): incompatible function arguments"
    ):
      consumer.finalize()


@functools.cache
def _test_xspace_path() -> str:
  path = runfiles.Create().Rlocation(_TEST_DATA_PATH)
  assert path is not None
  return path


@functools.cache
def _test_xspace_bytes() -> bytes:
  with open(_test_xspace_path(), "rb") as f:
    return f.read()


@functools.cache
def _hlo_ops_xspace_path() -> str:
  path = runfiles.Create().Rlocation(_HLO_OPS_TEST_DATA_PATH)
  assert path is not None
  return path


@functools.cache
def _hlo_ops_xspace_bytes() -> bytes:
  with open(_hlo_ops_xspace_path(), "rb") as f:
    return f.read()


@functools.cache
def _hlo_ops_gpu_xspace_path() -> str:
  path = runfiles.Create().Rlocation(_HLO_OPS_GPU_TEST_DATA_PATH)
  assert path is not None
  return path


@functools.cache
def _hlo_ops_gpu_xspace_bytes() -> bytes:
  with open(_hlo_ops_gpu_xspace_path(), "rb") as f:
    return f.read()


@functools.cache
def _perf_counters_xspace_path() -> str:
  path = runfiles.Create().Rlocation(_PERF_COUNTERS_TEST_DATA_PATH)
  assert path is not None
  return path


@functools.cache
def _perf_counters_xspace_bytes() -> bytes:
  with open(_perf_counters_xspace_path(), "rb") as f:
    return f.read()


class FieldTypeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("bool", events_db.FieldType.BOOL, "BOOL"),
      ("int32", events_db.FieldType.INT32, "INT32"),
      ("uint32", events_db.FieldType.UINT32, "UINT32"),
      ("int64", events_db.FieldType.INT64, "INT64"),
      ("uint64", events_db.FieldType.UINT64, "UINT64"),
      ("double", events_db.FieldType.DOUBLE, "DOUBLE"),
      ("string", events_db.FieldType.STRING, "STRING"),
      ("int32_seq", events_db.FieldType.INT32_SEQUENCE, "INT32_SEQUENCE"),
      ("uint32_seq", events_db.FieldType.UINT32_SEQUENCE, "UINT32_SEQUENCE"),
      ("int64_seq", events_db.FieldType.INT64_SEQUENCE, "INT64_SEQUENCE"),
      ("uint64_seq", events_db.FieldType.UINT64_SEQUENCE, "UINT64_SEQUENCE"),
      ("double_seq", events_db.FieldType.DOUBLE_SEQUENCE, "DOUBLE_SEQUENCE"),
      ("string_seq", events_db.FieldType.STRING_SEQUENCE, "STRING_SEQUENCE"),
  )
  def test_member_name_and_lookup(
      self, member: events_db.FieldType, expected_name: str
  ):
    self.assertEqual(member.name, expected_name)
    self.assertIs(events_db.FieldType[expected_name], member)

  def test_all_thirteen_members_distinct(self):
    members = {
        events_db.FieldType.BOOL,
        events_db.FieldType.INT32,
        events_db.FieldType.UINT32,
        events_db.FieldType.INT64,
        events_db.FieldType.UINT64,
        events_db.FieldType.DOUBLE,
        events_db.FieldType.STRING,
        events_db.FieldType.INT32_SEQUENCE,
        events_db.FieldType.UINT32_SEQUENCE,
        events_db.FieldType.INT64_SEQUENCE,
        events_db.FieldType.UINT64_SEQUENCE,
        events_db.FieldType.DOUBLE_SEQUENCE,
        events_db.FieldType.STRING_SEQUENCE,
    }
    self.assertLen(members, 13)


class ColumnSpecTest(parameterized.TestCase):

  def test_attributes_equality_and_repr(self):
    schema = events_db.Schema()
    field = schema.register_field_name("latency_ns")
    other_field = schema.register_field_name("other")

    col1 = events_db.ColumnSpec(field, "latency_ns", events_db.FieldType.DOUBLE)
    col2 = events_db.ColumnSpec(
        field=field, name="latency_ns", type=events_db.FieldType.DOUBLE
    )
    col_diff = events_db.ColumnSpec(
        other_field, "latency_ns", events_db.FieldType.DOUBLE
    )

    self.assertEqual(col1.field, field)
    self.assertEqual(col1.name, "latency_ns")
    self.assertEqual(col1.type, events_db.FieldType.DOUBLE)
    self.assertEqual(col1, col2)
    self.assertNotEqual(col1, col_diff)
    self.assertIn("latency_ns", repr(col1))
    self.assertIn("FieldType.DOUBLE", repr(col1))

  def test_equal_column_specs_hash_equal(self):
    schema = events_db.Schema()
    field = schema.register_field_name("latency_ns")
    col1 = events_db.ColumnSpec(field, "latency_ns", events_db.FieldType.DOUBLE)
    col2 = events_db.ColumnSpec(field, "latency_ns", events_db.FieldType.DOUBLE)

    self.assertEqual(hash(col1), hash(col2))
    self.assertLen({col1, col2}, 1)

  @parameterized.named_parameters(
      ("field", "field"),
      ("name", "name"),
      ("type", "type"),
  )
  def test_attributes_are_read_only(self, attr_name: str):
    schema = events_db.Schema()
    field = schema.register_field_name("col")
    col = events_db.ColumnSpec(field, "col", events_db.FieldType.STRING)
    with self.assertRaises(AttributeError):
      setattr(col, attr_name, None)

  def test_trace_event_columns_registers_standard_columns(self):
    schema = events_db.Schema()
    columns = events_db.trace_event_columns(schema)
    self.assertIsInstance(columns, list)
    self.assertLen(columns, 31)
    by_name = {col.name: col for col in columns}
    self.assertLen(by_name, 31)
    self.assertEmpty(
        [col for col in columns if not isinstance(col, events_db.ColumnSpec)]
    )
    self.assertEmpty([col for col in columns if not col.field.is_valid()])
    self.assertEqual(
        [schema.get_field_name(col.field) for col in columns],
        [col.name for col in columns],
    )
    self.assertEqual(by_name["device"].type, events_db.FieldType.STRING)
    self.assertEqual(by_name["start_ns"].type, events_db.FieldType.UINT64)
    self.assertEqual(by_name["self_time_ns"].type, events_db.FieldType.UINT64)
    self.assertEqual(
        by_name["input_tensors"].type, events_db.FieldType.STRING_SEQUENCE
    )


class ParquetCustomColumnsAndDeferredFinalizeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("list", list),
      ("tuple", tuple),
  )
  def test_python_defined_table_from_python_records(self, seq_ctor):
    schema = events_db.Schema()
    f_flag = schema.register_field_name("is_active")
    f_label = schema.register_field_name("custom_label")
    f_score = schema.register_field_name("score")
    f_tags = schema.register_field_name("tags")
    columns = seq_ctor([
        events_db.ColumnSpec(f_flag, "is_active", events_db.FieldType.BOOL),
        events_db.ColumnSpec(
            f_label, "custom_label", events_db.FieldType.STRING
        ),
        events_db.ColumnSpec(f_score, "score", events_db.FieldType.DOUBLE),
        events_db.ColumnSpec(
            f_tags, "tags", events_db.FieldType.STRING_SEQUENCE
        ),
    ])

    output_path = os.path.join(
        self.create_tempdir().full_path, "custom.parquet"
    )
    consumer = events_db.ParquetRecordConsumer(columns, output_path)
    self.assertEqual(consumer.record_count, 0)

    rec1 = events_db.Record()
    rec1.set_bool(f_flag, True)
    rec1.set_string(f_label, "row_alpha")
    rec1.set_double(f_score, 1.5)
    rec1.set_string_sequence(f_tags, ["t1", "t2"])
    self.assertEqual(consumer.consume(rec1), events_db.StepControl.CONTINUE)

    rec2 = events_db.Record()
    rec2.set_bool(f_flag, False)
    rec2.set_string(f_label, "row_beta")
    rec2.set_double(f_score, 2.5)
    rec2.set_string_sequence(f_tags, ["t3"])
    self.assertEqual(consumer.consume(rec2), events_db.StepControl.CONTINUE)

    self.assertEqual(consumer.record_count, 2)
    consumer.finalize(events_db.ParseStatus.COMPLETE)

    with open(output_path, "rb") as f:
      content = f.read()
    self.assertTrue(content.startswith(b"PAR1"))
    self.assertTrue(content.endswith(b"PAR1"))
    self.assertIn(b"custom_label", content)
    self.assertIn(b"row_alpha", content)
    self.assertIn(b"row_beta", content)

  def test_record_count_property_is_read_only(self):
    output_path = os.path.join(self.create_tempdir().full_path, "ro.parquet")
    consumer = events_db.ParquetRecordConsumer(events_db.Schema(), output_path)
    consumer.finalize(events_db.ParseStatus.COMPLETE)
    with self.assertRaises(AttributeError):
      consumer.record_count = 5  # type: ignore[misc]

  def test_trace_events_plus_extra_column_streamed_from_cpp_parser(self):
    schema = events_db.Schema()
    extra_field = schema.register_field_name("extra_annotation")
    columns = events_db.trace_event_columns(schema) + [
        events_db.ColumnSpec(
            extra_field, "extra_annotation", events_db.FieldType.STRING
        ),
    ]
    output_path = os.path.join(
        self.create_tempdir().full_path, "trace_plus_extra.parquet"
    )
    consumer = events_db.ParquetRecordConsumer(
        columns=columns,
        file_path=output_path,
        options=events_db.ParquetExportOptions(
            compression_type=events_db.ArrowCompressionType.UNCOMPRESSED
        ),
    )
    status = events_db.parse_xspace_file(_test_xspace_path(), schema, consumer)
    self.assertEqual(status, events_db.ParseStatus.COMPLETE)
    self.assertGreater(consumer.record_count, 0)

    with open(output_path, "rb") as f:
      content = f.read()
    self.assertTrue(content.startswith(b"PAR1"))
    self.assertTrue(content.endswith(b"PAR1"))
    self.assertIn(b"extra_annotation", content)

  def test_deferred_finalize_across_two_parses_doubles_rows(self):
    tmpdir = self.create_tempdir().full_path
    single_path = os.path.join(tmpdir, "single.parquet")
    single_schema = events_db.Schema()
    single_consumer = events_db.ParquetRecordConsumer(
        single_schema, single_path
    )
    self.assertEqual(
        events_db.parse_xspace_file(
            _test_xspace_path(), single_schema, single_consumer
        ),
        events_db.ParseStatus.COMPLETE,
    )
    single_count = single_consumer.record_count
    self.assertGreater(single_count, 0)

    double_path = os.path.join(tmpdir, "double.parquet")
    double_schema = events_db.Schema()
    double_consumer = events_db.ParquetRecordConsumer(
        double_schema, double_path
    )
    self.assertEqual(
        events_db.parse_xspace_file(
            _test_xspace_path(),
            double_schema,
            double_consumer,
            finalize=False,
        ),
        events_db.ParseStatus.COMPLETE,
    )
    self.assertEqual(double_consumer.record_count, single_count)
    self.assertEqual(
        events_db.parse_xspace_bytes(
            _test_xspace_bytes(),
            double_schema,
            double_consumer,
            finalize=False,
        ),
        events_db.ParseStatus.COMPLETE,
    )
    self.assertEqual(double_consumer.record_count, 2 * single_count)
    double_consumer.finalize(events_db.ParseStatus.COMPLETE)

    with open(double_path, "rb") as f:
      content = f.read()
    self.assertTrue(content.startswith(b"PAR1"))
    self.assertTrue(content.endswith(b"PAR1"))

  def test_python_consumer_skips_finalize_when_finalize_false(self):
    class TrackingConsumer:

      def __init__(self) -> None:
        self.record_count = 0
        self.finalize_count = 0

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        del record
        self.record_count += 1
        return events_db.StepControl.CONTINUE

      def finalize(self, status: events_db.ParseStatus) -> None:
        del status
        self.finalize_count += 1

    consumer = TrackingConsumer()
    schema = events_db.Schema()
    events_db.parse_xspace_file(
        _test_xspace_path(), schema, consumer, finalize=False
    )
    first_count = consumer.record_count
    self.assertGreater(first_count, 0)
    self.assertEqual(consumer.finalize_count, 0)

    events_db.parse_xspace_bytes(
        _test_xspace_bytes(), schema, consumer, finalize=False
    )
    self.assertEqual(consumer.record_count, 2 * first_count)
    self.assertEqual(consumer.finalize_count, 0)

  def test_finalize_parameter_is_keyword_only(self):
    schema = events_db.Schema()

    def noop(record: events_db.Record) -> events_db.StepControl:
      del record
      return events_db.StepControl.CONTINUE

    with self.assertRaises(TypeError):
      events_db.parse_xspace_file(_test_xspace_path(), schema, noop, False)
    with self.assertRaises(TypeError):
      events_db.parse_xspace_bytes(_test_xspace_bytes(), schema, noop, False)

  def test_constructor_overload_dispatch_with_keyword_schema(self):
    output_path = os.path.join(self.create_tempdir().full_path, "kw.parquet")
    consumer = events_db.ParquetRecordConsumer(
        schema=events_db.Schema(), file_path=output_path
    )
    consumer.finalize(events_db.ParseStatus.COMPLETE)
    self.assertEqual(consumer.record_count, 0)
    self.assertTrue(os.path.exists(output_path))

  @parameterized.named_parameters(
      ("str", "not_a_column_list", "str is not a supported column sequence"),
      (
          "bytes",
          b"not_a_column_list",
          "bytes is not a supported column sequence",
      ),
      (
          "non_column_spec_element",
          ["not_a_col"],
          "Expected every element of columns to be a ColumnSpec",
      ),
      ("int", 123, "incompatible function arguments"),
  )
  def test_constructor_rejects_invalid_columns_type(
      self, bad_columns, expected_error: str
  ):
    output_path = os.path.join(self.create_tempdir().full_path, "bad.parquet")
    with self.assertRaisesRegex(TypeError, expected_error):
      events_db.ParquetRecordConsumer(bad_columns, output_path)
    self.assertFalse(os.path.exists(output_path))

  @parameterized.named_parameters(
      ("empty_columns", "empty_columns", "columns must not be empty"),
      ("empty_name", "empty_name", "empty name"),
      ("invalid_field", "invalid_field", "invalid FieldIndex"),
      ("duplicate_name", "duplicate_name", "Duplicate column name"),
      ("duplicate_field", "duplicate_field", "Duplicate FieldIndex"),
  )
  def test_column_validation_errors_raise_runtime_error(
      self, case_name: str, expected_error: str
  ):
    schema = events_db.Schema()
    f1 = schema.register_field_name("f1")
    f2 = schema.register_field_name("f2")
    cases = {
        "empty_columns": [],
        "empty_name": [
            events_db.ColumnSpec(f1, "", events_db.FieldType.INT64)
        ],
        "invalid_field": [
            events_db.ColumnSpec(
                events_db.FieldIndex(), "bad", events_db.FieldType.INT64
            )
        ],
        "duplicate_name": [
            events_db.ColumnSpec(f1, "dup", events_db.FieldType.INT64),
            events_db.ColumnSpec(f2, "dup", events_db.FieldType.INT64),
        ],
        "duplicate_field": [
            events_db.ColumnSpec(f1, "a", events_db.FieldType.INT64),
            events_db.ColumnSpec(f1, "b", events_db.FieldType.INT64),
        ],
    }
    output_path = os.path.join(self.create_tempdir().full_path, "err.parquet")
    with self.assertRaisesRegex(RuntimeError, expected_error):
      events_db.ParquetRecordConsumer(cases[case_name], output_path)
    self.assertFalse(os.path.exists(output_path))


class PerfCounterBindingsTest(parameterized.TestCase):

  def test_perf_counter_columns_registers_eight_standard_columns(self):
    schema = events_db.Schema()
    columns = events_db.perf_counter_columns(schema)
    self.assertIsInstance(columns, list)
    self.assertLen(columns, 8)
    self.assertEqual(schema.size, 8)
    self.assertEqual(
        [(col.name, col.type) for col in columns],
        [
            ("device", events_db.FieldType.STRING),
            ("counter_name", events_db.FieldType.STRING),
            ("timestamp_ns", events_db.FieldType.INT64),
            ("self_time_ns", events_db.FieldType.DOUBLE),
            ("double_value", events_db.FieldType.DOUBLE),
            ("uint64_value", events_db.FieldType.UINT64),
            ("int64_value", events_db.FieldType.INT64),
            ("unit", events_db.FieldType.STRING),
        ],
    )

  def test_parse_perf_counters_file_and_bytes(self):
    schema = events_db.Schema()
    cols = {
        col.name: col.field for col in events_db.perf_counter_columns(schema)
    }
    rows_from_file = []
    finalize_statuses = []

    class Collector:

      def __init__(self, target):
        self._target = target

      def consume(self, record: events_db.Record) -> events_db.StepControl:
        self._target.append((
            record.get(cols["device"]),
            record.get(cols["counter_name"]),
            record.get(cols["double_value"]),
            record.get(cols["uint64_value"]),
            record.get(cols["unit"]),
        ))
        return events_db.StepControl.CONTINUE

      def finalize(self, status: events_db.ParseStatus) -> None:
        finalize_statuses.append(status)

    status_file = events_db.parse_perf_counters_file(
        _perf_counters_xspace_path(), schema, Collector(rows_from_file)
    )
    self.assertEqual(status_file, events_db.ParseStatus.COMPLETE)
    expected_rows = [
        ("cpu", "cpu_utilization", 42.5, None, "pct"),
        ("gpu:0", "sm_cycles", None, 1000, "count"),
    ]
    self.assertCountEqual(rows_from_file, expected_rows)

    rows_from_bytes = []
    status_bytes = events_db.parse_perf_counters_bytes(
        bytes=_perf_counters_xspace_bytes(),
        schema=schema,
        consumer=Collector(rows_from_bytes),
    )
    self.assertEqual(status_bytes, events_db.ParseStatus.COMPLETE)
    self.assertCountEqual(rows_from_bytes, expected_rows)
    self.assertEqual(
        finalize_statuses,
        [events_db.ParseStatus.COMPLETE, events_db.ParseStatus.COMPLETE],
    )

  def test_parse_perf_counters_zero_gil_parquet_and_deferred_finalize(self):
    schema = events_db.Schema()
    columns = events_db.perf_counter_columns(schema)
    output_path = os.path.join(
        self.create_tempdir().full_path, "counters.parquet"
    )
    consumer = events_db.ParquetRecordConsumer(
        columns,
        output_path,
        events_db.ParquetExportOptions(
            compression_type=events_db.ArrowCompressionType.UNCOMPRESSED
        ),
    )

    self.assertEqual(
        events_db.parse_perf_counters_file(
            _perf_counters_xspace_path(), schema, consumer, finalize=False
        ),
        events_db.ParseStatus.COMPLETE,
    )
    self.assertEqual(consumer.record_count, 2)

    self.assertEqual(
        events_db.parse_perf_counters_bytes(
            _perf_counters_xspace_bytes(), schema, consumer, finalize=False
        ),
        events_db.ParseStatus.COMPLETE,
    )
    self.assertEqual(consumer.record_count, 4)
    consumer.finalize(events_db.ParseStatus.COMPLETE)

    with open(output_path, "rb") as f:
      content = f.read()
    self.assertTrue(content.startswith(b"PAR1"))
    self.assertTrue(content.endswith(b"PAR1"))
    self.assertIn(b"cpu_utilization", content)
    self.assertIn(b"sm_cycles", content)

  def test_parse_perf_counters_errors_early_stop_and_empty(self):
    schema = events_db.Schema()
    with self.assertRaisesRegex(RuntimeError, r"missing\.xplane\.pb"):
      events_db.parse_perf_counters_file(
          "/nonexistent/missing.xplane.pb",
          schema,
          lambda r: events_db.StepControl.CONTINUE,
      )
    with self.assertRaisesRegex(
        RuntimeError, "Failed to parse binary XSpace protobuf"
    ):
      events_db.parse_perf_counters_bytes(
          b"corrupt", schema, lambda r: events_db.StepControl.CONTINUE
      )
    self.assertEqual(
        events_db.parse_perf_counters_bytes(
            _perf_counters_xspace_bytes(),
            schema,
            lambda r: events_db.StepControl.STOP,
        ),
        events_db.ParseStatus.STOPPED_EARLY,
    )
    empty_rows = []
    self.assertEqual(
        events_db.parse_perf_counters_file(
            _test_xspace_path(),
            schema,
            lambda r: empty_rows.append(1) or events_db.StepControl.CONTINUE,
        ),
        events_db.ParseStatus.COMPLETE,
    )
    self.assertEmpty(empty_rows)

  def test_parse_perf_counters_raises_when_schema_full(self):
    small_schema = events_db.Schema(max_field_count=2)

    def noop(record: events_db.Record) -> events_db.StepControl:
      del record
      return events_db.StepControl.CONTINUE

    with self.assertRaisesRegex(RuntimeError, "max_field_count"):
      events_db.parse_perf_counters_file(
          _perf_counters_xspace_path(), small_schema, noop
      )
    with self.assertRaisesRegex(RuntimeError, "max_field_count"):
      events_db.parse_perf_counters_bytes(
          _perf_counters_xspace_bytes(), small_schema, noop
      )

  def test_finalize_is_keyword_only(self):
    schema = events_db.Schema()

    def noop(record: events_db.Record) -> events_db.StepControl:
      del record
      return events_db.StepControl.CONTINUE

    with self.assertRaises(TypeError):
      events_db.parse_perf_counters_file(
          _perf_counters_xspace_path(), schema, noop, False
      )
    with self.assertRaises(TypeError):
      events_db.parse_perf_counters_bytes(
          _perf_counters_xspace_bytes(), schema, noop, False
      )


_SEQUENCE_FIELD_TYPES = frozenset({
    events_db.FieldType.INT32_SEQUENCE,
    events_db.FieldType.UINT32_SEQUENCE,
    events_db.FieldType.INT64_SEQUENCE,
    events_db.FieldType.UINT64_SEQUENCE,
    events_db.FieldType.DOUBLE_SEQUENCE,
    events_db.FieldType.STRING_SEQUENCE,
})

_EXPECTED_HLO_OP_META_COLUMNS = (
    ("module_name", events_db.FieldType.STRING),
    ("module_id", events_db.FieldType.UINT64),
    ("op_fingerprint", events_db.FieldType.UINT64),
    ("op_name", events_db.FieldType.STRING),
    ("dedup_op_name", events_db.FieldType.STRING),
    ("op_fulltext", events_db.FieldType.STRING),
    ("tf_op_name", events_db.FieldType.STRING),
    ("tf_op_type", events_db.FieldType.STRING),
    ("source_line", events_db.FieldType.STRING),
    ("op_category", events_db.FieldType.STRING),
    ("flops", events_db.FieldType.UINT64),
    ("bytes_accessed", events_db.FieldType.UINT64),
    ("hbm_bytes_read", events_db.FieldType.UINT64),
    ("hbm_bytes_write", events_db.FieldType.UINT64),
    ("cmem_bytes_read", events_db.FieldType.UINT64),
    ("cmem_bytes_write", events_db.FieldType.UINT64),
    ("vmem_bytes_read", events_db.FieldType.UINT64),
    ("vmem_bytes_write", events_db.FieldType.UINT64),
    ("precision_bits", events_db.FieldType.UINT32),
    ("input_shapes", events_db.FieldType.STRING_SEQUENCE),
    ("output_shapes", events_db.FieldType.STRING_SEQUENCE),
    ("backend_config", events_db.FieldType.STRING),
    ("device_flops", events_db.FieldType.UINT64),
    ("computational_primitive_bitwidth", events_db.FieldType.UINT32),
    ("input_bitwidths", events_db.FieldType.UINT32_SEQUENCE),
)

_HLO_OP_META_NON_GPU_MEMORY_COLUMNS = frozenset({
    "cmem_bytes_read",
    "cmem_bytes_write",
    "vmem_bytes_read",
    "vmem_bytes_write",
})

_HLO_OP_META_COST_COLUMNS = frozenset({
    "flops",
    "bytes_accessed",
    "hbm_bytes_read",
    "hbm_bytes_write",
    "cmem_bytes_read",
    "cmem_bytes_write",
    "vmem_bytes_read",
    "vmem_bytes_write",
    "device_flops",
    "computational_primitive_bitwidth",
    "input_bitwidths",
})


class _HloOpMetaCollector:
  """Copies present HLO op metadata fields and records finalize calls."""

  def __init__(self, columns: Sequence[events_db.ColumnSpec]) -> None:
    self._columns = tuple(columns)
    self.rows: list[dict[str, object]] = []
    self.finalize_statuses: list[events_db.ParseStatus] = []

  def consume(self, record: events_db.Record) -> events_db.StepControl:
    row: dict[str, object] = {}
    for col in self._columns:
      if not record.has_field(col.field):
        continue
      field_value = record[col.field]
      if col.type in _SEQUENCE_FIELD_TYPES:
        field_value = tuple(field_value)
      row[col.name] = field_value
    self.rows.append(row)
    return events_db.StepControl.CONTINUE

  def finalize(self, status: events_db.ParseStatus) -> None:
    self.finalize_statuses.append(status)


def _noop_consumer(record: events_db.Record) -> events_db.StepControl:
  del record
  return events_db.StepControl.CONTINUE


class HloOpMetaBindingsTest(parameterized.TestCase):

  def test_hlo_op_meta_columns_registers_twenty_five_standard_columns(self):
    schema = events_db.Schema()
    columns = events_db.hlo_op_meta_columns(schema)
    self.assertIsInstance(columns, list)
    self.assertLen(columns, 25)
    self.assertEqual(schema.size, 25)
    self.assertEqual(
        [(col.name, col.type) for col in columns],
        list(_EXPECTED_HLO_OP_META_COLUMNS),
    )
    self.assertEmpty([col for col in columns if not col.field.is_valid()])
    self.assertEqual(
        [schema.get_field_name(col.field) for col in columns],
        [col.name for col in columns],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="file_default",
          parse_fn=lambda schema, consumer: events_db.parse_hlo_op_metas_file(
              file_path=_hlo_ops_xspace_path(),
              schema=schema,
              consumer=consumer,
          ),
          expected_finalizes=(events_db.ParseStatus.COMPLETE,),
      ),
      dict(
          testcase_name="file_finalize_true",
          parse_fn=lambda schema, consumer: events_db.parse_hlo_op_metas_file(
              file_path=_hlo_ops_xspace_path(),
              schema=schema,
              consumer=consumer,
              finalize=True,
          ),
          expected_finalizes=(events_db.ParseStatus.COMPLETE,),
      ),
      dict(
          testcase_name="file_finalize_false",
          parse_fn=lambda schema, consumer: events_db.parse_hlo_op_metas_file(
              file_path=_hlo_ops_xspace_path(),
              schema=schema,
              consumer=consumer,
              finalize=False,
          ),
          expected_finalizes=(),
      ),
      dict(
          testcase_name="bytes_default",
          parse_fn=lambda schema, consumer: events_db.parse_hlo_op_metas_bytes(
              bytes=_hlo_ops_xspace_bytes(),
              schema=schema,
              consumer=consumer,
          ),
          expected_finalizes=(events_db.ParseStatus.COMPLETE,),
      ),
      dict(
          testcase_name="bytes_finalize_true",
          parse_fn=lambda schema, consumer: events_db.parse_hlo_op_metas_bytes(
              bytes=_hlo_ops_xspace_bytes(),
              schema=schema,
              consumer=consumer,
              finalize=True,
          ),
          expected_finalizes=(events_db.ParseStatus.COMPLETE,),
      ),
      dict(
          testcase_name="bytes_finalize_false",
          parse_fn=lambda schema, consumer: events_db.parse_hlo_op_metas_bytes(
              bytes=_hlo_ops_xspace_bytes(),
              schema=schema,
              consumer=consumer,
              finalize=False,
          ),
          expected_finalizes=(),
      ),
  )
  def test_parse_hlo_op_metas_file_and_bytes(
      self,
      parse_fn: Callable[
          [events_db.Schema, _HloOpMetaCollector], events_db.ParseStatus
      ],
      expected_finalizes: tuple[events_db.ParseStatus, ...],
  ):
    schema = events_db.Schema()
    collector = _HloOpMetaCollector(events_db.hlo_op_meta_columns(schema))

    status = parse_fn(schema, collector)

    self.assertEqual(status, events_db.ParseStatus.COMPLETE)
    self.assertEqual(collector.finalize_statuses, list(expected_finalizes))
    self.assertLen(collector.rows, 4)

    common = {
        "module_name": "sample_module(42)",
        "module_id": 42,
        "precision_bits": 32,
        "output_shapes": ("f32[2,2]",),
        "backend_config": "",
    }
    expected_rows = {
        "lhs": {
            **common,
            "op_name": "lhs",
            "dedup_op_name": "",
            "tf_op_name": "",
            "tf_op_type": "",
            "source_line": "",
            "op_category": "parameter",
        },
        "rhs": {
            **common,
            "op_name": "rhs",
            "dedup_op_name": "",
            "tf_op_name": "",
            "tf_op_type": "",
            "source_line": "",
            "op_category": "parameter",
        },
        "sum": {
            **common,
            "op_name": "sum",
            "dedup_op_name": "sum_dedup",
            "tf_op_name": "layer/add",
            "tf_op_type": "AddV2",
            "source_line": "model.py:12",
            "op_category": "non-fusion elementwise",
            "input_shapes": ("f32[2,2]", "f32[2,2]"),
        },
        "prod": {
            **common,
            "op_name": "prod",
            "dedup_op_name": "",
            "tf_op_name": "layer/dot",
            "tf_op_type": "MatMul",
            "source_line": "model.py:13",
            "op_category": "dot",
            "input_shapes": ("f32[2,2]", "f32[2,2]"),
        },
    }
    self.assertLen(collector.rows, len(expected_rows))
    rows_by_op = {row["op_name"]: row for row in collector.rows}
    self.assertEmpty(
        _HLO_OP_META_COST_COLUMNS.intersection(
            set().union(*(row.keys() for row in collector.rows))
        )
    )
    self.assertEmpty([
        op_name
        for op_name, row in rows_by_op.items()
        if not (
            isinstance(row.get("op_fingerprint"), int)
            and not isinstance(row.get("op_fingerprint"), bool)
            and row["op_fingerprint"] > 0
            and isinstance(row.get("op_fulltext"), str)
            and row["op_fulltext"]
        )
    ])
    self.assertEqual(
        {
            op_name: {
                name: value
                for name, value in row.items()
                if name not in ("op_fingerprint", "op_fulltext")
            }
            for op_name, row in rows_by_op.items()
        },
        expected_rows,
    )

  def test_parse_hlo_op_metas_bytes_empty_returns_zero_rows(self):
    schema = events_db.Schema()
    collector = _HloOpMetaCollector(events_db.hlo_op_meta_columns(schema))

    status = events_db.parse_hlo_op_metas_bytes(b"", schema, collector)

    self.assertEqual(status, events_db.ParseStatus.COMPLETE)
    self.assertEmpty(collector.rows)
    self.assertEqual(
        collector.finalize_statuses, [events_db.ParseStatus.COMPLETE]
    )

  def test_parse_hlo_op_metas_bytes_streaming_does_not_dedup(self):
    schema = events_db.Schema()
    collector = _HloOpMetaCollector(events_db.hlo_op_meta_columns(schema))

    first_status = events_db.parse_hlo_op_metas_bytes(
        _hlo_ops_xspace_bytes(), schema, collector, finalize=False
    )
    second_status = events_db.parse_hlo_op_metas_bytes(
        _hlo_ops_xspace_bytes(), schema, collector, finalize=False
    )

    self.assertEqual(first_status, events_db.ParseStatus.COMPLETE)
    self.assertEqual(second_status, events_db.ParseStatus.COMPLETE)
    self.assertLen(collector.rows, 8)
    self.assertEmpty(collector.finalize_statuses)

  def test_parse_hlo_op_metas_zero_gil_parquet_and_deferred_finalize(self):
    schema = events_db.Schema()
    columns = events_db.hlo_op_meta_columns(schema)
    output_path = os.path.join(
        self.create_tempdir().full_path, "hlo_ops.parquet"
    )
    consumer = events_db.ParquetRecordConsumer(
        columns,
        output_path,
        events_db.ParquetExportOptions(
            batch_size=128,
            compression_type=events_db.ArrowCompressionType.UNCOMPRESSED,
        ),
    )

    self.assertEqual(
        events_db.parse_hlo_op_metas_file(
            _hlo_ops_xspace_path(), schema, consumer, finalize=False
        ),
        events_db.ParseStatus.COMPLETE,
    )
    self.assertEqual(consumer.record_count, 4)

    self.assertEqual(
        events_db.parse_hlo_op_metas_bytes(
            _hlo_ops_xspace_bytes(), schema, consumer, finalize=False
        ),
        events_db.ParseStatus.COMPLETE,
    )
    self.assertEqual(consumer.record_count, 8)
    consumer.finalize(events_db.ParseStatus.COMPLETE)

    with open(output_path, "rb") as f:
      content = f.read()
    self.assertStartsWith(content, b"PAR1")
    self.assertEndsWith(content, b"PAR1")
    self.assertIn(b"sample_module(42)", content)
    self.assertIn(b"sum_dedup", content)
    self.assertIn(b"layer/add", content)
    self.assertIn(b"layer/dot", content)
    self.assertEmpty([
        name
        for name, _ in _EXPECTED_HLO_OP_META_COLUMNS
        if name.encode() not in content
    ])

  def test_parse_hlo_op_metas_missing_file_raises_without_finalizing(self):
    schema = events_db.Schema()
    collector = _HloOpMetaCollector(events_db.hlo_op_meta_columns(schema))

    with self.assertRaisesRegex(RuntimeError, r"missing\.xplane\.pb"):
      events_db.parse_hlo_op_metas_file(
          "/nonexistent/missing.xplane.pb", schema, collector
      )

    self.assertEmpty(collector.rows)
    self.assertEmpty(collector.finalize_statuses)

  def test_parse_hlo_op_metas_errors_early_stop_and_empty_file(self):
    schema = events_db.Schema()
    collector = _HloOpMetaCollector(events_db.hlo_op_meta_columns(schema))
    with self.assertRaisesRegex(
        RuntimeError, "Failed to parse binary XSpace protobuf"
    ):
      events_db.parse_hlo_op_metas_bytes(b"corrupt", schema, collector)
    self.assertEmpty(collector.finalize_statuses)

    self.assertEqual(
        events_db.parse_hlo_op_metas_bytes(
            _hlo_ops_xspace_bytes(),
            schema,
            lambda r: events_db.StepControl.STOP,
        ),
        events_db.ParseStatus.STOPPED_EARLY,
    )
    self.assertEqual(
        events_db.parse_hlo_op_metas_file(
            _test_xspace_path(), schema, collector
        ),
        events_db.ParseStatus.COMPLETE,
    )
    self.assertEmpty(collector.rows)
    self.assertEqual(
        collector.finalize_statuses, [events_db.ParseStatus.COMPLETE]
    )

  def test_parse_hlo_op_metas_raises_when_schema_full(self):
    small_schema = events_db.Schema(max_field_count=2)
    collector = _HloOpMetaCollector(())

    with self.assertRaisesRegex(RuntimeError, "max_field_count"):
      events_db.parse_hlo_op_metas_file(
          _hlo_ops_xspace_path(), small_schema, collector
      )
    with self.assertRaisesRegex(RuntimeError, "max_field_count"):
      events_db.parse_hlo_op_metas_bytes(
          _hlo_ops_xspace_bytes(), small_schema, collector
      )
    self.assertEmpty(collector.finalize_statuses)

  def test_finalize_is_keyword_only(self):
    schema = events_db.Schema()

    with self.assertRaisesRegex(TypeError, "incompatible function arguments"):
      events_db.parse_hlo_op_metas_file(
          _hlo_ops_xspace_path(), schema, _noop_consumer, False
      )
    with self.assertRaisesRegex(TypeError, "incompatible function arguments"):
      events_db.parse_hlo_op_metas_bytes(
          _hlo_ops_xspace_bytes(), schema, _noop_consumer, False
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="file",
          parse_fn=lambda schema, consumer: events_db.parse_hlo_op_metas_file(
              _hlo_ops_gpu_xspace_path(), schema, consumer
          ),
      ),
      dict(
          testcase_name="bytes",
          parse_fn=lambda schema, consumer: events_db.parse_hlo_op_metas_bytes(
              _hlo_ops_gpu_xspace_bytes(), schema, consumer
          ),
      ),
  )
  def test_parse_hlo_op_metas_gpu_populates_cost_columns(
      self,
      parse_fn: Callable[
          [events_db.Schema, _HloOpMetaCollector], events_db.ParseStatus
      ],
  ):
    schema = events_db.Schema()
    collector = _HloOpMetaCollector(events_db.hlo_op_meta_columns(schema))

    status = parse_fn(schema, collector)

    self.assertEqual(status, events_db.ParseStatus.COMPLETE)
    self.assertEqual(
        collector.finalize_statuses, [events_db.ParseStatus.COMPLETE]
    )
    self.assertLen(collector.rows, 4)
    self.assertEmpty(
        _HLO_OP_META_NON_GPU_MEMORY_COLUMNS.intersection(
            set().union(*(row.keys() for row in collector.rows))
        )
    )
    rows_by_op = {row["op_name"]: row for row in collector.rows}
    self.assertEqual(
        {
            "flops": rows_by_op["sum"].get("flops"),
            "bytes_accessed": rows_by_op["sum"].get("bytes_accessed"),
            "device_flops": rows_by_op["sum"].get("device_flops"),
            "computational_primitive_bitwidth": (
                rows_by_op["sum"].get("computational_primitive_bitwidth")
            ),
            "input_bitwidths": rows_by_op["sum"].get("input_bitwidths"),
            "hbm_bytes_read": rows_by_op["sum"].get("hbm_bytes_read"),
            "hbm_bytes_write": rows_by_op["sum"].get("hbm_bytes_write"),
        },
        {
            # GpuHloCostAnalysis defaults to 3 FLOPs/element (4 elements -> 12).
            "flops": 12,
            "bytes_accessed": 48,
            "device_flops": 12,
            "computational_primitive_bitwidth": 0,
            "input_bitwidths": (32, 32),
            "hbm_bytes_read": 32,
            "hbm_bytes_write": 16,
        },
    )
    prod = rows_by_op["prod"]
    prod_flops = prod.get("flops")
    prod_device_flops = prod.get("device_flops")
    self.assertIsInstance(prod_flops, int)
    self.assertIsInstance(prod_device_flops, int)
    self.assertGreater(prod_flops, 0)
    self.assertGreater(prod_device_flops, 0)
    self.assertEqual(
        {
            "bytes_accessed": prod.get("bytes_accessed"),
            "computational_primitive_bitwidth": prod.get(
                "computational_primitive_bitwidth"
            ),
            "input_bitwidths": prod.get("input_bitwidths"),
            "hbm_bytes_read": prod.get("hbm_bytes_read"),
            "hbm_bytes_write": prod.get("hbm_bytes_write"),
        },
        {
            "bytes_accessed": 48,
            "computational_primitive_bitwidth": 0,
            "input_bitwidths": (32, 32),
            "hbm_bytes_read": 32,
            "hbm_bytes_write": 16,
        },
    )
    self.assertEmpty(
        {"input_bitwidths", "hbm_bytes_read", "hbm_bytes_write"}.intersection(
            rows_by_op["lhs"]
        )
    )

  def test_parse_hlo_op_metas_corrupt_file_raises_without_finalizing(self):
    corrupt_path = self.create_tempfile(
        "corrupt.xplane.pb", content=b"corrupt"
    ).full_path
    schema = events_db.Schema()
    collector = _HloOpMetaCollector(events_db.hlo_op_meta_columns(schema))

    with self.assertRaisesRegex(RuntimeError, r"corrupt\.xplane\.pb"):
      events_db.parse_hlo_op_metas_file(corrupt_path, schema, collector)

    self.assertEmpty(collector.rows)
    self.assertEmpty(collector.finalize_statuses)


if __name__ == "__main__":
  absltest.main()
