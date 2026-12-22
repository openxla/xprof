# Copyright 2025 The TensorFlow Authors. All Rights Reserved.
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

"""Tests for the csv_writer module."""

import json
import unittest
from xprof.convert import csv_writer


class TestJsonToCsv(unittest.TestCase):

  def test_valid_json(self):
    json_string = json.dumps({"a": 1, "b": "z", "c": 2})
    expected_csv = "a,b,c\n1,z,2\n"
    self.assertEqual(csv_writer.json_to_csv(json_string), expected_csv)

  def test_valid_json_with_columns_order(self):
    json_string = json.dumps({"a": 1, "b": "z", "c": 2})
    columns_order = ["c", "a", "b"]
    expected_csv = "c,a,b\n2,1,z\n"
    self.assertEqual(
        csv_writer.json_to_csv(json_string, columns_order=columns_order),
        expected_csv,
    )

  def test_valid_json_with_separator(self):
    json_string = json.dumps({"a": 1, "b": "z", "c": 2})
    expected_csv = "a;b;c\n1;z;2\n"
    self.assertEqual(
        csv_writer.json_to_csv(json_string, separator=";"), expected_csv
    )

  def test_empty_json(self):
    json_string = json.dumps({})
    expected_csv = ""
    self.assertEqual(csv_writer.json_to_csv(json_string), expected_csv)

  def test_invalid_json(self):
    json_string = "invalid json"
    with self.assertRaisesRegex(ValueError, "Invalid JSON string"):
      csv_writer.json_to_csv(json_string)

  def test_json_not_a_dict(self):
    json_string = json.dumps([1, 2, 3])
    with self.assertRaisesRegex(
        ValueError, "JSON data must be a single object"
    ):
      csv_writer.json_to_csv(json_string)

  def test_json_with_boolean(self):
    json_string = json.dumps({"a": True, "b": False})
    expected_csv = "a,b\ntrue,false\n"
    self.assertEqual(csv_writer.json_to_csv(json_string), expected_csv)

  def test_invalid_columns_order(self):
    json_string = json.dumps({"a": 1, "b": "z"})
    columns_order = ["a", "b", "c"]
    with self.assertRaisesRegex(
        ValueError, "columns_order must be a list of all column IDs"
    ):
      csv_writer.json_to_csv(json_string, columns_order=columns_order)

  def test_json_with_none_value(self):
    json_string = json.dumps({"a": 1, "b": None})
    expected_csv = "a,b\n1,\n"
    self.assertEqual(csv_writer.json_to_csv(json_string), expected_csv)

  def test_valid_json_list_input(self):
    """Test standard input structure: a list containing one data dictionary."""
    input_data = [{
        "cols": [{"label": "Rank"}, {"label": "Op"}],
        "rows": [{"c": [{"v": 1.0}, {"v": "Add"}]}]
    }]
    result = csv_writer.json_to_csv_string(input_data)
    # Expect quoted values because of csv.QUOTE_ALL
    expected = '"Rank","Op"\n"1.0","Add"\n'
    self.assertEqual(result, expected)

  def test_byte_string_input(self):
    """Test that byte strings (b'...') are correctly decoded and parsed."""
    input_bytes = b'[{"cols":[{"label":"ID"}],"rows":[{"c":[{"v":"A1"}]}]}]'
    result = csv_writer.json_to_csv_string(input_bytes)
    expected = '"ID"\n"A1"\n'
    self.assertEqual(result, expected)

  def test_handle_multiline_stack_traces(self):
    """Test that quoting correctly handles newlines within a cell."""
    multiline_val = "line1\nline2"
    input_data = {
        "cols": [{"label": "Trace"}],
        "rows": [{"c": [{"v": multiline_val}]}]
    }
    result = csv_writer.json_to_csv_string(input_data)
    # The newline should be contained within the double quotes
    expected = '"Trace"\n"line1\nline2"\n'
    self.assertEqual(result, expected)

  def test_missing_cols_error(self):
    """Test that the function returns an error string if 'cols' is missing."""
    input_data = [{"invalid": "data"}]
    with self.assertRaisesRegex(ValueError, "Data format not suitable"):
      csv_writer.json_to_csv_string(input_data)

  def test_invalid_json_string(self):
    """Test behavior when an unparseable string is provided."""
    with self.assertRaisesRegex(ValueError, "Invalid JSON string"):
      csv_writer.json_to_csv_string("{ invalid json ]")

  def test_none_and_missing_values(self):
    """Test that null values in JSON are converted to empty quoted strings."""
    input_data = {
        "cols": [{"label": "Value"}],
        "rows": [{"c": [{"v": None}]}, {"c": []}]
    }
    result = csv_writer.json_to_csv_string(input_data)
    # Row 1 is empty string, Row 2 is empty list resulting in no row writer call
    # (per your logic)
    expected = '"Value"\n""\n'
    self.assertEqual(result, expected)

  def test_formatted_null_values(self):
    """Test that null values with a formatted field emit the formatted value."""
    input_data = {
        "cols": [
            {"label": "HostStall"},
            {"label": "RequiredBandwidth"},
            {"label": "Unformatted"},
            {"label": "NullFormatted"},
        ],
        "rows": [{
            "c": [
                {"v": None, "f": "-"},
                {"v": None, "f": "Infinity"},
                {"v": None},
                {"v": None, "f": None},
            ]
        }],
    }
    result = csv_writer.json_to_csv_string(input_data)
    expected = (
        '"HostStall","RequiredBandwidth","Unformatted","NullFormatted"\n'
        '"\'-","Infinity","",""\n'
    )
    self.assertEqual(result, expected)

  def test_empty_list(self):
    """Test that an empty list returns an empty string."""
    self.assertEqual(csv_writer.json_to_csv_string([]), "")

  def test_multi_table_selection_by_table_index(self):
    input_data = [
        {
            "cols": [{"label": "Op"}],
            "rows": [{"c": [{"v": "IDLE"}]}, {"c": [{"v": "Add"}]}],
        },
        {
            "cols": [{"label": "Op"}],
            "rows": [{"c": [{"v": "Add"}]}],
        },
    ]
    self.assertEqual(
        csv_writer.json_to_csv_string(input_data),
        '"Op"\n"IDLE"\n"Add"\n',
    )
    self.assertEqual(
        csv_writer.json_to_csv_string(input_data, table_index=0),
        '"Op"\n"IDLE"\n"Add"\n',
    )
    self.assertEqual(
        csv_writer.json_to_csv_string(input_data, table_index=1),
        '"Op"\n"Add"\n',
    )

  def test_invalid_or_out_of_range_table_index_raises_error(self):
    multi_table = [
        {"cols": [{"label": "A"}], "rows": []},
        {"cols": [{"label": "B"}], "rows": []},
    ]
    single_table = {"cols": [{"label": "A"}], "rows": []}

    for payload, bad_index in (
        (multi_table, -1),
        (multi_table, 2),
        (multi_table, True),
        (multi_table, "1"),
        (multi_table, 1.0),
        (single_table, 1),
        ([], 1),
    ):
      with self.subTest(payload=payload, bad_index=bad_index):
        with self.assertRaises(csv_writer.InvalidCsvDataError):
          csv_writer.json_to_csv_string(payload, table_index=bad_index)

  def test_null_rows_row_objects_and_cells_are_tolerated(self):
    for payload in (
        '{"cols":[{"id":"a","label":"A"}],"rows":null}',
        '{"cols":[{"id":"a","label":"A"}],"rows":[null]}',
        '{"cols":[{"id":"a","label":"A"}],"rows":[{"c":null}]}',
    ):
      with self.subTest(payload=payload):
        self.assertEqual(csv_writer.json_to_csv_string(payload), '"A"\n')

  def test_null_cols_raises_invalid_csv_data_error(self):
    with self.assertRaisesRegex(
        csv_writer.InvalidCsvDataError, "Data format not suitable"
    ):
      csv_writer.json_to_csv_string('{"cols":null,"rows":[]}')

  def test_invalid_utf8_and_json_raise_plain_value_error(self):
    for bad_input, expected_msg in (
        (b"\xff\xfe", "Invalid UTF-8 bytes"),
        ("{bad json", "Invalid JSON string"),
    ):
      with self.subTest(bad_input=bad_input):
        with self.assertRaisesRegex(ValueError, expected_msg) as ctx:
          csv_writer.json_to_csv_string(bad_input)
        self.assertIs(type(ctx.exception), ValueError)

  def test_null_column_entries_and_null_label_fallback_to_id(self):
    payload = {
        "cols": [None, {"id": "col_a", "label": None}, {"id": "col_b"}],
        "rows": [{"c": [None, {"v": 1}, {"v": 2}]}],
    }
    self.assertEqual(
        csv_writer.json_to_csv_string(payload),
        '"","col_a","col_b"\n"","1","2"\n',
    )

  def test_formatted_hex_cells_preserve_exact_hex_without_breaking_non_hex(
      self,
  ):
    payload = {
        "cols": [
            {"label": "Counter"},
            {"label": "Value (Hex)"},
            {"label": "Data Transmitted Size"},
            {"label": "Formatted Only"},
        ],
        "rows": [
            {
                "c": [
                    {"v": "cycle_count"},
                    {"v": 1750000.0, "f": "0x1ab3f0"},
                    {"v": 1048576.0, "f": "1.00 MiB"},
                    {"f": "label_only"},
                ]
            },
            {
                "c": [
                    {"v": "max_u64"},
                    {
                        "v": float(0xFFFFFFFFFFFFFFFF),
                        "f": "0xffffffffffffffff",
                    },
                    {"v": 123.0, "f": "0x1234\n"},
                    {"v": None, "f": "fallback_value"},
                ]
            },
        ],
    }
    expected = (
        '"Counter","Value (Hex)","Data Transmitted Size","Formatted Only"\n'
        '"cycle_count","0x1ab3f0","1048576.0","label_only"\n'
        '"max_u64","0xffffffffffffffff","123.0","fallback_value"\n'
    )
    self.assertEqual(csv_writer.json_to_csv_string(payload), expected)

  def test_select_table_returns_expected_table_or_none(self):
    table0 = {"cols": [{"label": "A"}], "rows": []}
    table1 = {"cols": [{"label": "B"}], "rows": []}

    self.assertIs(csv_writer._select_table(table0, 0), table0)
    self.assertIs(csv_writer._select_table([table0, table1], 0), table0)
    self.assertIs(csv_writer._select_table([table0, table1], 1), table1)
    self.assertIsNone(csv_writer._select_table([], 0))

  def test_select_table_rejects_invalid_index_or_non_table(self):
    table0 = {"cols": [{"label": "A"}], "rows": []}

    for payload, index, msg_regex in (
        (table0, -1, r"Invalid table_index"),
        (table0, True, r"Invalid table_index"),
        ([], 1, r"empty table list"),
        ([table0], 1, r"available tables: 0\.\.0"),
        (table0, 1, r"only 1 table available"),
        ({"rows": []}, 0, r"missing 'cols'"),
        ({"byProgram": {}}, 1, r"missing 'cols'"),
        ("not_a_table", 0, r"missing 'cols'"),
    ):
      with self.subTest(payload=payload, index=index):
        with self.assertRaisesRegex(csv_writer.InvalidCsvDataError, msg_regex):
          csv_writer._select_table(payload, index)

  def test_neutralizes_formula_prefixes_on_strings_and_headers(self):
    payload = {
        "cols": [
            {"label": "=H1"},
            {"id": "+col_id", "label": None},
            {"label": "-hdr"},
            {"label": "@hdr"},
            {"label": "\thdr"},
            {"label": "\rhdr"},
            {"label": "Safe"},
        ],
        "rows": [
            {
                "c": [
                    {"v": "=SUM(A1:A2)"},
                    {"v": "+1+1"},
                    {"v": "-2+3"},
                    {"v": "@SUM(1)"},
                    {"v": "\tcmd"},
                    {"v": "\rcmd"},
                    {"v": "a=b"},
                ]
            },
            {
                "c": [
                    {"v": None, "f": "=IMPORT()"},
                    {"v": None, "f": "-"},
                    {"v": -42},
                    {"v": -3.5},
                    {"v": 0},
                    {"v": True},
                    {"v": ""},
                ]
            },
        ],
    }
    expected = (
        '"\'=H1","\'+col_id","\'-hdr","\'@hdr","\'\thdr","\'\rhdr",'
        '"Safe"\n'
        '"\'=SUM(A1:A2)","\'+1+1","\'-2+3","\'@SUM(1)","\'\tcmd",'
        '"\'\rcmd","a=b"\n'
        '"\'=IMPORT()","\'-","-42","-3.5","0","True",""\n'
    )
    self.assertEqual(csv_writer.json_to_csv_string(payload), expected)

  def test_neutralizes_whitespace_prefixed_formula_payloads(self):
    payload = {
        "cols": [
            {"label": " =H1"},
            {"label": "\n=H2"},
            {"label": "  -H3"},
            {"label": " safe"},
        ],
        "rows": [{
            "c": [
                {"v": " =HYPERLINK(\"http://example.com\")"},
                {"v": "\n=IMPORTXML(\"http://example.com\")"},
                {"v": "  +cmd"},
                {"v": " safe value"},
            ]
        }],
    }
    expected = (
        '"\' =H1","\'\n=H2","\'  -H3"," safe"\n'
        '"\' =HYPERLINK(""http://example.com"")",'
        '"\'\n=IMPORTXML(""http://example.com"")",'
        '"\'  +cmd"," safe value"\n'
    )
    self.assertEqual(csv_writer.json_to_csv_string(payload), expected)


if __name__ == "__main__":
  unittest.main()
