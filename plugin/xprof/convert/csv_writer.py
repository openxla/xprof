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

"""Converts data between different formats."""

import csv
import io
import json
import re
from typing import Any, List, Optional

_HEX_STRING_RE = re.compile(r"^0[xX][0-9a-fA-F]+$")
_CSV_FORMULA_CHARS = ("=", "+", "-", "@")
_CSV_FORMULA_PREFIXES = (*_CSV_FORMULA_CHARS, "\t", "\r")


class InvalidCsvDataError(ValueError):
  """Profile JSON payload is not tabular or table_index is invalid."""


def json_to_csv(
    json_string: str,
    columns_order: Optional[List[str]] = None,
    separator: str = ",",
) -> str:
  """Converts a JSON string to a CSV string.

  Args:
    json_string: The JSON string to convert.
    columns_order: Optional. Specifies the order of columns in the output table.
      Specify a list of all column IDs in the order in which you want the table
      created. Note that you must list all column IDs in this parameter, if you
      use it.
    separator: Optional. The separator to use between the values.

  Returns:
    A CSV string representing the data.
    Example result:
     'a','b','c'
     1,'z',2
     3,'w',''

  Raises:
    ValueError: The json_string is not a valid json or is not a single object.
  """
  try:
    data = json.loads(json_string)
  except json.JSONDecodeError as e:
    raise ValueError(f"Invalid JSON string: {e}") from e

  if not isinstance(data, dict):
    raise ValueError("JSON data must be a single object")

  headers = list(data.keys())
  if columns_order is None:
    columns_order = headers

  if not all(col in headers for col in columns_order):
    raise ValueError("columns_order must be a list of all column IDs")

  if not columns_order:
    return ""

  csv_buffer = io.StringIO(newline="")
  writer = csv.writer(csv_buffer, delimiter=separator, lineterminator="\n")

  # Write header
  writer.writerow([col for col in columns_order])

  # Write row
  cells_list = []
  for col in columns_order:
    value = ""
    if col in data:
      value = data.get(col)
      if value is not None:
        if isinstance(value, bool):
          value = "true" if value else "false"
        else:
          value = str(value)
    cells_list.append(value)
  writer.writerow(cells_list)

  return csv_buffer.getvalue()


def _format_csv_scalar(value: Any) -> str:
  """Formats a non-None scalar for CSV, neutralizing leading formula chars."""
  if isinstance(value, (int, float)) and not isinstance(value, bool):
    return str(value)
  text = str(value)
  if text.startswith(_CSV_FORMULA_PREFIXES) or text.lstrip().startswith(
      _CSV_FORMULA_CHARS
  ):
    return f"'{text}"
  return text


def _column_header(col: Any) -> str:
  """Extracts a column header label from a GViz DataTable column dict."""
  if not isinstance(col, dict):
    return ""
  label = col.get("label")
  if label is not None:
    return _format_csv_scalar(label)
  col_id = col.get("id")
  return "" if col_id is None else _format_csv_scalar(col_id)


def _format_cell_value(cell: Any) -> str:
  """Extracts a CSV cell string, preserving exact hex formatted values."""
  if not isinstance(cell, dict):
    return ""
  formatted = cell.get("f")
  if isinstance(formatted, str) and _HEX_STRING_RE.fullmatch(formatted):
    return formatted
  val = cell.get("v")
  if val is not None:
    return _format_csv_scalar(val)
  if formatted is not None:
    return _format_csv_scalar(formatted)
  return ""


def _select_table(data: Any, table_index: int) -> dict[str, Any] | None:
  """Selects and validates a single GViz DataTable from parsed JSON data.

  Args:
    data: Parsed JSON payload (a single table dict or a list of table dicts).
    table_index: Zero-based table index to select.

  Returns:
    The selected DataTable dict containing a `cols` list, or None if `data` is
    an empty list and `table_index` is 0.

  Raises:
    InvalidCsvDataError: If `table_index` is invalid/out of range or the
      selected entry is not a DataTable dict with a `cols` list.
  """
  if (
      isinstance(table_index, bool)
      or not isinstance(table_index, int)
      or table_index < 0
  ):
    raise InvalidCsvDataError(
        f"Invalid table_index: {table_index!r}. Must be a non-negative integer."
    )

  if isinstance(data, list):
    if not data:
      if table_index == 0:
        return None
      raise InvalidCsvDataError(
          f"table_index {table_index} out of range for empty table list"
      )
    if table_index >= len(data):
      raise InvalidCsvDataError(
          f"table_index {table_index} out of range "
          f"(available tables: 0..{len(data) - 1})"
      )
    data = data[table_index]
  elif isinstance(data, dict):
    if not isinstance(data.get("cols"), list):
      raise InvalidCsvDataError(
          "Data format not suitable for CSV (missing 'cols')"
      )
    if table_index != 0:
      raise InvalidCsvDataError(
          f"table_index {table_index} out of range (only 1 table available)"
      )
    return data

  if not isinstance(data, dict) or not isinstance(data.get("cols"), list):
    raise InvalidCsvDataError(
        "Data format not suitable for CSV (missing 'cols')"
    )
  return data


def json_to_csv_string(json_data: Any, table_index: int = 0) -> str:
  """Converts profile JSON to CSV using strict quoting to handle stack traces.

  Args:
    json_data: Profile DataTable JSON (bytes, str, dict, or list of dicts).
    table_index: Zero-based index selecting a table when `json_data` is a list
      of tables. Defaults to 0.

  Returns:
    A CSV-formatted string with all fields quoted.

  Raises:
    InvalidCsvDataError: If `table_index` is invalid/out of range or the
      payload is not a tabular GViz DataTable.
    ValueError: If `json_data` contains invalid UTF-8 bytes or malformed JSON.
  """
  if isinstance(json_data, (bytes, bytearray)):
    try:
      json_data = json_data.decode("utf-8")
    except UnicodeDecodeError as e:
      raise ValueError(f"Invalid UTF-8 bytes: {e}") from e

  try:
    data = json.loads(json_data) if isinstance(json_data, str) else json_data
  except json.JSONDecodeError as e:
    raise ValueError(f"Invalid JSON string: {e}") from e

  table = _select_table(data, table_index)
  if table is None:
    return ""

  csv_buffer = io.StringIO()
  writer = csv.writer(
      csv_buffer,
      delimiter=",",
      quoting=csv.QUOTE_ALL,
      lineterminator="\n",
  )

  headers = [_column_header(col) for col in table["cols"]]
  writer.writerow(headers)

  rows = table.get("rows")
  if isinstance(rows, list):
    for row in rows:
      if not isinstance(row, dict):
        continue
      cells = row.get("c")
      if not isinstance(cells, list):
        continue
      row_values = [_format_cell_value(cell) for cell in cells]
      if row_values:
        writer.writerow(row_values)

  return csv_buffer.getvalue()
