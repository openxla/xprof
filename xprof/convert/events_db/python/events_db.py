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
"""Events DB Python API for high-performance accelerator trace analysis.

Record Consumer Semantics & Lifecycle (Transient Record Views):
  When consuming streamed events (via `RecordConsumerRef` or callbacks passed
  to trace parsers), the `Record` instance passed to `consume(record)` is a
  transient, non-owning view directly referencing memory managed by the C++
  parser.

  - Parser Ownership & Memory Reuse:
    To maximize parsing throughput and avoid allocation churn across millions
    of events, the C++ parser retains ownership of the underlying `Record`
    buffer and reuses it across iterations.

  - Lifetime & Cross-Thread Invalidation Warning:
    Consumers MUST NOT retain references or pointers to the `Record` after the
    callback returns, nor pass the `Record` instance to other threads (e.g.
    `threading.Thread`, `queue.Queue`, or thread pools). Doing so causes data
    races, memory corruption, or segmentation faults when the parser clears,
    reuses, or destructs the underlying C++ record:

      ```py
      # DANGEROUS: Storing raw `Record` instances retains transient views!
      def bad_consumer(record: events_db.Record):
        records_list.append(record)  # BUG: Cleared/mutated on next iteration!
        background_queue.put(record)  # BUG: Not thread-safe! Data race!
      ```

  - Safe Usage:
    Extract required field values or copy needed data into independent Python
    structures (such as `dict`, `tuple`, or dataclasses) during the callback:

      ```py
      # SAFE: Extract field values into independent Python objects
      def safe_consumer(record: events_db.Record):
        records_list.append({
            name_field: record[name_field],
            dur_field: record[dur_field],
            tensors_field: tuple(record[tensors_field]),
        })
      ```

Parquet Exporting & Streaming:
  Events DB provides `ParquetRecordConsumer` for streaming trace events
  directly to Apache Parquet files without materializing intermediate records
  in Python.

  - Direct Zero-GIL C++ Streaming:
    When passed to `parse_xspace_file`, `parse_xspace_bytes`,
    `parse_perf_counters_file`, `parse_perf_counters_bytes`,
    `parse_hlo_op_metas_file`, or `parse_hlo_op_metas_bytes`, the C++ parser
    detects `ParquetRecordConsumer` and streams records directly into batched
    Parquet row groups across multiple worker threads without acquiring the
    Python GIL.

    ```py
    schema = events_db.Schema()
    events_db.parse_xspace_file(
        "trace.xplane.pb",
        schema,
        events_db.ParquetRecordConsumer(
            schema,
            "trace.parquet",
            events_db.ParquetExportOptions(
                batch_size=65536,
                compression_type=events_db.ArrowCompressionType.SNAPPY)))
    ```

  - Choosing Columns:
    `ParquetRecordConsumer(schema, ...)` always writes the standard trace-event
    columns, so use it only with `parse_xspace_file` and `parse_xspace_bytes`.
    Performance counter and HLO operation metadata records use different
    fields: to export them, pass `perf_counter_columns(schema)` or
    `hlo_op_meta_columns(schema)` instead of `schema`. Otherwise parsing
    succeeds but the file has the trace-event columns, almost all of them null.

    ```py
    schema = events_db.Schema()
    events_db.parse_perf_counters_file(
        "trace.xplane.pb",
        schema,
        events_db.ParquetRecordConsumer(
            events_db.perf_counter_columns(schema), "perf_counters.parquet"))
    ```

    For HLO operation metadata, prefer
    `pywrap_events_db_c_api.xspace_to_parquet_tables` or
    `pywrap_events_db_c_api.HloOpsParquetWriter` (or C++
    `HloOpMetaParquetExportOptions`), which configure streaming buffered row
    groups, a 64 MiB dictionary limit, and disabled statistics. Calling
    `ParquetRecordConsumer(hlo_op_meta_columns(schema), ...)` directly uses
    default unbuffered settings (1 MiB dictionary limit, statistics enabled,
    one row group per batch), which produces substantially larger files on wide
    profiles and fails with an error if a single batch exceeds 2 GiB per column;
    if you construct it directly, pass a small
    `batch_size` such as `128`. Streaming multiple hosts with `finalize=False`
    does not perform cross-file `program_id` deduplication.

    ```py
    schema = events_db.Schema()
    events_db.parse_hlo_op_metas_file(
        "trace.xplane.pb",
        schema,
        events_db.ParquetRecordConsumer(
            events_db.hlo_op_meta_columns(schema),
            "hlo_ops.parquet",
            events_db.ParquetExportOptions(batch_size=128)))
    ```
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

from xprof.convert.events_db.python import pywrap_events_db
from xprof.convert.events_db.python import pywrap_events_db_c_api

# Re-export core C++ classes, enums, and parser functions
# go/keep-sorted start
ArrowCompressionType = pywrap_events_db_c_api.ArrowCompressionType
ColumnSpec = pywrap_events_db.ColumnSpec
FieldIndex = pywrap_events_db.FieldIndex
FieldType = pywrap_events_db.FieldType
ParquetExportOptions = pywrap_events_db_c_api.ParquetExportOptions
ParquetRecordConsumer = pywrap_events_db.ParquetRecordConsumer
ParseStatus = pywrap_events_db.ParseStatus
Record = pywrap_events_db.Record
RecordConsumerRef = pywrap_events_db.RecordConsumerRef
Schema = pywrap_events_db.Schema
StepControl = pywrap_events_db.StepControl
hlo_op_meta_columns = pywrap_events_db.hlo_op_meta_columns
parse_hlo_op_metas_bytes = pywrap_events_db.parse_hlo_op_metas_bytes
parse_hlo_op_metas_file = pywrap_events_db.parse_hlo_op_metas_file
parse_perf_counters_bytes = pywrap_events_db.parse_perf_counters_bytes
parse_perf_counters_file = pywrap_events_db.parse_perf_counters_file
parse_xspace_bytes = pywrap_events_db.parse_xspace_bytes
parse_xspace_file = pywrap_events_db.parse_xspace_file
perf_counter_columns = pywrap_events_db.perf_counter_columns
trace_event_columns = pywrap_events_db.trace_event_columns
# go/keep-sorted end

FieldValue: TypeAlias = (
    None
    | bool
    | int
    | float
    | str
    | Sequence[int]
    | Sequence[float]
    | Sequence[str]
)
"""Type alias for any supported field value in an Events DB `Record`.

Type Conversion (Untyped Python to Strongly-Typed C++):
  Python is dynamically typed and represents all integers as arbitrary-precision
  `int` objects and all sequences as heterogeneous containers (e.g., `list` or
  `tuple`). In contrast, the underlying C++ `Record` stores values in a strictly
  typed object supporting specific scalar widths (`bool`, `int32_t`, `uint32_t`,
  `int64_t`, `uint64_t`, `double`, `std::string`) and homogeneous sequences of
  these types.

  When using generic assignment (`record[field] = val` or
  `record.set(field, val)`), the type is inferred using default mappings:
  - Scalar integers map to `int64_t` (or `uint64_t` if >= 2**63).
  - Floats map to `double`.
  - Homogeneous integer sequences map to sequences of `int64_t`.
  - Homogeneous float sequences map to sequences of `double`.
  - Homogeneous string sequences map to sequences of `std::string`.
  - Empty sequences default to sequences of `int64_t`.

  Explicit Typed Setters:
  Because generic assignment cannot infer narrower integer types (such as
  `int32_t` or `uint32_t`), and incurs dynamic element-inspection overhead for
  sequences, `Record` provides explicit typed setter methods. These allow
  direct specification of the underlying C++ storage type to optimize memory
  and performance:
  - Scalars: `set_bool`, `set_int32`, `set_uint32`, `set_int64`, `set_uint64`,
    `set_double`, `set_string`
  - Sequences: `set_int32_sequence`, `set_uint32_sequence`,
    `set_int64_sequence`, `set_uint64_sequence`, `set_double_sequence`,
    `set_string_sequence`

Repeated Field Semantics (Zero-Copy Sequence Views):
  When reading repeated fields (i.e., `Sequence[int]`, `Sequence[float]`, or
  `Sequence[str]`), the returned object is a read-only, zero-copy view directly
  into the underlying C++ memory.

  - Complexity: Supports true O(1) constant-time random access (`__getitem__`)
    and O(1) length calculation (`__len__`).

  - Lifetime & Invalidation Warning:
    The view's underlying memory is tied to the parent `Record`. While Python's
    garbage collector ensures the parent `Record` remains alive as long as the
    view exists, mutative operations on the `Record` (such as overwriting the
    field or calling `record.clear()`) destroy or reallocate the C++ underlying
    memory. Dereferencing a view after modifying that field causes undefined
    behavior or segmentation faults:

      ```py
      tensors = record[input_tensors]  # Zero-copy view into C++ container

      # DANGEROUS: Overwriting the field destroys the C++ container!
      record[input_tensors] = ["new_tensor"]  # or: record.clear()

      # CRASH / UNDEFINED BEHAVIOR: Dereferencing dangling C++ memory
      print(tensors[0])
      ```

  - Safe Usage:
    Treat returned sequence views as transient. If values must be retained
    while modifying the parent `Record`, explicitly copy elements into an
    independent Python `tuple` or `list`:

      ```py
      # SAFE: Create an independent Python copy before modifying record
      safe_tensors = tuple(record[input_tensors])

      record[input_tensors] = ["new_tensor"]
      print(safe_tensors[0])  # Safe: safe_tensors is an independent copy
      ```
"""

__all__ = [
    # go/keep-sorted start
    "ArrowCompressionType",
    "ColumnSpec",
    "FieldIndex",
    "FieldType",
    "FieldValue",
    "ParquetExportOptions",
    "ParquetRecordConsumer",
    "ParseStatus",
    "Record",
    "RecordConsumerRef",
    "Schema",
    "StepControl",
    "hlo_op_meta_columns",
    "parse_hlo_op_metas_bytes",
    "parse_hlo_op_metas_file",
    "parse_perf_counters_bytes",
    "parse_perf_counters_file",
    "parse_xspace_bytes",
    "parse_xspace_file",
    "perf_counter_columns",
    "trace_event_columns",
    # go/keep-sorted end
]
