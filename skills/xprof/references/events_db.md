# `create_events_db` & `query_events_db` Reference

The XProf Events Database stores timeline events, HLO op metadata, and
performance counters from a local trace as three DuckDB SQL views: `Events`,
`HloOpMeta`, and `PerfCounter`.

This reference covers:

1.  [Pre-warming / Materializing the Events DB (`create_events_db`)](#1-pre-warming-materializing-the-events-db-create_events_db)
2.  [Querying the Events DB via SQL (`query_events_db`)](#2-querying-the-events-db-via-sql-query_events_db)
3.  [`Events` Table Schema Reference](#3-events-table-schema-reference)
4.  [`HloOpMeta` Table Schema](#4-hloopmeta-table-schema)
5.  [`PerfCounter` Table Schema](#5-perfcounter-table-schema)
6.  [SQL Query Examples](#6-sql-query-examples)
7.  [Analytical Advice](#7-analytical-advice)

## Prerequisites

-   You must have a `<logdir>`, a specific run directory, or a direct path to a
    single `.xplane.pb` / `.xspace.pb` trace file.
-   **Single-trace constraint**: Multi-file Events DB generation is not yet
    supported. If a run directory contains multiple `.xplane.pb` files (for
    example, multi-worker traces), pass the path to a specific `.xplane.pb` file
    directly.

--------------------------------------------------------------------------------

## 1. Pre-warming / Materializing the Events DB (`create_events_db`)

Materializing the Events DB from large `.xplane.pb` traces can take noticeable
time. **Do not block your main execution thread waiting for generation.**

Delegate `create_events_db` to a background subagent (or background task) to
prepare the cached Events DB ahead of time:

```bash
xprof create_events_db <logdir_or_trace_path> [--bypass_cache]
```

### Arguments

-   `<logdir_or_trace_path>`: Log directory, run directory, or direct path to a
    `.xplane.pb` / `.xspace.pb` file.
-   `--bypass_cache` (optional): Force regeneration of the cached Events DB even
    if it already exists (default: `False`).

### Return Payload

Returns a JSON object with:

-   `"path"`: Absolute path to the cached `events.parquet` file. The sibling
    `hlo_ops.parquet` (`HloOpMeta`) and `perf_counters.parquet` (`PerfCounter`)
    files are written beside it in the same cache directory. Empty tables are
    still written as 0-row Parquet files that keep their full schema.
-   `"skipped"`: `true` if all three cached files already existed and generation
    was skipped; `false` if they were freshly generated.

--------------------------------------------------------------------------------

## 2. Querying the Events DB via SQL (`query_events_db`)

Run a single read-only `SELECT` query (DuckDB SQL dialect) against the `Events`,
`HloOpMeta`, and `PerfCounter` views using `--query`:

```bash
xprof query_events_db <logdir_or_trace_path> \
  --query="SELECT COUNT(*) AS total_events FROM Events" \
  [--bypass_cache]
```

Or, when passing `--logdir` as a flag (or when a default logdir is already
configured):

```bash
xprof query_events_db \
  --logdir=<logdir_or_trace_path> \
  --query="SELECT COUNT(*) AS total_events FROM Events"
```

### Execution & Caching Behavior

1.  **Pre-registered Views**: `query_events_db` resolves (or materializes, if
    not yet cached) the Events DB for the trace and registers three SQL views:
    `Events`, `HloOpMeta`, and `PerfCounter`. If a query reports that
    `HloOpMeta` or `PerfCounter` does not exist, upgrade `xprof`.
2.  **Sandboxed Read-Only SQL**: Only a single DuckDB `SELECT` statement is
    allowed (CTEs via `WITH ... SELECT ...` and `FROM Events SELECT ...` syntax
    are supported). DDL/DML statements (`COPY`, `SET`, `ATTACH`, etc.) and
    external filesystem reads are blocked.
3.  **Cached JSON Output**: Query results are saved as a JSON array to a cached
    `.json` file, and the CLI prints a JSON envelope containing the file path:

    ```json
    {
      "path": "/tmp/xprof_cli_cache_user/events_db/<digest>/<query_hash>.json",
      "skipped": false
    }
    ```

4.  **Inspecting Results**: Read the JSON file at `"path"` directly (for
    example, using `jq` or file-viewing tools):

    ```bash
    RESULT_PATH=$(xprof query_events_db /path/to/trace.xplane.pb \
      --query="SELECT COUNT(*) AS total_events FROM Events" | jq -r '.path')
    cat "$RESULT_PATH"
    ```

> **Note**: Passing `--bypass_cache` to `query_events_db` re-executes the SQL
> query and overwrites the cached `.json` result without rebuilding the
> underlying Events DB. To rebuild the Events DB itself, run
> `xprof create_events_db <logdir_or_trace_path> --bypass_cache`.

--------------------------------------------------------------------------------

## 3. `Events` Table Schema Reference

Each row in `Events` represents a recorded trace event. All 31 columns listed
below are always present in the `Events` table schema; if a field is not
populated for a given event, its value in that row is `NULL`.

### Identity & Placement Columns

-   `device` (`VARCHAR`): Device or host identifier (for example, `"cpu:0"`,
    `"gpu:0"`, `"TPU:0"`, `"TPU:0 SparseCore 0"`). Leading `"/device:"` prefixes
    on TPU planes are stripped automatically.
-   `category` (`VARCHAR`): Event category or timeline line name (`"host"` for
    CPU host events, `"device"` for GPU stream events, or the XLine name such as
    `"XLA Ops"`, `"XLA Modules"`, and `"Steps"` on TPU/XLA lines).
-   `step` (`VARCHAR`): Training or execution step name (for example,
    `"step:0"` on TPU or the group metadata step name on CPU/GPU).
-   `stream_id` (`UINTEGER`): Stream / XLine identifier on device planes (`NULL`
    on CPU host events).
-   `thread_id` (`UINTEGER`): CPU host thread ID (`NULL` on device events).
-   `thread_name` (`VARCHAR`): CPU host thread display name.
-   `correlation_id` (`UINTEGER`): Launch correlation ID linking a host runtime
    launch event to its corresponding device execution event.

### Timing Columns (Nanoseconds)

-   `start_ns` (`UBIGINT`): Event start timestamp in nanoseconds.
-   `end_ns` (`UBIGINT`): Event end timestamp in nanoseconds (
    `end_ns - start_ns` is the total inclusive wall-clock duration).
-   `self_time_ns` (`UBIGINT`): Event self-time in nanoseconds (duration
    excluding nested child events on hierarchical lines such as TPU TensorCore).

### Operation, HLO & Source Attribution Columns

-   `hlo_op` (`VARCHAR`): XLA HLO operation name (`DisplayName`, falling back to
    the raw `XEvent` `Name` when no display name is set, on TPU `"XLA Ops"`,
    `"Sparse Core Ops"`, and `"TEC 0"`..`"TEC 15"`, or innermost HLO op on GPU).
-   `hlo_module` (`VARCHAR`): HLO module name. TPU traces use
    `<module_name>(<program_id>)`. GPU traces use the bare module name without
    `(<program_id>)`.
-   `hlo_fingerprint` (`UBIGINT`): 64-bit fingerprint of the HLO instruction's
    canonical text representation. Matches `HloOpMeta.op_fingerprint`.
-   `tf_op_name` (`VARCHAR`): Framework-level operation name (for example, JAX
    or TensorFlow op scope).
-   `tf_op_type` (`VARCHAR`): Framework-level operation type.
-   `kernel_name` (`VARCHAR`): Raw event name (`TraceMe` name on CPU, CUDA
    kernel name on GPU, or raw `XEvent` name / `"step:..."` / `"HLO Module:..."`
    marker on TPU).
-   `kernel_details` (`VARCHAR`): GPU kernel launch configuration (grid/block
    dimensions, registers, shared memory).
-   `source_line` (`VARCHAR`): Python/framework user source file and line number
    (`file.py:line`).

### Cost, Tensor & Trace Argument Columns

-   `flops` (`UBIGINT`): Estimated FLOPs from the XLA compiler's cost analysis.
-   `memory_accessed` (`UBIGINT`): Estimated bytes accessed from the XLA
    compiler's cost analysis.
-   `input_tensors` (`VARCHAR[]`): Shapes of the operation's input tensors.
-   `output_tensors` (`VARCHAR[]`): Shapes of the operation's output tensors.
-   `trace_args` (`VARCHAR`): Comma-separated `"key=value"` pairs of additional
    `TraceMe` / event stats not mapped to dedicated columns.
-   `flow` (`UBIGINT`): Async flow ID linking producer and consumer host/DCN
    events (for example, `SendStart` -> `SendFinished`).

### DCN / Multi-Slice Collective Columns

-   `dcn_collective_name` (`VARCHAR`): Collective communication identifier.
-   `dcn_src_slice_id` (`BIGINT`) / `dcn_dst_slice_id` (`BIGINT`): Source and
    destination slice IDs.
-   `dcn_src_logical_device_id` (`BIGINT`) /
    `dcn_dst_logical_device_id` (`BIGINT`): Source and destination logical TPU
    device IDs.
-   `dcn_duration_us` (`UBIGINT`): DCN transfer duration in microseconds.
-   `dcn_payload_size_bytes` (`UBIGINT`): DCN payload size in bytes.

--------------------------------------------------------------------------------

## 4. `HloOpMeta` Table Schema

Each row in `HloOpMeta` describes one HLO instruction from the trace's HLO
metadata. All 25 columns below are always present and nullable (run example 8
for exact column order).

### Identity & Text Columns

-   `module_name` (`VARCHAR`): HLO module name formatted as
    `<module_name>(<program_id>)`.
-   `module_id` (`UBIGINT`): Numeric program ID.
-   `op_fingerprint` (`UBIGINT`): 64-bit instruction fingerprint (matches
    `Events.hlo_fingerprint`). Not unique per op; never join on it alone.
-   `op_name` (`VARCHAR`): HLO instruction name.
-   `dedup_op_name` (`VARCHAR`): Deduplicated HLO instruction name.
-   `op_fulltext` (`VARCHAR`): Full HLO instruction text, truncated at
    10,000,000 bytes with `" [...]"`.

### Framework & Category Columns

-   `tf_op_name` (`VARCHAR`): Framework-level operation name.
-   `tf_op_type` (`VARCHAR`): Framework-level operation type.
-   `source_line` (`VARCHAR`): Source file and line number (`file.py:line`).
-   `op_category` (`VARCHAR`): HLO operation category (for example,
    `loop fusion`, `convolution`, `all-reduce`, or `non-fusion elementwise`).

### Cost Columns

All 11 cost columns are `NULL` on TPU and CPU traces. On GPU traces, the first 7
below can be set; the 4 `cmem_*` and `vmem_*` columns stay `NULL`.

-   `flops` (`UBIGINT`): Estimated FLOPs.
-   `device_flops` (`UBIGINT`): Estimated device FLOPs.
-   `bytes_accessed` (`UBIGINT`): Estimated bytes accessed.
-   `hbm_bytes_read` / `hbm_bytes_write` (`UBIGINT`): Estimated HBM bytes read
    and written (`NULL` when 0 or when the cost analysis does not report them).
-   `computational_primitive_bitwidth` (`UINTEGER`): Bitwidth of the
    computational primitive.
-   `input_bitwidths` (`UINTEGER[]`): Input operand bitwidths (`NULL` when
    empty).
-   `cmem_bytes_read` / `cmem_bytes_write` / `vmem_bytes_read` /
    `vmem_bytes_write` (`UBIGINT`): Always `NULL`.

### Shape & Backend Columns

-   `precision_bits` (`UINTEGER`): Bit width of the output element type (for
    example, 32 for `f32`), rounded up to 8 for sub-byte types (such as `s4`,
    `u4`, and `pred`); `0` when the output is not an array.
-   `input_shapes` (`VARCHAR[]`): Input operand shapes (`NULL` when the op has
    no operands).
-   `output_shapes` (`VARCHAR[]`): Output tensor shape as a 1-element list.
-   `backend_config` (`VARCHAR`): Serialized compiler backend configuration.

--------------------------------------------------------------------------------

## 5. `PerfCounter` Table Schema

Each row in `PerfCounter` is one raw timestamped counter sample. All 8 columns
below are always present and nullable (listed in export order).

-   **Different from `xprof get_perf_counters`**: `PerfCounter` holds counters
    sampled over time, such as power and temperature. `xprof get_perf_counters`
    reads hardware performance counters, which are a different data source, so
    it does not summarize this view. For a summary, use example 7 below.
-   **No `value` column**: At most one of `double_value`, `uint64_value`, or
    `int64_value` is set per row. Example 7 below combines them. Integers
    outside [-2^53, 2^53] can lose precision as `DOUBLE`, so read `uint64_value`
    or `int64_value` directly when exact values matter.

### `PerfCounter` Columns (Export Order)

-   `device` (`VARCHAR`): Device identifier: `"cpu"` for the host (note that
    `Events.device` uses `"cpu:0"`), `"gpu:<id>"`, or the TPU plane name without
    `"/device:"` (for example, `"TPU:0"`).
-   `counter_name` (`VARCHAR`): Counter name.
-   `timestamp_ns` (`BIGINT`): Signed interval start timestamp in nanoseconds
    (unlike `Events.start_ns`, which is `UBIGINT`).
-   `self_time_ns` (`DOUBLE`): Interval duration in nanoseconds (`0.0` for
    instant samples).
-   `double_value` (`DOUBLE`): Floating-point counter value (`NULL` if another
    value type is used).
-   `uint64_value` (`UBIGINT`): Unsigned 64-bit counter value (`NULL` if another
    value type is used).
-   `int64_value` (`BIGINT`): Signed 64-bit counter value (`NULL` if another
    value type is used).
-   `unit` (`VARCHAR`): Counter unit or metric name (for example, `power` or
    `temperature`; may be `""`). Populated on CPU, GPU, and TPU traces.

--------------------------------------------------------------------------------

## 6. SQL Query Examples

Before writing SQL, try the ready-made subcommands. They sum the right column
for one device and category:

-   `xprof events_db_info <trace>` lists the devices and categories of the
    trace, with event counts, self time, and time ranges. Copy `device` and
    `category` values from it. On local traces, `tables` always lists
    `["Events", "HloOpMeta", "PerfCounter"]`; run `SELECT COUNT(*)` to check
    whether a view has rows.
-   `xprof events_db_top_ops <trace> [--device=TPU:0] [--category="XLA Ops"]
    [--order_by=self|inclusive] [--limit=20] [--with_hlo_meta]` lists the ops
    with the most self time on one device and category. Pass `--with_hlo_meta`
    to add `op_category` from `HloOpMeta`.
-   On GPU traces, pass `--device=gpu:0 --category=device`. `--with_hlo_meta`
    then returns `op_category: ""`, because GPU `hlo_module` values have no
    `(<program_id>)`. Use example 6 below instead.

### 1. Top 10 HLO Operations by Device Time per Core

```bash
xprof query_events_db <logdir> --query="
  SELECT
    device,
    hlo_module,
    COALESCE(NULLIF(hlo_op, ''), kernel_name) AS op,
    COUNT(*) AS occurrences,
    SUM(self_time_ns) / 1000.0 AS total_time_us
  FROM Events
  WHERE category = 'XLA Ops'
  GROUP BY device, hlo_module, op
  ORDER BY total_time_us DESC
  LIMIT 10
"
```

This query is for TPU traces. On GPU traces, `device` is `gpu:0`, `gpu:1`,
and so on, and HLO ops are on `category = 'device'`: the GPU `XLA Ops` rows
only set `kernel_name`. To look at one core, add `AND device = '<device>'` with
a value from `xprof events_db_info`.

### 2. Per-Step Duration and Event Count Breakdown

```bash
xprof query_events_db <logdir> --query="
  SELECT
    device,
    step,
    (MAX(end_ns) - MIN(start_ns)) / 1e6 AS step_span_ms,
    COUNT(*) AS num_events
  FROM Events
  WHERE step IS NOT NULL
  GROUP BY device, step
  ORDER BY device, step
"
```

### 3. Latency Distribution (Min, P50, P99) Across Repetitions of an HLO Op

Use DuckDB's `QUANTILE_CONT` function for percentile calculations:

```bash
xprof query_events_db <logdir> --query="
  SELECT
    hlo_op,
    COUNT(*) AS n,
    MIN(self_time_ns) / 1000.0 AS min_us,
    QUANTILE_CONT(self_time_ns / 1000.0, 0.50) AS p50_us,
    QUANTILE_CONT(self_time_ns / 1000.0, 0.99) AS p99_us
  FROM Events
  WHERE category = 'XLA Ops'
    AND hlo_op != ''
  GROUP BY hlo_op
  HAVING COUNT(*) > 1
  ORDER BY p99_us DESC
  LIMIT 10
"
```

### 4. Source Code Provenance for High-Cost HLO Operations

```bash
xprof query_events_db <logdir> --query="
  SELECT
    hlo_op,
    source_line,
    SUM(self_time_ns) / 1000.0 AS total_time_us,
    SUM(flops) AS total_flops,
    SUM(memory_accessed) AS total_bytes
  FROM Events
  WHERE category = 'XLA Ops'
    AND source_line != ''
  GROUP BY hlo_op, source_line
  ORDER BY total_time_us DESC
  LIMIT 10
"
```

### 5. Join `Events` with `HloOpMeta` (TPU)

Aggregate `Events` first and deduplicate `HloOpMeta` by
`(module_name, op_name)`:

```bash
xprof query_events_db <logdir> --query="
  WITH Ops AS (
    SELECT
      hlo_module,
      hlo_op,
      COUNT(*) AS occurrences,
      SUM(self_time_ns) / 1000.0 AS total_time_us
    FROM Events
    WHERE device = 'TPU:0'
      AND category = 'XLA Ops'
      AND hlo_op != ''
    GROUP BY hlo_module, hlo_op
  ),
  Meta AS (
    SELECT
      module_name,
      op_name,
      op_category,
      tf_op_type
    FROM HloOpMeta
    QUALIFY
      ROW_NUMBER() OVER (
        PARTITION BY module_name, op_name
        ORDER BY module_id, op_fingerprint
      ) = 1
  )
  SELECT
    Ops.hlo_module,
    Ops.hlo_op,
    Meta.op_category,
    Meta.tf_op_type,
    Ops.occurrences,
    Ops.total_time_us
  FROM Ops
  LEFT JOIN Meta
    ON Meta.module_name = Ops.hlo_module
    AND Meta.op_name = Ops.hlo_op
  ORDER BY Ops.total_time_us DESC
  LIMIT 10
"
```

### 6. Join `Events` with `HloOpMeta` (GPU)

On GPU traces, `Events.hlo_module` omits `(<program_id>)`. Join deduplicated
`HloOpMeta` on `(op_fingerprint, op_name)` instead, and skip rows where
`hlo_fingerprint` is `NULL` or `0`. Never join on `op_fingerprint` alone:

```bash
xprof query_events_db <logdir> --query="
  WITH Ops AS (
    SELECT
      hlo_fingerprint,
      hlo_op,
      COUNT(*) AS occurrences,
      SUM(self_time_ns) / 1000.0 AS total_time_us
    FROM Events
    WHERE device = 'gpu:0'
      AND category = 'device'
      AND hlo_fingerprint != 0
      AND hlo_op != ''
    GROUP BY hlo_fingerprint, hlo_op
  ),
  Meta AS (
    SELECT
      op_fingerprint,
      op_name,
      op_category,
      flops,
      bytes_accessed
    FROM HloOpMeta
    QUALIFY
      ROW_NUMBER() OVER (
        PARTITION BY op_fingerprint, op_name
        ORDER BY module_id, module_name
      ) = 1
  )
  SELECT
    CAST(Ops.hlo_fingerprint AS VARCHAR) AS hlo_fingerprint,
    Ops.hlo_op,
    Meta.op_category,
    Meta.flops,
    Meta.bytes_accessed,
    Ops.occurrences,
    Ops.total_time_us
  FROM Ops
  LEFT JOIN Meta
    ON Meta.op_fingerprint = Ops.hlo_fingerprint
    AND Meta.op_name = Ops.hlo_op
  ORDER BY Ops.total_time_us DESC
  LIMIT 10
"
```

### 7. Summarize `PerfCounter` Samples

```bash
xprof query_events_db <logdir> --query="
  WITH CounterSamples AS (
    SELECT
      device,
      counter_name,
      unit,
      COALESCE(
        double_value,
        CAST(uint64_value AS DOUBLE),
        CAST(int64_value AS DOUBLE)
      ) AS val
    FROM PerfCounter
  )
  SELECT
    device,
    counter_name,
    unit,
    COUNT(val) AS samples,
    MIN(val) AS min_val,
    AVG(val) AS avg_val,
    MAX(val) AS max_val
  FROM CounterSamples
  GROUP BY device, counter_name, unit
  ORDER BY device, counter_name, unit
  LIMIT 20
"
```

### 8. Inspect Columns and Types Dynamically

```bash
xprof query_events_db <logdir> --query="
  SELECT column_name, data_type
  FROM information_schema.columns
  WHERE table_name = 'HloOpMeta'
  ORDER BY ordinal_position
"
```

Replace `'HloOpMeta'` with `'Events'` or `'PerfCounter'` to inspect the other
views.

--------------------------------------------------------------------------------

## 7. Analytical Advice

1.  **Filter `category = 'XLA Ops'` for Low-Level Device Ops**: TPU device
    planes contain multiple timeline lines (`"Steps"`, `"XLA Modules"`,
    `"XLA Ops"`, etc.). Filtering `WHERE category = 'XLA Ops'` avoids
    double-counting parent module spans (`"XLA Modules"`) or step markers
    (`"Steps"`).
2.  **Group or Filter by `device` Across Multi-Plane Traces**: A single
    `.xplane.pb` file often contains multiple `XPlane`s (for example, `"cpu:0"`
    plus `"TPU:0"`..`"TPU:3"` or `"gpu:0"`..`"gpu:7"`). Because step counters
    (`step`) are numbered per plane and identical steps across cores do not
    start or end at the exact same timestamp, always include `device` in
    `GROUP BY device, step` (or filter to a single core such as
    `WHERE device = 'TPU:0'`) when computing step spans or per-core counts.
3.  **Unset Fields Can Be `NULL` or `''`**: Fields that are never set on an
    event are SQL `NULL`, but some fields are written as an empty string (`''`)
    when populated from empty event metadata or stats (for example,
    `tf_op_name`, `source_line`, or `hlo_op` when both `DisplayName` and raw
    `Name` are empty or in older cached databases). Filter with
    `WHERE <column> != ''`, which also drops `NULL`, and use
    `NULLIF(<column>, '')` before `COALESCE`.
4.  **Multi-Worker Directories**: If `create_events_db` or `query_events_db`
    raises `NotImplementedError: Multiple (N) trace files found`, pass one of
    the listed `.xplane.pb` file paths directly as the first argument.
5.  **Sum `self_time_ns`, Not `end_ns - start_ns`**: `end_ns - start_ns` is
    inclusive time, so a parent op such as a `while` loop also counts the time
    of every op inside it. `SUM(self_time_ns)` stays correct across nesting
    levels. Inclusive time is fine for ranking single ops
    (`xprof events_db_top_ops --order_by=inclusive`), but do not add it up over
    ops that nest inside each other, such as a `while` loop and the ops in its
    body.
6.  **Use `COALESCE(NULLIF(hlo_op, ''), kernel_name)` as the Op Name**: `hlo_op`
    can be `NULL` (for example, on GPU `XLA Ops` rows) or `''` (see item 3), and
    `COALESCE(hlo_op, kernel_name)` returns `''` when `hlo_op` is empty.
    SparseCore ops are on `category = 'Sparse Core Ops'` (the sequencer) and on
    `category = 'TEC 0'`..`'TEC 15'` (the tile execution cores). Both set
    `hlo_op`, `hlo_module` and `step`.
7.  **Async Op Overlap**: Do not hand-write start/done pairing SQL. Pairing by
    op family (`all-gather`) instead of by instruction (`all-gather.3`), or
    numbering starts and dones independently, silently mispairs windows. Run
    `xprof analyze_async_overlap <trace> --backend=events_db`, which pairs
    `<op>-start.N` with `<op>-done.N` first-in, first-out per device and
    measures compute coverage in one query.
8.  **64-Bit `UBIGINT` IDs and `jq`**: `HloOpMeta.module_id`,
    `HloOpMeta.op_fingerprint`, and `Events.hlo_fingerprint` can exceed 2^53
    (and 2^63). `jq` can round large JSON integers when reading query output. Do
    joins on these columns in SQL, not on values read back from JSON, and
    `CAST(... AS VARCHAR)` when selecting them.
9.  **Never `SELECT *` from `HloOpMeta`**: `op_fulltext` can be up to 10,000,000
    bytes per row. Always select the specific columns you need, or truncate with
    `LEFT(op_fulltext, 200)`.
10. **Empty Views Return `[]` for Row Queries**: Row queries against an empty
    view return an empty array (`[]`), not a missing-table error. Aggregate
    queries such as `SELECT COUNT(*)` still return one row.
