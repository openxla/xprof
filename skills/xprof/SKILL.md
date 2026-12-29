---
name: xprof
description: >-
  Central entry point for ALL XProf operations and analyses. Use this skill first for any task involving XProf traces, performance, memory, HLO ops, or collecting/triggering XProf profiles. Don't use for standalone numerical parity verification (use xparity).
---

> ⚠️ **CRITICAL RULES** * **Path & Session Resolution**: Pass the log directory
> path, direct profile run folder, or individual `.xplane.pb` file directly as a
> positional argument (e.g. `xprof <subcommand> /path/to/logdir` or `xprof
> <subcommand> /path/to/logdir/plugins/profile/<run_name>`), or use explicit
> `--logdir=<path>` and `--session_id=<run_name>` flags. * **Timeline
> Coverage**: ALWAYS specify `--max_events=200000` (or `--max_events=-1`) when
> calling `list_xplane_events` to ensure complete trace capture across
> iterations. * **Asynchronous Execution**: **NEVER** block on long-running
> operations. Delegate to a subagent.

# xprof

This skill consolidates various tools related to XProf operations and analysis.

## CLI

The primary tool for interacting with XProf data is the XProf CLI bundled with
the `xprof` package. The base CLI requires `xprof >= 2.24.0`. Install or
upgrade it from PyPI:

```bash
pip install -U 'xprof>=2.24.0'
```

Then run:

```bash
xprof <subcommand> [flags]
```

Run `xprof -h` to list the subcommands available in the installed version.
Core subcommands require `xprof >= 2.24.0`. The newer triage and drilldown
subcommands (`check_trace_quality`, `get_time_breakdown`, `get_idle_gaps`,
`get_collective_stats`, `get_op_categories`) and flags (`get_hlo_stats
--group_by=shape`, `get_roofline_model --group_by=semantic_category`,
`--include_impact`, and `diff_sessions --align=ordered`) are not in stable
`xprof` 2.24.4 or earlier. They need a newer release (or `xprof-nightly`
until a stable release ships them). If a documented subcommand or flag is
missing from `xprof -h` (or `xprof <subcommand> --help`), skip it with a
note and continue with the available tools, or upgrade to a release that
includes it (for `xprof-nightly`, uninstall `xprof` and
`tensorboard-plugin-profile` first, then run `pip install xprof-nightly`).

All `xprof` subcommands emit **JSON** to stdout. There is no output-format flag;
pipe the output to `jq` or redirect it to a file if you need another
representation.

> [!NOTE] **10 MB Spill-to-File Guard (`SAVED_TO_FILE`)**: To prevent
> terminal and agent buffer overflows, any CLI output exceeding **10 MB**
> (`10,485,760` bytes) is automatically written to a temporary file and
> replaced on stdout by a compact JSON envelope:
>
> ```json
> {
>   "status": "SAVED_TO_FILE",
>   "size_bytes": 15482910,
>   "size_mib": 14.77,
>   "file_path": "/tmp/xprof_spill_list_xplane_events_abc123.json",
>   "message": "Payload (14.77 MB) exceeded 10 MB. Saved to file."
> }
> ```
>
> When `status == "SAVED_TO_FILE"`, inspect the payload directly from
> `file_path` using `jq` (e.g., `jq '.events[:10]' <file_path>`) or
> targeted file reads rather than loading the entire file into memory.

## Discovery of Workflows

**CRITICAL for Agents**: Many advanced workflows (like diffing sessions,
numerical verification, or mapping architecture blocks) are documented in this
skill's markdown files but are NOT visible by running `xprof -h`.

-   **DO NOT rely solely on `xprof -h`** to discover capabilities.
-   **Always read the
    [Supported Capabilities](#supported-capabilities--references)** section
    below and the linked reference files to find complex analysis workflows.

## Referring to Sessions & Inputs

`xprof` tools accept trace inputs through multiple flexible formats:

1.  **Base Log Directory (Auto-Discovery)**: Pass the root directory where
    profiles are stored. `xprof` automatically discovers the latest profile run
    under `plugins/profile/`:

    ```bash
    xprof get_overview /path/to/logdir
    ```
2.  **Direct Run Directory**: Pass the direct session run folder containing the
    trace data:

    ```bash
    xprof get_overview /path/to/logdir/plugins/profile/2026_08_17_22_58_50
    ```
3.  **Direct Trace File**: Pass an individual `.xplane.pb` file directly:

    ```bash
    xprof get_overview /path/to/logdir/plugins/profile/2026_08_17_22_58_50/worker0.xplane.pb
    ```
4.  **Explicit Named Flags**: Pass `--logdir` on its own to auto-discover the
    latest run, and add `--session_id` only to pin a specific one:

    ```bash
    xprof get_overview --logdir=/path/to/logdir
    xprof get_overview --logdir=/path/to/logdir --session_id=2026_08_17_22_58_50
    ```

### Multi-host and multi-rank captures

A run directory may contain one `.xplane.pb` per host or per rank (JAX
multi-host, vLLM/Ray ranks, Pathways client and workers).

-   A **file** analyzes that host/rank only.
-   A **run directory** combines every trace in it. `aggregate_xplane_events`
    sums counts and durations. `get_kernel_stats` reads one device on the
    first host by default, and reads every host only with
    `--device_to_use=all`. `list_xplane_events` mixes rows from every
    host/rank; other
    XProf tools show the all-hosts view, where times and counts are totals
    across hosts, not per-host values. HLO text tools (`get_hlo_text`,
    `get_hlo_module_content`, `get_hlo_neighborhood`) are not combined.
-   A **logdir root** uses the latest run only.
-   To analyze one host/rank, pass its file or `--host=<name>`, where `<name>`
    is a file stem from `capture.files_available` or a name from
    `xprof get_hosts <dir>`. An unknown or empty name fails and lists the valid
    ones. `get_utilization_viewer` takes an integer `--host` index instead;
    pass it a file path to pick a host/rank.
-   Sequential calls can switch between `--host` values and the combined
    directory view in any order: the CLI recomputes the saved per-directory
    op_stats when the selected traces change, so `--bypass_cache` is not needed
    for that. Do not run local commands on the same run directory in parallel,
    because they share per-directory cache files on disk.
-   `get_memory_profile`, `get_kernel_utilization` / `compute_utilization`,
    `get_utilization_viewer`, `get_llo_analysis`, `get_llo_debug_string`,
    `get_llo_static_analysis`, `get_xspace_proto`, and `create_events_db` need
    exactly one trace. On a multi-trace directory they fail and list the files
    (`get_llo_static_analysis` instead uses the first file in sorted order).

For local traces, every JSON result carries a `capture` block (other outputs
print it to stderr as one `xprof-capture: {...}` line):

```json
"capture": {
  "input": "/path/to/run",
  "run": "run",
  "files_used": ["rank0_host", "rank2_host"],
  "files_available": ["rank0_host", "rank2_host"],
  "combined": true,
  "warnings": ["Values combined across 2 traces (summed for counts and durations). ..."]
}
```

Always check `capture.files_used` and `capture.warnings` before reporting
numbers: when `combined` is true, values cover several hosts/ranks.

On a combined multi-host run, `get_overview` (`steptime_ms_average`,
`steptime_ms_standard_deviation`) and `get_kpi_metrics` (`step_time_ms`) take
the per-step maximum across all non-SparseCore cores on all hosts
(`ComputeStepTimeSummaryInMs`), while TPU breakdown averages such as
`tc_idle_ms_average` use the per-step minimum across all cores on all hosts
(`ComputeTpuPerStepDataAcrossCores`). This can pair the slowest host's step
time with the fastest host's device idle time and mask a single-host straggler.
Both `capture` and the tool output add
`"step_time_scope": "per_step_max_across_hosts"`, a tool-specific warning, and
`per_host_step_time_ms` (from the owned `ALL_HOSTS.op_stats_v2.pb` on local runs
or `pod_viewer` per-core step records as a fallback / on remote sessions).
Inspect `per_host_step_time_ms` or run once per host with `--host=<name>` for
per-host step times. `get_step_trace` averages per-core step durations across
all hosts when `pod_viewer` data is available, but falls back to core 0 of the
first host on generic/GPU input-pipeline tables.

## Best Practices

-   **Asynchronous Execution**: Some operations (such as processing large traces
    or running complex queries) can take a long time. For these, consider
    spawning a subagent. However, for quick lookups like `get_hosts` or
    `get_overview`, execute the command directly.
-   **Trace Buffer Overflows**: If traces show dropped events or truncated
    steps, shorten the profiling duration (e.g. 2–5 steps instead of 20) or
    filter targeted event types using `--plane_regex` in timeline tools.
-   When running commands that get sent to the background as tasks, **DO NOT**
    attempt to guess the log file path or use `grep` manually to poll for
    completion.
-   **Trace quality**: Run `check_trace_quality` before naming root causes.
    Below 0.40 `metadata_coverage` (`flag`), stop and ask for a re-capture. See
    the [trace quality gate](references/analysis.md#trace-quality-gate).
-   **Exclusive time parts**: Run `get_time_breakdown` and check that its five
    parts sum to `window_ms` so overlapped collectives are not counted twice.
    See [time breakdown](references/analysis.md#exclusive-time-breakdown).
-   **Idle gaps and collectives**: Call `get_idle_gaps` (host vs device-internal
    idle) and `get_collective_stats` (rank wait vs transfer) with default limits
    first. On `get_collective_stats`, prefer a single-quoted
    `--filter='name:<op>'` for a missing row. Never pass a single quote in a
    shell `--filter` value (replace each with `?` and check `instruction_name`,
    or skip the shell). Use `--per_core_limit=0` on `get_idle_gaps` and
    `--limit=0` on `get_collective_stats` only as a last resort, because full
    output can truncate. See the
    [idle gap](references/analysis.md#idle-gap-playbook) and
    [collective](references/analysis.md#collective-playbook) playbooks for
    default caps, truncation fields, and `--per_core_limit=<N>`.
-   **Categories, shapes, and impact**: Use `get_op_categories` and
    `get_hlo_stats --group_by=shape` for
    [op drilldown](references/analysis.md#semantic-op-categories-and-shape-groups).
    Rank `roofline_impact` by `impact_ms_mid` and drop items below 0.5% of the
    same-basis total. See
    [impact ranking](references/analysis.md#roofline-impact-ranking).
-   **Observability limits**: For signals outside XProf (e.g. per-kernel VMEM
    bank conflicts, cache hit rates), say "not visible in this profile" and do
    not guess. See the
    [observability contract](references/analysis.md#observability-contract).
-   **Roofline above peak**: Do not clamp roofline efficiency above 100% or
    treat it as a win. This excludes static LLO `util_pct`. Follow
    [Efficiency Above 100% of
    Peak](references/get_roofline_model.md#efficiency-above-100-of-peak) for
    warning and anomaly bands and the causes to check.

## Workflows

### Bottleneck Analysis (7-Phase Protocol)

When asked to find or analyze performance bottlenecks for an XProf session,
follow the structured **7-Phase Performance Analysis Protocol** detailed in
[references/analysis.md](references/analysis.md) (Turn-1 Triage,
Macro-to-Micro Op Drilldown, Headroom & EIC Quantification, Actionable Code
Proposal, Empirical Validation, Numerical Parity, and Artifact Closure).

### Profile Collection & Ingestion

When collecting a performance trace or preparing an external trace for
analysis:

1.  **Collect Profile**: For JAX, PyTorch, or TensorFlow workloads, capture
    traces programmatically or via remote profiler servers (see
    [Profile Collection Guide](references/collect_profile.md)).
2.  **Import Standalone Traces**: For pre-existing trace files (`.xplane.pb` or
    `.xspace.pb`), run `xprof upload_trace` to stage them into your
    `<logdir>` (see [Import Trace File](references/upload_trace.md)).

### Low Level Optimizer (LLO) & Custom Call Profiling

> [!NOTE] LLO analysis and custom call profiling (`get_kernel_stats`,
> `get_llo_analysis`, `get_llo_debug_string`, `get_llo_static_analysis`) need
> the same `xprof >= 2.24.0` as the base CLI (see [CLI](#cli)), plus
> the TPU toolchain below.

When capturing or analyzing fine-grained LLO traces for custom kernels (e.g.
Pallas or Mosaic):

1.  **Toolchain Prerequisites**: Workload VMs must run **Python 3.11+** (Python
    3.12 recommended via `uv`) and **JAX >= 0.11.0** (`libtpu >= 0.0.44`). Note
    that `--xla_xprof_register_llo_debug_info=true` works on `jax >= 0.10.2`
    (`libtpu >= 0.0.42`), whereas opt-in custom call tracing requires
    `jax >= 0.11.0` (`libtpu >= 0.0.44`). (Default Cloud TPU VM images running
    Python 3.10 cap JAX at 0.6.2 and pull `libtpu` 0.0.17 which lacks LLO flag
    support and causes `ERROR: Unknown command line flag`).
2.  **Environment Initialization**: `LIBTPU_INIT_ARGS` must be exported
    **strictly before `import jax`**:

    ```bash
    export LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"
    python your_jax_workload.py
    ```
3.  **Hardware Compatibility**:

    *   LLO analysis and disassembly
        (`--xla_xprof_register_llo_debug_info=true`) work on **any supported
        TPU** (v6e, v5e, v4, etc., `libtpu >= 0.0.42`) — **NOT** gated to v7x.
    *   Opt-in custom call tracing
        (`--xla_xprof_enable_custom_call_tracing=true`) works on any supported
        TPU (`libtpu >= 0.0.44` / `jax >= 0.11.0`; absent in `libtpu 0.0.42`,
        where setting it aborts the backend) and captures fine-grained runtime
        LLO trace details (increases trace size; tune vtrace frequency if events
        drop).
    *   Periodic hardware runtime counters
        (`tpu_enable_periodic_counter_sampling`) require Ironwood TPU7x+.
4.  **Flag Symbol Verification (Optional Diagnostic)**: Inspect installed
    `*libtpu*.so` to verify supported flags before launching:

    ```python
    import glob, libtpu, os
    so = glob.glob(os.path.dirname(libtpu.__file__) + "/*libtpu*.so")[0]
    blob = open(so, "rb").read()
    for f in (b"xla_xprof_register_llo_debug_info", b"xla_xprof_enable_custom_call_tracing"):
      print(f.decode(), "PRESENT" if f in blob else "ABSENT")
    ```
5.  **Canonical Flags**:

    *   `--xla_xprof_register_llo_debug_info=true`: Registers compile-time LLO
        debug info, disassembly, and source map in XProf traces. On its own it
        provides the complete static LLO source map for `get_llo_analysis` and
        `get_llo_debug_string` without adding runtime trace overhead, keeping
        the HLO op stream intact.
    *   `--xla_xprof_enable_custom_call_tracing=true`: Canonical flag
        (reconciles legacy `--xla_enable_custom_call_region_trace=true`) that
        captures fine-grained runtime LLO execution details (`Pallas
        Primitives`, `LLO Ops`, and per-unit instruction lanes in Trace Viewer)
        by activating bundle-level instrumentation
        (`xla_tpu_bundle_instrumentation_options` with default
        `trace_best_effort_frequency=10` and `trace_guaranteed_frequency=10`).
        Because fine-grained LLO tracing increases the trace size (e.g., 6–12×
        at default frequency 10 on ~2.8 ms custom calls), it can overflow the
        hardware trace buffer and drop or truncate outer HLO `Begin`/`End`
        events (`IDLE` or `NO_DATA` in `get_hlo_stats`, `get_roofline_model`,
        `get_top_hlo_ops`, or dropped/truncated custom-call records in
        `get_kernel_stats`). When that happens, tune the vtrace frequency by
        increasing `trace_best_effort_frequency` and
        `trace_guaranteed_frequency` (e.g., to `50` or `100`). See
        [custom call profiling](https://openxla.org/xprof/custom_call_profiling#how-to-tune).
6.  **Analysis Execution & Metrics Interpretation**:

    *   `xprof get_llo_analysis <logdir_or_session_id>`: Extracts instruction
        counts, cycle estimates, and execution schedules.
    *   `xprof get_llo_debug_string <logdir_or_session_id>`: Disassembles Low
        Level Optimizer (LLO) instructions (inner loops appear as `// Loop body
        not available in lite proto`).
    *   `xprof get_llo_static_analysis <trace> --mode=<mode>
        [--hlo_op=<kernel>]`: Static schedule analyses of one kernel (region
        tree, per-bundle utilization, opcode mix, register pressure, spills,
        BDI codes, target info, bundle-to-source mapping). Start with
        `--mode=list_ops`. Results are modelled, not measured. See
        [get_llo_static_analysis](references/get_llo_static_analysis.md).
    *   `xprof get_kernel_stats <logdir_or_session_id>`: Provides kernel
        latency. *(Note: `get_roofline_model` and `get_overview` will report 0.0
        GFLOP/s and 0% MXU for `tpu_custom_call` because XLA has no cost model
        for custom calls; use `get_kernel_stats` for latency and
        `get_llo_analysis` for instruction counts).* `--limit` (default 10)
        keeps only the top kernels. With `--include_summary=True` the JSON has
        `total_device_duration_us` (wall-clock device active time via disjoint
        interval union), `truncated`, `total_records`, `top_level_records`
        (count of kernel records excluding intra-kernel regions),
        `returned_records`, and `total_duration_us_all_records` (sum of
        outermost kernel event durations across the selected device planes
        before `--limit`, excluding nested ops inside control-flow kernels such
        as `%while` and excluding intra-kernel regions; `null` for pre-computed
        record inputs that lack event timestamps); without it, a truncated JSON
        list prints one `xprof-note: truncated: ...` line to stderr and
        markdown output ends with a "Showing N of M kernels" line. Pass
        `--include_summary=True` and read `total_device_duration_us` for
        wall-clock device time or `total_duration_us_all_records` for the sum
        of outermost kernel durations. Never sum the returned rows to get a
        total. By default only one device on the first host is aggregated:
        the first TPU chip, or the first GPU on GPU profiles
        (`/device:GPU:0`); the summary reports it in `device`,
        `device_planes`, `host` and `num_hosts`, and a stderr note says which
        device and host were picked when there are several. Pass
        `--device_to_use=GPU:3` (or `TPU:1`) for another device,
        `--host=<name>` for another host, or `--device_to_use=all` to sum
        the kernel rows over every device on every host. The summed fields
        then scale with the device count, but `total_device_duration_us`
        does not. An unknown device fails and lists the available ones.
        For GPU launch fields (registers, shared memory, grid/block,
        occupancy), excluded memcpy/memset time and their caveats, read
        [GPU kernel stats](references/gpu_kernel_stats.md).
    *   **Trace Validation**: Test LLO presence by calling `get_llo_analysis`
        and reading `success`, not by inspecting trace line names. A trace
        without LLO data returns `"reason": "LLO_DATA_ABSENT"`; take the
        re-capture flags from its `required_flags` list, not from the
        `remediation` prose. Add the flags in `optional_flags` only when the
        user asks for runtime LLO lanes. Older XProf builds lack
        `required_flags`; there, the required flag is the one quoted inside
        `LIBTPU_INIT_ARGS="..."` in the prose.

<h2 id="supported-capabilities--references">Supported Capabilities & References</h2>

-   **[Get Graph Viewer Data](references/get_graph_viewer.md)**: Get graph
    viewer data (HLO text) and source line mappings from XProf.
-   **[Get Session Overview & Summary](references/get_overview.md)**: Get a
    comprehensive overview (`get_overview`) or concise summary metadata
    (`get_profile_summary`) of an XProf session.
-   **[Get Memory Profile](references/get_memory_profile.md)**: Get a detailed
    memory profile analysis (Peak/device memory details) of an XProf session.
-   **[Get Step Trace](references/get_step_trace.md)**: Retrieve step-by-step
    execution breakdowns (`get_step_trace`) to analyze step time variance and
    communication overhead. For a scalar average step time, use
    `get_overview` (`steptime_ms_average`) or `get_kpi_metrics`
    (`step_time_ms`).
-   **[Get Peak Allocations](references/get_peak_allocations.md)**: Get HLO
    modules and buffers ordered by memory usage.
-   **[Get Top HLO Operations](references/get_top_hlo_ops.md)**: Identify top
    HLO operations by time, FLOPs, or bytes accessed.
-   **[Get HLO Operation Statistics](references/get_hlo_stats.md)**: Fetch
    per-operation statistics (`get_hlo_stats`) sorted by self time, total time,
    occurrences, FLOPs, or memory bandwidth, or grouped by shape
    (`--group_by=shape`).
-   **[Get Kernel Utilization & Stats](references/get_kernel_utilization.md)**:
    Fetch hardware unit utilization (`get_kernel_utilization` /
    `compute_utilization`) and raw kernel execution latencies
    (`get_kernel_stats`).
-   **[GPU Kernel Stats](references/gpu_kernel_stats.md)**: Read
    `get_kernel_stats` on GPU profiles: device selection, launch fields,
    occupancy and TensorCore caveats.
-   **[Get KPI Metrics](references/get_kpi_metrics.md)**: Fetch consolidated KPI
    metrics (step time, duty cycle, MXU utilization, roofline) for a session.
-   **[Get Roofline Model](references/get_roofline_model.md)**: Identify
    compute vs memory bandwidth bottlenecks at program and per-operation level.
-   **[Get HLO Neighborhood](references/get_hlo_neighborhood.md)**: Fetch the
    BFS neighborhood of an HLO instruction to identify fusion blockers.
-   **[Get Utilization Viewer](references/get_utilization_viewer.md)**: Fetch
    utilization metrics filtered by host, device, or node.
-   **[Query Events Database](references/events_db.md)**: Materialize and query
    `Events`, `HloOpMeta`, and `PerfCounter` views from local traces via SQL for
    event, timeline, HLO metadata, and counter analysis. Start with
    `events_db_info` and `events_db_top_ops` before writing SQL.
-   **[Analyze XLA Module Performance](references/analysis.md)**: Analyze XLA
    module performance, inspect HLO operations, query timeline events, and
    inspect raw XSpace protobufs (`get_xspace_proto`). Includes
    `check_trace_quality`, `get_time_breakdown`, `get_idle_gaps`,
    `get_collective_stats`, `get_op_categories`, `roofline_impact` ranking, and
    the observability contract.
-   **[Async Overlap](references/analyze_async_overlap.md)**: Measure how much
    of each asynchronous XLA operation (collectives, copies, `send`/`recv`) is
    hidden behind compute (`hidden`, `partial`, `exposed`) and quantify
    TensorCore/SparseCore concurrent execution per TPU chip.
-   **[Architecture Mapping](references/architecture_mapping.md)**: Map model
    architecture blocks to the HLO ops and timeline events that implement them.
-   **[Import Trace File](references/upload_trace.md)**: Import raw trace files
    into an xprof logdir for analysis.
-   **[Collect XProf Profile](references/collect_profile.md)**: Collect
    performance profiles across JAX, PyTorch, and TensorFlow workloads via
    programmatic tracing or remote capture.
-   **[Diff Sessions](references/diff_session.md)**: Compare performance, kernel
    execution times, top operations, and HLO graphs between baseline and
    candidate sessions. Includes `diff_sessions --align=ordered`.
-   **[LLO Static Analysis](references/get_llo_static_analysis.md)**: Inspect a
    custom kernel's static LLO schedule: bundle utilization, register pressure,
    spills, BDI codes, and bundle-to-source mapping.
-   **[Custom Call & LLO Profiling][custom-call-doc]**: Trace custom kernel
    execution, instruction metrics, and register LLO debug info.

[custom-call-doc]: https://openxla.org/xprof/custom_call_profiling

