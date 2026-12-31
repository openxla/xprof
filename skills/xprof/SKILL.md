---
name: xprof
description: >-
  Central entry point for ALL XProf operations and analyses. Use this skill first for any task involving XProf traces, performance, memory, HLO ops, or collecting/triggering XProf profiles. Don't use for standalone numerical parity verification (use xparity).
---

# xprof

The `xprof` CLI (PyPI package `xprof >= 2.24.0`) analyzes XProf traces
(`.xplane.pb`) and prints one JSON document on stdout per call. Give it a log
directory, a run directory, or one trace file:

```bash
xprof <tool> <logdir_or_run_dir_or_file> [flags]
```

## Most Used Tools

Each tool links to its reference.

Tool | Use it for
--- | ---
[`get_overview`](references/get_overview.md) | Step time, idle time, MXU use, first advice. Also `get_profile_summary`.
[`get_kpi_metrics`](references/get_kpi_metrics.md) | Step time, duty cycle, MXU use and roofline in one record.
[`get_top_hlo_ops`](references/get_top_hlo_ops.md) | Top HLO ops by time, FLOPs or bytes accessed.
[`get_hlo_stats`](references/get_hlo_stats.md) | Per-op statistics sorted by self time, total time or FLOPs.
[`get_roofline_model`](references/get_roofline_model.md) | Compute bound or memory bound, per program and per op.
[`get_step_trace`](references/get_step_trace.md) | Per-step time breakdown and step time variance.
[`get_kernel_stats`](references/get_kernel_utilization.md) | Kernel and custom call latency. Never sum rows. Also `compute_utilization`.
[`get_llo_static_analysis`](references/get_llo_static_analysis.md) | Static LLO schedule of one kernel (modelled). Also `get_llo_analysis`, `get_llo_debug_string`.

`xprof -h` lists all tools. Some workflows are only in the references.

## Rules

-   Check the exit code and the `status` field before you use a result.
-   A run directory with several hosts or ranks combines them. Check
    `capture.files_used` and `capture.warnings` before you report numbers.
-   Output above 10 MB comes back as `"status": "SAVED_TO_FILE"` with a
    `file_path`. Read that file with `jq`.
-   Pass `--max_events=200000` to `list_xplane_events`, or it misses steps.
-   Run long jobs (large traces, big queries) in a subagent. Do not run two
    commands on the same run directory at the same time: they share cache files.

## Exit Codes

Code | Meaning
--- | ---
0 | Success. `SAVED_TO_FILE` and `NO_DATA` payloads also exit 0.
1 | Internal error. The JSON has a `traceback`.
2 | Usage error: unknown tool, flag or argument.
3 | Path error: the trace path is missing or cannot be read.
4 | Invalid flag value.
5 | RPC error.
9 | The tool ran, but its JSON has `status` `ERROR` or `UNAVAILABLE` (for example `reason: LLO_DATA_ABSENT`). Read `reason`. Older builds exit 0 here.

Errors print `{"status": "ERROR", "reason": ..., "error": ...}` on stdout.

## References

Read a reference only when a field or an error is unclear, or when the task
needs a workflow that this card does not show. These traps give no error:

-   `get_hlo_stats`, `get_top_hlo_ops`, `get_kernel_stats`: `--limit` drops
    rows. Read totals from the summary fields (`get_kernel_stats` prints them
    only with `--include_summary=True`). `get_hlo_stats` hides nested ops unless
    `--include_nested=True`.
-   `get_roofline_model`: `peak_*_bw_gibs` (`peak_*_bw` in older builds) is in
    GiB/s. Results are cached for 24 h: after you profile again into the same
    path, pass `--bypass_cache=True`. `--group_by` does nothing.
-   `get_overview`, `get_kpi_metrics`: `compute_efficiency_percent` is not MXU
    use. A `null` `mxu_utilization_percent` means not measured, not 0%.

Other references:

-   [cli_usage](references/cli_usage.md): install, input forms, multi-host.
-   [gpu_kernel_stats](references/gpu_kernel_stats.md): GPU device, occupancy.
-   [get_memory_profile](references/get_memory_profile.md),
    [get_peak_allocations](references/get_peak_allocations.md): HBM use.
-   [get_hlo_op_profile](references/get_hlo_op_profile.md): time by category.
-   [get_hlo_neighborhood](references/get_hlo_neighborhood.md): fusion blockers.
-   [get_graph_viewer](references/get_graph_viewer.md): HLO text, source lines.
-   [get_utilization_viewer](references/get_utilization_viewer.md): unit use.
-   [events_db](references/events_db.md): SQL on `Events`, `HloOpMeta`,
    `PerfCounter`.
-   [analysis](references/analysis.md): bottleneck protocol, `get_xspace_proto`.
-   [analyze_async_overlap](references/analyze_async_overlap.md),
    [architecture_mapping](references/architecture_mapping.md),
    [diff_session](references/diff_session.md): overlap, model blocks, diffs.
-   [collect_profile](references/collect_profile.md),
    [upload_trace](references/upload_trace.md): capture, LLO flags, import.
