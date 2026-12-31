# `get_kernel_utilization` & `compute_utilization` Reference

Fetches hardware unit utilization metrics (MXU / XLU) for device kernels in an
XProf session. Both `get_kernel_utilization` and its alias `compute_utilization`
invoke the same underlying analysis.

## Prerequisites

-   You must have the log directory path (`<logdir>`), direct run directory, or
    session ID for the specific XProf run you are attempting to analyze.

## Instructions

Run the CLI command to retrieve per-kernel hardware compute unit utilization
records:

```bash
xprof get_kernel_utilization <logdir> [--kernel_name=<NAME>]
# Or equivalently:
xprof compute_utilization <logdir> [--kernel_name=<NAME>]
```

### Arguments

-   `<logdir>` or `--session_id`: The XProf log directory or session ID.
-   `--kernel_name` (optional): Filter results to a specific kernel by name or
    prefix.
-   `--duration_us` (optional): Override execution duration in microseconds for
    zero-duration hardware counter events.
-   `--force_duration` (optional): Force using `--duration_us` even if timeline
    duration is non-zero (default: `False`).
-   `--device` (optional): Specific device/core index to filter (e.g. `0`).
-   `--host` (optional): Specific host name to filter.
-   `--output_format` (optional): Output format, either `'json'` or `'text'`
    (default: `'json'`).
-   `--bypass_cache` (optional): Recompute metrics without reading from cache
    (default: `False`).

## Related Kernel & Step Timing Tools

-   `xprof get_kernel_stats <logdir>`: Returns raw kernel execution latencies,
    min/max/avg durations, and occurrence counts across device kernels.
-   `xprof get_step_trace <logdir>`: Returns per-step time and its breakdown.
    For a scalar average step time, use `xprof get_overview <logdir>`
    (`steptime_ms_average`) or `xprof get_kpi_metrics <logdir>`
    (`step_time_ms`).

## `get_kernel_stats` Totals and Device Selection

`xprof get_kernel_stats <logdir_or_session_id>` provides kernel latency.
`get_roofline_model` and `get_overview` report 0.0 GFLOP/s and 0% MXU for
`tpu_custom_call` because XLA has no cost model for custom calls; use
`get_kernel_stats` for latency and `get_llo_analysis` for instruction counts.

-   `--limit` (default 10) keeps only the top kernels.
-   With `--include_summary=True` the JSON has `total_device_duration_us`
    (wall-clock device active time via disjoint interval union), `truncated`,
    `total_records`, `top_level_records` (count of kernel records excluding
    intra-kernel regions), `returned_records`, and
    `total_duration_us_all_records` (sum of outermost kernel event durations
    across the selected device planes before `--limit`, excluding nested ops
    inside control-flow kernels such as `%while` and excluding intra-kernel
    regions; `null` for pre-computed record inputs that lack event
    timestamps).
-   Without `--include_summary=True`, a truncated JSON list prints one
    `xprof-note: truncated: ...` line to stderr and markdown output ends with
    a "Showing N of M kernels" line.

-   Pass `--include_summary=True` and read `total_device_duration_us` for
    wall-clock device time or `total_duration_us_all_records` for the sum of
    outermost kernel durations. Never sum the returned rows to get a total.
-   By default only one device on the first host is aggregated: the first TPU
    chip, or the first GPU on GPU profiles (`/device:GPU:0`); the summary
    reports it in `device`, `device_planes`, `host` and `num_hosts`, and a
    stderr note says which device and host were picked when there are
    several. Pass `--device_to_use=GPU:3` (or `TPU:1`) for another device,
    `--host=<name>` for another host, or `--device_to_use=all` to sum the
    kernel rows over every device on every host. The summed fields then scale
    with the device count, but `total_device_duration_us` does not. An unknown
    device fails and lists the available ones.
-   For GPU launch fields (registers, shared memory, grid/block, occupancy),
    excluded memcpy/memset time and their caveats, read the GPU kernel stats
    reference (`gpu_kernel_stats.md`).

## Hardware Counter & Fallback Behavior

On TPU v7x and v6e, when hardware counter samples carry zero duration on the
counter timeline, `get_kernel_utilization` automatically recovers kernel
durations from the `PALLAS` / `XLA Ops` timeline planes or hardware cycle
counters (`UNPRIVILEGED_CYCLE_COUNT`). If hardware counter utilization planes
are completely absent from the trace, it automatically falls back to
`get_kernel_stats` to provide accurate kernel durations (`total_duration_us` and
`avg_duration_us`).
