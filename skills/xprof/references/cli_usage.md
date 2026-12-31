# XProf CLI Usage: Install, Inputs, Hosts and Output

This reference covers how to install the `xprof` CLI, how to give it a trace,
how it combines multi-host and multi-rank captures, and how it prints results.

## Install and Run

The primary tool for interacting with XProf data is the XProf CLI bundled with
the `xprof` package. These skills require `xprof >= 2.24.0`. Install or
upgrade it from PyPI:

```bash
pip install -U 'xprof>=2.24.0'
```

Then run:

```bash
xprof <subcommand> [flags]
```

Run `xprof -h` to list the subcommands available in the installed version. If
a subcommand documented here is missing, the installed `xprof` is older than
2.24.0; upgrade it.

Many advanced workflows (like diffing sessions, numerical verification, or
mapping architecture blocks) are documented in this skill's reference files but
are NOT visible by running `xprof -h`. Do not rely only on `xprof -h` to
discover capabilities: read the References list in `SKILL.md`.

## JSON Output and the 10 MB Spill-to-File Guard

All `xprof` subcommands emit **JSON** to stdout. There is no output-format flag;
pipe the output to `jq` or redirect it to a file if you need another
representation.

To prevent terminal and agent buffer overflows, any CLI output exceeding
**10 MB** (`10,485,760` bytes) is automatically written to a temporary file and
replaced on stdout by a compact JSON envelope (`SAVED_TO_FILE`):

```json
{
  "status": "SAVED_TO_FILE",
  "size_bytes": 15482910,
  "size_mib": 14.77,
  "file_path": "/tmp/xprof_spill_list_xplane_events_abc123.json",
  "message": "Payload (14.77 MB) exceeded 10 MB. Saved to file."
}
```

When `status == "SAVED_TO_FILE"`, inspect the payload directly from
`file_path` using `jq` (e.g., `jq '.events[:10]' <file_path>`) or targeted file
reads rather than loading the entire file into memory.

**Timeline Coverage**: ALWAYS specify `--max_events=200000` (or
`--max_events=-1`) when calling `list_xplane_events` to ensure complete trace
capture across iterations.

## Referring to Sessions and Inputs

Pass the log directory path, direct profile run folder, or individual
`.xplane.pb` file directly as a positional argument, or use explicit
`--logdir=<path>` and `--session_id=<run_name>` flags. `xprof` tools accept
trace inputs through these formats:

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

## Multi-host and Multi-rank Captures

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

On a combined multi-host run, the step time can pair the slowest host's step
time with the fastest core's idle time and hide a single-host straggler. Check
`per_host_step_time_ms` or pass `--host=<name>`. For the full rules, see
[get_overview](get_overview.md#multi-host-runs) and
[get_kpi_metrics](get_kpi_metrics.md#multi-host-runs).

## Best Practices

-   **Asynchronous Execution**: **NEVER** block on long-running operations.
    Some operations (such as processing large traces or running complex
    queries) can take a long time. For these, consider spawning a subagent.
    However, for quick lookups like `get_hosts` or `get_overview`, execute the
    command directly.
-   **Trace Buffer Overflows**: If traces show dropped events or truncated
    steps, shorten the profiling duration (e.g. 2–5 steps instead of 20) or
    filter targeted event types using `--plane_regex` in timeline tools.
-   When running commands that get sent to the background as tasks, **DO NOT**
    attempt to guess the log file path or use `grep` manually to poll for
    completion.
