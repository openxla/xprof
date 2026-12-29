# 7-Phase Performance Analysis Protocol

This reference provides the authoritative 7-phase procedure for analyzing XProf
profiling sessions (Phases 1-6 for bottleneck diagnosis and verification, and
Phase 7 for artifact closure). Follow this protocol whenever investigating
compute, memory, host, or step-time bottlenecks.

## Tool Execution

All examples use the open-source `xprof` CLI (and the standalone `xparity`
console script for numerical parity verification). Install both via pip:

```bash
pip install -U xprof
```

All tools accept a `<logdir>` (or a direct run folder / `.xplane.pb` file) as a
positional argument:

```bash
xprof <subcommand> <logdir> [flags]
```

If a tool's JSON output exceeds **10 MB**, `xprof` automatically writes the
full payload to `/tmp/xprof_spill_<tool>_<id>.json` and returns a compact JSON
envelope with `"status": "SAVED_TO_FILE"` and `"file_path"`. When this occurs,
query the saved file using `jq` (for example, `jq '.events | length' <path>`)
instead of re-running the command.

--------------------------------------------------------------------------------

## Phase 1: Turn-1 Triage Dispatch

To reduce turn latency and avoid circular searches, run the full triage set in
Turn 1. On the same local run directory, run the commands sequentially (for
example, in one shell call) because they share per-directory cache files on
disk. Run calls in parallel only across distinct local directories. If
`xprof -h` omits a newer triage subcommand on an older wheel, skip it with a
note and run the remaining commands:

```bash
# Run in Turn 1 (sequentially on the same local run directory):
xprof check_trace_quality <logdir>
xprof get_overview <logdir>
xprof get_roofline_model <logdir> --top_n=10
xprof check_host_boundness <logdir>
xprof get_time_breakdown <logdir>
xprof get_idle_gaps <logdir>
xprof get_collective_stats <logdir>
```

`check_trace_quality`, `get_time_breakdown`, `get_idle_gaps`,
`get_collective_stats`, and `get_op_categories` accept a `<logdir>`, a run
directory, or a local `.xplane.pb` file directly. On the CLI, all five tools
accept optional `--bypass_cache=True` and, on a local trace directory, optional
`--host=<name>` (or pass a single `.xplane.pb` file to inspect one host).
`get_collective_stats` reads every host or trace file by default to match ranks.
See [Idle Gap Playbook](#idle-gap-playbook) and
[Collective Playbook](#collective-playbook) for core limits, row limits, and
filtering.

### Triage Decision Matrix

Evaluate the consolidated outputs against the following four gates:

| Diagnostic State        | Trigger Conditions      | Action                  |
| :---------------------- | :---------------------- | :---------------------- |
| **Host / Infeed Bound** | `check_host_boundness`  | Proceed to Phase 3 (EIC |
:                         : returns `HOST_BOUND`    : Calculation) & Phase 4  :
:                         : (Idle Time Ratio >      : (Input Pipeline         :
:                         : 10.0%, MXU Idleness >   : Proposal)               :
:                         : 70.0%, HBM BW < 30.0%,  :                         :
:                         : ICI < 30.0%)            :                         :
| **Memory-Bound**        | `bound_by == "HBM"`,    | Proceed to Phase 2      |
:                         : Operational Intensity < : (Macro-to-Micro HLO     :
:                         : Ridge Point (e.g. <     : Drilldown)              :
:                         : 279.1 FLOP/Byte on TPU  :                         :
:                         : v5e)                    :                         :
| **Compute-Bound**       | `bound_by ==            | Proceed to Phase 2      |
:                         : "Compute"`, Operational : (Macro-to-Micro HLO     :
:                         : Intensity > Ridge       : Drilldown)              :
:                         : Point, high MXU compute :                         :
:                         : efficiency              :                         :
| **Communication-Bound** | High collective time    | Proceed to Phase 2      |
:                         : (`all-reduce`,          : (Communication Category :
:                         : `all-gather`,           : Drilldown)              :
:                         : `all-reduce-scatter     :                         :
:                         : fusion`) in op profile  :                         :
:                         : or timeline stalls      :                         :

### Trace Quality Gate

Run `check_trace_quality` before you name op-level or layer-level root causes.
It runs even when no device plane has an `XLA Ops` line. If the result has
`status: "ERROR"`, report `null_reason` (`invalid_trace_file` or
`session_fetch_failed`) and `note`, then stop. A missing XSpace descriptor set
raises `FileNotFoundError`.

Coverage weights positive-self-time `XLA Ops` events across all TPU TensorCore
and GPU device planes by self time. `metadata_coverage` counts events that have
all three of HLO name (`hlo_name_coverage`), normalized `op_name`
(`op_name_coverage`), and valid HLO proto result and operand shapes
(`shape_coverage`). The tool skips `NO_MODULE` and empty-computation HLO protos.
When `total_self_time_ms` is 0, coverage, status, suitability, and category
fractions are null with `no_busy_time` in `meta.null_reasons`.

-   **`flag` (`metadata_coverage < 0.40`, `suitable_for_root_cause: false`)**:
    Stop before naming op-level or layer-level root causes, because most device
    self time lacks complete metadata. Report `metadata_coverage`,
    `metadata_status`, and the three component coverages. Recommend a
    re-capture with HLO protos and op-name metadata. If the user asks to
    continue anyway, label any remaining findings as partial.
-   **`warn` (`0.40` to below `0.80`, `suitable_for_root_cause: true`)**:
    Proceed, but state the coverage gap and warn that attribution may miss
    uncovered ops.
-   **`ok` (`metadata_coverage >= 0.80`, `suitable_for_root_cause: true`)**:
    Proceed with normal root-cause analysis. Still check `unclassified_fraction`
    and `custom_other_fraction`.
-   **Step stability**: The tool skips empty leading cores and reads the first
    device plane with a positive iteration window (`step_core`, `step_source`).
    When no window exists, `step_core` is null with `no_steps`. `step_time_cv`
    is population CV (null with `too_few_steps` when `step_count < 2`).
    `steady_state_window` is the fastest fixed-length 4-step half-open window
    `[start_index, end_index)` (excluding `end_index`) with strict `cv < 0.15`.
    It picks the smallest `mean_ms`, then the earliest `start_index`, not the
    lowest CV, so its `cv` can exceed `lowest_window_cv`. Below 4 steps, both
    are null (`too_few_steps`). When 4 or more steps exist and no window passes,
    `steady_state_window` is null (`no_steady_window`) and `lowest_window_cv`
    stays set.
-   **GPU launch correlation**: `launch_correlation_coverage` and
    `correlation_id_present_coverage` measure host-to-device `correlation_id`
    matching separately from HLO metadata coverage. A GPU trace can have low
    `metadata_coverage` and still have full launch correlation. Both are null
    with `not_gpu` on TPU-only traces (counts are 0) and `no_gpu_busy_time` when
    GPU self time is 0.

### Exclusive Time Breakdown

Cite `get_time_breakdown` whenever a claim adds or compares time parts of a
step. Check `status` first. If `status` is `NO_WINDOWS` or `NO_DEVICE_PLANES`,
report that status and do not invent a breakdown.

The tool splits each iteration window per core into five mutually exclusive
parts (in `summary.<part>.mean` and `per_core`):

-   `compute_ms`: non-collective, non-transfer device op intervals.
-   `exposed_collective_interval_ms`: collective intervals (sync collectives
    plus full async start-to-done spans) minus compute.
-   `exposed_transfer_ms`: transfer intervals minus compute and collectives.
-   `idle_micro_ms`: idle gaps shorter than 10 us (`micro_idle_threshold_us`).
-   `idle_macro_ms`: idle gaps of 10 us or longer.

Check that the five parts sum to `window_ms` within `1e-6` relative
(`max_invariant_rel_error`), and show the sum. Do not add overlapped collective
time to `compute_ms`, and do not add `get_overview` backend averages into this
sum. Report `summary.<part>.max` and `max_core` when cores differ. Do not call
all idle time host-bound. Report `idle_micro_share` (micro idle divided by total
idle) and run `get_idle_gaps` to find host causes.

### Idle Gap Playbook

Run `get_idle_gaps` to attribute idle gaps of 5 us or longer inside iteration
windows. On TPU, gaps are between program runs. On GPU, gaps are between stream
kernels. Check `available`, `null_reason`, and `missing_events` first. When
`available` is false, report `null_reason` (`invalid_trace_file`,
`no_host_cpu_plane`, `no_iteration_windows`, or `session_fetch_failed`) and
stop. `no_host_cpu_plane` applies to parsed trace files that lack a `/host:CPU`
plane. On the CLI, a local directory path with `/`, `\`, or `.` (or passed via
`--logdir`) that has no `.xplane.pb` or `.xspace.pb` files exits 3 with
`PATH_ERROR` (`DATA_ABSENT`) before `get_idle_gaps` runs. In Python, or for a
path that skips that CLI check (such as a bare directory name or a logdir with
an empty latest run subdirectory), a directory with no trace files returns
`status: "ERROR"` with `null_reason: "session_fetch_failed"`. When
`available` is true, `null_reason` is null. Missing launch metadata keeps gaps
`unattributed` and lists the absent event per file in `missing_events` (for
example `host correlation_id` on GPU, or
`DoEnqueueProgram with run_id and device_ordinal` on TPU).

The tool nests `inter_program_gap_ms`, `device_internal_ms`,
`device_internal_count`, `below_noise_count`, `idle_ms_by_label`,
`count_by_label`, `starved_ms`, `sync_drain_ms`, `sync_gain_ms`, and `top_label`
under `totals`. By default, `per_core` keeps the 8 cores with the largest
`inter_program_gap_ms` (ties keep the earlier core), in core order. `core_count`
gives the total core count, and `per_core_truncated` is `true` when `per_core`
omits cores. Call `get_idle_gaps` with the default limit first. Raise
`--per_core_limit=<N>` when you need more cores. Use `--per_core_limit=0` (all
cores) only as a last resort, because full output can truncate. Negative values
exit 4 with `INVALID_VALUE` on the CLI (and raise `ValueError` in Python).
`totals` and `top_groups` always count every core.

-   **Keep `device_internal_ms` separate from host gaps.** It measures idle of
    5 us or longer inside one device run. Do not add it to
    `inter_program_gap_ms` or blame it on the host. Gaps under 5 us appear only
    in `below_noise_count`.
-   **Read both `idle_ms_by_label` and `top_groups`.** `idle_ms_by_label` sums
    each part across all gaps and equals `inter_program_gap_ms`.
    `count_by_label` and each group's `label` use only the largest part of each
    gap (tie order: `host_op`, `runtime`, `untraced`, `launch_call`,
    `queued_wait`, `unattributed`).
-   **Separate `sync_drain_ms` from `starved_ms`.** Both sum to
    `inter_program_gap_ms`. For a `sync_drain` group, `sync_gain_ms` is the
    upper bound saved by removing the sync (`min(sync_dur, gap)`), not the full
    group `ms`.

| Pattern | Meaning | Action |
| :--- | :--- | :--- |
| `sync_drain` with `sync_gain_ms` close to group `ms` | A blocking sync or transfer (`block_until_ready`, `device_get`, `TransferFromDevice`, `ToLiteral`, `MemcpyD2H`, `StreamSynchronize`, `CtxSynchronize`, `DeviceSynchronize`) drained the queue. | Remove or defer the `device_get`, `block_until_ready`, or blocking copy in the loop. |
| `sync_drain` with `sync_gain_ms` much smaller than group `ms` | Most of the gap is host work that runs after the sync. | Speed up that host work or pipeline it ahead of the device. |
| `starved` with `launch_call` gaps of about 10 us | Short runs finish before the host launches the next run. | Put more steps under one `jit` or use `jax.lax.scan` (on GPU, fuse kernels or capture a graph). |
| `starved` with `host_op` or `runtime` | Host dispatch, Python, or runtime work lags behind the device. | Inspect `covering_op`, reduce per-step host work, and prefetch input data. |
| `untraced` | No traced event ran on the launching thread (for example uninstrumented Python, data loading, or GIL wait). | Check `other_thread` if non-empty. Do not guess the function. Re-capture with Python tracing or TraceMe ranges, or take a host CPU profile. |
| `queued_wait` across cores | The host queued the next run before the gap, or the run started more than 15 us after launch. | The launching CPU thread is not the cause. Check `get_collective_stats` for a straggler, or inspect another GPU stream. |
| `unattributed` | No launch event matched the next run. | Check `missing_events` and capture settings. |

### Collective Playbook

Run `get_collective_stats` to separate rank arrival skew from transfer time. If
the output has `unavailable` (fewer than two ranks), report that reason and
stop. When multi-host `CLOCK_SKEW` is not healthy, wait, skew, and straggler
fields are null with a `clock_skew` reason in `meta.null_reasons`. Report that
reason and do not compare cross-host start or end times.

-   **Check `rows_total` and `truncated` before reading `collectives`.** Call
    `get_collective_stats` with the default limit first. By default,
    `collectives` holds the top 10 rows by `transfer_ms`. `rows_total` counts
    rows that match `--filter`, and `truncated` is `true` when `--limit` cuts
    rows. Summary fields (`top_by_start_skew`, `per_rank`, and straggler fields)
    always read every row, so `top_by_start_skew` can sit outside the top 10
    rows. When `truncated` is `true` and a needed row is missing, pass
    `--filter='name:<op>'` to fetch only that row. Use `--limit=0` (every row)
    only as a last resort, because full output can truncate. `--filter` runs
    before `--limit` and accepts `key:value` (or `key=value`) terms joined by
    `&` on `name` (instruction name) and `kind` (for example
    `--filter='kind:all-gather'`). A value with `*` or `?` is a whole-text
    glob, and other values match exactly (case-sensitive). Always single-quote
    the `--filter` value in a shell (for example
    `--filter='kind:all-reduce&name:all-reduce.*'`), because `<op>` comes from
    trace data and shell metacharacters run before the CLI parses the flag.
    Never pass a value containing a single quote into a shell `--filter`
    command. Instead, replace each single quote with `?` inside single quotes
    (for example `--filter='name:op?1'`) and check the returned
    `instruction_name` (and `truncated`) in case the glob matches more than one
    op. Alternatively, skip the shell by calling `get_collective_stats` in
    Python or passing an argument list without a shell (for example
    `subprocess.run` with `shell=False`).
    `--filter` refuses `|`, `!`, parentheses, semicolons, double quotes, and
    whitespace in values. A wrong filter form (such as `instruction_name=...`)
    or a negative or non-integer `--limit` exits 4 with an `INVALID_VALUE` hint
    on the CLI (and raises `ValueError` in Python).
-   **Compare skew against per-instance transfer time.** `transfer_ms` sums the
    shortest rank duration across all `instances`. `transfer_ms_mean` is the
    mean per instance. When `start_skew_ms` (`p50` or `max`) is larger than
    `transfer_ms_mean`, a late rank causes the delay. Do not report low ICI or
    interconnect bandwidth for that collective.
-   **Use `busbw_transfer_gbps` as a cross-check.** Use `start_skew_ms`,
    per-rank `total_wait_ms`, `straggler_verdict`, and `straggler_rank` as the
    main skew signals. Use `busbw_transfer_gbps` and `algbw_gbps` for link
    questions and to cross-check `busbw_mean_duration_gbps`. On TPU, async
    collective spans can start after the rank skew, so wait falls outside the
    event and both busbw values often stay close. When `bytes` is null (for
    example on some GPU traces), bandwidth fields are null. Report them as
    unavailable, not zero.
-   **Find the straggler by lowest wait and check the verdict.** The
    `straggler_rank` field names the rank with the lowest `total_wait_ms`,
    because a late rank arrives last and waits least. Never pick the rank with
    the highest `total_wait_ms`. The tool still fills `straggler_rank` when
    `straggler_verdict` is `gap_below_threshold`. Call a rank a straggler only
    when `straggler_verdict` is `straggler_detected`
    (`wait_gap_per_window_offset_corrected_ms` at least
    `straggler_threshold_ms`, which is `max(5% of mean window, 1.0 ms)`). When
    the verdict is `gap_below_threshold`, say the tool detected no straggler and
    quote both the offset-corrected gap and the threshold. On multi-host
    captures, also check `straggler_host` and `per_host_mean_total_wait_ms`.
-   **Exclude point-to-point ops from skew claims.** `collective-permute` sets
    `point_to_point: true`. The tool excludes it from `top_by_start_skew` and
    from the straggler totals.

### Observability Contract

Ground every claim in a signal the tool can show. When a user asks for a signal
in the "Cannot show" column, say "not visible in this profile". Do not guess a
value, report zero, or infer that cause from low efficiency alone.

| Tool | Can show | Cannot show | Fallback text |
| :--- | :--- | :--- | :--- |
| `get_time_breakdown` | Five exclusive window parts per core, `window_ms`, `idle_micro_share`, `max_core`. | Host cause of idle, per-op hotspots, or hardware stalls. | "Not visible in this profile" if no windows or device planes exist. Otherwise run `get_idle_gaps` or `get_hlo_op_profile`. |
| `get_idle_gaps` | Inter-program (TPU) or inter-kernel (GPU) gap labels, `drain_type`, `sync_gain_ms`, `covering_op`, `device_internal_ms`. | Untraced CPU/Python code, host cause of `device_internal_ms`, or GPU launches without `correlation_id`. | "Not visible in this profile." Quote `null_reason` or ask for Python tracing, TraceMe ranges, or a host CPU profile. |
| `get_collective_stats` | Per-collective transfer time, start/end skew, wait, `algbw_gbps`, `busbw_transfer_gbps`, per-rank wait, `straggler_verdict`. | Cross-host skew under unhealthy `CLOCK_SKEW`, bandwidth when `bytes` is null, physical link errors, or uneven all-to-all per-rank byte imbalance. | "Not visible in this profile." Quote `meta.null_reasons` when present. |
| `get_roofline_model` | Achieved FLOP/s and bandwidth, operational intensity, `bound_by`, efficiency vs peak, `flops_provenance`. | FLOPs of opaque custom calls, per-kernel VMEM or shared-memory bank conflicts, cache hit rates, or intra-warp shuffle efficiency. | "Not visible in this profile." For hardware microarchitecture, capture hardware counters. |
| `get_perf_counters` | Captured TPU hardware counters when present in the trace. | Per-kernel VMEM bank conflicts, stall groups in the open-source build, or counters on captures with `NO_PERF_COUNTERS`. | "Not visible in this profile." Quote `status` or `reason` (`--stall_groups` returns `UNAVAILABLE` with `STALL_GROUPS_UNSUPPORTED_IN_BUILD`). |
| `check_trace_quality` | Self-time-weighted metadata coverage, `metadata_status`, `suitable_for_root_cause`, step CV, `steady_state_window`, GPU launch correlation. | Root causes for ops missing metadata, GPU launch correlation on TPU traces, or steady-state windows with fewer than 4 steps. | "Not visible in this profile." Quote `meta.null_reasons` or recommend a re-capture with HLO and op-name metadata. |
| `get_op_categories`, `get_hlo_stats --group_by=shape` | 12-category self-time rollup and layout-free HLO proto shape groups with population CoV. | Tensor layouts, shapes of ops missing valid HLO protos (never parsed from event text), or ops inside `NO_MODULE` or empty protos. | "Not visible in this profile." Quote `unshaped_fraction` and `unshaped_reasons` or `unclassified_fraction`. |
| `diff_sessions --align=ordered` | Order-preserving anchor alignment across 6 tiers, `summary` and `coverage` shares, top 50 `anchor_pairs` and `scope_regions`. | Exact pairing of non-anchor ops, pairing of `"(no scope)"` non-anchor ops, or anchor pairs past the 268,435,456-cell limit. | "Not visible in this profile." Report `unmatched_share` and check `*_truncated` flags. |
| `get_kernel_stats`, `get_llo_static_analysis` | Kernel durations, GPU launch fields (registers, shared memory, theoretical occupancy), and static compiler-modelled LLO bundles, registers, spills, and BDI codes. | Achieved GPU occupancy, measured hardware stall cycles from static LLO, cache hit rates, or VMEM/shared-memory bank conflicts. | "Not visible in this profile." Do not report static LLO counts as measured cycles. |

--------------------------------------------------------------------------------

## Phase 2: Macro-to-Micro Op Drilldown

If compute, memory, or communication bound, execute progressive macro-to-micro
drilldown:

### Step 2.1: Macro Category Summary

```bash
xprof get_hlo_op_profile <logdir> --view=category
```

Identify the dominant category with highest fraction of total execution time
(`convolution fusion`, `loop fusion`, `custom-call`, `data formatting`).

### Step 2.2: Category Drilldown & Source Attribution

```bash
xprof get_hlo_op_profile <logdir> --category="<dominant_category>"
```

Isolate leaf operations, their self-time, FLOPs, bytes accessed, and source code
mapping (`source_file` and `source_line`).

> ⚠️ **STRICT ANTI-PATTERN**: Do NOT dump raw `.hlo` text or protobuf files. Use
> `get_hlo_neighborhood` with `--op_name` if subgraph inspection is required.

### Semantic Op Categories and Shape Groups

Use `get_op_categories` for a 12-category semantic rollup across TPU and GPU,
and `get_hlo_stats --group_by=shape` to collapse repeated ops by tensor shape:

```bash
xprof get_op_categories <logdir>
xprof get_hlo_stats <logdir> --group_by=shape --limit=20
```

-   **12 semantic categories**: `get_op_categories` reads positive-duration
    `XLA Ops` events across all device planes (TPU TensorCore or GPU virtual
    stream view) and assigns the first matching label: `collective`,
    `attention`, `moe_grouped_matmul`, `matmul_conv`, `norm`, `reduction`,
    `gather_scatter`, `sort_topk`, `copy_transpose`, `elementwise`,
    `custom_other`, and `other`. It skips `NO_MODULE` and empty-computation HLO
    protos.
-   **All-core totals**: `total_self_time_ms` and each row's `self_time_ms` sum
    unrounded milliseconds across all `core_count` device planes. Report
    `mean_per_core_ms` (or `per_core_ms`) when comparing against one core.
    Report `unclassified_fraction` (`other`) and `custom_other_fraction` so
    opaque work stays visible. Zero self time leaves fractions null with
    `no_busy_time` in `meta.null_reasons`. Read failures return an uncached
    `status: "ERROR"` object with `null_reason` (`invalid_trace_file` or
    `session_fetch_failed`), `note`, and `session_id`. A missing XSpace
    descriptor set raises `FileNotFoundError`.
-   **Do not sum `by_category` to check `by_coarse_category`.**
    `by_coarse_category` runs the legacy 6-category rule per event. It is not
    the sum of `by_category` mapped through `coarse_category_map`. Differences
    between the two (for example `custom call` vs `attention` plus
    `custom_other`) are expected, not a bug.
-   **Shape groups and variance**: `get_hlo_stats --group_by=shape` groups
    events by layout-free HLO proto `(opcode, operand_shapes, result_shape,
    dtype)` and flags high variance only when both `count > 10` and population
    `cov > 1.0` hold strictly. See
    [Get HLO Operation Statistics](get_hlo_stats.md#shape-grouping) for option
    limits, truncation, and `unshaped_reasons`.

--------------------------------------------------------------------------------

## Phase 3: Headroom & Resource Waste Quantification

Quantify optimization potential and hardware waste:

<!-- disableFinding(LINE_OVER_80) -->

### 1. Roofline Headroom Percentage

$$\text{Headroom \%} = 100.0\% - \text{Roofline Efficiency \%}$$

Do not apply this formula when roofline efficiency is above 100%. See
[Efficiency Above 100% of
Peak](get_roofline_model.md#efficiency-above-100-of-peak).

### 2. Theoretical Step Latency Reduction ($\Delta \text{ms}$)

$$\Delta \text{Step Latency (ms)} = \text{Op Self Time (ms)} \times \left(\frac{\text{Headroom \%}}{100.0\%}\right)$$

### 3. Equivalent Idle Chips (EIC) (for Host / Infeed Stalls)

$$\text{EIC} = \text{Total TPU Cores} \times \left(\frac{\text{Idle Time Ratio}}{1.0 + \text{Idle Time Ratio}}\right)$$

<!-- endDisableFinding(LINE_OVER_80) -->

### Roofline Impact Ranking

To rank optimization targets across the 12 semantic categories with uncertainty
bands, fetch `roofline_impact` from `get_roofline_model`:

```bash
xprof get_roofline_model <logdir> --group_by=semantic_category
# Or attach roofline_impact to the default program or step view:
xprof get_roofline_model <logdir> --include_impact=True
```

`roofline_impact` sums unrounded milliseconds across all device planes using
HBM-only bytes (`device.bytes_basis: "hbm_only"`) and raw FLOPs with no
self-time floor. It skips `NO_MODULE` and empty-computation HLO protos.

-   **Rank by `impact_ms_mid`, not raw `self_time_ms`.** A smaller, less
    efficient category can have more recoverable time than a larger one. Report
    the full `[impact_ms_low, impact_ms_mid, impact_ms_high]` band instead of a
    single point estimate.
-   **Separate quantified from unmodeled bands.** Each op sets
    `estimate_method` to `"quantified"` (`max(0, 1 - efficiency) * self_time_ms`
    scaled by 0.75, 0.875, and 1.0) or `"heuristic"` (`self_time_ms` scaled by
    0.15, 0.30, and 0.45). Unmodeled ops record `unmodeled_reason`:
    `collective_not_hbm_modeled`, `async_phase` (including `copy-start` and
    `copy-done`), `no_device_peaks`, `no_cost_data`, or `above_peak_anomaly`
    (strict `efficiency > 1.10`). At the category level, check
    `quantified_op_count`, `heuristic_op_count`, `modeled_self_time_ms`,
    `unmodeled_self_time_ms`, and `pct_roofline` (null when no op in the
    category is modeled). Never present an unmodeled band (such as collectives)
    as a measured HBM roofline gap.
-   **Drop items below 0.5% on the same time basis.** Compare `impact_ms_mid`
    (not raw `self_time_ms`) against 0.5% of `totals.self_time_ms` for
    all-core session `roofline_impact`. Alternatively, convert both
    `impact_ms_mid` and the step time to the same per-core, per-step basis
    (divide session totals by cores times steps). Never compare an all-core,
    multi-step `impact_ms_mid` directly against a single-core step time, because
    that inflates small categories by cores times steps.
-   **Check row caps and anomalies.** `ops` holds at most 50 rows
    (`ops_truncated`, full count in `totals.op_count`). `anomalies` holds at
    most 50 rows sorted by efficiency descending (`anomalies_truncated`, full
    count in `anomaly_count`). `has_above_peak` is null when
    `totals.evaluated_op_count` is 0.

--------------------------------------------------------------------------------

## Phase 4: Actionable Code Optimization Proposal

Agents MUST provide concrete, line-level code or configuration modifications:

-   **Memory-Bound Optimization**:
    -   Fuse layout conversions and reshapes using `jnp.einsum`.
    -   Eliminate unnecessary fp32 upcasting in reduction operations (enforce
        `dtype=jnp.bfloat16` or `astype(x.dtype)`).
    -   Eliminate intermediate memory materializations.
-   **Compute-Bound Optimization**:
    -   Tune kernel block sizes / tiling dimensions via autotuning sweeps over
        candidate block-size and tiling configurations.
    -   Reorder operations or apply Split-K matrix decomposition.
-   **Host / Infeed-Bound Optimization**:
    -   Apply `tf.data.AUTOTUNE` and `.prefetch()`.
    -   Enable host software offload or parallel data loading workers.

--------------------------------------------------------------------------------

## Phase 5: Empirical Validation Execution

Agents MUST formulate a copy-pasteable, deterministic execution command to
benchmark performance. Use standard reproduction commands, for example:

```bash
# Run a standalone benchmark script with a fixed reproduction config.
python -m benchmark_script --config=repro_config.py

# Or execute a performance regression test.
pytest tests/test_perf.py

# Or run a Bazel benchmark target in optimized mode.
bazel run -c opt //path/to:benchmark_target -- --config=repro_config.py
```

-   Assert post-refactoring step latency, verify speedup, and check for
    throughput regressions.

--------------------------------------------------------------------------------

## Phase 6: Numerical Correctness & Parity Verification

Never recommend or merge performance changes without enforcing numerical
correctness contracts via `xparity` (or the `@xparity` skill):

```bash
xparity verify \
  --kernel_ref="module.ref_func" \
  --kernel_candidate="module.cand_func" \
  --shapes="[(32, 2048)]" \
  --dtype_str="bfloat16" \
  --max_allowed_ulp=2
```

### Mandatory Parity Guardrails:

1.  **Multi-Regime Testing**: Evaluate normal distribution, extreme boundary
    values ($0$, $\pm \infty$), and heavy-tailed / activation overflow regimes.
2.  **Tolerance Contracts**:
    -   Elementwise / direct fusions: $\text{max\_allowed\_ulp} \le 2$.
    -   Split-K non-associative reductions: $\text{max\_allowed\_ulp} \le 4$.
    -   Discrete indices & masks: $\text{discrete\_delta} = 0$,
        $\text{mismatch\_count} = 0$.
3.  **Safety Ceiling**: Reject tolerance abuse (hard ceiling of 8 ULP for
    bfloat16).

--------------------------------------------------------------------------------

## Phase 7: Artifact Closure

Conclude analysis with concrete operational deliverables:

-   Produce a ready-to-submit Git commit message / pull request summary
    describing the optimization and measured speedup.
-   Share execution logs and findings as a Markdown report (e.g. a Gist or
    attached artifact).
-   Provide the local or cluster rerun command required to reproduce the
    verification results.

--------------------------------------------------------------------------------

## Appendix: Raw XSpace Protobuf Inspection (`get_xspace_proto`)

For fine-grained SQL queries over individual trace events, timeline slices, or
event arguments, see [Query Events Database](events_db.md). For advanced
debugging where high-level tools or the `Events` table do not expose raw plane
metadata, use `get_xspace_proto` to inspect the JSON-serialized `XSpace`
protobuf structure (filtered by optional plane or event limits):

```bash
xprof get_xspace_proto <logdir>
```
