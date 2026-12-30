# XProf Session Diff Guide

This reference provides a procedure for performing a performance diff analysis
between two XProf trace sessions (e.g., baseline run vs. optimized candidate
run).

--------------------------------------------------------------------------------

## Prerequisites

*   **Baseline Trace Path / Logdir**: Path to the baseline profile directory or
    `.xplane.pb` file.
*   **Candidate Trace Path / Logdir**: Path to the candidate/optimized profile
    directory or `.xplane.pb` file.

--------------------------------------------------------------------------------

## Procedure

### CRITICAL: Parallel Diagnostics Invocation

To minimize turns and execution latency, **always launch independent baseline
and candidate diagnostic tool calls in parallel**:

-   Run `get_overview` for both baseline and candidate in parallel.
-   Run `get_kpi_metrics` for both sessions in parallel.
-   Run `get_kernel_stats` for both sessions in parallel.

### 1. Verify Workload Configuration Parity

> [!CRITICAL] Before comparing performance metrics (like latency or step time),
> **ALWAYS** verify that the workload configurations are identical (batch size,
> sequence lengths, `max_decodes`, dtypes, hardware slice topology). Comparing
> sessions with different parameters leads to false optimization conclusions.

*   Inspect `frontend_attributes` (such as `problem_config`, `kernel_config`,
    `batch_size`, `q_len`, `max_decodes`) in top custom calls via
    `get_graph_viewer` or `get_hlo_text`.
*   If configurations differ, state this clearly in your report as the primary
    reason for latency variations.

--------------------------------------------------------------------------------

### 2. High-Level Profiling Diff (`get_overview` & `get_kpi_metrics`)

Compare high-level metrics between both sessions:

```bash
# 1. Compare execution overview (Compute vs. Host vs. Communication)
xprof get_overview /path/to/baseline_logdir
xprof get_overview /path/to/candidate_logdir

# 2. Compare KPI metrics (step time, duty cycle, MXU utilization)
xprof get_kpi_metrics /path/to/baseline_logdir
xprof get_kpi_metrics /path/to/candidate_logdir
```

--------------------------------------------------------------------------------

### 3. Step Time & Kernel Duration Diff (`get_kernel_stats`)

Extract precise kernel execution durations and host overhead without requiring
raw database queries:

```bash
# 1. Compare active hardware step times and kernel distributions
xprof get_kernel_stats /path/to/baseline_logdir --include_summary=True
xprof get_kernel_stats /path/to/candidate_logdir --include_summary=True

# 2. Inspect specific JIT module execution times
xprof get_kernel_stats /path/to/baseline_logdir --kernel_name="jit_update"
xprof get_kernel_stats /path/to/candidate_logdir --kernel_name="jit_update"
```

> [!IMPORTANT] **CRITICAL: Host Overhead Masking Rule** When host-side dispatch
> latency (e.g. 2–3 ms) is orders of magnitude larger than device execution time
> (e.g. 50–100 µs), the host overhead **MASKS** the device-level algorithmic
> speedup in end-to-end wall-clock latency. In your final report, you **MUST
> explicitly state** whether host overhead masks device execution gains.

--------------------------------------------------------------------------------

### 4. Top Operations Comparison (`get_top_hlo_ops`)

Identify which HLO operations shifted in duration, FLOPs, or memory bandwidth:

```bash
xprof get_top_hlo_ops /path/to/baseline_logdir --limit=15
xprof get_top_hlo_ops /path/to/candidate_logdir --limit=15
```

### Ordered Anchor Alignment (`diff_sessions --align=ordered`)

When fusion or instruction names change between two runs, run `diff_sessions`
with `--align=ordered` to align ops directly from XSpace traces. Both session
flags are keyword-only:

```bash
xprof diff_sessions \
  --baseline_session_id=/path/to/baseline_logdir \
  --optimized_session_id=/path/to/candidate_logdir \
  --align=ordered [--bypass_cache=True]
```

Omitting `--align` keeps the default `diff_sessions` comparison. With
`--align=ordered`, the tool sums unrounded positive-self-time `XLA Ops`
milliseconds across all numbered TPU TensorCore or GPU planes and skips
non-semantic planes such as SparseCore. It returns a flat JSON object with
`trace_a`, `trace_b`, `summary`, `coverage`, `anchor_pairs`,
`anchor_pair_count`, `anchor_pairs_truncated`, `matched_anchor_count`,
`unmatched_baseline_anchor_count`, `unmatched_candidate_anchor_count`,
`scope_regions`, `scope_region_count`, `scope_regions_truncated`, and optional
`meta` (containing `null_reasons` when `summary` or any share group is null).

-   **Anchors and six tiers**: Anchors are ops in `attention`, `collective`,
    `matmul_conv`, and `moe_grouped_matmul`. They align one to one per class in
    execution order using dynamic programming. The six tiers are `scope+shape`,
    `shape`, `scope`, `class`, `scope_rollup`, and `unmatched`. Two shaped
    anchors that differ in both shape and scope never pair (`class` applies only
    when at least one side lacks a shape signature).
-   **Non-anchor ops and `"(no scope)"`**: Non-anchor ops are not paired one to
    one. They sum per normalized `op_name` scope into `scope_regions`. A scope
    enters `scope_rollup` only when it is not `"(no scope)"` and both
    `baseline` and `candidate` have positive self time. Non-empty scopes with
    positive self time on only one side (such as added, removed, or renamed
    scopes) stay in `unmatched` (`unmatched_non_anchor_ms`). Non-anchor ops
    with an empty scope fall under `"(no scope)"` and also stay in `unmatched`
    (`unmatched_non_anchor_ms`), even on an identical self-diff.
-   **Total shares vs anchor-only shares**: Read `summary` (and
    `coverage.<side>.tier_shares`) for shares of total self time across all ops
    (`baseline`, `candidate`, and `combined`). When combined self time is 0,
    the entire `summary` field is `null` (not an object of null shares), and
    `meta.null_reasons["summary"]` records a `no_busy_time` reason. Check that
    `summary` is non-null before reading `summary.*`. When only one side is 0
    and combined self time is positive, `summary` is an object whose
    `baseline_scope_shape_share` and `baseline_unmatched_share` (or
    `candidate_scope_shape_share` and `candidate_unmatched_share`) are `null`
    for the empty side. `coverage.<side>.tier_shares` and `anchor_tier_shares`
    stay dicts with `null` per-tier values when that side has zero total or
    anchor self time (with `no_busy_time` or `no_anchor_ops` in
    `meta.null_reasons`). Do not confuse `summary.scope_shape_share` with
    `coverage.<side>.anchor_tier_shares["scope+shape"]`, which divides only by
    `anchor_self_time_ms` and excludes non-anchor ops. On a self-diff,
    `summary.scope_shape_share` is normally below 1.0 because non-anchor ops sit
    in `scope_rollup` or `unmatched` and scopeless anchors match at `shape`.
-   **Row caps and totals**: `anchor_pairs` and `scope_regions` each keep at
    most 50 rows. Check `anchor_pairs_truncated` against `anchor_pair_count`
    and `scope_regions_truncated` against `scope_region_count`. Do not sum the
    returned rows to compute total coverage. `anchor_pairs` sorts by largest
    `abs(delta_ms)` first, and `scope_regions` sorts by largest
    `max(baseline_ms, candidate_ms)` first.
-   **Limits and errors**: An unsupported `--align` value, an invalid XSpace
    trace, or an anchor class whose `n * m` alignment table exceeds
    268,435,456 cells (256 MiB) raises `ValueError`. A missing local trace path
    or XSpace descriptor set raises `FileNotFoundError`.

--------------------------------------------------------------------------------

### 5. Targeted HLO Graph & Text Diffing

To inspect structural graph differences for suspect modules:

```bash
# 1. Export HLO text from both sessions for comparison
xprof get_hlo_text /path/to/baseline_logdir --module_name=<module_name> --path=/tmp/baseline.hlo
xprof get_hlo_text /path/to/candidate_logdir --module_name=<module_name> --path=/tmp/candidate.hlo

# 2. Diff the exported HLO text
diff -u /tmp/baseline.hlo /tmp/candidate.hlo

# 3. Inspect localized neighborhoods around modified operations
xprof get_hlo_neighborhood /path/to/candidate_logdir --instruction_name=<op_name> --radius=2
```

--------------------------------------------------------------------------------

### 6. Numerical Verification (`xparity`)

If the optimization changed kernel implementations (e.g. custom Pallas or Triton
kernels, einsum fusions), verify numerical parity using `xparity` (from the
`@xparity` skill):

```bash
xparity verify \
  --kernel_ref="module.baseline_fn" \
  --kernel_candidate="module.candidate_fn" \
  --shapes="[(16, 1024), (1024, 1024)]" \
  --dtype_str="bfloat16" \
  --tier="fast_agent"
```

--------------------------------------------------------------------------------

## Gotchas & Analytical Tips

*   **Early Stopping on Identical Graphs**: If the exported HLO module text diff
    shows 0 structural differences, stop further execution analysis and report
    that the compiler optimization did not alter the generated graph.
*   **Avoid Massive HLO Dumps**: Use `get_hlo_neighborhood` or
    `get_graph_viewer` rather than dumping entire multi-megabyte modules to
    prevent context window saturation.
*   **Host vs. Device Attribution**: Always separate host launch latency from
    compiled device kernel runtime.
