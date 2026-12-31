# `get_llo_static_analysis` Reference

This reference explains how to run static analyses over the Low Level Optimizer
(LLO) schedule that the compiler records in a trace. Use it to drill into a
custom kernel (for example Pallas or Mosaic) after `get_llo_analysis` has
confirmed the trace carries LLO data.

> [!IMPORTANT]
> All results describe the compiler's **static, modelled schedule**, not
> measured hardware counters. Every payload carries
> `"semantics": "static_modelled_schedule"`; say so when you report numbers.

## Prerequisites

-   A trace captured with `--xla_xprof_register_llo_debug_info=true` (see the
    LLO section of the `collect_profile` reference).
-   An `xprof` build with embedded LLO analysis support. Official `xprof`
    wheels on PyPI are built with it. Builds from the public source do not
    include the embedded library and return `"status": "UNAVAILABLE"` (see
    [Status values](#status-values)).
-   A single trace: pass a `.xplane.pb` file, or a directory whose first
    `*.xplane.pb` file (in sorted order) is the one to analyze. `--host` is not
    supported.

## Instructions

1.  List the LLO modules in the trace:

    ```bash
    xprof get_llo_static_analysis <trace_or_dir> --mode=list_ops
    ```

2.  Pick a module with `--hlo_op`. The tool uses three rules, in this order:

    1.  A module whose key (`<hlo_module_id>:<hlo_instruction_name>`, with a
        `#<n>` suffix on the second and later modules that share a key) is
        the value.
    2.  Else the modules whose HLO instruction name or HLO module name is the
        value.
    3.  Else the modules whose HLO instruction name or kernel name contains
        the value.

    The report covers the first selected module, in the order of the trace,
    and that order is the same on every run. Without `--hlo_op`, every module
    matches.

    These rules and the selection fields below need `xprof` 2.24.4 or later,
    or `xprof-nightly` 2.25.3a20261209 or later. Older wheels, such as `xprof`
    2.24.2 and 2.24.3, report on the first module whose HLO instruction name or
    kernel name contains the value. They do not accept a module key and do not
    return the selection fields.

    ```bash
    xprof get_llo_static_analysis <trace_or_dir> --mode=bundle_util \
        --hlo_op=custom-call.3
    ```

    When more than one module matches, `data` also has `matched_module_count`,
    `selected_module_key` and `module_selection_hint`. `hlo_instruction_name`
    in `data` names the module that the report covers. Every mode except
    `list_ops` returns it, also when only one module matches. A full name
    selects only that module: `custom-call.1` does not also select
    `custom-call.12`. A partial name, such as `custom-call`, matches every
    module that contains it, so check `hlo_instruction_name` before you
    attribute the numbers.

    To get another module, rerun with its full HLO instruction name. If
    modules in different HLO modules share that name, pass the key of the one
    you want, `<hlo_module_id>:<hlo_instruction_name>`. An HLO module name
    matches every LLO module in that HLO module, and the report covers the
    first one, so it may not be the kernel you want. Only modules that share
    the whole key get a `#<n>` suffix: pass
    `<hlo_module_id>:<hlo_instruction_name>#2` for the second of them. The
    tool returns the key only for the module that the report covers, and
    `list_ops` gives names without keys. So pass a key only when you already
    know the HLO module id, for example from an earlier report on that module.

3.  Read `data` from the JSON payload. `get_llo_dump_analysis` is an alias that
    takes the same arguments.

## Modes

| Mode | Answers | Key fields in `data` |
| :--- | :--- | :--- |
| `list_ops` | Which kernels have LLO data? | `ops` |
| `region_tree` | How is the kernel structured (loops, regions)? | `root`, `hlo_module_name` |
| `bundle_util` | How full is each VLIW bundle? | `bundles[]` (`util_pct`, `<unit>_used` / `<unit>_avail`, `spill`, `fill`, `region_path`), `total_bundles`, `truncated` |
| `opcodes` | Which instructions dominate? | `top_opcodes`, `categories`, `total_instructions` |
| `register_pressure` | Where are the most registers live? | `peak_by_register_type`, `hottest_bundles` |
| `spills` | Does the kernel spill, and where? | `summary` (`total_spill_bytes`, `static_spill_bundles`, ...), `allocations`, `spill_fill_instructions` |
| `bdi_stalls` | Which instructions carry bundle-packer dependency (`bdi`) keys? | `code_histogram`, `instructions[]` (`bundle`, `codes`, `region`) |
| `target_info` | What target was it compiled for? | `key_fields`, `catalog_only_fields` |
| `source_for_bundle` | Which source lines produced bundle N? | `sources[].frames`, `region_path` (pass `--bundle=<N>`) |

`bdi_stalls` reports the letters (`O`, `R`, `A`, `H`, `F`, `B`) of the
compiler's bundle-packer dependency keys from the `bdi` annotation in the
schedule. `code_histogram` counts the instructions that carry each key, not
cycles.

In `region_tree`, a loop or predicated region node spans its present
subregions, from the lowest `start_bundleno` to the highest `limit_bundleno`.
A node with no subregion has `start_bundleno` and `limit_bundleno` of -1.

In `bundle_util`, `util_pct` counts only units that have slots in the bundle
(a nonzero `<unit>_avail`). A unit with no slots adds neither its used nor its
available count, so a unit with no slots cannot push `util_pct` above 100. The
value is not clamped: a unit that reports more used than available slots can
still give a `util_pct` above 100. Report such a value as it is.

## Status values

| `status` | Meaning | What to do |
| :--- | :--- | :--- |
| `OK` | The analysis ran. | Read `data`. |
| `ERROR` | The analysis could not run (unreadable file, no module matches `--hlo_op`). | Fix the input; use `--mode=list_ops` to see valid names. |
| `UNIMPLEMENTED` | Unknown `--mode`. | Pick a mode from the table above. |
| `UNAVAILABLE` | This `xprof` build has no embedded LLO analysis support (`reason: LLO_STATIC_ANALYSIS_UNSUPPORTED_IN_BUILD`). | Install an `xprof` wheel from PyPI, or fall back to `get_llo_analysis` and `get_llo_debug_string`. |

## Example Usage

If the user asks "Is my Pallas kernel spilling?", you should:

1.  Confirm LLO data is present with `xprof get_llo_analysis <trace>`.
2.  Find the kernel:
    `xprof get_llo_static_analysis <trace> --mode=list_ops`.
3.  Run `xprof get_llo_static_analysis <trace> --mode=spills
    --hlo_op=<kernel>` and report `summary.total_spill_bytes` and
    `summary.static_spill_bundles`.
4.  If it spills, run `--mode=register_pressure` on the same kernel and point
    at the `hottest_bundles`, then use `--mode=source_for_bundle --bundle=<N>`
    to map the worst bundle back to source lines.

## Related LLO Tools and Trace Validation

-   `xprof get_llo_analysis <logdir_or_session_id>`: Extracts instruction
    counts, cycle estimates, and execution schedules.
-   `xprof get_llo_debug_string <logdir_or_session_id>`: Disassembles Low
    Level Optimizer (LLO) instructions (inner loops appear as `// Loop body
    not available in lite proto`).
-   `get_roofline_model` and `get_overview` report 0.0 GFLOP/s and 0% MXU for
    `tpu_custom_call` because XLA has no cost model for custom calls; use
    `get_kernel_stats` for latency and `get_llo_analysis` for instruction
    counts.
-   **Trace Validation**: Test LLO presence by calling `get_llo_analysis` and
    reading `success`, not by inspecting trace line names. A trace without LLO
    data returns `"reason": "LLO_DATA_ABSENT"`; take the re-capture flags from
    its `required_flags` list, not from the `remediation` prose. Add the flags
    in `optional_flags` only when the user asks for runtime LLO lanes. Older
    XProf builds lack `required_flags`; there, the required flag is the one
    quoted inside `LIBTPU_INIT_ARGS="..."` in the prose.
