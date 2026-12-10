# `get_top_hlo_ops` Reference

This reference explains how to get a list of top HLO operations sorted by three
different criteria: Self Time, FLOPs, and Bytes Accessed. Use this to identify
which operations are consuming the most resources.

## Prerequisites

-   You must have the log directory path (`<logdir>`), direct run directory, or
    session ID for the specific XProf run you are attempting to analyze.

## Instructions

1.  Use the `xprof` command-line tool, providing the log directory or session
    ID:

    ```bash
    xprof get_top_hlo_ops <logdir>
    ```

    Optional flags:

    -   `--limit=<n>`: Maximum number of operations to return per category
        (default: 10).
    -   `--category_filter=<category>`: Filter operations by category (e.g.,
        `fusion`, `convolution`).
    -   `--op_name=<op_name>`: Return only operations matching this HLO
        instruction name. The filter is applied before `--limit`, so an op
        that ranks low still comes back. A leading `%` is optional
        (`%fusion.12` and `fusion.12` are equivalent), and the name matches
        exactly, as a `/`-separated path suffix, or as a base name covering
        all numbered variants (`broadcast_select_fusion` matches
        `%broadcast_select_fusion.4`). Use it to look up the source file and
        line of a specific op.

2.  Review the JSON returned by the tool, which contains three lists:

    -   `top_by_time`: Top operations by self time.
    -   `top_by_flops`: Top operations by FLOPs.
    -   `top_by_bytes_accessed`: Top operations by bytes accessed.

    Each item in these lists provides performance statistics and Python source
    line mapping:

    ```json
    {
      "name": "by_program/jit_train_step/convolution fusion/fusion.822",
      "category": "convolution fusion",
      "total_self_time_ms": 84.15,
      "occurrences": 432,
      "flops": 5.9e13,
      "bytes_accessed": 7.9e10,
      "flops_provenance": "xla_cost_model",
      "source_file": "layers/linears.py",
      "source_line": 99,
      "stack_frame": "models/gemma.py:163:14\nlayers/decoders.py:956:17"
    }
    ```

    -   `flops_provenance`: Indicates the source of FLOP and byte calculations:
        -   `"xla_cost_model"`: Standard XLA static cost model.
        -   `"derived_from_shapes"`: Contraction FLOPs (`2 * B * M * N * K`) and
            bytes derived from tensor shape annotations on custom calls (e.g.
            Pallas or Mosaic matmul kernels).
        -   `"opaque_custom_call"`: Custom call with unresolvable FLOPs
            (`flops` and `bytes_accessed` are `null`). Opaque custom calls
            are retained in `top_by_time` but excluded from `top_by_flops`
            and `top_by_bytes_accessed` so zero-FLOP placeholders do not
            pollute top-N rankings.

3.  Read totals from the truncation fields, not by summing a list. `--limit`
    applies to each list separately, so the sum of a list is not a total. The
    JSON also has these fields, computed before `--limit` drops rows:

    -   `truncated`: `true` if `--limit` dropped rows from any list.
    -   `total_records`: Number of matched operations (same value as
        `total_matched`).
    -   `returned_records`: Number of rows in `top_by_time`.
    -   `total_self_time_ms_all_records`: Sum of `total_self_time_ms` over all
        matched operations.

    Pass `--limit=0` to return every matched operation.

> [!NOTE] **Compilation Proto Requirement**: If operation profile data is
> missing from a trace session, ensure compilation was captured with
> `XLA_FLAGS='--xla_dump_to=<logdir> --xla_dump_hlo_as_proto'`.

## Example Usage

If the user says: "What are the top HLO ops for /path/to/logdir?", you should:

1.  Run the CLI command:

    ```bash
    xprof get_top_hlo_ops /path/to/logdir
    ```
2.  Summarize the top operations from each of the three lists (Time, FLOPs,
    Bytes Accessed) to the user.
