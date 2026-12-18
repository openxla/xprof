# Kernel Viewer

The Kernel Viewer shows how the XLA TPU compiler statically scheduled each HLO
op and custom-call kernel (such as Pallas kernels). Every instruction appears on
a timeline measured in **VLIW instruction bundles**, alongside source scopes,
compiler regions, live memory and register pressure, and per-unit static
utilization.

> **Note:** Kernel Viewer shows the compiler's **static schedule** (in
> bundles), not runtime execution. To see what actually ran on hardware, pair it
> with the [Trace Viewer](trace_viewer.md) using
> [Custom Call Profiling](custom_call_profiling.md) or
> [Fine-Grained Performance Counters](kernel-profiling.md).

## How to Enable

*   **XProf**: Install the latest nightly build:

    ```bash
    pip uninstall xprof tensorboard-plugin-profile
    pip install -U xprof-nightly
    ```
*   **JAX / `libtpu`**: Requires a `libtpu` version that supports LLO debug
    info registration (see [Custom Call Profiling](custom_call_profiling.md)).

Set `--xla_xprof_register_llo_debug_info=true` in `LIBTPU_INIT_ARGS` before
importing `jax`:

```python
import os

# Must run before `import jax`.
os.environ["LIBTPU_INIT_ARGS"] = "--xla_xprof_register_llo_debug_info=true"

import jax
```

After capturing a profile, open **Kernel Viewer** from the **Tools** menu, or
follow the **Kernel Viewer** link on a custom-call HLO op in
[Trace Viewer](trace_viewer.md) or [HLO Op Profile](hlo_op_profile.md).

## What You'll See

### HLO Ops Rail (Left Sidebar)

The collapsible **HLO Ops** rail lists compiled ops with registered LLO debug
info, grouped by HLO module and **ranked by bundle size** (largest first), so
the biggest schedules are easy to spot. From the rail you can search (**K**),
toggle by kind (`All`, `Custom-call`, `Other`), open the filter panel to filter
by busiest unit or vector register spills, change sorting or grouping, and open
multiple ops in tabs to switch between them.

### Schedule Timeline and Minimap

The timeline plots instructions against a bundle ruler: source scopes
(`Named Scope` and `Pallas Primitives`, collapsed by default), compiler
`Regions` (loops and branches), one lane per TensorCore functional unit (`MXU`,
`VPU`, `XLU`, `EUP`, `SALU`, `VLD`, `VST`, `DMA`, `Other`), followed by live
**Memory** (VMEM allocations, spills, and register counts) and **Utilization**
tracks.

*   **Reorder rows**: Drag the handle on the right edge of any row label to
    reorder lanes within its section (saved in browser local storage and
    mirrored to the minimap).
*   **Minimap**: Use the overview bar above the timeline to see the whole
    schedule at once—drag the lens to pan, drag its edges to zoom, or
    double-click to reset.

## Deep Dive into a Kernel

### Bottom Details Panel

Click any block or counter point on the timeline to inspect it in the details
panel below. Use the panel header's undo button to retrace in-panel navigation,
search to highlight all occurrences of an opcode, or copy a text summary.

*   **Instructions**: Shows bundle position, register dataflow (produces,
    operands, and clickable consumers), VLIW bundle occupancy and per-unit
    static utilization, clickable co-issued instructions in the same bundle, and
    the mapped source location.

![Instruction details panel](images/kernel_viewer_panel_instruction.png)

*   **Memory and Utilization counters**: Compares the value at the selected
    bundle against the op's mean and peak, alongside any instructions co-issued
    at that bundle.

### Region Analysis and Range Aggregation

*   **Click a span** (**Region** such as `loop.body`, **Named Scope**, or
    **Pallas Primitive**): Aggregates instruction mix, mean unit utilization,
    parent/child spans, and top opcodes—plus an expandable call stack on Pallas
    Primitives when available. Click an active unit pill to filter the
    instruction list live.
*   **`Shift`-drag a bundle range**: Aggregates instruction mix, mean unit
    utilization, live memory and register pressure (mean and peak), and top
    opcodes for that exact span.

![Region details panel](images/kernel_viewer_panel_region.png)

## New User Onboarding (Guided Tour)

On your first visit, an interactive **12-step guided tour** opens automatically
and adapts to your profile's ops. Each step spotlights part of the UI, plays the
gesture, and lets you try it live. Click the **Take the tour** flag icon in the
top bar to replay it anytime.

![Kernel Viewer guided tour welcome screen](images/kernel_viewer_tour_welcome.png)

## Related Documentation

*   [Kernel Profiling and Visibility](kernel_profiling_and_visibility.md)
*   [Custom Call Profiling](custom_call_profiling.md)
*   [Fine-Grained Performance Counters](kernel-profiling.md)
*   [Trace Viewer](trace_viewer.md)
*   [HLO Op Profile](hlo_op_profile.md)
