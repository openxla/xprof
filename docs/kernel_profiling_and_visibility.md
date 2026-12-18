# Kernel Profiling and Visibility

Standard XProf traces show a Pallas kernel or XLA custom call as one opaque
block. XProf's kernel profiling features open it up across three complementary
views: the compiler's static schedule, runtime Low-Level Optimizer (LLO)
instruction tracing, and fine-grained runtime hardware counters.

## How the Three Features Fit Together

| Feature | View | What it answers | Enabled by |
| :--- | :--- | :--- | :--- |
| **[Kernel Viewer](kernel_viewer.md)** *(Tools Documentation)* | Static schedule (bundles) | Which kernels are largest, which functional unit limits a loop, and where register spills occur. | `--xla_xprof_register_llo_debug_info=true` |
| **[Custom Call Profiling (Runtime LLO Tracing)](custom_call_profiling.md)** | Runtime instruction trace (Trace Viewer) | Which LLO instructions, Pallas primitives, and source lines ran, and when. | `--xla_xprof_enable_custom_call_tracing=true` |
| **[Fine-Grained Performance Counters](kernel-profiling.md)** | Runtime counters (Trace Viewer) | Whether the MXU is actually busy at runtime, or stalled on memory traffic and DMA sync waits (Ironwood / TPU7x+). | `"tpu_enable_kernel_profiling": True` |

Start with the static schedule in [Kernel Viewer](kernel_viewer.md) to find the
largest ops, inspect unit overlap, and spot register spills with zero runtime
overhead. Add [Custom Call Profiling](custom_call_profiling.md) when you need
runtime instruction-level order inside a custom call, and compare against
runtime [Fine-Grained Performance Counters](kernel-profiling.md) in the
[Trace Viewer](trace_viewer.md) to separate schedule bottlenecks from runtime
stalls.

## Quick Start

*   **XProf**: Kernel Viewer requires the latest nightly build (see
    [Kernel Viewer](kernel_viewer.md)); runtime LLO tracing and performance
    counters work on `xprof >= 2.24.0`.
*   **JAX / `libtpu`**: LLO flags require the versions listed in
    [Custom Call Profiling](custom_call_profiling.md);
    `tpu_enable_kernel_profiling` requires `libtpu >= 0.0.47`
    (`jax[tpu] >= 0.11.2`).

### 1. Set XLA flags before importing JAX

```python
import os

# Must run before `import jax`.
os.environ["LIBTPU_INIT_ARGS"] = "--xla_xprof_register_llo_debug_info=true"

import jax
```

To also capture runtime LLO instructions in Trace Viewer, append
`--xla_xprof_enable_custom_call_tracing=true` (opt-in: increases trace size
6–12x and can overflow the trace buffer; see
[Custom Call Profiling](custom_call_profiling.md) for vtrace frequency tuning).

### 2. Capture a profile

```python
options = jax.profiler.ProfileOptions()
# TPU7x+ only: enable runtime performance counters (omit on earlier TPUs).
options.advanced_configuration = {
    "tpu_enable_kernel_profiling": True,
}

with jax.profiler.trace("/tmp/xprof_logs", profiler_options=options):
  jax.block_until_ready(run_workload())
```

### 3. Open the profile

*   **Static schedule**: Open **[Kernel Viewer](kernel_viewer.md)** from the
    **Tools** menu, or follow the **Kernel Viewer** link on a custom-call HLO op
    in [Trace Viewer](trace_viewer.md) or [HLO Op Profile](hlo_op_profile.md).
*   **Runtime LLO instructions and counters**: Open
    **[Trace Viewer](trace_viewer.md)** and inspect the TPU device tracks.

## Guides and Tools

*   **[Kernel Viewer](kernel_viewer.md)** *(Tools Documentation)*: Static VLIW
    schedule viewer, HLO op filtering, bottom details panel, and guided tour.
*   **[Custom Call Profiling (Runtime LLO Tracing)](custom_call_profiling.md)**:
    Toolchain prerequisites, LLO flags, and vtrace frequency tuning.
*   **[Fine-Grained Performance Counters](kernel-profiling.md)**: Counter sets,
    sampling intervals, and event-triggered sampling.
*   **[xprof_kernel_demo.ipynb](https://github.com/openxla/xprof/blob/master/docs/xprof_kernel_demo.ipynb)**:
    Demo notebook for LLO registration and fine-grained runtime performance
    counters on a Pallas kernel.
