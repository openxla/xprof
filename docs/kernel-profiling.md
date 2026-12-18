# Fine-Grained Performance Counters

Fine-grained runtime performance counters expose hardware activity inside Pallas
kernels and XLA custom calls—areas that otherwise appear as opaque blocks in
XProf traces.

XProf also offers static schedule visualization in the
[Kernel Viewer](kernel_viewer.md) and runtime instruction tracing via
[Custom Call Profiling](custom_call_profiling.md) (see
[Kernel Profiling and Visibility](kernel_profiling_and_visibility.md) for how
all three features fit together). While static schedules show compiled bundles
and runtime LLO tracing records which instructions executed, neither directly
measures runtime hardware stalls across TPU components. This guide explains how
to trigger, collect, and visualize fine-grained runtime performance counters in
a time-series format within the Trace Viewer.

> **Note:** This advanced feature is available for Ironwood (TPU7x) and
> subsequent versions.

## Enabling Fine-Grained Performance Counters

Enable performance counters through the
[Advanced Configuration Options](https://docs.jax.dev/en/latest/profiling.html#advanced-configuration-options)
in your JAX Profiler TPU options.

For basic kernel profiling for common performance counters, you can use default
kernel profiling settings:

```py
options = jax.profiler.ProfileOptions()
options.advanced_configuration = {
    "tpu_enable_kernel_profiling": True,
}
```

This setting profiles some standard TC counters every 1 us.

If you want more advanced settings, the example below uses all the available
settings:

```py
options = jax.profiler.ProfileOptions()
options.advanced_configuration = {
    "tpu_enable_periodic_counter_sampling" : True,
    "tpu_tc_perf_counter_sampling_options" : (
        'interval_us:1 scaling:0 counter_size_bits:1 indices:10 indices:11 indices:56 indices:57 indices:58'
    ),
}
```

*   `tpu_enable_periodic_counter_sampling`: Set this flag to signal that
    fine-grained performance counters should be collected.
*   `tpu_<component>_perf_counter_sampling_options`: Use these flags to
    configure sampling parameters and specify which counter indices to profile
    for a specific component (components are listed in the
    [Determining Counter Indices](#determining-counter-indices) section).
    Supported settings are detailed in the table below; settings not explicitly
    defined will use their default values.

| Field               | Description                              | Default     |
| :------------------ | :--------------------------------------- | :---------- |
| `interval_us`       | The frequency of counter collection in   | 10000 us    |
:                     : microseconds (*us*). The minimum         :             :
:                     : interval is 1 *us*.                      :             :
| `scaling`           | The number of bits to right-shift when   | 0           |
:                     : collecting counter values. Use this if   :             :
:                     : least significant bits (LSBs) are        :             :
:                     : unnecessary for your analysis. Scaling   :             :
:                     : helps reduce payload size and prevents   :             :
:                     : trace drops, while Trace Viewer will     :             :
:                     : automatically restore the original       :             :
:                     : values for display.                      :             :
| `counter_size_bits` | The bit-width of counters in the packed  | 3 (64 bits) |
:                     : payload. Valid values (n) range from 0   :             :
:                     : to 3, corresponding to a size of         :             :
:                     : `2^(n+3)` bits\: 0=8 bits, 1=16 bits,    :             :
:                     : 2=32 bits, and 3=64 bits.                :             :
| `indices`           | The specific counter indices to profile. | none        |
:                     : These are determined using the perf      :             :
:                     : counters tool (see instructions below).  :             :

## Determining Counter Indices

Use the **Perf Counters** tool to identify the specific indices for the
component you wish to profile. Follow these steps:

1.  Navigate to perf counters in any TensorBoard trace supporting perf counters.
2.  Enable "Show Zero Values" to get a complete list of counters profiled.
3.  Search for your target **component**. Use the **bolded** keywords from the
    table below as search queries to locate the correct counters:

Component | Keyword
:-------- | :------
TC        | vf\_chip\_**die0\_tc\_tcs**\_tc\_misc\_tcs\_stats\_tcs\_stats\_counters
SCS       | vf\_chip\_**die0\_sc\_0\_scs**\_sc\_stats\_counters
SCTC      | vf\_chip\_**die0\_sc\_0\_sctc\_0**\_sc\_stats\_counters
SCTD      | vf\_chip\_**die0\_sc\_0\_sctd\_0\_sc**\_stats\_counters
CMN       | vf\_chip\_**die0\_cmn\_cmnur\_0**\_cmn\_stats\_debug\_fixed\_stats\_counters
ICR       | vf\_chip\_chiplet\_**icr\_icr\_data\_0\_debug\_domain\_icr\_data\_stats\_packet**\_counters

4.  Identify your counter in the resulting table. Calculate the index as (**row
    index - 1**). Below is an example of the perf counters tool and the
    corresponding TC counters.

    ![Perf counters tool](./images/kernel_1.png)

### Using Default Counter Sets

To allow users to customize perf counter sampling options without having to
memorize desired counter indices, we have provided a few counter sets geared
towards specific use cases. To use these sets, simply add
`tpu_perf_counter_sets` to your configuration:

```py
options = jax.profiler.ProfileOptions()
options.advanced_configuration = {
    "tpu_enable_periodic_counter_sampling" : True,
    "tpu_tc_perf_counter_sampling_options" : (
        'interval_us:1 scaling:0 counter_size_bits:1 indices:2`
    ),
    "tpu_perf_counter_sets" : 'TC_COMPUTATION,TC_MEMORY',
}
```

Any sets provided will profile all indices in the set in addition to any
provided in the sampling options. The following table lists the currently
available counter sets:

| Name           | Components      | Description                               |
| :------------- | :-------------- | :---------------------------------------- |
| TC_COMPUTATION | TC              | Indices used for compute analysis on      |
:                :                 : TensorCore.                               :
| TC_MEMORY      | TC              | Indices used for memory overhead analysis |
:                :                 : on TensorCore.                            :
| SC_ACTIVITY    | SCS, SCTC, SCTD | Indices used for activity analysis on     |
:                :                 : SparseCore.                               :
| SC_MEMORY      | SCS, SCTC, SCTD | Indices used for memory overhead analysis |
:                :                 : on SparseCore.                            :
| HBM            | CMN             | Basic HBM profiling.                      |

## Visualizing Runtime Counters

In the Trace Viewer, collected counters appear as lines, based on the specified
indices and frequency. Selecting counter points opens a bottom modal displaying
its value, including the increment since the last data point and its
corresponding timestamp.

![Runtime counters](./images/kernel_2.png)

## Advanced: Event-Triggered Counter Sampling

In addition to periodic performance counter collection, you can configure
counters to sample based on external events, such as the execution of custom
calls or specific TPU instructions.

This event-driven approach provides sub-microsecond capture latency and highly
precise attribution. By comparing runtime performance against static execution
models, you can more effectively identify bottlenecks down to the bundle or
instruction level.

To enable event-triggered collection, replace the `interval_us` parameter with
`is_external_trigger:true` in your configuration. Example:

```py
options = jax.profiler.ProfileOptions()

# Example request for externally triggered collection
options.advanced_configuration = {
    "tpu_enable_periodic_counter_sampling": True,
    "tpu_tc_perf_counter_sampling_options": (
        "is_external_trigger:true scaling:0 counter_size_bits:1 indices:10 indices:11 indices:56 indices:57 indices:58"
    ),
}
```

![XProf Perf counter tool showing counter sampling](./images/counter_sampling.png)
