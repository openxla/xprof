# XLoop Engine

The XLoop Engine is how you answer a question that is surprisingly easy to get
wrong on a TPU: *is this kernel actually faster, and does it still compute the
same thing?*

It is the execution half of an optimisation loop — for a person tuning a
Pallas kernel by hand, or for an agent generating candidates and keeping the
ones that win. You give it a benchmark item containing a reference
implementation and one or two replacements, plus the code that generates their
inputs. It leases a chip per worker, compiles and warms up each
implementation, feeds all of them the same inputs, checks their outputs
against the reference, reads the device execution times back out of the XProf
trace, and leaves the traces behind so you can ask *why*.

```shell
xloop run kernels.jsonl /tmp/run --num_warmups=10 --num_executions=20
```

```
item             status           correct  opt correct  custom vs ref  verdict  opt vs ref  custom vs opt
---------------  ---------------  -------  -----------  -------------  -------  ----------  -------------
flash_attention  EXECUTE_SUCCESS  pass     pass         1.84x          faster   2.10x       0.88x
layer_norm       EXECUTE_SUCCESS  FAIL     pass         -              invalid  1.50x       -
```

The `layer_norm` candidate is not correct, so it gets no speedup and the
verdict `invalid`, however fast it ran.

## Install

Install the engine on the TPU host, in a Python 3.10 or newer environment.
PyTorch items need Python 3.11 or newer:

```shell
python3 -m venv ~/xloop_venv
source ~/xloop_venv/bin/activate
pip install "xprof[xloop]" "jax[tpu]" \
  --extra-index-url https://download.pytorch.org/whl/cpu
xloop doctor
```

*   The `xloop` extra installs JAX and, on Python 3.11 or newer, torch_tpu.
    On Python 3.10 it installs JAX only, and PyTorch items cannot run.
*   `jax[tpu]` adds the TPU runtime (libtpu). torch_tpu needs libtpu 0.0.50
    or newer. If you pin `jax[tpu]`, pin a version whose libtpu is that new.
*   The extra index gives the CPU build of torch, which torch_tpu needs.
    Without it, pip can download a much larger build of torch.
*   The engine imports JAX or torch only when an item needs it. A JAX-only
    host still downloads torch with the extra on Python 3.11 or newer.

To run the engine in a container, use the
[engine container image](deploy/Dockerfile). Its base image digest is a
placeholder of zeros, so `docker build` fails until you put in the real digest,
as the comment in the Dockerfile says.
[Where it runs](#where-it-runs) lists the other environments.

## Check a host with xloop doctor

`xloop doctor` checks that the host can run the engine. It prints one JSON
object: the overall `status` (`OK`, `WARN` or `FAIL`), the count per status,
and one record per check, with a `detail` line and, where one is known, the
`fix`. Each check has the status `OK`, `WARN`, `FAIL` or `SKIP`. Read the `fix`
of each check with `WARN` or `FAIL`. `xloop doctor` exits with 0 also when a
check fails, so it does not stop a script that runs `xloop run` next.

Check            | What it reads
:--------------- | :------------
`chips`          | The TPU chips on the PCI bus, the device nodes that this process can open, and the NUMA node of each chip.
`environment`    | The `TPU_*`, `MEGASCALE_*`, `TORCH_TPU_*` and `XLOOP_*` variables, and the compiler flag variables. Values of variables whose names contain `TOKEN`, `SECRET` or `KEY`, such as `XLOOP_MULTIHOST_TOKEN`, are printed as `<redacted>`.
`gce_metadata`   | On Compute Engine, the `accelerator-type` and `tpu-env` metadata that the TPU runtime reads. If they are missing, the fix gives the `gcloud` commands that add them.
`versions`       | The installed JAX, libtpu, torch and torch_tpu versions, and pairs that are known not to work together.
`jax_jaxlib`     | Shown only when the JAX and jaxlib versions differ.
`torch_stack`    | What PyTorch items need. It always runs. Without `--torch`, a host without torch_tpu gets `SKIP`. A problem with an installed torch_tpu, or any problem with `--torch`, is a `FAIL`.
`container`      | The container runtime, if any, and how the device nodes reach the container.
`lease_dir`      | That the lease directory is writable and, in a container, shared with the host.
`multihost`      | That the multi-host and multi-slice variables agree with each other.
`profiler`, `profiler_torch` | A profiler start and stop around one small operation, in a child process on one leased chip. `profiler_torch` runs only with `--torch`.

Flag                  | Default | Effect
:-------------------- | :------ | :-----
`--torch`             | false   | Also check what PyTorch items need, and fail if it is missing.
`--smoke`, `--nosmoke` | true  | `--nosmoke` skips the profiler checks. Use it on one host of a multi-host slice, where one process alone cannot start the TPU runtime.
`--lease_timeout_sec` | 60      | How long the profiler checks wait for a free chip.

## Why an engine instead of a script

Three things go wrong with the thirty-line benchmark script everyone writes
first, and each one produces numbers that look plausible and point in the
wrong direction:

1.  **Host timing measures the dispatch path, not the kernel.** Wrapping a
    jitted call in `time.perf_counter()` — even with `block_until_ready()` —
    times Python, JAX dispatch, the driver, and a host-device round trip. On a
    v6e that costs about **160 µs**, against **2.5 µs** of actual compute for
    a 1024³ matmul: the kernel is under 2% of the number, and a genuine 100×
    speedup reads as 1.7×. XLoop reads each sample's duration off the device
    plane of the trace instead.
2.  **A broken kernel is often a fast one.** A tile size that drops the tail
    of a reduction or an accumulator in the wrong dtype can easily run 3×
    faster. XLoop checks every sample's output against the reference on the
    exact same generated inputs before reporting a speedup.
3.  **A TPU VM usually has several chips and more than one person on it.** Two
    processes that both call `jax.devices()` collide on chip 0, while seven
    chips sit idle. XLoop brokers chips across the host: a worker leases what
    it needs, sees only those chips, queues when none are free, and releases
    its lease automatically even if `SIGKILL`ed. Several `xloop run`
    processes can share one host: each task leases one free chip from all the
    chips on the host, and `--max_local_workers` caps only its own run.

## What a run produces

`xloop run` writes a directory per `(item, input_config)` containing the
serialized `XLoopItem` with `execution_results` and `execution_report` filled
in, plus one XProf trace directory per implementation:

```
/tmp/run/
  items.json
  flash_attention/
    seq2048/
      reference_profile/          *.xplane.pb   (block 0)
      custom_profile/             *.xplane.pb   (block 0)
      custom_profile_block1/      *.xplane.pb
      reference_profile_block1/   *.xplane.pb
      results.json
```

When more than one implementation runs, each one's timed samples run in
blocks, and each block writes its own trace (see
[Alternating blocks](#alternating-blocks)).

Each result records how to read its numbers:

*   `execution_report.speedup_noise_band` is the relative band around 1.0
    inside which a speedup is indistinguishable from run-to-run noise. It is
    at least 2% and widens with the spread of the samples, up to 10%. It is
    never below the band of the chip that the run measured on: 2% on a v6e
    chip and 8% on a TPU7x chip, where a kernel timed against itself gave
    paired medians of 0.991, 1.028 and 1.080. A scoring policy can set the
    band of a chip family in `chip_noise_bands`.
*   `execution_report.verdict` is `VERDICT_FASTER`, `VERDICT_SLOWER`,
    `VERDICT_NO_CHANGE` or `VERDICT_INVALID` (the summary table and the
    `xloop run` JSON print `faster`, `slower`, `no change` or `invalid`). A
    faster or slower verdict needs the median per-sample
    reference-over-custom speedup (`median_speedup_over_reference`, the
    `custom vs ref` column) outside that band, and the whole 95% interval on
    that median (`speedup_lower_bound` to `speedup_upper_bound`) clear of
    the band: above `1 + band` for faster, below `1 / (1 + band)` for
    slower. Excluding 1.0 is not enough. The interval comes from the order of
    the per-sample ratios, so a few slow samples, such as a slow first
    sample, cannot make a verdict alone. With fewer than 6 samples there is no
    interval, and the verdict is no change. `execution_report.verdict_note`
    says why a speedup outside the band is still no change, or why the
    verdict is invalid: a config failed, its timing is invalid, a role that
    ran has no usable (positive) time, or a candidate's outputs do not match
    the reference.
*   With several configs, each config has the same weight. The geometric
    mean speedups average each config's median ratio. For the pooled median
    and its interval, each config gives the same number of ratios: the
    smallest number of samples over the configs, taken at evenly spaced
    ranks of its own sorted ratios. So a config with 20 samples cannot
    outvote a config with 4.
*   `execution_report.config_speedups` holds the speedup of each config,
    keyed by config name: the median paired speedup of that config, its
    95% interval, its noise band and its verdict. The rules are those of
    `execution_report.verdict`, on that config's samples only, and the band
    is never below the chip's band. A config that failed, has invalid
    timing, or whose custom outputs do not match is invalid. When the item's
    verdict is invalid, every config's verdict is invalid too. Configs that
    a request marks report-only are listed with `scored: false`. Each
    config's interval has 95% coverage on its own. With several configs, the
    chance that at least one of them shows a false faster or slower verdict
    is higher than for one config. The band makes this chance smaller,
    because the whole interval must clear it, but a caller that treats "no
    config is slower" as a hard gate must allow for it. The engine keeps the
    same 95% confidence for the item and for each config, so that the two
    verdicts follow the same rule.
*   `execution_report.optimized_speedup` holds the optimized role against
    the reference over the scored configs, and
    `execution_report.optimized_config_speedups` the same for each config.
    The fields, the statistics and the rules are those of the custom role:
    the median paired speedup (reference time over optimized time), its 95%
    interval, its noise band, which is never below the chip's band, and its
    verdict. A config that failed or has invalid timing, or optimized
    outputs that do not match, make the optimized speedup invalid. The
    custom role's verdict does not change. They are set when the optimized
    role ran, for example for an A/A run with a copy of the reference in the
    optimized role: that run measures the noise of the job, and its verdict
    is expected to be no change. The summary table prints the median in
    `opt vs ref` and the verdict in `opt verdict`. The `xloop run` JSON has
    `optimized_speedup` and `optimized_config_speedups`.
*   `correct` (and `opt correct`) is `pass`, `FAIL`, or `SKIPPED` when the
    outputs were not checked, for example because the item asks for no
    check. A skipped check leaves `*_outputs_match_reference` unset in the
    item, and the speedup is still reported.
*   All times in the item are in **microseconds**: each sample's
    `<role>_execution_time`, and the `<role>_trace_matched_execution_times`
    maps, whose `total_exec_time` entry is the whole execution.
*   `execution_results[<config>].<role>_role_result.timing_source` says
    whether the times were read off the device trace
    (`TIMING_SOURCE_TRACE`) or measured around the dispatch on the host
    (`TIMING_SOURCE_WALL_CLOCK`). Only trace times resolve a microbenchmark.
    `TIMING_SOURCE_INVALID` means a timing check failed, and the times are
    0. `timing_mode` says how a trace was cut into samples
    (`TIMING_MODE_MODULE` or `TIMING_MODE_WINDOW`). For trace times,
    `active_tensor_cores` lists the TensorCores that ran the role, and
    `scope_measurements` holds the per-sample time of each named scope that
    the run asked for or found, in microseconds, with a `status` such as
    `STATUS_OK` or `STATUS_NOT_FOUND`.
*   With an SQNR report (see [Output checks](#output-checks)),
    `outputs_sqnr` holds its summary, `outputs_sqnr_status` its worst leaf
    status, for example `OUTPUTS_SQNR_STATUS_OK` or
    `OUTPUTS_SQNR_STATUS_DTYPE_MISMATCH`, and `outputs_sqnr_db` the lowest
    finite SQNR of a leaf. The report keeps, per candidate over its configs,
    the worst status in `<role>_outputs_sqnr_status`, the lowest value in
    `<role>_outputs_min_sqnr_db`, and whether every report passed in
    `<role>_outputs_sqnr_passed`. The command-line JSON shows the status as
    text, for example `"exact"`.
*   `execution_results[<config>].environment` records the host, the Python,
    JAX, jaxlib, libtpu and XProf versions, the device kind, count and
    topology, and the compiler flags from `XLA_FLAGS` and `LIBTPU_INIT_ARGS`.
    Compare two results only when their environments match.

The traces are ordinary XProf log directories, and `trace_dirs` in the output
maps each `<config>/<role>` to its path. Point `xprof` at them to move from
*whether* a candidate is faster to *why*:

Question                                         | Tool
:----------------------------------------------- | :---
Which kernel dominates device time?              | `get_kernel_stats`
Which HLO ops cost the most?                     | `get_hlo_stats`, `get_top_hlo_ops`
Is it compute-bound or bandwidth-bound?          | `get_roofline_model`
Is the output numerically sound, not just close? | `verify_numerical_parity`

Pallas kernels appear in the device plane as `tpu_custom_call` with their HLO
op names intact.

> [!NOTE]
> `get_llo_analysis` and `get_llo_debug_string` will find nothing in traces
> collected on a Cloud TPU VM: they read an `llo_proto` XStat off the
> `/host:metadata` plane, and the GCE `libtpu` does not emit one.

## Writing an item

An item file is JSON, JSONL, textproto, or binary proto holding one or more
`XLoopItem` messages (defined in `xloop_item.proto` in the `protobuf` directory
next to this one). Items written
with older names still load, with a warning: enum values such as
`KERNEL_TYPE_JAX` or `CODE_STATUS_EXECUTE_SUCCESS`, and per-sample time fields
with a `_sec` suffix, whose seconds are converted to microseconds. Each item
carries the source text of up to three implementations — `reference_code`,
`custom_code`, `optimized_code` — and one or more named input configurations:

```json
{
  "name": "softmax",
  "kernel_type": "JAX",
  "reference_code": "import jax\n\ndef get_model_identifier():\n  return jax.nn.softmax\n",
  "custom_code": "...",
  "input_generation_configs": {
    "r4096_c512": {
      "input_generation_code": "import jax\nimport jax.numpy as jnp\n\ndef get_input_generator():\n  def generate(key):\n    return (jax.random.normal(key, (4096, 512), jnp.bfloat16),), {}\n  return generate\n",
      "atol": 1e-2,
      "rtol": 1e-2
    }
  }
}
```

Each entry in `input_generation_configs` is run and reported separately, so a
single item can sweep shapes or dtypes. Within a config, every implementation
is fed the exact same generated inputs for each sample.

### The module contract

**Implementation code** must define `get_model_identifier()`, returning the
callable to benchmark — a function, a `functools.partial`, a class (which is
instantiated), or a Flax module (whose parameters are initialized and bound).
Two optional attributes on the callable adjust how it is wrapped:

Attribute         | Effect
:---------------- | :-----
`static_argnames` | Forwarded to `jax.jit`, for shape or flag arguments.
`skip_jit`        | Do not wrap in `jax.jit` (for code that already is, or must not be).

If the callable accepts a `config_name` keyword, it receives the active config
name and that argument is marked static automatically, so one kernel can pick
block sizes per shape regime.

**Input-generation code** must define `get_input_generator()`, returning
`generate(key) -> (args, kwargs)`. If `generate` accepts `sample_index`, it
receives the iteration number. The module may also define `get_init_inputs()`
(constructor args when `get_model_identifier()` returns a class) and
`get_atol()` / `get_rtol()` (fallbacks when the config does not set them).

**Shared helpers** go in `auxiliary_modules`, keyed by dotted module name;
they are written into the worker's directory and imported normally.

## PyTorch sub-graph items

A PyTorch item is an `XLoopItem` with `"kernel_type": "TORCH"`. It times a
PyTorch sub-graph that runs through torch_tpu, and a Pallas kernel written for
that sub-graph. It has the same fields as a JAX item:

Field | Holds
:---- | :----
`reference_code` | A Python module. `get_model_identifier()` returns a `torch.nn.Module` class (built as `Model(*get_init_inputs())`), a module instance or a plain callable.
`custom_code`, `optimized_code` | The same contract. A Pallas kernel is a JAX function that is registered with `torch.tpu.pallas.jax_op` and called from `forward`.
`reference_auxiliary_modules`, `custom_auxiliary_modules`, `optimized_auxiliary_modules` | Extra modules by dotted name, for example the files that a model block imports. Each role gets its own copy and runs in its own process, so the reference and the candidate can hold different versions of the same module.
`input_generation_configs[name].input_generation_code` | `get_init_inputs()` returns the constructor arguments. `get_input_generator()` returns `generate(seed: int) -> (args, kwargs)` with CPU tensors. A module with `get_inputs()` instead also works: the engine seeds torch, NumPy and `random` before each call.
`atol`, `rtol`, `mesh` | As for a JAX item.
`execution_environments[].env` | Environment variables to set before torch_tpu loads.
`torch_options` | `compile_mode` (`COMPILE_MODE_COMPILED`, the default, or `COMPILE_MODE_EAGER`, whose times are for information only), `fullgraph` (unset means true; `false` allows graph breaks), `min_torch_tpu_version` (a PEP 440 version; the run fails with a user error when the installed torch_tpu is older, and a development or pre-release build of that version counts as older), `weight_transfer` (`WEIGHT_TRANSFER_STRICT_LOAD`, `WEIGHT_TRANSFER_TRANSFORM_STATE`, `WEIGHT_TRANSFER_SAME_SEED`, or unset to let the engine pick), `weight_seed` (when set, each built module seeds torch with it and calls `reset_parameters()` on every submodule that defines it, so roles of the same shape start from the same weights) and `role_import_roots` (an absolute directory per role, put first on the import path before the role's code loads; a `--role_path` for the same role takes its place).

How the engine runs a PyTorch item:

*   Each role is compiled with `torch.compile` and runs under
    `torch.inference_mode()`, with all parameters frozen. Backward sub-graphs
    are not supported.
*   Timing always uses window mode: a sample is the sum of all device modules
    between two separator operations of the engine. Without `--timing_mode`,
    the engine picks window mode for a PyTorch item and adds the note "window
    mode selected: PyTorch item" to its results. `--timing_mode=module` with
    a PyTorch item is a usage error.
*   The candidate gets the weights of the reference. The engine builds the
    reference under a fixed seed and loads its `state_dict` into the
    candidate with a strict load. A candidate with fused or re-laid-out
    weights defines `transform_state(reference_state_dict)` in its role
    module. The engine checks the names and shapes before the load, so a
    failed load leaves no reference weights in the candidate. If neither
    works, the engine builds both models under the same seed, and adds a note.
    Buffers that are not in the `state_dict` and plain tensor attributes are
    copied from the reference when their name, shape and dtype match.
*   `get_init_inputs()` is called once for each model, under the weight seed,
    so the two models cannot share mutable constructor arguments.
*   A role that changes its inputs, weights or buffers in place after its
    first call fails with a user error.
*   Outputs are made contiguous inside the compiled graph, so a view output
    does not add a copy to the measured time. Outputs can be tensors in
    tuples, lists, dicts and dataclasses. Python numbers and strings in the
    outputs are part of the structure: they must match the reference exactly
    and are not compared as tensors.
*   A block keeps at most 1 GiB of outputs on the device. Past that budget,
    the outputs of samples that are not picked for a full comparison are
    freed after their fingerprint.
*   A later block with `--block_warmups=0` compiles on warmup sample 0, which
    is never timed.
*   On more than one slice, the separator times of a PyTorch item include
    the cross-slice network, so the separator time check between roles is
    skipped, with a note.
*   The output checks are those of a JAX item (see
    [Output checks](#output-checks)), including `CORRECTNESS = "none"` in the
    input generation code.

### Example: a PyTorch reference and a Pallas candidate

`reference.py`:

```python
import torch


class Model(torch.nn.Module):

  def __init__(self, hidden):
    super().__init__()
    self.weight = torch.nn.Parameter(torch.ones(hidden))

  def forward(self, x):
    var = x.float().pow(2).mean(-1, keepdim=True)
    return ((x.float() * torch.rsqrt(var + 1e-6)) * self.weight).to(x.dtype)


def get_model_identifier():
  return Model
```

`candidate.py`, the same layer with a Pallas kernel:

```python
import jax
import jax.numpy as jnp
import torch
import torch_tpu  # Adds torch.tpu, including torch.tpu.pallas.
from jax.experimental import pallas as pl


# Rows per grid step. One block of 64 x 8192 bfloat16 values is 1 MiB, so the
# double-buffered blocks and the float32 temporaries fit in VMEM.
_BLOCK_ROWS = 64


def _kernel(x_ref, w_ref, o_ref):
  x = x_ref[...].astype(jnp.float32)
  inv = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
  o_ref[...] = (x * inv * w_ref[...]).astype(o_ref.dtype)


def _rmsnorm(x: jax.Array, w: jax.Array) -> jax.Array:
  rows, hidden = x.shape
  row_block = pl.BlockSpec((_BLOCK_ROWS, hidden), lambda i: (i, 0))
  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(pl.cdiv(rows, _BLOCK_ROWS),),
      in_specs=[row_block, pl.BlockSpec((1, hidden), lambda i: (0, 0))],
      out_specs=row_block,
  )(x, w.reshape(1, hidden))


_rmsnorm_op = torch.tpu.pallas.jax_op("xloop::rmsnorm", _rmsnorm)


class Model(torch.nn.Module):

  def __init__(self, hidden):
    super().__init__()
    self.weight = torch.nn.Parameter(torch.ones(hidden))

  def forward(self, x):
    return _rmsnorm_op(x, self.weight)


def get_model_identifier():
  return Model
```

`inputs.py`:

```python
import torch


def get_init_inputs():
  return [8192]


def get_input_generator():
  def generate(seed: int):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(4096, 8192, generator=g).to(torch.bfloat16)
    return (x,), {}
  return generate
```

Both implementations compute in float32, multiply by the float32 weight and
return the dtype of the input, bfloat16. The candidate has the same parameter
names as the reference, so the strict weight load works. The kernel reads 64
rows per grid step, so a block fits in VMEM. `jax_op` uses JAX only to export
the kernel when the graph is traced. The kernel then runs on the torch
tensors.

### Build an item from files with xloop pack

`xloop pack` builds an item from source files, so you do not have to put the
code into JSON strings by hand:

```shell
xloop pack --kernel_type=torch --reference=reference.py \
  --custom=candidate.py --inputs=t4096_h8192=inputs.py \
  --atol=1e-2 --rtol=1e-2 -o item.json
xloop run item.json /tmp/run
```

The tolerances allow for a different rounding of the bfloat16 outputs, because
the two implementations sum the squares in a different order.

Flag             | Effect
:--------------- | :-----
`--kernel_type`  | `jax` or `torch`.
`--reference`, `--custom`, `--optimized` | The source file of each role. `--reference` is required.
`--inputs`       | An input-generation module as `config_name=path`. Repeat the flag for several configs. It does not take a comma-separated list. At least one is required.
`--aux_dir`      | A directory of extra modules as `role=dir`, where role is `reference`, `custom`, `optimized` or `inputs`. Repeatable.
`--env`          | An environment variable as `NAME=value`. Repeatable.
`--atol`, `--rtol` | Tolerances for every config.
`-o`, `--output_path` | The output file. The extension picks the format: `.json`, `.jsonl`, `.txtpb` or `.pb`.
`--torch_compile_mode`, `--weight_transfer`, `--min_torch_tpu_version` | The `torch_options` of a PyTorch item. Empty leaves the option unset, so the engine default applies.
`--torch_fullgraph` | For a PyTorch item: compile the model as one graph. If you do not give the flag, the option stays unset and the engine compiles one graph. `--notorch_fullgraph` allows graph breaks.

### Example: a model block with patched modules

To test a patch to a block of a PyTorch serving stack:

*   Put the files of the block that the patch changes, as the block imports
    them, in `reference_auxiliary_modules`.
*   Put the same files with the patch applied in `custom_auxiliary_modules`.
*   Let `reference_code` build the layer from `get_init_inputs()` (the model
    configuration and the shapes of one rank) and call it in `forward`.
*   Add one input config per padded shape, because the graph is compiled for
    fixed shapes.
*   Put the environment variables that the stack sets in
    `execution_environments[].env`.

The candidate then needs no rewrite to JAX: the difference between the roles
is exactly the patched files.

Not supported yet: backward sub-graphs, dynamic shapes, and random number
generation inside the graph.

## CLI reference

```shell
xloop run ITEM_PATH OUTPUT_DIR [flags]
xloop summarize ITEM_PATH [--detailed_summary]
xloop chips
xloop pack --kernel_type=jax|torch --reference=PATH --inputs=NAME=PATH [flags]
xloop doctor [--torch] [--nosmoke] [--lease_timeout_sec=SEC]
xloop validate ITEM_PATH
xloop capture --run_dir=DIR --accelerator=NAME [flags]
xloop version
```

`xloop pack` is described in
[Build an item from files with xloop pack](#build-an-item-from-files-with-xloop-pack),
and `xloop doctor` in [Check a host with xloop doctor](#check-a-host-with-xloop-doctor).
`xloop chips` prints the chips that this process can lease and the current
lease state, without importing JAX. `xloop validate` checks an items file
without running it. It parses the code and does not import it. It reports the
errors of each item, for example a module without its entry point or a
negative tolerance, and exits with an error code when an item is not valid.
`xloop version` prints the package version and the Python version.
`xloop capture` writes the baseline record of a kernel on another platform,
for example a CUDA kernel that a Pallas port is graded against. First run the
kernel as the custom role of a PyTorch item, with
`--host_inputs_item_path` set to the port's JAX item, so that both use the
same host-made inputs and the same float64 oracle. Then run `xloop capture`
on that run's output directory. It writes `baseline_record.textproto`, the
goldens and the kernel source to an empty directory, and prints the path and
SHA-256 to set as the port item's `baseline_uri` and `baseline_sha256`. A
config is refused if it failed, if a sample has no device time, or if its
error against the float64 oracle is above the config's tolerances
(`--allow_inexact_baseline` accepts it). The PyTorch item's weights must come
from its input generator, because only those inputs are made on the host.

Each subcommand prints one JSON object on stdout, so a script can read the
result with a JSON parser. Errors are JSON too, with `status`, `reason` and
`error` keys, and a non-zero exit code.

`xloop run` flags:

Flag                   | Default | Effect
:--------------------- | :------ | :-----
`--num_warmups`        | 3       | Untimed iterations before tracing starts.
`--num_executions`     | 10      | Timed samples per implementation.
`--num_blocks`         | 2       | Timed blocks per implementation. See [Alternating blocks](#alternating-blocks).
`--xparity_ulp`        | false   | Also report output distances in ULPs. See [Output checks](#output-checks).
`--xparity`            | false   | Deprecated name of `--xparity_ulp`, kept so that older callers work. A different value from `--xparity_ulp` is a usage error.
`--xparity_sqnr`       | false   | Also report the SQNR of each output leaf, report only. See [Output checks](#output-checks).
`--xparity_sqnr_min_db` | auto   | The SQNR floor: `auto` for the floor of each leaf's dtype, or a positive dB value.
`--xparity_sqnr_enforce` | false | Make a sample whose SQNR report fails a mismatch. Turns the report on.
`--xparity_sqnr_strict` | true   | Run the SQNR checks beyond the floor. `--noxparity_sqnr_strict` checks the floor only.
`--min_sqnr_db`        | unset   | Enforce the SQNR report at this floor: `auto` or a dB value.
`--correctness_checks` | unset  | The checks that decide `correct` for float outputs: any of `allclose`, `ulp` and `sqnr`, comma-separated. Replaces the item's `CORRECTNESS`. See [Output checks](#output-checks).
`--max_ulp`            | unset   | The ULP limit of the `ulp` check, in place of the contract of each dtype. Adds `ulp` to the item's checks.
`--sampled_check_elements` | unset | Opt-in for very large outputs: the `ulp` check measures a declared strided sample of at most this many elements of a role's outputs over all samples. See [ULP report](#ulp-report).
`--lease_timeout_sec`  | 1800    | How long a worker waits for a free chip. See [Busy host](#busy-host).
`--roles`              | all     | Subset of `reference,custom,optimized`. Without `reference`, outputs are not compared, the optimized role is the baseline, and the custom speedup over optimized is still reported. The optimized role then sets the timing mode, the tolerances and the environment.
`--seed`               | 0       | PRNG seed for input generation.
`--tpu_topology`       | empty   | An accelerator shape such as `2x2`. Only its chip count is used, as the cap on concurrent workers when `--max_local_workers` is not set. It does not change the chips that a task leases.
`--max_local_workers`  | chips   | Cap on concurrent workers in this run. It does not choose the chips: each task leases any free chip on the host.
`--first_config_only`  | false   | Run only the first input config per item.
`--detailed_summary`   | false   | Add a `detail` key to the output, with the per-sample times of each item. The summary table does not change.
`--in_process`         | false   | Run serially in this process (for a debugger).
`--block_warmups`      | 2       | Warmup samples of a role's later blocks, before the rewarm samples (at most `--num_warmups`, and 0 is allowed). The first block of each role always runs all `--num_warmups`. If `--num_warmups` is smaller than 2, the default is `--num_warmups`.
`--use_chip_broker`    | true    | Lease a chip for each worker. Set `--nouse_chip_broker` only when something else already gives each process its devices.
`--verbose`            | false   | Show the output of the workers instead of capturing it.
`--timing_mode`        | empty   | `module` or `window`. See [How timing works](#how-timing-works). Empty picks `module`, except for PyTorch items and items with a `skip_jit` role, which use `window`. `module` with a PyTorch item is a usage error.
`--output_uri`         | empty   | Where to copy the run directory when the run ends: a `gs://bucket/prefix` URI or a directory. Required with `--multihost`.
`--multihost`          | false   | Run one item over every host of a slice or of several slices. See [Multi-host and multi-slice runs](#multi-host-and-multi-slice-runs).
`--coordinator_address` | empty  | `host:port` of the first host. Empty takes it from the platform.
`--process_id`, `--num_processes` | from the platform | The rank of this host and the number of hosts. Set both or neither.
`--role_path`          | none    | A trusted import directory for a role, as `role=dir`. Repeatable. It takes the place of the item's `torch_options.role_import_roots` for the same role.
`--worker_timeout_sec` | 1800    | How long one worker may run before it is stopped and its task is reported as `TIMEOUT`.
`--dump_dir`           | empty   | Write compiler dumps (HLO, the TPU low-level program and Mosaic) under this directory, one subdirectory per task.
`--llo_debug_info`     | false   | Register low-level program debug info with the profiler, so that a trace can map device time to bundles. Costs compile time.
`--warm_input_cache`   | true    | Compile a JAX item's input programs once per task, in a child that runs only the input-generation code, and copy them into each role's compile cache.
`--skip_env_check`     | false   | Do not stop a run on a Compute Engine TPU VM that lacks the TPU metadata (`accelerator-type`, `tpu-env`). By default the run exits with `USER_ERROR` (exit code 6) and prints the fix from `xloop doctor`, because the TPU runtime would wait for the metadata without end.
`--reference_code`, `--custom_code`, `--optimized_code` | empty | A source file that replaces that role's code in every item. The auxiliary modules of the item do not change.
`--input_generation_code` | empty | A source file that replaces the input-generation code of every config of every item. An item without a config gets one config, named `default`.
`--dump_layers`        | `hlo,llo,mosaic` | The compiler layers to dump with `--dump_dir`, as a comma-separated list.
`--dump_hlo_as_text`, `--dump_hlo_as_proto`, `--dump_hlo_pass_re`, `--dump_llo_*`, `--dump_mosaic_debug_info` | off | More dump controls for `--dump_dir`: the HLO format, the passes after which to dump, filters for the low-level program dumps, and debug info in Mosaic dumps.
`--enable_llo_analysis` | false  | Set the compiler flags that low-level analysis tools need in each worker, for example debug info for the profiler.
`--one_tensor_core`    | false   | On a chip with two TensorCores, check that each implementation ran on one TensorCore. It does not pin a role to a TensorCore: a role whose trace shows work on more than one TensorCore fails.
`--scope_measurements` | none    | A named scope to time in the trace of each implementation: a scope name, or `re:` and a regular expression that matches whole names. Repeat the flag for more scopes.
`--all_scopes_min_fraction` | unset | Also time each named scope under the item's scope that is open for at least this fraction of it, for example `0.01`. The value is above 0 and at most 1.
`--multihost_run_id`   | empty   | A name for a multi-host run, the same on every host. It keeps apart the traces of runs that share `--output_uri`. It needs `--multihost`.

`--role_path` and `--scope_measurements` repeat. They do not take a
comma-separated list. Only the JSON result goes to stdout. In a multi-host
run, only process 0 copies the run directory to `--output_uri`.

### Output checks

A run checks a candidate's outputs against the reference outputs in the parent
process, on host copies of the outputs, so the checks are the same for JAX and
PyTorch items.

The **exact checks** always run. A sample fails when its output structure,
shapes or dtypes differ from the reference's, when an integer or bool element
differs, when a PRNG key differs, or when a NaN or an infinity is not in the
same place as in the reference.

Float elements also get the **numeric checks** of the run's set. The set is
any non-empty combination of these checks, and a sample is correct only when
every check in the set passes:

*   **allclose**: every element is within the item's `atol` and `rtol`.
    The defaults are 1e-5, the `rtol` of `numpy.allclose`.
*   **ulp**: every element is within its limit in units in the last place
    (ULPs) of the reference dtype. The limit is the ULP contract that the
    `xparity` package gives for the dtype, or `MAX_ULP` / `--max_ulp`. See
    [ULP report](#ulp-report).
*   **sqnr**: each output leaf passes its SQNR floor and, unless
    `--noxparity_sqnr_strict`, the other checks of the `xparity` package's
    `sqnr` module. See [SQNR report](#sqnr-report).

Without `allclose` in the set, float elements skip the `atol` and `rtol`
test, and keep the exact checks.

The set comes from, in this order:

1.  `--correctness_checks`, for example `--correctness_checks=allclose,sqnr`.
2.  Else the item's `CORRECTNESS` in the input generation code, a literal
    that the engine reads without running the code:

    ```python
    CORRECTNESS = ["allclose", "sqnr"]  # Also a single name, e.g. "allclose".
    MAX_ULP = 4  # Optional: the limit of the ulp check. Needs "ulp" above.
    MIN_SQNR_DB = 60  # Optional: the floor of the sqnr check, or "auto".
    ```

    `CORRECTNESS = "none"` turns the comparison of values off, for JAX and
    PyTorch items. The structure, shapes and dtypes are still compared. The
    engine uses the value that the reference's process reads, so a candidate
    cannot turn the comparison off.
3.  Else `allclose` alone.

Anything that enforces SQNR adds `sqnr` to the item's set: `--min_sqnr_db`,
`--xparity_sqnr_enforce`, `$XLOOP_MIN_SQNR_DB` and a policy SQNR gate.
`--max_ulp` adds `ulp`. With `--correctness_checks`, the flag must name these
checks itself: for example, `--correctness_checks=allclose` with
`--min_sqnr_db` is a usage error. A run against a baseline record compares
the golden outputs with allclose only, so any other set is a usage error
there, including one that `--max_ulp` or an SQNR floor adds to. An enforced
SQNR floor (a flag or `$XLOOP_MIN_SQNR_DB`) with such a run stops `xloop run`
with one usage error before any task starts. An item with
`CORRECTNESS = "none"` can still run against a baseline record.

`MIN_SQNR_DB` is the item's floor for the sqnr check: a positive dB value or
`"auto"`. It needs `sqnr` in the item's `CORRECTNESS`, else the run stops
with a user error. The floor of a task comes from, in this order: a policy
SQNR gate, the flags (`--min_sqnr_db`, `--xparity_sqnr_min_db`,
`--[no]xparity_sqnr_enforce`), `$XLOOP_MIN_SQNR_DB`, the item's
`MIN_SQNR_DB`, and `auto`. The item's floor applies only when the task has
the sqnr check, and then `floor_source` is `item`.

> **Note:** the `auto` floor of a float32 output is 45 dB. That is far below
> the noise of an honest float32 kernel, so a float32 item that picks `sqnr`
> without `allclose` accepts a candidate that scales its outputs by 1.004
> (about 48 dB). Set a higher `MIN_SQNR_DB` for such an item, or keep
> `allclose` in the set.

> **Note:** the strict checks of the `sqnr` module derive their limits from a
> model of rounding noise, and do not loosen when the noise is far below the
> floor. A kernel with a very high SQNR (for example 90 dB or more) whose
> error is not spread like rounding noise can fail the block noise check
> while it passes `allclose`. The default set (`allclose` alone) does not
> enforce these reports. When an item picks `sqnr` for such a kernel,
> `--noxparity_sqnr_strict` checks the floor only.

The ulp and sqnr checks measure full outputs, so they check every sample,
not only the randomly picked ones. The set and its source (`default`, `item`
or `flag`) are in `results.json` as `correctness_checks` and
`correctness_checks_source`, and in each candidate's role result.

> **Warning:** the ulp check can fail correct kernels. A legal reordering of
> a float sum, such as another accumulation order or tiling, often moves
> results beyond the ULP contract. In an earlier study, about half of the
> configs that passed allclose were outside the default ULP contract. Pick
> `ulp` only for kernels that must match the reference bit for bit or
> nearly so, or set a `MAX_ULP` that the kernel's numerics allow.

The run can also measure two reports for information:

*   **ULP report**, with `--xparity_ulp`. How far each output is from the
    reference, in ULPs of the reference dtype, against the dtype's ULP
    contract.
*   **SQNR report**, with `--xparity_sqnr`. The signal-to-quantization-noise
    ratio of each output leaf.

#### ULP report

The report is per config, in `results.json` as `<role>_outputs_ulp` and
in the result as `<role>_role_result.outputs_ulp`. It has a `status`
(`STATUS_OK`, `STATUS_PARTIAL`, `STATUS_NOT_MEASURED` or `STATUS_ERROR`), the
largest and median distance, the ULP contract for the dtype, NaN and infinity
counts, dtype mismatches, and the worst element with its index and both
values. NaN and infinite elements are counted and left out of the distances.
It also has the sample counts (`samples_total`, `samples_measured`),
`truncated` when the element budget left a leaf unmeasured, a `histogram` of
the distances in the buckets `0`, `1`, `2`, `3-4`, `5-8`, `9-16`, `17-256`
and `>256`, and `max_tolerance_ratio` when the item has scalar tolerances.
The per-sample detail stays in `results.json` only.
The summary table gets a `max ULP` column for the custom implementation, and
an `opt max ULP` column for the optimized one. A cell shows the largest
distance, or, when a config is over its contract, that config's distance and
how far over, for example `64 (32x contract)`, even when another config has a
larger distance within its contract.

The report-only report never changes `correct`. A scoring policy can gate on
it with `max_ulp` and `require_ulp_report`, which also turn the report on.

With `ulp` in the run's checks, the report is enforced: it measures every
element of every sample, with no element budget, and a sample fails with a
reason that starts `ULP check failed` when a leaf is over its limit, or has a
NaN or an infinity in another place. A leaf that cannot be measured in full
fails the sample with `ULP measurement error`.
Integer leaves have a limit of 0, and `MAX_ULP` and `--max_ulp` set the
limit of float leaves only. The enforced report also has `enforced`,
`passed`, `limit_source` (`contract`, `item` or `flag`) and
`max_ulp_limit`. Across adaptive sample rounds, a report fails when any round
failed.

For very large outputs, `--sampled_check_elements=N` makes the enforced ULP
check measure a strided sample of at most `N` elements of a role's outputs
over all samples, and at least one element of each leaf. The parent picks
where the stride of each leaf starts after the code under test has exited, so
that code cannot know which elements are measured. The report declares the
sample: `sampled` is true, `sampled_check_elements` is `N`, `leaves_sampled`
counts the sampled leaves, and each sampled leaf has its `sample_stride`. The
`UlpReport` of the item keeps `sampled` and `sampled_check_elements` as
fields, and its `detail` starts with "sampled check". A sampled leaf passes
the measurement test, and its measured elements must be within the limit. It
is never the default, and a sample can miss a wrong element between the
strides. It changes only the ulp check: `allclose` and `sqnr` still measure
every element.

#### SQNR report

Each output leaf of each checked sample gets an `xparity` leaf report: the
SQNR in dB, a status, and whether it passed. A leaf passes when its SQNR is
at least its floor and, in strict mode (the default), when the other checks
pass too: block noise, single-element spikes, correlation and column noise.

*   The floor `auto` comes from the output dtype: 49.6 dB for bfloat16,
    67.66 dB for float16, 25.52 dB for float8_e4m3, and 45 dB for float32 and
    wider. A dB value sets the floor of every leaf.
*   A candidate float with fewer mantissa bits than the reference float (for
    example float8 for a bfloat16 reference) fails as `dtype_mismatch` at the
    floor of the reference dtype, so a candidate cannot lower its own floor.
*   A report-only run measures leaves until their reference and output bytes
    reach 64 MiB, and skips the rest as `skipped_over_budget`, which passes.
    An enforced run measures every leaf of every sample, and keeps every
    sample's full outputs for that.
*   The top-level `threshold_db` and `threshold_source` are the floor of the
    leaf with the lowest SQNR (`worst_sqnr_sample`, `worst_sqnr_leaf`).
    `worst_sqnr_sample` is an index into the ascending list of samples that
    both the role and the reference kept, not a sample position.

The full report is in `results.json` as `<role>_outputs_sqnr`, and its summary
in `<role>_role_result.outputs_sqnr`, with the floor that the run asked for
(`min_db`) and where the floor and the enforcement came from (`floor_source`:
`default`, `flag`, `env`, `policy` or `item`). On several hosts, every host
uses the settings of process 0.

Enforcement follows these rules, in order:

1.  A policy with `gates.min_sqnr_db` (a dB value) or `gates.min_sqnr_db_auto`
    enforces a strict report at that floor. A flag may repeat the floor, but
    a different floor, `--noxparity_sqnr_enforce` or `--noxparity_sqnr_strict`
    is a usage error. The gate passes only with a complete, enforced, strict
    report at its floor that passed. A report that failed fails the gate as
    `min_sqnr_db`. A missing report, a report that could not be measured, or
    a report with other settings fails it as `missing_config`, because the
    run did not measure what the gate needs. An SQNR gate needs a reference
    run, so a policy with `basis: BASIS_BASELINE_RECORD` cannot have one.
2.  `--min_sqnr_db` sets the floor and enforces it. It cannot be combined
    with `--xparity_sqnr_min_db` or `--noxparity_sqnr_enforce`.
3.  Else `--xparity_sqnr_min_db` and `--[no]xparity_sqnr_enforce`, when either
    is given, decide.
4.  Else a non-empty `$XLOOP_MIN_SQNR_DB` sets the floor and enforces it, and
    the report records the variable in `floor_env`.
5.  Else the floor is `auto` and the report is off unless `--xparity_sqnr` is
    set.

The `sqnr` check of the run's check set (see [Output checks](#output-checks))
also enforces the report, at the floor that these rules give, else at the
item's `MIN_SQNR_DB`. When only the item's `CORRECTNESS` asks for it, or the
floor is the item's, `floor_source` is `item`.

An enforced failure makes the sample a mismatch, with a reason that starts
with `SQNR check failed`. A sample that cannot be measured fails with
`SQNR measurement error`. The default scoring policy has no SQNR gate.

#### Relative SQNR gate and the oracle

An absolute floor cannot tell a bfloat16 kernel that rounds well from one
that is a little wrong: a candidate that scales its outputs by 1.004 is about
48 dB from the exact result, above many floors. The relative gate compares
the candidate with the reference instead. With
`gates.max_sqnr_drop_db_vs_reference: N` in the policy, the run measures
every role against an oracle. The oracle is the item's `oracle_code`, or the
reference itself when the item has none. `XLoopItem.oracle_device` says where
it runs:

*   `ORACLE_DEVICE_F32_HIGHEST`: on the device that the roles use, after the
    role blocks, in a child of its own. Floating-point inputs below 32 bits
    are widened to float32, and matrix products run at the highest
    precision: `jax.default_matmul_precision("highest")` for JAX, and
    `torch.tpu.precision(torch.tpu.Precision.HIGHEST)` for PyTorch on
    torch_tpu (`torch.set_float32_matmul_precision("highest")` elsewhere).
    The oracle gets the same inputs as the roles, so it needs no host round
    trip and also runs with `--multihost`: every host runs the oracle child
    on its own devices, as it runs a role child, and every host drops the
    oracle when it failed on any host. A PyTorch item needs one rank on one
    host for either mode. `oracle` is
    `float32-highest-oracle-code` or `float32-highest-reference`. Because
    the inputs are widened, a reference whose layout depends on the input
    dtype (for example a packed 8-bit cache) can fail in this mode. Use
    `ORACLE_DEVICE_CPU_F64` or an `oracle_code` that takes float32 inputs.
    A large item can also run out of device memory in this mode. Then, on
    one host, the engine runs the CPU float64 oracle once in its place: the
    CPU child of a PyTorch item, or the float64 oracle of the child that
    made a JAX item's inputs on the host. `oracle_device` in `results.json`
    is then `ORACLE_DEVICE_CPU_F64`, `oracle_device_fallback` holds the
    device error, and each role's `timing_notes` say that the fallback
    happened. Without a CPU oracle (several hosts, or a JAX item without
    host-made inputs), the oracle is not measured, and `oracle_note` says
    why there was no fallback. Known limit: the out-of-memory check reads the
    error text. An error counts when its type is `OutOfMemoryError`, when its
    text says "out of memory", or when a `RESOURCE_EXHAUSTED` text also names
    memory ("memory", "HBM", "allocat" or "bytes"). Another
    `RESOURCE_EXHAUSTED` error, or an out-of-memory error with other words,
    gives no fallback.
*   `ORACLE_DEVICE_CPU_F64`: on the host CPU, in float64. For a JAX item,
    the oracle runs in the child that makes the inputs on the host, and the
    roles run on those inputs. For a PyTorch item, it runs in a CPU child of
    its own: the child builds the reference with the item's seeds and
    `torch_options`, gives `oracle_code` the reference weights as a
    candidate gets them, converts the module and the inputs to float64 and
    saves the outputs of every sample. `oracle` is `float64-oracle-code` or
    `float64-reference`. One host only.
*   Unset: the engine picks after the role blocks, from the dtypes of the
    reference's output leaves (`leaf_meta` of its role child). Every
    floating-point leaf float32 or wider (complex64 and complex128 count as
    wide), or no floating-point leaf at all, picks `ORACLE_DEVICE_CPU_F64`.
    Any narrower floating-point leaf, such as bfloat16, float16 or a float8
    type, picks `ORACLE_DEVICE_F32_HIGHEST`. A JAX item then runs on
    host-made inputs, so that both modes are possible.

A run with a baseline record or a host-prep item always uses the CPU float64
oracle, because the record's own oracle error was measured that way. The
mode that was used is in `results.json` as `oracle_device`, and in each
role's `oracle_error.device`. Each role's `oracle_error` records its error
and its SQNR (`sqnr_db`) against the oracle. The reference and the candidate
are always measured against the same oracle outputs. The gate fails as
`sqnr_drop_vs_reference` when the candidate's SQNR is more than `N` dB below
the reference's, or when the two roles carry different oracles. With adaptive
sample rounds, each round makes its own inputs, so the gate reads the round
with the largest drop: both roles keep the SQNRs of that one round. When the
oracle cannot be measured, `results.json` has an `oracle_note` that says why,
and each role without an `oracle_error` gets that note in its
`timing_notes`. A missing SQNR fails the gate as `missing_config`, with the
note. A reference whose SQNR is NaN fails it as
`reference_golden_error_nonfinite`. The gate needs a reference run, so a
policy with `basis: BASIS_BASELINE_RECORD` cannot have one. Without the gate,
the oracle errors are information only.

A candidate whose SQNR against the oracle is more than `N` dB below the
reference's has wrong outputs, as for any other failed output check: the
result blames the candidate with a reason that starts
`sqnr_drop_vs_reference`, `custom_outputs_match_reference` in the
`execution_report` is false, and the verdict is `VERDICT_INVALID`. The score
also fails, with the reason in `score.gate_failures`. The other failures of
the gate (a missing SQNR, two different oracles, a NaN reference SQNR) say
nothing about the candidate's outputs, so they change only the score.

An absolute floor is measured against the reference outputs. A candidate that
is more accurate than a lossy reference can still fail it: in one study, a
kernel was 53.7 dB from a float64 oracle and the bfloat16 reference 42.5 dB,
yet the 49.6 dB `auto` floor against the reference failed the kernel. For an
item with an oracle, prefer the relative gate: the drop of such a kernel is
negative, so it passes, and a candidate that is worse than the reference by
more than `N` dB still fails.

Known limits of the SQNR report:

*   The input-passthrough check of `xparity` does not run, because the parent
    process holds the outputs but not the inputs.
*   A leaf path is its index in the flattened output (`[0]`, `[1]`, or `""`
    for an output that is one array), not a key path.
*   Leaves are host arrays. Shard layouts are not compared, and PRNG keys
    compare as their key data.
*   The ULP report measures a strided sample of a leaf that is over its
    element budget, so its `max_ulp` can be lower than the full leaf's.
*   The tree check compares leaf counts. Two outputs with the same leaf count
    but another structure are measured leaf by leaf. The allclose check still
    fails them.
*   With more adaptive rounds, the report covers the first round. A later
    round's enforced failure still makes its samples mismatch.
*   A run without a reference role, or an item with `CORRECTNESS = 'none'`,
    makes no SQNR report, so an enforced floor from a flag or the environment
    has nothing to check. A policy gate fails such a run as `missing_config`.
*   With several hosts, an invalid `$XLOOP_MIN_SQNR_DB` on one host stops
    that host with a usage error before the hosts meet, so the other hosts
    wait until their timeout.
*   An enforced run keeps every sample's full outputs in the parent process
    and measures every leaf with no byte budget, after the samples run and
    outside the task deadline. Large outputs cost memory and time: the
    allclose, ULP and SQNR checks all run on host copies, one sample after
    the other. Only the ULP check has a sampled mode
    (`--sampled_check_elements`). The enforced SQNR check has none, because a
    leaf that it skips would pass.

### Busy host

A worker waits up to `--lease_timeout_sec` for a free chip. If it gets none, it
does not run. Its result has the status `BUSY`, and `xloop run`
returns `"status": "BUSY"` with a `busy` list that names each such item and
config, its position in the wait queue, the chip count and the timeout. A busy
run can succeed later without changes. A task that got a chip records it in
its result as `leased_chips` (the PCI slots, one entry per chip) and
`leased_device_paths`.

## How timing works

Each sample's time is read from the `XLA Modules` line of the `/device:TPU:*`
plane in the `.xplane.pb` trace. The harness runs a small marker op between
samples so consecutive executions of the computation under test are cleanly
separated on the device timeline and can be matched by position.

Only executions of the benchmarked module count. A sample can also run other
modules, for example a `jit__multi_slice` module that moves a sharded input
before the computation. The harness records the module name of the jitted
implementation (such as `jit__matmul`), and `timing_modules` in the role's
`<role>_role_result` lists it. For an implementation with its own jit boundary
(`skip_jit`), the name is not known, and the engine times the module that runs
on the most devices.

If a trace cannot be parsed, the engine falls back to wall clock rather than
failing, and records which it used in each role's `timing_source`
(`TIMING_SOURCE_TRACE` or `TIMING_SOURCE_WALL_CLOCK`). **Check `timing_source`
in any automated loop**: a wall-clock result includes the ~160 µs dispatch
floor and is not a valid kernel measurement. A wall-clock role gets a
`timing_suspect:` note, so `speedup_reliable` is False. On a CPU, where there
is no device trace, a verdict is a smoke test only: host noise can make an A/A
run show "faster" or "slower". A list of per-sample times that
does not have one entry per sample makes the timing of every role invalid.

Device time still includes real on-device fixed costs (such as an input copy
or a dtype conversion at the boundary), so `K` back-to-back operations cost
`a + b·K`, not `K·b`.

### Wall-clock check

The device time of a sample counts only if its wall-clock time agrees
(`_check_wall_clock` in `xloop_worker_lib.py`):

*   A paired sample counts when the device time of the reference or of the
    candidate is above 200 µs. Below that, host dispatch dominates the wall
    time. Either role counts, so that a candidate cannot escape the check by
    making its own device time small.
*   The check runs only when at least 50% of the paired samples count.
    Otherwise the role gets the timing note `wall-clock gate not applied`,
    and its speedup rests on the device times alone.
*   The timing of the candidate is invalid when the median, over the counted
    samples, of its device speedup divided by its wall-clock speedup is above
    1.5.

In a multi-host run, every sample also has a fixed wall-clock cost for the
synchronization of the hosts: about 0.4 ms per sample on two v6e-8 slices.
That cost makes the wall-clock speedup of a small kernel smaller, so the check
removes it first:

*   For each role, the check takes the median, over the paired samples, of
    the wall-clock time minus the device time. The smaller of the two medians
    is the fixed cost that both roles pay. A candidate that adds work on the
    host makes only its own median larger, so that work stays in its
    wall-clock time.
*   Both wall-clock times of each sample lose this cost, but never fall below
    the device time of the sample. Then the check runs as above.
*   The results record the cost as `<role>_wall_gate_fixed_cost_sec`.

A run on one host keeps its wall-clock times as they are.

### Runs on more than one device

A worker can see more than one `/device:TPU:<id>` plane, for example when the
computation is sharded over its chips or a chip has more than one TensorCore.
The engine reads every such plane and aligns each one with the samples on its
own. A computation is done only when its last device is done, so:

*   The time of a sample is the **largest** of its device times.
*   `timing_device` records, in each role result, the device that was slowest
    in the most samples. Ties go to the device with the lowest id.
*   Each sample's `<role>_device_execution_times` map holds every device's
    time for that sample, in microseconds. The map is empty when there is only
    one device.
*   A device whose plane holds fewer samples than ran cannot be aligned by
    position, so it is left out. `timing_notes` records, in each role result,
    one entry for each device that was left out and why, and also why a role
    fell back to wall clock.
    Check it if one device of a run could be slower than the reported time
    shows.

With one device, the reported times are that device's times, as before.

### Alternating blocks

The state of a device can drift during a run, for example its clocks or its
temperature. If every sample of the reference ran before every sample of the
candidate, such a drift would favor the implementation that runs later, even
when the two are identical.

So when more than one implementation runs, the engine splits the timed samples
into `--num_blocks` contiguous blocks (2 by default) and runs the blocks of the
implementations in a balanced order. Even passes go forward through the
implementations and odd passes go backward: `A B B A` for two
implementations, `A B C C B A` for three. A drift that is linear in time then
adds the same time to each implementation.

*   Each implementation is compiled and warmed up just before its first block.
    Before each later block it runs `--block_warmups` of its warmup samples
    again, untimed, and then a fixed number of rewarm samples, because the
    other implementations ran in between and changed the device caches and
    possibly the clocks.
*   Each block writes its own trace: block 0 to `<role>_profile`, and block `k`
    to `<role>_profile_block<k>`. `trace_dirs` in the output points to block 0.
*   Each block is aligned with the device trace on its own, with the number of
    samples it ran, and the blocks are joined in sample order. Every
    implementation sees the same inputs in the same positions, so sample `i` of
    the reference still pairs with sample `i` of the candidate.
*   If one block of an implementation cannot be aligned, that implementation
    gets no trace times and falls back to wall clock, with the reason in
    `timing_notes`. A missing block would move every later sample out of its
    pair.
*   A device that is not used in every block is left out, with a note.
*   A single implementation runs in one block, as before.

## How chip sharing works

Each `(item, config)` task runs in its own subprocess holding a lease from the
broker:

```mermaid
flowchart LR
  A["item file"] --> B["orchestrator<br/>(xloop_lib)"]
  B --> C["chip broker"]
  C -->|"lease + env"| D["worker subprocess"]
  D --> E["harness<br/>(eval_jax_lib or<br/>eval_torch_tpu_lib)"]
  E --> F["trace + results"]
```

A subprocess per task is required because `libtpu` reads its device-selection
variables and `LIBTPU_INIT_ARGS` once at initialization. It also gives each
item a clean compilation cache and contains a `libtpu` segfault to the worker
that caused it.

Leases live in `/tmp/xloop_chips` (host-global, mode `1777`) as `flock` locks
held on open file descriptors. The path does not follow `TMPDIR`.
`XLOOP_LEASE_DIR` sets another path. Each lock file is named by the chip's PCI
slot, so a chip keeps one lease even if its index changes between runs:

*   Because the directory is host-wide rather than per-user, two people on the
    same VM see the same lease state and do not get handed the same chip. The
    first user creates the directory with mode `1777`, and later users accept
    it. A directory of another user with any other mode is refused.
*   A lock or ticket file that a broker did not create (a FIFO, a symbolic
    link or a hard link) is reported, and only that chip is skipped.
*   Because the lock is tied to the open descriptor, a worker killed with
    `SIGKILL` releases its chip through the kernel the instant it dies.
*   When a worker's environment is constructed, all three `libtpu`
    device-selection variables (`TPU_VISIBLE_DEVICE_PATHS`,
    `TPU_VISIBLE_CHIPS`, `TPU_VISIBLE_DEVICES`) are cleared before setting the
    one for the lease, so an exported variable in the caller's shell cannot
    silently outrank it.
*   A worker is pinned to its chip by device path
    (`TPU_VISIBLE_DEVICE_PATHS`), which works for both `/dev/vfio/*` and
    `/dev/accel*` chips. Only chips from `XLOOP_NUM_CHIPS`, which have no
    device node, are pinned by index (`TPU_VISIBLE_DEVICES`).
*   A run that needs more chips than are currently free waits in FIFO order
    and logs its queue position. A waiter that stops polling for 10 seconds,
    for example a stopped process, no longer holds back younger waiters. It
    gets its place back when it polls again.

`xloop chips` inspects PCI devices in `/sys/bus/pci/devices` and probes the
lock files without importing JAX — importing JAX would itself claim every
visible chip. A chip counts only if its device node is a character device
that this process can read and write: `/dev/vfio/<iommu group>`, the
per-device node `/dev/vfio/devices/vfioN`, or else the `/dev/accelN` node that
`/sys/class/accel` maps to its PCI slot. A chip with two PCI functions keeps
the node of each function, and it is found also when only one function is
visible. So a container that exposes a subset
of the host's chips sees only that subset. If the platform has already set one
of the `TPU_VISIBLE_*` variables, discovery keeps only the chips that variable
selects, by the same precedence `libtpu` uses (`TPU_VISIBLE_DEVICE_PATHS`,
then `TPU_VISIBLE_CHIPS`, then `TPU_VISIBLE_DEVICES`). Index entries count the
usable chips in sorted device-path order, as `libtpu` does, so
`/dev/vfio/10` comes before `/dev/vfio/9`. The `index` of a chip in
`xloop chips` follows that order, and `device_paths` and `device_indices` list
its nodes and device ordinals. A PCI tree that
is missing or unreadable, as in many containers, yields no chips rather than
an error; `XLOOP_NUM_CHIPS` overrides discovery with a fixed count.

If a host runs its own accelerator manager, list its socket or config paths in
`XLOOP_FOREIGN_MANAGER_PATHS` (colon-separated); the broker then refuses to
hand out leases while any of them exists.

The broker is cooperative and exclusive: a lease owns a whole chip for the
duration of the worker, and a non-XLoop process that opens `/dev/vfio/*`
directly is not stopped from doing so (the kernel's single-open rule on a vfio
group is the only hard boundary).

## Where it runs

The engine needs a host with TPU device nodes that the process can open, a
writable directory for traces, and nothing else: no privileged mode, no open
port and no profiler server on a single host. Run `xloop doctor` first in each
new environment. The [deploy directory](deploy/) has a Dockerfile, GKE
manifests and launch scripts.

Environment | How to run | Notes
:---------- | :--------- | :----
Cloud TPU VM, one host (v5e or v6e, also spot and queued resources) | `xloop run` on the VM | Several `xloop run` processes on one VM share the chips through the lease directory.
Compute Engine TPU machine types (v5p, v6e, TPU7x) | `xloop run` on the VM | A plain TPU7x VM can lack the `accelerator-type` and `tpu-env` metadata, and then the TPU runtime does not start. `xloop doctor` reports it, and `xloop run` stops before it starts a worker. [deploy/gce_tpu7x_metadata.sh](deploy/gce_tpu7x_metadata.sh) adds the metadata.
GKE Standard, one host (Job, JobSet, Kueue, xpk) | [deploy/gke_job_single_host.yaml](deploy/gke_job_single_host.yaml) | One pod requests every chip of the node, and the engine splits them between its workers. Results go to `--output_uri`, because the pod file system goes away with the pod.
GKE TPU7x, two containers per pod | [deploy/gke_tpu7x_two_container_pod.yaml](deploy/gke_tpu7x_two_container_pod.yaml) | GKE 1.34.1-gke.1100000 or later, with the Topology Manager scope `container`. Each container gets 2 chips of one NUMA node.
Docker on a TPU VM | [deploy/docker_shared_lease.md](deploy/docker_shared_lease.md) | `--device /dev/vfio` instead of privileged mode. Mount one host directory as `XLOOP_LEASE_DIR` in every container that shares the chips.
Multi-host Cloud TPU VM slice | [deploy/tpu_vm_multihost.sh](deploy/tpu_vm_multihost.sh) | See [Multi-host and multi-slice runs](#multi-host-and-multi-slice-runs).
Multi-slice, queued resources | [deploy/queued_multislice.sh](deploy/queued_multislice.sh) | See [Multi-host and multi-slice runs](#multi-host-and-multi-slice-runs).
GKE multi-host and multi-slice (JobSet) | [deploy/gke_jobset_multihost.yaml](deploy/gke_jobset_multihost.yaml), [deploy/gke_jobset_multislice.yaml](deploy/gke_jobset_multislice.yaml) | The same engine code as on a TPU VM slice.
Kaggle, Colab, GKE Autopilot, Ray, Vertex AI, Batch | `xloop run` in the job | Not tested yet. The engine needs neither privileged mode nor host networking on one host. Where the PCI tree cannot be read, set `XLOOP_NUM_CHIPS`.
NVIDIA GPU host, one host (JAX items only) | `xloop run` on the host | See [NVIDIA GPU hosts](#nvidia-gpu-hosts). Tested on one H100 with JAX 0.12.1.

Not supported: Pathways on Cloud (the user process has no TPU device), and
TPU v2 to v4.

On a chip with two TensorCores (v5p, TPU7x), JAX sees two devices per chip.
Give such an item a mesh that uses both devices: a reference that uses one of
them leaves half of the chip idle, and a sharded candidate then shows a false
speedup of about 2x. Run-to-run noise on these chips is also larger than on
v6e, so read `verdict`, not the interval alone.

### NVIDIA GPU hosts

JAX items, Pallas kernels with the Triton backend included, also run on a
host with NVIDIA GPUs and no TPU. Install JAX for CUDA, in Python 3.11 or
newer:

```shell
pip install "xprof[xloop]" "jax[cuda12]"
```

*   The chip broker finds each GPU on the PCI bus and leases it by its
    `/dev/nvidia<N>` node. A lease sets `CUDA_VISIBLE_DEVICES` and
    `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so concurrent workers get one GPU each.
    A `CUDA_VISIBLE_DEVICES` that the platform sets limits the GPUs that the
    broker uses.
*   `xla_flags` of an item go to `XLA_FLAGS`, not to `LIBTPU_INIT_ARGS`.
*   The engine times each module execution from its kernels on the GPU
    streams of the trace, from the first kernel start to the last kernel
    end. `xloop doctor` fails if the profiler of the host writes a trace that
    the engine cannot time.
*   In Docker, pass the GPUs in with `--gpus all`.

Not supported yet on GPU: PyTorch items, Pallas kernels with the Mosaic GPU
backend (not tested), items that shard over several GPUs (not tested), and
programs that XLA runs as CUDA graphs: their kernels can be missing from the
trace.

## Multi-host and multi-slice runs

A multi-host run benchmarks one item over the chips of every host of a slice,
or of several slices. Start the same command on every host at the same time:

```shell
xloop run items.json /tmp/xloop_run --multihost --output_uri=gs://BUCKET/run1
```

How it works:

*   **Hosts.** Each host finds its rank, the number of hosts and the first
    host from the platform: `TPU_WORKER_ID` and `TPU_WORKER_HOSTNAMES` on a
    Cloud TPU VM slice and on GKE, and the `MEGASCALE_*` variables over
    several slices. `--coordinator_address`, `--process_id` and
    `--num_processes` override them.
*   **Chips.** Every host leases all of its local chips. If one host gets no
    chips within `--lease_timeout_sec`, every host gives its chips back and the
    task is `BUSY`.
*   **Mesh.** The item declares its mesh in `input_generation_configs[].mesh`
    and in `get_mesh_axes()`. `MeshAxis.size` is the total length of the
    axis, and the product of the sizes must equal the number of devices of the
    run. For more than one slice, `MeshAxis.dcn_size` is the number of slices
    that the axis spans: for two slices of 16 devices, a `data` axis of size 32
    with `dcn_size: 2`. An item with `dcn_size` greater than 1 on one slice is
    a user error.
*   **Samples.** Before each sample, a separator operation runs on every
    device of every host. Sample *i* is the window between separators *i* and
    *i+1*, on every device. By default, the time of a sample is the slowest
    device over all hosts. When every device of every host ran the same
    modules, the engine instead times the sample from the latest start to the
    latest end of the role's work over all hosts, so that launch skew between
    devices does not count. This is the same rule as on one host: it applies
    only when the hosts end within 1 µs or 1% of each other. Otherwise the
    sample is the module time of the slowest device over all hosts, and a
    note says how many samples used it. A device with too few or too many
    windows fails the role. Window lengths come from the clock of each
    device, so clock differences between hosts do not change them.
*   **Traces.** Each host writes its traces under `--output_uri`, and the
    first host reads all of them and writes the result. `--output_uri` is
    required in multi-host mode: a `gs://` prefix or a directory that every
    host mounts. The engine installs `google-cloud-storage` as a required
    dependency for `gs://` URIs. Each host writes under its own prefix, and an
    upload replaces the files that an earlier run with the same run id left
    there.
*   **Failures.** If one host times out at a rendezvous, the rendezvous fails
    on every host. If one host cannot lease its chips for a reason other than
    a busy chip, every host gives its chips back at once and reports the
    error.
*   **Start.** Every host joins the run before the first item. If the name of
    the first host cannot be a host name (for example, a host list entry that
    still contains a colon and is not an IP address), the host stops at once.
    If the name does not resolve yet, the host tries again until the join
    timeout. The join timeout is `--lease_timeout_sec` plus 30 seconds, and
    at least 600 seconds (1830 seconds by default). If a host does not join
    in that time, the first host names it, stops the run on every host that
    joined, and frees its port.

The hosts must reach each other over TCP:

*   The first host runs the engine's rendezvous service on port 8483. Set
    `XLOOP_CONTROL_PORT` on every host to use another port. JAX also opens a
    coordinator port on the first host for each worker process.
*   On a Cloud TPU VM slice, the hosts are in one VPC network. Make sure that
    no firewall rule blocks TCP between them.
*   On GKE, no NetworkPolicy may block traffic between the pods. The JobSet
    manifests declare port 8483 on their headless Service.
*   The rendezvous service listens on all interfaces of the first host. Set
    `XLOOP_MULTIHOST_TOKEN` to the same secret on every host, so that it
    refuses peers that do not know the secret. `xloop run --multihost` stops
    with an error when the variable is unset, unless the first host is a
    loopback address (a test on one machine). The deploy scripts make a new
    secret for each run. They copy it to the hosts in a file that only the
    user can read, not on a command line, where `ps` would show it. The GKE
    manifests read it from the Secret
    `xloop-multihost-token`; create it once with `kubectl create secret
    generic xloop-multihost-token -n xloop --from-literal=token="$(openssl
    rand -hex 32)"`.

Run `xloop doctor --nosmoke` on each host before the run. The `multihost`
check shows the rank and the host count that the host sees. The profiler
check cannot run on one host of a slice alone.

PyTorch items on more than one host use one torch_tpu process per device,
with `WORLD_SIZE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` set
by the engine. On GKE their pods need `hostNetwork: true` and
`dnsPolicy: ClusterFirstWithHostNet`, but not privileged mode. See
`deploy/gke_jobset_multihost.yaml`. The multi-host PyTorch GKE manifests have
not run on a cluster yet.
torch_tpu over several slices is not proven yet.

Known limits of multi-host runs:

*   If the child of a block fails on one host, every host fails that block
    when the hosts agree on its status. A JAX child of a multi-host run that
    has sent its result waits at most 30 seconds in the JAX distributed
    shutdown barrier, and then exits without it. The engine kills a child
    that is still there 60 seconds after its result. The child of another
    host, which waits for it in a transfer between hosts, ends only when the
    JAX coordination service stops it or at the task deadline
    (`--worker_timeout_sec`, 1800 seconds by default). So such a failure can
    take up to the worker timeout. Use a shorter `--worker_timeout_sec`, for
    example 300, for multi-host test runs.
*   The [wall-clock check](#wall-clock-check) uses the same 200 µs floor and
    1.5 ratio on one host and on several hosts. On several hosts, it first
    removes the fixed wall-clock cost per sample that both roles pay. That
    rule is tested on the CPU only, with the times that two v6e-8 slices
    gave. Check it on real hosts before you rely on it.

## Threat model

The integrity checks below catch accidental errors and common cheats. They
are not a sandbox, and they do not stop a determined attacker.

The engine is **not a sandbox**. It runs the code in each item with the
permissions of the user who starts it. That code can read and write any file
that the user can, open network connections and start processes. Run only
items that you would run as your own code, or run the engine inside a
boundary that you trust, such as a container or a VM that you can throw away.

The engine protects the **measurement**, not the host. A candidate that tries
to look faster or more correct than it is must defeat these checks:

*   Each role runs in a child process of its own, with its own temporary and
    work directories. The parent never imports the code of a role.
*   Outputs and their fingerprints go to the parent over an inherited pipe,
    never through a file that the candidate could write.
*   The separator names carry a random value per run, so a candidate cannot
    name a module to look like a separator. Each device must show exactly
    one more separator than there are samples, and separator times must
    match between roles.
*   The parent reads only the trace directory that it gave the child.
*   Inputs are generated after warm-up, so a candidate cannot store the
    answers during warm-up.
*   The float64 oracle outputs are never on disk while a role runs. With
    host-made inputs, the parent reads the oracle file and removes it before
    the first role block. The CPU oracle of a PyTorch item runs after the last
    role block. In both cases, the parent checks the file against the SHA-256
    that the oracle child sends over its pipe. The child takes that SHA-256
    from the bytes that it made, before it writes them.
*   The inputs come from a seed that each task derives from `--seed`, a
    random secret of the run, and the task: its item, its config and its
    directory. So each adaptive round, and each item without a name or an
    ID, gets its own seed. The children get the derived seed in an inherited
    file, not on their command line, and no file of the task holds it. So a
    candidate cannot make the inputs of its timed calls in advance from
    `--seed` and the item's input code. Also, the outputs that one task or
    round leaves in its directory do not give the outputs of another. The
    results hold `--seed`
    and the SHA-256 of the secret. A run with a baseline record
    or a host-prep item uses `--seed` alone, because the record pins those
    inputs. `xloop capture` refuses a run whose inputs came from a secret
    seed.
*   Host-made inputs (`--host_inputs`, a baseline record, `oracle_code` or a
    host-prep item) are checked against the SHA-256 of the bytes that the
    host child made. A change before the first block stops the task as a host
    fault, because no role ran yet. On Linux, the parent then moves them into
    sealed memory files (`memfd_create` with `F_SEAL_WRITE`) and removes the
    files from the disk. Each child reads its copy from an inherited
    descriptor and closes it before any code of the item runs. Off Linux, the
    files stay on the disk. The parent checks them again after every block,
    and a block that changes them fails the role of that block.
*   On Linux, the parent and every child are not dumpable
    (`PR_SET_DUMPABLE`). So no other process of the same user can open their
    descriptors or read their memory through `/proc`. A role cannot read the
    parent's copy of the inputs, the oracle outputs, or the outputs of the
    other roles in this way.
*   These steps close the paths through the disk, the command line and
    `/proc`. They do not stop a role from reading its own process. The code
    of a role runs in the same Python process as the code that makes its
    inputs. So a role that searches that process, for example with the `gc`
    module, can find the derived seed and all the host-made inputs of the
    task. An `--in_process` run has no children, so it has none of these
    protections. A sandbox of the role process (a separate user, a user
    namespace, seccomp or Landlock) is not used, because none of them works
    without root on every host that the engine supports.
*   A fingerprint of every sample's outputs is computed on the device and
    compared with the reference. Samples whose full outputs are compared are
    picked at random for each run.
*   A wall-clock check catches work that a role does on the host instead of on
    the device.
*   No speedup is reported when the outputs are not correct.

A process that a role starts with `setsid` leaves the role's process group, so
the parent does not kill it when the block ends. On Linux, the parent asks the
kernel to give it such processes when their parent ends
(`PR_SET_CHILD_SUBREAPER`). It kills them before the first child of each task,
and again after the last role block, before the oracle children run. So they
cannot change the code files of the oracle children, add modules where those
import from, or hold the device. They can still run between two blocks of a
task. If such a process of the reference changes the reference's package after
one of the reference's blocks, the candidate is blamed. Off Linux the parent
cannot find these processes, and neither can it find a process that a role
starts through a service outside the engine, such as a job scheduler.

These checks make a false result hard, not impossible. For results that
matter, review the candidate code as well, and check its traces with `xprof`.
