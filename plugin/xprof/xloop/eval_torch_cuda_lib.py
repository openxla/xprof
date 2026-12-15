# Copyright 2026 The XProf Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Runs PyTorch roles on a CUDA GPU and times them from the device trace.

The worker uses this module instead of `eval_torch_tpu_lib` for a PyTorch item
when `XLOOP_TORCH_RUNTIME=cuda` is set in the engine's environment. Everything
except the runtime is `eval_torch_tpu_lib`: the same A B B A blocks, warmup,
fingerprints and checks. Only these parts differ:

-   Roles compile with the "inductor" backend and run on device "cuda".
-   Each block is captured with `torch.profiler` (CPU and CUDA activities,
    that is Kineto over CUPTI). On exit the Chrome trace is converted into an
    XSpace by `kineto_xspace_lib`, in the profiler layout, so
    `trace_timing_lib.read_window_timing` reads it as it reads a TPU trace.
-   Each role call and each separator call runs inside a host range
    (`kineto_xspace_lib.range_name`). The converter names the device work of
    the trace after those ranges, because CUDA kernels carry no module name.
    The role is reported as `xloop_<role>_<nonce>` and the separators as
    `xloop_sep_<nonce>`.

Measured on one H100 (spot `a3-highgpu-1g`) with this path, as A/A runs of
A B B A blocks, median of the paired per-sample ratios [p10, p90], n=100:
matmul bf16 4096^3 1.000 [0.997, 1.004]; eager rms_norm (4 kernels) 1.000
[0.997, 1.003]; a fused CUDA rms_norm kernel (vLLM `rms_norm`) 1.003 [0.958,
1.040] with the same inputs for both roles and an L2 flush. Memory-bound
kernels show an A/A bias of 1-5% when the two roles hold their inputs in
different buffers without a flush: that is cache residency, not timing error.
"""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import functools
import gzip
import logging
import os
import shutil
import socket
import tempfile
import time
from typing import Any

import torch

from xprof.xloop import eval_torch_tpu_lib
from xprof.xloop import kineto_xspace_lib

logger = logging.getLogger(__name__)

# The value of `eval_torch_tpu_lib.RUNTIME_ENV` that selects this module.
RUNTIME = "cuda"
DEVICE = "cuda"
COMPILE_BACKEND = "inductor"
# Larger than the L2 cache of current data center GPUs (50 MiB on H100).
_L2_FLUSH_BYTES = 256 * 1024 * 1024
_LEAD_IN_KERNELS = 3
_LEAD_IN_PAUSE_SEC = 0.002

# The worker also calls these names on its framework module for a PyTorch item.
# They do not depend on the device, so the CUDA path uses the TPU module's.
benchmark_func_for_model = eval_torch_tpu_lib.benchmark_func_for_model
host_output_leaves = eval_torch_tpu_lib.host_output_leaves
input_generator_from_module = eval_torch_tpu_lib.input_generator_from_module
sample_keys = eval_torch_tpu_lib.sample_keys
# The `platform` that JAX reports for an NVIDIA GPU, which the worker reads.
_PLATFORM = "gpu"


def describe_environment() -> dict[str, Any]:
  """Records the software and hardware a measurement is taken on.

  The software entries come from `eval_torch_tpu_lib.describe_environment`,
  which does not start torch_tpu when `XLOOP_TORCH_RUNTIME=cuda` is set. The
  platform and the device entries come from `torch.cuda`. Every entry is best
  effort.

  Returns:
    A dictionary keyed by the field names of the `RunEnvironment` message,
    plus `env_effective` and, on a GPU, `hbm_bytes`.
  """
  env = eval_torch_tpu_lib.describe_environment()
  if not torch.cuda.is_available():
    return env
  env["platform"] = _PLATFORM
  try:
    device = torch.cuda.current_device()
    env["device_kind"] = torch.cuda.get_device_name(device)
    env["hbm_bytes"] = int(
        torch.cuda.get_device_properties(device).total_memory
    )
  except (AssertionError, RuntimeError):
    logger.warning("Cannot read the CUDA device properties.", exc_info=True)
  return env


def _synchronize(tree: Any) -> None:
  """Waits for all CUDA work; raises if a kernel failed."""
  del tree  # Unused: one stream per process, so waiting for all is exact.
  torch.cuda.synchronize()


def _lead_in() -> None:
  """Runs a few small kernels, outside every engine range, and waits.

  On an H100, a second capture in the same process lost the device records of
  the kernels launched right after the profiler started: the separator before
  sample 0, so the block had N separators instead of N + 1 and failed. These
  kernels run first, before the first separator, where the reader times
  nothing. (The worker runs each block in a process of its own, where the
  first capture lost nothing in every recorded run.)
  """
  for _ in range(_LEAD_IN_KERNELS):
    torch.empty(1, device=DEVICE).fill_(0.0)
    torch.cuda.synchronize()
    time.sleep(_LEAD_IN_PAUSE_SEC)


@functools.cache
def _flush_buffer() -> torch.Tensor:
  return torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device=DEVICE)


@contextlib.contextmanager
def profile(run_dir: str) -> Iterator[None]:
  """Captures the CUDA work of a block into an XSpace under `run_dir`.

  The Kineto trace is kept next to the XSpace, gzipped, so a reader can check
  the conversion.

  Args:
    run_dir: The capture directory of the block.

  Yields:
    Nothing. The trace is written when the context exits.
  """
  activities = [
      torch.profiler.ProfilerActivity.CPU,
      torch.profiler.ProfilerActivity.CUDA,
  ]
  with tempfile.TemporaryDirectory(prefix="xloop_kineto_") as tmp:
    with torch.profiler.profile(activities=activities) as profiler:
      _lead_in()
      yield
    chrome_trace = os.path.join(tmp, "trace.json")
    profiler.export_chrome_trace(chrome_trace)
    path, _ = kineto_xspace_lib.write_trace(
        chrome_trace, run_dir, host=socket.gethostname()
    )
    with open(chrome_trace, "rb") as source, gzip.open(
        path.removesuffix(".xplane.pb") + ".pt.trace.json.gz", "wb"
    ) as kept:
      shutil.copyfileobj(source, kept)


@contextlib.contextmanager
def annotate(kind: str, name: str) -> Iterator[None]:
  """Opens the host range around a role or separator call; see `Runtime`.

  A separator first overwrites a buffer larger than the L2 cache, inside its
  range, so every sample starts with a cold cache. Without it, a memory-bound
  kernel ran 1-5% faster or slower depending on which buffers the cache still
  held, which made an A/A run report a difference.

  Args:
    kind: `eval_torch_tpu_lib.ANNOTATION_ROLE` or `ANNOTATION_SEPARATOR`.
    name: The module name prefix that the results report.

  Yields:
    Nothing.
  """
  with torch.profiler.record_function(kineto_xspace_lib.range_name(kind, name)):
    if kind == eval_torch_tpu_lib.ANNOTATION_SEPARATOR:
      _flush_buffer().zero_()
    yield


def cuda_runtime() -> eval_torch_tpu_lib.Runtime:
  """Returns the runtime of a CUDA worker process.

  Raises:
    EnvironmentError: If this process sees no CUDA device.
  """
  if not torch.cuda.is_available():
    raise EnvironmentError(
        f"{eval_torch_tpu_lib.RUNTIME_ENV}={RUNTIME} is set, but torch sees no"
        " CUDA device"
    )
  return eval_torch_tpu_lib.Runtime(
      device=DEVICE,
      backend=COMPILE_BACKEND,
      profile=profile,
      synchronize=_synchronize,
      annotate=annotate,
      range_names=True,
  )


def run_role_block(
    role: str,
    func: Any,
    input_generator: eval_torch_tpu_lib.InputGenerator,
    warmup_keys: Sequence[int],
    actual_keys: Sequence[int],
    positions: Sequence[int],
    *,
    config_name: str,
    trace_dir: str,
    timing_mode: str = eval_torch_tpu_lib.TIMING_MODE,
    nonce: str = "",
    fingerprint_seed: int = 0,
    keep_output_positions: Sequence[int] = (),
    num_warmups: int | None = None,
    rewarm_samples: int = 0,
    runtime: eval_torch_tpu_lib.Runtime | None = None,
    work_dir: str | None = None,
    check_determinism: bool | None = None,
    item_hooks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Runs `eval_torch_tpu_lib.run_role_block` with the CUDA runtime.

  The parameters, the result and the errors are those of
  `eval_torch_tpu_lib.run_role_block`. Only `runtime` defaults to
  `cuda_runtime()`. The worker reads this signature to find the keyword
  arguments that it can pass (for example `work_dir`), so it lists all of them.

  Args:
    role: The role name.
    func: From `benchmark_func_for_model`.
    input_generator: `generate(seed) -> (args, kwargs)`.
    warmup_keys: Seeds of the warmup samples, from `sample_keys`.
    actual_keys: Seeds of all timed samples, by position.
    positions: The positions this block times.
    config_name: The input-generation config name.
    trace_dir: The capture directory of this block.
    timing_mode: Must be "window".
    nonce: The run's nonce. Every block of every role gets the same one.
    fingerprint_seed: The seed of the output fingerprints.
    keep_output_positions: Positions whose full outputs to return.
    num_warmups: How many of `warmup_keys` to use. None uses all.
    rewarm_samples: Warmup samples to run again before the capture.
    runtime: Defaults to `cuda_runtime()`.
    work_dir: Where to write the separator file.
    check_determinism: Whether to run the first warmup sample twice.
    item_hooks: The global names of the executed input generation code, for
      `CORRECTNESS`, or None.

  Returns:
    The result of `eval_torch_tpu_lib.run_role_block`.
  """
  return eval_torch_tpu_lib.run_role_block(
      role,
      func,
      input_generator,
      warmup_keys,
      actual_keys,
      positions,
      config_name=config_name,
      trace_dir=trace_dir,
      timing_mode=timing_mode,
      nonce=nonce,
      fingerprint_seed=fingerprint_seed,
      keep_output_positions=keep_output_positions,
      num_warmups=num_warmups,
      rewarm_samples=rewarm_samples,
      runtime=runtime or cuda_runtime(),
      work_dir=work_dir,
      check_determinism=check_determinism,
      item_hooks=item_hooks,
  )
