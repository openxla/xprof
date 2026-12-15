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
"""Environment variables that the XLoop Engine owns in its child processes.

`xloop pack` and the worker both read this module, so that an item that packs
also runs. Import-safe without JAX or PyTorch.
"""

# Variables that only the engine sets in a child. They select the chip, the
# caches, the trace directory, the interpreter or the compiler flags. An item's
# `execution_environments[].env` must not set them.
ENGINE_OWNED_ENV = frozenset({
    "ALLOW_MULTIPLE_LIBTPU_LOAD",
    "CLOUD_TPU_TASK_ID",
    "CUDA_DEVICE_ORDER",
    "CUDA_VISIBLE_DEVICES",
    # The GCE metadata server that topology lookups ask.
    "GCE_METADATA_HOST",
    "GCE_METADATA_IP",
    "GCE_METADATA_ROOT",
    "HOME",
    "JAX_BACKEND_TARGET",
    "JAX_COMPILATION_CACHE_DIR",
    "JAX_ENABLE_COMPILATION_CACHE",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
    "JAX_PLATFORMS",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "LIBTPU_INIT_ARGS",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "NNODES",
    "NODE_RANK",
    "PATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "RANK",
    "TEMP",
    "TMP",
    "TMPDIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "TORCH_TPU_PROFILER_OUTPUT_DIR",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_TIER2_COMPILATION_CACHE",
    "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
    "TORCH_TPU_TOPOLOGY",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_CHIPS_PER_PROCESS_BOUNDS",
    "TPU_HOST_BOUNDS",
    "TPU_LOAD_LIBRARY",
    "TPU_PROCESS_ADDRESSES",
    "TPU_PROCESS_ADDRESSES_PATH",
    "TPU_PROCESS_BOUNDS",
    "TPU_PROCESS_PORT",
    "TPU_SKIP_MDS_QUERY",
    "TPU_VISIBLE_CHIPS",
    "TPU_VISIBLE_DEVICES",
    "TPU_VISIBLE_DEVICE_PATHS",
    "TPU_WORKER_HOSTNAMES",
    "TPU_WORKER_ID",
    "WORLD_SIZE",
    "XLA_FLAGS",
})

# Name prefixes that only the engine sets in a child. `XLA_PYTHON_CLIENT_`
# variables set how JAX allocates device memory on GPU. One value for both
# roles keeps the allocator out of the comparison.
ENGINE_OWNED_ENV_PREFIXES = ("MEGASCALE_", "XLA_PYTHON_CLIENT_", "XLOOP_")


def is_engine_owned(name: str) -> bool:
  """Returns whether only the engine may set the variable `name`."""
  return name in ENGINE_OWNED_ENV or name.startswith(ENGINE_OWNED_ENV_PREFIXES)
