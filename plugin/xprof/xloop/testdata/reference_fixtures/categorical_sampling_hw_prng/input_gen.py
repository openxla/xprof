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
"""Inputs of the decode sampler: bfloat16 logits and a raw uint32[2] seed.

The logits are 8 rows of a 1024-token vocabulary, small enough to run on CPU
in a test. The values are normal with a standard deviation of 4, so each
row has a few likely tokens and a long tail.

The optimized code draws from the TPU hardware PRNG, and the reference from
Threefry. The two draw different tokens from the same distribution, so the
output values are not compared: CORRECTNESS = 'none'. The harness still checks
that each output has the structure, shape and dtype of the reference output.
Because 'none' does not check values, do not put this item in a graded task
suite: a model could return any int32[8] array and pass.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

INPUT_GENERATION_CONFIG_NAME = "b8_v1k"

CORRECTNESS = "none"

_BATCH = 8
_VOCAB = 1024


def get_input_generator() -> (
    Callable[[jax.Array], tuple[list[Any], dict[str, Any]]]
):
  """Returns a generator of the logits and the seed."""

  def generate(key: jax.Array) -> tuple[list[Any], dict[str, Any]]:
    k_logits, k_seed = jax.random.split(key)
    logits = 4 * jax.random.normal(k_logits, (_BATCH, _VOCAB), jnp.float32)
    seed = jax.random.bits(k_seed, (2,), jnp.uint32)
    return [logits.astype(jnp.bfloat16), seed], {}

  return generate


def get_init_inputs() -> list[Any]:
  """Returns the positional arguments of the model's constructor (none)."""
  return []


def get_atol() -> float:
  """Returns the absolute tolerance, unused because CORRECTNESS is 'none'."""
  return 0.0


def get_rtol() -> float:
  """Returns the relative tolerance, unused because CORRECTNESS is 'none'."""
  return 0.0
