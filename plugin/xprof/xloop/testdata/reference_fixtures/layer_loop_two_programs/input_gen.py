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
"""Inputs of the residual MLP stack: activations, four weights, four biases.

256 tokens of width 128 in bfloat16, four square bfloat16 weight matrices
scaled by 1/sqrt(128) so each layer's pre-activation has unit variance, and
four float32 biases. The weights and biases are lists, passed by keyword.
"""

from collections.abc import Callable
import math
from typing import Any

import jax
import jax.numpy as jnp

INPUT_GENERATION_CONFIG_NAME = "b256_d128"

_TOKENS = 256
_WIDTH = 128
_LAYERS = 4


def get_input_generator() -> (
    Callable[[jax.Array], tuple[list[Any], dict[str, Any]]]
):
  """Returns a generator of the activations, weights and biases."""

  def generate(key: jax.Array) -> tuple[list[Any], dict[str, Any]]:
    keys = jax.random.split(key, 2 * _LAYERS + 1)
    x = jax.random.normal(keys[0], (_TOKENS, _WIDTH), jnp.bfloat16)
    scale = 1 / math.sqrt(_WIDTH)
    weights = [
        (scale * jax.random.normal(k, (_WIDTH, _WIDTH), jnp.float32)).astype(
            jnp.bfloat16
        )
        for k in keys[1 : _LAYERS + 1]
    ]
    biases = [
        0.1 * jax.random.normal(k, (_WIDTH,), jnp.float32)
        for k in keys[_LAYERS + 1 :]
    ]
    return [x], {"weights": weights, "biases": biases}

  return generate


def get_init_inputs() -> list[Any]:
  """Returns the positional arguments of the model's constructor (none)."""
  return []


def get_atol() -> float:
  """Returns the absolute tolerance for output comparison.

  Both sides round to bfloat16 between layers, but the fused program computes
  the GELU in a different order, so about 0.01% of outputs land a few bfloat16
  steps apart after four layers; on TPU v6e the largest difference was
  0.055 at a value of 1.2 and 0.050 at a value near 0.
  """
  return 6e-2


def get_rtol() -> float:
  """Returns the relative tolerance for output comparison (a few bf16 ulps)."""
  return 2e-2
