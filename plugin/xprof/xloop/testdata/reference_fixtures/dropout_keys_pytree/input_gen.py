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
"""Inputs of the dropout dense layer: activations and a nested-dict state.

The activations are 256 x 256 bfloat16. The state, passed by keyword, is
`{"params": {"w": ..., "b": ...}, "rng": key}`: a 256 x 256 bfloat16 weight
scaled by 1/sqrt(256), a float32 bias and a typed PRNG key (`jax.random.key`).
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

INPUT_GENERATION_CONFIG_NAME = "m256"

_SIZE = 256


def get_input_generator() -> (
    Callable[[jax.Array], tuple[list[Any], dict[str, Any]]]
):
  """Returns a generator of the activations and the state."""

  def generate(key: jax.Array) -> tuple[list[Any], dict[str, Any]]:
    kx, kw, kb, kr = jax.random.split(key, 4)
    x = jax.random.normal(kx, (_SIZE, _SIZE), jnp.bfloat16)
    w = (
        jax.random.normal(kw, (_SIZE, _SIZE), jnp.float32) / _SIZE**0.5
    ).astype(jnp.bfloat16)
    b = 0.1 * jax.random.normal(kb, (_SIZE,), jnp.float32)
    rng = jax.random.key(jax.random.randint(kr, (), 0, 2**31 - 1))
    return [x], {"state": {"params": {"w": w, "b": b}, "rng": rng}}

  return generate


def get_init_inputs() -> list[Any]:
  """Returns the positional arguments of the model's constructor (none)."""
  return []


def get_atol() -> float:
  """Returns the absolute tolerance of the output `y`.

  The output `y` agrees to bfloat16 rounding, because the reference scales the
  activations before the matmul and the optimized code scales the result. The
  advanced key `rng` must match exactly: tolerances do not apply to keys.
  """
  return 2e-2


def get_rtol() -> float:
  """Returns the relative tolerance of the output `y`, as in get_atol."""
  return 2e-2
