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
"""Reference: dropout then a dense layer, with the PRNG key in the state.

The state is a nested dict: the layer's parameters and a typed PRNG key. The
step splits the key, draws a keep mask with `jax.random.bernoulli`, scales the
kept activations by 1 / keep probability, applies the dense layer and returns
the output together with the advanced key, as a training step threads its key.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

KEEP_PROBABILITY = 0.9


def dropout_dense(x: jax.Array, state: dict[str, Any]) -> dict[str, jax.Array]:
  """Applies dropout and the dense layer, and advances the PRNG key.

  Args:
    x: The activations, [rows, features].
    state: `{"params": {"w": ..., "b": ...}, "rng": key}`, the layer's
      parameters and a typed PRNG key.

  Returns:
    `{"y": ..., "rng": ...}`: the layer output in the dtype of `x`, and the
    key for the next step.
  """
  rng, dropout_rng = jax.random.split(state["rng"])
  keep = jax.random.bernoulli(dropout_rng, KEEP_PROBABILITY, x.shape)
  h = jnp.where(keep, x / KEEP_PROBABILITY, 0).astype(x.dtype)
  params = state["params"]
  y = jnp.dot(h, params["w"], preferred_element_type=jnp.float32)
  return {"y": (y + params["b"]).astype(x.dtype), "rng": rng}


def get_model_identifier() -> Callable[..., dict[str, jax.Array]]:
  """Returns the function that the harness benchmarks."""
  return dropout_dense
