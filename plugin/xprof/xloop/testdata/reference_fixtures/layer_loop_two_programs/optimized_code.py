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
"""Optimized: the residual MLP stack as one program.

The same four layers and the same arithmetic as the reference (float32
accumulation, bias, GELU, residual add, bfloat16 between layers), traced into a
single program by the harness's jax.jit. XLA fuses each layer's bias, GELU and
residual add into the matmul's output, so the float32 matmul result never goes
to HBM.
"""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp


def mlp_stack(
    x: jax.Array, weights: Sequence[jax.Array], biases: Sequence[jax.Array]
) -> jax.Array:
  """Applies the residual MLP layers to `x`, traced into one program.

  Args:
    x: The bfloat16 activations, [tokens, width].
    weights: The bfloat16 weight of each layer, [width, width].
    biases: The float32 bias of each layer, [width].

  Returns:
    The activations after the last layer, in the dtype of `x`.
  """
  for w, b in zip(weights, biases):
    h = jnp.dot(x, w, preferred_element_type=jnp.float32)
    x = (jax.nn.gelu(h + b) + x.astype(jnp.float32)).astype(x.dtype)
  return x


def get_model_identifier() -> Callable[..., jax.Array]:
  """Returns the optimized function object."""
  return mlp_stack
