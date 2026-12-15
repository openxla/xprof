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
"""Reference: a residual MLP stack, a Python loop over two jitted stages.

Each of the four layers calls two separately jitted functions, the way eager
model code often does: `_linear` (the matmul, accumulated in float32) and
`_gelu_residual` (bias, GELU and the residual add). Every call is its own XLA
program, so each layer's float32 matmul output goes to HBM and the next program
reads it back.

The function runs eight programs per call, so it is not wrapped in the
harness's jax.jit; `whole_call_timing` makes the harness time it as a whole:
on each device, the device time of every program run between two marker
programs.
"""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp


@jax.jit
def _linear(x: jax.Array, w: jax.Array) -> jax.Array:
  """Returns `x @ w`, accumulated and returned in float32."""
  return jnp.dot(x, w, preferred_element_type=jnp.float32)


@jax.jit
def _gelu_residual(h: jax.Array, b: jax.Array, x: jax.Array) -> jax.Array:
  """Returns `gelu(h + b) + x` in the dtype of `x`.

  Args:
    h: The float32 matmul output of the layer.
    b: The float32 bias of the layer.
    x: The input of the layer, for the residual add.
  """
  return (jax.nn.gelu(h + b) + x.astype(jnp.float32)).astype(x.dtype)


def mlp_stack(
    x: jax.Array, weights: Sequence[jax.Array], biases: Sequence[jax.Array]
) -> jax.Array:
  """Applies the residual MLP layers to `x`, two jitted programs per layer.

  Args:
    x: The bfloat16 activations, [tokens, width].
    weights: The bfloat16 weight of each layer, [width, width].
    biases: The float32 bias of each layer, [width].

  Returns:
    The activations after the last layer, in the dtype of `x`.
  """
  for w, b in zip(weights, biases):
    x = _gelu_residual(_linear(x, w), b, x)
  return x


# Eight XLA programs per call: time them together, between marker programs.
mlp_stack.whole_call_timing = True


def get_model_identifier() -> Callable[..., jax.Array]:
  """Returns the reference function object."""
  return mlp_stack
