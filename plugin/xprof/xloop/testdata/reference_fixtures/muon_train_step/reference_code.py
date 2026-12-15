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
"""Reference: a data-parallel MLP train step with optax's Muon optimizer.

The model and loss are those of JAX's SPMD MNIST example
(examples/spmd_mnist_classifier_fromscratch.py in the JAX repository, `predict`
and `loss`, L35-50); its `train_step` (L53-57) takes plain SGD steps, here
`optax.contrib.muon` with fixed heavy-ball momentum, Newton-Schulz
coefficients, learning rate and weight decay.
Muon orthogonalizes the update of each weight matrix; the biases get AdamW.

The batch is sharded over the mesh's `data` axis and the parameters and
optimizer state are replicated, so XLA all-reduces the gradients over `data`.
The step returns the new parameters, the new optimizer state and the loss.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import optax

# The (weights, biases) of each MLP layer.
Params = list[tuple[jax.Array, jax.Array]]

optimizer = optax.contrib.muon(
    learning_rate=0.02,
    ns_coeffs=(2.125, -1.6875, 0.5625),
    ns_steps=5,
    beta=0.9,
    weight_decay=0.05,
    nesterov=False,
)


def predict(params: Params, inputs: jax.Array) -> jax.Array:
  """Returns the log-softmax class scores of the MLP for a batch of images."""
  activations = inputs
  for w, b in params[:-1]:
    outputs = jnp.dot(activations, w) + b
    activations = jnp.tanh(outputs)

  final_w, final_b = params[-1]
  logits = jnp.dot(activations, final_w) + final_b
  return logits - logsumexp(logits, axis=1, keepdims=True)


def loss(params: Params, batch: tuple[jax.Array, jax.Array]) -> jax.Array:
  """Returns the mean cross-entropy of the MLP on a one-hot labelled batch."""
  inputs, targets = batch
  preds = predict(params, inputs)
  return -jnp.mean(jnp.sum(preds * targets, axis=1))


def train_step(
    params: Params, opt_state: Any, batch: tuple[jax.Array, jax.Array]
) -> tuple[Params, Any, jax.Array]:
  """Returns the new parameters, the new optimizer state and the loss."""
  value, grads = jax.value_and_grad(loss)(params, batch)
  updates, opt_state = optimizer.update(grads, opt_state, params)
  return optax.apply_updates(params, updates), opt_state, value


def get_model_identifier() -> Callable[..., tuple[Params, Any, jax.Array]]:
  """Returns the reference function object."""
  return train_step
