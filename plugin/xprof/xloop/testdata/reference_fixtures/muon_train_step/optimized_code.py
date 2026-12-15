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
"""Optimized: the Muon MLP train step with the optimizer written out by hand.

The same step as the reference: the MNIST example's MLP and loss, the
gradient all-reduced over the `data` axis, Muon (heavy-ball momentum, five
quintic Newton-Schulz steps, width scaling, weight decay) for the weight
matrices and AdamW for the biases. Two things differ:

*   The loss of each batch slice is computed in `jax.shard_map` and averaged
    over `data` with `pmean`; `jax.value_and_grad` outside the shard_map then
    gives the all-reduced gradient of the replicated parameters (the transpose
    of an unmapped input is a `psum`), as in the shard_map guide's data
    parallel example.
*   The optimizer is one pass over the layers instead of optax's chain of
    gradient transformations, each a tree map with its own bias correction,
    masking and scaling. The new state is the input state with its moments
    and step counts replaced, so it has the reference's tree structure.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jax.sharding import PartitionSpec as P

# The (weights, biases) of each MLP layer.
Params = list[tuple[jax.Array, jax.Array]]

LEARNING_RATE = 0.02
WEIGHT_DECAY = 0.05
NS_STEPS = 5
MUON_BETA = 0.9
ADAM_B1 = 0.9
ADAM_B2 = 0.999
EPS = 1e-8


def predict(params: Params, inputs: jax.Array) -> jax.Array:
  """Returns the log-softmax class scores of the MLP for a batch of images."""
  activations = inputs
  for w, b in params[:-1]:
    outputs = jnp.dot(activations, w) + b
    activations = jnp.tanh(outputs)

  final_w, final_b = params[-1]
  logits = jnp.dot(activations, final_w) + final_b
  return logits - logsumexp(logits, axis=1, keepdims=True)


def _local_loss(
    params: Params, batch: tuple[jax.Array, jax.Array]
) -> jax.Array:
  """Returns the loss of the local batch slice, averaged over `data`."""
  inputs, targets = batch
  preds = predict(params, inputs)
  return jax.lax.pmean(-jnp.mean(jnp.sum(preds * targets, axis=1)), "data")


_data_parallel_loss = jax.shard_map(
    _local_loss, in_specs=(P(), P("data")), out_specs=P()
)


def _orthogonalize(x: jax.Array, coeffs: jax.Array) -> jax.Array:
  """optax's Newton-Schulz orthogonalization with Frobenius preconditioning.

  Args:
    x: The matrix to orthogonalize.
    coeffs: The float32[3] Newton-Schulz coefficients (optax's `ns_coeffs`).
      They are cast to the dtype of `x`, as in optax, so the loop carry keeps
      its dtype.

  Returns:
    The orthogonalized matrix, with the shape and dtype of `x`.
  """
  transposed = x.shape[0] > x.shape[1]
  if transposed:
    x = x.T
  x /= jnp.linalg.norm(x, ord="fro") + EPS
  coeffs = coeffs.astype(x.dtype)

  def step(_: int, x: jax.Array) -> jax.Array:
    a = x @ x.T
    b = coeffs[1] * a + coeffs[2] * a @ a
    return coeffs[0] * x + b @ x

  x = jax.lax.fori_loop(0, NS_STEPS, step, x, unroll=False)
  return x.T if transposed else x


def train_step(
    params: Params, opt_state: Any, batch: tuple[jax.Array, jax.Array]
) -> tuple[Params, Any, jax.Array]:
  """Returns the new parameters, the new optimizer state and the loss."""
  value, grads = jax.value_and_grad(_data_parallel_loss)(params, batch)

  muon_masked = opt_state.inner_states["muon"]
  adam_masked = opt_state.inner_states["adam"]
  muon = muon_masked.inner_state[0]
  adam = adam_masked.inner_state[0]
  muon_count = muon.count + 1
  adam_count = adam.count + 1
  muon_correction = 1 - MUON_BETA**muon_count
  adam_correction1 = 1 - ADAM_B1**adam_count
  adam_correction2 = 1 - ADAM_B2**adam_count

  new_params, muon_mu, adam_mu, adam_nu = [], [], [], []
  for (w, b), (dw, db), (mw, mask_b), (mask_w, ab_mu), (_, ab_nu) in zip(
      params, grads, muon.mu, adam.mu, adam.nu
  ):
    # Muon for the weight matrix.
    mw = (1 - MUON_BETA) * dw + MUON_BETA * mw
    update = _orthogonalize(mw / muon_correction, muon.ns_coeffs)
    width_scale = jnp.sqrt(jnp.maximum(1, w.shape[1] / w.shape[0]))
    w = w - LEARNING_RATE * (width_scale * update + WEIGHT_DECAY * w)
    # AdamW (without weight decay) for the bias.
    ab_mu = (1 - ADAM_B1) * db + ADAM_B1 * ab_mu
    ab_nu = (1 - ADAM_B2) * (db * db) + ADAM_B2 * ab_nu
    update = (ab_mu / adam_correction1) / (
        jnp.sqrt(ab_nu / adam_correction2) + EPS
    )
    b = b - LEARNING_RATE * update
    new_params.append((w, b))
    muon_mu.append((mw, mask_b))
    adam_mu.append((mask_w, ab_mu))
    adam_nu.append((mask_w, ab_nu))

  muon = muon._replace(count=muon_count, mu=muon_mu)
  adam = adam._replace(count=adam_count, mu=adam_mu, nu=adam_nu)
  new_state = opt_state._replace(
      inner_states={
          "muon": muon_masked._replace(
              inner_state=(muon,) + tuple(muon_masked.inner_state[1:])
          ),
          "adam": adam_masked._replace(
              inner_state=(adam,) + tuple(adam_masked.inner_state[1:])
          ),
      }
  )
  return new_params, new_state, value


def get_model_identifier() -> Callable[..., tuple[Params, Any, jax.Array]]:
  """Returns the optimized function object."""
  return train_step
