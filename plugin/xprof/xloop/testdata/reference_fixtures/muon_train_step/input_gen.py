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
"""Inputs of a Muon MLP train step: parameters, optimizer state and a batch.

The model is the MLP of JAX's SPMD MNIST example (784-1024-1024-10 with
biases, parameter scale 0.1) and the batch is 64 random images with one-hot
labels, so each of the 8 devices gets 8 examples. The optimizer is the
reference's `optax.contrib.muon`; its state comes from one update with random
gradients, so that the momenta and step counts the step reads are not zero.
The mesh has one Auto `data` axis over the 8 chips: the batch is sharded over
it, and the parameters and optimizer state are replicated.

The parameters and state are 2.8 M float32 values in all (11 MB), small enough
for the harness to keep every sample's outputs on the device.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import optax

INPUT_GENERATION_CONFIG_NAME = "small"

_LAYER_SIZES = (784, 1024, 1024, 10)
_PARAM_SCALE = 0.1
_BATCH_SIZE = 64

# The reference's optimizer (reference_code.py, `optimizer`).
_OPTIMIZER = optax.contrib.muon(
    learning_rate=0.02,
    ns_coeffs=(2.125, -1.6875, 0.5625),
    ns_steps=5,
    beta=0.9,
    weight_decay=0.05,
    nesterov=False,
)


def get_mesh_axes() -> dict[str, int]:
  """One `data` axis over the 8 chips."""
  return {"data": 8}


def get_mesh_axis_types() -> tuple[jax.sharding.AxisType, ...]:
  """Auto: XLA propagates the shardings and inserts the all-reduces."""
  return (jax.sharding.AxisType.Auto,)


def get_input_shardings() -> dict[str, tuple[str | None, ...]]:
  """Replicated parameters and state; images and labels sharded over `data`."""
  return {"params": (), "opt_state": (), "batch": ("data",)}


def get_input_generator() -> (
    Callable[[jax.Array], tuple[list[Any], dict[str, Any]]]
):
  """Returns a generator of the parameters, Muon state and a batch."""

  def generate(key: jax.Array) -> tuple[list[Any], dict[str, Any]]:
    keys = jax.random.split(key, 4 * len(_LAYER_SIZES))
    shapes = [
        ((m, n), (n,)) for m, n in zip(_LAYER_SIZES[:-1], _LAYER_SIZES[1:])
    ]
    params = [
        (
            _PARAM_SCALE * jax.random.normal(keys[4 * i], w, jnp.float32),
            _PARAM_SCALE * jax.random.normal(keys[4 * i + 1], b, jnp.float32),
        )
        for i, (w, b) in enumerate(shapes)
    ]
    warmup_grads = [
        (
            1e-3 * jax.random.normal(keys[4 * i + 2], w, jnp.float32),
            1e-3 * jax.random.normal(keys[4 * i + 3], b, jnp.float32),
        )
        for i, (w, b) in enumerate(shapes)
    ]
    _, opt_state = _OPTIMIZER.update(
        warmup_grads, _OPTIMIZER.init(params), params
    )
    images = jax.random.uniform(
        keys[-2], (_BATCH_SIZE, _LAYER_SIZES[0]), jnp.float32
    )
    labels = jax.nn.one_hot(
        jax.random.randint(keys[-1], (_BATCH_SIZE,), 0, _LAYER_SIZES[-1]),
        _LAYER_SIZES[-1],
        dtype=jnp.float32,
    )
    return [], {
        "params": params,
        "opt_state": opt_state,
        "batch": (images, labels),
    }

  return generate


def get_init_inputs() -> Callable[[], list[Any]]:
  """Returns a callable producing the positional init inputs (none here)."""
  return lambda: []


def get_atol() -> float:
  """Returns the absolute tolerance of the output comparison."""
  return 1e-4


def get_rtol() -> float:
  """Returns the relative tolerance of the output comparison."""
  return 1e-4
