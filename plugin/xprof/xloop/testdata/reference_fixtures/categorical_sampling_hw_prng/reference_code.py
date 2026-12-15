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
"""Reference: one categorical sample per row of decode logits.

The step draws one token per batch row from bfloat16 logits with
`jax.random.categorical`, as a decode step samples the next token. The seed is
a raw uint32[2] key, wrapped into a Threefry key here.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp


def sample(logits: jax.Array, seed: jax.Array) -> jax.Array:
  """Returns one sampled class index per row of logits.

  Args:
    logits: The unnormalized log-probabilities, [batch, vocab], bfloat16.
    seed: The raw key data, uint32[2].

  Returns:
    The sampled indices, int32[batch].
  """
  key = jax.random.wrap_key_data(seed, impl="threefry2x32")
  return jax.random.categorical(key, logits.astype(jnp.float32), axis=-1)


def get_model_identifier() -> Callable[..., jax.Array]:
  """Returns the function that the harness benchmarks."""
  return sample
