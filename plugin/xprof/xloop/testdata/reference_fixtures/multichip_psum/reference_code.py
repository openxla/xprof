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
"""Reference of the multichip psum test item: a column sum in plain JAX."""

from collections.abc import Callable

import jax
import jax.numpy as jnp


def reference(x: jax.Array) -> jax.Array:
  """Returns the sum of x over its rows."""
  return jnp.sum(x, axis=0)


def get_model_identifier() -> Callable[..., jax.Array]:
  return reference
