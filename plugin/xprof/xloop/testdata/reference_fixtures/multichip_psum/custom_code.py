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
"""Custom code of the multichip psum test item: shard_map and psum.

The shard_map names no mesh, so it runs on the mesh the harness enters from
the input generation code's get_mesh_axes().
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P


def _row_sum(x: jax.Array) -> jax.Array:
  return jax.lax.psum(jnp.sum(x, axis=0), "x")


def custom(x: jax.Array) -> jax.Array:
  """Returns the sum of x over its rows, each device summing its own rows."""
  return jax.shard_map(_row_sum, in_specs=P("x"), out_specs=P())(x)


def get_model_identifier() -> Callable[..., jax.Array]:
  return custom
