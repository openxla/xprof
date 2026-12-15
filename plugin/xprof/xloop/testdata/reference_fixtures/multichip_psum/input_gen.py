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
"""Inputs of the multichip psum test item: rows sharded over 8 devices."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

INPUT_GENERATION_CONFIG_NAME = "rows_8_devices"


def _generate(key: jax.Array) -> tuple[list[Any], dict[str, Any]]:
  return [jax.random.normal(key, (1024, 256), dtype=jnp.float32)], {}


def get_input_generator() -> (
    Callable[[jax.Array], tuple[list[Any], dict[str, Any]]]
):
  return _generate


def get_init_inputs() -> Callable[[], list[Any]]:
  return lambda: []


def get_mesh_axes():
  return {"x": 8}


def get_mesh_axis_types():
  return (jax.sharding.AxisType.Auto,)


def get_input_shardings():
  return {0: ("x", None)}


def get_atol() -> float:
  return 1e-3


def get_rtol() -> float:
  return 1e-3
