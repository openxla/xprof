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
"""Integrity checks that the engine parent runs on the headers of its children.

A child process measures one block of one role and reports, in its header,
digests of the output shardings and of a Flax model's initialized weights.
The parent compares the reports of the reference and of a candidate here.
This module imports neither JAX nor NumPy, so the parent stays free of them.
"""

from __future__ import annotations

import collections.abc
from typing import Any

_Sequence = collections.abc.Sequence


def sharding_mismatch(
    reference: _Sequence[str | None], candidate: _Sequence[str | None]
) -> str | None:
  """Compares the `sharding_digests` of one sample of two roles.

  Args:
    reference: The digests of the reference's output leaves.
    candidate: The digests of the candidate's output leaves.

  Returns:
    None when every array leaf of the reference has an equivalent sharding in
    the candidate, else why not.
  """
  if len(reference) != len(candidate):
    return f"{len(candidate)} output leaves, expected {len(reference)}"
  for index, (expected, actual) in enumerate(zip(reference, candidate)):
    if expected is not None and expected != actual:
      return f"output leaf {index} has another sharding than the reference"
  return None


def check_same_weight_digest(
    reference: dict[str, dict[str, Any]] | None,
    candidate: dict[str, dict[str, Any]] | None,
    name: str,
) -> None:
  """Checks that a Flax model holds the weights of the reference model.

  Args:
    reference: `eval_jax_lib.flax_weight_digest` of the reference.
    candidate: `flax_weight_digest` of the model under test.
    name: The role of the model under test, for the message.

  Raises:
    ValueError: If, for a dtype, the models hold a different number of
      elements or different elements, or only one of them is a Flax model.
  """
  if reference is None and candidate is None:
    return
  if reference is None or candidate is None:
    raise ValueError(
        f"The {name} model and the reference model must both be Flax models,"
        " or neither."
    )
  for dtype in sorted(reference.keys() | candidate.keys()):
    expected = reference.get(dtype, {"count": 0, "sha256": ""})
    actual = candidate.get(dtype, {"count": 0, "sha256": ""})
    if expected["count"] != actual["count"]:
      raise ValueError(
          f"The initialized state of the {name} model holds"
          f" {actual['count']} {dtype} elements, and the state of the"
          f" reference model holds {expected['count']}. A Flax model must"
          " initialize the same weights as the reference, with the same"
          " dtypes, and no other state."
      )
    if expected["sha256"] != actual["sha256"]:
      raise ValueError(
          f"The initialized state of the {name} model holds"
          f" {actual['count']} {dtype} elements, as the reference does, but"
          " their bits differ. A Flax model must initialize the same weights"
          " as the reference: it may fuse, transpose or block them, but not"
          " change their values."
      )
