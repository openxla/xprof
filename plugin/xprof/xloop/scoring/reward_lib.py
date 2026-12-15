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
"""Named reward formulas that a scoring policy can pick.

A policy names one formula in `ScoringPolicy.reward.formula` and gives its
parameters in `ScoringPolicy.reward.params`. Each formula maps a correct
speedup `s` and a target speedup `P` to a reward:

-   `none`: no reward.
-   `headroom_log`: `clip(ln(max(s, 1)) / ln(c * P), 0, 1)`. Parameter `c`
    (default 2.0) is the multiple of the target at which the reward reaches
    1.0.
-   `target_ratio`: `max(0, a + b * (1 - 1 / r))` with `r = s / P`. Parameters
    `a` and `b` are required.

Both `headroom_log` and `target_ratio` also take `provisional_target`, the
target of a scored config that has none in `ScoringPolicy.config_targets`.
The reward of a failed run is `ScoringPolicy.failure.reward_on_failure`, not a
formula parameter.
"""

from __future__ import annotations

import collections.abc
import math
import types

_Mapping = collections.abc.Mapping

FORMULA_NONE = "none"
FORMULA_HEADROOM_LOG = "headroom_log"
FORMULA_TARGET_RATIO = "target_ratio"

# The target of a scored config that has no entry in `config_targets`.
PARAM_PROVISIONAL_TARGET = "provisional_target"
PARAM_CEILING_SCALE = "c"
PARAM_A = "a"
PARAM_B = "b"

DEFAULT_CEILING_SCALE = 2.0

# The parameters that each formula accepts.
_ALLOWED_PARAMS = types.MappingProxyType({
    FORMULA_NONE: frozenset(),
    FORMULA_HEADROOM_LOG: frozenset(
        {PARAM_CEILING_SCALE, PARAM_PROVISIONAL_TARGET}
    ),
    FORMULA_TARGET_RATIO: frozenset(
        {PARAM_A, PARAM_B, PARAM_PROVISIONAL_TARGET}
    ),
})

# The parameters that each formula requires.
_REQUIRED_PARAMS = types.MappingProxyType({
    FORMULA_NONE: frozenset(),
    FORMULA_HEADROOM_LOG: frozenset(),
    FORMULA_TARGET_RATIO: frozenset({PARAM_A, PARAM_B}),
})

FORMULAS = frozenset(_ALLOWED_PARAMS)


def check_formula(formula: str, params: _Mapping[str, float]) -> None:
  """Checks that a formula is known and that its parameters are valid.

  Args:
    formula: The formula name. An empty name means `none`.
    params: The formula parameters.

  Raises:
    ValueError: If the formula is unknown, a parameter is unknown, missing or
      not finite, `c` is not positive, or `provisional_target` is not positive.
  """
  name = formula or FORMULA_NONE
  if name not in _ALLOWED_PARAMS:
    raise ValueError(
        f"unknown reward formula {formula!r}; known: {sorted(FORMULAS)}"
    )
  unknown = set(params) - _ALLOWED_PARAMS[name]
  if unknown:
    raise ValueError(
        f"reward formula {name!r} does not take parameters {sorted(unknown)};"
        f" it takes {sorted(_ALLOWED_PARAMS[name])}"
    )
  missing = _REQUIRED_PARAMS[name] - set(params)
  if missing:
    raise ValueError(
        f"reward formula {name!r} needs parameters {sorted(missing)}"
    )
  for key, value in params.items():
    if not math.isfinite(value):
      raise ValueError(f"reward parameter {key!r} is not finite: {value!r}")
  for key in (PARAM_CEILING_SCALE, PARAM_PROVISIONAL_TARGET):
    if key in params and params[key] <= 0.0:
      raise ValueError(
          f"reward parameter {key!r} must be positive, got {params[key]!r}"
      )


def needs_target(formula: str) -> bool:
  """Whether a formula needs a target speedup."""
  return (formula or FORMULA_NONE) != FORMULA_NONE


def headroom_score(
    speedup: float,
    target: float,
    ceiling_scale: float = DEFAULT_CEILING_SCALE,
) -> float:
  """Returns the log headroom score of a correct speedup, in [0, 1].

  `S_h = clip(ln(max(s, 1)) / ln(c * P), 0, 1)`. When `c * P <= 1`, the score
  is 1.0 for any speedup above 1.0 and 0.0 otherwise. A speedup or target that
  is not finite and positive scores 0.0.

  Args:
    speedup: The measured speedup `s`.
    target: The target speedup `P`.
    ceiling_scale: The multiple `c` of the target at which the score is 1.0.
  """
  if not all(
      math.isfinite(value) and value > 0.0
      for value in (speedup, target, ceiling_scale)
  ):
    return 0.0
  ceiling = ceiling_scale * target
  if ceiling <= 1.0:
    return 1.0 if speedup > 1.0 else 0.0
  if speedup <= 1.0:
    return 0.0
  if speedup >= ceiling:
    return 1.0
  return min(1.0, max(0.0, math.log(speedup) / math.log(ceiling)))


def target_ratio_reward(
    speedup: float, target: float, a: float, b: float
) -> float:
  """Returns `max(0, a + b * (1 - 1 / r))` with `r = speedup / target`.

  Args:
    speedup: The measured speedup `s`.
    target: The target speedup `P`.
    a: The reward at `r = 1`.
    b: The weight of `1 - 1 / r`.

  Returns:
    The reward, at least 0.0. A speedup or target that is not finite and
    positive gets 0.0.
  """
  if not all(
      math.isfinite(value) and value > 0.0 for value in (speedup, target)
  ):
    return 0.0
  ratio = speedup / target
  return max(0.0, a + b * (1.0 - 1.0 / ratio))


def reaches_target(speedup: float, target: float) -> bool:
  """Whether a correct speedup reaches its target: `s >= P`, or `s > 1`.

  The second form applies when `P <= 1`, so that a target at or below 1.0
  still asks for a real speedup.

  Args:
    speedup: The measured speedup `s`.
    target: The target speedup `P`.

  Returns:
    True when the speedup reaches the target.
  """
  if not math.isfinite(speedup) or speedup <= 0.0:
    return False
  if target <= 1.0:
    return speedup > 1.0
  return speedup >= target


def reward(
    formula: str,
    params: _Mapping[str, float],
    speedup: float,
    target: float | None,
) -> float | None:
  """Applies a named formula to a correct speedup.

  Args:
    formula: The formula name, checked with `check_formula`.
    params: The formula parameters.
    speedup: The measured speedup.
    target: The target speedup, or None when the formula needs none.

  Returns:
    The reward, or None for `none`.

  Raises:
    ValueError: If the formula needs a target and `target` is None.
  """
  name = formula or FORMULA_NONE
  if name == FORMULA_NONE:
    return None
  if target is None:
    raise ValueError(f"reward formula {name!r} needs a target speedup")
  if name == FORMULA_HEADROOM_LOG:
    return headroom_score(
        speedup,
        target,
        params.get(PARAM_CEILING_SCALE, DEFAULT_CEILING_SCALE),
    )
  return target_ratio_reward(speedup, target, params[PARAM_A], params[PARAM_B])
