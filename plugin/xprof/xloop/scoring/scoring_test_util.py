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
"""Builders of synthetic `KernelResult` messages for the scoring tests."""

from __future__ import annotations

import collections.abc

from google.protobuf import text_format

from xprof.protobuf import xloop_item_pb2

_Mapping = collections.abc.Mapping
_Sequence = collections.abc.Sequence

_TimingSource = xloop_item_pb2.RoleResult.TimingSource
_Blame = xloop_item_pb2.KernelResult.Blame

TRACE = xloop_item_pb2.RoleResult.TIMING_SOURCE_TRACE


def config_result(
    reference: _Sequence[float],
    custom: _Sequence[float],
    optimized: _Sequence[float] | None = None,
    matches: bool | _Sequence[bool | None] = True,
    timing_source: _TimingSource = TRACE,
) -> xloop_item_pb2.ExecutionResult:
  """Builds a successful config result from per-sample times.

  Args:
    reference: Reference time of each sample, in microseconds.
    custom: Candidate time of each sample.
    optimized: Optimized time of each sample, or None without that role.
    matches: Whether each sample's candidate outputs match, or one value for all
      samples. None leaves a sample unchecked.
    timing_source: The timing source of every role that ran.

  Returns:
    The result, with a role result for each role that ran.
  """
  result = xloop_item_pb2.ExecutionResult(
      execution_status=xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
  )
  if isinstance(matches, bool):
    matches = [matches] * len(custom)
  for i, (reference_us, custom_us) in enumerate(zip(reference, custom)):
    sample = result.sample_execution_results.add(
        reference_execution_time=reference_us,
        custom_execution_time=custom_us,
    )
    if optimized is not None:
      sample.optimized_execution_time = optimized[i]
    match = matches[i]
    if match is not None:
      sample.custom_outputs_match_reference = match
  result.reference_role_result.timing_source = timing_source
  result.custom_role_result.timing_source = timing_source
  if optimized is not None:
    result.optimized_role_result.timing_source = timing_source
  return result


def constant_config(
    reference_us: float, custom_us: float, count: int = 10
) -> xloop_item_pb2.ExecutionResult:
  """Builds a config whose samples all have the same two times."""
  return config_result([reference_us] * count, [custom_us] * count)


def kernel_result(
    configs: _Mapping[str, xloop_item_pb2.ExecutionResult],
    report_only: _Sequence[str] = (),
    blame: _Blame = xloop_item_pb2.KernelResult.BLAME_NONE,
) -> xloop_item_pb2.KernelResult:
  """Builds a result from config results.

  Args:
    configs: Config name to its result.
    report_only: Names of the configs that the request marks `REPORT_ONLY`. When
      empty, the request selects no configs, so every config is scored.
    blame: The blame of the result.

  Returns:
    The result. Its item lists each config, without a mesh.
  """
  result = xloop_item_pb2.KernelResult(schema="kernel_result.v1", blame=blame)
  for name, config in configs.items():
    result.item.execution_results[name].CopyFrom(config)
    result.item.input_generation_configs[name].name = name
  if report_only:
    for name in sorted(configs):
      role = (
          xloop_item_pb2.ConfigSelector.ROLE_REPORT_ONLY
          if name in report_only
          else xloop_item_pb2.ConfigSelector.ROLE_SCORED
      )
      result.request.configs.add(name=name, role=role)
  return result


def policy(text: str) -> xloop_item_pb2.ScoringPolicy:
  """Parses a `ScoringPolicy` textproto."""
  return text_format.Parse(text, xloop_item_pb2.ScoringPolicy())
