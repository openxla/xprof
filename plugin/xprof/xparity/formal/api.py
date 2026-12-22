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
"""Entry point of the formal kernel checks: `check()`.

Example:

  from xprof.xparity.formal import api  # open-source package path
  report = api.check(kernel, (x, w), checks=("precision_lint",),
                     target="tpu7x")
  for finding in report.findings:
    print(finding.rule, finding.location)

All checks run on CPU, and none needs a TPU. The static checks only trace the
kernel. `interpret_sweep`, `rounding_bound` and `metamorphic` run it in Pallas
TPU interpret mode, so they are not in `DEFAULT_CHECKS`. `rounding_bound`
needs a reference function. `metamorphic` uses one, when given, to decide
which properties apply.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
import time
import types
from typing import Any

from xprof.xparity.formal import findings
from xprof.xparity.formal import interpret_sweep
from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import metamorphic
from xprof.xparity.formal import output_collision
from xprof.xparity.formal import precision_lint
from xprof.xparity.formal import rounding_bound

DEFAULT_TARGET = findings.DEFAULT_TARGET
DEFAULT_BUDGET_S = findings.DEFAULT_BUDGET_S

_TPU_PREFIXES = ("tpu", "v2", "v3", "v4", "v5", "v6", "v7")


@dataclasses.dataclass(frozen=True)
class _CheckContext:
  """Inputs handed to a registered check runner.

  `trace_error` and `trace_s` describe the kernel trace. They give the UNKNOWN
  result of a static check when the trace fails.
  """

  fn: Callable[..., Any]
  example_args: Sequence[Any]
  scope: findings.Scope
  target: str
  is_tpu: bool
  budget_s: float
  reference: Callable[..., Any] | None
  closed_jaxpr: Any
  reference_jaxpr: Any
  reference_error: str
  trace_error: str
  trace_s: float


@dataclasses.dataclass(frozen=True)
class _CheckSpec:
  """Metadata and runner for one registered formal check."""

  runner: Callable[[_CheckContext], findings.CheckResult]
  is_static: bool = False
  needs_reference_jaxpr: bool = False


def _run_precision_lint(ctx: _CheckContext) -> findings.CheckResult:
  return precision_lint.run(
      ctx.closed_jaxpr,
      ctx.scope,
      is_tpu_target=ctx.is_tpu,
      reference_jaxpr=ctx.reference_jaxpr,
      reference_error=ctx.reference_error,
  )


def _run_output_collision(ctx: _CheckContext) -> findings.CheckResult:
  return output_collision.run(
      ctx.closed_jaxpr, ctx.scope, is_tpu_target=ctx.is_tpu
  )


def _run_interpret_sweep(ctx: _CheckContext) -> findings.CheckResult:
  return interpret_sweep.run(
      ctx.fn,
      ctx.example_args,
      ctx.scope,
      budget_s=ctx.budget_s,
      is_tpu_target=ctx.is_tpu,
  )


def _run_rounding_bound(ctx: _CheckContext) -> findings.CheckResult:
  return rounding_bound.run(
      ctx.fn,
      ctx.example_args,
      ctx.scope,
      reference=ctx.reference,
      is_tpu_target=ctx.is_tpu,
      budget_s=ctx.budget_s,
  )


def _run_metamorphic(ctx: _CheckContext) -> findings.CheckResult:
  return metamorphic.run(
      ctx.fn,
      ctx.example_args,
      ctx.scope,
      reference=ctx.reference,
      budget_s=ctx.budget_s,
  )


# Single source of truth for registered checks. Maps check name to spec.
_CHECK_REGISTRY: Mapping[str, _CheckSpec] = types.MappingProxyType({
    precision_lint.CHECK: _CheckSpec(
        runner=_run_precision_lint,
        is_static=True,
        needs_reference_jaxpr=True,
    ),
    output_collision.CHECK: _CheckSpec(
        runner=_run_output_collision,
        is_static=True,
    ),
    interpret_sweep.CHECK: _CheckSpec(
        runner=_run_interpret_sweep,
    ),
    rounding_bound.CHECK: _CheckSpec(
        runner=_run_rounding_bound,
    ),
    metamorphic.CHECK: _CheckSpec(
        runner=_run_metamorphic,
    ),
})

AVAILABLE_CHECKS: tuple[str, ...] = tuple(_CHECK_REGISTRY)
DEFAULT_CHECKS: tuple[str, ...] = tuple(
    name for name, spec in _CHECK_REGISTRY.items() if spec.is_static
)


def is_tpu_target(target: str) -> bool:
  """Returns whether `target` names a TPU, for example `tpu7x` or `v6e`.

  Every TPU generation rounds float32 MXU operands at DEFAULT precision, so
  this matches by prefix. It is wider than the device kinds that
  `jaxpr_util.target_device_context` knows, which only matter for tracing.

  Args:
    target: The target name.
  """
  return target.strip().lower().startswith(_TPU_PREFIXES)


def _scope(example_args: Sequence[Any], target: str) -> findings.Scope:
  """Returns the scope of a run on `example_args` for `target`."""
  return findings.Scope(
      shapes=tuple(jaxpr_util.shape_string(a) for a in example_args),
      target=target,
      assumptions=("verdicts cover the traced shapes only",),
  )


def _unknown(
    check_name: str, scope: findings.Scope, reason: str, elapsed_s: float
) -> findings.CheckResult:
  """Returns an UNKNOWN result with one reason."""
  return findings.CheckResult(
      check=check_name,
      verdict=findings.Verdict.UNKNOWN,
      scope=scope,
      reasons=(reason,),
      elapsed_s=elapsed_s,
  )


def _validate_target(target: str) -> str:
  """Checks that `target` is a non-empty string."""
  if not isinstance(target, str) or not target.strip():
    raise ValueError(f"target must be a non-empty string, got {target!r}")
  return target


def _validate_budget(budget_s: float) -> float:
  """Checks that `budget_s` is a finite positive number (not a bool)."""
  if (
      isinstance(budget_s, bool)
      or not isinstance(budget_s, (int, float))
      or not math.isfinite(budget_s)
      or budget_s <= 0
  ):
    raise ValueError(
        f"budget_s must be a finite positive number, got {budget_s!r}"
    )
  return float(budget_s)


def _lookup_specs(checks: Sequence[str]) -> tuple[_CheckSpec, ...]:
  """Returns the registered spec of each name in `checks`, in order.

  Args:
    checks: Names of the checks to run.

  Raises:
    ValueError: A name in `checks` is not a known check.
  """
  unknown = [c for c in checks if c not in _CHECK_REGISTRY]
  if unknown:
    raise ValueError(
        f"unknown checks {unknown}; available: {list(_CHECK_REGISTRY)}"
    )
  return tuple(_CHECK_REGISTRY[c] for c in checks)


def _trace_or_error(
    fn: Callable[..., Any],
    example_args: Sequence[Any],
    target: str,
    error_prefix: str,
) -> tuple[Any, str]:
  """Traces `fn` on `example_args` for `target`.

  Kernel and reference code are untrusted. This function reports a trace
  failure as a reason token, and does not raise it.

  Args:
    fn: The function to trace.
    example_args: Example arrays, or `jax.ShapeDtypeStruct` values.
    target: The target name, for example `tpu7x`.
    error_prefix: The prefix of the reason token on failure.

  Returns:
    `(closed_jaxpr, "")` when the trace succeeds. `(None, reason)` when it
    fails, where `reason` comes from `findings.format_error`.
  """
  try:
    with jaxpr_util.target_device_context(target):
      return jaxpr_util.trace(fn, example_args), ""
  except Exception as e:  # pylint: disable=broad-exception-caught
    return None, findings.format_error(error_prefix, e)


def _build_context(
    fn: Callable[..., Any],
    example_args: Sequence[Any],
    specs: Sequence[_CheckSpec],
    *,
    target: str,
    budget_s: float,
    reference: Callable[..., Any] | None,
) -> _CheckContext:
  """Traces the kernel and the reference only if `specs` need them."""
  scope = _scope(example_args, target)
  closed_jaxpr = None
  trace_error = ""
  trace_s = 0.0
  if any(spec.is_static for spec in specs):
    start = time.monotonic()
    closed_jaxpr, trace_error = _trace_or_error(
        fn, example_args, target, "trace_error"
    )
    trace_s = time.monotonic() - start
  # Skip the reference trace when no check that can run uses it.
  needs_reference_jaxpr = any(
      spec.needs_reference_jaxpr
      and (not spec.is_static or closed_jaxpr is not None)
      for spec in specs
  )
  reference_jaxpr = None
  reference_error = ""
  if reference is not None and needs_reference_jaxpr:
    reference_jaxpr, reference_error = _trace_or_error(
        reference, example_args, target, "reference_trace_error"
    )
  return _CheckContext(
      fn=fn,
      example_args=example_args,
      scope=scope,
      target=target,
      is_tpu=is_tpu_target(target),
      budget_s=budget_s,
      reference=reference,
      closed_jaxpr=closed_jaxpr,
      reference_jaxpr=reference_jaxpr,
      reference_error=reference_error,
      trace_error=trace_error,
      trace_s=trace_s,
  )


def _run_check(
    name: str, spec: _CheckSpec, ctx: _CheckContext
) -> findings.CheckResult:
  """Runs one check and returns its result.

  A static check without a kernel jaxpr is UNKNOWN with the trace error. If the
  runner raises an `Exception`, the check is UNKNOWN with a `check_error`
  reason. Other `BaseException` types, for example `KeyboardInterrupt`, still
  propagate.

  Args:
    name: The check name.
    spec: The registered spec of the check.
    ctx: The shared inputs of the run.

  Returns:
    The result of the check, or an UNKNOWN result as described above.
  """
  if spec.is_static and ctx.closed_jaxpr is None:
    return _unknown(name, ctx.scope, ctx.trace_error, ctx.trace_s)
  start = time.monotonic()
  try:
    with jaxpr_util.target_device_context(ctx.target):
      return spec.runner(ctx)
  # Runners can run untrusted kernel code. A failure makes this check UNKNOWN
  # and keeps the results of the other checks.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return _unknown(
        name,
        ctx.scope,
        findings.format_error("check_error", e),
        time.monotonic() - start,
    )


def check(
    fn: Callable[..., Any],
    example_args: Sequence[Any],
    *,
    checks: Sequence[str] = DEFAULT_CHECKS,
    target: str = DEFAULT_TARGET,
    budget_s: float = DEFAULT_BUDGET_S,
    reference: Callable[..., Any] | None = None,
) -> findings.Report:
  """Runs formal checks on a kernel and returns a report.

  Args:
    fn: The kernel wrapper. It takes `example_args` and calls `pl.pallas_call`
      (or plain JAX, for which only some checks apply).
    example_args: Example arrays, or `jax.ShapeDtypeStruct` values. Checks that
      run the kernel replace `jax.ShapeDtypeStruct` values with seeded random
      arrays. Use the smallest realistic shapes.
    checks: Names of the checks to run, from `AVAILABLE_CHECKS`.
    target: The platform the kernel will run on, for example `tpu7x`.
    budget_s: Time budget per check in seconds (must be finite and positive). A
      check that runs out of budget returns UNKNOWN. The static checks finish in
      well under a second and do not use it.
    reference: A plain JAX function with the same signature and outputs as `fn`,
      or None. `rounding_bound` is OUT_OF_SCOPE without it. `metamorphic` uses
      it to decide which properties apply. `precision_lint` reports a finding
      only where the kernel uses lower precision than the reference, and reports
      every rule hit as a note without it.

  Returns:
    One result per requested check, in request order. A check whose runner
    raises an `Exception` is UNKNOWN, and the other checks still report.

  Raises:
    ValueError: `target` is invalid, `budget_s` is not a finite positive number,
      or a name in `checks` is not a known check.
  """
  target = _validate_target(target)
  budget_s = _validate_budget(budget_s)
  specs = _lookup_specs(checks)
  ctx = _build_context(
      fn,
      example_args,
      specs,
      target=target,
      budget_s=budget_s,
      reference=reference,
  )
  results = tuple(
      _run_check(name, spec, ctx)
      for name, spec in zip(checks, specs, strict=True)
  )
  return findings.Report(target=target, results=results)
