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
import time
from typing import Any

from xprof.xparity.formal import findings
from xprof.xparity.formal import interpret_sweep
from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import metamorphic
from xprof.xparity.formal import output_collision
from xprof.xparity.formal import precision_lint
from xprof.xparity.formal import rounding_bound

DEFAULT_TARGET = "tpu7x"
DEFAULT_BUDGET_S = 120.0

# Checks that only need the traced jaxpr.
_STATIC_CHECKS = (precision_lint.CHECK, output_collision.CHECK)
# Checks that run the kernel.
_DYNAMIC_CHECKS = (
    interpret_sweep.CHECK,
    rounding_bound.CHECK,
    metamorphic.CHECK,
)
AVAILABLE_CHECKS = _STATIC_CHECKS + _DYNAMIC_CHECKS
DEFAULT_CHECKS = _STATIC_CHECKS

_TPU_PREFIXES = ("tpu", "v2", "v3", "v4", "v5", "v6", "v7")

# Longest exception text kept in a reason token.
_MAX_ERROR_CHARS = 200


class FindingsReportedError(Exception):
  """The CLI reported at least one finding. Maps to exit code 5."""


def is_tpu_target(target: str) -> bool:
  """True if `target` names a TPU, for example `tpu7x` or `v6e`."""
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
    budget_s: Time budget per check in seconds. A check that runs out of budget
      returns UNKNOWN. The static checks finish in well under a second and do
      not use it.
    reference: A plain JAX function with the same signature and outputs as `fn`,
      or None. `rounding_bound` is OUT_OF_SCOPE without it. `metamorphic` uses
      it to decide which properties apply. `precision_lint` reports a finding
      only where the kernel uses lower precision than the reference, and reports
      every rule hit as a note without it.

  Returns:
    One result per requested check, in request order.

  Raises:
    ValueError: A name in `checks` is not a known check.
  """
  unknown = [c for c in checks if c not in AVAILABLE_CHECKS]
  if unknown:
    raise ValueError(
        f"unknown checks {unknown}; available: {list(AVAILABLE_CHECKS)}"
    )
  scope = _scope(example_args, target)
  results: list[findings.CheckResult] = []
  closed_jaxpr = None
  trace_error = ""
  trace_s = 0.0
  if any(c in _STATIC_CHECKS for c in checks):
    start = time.monotonic()
    try:
      with jaxpr_util.target_device_context(target):
        closed_jaxpr = jaxpr_util.trace(fn, example_args)
    # Kernel code is untrusted; a trace failure makes the checks UNKNOWN.
    except Exception as e:  # pylint: disable=broad-exception-caught
      trace_error = (
          f"trace_error:{type(e).__name__}:{str(e)[:_MAX_ERROR_CHARS]}"
      )
    trace_s = time.monotonic() - start
  reference_jaxpr = None
  reference_error = ""
  if reference is not None and precision_lint.CHECK in checks:
    try:
      with jaxpr_util.target_device_context(target):
        reference_jaxpr = jaxpr_util.trace(reference, example_args)
    # Reference code is untrusted too; precision_lint reports the failure.
    except Exception as e:  # pylint: disable=broad-exception-caught
      reference_error = (
          "reference_trace_error:"
          f"{type(e).__name__}:{str(e)[:_MAX_ERROR_CHARS]}"
      )
  runners: Mapping[str, Callable[[], findings.CheckResult]] = {
      precision_lint.CHECK: lambda: precision_lint.run(
          closed_jaxpr,
          scope,
          is_tpu_target=is_tpu_target(target),
          reference_jaxpr=reference_jaxpr,
          reference_error=reference_error,
      ),
      output_collision.CHECK: lambda: output_collision.run(closed_jaxpr, scope),
      interpret_sweep.CHECK: lambda: interpret_sweep.run(
          fn, example_args, scope, budget_s=budget_s
      ),
      rounding_bound.CHECK: lambda: rounding_bound.run(
          fn,
          example_args,
          scope,
          reference=reference,
          is_tpu_target=is_tpu_target(target),
          budget_s=budget_s,
      ),
      metamorphic.CHECK: lambda: metamorphic.run(
          fn, example_args, scope, reference=reference, budget_s=budget_s
      ),
  }
  for name in checks:
    if name in _STATIC_CHECKS and closed_jaxpr is None:
      results.append(_unknown(name, scope, trace_error, trace_s))
      continue
    with jaxpr_util.target_device_context(target):
      results.append(runners[name]())
  return findings.Report(target=target, results=tuple(results))
