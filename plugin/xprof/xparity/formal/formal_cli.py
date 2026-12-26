r"""The `formal` subcommand of the Xparity CLI.

  xparity formal --kernel=path/to/kernel.py:fn --shapes='f32[256,256]' --json
  xparity formal --kernel=my.module:fn --args=my.module:example_args \
      --checks=precision_lint,output_collision --target=tpu7x
  xparity formal --kernel=my.module:fn --args=my.module:example_args \
      --reference=my.module:reference --checks=rounding_bound,metamorphic

Exit codes: 0 when no check returns FINDING, 5 when at least one does. The
other exit codes keep the meanings documented in the Xparity CLI.
"""

from __future__ import annotations

from xprof.xparity.formal import api
from xprof.xparity.formal import findings
from xprof.xparity.formal import kernel_loader


def _summary(report: findings.Report) -> str:
  """Returns the report as plain text, one line per verdict and finding."""
  lines = [f"target: {report.target}"]
  for result in report.results:
    lines.append(f"{result.check}: {result.verdict.value}")
    for finding in result.findings:
      lines.append(f"  {finding.rule} at {finding.location}")
      lines.append(f"    {finding.message}")
    for note in result.notes:
      lines.append(f"  note: {note.rule} at {note.location}")
    for reason in result.reasons:
      lines.append(f"  reason: {reason}")
  return "\n".join(lines)


def formal(
    kernel: str,
    args: str = "",
    shapes: str = "",
    checks: str = "",
    target: str = api.DEFAULT_TARGET,
    budget_s: float = api.DEFAULT_BUDGET_S,
    seed: int = 0,
    json: bool = False,
    reference: str = "",
) -> None:
  """Runs the CPU-only formal checks on a Pallas kernel and prints a report.

  Args:
    kernel: `module:fn` or `path/to/file.py:fn` of the kernel wrapper.
    args: `module:fn` of a zero-argument function that returns the example
      arguments. Give this or `shapes`.
    shapes: Shapes for seeded random inputs, for example
      `f32[256,256];bf16[8,128]`.
    checks: Comma-separated check names. Empty means the default checks, which
      are the static checks. `interpret_sweep`, `rounding_bound` and
      `metamorphic` run the kernel and run only when named.
    target: The platform the kernel will run on, for example `tpu7x`.
    budget_s: Time budget per check in seconds.
    seed: Seed for the random inputs made from `shapes`.
    json: Print the report as JSON instead of text.
    reference: `module:fn` or `path/to/file.py:fn` of a plain JAX reference with
      the same signature as the kernel. `rounding_bound` needs it.

  Raises:
    api.FindingsReportedError: At least one check returned FINDING. The report
      is printed first. The CLI maps this to exit code 5.
  """
  fn = kernel_loader.load_callable(kernel)
  example_args = kernel_loader.load_args(args, shapes, seed)
  reference_fn = kernel_loader.load_callable(reference) if reference else None
  names = tuple(c.strip() for c in checks.split(",") if c.strip())
  report = api.check(
      fn,
      example_args,
      checks=names or api.DEFAULT_CHECKS,
      target=target,
      budget_s=budget_s,
      reference=reference_fn,
  )
  print(report.to_json() if json else _summary(report))
  if report.has_findings:
    raise api.FindingsReportedError(
        f"{len(report.findings)} finding(s) from"
        f" {[r.check for r in report.results if r.findings]}"
    )
