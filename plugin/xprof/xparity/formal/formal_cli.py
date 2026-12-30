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
r"""The `formal` subcommand of the Xparity CLI.

  xparity formal --kernel=path/to/kernel.py:fn --shapes='f32[256,256]' --json
  xparity formal --kernel=my.module:fn --args=my.module:example_args \
      --checks=precision_lint,output_collision --target=tpu7x
  xparity formal --kernel=my.module:fn --args=my.module:example_args \
      --reference=my.module:reference --checks=rounding_bound,metamorphic

Exit codes: 0 when no gating check returns FINDING, 5 when at least one does.
A check in `findings.REPORT_ONLY_CHECKS` prints its findings but does not
change the exit code. The other exit codes keep the meanings documented in the
Xparity CLI.
"""

from __future__ import annotations

from collections.abc import Sequence

from xprof.xparity.formal import findings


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


def check_names(checks: str | Sequence[str]) -> tuple[str, ...]:
  """Returns the check names of `--checks`.

  Fire passes `--checks=a,b` as the tuple `("a", "b")` and `--checks=a` as the
  string `"a"`, so both forms are accepted.

  Args:
    checks: Comma-separated names, or a sequence of names.

  Raises:
    ValueError: `checks` is neither a string nor a sequence of strings.
  """
  if isinstance(checks, str):
    parts = checks.split(",")
  elif isinstance(checks, Sequence) and all(isinstance(c, str) for c in checks):
    parts = checks
  else:
    raise ValueError(
        f"--checks must be check names separated by commas, got {checks!r}"
    )
  return tuple(c.strip() for c in parts if c.strip())


def formal(
    kernel: str,
    args: str = "",
    shapes: str = "",
    checks: str | Sequence[str] = "",
    target: str = findings.DEFAULT_TARGET,
    budget_s: float = findings.DEFAULT_BUDGET_S,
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
    checks: Comma-separated check names, or a sequence of names. Empty means the
      default checks, which are the static checks. `interpret_sweep`,
      `rounding_bound` and `metamorphic` run the kernel and run only when named.
    target: The platform the kernel will run on, for example `tpu7x`.
    budget_s: Time budget per check in seconds.
    seed: Seed for the random inputs made from `shapes`.
    json: Print the report as JSON instead of text.
    reference: `module:fn` or `path/to/file.py:fn` of a plain JAX reference with
      the same signature as the kernel. `rounding_bound` needs it.

  Raises:
    findings.FindingsReportedError: At least one gating check returned FINDING.
      The report is printed first. The CLI maps this to exit code 5. A
      FINDING of a check in `findings.REPORT_ONLY_CHECKS` is printed but does
      not raise.
  """
  # The checks need JAX. They are imported only when this subcommand runs, so
  # the other subcommands of the Xparity CLI work in installs without JAX.
  # pylint: disable=g-import-not-at-top
  from xprof.xparity.formal import api
  from xprof.xparity.formal import kernel_loader
  # pylint: enable=g-import-not-at-top

  fn = kernel_loader.load_callable(kernel)
  example_args = kernel_loader.load_args(args, shapes, seed)
  reference_fn = kernel_loader.load_callable(reference) if reference else None
  names = check_names(checks)
  report = api.check(
      fn,
      example_args,
      checks=names or api.DEFAULT_CHECKS,
      target=target,
      budget_s=budget_s,
      reference=reference_fn,
  )
  print(report.to_json() if json else _summary(report))
  if report.has_gating_findings:
    raise findings.FindingsReportedError(
        f"{len(report.gating_findings)} gating finding(s) from"
        f" {[r.check for r in report.results if findings.is_gating(r)]}"
    )
