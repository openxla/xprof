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
"""Result types of the formal kernel checks.

Every check returns a `CheckResult` with one verdict word. Only external
provers may claim a proof, so these checks never say PROVED:

  BOUNDED_PASS  The check ran to completion on the stated scope and found
                nothing. The scope (shapes, grid, target, assumptions) is part
                of the result.
  FINDING       The check found at least one defect. Each `Finding` carries a
                witness that a person can replay.
  UNKNOWN       The check started but could not finish (budget, trace error,
                a construct it cannot evaluate).
  OUT_OF_SCOPE  The check does not apply to this kernel.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import enum
import json
import math
import types
from typing import Any

Json = Any

# Defaults of the API and the CLI. They live here because this module has no
# JAX dependency, so the CLI can show them without importing JAX.
DEFAULT_TARGET = "tpu7x"
DEFAULT_BUDGET_S = 120.0

# Longest exception text kept in a reason token.
MAX_ERROR_CHARS = 200

# Checks whose findings are reported but do not fail a gate. Their bounds are
# models of floating-point rounding, not proofs. Their findings have severity
# WARNING and messages that start with "Report only.". The names are written
# here, not imported, so this module keeps no dependency on the checks.
REPORT_ONLY_CHECKS = frozenset({"rounding_bound", "metamorphic"})

# Short dtype names of the shape strings, for example `f32[8,128]`, by the
# canonical NumPy dtype name.
SHORT_DTYPE_NAMES: Mapping[str, str] = types.MappingProxyType({
    "float32": "f32",
    "float64": "f64",
    "bfloat16": "bf16",
    "float16": "f16",
    "int32": "s32",
    "int64": "s64",
    "int8": "s8",
    "uint8": "u8",
    "uint32": "u32",
    "bool": "pred",
})


def format_error(prefix: str, error: BaseException) -> str:
  """Returns the reason token `<prefix>:<type>:<message>` for an exception.

  Args:
    prefix: The reason prefix, for example `trace_error`.
    error: The exception.

  Returns:
    The token, with the message cut to `MAX_ERROR_CHARS` characters.
  """
  return f"{prefix}:{type(error).__name__}:{str(error)[:MAX_ERROR_CHARS]}"


class FindingsReportedError(Exception):
  """The CLI reported at least one finding. Maps to exit code 5."""


class Verdict(enum.Enum):
  """Outcome of one check on one kernel."""

  BOUNDED_PASS = "BOUNDED_PASS"
  FINDING = "FINDING"
  UNKNOWN = "UNKNOWN"
  OUT_OF_SCOPE = "OUT_OF_SCOPE"


class Severity(enum.Enum):
  """How bad a finding is."""

  ERROR = "ERROR"
  WARNING = "WARNING"


@dataclasses.dataclass(frozen=True)
class Scope:
  """What a verdict covers.

  Attributes:
    shapes: The traced input shapes and dtypes, for example `f32[256,512]`.
    target: The platform the kernel is checked for, for example `tpu7x`.
    grid: The Pallas grid the finding or pass refers to, if any.
    assumptions: Conditions the verdict depends on, in plain words.
  """

  shapes: tuple[str, ...]
  target: str
  grid: tuple[int, ...] | None = None
  assumptions: tuple[str, ...] = ()

  def to_dict(self) -> dict[str, Json]:
    """Returns the scope as a JSON-ready dict."""
    return {
        "shapes": list(self.shapes),
        "target": self.target,
        "grid": None if self.grid is None else list(self.grid),
        "assumptions": list(self.assumptions),
    }


@dataclasses.dataclass(frozen=True)
class Finding:
  """One defect found by a check.

  Attributes:
    check: Name of the check, for example `precision_lint`.
    rule: Stable rule id inside the check, for example `f32_dot_default`.
    severity: How bad the defect is.
    scope: What the finding covers.
    location: Where the defect is, for example a `pallas_call` name and the
      equation path inside its body, plus a source line when known.
    message: One or two plain sentences.
    witness: Data that lets a person replay the defect, for example two grid
      points and the output block they share.
  """

  check: str
  rule: str
  severity: Severity
  scope: Scope
  location: str
  message: str
  witness: Mapping[str, Json] = dataclasses.field(default_factory=dict)

  @property
  def verdict(self) -> Verdict:
    """The verdict word of a finding, always FINDING."""
    return Verdict.FINDING

  def to_dict(self) -> dict[str, Json]:
    """Returns the finding as a JSON-ready dict."""
    return {
        "check": self.check,
        "rule": self.rule,
        "severity": self.severity.value,
        "verdict": self.verdict.value,
        "scope": self.scope.to_dict(),
        "location": self.location,
        "message": self.message,
        "witness": dict(self.witness),
    }


@dataclasses.dataclass(frozen=True)
class CheckResult:
  """Result of one check on one kernel.

  Attributes:
    check: Name of the check.
    verdict: The verdict word.
    scope: What the verdict covers.
    findings: The defects found. Empty unless the verdict is FINDING.
    reasons: Why the verdict is UNKNOWN or OUT_OF_SCOPE, or which parts of the
      kernel were skipped. Plain stable tokens, for example
      `scalar_prefetch_index_map`.
    elapsed_s: Wall time of the check in seconds.
    notes: Facts that a person may want to see but that are not defects, for
      example a precision rule that the reference breaks too. Notes never change
      the verdict.
  """

  check: str
  verdict: Verdict
  scope: Scope
  findings: tuple[Finding, ...] = ()
  reasons: tuple[str, ...] = ()
  elapsed_s: float = 0.0
  notes: tuple[Finding, ...] = ()

  def __post_init__(self):
    if self.findings and self.verdict != Verdict.FINDING:
      raise ValueError(
          f"{self.check}: verdict {self.verdict.value} with"
          f" {len(self.findings)} findings"
      )
    if self.verdict == Verdict.FINDING and not self.findings:
      raise ValueError(f"{self.check}: verdict FINDING with no findings")

  def to_dict(self) -> dict[str, Json]:
    """Returns the result as a JSON-ready dict."""
    return {
        "check": self.check,
        "verdict": self.verdict.value,
        "scope": self.scope.to_dict(),
        "findings": [f.to_dict() for f in self.findings],
        "notes": [_note_dict(n) for n in self.notes],
        "reasons": list(self.reasons),
        "elapsed_s": (
            round(self.elapsed_s, 3)
            if math.isfinite(self.elapsed_s)
            else self.elapsed_s
        ),
    }


def _sanitize_json(value: Any) -> Any:
  """Replaces non-finite floats with None for RFC-8259 JSON encoding."""
  if isinstance(value, bool):
    return value
  if isinstance(value, float):
    return value if math.isfinite(value) else None
  if isinstance(value, Mapping):
    return {k: _sanitize_json(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_sanitize_json(v) for v in value]
  return value


def _note_dict(note: Finding) -> dict[str, Json]:
  """Returns a note as a JSON-ready dict, without a verdict.

  A note never changes the verdict of its result, so its dict has no
  `verdict` key.

  Args:
    note: The note.
  """
  out = note.to_dict()
  del out["verdict"]
  return out


@dataclasses.dataclass(frozen=True)
class Report:
  """Results of all requested checks on one kernel.

  Attributes:
    target: The platform the kernel is checked for.
    results: One result per requested check, in request order.
  """

  target: str
  results: tuple[CheckResult, ...]

  @property
  def findings(self) -> tuple[Finding, ...]:
    """All findings of all checks."""
    out: list[Finding] = []
    for result in self.results:
      out.extend(result.findings)
    return tuple(out)

  @property
  def has_findings(self) -> bool:
    """True if any check returned FINDING."""
    return any(r.verdict == Verdict.FINDING for r in self.results)

  @property
  def gating_findings(self) -> tuple[Finding, ...]:
    """The findings of the gating checks that returned FINDING.

    A check in `REPORT_ONLY_CHECKS` reports its findings, but they do not fail
    a gate.
    """
    out: list[Finding] = []
    for result in self.results:
      if is_gating(result):
        out.extend(result.findings)
    return tuple(out)

  @property
  def has_gating_findings(self) -> bool:
    """True if a check outside `REPORT_ONLY_CHECKS` returned FINDING."""
    return any(is_gating(r) for r in self.results)

  def result(self, check: str) -> CheckResult:
    """Returns the result of one check.

    Args:
      check: Name of the check.

    Raises:
      KeyError: The check was not requested.
    """
    for r in self.results:
      if r.check == check:
        return r
    raise KeyError(check)

  def to_dict(self) -> dict[str, Json]:
    """Returns the report as a JSON-ready dict."""
    return {
        "schema": "xparity.formal.report/v1",
        "target": self.target,
        "has_findings": self.has_findings,
        "has_gating_findings": self.has_gating_findings,
        "results": [r.to_dict() for r in self.results],
    }

  def to_json(self) -> str:
    """Returns the report as strict RFC-8259 indented JSON text."""
    return json.dumps(
        _sanitize_json(self.to_dict()),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )


def is_gating(result: CheckResult) -> bool:
  """True if `result` fails a gate.

  Args:
    result: The result of one check.

  Returns:
    True if the verdict is FINDING and the check is not in
    `REPORT_ONLY_CHECKS`.
  """
  return (
      result.verdict == Verdict.FINDING
      and result.check not in REPORT_ONLY_CHECKS
  )


def combine_verdicts(verdicts: Sequence[Verdict]) -> Verdict:
  """Combines the verdicts of the parts of one check into one verdict.

  FINDING wins over UNKNOWN, UNKNOWN wins over BOUNDED_PASS, and BOUNDED_PASS
  wins over OUT_OF_SCOPE. An empty sequence is OUT_OF_SCOPE.

  Args:
    verdicts: The verdicts of the parts, for example one per `pallas_call`.

  Returns:
    The combined verdict.
  """
  for verdict in (Verdict.FINDING, Verdict.UNKNOWN, Verdict.BOUNDED_PASS):
    if verdict in verdicts:
      return verdict
  return Verdict.OUT_OF_SCOPE
