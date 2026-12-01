"""Compares two `sqnr_head_to_head` JSON results: rates and verdicts.

Use it to check that a change to `sqnr.py` keeps every verdict. Run the
head-to-head at two revisions with `--out_json` (and `--heldout`, to also
compare the held-out corpus), then pass both files:

  sqnr_h2h_compare --old=old.json --new=new.json

The tool prints the rates of both runs, the verdict flips (outcomes whose
`passed` value differs) and the outcomes that keep the verdict but name other
checks. It exits with status 1 if a verdict flips or an outcome is missing in
one run.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import json
from typing import Any

from absl import app
from absl import flags

_OLD = flags.DEFINE_string("old", "", "JSON results of the old run.")
_NEW = flags.DEFINE_string("new", "", "JSON results of the new run.")
_MAX_LISTED = flags.DEFINE_integer(
    "max_listed", 40, "Most flips and check changes to print.", lower_bound=0
)

HELDOUT_KEY = "heldout"

OutcomeKey = tuple[str, int, str, str]


@dataclasses.dataclass(frozen=True)
class Comparison:
  """The difference between two result sets of one corpus.

  Attributes:
    title: Corpus name, for the printout.
    rate_lines: Old and new rates per (gate math, policy), for the printout.
    n_old: Outcomes in the old run.
    n_new: Outcomes in the new run.
    missing: Outcome keys that only one run has.
    flips: Keys whose verdict differs.
    check_changes: Keys with the same verdict but other fired checks.
  """

  title: str
  rate_lines: tuple[str, ...]
  n_old: int
  n_new: int
  missing: tuple[OutcomeKey, ...]
  flips: tuple[OutcomeKey, ...]
  check_changes: tuple[OutcomeKey, ...]

  @property
  def ok(self) -> bool:
    """True when no verdict flips and no outcome is missing."""
    return not self.flips and not self.missing


def _key(outcome: Mapping[str, Any]) -> OutcomeKey:
  return (
      outcome["case"],
      outcome["seed"],
      outcome["gate_math"],
      outcome["policy"],
  )


def compare(
    old: Mapping[str, Any], new: Mapping[str, Any], title: str
) -> Comparison:
  """Compares the rates and outcomes of two result sets of one corpus.

  Args:
    old: Result dict with "rates" and "outcomes", from `results_json`.
    new: Result dict of the other run.
    title: Corpus name.

  Returns:
    The comparison.
  """
  rate_lines = []
  for k in sorted(set(old["rates"]) | set(new["rates"])):
    rate_lines.append(f"{k}: old {old['rates'].get(k)}")
    rate_lines.append(f"{' ' * len(k)}  new {new['rates'].get(k)}")
  om = {_key(o): o for o in old["outcomes"]}
  nm = {_key(o): o for o in new["outcomes"]}
  both = [k for k in om if k in nm]
  flips = [k for k in both if om[k]["passed"] != nm[k]["passed"]]
  check_changes = [
      k
      for k in both
      if om[k]["passed"] == nm[k]["passed"]
      and om[k].get("checks") != nm[k].get("checks")
  ]
  return Comparison(
      title=title,
      rate_lines=tuple(rate_lines),
      n_old=len(om),
      n_new=len(nm),
      missing=tuple(sorted(set(om) ^ set(nm))),
      flips=tuple(flips),
      check_changes=tuple(check_changes),
  )


def compare_files(
    old: Mapping[str, Any], new: Mapping[str, Any]
) -> list[Comparison]:
  """Compares the main corpus, and the held-out corpus if both runs have it.

  Args:
    old: The old JSON results.
    new: The new JSON results.

  Returns:
    The main comparison, then the held-out comparison if any.

  Raises:
    ValueError: If only one of the two runs has held-out results.
  """
  out = [compare(old, new, "main")]
  if (HELDOUT_KEY in old) != (HELDOUT_KEY in new):
    raise ValueError("Only one of the two runs has held-out results.")
  if HELDOUT_KEY in old:
    out.append(compare(old[HELDOUT_KEY], new[HELDOUT_KEY], HELDOUT_KEY))
  return out


def format_comparison(c: Comparison, max_listed: int) -> str:
  """Returns the printout of one comparison."""
  lines = [f"== {c.title}"]
  lines += [f"  {line}" for line in c.rate_lines]
  lines.append(
      f"  outcomes old {c.n_old} new {c.n_new} missing {len(c.missing)}"
  )
  lines.append(
      f"  verdict flips {len(c.flips)}, same verdict but other checks"
      f" {len(c.check_changes)}"
  )
  lines += [f"    FLIP {k}" for k in c.flips[:max_listed]]
  lines += [f"    CHK {k}" for k in c.check_changes[:max_listed]]
  lines += [f"    MISSING {k}" for k in c.missing[:max_listed]]
  return "\n".join(lines)


def _load(path: str) -> dict[str, Any]:
  with open(path) as f:
    return json.load(f)


def main(argv: Sequence[str]) -> int:
  if len(argv) > 1:
    raise app.UsageError(f"Too many positional arguments: {argv[1:]}")
  if not _OLD.value or not _NEW.value:
    raise app.UsageError("--old and --new are required.")
  comparisons = compare_files(_load(_OLD.value), _load(_NEW.value))
  for c in comparisons:
    print(format_comparison(c, _MAX_LISTED.value))
  return 0 if all(c.ok for c in comparisons) else 1


if __name__ == "__main__":
  app.run(main)
