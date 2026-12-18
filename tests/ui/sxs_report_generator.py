# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
"""Generates standalone visual HTML certification reports for A/B diff runs."""

import argparse
import base64
from collections.abc import Sequence
import dataclasses
import hashlib
import html
import json
import os
import pathlib
import re
import shutil
import string
import sys
import tempfile
from typing import Any, Literal, get_args
import uuid

# pylint: disable=g-import-not-at-top
try:
  from tests.ui import sxs_diff_engine
except ModuleNotFoundError as sub_err:
  if not (sub_err.name or "").startswith("tests"):
    raise
  import sxs_diff_engine

_NETWORK_ITEM_HTML = '<li class="network-item network-item-mismatch">{}</li>'
SHARD_DIR_ENV = "XPROF_SXS_SHARD_DIR"
EXPECTED_JOURNEYS_FILENAME = "expected_journeys.json"
_PNG_FIELDS = ("heatmap_png_bytes", "base_png_bytes", "candidate_png_bytes")
_TokenChangeKind = Literal["changed", "added", "removed"]
_TOKEN_CHANGE_KINDS: frozenset[str] = frozenset(get_args(_TokenChangeKind))
_RGB_CHANNEL = r"(?:\d+(?:\.\d+)?|\.\d+)%?"
_ALPHA_VALUE = r"(?:\d+(?:\.\d+)?|\.\d+)%?"
_COLOR_VALUE_RE = re.compile(
    r"^(?:"
    r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})"
    r"|rgba?\(\s*"
    + _RGB_CHANNEL
    + r"(?:\s*,\s*"
    + _RGB_CHANNEL
    + r"\s*,\s*"
    + _RGB_CHANNEL
    + r"(?:\s*,\s*"
    + _ALPHA_VALUE
    + r")?|\s+"
    + _RGB_CHANNEL
    + r"\s+"
    + _RGB_CHANNEL
    + r"(?:\s*/\s*"
    + _ALPHA_VALUE
    + r")?)\s*\)"
    r")$"
)


def _get_default_template_dir() -> pathlib.Path:
  """Resolves template directory across local and test environments."""
  local_dir = pathlib.Path(__file__).resolve().parent / "templates"
  if (local_dir / "sxs_report_template.html").is_file():
    return local_dir

  base = pathlib.Path(os.environ.get("TEST_SRCDIR", "")) / os.environ.get(
      "TEST_WORKSPACE", ""
  )
  for rel in ("third_party/xprof/tests/ui/templates", "tests/ui/templates"):
    runfiles_dir = base / rel
    if (runfiles_dir / "sxs_report_template.html").is_file():
      return runfiles_dir

  return local_dir


class _TemplateRegistry:
  """Loads and caches template files for HTML report generation."""

  def __init__(self, template_dir: pathlib.Path):
    self._dir = template_dir
    self._cache: dict[str, str] = {}

  def get(self, filename: str) -> str:
    """Retrieves raw content of a template file."""
    if filename not in self._cache:
      path = self._dir / filename
      with open(path, "r", encoding="utf-8") as f:
        self._cache[filename] = f.read()
    return self._cache[filename]

  def get_section(self, filename: str) -> str:
    """Retrieves a section template, or a placeholder if it cannot be read.

    Report generation runs after the verdict has been decided and printed. An
    unreadable section template used to raise out of here and take the whole
    report with it, so a run that had already failed lost the evidence for why.
    Losing one section is recoverable; losing the report is not.

    Args:
      filename: Template file name relative to the template directory.

    Returns:
      The template text, or a self-describing placeholder in its place.
    """
    try:
      return self.get(filename)
    except OSError as err:
      escaped_err = html.escape(str(err)).replace("$", "$$")
      return (
          '<div class="diff-section">Section unavailable'
          f" ({escaped_err})</div>"
      )


def _render_dom_diff(
    templates: _TemplateRegistry, dom: sxs_diff_engine.DomDiff
) -> str:
  """Renders a formatted DOM diff section using template."""
  diff_lines: list[str] = []
  for line in dom.unified_diff.splitlines():
    escaped_line = html.escape(line)
    if line.startswith("+") and not line.startswith("+++"):
      diff_lines.append(f'<span class="diff-added">{escaped_line}</span>')
    elif line.startswith("-") and not line.startswith("---"):
      diff_lines.append(f'<span class="diff-deleted">{escaped_line}</span>')
    else:
      diff_lines.append(f'<span class="diff-context">{escaped_line}</span>')

  tmpl = string.Template(templates.get_section("dom_diff_section.html"))
  return tmpl.safe_substitute(
      added_lines=str(dom.added_lines),
      deleted_lines=str(dom.deleted_lines),
      diff_html="\n".join(diff_lines),
  )


def _data_uri_payload(png_bytes: bytes | None) -> str:
  """Encodes PNG bytes for an inline data: URI, or "" when there are none."""
  return base64.b64encode(png_bytes).decode("ascii") if png_bytes else ""


def _render_img_or_fallback(
    png_bytes: bytes | None, alt: str, img_id: str = ""
) -> str:
  """Renders an inline PNG <img> or a visible fallback box when unavailable."""
  payload = _data_uri_payload(png_bytes)
  escaped_alt = html.escape(alt)
  if not payload:
    return (
        f'<div class="img-fallback">{escaped_alt} unavailable'
        " (missing or corrupt image payload)</div>"
    )
  id_attr = f' id="{html.escape(img_id)}"' if img_id else ""
  return (
      f'<img{id_attr} src="data:image/png;base64,{payload}"'
      f' alt="{escaped_alt}"/>'
  )


def _has_pixel_delta_view(waypoint: sxs_diff_engine.WaypointDiff) -> bool:
  """Returns whether `waypoint` renders the full 3-mode visual delta section."""
  return (
      waypoint.visual.exceeds_pixel_budget
      or bool(waypoint.visual.dimension_mismatch)
      or bool(waypoint.visual.decode_error)
      or bool(waypoint.visual.mask_error)
  )


def _render_visual_diff(
    templates: _TemplateRegistry,
    visual: sxs_diff_engine.VisualDiff,
    card_id: str,
) -> str:
  """Renders the side-by-side, swipe slider, and heatmap views of a waypoint."""
  if visual.decode_error:
    visual_title = "Visual Divergence (Corrupt Image Payload)"
  elif visual.mask_error:
    visual_title = f"Visual Divergence ({visual.mask_error})"
  elif visual.diff_pixels == 0 and visual.dimension_mismatch:
    visual_title = "Visual Divergence (Page Size Changed)"
  else:
    visual_title = f"Visual Divergence ({visual.diff_pixels} Pixels Changed)"
  tmpl = string.Template(templates.get_section("visual_diff_section.html"))
  return tmpl.safe_substitute(
      visual_title=html.escape(visual_title),
      base_img_html=_render_img_or_fallback(
          visual.base_png_bytes, "Baseline Golden"
      ),
      cand_img_html=_render_img_or_fallback(
          visual.candidate_png_bytes, "Candidate Run"
      ),
      slider_base_img_html=_render_img_or_fallback(
          visual.base_png_bytes,
          "Baseline Golden",
          img_id=f"slider-base-img-{card_id}",
      ),
      slider_cand_img_html=_render_img_or_fallback(
          visual.candidate_png_bytes,
          "Candidate Run",
          img_id=f"slider-cand-img-{card_id}",
      ),
      heatmap_img_html=_render_img_or_fallback(
          visual.heatmap_png_bytes, "Diff Heatmap"
      ),
      card_id=card_id,
  )


def _format_token_value(value: str | None) -> str:
  """Formats a CSS token value with a color swatch, or an em-dash when unset."""
  if value is None:
    return '<span class="meta-info">&mdash;</span>'
  escaped = html.escape(value)
  swatch = ""
  if _COLOR_VALUE_RE.match(value):
    swatch = (
        f'<span class="token-swatch"'
        f' style="background-color: {escaped};"></span>'
    )
  return f"{swatch}<code>{escaped}</code>"


def _render_token_row(
    key: str,
    kind: _TokenChangeKind,
    baseline: str | None,
    candidate: str | None,
) -> str:
  """Renders a single baseline-to-candidate table row for a GM3 style token."""
  if kind not in _TOKEN_CHANGE_KINDS:
    raise ValueError(f"Unsupported style token kind: {kind!r}")
  return (
      "        <tr>"
      f"<td><code>{html.escape(key)}</code></td>"
      f'<td><span class="token-badge token-badge-{kind}">'
      f"{kind.capitalize()}</span></td>"
      f"<td>{_format_token_value(baseline)}</td>"
      f"<td>{_format_token_value(candidate)}</td>"
      "</tr>"
  )


def _render_style_token_diff(
    templates: _TemplateRegistry,
    style_tokens: sxs_diff_engine.StyleTokenDiff,
) -> str:
  """Renders a compact baseline-to-candidate table of changed GM3 tokens."""
  rows: list[str] = []
  for key in sorted(style_tokens.changed):
    base_val, cand_val = style_tokens.changed[key]
    rows.append(_render_token_row(key, "changed", base_val, cand_val))
  for key in sorted(style_tokens.added):
    rows.append(_render_token_row(key, "added", None, style_tokens.added[key]))
  for key in sorted(style_tokens.removed):
    rows.append(
        _render_token_row(key, "removed", style_tokens.removed[key], None)
    )

  tmpl = string.Template(
      templates.get_section("style_token_diff_section.html")
  )
  return tmpl.safe_substitute(
      summary=html.escape(style_tokens.summary),
      token_rows="\n".join(rows),
  )


def _render_screenshot_context(
    templates: _TemplateRegistry,
    waypoint: sxs_diff_engine.WaypointDiff,
    card_id: str,
) -> str:
  """Renders the baseline and candidate pages without the pixel-delta views."""
  reasons = []
  if waypoint.dom.has_changes:
    reasons.append("DOM changed")
  if waypoint.network.has_changes:
    reasons.append("network changed")
  if waypoint.style_tokens.has_changes:
    reasons.append("style tokens changed")
  reasons.append("pixels within noise budget")

  tmpl = string.Template(
      templates.get_section("screenshot_context_section.html")
  )
  return tmpl.safe_substitute(
      base_img_html=_render_img_or_fallback(
          waypoint.visual.base_png_bytes, "Baseline Golden"
      ),
      cand_img_html=_render_img_or_fallback(
          waypoint.visual.candidate_png_bytes, "Candidate Run"
      ),
      context_reason=html.escape("; ".join(reasons)),
      card_id=card_id,
  )


def _render_journey_tabs(
    templates: _TemplateRegistry,
    waypoint_diffs: list[sxs_diff_engine.WaypointDiff],
) -> str:
  """Renders the navigation tab strip listing every evaluated waypoint."""
  tmpl = string.Template(templates.get_section("journey_tab.html"))
  tabs = []
  for index, diff in enumerate(waypoint_diffs):
    if diff.verdict == "SAME":
      status_class = "tab-status-pass"
    elif diff.verdict == "APPROVED":
      status_class = "tab-status-approved"
    else:
      status_class = "tab-status-diff"
    tab_title = (
        f"{html.escape(diff.journey_name)}:"
        f" {html.escape(diff.waypoint_name)}"
        + ("" if diff.verdict == "SAME" else f" ({diff.verdict})")
    )
    tabs.append(
        tmpl.safe_substitute(
            active_class=" active" if index == 0 else "",
            index=str(index),
            status_class=status_class,
            tab_title=tab_title,
        )
    )
  return "\n".join(tabs)


def _render_waypoint_card(
    templates: _TemplateRegistry,
    waypoint: sxs_diff_engine.WaypointDiff,
    card_index: int,
) -> str:
  """Renders a single waypoint comparison card."""
  card_id = f"wp_{card_index}"

  if waypoint.verdict == "SAME":
    status_html = '<span class="status-pass">PASS (Identical)</span>'
  elif waypoint.verdict == "APPROVED":
    rationale = html.escape(waypoint.approval_rationale or "Approved")
    status_html = f'<span class="status-approved">APPROVED ({rationale})</span>'
  else:
    status_html = '<span class="status-diff">DIFF DETECTED</span>'

  sections: list[str] = []

  if waypoint.dom.unified_diff:
    sections.append(_render_dom_diff(templates, waypoint.dom))

  if waypoint.style_tokens.has_changes:
    sections.append(
        _render_style_token_diff(templates, waypoint.style_tokens)
    )

  # A waypoint that did not come back SAME is one a reviewer has to make a
  # call on, so the rendered pages are always shown. The full visual section
  # carries five base64 PNGs (baseline and candidate twice each, plus the
  # heatmap), which across 46 waypoints was most of a 28 MB report, so it is
  # reserved for waypoints with a measured pixel delta. A waypoint that
  # diverged only on DOM, network, or style tokens gets the two-image
  # side-by-side instead: the reviewer still sees both pages, at a fifth of the
  # payload.
  if waypoint.verdict != "SAME":
    if _has_pixel_delta_view(waypoint):
      sections.append(_render_visual_diff(templates, waypoint.visual, card_id))
    else:
      sections.append(
          _render_screenshot_context(templates, waypoint, card_id)
      )

  if waypoint.visual.dimension_mismatch:
    mismatch_tmpl = string.Template(
        templates.get_section("dimension_mismatch_section.html")
    )
    sections.append(
        mismatch_tmpl.safe_substitute(
            mismatch_text=html.escape(waypoint.visual.dimension_mismatch)
        )
    )

  if waypoint.network.status_mismatches:
    net_tmpl = string.Template(
        templates.get_section("network_diff_section.html")
    )
    sections.append(
        net_tmpl.safe_substitute(
            network_items="\n".join(
                _NETWORK_ITEM_HTML.format(html.escape(mismatch))
                for mismatch in waypoint.network.status_mismatches
            )
        )
    )

  card_tmpl = string.Template(templates.get_section("waypoint_card.html"))
  return card_tmpl.safe_substitute(
      journey_name=html.escape(waypoint.journey_name),
      waypoint_name=html.escape(waypoint.waypoint_name),
      status_html=status_html,
      sections_html=("\n" + "\n".join(sections)) if sections else "",
  )


def _script_json(value: object) -> str:
  """Serializes value as JSON that is safe to inline in a <script> block."""
  return (
      json.dumps(value, indent=4)
      .replace("<", "\\u003c")
      .replace(">", "\\u003e")
      .replace("&", "\\u0026")
  )


def generate_sxs_html_report(
    waypoint_diffs: Sequence[sxs_diff_engine.WaypointDiff],
    output_html_path: str,
    template_dir: pathlib.Path | None = None,
    manifest_path: str | None = None,
    is_ab_comparison: bool = True,
    missing_journeys: Sequence[str] = (),
) -> str:
  """Renders and writes standalone HTML diff report.

  Args:
    waypoint_diffs: Evaluated waypoints to render.
    output_html_path: Destination path for the generated HTML.
    template_dir: Template directory override, for tests.
    manifest_path: Approved manifest the report builds on. Defaults to the one
      the gate reads.
    is_ab_comparison: Whether baseline and candidate are distinct builds. When
      False (single-server reproducibility mode), the manifest approval portal
      is omitted because drift on a single build cannot be approved via
      manifest.
    missing_journeys: Journey IDs expected from test collection that did not
      produce a shard (e.g. due to a worker crash). When non-empty, forces a
      red INCOMPLETE verdict.

  Returns:
    The path the report was written to.
  """
  dir_path = template_dir or _get_default_template_dir()
  templates = _TemplateRegistry(dir_path)

  has_unapproved_diffs = any(w.verdict == "CHANGED" for w in waypoint_diffs)
  has_approved_diffs = any(w.verdict == "APPROVED" for w in waypoint_diffs)

  if missing_journeys:
    badge_class = "badge-fail"
    badge_text = "INCOMPLETE"
    missing_summary = ", ".join(html.escape(j) for j in missing_journeys)
    summary_text = (
        f"INCOMPLETE: missing {len(missing_journeys)} journey shard(s)"
        f" ({missing_summary}); {len(waypoint_diffs)} Waypoints Evaluated"
    )
  elif not waypoint_diffs:
    badge_class = "badge-fail"
    badge_text = "NO WAYPOINTS EVALUATED"
    summary_text = "0 Waypoints Evaluated (Check fixture/logdir configuration)"
  elif has_unapproved_diffs:
    badge_class = "badge-fail"
    badge_text = "DIFF DETECTED"
    role_note = (
        "Author Action Required"
        if is_ab_comparison
        else "Single-Server Reproducibility Drift"
    )
    summary_text = f"{len(waypoint_diffs)} Waypoints Evaluated ({role_note})"
  elif has_approved_diffs:
    badge_class = "badge-approved"
    badge_text = "AUTHOR APPROVED — PENDING REVIEW"
    summary_text = (
        f"{len(waypoint_diffs)} Waypoints Evaluated"
        " (Author Approved in Manifest — Code Reviewer: Inspect APPROVED Tabs"
        " Below)"
    )
  else:
    badge_class = "badge-pass"
    badge_text = "ALL WAYPOINTS IDENTICAL"
    summary_text = "100% Identical to Baseline"

  tabs_html = _render_journey_tabs(templates, list(waypoint_diffs))
  cards_html = "\n".join(
      _render_waypoint_card(templates, w, card_index=idx)
      for idx, w in enumerate(waypoint_diffs)
  )
  unapproved_list: list[dict[str, str]] = []
  approved_diffs: dict[str, dict[str, str]] = {}
  if has_unapproved_diffs and is_ab_comparison:
    approval_portal_html = templates.get_section("approval_portal.html")
    unapproved_list = [
        {
            "key": f"{w.journey_name}:{w.waypoint_name}",
            "diff_hash": w.diff_hash,
        }
        for w in waypoint_diffs
        if w.verdict == "CHANGED"
    ]
    approved_diffs = sxs_diff_engine.SxsDiffEngine(
        manifest_path
    ).approved_manifest
  elif has_approved_diffs and is_ab_comparison:
    approval_portal_html = templates.get_section("reviewer_guidance.html")
  else:
    approval_portal_html = ""

  styles = templates.get("report_styles.css")
  report_url = os.environ.get("XPROF_SXS_REPORT_URL", "")

  main_tmpl = string.Template(templates.get("sxs_report_template.html"))
  full_html = main_tmpl.safe_substitute(
      styles=styles,
      summary_text=summary_text,
      badge_class=badge_class,
      badge_text=badge_text,
      tabs_html=tabs_html,
      cards_html=cards_html,
      approval_portal_html=approval_portal_html,
      unapproved_json=_script_json(unapproved_list),
      approved_json=_script_json(approved_diffs),
      report_url_json=_script_json(report_url),
  )

  os.makedirs(os.path.dirname(os.path.abspath(output_html_path)), exist_ok=True)
  with open(output_html_path, "w", encoding="utf-8") as f:
    f.write(full_html)

  return output_html_path


def publish_report_artifact(
    report_path: str,
    outputs_dir: str | None,
    artifact_name: str = "sxs_report.html",
) -> str | None:
  """Copies a generated report into the Bazel undeclared outputs directory.

  The test runner packages everything under TEST_UNDECLARED_OUTPUTS_DIR into
  outputs.zip, allowing reviewers to inspect report artifacts without a local
  checkout.

  Args:
    report_path: Path to the generated HTML report.
    outputs_dir: Value of TEST_UNDECLARED_OUTPUTS_DIR, or None when the caller
      is not running under the Bazel test runner.
    artifact_name: Destination filename inside outputs_dir.

  Returns:
    The destination path, or None when no outputs directory is available.
  """
  if not outputs_dir or not os.path.isdir(outputs_dir):
    return None
  destination = os.path.join(outputs_dir, artifact_name)
  if os.path.abspath(report_path) != os.path.abspath(destination):
    shutil.copyfile(report_path, destination)
  return destination


def _atomic_write_json(path: pathlib.Path, payload: object) -> pathlib.Path:
  """Atomically serializes `payload` as UTF-8 JSON to `path`."""
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path: pathlib.Path | None = None
  try:
    with tempfile.NamedTemporaryFile(
        "w",
        dir=path.parent,
        prefix=f".{path.name}.tmp.",
        delete=False,
        encoding="utf-8",
    ) as tmp_file:
      tmp_path = pathlib.Path(tmp_file.name)
      json.dump(payload, tmp_file)
    os.replace(tmp_path, path)
  finally:
    if tmp_path is not None and tmp_path.exists():
      try:
        tmp_path.unlink()
      except OSError:
        # Best-effort cleanup of orphaned temp file on failure.
        pass
  return path


def _shard_path(shard_dir: pathlib.Path, journey_id: str) -> pathlib.Path:
  """Returns a collision-free shard filename for `journey_id`."""
  safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", journey_id)[:80]
  digest = hashlib.sha256(journey_id.encode("utf-8")).hexdigest()[:8]
  return shard_dir / f"shard_{safe_id}_{digest}.json"


def _waypoint_to_dict(diff: sxs_diff_engine.WaypointDiff) -> dict[str, Any]:
  """Serializes a WaypointDiff, omitting PNG bytes only on SAME waypoints."""
  raw = dataclasses.asdict(diff)
  visual = raw["visual"]
  drop_images = diff.verdict == "SAME"
  for field_name in _PNG_FIELDS:
    value = visual[field_name]
    if drop_images or value is None:
      visual[field_name] = None
    else:
      visual[field_name] = base64.b64encode(value).decode("ascii")
  return raw


def _waypoint_from_dict(raw: dict[str, Any]) -> sxs_diff_engine.WaypointDiff:
  """Reconstructs a WaypointDiff from a serialized shard record."""
  visual_raw = dict(raw["visual"])
  for field_name in _PNG_FIELDS:
    encoded = visual_raw.get(field_name)
    if encoded is None:
      visual_raw[field_name] = None
    elif isinstance(encoded, str):
      visual_raw[field_name] = base64.b64decode(encoded, validate=True)
    else:
      raise TypeError(f"Expected base64 string or None for {field_name}")
  style_tokens_raw = raw.get("style_tokens")
  if style_tokens_raw is None:
    style_tokens = sxs_diff_engine.StyleTokenDiff()
  else:
    if not isinstance(style_tokens_raw, dict):
      raise TypeError("Expected dict or None for style_tokens")
    changed_raw = style_tokens_raw.get("changed", {})
    added_raw = style_tokens_raw.get("added", {})
    removed_raw = style_tokens_raw.get("removed", {})
    if not (
        isinstance(changed_raw, dict)
        and isinstance(added_raw, dict)
        and isinstance(removed_raw, dict)
    ):
      raise TypeError("Expected dict for style_tokens changed/added/removed")
    changed: dict[str, tuple[str, str]] = {}
    for key, pair in changed_raw.items():
      if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(f"Expected 2-tuple for style token change {key!r}")
      changed[str(key)] = (str(pair[0]), str(pair[1]))
    style_tokens = sxs_diff_engine.StyleTokenDiff(
        has_changes=bool(style_tokens_raw.get("has_changes", False)),
        added={str(k): str(v) for k, v in added_raw.items()},
        removed={str(k): str(v) for k, v in removed_raw.items()},
        changed=changed,
        diff_digest=str(style_tokens_raw.get("diff_digest", "")),
    )
  return sxs_diff_engine.WaypointDiff(
      journey_name=raw["journey_name"],
      waypoint_name=raw["waypoint_name"],
      visual=sxs_diff_engine.VisualDiff(**visual_raw),
      dom=sxs_diff_engine.DomDiff(**raw["dom"]),
      network=sxs_diff_engine.NetworkDiff(**raw["network"]),
      diff_hash=raw["diff_hash"],
      is_approved=raw.get("is_approved", False),
      approval_rationale=raw.get("approval_rationale"),
      style_tokens=style_tokens,
  )


def _read_expected_run_id(root: pathlib.Path) -> str | None:
  """Reads the active `run_id` nonce from `expected_journeys.json` if set."""
  try:
    payload = json.loads(
        (root / EXPECTED_JOURNEYS_FILENAME).read_text(encoding="utf-8")
    )
  except (OSError, json.JSONDecodeError):
    return None
  if isinstance(payload, dict) and isinstance(payload.get("run_id"), str):
    return payload["run_id"] or None
  return None


def write_expected_journeys(
    shard_dir: str | pathlib.Path,
    journey_ids: Sequence[str],
    *,
    run_id: str | None = None,
) -> pathlib.Path:
  """Records expected journeys in `shard_dir`, clearing any stale shards."""
  root = pathlib.Path(shard_dir)
  root.mkdir(parents=True, exist_ok=True)
  for stale_shard in root.glob("shard_*.json"):
    try:
      stale_shard.unlink()
    except FileNotFoundError:
      pass
  return _atomic_write_json(
      root / EXPECTED_JOURNEYS_FILENAME,
      {
          "run_id": run_id or uuid.uuid4().hex,
          "expected_journeys": list(journey_ids),
      },
  )


def write_journey_shard(
    shard_dir: str | pathlib.Path,
    journey_id: str,
    waypoint_diffs: Sequence[sxs_diff_engine.WaypointDiff],
    *,
    is_ab_comparison: bool = True,
    status: str = "completed",
    skip_reason: str = "",
    run_id: str | None = None,
) -> pathlib.Path:
  """Atomically persists one journey's diff results (or skip marker) as JSON."""
  root = pathlib.Path(shard_dir)
  effective_run_id = (
      run_id if run_id is not None else _read_expected_run_id(root)
  )
  payload: dict[str, Any] = {
      "journey_id": journey_id,
      "status": status,
      "skip_reason": skip_reason,
      "is_ab_comparison": is_ab_comparison,
      "waypoints": [_waypoint_to_dict(diff) for diff in waypoint_diffs],
  }
  if effective_run_id:
    payload["run_id"] = effective_run_id
  return _atomic_write_json(_shard_path(root, journey_id), payload)


def _load_expected_journeys(
    root: pathlib.Path,
) -> tuple[list[str], str | None, list[str]]:
  """Loads expected journey IDs and run nonce from `expected_journeys.json`."""
  expected_path = root / EXPECTED_JOURNEYS_FILENAME
  errors: list[str] = []
  try:
    expected_payload = json.loads(expected_path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError):
    return [], None, ["<expected_journeys.json missing>"]
  if not isinstance(expected_payload, dict):
    return [], None, ["<expected_journeys.json missing>"]

  raw_run_id = expected_payload.get("run_id")
  expected_run_id = (
      raw_run_id if isinstance(raw_run_id, str) and raw_run_id else None
  )
  raw_expected = expected_payload.get("expected_journeys", [])
  if not isinstance(raw_expected, list) or not raw_expected:
    return [], expected_run_id, ["<no expected journeys recorded>"]

  all_ids = [str(jid) for jid in raw_expected]
  seen: set[str] = set()
  flagged_dups: set[str] = set()
  for jid in all_ids:
    if jid in seen and jid not in flagged_dups:
      errors.append(f"{jid} (duplicate journey id)")
      flagged_dups.add(jid)
    seen.add(jid)
  return list(dict.fromkeys(all_ids)), expected_run_id, errors


def _load_shards_by_journey(
    root: pathlib.Path,
    *,
    expected_run_id: str | None,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
  """Loads shard files matching `expected_run_id`, flagging colliding IDs."""
  shards_by_journey: dict[str, dict[str, Any]] = {}
  duplicate_shard_ids: set[str] = set()
  if not root.is_dir():
    return shards_by_journey, duplicate_shard_ids
  for shard_file in sorted(root.glob("shard_*.json")):
    try:
      shard_data = json.loads(shard_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
      continue
    if not isinstance(shard_data, dict):
      continue
    journey_id = shard_data.get("journey_id")
    if not isinstance(journey_id, str):
      continue
    if (
        expected_run_id is not None
        and shard_data.get("run_id") != expected_run_id
    ):
      continue
    if journey_id in shards_by_journey:
      duplicate_shard_ids.add(journey_id)
      continue
    shards_by_journey[journey_id] = shard_data
  return shards_by_journey, duplicate_shard_ids


def _merge_journey_shard(
    journey_id: str,
    shard: dict[str, Any] | None,
) -> tuple[list[sxs_diff_engine.WaypointDiff], bool | None, str | None]:
  """Validates and deserializes one journey shard."""
  if shard is None:
    return [], None, journey_id
  is_ab = bool(shard.get("is_ab_comparison", True))
  if shard.get("status") == "skipped":
    return [], is_ab, None
  raw_waypoints = shard.get("waypoints")
  if not isinstance(raw_waypoints, list):
    return [], is_ab, f"{journey_id} (corrupt shard)"
  if not raw_waypoints:
    return [], is_ab, f"{journey_id} (empty shard)"
  journey_diffs: list[sxs_diff_engine.WaypointDiff] = []
  for wp_raw in raw_waypoints:
    try:
      journey_diffs.append(_waypoint_from_dict(wp_raw))
    except (KeyError, TypeError, ValueError):
      return [], is_ab, f"{journey_id} (corrupt shard)"
  return journey_diffs, is_ab, None


def merge_sxs_shards(
    shard_dir: str | pathlib.Path,
    output_html_path: str,
    *,
    template_dir: pathlib.Path | None = None,
    manifest_path: str | None = None,
) -> tuple[str, list[str]]:
  """Merges per-journey JSON shards into one canonically ordered HTML report.

  Fails closed whenever `expected_journeys.json` is missing or empty, any
  expected journey has a missing, stale, corrupt, empty, or duplicate shard, or
  zero waypoints were evaluated across all expected journeys.

  Args:
    shard_dir: Directory holding `expected_journeys.json` and `shard_*.json`.
    output_html_path: Destination path for the merged HTML report.
    template_dir: Optional HTML template directory override.
    manifest_path: Optional approved manifest override.

  Returns:
    Tuple of `(report_path, failure_reasons)` where `failure_reasons` lists any
    missing, corrupt, duplicate, or 0-waypoint errors.
  """
  root = pathlib.Path(shard_dir)
  expected_journeys, expected_run_id, failure_reasons = _load_expected_journeys(
      root
  )
  shards_by_journey, duplicate_shard_ids = _load_shards_by_journey(
      root, expected_run_id=expected_run_id
  )

  merged_diffs: list[sxs_diff_engine.WaypointDiff] = []
  ab_flags: list[bool] = []
  for journey_id in expected_journeys:
    if journey_id in duplicate_shard_ids:
      failure_reasons.append(f"{journey_id} (duplicate shard)")
      continue
    journey_diffs, is_ab, error = _merge_journey_shard(
        journey_id, shards_by_journey.get(journey_id)
    )
    if is_ab is not None:
      ab_flags.append(is_ab)
    if error is not None:
      failure_reasons.append(error)
    else:
      merged_diffs.extend(journey_diffs)

  is_ab_comparison = any(ab_flags) if ab_flags else bool(
      os.environ.get("XPROF_BASELINE_SERVER_URL", "").strip()
  )
  report_path = generate_sxs_html_report(
      merged_diffs,
      output_html_path,
      template_dir=template_dir,
      manifest_path=manifest_path,
      is_ab_comparison=is_ab_comparison,
      missing_journeys=failure_reasons,
  )
  publish_report_artifact(
      report_path,
      os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR"),
      artifact_name=os.path.basename(output_html_path),
  )
  if not failure_reasons and not merged_diffs:
    failure_reasons.append(
        "<0 waypoints evaluated (all expected journeys skipped)>"
    )
  return report_path, failure_reasons


def main(argv: list[str] | None = None) -> int:
  """CLI entry point for merging parallel SxS diff shards into an HTML report."""
  parser = argparse.ArgumentParser(
      description="Merge per-journey SxS diff shards into one HTML report."
  )
  parser.add_argument(
      "--merge-shards",
      required=True,
      help="Directory containing expected_journeys.json and shard_*.json.",
  )
  parser.add_argument(
      "--output",
      required=True,
      help="Destination path for the merged HTML report.",
  )
  parser.add_argument(
      "--manifest",
      default=None,
      help="Optional path to approved_manifest.json.",
  )
  args = parser.parse_args(argv)
  report_path, failure_reasons = merge_sxs_shards(
      args.merge_shards,
      args.output,
      manifest_path=args.manifest,
  )
  print(f"Merged SxS report: {report_path}")
  if failure_reasons:
    print(
        "ERROR: SxS shard merge failed: " + ", ".join(failure_reasons),
        file=sys.stderr,
    )
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main())
