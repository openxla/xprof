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

import base64
from collections.abc import Mapping
from collections.abc import Sequence
import html
import json
import os
import pathlib
import re
import shutil
import string
import tempfile

# pylint: disable=g-import-not-at-top
try:
  from tests.ui import sxs_diff_engine
except ModuleNotFoundError as sub_err:
  if not (sub_err.name or "").startswith("tests"):
    raise
  import sxs_diff_engine

_NETWORK_ITEM_HTML = '<li class="network-item network-item-mismatch">{}</li>'

# Environment variable carrying the shared per-session shard directory when
# Playwright SxS tests run across multiple pytest-xdist workers.
SXS_SHARD_DIR_ENV = "XPROF_SXS_SHARDS_DIR"
_SAFE_SHARD_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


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
      waypoint.visual.diff_ratio > sxs_diff_engine.MAX_VISUAL_DIFF_RATIO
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

  # A waypoint that did not come back SAME is one a reviewer has to make a
  # call on, so the rendered pages are always shown. The full visual section
  # carries five base64 PNGs (baseline and candidate twice each, plus the
  # heatmap), which across 46 waypoints was most of a 28 MB report, so it is
  # reserved for waypoints with a measured pixel delta. A waypoint that
  # diverged only on DOM or network gets the two-image side-by-side instead:
  # the reviewer still sees both pages, at a fifth of the payload.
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
    waypoint_diffs: list[sxs_diff_engine.WaypointDiff],
    output_html_path: str,
    template_dir: pathlib.Path | None = None,
    manifest_path: str | None = None,
    is_ab_comparison: bool = True,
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

  Returns:
    The path the report was written to.
  """
  dir_path = template_dir or _get_default_template_dir()
  templates = _TemplateRegistry(dir_path)

  has_unapproved_diffs = any(w.verdict == "CHANGED" for w in waypoint_diffs)
  has_approved_diffs = any(w.verdict == "APPROVED" for w in waypoint_diffs)

  if not waypoint_diffs:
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

  tabs_html = _render_journey_tabs(templates, waypoint_diffs)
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


def _encode_optional_bytes(payload: bytes | None) -> str | None:
  """Encodes optional binary image bytes as ASCII base64, or returns None."""
  if payload is None:
    return None
  return base64.b64encode(payload).decode("ascii")


def _decode_optional_bytes(payload: str | None) -> bytes | None:
  """Decodes optional ASCII base64 back to bytes, or returns None."""
  if payload is None:
    return None
  return base64.b64decode(payload.encode("ascii"))


def _serialize_waypoint_diff(
    diff: sxs_diff_engine.WaypointDiff,
    *,
    preserve_same_images: bool = False,
) -> dict[str, object]:
  """Converts a `WaypointDiff` into a JSON-serializable dictionary."""
  include_images = preserve_same_images or diff.verdict != "SAME"
  include_heatmap = preserve_same_images or (
      diff.verdict != "SAME" and _has_pixel_delta_view(diff)
  )
  return {
      "journey_name": diff.journey_name,
      "waypoint_name": diff.waypoint_name,
      "diff_hash": diff.diff_hash,
      "is_approved": diff.is_approved,
      "approval_rationale": diff.approval_rationale,
      "visual": {
          "diff_ratio": diff.visual.diff_ratio,
          "total_pixels": diff.visual.total_pixels,
          "diff_pixels": diff.visual.diff_pixels,
          "heatmap_png_b64": (
              _encode_optional_bytes(diff.visual.heatmap_png_bytes)
              if include_heatmap
              else None
          ),
          "dimension_mismatch": diff.visual.dimension_mismatch,
          "base_png_b64": (
              _encode_optional_bytes(diff.visual.base_png_bytes)
              if include_images
              else None
          ),
          "candidate_png_b64": (
              _encode_optional_bytes(diff.visual.candidate_png_bytes)
              if include_images
              else None
          ),
          "spatial_digest": diff.visual.spatial_digest,
          "decode_error": diff.visual.decode_error,
          "mask_error": diff.visual.mask_error,
      },
      "dom": {
          "has_changes": diff.dom.has_changes,
          "unified_diff": diff.dom.unified_diff,
          "added_lines": diff.dom.added_lines,
          "deleted_lines": diff.dom.deleted_lines,
          "diff_digest": diff.dom.diff_digest,
      },
      "network": {
          "has_changes": diff.network.has_changes,
          "request_count_a": diff.network.request_count_a,
          "request_count_b": diff.network.request_count_b,
          "status_mismatches": list(diff.network.status_mismatches),
      },
  }


def _as_optional_str(value: object, field_name: str) -> str | None:
  """Validates that `value` is a string or None."""
  if value is None or isinstance(value, str):
    return value
  raise ValueError(f"Expected string or None for {field_name!r} in SxS shard.")


def _as_float(value: object, field_name: str) -> float:
  """Validates that `value` is a numeric float/int (not bool)."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"Expected number for {field_name!r} in SxS shard.")
  return float(value)


def _as_int(value: object, field_name: str) -> int:
  """Validates that `value` is an int (not bool)."""
  if isinstance(value, bool) or not isinstance(value, int):
    raise ValueError(f"Expected int for {field_name!r} in SxS shard.")
  return value


def _deserialize_waypoint_diff(
    record: Mapping[str, object],
) -> sxs_diff_engine.WaypointDiff:
  """Reconstructs a `WaypointDiff` from a serialized shard dictionary."""
  visual_data = record["visual"]
  dom_data = record["dom"]
  network_data = record["network"]
  if (
      not isinstance(visual_data, Mapping)
      or not isinstance(dom_data, Mapping)
      or not isinstance(network_data, Mapping)
  ):
    raise ValueError("Malformed waypoint diff shard record.")
  status_mismatches = network_data.get("status_mismatches", [])
  if not isinstance(status_mismatches, list):
    raise ValueError("Malformed network status_mismatches in shard record.")
  return sxs_diff_engine.WaypointDiff(
      journey_name=str(record["journey_name"]),
      waypoint_name=str(record["waypoint_name"]),
      visual=sxs_diff_engine.VisualDiff(
          diff_ratio=_as_float(visual_data["diff_ratio"], "diff_ratio"),
          total_pixels=_as_int(visual_data["total_pixels"], "total_pixels"),
          diff_pixels=_as_int(visual_data["diff_pixels"], "diff_pixels"),
          heatmap_png_bytes=_decode_optional_bytes(
              _as_optional_str(
                  visual_data.get("heatmap_png_b64"), "heatmap_png_b64"
              )
          ),
          dimension_mismatch=_as_optional_str(
              visual_data.get("dimension_mismatch"), "dimension_mismatch"
          ),
          base_png_bytes=_decode_optional_bytes(
              _as_optional_str(visual_data.get("base_png_b64"), "base_png_b64")
          ),
          candidate_png_bytes=_decode_optional_bytes(
              _as_optional_str(
                  visual_data.get("candidate_png_b64"), "candidate_png_b64"
              )
          ),
          spatial_digest=str(visual_data.get("spatial_digest", "")),
          decode_error=_as_optional_str(
              visual_data.get("decode_error"), "decode_error"
          ),
          mask_error=_as_optional_str(
              visual_data.get("mask_error"), "mask_error"
          ),
      ),
      dom=sxs_diff_engine.DomDiff(
          has_changes=bool(dom_data["has_changes"]),
          unified_diff=str(dom_data["unified_diff"]),
          added_lines=_as_int(dom_data["added_lines"], "added_lines"),
          deleted_lines=_as_int(dom_data["deleted_lines"], "deleted_lines"),
          diff_digest=str(dom_data.get("diff_digest", "")),
      ),
      network=sxs_diff_engine.NetworkDiff(
          has_changes=bool(network_data["has_changes"]),
          request_count_a=_as_int(
              network_data["request_count_a"], "request_count_a"
          ),
          request_count_b=_as_int(
              network_data["request_count_b"], "request_count_b"
          ),
          status_mismatches=[str(item) for item in status_mismatches],
      ),
      diff_hash=str(record["diff_hash"]),
      is_approved=bool(record.get("is_approved", False)),
      approval_rationale=_as_optional_str(
          record.get("approval_rationale"), "approval_rationale"
      ),
  )


def write_waypoint_diffs_shard(
    waypoint_diffs: Sequence[sxs_diff_engine.WaypointDiff],
    shards_dir: str | pathlib.Path,
    worker_id: str,
    *,
    is_ab_comparison: bool = True,
    report_dir: str = "",
    preserve_same_images: bool = False,
) -> str:
  """Persists one worker's evaluated waypoints to a JSON shard atomically.

  Args:
    waypoint_diffs: Waypoints evaluated by this worker.
    shards_dir: Shared directory holding per-worker shard files.
    worker_id: Identifier of the parallel worker (for example, `gw0`).
    is_ab_comparison: Whether baseline and candidate were distinct servers.
    report_dir: Optional report output directory configured on the worker.
    preserve_same_images: When False (default), skips encoding screenshot bytes
      for `SAME` waypoints that are never rendered in the HTML report.

  Returns:
    Path to the written shard file.
  """
  target_dir = pathlib.Path(shards_dir)
  target_dir.mkdir(parents=True, exist_ok=True)
  safe_worker = _SAFE_SHARD_NAME_RE.sub("_", worker_id.strip() or "worker")
  shard_path = target_dir / f"{safe_worker}.json"
  payload = {
      "worker_id": worker_id,
      "is_ab_comparison": is_ab_comparison,
      "report_dir": report_dir,
      "diffs": [
          _serialize_waypoint_diff(
              diff, preserve_same_images=preserve_same_images
          )
          for diff in waypoint_diffs
      ],
  }
  fd, tmp_name = tempfile.mkstemp(
      dir=str(target_dir), prefix=f".{safe_worker}_", suffix=".tmp"
  )
  try:
    with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
      json.dump(payload, tmp_file)
    os.replace(tmp_name, shard_path)
  except Exception:
    try:
      os.unlink(tmp_name)
    except OSError:
      pass
    raise
  return str(shard_path)


def load_waypoint_diff_shards(
    shards_dir: str | pathlib.Path,
    *,
    journey_order: Sequence[str] | None = None,
) -> tuple[list[sxs_diff_engine.WaypointDiff], bool, str] | None:
  """Loads and deterministically orders all worker diff shards in `shards_dir`.

  Args:
    shards_dir: Directory containing `*.json` shard files written by workers.
    journey_order: Optional canonical journey ID sequence used to sort merged
      waypoints independently of parallel worker completion order.

  Returns:
    A tuple of `(waypoint_diffs, is_ab_comparison, report_dir)`, or None when
    `shards_dir` does not exist or contains no shard files.
  """
  target_dir = pathlib.Path(shards_dir)
  if not target_dir.is_dir():
    return None
  shard_files = sorted(target_dir.glob("*.json"))
  if not shard_files:
    return None

  merged: list[sxs_diff_engine.WaypointDiff] = []
  ab_flags: list[bool] = []
  report_dir = ""
  for shard_file in shard_files:
    data = json.loads(shard_file.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
      raise ValueError(f"Malformed SxS shard file: {shard_file}")
    ab_flags.append(bool(data.get("is_ab_comparison", True)))
    if not report_dir and isinstance(data.get("report_dir"), str):
      report_dir = data["report_dir"]
    raw_diffs = data.get("diffs", [])
    if not isinstance(raw_diffs, list):
      raise ValueError(f"Malformed diffs list in SxS shard file: {shard_file}")
    for record in raw_diffs:
      if not isinstance(record, Mapping):
        raise ValueError(f"Malformed diff entry in SxS shard: {shard_file}")
      merged.append(_deserialize_waypoint_diff(record))

  rank_by_journey = (
      {journey_id: idx for idx, journey_id in enumerate(journey_order)}
      if journey_order
      else {}
  )
  fallback_rank = len(rank_by_journey)
  merged.sort(
      key=lambda diff: (
          rank_by_journey.get(diff.journey_name, fallback_rank),
          diff.journey_name,
          diff.waypoint_name,
      )
  )
  is_ab_comparison = all(ab_flags) if ab_flags else True
  return merged, is_ab_comparison, report_dir


def merge_sxs_report_shards(
    shards_dir: str | pathlib.Path,
    output_html_path: str | None = None,
    *,
    template_dir: pathlib.Path | None = None,
    manifest_path: str | None = None,
    journey_order: Sequence[str] | None = None,
    outputs_dir: str | None = None,
    artifact_name: str = "sxs_report.html",
) -> str | None:
  """Merges worker shards in `shards_dir` into one combined HTML report.

  Args:
    shards_dir: Directory containing per-worker shard files.
    output_html_path: Destination path for the merged HTML report. When None,
      uses the `report_dir` recorded by a worker shard or creates a fresh
      temporary directory.
    template_dir: Optional template directory override for tests.
    manifest_path: Optional approved manifest override for tests.
    journey_order: Optional canonical journey ID sequence for deterministic tab
      ordering.
    outputs_dir: Optional Bazel undeclared outputs directory.
    artifact_name: Destination filename inside `outputs_dir` (and default report
      filename when `output_html_path` is None).

  Returns:
    The path to the generated HTML report, or None if no shard files were found.
  """
  loaded = load_waypoint_diff_shards(shards_dir, journey_order=journey_order)
  if loaded is None:
    return None
  merged_diffs, is_ab_comparison, shard_report_dir = loaded
  if output_html_path is None:
    report_dir = shard_report_dir or tempfile.mkdtemp(prefix="xprof_sxs_")
    output_html_path = str(pathlib.Path(report_dir) / artifact_name)
  report_path = generate_sxs_html_report(
      merged_diffs,
      output_html_path,
      template_dir=template_dir,
      manifest_path=manifest_path,
      is_ab_comparison=is_ab_comparison,
  )
  publish_report_artifact(
      report_path,
      outputs_dir,
      artifact_name=artifact_name,
  )
  return report_path
