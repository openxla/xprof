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
"""Multi-modal Side-by-Side (SxS) diff engine for A/B testing."""

import argparse
import collections
from collections.abc import Callable, Mapping
import dataclasses
import datetime
import difflib
import functools
import hashlib
import io
import json
import logging
import math
import os
import pathlib
import re
import struct
import sys
import tempfile
from typing import Any
import urllib.parse
import zlib

from PIL import Image
from PIL import ImageChops
from PIL import ImageDraw

# Minimum 8-bit per-channel delta treated as a real divergence. Sub-pixel font
# hinting and GPU antialiasing routinely shift channels by a few levels between
# otherwise identical renders, so smaller deltas are noise rather than signal.
_MIN_CHANNEL_DELTA = 10

# Dual visual diff budget: a waypoint is called changed when differing pixels
# exceed either the relative share of the canvas OR the absolute pixel count.
# Requiring a byte-identical bitmap makes verdicts depend on minor GPU/font
# rasterisation jitter, while a ratio-only cap (0.1% on 1280x900 = 1,152 px)
# lets localized styling regressions (e.g. a 1px <mat-chip> border shift) slip
# past silently. Capping both ratio and absolute pixels catches small localized
# regressions while tolerating sparse anti-aliasing noise.
_MAX_VISUAL_DIFF_RATIO = 0.001
MAX_VISUAL_DIFF_RATIO = _MAX_VISUAL_DIFF_RATIO
_MAX_VISUAL_DIFF_PIXELS = 50
MAX_VISUAL_DIFF_PIXELS = _MAX_VISUAL_DIFF_PIXELS
_IMAGE_DECODE_ERRORS = (
    OSError,
    ValueError,
    SyntaxError,
    EOFError,
    LookupError,
    OverflowError,
    struct.error,
    zlib.error,
    Image.DecompressionBombError,
)
GVIS_ID_RE = re.compile(r"\b(google-visualization-errors(?:-all)?-)[0-9]+\b")
MAT_TWO_COUNTER_ID_RE = re.compile(
    r"\b((?:mat-(?:mdc-)?tab-(?:label|content)|mat-tab-group|cdk-stepper)-)"
    r"[0-9]+(-(?:(?:label|content)-)?[0-9]+)\b"
)
MAT_SINGLE_COUNTER_ID_RE = re.compile(
    r"\b((?:mat|cdk)-[a-z0-9-]+?)(?:-[0-9]+)+\b"
)
GENERATED_ID_ATTRS: tuple[str, ...] = (
    "id",
    "for",
    "name",
    "aria-labelledby",
    "aria-controls",
    "aria-owns",
    "aria-describedby",
    "aria-activedescendant",
)
_GENERATED_ID_ATTR_RE = re.compile(
    r"(?<![\w:-])("
    + "|".join(GENERATED_ID_ATTRS)
    + r""")\s*=\s*("[^"]*"|'[^']*')""",
    re.IGNORECASE,
)
_DIV_TAG_RE = re.compile(
    r"""</?div\b((?:[^>'\"]|'[^']*'|\"[^\"]*\")*)>""", re.IGNORECASE
)
_HTML_ATTR_TOKEN_RE = re.compile(
    r"""([^\s=/>"']+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>"'/]+)))?"""
)
_STYLE_ATTR_RE = re.compile(
    r"""\s*(?<![\w:-])style\s*=\s*(?:"[^"]*"|'[^']*')""", re.IGNORECASE
)
_DISPLAY_NONE_STYLE_RE = re.compile(
    r"(?:^|;)\s*display\s*:\s*none\b", re.IGNORECASE
)
_POSITION_ABSOLUTE_STYLE_RE = re.compile(
    r"(?:^|;)\s*position\s*:\s*absolute\b", re.IGNORECASE
)
_HIDDEN_PANE_STYLE_RE = re.compile(
    r"(?:^|;)\s*(?:visibility\s*:\s*hidden\b|"
    r"opacity\s*:\s*0(?:\.0+)?\s*(?:!important\s*)?(?:;|$))",
    re.IGNORECASE,
)
_HAS_OVERLAY_PANE_RE = re.compile(
    r"(?<![\w:-])class\s*=\s*(?:"
    r'"(?:[^"]*\s)?cdk-overlay-pane(?:\s[^"]*)?"|'
    r"'(?:[^']*\s)?cdk-overlay-pane(?:\s[^']*)?'|"
    r"cdk-overlay-pane(?=\s|/|>|$))",
    re.IGNORECASE,
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_UNWANTED_DIV_CLASSES: frozenset[str] = frozenset({
    "cdk-live-announcer-element",
    "cdk-describedby-message-container",
    "cdk-overlay-backdrop",
    "cdk-focus-trap-anchor",
    "mat-ripple-element",
    "mat-mdc-tooltip-panel",
    "mat-tooltip-panel",
    "google-visualization-tooltip",
})
_OVERLAY_WRAPPER_CLASSES: frozenset[str] = frozenset({
    "cdk-global-overlay-wrapper",
    "cdk-overlay-connected-position-bounding-box",
})
_OVERLAY_STYLE_STRIP_CLASSES: frozenset[str] = (
    _OVERLAY_WRAPPER_CLASSES | frozenset({"cdk-overlay-pane"})
)
_OVERLAY_FOCUS_CLASSES: frozenset[str] = frozenset({
    "cdk-focused",
    "cdk-program-focused",
    "cdk-mouse-focused",
    "cdk-keyboard-focused",
    "cdk-touch-focused",
})


def normalize_generated_attr_ids(value: str) -> str:
  """Normalizes page-global counters in Material/CDK and Google Charts IDs."""
  norm = GVIS_ID_RE.sub(r"\1N", value)
  norm = MAT_TWO_COUNTER_ID_RE.sub(r"\1N\2", norm)
  return MAT_SINGLE_COUNTER_ID_RE.sub(r"\1-N", norm)


def _parse_html_attrs(attrs: str) -> dict[str, str]:
  """Parses HTML tag attributes into a lowercase-name mapping."""
  return {
      m.group(1).lower(): "".join(m.groups("")[1:])
      for m in _HTML_ATTR_TOKEN_RE.finditer(attrs)
  }


def _strip_overlay_focus_classes(html: str) -> str:
  """Removes transient CDK focus-origin classes from class attributes."""

  def _clean_class_attr(match: re.Match[str]) -> str:
    tokens = "".join(match.groups("")).split()
    kept = [c for c in tokens if c not in _OVERLAY_FOCUS_CLASSES]
    if not kept:
      return ""
    if len(kept) == len(tokens):
      return match.group(0)
    leading = " " if match.group(0)[:1].isspace() else ""
    quote = match.group(0)[-1]
    return f"{leading}class={quote}{' '.join(kept)}{quote}"

  return re.sub(
      r"""\s*(?<![\w:-])class\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>"'/]+))""",
      _clean_class_attr,
      html,
      flags=re.IGNORECASE,
  )


def _decode_rgba(img_bytes: bytes) -> tuple[Image.Image | None, str | None]:
  """Decodes PNG bytes into `(image, None)`, or `(None, error_message)`."""
  try:
    return Image.open(io.BytesIO(img_bytes)).convert("RGBA"), None
  except _IMAGE_DECODE_ERRORS as err:
    # Strip transient object pointer addresses so error digests stay stable.
    return None, re.sub(r" at 0x[0-9a-fA-F]+>", ">", str(err))


def _clamp_boxes(
    boxes: tuple[tuple[int, int, int, int], ...],
    width: int,
    height: int,
) -> list[tuple[int, int, int, int]]:
  """Clamps bounding boxes to [0, width] x [0, height]."""
  clamped: list[tuple[int, int, int, int]] = []
  for x0, y0, x1, y1 in boxes:
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(width, x1), min(height, y1)
    if cx1 > cx0 and cy1 > cy0:
      clamped.append((cx0, cy0, cx1, cy1))
  return clamped


def _box_union_area(
    boxes: list[tuple[int, int, int, int]], size: tuple[int, int]
) -> int:
  """Computes exact pixel area covered by the union of clamped boxes."""
  if not boxes:
    return 0
  canvas = Image.new("L", size, 0)
  draw = ImageDraw.Draw(canvas)
  for x0, y0, x1, y1 in boxes:
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=255)
  return canvas.histogram()[255]


def _annotate_masked_regions(
    img: Image.Image, boxes: list[tuple[int, int, int, int]]
) -> bytes:
  """Draws a translucent boundary over masked boxes without hiding content."""
  overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
  draw = ImageDraw.Draw(overlay)
  for x0, y0, x1, y1 in boxes:
    draw.rectangle(
        [x0, y0, x1 - 1, y1 - 1],
        fill=(255, 0, 255, 36),
        outline=(200, 0, 200, 190),
    )
  out = io.BytesIO()
  Image.alpha_composite(img, overlay).save(out, format="PNG")
  return out.getvalue()


@dataclasses.dataclass
class VisualDiff:
  """Visual pixel delta result."""

  diff_ratio: float
  total_pixels: int
  diff_pixels: int
  heatmap_png_bytes: bytes | None = None
  dimension_mismatch: str | None = None
  base_png_bytes: bytes | None = None
  candidate_png_bytes: bytes | None = None
  spatial_digest: str = ""
  decode_error: str | None = None
  mask_error: str | None = None

  @property
  def exceeds_pixel_budget(self) -> bool:
    """Whether pixel divergence exceeds the absolute count or ratio budget."""
    return (
        self.diff_pixels > _MAX_VISUAL_DIFF_PIXELS
        or self.diff_ratio > _MAX_VISUAL_DIFF_RATIO
    )


@dataclasses.dataclass
class DomDiff:
  """Structural DOM delta result."""

  has_changes: bool
  unified_diff: str
  added_lines: int
  deleted_lines: int
  diff_digest: str = ""


@dataclasses.dataclass
class NetworkDiff:
  """Network request delta result."""

  has_changes: bool
  request_count_a: int
  request_count_b: int
  status_mismatches: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class StyleTokenDiff:
  """Computed GM3 CSS custom property (`--mat-sys-*`) delta result.

  Attributes:
    has_changes: Whether any token was added, removed, or changed in value.
    added: Tokens present only in candidate, mapping token name to value.
    removed: Tokens present only in baseline, mapping token name to value.
    changed: Tokens present in both builds whose value changed, mapping token
      name to `(baseline_value, candidate_value)`.
    diff_digest: Deterministic SHA-256 hex digest of the canonical token diff,
      or empty string when there are no changes.
  """

  has_changes: bool = False
  added: dict[str, str] = dataclasses.field(default_factory=dict)
  removed: dict[str, str] = dataclasses.field(default_factory=dict)
  changed: dict[str, tuple[str, str]] = dataclasses.field(default_factory=dict)
  diff_digest: str = ""

  @property
  def summary(self) -> str:
    """Concise count summary of changed, added, and removed tokens."""
    parts: list[str] = []
    if self.changed:
      parts.append(f"{len(self.changed)} changed")
    if self.added:
      parts.append(f"{len(self.added)} added")
    if self.removed:
      parts.append(f"{len(self.removed)} removed")
    return ", ".join(parts)


def _normalize_style_tokens(
    tokens: Mapping[str, str] | None,
) -> dict[str, str]:
  """Returns a key-sorted copy of style tokens with trimmed non-empty values."""
  if not tokens:
    return {}
  normalized: dict[str, str] = {}
  for raw_key in sorted(tokens):
    key = raw_key.strip()
    value = tokens[raw_key].strip()
    if key and value:
      normalized[key] = value
  return normalized


@dataclasses.dataclass
class WaypointDiff:
  """Combined multi-modal delta for a single journey waypoint."""

  journey_name: str
  waypoint_name: str
  visual: VisualDiff
  dom: DomDiff
  network: NetworkDiff
  diff_hash: str
  is_approved: bool = False
  approval_rationale: str | None = None
  style_tokens: StyleTokenDiff = dataclasses.field(
      default_factory=StyleTokenDiff
  )

  @property
  def verdict(self) -> str:
    """Determines top-level A/B certification verdict.

    A waypoint is SAME only when pixel divergence stays within both the
    absolute pixel cap (_MAX_VISUAL_DIFF_PIXELS) and relative ratio cap
    (_MAX_VISUAL_DIFF_RATIO), with no geometry, decode, mask, DOM, network, or
    style token divergence.
    """
    if (
        not self.visual.exceeds_pixel_budget
        and not self.visual.dimension_mismatch
        and not self.visual.decode_error
        and not self.visual.mask_error
        and not self.dom.has_changes
        and not self.network.has_changes
        and not self.style_tokens.has_changes
    ):
      return "SAME"
    if self.is_approved:
      return "APPROVED"
    return "CHANGED"


EMPTY_SESSION_FIXTURE = "empty-session"
_EMPTY_SESSION_FIXTURES = frozenset({
    "empty-session",
    "empty_session",
})


def is_empty_session_fixture(fixture: str) -> bool:
  """Returns whether `fixture` denotes an empty-session fixture."""
  return fixture.strip().lower() in _EMPTY_SESSION_FIXTURES


def split_goto_target(target: str) -> tuple[str, str | None, str]:
  """Splits a `<run>[/<tool>][?<query>]` target into `(run, tool, query)`.

  Args:
    target: Declarative `goto` or `open_new_nav` target string.

  Returns:
    A 3-tuple `(run, tool, query)` where `tool` is `None` when no `/`
    separator is present (otherwise the substring after the first `/`) and
    `query` is the substring after `?` (empty string when absent).
  """
  path_part, _, query_part = target.partition("?")
  if "/" in path_part:
    run_part, _, tool_part = path_part.partition("/")
    return run_part, tool_part, query_part
  return path_part, None, query_part


def resolve_profile_logdir(logdir: str) -> str:
  """Unwraps a `<logdir>/plugins/profile` subdirectory when present."""
  profile_subdir = pathlib.Path(logdir) / "plugins" / "profile"
  if profile_subdir.is_dir():
    return str(profile_subdir)
  return logdir


def make_run_resolver(logdir: str) -> Callable[[str], str]:
  """Returns a resolver mapping a declared run name onto one in the logdir."""
  resolved_dir = pathlib.Path(resolve_profile_logdir(logdir))
  available = (
      sorted(entry.name for entry in resolved_dir.iterdir() if entry.is_dir())
      if resolved_dir.is_dir()
      else []
  )
  # Run directories are named by the capture tooling, which is inconsistent
  # about separators (e.g. "tpu-training" versus "tpu_training").
  by_normalized = {name.replace("-", "_"): name for name in available}

  def _resolve(declared: str) -> str:
    if is_empty_session_fixture(declared):
      return declared
    if declared in available:
      return declared
    normalized = declared.replace("-", "_")
    if normalized in by_normalized:
      return by_normalized[normalized]
    if len(available) == 1:
      return available[0]
    raise FileNotFoundError(
        f"Run '{declared}' is not present in logdir {resolved_dir}."
        f" Available runs: {available}"
    )

  return _resolve


def resolve_scenario_runs(
    scenario: Any,
    resolve_run: Callable[[str], str],
    logdir: str | None = None,
) -> Any:
  """Maps declared runs and hosts onto ones present in the logdir."""
  declared_fixture = getattr(scenario, "fixture")
  resolved_fixture = (
      declared_fixture
      if is_empty_session_fixture(declared_fixture)
      else resolve_run(declared_fixture)
  )
  current_run = resolved_fixture
  resolved_root = (
      pathlib.Path(resolve_profile_logdir(logdir)) if logdir else None
  )

  def _resolve_host(run_name: str, declared_host: str) -> str:
    if resolved_root is None or is_empty_session_fixture(run_name):
      return declared_host
    run_dir = resolved_root / run_name
    if not run_dir.is_dir():
      return declared_host
    hosts = sorted(
        p.name.removesuffix(".xplane.pb") for p in run_dir.glob("*.xplane.pb")
    )
    if not hosts or declared_host in hosts:
      return declared_host
    return hosts[0]

  steps = []
  for step in getattr(scenario, "steps"):
    action_val = getattr(step.action, "value", str(step.action))
    if action_val in ("goto", "open_new_nav"):
      declared, tool, query_part = split_goto_target(step.target)
      if tool is not None:
        current_run = (
            declared
            if is_empty_session_fixture(declared)
            else resolve_run(declared)
        )
        query_suffix = f"?{query_part}" if query_part else ""
        steps.append(
            dataclasses.replace(
                step,
                target=f"{current_run}/{tool}{query_suffix}",
            )
        )
      elif declared:
        if is_empty_session_fixture(declared):
          current_run = declared
          steps.append(step)
        else:
          try:
            current_run = resolve_run(declared)
          except FileNotFoundError:
            steps.append(step)
          else:
            query_suffix = f"?{query_part}" if query_part else ""
            steps.append(
                dataclasses.replace(
                    step,
                    target=f"{current_run}{query_suffix}",
                )
            )
      else:
        steps.append(step)
    elif action_val == "open_empty_session":
      current_run = EMPTY_SESSION_FIXTURE
      steps.append(step)
    elif action_val == "select_host":
      steps.append(
          dataclasses.replace(
              step, target=_resolve_host(current_run, step.target)
          )
      )
    else:
      steps.append(step)
  return dataclasses.replace(
      scenario,
      fixture=resolved_fixture,
      steps=tuple(steps),
  )


def waypoint_names(scenario: Any) -> list[str]:
  """Builds the environment-independent waypoint names for a journey.

  Call this on the journey *as declared*, before `resolve_scenario_runs`
  substitutes locally available runs and hosts. A workstation logdir may hold
  `v6e-4-training` while CI holds only `tpu_training`, so a name built from a
  resolved target differs between the two. Waypoint names become the approval
  keys in `approved_manifest.json`, and an approval minted in one environment
  has to keep matching in the other.

  Args:
    scenario: Journey declaring an `initial_tool` and a sequence of `steps`.

  Returns:
    One name per waypoint, in visit order: the initial tool first, then one per
    declared step.
  """
  names = [f"00_{getattr(scenario, 'initial_tool')}"]
  for idx, step in enumerate(getattr(scenario, "steps"), start=1):
    action_val = getattr(step.action, "value", str(step.action))
    suffix = f"_{step.target}" if step.target else ""
    names.append(f"{idx:02d}_{action_val}{suffix}")
  return names


class SxsDiffEngine:
  """Computes multi-modal deltas between Master and CL."""

  def __init__(self, approved_manifest_path: str | None = None):
    self.approved_manifest: dict[str, dict[str, str]] = {}
    if approved_manifest_path is None:
      approved_manifest_path = str(get_default_manifest_path())
    if approved_manifest_path:
      try:
        manifest = json.loads(
            pathlib.Path(approved_manifest_path).read_text(encoding="utf-8")
        )
        if isinstance(manifest, dict):
          diffs = manifest.get("approved_diffs", {})
          if isinstance(diffs, dict):
            self.approved_manifest = diffs
      except (json.JSONDecodeError, OSError) as err:
        # A missing or unreadable manifest approves nothing, which keeps every
        # waypoint gated on a reviewer.
        logging.debug("Could not load approved manifest: %r", err)

  def compute_visual_diff(
      self,
      img_bytes_a: bytes,
      img_bytes_b: bytes,
      background_color: tuple[int, int, int, int] = (255, 255, 255, 255),
      mask_boxes_a: tuple[tuple[int, int, int, int], ...] = (),
      mask_boxes_b: tuple[tuple[int, int, int, int], ...] = (),
      *,
      include_report_images: bool = True,
  ) -> VisualDiff:
    """Computes perceptual pixel difference between two PNG screenshots.

    Args:
      img_bytes_a: Baseline screenshot PNG bytes.
      img_bytes_b: Candidate screenshot PNG bytes.
      background_color: Opaque RGBA canvas background for alpha flattening.
      mask_boxes_a: Bounding boxes excluded from visual diffing on baseline.
      mask_boxes_b: Bounding boxes excluded from visual diffing on candidate.
      include_report_images: When False, skips PNG encoding of heatmaps and
        annotated screenshots when the visual diff is within budget and has no
        geometry or mask errors.

    Returns:
      VisualDiff summarizing pixel divergence and optional report image bytes.
    """
    if not img_bytes_a and not img_bytes_b:
      return VisualDiff(
          diff_ratio=0.0,
          total_pixels=0,
          diff_pixels=0,
          base_png_bytes=b"",
          candidate_png_bytes=b"",
      )
    identical_bytes = img_bytes_a == img_bytes_b
    img_a, err_a = _decode_rgba(img_bytes_a)
    if identical_bytes:
      img_b, err_b = img_a, err_a
    else:
      img_b, err_b = _decode_rgba(img_bytes_b)
    if img_a is None or img_b is None:
      err_msg = err_a or err_b
      total_bytes = max(len(img_bytes_a), len(img_bytes_b))
      return VisualDiff(
          diff_ratio=1.0,
          total_pixels=total_bytes,
          diff_pixels=total_bytes,
          dimension_mismatch=f"Corrupt or invalid image bytes: {err_msg}",
          base_png_bytes=img_bytes_a if img_a is not None else None,
          candidate_png_bytes=img_bytes_b if img_b is not None else None,
          decode_error=err_msg,
      )

    dimension_mismatch = (
        f"{img_a.size} vs {img_b.size}" if img_a.size != img_b.size else None
    )
    target_size = (
        max(img_a.width, img_b.width),
        max(img_a.height, img_b.height),
    )
    total_pixels = target_size[0] * target_size[1]
    clamped_a = _clamp_boxes(mask_boxes_a, target_size[0], target_size[1])
    clamped_b = _clamp_boxes(mask_boxes_b, target_size[0], target_size[1])
    max_masked_area = max(
        _box_union_area(clamped_a, target_size),
        _box_union_area(clamped_b, target_size),
    )
    mask_error = None
    if max_masked_area > 0.5 * total_pixels:
      mask_error = (
          f"Mask covers >50% of page ({max_masked_area}/{total_pixels} px)"
      )

    if identical_bytes and mask_error is None and not include_report_images:
      return VisualDiff(
          diff_ratio=0.0,
          total_pixels=total_pixels,
          diff_pixels=0,
          heatmap_png_bytes=None,
          dimension_mismatch=None,
          base_png_bytes=img_bytes_a,
          candidate_png_bytes=img_bytes_b,
          spatial_digest="",
          mask_error=None,
      )

    # Screenshots leave transparent pixels wherever the page did not paint, and
    # two runs may differ in extent. Flattening both onto identically sized
    # opaque canvases makes alpha and trailing padding comparable pixel-wise.
    flat_a = Image.new("RGBA", target_size, background_color)
    flat_a.alpha_composite(img_a)
    flat_b = Image.new("RGBA", target_size, background_color)
    flat_b.alpha_composite(img_b)

    # Deliberately not convert("L"): that weights the channels by luminance
    # (0.299R + 0.587G + 0.114B), which scales a blue-only delta down by ~8.8x
    # and pushes a 31% blue shift below the noise floor. The floor is a
    # per-channel one, so the largest single RGB channel decides.
    channel_max = functools.reduce(
        ImageChops.lighter, ImageChops.difference(flat_a, flat_b).split()[:3]
    )
    mask = channel_max.point(
        lambda level: 255 if level > _MIN_CHANNEL_DELTA else 0
    )

    if mask_error is None:
      mask_draw = ImageDraw.Draw(mask)
      for x0, y0, x1, y1 in (*clamped_a, *clamped_b):
        mask_draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=0)

    # Measured over the union canvas even when the extents differ. Both renders
    # were already composited onto it, so the region present in only one of them
    # is compared against the background and counted. Saturating the ratio to
    # 1.0 on any geometry change, as this previously did, painted the whole page
    # red and told the reviewer nothing about what moved. The extent change
    # still fails the waypoint: it travels in dimension_mismatch.
    diff_pixels = mask.histogram()[255]
    diff_ratio = diff_pixels / total_pixels if total_pixels else 0.0
    spatial_digest = (
        hashlib.sha256(mask.tobytes()).hexdigest() if diff_pixels > 0 else ""
    )

    needs_report_images = (
        include_report_images
        or diff_pixels > _MAX_VISUAL_DIFF_PIXELS
        or diff_ratio > _MAX_VISUAL_DIFF_RATIO
        or bool(dimension_mismatch)
        or bool(mask_error)
    )
    if not needs_report_images:
      return VisualDiff(
          diff_ratio=diff_ratio,
          total_pixels=total_pixels,
          diff_pixels=diff_pixels,
          heatmap_png_bytes=None,
          dimension_mismatch=dimension_mismatch,
          base_png_bytes=img_bytes_a,
          candidate_png_bytes=img_bytes_b,
          spatial_digest=spatial_digest,
          mask_error=mask_error,
      )

    # Alpha-blend red highlight over candidate render where pixels diverged,
    # preserving candidate RGB details underneath and full 255 alpha opacity.
    overlay = Image.new("RGBA", target_size, (0, 0, 0, 0))
    red_highlight = Image.new("RGBA", target_size, (255, 40, 40, 210))
    overlay.paste(red_highlight, (0, 0), mask=mask)
    heatmap = Image.alpha_composite(flat_b, overlay)
    buf = io.BytesIO()
    heatmap.save(buf, format="PNG")

    base_out = (
        _annotate_masked_regions(img_a, _clamp_boxes(mask_boxes_a, *img_a.size))
        if clamped_a
        else img_bytes_a
    )
    cand_out = (
        _annotate_masked_regions(img_b, _clamp_boxes(mask_boxes_b, *img_b.size))
        if clamped_b
        else img_bytes_b
    )
    return VisualDiff(
        diff_ratio=diff_ratio,
        total_pixels=total_pixels,
        diff_pixels=diff_pixels,
        heatmap_png_bytes=buf.getvalue(),
        dimension_mismatch=dimension_mismatch,
        base_png_bytes=base_out,
        candidate_png_bytes=cand_out,
        spatial_digest=spatial_digest,
        mask_error=mask_error,
    )

  def sanitize_dom(self, html: str) -> str:
    """Strips non-deterministic Angular and Material IDs from DOM."""
    cleaned = re.sub(
        r'\s*_ng(content|host)-[a-zA-Z0-9_-]+(=["\'][^"\']*["\'])?', "", html
    )
    cleaned = re.sub(
        r' id="mat-(?:mdc-)?'
        r"(tab-label|tab-content|select|option|input|form-field-label)"
        r'-[0-9N]+(-[0-9N]+)?"',
        "",
        cleaned,
    )
    cleaned = re.sub(r' for="mat-input-[0-9N]+"', "", cleaned)
    cleaned = re.sub(
        r' id="cdk-(describedby-message|live-announcer)'
        r'(?:-ng)?-[a-zA-Z0-9_-]+"',
        "",
        cleaned,
    )
    cleaned = re.sub(
        r' aria-describedby="cdk-describedby-message(?:-ng)?-[a-zA-Z0-9_-]+"',
        "",
        cleaned,
    )
    cleaned = re.sub(
        r' aria-controls="mat-(?:mdc-)?tab-content-[0-9N]+-[0-9N]+"',
        "",
        cleaned,
    )
    cleaned = re.sub(
        r' aria-owns="mat-(?:mdc-)?select-[0-9N]+-panel"', "", cleaned
    )
    cleaned = _GENERATED_ID_ATTR_RE.sub(
        lambda m: f"{m.group(1)}={normalize_generated_attr_ids(m.group(2))}",
        cleaned,
    )
    cleaned = re.sub(
        r"<style\b[^>]*>.*?</style>",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = re.sub(
        r'<link\b[^>]*rel=["\']stylesheet["\'][^>]*>',
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Scripts fetched from an external origin are attached and detached by
    # index.html's Google Charts loader fail-over as hosts answer or time out,
    # so their presence reflects external network timing rather than the build
    # under test. `journey_capture.capture_waypoint` waits for that chain to
    # settle; this is the backstop for anything that still slips through.
    cleaned = re.sub(
        r'<script\b[^>]*\bsrc=["\']https?://[^"\']*["\'][^>]*>\s*</script>',
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r'\s*ng-version=["\'][^"\']*["\']', "", cleaned)
    cleaned = re.sub(
        r'\s*ng-reflect-[a-zA-Z0-9_-]+(=["\'][^"\']*["\'])?', "", cleaned
    )
    cleaned = re.sub(r'\s*ng-transition=["\'][^"\']*["\']', "", cleaned)
    cleaned = re.sub(
        r"<filter\b[^>]*>(?:(?!</filter>).)*?<feGaussianBlur"
        r"(?:(?!</filter>).)*?</filter>",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = self._remove_matching_elements(
        cleaned, "mat-tooltip-component", lambda _: True
    )
    cleaned = self._prune_divs(cleaned)
    cleaned = re.sub(r"\s*mat-form-field-animations-enabled\b", "", cleaned)
    cleaned = self._renumber_renderer_ids(cleaned)
    return "\n".join(
        line.strip() for line in cleaned.splitlines() if line.strip()
    )

  def _should_drop_div(
      self,
      attr_map: dict[str, str],
      classes: frozenset[str],
      inner_html: str,
      in_overlay: bool,
  ) -> bool:
    """Returns True if a div and its descendants should be removed."""
    style = attr_map.get("style", "")
    aria_hidden = attr_map.get("aria-hidden", "").lower() == "true"
    has_display_none = bool(_DISPLAY_NONE_STYLE_RE.search(style))
    is_hidden = aria_hidden and has_display_none
    is_a11y_table = (
        attr_map.get("aria-label", "")
        .lower()
        .startswith("a tabular representation of the data in the chart")
    )
    is_cdk_or_chart = bool(
        (classes & _UNWANTED_DIV_CLASSES)
        or (has_display_none and _POSITION_ABSOLUTE_STYLE_RE.search(style))
    )
    if is_hidden or is_a11y_table or is_cdk_or_chart:
      return True
    if not in_overlay:
      return False
    if "hidden" in attr_map or has_display_none:
      return True
    if "cdk-overlay-pane" in classes:
      if aria_hidden or _HIDDEN_PANE_STYLE_RE.search(style):
        return True
      return not _HTML_COMMENT_RE.sub("", inner_html).strip()
    if classes & _OVERLAY_WRAPPER_CLASSES or "cdk-overlay-container" in classes:
      return not _HAS_OVERLAY_PANE_RE.search(inner_html)
    return False

  def _prune_divs(self, html: str) -> str:
    """Prunes hidden/transient divs while keeping active CDK overlay panes."""
    segments: list[list[str]] = [[]]
    open_tags: list[tuple[str, dict[str, str], frozenset[str], bool]] = []
    overlay_depth = 0
    pos = 0

    for match in _DIV_TAG_RE.finditer(html):
      segments[-1].append(html[pos : match.start()])
      pos = match.end()
      tag_text, attrs = match.group(0), match.group(1)
      if tag_text.startswith("</"):
        if not open_tags:
          segments[-1].append(tag_text)
          continue
        open_text, attr_map, classes, in_overlay = open_tags.pop()
        inner_html = "".join(segments.pop())
        if "cdk-overlay-container" in classes:
          overlay_depth -= 1
        if self._should_drop_div(attr_map, classes, inner_html, in_overlay):
          continue
        if in_overlay and (classes & _OVERLAY_STYLE_STRIP_CLASSES):
          open_text = _STYLE_ATTR_RE.sub("", open_text)
        subtree = f"{open_text}{inner_html}{tag_text}"
        if "cdk-overlay-container" in classes:
          subtree = _strip_overlay_focus_classes(subtree)
        segments[-1].append(subtree)
      elif tag_text.endswith("/>"):
        attr_map = _parse_html_attrs(attrs)
        classes = frozenset(attr_map.get("class", "").split())
        in_overlay = overlay_depth > 0 or "cdk-overlay-container" in classes
        if self._should_drop_div(attr_map, classes, "", in_overlay):
          continue
        segments[-1].append(tag_text)
      else:
        attr_map = _parse_html_attrs(attrs)
        classes = frozenset(attr_map.get("class", "").split())
        if "cdk-overlay-container" in classes:
          overlay_depth += 1
        in_overlay = overlay_depth > 0
        open_tags.append((tag_text, attr_map, classes, in_overlay))
        segments.append([])

    segments[-1].append(html[pos:])
    while open_tags:
      open_text, attr_map, classes, in_overlay = open_tags.pop()
      inner_html = "".join(segments.pop())
      if self._should_drop_div(attr_map, classes, inner_html, in_overlay):
        continue
      segments[-1].append(f"{open_text}{inner_html}")
    return "".join(segments[0])

  def _remove_matching_elements(
      self,
      html: str,
      tag: str,
      predicate: Callable[[str], bool],
  ) -> str:
    """Removes top-level matching HTML elements and all their descendants."""
    tag_pattern = re.compile(
        rf"</?{tag}\b((?:[^>'\"]|'[^']*'|\"[^\"]*\")*)>", re.IGNORECASE
    )
    pos = 0
    result: list[str] = []
    while pos < len(html):
      match = tag_pattern.search(html, pos)
      if not match:
        result.append(html[pos:])
        break
      text, attrs = match.group(0), match.group(1)
      if not text.startswith("</") and predicate(attrs):
        result.append(html[pos : match.start()])
        if text.endswith("/>"):
          pos = match.end()
          continue
        depth = 1
        idx = match.end()
        while depth > 0:
          next_match = tag_pattern.search(html, idx)
          if not next_match:
            idx = len(html)
            break
          if next_match.group(0).startswith("</"):
            depth -= 1
          elif not next_match.group(0).endswith("/>"):
            depth += 1
          idx = next_match.end()
        pos = idx
      else:
        result.append(html[pos : match.end()])
        pos = match.end()
    return "".join(result)

  def _renumber_renderer_ids(self, html: str) -> str:
    """Rewrites Google Charts SVG ids into first-appearance order."""
    seen: dict[str, int] = {}
    return re.sub(
        r"_ABSTRACT_RENDERER_ID_[0-9]+",
        lambda m: (
            f"_ABSTRACT_RENDERER_ID_{seen.setdefault(m.group(0), len(seen))}"
        ),
        html,
    )

  def compute_dom_diff(self, html_a: str, html_b: str) -> DomDiff:
    """Computes line-by-line DOM structural differences."""
    if html_a == html_b:
      return DomDiff(
          has_changes=False,
          unified_diff="",
          added_lines=0,
          deleted_lines=0,
          diff_digest=hashlib.sha256(b"").hexdigest(),
      )
    clean_a = self.sanitize_dom(html_a).splitlines(keepends=True)
    clean_b = self.sanitize_dom(html_b).splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            clean_a, clean_b, fromfile="Master", tofile="Candidate", n=2
        )
    )
    added = sum(1 for l in diff_lines[2:] if l.startswith("+"))
    deleted = sum(1 for l in diff_lines[2:] if l.startswith("-"))
    full_diff = "".join(diff_lines)
    # sanitize_dom strips trailing whitespace, so the final line lacks a
    # newline; normalize display lines only so diff_digest stays unchanged.
    display_lines = [
        l if l.endswith("\n") else f"{l}\n" for l in diff_lines[:100]
    ]
    return DomDiff(
        has_changes=bool(diff_lines),
        # Capped: the report renders this inside a fixed-height scroll box, and
        # a whole-page delta would otherwise inline megabytes of markup.
        unified_diff="".join(display_lines),
        added_lines=added,
        deleted_lines=deleted,
        diff_digest=hashlib.sha256(full_diff.encode("utf-8")).hexdigest(),
    )

  def compute_network_diff(
      self,
      requests_a: list[dict[str, object]],
      requests_b: list[dict[str, object]],
  ) -> NetworkDiff:
    """Computes order-independent multiset network deltas."""
    mismatches = []
    if len(requests_a) != len(requests_b):
      mismatches.append(
          f"Request count mismatch: {len(requests_a)} vs {len(requests_b)}"
      )

    def _canonical_sig(req: dict[str, object]) -> tuple[str, str, str]:
      raw_status = req.get("status")
      # 200 and "200" describe the same response, so numeric statuses are
      # rendered canonically. An unparseable status is kept verbatim rather
      # than coerced, otherwise it would collapse onto a real 200 and hide the
      # very divergence this function exists to surface.
      if isinstance(raw_status, bool):
        status = str(raw_status)
      elif isinstance(raw_status, int):
        status = str(raw_status)
      elif isinstance(raw_status, float):
        status = (
            str(int(raw_status))
            if math.isfinite(raw_status) and raw_status.is_integer()
            else str(raw_status)
        )
      else:
        s_str = str(raw_status).strip()
        try:
          f_val = float(s_str)
          status = (
              str(int(f_val))
              if math.isfinite(f_val) and f_val.is_integer()
              else s_str
          )
        except ValueError:
          status = s_str
      parsed = urllib.parse.urlsplit(str(req.get("url") or ""))
      normalized_query = urllib.parse.urlencode(
          sorted(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
      )
      normalized_url = urllib.parse.urlunsplit(
          parsed._replace(query=normalized_query)
      )
      return (str(req.get("method") or "GET"), normalized_url, status)

    counts_a = collections.Counter(_canonical_sig(r) for r in requests_a)
    counts_b = collections.Counter(_canonical_sig(r) for r in requests_b)

    for sig in sorted(counts_a.keys() | counts_b.keys()):
      ca = counts_a.get(sig, 0)
      cb = counts_b.get(sig, 0)
      if ca != cb:
        method, url, status = sig
        mismatches.append(
            f"Endpoint divergence '{method} {url}' (Status {status}): {ca} in"
            f" Baseline vs {cb} in Candidate"
        )

    return NetworkDiff(
        has_changes=bool(mismatches),
        request_count_a=len(requests_a),
        request_count_b=len(requests_b),
        status_mismatches=mismatches,
    )

  def compute_style_token_diff(
      self,
      tokens_a: Mapping[str, str] | None,
      tokens_b: Mapping[str, str] | None,
  ) -> StyleTokenDiff:
    """Computes deterministic delta between baseline and candidate CSS tokens.

    Args:
      tokens_a: Baseline `--mat-sys-*` token mapping, or None when unavailable.
      tokens_b: Candidate `--mat-sys-*` token mapping, or None when unavailable.

    Returns:
      A `StyleTokenDiff` capturing added, removed, and changed tokens along
      with a deterministic SHA-256 digest of any divergences.
    """
    norm_a = _normalize_style_tokens(tokens_a)
    norm_b = _normalize_style_tokens(tokens_b)

    added: dict[str, str] = {}
    removed: dict[str, str] = {}
    changed: dict[str, tuple[str, str]] = {}

    for key in sorted(norm_a.keys() | norm_b.keys()):
      val_a = norm_a.get(key)
      val_b = norm_b.get(key)
      if val_a is None and val_b is not None:
        added[key] = val_b
      elif val_a is not None and val_b is None:
        removed[key] = val_a
      elif val_a is not None and val_b is not None and val_a != val_b:
        changed[key] = (val_a, val_b)

    if not (added or removed or changed):
      return StyleTokenDiff()

    canonical_payload = json.dumps(
        {
            "added": added,
            "removed": removed,
            "changed": {k: [v[0], v[1]] for k, v in changed.items()},
        },
        # NOMUTANTS -- Keys are pre-sorted; defensive canonicalization.
        sort_keys=True,
        separators=(",", ":"),
    )
    diff_digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
    return StyleTokenDiff(
        has_changes=True,
        added=added,
        removed=removed,
        changed=changed,
        diff_digest=diff_digest,
    )

  def evaluate_waypoint(
      self,
      journey_name: str,
      waypoint_name: str,
      img_a: bytes,
      img_b: bytes,
      html_a: str,
      html_b: str,
      requests_a: list[dict[str, object]],
      requests_b: list[dict[str, object]],
      mask_boxes_a: tuple[tuple[int, int, int, int], ...] = (),
      mask_boxes_b: tuple[tuple[int, int, int, int], ...] = (),
      style_tokens_a: Mapping[str, str] | None = None,
      style_tokens_b: Mapping[str, str] | None = None,
      *,
      include_report_images: bool = True,
  ) -> WaypointDiff:
    """Evaluates multi-modal waypoint deltas with diff hashing."""
    dom = self.compute_dom_diff(html_a, html_b)
    network = self.compute_network_diff(requests_a, requests_b)
    style_tokens = self.compute_style_token_diff(style_tokens_a, style_tokens_b)
    visual = self.compute_visual_diff(
        img_a,
        img_b,
        mask_boxes_a=mask_boxes_a,
        mask_boxes_b=mask_boxes_b,
        include_report_images=include_report_images
        or (
            (dom.has_changes or network.has_changes or style_tokens.has_changes)
            and bool(mask_boxes_a or mask_boxes_b)
        ),
    )

    hasher = hashlib.sha256()
    hasher.update(f"{journey_name}:{waypoint_name}:".encode("utf-8"))
    hasher.update(dom.diff_digest.encode("utf-8"))
    if visual.exceeds_pixel_budget:
      spatial_sig = visual.spatial_digest or hashlib.sha256(
          visual.heatmap_png_bytes or b""
      ).hexdigest()
      diff_sig = (
          f"diff_pixels:{visual.diff_pixels}:ratio:{visual.diff_ratio:.6f}:"
          f"spatial:{spatial_sig}"
      )
      hasher.update(diff_sig.encode("utf-8"))
    if visual.dimension_mismatch:
      # Not an elif. A geometry change can measure zero diverging pixels when
      # what it added was blank, and two different geometry changes can measure
      # the same count, so without the extents an approval for "grew taller"
      # would also cover "grew wider". Corrupt image payloads also embed their
      # decode error here.
      hasher.update(visual.dimension_mismatch.encode("utf-8"))
    if visual.mask_error:
      hasher.update(visual.mask_error.encode("utf-8"))
    for mismatch in network.status_mismatches:
      hasher.update(mismatch.encode("utf-8"))
    if style_tokens.has_changes:
      hasher.update(f"style_tokens:{style_tokens.diff_digest}".encode("utf-8"))
    diff_hash = hasher.hexdigest()[:16]

    entry = self.approved_manifest.get(f"{journey_name}:{waypoint_name}", {})
    is_approved = entry.get("diff_hash") == diff_hash
    return WaypointDiff(
        journey_name=journey_name,
        waypoint_name=waypoint_name,
        visual=visual,
        dom=dom,
        network=network,
        diff_hash=diff_hash,
        is_approved=is_approved,
        approval_rationale=entry.get("rationale"),
        style_tokens=style_tokens,
    )


def get_default_manifest_path() -> pathlib.Path:
  """Resolves the canonical path to approved_manifest.json."""
  workspace = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
  if workspace:
    for rel in (
        "third_party/xprof/tests/ui/approved_manifest.json",
        "tests/ui/approved_manifest.json",
    ):
      candidate = pathlib.Path(workspace) / rel
      if candidate.parent.is_dir():
        return candidate
  return pathlib.Path(__file__).resolve().parent / "approved_manifest.json"


def approve_waypoint(
    journey_id: str,
    waypoint_id: str,
    diff_hash: str,
    manifest_path: str | pathlib.Path | None = None,
    rationale: str = "Approved via CLI",
) -> pathlib.Path:
  """Safely updates or merges an approval token into the approved manifest."""
  if not journey_id or not journey_id.strip():
    raise ValueError("journey_id must be a non-empty string.")
  if not waypoint_id or not waypoint_id.strip():
    raise ValueError("waypoint_id must be a non-empty string.")
  if not diff_hash or not diff_hash.strip():
    raise ValueError("diff_hash must be a non-empty string.")

  target_path = (
      pathlib.Path(manifest_path).resolve()
      if manifest_path
      else get_default_manifest_path()
  )
  target_path.parent.mkdir(parents=True, exist_ok=True)

  data: dict[str, object] = {"approved_diffs": {}}
  if target_path.is_file():
    content = target_path.read_text(encoding="utf-8").strip()
    if content:
      try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
          data = parsed
      except json.JSONDecodeError as err:
        raise ValueError(
            f"Failed to parse existing manifest at {target_path}: {err}"
        ) from err

  approved_diffs = data.setdefault("approved_diffs", {})
  if not isinstance(approved_diffs, dict):
    approved_diffs = {}
    data["approved_diffs"] = approved_diffs

  key = f"{journey_id.strip()}:{waypoint_id.strip()}"
  entry = approved_diffs.setdefault(key, {})
  if not isinstance(entry, dict):
    entry = {}
    approved_diffs[key] = entry
  entry["diff_hash"] = diff_hash.strip()
  entry["decision"] = "INTENTIONAL"
  entry["rationale"] = rationale.strip() if rationale else "Approved via CLI"
  entry["timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

  formatted = json.dumps(data, indent=2, sort_keys=True) + "\n"
  with tempfile.NamedTemporaryFile(
      "w",
      dir=target_path.parent,
      prefix=f".{target_path.name}.tmp.",
      delete=False,
      encoding="utf-8",
  ) as tmp_file:
    tmp_path = pathlib.Path(tmp_file.name)
    tmp_file.write(formatted)
  try:
    os.replace(tmp_path, target_path)
  finally:
    if tmp_path.exists():
      try:
        tmp_path.unlink()
      except OSError:
        pass
  return target_path


def main(argv: list[str] | None = None) -> int:
  """Main CLI entry point for the SxS diff engine and approval manager."""
  parser = argparse.ArgumentParser(
      description="OpenXLA XProf SxS diff engine and approval manifest manager."
  )
  subparsers = parser.add_subparsers(dest="command", required=True)
  approve_parser = subparsers.add_parser(
      "approve", help="Approve a diff hash for a specific journey waypoint."
  )
  approve_parser.add_argument(
      "--journey", required=True, help="Journey identifier (e.g. triage)."
  )
  approve_parser.add_argument(
      "--waypoint", required=True, help="Waypoint identifier (e.g. overview)."
  )
  approve_parser.add_argument(
      "--hash", required=True, help="16-character diff hash."
  )
  approve_parser.add_argument(
      "--manifest", default=None, help="Path to approved_manifest.json."
  )
  approve_parser.add_argument(
      "--rationale",
      default="Approved via CLI",
      help="Rationale explaining why the diff is accepted as intentional.",
  )

  args = parser.parse_args(argv)
  out_path = approve_waypoint(
      journey_id=args.journey,
      waypoint_id=args.waypoint,
      diff_hash=args.hash,
      manifest_path=args.manifest,
      rationale=args.rationale,
  )
  print(
      f"Successfully approved {args.journey}:{args.waypoint} "
      f"(hash: {args.hash}) in {out_path}"
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
