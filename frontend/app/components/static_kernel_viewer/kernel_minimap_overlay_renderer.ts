/**
 * Pure 2D canvas drawing routines for minimap annotation, bookmark, cluster,
 * and selected-event overlays.
 */
import {
  ANNOTATION_HOVER_RADIUS_PX,
  BOOKMARK_HOVER_RADIUS_PX,
  clampClusterCenterX,
  clusterBadgeWidthPx,
  clusterHitTargetId,
  MARKER_HALO_LINE_WIDTH_PX,
  MARKER_HOVER_HALO_LINE_WIDTH_PX,
  MIN_SELECTED_SPAN_WIDTH_PX,
  NARROW_RANGE_HOVER_HALF_WIDTH_PX,
  type ProjectedClusterKind,
  type ProjectedMarkerCluster,
  type ProjectedMinimapMarkers,
  type ProjectedTimeSpan,
  rangeBandHitTargetId,
} from 'org_xprof/frontend/app/components/static_kernel_viewer/kernel_minimap_markers';

const BOOKMARK_LINE_DASH: number[] = [2, 2];
// Leaves room for the halo of a hovered head below the top edge of the canvas.
const MARKER_HEAD_CENTER_Y_PX = 7;
const BOOKMARK_RADIUS_PX = 4.5;
const ANNOTATION_RADIUS_PX = 4;
const NARROW_RANGE_HALF_WIDTH_PX = 3.5;
const MARKER_STEM_TOP_PX = MARKER_HEAD_CENTER_Y_PX + ANNOTATION_RADIUS_PX;
const NARROW_RANGE_TOP_PX = 1;
const CLUSTER_BADGE_TOP_PX = 1.5;
const CLUSTER_BADGE_HEIGHT_PX = 11;
const CLUSTER_BADGE_HOVER_HEIGHT_PX = 12;
const CLUSTER_BADGE_CORNER_RADIUS_PX = 4.5;

/** Theme-aware, contrast-safe colors for minimap overlay markers. */
export interface MinimapOverlayColors {
  readonly bookmark: string;
  readonly bookmarkText: string;
  readonly annotation: string;
  readonly annotationText: string;
  readonly range: string;
  readonly rangeText: string;
  readonly rangeFill: string;
  readonly mixed: string;
  readonly mixedText: string;
  readonly selected: string;
  readonly selectedFill: string;
  readonly halo: string;
}

/** Resolves fill and legible text colors for a projected cluster kind. */
export function resolveClusterColors(
  kind: ProjectedClusterKind,
  colors: MinimapOverlayColors,
): {readonly fill: string; readonly text: string} {
  switch (kind) {
    case 'bookmark':
      return {fill: colors.bookmark, text: colors.bookmarkText};
    case 'range':
      return {fill: colors.range, text: colors.rangeText};
    case 'mixed':
      return {fill: colors.mixed, text: colors.mixedText};
    case 'annotation':
      return {fill: colors.annotation, text: colors.annotationText};
    default: {
      const exhaustive: never = kind;
      return exhaustive;
    }
  }
}

function drawBookmarkHead(
  ctx: CanvasRenderingContext2D,
  x: number,
  fill: string,
  halo: string,
  isHovered: boolean,
): void {
  const r = isHovered ? BOOKMARK_HOVER_RADIUS_PX : BOOKMARK_RADIUS_PX;
  ctx.beginPath();
  ctx.moveTo(x, MARKER_HEAD_CENTER_Y_PX - r);
  ctx.lineTo(x + r, MARKER_HEAD_CENTER_Y_PX);
  ctx.lineTo(x, MARKER_HEAD_CENTER_Y_PX + r);
  ctx.lineTo(x - r, MARKER_HEAD_CENTER_Y_PX);
  ctx.closePath();
  ctx.lineWidth = isHovered
    ? MARKER_HOVER_HALO_LINE_WIDTH_PX
    : MARKER_HALO_LINE_WIDTH_PX;
  // A miter join would reach past the clamp margin at the corners.
  ctx.lineJoin = 'round';
  ctx.strokeStyle = halo;
  ctx.stroke();
  ctx.fillStyle = fill;
  ctx.fill();
}

function drawAnnotationHead(
  ctx: CanvasRenderingContext2D,
  x: number,
  fill: string,
  halo: string,
  isHovered: boolean,
): void {
  ctx.beginPath();
  ctx.arc(
    x,
    MARKER_HEAD_CENTER_Y_PX,
    isHovered ? ANNOTATION_HOVER_RADIUS_PX : ANNOTATION_RADIUS_PX,
    0,
    Math.PI * 2,
  );
  ctx.lineWidth = isHovered
    ? MARKER_HOVER_HALO_LINE_WIDTH_PX
    : MARKER_HALO_LINE_WIDTH_PX;
  ctx.strokeStyle = halo;
  ctx.stroke();
  ctx.fillStyle = fill;
  ctx.fill();
}

function drawNarrowRangeHead(
  ctx: CanvasRenderingContext2D,
  x: number,
  fill: string,
  halo: string,
  isHovered: boolean,
): void {
  const halfW = isHovered
    ? NARROW_RANGE_HOVER_HALF_WIDTH_PX
    : NARROW_RANGE_HALF_WIDTH_PX;
  ctx.fillStyle = halo;
  ctx.fillRect(
    x - halfW - 1,
    NARROW_RANGE_TOP_PX,
    (halfW + 1) * 2,
    isHovered ? 6 : 5,
  );
  ctx.fillStyle = fill;
  ctx.fillRect(
    x - halfW,
    NARROW_RANGE_TOP_PX + 1,
    halfW * 2,
    isHovered ? 4 : 3,
  );
}

function drawClusterBadge(
  ctx: CanvasRenderingContext2D,
  x: number,
  count: number,
  fill: string,
  textColor: string,
  halo: string,
  isHovered: boolean,
): void {
  const label = count > 9 ? '9+' : String(count);
  const pillW = clusterBadgeWidthPx(count, isHovered);
  const pillH = isHovered
    ? CLUSTER_BADGE_HOVER_HEIGHT_PX
    : CLUSTER_BADGE_HEIGHT_PX;
  const rx = x - pillW * 0.5;
  const ry = CLUSTER_BADGE_TOP_PX;
  const r = CLUSTER_BADGE_CORNER_RADIUS_PX;
  ctx.beginPath();
  ctx.moveTo(rx + r, ry);
  ctx.lineTo(rx + pillW - r, ry);
  ctx.quadraticCurveTo(rx + pillW, ry, rx + pillW, ry + r);
  ctx.lineTo(rx + pillW, ry + pillH - r);
  ctx.quadraticCurveTo(rx + pillW, ry + pillH, rx + pillW - r, ry + pillH);
  ctx.lineTo(rx + r, ry + pillH);
  ctx.quadraticCurveTo(rx, ry + pillH, rx, ry + pillH - r);
  ctx.lineTo(rx, ry + r);
  ctx.quadraticCurveTo(rx, ry, rx + r, ry);
  ctx.closePath();
  ctx.lineWidth = isHovered
    ? MARKER_HOVER_HALO_LINE_WIDTH_PX
    : MARKER_HALO_LINE_WIDTH_PX;
  ctx.strokeStyle = halo;
  ctx.stroke();
  ctx.fillStyle = fill;
  ctx.fill();

  ctx.fillStyle = textColor;
  ctx.font = '700 8.5px Roboto, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, x, ry + pillH * 0.5 + 0.5);
}

function drawCluster(
  ctx: CanvasRenderingContext2D,
  cluster: ProjectedMarkerCluster,
  widthPx: number,
  heightPx: number,
  colors: MinimapOverlayColors,
  isHovered: boolean,
): void {
  const count = cluster.markers.length;
  const x = clampClusterCenterX(cluster.xPx, count, widthPx, isHovered);
  // The center of the pixel that contains `x`, so that the stem is sharp.
  const stemX = Math.floor(x) + 0.5;
  const {fill, text} = resolveClusterColors(cluster.kind, colors);
  ctx.save();
  ctx.strokeStyle = fill;
  ctx.globalAlpha = isHovered ? 1 : 0.72;
  ctx.lineWidth = isHovered ? 1.5 : 1;
  if (cluster.kind === 'bookmark') ctx.setLineDash(BOOKMARK_LINE_DASH);
  const stemTopPx =
    count === 1 && cluster.kind === 'range'
      ? NARROW_RANGE_TOP_PX + (isHovered ? 5 : 4)
      : MARKER_STEM_TOP_PX;
  ctx.beginPath();
  ctx.moveTo(stemX, stemTopPx);
  ctx.lineTo(stemX, heightPx - 1);
  ctx.stroke();
  ctx.restore();

  if (count > 1) {
    drawClusterBadge(ctx, x, count, fill, text, colors.halo, isHovered);
  } else if (cluster.kind === 'bookmark') {
    drawBookmarkHead(ctx, x, fill, colors.halo, isHovered);
  } else if (cluster.kind === 'range') {
    drawNarrowRangeHead(ctx, x, fill, colors.halo, isHovered);
  } else {
    drawAnnotationHead(ctx, x, fill, colors.halo, isHovered);
  }
}

/** Draws wide range bands and top-anchored point/clustered markers onto `ctx`. */
export function drawMinimapOverlayMarkers(
  ctx: CanvasRenderingContext2D,
  projected: ProjectedMinimapMarkers,
  widthPx: number,
  heightPx: number,
  colors: MinimapOverlayColors,
  hoveredTargetId?: string,
): void {
  ctx.save();
  try {
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
    const {rangeBands, clusters} = projected;
    for (let i = 0; i < rangeBands.length; i++) {
      const band = rangeBands[i];
      const isHovered = hoveredTargetId === rangeBandHitTargetId(band);
      const x = Math.round(band.startPx);
      const w = Math.max(2, Math.round(band.endPx) - x);
      ctx.fillStyle = colors.rangeFill;
      ctx.fillRect(x, 0, w, heightPx);
      if (isHovered) ctx.fillRect(x, 0, w, heightPx);
      ctx.fillStyle = colors.range;
      ctx.fillRect(x, 0, w, isHovered ? 3.5 : 2.5);
      ctx.fillRect(x, 0, 1, isHovered ? 8 : 6);
      ctx.fillRect(x + w - 1, 0, 1, isHovered ? 8 : 6);
    }

    let hoveredCluster: ProjectedMarkerCluster | undefined;
    for (let i = 0; i < clusters.length; i++) {
      const cluster = clusters[i];
      if (hoveredTargetId === clusterHitTargetId(cluster)) {
        hoveredCluster = cluster;
        continue;
      }
      drawCluster(ctx, cluster, widthPx, heightPx, colors, false);
    }
    if (hoveredCluster) {
      drawCluster(ctx, hoveredCluster, widthPx, heightPx, colors, true);
    }
  } finally {
    ctx.restore();
  }
}

/** Draws a bottom-anchored indicator for a projected selected timeline event. */
export function drawMinimapSelectedIndicator(
  ctx: CanvasRenderingContext2D,
  projected: ProjectedTimeSpan | undefined,
  widthPx: number,
  heightPx: number,
  colors: MinimapOverlayColors,
): void {
  if (!projected || !(widthPx > 0) || !(heightPx > 0)) {
    return;
  }
  const {startPx, endPx, widthPx: spanPx} = projected;
  const centerX = Math.min(
    Math.max((startPx + endPx) * 0.5, 4),
    Math.max(4, widthPx - 4),
  );

  ctx.save();
  try {
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
    if (spanPx >= MIN_SELECTED_SPAN_WIDTH_PX) {
      const rx = Math.round(startPx);
      const rw = Math.max(MIN_SELECTED_SPAN_WIDTH_PX, Math.round(endPx) - rx);
      ctx.fillStyle = colors.selectedFill;
      ctx.fillRect(rx, 0, rw, heightPx);
      ctx.fillStyle = colors.selected;
      ctx.fillRect(rx, heightPx - 3, rw, 3);
    } else {
      const lineX = Math.round(centerX) + 0.5;
      ctx.save();
      ctx.strokeStyle = colors.selected;
      ctx.globalAlpha = 0.65;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(lineX, 0);
      ctx.lineTo(lineX, heightPx - 6);
      ctx.stroke();
      ctx.restore();
    }

    const baseY = heightPx - 1;
    ctx.beginPath();
    ctx.moveTo(centerX, heightPx - 7.5);
    ctx.lineTo(centerX + 4.5, baseY);
    ctx.lineTo(centerX - 4.5, baseY);
    ctx.closePath();
    ctx.lineWidth = 2;
    ctx.strokeStyle = colors.halo;
    ctx.stroke();
    ctx.fillStyle = colors.selected;
    ctx.fill();
  } finally {
    ctx.restore();
  }
}
