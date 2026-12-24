/**
 * Pure data model and deduplication helpers for annotation and bookmark
 * markers on `KernelMinimap`.
 */

/** Category of an annotation or bookmark marker displayed on the minimap. */
export type MinimapMarkerKind =
  | 'bookmark'
  | 'time_range'
  | 'region'
  | 'view'
  | 'event'
  | 'flow'
  | 'detail_field'
  | 'counter';

/** A single annotation or bookmark projected onto the minimap timeline. */
export interface MinimapAnnotationMarker {
  readonly id: string;
  readonly kind: MinimapMarkerKind;
  /** True for span markers (`time_range`, `region`, `view`). */
  readonly isRange: boolean;
  readonly startUs: number;
  readonly endUs: number;
  /** Concise anchor label (e.g., op name, range label, or bookmark time). */
  readonly label: string;
  /** Optional truncated user note or first reply snippet. */
  readonly previewText: string;
  readonly replyCount: number;
  readonly threadId?: number;
}

/** Lightweight selected-event indicator projected onto the minimap. */
export interface MinimapSelectedIndicator {
  readonly startUs: number;
  readonly endUs: number;
}

/** Microsecond tolerance matching canvas bookmarks and time ranges. */
export const MINIMAP_MARKER_MATCH_TOLERANCE_US = 1e-6;

/** Human-readable display label for a minimap marker kind. */
export function minimapMarkerKindLabel(kind: MinimapMarkerKind): string {
  switch (kind) {
    case 'bookmark':
      return 'Bookmark';
    case 'time_range':
      return 'Time range';
    case 'region':
      return 'Region';
    case 'view':
      return 'View';
    case 'flow':
      return 'Flow';
    case 'detail_field':
      return 'Detail';
    case 'counter':
      return 'Counter';
    case 'event':
      return 'Annotation';
    default: {
      const exhaustive: never = kind;
      return exhaustive;
    }
  }
}

interface NormalizedSpan {
  readonly startUs: number;
  readonly endUs: number;
}

/** Normalizes `[startUs, endUs]` into ascending order, or `undefined` if non-finite. */
function normalizeSpan(
  startUs: number,
  endUs: number,
): NormalizedSpan | undefined {
  if (!Number.isFinite(startUs) || !Number.isFinite(endUs)) return undefined;
  return startUs <= endUs
    ? {startUs, endUs}
    : {startUs: endUs, endUs: startUs};
}

function toleranceBucket(value: number, toleranceUs: number): number {
  // Use 2 * toleranceUs (matching CanvasAnchorIndex) so two values within
  // toleranceUs can never fall more than one bucket apart even when rounding.
  const bucketWidth = toleranceUs * 2;
  return bucketWidth > 0 && Number.isFinite(bucketWidth)
    ? Math.floor(value / bucketWidth)
    : value;
}

function addToBucket<T>(
  buckets: Map<number, T[]>,
  keyUs: number,
  item: T,
  toleranceUs: number,
): void {
  const key = toleranceBucket(keyUs, toleranceUs);
  const list = buckets.get(key);
  if (list) list.push(item);
  else buckets.set(key, [item]);
}

function hasNeighborMatch<T>(
  buckets: Map<number, T[]>,
  keyUs: number,
  toleranceUs: number,
  matches: (item: T) => boolean,
): boolean {
  const key = toleranceBucket(keyUs, toleranceUs);
  const keys =
    toleranceUs > 0 && Number.isFinite(key)
      ? new Set([key - 1, key, key + 1])
      : [key];
  for (const candidateKey of keys) {
    const list = buckets.get(candidateKey);
    if (!list) continue;
    for (let i = 0; i < list.length; i++) {
      if (matches(list[i])) return true;
    }
  }
  return false;
}

/**
 * Merges open annotation markers with standalone canvas bookmarks and time
 * ranges, deduplicating any canvas primitive already represented by an open
 * annotation marker or earlier standalone entry within `toleranceUs`.
 */
export function combineMinimapAnnotationMarkers(
  annotationMarkers: readonly MinimapAnnotationMarker[],
  canvasBookmarks: readonly number[],
  canvasRanges: ReadonlyArray<{readonly startUs: number; readonly endUs: number}>,
  formatBookmarkLabel: (timeUs: number) => string,
  formatRangeLabel: (startUs: number, endUs: number) => string,
  toleranceUs = MINIMAP_MARKER_MATCH_TOLERANCE_US,
): MinimapAnnotationMarker[] {
  const tol = Number.isFinite(toleranceUs) && toleranceUs > 0 ? toleranceUs : 0;
  const result: MinimapAnnotationMarker[] = [];
  const bookmarkBuckets = new Map<number, number[]>();
  const rangeBuckets = new Map<number, NormalizedSpan[]>();

  for (const marker of annotationMarkers) {
    const span = normalizeSpan(marker.startUs, marker.endUs);
    if (!span) continue;
    const normalized =
      span.startUs === marker.startUs && span.endUs === marker.endUs
        ? marker
        : {...marker, startUs: span.startUs, endUs: span.endUs};
    result.push(normalized);
    if (normalized.kind === 'bookmark') {
      addToBucket(bookmarkBuckets, span.startUs, span.startUs, tol);
    } else if (normalized.kind === 'time_range') {
      addToBucket(rangeBuckets, span.startUs, span, tol);
    }
  }

  for (const timeUs of canvasBookmarks) {
    if (!Number.isFinite(timeUs)) continue;
    if (
      hasNeighborMatch(
        bookmarkBuckets,
        timeUs,
        tol,
        (t) => Math.abs(t - timeUs) <= tol,
      )
    ) {
      continue;
    }
    addToBucket(bookmarkBuckets, timeUs, timeUs, tol);
    result.push({
      id: `bookmark:${timeUs}`,
      kind: 'bookmark',
      isRange: false,
      startUs: timeUs,
      endUs: timeUs,
      label: formatBookmarkLabel(timeUs),
      previewText: '',
      replyCount: 0,
    });
  }

  for (const range of canvasRanges) {
    const span = normalizeSpan(range.startUs, range.endUs);
    if (!span || !(span.endUs > span.startUs)) continue;
    if (
      hasNeighborMatch(
        rangeBuckets,
        span.startUs,
        tol,
        (r) =>
          Math.abs(r.startUs - span.startUs) <= tol &&
          Math.abs(r.endUs - span.endUs) <= tol,
      )
    ) {
      continue;
    }
    addToBucket(rangeBuckets, span.startUs, span, tol);
    result.push({
      id: `time_range:${span.startUs}:${span.endUs}`,
      kind: 'time_range',
      isRange: true,
      startUs: span.startUs,
      endUs: span.endUs,
      label: formatRangeLabel(span.startUs, span.endUs),
      previewText: '',
      replyCount: 0,
    });
  }

  return result;
}

/** Minimum projected pixel width to render a range marker as a span band. */
export const MIN_RANGE_BAND_WIDTH_PX = 4;
/** Minimum projected pixel width to render a selected event as a span bar. */
export const MIN_SELECTED_SPAN_WIDTH_PX = 3;
/** Horizontal pixel proximity within which point/narrow markers cluster. */
export const MARKER_CLUSTER_RADIUS_PX = 6;
/** Hit-test tolerance in CSS pixels for hovering or clicking a pin/cluster. */
export const MARKER_HIT_TOLERANCE_PX = 7;
const RANGE_BAND_HIT_PADDING_PX = 2;
/** Shared badge/marker geometry used by both canvas rendering and hit-testing. */
const CLUSTER_BADGE_WIDTH_PX = 13;
const CLUSTER_BADGE_WIDE_WIDTH_PX = 16;
const CLUSTER_BADGE_HOVER_EXTRA_PX = 2;
/** Hovered bookmark diamond radius in CSS pixels (shared with renderer). */
export const BOOKMARK_HOVER_RADIUS_PX = 5.5;
/** Hovered annotation dot radius in CSS pixels (shared with renderer). */
export const ANNOTATION_HOVER_RADIUS_PX = 5;
/** Hovered narrow-range half-width in CSS pixels (shared with renderer). */
export const NARROW_RANGE_HOVER_HALF_WIDTH_PX = 4.5;
/** Unhovered marker halo stroke width in CSS pixels (shared with renderer). */
export const MARKER_HALO_LINE_WIDTH_PX = 2;
/** Hovered marker halo stroke width in CSS pixels (shared with renderer). */
export const MARKER_HOVER_HALO_LINE_WIDTH_PX = 2.5;
const MARKER_MAX_SINGLE_HALF_WIDTH_PX = Math.max(
  BOOKMARK_HOVER_RADIUS_PX,
  ANNOTATION_HOVER_RADIUS_PX,
  NARROW_RANGE_HOVER_HALF_WIDTH_PX + 1,
);

/** Visual width in CSS pixels of a multi-marker cluster badge. */
export function clusterBadgeWidthPx(count: number, isHovered: boolean): number {
  return (
    (count > 9 ? CLUSTER_BADGE_WIDE_WIDTH_PX : CLUSTER_BADGE_WIDTH_PX) +
    (isHovered ? CLUSTER_BADGE_HOVER_EXTRA_PX : 0)
  );
}

/** Edge clamping margin in CSS pixels so markers and badges stay inside the track. */
export function markerClampMarginPx(count: number, isHovered: boolean): number {
  const haloHalf =
    (isHovered ? MARKER_HOVER_HALO_LINE_WIDTH_PX : MARKER_HALO_LINE_WIDTH_PX) *
    0.5;
  if (count > 1) {
    return Math.ceil(clusterBadgeWidthPx(count, isHovered) * 0.5 + haloHalf);
  }
  return Math.ceil(MARKER_MAX_SINGLE_HALF_WIDTH_PX + haloHalf);
}

/** Returns the rendered horizontal center after clamping inside `[0, trackWidthPx]`. */
export function clampClusterCenterX(
  xPx: number,
  count: number,
  trackWidthPx: number,
  isHovered: boolean,
): number {
  const margin = markerClampMarginPx(count, isHovered);
  const clampedMin = Math.min(margin, trackWidthPx * 0.5);
  const clampedMax = Math.max(trackWidthPx - margin, trackWidthPx * 0.5);
  return Math.min(Math.max(xPx, clampedMin), clampedMax);
}

/** Visual classification of a projected point marker or cluster. */
export type ProjectedClusterKind =
  | 'bookmark'
  | 'annotation'
  | 'range'
  | 'mixed';

/** A projected point marker or pixel-clustered group of dense markers. */
export interface ProjectedMarkerCluster {
  readonly id: string;
  readonly xPx: number;
  readonly leftPercent: number;
  readonly kind: ProjectedClusterKind;
  readonly markers: readonly MinimapAnnotationMarker[];
}

/** A wide range annotation projected as a horizontal span band. */
export interface ProjectedRangeBand {
  readonly id: string;
  readonly startPx: number;
  readonly endPx: number;
  readonly widthPx: number;
  readonly leftPercent: number;
  readonly widthPercent: number;
  readonly marker: MinimapAnnotationMarker;
}

/** Result of projecting all markers onto a track of width `trackWidthPx`. */
export interface ProjectedMinimapMarkers {
  readonly clusters: readonly ProjectedMarkerCluster[];
  /**
   * Wide range bands ordered widest-first (ties broken by `startPx`) so
   * narrower overlapping bands paint on top and stay visible/clickable.
   */
  readonly rangeBands: readonly ProjectedRangeBand[];
  /** Track width in CSS pixels used during projection (for edge-clamp hit-testing). */
  readonly trackWidthPx?: number;
}

/** Hit-test result when the pointer is over an overlay marker or cluster. */
export type MinimapOverlayHitTarget =
  | {readonly type: 'cluster'; readonly cluster: ProjectedMarkerCluster}
  | {readonly type: 'range'; readonly band: ProjectedRangeBand};

/** Shared empty projection to avoid allocations when no markers are visible. */
export const EMPTY_PROJECTED_MARKERS: ProjectedMinimapMarkers = Object.freeze({
  clusters: Object.freeze([]),
  rangeBands: Object.freeze([]),
  trackWidthPx: 0,
});

/** Returns the stable overlay target key for a projected point/cluster. */
export function clusterHitTargetId(
  cluster: Pick<ProjectedMarkerCluster, 'id'>,
): string {
  return `cluster:${cluster.id}`;
}

/** Returns the stable overlay target key for a projected range band. */
export function rangeBandHitTargetId(
  band: Pick<ProjectedRangeBand, 'id'>,
): string {
  return `range:${band.id}`;
}

interface ProjectedPoint {
  readonly xPx: number;
  readonly startUs: number;
  readonly marker: MinimapAnnotationMarker;
}

/** Classifies a single marker into its non-mixed cluster kind. */
export function minimapMarkerClusterKind(
  marker: MinimapAnnotationMarker,
): Exclude<ProjectedClusterKind, 'mixed'> {
  if (marker.kind === 'bookmark') return 'bookmark';
  return marker.isRange ? 'range' : 'annotation';
}

function classifyClusterKind(
  markers: readonly MinimapAnnotationMarker[],
): ProjectedClusterKind {
  let hasBookmark = false;
  let hasRange = false;
  let hasAnnotation = false;
  for (const m of markers) {
    const kind = minimapMarkerClusterKind(m);
    if (kind === 'bookmark') hasBookmark = true;
    else if (kind === 'range') hasRange = true;
    else hasAnnotation = true;
  }
  const distinct =
    (hasBookmark ? 1 : 0) + (hasRange ? 1 : 0) + (hasAnnotation ? 1 : 0);
  if (distinct > 1) return 'mixed';
  if (hasBookmark) return 'bookmark';
  return hasRange ? 'range' : 'annotation';
}

/**
 * Greedily groups sorted projected points into bounded-span clusters: a point
 * joins the active cluster while it is within `clusterRadiusPx` of the previous
 * point and within `2 * clusterRadiusPx` of the cluster's first point.
 */
function clusterProjectedPoints(
  points: readonly ProjectedPoint[],
  clusterRadiusPx: number,
  trackWidthPx: number,
): ProjectedMarkerCluster[] {
  const clusters: ProjectedMarkerCluster[] = [];
  const maxSpanPx = Math.max(0, clusterRadiusPx * 2);
  for (let i = 0; i < points.length; ) {
    const first = points[i];
    const group: MinimapAnnotationMarker[] = [first.marker];
    let lastPx = first.xPx;
    let j = i + 1;
    while (
      j < points.length &&
      points[j].xPx - lastPx <= clusterRadiusPx &&
      points[j].xPx - first.xPx <= maxSpanPx
    ) {
      group.push(points[j].marker);
      lastPx = points[j].xPx;
      j++;
    }
    // Use the span midpoint so every member stays within `clusterRadiusPx` of
    // `xPx` and right-skewed clusters cannot drift into the following cluster.
    const xPx = (first.xPx + lastPx) * 0.5;
    clusters.push({
      id:
        group.length === 1
          ? group[0].id
          : `cluster:${group[0].id}:${group.length}`,
      xPx,
      leftPercent: (xPx / trackWidthPx) * 100,
      kind: classifyClusterKind(group),
      markers: group,
    });
    i = j;
  }
  return mergeEdgeClampedClusters(clusters, clusterRadiusPx, trackWidthPx);
}

/**
 * Merges adjacent clusters whose edge-clamped visual centers fall within
 * `clusterRadiusPx`, so edge markers shifted inward by `clampClusterCenterX`
 * combine into a clickable cluster badge instead of occluding each other.
 */
function mergeEdgeClampedClusters(
  clusters: readonly ProjectedMarkerCluster[],
  clusterRadiusPx: number,
  trackWidthPx: number,
): ProjectedMarkerCluster[] {
  if (clusters.length <= 1 || clusterRadiusPx <= 0 || !(trackWidthPx > 0)) {
    return [...clusters];
  }
  const merged: ProjectedMarkerCluster[] = [clusters[0]];
  for (let i = 1; i < clusters.length; i++) {
    let current = clusters[i];
    while (merged.length > 0) {
      const prev = merged[merged.length - 1];
      const prevClampedX = clampClusterCenterX(
        prev.xPx,
        prev.markers.length,
        trackWidthPx,
        false,
      );
      const curClampedX = clampClusterCenterX(
        current.xPx,
        current.markers.length,
        trackWidthPx,
        false,
      );
      if (Math.abs(curClampedX - prevClampedX) > clusterRadiusPx) {
        break;
      }
      const combinedMarkers = [...prev.markers, ...current.markers];
      const combinedX = (prevClampedX + curClampedX) * 0.5;
      current = {
        id: `cluster:${combinedMarkers[0].id}:${combinedMarkers.length}`,
        xPx: combinedX,
        leftPercent: (combinedX / trackWidthPx) * 100,
        kind: classifyClusterKind(combinedMarkers),
        markers: combinedMarkers,
      };
      merged.pop();
    }
    merged.push(current);
  }
  return merged;
}

/** Pixel span projected onto `[0, trackWidthPx]` from a time interval. */
export interface ProjectedTimeSpan {
  readonly startPx: number;
  readonly endPx: number;
  readonly widthPx: number;
}

/**
 * Projects `[startUs, endUs]` onto `[0, trackWidthPx]` within
 * `[dataStartUs, dataEndUs]`, clamping partially overlapping spans and
 * returning `undefined` when out of bounds or invalid.
 */
export function projectTimeSpanToPx(
  startUs: number,
  endUs: number,
  dataStartUs: number,
  dataEndUs: number,
  trackWidthPx: number,
): ProjectedTimeSpan | undefined {
  const totalSpan = dataEndUs - dataStartUs;
  if (
    !(totalSpan > 0) ||
    !Number.isFinite(totalSpan) ||
    !(trackWidthPx > 0) ||
    !Number.isFinite(trackWidthPx)
  ) {
    return undefined;
  }
  const span = normalizeSpan(startUs, endUs);
  if (!span) return undefined;
  if (
    span.endUs < dataStartUs - MINIMAP_MARKER_MATCH_TOLERANCE_US ||
    span.startUs > dataEndUs + MINIMAP_MARKER_MATCH_TOLERANCE_US
  ) {
    return undefined;
  }
  const clampedStartUs = Math.min(Math.max(span.startUs, dataStartUs), dataEndUs);
  const clampedEndUs = Math.min(Math.max(span.endUs, dataStartUs), dataEndUs);
  const startPx = ((clampedStartUs - dataStartUs) / totalSpan) * trackWidthPx;
  const endPx = ((clampedEndUs - dataStartUs) / totalSpan) * trackWidthPx;
  return {startPx, endPx, widthPx: endPx - startPx};
}

/** Projects markers onto `[dataStartUs, dataEndUs]` with bounded pixel clustering. */
export function projectMinimapMarkers(
  markers: readonly MinimapAnnotationMarker[],
  dataStartUs: number,
  dataEndUs: number,
  trackWidthPx: number,
  clusterRadiusPx = MARKER_CLUSTER_RADIUS_PX,
): ProjectedMinimapMarkers {
  const totalSpan = dataEndUs - dataStartUs;
  if (
    markers.length === 0 ||
    !(totalSpan > 0) ||
    !Number.isFinite(totalSpan) ||
    !(trackWidthPx > 0) ||
    !Number.isFinite(trackWidthPx)
  ) {
    return EMPTY_PROJECTED_MARKERS;
  }
  const rangeBands: ProjectedRangeBand[] = [];
  const points: ProjectedPoint[] = [];
  for (const marker of markers) {
    const projected = projectTimeSpanToPx(
      marker.startUs,
      marker.endUs,
      dataStartUs,
      dataEndUs,
      trackWidthPx,
    );
    if (!projected) continue;
    const {startPx, endPx, widthPx} = projected;
    if (marker.isRange && widthPx >= MIN_RANGE_BAND_WIDTH_PX) {
      rangeBands.push({
        id: marker.id,
        startPx,
        endPx,
        widthPx,
        leftPercent: (startPx / trackWidthPx) * 100,
        widthPercent: (widthPx / trackWidthPx) * 100,
        marker,
      });
    } else {
      points.push({
        xPx: (startPx + endPx) * 0.5,
        startUs: Math.min(marker.startUs, marker.endUs),
        marker,
      });
    }
  }
  if (rangeBands.length === 0 && points.length === 0) {
    return EMPTY_PROJECTED_MARKERS;
  }
  // Draw wider bands underneath narrower overlapping bands.
  rangeBands.sort((a, b) => b.widthPx - a.widthPx || a.startPx - b.startPx);
  points.sort(
    (a, b) =>
      a.xPx - b.xPx ||
      a.startUs - b.startUs ||
      a.marker.id.localeCompare(b.marker.id),
  );
  return {
    clusters: clusterProjectedPoints(points, clusterRadiusPx, trackWidthPx),
    rangeBands,
    trackWidthPx,
  };
}

/** Optional settings for `hitTestMinimapMarkers`. */
export interface HitTestMinimapMarkersOptions {
  /**
   * Horizontal hit-test tolerance in CSS pixels. Defaults to
   * `MARKER_HIT_TOLERANCE_PX` (widened to the unhovered badge half-width for
   * multi-marker badges when omitted).
   */
  readonly tolerancePx?: number;
  /** Whether to fall back to range bands when no pin/cluster matches. */
  readonly includeRangeBands?: boolean;
}

/**
 * Hit-tests nearest pin/cluster within `tolerancePx`, then narrowest range band
 * when `includeRangeBands` is true.
 */
export function hitTestMinimapMarkers(
  projected: ProjectedMinimapMarkers,
  pointerX: number,
  options: HitTestMinimapMarkersOptions = {},
): MinimapOverlayHitTarget | undefined {
  if (!Number.isFinite(pointerX)) return undefined;
  const {tolerancePx, includeRangeBands = true} = options;
  const trackWidthPx = projected.trackWidthPx ?? 0;
  let bestCluster: ProjectedMarkerCluster | undefined;
  let bestDist = Infinity;
  for (const cluster of projected.clusters) {
    const count = cluster.markers.length;
    const centerX =
      trackWidthPx > 0
        ? clampClusterCenterX(cluster.xPx, count, trackWidthPx, false)
        : cluster.xPx;
    const badgeHalfWidthPx =
      count > 1 ? clusterBadgeWidthPx(count, false) * 0.5 : 0;
    const hitRadiusPx =
      tolerancePx !== undefined
        ? tolerancePx
        : Math.max(MARKER_HIT_TOLERANCE_PX, badgeHalfWidthPx);
    const dist = Math.abs(centerX - pointerX);
    if (dist <= hitRadiusPx && dist <= bestDist) {
      bestCluster = cluster;
      bestDist = dist;
    }
  }
  if (bestCluster) return {type: 'cluster', cluster: bestCluster};
  if (!includeRangeBands) return undefined;
  let narrowest: ProjectedRangeBand | undefined;
  for (const band of projected.rangeBands) {
    if (
      pointerX >= band.startPx - RANGE_BAND_HIT_PADDING_PX &&
      pointerX <= band.endPx + RANGE_BAND_HIT_PADDING_PX &&
      (!narrowest || band.widthPx <= narrowest.widthPx)
    ) {
      narrowest = band;
    }
  }
  return narrowest ? {type: 'range', band: narrowest} : undefined;
}

/** Returns a stable identity key for a hit target (or `undefined`). */
export function getOverlayHitTargetId(
  target: MinimapOverlayHitTarget | undefined,
): string | undefined {
  if (!target) return undefined;
  return target.type === 'cluster'
    ? clusterHitTargetId(target.cluster)
    : rangeBandHitTargetId(target.band);
}
