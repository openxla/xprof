/**
 * Pure data model and deduplication helpers for annotation and bookmark
 * markers on `KernelMinimap`.
 */

import {
  CANVAS_MATCH_TOLERANCE_US,
  normalizeCanvasTimeRange,
  type TimeSpan,
  TimeToleranceIndex,
} from 'org_xprof/frontend/app/components/trace_viewer_container/canvas_match';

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
export const MINIMAP_MARKER_MATCH_TOLERANCE_US = CANVAS_MATCH_TOLERANCE_US;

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

/** Normalizes `[startUs, endUs]` into ascending order, or `undefined` if non-finite. */
function normalizeSpan(startUs: number, endUs: number): TimeSpan | undefined {
  if (!Number.isFinite(startUs) || !Number.isFinite(endUs)) return undefined;
  return normalizeCanvasTimeRange({startUs, endUs});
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
  const bookmarkIndex = new TimeToleranceIndex<number>(tol);
  const rangeIndex = new TimeToleranceIndex<TimeSpan>(tol);

  for (const marker of annotationMarkers) {
    const span = normalizeSpan(marker.startUs, marker.endUs);
    if (!span) continue;
    const normalized =
      span.startUs === marker.startUs && span.endUs === marker.endUs
        ? marker
        : {...marker, startUs: span.startUs, endUs: span.endUs};
    result.push(normalized);
    if (normalized.kind === 'bookmark') {
      bookmarkIndex.add(span.startUs, span.startUs);
    } else if (normalized.kind === 'time_range') {
      rangeIndex.add(span.startUs, span);
    }
  }

  for (const timeUs of canvasBookmarks) {
    if (!Number.isFinite(timeUs)) continue;
    if (bookmarkIndex.has(timeUs, (t) => Math.abs(t - timeUs) <= tol)) {
      continue;
    }
    bookmarkIndex.add(timeUs, timeUs);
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
      rangeIndex.has(
        span.startUs,
        (r) =>
          Math.abs(r.startUs - span.startUs) <= tol &&
          Math.abs(r.endUs - span.endUs) <= tol,
      )
    ) {
      continue;
    }
    rangeIndex.add(span.startUs, span);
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
/** Horizontal pixel proximity within which point/narrow markers cluster. */
export const MARKER_CLUSTER_RADIUS_PX = 6;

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
}

/** Shared empty projection to avoid allocations when no markers are visible. */
export const EMPTY_PROJECTED_MARKERS: ProjectedMinimapMarkers = Object.freeze({
  clusters: Object.freeze([]),
  rangeBands: Object.freeze([]),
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

function classifyClusterKind(
  markers: readonly MinimapAnnotationMarker[],
): ProjectedClusterKind {
  let hasBookmark = false;
  let hasRange = false;
  let hasAnnotation = false;
  for (const m of markers) {
    if (m.kind === 'bookmark') hasBookmark = true;
    else if (m.isRange) hasRange = true;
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
  return clusters;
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
    const span = normalizeSpan(marker.startUs, marker.endUs);
    if (!span) continue;
    if (
      span.endUs < dataStartUs - MINIMAP_MARKER_MATCH_TOLERANCE_US ||
      span.startUs > dataEndUs + MINIMAP_MARKER_MATCH_TOLERANCE_US
    ) {
      continue;
    }
    const clampedStartUs = Math.min(Math.max(span.startUs, dataStartUs), dataEndUs);
    const clampedEndUs = Math.min(Math.max(span.endUs, dataStartUs), dataEndUs);
    const startPx = ((clampedStartUs - dataStartUs) / totalSpan) * trackWidthPx;
    const endPx = ((clampedEndUs - dataStartUs) / totalSpan) * trackWidthPx;
    const widthPx = endPx - startPx;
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
      points.push({xPx: (startPx + endPx) * 0.5, startUs: span.startUs, marker});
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
  };
}
