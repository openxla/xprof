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
