/**
 * @license
 * Copyright 2026 The OpenXLA Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import {
  type AnnotationAnchor,
  bookmarksMatch,
  CANVAS_MATCH_TOLERANCE_US,
  type CanvasBookmarkInput,
  type CommentAnchorEvent,
  type CommentReply,
  type CommentsChangeEvent,
  type CommentThread,
  isCanvasAnchor,
  normalizeCanvasTimeRange,
  rangesMatch,
} from './comments_panel';

/** Bounds of one selected time range on the timeline canvas, in microseconds. */
export interface UndoTimeRange {
  readonly startUs: number;
  readonly endUs: number;
}

/** Canvas overlays mirrored by the host between user edits. */
export interface CanvasMirror {
  readonly ranges: readonly UndoTimeRange[];
  readonly bookmarks: readonly number[];
}

/**
 * Atomic snapshot of user-authored canvas overlays and Annotations threads
 * restored together by unified undo and redo.
 *
 * `bookmarks` are normalized to ascending timestamp order when cloned or
 * compared, matching `Timeline::SetBookmarksSilent`.
 */
export interface TraceUndoSnapshot extends CanvasMirror {
  readonly threads: readonly CommentThread[];
}

function compareNumbers(a: number, b: number): number {
  return a - b;
}

/** Returns the finite bookmark timestamps in ascending order. */
export function normalizeUndoBookmarks(
  bookmarks: readonly number[],
): readonly number[] {
  return bookmarks.filter(Number.isFinite).sort(compareNumbers);
}

/** Default maximum number of chronological edits retained for undo/redo. */
export const DEFAULT_MAX_TRACE_UNDO_STEPS = 50;

/** Applies a panel edit without mutating overlays from the previous snapshot. */
export function canvasAfterCommentsChange(
  before: CanvasMirror,
  {deletedAnchor, resolvedAnchor}: CommentsChangeEvent,
): CanvasMirror {
  const deleted = isCanvasAnchor(deletedAnchor);
  const anchor = deleted ? deletedAnchor : resolvedAnchor?.anchor;
  const remove = deleted || resolvedAnchor?.resolved;
  const {ranges, bookmarks} = before;
  if (anchor?.kind === 'time_range') {
    return {
      ranges: remove
        ? ranges.filter((range) => !rangesMatch(range, anchor))
        : addCanvasRangeToMirror(ranges, anchor),
      bookmarks,
    };
  }
  if (anchor?.kind === 'bookmark') {
    return {
      ranges,
      bookmarks: remove
        ? bookmarks.filter((timeUs) => !bookmarksMatch({timeUs}, anchor))
        : addCanvasBookmarkToMirror(bookmarks, anchor),
    };
  }
  return before;
}

function addCanvasRangeToMirror(
  ranges: readonly UndoTimeRange[],
  range: UndoTimeRange,
): readonly UndoTimeRange[] {
  if (!Number.isFinite(range.startUs) || !Number.isFinite(range.endUs)) {
    return ranges;
  }
  const target = normalizeCanvasTimeRange(range);
  if (target.endUs <= target.startUs) return ranges;
  return ranges.some((existing) => rangesMatch(existing, target))
    ? ranges
    : [...ranges, target];
}

function addCanvasBookmarkToMirror(
  bookmarks: readonly number[],
  target: CanvasBookmarkInput,
): readonly number[] {
  if (!Number.isFinite(target.timeUs)) return bookmarks;
  if (bookmarks.some((timeUs) => bookmarksMatch({timeUs}, target))) {
    return bookmarks;
  }
  return normalizeUndoBookmarks([...bookmarks, target.timeUs]);
}

function timesClose(a: number, b: number): boolean {
  return (
    Number.isFinite(a) &&
    Number.isFinite(b) &&
    Math.abs(a - b) <= CANVAS_MATCH_TOLERANCE_US
  );
}

function numbersEqual(a: number | undefined, b: number | undefined): boolean {
  return Object.is(a, b);
}

function sortedBookmarks(bookmarks: readonly number[]): readonly number[] {
  for (let i = 1; i < bookmarks.length; i++) {
    if (bookmarks[i] < bookmarks[i - 1]) {
      return [...bookmarks].sort(compareNumbers);
    }
  }
  return bookmarks;
}

function cloneSnapshot(snapshot: TraceUndoSnapshot): TraceUndoSnapshot {
  return {
    ranges: structuredClone(snapshot.ranges),
    bookmarks: [...snapshot.bookmarks].sort(compareNumbers),
    threads: structuredClone(snapshot.threads),
  };
}

function anchorEventEqual(
  a: CommentAnchorEvent | undefined,
  b: CommentAnchorEvent | undefined,
): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.name === b.name &&
    numbersEqual(a.startUs, b.startUs) &&
    numbersEqual(a.durationUs, b.durationUs) &&
    numbersEqual(a.pid, b.pid) &&
    a.trackName === b.trackName
  );
}

function assertNever(value: never): never {
  throw new Error(`Unexpected annotation anchor kind: ${String(value)}`);
}

function anchorEqual(
  a: AnnotationAnchor | undefined,
  b: AnnotationAnchor | undefined,
): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  switch (a.kind) {
    case 'event':
      return b.kind === 'event' && anchorEventEqual(a.event, b.event);
    case 'time_range':
      return (
        b.kind === 'time_range' &&
        numbersEqual(a.startUs, b.startUs) &&
        numbersEqual(a.endUs, b.endUs)
      );
    case 'view':
      return (
        b.kind === 'view' &&
        numbersEqual(a.startUs, b.startUs) &&
        numbersEqual(a.endUs, b.endUs)
      );
    case 'bookmark':
      return b.kind === 'bookmark' && numbersEqual(a.timeUs, b.timeUs);
    case 'flow':
      return (
        b.kind === 'flow' &&
        a.direction === b.direction &&
        anchorEventEqual(a.fromEvent, b.fromEvent) &&
        anchorEventEqual(a.toEvent, b.toEvent)
      );
    case 'detail_field':
      return (
        b.kind === 'detail_field' &&
        a.field === b.field &&
        a.snippet === b.snippet &&
        anchorEventEqual(a.event, b.event)
      );
    case 'region':
      return (
        b.kind === 'region' &&
        numbersEqual(a.startUs, b.startUs) &&
        numbersEqual(a.endUs, b.endUs) &&
        numbersEqual(a.eventCount, b.eventCount)
      );
    case 'counter':
      return (
        b.kind === 'counter' &&
        a.name === b.name &&
        numbersEqual(a.timeUs, b.timeUs) &&
        numbersEqual(a.value, b.value) &&
        a.valueFormatted === b.valueFormatted &&
        numbersEqual(a.pid, b.pid)
      );
    default:
      return assertNever(a);
  }
}

function repliesEqual(
  a: readonly CommentReply[],
  b: readonly CommentReply[],
): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const ra = a[i];
    const rb = b[i];
    if (ra === rb) continue;
    if (
      ra.id !== rb.id ||
      ra.author !== rb.author ||
      !numbersEqual(ra.createdAtMs, rb.createdAtMs) ||
      ra.text !== rb.text
    ) {
      return false;
    }
  }
  return true;
}

/** Returns whether two annotation thread lists have identical contents. */
export function threadsEqual(
  a: readonly CommentThread[],
  b: readonly CommentThread[],
): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const ta = a[i];
    const tb = b[i];
    if (ta === tb) continue;
    if (
      ta.id !== tb.id ||
      ta.author !== tb.author ||
      ta.initials !== tb.initials ||
      !numbersEqual(ta.createdAtMs, tb.createdAtMs) ||
      ta.anchorOp !== tb.anchorOp ||
      ta.text !== tb.text ||
      ta.resolved !== tb.resolved ||
      !anchorEventEqual(ta.anchorEvent, tb.anchorEvent) ||
      !anchorEqual(ta.anchor, tb.anchor) ||
      !repliesEqual(ta.replies, tb.replies)
    ) {
      return false;
    }
  }
  return true;
}

/** Returns whether two canvas time-range lists match within microsecond tolerance. */
export function undoTimeRangesEqual(
  a: readonly UndoTimeRange[],
  b: readonly UndoTimeRange[],
): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (
      !timesClose(a[i].startUs, b[i].startUs) ||
      !timesClose(a[i].endUs, b[i].endUs)
    ) {
      return false;
    }
  }
  return true;
}

/** Returns whether two canvas bookmark lists match within microsecond tolerance. */
export function undoBookmarksEqual(
  a: readonly number[],
  b: readonly number[],
): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  const sortedA = sortedBookmarks(a);
  const sortedB = sortedBookmarks(b);
  for (let i = 0; i < sortedA.length; i++) {
    if (!timesClose(sortedA[i], sortedB[i])) {
      return false;
    }
  }
  return true;
}

/** Returns whether two snapshots represent the same ranges, bookmarks, and threads. */
export function snapshotsEqual(
  a: TraceUndoSnapshot,
  b: TraceUndoSnapshot,
): boolean {
  if (a === b) return true;
  return (
    undoTimeRangesEqual(a.ranges, b.ranges) &&
    undoBookmarksEqual(a.bookmarks, b.bookmarks) &&
    threadsEqual(a.threads, b.threads)
  );
}

/** Flattens time ranges into `[start0, end0, start1, end1, ...]` for embind. */
export function flattenUndoTimeRanges(
  ranges: readonly UndoTimeRange[],
): number[] {
  const flat: number[] = [];
  for (const r of ranges) {
    flat.push(r.startUs, r.endUs);
  }
  return flat;
}

/**
 * Bounded chronological undo/redo stack unifying canvas time ranges, bookmarks,
 * and Annotations panel threads.
 */
export class TraceUndoStack {
  private readonly undoEntries: TraceUndoSnapshot[] = [];
  private readonly redoEntries: TraceUndoSnapshot[] = [];
  private readonly maxSteps: number;

  constructor(maxSteps = DEFAULT_MAX_TRACE_UNDO_STEPS) {
    this.maxSteps = Number.isFinite(maxSteps)
      ? Math.max(0, Math.floor(maxSteps))
      : 0;
  }

  get canUndo(): boolean {
    return this.undoEntries.length > 0;
  }

  get canRedo(): boolean {
    return this.redoEntries.length > 0;
  }

  get undoCount(): number {
    return this.undoEntries.length;
  }

  get redoCount(): number {
    return this.redoEntries.length;
  }

  /**
   * Records a transition from `before` to `after`. Ignores no-op transitions
   * and discards any pending redo branch.
   */
  record(before: TraceUndoSnapshot, after: TraceUndoSnapshot): boolean {
    if (this.maxSteps <= 0 || snapshotsEqual(before, after)) return false;
    if (this.undoEntries.length >= this.maxSteps) {
      this.undoEntries.shift();
    }
    this.undoEntries.push(cloneSnapshot(before));
    this.redoEntries.length = 0;
    return true;
  }

  /**
   * Steps back one edit by pushing `current` onto redo and returning the
   * prior snapshot to restore, or `null` if the undo stack is empty.
   */
  undo(current: TraceUndoSnapshot): TraceUndoSnapshot | null {
    return this.stepHistory(this.undoEntries, this.redoEntries, current);
  }

  /**
   * Steps forward one undone edit by pushing `current` onto undo and returning
   * the next snapshot to restore, or `null` if the redo stack is empty.
   */
  redo(current: TraceUndoSnapshot): TraceUndoSnapshot | null {
    return this.stepHistory(this.redoEntries, this.undoEntries, current);
  }

  clear(): void {
    this.undoEntries.length = 0;
    this.redoEntries.length = 0;
  }

  private stepHistory(
    from: TraceUndoSnapshot[],
    to: TraceUndoSnapshot[],
    current: TraceUndoSnapshot,
  ): TraceUndoSnapshot | null {
    const target = from.pop();
    if (!target) return null;
    // `record()` caps `undoEntries` at `maxSteps` and clears `redoEntries`, so
    // `undoEntries.length + redoEntries.length <= maxSteps` always holds here.
    to.push(cloneSnapshot(current));
    return target;
  }
}
