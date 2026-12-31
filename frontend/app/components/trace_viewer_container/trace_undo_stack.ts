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
  anchorEqual,
  anchorEventEqual,
  type AnnotationAnchor,
  assertNeverAnchor,
  bookmarksMatch,
  CANVAS_MATCH_TOLERANCE_US,
  type CanvasBookmarkInput,
  type CommentAnchorEvent,
  type CommentReply,
  type CommentsChangeEvent,
  type CommentThread,
  getThreadAnchor,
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
/** Default maximum estimated memory retained by the undo/redo stack (4 MiB). */
export const DEFAULT_MAX_TRACE_UNDO_BYTES = 4 * 1024 * 1024;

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

/**
 * Returns the marks of `target`, and those of `current` that an open thread in
 * `threads` still belongs to. Without its mark, the thread would be left behind
 * when only another tab has kept it.
 */
export function keepAnnotatedMarks(
  target: CanvasMirror,
  current: CanvasMirror,
  threads: readonly CommentThread[],
): CanvasMirror {
  let {ranges, bookmarks} = target;
  for (const thread of threads) {
    if (thread.resolved) continue;
    const anchor = getThreadAnchor(thread);
    if (anchor?.kind === 'time_range') {
      if (current.ranges.some((range) => rangesMatch(range, anchor))) {
        ranges = addCanvasRangeToMirror(ranges, anchor);
      }
    } else if (anchor?.kind === 'bookmark') {
      if (
        current.bookmarks.some((timeUs) => bookmarksMatch({timeUs}, anchor))
      ) {
        bookmarks = addCanvasBookmarkToMirror(bookmarks, anchor);
      }
    }
  }
  return {ranges, bookmarks};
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
      !numbersEqual(ra.updatedAtMs, rb.updatedAtMs) ||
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
      !numbersEqual(ta.updatedAtMs, tb.updatedAtMs) ||
      ta.version !== tb.version ||
      ta.anchorOp !== tb.anchorOp ||
      ta.text !== tb.text ||
      ta.resolved !== tb.resolved ||
      ta.resolvedBy !== tb.resolvedBy ||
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

function estimateStringBytes(value: string | undefined): number {
  return value ? value.length * 2 + 16 : 0;
}

function estimateAnchorEventBytes(
  event: CommentAnchorEvent | undefined,
): number {
  if (!event) return 0;
  return (
    64 + estimateStringBytes(event.name) + estimateStringBytes(event.trackName)
  );
}

function estimateAnchorBytes(anchor: AnnotationAnchor | undefined): number {
  if (!anchor) return 0;
  switch (anchor.kind) {
    case 'event':
      return 32 + estimateAnchorEventBytes(anchor.event);
    case 'time_range':
    case 'view':
    case 'bookmark':
    case 'region':
      return 64;
    case 'flow':
      return (
        48 +
        estimateAnchorEventBytes(anchor.fromEvent) +
        estimateAnchorEventBytes(anchor.toEvent)
      );
    case 'detail_field':
      return (
        48 +
        estimateAnchorEventBytes(anchor.event) +
        estimateStringBytes(anchor.field) +
        estimateStringBytes(anchor.snippet)
      );
    case 'counter':
      return (
        64 +
        estimateStringBytes(anchor.name) +
        estimateStringBytes(anchor.valueFormatted)
      );
    default:
      return assertNeverAnchor(anchor);
  }
}

/** Estimates in-memory footprint of an undo snapshot without serializing it. */
export function estimateTraceUndoSnapshotBytes(
  snapshot: TraceUndoSnapshot,
): number {
  let bytes =
    64 + snapshot.ranges.length * 32 + snapshot.bookmarks.length * 8;
  for (const thread of snapshot.threads) {
    bytes +=
      128 +
      estimateStringBytes(thread.id) +
      estimateStringBytes(thread.author) +
      estimateStringBytes(thread.initials) +
      estimateStringBytes(thread.anchorOp) +
      estimateStringBytes(thread.text) +
      estimateStringBytes(thread.resolvedBy) +
      estimateAnchorEventBytes(thread.anchorEvent) +
      estimateAnchorBytes(thread.anchor);
    for (const reply of thread.replies) {
      bytes +=
        64 +
        estimateStringBytes(reply.id) +
        estimateStringBytes(reply.author) +
        estimateStringBytes(reply.text);
    }
  }
  return bytes;
}

interface SizedUndoEntry {
  readonly snapshot: TraceUndoSnapshot;
  readonly bytes: number;
}

/**
 * Bounded chronological undo/redo stack unifying canvas time ranges, bookmarks,
 * and Annotations panel threads.
 */
export class TraceUndoStack {
  private readonly undoEntries: SizedUndoEntry[] = [];
  private readonly redoEntries: SizedUndoEntry[] = [];
  private readonly maxSteps: number;
  private readonly maxBytes: number;
  private retainedBytes = 0;

  constructor(
    maxSteps = DEFAULT_MAX_TRACE_UNDO_STEPS,
    maxBytes = DEFAULT_MAX_TRACE_UNDO_BYTES,
  ) {
    this.maxSteps = Number.isFinite(maxSteps)
      ? Math.max(0, Math.floor(maxSteps))
      : 0;
    this.maxBytes = Number.isFinite(maxBytes)
      ? Math.max(0, Math.floor(maxBytes))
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

  get totalBytes(): number {
    return this.retainedBytes;
  }

  /**
   * Records a transition from `before` to `after`. Ignores no-op transitions
   * and discards any pending redo branch. Clears history when `before` exceeds
   * the byte budget so Undo never jumps across an unrecorded gap.
   */
  record(before: TraceUndoSnapshot, after: TraceUndoSnapshot): boolean {
    if (
      this.maxSteps <= 0 ||
      this.maxBytes <= 0 ||
      snapshotsEqual(before, after)
    ) {
      return false;
    }
    const bytes = estimateTraceUndoSnapshotBytes(before);
    if (bytes > this.maxBytes) {
      this.clear();
      return false;
    }
    const cloned = cloneSnapshot(before);
    this.clearRedo();
    while (
      this.undoEntries.length >= this.maxSteps ||
      (this.undoEntries.length > 0 &&
        this.retainedBytes + bytes > this.maxBytes)
    ) {
      const evicted = this.undoEntries.shift();
      if (evicted) this.retainedBytes -= evicted.bytes;
    }
    this.undoEntries.push({snapshot: cloned, bytes});
    this.retainedBytes += bytes;
    return true;
  }

  /**
   * Steps back one edit by pushing `current` onto redo and returning the
   * prior snapshot to restore, or `null` if the undo stack is empty or
   * `current` cannot be retained for redo within the byte budget.
   */
  undo(current: TraceUndoSnapshot): TraceUndoSnapshot | null {
    return this.stepHistory(this.undoEntries, this.redoEntries, current);
  }

  /**
   * Steps forward one undone edit by pushing `current` onto undo and returning
   * the next snapshot to restore, or `null` if the redo stack is empty or
   * `current` cannot be retained for undo within the byte budget.
   */
  redo(current: TraceUndoSnapshot): TraceUndoSnapshot | null {
    return this.stepHistory(this.redoEntries, this.undoEntries, current);
  }

  clear(): void {
    this.undoEntries.length = 0;
    this.redoEntries.length = 0;
    this.retainedBytes = 0;
  }

  private clearRedo(): void {
    for (const entry of this.redoEntries) {
      this.retainedBytes -= entry.bytes;
    }
    this.redoEntries.length = 0;
  }

  private stepHistory(
    from: SizedUndoEntry[],
    to: SizedUndoEntry[],
    current: TraceUndoSnapshot,
  ): TraceUndoSnapshot | null {
    if (from.length === 0) return null;
    const currentBytes = estimateTraceUndoSnapshotBytes(current);
    // Decline atomically if the immediate inverse cannot fit in the budget,
    // rather than dropping `current` with no way to step back.
    if (currentBytes > this.maxBytes) {
      return null;
    }
    const target = from.pop();
    if (!target) return null;
    this.retainedBytes -= target.bytes;
    const clonedCurrent = cloneSnapshot(current);
    while (
      from.length > 0 &&
      this.retainedBytes + currentBytes > this.maxBytes
    ) {
      const evicted = from.shift();
      if (evicted) this.retainedBytes -= evicted.bytes;
    }
    // Evict farthest destination entries if needed so the immediate inverse
    // step is always retained without leaving a gap.
    while (
      to.length > 0 &&
      this.retainedBytes + currentBytes > this.maxBytes
    ) {
      const evicted = to.shift();
      if (evicted) this.retainedBytes -= evicted.bytes;
    }
    to.push({snapshot: clonedCurrent, bytes: currentBytes});
    this.retainedBytes += currentBytes;
    return target.snapshot;
  }
}
