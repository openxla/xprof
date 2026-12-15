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

import {type CommentThread} from './comments_panel';

/** Bounds of one selected time range on the timeline canvas, in microseconds. */
export interface UndoTimeRange {
  readonly startUs: number;
  readonly endUs: number;
}

/**
 * Atomic snapshot of user-authored canvas overlays and Annotations threads
 * restored together by unified undo and redo.
 */
export interface TraceUndoSnapshot {
  readonly ranges: readonly UndoTimeRange[];
  readonly bookmarks: readonly number[];
  readonly threads: readonly CommentThread[];
}

interface UndoEntry {
  readonly before: TraceUndoSnapshot;
  readonly after: TraceUndoSnapshot;
}

/** Default maximum number of chronological edits retained for undo/redo. */
export const DEFAULT_MAX_TRACE_UNDO_STEPS = 50;

const TIME_TOLERANCE_US = 1e-6;

function cloneThreads(threads: readonly CommentThread[]): CommentThread[] {
  return threads.map((thread) => ({
    ...thread,
    ...(thread.anchorEvent ? {anchorEvent: {...thread.anchorEvent}} : {}),
    ...(thread.anchor ? {anchor: {...thread.anchor}} : {}),
    replies: thread.replies.map((reply) => ({...reply})),
  }));
}

function cloneSnapshot(snapshot: TraceUndoSnapshot): TraceUndoSnapshot {
  return {
    ranges: snapshot.ranges.map((r) => ({
      startUs: r.startUs,
      endUs: r.endUs,
    })),
    bookmarks: [...snapshot.bookmarks],
    threads: cloneThreads(snapshot.threads),
  };
}

/** Returns whether two snapshots represent the same ranges, bookmarks, and threads. */
export function snapshotsEqual(
  a: TraceUndoSnapshot,
  b: TraceUndoSnapshot,
): boolean {
  if (a.ranges.length !== b.ranges.length) return false;
  if (a.bookmarks.length !== b.bookmarks.length) return false;
  if (a.threads.length !== b.threads.length) return false;
  for (let i = 0; i < a.ranges.length; i++) {
    if (
      Math.abs(a.ranges[i].startUs - b.ranges[i].startUs) > TIME_TOLERANCE_US ||
      Math.abs(a.ranges[i].endUs - b.ranges[i].endUs) > TIME_TOLERANCE_US
    ) {
      return false;
    }
  }
  for (let i = 0; i < a.bookmarks.length; i++) {
    if (Math.abs(a.bookmarks[i] - b.bookmarks[i]) > TIME_TOLERANCE_US) {
      return false;
    }
  }
  return JSON.stringify(a.threads) === JSON.stringify(b.threads);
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
  private readonly undoEntries: UndoEntry[] = [];
  private readonly redoEntries: UndoEntry[] = [];

  constructor(private readonly maxSteps = DEFAULT_MAX_TRACE_UNDO_STEPS) {}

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
    if (snapshotsEqual(before, after)) return false;
    if (this.undoEntries.length >= this.maxSteps) {
      this.undoEntries.shift();
    }
    this.undoEntries.push({
      before: cloneSnapshot(before),
      after: cloneSnapshot(after),
    });
    this.redoEntries.length = 0;
    return true;
  }

  /** Steps back one edit and returns the snapshot to restore, or null if empty. */
  undo(): TraceUndoSnapshot | null {
    const entry = this.undoEntries.pop();
    if (!entry) return null;
    if (this.redoEntries.length >= this.maxSteps) {
      this.redoEntries.shift();
    }
    this.redoEntries.push(entry);
    return cloneSnapshot(entry.before);
  }

  /** Steps forward one undone edit and returns the snapshot to restore, or null. */
  redo(): TraceUndoSnapshot | null {
    const entry = this.redoEntries.pop();
    if (!entry) return null;
    if (this.undoEntries.length >= this.maxSteps) {
      this.undoEntries.shift();
    }
    this.undoEntries.push(entry);
    return cloneSnapshot(entry.after);
  }

  clear(): void {
    this.undoEntries.length = 0;
    this.redoEntries.length = 0;
  }
}
