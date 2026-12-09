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
  ChangeDetectionStrategy,
  Component,
  computed,
  input,
  linkedSignal,
  output,
} from '@angular/core';
import {FormsModule} from '@angular/forms';
import {MatButtonModule} from '@angular/material/button';
import {MatIconModule} from '@angular/material/icon';
import {MatTooltipModule} from '@angular/material/tooltip';

/**
 * Reply entry inside a timeline comment thread.
 *
 * Part of the JSON stored in `localStorage`, so it is a `declare interface` to
 * keep its property names from being renamed by the compiler.
 */
export declare interface CommentReply {
  readonly id: number;
  readonly author: string;
  readonly createdAtMs: number;
  readonly text: string;
}

/** What a new comment is anchored to: the event selected on the timeline. */
export interface CommentAnchor {
  /** Name shown on the comment, e.g. the HLO op name of the event. */
  readonly label: string;
}

/**
 * Timeline comment thread anchored to an operation or trace view.
 *
 * Part of the JSON stored in `localStorage`, so it is a `declare interface` to
 * keep its property names from being renamed by the compiler.
 */
export declare interface CommentThread {
  readonly id: number;
  readonly author: string;
  readonly initials: string;
  readonly createdAtMs: number;
  readonly anchorOp: string;
  readonly text: string;
  readonly resolved: boolean;
  readonly replies: readonly CommentReply[];
}

/** LocalStorage key prefix for per-session comments. */
export const COMMENTS_STORAGE_PREFIX = 'xprof_trace_comments_v1_';

const MAX_STORED_THREADS = 200;

const MINUTE_MS = 60_000;
const HOUR_MS = 60 * MINUTE_MS;
const DAY_MS = 24 * HOUR_MS;

/**
 * Returns the `localStorage` key of the comments of a trace session, or
 * `undefined` for a trace without a session ID (e.g. an uploaded file). Such
 * traces would otherwise all share one key.
 */
function getStorageKey(sessionId: string): string | undefined {
  return sessionId ? `${COMMENTS_STORAGE_PREFIX}${sessionId}` : undefined;
}

function readStorageItem(key: string): string | undefined {
  try {
    return window.localStorage.getItem(key) ?? undefined;
  } catch {
    return undefined;
  }
}

/** Returns whether the item was written. */
function writeStorageItem(key: string, value: string): boolean {
  try {
    window.localStorage.setItem(key, value);
    return true;
  } catch {
    // E.g. in a sandboxed iframe, or when the quota is exceeded.
    return false;
  }
}

/** Returns whether the item was removed. */
function removeStorageItem(key: string): boolean {
  try {
    window.localStorage.removeItem(key);
    return true;
  } catch {
    // E.g. in a sandboxed iframe.
    return false;
  }
}

function isCommentReply(value: unknown): value is CommentReply {
  if (!value || typeof value !== 'object') return false;
  const r = value as Record<string, unknown>;
  return (
    typeof r['id'] === 'number' &&
    typeof r['author'] === 'string' &&
    typeof r['createdAtMs'] === 'number' &&
    typeof r['text'] === 'string'
  );
}

function isCommentThread(value: unknown): value is CommentThread {
  if (!value || typeof value !== 'object') return false;
  const t = value as Record<string, unknown>;
  return (
    typeof t['id'] === 'number' &&
    typeof t['author'] === 'string' &&
    typeof t['initials'] === 'string' &&
    typeof t['createdAtMs'] === 'number' &&
    typeof t['anchorOp'] === 'string' &&
    typeof t['text'] === 'string' &&
    typeof t['resolved'] === 'boolean' &&
    Array.isArray(t['replies']) &&
    t['replies'].every(isCommentReply)
  );
}

/** Loads persisted comments for a trace session from localStorage. */
export function loadStoredComments(sessionId: string): CommentThread[] {
  const key = getStorageKey(sessionId);
  const raw = key ? readStorageItem(key) : undefined;
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isCommentThread);
  } catch {
    return [];
  }
}

/** Returns how many persisted comments of a trace session are unresolved. */
export function loadOpenCommentCount(sessionId: string): number {
  return loadStoredComments(sessionId).filter((c) => !c.resolved).length;
}

/** Stores the comments of a trace session. Returns whether they were stored. */
function saveStoredComments(
  sessionId: string,
  comments: readonly CommentThread[],
): boolean {
  const key = getStorageKey(sessionId);
  if (!key) return false;
  if (comments.length === 0) return removeStorageItem(key);
  return writeStorageItem(key, JSON.stringify(comments));
}

/** Formats how long before `nowMs` the time `timeMs` was, e.g. '5m ago'. */
export function formatTimeAgo(timeMs: number, nowMs: number): string {
  const elapsedMs = nowMs - timeMs;
  if (elapsedMs < MINUTE_MS) return 'Just now';
  if (elapsedMs < HOUR_MS) return `${Math.floor(elapsedMs / MINUTE_MS)}m ago`;
  if (elapsedMs < DAY_MS) return `${Math.floor(elapsedMs / HOUR_MS)}h ago`;
  return `${Math.floor(elapsedMs / DAY_MS)}d ago`;
}

function maxThreadId(comments: readonly CommentThread[]): number {
  let max = 0;
  for (const thread of comments) {
    if (thread.id > max) max = thread.id;
    for (const reply of thread.replies) {
      if (reply.id > max) max = reply.id;
    }
  }
  return max;
}

/** Comments tab of the right side panel of `TraceViewerContainer`. */
@Component({
  standalone: true,
  selector: 'comments-panel',
  templateUrl: './comments_panel.ng.html',
  styleUrls: ['./comments_panel.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [FormsModule, MatButtonModule, MatIconModule, MatTooltipModule],
})
export class CommentsPanel {
  /** ID of the trace session. A trace without one cannot have comments. */
  readonly sessionId = input('');
  /** What a new comment is anchored to, or null for the trace view itself. */
  readonly anchor = input<CommentAnchor | null>(null);
  readonly openCountChange = output<number>();
  readonly closePanel = output<void>();

  protected readonly comments = linkedSignal<readonly CommentThread[]>(() =>
    loadStoredComments(this.sessionId()),
  );
  // Drafts and open boxes belong to a session, so they must not carry over to
  // the next one.
  protected readonly draftText = linkedSignal<string, string>({
    source: this.sessionId,
    computation: () => '',
  });
  /** Whether the last change could not be stored. */
  protected readonly saveFailed = linkedSignal<string, boolean>({
    source: this.sessionId,
    computation: () => false,
  });
  /** ID of the thread that asks to confirm its deletion. */
  protected readonly deletingId = linkedSignal<string, number | undefined>({
    source: this.sessionId,
    computation: () => undefined,
  });

  protected readonly openCount = computed(
    () => this.comments().filter((c) => !c.resolved).length,
  );

  protected readonly anchorLabel = computed(
    () => this.anchor()?.label || 'Current trace view',
  );

  protected readonly visibleComments = computed<readonly CommentThread[]>(() =>
    this.comments()
      .filter((c) => !c.resolved)
      .sort((a, b) => b.createdAtMs - a.createdAtMs),
  );

  /** Formats how long ago a comment or reply was written. */
  protected timeAgo(createdAtMs: number): string {
    return formatTimeAgo(createdAtMs, Date.now());
  }

  protected onComposerEnter(event: Event): void {
    // Enter that confirms an IME candidate (e.g. CJK input) must not post.
    if (event instanceof KeyboardEvent && event.isComposing) return;
    event.preventDefault();
    this.addComment();
  }

  protected addComment(): void {
    const text = this.draftText().trim();
    if (!text || !this.sessionId()) return;
    const current = this.comments();
    this.draftText.set('');
    this.commitComments([
      {
        id: maxThreadId(current) + 1,
        author: 'You',
        initials: 'ME',
        createdAtMs: Date.now(),
        anchorOp: this.anchorLabel(),
        text,
        resolved: false,
        replies: [],
      },
      ...current,
    ]);
  }

  protected deleteThread(thread: CommentThread): void {
    this.deletingId.set(undefined);
    this.commitComments(this.comments().filter((c) => c.id !== thread.id));
  }

  private commitComments(updated: readonly CommentThread[]): void {
    // Threads beyond the limit are dropped here, not only from storage, so
    // that the panel never shows a thread that is not stored.
    const kept = updated.slice(0, MAX_STORED_THREADS);
    this.comments.set(kept);
    this.saveFailed.set(!saveStoredComments(this.sessionId(), kept));
    this.openCountChange.emit(this.openCount());
  }
}
