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

/** Formats how long before `nowMs` the time `timeMs` was, e.g. '5m ago'. */
export function formatTimeAgo(timeMs: number, nowMs: number): string {
  const elapsedMs = nowMs - timeMs;
  if (elapsedMs < MINUTE_MS) return 'Just now';
  if (elapsedMs < HOUR_MS) return `${Math.floor(elapsedMs / MINUTE_MS)}m ago`;
  if (elapsedMs < DAY_MS) return `${Math.floor(elapsedMs / HOUR_MS)}h ago`;
  return `${Math.floor(elapsedMs / DAY_MS)}d ago`;
}

/** Comments tab of the right side panel of `TraceViewerContainer`. */
@Component({
  standalone: true,
  selector: 'comments-panel',
  templateUrl: './comments_panel.ng.html',
  styleUrls: ['./comments_panel.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [MatButtonModule, MatIconModule, MatTooltipModule],
})
export class CommentsPanel {
  /** ID of the trace session. A trace without one cannot have comments. */
  readonly sessionId = input('');
  readonly closePanel = output<void>();

  protected readonly comments = linkedSignal<readonly CommentThread[]>(() =>
    loadStoredComments(this.sessionId()),
  );

  protected readonly openCount = computed(
    () => this.comments().filter((c) => !c.resolved).length,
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
}
