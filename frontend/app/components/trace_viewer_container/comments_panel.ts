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
  afterNextRender,
  ChangeDetectionStrategy,
  Component,
  computed,
  DestroyRef,
  effect,
  ElementRef,
  inject,
  Injectable,
  Injector,
  input,
  linkedSignal,
  OnInit,
  output,
  signal,
  untracked,
  viewChild,
  WritableSignal,
} from '@angular/core';
import {FormsModule} from '@angular/forms';
import {MatButtonModule} from '@angular/material/button';
import {MatIconModule} from '@angular/material/icon';
import {MatMenuModule} from '@angular/material/menu';
import {MatTooltipModule} from '@angular/material/tooltip';
import {firstValueFrom, Observable, of, Subscription, throwError} from 'rxjs';
import {take} from 'rxjs/operators';
import {objectUrlFromSafeSource, setAnchorHref} from 'safevalues/dom';
import {ButtonKeyboardActivationDirective} from './button_keyboard_activation';

import {
  CANVAS_MATCH_TOLERANCE_US,
  normalizeCanvasTimeRange,
} from './canvas_match';
import {
  checkAnnotationsExportPortability,
  exportAnnotationsToJson,
  formatAnnotationsJsonFilename,
  type ImportAnnotationsMode,
  MAX_IMPORT_FILE_BYTES,
  mergeImportedThreads,
  parseAnnotationsJson,
} from './comments_json_codec';
import {
  type AnnotationAnchor,
  type AnnotationAnchorKind,
  type BookmarkAnnotationAnchor,
  type CommentAnchorEvent,
  type CommentReply,
  type CommentsSnapshot,
  type CommentsStore,
  COMMENTS_STORE_TOKEN,
  CommentsStoreError,
  type CommentsStoreErrorCode,
  type CommentThread,
  type CounterAnnotationAnchor,
  type CreateThreadInput,
  type DetailFieldAnnotationAnchor,
  type EventAnnotationAnchor,
  type FlowAnnotationAnchor,
  type RegionAnnotationAnchor,
  type ReplaceAllResult,
  type TimeRangeAnnotationAnchor,
  type UpdateThreadInput,
  type ViewAnnotationAnchor,
} from './comments_store';
import {
  asPlainRecord,
  boundAnnotationAnchor,
  MAX_ANCHOR_LABEL_LENGTH,
  parseValidatedAnchor,
  parseValidatedCommentThread,
  truncateUtf8Bytes,
} from './comments_validation';
import {formatTimeUs} from './time_utils';

export {CANVAS_MATCH_TOLERANCE_US, normalizeCanvasTimeRange};

export {
  asPlainRecord,
  COMMENTS_STORE_TOKEN,
  CommentsStoreError,
  parseValidatedAnchor,
  parseValidatedCommentThread,
  type AnnotationAnchor,
  type AnnotationAnchorKind,
  type BookmarkAnnotationAnchor,
  type CommentAnchorEvent,
  type CommentReply,
  type CommentsSnapshot,
  type CommentsStore,
  type CommentsStoreErrorCode,
  type CommentThread,
  type CounterAnnotationAnchor,
  type CreateThreadInput,
  type DetailFieldAnnotationAnchor,
  type EventAnnotationAnchor,
  type FlowAnnotationAnchor,
  type RegionAnnotationAnchor,
  type ReplaceAllResult,
  type TimeRangeAnnotationAnchor,
  type UpdateThreadInput,
  type ViewAnnotationAnchor,
};

/** Which threads the Comments panel lists. */
export type CommentFilter = 'open' | 'resolved';

/** The filters of the filter menu, in the order they are listed. */
const FILTER_OPTIONS: ReadonlyArray<{
  readonly filter: CommentFilter;
  readonly label: string;
}> = [
  {filter: 'open', label: 'Open'},
  {filter: 'resolved', label: 'Resolved'},
];

/** How the Comments panel orders its threads. */
export type CommentSort = 'newest' | 'timeline';

/** The orders of the sort menu, in the order they are listed. */
const SORT_OPTIONS: ReadonlyArray<{
  readonly sort: CommentSort;
  readonly label: string;
}> = [
  {sort: 'newest', label: 'Newest'},
  {sort: 'timeline', label: 'Timeline'},
];

/** What a new comment or annotation is anchored to. */
export type CommentAnchor =
  | {
      /** Name shown on the annotation, e.g. the HLO op name of the event. */
      readonly label: string;
      /** Immutable selection identity (e.g. `eventIndex:uid`) across async detail enrichment. */
      readonly selectionId?: string;
      readonly event: CommentAnchorEvent;
      readonly annotation?: never;
    }
  | {
      /** Name shown on the annotation, e.g. a formatted range or flow label. */
      readonly label: string;
      readonly annotation: AnnotationAnchor;
      readonly event?: never;
      readonly selectionId?: never;
    };

/** LocalStorage key prefix for per-session comments. */
export const COMMENTS_STORAGE_PREFIX = 'xprof_trace_comments_v1_';

/** Maximum number of threads persisted per session in browser storage. */
export const MAX_STORED_THREADS = 200;
const MIN_THREADS_FOR_SEARCH = 4;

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

function readDiskRaw(sessionId: string): string | undefined {
  const key = getStorageKey(sessionId);
  return key ? readStorageItem(key) : undefined;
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
function listStorageKeys(prefix: string): string[] {
  try {
    return Object.keys(window.localStorage).filter((key) =>
      key.startsWith(prefix),
    );
  } catch {
    return [];
  }
}

function removeStorageItem(key: string): boolean {
  try {
    window.localStorage.removeItem(key);
    return true;
  } catch {
    // E.g. in a sandboxed iframe.
    return false;
  }
}

function parseCommentId(value: unknown): string | undefined {
  if (typeof value === 'string' && value.length > 0) return value;
  if (typeof value === 'number' && Number.isFinite(value)) return String(value);
  return undefined;
}

function parseStoredCommentReply(value: unknown): CommentReply | undefined {
  if (!value || typeof value !== 'object') return undefined;
  const r = value as Record<string, unknown>;
  const id = parseCommentId(r['id']);
  if (
    id === undefined ||
    typeof r['author'] !== 'string' ||
    !isFiniteNumber(r['createdAtMs']) ||
    (r['updatedAtMs'] !== undefined && !isFiniteNumber(r['updatedAtMs'])) ||
    typeof r['text'] !== 'string'
  ) {
    return undefined;
  }
  return {
    id,
    author: r['author'],
    createdAtMs: r['createdAtMs'],
    ...(isFiniteNumber(r['updatedAtMs']) ? {updatedAtMs: r['updatedAtMs']} : {}),
    text: r['text'],
  };
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isCommentAnchorEvent(value: unknown): value is CommentAnchorEvent {
  if (!value || typeof value !== 'object') return false;
  const e = value as Record<string, unknown>;
  return (
    typeof e['name'] === 'string' &&
    isFiniteNumber(e['startUs']) &&
    isFiniteNumber(e['durationUs']) &&
    (e['pid'] === undefined || isFiniteNumber(e['pid'])) &&
    (e['trackName'] === undefined || typeof e['trackName'] === 'string')
  );
}

/** Returns whether `value` is a structurally valid `AnnotationAnchor`. */
export function isAnnotationAnchor(value: unknown): value is AnnotationAnchor {
  if (!value || typeof value !== 'object') return false;
  const a = value as Record<string, unknown>;
  switch (a['kind']) {
    case 'event':
      return isCommentAnchorEvent(a['event']);
    case 'time_range':
    case 'view':
      return (
        isFiniteNumber(a['startUs']) &&
        isFiniteNumber(a['endUs']) &&
        a['startUs'] < a['endUs']
      );
    case 'bookmark':
      return isFiniteNumber(a['timeUs']);
    case 'flow':
      return (
        (a['direction'] === 'incoming' || a['direction'] === 'outgoing') &&
        isCommentAnchorEvent(a['fromEvent']) &&
        isCommentAnchorEvent(a['toEvent'])
      );
    case 'detail_field':
      return (
        isCommentAnchorEvent(a['event']) &&
        typeof a['field'] === 'string' &&
        (a['snippet'] === undefined || typeof a['snippet'] === 'string')
      );
    case 'region':
      return (
        isFiniteNumber(a['startUs']) &&
        isFiniteNumber(a['endUs']) &&
        a['startUs'] <= a['endUs'] &&
        isFiniteNumber(a['eventCount']) &&
        Number.isInteger(a['eventCount']) &&
        a['eventCount'] >= 0
      );
    case 'counter':
      return (
        typeof a['name'] === 'string' &&
        isFiniteNumber(a['timeUs']) &&
        isFiniteNumber(a['value']) &&
        typeof a['valueFormatted'] === 'string' &&
        (a['pid'] === undefined || isFiniteNumber(a['pid']))
      );
    default:
      return false;
  }
}

/** Validates and parses a persisted `CommentThread`, coercing legacy numeric IDs. */
export function parseStoredCommentThread(
  value: unknown,
): CommentThread | undefined {
  if (!value || typeof value !== 'object') return undefined;
  const t = value as Record<string, unknown>;
  const id = parseCommentId(t['id']);
  if (
    id === undefined ||
    typeof t['author'] !== 'string' ||
    typeof t['initials'] !== 'string' ||
    !isFiniteNumber(t['createdAtMs']) ||
    (t['updatedAtMs'] !== undefined && !isFiniteNumber(t['updatedAtMs'])) ||
    (t['version'] !== undefined && !isFiniteNumber(t['version'])) ||
    typeof t['anchorOp'] !== 'string' ||
    (t['anchorEvent'] !== undefined &&
      !isCommentAnchorEvent(t['anchorEvent'])) ||
    typeof t['text'] !== 'string' ||
    typeof t['resolved'] !== 'boolean' ||
    (t['resolvedBy'] !== undefined && typeof t['resolvedBy'] !== 'string') ||
    !Array.isArray(t['replies'])
  ) {
    return undefined;
  }
  const replies: CommentReply[] = [];
  for (const item of t['replies']) {
    const reply = parseStoredCommentReply(item);
    if (!reply) return undefined;
    replies.push(reply);
  }
  const anchor = isAnnotationAnchor(t['anchor']) ? t['anchor'] : undefined;
  const anchorEvent = isCommentAnchorEvent(t['anchorEvent'])
    ? t['anchorEvent']
    : undefined;
  return {
    id,
    author: t['author'],
    initials: t['initials'],
    createdAtMs: t['createdAtMs'],
    ...(isFiniteNumber(t['updatedAtMs']) ? {updatedAtMs: t['updatedAtMs']} : {}),
    ...(isFiniteNumber(t['version']) ? {version: t['version']} : {}),
    anchorOp: t['anchorOp'],
    ...(anchorEvent ? {anchorEvent} : {}),
    ...(anchor ? {anchor} : {}),
    text: t['text'],
    resolved: t['resolved'],
    ...(typeof t['resolvedBy'] === 'string'
      ? {resolvedBy: t['resolvedBy']}
      : {}),
    replies,
  };
}

/**
 * Returns the typed anchor of `thread`, synthesizing an `'event'` anchor from
 * legacy `anchorEvent` records when `anchor` is absent.
 */
export function getThreadAnchor(
  thread: CommentThread,
): AnnotationAnchor | undefined {
  if (thread.anchor) return thread.anchor;
  if (thread.anchorEvent) {
    return {kind: 'event', event: thread.anchorEvent};
  }
  return undefined;
}

/** Normalizes reversed range bounds and rejects anchors failing validation. */
export function normalizeAnnotationAnchor(
  anchor: AnnotationAnchor,
): AnnotationAnchor | undefined {
  let candidate: AnnotationAnchor = anchor;
  if (
    (anchor.kind === 'time_range' ||
      anchor.kind === 'view' ||
      anchor.kind === 'region') &&
    anchor.startUs > anchor.endUs
  ) {
    candidate = {...anchor, startUs: anchor.endUs, endUs: anchor.startUs};
  }
  return isAnnotationAnchor(candidate) ? candidate : undefined;
}

/** Formats two range endpoints with enough precision to keep them distinct. */
function formatDistinctRangeEndpoints(
  startUs: number,
  endUs: number,
): [string, string] {
  const spanUs = Math.abs(endUs - startUs);
  let minDigits = 2;
  if (spanUs > 0) {
    const maxAbs = Math.max(Math.abs(startUs), Math.abs(endUs));
    const unitScale =
      maxAbs >= 1_000_000 ? 1_000_000 : maxAbs >= 1_000 ? 1_000 : 1;
    const needed = Math.ceil(-Math.log10(spanUs / unitScale));
    if (Number.isFinite(needed)) {
      minDigits = Math.min(6, Math.max(2, needed));
    }
  }
  for (let digits = minDigits; digits <= 6; digits++) {
    const startStr = formatTimeUs(startUs, digits);
    const endStr = formatTimeUs(endUs, digits);
    if (startUs === endUs || startStr !== endStr) {
      return [startStr, endStr];
    }
  }
  return [formatTimeUs(startUs, 6), formatTimeUs(endUs, 6)];
}

/** Maximum displayed character length of an inline detail/JSON snippet. */
export const MAX_SNIPPET_LENGTH = 48;

/**
 * Truncates an annotation snippet to `MAX_SNIPPET_LENGTH` characters, appending
 * `'...'` when trimmed so persisted `localStorage` entries stay bounded.
 */
export function truncateAnnotationSnippet(text: string): string {
  const trimmed = text.trim();
  if (trimmed.length <= MAX_SNIPPET_LENGTH) return trimmed;
  return `${trimmed.slice(0, MAX_SNIPPET_LENGTH - 3)}...`;
}

function formatAnchorTimeRange(startUs: number, endUs: number): {
  readonly span: string;
  readonly durationUs: number;
} {
  const start = Math.min(startUs, endUs);
  const end = Math.max(startUs, endUs);
  const [startStr, endStr] = formatDistinctRangeEndpoints(start, end);
  return {span: `${startStr} - ${endStr}`, durationUs: end - start};
}

/** Returns a concise automatic label describing `anchor`. */
export function formatAnnotationLabel(anchor: AnnotationAnchor): string {
  switch (anchor.kind) {
    case 'event':
      return anchor.event.name;
    case 'time_range': {
      const {span, durationUs} = formatAnchorTimeRange(
        anchor.startUs,
        anchor.endUs,
      );
      return `${span} (${formatTimeUs(durationUs)})`;
    }
    case 'bookmark':
      return `Bookmark @ ${formatTimeUs(anchor.timeUs, 4)}`;
    case 'view': {
      const {span, durationUs} = formatAnchorTimeRange(
        anchor.startUs,
        anchor.endUs,
      );
      return `View ${span} (${formatTimeUs(durationUs)})`;
    }
    case 'flow':
      return `${anchor.fromEvent.name} -> ${anchor.toEvent.name}`;
    case 'detail_field': {
      const base = `${anchor.event.name} · ${anchor.field}`;
      if (!anchor.snippet) return base;
      const snippet = truncateAnnotationSnippet(anchor.snippet);
      return snippet ? `${base}: ${snippet}` : base;
    }
    case 'region': {
      const {span} = formatAnchorTimeRange(anchor.startUs, anchor.endUs);
      const unit = anchor.eventCount === 1 ? 'event' : 'events';
      return `${span} (${anchor.eventCount} ${unit})`;
    }
    case 'counter':
      return `${anchor.name} @ ${formatTimeUs(anchor.timeUs, 4)} = ${anchor.valueFormatted}`;
    default: {
      const exhaustive: never = anchor;
      return exhaustive;
    }
  }
}

/** Returns the Material icon name for an annotation anchor kind. */
export function annotationAnchorIcon(kind: AnnotationAnchorKind): string {
  switch (kind) {
    case 'event':
      return 'chat_bubble_outline';
    case 'time_range':
      return 'fit_width';
    case 'bookmark':
      return 'flag';
    case 'view':
      return 'grid_view';
    case 'flow':
      return 'arrow_forward';
    case 'detail_field':
      return 'description';
    case 'region':
      return 'view_timeline';
    case 'counter':
      return 'monitoring';
    default: {
      const exhaustive: never = kind;
      return exhaustive;
    }
  }
}

const MAX_ANNOTATIONS_FILENAME_PREFIX_LENGTH = 120;

/** Returns a safe `.md` filename for exporting a session's annotations. */
export function formatAnnotationsFilename(sessionId: string): string {
  const sanitized = sessionId
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, '-')
    .slice(0, MAX_ANNOTATIONS_FILENAME_PREFIX_LENGTH)
    .replace(/^[.-]+|[.-]+$/g, '');
  return `${sanitized || 'trace'}-annotations.md`;
}

function formatAnnotationAnchorSummary(
  anchor: AnnotationAnchor | undefined,
): string {
  if (!anchor) return 'Trace view';
  switch (anchor.kind) {
    case 'event': {
      const track = anchor.event.trackName
        ? ` · ${sanitizeSingleLineMarkdown(anchor.event.trackName)}`
        : '';
      return `Event · ${formatTimeUs(anchor.event.startUs, 4)} (dur ${formatTimeUs(anchor.event.durationUs)})${track}`;
    }
    case 'time_range':
      return `Time range · ${sanitizeSingleLineMarkdown(formatAnnotationLabel(anchor))}`;
    case 'bookmark':
      return `Bookmark · ${formatTimeUs(anchor.timeUs, 4)}`;
    case 'view': {
      const {span, durationUs} = formatAnchorTimeRange(
        anchor.startUs,
        anchor.endUs,
      );
      return `View · ${span} (${formatTimeUs(durationUs)})`;
    }
    case 'flow':
      return `Flow (${anchor.direction}) · ${sanitizeSingleLineMarkdown(anchor.fromEvent.name)} (${formatTimeUs(anchor.fromEvent.startUs, 4)}) -> ${sanitizeSingleLineMarkdown(anchor.toEvent.name)} (${formatTimeUs(anchor.toEvent.startUs, 4)})`;
    case 'detail_field': {
      const truncated = anchor.snippet
        ? truncateAnnotationSnippet(anchor.snippet)
        : '';
      const snippet = truncated
        ? ` · ${sanitizeSingleLineMarkdown(truncated)}`
        : '';
      return `Detail field (${sanitizeSingleLineMarkdown(anchor.field)}) · ${sanitizeSingleLineMarkdown(anchor.event.name)} @ ${formatTimeUs(anchor.event.startUs, 4)}${snippet}`;
    }
    case 'region':
      return `Region · ${sanitizeSingleLineMarkdown(formatAnnotationLabel(anchor))}`;
    case 'counter':
      return `Counter · ${sanitizeSingleLineMarkdown(formatAnnotationLabel(anchor))}`;
    default: {
      const exhaustive: never = anchor;
      return exhaustive;
    }
  }
}

function sanitizeSingleLineMarkdown(text: string): string {
  return text
    .replace(/[\r\n]+/g, ' ')
    .trim()
    .replace(/([\\`*_[\]<>])/g, '\\$1');
}

function formatThreadMarkdown(thread: CommentThread): string {
  const anchor = getThreadAnchor(thread);
  const status = thread.resolved ? 'Resolved' : 'Open';
  const label =
    sanitizeSingleLineMarkdown(thread.anchorOp) ||
    (anchor ? sanitizeSingleLineMarkdown(formatAnnotationLabel(anchor)) : '') ||
    'Current trace view';
  const lines = [
    `### [${status}] ${label}`,
    '',
    `- **Anchor:** ${formatAnnotationAnchorSummary(anchor)}`,
  ];
  const note = thread.text.replace(/\r\n?/g, '\n').trim();
  if (note) {
    lines.push('', note);
  }
  if (thread.replies.length > 0) {
    lines.push('');
    for (const reply of thread.replies) {
      const author = sanitizeSingleLineMarkdown(reply.author) || 'Unknown';
      const replyText = reply.text
        .replace(/\r\n?/g, '\n')
        .trim()
        .split('\n')
        .map((line, i) => (i === 0 || line.length === 0 ? line : `  ${line}`))
        .join('\n');
      lines.push(`- **${author}:** ${replyText}`);
    }
  }
  return lines.join('\n');
}

/** Formats a session's annotations as Markdown for copy or download. */
export function formatAnnotationsMarkdown(
  sessionId: string,
  threads: readonly CommentThread[],
): string {
  const open = threads
    .filter((t) => !t.resolved)
    .sort((a, b) => b.createdAtMs - a.createdAtMs);
  const resolved = threads
    .filter((t) => t.resolved)
    .sort((a, b) => b.createdAtMs - a.createdAtMs);
  const cleanSessionId = sanitizeSingleLineMarkdown(sessionId);
  const heading = cleanSessionId
    ? `# Trace Annotations (${cleanSessionId})`
    : '# Trace Annotations';
  const sections = [heading, `${open.length} open · ${resolved.length} resolved`];
  if (open.length > 0) {
    sections.push('## Open', ...open.map(formatThreadMarkdown));
  }
  if (resolved.length > 0) {
    sections.push('## Resolved', ...resolved.map(formatThreadMarkdown));
  }
  return `${sections.join('\n\n')}\n`;
}

function parseStoredComments(raw: string | undefined): CommentThread[] {
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const threads: CommentThread[] = [];
    for (const item of parsed) {
      const thread = parseStoredCommentThread(item);
      if (thread) threads.push(thread);
    }
    observeThreadIds(threads);
    return threads;
  } catch {
    return [];
  }
}

/** Loads persisted comments for a trace session from localStorage. */
export function loadStoredComments(sessionId: string): CommentThread[] {
  return parseStoredComments(readDiskRaw(sessionId));
}

/** Returns how many persisted comments of a trace session are unresolved. */
export function loadOpenCommentCount(sessionId: string): number {
  return loadStoredComments(sessionId).filter((c) => !c.resolved).length;
}

/** Stores the comments of a trace session. Returns whether they were stored. */
export function saveStoredComments(
  sessionId: string,
  comments: readonly CommentThread[],
): boolean {
  const key = getStorageKey(sessionId);
  if (!key) return false;
  if (comments.length === 0) return removeStorageItem(key);
  return writeStorageItem(key, JSON.stringify(comments));
}

/** Storage key prefix for what was already uploaded of browser-local threads. */
export const LEGACY_MIGRATION_RECEIPTS_PREFIX =
  'xprof_trace_comments_migration_v1_';

/** What was uploaded of a browser-local thread, without its replies. */
declare interface UploadedThreadReceipt {
  readonly text: string;
  readonly anchorJson: string;
  /** Absent while it is not known whether the server created the thread. */
  readonly remoteThreadId?: string;
  /**
   * Equal threads of the same user that are not the result of this request, so
   * a repeated upload must not take one of them for it.
   */
  readonly otherRemoteThreadIds?: readonly string[];
  readonly resolvedUploaded?: boolean;
}

/** What was uploaded of a reply to a browser-local thread. */
declare interface UploadedReplyReceipt {
  readonly text: string;
  /** False while it is not known whether the server added the reply. */
  readonly uploaded: boolean;
}

/**
 * Remembers in the browser storage what was uploaded of the local threads of a
 * session, so that a repeated upload does not send it again. A receipt is
 * written before and after each request. Each one has its own storage item, so
 * that a reply does not write the receipts of all other replies again.
 */
class LegacyMigrationReceipts {
  private readonly threads = new Map<string, UploadedThreadReceipt>();
  private readonly replies = new Map<
    string,
    Map<string, UploadedReplyReceipt>
  >();
  private readonly keyPrefix: string;

  constructor(sessionId: string) {
    this.keyPrefix = `${LEGACY_MIGRATION_RECEIPTS_PREFIX}${encodeURIComponent(sessionId)}/`;
    for (const key of listStorageKeys(this.keyPrefix)) {
      this.read(key);
    }
  }

  getThread(threadId: string): UploadedThreadReceipt | undefined {
    return this.threads.get(threadId);
  }

  getReplies(threadId: string): ReadonlyMap<string, UploadedReplyReceipt> {
    return this.replies.get(threadId) ?? new Map();
  }

  hasRemoteThread(remoteThreadId: string): boolean {
    return Array.from(this.threads.values()).some(
      (receipt) => receipt.remoteThreadId === remoteThreadId,
    );
  }

  /** Returns whether the receipt was stored. */
  saveThread(threadId: string, receipt: UploadedThreadReceipt): boolean {
    this.threads.set(threadId, receipt);
    return writeStorageItem(this.getKey(threadId), JSON.stringify(receipt));
  }

  /** Returns whether the receipt was stored. */
  saveReply(
    threadId: string,
    replyId: string,
    receipt: UploadedReplyReceipt,
  ): boolean {
    this.setReply(threadId, replyId, receipt);
    return writeStorageItem(
      this.getKey(threadId, replyId),
      JSON.stringify(receipt),
    );
  }

  removeReply(threadId: string, replyId: string): void {
    this.replies.get(threadId)?.delete(replyId);
    removeStorageItem(this.getKey(threadId, replyId));
  }

  /** Forgets the thread and its replies. */
  removeThread(threadId: string): void {
    const remoteThreadId = this.threads.get(threadId)?.remoteThreadId;
    for (const replyId of this.getReplies(threadId).keys()) {
      removeStorageItem(this.getKey(threadId, replyId));
    }
    this.replies.delete(threadId);
    this.threads.delete(threadId);
    removeStorageItem(this.getKey(threadId));
    if (remoteThreadId === undefined) return;
    // The other receipts must not claim the remote thread once this one, which
    // tells that it is taken, is gone.
    for (const [otherId, receipt] of this.threads) {
      if (receipt.remoteThreadId !== undefined) continue;
      this.saveThread(otherId, {
        ...receipt,
        otherRemoteThreadIds: Array.from(
          new Set([...(receipt.otherRemoteThreadIds ?? []), remoteThreadId]),
        ),
      });
    }
  }

  private getKey(...ids: readonly string[]): string {
    return this.keyPrefix + ids.map(encodeURIComponent).join('/');
  }

  private setReply(
    threadId: string,
    replyId: string,
    receipt: UploadedReplyReceipt,
  ): void {
    const replies = this.replies.get(threadId) ?? new Map();
    replies.set(replyId, receipt);
    this.replies.set(threadId, replies);
  }

  private read(key: string): void {
    try {
      const [threadId, replyId] = key
        .slice(this.keyPrefix.length)
        .split('/')
        .map(decodeURIComponent);
      const item = asPlainRecord(JSON.parse(readStorageItem(key) ?? ''));
      if (!item || typeof item['text'] !== 'string') return;
      const text = item['text'];
      if (replyId !== undefined) {
        this.setReply(threadId, replyId, {
          text,
          uploaded: item['uploaded'] === true,
        });
      } else if (typeof item['anchorJson'] === 'string') {
        const remoteThreadId = item['remoteThreadId'];
        const otherRemoteThreadIds = item['otherRemoteThreadIds'];
        this.threads.set(threadId, {
          text,
          anchorJson: item['anchorJson'],
          ...(typeof remoteThreadId === 'string' ? {remoteThreadId} : {}),
          ...(Array.isArray(otherRemoteThreadIds)
            ? {otherRemoteThreadIds: otherRemoteThreadIds.map(String)}
            : {}),
          resolvedUploaded: item['resolvedUploaded'] === true,
        });
      }
    } catch {
      // An unreadable receipt is the same as none.
    }
  }
}

/** Sessions whose local threads are being uploaded by any panel of this tab. */
@Injectable({providedIn: 'root'})
class LegacyMigrationSessions {
  readonly active = new Set<string>();
  /**
   * Increases when an upload ends, so that a panel that was opened meanwhile
   * notices that its local threads are uploaded by now.
   */
  readonly finishedCount = signal(0);
}

/** Returns whether the server certainly did not apply the failed request. */
function isDefiniteRejection(err: unknown): boolean {
  return err instanceof CommentsStoreError && err.code !== 'unavailable';
}

function boundCanonicalAnchor(
  anchor: AnnotationAnchor,
): AnnotationAnchor | undefined {
  const normalized = normalizeAnnotationAnchor(anchor);
  return normalized ? boundAnnotationAnchor(normalized) : undefined;
}

function boundLegacyAnchorPayload(thread: CommentThread): {
  readonly anchorOp: string;
  readonly anchor: AnnotationAnchor | undefined;
} {
  const rawAnchor = getThreadAnchor(thread);
  return {
    anchorOp: truncateUtf8Bytes(thread.anchorOp, MAX_ANCHOR_LABEL_LENGTH),
    anchor: rawAnchor ? boundCanonicalAnchor(rawAnchor) : undefined,
  };
}

function serializeLegacyAnchor(thread: CommentThread): string {
  const {anchorOp, anchor} = boundLegacyAnchorPayload(thread);
  return JSON.stringify([anchorOp, anchor ?? null]);
}

function hasOrderedSubsequence(
  haystack: readonly string[],
  needle: readonly string[],
): boolean {
  let cursor = 0;
  for (const item of needle) {
    const idx = haystack.indexOf(item, cursor);
    if (idx < 0) return false;
    cursor = idx + 1;
  }
  return true;
}

/** Canvas-originated time range payload emitted from WASM. */
export declare interface CanvasTimeRangeInput {
  readonly startUs: number;
  readonly endUs: number;
}

/** Canvas-originated bookmark payload emitted from WASM. */
export declare interface CanvasBookmarkInput {
  readonly timeUs: number;
}

/** Explicit old -> new bounds from a canvas time-range edge resize commit. */
export declare interface ResizedCanvasRange {
  readonly fromStartUs: number;
  readonly fromEndUs: number;
  readonly toStartUs: number;
  readonly toEndUs: number;
}

/** Result of syncing canvas-originated overlays into persisted annotations. */
export interface CanvasSyncResult {
  readonly saved: boolean;
  readonly previous: readonly CommentThread[];
  readonly threads: CommentThread[];
}

/** Returns whether two time ranges match within canvas floating-point tolerance. */
export function rangesMatch(
  a: {readonly startUs: number; readonly endUs: number},
  b: {readonly startUs: number; readonly endUs: number},
): boolean {
  const normA = normalizeCanvasTimeRange(a);
  const normB = normalizeCanvasTimeRange(b);
  return (
    Math.abs(normA.startUs - normB.startUs) <= CANVAS_MATCH_TOLERANCE_US &&
    Math.abs(normA.endUs - normB.endUs) <= CANVAS_MATCH_TOLERANCE_US
  );
}

/** Returns whether two bookmarks match within canvas floating-point tolerance. */
export function bookmarksMatch(
  a: {readonly timeUs: number},
  b: {readonly timeUs: number},
): boolean {
  return Math.abs(a.timeUs - b.timeUs) <= CANVAS_MATCH_TOLERANCE_US;
}

/** Returns whether an annotation corresponds to a canvas overlay. */
export function isCanvasAnchor(
  anchor: AnnotationAnchor | undefined,
): anchor is TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor {
  return anchor?.kind === 'time_range' || anchor?.kind === 'bookmark';
}

/** Returns whether two canvas-backed anchors refer to the same overlay. */
export function canvasAnchorsMatch(
  a: AnnotationAnchor,
  b: AnnotationAnchor,
): boolean {
  if (a.kind === 'time_range' && b.kind === 'time_range') {
    return rangesMatch(a, b);
  }
  if (a.kind === 'bookmark' && b.kind === 'bookmark') {
    return bookmarksMatch(a, b);
  }
  return false;
}

function createCanvasThread(
  id: string,
  anchor: TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor,
  text = '',
): CommentThread {
  return {
    id,
    author: 'You',
    initials: 'ME',
    createdAtMs: Date.now(),
    anchorOp: formatAnnotationLabel(anchor),
    anchor,
    text,
    resolved: false,
    replies: [],
  };
}

function applyResizedCanvasRange(
  threads: readonly CommentThread[],
  resizeInfo: ResizedCanvasRange | undefined,
  normalizedRanges: readonly TimeRangeAnnotationAnchor[],
): CommentThread[] {
  if (
    !resizeInfo ||
    !Number.isFinite(resizeInfo.fromStartUs) ||
    !Number.isFinite(resizeInfo.fromEndUs) ||
    !Number.isFinite(resizeInfo.toStartUs) ||
    !Number.isFinite(resizeInfo.toEndUs)
  ) {
    return [...threads];
  }
  const fromBounds = normalizeCanvasTimeRange({
    startUs: resizeInfo.fromStartUs,
    endUs: resizeInfo.fromEndUs,
  });
  const toBounds = normalizeCanvasTimeRange({
    startUs: resizeInfo.toStartUs,
    endUs: resizeInfo.toEndUs,
  });
  if (toBounds.endUs <= toBounds.startUs) return [...threads];
  const fromStillPresent = normalizedRanges.some((r) =>
    rangesMatch(r, fromBounds),
  );
  const hasNotedMatch = threads.some((thread) => {
    if (thread.resolved) return false;
    const anchor = getThreadAnchor(thread);
    return (
      anchor?.kind === 'time_range' &&
      rangesMatch(anchor, fromBounds) &&
      (Boolean(thread.text) || thread.replies.length > 0)
    );
  });
  let updatedResize = false;
  return threads.map((thread) => {
    if (thread.resolved) return thread;
    const anchor = getThreadAnchor(thread);
    if (anchor?.kind !== 'time_range' || !rangesMatch(anchor, fromBounds)) {
      return thread;
    }
    if (fromStillPresent) {
      if (updatedResize) return thread;
      if (hasNotedMatch && !thread.text && thread.replies.length === 0) {
        return thread;
      }
      updatedResize = true;
    }
    const nextAnchor: TimeRangeAnnotationAnchor = {
      kind: 'time_range',
      startUs: toBounds.startUs,
      endUs: toBounds.endUs,
    };
    return {
      ...thread,
      anchor: nextAnchor,
      anchorOp: formatAnnotationLabel(nextAnchor),
    };
  });
}

function loadCanvasThreads(
  sessionId: string,
  beforeThreads?: readonly CommentThread[],
): CommentThread[] {
  return beforeThreads ? [...beforeThreads] : loadStoredComments(sessionId);
}

/** Keeps panel edits on failure, or reloads storage if no panel is open. */
function persistCanvasThreads(
  sessionId: string,
  previous: CommentThread[],
  updated: CommentThread[],
  hasPanelSnapshot: boolean,
  persist?: (threads: readonly CommentThread[]) => boolean,
): CanvasSyncResult {
  const saved =
    persist !== undefined
      ? persist(updated)
      : saveStoredComments(sessionId, updated);
  if (saved) {
    return {saved: true, previous, threads: updated};
  }
  return {
    saved: false,
    previous,
    threads: hasPanelSnapshot ? previous : loadStoredComments(sessionId),
  };
}

/**
 * Finds canvas anchors that match within `CANVAS_MATCH_TOLERANCE_US`. Buckets
 * by normalized start time with width `2 * CANVAS_MATCH_TOLERANCE_US` and
 * checks `[key - 1, key, key + 1]`, relying on `canvasAnchorsMatch` never
 * matching anchors whose starts differ by more than `CANVAS_MATCH_TOLERANCE_US`.
 */
class CanvasAnchorIndex<
  T extends TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor,
> {
  private readonly buckets = new Map<number, T[]>();

  add(anchor: T): void {
    const key = this.getKey(anchor);
    const bucket = this.buckets.get(key);
    if (bucket) {
      bucket.push(anchor);
    } else {
      this.buckets.set(key, [anchor]);
    }
  }

  has(anchor: T): boolean {
    const key = this.getKey(anchor);
    // A match can be on the other side of a bucket boundary.
    return [key - 1, key, key + 1].some((k) =>
      this.buckets.get(k)?.some((item) => canvasAnchorsMatch(item, anchor)),
    );
  }

  private getKey(anchor: TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor) {
    const startUs =
      anchor.kind === 'bookmark'
        ? anchor.timeUs
        : normalizeCanvasTimeRange(anchor).startUs;
    return Math.floor(startUs / (2 * CANVAS_MATCH_TOLERANCE_US));
  }
}

function syncCanvasAnchors<
  T extends TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor,
>(
  sessionId: string,
  normalizedAnchors: readonly T[],
  isAnchor: (a: AnnotationAnchor | undefined) => a is T,
  options?: {
    readonly beforeThreads?: readonly CommentThread[];
    /** What the canvas of this tab showed before. Absent if not known. */
    readonly previousAnchors?: readonly T[];
    readonly persist?: (threads: readonly CommentThread[]) => boolean;
    readonly transformCurrent?: (
      threads: readonly CommentThread[],
    ) => CommentThread[];
  },
): CanvasSyncResult {
  if (!sessionId) return {saved: false, previous: [], threads: []};
  const current = loadCanvasThreads(sessionId, options?.beforeThreads);
  observeThreadIds(current);
  const transformed = options?.transformCurrent
    ? options.transformCurrent(current)
    : current;
  const canvasIndex = new CanvasAnchorIndex<T>();
  for (const anchor of normalizedAnchors) canvasIndex.add(anchor);
  const previousIndex = new CanvasAnchorIndex<T>();
  for (const anchor of options?.previousAnchors ?? []) {
    previousIndex.add(anchor);
  }
  const listedIndex = new CanvasAnchorIndex<T>();
  const kept = transformed.flatMap((thread) => {
    if (thread.resolved) return [thread];
    const anchor = getThreadAnchor(thread);
    if (!isAnchor(anchor)) return [thread];
    if (canvasIndex.has(anchor)) {
      listedIndex.add(anchor);
      return [thread];
    }
    // The user cannot have closed a mark that this canvas did not show, e.g.
    // because another tab added it.
    if (options?.previousAnchors && !previousIndex.has(anchor)) {
      return [thread];
    }
    // Closing a noted canvas mark resolves its thread so a reload does not
    // resurrect it; Reopen restores the mark onto the canvas.
    return thread.text || thread.replies.length > 0
      ? [{...thread, resolved: true}]
      : [];
  });
  const usedIds = new Set<string>();
  for (const thread of current) {
    usedIds.add(thread.id);
    for (const reply of thread.replies) usedIds.add(reply.id);
  }
  const added: CommentThread[] = [];
  for (const anchor of normalizedAnchors) {
    if (!listedIndex.has(anchor)) {
      listedIndex.add(anchor);
      // `observeThreadIds(current)` already ran above, so avoid rescanning
      // `current` on every added anchor (keeps sync O(N + M)); fall back only
      // on a collision (e.g. an existing `Number.MAX_SAFE_INTEGER` ID).
      let id = allocateThreadId();
      if (usedIds.has(id)) id = allocateThreadId(current);
      usedIds.add(id);
      added.push(createCanvasThread(id, anchor));
    }
  }
  const updated = trimStoredThreads([...added.reverse(), ...kept]);
  return persistCanvasThreads(
    sessionId,
    current,
    updated,
    Boolean(options?.beforeThreads),
    options?.persist,
  );
}
function isAutoListedCanvasThread(thread: CommentThread): boolean {
  if (thread.text || thread.replies.length > 0) return false;
  return isCanvasAnchor(getThreadAnchor(thread));
}

/**
 * Enforces `MAX_STORED_THREADS` while retaining user-authored threads (with
 * text or replies) ahead of unmodified auto-listed canvas entries.
 */
export function trimStoredThreads(
  threads: readonly CommentThread[],
): CommentThread[] {
  if (threads.length <= MAX_STORED_THREADS) return [...threads];
  let excess = threads.length - MAX_STORED_THREADS;
  const dropIndices = new Set<number>();
  // First drop oldest unmodified auto-listed canvas entries (from the end).
  for (let i = threads.length - 1; i >= 0 && excess > 0; i--) {
    if (isAutoListedCanvasThread(threads[i])) {
      dropIndices.add(i);
      excess -= 1;
    }
  }
  // If still over the cap, drop oldest remaining entries.
  for (let i = threads.length - 1; i >= 0 && excess > 0; i--) {
    if (!dropIndices.has(i)) {
      dropIndices.add(i);
      excess -= 1;
    }
  }
  return threads.filter((_, idx) => !dropIndices.has(idx));
}

function toTimeRangeAnchors(
  ranges: readonly CanvasTimeRangeInput[],
): TimeRangeAnnotationAnchor[] {
  return ranges
    .filter((r) => Number.isFinite(r.startUs) && Number.isFinite(r.endUs))
    .map(
      (r): TimeRangeAnnotationAnchor => ({
        kind: 'time_range',
        ...normalizeCanvasTimeRange(r),
      }),
    )
    .filter((r) => r.endUs > r.startUs);
}

function toBookmarkAnchors(
  bookmarks: readonly CanvasBookmarkInput[],
): BookmarkAnnotationAnchor[] {
  return bookmarks
    .filter((b) => Number.isFinite(b.timeUs))
    .map(
      (b): BookmarkAnnotationAnchor => ({
        kind: 'bookmark',
        timeUs: b.timeUs,
      }),
    );
}

/**
 * Syncs canvas-originated selected time ranges into the session's stored
 * annotations, returning save status alongside pre- and post-sync snapshots.
 * With `previousRanges`, only threads of these ranges are removed or resolved.
 */
export function syncCanvasTimeRangesWithResult(
  sessionId: string,
  ranges: readonly CanvasTimeRangeInput[],
  options?: {
    readonly resizedRange?: ResizedCanvasRange;
    readonly beforeThreads?: readonly CommentThread[];
    readonly previousRanges?: readonly CanvasTimeRangeInput[];
    readonly persist?: (threads: readonly CommentThread[]) => boolean;
  },
): CanvasSyncResult {
  const normalized = toTimeRangeAnchors(ranges);
  return syncCanvasAnchors<TimeRangeAnnotationAnchor>(
    sessionId,
    normalized,
    (a): a is TimeRangeAnnotationAnchor => a?.kind === 'time_range',
    {
      beforeThreads: options?.beforeThreads,
      previousAnchors:
        options?.previousRanges && toTimeRangeAnchors(options.previousRanges),
      persist: options?.persist,
      transformCurrent: (threads) =>
        applyResizedCanvasRange(threads, options?.resizedRange, normalized),
    },
  );
}

/**
 * Syncs canvas-originated selected time ranges into the session's stored
 * annotations. Adds auto-named entries for new ranges and removes unmodified
 * auto-listed entries whose ranges were closed on the canvas.
 */
export function syncCanvasTimeRanges(
  sessionId: string,
  ranges: readonly CanvasTimeRangeInput[],
  options?: {
    readonly resizedRange?: ResizedCanvasRange;
    readonly beforeThreads?: readonly CommentThread[];
  },
): CommentThread[] {
  return syncCanvasTimeRangesWithResult(sessionId, ranges, options).threads;
}

/**
 * Syncs canvas-originated bookmarks into the session's stored annotations,
 * returning save status alongside pre- and post-sync snapshots. With
 * `previousBookmarks`, only threads of these bookmarks are removed or resolved.
 */
export function syncCanvasBookmarksWithResult(
  sessionId: string,
  bookmarks: readonly CanvasBookmarkInput[],
  options?: {
    readonly beforeThreads?: readonly CommentThread[];
    readonly previousBookmarks?: readonly CanvasBookmarkInput[];
    readonly persist?: (threads: readonly CommentThread[]) => boolean;
  },
): CanvasSyncResult {
  const normalized = toBookmarkAnchors(bookmarks);
  return syncCanvasAnchors<BookmarkAnnotationAnchor>(
    sessionId,
    normalized,
    (a): a is BookmarkAnnotationAnchor => a?.kind === 'bookmark',
    {
      beforeThreads: options?.beforeThreads,
      previousAnchors:
        options?.previousBookmarks &&
        toBookmarkAnchors(options.previousBookmarks),
      persist: options?.persist,
    },
  );
}

/**
 * Syncs canvas-originated bookmarks into the session's stored annotations.
 * Adds auto-named entries for new bookmarks and removes unmodified auto-listed
 * entries whose bookmarks were deleted on the canvas.
 */
export function syncCanvasBookmarks(
  sessionId: string,
  bookmarks: readonly CanvasBookmarkInput[],
  options?: {readonly beforeThreads?: readonly CommentThread[]},
): CommentThread[] {
  return syncCanvasBookmarksWithResult(sessionId, bookmarks, options).threads;
}

/** Parallel arrays of canvas labels ready for WASM embind setters. */
export interface CanvasAnnotationLabels {
  readonly rangeBounds: number[];
  readonly rangeLabels: string[];
  readonly bookmarkTimes: number[];
  readonly bookmarkLabels: string[];
}

/** Extracts user note labels for all open canvas time ranges and bookmarks. */
export function extractCanvasAnnotationLabels(
  threads: readonly CommentThread[],
): CanvasAnnotationLabels {
  const rangeBounds: number[] = [];
  const rangeLabels: string[] = [];
  const bookmarkTimes: number[] = [];
  const bookmarkLabels: string[] = [];
  for (const thread of threads) {
    if (thread.resolved) continue;
    const label = thread.text.trim();
    if (!label) continue;
    const anchor = getThreadAnchor(thread);
    if (anchor?.kind === 'time_range') {
      const {startUs, endUs} = normalizeCanvasTimeRange(anchor);
      rangeBounds.push(startUs, endUs);
      rangeLabels.push(label);
    } else if (anchor?.kind === 'bookmark') {
      bookmarkTimes.push(anchor.timeUs);
      bookmarkLabels.push(label);
    }
  }
  return {rangeBounds, rangeLabels, bookmarkTimes, bookmarkLabels};
}

/** Result of updating an annotation note from a canvas pill editor. */
export interface CanvasNoteUpdateResult extends CanvasSyncResult {
  readonly changed: boolean;
}

/**
 * Returns the open thread that holds the note of a canvas time range or
 * bookmark, or undefined if the anchor has no open thread.
 */
export function findCanvasNoteThread(
  threads: readonly CommentThread[],
  anchor: TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor,
): CommentThread | undefined {
  const matchesAnchor = (thread: CommentThread): boolean => {
    if (thread.resolved) return false;
    const existing = getThreadAnchor(thread);
    return existing !== undefined && canvasAnchorsMatch(existing, anchor);
  };
  // Prefer the first open thread with a non-empty note to match
  // `extractCanvasAnnotationLabels`, falling back to the first open match.
  return (
    threads.find(
      (thread) => matchesAnchor(thread) && thread.text.trim().length > 0,
    ) ?? threads.find(matchesAnchor)
  );
}

/**
 * Updates (or creates) the stored annotation note for a canvas time range or
 * bookmark anchor, returning whether anything changed and whether storage
 * succeeded. Skips writes when no matching open thread exists and `nextText` is
 * empty, or when the existing thread already holds the same trimmed text.
 */
export function updateCanvasAnnotationNoteWithResult(
  sessionId: string,
  anchor: TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor,
  nextText: string,
  options?: {
    readonly beforeThreads?: readonly CommentThread[];
    readonly persist?: (threads: readonly CommentThread[]) => boolean;
  },
): CanvasNoteUpdateResult {
  if (!sessionId) {
    return {changed: false, saved: false, previous: [], threads: []};
  }
  const trimmed = nextText.trim();
  const current = loadCanvasThreads(sessionId, options?.beforeThreads);
  const match = findCanvasNoteThread(current, anchor);
  if (match ? match.text === trimmed : !trimmed) {
    return {changed: false, saved: true, previous: current, threads: current};
  }
  let updated: CommentThread[];
  if (match) {
    updated = current.map((thread) =>
      thread === match ? {...thread, text: trimmed} : thread,
    );
  } else {
    updated = trimStoredThreads([
      createCanvasThread(allocateThreadId(current), anchor, trimmed),
      ...current,
    ]);
  }
  return {
    changed: true,
    ...persistCanvasThreads(
      sessionId,
      current,
      updated,
      Boolean(options?.beforeThreads),
      options?.persist,
    ),
  };
}

/**
 * Returns the time at which Locate shows a thread, or infinity if the thread is
 * not anchored to a time.
 */
function getTimelinePositionUs(thread: CommentThread): number {
  const anchor = getThreadAnchor(thread);
  switch (anchor?.kind) {
    case 'event':
    case 'detail_field':
      return anchor.event.startUs;
    case 'flow':
      return anchor.direction === 'incoming'
        ? anchor.fromEvent.startUs
        : anchor.toEvent.startUs;
    case 'time_range':
    case 'view':
    case 'region':
      return Math.min(anchor.startUs, anchor.endUs);
    case 'bookmark':
    case 'counter':
      return anchor.timeUs;
    case undefined:
      return Infinity;
    default: {
      const exhaustive: never = anchor;
      return exhaustive;
    }
  }
}

/** Orders threads from the start of the timeline to its end. */
function compareTimelinePosition(a: CommentThread, b: CommentThread): number {
  const aUs = getTimelinePositionUs(a);
  const bUs = getTimelinePositionUs(b);
  return aUs === bUs ? 0 : aUs - bUs;
}

/**
 * Returns the text by which a thread can be found: its notes and replies, and
 * the names shown on its anchor and used by its events.
 */
function getSearchableText(thread: CommentThread): string {
  const anchor = getThreadAnchor(thread);
  return [
    thread.text,
    ...thread.replies.map((reply) => reply.text),
    thread.anchorOp,
    anchor ? formatAnnotationLabel(anchor) : '',
  ].join('\n');
}

/** Formats how long before `nowMs` the time `timeMs` was, e.g. '5m ago'. */
export function formatTimeAgo(timeMs: number, nowMs: number): string {
  const elapsedMs = nowMs - timeMs;
  if (elapsedMs < MINUTE_MS) return 'Just now';
  if (elapsedMs < HOUR_MS) return `${Math.floor(elapsedMs / MINUTE_MS)}m ago`;
  if (elapsedMs < DAY_MS) return `${Math.floor(elapsedMs / HOUR_MS)}h ago`;
  return `${Math.floor(elapsedMs / DAY_MS)}d ago`;
}

function numbersEqual(a: number | undefined, b: number | undefined): boolean {
  return Object.is(a, b);
}

/** Returns whether two event anchor identities are equal field-by-field. */
export function anchorEventEqual(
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

/** Throws for an annotation anchor kind that a `switch` does not handle. */
export function assertNeverAnchor(value: never): never {
  throw new Error(`Unexpected annotation anchor kind: ${String(value)}`);
}

/** Returns whether two typed annotation anchors are deeply equal. */
export function anchorEqual(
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
      return assertNeverAnchor(a);
  }
}

/** Normalizes a composer `CommentAnchor` into a typed `AnnotationAnchor`. */
function toAnnotationAnchor(
  anchor: CommentAnchor | null,
): AnnotationAnchor | undefined {
  if (!anchor) return undefined;
  return (
    anchor.annotation ??
    (anchor.event ? {kind: 'event', event: anchor.event} : undefined)
  );
}

/**
 * Returns whether two composer anchors have the same target. Labels are not
 * compared, because one can change once the event details are fetched.
 */
function hasSameTarget(
  a: CommentAnchor | null,
  b: CommentAnchor | null,
): boolean {
  if (
    a?.event &&
    b?.event &&
    a.selectionId !== undefined &&
    a.selectionId === b.selectionId &&
    a.event.startUs === b.event.startUs &&
    a.event.durationUs === b.event.durationUs &&
    a.event.trackName === b.event.trackName
  ) {
    return true;
  }
  return anchorEqual(toAnnotationAnchor(a), toAnnotationAnchor(b));
}

let lastAllocatedThreadId = 0;

function parseNumericId(id: string): number | undefined {
  if (!/^\d+$/.test(id)) return undefined;
  const parsed = Number(id);
  return Number.isSafeInteger(parsed) ? parsed : undefined;
}

function maxNumericThreadId(
  comments: readonly CommentThread[],
  initialMax: number,
  excludeMaxSafeInteger = false,
): number {
  let max = initialMax;
  for (const thread of comments) {
    const threadNum = parseNumericId(thread.id);
    if (
      threadNum !== undefined &&
      threadNum > max &&
      (!excludeMaxSafeInteger || Number.isSafeInteger(threadNum + 1))
    ) {
      max = threadNum;
    }
    for (const reply of thread.replies) {
      const replyNum = parseNumericId(reply.id);
      if (
        replyNum !== undefined &&
        replyNum > max &&
        (!excludeMaxSafeInteger || Number.isSafeInteger(replyNum + 1))
      ) {
        max = replyNum;
      }
    }
  }
  return max;
}

function observeThreadIds(comments: readonly CommentThread[]): void {
  lastAllocatedThreadId = maxNumericThreadId(
    comments,
    lastAllocatedThreadId,
    /* excludeMaxSafeInteger= */ true,
  );
}

/**
 * Allocates a monotonically increasing local thread/reply ID string, or a
 * random one once the numeric IDs in use leave no room to count on.
 */
export function allocateThreadId(
  comments: readonly CommentThread[] = [],
): string {
  const max = maxNumericThreadId(comments, lastAllocatedThreadId);
  // Above the largest safe integer, adding 1 does not give the next integer,
  // so every later ID would be the same. The dashes keep a random ID from
  // being counted as a numeric one.
  if (!Number.isSafeInteger(max + 1)) {
    lastAllocatedThreadId = maxNumericThreadId(
      comments,
      lastAllocatedThreadId,
      /* excludeMaxSafeInteger= */ true,
    );
    return crypto.getRandomValues(new Uint32Array(4)).join('-');
  }
  lastAllocatedThreadId = max + 1;
  return String(lastAllocatedThreadId);
}

function findThreadActionElement(
  host: HTMLElement,
  selector: string,
  threadId: string,
): HTMLElement | undefined {
  return Array.from(host.querySelectorAll<HTMLElement>(selector)).find(
    (el) => el.getAttribute('data-thread-id') === threadId,
  );
}

/**
 * How the host located an annotation: on its original event or time, on the
 * time of an event that was not found, or not at all.
 */
export type LocateOutcome = 'exact' | 'time_fallback' | 'not_found';

/** Payload emitted when a canvas-backed annotation is resolved or reopened. */
export interface ResolveAnnotationEvent {
  readonly anchor: AnnotationAnchor;
  readonly resolved: boolean;
}

/** Payload emitted whenever a user action mutates the session's annotations. */
export interface CommentsChangeEvent {
  readonly previous: readonly CommentThread[];
  readonly current: readonly CommentThread[];
  readonly deletedAnchor?: AnnotationAnchor;
  readonly resolvedAnchor?: ResolveAnnotationEvent;
  readonly saveFailed?: boolean;
  readonly syncCanvasOverlays?: boolean;
  readonly mergeCanvasOverlays?: boolean;
}

/** Anchor that a draft keeps while the selection changes. */
interface DraftAnchor {
  readonly anchor: CommentAnchor | null;
}

/** Text that the user typed and that is neither sent nor in an input. */
interface UnsentDraft {
  readonly kind: 'annotation' | 'reply' | 'note';
  readonly text: string;
  /** Thread of a reply or a note. */
  readonly threadId?: string;
  /** What an annotation was going to be anchored to. */
  readonly anchor?: DraftAnchor;
  /** The thread that the user saw when they edited its note. */
  readonly editedThread?: CommentThread;
}

/** Text of a panel that was closed before the text was sent. */
interface CommentDrafts {
  readonly sessionId: string;
  readonly text: string;
  readonly anchor?: DraftAnchor;
  readonly reply?: {readonly threadId: string; readonly text: string};
  readonly edit?: {
    readonly threadId: string;
    readonly text: string;
    readonly originalText: string;
    readonly originalResolved: boolean;
  };
  readonly unsent?: readonly UnsentDraft[];
}

const SAVE_FAILED_MESSAGE =
  'The annotations could not be saved in this browser.';
const MERGE_BLOCKED_MESSAGE = `Another tab changed these annotations, and both versions together exceed the limit of ${MAX_STORED_THREADS}. Yours are not saved. Export them, or delete some to save the rest.`;

function dirtyLimitError(): Observable<never> {
  return throwError(
    () =>
      new CommentsStoreError(
        'quota_exceeded',
        'Too many sessions have unsaved browser annotations. Export or clear one before editing more.',
      ),
  );
}

interface IdRenameMaps {
  readonly threadIds: ReadonlyMap<string, string>;
  readonly replyIds: ReadonlyMap<string, ReadonlyMap<string, string>>;
}

interface DirtyLocalSessionState {
  readonly diskRaw: string | undefined;
  readonly baseThreads: readonly CommentThread[];
  readonly threads: readonly CommentThread[];
  readonly blockedDiskRaw?: string;
  readonly unreadRenames?: IdRenameMaps;
}

const MAX_DIRTY_LOCAL_SESSIONS = 10;

type LocalCommitResult =
  | {
      readonly status: 'saved';
      readonly threads: readonly CommentThread[];
      readonly renamedThreadIds: ReadonlyMap<string, string>;
      readonly reconciled: boolean;
    }
  | {
      readonly status: 'staged';
      readonly threads: readonly CommentThread[];
      readonly reconciled: boolean;
    }
  | {
      readonly status: 'merge_blocked';
      readonly threads: readonly CommentThread[];
    }
  | {readonly status: 'dirty_limit'};

interface ReconcileIdRenames {
  readonly threadIds: Map<string, string>;
  readonly replyIds: Map<string, Map<string, string>>;
}

function composeIdRenames(
  prev: IdRenameMaps | undefined,
  next?: IdRenameMaps,
): IdRenameMaps | undefined {
  if (!prev?.threadIds.size && !prev?.replyIds.size) {
    return next?.threadIds.size || next?.replyIds.size ? next : undefined;
  }
  if (!next?.threadIds.size && !next?.replyIds.size) return prev;
  const threadIds = new Map<string, string>();
  for (const [k, v] of prev.threadIds) {
    threadIds.set(k, next.threadIds.get(v) ?? v);
  }
  for (const [k, v] of next.threadIds) {
    if (!threadIds.has(k)) threadIds.set(k, v);
  }
  const replyIds = new Map<string, Map<string, string>>();
  for (const [tid, map] of prev.replyIds) {
    const nextTid = next.threadIds.get(tid) ?? tid;
    const nextMap = next.replyIds.get(nextTid);
    replyIds.set(
      nextTid,
      new Map(Array.from(map, ([k, v]) => [k, nextMap?.get(v) ?? v])),
    );
  }
  for (const [tid, map] of next.replyIds) {
    const merged = replyIds.get(tid) ?? new Map<string, string>();
    for (const [k, v] of map) if (!merged.has(k)) merged.set(k, v);
    replyIds.set(tid, merged);
  }
  return {threadIds, replyIds};
}

function allocateDistinctId(usedIds: Set<string>): string {
  let candidate = allocateThreadId();
  while (usedIds.has(candidate)) {
    candidate = allocateThreadId();
  }
  usedIds.add(candidate);
  return candidate;
}

function threadsHaveSameAnchor(a: CommentThread, b: CommentThread): boolean {
  return (
    a.anchorOp === b.anchorOp &&
    anchorEqual(a.anchor, b.anchor) &&
    anchorEventEqual(a.anchorEvent, b.anchorEvent)
  );
}

function replyEqual(a: CommentReply, b: CommentReply): boolean {
  return (
    a.id === b.id &&
    a.author === b.author &&
    numbersEqual(a.createdAtMs, b.createdAtMs) &&
    numbersEqual(a.updatedAtMs, b.updatedAtMs) &&
    a.text === b.text
  );
}

function repliesEqual(
  a: readonly CommentReply[],
  b: readonly CommentReply[],
): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (!replyEqual(a[i], b[i])) return false;
  }
  return true;
}

function threadsListEqual(
  a: readonly CommentThread[],
  b: readonly CommentThread[],
): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (!threadEqual(a[i], b[i])) return false;
  }
  return true;
}

function threadEqual(a: CommentThread, b: CommentThread): boolean {
  return (
    a.id === b.id &&
    a.author === b.author &&
    a.initials === b.initials &&
    numbersEqual(a.createdAtMs, b.createdAtMs) &&
    numbersEqual(a.updatedAtMs, b.updatedAtMs) &&
    numbersEqual(a.version, b.version) &&
    threadsHaveSameAnchor(a, b) &&
    a.text === b.text &&
    a.resolved === b.resolved &&
    a.resolvedBy === b.resolvedBy &&
    repliesEqual(a.replies, b.replies)
  );
}

function mergeRepliesAgainstBase(
  baseReplies: readonly CommentReply[],
  dirtyReplies: readonly CommentReply[],
  externalReplies: readonly CommentReply[],
  usedIds: Set<string>,
  renamedReplyIds?: Map<string, string>,
): CommentReply[] {
  const baseById = new Map(baseReplies.map((r) => [r.id, r]));
  const dirtyById = new Map(dirtyReplies.map((r) => [r.id, r]));
  const externalById = new Map(externalReplies.map((r) => [r.id, r]));
  const merged: CommentReply[] = [];

  for (const reply of dirtyReplies) {
    const base = baseById.get(reply.id);
    if (!base) {
      const ext = externalById.get(reply.id);
      if (!ext) {
        merged.push(reply);
      } else if (!replyEqual(ext, reply)) {
        // Keep the persisted external reply's ID and re-ID the unsaved local one.
        const newId = allocateDistinctId(usedIds);
        renamedReplyIds?.set(reply.id, newId);
        merged.push({...reply, id: newId});
      }
      continue;
    }
    const ext = externalById.get(reply.id);
    const localChanged = !replyEqual(reply, base);
    if (!ext) {
      if (localChanged) merged.push(reply);
      continue;
    }
    const extChanged = !replyEqual(ext, base);
    merged.push(!localChanged && extChanged ? ext : reply);
  }

  for (const ext of externalReplies) {
    const base = baseById.get(ext.id);
    if (!base) {
      merged.push(ext);
    } else if (!dirtyById.has(ext.id) && !replyEqual(ext, base)) {
      merged.push(ext);
    }
  }
  return merged;
}

function mergeThreadAgainstBase(
  base: CommentThread,
  thread: CommentThread,
  ext: CommentThread,
  usedIds: Set<string>,
  renamedReplyIds?: Map<string, string>,
): {readonly merged: CommentThread; readonly conflictCopy?: CommentThread} {
  const localTextChanged = thread.text !== base.text;
  const extTextChanged = ext.text !== base.text;
  const localResolvedChanged = thread.resolved !== base.resolved;
  const localAnchorChanged = !threadsHaveSameAnchor(thread, base);
  const extAnchorChanged = !threadsHaveSameAnchor(ext, base);
  const mergedReplies = mergeRepliesAgainstBase(
    base.replies,
    thread.replies,
    ext.replies,
    usedIds,
    renamedReplyIds,
  );
  const anchorSource = localAnchorChanged ? thread : ext;
  const {
    anchor: _ignoredAnchor,
    anchorEvent: _ignoredAnchorEvent,
    ...rest
  } = thread;
  const merged: CommentThread = {
    ...rest,
    text: localTextChanged ? thread.text : ext.text,
    resolved: localResolvedChanged ? thread.resolved : ext.resolved,
    anchorOp: anchorSource.anchorOp,
    ...(anchorSource.anchorEvent
      ? {anchorEvent: anchorSource.anchorEvent}
      : {}),
    ...(anchorSource.anchor ? {anchor: anchorSource.anchor} : {}),
    replies: mergedReplies,
  };

  const textConflict =
    localTextChanged && extTextChanged && thread.text !== ext.text;
  const anchorConflict =
    localAnchorChanged &&
    extAnchorChanged &&
    !threadsHaveSameAnchor(thread, ext);
  const conflictCopy =
    textConflict || anchorConflict
      ? {
          ...ext,
          id: allocateDistinctId(usedIds),
          replies: [],
        }
      : undefined;
  return conflictCopy ? {merged, conflictCopy} : {merged};
}

/**
 * Merges the unsaved threads of this tab with what another tab stored in the
 * meantime. Returns undefined if the result would not fit in
 * `MAX_STORED_THREADS`, because then a note that a user wrote would be lost.
 */
function reconcileDirtyLocalThreads(
  dirty: DirtyLocalSessionState,
  externalThreads: readonly CommentThread[],
  renames?: ReconcileIdRenames,
): CommentThread[] | undefined {
  const baseById = new Map(dirty.baseThreads.map((t) => [t.id, t]));
  const dirtyById = new Map(dirty.threads.map((t) => [t.id, t]));
  const externalById = new Map(externalThreads.map((t) => [t.id, t]));
  const seedThreads = [...dirty.threads, ...externalThreads];
  observeThreadIds(seedThreads);
  const usedIds = new Set<string>();
  for (const t of seedThreads) {
    usedIds.add(t.id);
    for (const r of t.replies) {
      usedIds.add(r.id);
    }
  }

  const externallyAdded: CommentThread[] = [];
  for (const ext of externalThreads) {
    if (baseById.has(ext.id)) continue;
    externallyAdded.push(ext);
  }

  const reconciled: CommentThread[] = [];
  const conflictCopies: CommentThread[] = [];
  for (const thread of dirty.threads) {
    const base = baseById.get(thread.id);
    if (!base) {
      const ext = externalById.get(thread.id);
      if (!ext) {
        reconciled.push(thread);
      } else if (!threadEqual(ext, thread)) {
        // Keep the persisted external thread's ID and re-ID the unsaved local one.
        const newId = allocateDistinctId(usedIds);
        renames?.threadIds.set(thread.id, newId);
        reconciled.push({...thread, id: newId});
      }
      continue;
    }
    const ext = externalById.get(thread.id);
    const localChanged = !threadEqual(thread, base);
    if (!ext) {
      if (localChanged) reconciled.push(thread);
      continue;
    }
    const externalChanged = !threadEqual(ext, base);
    if (!localChanged) {
      reconciled.push(externalChanged ? ext : thread);
      continue;
    }
    if (!externalChanged) {
      reconciled.push(thread);
      continue;
    }

    const threadReplyRenames = renames ? new Map<string, string>() : undefined;
    const {merged, conflictCopy} = mergeThreadAgainstBase(
      base,
      thread,
      ext,
      usedIds,
      threadReplyRenames,
    );
    if (renames && threadReplyRenames && threadReplyRenames.size > 0) {
      renames.replyIds.set(thread.id, threadReplyRenames);
    }
    reconciled.push(merged);
    if (conflictCopy) {
      conflictCopies.push(conflictCopy);
    }
  }

  // Preserve threads that were modified externally after being deleted locally.
  for (const ext of externalThreads) {
    const base = baseById.get(ext.id);
    if (base && !dirtyById.has(ext.id) && !threadEqual(ext, base)) {
      conflictCopies.push(ext);
    }
  }

  const merged = [...externallyAdded, ...conflictCopies, ...reconciled];
  const authoredCount = merged.filter(
    (t) => !isAutoListedCanvasThread(t),
  ).length;
  return authoredCount <= MAX_STORED_THREADS
    ? trimStoredThreads(merged)
    : undefined;
}

/**
 * Threads of the local store, and the new IDs of unsaved threads and of unsaved
 * replies (by thread) whose IDs another tab has used in the meantime.
 */
export interface LocalThreadsForWrite {
  readonly threads: readonly CommentThread[];
  readonly renamedThreadIds: ReadonlyMap<string, string>;
  readonly renamedReplyIds: ReadonlyMap<string, ReadonlyMap<string, string>>;
}

function renameLocalIds(
  threads: readonly CommentThread[],
  {renamedThreadIds, renamedReplyIds}: LocalThreadsForWrite,
): readonly CommentThread[] {
  if (renamedThreadIds.size === 0 && renamedReplyIds.size === 0) return threads;
  return threads.map((thread) => {
    const replyIds = renamedReplyIds.get(thread.id);
    return {
      ...thread,
      id: renamedThreadIds.get(thread.id) ?? thread.id,
      replies: replyIds
        ? thread.replies.map((r) => ({...r, id: replyIds.get(r.id) ?? r.id}))
        : thread.replies,
    };
  });
}

/** Default `CommentsStore` backed by browser `localStorage`. */
@Injectable({providedIn: 'root'})
export class LocalStorageCommentsStore implements CommentsStore {
  readonly mode = 'local' as const;
  private readonly dirtySessions = new Map<string, DirtyLocalSessionState>();

  /** Returns whether `sessionId` currently has unsaved dirty edits in memory. */
  hasDirtySession(sessionId: string): boolean {
    return this.dirtySessions.has(sessionId);
  }

  /**
   * Returns the latest reconciled local threads for `sessionId`.
   *
   * An unsaved thread or reply gets a new ID if another tab has stored a
   * different one under its ID. As with `load`, only the returned threads tell
   * so: afterwards the old ID stands for the one of the other tab, so callers
   * must write with the IDs of their latest read. The write methods themselves
   * accept the ID that the unsaved thread or reply had until then.
   */
  currentThreads(sessionId: string): readonly CommentThread[] {
    if (!sessionId) return [];
    return this.readCurrentThreads(sessionId).threads;
  }

  load(sessionId: string): Observable<CommentsSnapshot> {
    if (!sessionId) {
      return of({
        threads: [],
        canWrite: false,
        maxThreads: MAX_STORED_THREADS,
      });
    }
    const {threads} = this.readCurrentThreads(sessionId);
    const saveFailed = this.dirtySessions.has(sessionId);
    return of({
      threads,
      canWrite: true,
      maxThreads: MAX_STORED_THREADS,
      ...(saveFailed ? {saveFailed: true} : {}),
    });
  }

  createThread(
    sessionId: string,
    input: CreateThreadInput,
  ): Observable<CommentThread> {
    if (!sessionId) {
      return throwError(
        () => new CommentsStoreError('invalid_argument', 'Missing session ID.'),
      );
    }
    const anchor =
      input.anchor !== undefined
        ? normalizeAnnotationAnchor(input.anchor)
        : undefined;
    if (input.anchor !== undefined && !anchor) {
      return throwError(
        () =>
          new CommentsStoreError(
            'invalid_argument',
            'Invalid annotation anchor.',
          ),
      );
    }
    const {
      threads: current,
      diskRaw,
      baseThreads,
      currentDiskRaw,
      blockedExternalThreads,
      renamedThreadIds,
      renamedReplyIds,
    } = this.readCurrentThreads(sessionId, /* persistReconciliation= */ false);
    const anchorEvent = anchor?.kind === 'event' ? anchor.event : undefined;
    const thread: CommentThread = {
      id: allocateThreadId(current),
      author: 'You',
      initials: 'ME',
      createdAtMs: Date.now(),
      anchorOp: input.anchorOp,
      ...(anchorEvent ? {anchorEvent} : {}),
      ...(anchor ? {anchor} : {}),
      text: input.text,
      resolved: false,
      replies: [],
    };
    const commit = this.commitThreads(
      sessionId,
      [thread, ...current],
      diskRaw,
      baseThreads,
      {
        hasCurrentDiskRaw: true,
        currentDiskRaw,
        blockedExternalThreads,
        unreadRenames: {
          threadIds: renamedThreadIds,
          replyIds: renamedReplyIds,
        },
      },
    );
    return this.commitResultToObservable(commit, (saved) => {
      const savedId = saved.renamedThreadIds.get(thread.id) ?? thread.id;
      return saved.threads.find((t) => t.id === savedId) ?? thread;
    });
  }

  addReply(
    sessionId: string,
    threadId: string,
    text: string,
  ): Observable<CommentThread> {
    return this.mutateThread(sessionId, threadId, (thread, all) => ({
      ...thread,
      replies: [
        ...thread.replies,
        {
          id: allocateThreadId(all),
          author: 'You',
          createdAtMs: Date.now(),
          text,
        },
      ],
    }));
  }

  updateThread(
    sessionId: string,
    threadId: string,
    patch: UpdateThreadInput,
  ): Observable<CommentThread> {
    const validatedAnchor =
      patch.anchor !== undefined
        ? normalizeAnnotationAnchor(patch.anchor)
        : undefined;
    if (patch.anchor !== undefined && !validatedAnchor) {
      return throwError(
        () =>
          new CommentsStoreError(
            'invalid_argument',
            'Invalid annotation anchor.',
          ),
      );
    }
    return this.mutateThread(sessionId, threadId, (thread) => {
      const {
        anchorEvent: existingAnchorEvent,
        anchor: existingAnchor,
        ...rest
      } = thread;
      const nextAnchor =
        patch.anchor !== undefined ? validatedAnchor : existingAnchor;
      const nextAnchorEvent =
        patch.anchor !== undefined
          ? nextAnchor?.kind === 'event'
            ? nextAnchor.event
            : undefined
          : existingAnchorEvent;
      return {
        ...rest,
        text: patch.text,
        anchorOp: patch.anchorOp ?? thread.anchorOp,
        ...(nextAnchorEvent ? {anchorEvent: nextAnchorEvent} : {}),
        ...(nextAnchor ? {anchor: nextAnchor} : {}),
      };
    });
  }

  setResolved(
    sessionId: string,
    threadId: string,
    resolved: boolean,
  ): Observable<CommentThread> {
    return this.mutateThread(sessionId, threadId, (thread) => ({
      ...thread,
      resolved,
    }));
  }

  deleteThread(sessionId: string, threadId: string): Observable<void> {
    if (!sessionId) {
      return throwError(
        () => new CommentsStoreError('invalid_argument', 'Missing session ID.'),
      );
    }
    const {
      threads: current,
      diskRaw,
      baseThreads,
      currentDiskRaw,
      blockedExternalThreads,
      renamedThreadIds,
      renamedReplyIds,
    } = this.readCurrentThreads(sessionId, /* persistReconciliation= */ false);
    const effectiveThreadId = renamedThreadIds.get(threadId) ?? threadId;
    const remaining = current.filter((c) => c.id !== effectiveThreadId);
    if (remaining.length === current.length) {
      return throwError(
        () => new CommentsStoreError('not_found', 'Thread not found.'),
      );
    }
    const commit = this.commitThreads(
      sessionId,
      remaining,
      diskRaw,
      baseThreads,
      {
        hasCurrentDiskRaw: true,
        currentDiskRaw,
        blockedExternalThreads,
        unreadRenames: {
          threadIds: renamedThreadIds,
          replyIds: renamedReplyIds,
        },
      },
    );
    return this.commitResultToObservable(commit, () => undefined);
  }

  deleteReply(
    sessionId: string,
    threadId: string,
    replyId: string,
  ): Observable<CommentThread> {
    return this.mutateThread(
      sessionId,
      threadId,
      (thread, _all, renamedReplies) => {
        const effectiveReplyId = renamedReplies?.get(replyId) ?? replyId;
        const replies = thread.replies.filter((r) => r.id !== effectiveReplyId);
        if (replies.length === thread.replies.length) {
          throw new CommentsStoreError('not_found', 'Reply not found.');
        }
        return {...thread, replies};
      },
    );
  }

  replaceAll(
    sessionId: string,
    threads: readonly CommentThread[],
  ): ReplaceAllResult {
    if (!sessionId) return {status: 'rejected'};
    const dirty = this.dirtySessions.get(sessionId);
    const currentDiskRaw = readDiskRaw(sessionId);
    const diskRaw = dirty ? dirty.diskRaw : currentDiskRaw;
    const baseThreads = dirty
      ? dirty.baseThreads
      : parseStoredComments(currentDiskRaw);
    const commit = this.commitThreads(
      sessionId,
      threads,
      diskRaw,
      baseThreads,
      {
        hasCurrentDiskRaw: true,
        currentDiskRaw,
        unreadRenames: dirty?.unreadRenames,
        consumeRenamesOnStage: true,
      },
    );
    if (commit.status === 'dirty_limit') return {status: 'rejected'};
    if (commit.status === 'saved' || commit.status === 'staged') {
      return {
        status: commit.status,
        threads: commit.threads,
        reconciled: commit.reconciled,
      };
    }
    return {status: commit.status, threads: commit.threads};
  }

  /**
   * Returns the latest threads like `currentThreads`, together with the IDs
   * that this read changed. A caller that then writes with the IDs of an
   * earlier read must map them with these.
   */
  readForWrite(sessionId: string): LocalThreadsForWrite {
    if (!sessionId) {
      return {
        threads: [],
        renamedThreadIds: new Map(),
        renamedReplyIds: new Map(),
      };
    }
    const {threads, renamedThreadIds, renamedReplyIds} =
      this.readCurrentThreads(sessionId);
    return {threads, renamedThreadIds, renamedReplyIds};
  }

  /**
   * Returns the threads of `stored` with only the change from `base` to `target`
   * applied to them, or undefined if the result has too many threads. `base` and
   * `target` have the IDs from before the read that returned `stored`.
   */
  applyChangeToStored(
    stored: LocalThreadsForWrite,
    base: readonly CommentThread[],
    target: readonly CommentThread[],
  ): CommentThread[] | undefined {
    return reconcileDirtyLocalThreads(
      {
        diskRaw: undefined,
        baseThreads: renameLocalIds(base, stored),
        threads: renameLocalIds(target, stored),
      },
      stored.threads,
    );
  }

  /** Says why the last edits of `sessionId` are not stored. */
  saveFailedReason(sessionId: string): string {
    return this.isMergeBlocked(sessionId)
      ? MERGE_BLOCKED_MESSAGE
      : SAVE_FAILED_MESSAGE;
  }

  private commitResultToObservable<T>(
    commit: LocalCommitResult,
    buildValue: (saved: {
      readonly threads: readonly CommentThread[];
      readonly renamedThreadIds: ReadonlyMap<string, string>;
    }) => T,
  ): Observable<T> {
    if (commit.status === 'saved') return of(buildValue(commit));
    if (commit.status === 'dirty_limit') return dirtyLimitError();
    if (commit.status === 'merge_blocked') {
      return throwError(
        () => new CommentsStoreError('storage_failed', MERGE_BLOCKED_MESSAGE),
      );
    }
    return throwError(
      () => new CommentsStoreError('storage_failed', SAVE_FAILED_MESSAGE),
    );
  }

  /**
   * Returns whether another tab stored changes that do not fit together with
   * the unsaved ones of this tab.
   */
  private isMergeBlocked(sessionId: string): boolean {
    const dirty = this.dirtySessions.get(sessionId);
    if (!dirty) return false;
    const currentRaw = readDiskRaw(sessionId);
    if (dirty.diskRaw === currentRaw) return false;
    if (currentRaw !== undefined && dirty.blockedDiskRaw === currentRaw) {
      return true;
    }
    const blocked = !reconcileDirtyLocalThreads(
      dirty,
      parseStoredComments(currentRaw),
    );
    if (blocked && currentRaw !== undefined) {
      this.dirtySessions.set(sessionId, {...dirty, blockedDiskRaw: currentRaw});
    }
    return blocked;
  }

  /**
   * Attempts to persist `threads` without staging them as dirty on failure.
   * Used by canvas edits that roll back or keep an editor open when storage fails.
   */
  trySaveWithoutStaging(
    sessionId: string,
    threads: readonly CommentThread[],
  ): boolean {
    if (!sessionId || this.isMergeBlocked(sessionId)) return false;
    const dirty = this.dirtySessions.get(sessionId);
    if (dirty && dirty.diskRaw !== readDiskRaw(sessionId)) return false;
    if (saveStoredComments(sessionId, trimStoredThreads(threads))) {
      this.dirtySessions.delete(sessionId);
      return true;
    }
    return false;
  }

  private readCurrentThreads(
    sessionId: string,
    persistReconciliation = true,
  ): {
    readonly threads: CommentThread[];
    readonly diskRaw: string | undefined;
    readonly baseThreads: readonly CommentThread[];
    readonly currentDiskRaw: string | undefined;
    readonly blockedExternalThreads?: readonly CommentThread[];
    readonly renamedThreadIds: ReadonlyMap<string, string>;
    readonly renamedReplyIds: ReadonlyMap<string, ReadonlyMap<string, string>>;
  } {
    const emptyThreadRenames = new Map<string, string>();
    const emptyReplyRenames = new Map<string, ReadonlyMap<string, string>>();
    const diskRaw = readDiskRaw(sessionId);
    const dirty = this.dirtySessions.get(sessionId);
    if (!dirty) {
      const diskThreads = parseStoredComments(diskRaw);
      return {
        threads: diskThreads,
        diskRaw,
        baseThreads: diskThreads,
        currentDiskRaw: diskRaw,
        renamedThreadIds: emptyThreadRenames,
        renamedReplyIds: emptyReplyRenames,
      };
    }
    if (dirty.diskRaw === diskRaw) {
      const unread = dirty.unreadRenames;
      if (persistReconciliation && unread) {
        this.dirtySessions.set(sessionId, {
          diskRaw: dirty.diskRaw,
          baseThreads: dirty.baseThreads,
          threads: dirty.threads,
          ...(dirty.blockedDiskRaw !== undefined
            ? {blockedDiskRaw: dirty.blockedDiskRaw}
            : {}),
        });
      }
      return {
        threads: [...dirty.threads],
        diskRaw: dirty.diskRaw,
        baseThreads: dirty.baseThreads,
        currentDiskRaw: diskRaw,
        renamedThreadIds: unread?.threadIds ?? emptyThreadRenames,
        renamedReplyIds: unread?.replyIds ?? emptyReplyRenames,
      };
    }
    const externalThreads = parseStoredComments(diskRaw);
    const renames: ReconcileIdRenames = {
      threadIds: new Map(),
      replyIds: new Map(),
    };
    const reconciled = reconcileDirtyLocalThreads(
      dirty,
      externalThreads,
      renames,
    );
    if (!reconciled) {
      // Both versions are kept: the unsaved one here, the other one in storage.
      if (
        persistReconciliation &&
        diskRaw !== undefined &&
        dirty.blockedDiskRaw !== diskRaw
      ) {
        this.dirtySessions.set(sessionId, {...dirty, blockedDiskRaw: diskRaw});
      }
      return {
        threads: [...dirty.threads],
        diskRaw: dirty.diskRaw,
        baseThreads: dirty.baseThreads,
        currentDiskRaw: diskRaw,
        blockedExternalThreads: externalThreads,
        renamedThreadIds: dirty.unreadRenames?.threadIds ?? emptyThreadRenames,
        renamedReplyIds: dirty.unreadRenames?.replyIds ?? emptyReplyRenames,
      };
    }
    const mergedRenames = composeIdRenames(dirty.unreadRenames, renames);
    if (persistReconciliation) {
      if (threadsListEqual(reconciled, externalThreads)) {
        this.dirtySessions.delete(sessionId);
      } else {
        this.setDirtySession(sessionId, {
          diskRaw,
          baseThreads: externalThreads,
          threads: reconciled,
        });
      }
    }
    return {
      threads: reconciled,
      diskRaw,
      baseThreads: externalThreads,
      currentDiskRaw: diskRaw,
      renamedThreadIds: mergedRenames?.threadIds ?? emptyThreadRenames,
      renamedReplyIds: mergedRenames?.replyIds ?? emptyReplyRenames,
    };
  }

  private commitThreads(
    sessionId: string,
    nextThreads: readonly CommentThread[],
    diskRaw: string | undefined,
    baseThreads: readonly CommentThread[],
    options?: {
      readonly hasCurrentDiskRaw?: boolean;
      readonly currentDiskRaw?: string | undefined;
      readonly blockedExternalThreads?: readonly CommentThread[];
      readonly unreadRenames?: IdRenameMaps;
      readonly consumeRenamesOnStage?: boolean;
    },
  ): LocalCommitResult {
    const trimmed = trimStoredThreads(nextThreads);
    const latestDiskRaw = options?.hasCurrentDiskRaw
      ? options.currentDiskRaw
      : readDiskRaw(sessionId);
    const renames: ReconcileIdRenames = {
      threadIds: new Map(),
      replyIds: new Map(),
    };
    // Storage differs from `diskRaw` if changes of another tab did not fit so
    // far. They must not be overwritten, but this edit may have made room.
    const reconciledExternal = latestDiskRaw !== diskRaw;
    const externalThreads = reconciledExternal
      ? (options?.blockedExternalThreads ?? parseStoredComments(latestDiskRaw))
      : undefined;
    const threadsToSave =
      !reconciledExternal || externalThreads === undefined
        ? trimmed
        : reconcileDirtyLocalThreads(
            {diskRaw, baseThreads, threads: trimmed},
            externalThreads,
            renames,
          );
    if (!threadsToSave) {
      const unreadRenames = composeIdRenames(options?.unreadRenames);
      return this.setDirtySession(sessionId, {
        diskRaw,
        baseThreads,
        threads: trimmed,
        ...(latestDiskRaw !== undefined ? {blockedDiskRaw: latestDiskRaw} : {}),
        ...(unreadRenames ? {unreadRenames} : {}),
      })
        ? {status: 'merge_blocked', threads: trimmed}
        : {status: 'dirty_limit'};
    }
    if (saveStoredComments(sessionId, threadsToSave)) {
      this.dirtySessions.delete(sessionId);
      return {
        status: 'saved',
        threads: threadsToSave,
        renamedThreadIds: renames.threadIds,
        reconciled: reconciledExternal,
      };
    }
    if (
      reconciledExternal &&
      externalThreads !== undefined &&
      threadsListEqual(threadsToSave, externalThreads)
    ) {
      this.dirtySessions.delete(sessionId);
      return {
        status: 'saved',
        threads: threadsToSave,
        renamedThreadIds: renames.threadIds,
        reconciled: true,
      };
    }
    const unreadRenames = options?.consumeRenamesOnStage
      ? undefined
      : composeIdRenames(options?.unreadRenames, renames);
    return this.setDirtySession(sessionId, {
      diskRaw: reconciledExternal ? latestDiskRaw : diskRaw,
      baseThreads:
        reconciledExternal && externalThreads !== undefined
          ? externalThreads
          : baseThreads,
      threads: threadsToSave,
      ...(unreadRenames ? {unreadRenames} : {}),
    })
      ? {
          status: 'staged',
          threads: threadsToSave,
          reconciled: reconciledExternal,
        }
      : {status: 'dirty_limit'};
  }

  private setDirtySession(
    sessionId: string,
    state: DirtyLocalSessionState,
  ): boolean {
    if (
      !this.dirtySessions.has(sessionId) &&
      this.dirtySessions.size >= MAX_DIRTY_LOCAL_SESSIONS
    ) {
      return false;
    }
    this.dirtySessions.set(sessionId, state);
    return true;
  }

  private mutateThread(
    sessionId: string,
    threadId: string,
    transform: (
      thread: CommentThread,
      all: readonly CommentThread[],
      renamedReplies?: ReadonlyMap<string, string>,
    ) => CommentThread,
  ): Observable<CommentThread> {
    if (!sessionId) {
      return throwError(
        () => new CommentsStoreError('invalid_argument', 'Missing session ID.'),
      );
    }
    const {
      threads: current,
      diskRaw,
      baseThreads,
      currentDiskRaw,
      blockedExternalThreads,
      renamedThreadIds,
      renamedReplyIds,
    } = this.readCurrentThreads(sessionId, /* persistReconciliation= */ false);
    const effectiveThreadId = renamedThreadIds.get(threadId) ?? threadId;
    const idx = current.findIndex((c) => c.id === effectiveThreadId);
    if (idx < 0) {
      return throwError(
        () => new CommentsStoreError('not_found', 'Thread not found.'),
      );
    }
    let updatedThread: CommentThread;
    try {
      updatedThread = transform(
        current[idx],
        current,
        renamedReplyIds.get(effectiveThreadId),
      );
    } catch (err) {
      return throwError(() => err);
    }
    const next = current.map((c, i) => (i === idx ? updatedThread : c));
    const commit = this.commitThreads(sessionId, next, diskRaw, baseThreads, {
      hasCurrentDiskRaw: true,
      currentDiskRaw,
      blockedExternalThreads,
      unreadRenames: {
        threadIds: renamedThreadIds,
        replyIds: renamedReplyIds,
      },
    });
    return this.commitResultToObservable(commit, (saved) => {
      const savedId =
        saved.renamedThreadIds.get(effectiveThreadId) ?? effectiveThreadId;
      return saved.threads.find((t) => t.id === savedId) ?? updatedThread;
    });
  }
}

/**
 * Keeps the unsent text of `CommentsPanel` in memory while the panel is closed.
 * The host of the panel provides it, because the panel is destroyed on close.
 */
@Injectable()
export class CommentDraftStore {
  private drafts?: CommentDrafts;

  save(drafts: CommentDrafts): void {
    this.drafts = drafts;
  }

  /** Removes the drafts and returns them if they belong to `sessionId`. */
  take(sessionId: string): CommentDrafts | undefined {
    const drafts = this.drafts;
    this.drafts = undefined;
    return drafts?.sessionId === sessionId ? drafts : undefined;
  }

  /** Discards any saved drafts immediately. */
  clear(): void {
    this.drafts = undefined;
  }
}

/** Comments tab of the right side panel of `TraceViewerContainer`. */
@Component({
  standalone: true,
  selector: 'comments-panel',
  templateUrl: './comments_panel.ng.html',
  styleUrls: ['./comments_panel.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    '[class.dark-theme]': 'darkTheme()',
    '[attr.data-theme]': 'darkTheme() ? "dark" : null',
  },
  hostDirectives: [ButtonKeyboardActivationDirective],
  imports: [
    ButtonKeyboardActivationDirective,
    FormsModule,
    MatButtonModule,
    MatIconModule,
    MatMenuModule,
    MatTooltipModule,
  ],
})
export class CommentsPanel implements OnInit {
  private static readonly EXPORT_STATUS_DURATION_MS = 2000;
  /** ID of the trace session. A trace without one cannot have comments. */
  readonly sessionId = input('');
  /** Monotonic revision counter bumped when storage changes outside the panel. */
  readonly revision = input(0);
  /** Whether the bookmarks feature flag is enabled (controls empty-state hint). */
  readonly bookmarksEnabled = input(false);
  /** Whether the surrounding trace viewer is using a dark theme/palette. */
  readonly darkTheme = input(false);
  /** Monotonic counter bumped when the host wants to focus the composer. */
  readonly focusComposerRequest = input(0);
  /** What a new comment is anchored to, or null for the trace view itself. */
  readonly anchor = input<CommentAnchor | null>(null);
  /** Returns the current visible time range when posting with no selection. */
  readonly getCurrentViewRange = input<
    | (() => {readonly startUs: number; readonly endUs: number} | undefined)
    | undefined
  >(undefined);
  /** Returns whether a canvas time-range or bookmark anchor is still on canvas. */
  readonly isCanvasAnchorActive = input<
    | ((
        anchor: TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor,
      ) => boolean)
    | undefined
  >(undefined);
  /** How the host handled the last `locateAnnotation`. */
  readonly locateOutcome = input<LocateOutcome | undefined>(undefined);
  /** Emits the typed anchor of an annotation when the user locates it. */
  readonly locateAnnotation = output<AnnotationAnchor>();
  /**
   * Emits the typed anchor of the annotation that the user points at or has the
   * keyboard focus on, or undefined when there is none any more. Emits nothing
   * when the panel is destroyed, so the host clears its preview then.
   */
  readonly previewAnnotation = output<AnnotationAnchor | undefined>();
  /** Emits the typed anchor of an annotation deleted from the panel. */
  readonly deleteAnnotation = output<AnnotationAnchor>();
  /**
   * Emits when a canvas-backed annotation (`time_range` or `bookmark`) is
   * resolved or reopened so the host can hide/restore its canvas overlay.
   */
  readonly resolveAnnotation = output<ResolveAnnotationEvent>();
  /** Emits before/after threads whenever a user action edits annotations. */
  readonly commentsChanged = output<CommentsChangeEvent>();
  /** Emits the accepted snapshot whenever the panel loads or refreshes threads. */
  readonly snapshotLoaded = output<CommentsSnapshot>();
  /** Emits when the threads could not be loaded or refreshed. */
  readonly snapshotFailed = output<void>();
  readonly openCountChange = output<number>();
  /** Emits right after a new annotation is posted from the composer. */
  readonly commentPosted = output<void>();
  readonly closePanel = output<void>();

  protected readonly comments = signal<readonly CommentThread[]>([]);
  private hasLoadedSession = false;
  protected readonly filterOptions = FILTER_OPTIONS;
  protected readonly filter = linkedSignal<string, CommentFilter>({
    source: this.sessionId,
    computation: () => 'open',
  });
  // Drafts and open boxes belong to a session, so they must not carry over to
  // the next one.
  protected readonly draftText = linkedSignal<string, string>({
    source: this.sessionId,
    computation: () => '',
  });
  /**
   * What the draft was anchored to when it was started. It is kept until the
   * draft is posted or cleared, so that selecting another event while typing
   * does not silently move the annotation there. Same-target updates refresh
   * the stored anchor (e.g. when async event details enrich the label), and
   * explicit `focusComposerRequest` signals re-anchor to the new target.
   */
  private readonly draftAnchor = linkedSignal<
    {
      readonly sessionId: string;
      readonly focusRequest: number;
      readonly anchor: CommentAnchor | null;
    },
    DraftAnchor | undefined
  >({
    source: () => ({
      sessionId: this.sessionId(),
      focusRequest: this.focusComposerRequest(),
      anchor: this.anchor(),
    }),
    computation: (source, previous) => {
      if (!previous || source.sessionId !== previous.source.sessionId) {
        return undefined;
      }
      const draft = previous.value;
      if (!draft) return undefined;
      if (
        source.focusRequest !== previous.source.focusRequest &&
        source.focusRequest > 0
      ) {
        return {anchor: source.anchor};
      }
      if (hasSameTarget(draft.anchor, source.anchor)) {
        return {anchor: source.anchor};
      }
      return draft;
    },
  });
  /** What the composer posts to: the anchor of the draft, if there is one. */
  protected readonly composerAnchor = computed(() => {
    const draft = this.draftAnchor();
    return draft ? draft.anchor : this.anchor();
  });
  /** Whether the selection moved away from the anchor of the draft. */
  protected readonly canReanchorDraft = computed(
    () => this.composerAnchor() !== this.anchor(),
  );
  /** Whether the last change could not be stored. */
  protected readonly saveFailed = linkedSignal<boolean>(() => {
    this.sessionId();
    this.revision();
    return false;
  });
  /** Says why the last change could not be stored. */
  protected readonly saveFailedReason = computed(() => {
    this.comments();
    return this.commentsStore instanceof LocalStorageCommentsStore
      ? this.commentsStore.saveFailedReason(this.sessionId())
      : SAVE_FAILED_MESSAGE;
  });
  /** ID of the thread that asks to confirm its deletion. */
  protected readonly deletingId = linkedSignal<string, string | undefined>({
    source: this.sessionId,
    computation: () => undefined,
  });
  /** The thread that the user was asked to delete, as it was then. */
  private deletingThread?: CommentThread;
  /** ID of the thread that was resolved last. */
  private readonly resolvedId = linkedSignal<string | undefined>(() => {
    this.sessionId();
    this.revision();
    this.filter();
    this.sort();
    this.searchText();
    return undefined;
  });
  /** The thread that just left the open threads because it was resolved. */
  protected readonly justResolved = computed(() =>
    this.filter() === 'open'
      ? this.comments().find((c) => c.id === this.resolvedId() && c.resolved)
      : undefined,
  );
  /** ID of the thread that `locateOutcome` is about. */
  protected readonly locatedId = linkedSignal<string | undefined>(() => {
    this.sessionId();
    this.filter();
    this.sort();
    this.searchText();
    return undefined;
  });
  /** Says why the timeline does not show the located annotation itself. */
  protected readonly locateMessage = computed(() => {
    switch (this.locateOutcome()) {
      case 'time_fallback':
        return 'Could not be identified in the loaded trace data. Showing its time instead.';
      case 'not_found':
        return 'Not found in the loaded trace data.';
      default:
        return '';
    }
  });
  protected readonly replyingId = linkedSignal<string, string | undefined>({
    source: this.sessionId,
    computation: () => undefined,
  });
  protected readonly replyText = linkedSignal<string, string>({
    source: this.sessionId,
    computation: () => '',
  });
  protected readonly editingId = linkedSignal<string, string | undefined>({
    source: this.sessionId,
    computation: () => undefined,
  });
  protected readonly editText = linkedSignal<string, string>({
    source: this.sessionId,
    computation: () => '',
  });
  private editOriginalText = '';
  private editOriginalResolved = false;
  /** The note that someone else saved while the user edits it. */
  protected readonly editConflict = linkedSignal<string, string | undefined>({
    source: this.sessionId,
    computation: () => undefined,
  });
  /** Unsent text whose input was closed or is used for something else. */
  protected readonly unsentDrafts = linkedSignal<
    string,
    readonly UnsentDraft[]
  >({
    source: this.sessionId,
    computation: () => [],
  });

  /** Transient status shown in the header after copying annotations. */
  protected readonly exportStatus = linkedSignal<string, string>({
    source: this.sessionId,
    computation: () => '',
  });
  /** Inline error message shown when a JSON import fails validation. */
  protected readonly importError = linkedSignal<string, string>({
    source: this.sessionId,
    computation: () => '',
  });
  /** Inline summary shown after a JSON import succeeds. */
  protected readonly importSummary = linkedSignal<string, string>({
    source: this.sessionId,
    computation: () => '',
  });
  /** Cross-session Replace import waiting for explicit user confirmation. */
  protected readonly pendingReplaceImport = linkedSignal<
    string,
    | {
        readonly sourceSessionId: string;
        readonly threads: readonly CommentThread[];
      }
    | undefined
  >({
    source: this.sessionId,
    computation: () => undefined,
  });
  protected readonly canWrite = signal(true);
  /** Whether the active session has completed a successful snapshot load. */
  protected readonly sessionSettled = signal(false);
  protected readonly viewerId = signal<string | undefined>(undefined);
  protected readonly readOnlyReason = signal('');
  protected readonly loadError = signal('');
  protected readonly writeError = linkedSignal<string, string>({
    source: this.sessionId,
    computation: () => '',
  });
  protected readonly legacyLocalThreads = signal<readonly CommentThread[]>([]);
  protected readonly legacyBannerDismissed = linkedSignal<string, boolean>({
    source: this.sessionId,
    computation: () => false,
  });
  protected readonly migratingLegacy = signal(false);
  private readonly refreshCounter = signal(0);
  /** ID of the session that the threads and the viewer's rights belong to. */
  private loadedSessionId?: string;
  /** What `writeError` is about: a thread ID, or one new annotation. */
  private writeErrorSource?: string | symbol;
  private pendingImportMode: ImportAnnotationsMode = 'merge';
  private importReadSeq = 0;
  private exportStatusTimer: ReturnType<typeof setTimeout> | undefined;
  private isDestroyed = false;
  /** Monotonic generation incremented on every session switch and destroy. */
  private sessionGeneration = 0;
  /** Monotonic revision incremented on every accepted write or external sync. */
  private writeRevision = 0;
  private readonly reloadAfterStaleLoad = signal(0);
  private lastTrackedSessionId: string | undefined;
  private readonly activeMutationSubs = new Set<Subscription>();
  private readonly threadMutationQueues = new Map<string, Array<() => void>>();
  private readonly pendingDraftRestores = new Set<() => void>();
  /** Drafts whose reply or note edit waits for the threads to be loaded. */
  private pendingThreadDrafts?: CommentDrafts;
  /** What the local store had right before the write that is in progress. */
  private storedBeforeWrite?: readonly CommentThread[];

  protected readonly openCount = computed(
    () => this.comments().filter((c) => !c.resolved).length,
  );

  protected readonly anchorLabel = computed(
    () => this.composerAnchor()?.label || 'Current trace view',
  );

  protected readonly sortOptions = SORT_OPTIONS;
  protected readonly sort = linkedSignal<string, CommentSort>({
    source: this.sessionId,
    computation: () => 'newest',
  });
  protected readonly sortLabel = computed(
    () => SORT_OPTIONS.find(({sort}) => sort === this.sort())?.label ?? '',
  );

  /** Text that the listed threads must contain. */
  protected readonly searchText = linkedSignal<string, string>({
    source: this.sessionId,
    computation: () => '',
  });
  /**
   * Keeps the search input mounted once focused below 4 threads until Escape
   * or all threads are removed, avoiding focus loss on clear and mid-click
   * layout shifts on blur.
   */
  protected readonly searchRetained = linkedSignal<string, boolean>({
    source: this.sessionId,
    computation: () => false,
  });
  protected readonly showSearch = computed(
    () =>
      this.comments().length >= MIN_THREADS_FOR_SEARCH ||
      this.searchText().length > 0 ||
      (this.searchRetained() && this.comments().length > 0),
  );

  protected readonly visibleComments = computed<readonly CommentThread[]>(
    () => {
      const showResolved = this.filter() === 'resolved';
      const query = this.searchText().trim().toLowerCase();
      const byTime = this.sort() === 'timeline';
      return this.comments()
        .filter(
          (c) =>
            c.resolved === showResolved &&
            (!query ||
              getSearchableText(c).toLowerCase().includes(query) ||
              this.hasOpenBox(c.id)),
        )
        .sort(
          (a, b) =>
            (byTime ? compareTimelinePosition(a, b) : 0) ||
            b.createdAtMs - a.createdAtMs,
        );
    },
  );

  private readonly composerInput =
    viewChild<ElementRef<HTMLTextAreaElement>>('composerInput');
  private readonly replyInput =
    viewChild<ElementRef<HTMLInputElement>>('replyInput');
  private readonly importJsonInput =
    viewChild<ElementRef<HTMLInputElement>>('importJsonInput');
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly injector = inject(Injector);
  private readonly draftStore = inject(CommentDraftStore, {optional: true});
  private readonly migrationSessions = inject(LegacyMigrationSessions);
  private readonly commentsStore: CommentsStore =
    inject(COMMENTS_STORE_TOKEN, {optional: true}) ??
    inject(LocalStorageCommentsStore);
  protected readonly isRemoteMode = this.commentsStore.mode === 'remote';
  protected readonly canImportJson = !this.isRemoteMode;

  constructor() {
    inject(DestroyRef).onDestroy(() => {
      this.isDestroyed = true;
      this.sessionGeneration += 1;
      this.restorePendingDrafts();
      this.cancelActiveMutations();
      this.clearExportStatusTimer();
      this.saveDrafts();
    });
    effect((onCleanup) => {
      const sessionId = this.sessionId();
      this.revision();
      this.reloadAfterStaleLoad();
      this.refreshCounter();
      const sub = untracked(() => {
        if (this.lastTrackedSessionId !== sessionId) {
          this.lastTrackedSessionId = sessionId;
          this.sessionGeneration += 1;
          this.cancelActiveMutations();
        }
        const gen = this.sessionGeneration;
        const readWriteRevision = this.writeRevision;
        this.hasLoadedSession = false;
        this.saveFailed.set(false);
        this.loadError.set('');
        if (this.loadedSessionId !== sessionId) {
          // What belongs to another session must not be shown, exported or
          // written to while this session loads, or if it cannot be loaded.
          this.sessionSettled.set(false);
          this.comments.set([]);
          if (this.isRemoteMode) {
            this.canWrite.set(false);
          }
          this.viewerId.set(undefined);
          this.readOnlyReason.set('');
          this.writeError.set('');
          this.legacyLocalThreads.set([]);
        }
        this.loadedSessionId = sessionId;
        if (!sessionId) {
          this.comments.set([]);
          this.canWrite.set(false);
          this.legacyLocalThreads.set([]);
          this.hasLoadedSession = true;
          this.sessionSettled.set(true);
          return undefined;
        }
        return this.commentsStore.load(sessionId).subscribe({
          next: (snapshot) => {
            if (
              this.isDestroyed ||
              this.sessionGeneration !== gen ||
              this.sessionId() !== sessionId
            ) {
              return;
            }
            if (readWriteRevision !== this.writeRevision) {
              this.reloadAfterStaleLoad.update((n) => n + 1);
              return;
            }
            this.syncLoadedSnapshot(sessionId, snapshot);
            this.snapshotLoaded.emit(snapshot);
            if (this.isRemoteMode) {
              this.legacyLocalThreads.set(loadStoredComments(sessionId));
              this.openCountChange.emit(this.openCount());
            }
          },
          error: (err: unknown) => {
            if (
              this.isDestroyed ||
              this.sessionGeneration !== gen ||
              this.sessionId() !== sessionId
            ) {
              return;
            }
            if (readWriteRevision !== this.writeRevision) {
              this.reloadAfterStaleLoad.update((n) => n + 1);
              return;
            }
            this.hasLoadedSession = true;
            if (this.isRemoteMode) {
              this.canWrite.set(false);
              this.sessionSettled.set(false);
              this.loadError.set(
                err instanceof CommentsStoreError
                  ? err.message
                  : 'Could not load shared annotations.',
              );
            } else {
              this.comments.set([]);
              this.sessionSettled.set(true);
            }
            this.snapshotFailed.emit();
          },
        });
      });
      if (sub) {
        onCleanup(() => {
          sub.unsubscribe();
        });
      }
    });
    // Move focus into the composer whenever the host opens Annotations for a
    // specific anchor (flow, detail field, or JSON selection), waiting for an
    // async session load to settle without stealing focus after errors,
    // read-only responses, or session switches.
    let handledFocusReq = 0;
    let pendingFocusReq = 0;
    let pendingFocusSessionId: string | undefined;
    effect(() => {
      const req = this.focusComposerRequest();
      const sessionId = this.sessionId();
      const settled = this.sessionSettled();
      const writable = this.canWrite();
      const hasError = Boolean(this.loadError());
      const composer = this.composerInput()?.nativeElement;
      if (req <= 0) return;
      if (req !== handledFocusReq && req !== pendingFocusReq) {
        pendingFocusReq = req;
        pendingFocusSessionId = sessionId;
      }
      if (pendingFocusReq !== req) return;
      if (sessionId !== pendingFocusSessionId) {
        handledFocusReq = req;
        pendingFocusReq = 0;
        return;
      }
      if (!settled) {
        if (hasError) {
          handledFocusReq = req;
          pendingFocusReq = 0;
        }
        return;
      }
      if (!writable || hasError) {
        handledFocusReq = req;
        pendingFocusReq = 0;
        return;
      }
      if (!composer) return;
      handledFocusReq = req;
      pendingFocusReq = 0;
      // Avoid horizontal scroll while MatDrawer is still translated off-screen.
      composer.focus({preventScroll: true});
      const body = this.host.nativeElement.querySelector(
        '.comments-body',
      ) as HTMLElement | null;
      if (body) body.scrollTop = 0;
    });
    let previewed: AnnotationAnchor | undefined;
    effect(() => {
      const anchor = this.previewAnchor();
      if (anchorEqual(anchor, previewed)) return;
      previewed = anchor;
      this.previewAnnotation.emit(anchor);
    });
    // A focused control that leaves a card that stays listed (such as Edit note
    // when an undo empties the note) reports no focusout either. Whether it is
    // gone, and whether the focus was moved elsewhere in the card, is only known
    // once the card is rendered again.
    effect(() => {
      this.visibleComments();
      this.deletingId();
      this.editingId();
      this.replyingId();
      if (this.focusedId() === undefined) return;
      afterNextRender(
        () => {
          this.clearFocusIfControlRemoved();
        },
        {injector: this.injector},
      );
    });
    effect(() => {
      if (this.migrationSessions.finishedCount() === 0) return;
      untracked(() => {
        this.dropUploadedLegacyThreads();
      });
    });
    // Clear open delete/reply prompts if an external revision removed their
    // thread (preventing stale prompts from attaching to a reused thread ID),
    // and close non-draft confirmation/undo prompts when the panel becomes
    // read-only or hits a load error.
    effect(() => {
      const current = this.comments();
      const writable = this.canWrite() && !this.loadError();
      if (!writable) {
        if (this.deletingId() !== undefined) this.deletingId.set(undefined);
        if (this.resolvedId() !== undefined) this.resolvedId.set(undefined);
      }
      if (!this.hasLoadedSession) return;
      if (current.length === 0) {
        this.searchText.set('');
        this.searchRetained.set(false);
      }
      const delId = this.deletingId();
      if (delId !== undefined) {
        // The deletion has to be confirmed again if the thread has changed.
        const latest = current.find((c) => c.id === delId);
        if (
          !latest ||
          !this.deletingThread ||
          !threadEqual(latest, this.deletingThread)
        ) {
          this.deletingId.set(undefined);
        }
      }
      const repId = this.replyingId();
      if (repId !== undefined && !current.some((c) => c.id === repId)) {
        const text = untracked(this.replyText);
        this.closeReplyBox();
        this.keepUnsentDraft({kind: 'reply', text, threadId: repId});
      }
      const editId = this.editingId();
      if (editId !== undefined) {
        const edited = current.find((c) => c.id === editId);
        if (
          !edited ||
          edited.text !== this.editOriginalText ||
          edited.resolved !== this.editOriginalResolved
        ) {
          this.onEditedThreadChanged(editId, edited);
        }
      }
    });
  }

  ngOnInit(): void {
    const drafts = this.draftStore?.take(this.sessionId());
    if (!drafts) return;
    this.draftText.set(drafts.text);
    if (drafts.anchor) {
      const currentAnchor = this.anchor();
      this.draftAnchor.set(
        this.focusComposerRequest() > 0 ||
          hasSameTarget(drafts.anchor.anchor, currentAnchor)
          ? {anchor: currentAnchor}
          : drafts.anchor,
      );
    }
    this.pendingThreadDrafts = drafts;
    this.unsentDrafts.set(drafts.unsent ?? []);
  }

  /** Syncs a loaded snapshot into panel state without re-emitting `snapshotLoaded`. */
  syncLoadedSnapshot(sessionId: string, snapshot: CommentsSnapshot): void {
    if (this.isDestroyed || this.sessionId() !== sessionId) return;
    this.comments.set(snapshot.threads);
    this.saveFailed.set(Boolean(snapshot.saveFailed));
    this.canWrite.set(snapshot.canWrite);
    this.viewerId.set(snapshot.viewerId);
    this.readOnlyReason.set(snapshot.readOnlyReason ?? '');
    this.loadError.set('');
    this.hasLoadedSession = true;
    this.sessionSettled.set(true);
    this.restoreThreadDrafts(snapshot.threads);
  }

  /**
   * Reopens the unsent reply and note edit once the threads are loaded. If their
   * thread is gone or was changed in the meantime, lists their text instead.
   */
  private restoreThreadDrafts(current: readonly CommentThread[]): void {
    const drafts = this.pendingThreadDrafts;
    this.pendingThreadDrafts = undefined;
    if (!drafts || drafts.sessionId !== this.sessionId()) return;
    let restoredThread: CommentThread | undefined;
    if (drafts.reply) {
      const target = current.find((c) => c.id === drafts.reply?.threadId);
      if (target) {
        this.replyingId.set(drafts.reply.threadId);
        this.replyText.set(drafts.reply.text);
        restoredThread = target;
      } else {
        this.listUnsentDraft({kind: 'reply', ...drafts.reply});
      }
    }
    if (drafts.edit) {
      const target = current.find((c) => c.id === drafts.edit?.threadId);
      if (
        target &&
        target.text === drafts.edit.originalText &&
        target.resolved === drafts.edit.originalResolved
      ) {
        this.editingId.set(drafts.edit.threadId);
        this.editText.set(drafts.edit.text);
        this.editOriginalText = drafts.edit.originalText;
        this.editOriginalResolved = drafts.edit.originalResolved;
        restoredThread = target;
      } else {
        const {threadId, text} = drafts.edit;
        this.listUnsentDraft({kind: 'note', threadId, text});
      }
    }
    this.filter.set(restoredThread?.resolved ? 'resolved' : 'open');
  }

  private saveDrafts(): void {
    const replyingId = this.replyingId();
    const editingId = this.editingId();
    const pending =
      this.pendingThreadDrafts?.sessionId === this.sessionId()
        ? this.pendingThreadDrafts
        : undefined;
    const reply =
      replyingId !== undefined && this.replyText().trim()
        ? {threadId: replyingId, text: this.replyText()}
        : pending?.reply;
    const edit =
      editingId !== undefined && this.editText() !== this.editOriginalText
        ? {
            threadId: editingId,
            text: this.editText(),
            originalText: this.editOriginalText,
            originalResolved: this.editOriginalResolved,
          }
        : pending?.edit;
    const text = this.draftText();
    const unsent = this.unsentDrafts();
    if (!text && !reply && !edit && unsent.length === 0) return;
    this.draftStore?.save({
      sessionId: this.sessionId(),
      text,
      anchor: this.draftAnchor(),
      reply,
      edit,
      unsent,
    });
  }

  /** Lists text that is in no input, so that it does not get lost. */
  private listUnsentDraft(draft: UnsentDraft): void {
    if (!draft.text.trim()) return;
    this.unsentDrafts.update((drafts) => [...drafts, draft]);
  }

  /** Puts unsent text back into its input, or lists it if that is in use. */
  private keepUnsentDraft(draft: UnsentDraft): void {
    if (draft.text.trim() && !this.reopenDraft(draft)) {
      this.listUnsentDraft(draft);
    }
  }

  /**
   * Puts `draft` into the box of its thread, or into the composer if it has
   * none. Returns false if that input is in use or could not be submitted.
   */
  private reopenDraft(draft: UnsentDraft): boolean {
    if (!untracked(() => this.canReopenDraft(draft))) return false;
    const thread = untracked(this.comments).find(
      (c) => c.id === draft.threadId,
    );
    if (!thread) {
      this.draftText.set(draft.text);
      if (draft.kind === 'annotation') this.draftAnchor.set(draft.anchor);
      return true;
    }
    if (draft.kind === 'reply') {
      this.replyingId.set(thread.id);
      this.replyText.set(draft.text);
      return true;
    }
    const original = draft.editedThread ?? thread;
    this.editingId.set(thread.id);
    this.editText.set(draft.text);
    this.editOriginalText = original.text;
    this.editOriginalResolved = original.resolved;
    return true;
  }

  /** Whether the input that `draft` belongs to can take it now. */
  protected canReopenDraft(draft: UnsentDraft): boolean {
    if (!this.canWrite() || Boolean(this.loadError())) return false;
    const thread = this.comments().find((c) => c.id === draft.threadId);
    if (!thread) return !this.draftText().trim();
    return draft.kind === 'reply'
      ? this.replyingId() === undefined
      : this.canModifyThread(thread) && this.editingId() === undefined;
  }

  protected editUnsentDraft(draft: UnsentDraft): void {
    // The list shows the thread as it is now, so its note can be replaced.
    if (!this.reopenDraft({...draft, editedThread: undefined})) return;
    this.discardUnsentDraft(draft);
    const thread = this.comments().find((c) => c.id === draft.threadId);
    if (thread) this.filter.set(thread.resolved ? 'resolved' : 'open');
  }

  protected discardUnsentDraft(draft: UnsentDraft): void {
    this.unsentDrafts.update((drafts) => drafts.filter((d) => d !== draft));
  }

  /**
   * Keeps the typed note when someone else has changed or deleted its thread. In
   * remote mode, the edit box stays open and shows the note of the other person.
   */
  private onEditedThreadChanged(
    threadId: string,
    edited: CommentThread | undefined,
  ): void {
    const text = untracked(this.editText);
    const isUnsaved =
      text !== this.editOriginalText && text.trim() !== edited?.text;
    if (isUnsaved && edited && this.isRemoteMode) {
      if (edited.text !== this.editOriginalText) {
        this.editConflict.set(edited.text);
      }
      this.editOriginalText = edited.text;
      this.editOriginalResolved = edited.resolved;
      // The thread is listed under the other filter if it was resolved or
      // reopened. `setFilter` is not used, because it closes the edit box.
      this.filter.set(edited.resolved ? 'resolved' : 'open');
      return;
    }
    this.cancelEditNote();
    if (!isUnsaved) return;
    if (!this.isRemoteMode) {
      this.listUnsentDraft({kind: 'note', text, threadId});
      return;
    }
    this.keepUnsentDraft({kind: 'note', text, threadId});
    this.writeErrorSource = threadId;
    this.writeError.set('This annotation was deleted by another collaborator.');
  }

  /** Whether the browser exposes the async Clipboard API in this context. */
  protected get canCopy(): boolean {
    return (
      typeof navigator !== 'undefined' &&
      typeof navigator.clipboard?.writeText === 'function'
    );
  }

  private buildExportMarkdown():
    | {readonly sessionId: string; readonly markdown: string}
    | undefined {
    const sessionId = this.sessionId();
    const threads = this.comments();
    if (!sessionId || threads.length === 0) return undefined;
    return {
      sessionId,
      markdown: formatAnnotationsMarkdown(sessionId, threads),
    };
  }

  /** Copies the session's annotations as Markdown to the clipboard. */
  protected async copyAsMarkdown(): Promise<void> {
    const payload = this.buildExportMarkdown();
    if (!payload) return;
    const clipboard = navigator.clipboard;
    if (!clipboard?.writeText) {
      this.showExportStatus('Copy failed');
      return;
    }
    try {
      await clipboard.writeText(payload.markdown);
      if (this.isDestroyed || this.sessionId() !== payload.sessionId) return;
      this.showExportStatus('Copied');
    } catch {
      if (this.isDestroyed || this.sessionId() !== payload.sessionId) return;
      this.showExportStatus('Copy failed');
    }
  }

  /** Reloads annotations from the active store (e.g., Refresh or Retry). */
  protected refreshComments(): void {
    this.writeError.set('');
    this.refreshCounter.update((n) => n + 1);
  }

  /** Downloads legacy browser-local annotations as JSON before migration. */
  protected exportLegacyJson(): void {
    const sessionId = this.sessionId();
    const legacy = this.legacyLocalThreads();
    if (!sessionId || legacy.length === 0) return;
    const portability = checkAnnotationsExportPortability(sessionId, legacy);
    if ('error' in portability) {
      this.writeError.set(portability.error);
      return;
    }
    CommentsPanel.downloadAnnotationFile(
      exportAnnotationsToJson(sessionId, legacy),
      formatAnnotationsJsonFilename(sessionId),
    );
  }

  protected async uploadLegacyComments(): Promise<void> {
    const sid = this.sessionId();
    if (
      !sid ||
      !this.isRemoteMode ||
      !this.canWrite() ||
      Boolean(this.loadError()) ||
      !this.legacyLocalThreads().length ||
      this.migratingLegacy()
    ) {
      return;
    }
    this.writeError.set('');
    // The upload goes on when the panel is closed, so another panel must not
    // send the same threads.
    if (this.migrationSessions.active.has(sid)) {
      this.writeError.set('These annotations are already being uploaded.');
      return;
    }
    // Another panel or tab may have uploaded threads since they were listed.
    const legacy = loadStoredComments(sid);
    this.legacyLocalThreads.set(legacy);
    if (legacy.length === 0) {
      this.refreshCounter.update((n) => n + 1);
      return;
    }
    this.migrationSessions.active.add(sid);
    this.migratingLegacy.set(true);
    const migrationGen = this.sessionGeneration;
    // Capture the exact serialized snapshot of each local thread we intend to
    // upload so concurrent edits in another tab are never deleted on cleanup.
    const originalById = new Map<string, string>(
      legacy.map((t) => [t.id, JSON.stringify(t)]),
    );
    const receipts = new LegacyMigrationReceipts(sid);
    const acknowledgedIds = new Set<string>();
    let failedCount = 0;
    let ambiguousCount = 0;
    let checkpointFailed = false;
    let abortReason = '';
    let remoteReadOnly = false;
    let remoteReadOnlyReason = '';
    try {
      const remoteSnapshot = await firstValueFrom(this.commentsStore.load(sid));
      if (!remoteSnapshot.canWrite) {
        abortReason = 'this session is read-only.';
        remoteReadOnly = true;
        remoteReadOnlyReason = remoteSnapshot.readOnlyReason ?? '';
      } else if (!remoteSnapshot.viewerId) {
        // Uploaded threads could not be told apart from those of others.
        abortReason = 'the server did not say who you are.';
      } else {
        const remoteById = new Map(
          remoteSnapshot.threads.map((t): [string, CommentThread] => [t.id, t]),
        );
        for (const thread of legacy) {
          try {
            const outcome = await this.uploadLegacyThread(
              sid,
              thread,
              remoteSnapshot.viewerId,
              remoteById,
              receipts,
            );
            if (outcome === 'acknowledged') {
              acknowledgedIds.add(thread.id);
            } else if (outcome === 'checkpoint_failed') {
              checkpointFailed = true;
              break;
            } else {
              ambiguousCount += 1;
            }
          } catch {
            failedCount += 1;
          }
        }
      }
    } catch {
      failedCount = legacy.length;
    } finally {
      this.migrationSessions.active.delete(sid);
      if (!this.isDestroyed) {
        this.migratingLegacy.set(false);
      }
    }
    if (abortReason) {
      if (
        !this.isDestroyed &&
        this.sessionGeneration === migrationGen &&
        this.sessionId() === sid
      ) {
        if (remoteReadOnly) {
          this.canWrite.set(false);
          this.readOnlyReason.set(remoteReadOnlyReason);
        }
        this.writeError.set(
          `Could not upload local annotations: ${abortReason}`,
        );
      }
      return;
    }
    // Remove ONLY explicitly acknowledged, unchanged originals from the latest
    // local storage list so concurrent edits in another tab are preserved.
    let cleanupFailed = false;
    let remainingLocal = loadStoredComments(sid);
    if (acknowledgedIds.size > 0) {
      const removedIds = new Set<string>();
      const nextLocal = remainingLocal.filter((t) => {
        if (
          acknowledgedIds.has(t.id) &&
          originalById.get(t.id) === JSON.stringify(t)
        ) {
          removedIds.add(t.id);
          return false;
        }
        return true;
      });
      if (removedIds.size > 0) {
        if (saveStoredComments(sid, nextLocal)) {
          for (const id of removedIds) {
            receipts.removeThread(id);
          }
          remainingLocal = nextLocal;
        } else {
          cleanupFailed = true;
        }
      }
      this.migrationSessions.finishedCount.update((n) => n + 1);
    }
    if (
      this.isDestroyed ||
      this.sessionGeneration !== migrationGen ||
      this.sessionId() !== sid
    ) {
      return;
    }
    this.legacyLocalThreads.set(remainingLocal);
    const errors: string[] = [];
    if (checkpointFailed) {
      errors.push(
        'Could not save migration progress in browser storage; remaining items kept locally.',
      );
    }
    if (failedCount > 0) {
      errors.push(
        `Could not upload ${failedCount} local annotations; remaining items kept locally.`,
      );
    }
    if (ambiguousCount > 0) {
      errors.push(
        `Kept ${ambiguousCount} ambiguous local ${ambiguousCount === 1 ? 'annotation' : 'annotations'} locally.`,
      );
    }
    if (cleanupFailed) {
      errors.push(
        'Uploaded annotations could not be removed from browser storage.',
      );
    }
    if (errors.length > 0) {
      this.writeError.set(errors.join(' '));
    }
    this.refreshCounter.update((n) => n + 1);
  }

  /** Updates the panel if another one uploaded some of its local threads. */
  private dropUploadedLegacyThreads(): void {
    const shown = this.legacyLocalThreads();
    if (shown.length === 0) return;
    const stored = loadStoredComments(this.sessionId());
    if (shown.every((t) => stored.some((s) => s.id === t.id))) return;
    this.legacyLocalThreads.set(stored);
    this.refreshCounter.update((n) => n + 1);
  }

  /**
   * Uploads what is missing of a browser-local thread. The receipts are stored
   * before and after each request. If the answer to a request got lost, the
   * threads of the server tell whether it has to be sent again.
   */
  private async uploadLegacyThread(
    sid: string,
    thread: CommentThread,
    viewerId: string,
    remoteById: Map<string, CommentThread>,
    receipts: LegacyMigrationReceipts,
  ): Promise<'acknowledged' | 'ambiguous' | 'checkpoint_failed'> {
    const text = thread.text;
    const {anchorOp, anchor} = boundLegacyAnchorPayload(thread);
    const anchorJson = JSON.stringify([anchorOp, anchor ?? null]);
    const saved = receipts.getThread(thread.id);
    let remote: CommentThread | undefined;
    if (saved) {
      const candidates = Array.from(remoteById.values()).filter((c) =>
        saved.remoteThreadId !== undefined
          ? c.id === saved.remoteThreadId
          : !receipts.hasRemoteThread(c.id) &&
            !saved.otherRemoteThreadIds?.includes(c.id) &&
            c.author === viewerId &&
            c.text === saved.text &&
            serializeLegacyAnchor(c) === saved.anchorJson,
      );
      remote = candidates[0];
      if (
        candidates.length > 1 ||
        (!remote && saved.remoteThreadId !== undefined) ||
        (remote &&
          (remote.author !== viewerId ||
            remote.text !== saved.text ||
            serializeLegacyAnchor(remote) !== saved.anchorJson ||
            text !== saved.text ||
            anchorJson !== saved.anchorJson)) ||
        (saved.resolvedUploaded && !thread.resolved)
      ) {
        return 'ambiguous';
      }
    }
    if (!remote) {
      const otherRemoteThreadIds = Array.from(remoteById.values())
        .filter(
          (c) =>
            c.author === viewerId &&
            c.text === text &&
            serializeLegacyAnchor(c) === anchorJson,
        )
        .map((c) => c.id);
      if (
        !receipts.saveThread(thread.id, {
          text,
          anchorJson,
          ...(otherRemoteThreadIds.length > 0 ? {otherRemoteThreadIds} : {}),
        })
      ) {
        return 'checkpoint_failed';
      }
      try {
        remote = await firstValueFrom(
          this.commentsStore.createThread(sid, {
            anchorOp,
            anchor,
            text,
          }),
        );
      } catch (err) {
        if (isDefiniteRejection(err)) receipts.removeThread(thread.id);
        throw err;
      }
    }
    remoteById.set(remote.id, remote);
    const receipt = {...saved, text, anchorJson, remoteThreadId: remote.id};
    if (
      saved?.remoteThreadId === undefined &&
      !receipts.saveThread(thread.id, receipt)
    ) {
      return 'checkpoint_failed';
    }

    const savedReplies = receipts.getReplies(thread.id);
    const localTextById = new Map(thread.replies.map((r) => [r.id, r.text]));
    for (const [id, reply] of savedReplies) {
      if (reply.uploaded && localTextById.get(id) !== reply.text) {
        return 'ambiguous';
      }
    }
    const remoteTexts = remote.replies
      .filter((r) => r.author === viewerId)
      .map((r) => r.text);
    const uploadedTexts: string[] = [];
    for (const {id, text: replyText} of thread.replies) {
      const savedReply = savedReplies.get(id);
      const isOnServer =
        savedReply !== undefined &&
        hasOrderedSubsequence(remoteTexts, [...uploadedTexts, savedReply.text]);
      if (savedReply?.uploaded && !isOnServer) return 'ambiguous';
      if (isOnServer && savedReply.text === replyText) {
        uploadedTexts.push(replyText);
        if (
          !savedReply.uploaded &&
          !receipts.saveReply(thread.id, id, {text: replyText, uploaded: true})
        ) {
          return 'checkpoint_failed';
        }
        continue;
      }
      if (
        !receipts.saveReply(thread.id, id, {text: replyText, uploaded: false})
      ) {
        return 'checkpoint_failed';
      }
      try {
        remote = await firstValueFrom(
          this.commentsStore.addReply(sid, remote.id, replyText),
        );
      } catch (err) {
        if (isDefiniteRejection(err)) receipts.removeReply(thread.id, id);
        throw err;
      }
      remoteById.set(remote.id, remote);
      if (
        !receipts.saveReply(thread.id, id, {text: replyText, uploaded: true})
      ) {
        return 'checkpoint_failed';
      }
    }
    if (thread.resolved && !saved?.resolvedUploaded && !remote.resolved) {
      remote = await firstValueFrom(
        this.commentsStore.setResolved(sid, remote.id, true, remote.version),
      );
      remoteById.set(remote.id, remote);
      if (
        !receipts.saveThread(thread.id, {...receipt, resolvedUploaded: true})
      ) {
        return 'checkpoint_failed';
      }
    }
    return 'acknowledged';
  }

  /** Downloads the session's annotations as a versioned `.json` file. */
  protected downloadJson(): void {
    const sessionId = this.sessionId();
    const threads = this.comments();
    if (!sessionId || threads.length === 0) return;
    const portability = checkAnnotationsExportPortability(sessionId, threads);
    if ('error' in portability) {
      this.importSummary.set('');
      this.importError.set(portability.error);
      return;
    }
    this.importError.set('');
    CommentsPanel.downloadAnnotationFile(
      exportAnnotationsToJson(sessionId, threads),
      formatAnnotationsJsonFilename(sessionId),
    );
  }

  /** Opens the hidden file picker to import annotations JSON in `mode`. */
  protected triggerImportJson(mode: ImportAnnotationsMode): void {
    this.pendingImportMode = mode;
    const inputEl = this.importJsonInput()?.nativeElement;
    if (!inputEl) return;
    inputEl.value = '';
    inputEl.click();
  }

  /** Reads and imports the selected annotations JSON file. */
  protected async onImportJsonFileSelected(event: Event): Promise<void> {
    const inputEl = event.target as HTMLInputElement | null;
    const file = inputEl?.files?.[0];
    if (!file) return;
    const sessionId = this.sessionId();
    const mode = this.pendingImportMode;
    const gen = this.sessionGeneration;
    const readSeq = ++this.importReadSeq;
    // Clear any stale Replace confirmation before awaiting the new file.
    this.pendingReplaceImport.set(undefined);
    if (file.size > MAX_IMPORT_FILE_BYTES) {
      this.importSummary.set('');
      this.importError.set('Import file exceeds the 2 MiB size limit.');
      return;
    }
    try {
      const rawJson = await file.text();
      if (
        this.isDestroyed ||
        this.sessionGeneration !== gen ||
        this.importReadSeq !== readSeq ||
        this.sessionId() !== sessionId
      ) {
        return;
      }
      this.importAnnotationsJsonText(rawJson, mode);
    } catch {
      if (
        this.isDestroyed ||
        this.sessionGeneration !== gen ||
        this.importReadSeq !== readSeq ||
        this.sessionId() !== sessionId
      ) {
        return;
      }
      this.pendingReplaceImport.set(undefined);
      this.importSummary.set('');
      this.importError.set('Could not read the selected JSON file.');
    }
  }

  /** Confirms a staged cross-session or unknown-source Replace import. */
  protected confirmPendingReplace(): void {
    const pending = this.pendingReplaceImport();
    const sessionId = this.sessionId();
    if (!pending || !sessionId || !this.canImportJson) return;
    this.pendingReplaceImport.set(undefined);
    this.commitImportedThreads(sessionId, pending.threads, 'replace', {
      skippedCount: 0,
      capSkippedCount: 0,
      crossSessionWarning:
        Boolean(pending.sourceSessionId) &&
        pending.sourceSessionId !== sessionId,
      sourceSessionId: pending.sourceSessionId,
    });
  }

  /** Cancels a staged cross-session Replace import without modifying threads. */
  protected cancelPendingReplace(): void {
    this.pendingReplaceImport.set(undefined);
  }

  /** Parses, merges or replaces, and persists an annotations JSON string. */
  importAnnotationsJsonText(
    rawJson: string,
    mode: ImportAnnotationsMode,
  ): void {
    const sessionId = this.sessionId();
    if (!sessionId || !this.canImportJson) return;
    this.pendingReplaceImport.set(undefined);
    const parsed = parseAnnotationsJson(rawJson, sessionId);
    if ('error' in parsed) {
      this.importSummary.set('');
      this.importError.set(parsed.error);
      return;
    }
    if (mode === 'replace') {
      if (parsed.threads.length === 0) {
        // Replacing with nothing would only delete what the session has.
        this.importSummary.set('');
        this.importError.set(
          'The file has no valid annotations. The existing ones were kept.',
        );
        return;
      }
      const droppedCount = parsed.skippedCount + parsed.capSkippedCount;
      if (droppedCount > 0) {
        this.importSummary.set('');
        this.importError.set(
          `Cannot replace annotations: ${droppedCount} ${droppedCount === 1 ? 'entry was' : 'entries were'} invalid or exceeded limits. The existing annotations were kept.`,
        );
        return;
      }
      if (parsed.crossSessionWarning || !parsed.sourceSessionId) {
        this.importError.set('');
        this.importSummary.set('');
        this.pendingReplaceImport.set({
          sourceSessionId: parsed.sourceSessionId,
          threads: parsed.threads,
        });
        return;
      }
    }
    this.commitImportedThreads(sessionId, parsed.threads, mode, {
      skippedCount: parsed.skippedCount,
      capSkippedCount: parsed.capSkippedCount,
      crossSessionWarning: parsed.crossSessionWarning,
      sourceSessionId: parsed.sourceSessionId,
    });
  }

  private commitImportedThreads(
    sessionId: string,
    importedThreads: readonly CommentThread[],
    mode: ImportAnnotationsMode,
    meta: {
      readonly skippedCount: number;
      readonly capSkippedCount: number;
      readonly crossSessionWarning: boolean;
      readonly sourceSessionId: string;
    },
  ): void {
    const existingThreads = this.readCurrentLocalThreads(sessionId, () =>
      this.comments(),
    );
    const merged = mergeImportedThreads(
      existingThreads,
      importedThreads,
      mode,
      MAX_STORED_THREADS,
    );
    if (mode === 'merge' && merged.addedCount === 0) {
      // No-op merge: refresh displayed threads from latest storage without
      // issuing a destructive write or rebuilding canvas-only overlays.
      this.reloadAfterStaleLoad.update((n) => n + 1);
      this.importError.set('');
      this.importSummary.set(this.formatImportSummary(merged, meta));
      return;
    }
    const result = this.commentsStore.replaceAll?.(
      sessionId,
      merged.threads,
    ) ?? {status: 'rejected' as const};
    if (result.status === 'rejected') {
      this.importSummary.set('');
      this.importError.set(
        'The annotations were not imported, because too many sessions have unsaved annotations in this browser.',
      );
      return;
    }
    const saved = result.status === 'saved';
    // Use the reconciled latest threads as the Undo baseline (`previous`).
    this.comments.set(existingThreads);
    if (mode === 'replace') {
      // Reset all open thread prompts even if replacement reuses existing IDs.
      this.deletingId.set(undefined);
      this.cancelEditNote();
      this.closeReplyBox();
      this.resolvedId.set(undefined);
      this.locatedId.set(undefined);
    }
    const committedThreads = this.threadsAfterWrite(() => result.threads);
    this.applyCommittedComments(committedThreads, !saved, {
      syncCanvasOverlays: true,
      mergeCanvasOverlays: mode === 'merge',
    });
    if (!saved) {
      this.importSummary.set('');
      this.importError.set(
        'Imported annotations could not be saved in this browser.',
      );
      return;
    }
    this.importError.set('');
    this.importSummary.set(this.formatImportSummary(merged, meta));
  }

  private formatImportSummary(
    merged: {
      readonly addedCount: number;
      readonly divergentCount: number;
      readonly duplicateCount: number;
      readonly capSkippedCount: number;
    },
    meta: {
      readonly skippedCount: number;
      readonly capSkippedCount: number;
      readonly crossSessionWarning: boolean;
      readonly sourceSessionId: string;
    },
  ): string {
    const parts = [
      `Imported ${merged.addedCount} ${merged.addedCount === 1 ? 'annotation' : 'annotations'}.`,
    ];
    if (merged.divergentCount > 0) {
      parts.push(
        `${merged.divergentCount} divergent ${merged.divergentCount === 1 ? 'thread' : 'threads'} added separately.`,
      );
    }
    const skipped =
      meta.skippedCount +
      meta.capSkippedCount +
      merged.duplicateCount +
      merged.capSkippedCount;
    if (skipped > 0) {
      parts.push(`${skipped} skipped.`);
    }
    if (meta.crossSessionWarning) {
      parts.push(`Source session (${meta.sourceSessionId}) differs.`);
    }
    return parts.join(' ');
  }

  /** Downloads the session's annotations as a `.md` file. */
  protected downloadMarkdown(): void {
    const payload = this.buildExportMarkdown();
    if (!payload) return;
    CommentsPanel.downloadAnnotationFile(
      payload.markdown,
      formatAnnotationsFilename(payload.sessionId),
    );
  }

  /** Downloads annotation text without requiring an open panel. */
  static downloadAnnotationFile(content: string, filename: string): void {
    const blob = new Blob([content], {type: 'application/octet-stream'});
    const url = objectUrlFromSafeSource(blob);
    let link: HTMLAnchorElement | undefined;
    let clicked = false;
    try {
      link = document.createElement('a');
      setAnchorHref(link, url);
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      clicked = true;
    } finally {
      link?.remove();
      if (clicked) {
        setTimeout(() => {
          URL.revokeObjectURL(url);
        }, 0);
      } else {
        URL.revokeObjectURL(url);
      }
    }
  }

  private showExportStatus(message: string): void {
    this.clearExportStatusTimer();
    this.exportStatus.set(message);
    this.exportStatusTimer = setTimeout(() => {
      this.exportStatusTimer = undefined;
      this.exportStatus.set('');
    }, CommentsPanel.EXPORT_STATUS_DURATION_MS);
  }

  private clearExportStatusTimer(): void {
    if (this.exportStatusTimer !== undefined) {
      clearTimeout(this.exportStatusTimer);
      this.exportStatusTimer = undefined;
    }
  }
  /** Formats how long ago a comment or reply was written. */
  protected timeAgo(createdAtMs: number): string {
    return formatTimeAgo(createdAtMs, Date.now());
  }

  private readonly visibleIds = computed<ReadonlySet<string>>(
    () => new Set(this.visibleComments().map((c) => c.id)),
  );
  protected readonly hoveredId = this.createVisibleIdSignal();
  protected readonly focusedId = this.createVisibleIdSignal();

  /** Anchor of the thread to preview on the timeline. */
  private readonly previewAnchor = computed(() => {
    const id = this.hoveredId() ?? this.focusedId();
    if (id === undefined) return undefined;
    const thread = this.visibleComments().find((c) => c.id === id);
    return thread && getThreadAnchor(thread);
  });

  /**
   * Holds the ID of a listed thread until the thread is not listed anymore. A
   * card that is removed reports neither mouseleave nor focusout.
   */
  private createVisibleIdSignal(): WritableSignal<string | undefined> {
    return linkedSignal<
      {readonly sessionId: string; readonly ids: ReadonlySet<string>},
      string | undefined
    >({
      source: () => ({sessionId: this.sessionId(), ids: this.visibleIds()}),
      computation: ({sessionId, ids}, previous) =>
        previous?.value !== undefined &&
        previous.source.sessionId === sessionId &&
        ids.has(previous.value)
          ? previous.value
          : undefined,
    });
  }

  /** The control that set `focusedId` and its card, to notice its removal. */
  private focusedControl?: {
    readonly element: Element;
    readonly card: Element | null;
  };

  /** Previews a thread on keyboard focus, but not when a click focuses it. */
  protected onCardFocusIn(threadId: string, event: FocusEvent): void {
    const target = event.target;
    if (target instanceof Element && target.matches(':focus-visible')) {
      this.focusedControl = {
        element: target,
        card: target.closest('.comments-card'),
      };
      this.focusedId.set(threadId);
    }
  }

  protected onCardFocusOut(): void {
    this.focusedControl = undefined;
    this.focusedId.set(undefined);
  }

  /** Clears `focusedId` once its control is gone and its card lost the focus. */
  private clearFocusIfControlRemoved(): void {
    if (!this.focusedControl) return;
    const {element, card} = this.focusedControl;
    if (element.isConnected || card?.contains(document.activeElement)) return;
    this.onCardFocusOut();
  }

  /** Returns whether the user is replying to, editing or deleting a thread. */
  private hasOpenBox(threadId: string): boolean {
    return (
      this.replyingId() === threadId ||
      this.editingId() === threadId ||
      this.deletingId() === threadId
    );
  }

  /** Returns whether this panel instance has finished loading its active session. */
  hasLoadedSnapshot(): boolean {
    return this.hasLoadedSession;
  }

  /** Returns the current in-memory threads displayed by the panel. */
  currentThreads(): readonly CommentThread[] {
    return this.comments();
  }

  /**
   * Applies externally restored threads (for example from unified undo/redo)
   * directly without round-tripping through `localStorage`.
   */
  applyExternalThreads(
    threads: readonly CommentThread[],
    saveFailed: boolean,
  ): void {
    this.writeRevision += 1;
    this.resolvedId.set(undefined);
    // Shallow-copy so `saveFailedReason` recomputes even if callers pass the
    // existing array reference while `saveFailed` remains true.
    this.comments.set([...threads]);
    this.saveFailed.set(saveFailed);
  }

  protected setFilter(filter: CommentFilter): void {
    if (filter === this.filter()) return;
    // Other threads come into view, so boxes opened on a thread must go.
    this.closeReplyBox();
    this.cancelEditNote();
    this.deletingId.set(undefined);
    this.filter.set(filter);
  }

  protected onSearchFocus(): void {
    if (this.comments().length < MIN_THREADS_FOR_SEARCH) {
      this.searchRetained.set(true);
    }
  }

  protected onSearchTextChange(text: string): void {
    if (this.comments().length < MIN_THREADS_FOR_SEARCH) {
      this.searchRetained.set(true);
    }
    this.searchText.set(text);
  }

  protected onSearchEscape(event: Event): void {
    if (event instanceof KeyboardEvent && event.isComposing) return;
    event.stopPropagation();
    // The browser clears a search input on Escape as well, which would report a
    // text change after the search was dismissed.
    event.preventDefault();
    const hadText = this.searchText().length > 0;
    const willUnmountSearch = this.comments().length < MIN_THREADS_FOR_SEARCH;
    this.searchText.set('');
    this.searchRetained.set(false);
    if (willUnmountSearch) {
      const target =
        this.composerInput()?.nativeElement ??
        this.host.nativeElement.querySelector<HTMLElement>(
          '.comments-filter-btn',
        );
      target?.focus();
    } else if (!hadText && event.currentTarget instanceof HTMLElement) {
      event.currentTarget.blur();
    }
  }

  protected onDraftTextChange(text: string): void {
    this.draftText.set(text);
    if (!text.trim()) {
      this.draftAnchor.set(undefined);
    } else if (!this.draftAnchor()) {
      this.draftAnchor.set({anchor: this.anchor()});
    }
  }

  /** Moves the draft to what is selected now. */
  protected reanchorDraft(): void {
    this.draftAnchor.set({anchor: this.anchor()});
    // The button that had the focus goes away.
    this.composerInput()?.nativeElement.focus();
  }
  protected onComposerEnter(event: Event): void {
    // Enter that confirms an IME candidate (e.g. CJK input) must not post.
    if (event instanceof KeyboardEvent && event.isComposing) return;
    event.preventDefault();
    if (this.addComment()) {
      this.blurComposer();
    }
  }

  protected onComposerEscape(event: Event): void {
    // Escape that dismisses an IME candidate window must not leave the field.
    if (event instanceof KeyboardEvent && event.isComposing) return;
    event.stopPropagation();
    this.blurComposer();
  }

  /** Gives the keyboard back to the timeline shortcuts. */
  private blurComposer(): void {
    this.composerInput()?.nativeElement.blur();
  }

  protected addComment(): boolean {
    const rawDraft = this.draftText();
    const text = rawDraft.trim();
    if (
      !text ||
      !this.sessionId() ||
      !this.canWrite() ||
      Boolean(this.loadError())
    ) {
      return false;
    }
    const savedDraftAnchor = this.draftAnchor();
    this.draftText.set('');
    // The new thread is open, so leave the resolved threads to show it.
    this.setFilter('open');
    this.searchText.set('');
    this.searchRetained.set(false);
    this.resolvedId.set(undefined);
    this.locatedId.set(undefined);
    const anchorInput = this.composerAnchor();
    const rawAnchor = toAnnotationAnchor(anchorInput);
    let typedAnchor = rawAnchor
      ? normalizeAnnotationAnchor(rawAnchor)
      : undefined;
    let anchorOp = this.anchorLabel();
    this.draftAnchor.set(undefined);
    if (!anchorInput && !typedAnchor) {
      const viewRange = this.getCurrentViewRange()?.();
      if (
        viewRange &&
        Number.isFinite(viewRange.startUs) &&
        Number.isFinite(viewRange.endUs) &&
        viewRange.endUs > viewRange.startUs
      ) {
        typedAnchor = {
          kind: 'view',
          startUs: viewRange.startUs,
          endUs: viewRange.endUs,
        };
        anchorOp = formatAnnotationLabel(typedAnchor);
      }
    }
    const sessionId = this.sessionId();
    this.runStoreMutation(
      sessionId,
      () =>
        this.commentsStore.createThread(sessionId, {
          anchorOp,
          anchor: typedAnchor,
          text,
        }),
      (created) => {
        const next = this.threadsAfterWrite(() => {
          // Upsert by ID so a refresh that already delivered `created` does not
          // duplicate it.
          const current = this.comments();
          return current.some((c) => c.id === created.id)
            ? this.mergeUpdatedThread(created)
            : [created, ...current];
        });
        this.applyCommittedComments(next, false);
        this.commentPosted.emit();
      },
      () => {
        const next = this.readCurrentLocalThreads(sessionId, () => {
          const anchorEvent =
            typedAnchor?.kind === 'event' ? typedAnchor.event : undefined;
          const fallbackThread: CommentThread = {
            id: allocateThreadId(this.comments()),
            author: 'You',
            initials: 'ME',
            createdAtMs: Date.now(),
            anchorOp,
            ...(anchorEvent ? {anchorEvent} : {}),
            ...(typedAnchor ? {anchor: typedAnchor} : {}),
            text,
            resolved: false,
            replies: [],
          };
          return [fallbackThread, ...this.comments()];
        });
        this.applyCommittedComments(next, true);
        this.commentPosted.emit();
      },
      {
        onRemoteRestoreDraft: () => {
          this.keepUnsentDraft({
            kind: 'annotation',
            text: rawDraft,
            anchor: savedDraftAnchor,
          });
        },
      },
    );
    return true;
  }

  private canModifyThread(thread: CommentThread): boolean {
    if (!this.canWrite() || Boolean(this.loadError())) return false;
    const viewer = this.viewerId();
    return !this.isRemoteMode || (!!viewer && thread.author === viewer);
  }

  protected readonly visibleCommentItems = computed(() => {
    const canWriteNow = this.canWrite();
    const viewer = this.viewerId();
    return this.visibleComments().map((thread) => {
      const anchor = getThreadAnchor(thread);
      const isAuthor =
        !this.isRemoteMode || (!!viewer && thread.author === viewer);
      return {
        thread,
        anchor,
        canModify: canWriteNow && isAuthor,
        chipLabel:
          thread.anchorOp || (anchor ? formatAnnotationLabel(anchor) : ''),
        chipIcon: anchor ? annotationAnchorIcon(anchor.kind) : undefined,
      };
    });
  });

  protected locate(thread: CommentThread): void {
    const anchor = getThreadAnchor(thread);
    if (!anchor) return;
    this.resolvedId.set(undefined);
    this.locatedId.set(thread.id);
    this.locateAnnotation.emit(anchor);
  }

  private hasOtherOpenThreadWithSameCanvasAnchor(
    thread: CommentThread,
    anchor: AnnotationAnchor,
    threads: readonly CommentThread[],
  ): boolean {
    if (!isCanvasAnchor(anchor)) {
      return false;
    }
    return threads.some((other) => {
      if (other.id === thread.id || other.resolved) return false;
      const otherAnchor = getThreadAnchor(other);
      return (
        isCanvasAnchor(otherAnchor) && canvasAnchorsMatch(anchor, otherAnchor)
      );
    });
  }

  protected toggleResolve(thread: CommentThread, event: Event): void {
    if (!this.canWrite() || Boolean(this.loadError())) return;
    this.locatedId.set(undefined);
    // Compute index before closing any open reply/edit/delete box, because
    // closing a box on a non-matching thread during an active search removes
    // it from `visibleComments()`.
    const index = this.visibleComments().findIndex((c) => c.id === thread.id);
    // Resolving or reopening moves the thread out of the current view.
    if (this.replyingId() === thread.id) this.closeReplyBox();
    if (this.editingId() === thread.id) this.cancelEditNote();
    if (this.deletingId() === thread.id) this.deletingId.set(undefined);
    // Only the focus that leaves the view with the thread is moved. E.g. the
    // focus stays in the composer when the button is clicked in a browser
    // that does not focus a button on click.
    const button = event.currentTarget;
    const card =
      button instanceof HTMLElement ? button.closest('.comments-card') : null;
    const hadFocus = card?.contains(document.activeElement) ?? false;
    const sessionId = this.sessionId();
    const nextResolved = !thread.resolved;
    this.resolvedId.set(undefined);
    const finishResolve = (
      next: readonly CommentThread[],
      targetThread: CommentThread,
      failed: boolean,
    ) => {
      const anchor = getThreadAnchor(targetThread);
      const resolvedAnchor =
        isCanvasAnchor(anchor) &&
        (!targetThread.resolved ||
          !this.hasOtherOpenThreadWithSameCanvasAnchor(
            targetThread,
            anchor,
            next,
          ))
          ? {anchor, resolved: targetThread.resolved}
          : undefined;
      this.applyCommittedComments(next, failed, {resolvedAnchor});
      if (targetThread.resolved) this.resolvedId.set(targetThread.id);
      if (resolvedAnchor) this.resolveAnnotation.emit(resolvedAnchor);
      if (hadFocus) this.focusAfterThreadLeft(index);
    };
    this.runStoreMutation(
      sessionId,
      (toStoredId) => {
        const latest =
          this.comments().find((c) => c.id === thread.id) ?? thread;
        const expectedVersion =
          latest.text === thread.text ? latest.version : thread.version;
        return this.commentsStore.setResolved(
          sessionId,
          toStoredId(thread.id),
          nextResolved,
          expectedVersion,
        );
      },
      (saved) => {
        const merged = this.threadsAfterWrite(() =>
          this.mergeUpdatedThread(saved),
        );
        const applied = merged.find((c) => c.id === saved.id) ?? saved;
        finishResolve(merged, applied, false);
      },
      (toStoredId) => {
        const next = this.readCurrentLocalThreads(sessionId, () =>
          this.comments().map((c) =>
            c.id === thread.id ? {...c, resolved: nextResolved} : c,
          ),
        );
        const applied = next.find((c) => c.id === toStoredId(thread.id)) ?? {
          ...thread,
          resolved: nextResolved,
        };
        finishResolve(next, applied, true);
      },
      {threadId: thread.id},
    );
  }

  protected undoResolve(thread: CommentThread, event: Event): void {
    if (!this.canWrite() || Boolean(this.loadError())) return;
    const button = event.currentTarget;
    const hadFocus =
      button instanceof HTMLElement && button.contains(document.activeElement);
    this.toggleResolve(thread, event);
    // Only move focus when the disappearing Undo button held focus, so
    // clicking Undo while typing in the composer does not steal focus.
    if (hadFocus) {
      this.focusAfterThreadLeft(
        this.visibleComments().findIndex((c) => c.id === thread.id),
      );
    }
  }

  protected focusComposer(): void {
    if (this.canReanchorDraft()) {
      this.reanchorDraft();
      return;
    }
    this.composerInput()?.nativeElement.focus();
  }

  protected startDelete(thread: CommentThread): void {
    this.resolvedId.set(undefined);
    this.locatedId.set(undefined);
    if (this.editingId() === thread.id) this.cancelEditNote();
    this.deletingThread = thread;
    this.deletingId.set(thread.id);
  }

  protected deleteThread(thread: CommentThread): void {
    if (!this.canModifyThread(thread)) return;
    const sessionId = this.sessionId();
    this.locatedId.set(undefined);
    this.deletingId.set(undefined);
    if (this.replyingId() === thread.id) this.closeReplyBox();
    if (this.editingId() === thread.id) this.cancelEditNote();
    let storedThreadId = thread.id;
    const finishDelete = (failed: boolean) => {
      // Another request may have changed the threads in the meantime.
      const current = this.comments();
      const remaining = this.threadsAfterWrite(() =>
        current.filter((c) => c.id !== thread.id),
      );
      const deleted = current.find((c) => c.id === thread.id) ?? thread;
      const deletedTarget =
        storedThreadId === deleted.id
          ? deleted
          : {...deleted, id: storedThreadId};
      const anchor = getThreadAnchor(deletedTarget);
      const deletedAnchor =
        anchor &&
        !deletedTarget.resolved &&
        !this.hasOtherOpenThreadWithSameCanvasAnchor(
          deletedTarget,
          anchor,
          remaining,
        )
          ? anchor
          : undefined;
      this.applyCommittedComments(remaining, failed, {deletedAnchor});
      if (deletedAnchor) this.deleteAnnotation.emit(deletedAnchor);
    };
    let alreadyDeletedLocal = false;
    this.runStoreMutation(
      sessionId,
      (toStoredId) => {
        const storedId = toStoredId(thread.id);
        storedThreadId = storedId;
        if (this.commentsStore.mode === 'local') {
          const localThreads = this.readCurrentLocalThreads(sessionId, () =>
            this.comments(),
          );
          const latestLocal = localThreads.find((c) => c.id === storedId);
          if (!latestLocal) {
            alreadyDeletedLocal = true;
            return of(undefined);
          }
          if (!threadEqual(latestLocal, {...thread, id: storedId})) {
            const hasDirty =
              this.commentsStore instanceof LocalStorageCommentsStore &&
              this.commentsStore.hasDirtySession(sessionId);
            this.comments.set(localThreads);
            this.saveFailed.set(hasDirty);
            this.openCountChange.emit(this.openCount());
            this.snapshotLoaded.emit({
              threads: localThreads,
              canWrite: true,
              maxThreads: MAX_STORED_THREADS,
              ...(hasDirty ? {saveFailed: true} : {}),
            });
            return throwError(
              () =>
                new CommentsStoreError(
                  'conflict',
                  'Annotation changed before deletion — please review and confirm again.',
                ),
            );
          }
        }
        const latest = this.comments().find((c) => c.id === thread.id);
        if (
          this.commentsStore.mode === 'remote' &&
          latest &&
          thread.version !== undefined &&
          latest.version !== undefined &&
          latest.version !== thread.version
        ) {
          return throwError(
            () =>
              new CommentsStoreError(
                'conflict',
                'Annotation changed before deletion — please review and confirm again.',
              ),
          );
        }
        return this.commentsStore.deleteThread(
          sessionId,
          storedId,
          thread.version,
        );
      },
      () => {
        const failed =
          alreadyDeletedLocal &&
          this.commentsStore instanceof LocalStorageCommentsStore &&
          this.commentsStore.hasDirtySession(sessionId);
        finishDelete(failed);
      },
      () => {
        finishDelete(true);
      },
      {threadId: thread.id},
    );
  }

  protected startReply(threadId: string): void {
    this.resolvedId.set(undefined);
    this.locatedId.set(undefined);
    this.cancelEditNote();
    this.replyingId.set(threadId);
    this.replyText.set('');
    // Typing right after opening the reply box must go into it, not to the
    // timeline keyboard shortcuts. Focus here rather than in a reactive effect
    // so restoring a reply draft on drawer reopen does not steal focus or
    // scroll the off-screen drawer horizontally.
    afterNextRender(
      () => {
        this.replyInput()?.nativeElement.focus();
      },
      {injector: this.injector},
    );
  }

  protected canClearNote(thread: CommentThread): boolean {
    const anchor = getThreadAnchor(thread);
    if (!isCanvasAnchor(anchor)) return false;
    if (thread.replies.length > 0) return true;
    if (thread.resolved) return false;
    return this.isCanvasAnchorActive()?.(anchor) ?? true;
  }

  protected canSaveEditNote(thread: CommentThread): boolean {
    return this.canClearNote(thread) || this.editText().trim().length > 0;
  }

  protected startEditNote(thread: CommentThread): void {
    this.editConflict.set(undefined);
    this.resolvedId.set(undefined);
    this.locatedId.set(undefined);
    this.closeReplyBox();
    this.deletingId.set(undefined);
    this.editingId.set(thread.id);
    this.editText.set(thread.text);
    this.editOriginalText = thread.text;
    this.editOriginalResolved = thread.resolved;
    afterNextRender(
      () => {
        const inputEl =
          this.host.nativeElement.querySelector<HTMLTextAreaElement>(
            '.comments-edit-note-input',
          );
        inputEl?.focus();
        inputEl?.select();
      },
      {injector: this.injector},
    );
  }

  protected cancelEditNote(restoreFocusThreadId?: string): void {
    this.editConflict.set(undefined);
    this.editingId.set(undefined);
    this.editText.set('');
    this.editOriginalText = '';
    this.editOriginalResolved = false;
    if (restoreFocusThreadId !== undefined) {
      this.focusEditButton(restoreFocusThreadId);
    }
  }

  protected onEditNoteEscape(event: Event, thread: CommentThread): void {
    if (event instanceof KeyboardEvent && event.isComposing) return;
    event.stopPropagation();
    this.cancelEditNote(thread.id);
  }

  protected onEditNoteEnter(event: Event, thread: CommentThread): void {
    if (
      event instanceof KeyboardEvent &&
      (event.isComposing || event.shiftKey)
    ) {
      return;
    }
    event.preventDefault();
    this.saveEditNote(thread);
  }

  protected saveEditNote(thread: CommentThread): void {
    if (!this.canModifyThread(thread)) return;
    const sessionId = this.sessionId();
    const rawEdit = this.editText();
    const nextText = rawEdit.trim();
    if (!nextText && !this.canClearNote(thread)) {
      return;
    }
    this.cancelEditNote(thread.id);
    if (nextText === thread.text) return;
    this.runStoreMutation(
      sessionId,
      (toStoredId) => {
        const latest =
          this.comments().find((c) => c.id === thread.id) ?? thread;
        const expectedVersion =
          latest.text === thread.text && latest.resolved === thread.resolved
            ? latest.version
            : thread.version;
        return this.commentsStore.updateThread(
          sessionId,
          toStoredId(thread.id),
          {text: nextText},
          expectedVersion,
        );
      },
      (saved) => {
        this.applyCommittedComments(
          this.threadsAfterWrite(() => this.mergeUpdatedThread(saved)),
          false,
        );
        if (saved.id !== thread.id) this.focusEditButton(saved.id);
      },
      () => {
        this.applyCommittedComments(
          this.readCurrentLocalThreads(sessionId, () =>
            this.comments().map((c) =>
              c.id === thread.id ? {...c, text: nextText} : c,
            ),
          ),
          true,
        );
      },
      {
        threadId: thread.id,
        onRemoteRestoreDraft: () => {
          this.keepUnsentDraft({
            kind: 'note',
            text: rawEdit,
            threadId: thread.id,
            editedThread: thread,
          });
        },
      },
    );
  }

  private focusEditButton(threadId: string): void {
    afterNextRender(
      () => {
        const host = this.host.nativeElement;
        const target =
          findThreadActionElement(
            host,
            '.comments-edit-note-btn[data-thread-id], .comments-add-note-btn[data-thread-id]',
            threadId,
          ) ??
          host.querySelector<HTMLElement>('.comments-search-input') ??
          host.querySelector<HTMLElement>('.comments-filter-btn');
        target?.focus();
      },
      {injector: this.injector},
    );
  }

  /** Closes the reply box and moves the focus to the thread's Reply link. */
  protected cancelReply(thread: CommentThread): void {
    this.closeReplyBox();
    this.focusReplyLink(thread.id);
  }

  protected onReplyEscape(event: Event, thread: CommentThread): void {
    // Escape that dismisses an IME candidate window must not drop the reply.
    if (event instanceof KeyboardEvent && event.isComposing) return;
    this.cancelReply(thread);
  }

  protected onReplyEnter(event: Event, thread: CommentThread): void {
    // Enter that confirms an IME candidate (e.g. CJK input) must not send.
    if (event instanceof KeyboardEvent && event.isComposing) return;
    this.submitReply(thread);
  }

  protected submitReply(thread: CommentThread): void {
    const sessionId = this.sessionId();
    const rawReply = this.replyText();
    const text = rawReply.trim();
    if (!text || !this.canWrite() || Boolean(this.loadError())) return;
    this.closeReplyBox();
    this.runStoreMutation(
      sessionId,
      // The version of the thread is left out, so that the reply is added to
      // the replies that others have sent in the meantime.
      (toStoredId) =>
        this.commentsStore.addReply(sessionId, toStoredId(thread.id), text),
      (saved) => {
        this.applyCommittedComments(
          this.threadsAfterWrite(() => this.mergeUpdatedThread(saved)),
          false,
        );
        this.focusReplyLink(saved.id);
      },
      (toStoredId) => {
        const next = this.readCurrentLocalThreads(sessionId, () => {
          const fallbackReply: CommentReply = {
            id: allocateThreadId(this.comments()),
            author: 'You',
            createdAtMs: Date.now(),
            text,
          };
          return this.comments().map((c) =>
            c.id === thread.id
              ? {...c, replies: [...c.replies, fallbackReply]}
              : c,
          );
        });
        this.applyCommittedComments(next, true);
        this.focusReplyLink(toStoredId(thread.id));
      },
      {
        threadId: thread.id,
        onRemoteRestoreDraft: () => {
          this.keepUnsentDraft({
            kind: 'reply',
            text: rawReply,
            threadId: thread.id,
          });
        },
      },
    );
  }

  private closeReplyBox(): void {
    this.replyingId.set(undefined);
    this.replyText.set('');
  }

  /**
   * Focuses the Reply link of a thread once it is rendered again. Otherwise
   * the focus would be lost when the reply box, which had it, goes away.
   */
  private focusReplyLink(threadId: string): void {
    afterNextRender(
      () => {
        const host = this.host.nativeElement;
        const target =
          findThreadActionElement(
            host,
            '.comments-reply-link[data-thread-id]',
            threadId,
          ) ??
          host.querySelector<HTMLElement>('.comments-search-input') ??
          host.querySelector<HTMLElement>('.comments-filter-btn');
        target?.focus();
      },
      {injector: this.injector},
    );
  }

  /**
   * Focuses the Resolve or Reopen button of the thread that took the place of
   * a thread that left the view, or else of the last thread, or else the
   * filter button. Otherwise the focus would be lost with the thread.
   */
  private focusAfterThreadLeft(index: number): void {
    afterNextRender(
      () => {
        const host = this.host.nativeElement;
        const buttons = host.querySelectorAll<HTMLElement>(
          '.comments-resolve-btn',
        );
        const target =
          buttons.item(index) ??
          buttons.item(buttons.length - 1) ??
          host.querySelector<HTMLElement>('.comments-filter-btn');
        target?.focus();
      },
      {injector: this.injector},
    );
  }

  private restorePendingDrafts(): void {
    for (const restore of this.pendingDraftRestores) {
      restore();
    }
    this.pendingDraftRestores.clear();
  }

  private cancelActiveMutations(): void {
    for (const sub of this.activeMutationSubs) {
      sub.unsubscribe();
    }
    this.activeMutationSubs.clear();
    this.threadMutationQueues.clear();
    this.pendingDraftRestores.clear();
  }

  private mergeUpdatedThread(saved: CommentThread): readonly CommentThread[] {
    return this.comments().map((c) => {
      if (c.id !== saved.id) return c;
      if (
        c.version !== undefined &&
        saved.version !== undefined &&
        saved.version < c.version
      ) {
        return c;
      }
      return saved;
    });
  }

  /**
   * Returns the threads to show after a write. The local store has the changes
   * of other tabs, too, so its threads are preferred to those of `update`.
   */
  private threadsAfterWrite(
    update: () => readonly CommentThread[],
  ): readonly CommentThread[] {
    return this.commentsStore.mode === 'local'
      ? this.readCurrentLocalThreads(this.sessionId(), update)
      : update();
  }

  private readCurrentLocalThreads(
    sessionId: string,
    fallback: () => readonly CommentThread[],
  ): readonly CommentThread[] {
    let staged: readonly CommentThread[] | undefined;
    const sub = this.commentsStore.load(sessionId).subscribe({
      next: (snapshot) => {
        staged = snapshot.threads;
      },
    });
    sub.unsubscribe();
    return staged ?? fallback();
  }

  private advanceThreadQueue(threadId: string): void {
    const queue = this.threadMutationQueues.get(threadId);
    if (!queue || queue.length === 0) {
      this.threadMutationQueues.delete(threadId);
      return;
    }
    const next = queue.shift();
    next?.();
  }

  /**
   * Sends a request to the store. The local store may have changed the ID of an
   * unsaved thread since the panel listed it, so the callbacks get a function
   * that maps a listed ID to the current one.
   */
  private runStoreMutation<T>(
    sessionId: string,
    createRequest: (toStoredId: (listedId: string) => string) => Observable<T>,
    onSuccess: (result: T) => void,
    onLocalFallback: (toStoredId: (listedId: string) => string) => void,
    options?: {
      readonly threadId?: string;
      readonly onRemoteRestoreDraft?: () => void;
    },
  ): void {
    const gen = this.sessionGeneration;
    const errorSource = options?.threadId ?? Symbol();
    const restoreDraft =
      this.commentsStore.mode === 'remote'
        ? options?.onRemoteRestoreDraft
        : undefined;
    if (restoreDraft) {
      this.pendingDraftRestores.add(restoreDraft);
    }
    const execute = (done: () => void) => {
      if (
        this.isDestroyed ||
        this.sessionGeneration !== gen ||
        this.sessionId() !== sessionId
      ) {
        if (restoreDraft) this.pendingDraftRestores.delete(restoreDraft);
        done();
        return;
      }
      let settled = false;
      let sub: Subscription | undefined;
      const settle = () => {
        if (settled) return;
        settled = true;
        if (restoreDraft) this.pendingDraftRestores.delete(restoreDraft);
        if (sub) this.activeMutationSubs.delete(sub);
        this.storedBeforeWrite = undefined;
        done();
      };
      let toStoredId = (listedId: string) => listedId;
      if (this.commentsStore instanceof LocalStorageCommentsStore) {
        const {threads, renamedThreadIds} =
          this.commentsStore.readForWrite(sessionId);
        this.storedBeforeWrite = threads;
        toStoredId = (listedId) => renamedThreadIds.get(listedId) ?? listedId;
      } else if (this.commentsStore.mode === 'local') {
        this.storedBeforeWrite = this.readCurrentLocalThreads(sessionId, () =>
          this.comments(),
        );
      }
      sub = createRequest(toStoredId)
        .pipe(take(1))
        .subscribe({
          next: (result) => {
            if (
              !this.isDestroyed &&
              this.sessionGeneration === gen &&
              this.sessionId() === sessionId
            ) {
              // An error about something else must stay visible.
              if (this.writeErrorSource === errorSource) {
                this.writeError.set('');
              }
              onSuccess(result);
            }
            settle();
          },
          error: (err: unknown) => {
            if (
              !this.isDestroyed &&
              this.sessionGeneration === gen &&
              this.sessionId() === sessionId
            ) {
              if (
                !this.isRemoteMode &&
                err instanceof CommentsStoreError &&
                err.code === 'storage_failed'
              ) {
                onLocalFallback(toStoredId);
              } else {
                options?.onRemoteRestoreDraft?.();
                this.writeErrorSource = errorSource;
                if (
                  err instanceof CommentsStoreError &&
                  err.code === 'conflict'
                ) {
                  this.writeError.set(
                    this.isRemoteMode
                      ? 'Updated by another collaborator — refreshed latest annotations.'
                      : err.message,
                  );
                  this.refreshCounter.update((n) => n + 1);
                } else {
                  this.writeError.set(
                    err instanceof CommentsStoreError
                      ? err.message
                      : 'Could not save annotation. Please try again.',
                  );
                }
              }
            }
            settle();
          },
          complete: () => {
            settle();
          },
        });
      if (!settled) {
        this.activeMutationSubs.add(sub);
      }
    };
    const threadId = options?.threadId;
    if (!threadId) {
      execute(() => {});
      return;
    }
    const queue = this.threadMutationQueues.get(threadId);
    const task = () => {
      execute(() => {
        this.advanceThreadQueue(threadId);
      });
    };
    if (queue) {
      queue.push(task);
      return;
    }
    this.threadMutationQueues.set(threadId, []);
    task();
  }

  private applyCommittedComments(
    updated: readonly CommentThread[],
    saveFailed: boolean,
    meta?: Pick<
      CommentsChangeEvent,
      | 'deletedAnchor'
      | 'resolvedAnchor'
      | 'syncCanvasOverlays'
      | 'mergeCanvasOverlays'
    >,
  ): void {
    this.writeRevision += 1;
    // Undo restores `previous`, so it must have the changes of other tabs.
    const previous = this.storedBeforeWrite ?? this.comments();
    // Threads beyond the limit are dropped here, not only from storage, so
    // that the panel never shows a thread that is not stored.
    const kept =
      this.commentsStore.mode === 'local'
        ? trimStoredThreads(updated)
        : [...updated];
    this.resolvedId.set(undefined);
    this.comments.set(kept);
    this.saveFailed.set(saveFailed);
    this.openCountChange.emit(this.openCount());
    this.commentsChanged.emit({
      previous,
      current: kept,
      ...meta,
      saveFailed,
    });
  }
}
