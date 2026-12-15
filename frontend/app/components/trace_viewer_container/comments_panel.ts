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
  effect,
  ElementRef,
  inject,
  Injector,
  input,
  linkedSignal,
  output,
  viewChild,
} from '@angular/core';
import {FormsModule} from '@angular/forms';
import {MatButtonModule} from '@angular/material/button';
import {MatIconModule} from '@angular/material/icon';
import {MatMenuModule} from '@angular/material/menu';
import {MatTooltipModule} from '@angular/material/tooltip';
import {ButtonKeyboardActivationDirective} from './button_keyboard_activation';

import {formatTimeUs} from './time_utils';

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
 * The timeline event a comment is anchored to. Its name and time identify the
 * event, because its index changes when trace data is reloaded.
 *
 * Part of the JSON stored in `localStorage`, so it is a `declare interface` to
 * keep its property names from being renamed by the compiler.
 */
export declare interface CommentAnchorEvent {
  readonly name: string;
  readonly startUs: number;
  readonly durationUs: number;
  /**
   * Process and track of the event. They are stored so that events with the
   * same name and time on different tracks can be told apart.
   */
  readonly pid?: number;
  readonly trackName?: string;
}

/**
 * Typed anchor for a timeline annotation.
 *
 * Part of the JSON stored in `localStorage`, so each variant is a `declare
 * interface` to keep its property names from being renamed by the compiler.
 */
export declare interface EventAnnotationAnchor {
  readonly kind: 'event';
  readonly event: CommentAnchorEvent;
}

/** Selected time range on the timeline. */
export declare interface TimeRangeAnnotationAnchor {
  readonly kind: 'time_range';
  readonly startUs: number;
  readonly endUs: number;
}

/** Vertical bookmark dropped at a timestamp on the timeline. */
export declare interface BookmarkAnnotationAnchor {
  readonly kind: 'bookmark';
  readonly timeUs: number;
}

/** Visible viewport time range captured when posting with nothing selected. */
export declare interface ViewAnnotationAnchor {
  readonly kind: 'view';
  readonly startUs: number;
  readonly endUs: number;
}

/** Flow edge between two timeline events picked from the details drawer. */
export declare interface FlowAnnotationAnchor {
  readonly kind: 'flow';
  readonly direction: 'incoming' | 'outgoing';
  readonly fromEvent: CommentAnchorEvent;
  readonly toEvent: CommentAnchorEvent;
}

/** Specific field or selected JSON snippet in an event's details view. */
export declare interface DetailFieldAnnotationAnchor {
  readonly kind: 'detail_field';
  readonly event: CommentAnchorEvent;
  readonly field: string;
  readonly snippet?: string;
}

/** Box-selected time span in Select mode. */
export declare interface RegionAnnotationAnchor {
  readonly kind: 'region';
  readonly startUs: number;
  readonly endUs: number;
  readonly eventCount: number;
}

/** Counter sample clicked on a counter track. */
export declare interface CounterAnnotationAnchor {
  readonly kind: 'counter';
  readonly name: string;
  readonly timeUs: number;
  readonly value: number;
  readonly valueFormatted: string;
  readonly pid?: number;
}

/** Discriminated union of all annotation anchor targets. */
export type AnnotationAnchor =
  | EventAnnotationAnchor
  | TimeRangeAnnotationAnchor
  | BookmarkAnnotationAnchor
  | ViewAnnotationAnchor
  | FlowAnnotationAnchor
  | DetailFieldAnnotationAnchor
  | RegionAnnotationAnchor
  | CounterAnnotationAnchor;

/** Discriminant tag of an `AnnotationAnchor`. */
export type AnnotationAnchorKind = AnnotationAnchor['kind'];

/** What a new comment or annotation is anchored to. */
export type CommentAnchor =
  | {
      /** Name shown on the annotation, e.g. the HLO op name of the event. */
      readonly label: string;
      readonly event: CommentAnchorEvent;
      readonly annotation?: never;
    }
  | {
      /** Name shown on the annotation, e.g. a formatted range or flow label. */
      readonly label: string;
      readonly annotation: AnnotationAnchor;
      readonly event?: never;
    };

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
  /** The event the comment is anchored to, if it is anchored to one. */
  readonly anchorEvent?: CommentAnchorEvent;
  /** Typed annotation anchor; takes precedence over legacy `anchorEvent`. */
  readonly anchor?: AnnotationAnchor;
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

function isAnnotationAnchor(value: unknown): value is AnnotationAnchor {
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

function parseStoredCommentThread(value: unknown): CommentThread | undefined {
  if (!value || typeof value !== 'object') return undefined;
  const t = value as Record<string, unknown>;
  if (
    typeof t['id'] !== 'number' ||
    typeof t['author'] !== 'string' ||
    typeof t['initials'] !== 'string' ||
    typeof t['createdAtMs'] !== 'number' ||
    typeof t['anchorOp'] !== 'string' ||
    (t['anchorEvent'] !== undefined &&
      !isCommentAnchorEvent(t['anchorEvent'])) ||
    typeof t['text'] !== 'string' ||
    typeof t['resolved'] !== 'boolean' ||
    !Array.isArray(t['replies']) ||
    !t['replies'].every(isCommentReply)
  ) {
    return undefined;
  }
  const anchor = isAnnotationAnchor(t['anchor']) ? t['anchor'] : undefined;
  const anchorEvent = isCommentAnchorEvent(t['anchorEvent'])
    ? t['anchorEvent']
    : undefined;
  return {
    id: t['id'],
    author: t['author'],
    initials: t['initials'],
    createdAtMs: t['createdAtMs'],
    anchorOp: t['anchorOp'],
    ...(anchorEvent ? {anchorEvent} : {}),
    ...(anchor ? {anchor} : {}),
    text: t['text'],
    resolved: t['resolved'],
    replies: t['replies'],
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
function normalizeAnnotationAnchor(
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
    const unitScale = maxAbs >= 1_000_000 ? 1_000_000 : maxAbs >= 1_000 ? 1_000 : 1;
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

/** Returns a concise automatic label describing `anchor`. */
export function formatAnnotationLabel(anchor: AnnotationAnchor): string {
  switch (anchor.kind) {
    case 'event':
      return anchor.event.name;
    case 'time_range': {
      const start = Math.min(anchor.startUs, anchor.endUs);
      const end = Math.max(anchor.startUs, anchor.endUs);
      const [startStr, endStr] = formatDistinctRangeEndpoints(start, end);
      return `${startStr} - ${endStr} (${formatTimeUs(end - start)})`;
    }
    case 'bookmark':
      return `Bookmark @ ${formatTimeUs(anchor.timeUs, 4)}`;
    case 'view': {
      const start = Math.min(anchor.startUs, anchor.endUs);
      const end = Math.max(anchor.startUs, anchor.endUs);
      const [startStr, endStr] = formatDistinctRangeEndpoints(start, end);
      return `View ${startStr} - ${endStr} (${formatTimeUs(end - start)})`;
    }
    case 'flow':
      return `${anchor.fromEvent.name} -> ${anchor.toEvent.name}`;
    case 'detail_field': {
      const base = `${anchor.event.name} · ${anchor.field}`;
      if (!anchor.snippet) return base;
      const trimmed = anchor.snippet.trim();
      if (!trimmed) return base;
      const snippet =
        trimmed.length > MAX_SNIPPET_LENGTH
          ? `${trimmed.slice(0, MAX_SNIPPET_LENGTH - 3)}...`
          : trimmed;
      return `${base}: ${snippet}`;
    }
    case 'region': {
      const start = Math.min(anchor.startUs, anchor.endUs);
      const end = Math.max(anchor.startUs, anchor.endUs);
      const [startStr, endStr] = formatDistinctRangeEndpoints(start, end);
      const unit = anchor.eventCount === 1 ? 'event' : 'events';
      return `${startStr} - ${endStr} (${anchor.eventCount} ${unit})`;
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

/** Loads persisted comments for a trace session from localStorage. */
export function loadStoredComments(sessionId: string): CommentThread[] {
  const key = getStorageKey(sessionId);
  const raw = key ? readStorageItem(key) : undefined;
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const threads: CommentThread[] = [];
    for (const item of parsed) {
      const thread = parseStoredCommentThread(item);
      if (thread) threads.push(thread);
    }
    return threads;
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
export class CommentsPanel {
  /** ID of the trace session. A trace without one cannot have comments. */
  readonly sessionId = input('');
  /** What a new comment is anchored to, or null for the trace view itself. */
  readonly anchor = input<CommentAnchor | null>(null);
  /** Emits the typed anchor of an annotation when the user locates it. */
  readonly locateAnnotation = output<AnnotationAnchor>();
  readonly openCountChange = output<number>();
  readonly closePanel = output<void>();

  protected readonly comments = linkedSignal<readonly CommentThread[]>(() =>
    loadStoredComments(this.sessionId()),
  );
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
  protected readonly replyingId = linkedSignal<string, number | undefined>({
    source: this.sessionId,
    computation: () => undefined,
  });
  protected readonly replyText = linkedSignal<string, string>({
    source: this.sessionId,
    computation: () => '',
  });

  protected readonly openCount = computed(
    () => this.comments().filter((c) => !c.resolved).length,
  );

  protected readonly anchorLabel = computed(
    () => this.anchor()?.label || 'Current trace view',
  );

  protected readonly visibleComments = computed<readonly CommentThread[]>(
    () => {
      const showResolved = this.filter() === 'resolved';
      return this.comments()
        .filter((c) => c.resolved === showResolved)
        .sort((a, b) => b.createdAtMs - a.createdAtMs);
    },
  );

  private readonly replyInput =
    viewChild<ElementRef<HTMLInputElement>>('replyInput');
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly injector = inject(Injector);

  constructor() {
    // Typing right after opening the reply box must go into it, not to the
    // timeline keyboard shortcuts.
    effect(() => {
      this.replyInput()?.nativeElement.focus();
    });
  }

  /** Formats how long ago a comment or reply was written. */
  protected timeAgo(createdAtMs: number): string {
    return formatTimeAgo(createdAtMs, Date.now());
  }

  protected setFilter(filter: CommentFilter): void {
    if (filter === this.filter()) return;
    // Other threads come into view, so boxes opened on a thread must go.
    this.closeReplyBox();
    this.deletingId.set(undefined);
    this.filter.set(filter);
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
    // The new thread is open, so leave the resolved threads to show it.
    this.setFilter('open');
    const anchorInput = this.anchor();
    const rawAnchor: AnnotationAnchor | undefined =
      anchorInput?.annotation ??
      (anchorInput?.event
        ? {kind: 'event', event: anchorInput.event}
        : undefined);
    const typedAnchor = rawAnchor
      ? normalizeAnnotationAnchor(rawAnchor)
      : undefined;
    const anchorEvent =
      typedAnchor?.kind === 'event' ? typedAnchor.event : undefined;
    this.commitComments([
      {
        id: maxThreadId(current) + 1,
        author: 'You',
        initials: 'ME',
        createdAtMs: Date.now(),
        anchorOp: this.anchorLabel(),
        ...(anchorEvent ? {anchorEvent} : {}),
        ...(typedAnchor ? {anchor: typedAnchor} : {}),
        text,
        resolved: false,
        replies: [],
      },
      ...current,
    ]);
  }

  protected readonly visibleCommentItems = computed(() =>
    this.visibleComments().map((thread) => {
      const anchor = getThreadAnchor(thread);
      return {
        thread,
        anchor,
        chipLabel:
          thread.anchorOp || (anchor ? formatAnnotationLabel(anchor) : ''),
        chipIcon: anchor ? annotationAnchorIcon(anchor.kind) : undefined,
      };
    }),
  );

  protected locate(thread: CommentThread): void {
    const anchor = getThreadAnchor(thread);
    if (!anchor) return;
    this.locateAnnotation.emit(anchor);
  }

  protected toggleResolve(thread: CommentThread, event: Event): void {
    // Resolving or reopening moves the thread out of the current view.
    if (this.replyingId() === thread.id) this.closeReplyBox();
    if (this.deletingId() === thread.id) this.deletingId.set(undefined);
    const index = this.visibleComments().findIndex((c) => c.id === thread.id);
    // Only the focus that leaves the view with the thread is moved. E.g. the
    // focus stays in the composer when the button is clicked in a browser
    // that does not focus a button on click.
    const button = event.currentTarget;
    const card =
      button instanceof HTMLElement ? button.closest('.comments-card') : null;
    const hadFocus = card?.contains(document.activeElement) ?? false;
    this.commitComments(
      this.comments().map((c) =>
        c.id === thread.id ? {...c, resolved: !c.resolved} : c,
      ),
    );
    if (hadFocus) this.focusAfterThreadLeft(index);
  }

  protected deleteThread(thread: CommentThread): void {
    this.deletingId.set(undefined);
    if (this.replyingId() === thread.id) this.closeReplyBox();
    this.commitComments(this.comments().filter((c) => c.id !== thread.id));
  }

  protected startReply(threadId: number): void {
    this.replyingId.set(threadId);
    this.replyText.set('');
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
    const text = this.replyText().trim();
    if (!text) return;
    const reply: CommentReply = {
      id: maxThreadId(this.comments()) + 1,
      author: 'You',
      createdAtMs: Date.now(),
      text,
    };
    this.closeReplyBox();
    this.commitComments(
      this.comments().map((c) =>
        c.id === thread.id ? {...c, replies: [...c.replies, reply]} : c,
      ),
    );
    this.focusReplyLink(thread.id);
  }

  private closeReplyBox(): void {
    this.replyingId.set(undefined);
    this.replyText.set('');
  }

  /**
   * Focuses the Reply link of a thread once it is rendered again. Otherwise
   * the focus would be lost when the reply box, which had it, goes away.
   */
  private focusReplyLink(threadId: number): void {
    afterNextRender(
      () => {
        this.host.nativeElement
          .querySelector<HTMLElement>(
            `.comments-reply-link[data-thread-id="${threadId}"]`,
          )
          ?.focus();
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

  private commitComments(updated: readonly CommentThread[]): void {
    // Threads beyond the limit are dropped here, not only from storage, so
    // that the panel never shows a thread that is not stored.
    const kept = updated.slice(0, MAX_STORED_THREADS);
    this.comments.set(kept);
    this.saveFailed.set(!saveStoredComments(this.sessionId(), kept));
    this.openCountChange.emit(this.openCount());
  }
}
