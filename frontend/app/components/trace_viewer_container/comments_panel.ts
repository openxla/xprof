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

/** What a new comment is anchored to: the event selected on the timeline. */
export interface CommentAnchor {
  /** Name shown on the comment, e.g. the HLO op name of the event. */
  readonly label: string;
  readonly event: CommentAnchorEvent;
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
  /** The event the comment is anchored to, if it is anchored to one. */
  readonly anchorEvent?: CommentAnchorEvent;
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

function isCommentAnchorEvent(value: unknown): value is CommentAnchorEvent {
  if (!value || typeof value !== 'object') return false;
  const e = value as Record<string, unknown>;
  return (
    typeof e['name'] === 'string' &&
    typeof e['startUs'] === 'number' &&
    typeof e['durationUs'] === 'number' &&
    (e['pid'] === undefined || typeof e['pid'] === 'number') &&
    (e['trackName'] === undefined || typeof e['trackName'] === 'string')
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
    (t['anchorEvent'] === undefined ||
      isCommentAnchorEvent(t['anchorEvent'])) &&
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
  host: {
    '(keydown.enter)': 'activateFocusedButton($event)',
    '(keydown.space)': 'holdButtonKey($event)',
    '(keyup.space)': 'releaseButtonKey($event)',
    '(focusout)': 'disarmButton($event)',
  },
  imports: [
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
  /** Emits the event a comment is anchored to when the user locates it. */
  readonly locateEvent = output<CommentAnchorEvent>();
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

  /** The button on which Space is held down. Its release clicks the button. */
  private armedButton: HTMLButtonElement | undefined;

  /**
   * Clicks the focused button on Enter.
   *
   * While the Trace Viewer v2 canvas has the keyboard, it prevents the default
   * action of keys in the capture phase of the window. For a focused button
   * that default action is the click, so the click is done here instead.
   */
  protected activateFocusedButton(event: Event): void {
    const button = event.target;
    if (!(button instanceof HTMLButtonElement)) return;
    // The click below replaces the default action of the key, and the key
    // must not reach the keyboard shortcuts of the page.
    event.preventDefault();
    event.stopPropagation();
    if (button.disabled) return;
    if (event instanceof KeyboardEvent && event.repeat) return;
    button.click();
  }

  /**
   * Keeps Space that is pressed on a button from scrolling the panel and from
   * the keyboard shortcuts of the page. The button is clicked when the key is
   * released.
   */
  protected holdButtonKey(event: Event): void {
    const button = event.target;
    if (!(button instanceof HTMLButtonElement)) return;
    event.preventDefault();
    event.stopPropagation();
    this.armedButton = button.disabled ? undefined : button;
  }

  /**
   * Clicks the button on which Space is released, like the default action of
   * the key does: only if Space was also pressed on that button, and the
   * button kept the focus in between.
   */
  protected releaseButtonKey(event: Event): void {
    const armedButton = this.armedButton;
    this.armedButton = undefined;
    const button = event.target;
    if (!(button instanceof HTMLButtonElement)) return;
    event.preventDefault();
    event.stopPropagation();
    if (button !== armedButton || button.disabled) return;
    button.click();
  }

  /** Space that is held down does not click a button that lost the focus. */
  protected disarmButton(event: Event): void {
    if (event.target === this.armedButton) this.armedButton = undefined;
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
    this.commitComments([
      {
        id: maxThreadId(current) + 1,
        author: 'You',
        initials: 'ME',
        createdAtMs: Date.now(),
        anchorOp: this.anchorLabel(),
        anchorEvent: this.anchor()?.event,
        text,
        resolved: false,
        replies: [],
      },
      ...current,
    ]);
  }

  protected locate(thread: CommentThread): void {
    if (thread.anchorEvent) this.locateEvent.emit(thread.anchorEvent);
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
