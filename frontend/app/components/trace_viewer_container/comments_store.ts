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

import {InjectionToken} from '@angular/core';
import {Observable} from 'rxjs';

/**
 * Reply entry inside a timeline comment thread.
 *
 * Part of the JSON stored in `localStorage` and exported files, so it is a
 * `declare interface` to keep its property names from being renamed by the
 * compiler.
 */
export declare interface CommentReply {
  readonly id: string;
  readonly author: string;
  readonly createdAtMs: number;
  readonly updatedAtMs?: number;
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

/**
 * Timeline comment thread anchored to an operation or trace view.
 *
 * Part of the JSON stored in `localStorage`, so it is a `declare interface` to
 * keep its property names from being renamed by the compiler.
 */
export declare interface CommentThread {
  readonly id: string;
  readonly author: string;
  readonly initials: string;
  readonly createdAtMs: number;
  readonly updatedAtMs?: number;
  readonly version?: number;
  readonly anchorOp: string;
  /** The event the comment is anchored to, if it is anchored to one. */
  readonly anchorEvent?: CommentAnchorEvent;
  /** Typed annotation anchor; takes precedence over legacy `anchorEvent`. */
  readonly anchor?: AnnotationAnchor;
  readonly text: string;
  readonly resolved: boolean;
  readonly resolvedBy?: string;
  readonly replies: readonly CommentReply[];
}

/** Categorized error codes surfaced by `CommentsStore` implementations. */
export type CommentsStoreErrorCode =
  | 'invalid_argument'
  | 'unauthenticated'
  | 'permission_denied'
  | 'not_found'
  | 'conflict'
  | 'quota_exceeded'
  | 'storage_failed'
  | 'unavailable';

/** Typed error emitted by `CommentsStore` operations. */
export class CommentsStoreError extends Error {
  constructor(
    readonly code: CommentsStoreErrorCode,
    message: string,
    readonly statusCode?: number,
  ) {
    super(message);
    Object.setPrototypeOf(this, new.target.prototype);
    this.name = 'CommentsStoreError';
  }
}

/** Snapshot returned when loading annotations for a session. */
export interface CommentsSnapshot {
  readonly threads: readonly CommentThread[];
  readonly canWrite: boolean;
  readonly viewerId?: string;
  readonly readOnlyReason?: string;
  readonly maxThreads: number;
  readonly serverTimeMs?: number;
  /** True when the local store holds unsaved edits after a storage failure. */
  readonly saveFailed?: boolean;
}

/** Input payload for creating a new annotation thread. */
export interface CreateThreadInput {
  readonly anchorOp: string;
  readonly anchor?: AnnotationAnchor;
  readonly text: string;
}

/** Input payload for updating an existing annotation thread. */
export interface UpdateThreadInput {
  readonly text: string;
  readonly anchorOp?: string;
  readonly anchor?: AnnotationAnchor;
}

/**
 * What `CommentsStore.replaceAll` did with the new threads:
 *
 * - `saved`: Persisted `threads` (which may include reconciled external edits,
 *   conflict copies, or renamed IDs when `reconciled` is true).
 * - `staged`: Could not be written to storage yet (e.g. quota), so the store
 *   keeps `threads` in memory and retries on the next write (`reconciled` is
 *   true when `threads` merged external edits from another tab).
 * - `merge_blocked`: Another tab's changes could not be merged within the
 *   thread cap, so the store keeps `threads` in memory without overwriting
 *   storage.
 * - `rejected`: The store still holds the previous threads (e.g. missing
 *   session ID or dirty-session cap reached).
 */
export type ReplaceAllResult =
  | {
      readonly status: 'saved' | 'staged';
      readonly threads: readonly CommentThread[];
      readonly reconciled: boolean;
    }
  | {
      readonly status: 'merge_blocked';
      readonly threads: readonly CommentThread[];
    }
  | {readonly status: 'rejected'};

/** Storage abstraction decoupling Annotations UI from browser or remote storage. */
export interface CommentsStore {
  readonly mode: 'local' | 'remote';
  load(sessionId: string): Observable<CommentsSnapshot>;
  createThread(
    sessionId: string,
    input: CreateThreadInput,
  ): Observable<CommentThread>;
  addReply(
    sessionId: string,
    threadId: string,
    text: string,
    expectedVersion?: number,
  ): Observable<CommentThread>;
  updateThread(
    sessionId: string,
    threadId: string,
    patch: UpdateThreadInput,
    expectedVersion?: number,
  ): Observable<CommentThread>;
  setResolved(
    sessionId: string,
    threadId: string,
    resolved: boolean,
    expectedVersion?: number,
  ): Observable<CommentThread>;
  deleteThread(
    sessionId: string,
    threadId: string,
    expectedVersion?: number,
  ): Observable<void>;
  deleteReply(
    sessionId: string,
    threadId: string,
    replyId: string,
    expectedVersion?: number,
  ): Observable<CommentThread>;
  replaceAll?(
    sessionId: string,
    threads: readonly CommentThread[],
  ): ReplaceAllResult;
}

/** Dependency-injection token for the active `CommentsStore` implementation. */
export const COMMENTS_STORE_TOKEN = new InjectionToken<CommentsStore>(
  'COMMENTS_STORE_TOKEN',
);
