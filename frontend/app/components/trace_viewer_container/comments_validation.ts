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
  type CommentAnchorEvent,
  type CommentReply,
  type CommentThread,
} from './comments_store';

/** Maximum replies retained per validated thread. */
export const MAX_IMPORTED_REPLIES_PER_THREAD = 100;
/** Maximum character length for a comment or reply body. */
export const MAX_COMMENT_BODY_LENGTH = 4000;
/** Maximum character length for an anchor label (`anchorOp`). */
export const MAX_ANCHOR_LABEL_LENGTH = 512;
/** Maximum character length for a detail-field snippet. */
export const MAX_DETAIL_SNIPPET_LENGTH = 256;

const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const UTF8_ENCODER = new TextEncoder();

/** Returns the UTF-8 byte length of `value`. */
export function utf8ByteLength(value: string): number {
  return UTF8_ENCODER.encode(value).length;
}

/** Truncates `value` on a Unicode code-point boundary to at most `maxBytes` UTF-8 bytes. */
export function truncateUtf8Bytes(value: string, maxBytes: number): string {
  let bytes = 0;
  let i = 0;
  while (i < value.length) {
    const cp = value.codePointAt(i) ?? 0;
    const charUnits = cp > 0xffff ? 2 : 1;
    const charBytes = cp <= 0x7f ? 1 : cp <= 0x7ff ? 2 : cp <= 0xffff ? 3 : 4;
    if (bytes + charBytes > maxBytes) {
      return value.slice(0, i);
    }
    bytes += charBytes;
    i += charUnits;
  }
  return value;
}

function boundCanonicalAnchorEvent(
  event: CommentAnchorEvent,
): CommentAnchorEvent {
  return {
    name: truncateUtf8Bytes(event.name, MAX_ANCHOR_LABEL_LENGTH),
    startUs: event.startUs,
    durationUs: event.durationUs,
    ...(event.pid !== undefined ? {pid: event.pid} : {}),
    ...(event.trackName !== undefined
      ? {
          trackName: truncateUtf8Bytes(
            event.trackName,
            MAX_ANCHOR_LABEL_LENGTH,
          ),
        }
      : {}),
  };
}

/**
 * Returns a canonically ordered copy of `anchor` with string fields truncated
 * to wire UTF-8 byte limits.
 */
export function boundAnnotationAnchor(
  anchor: AnnotationAnchor,
): AnnotationAnchor {
  switch (anchor.kind) {
    case 'event':
      return {
        kind: 'event',
        event: boundCanonicalAnchorEvent(anchor.event),
      };
    case 'time_range':
      return {
        kind: 'time_range',
        startUs: anchor.startUs,
        endUs: anchor.endUs,
      };
    case 'bookmark':
      return {
        kind: 'bookmark',
        timeUs: anchor.timeUs,
      };
    case 'view':
      return {
        kind: 'view',
        startUs: anchor.startUs,
        endUs: anchor.endUs,
      };
    case 'flow':
      return {
        kind: 'flow',
        direction: anchor.direction,
        fromEvent: boundCanonicalAnchorEvent(anchor.fromEvent),
        toEvent: boundCanonicalAnchorEvent(anchor.toEvent),
      };
    case 'detail_field':
      return {
        kind: 'detail_field',
        event: boundCanonicalAnchorEvent(anchor.event),
        field: truncateUtf8Bytes(anchor.field, MAX_ANCHOR_LABEL_LENGTH),
        ...(anchor.snippet !== undefined
          ? {
              snippet: truncateUtf8Bytes(
                anchor.snippet,
                MAX_DETAIL_SNIPPET_LENGTH,
              ),
            }
          : {}),
      };
    case 'region':
      return {
        kind: 'region',
        startUs: anchor.startUs,
        endUs: anchor.endUs,
        eventCount: anchor.eventCount,
      };
    case 'counter':
      return {
        kind: 'counter',
        name: truncateUtf8Bytes(anchor.name, MAX_ANCHOR_LABEL_LENGTH),
        timeUs: anchor.timeUs,
        value: anchor.value,
        valueFormatted: truncateUtf8Bytes(
          anchor.valueFormatted,
          MAX_ANCHOR_LABEL_LENGTH,
        ),
        ...(anchor.pid !== undefined ? {pid: anchor.pid} : {}),
      };
    default: {
      const exhaustive: never = anchor;
      return exhaustive;
    }
  }
}

/** Returns `value` as a plain object if free of prototype-pollution keys. */
export function asPlainRecord(
  value: unknown,
): Record<string, unknown> | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return undefined;
  }
  const proto: unknown = Object.getPrototypeOf(value);
  if (proto !== Object.prototype && proto !== null) {
    return undefined;
  }
  for (const key of Object.keys(value)) {
    if (FORBIDDEN_KEYS.has(key)) return undefined;
  }
  return value as Record<string, unknown>;
}

function asNum(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

function asStr(v: unknown, max: number): string | undefined {
  return typeof v === 'string' && v.length <= max ? v : undefined;
}

function asUtf8Str(
  v: unknown,
  maxBytes: number,
  nonEmpty = false,
): string | undefined {
  if (typeof v !== 'string') return undefined;
  if (nonEmpty && v.length === 0) return undefined;
  return utf8ByteLength(v) <= maxBytes ? v : undefined;
}

function optNum(o: Record<string, unknown>, k: string): number | undefined | null {
  return o[k] === undefined ? undefined : (asNum(o[k]) ?? null);
}

function optSafeInt(
  o: Record<string, unknown>,
  k: string,
): number | undefined | null {
  const v = o[k];
  if (v === undefined) return undefined;
  return typeof v === 'number' && Number.isSafeInteger(v) ? v : null;
}

function optStr(o: Record<string, unknown>, k: string, max: number): string | undefined | null {
  return o[k] === undefined ? undefined : (asStr(o[k], max) ?? null);
}

function optUtf8Str(
  o: Record<string, unknown>,
  k: string,
  maxBytes: number,
): string | undefined | null {
  return o[k] === undefined ? undefined : (asUtf8Str(o[k], maxBytes) ?? null);
}

function parseId(v: unknown): string | undefined {
  if (typeof v === 'string' && v.length > 0 && v.length <= 128) return v;
  // `JSON.parse` rounds larger numbers, which gives the ID of something else.
  return Number.isSafeInteger(v) ? String(v) : undefined;
}

function parseAnchorEvent(value: unknown): CommentAnchorEvent | undefined {
  const o = asPlainRecord(value);
  if (!o) return undefined;
  const name = asUtf8Str(o['name'], MAX_ANCHOR_LABEL_LENGTH, true);
  const startUs = asNum(o['startUs']);
  const durationUs = asNum(o['durationUs']);
  const pid = optSafeInt(o, 'pid');
  const trackName = optUtf8Str(o, 'trackName', MAX_ANCHOR_LABEL_LENGTH);
  if (
    name === undefined ||
    startUs === undefined ||
    durationUs === undefined ||
    durationUs < 0 ||
    pid === null ||
    trackName === null
  ) {
    return undefined;
  }
  return {name, startUs, durationUs, ...(pid !== undefined ? {pid} : {}), ...(trackName !== undefined ? {trackName} : {})};
}

/** Validates and clones an untrusted `AnnotationAnchor` payload. */
export function parseValidatedAnchor(value: unknown): AnnotationAnchor | undefined {
  const o = asPlainRecord(value);
  if (!o) return undefined;
  switch (o['kind']) {
    case 'event': {
      const event = parseAnchorEvent(o['event']);
      return event ? {kind: 'event', event} : undefined;
    }
    case 'time_range':
    case 'view': {
      const startUs = asNum(o['startUs']);
      const endUs = asNum(o['endUs']);
      return startUs !== undefined && endUs !== undefined && startUs < endUs
        ? {kind: o['kind'], startUs, endUs}
        : undefined;
    }
    case 'bookmark': {
      const timeUs = asNum(o['timeUs']);
      return timeUs !== undefined ? {kind: 'bookmark', timeUs} : undefined;
    }
    case 'flow': {
      const direction = o['direction'];
      const fromEvent = parseAnchorEvent(o['fromEvent']);
      const toEvent = parseAnchorEvent(o['toEvent']);
      return (direction === 'incoming' || direction === 'outgoing') && fromEvent && toEvent
        ? {kind: 'flow', direction, fromEvent, toEvent}
        : undefined;
    }
    case 'detail_field': {
      const event = parseAnchorEvent(o['event']);
      const field = asUtf8Str(o['field'], MAX_ANCHOR_LABEL_LENGTH, true);
      const snippet = optUtf8Str(o, 'snippet', MAX_DETAIL_SNIPPET_LENGTH);
      return event && field !== undefined && snippet !== null
        ? {kind: 'detail_field', event, field, ...(snippet !== undefined ? {snippet} : {})}
        : undefined;
    }
    case 'region': {
      const startUs = asNum(o['startUs']);
      const endUs = asNum(o['endUs']);
      const eventCount = asNum(o['eventCount']);
      return startUs !== undefined && endUs !== undefined && startUs <= endUs &&
        eventCount !== undefined && Number.isSafeInteger(eventCount) && eventCount >= 0
        ? {kind: 'region', startUs, endUs, eventCount}
        : undefined;
    }
    case 'counter': {
      const name = asUtf8Str(o['name'], MAX_ANCHOR_LABEL_LENGTH, true);
      const timeUs = asNum(o['timeUs']);
      const numVal = asNum(o['value']);
      const valueFormatted = asUtf8Str(
        o['valueFormatted'],
        MAX_ANCHOR_LABEL_LENGTH,
        true,
      );
      const pid = optSafeInt(o, 'pid');
      if (name === undefined || timeUs === undefined || numVal === undefined || valueFormatted === undefined || pid === null) {
        return undefined;
      }
      return {kind: 'counter', name, timeUs, value: numVal, valueFormatted, ...(pid !== undefined ? {pid} : {})};
    }
    default:
      return undefined;
  }
}

function parseReply(value: unknown): CommentReply | undefined {
  const o = asPlainRecord(value);
  if (!o) return undefined;
  const id = parseId(o['id']);
  const author = asStr(o['author'], 128);
  const createdAtMs = asNum(o['createdAtMs']);
  const updatedAtMs = optNum(o, 'updatedAtMs');
  const text = asStr(o['text'], MAX_COMMENT_BODY_LENGTH);
  if (!id || author === undefined || createdAtMs === undefined || text === undefined || updatedAtMs === null) {
    return undefined;
  }
  return {id, author, createdAtMs, ...(updatedAtMs !== undefined ? {updatedAtMs} : {}), text};
}

/** Validates and clones an untrusted `CommentThread` object safely. */
export function parseValidatedCommentThread(
  value: unknown,
  options?: {readonly requireVersion?: boolean},
): CommentThread | undefined {
  const o = asPlainRecord(value);
  if (!o || !Array.isArray(o['replies'])) return undefined;
  const id = parseId(o['id']);
  const author = asStr(o['author'], 128);
  const initials = asStr(o['initials'], 16);
  const createdAtMs = asNum(o['createdAtMs']);
  const updatedAtMs = optNum(o, 'updatedAtMs');
  const version = optNum(o, 'version');
  const anchorOp = asUtf8Str(o['anchorOp'], MAX_ANCHOR_LABEL_LENGTH);
  const text = asStr(o['text'], MAX_COMMENT_BODY_LENGTH);
  const resolvedBy = optStr(o, 'resolvedBy', 128);
  if (
    !id ||
    author === undefined ||
    initials === undefined ||
    createdAtMs === undefined ||
    anchorOp === undefined ||
    text === undefined ||
    typeof o['resolved'] !== 'boolean' ||
    updatedAtMs === null ||
    version === null ||
    (options?.requireVersion && version === undefined) ||
    (version !== undefined && (!Number.isSafeInteger(version) || version < 0)) ||
    resolvedBy === null ||
    o['replies'].length > MAX_IMPORTED_REPLIES_PER_THREAD
  ) {
    return undefined;
  }
  const anchor = o['anchor'] === undefined ? undefined : parseValidatedAnchor(o['anchor']);
  const anchorEvent = o['anchorEvent'] === undefined ? undefined : parseAnchorEvent(o['anchorEvent']);
  if ((o['anchor'] !== undefined && !anchor) || (o['anchorEvent'] !== undefined && !anchorEvent)) {
    return undefined;
  }
  const replies: CommentReply[] = [];
  const seenReplyIds = new Set<string>();
  for (const item of o['replies']) {
    const reply = parseReply(item);
    if (!reply || seenReplyIds.has(reply.id)) return undefined;
    seenReplyIds.add(reply.id);
    replies.push(reply);
  }
  return {
    id, author, initials, createdAtMs, anchorOp, text, resolved: o['resolved'], replies,
    ...(updatedAtMs !== undefined ? {updatedAtMs} : {}),
    ...(version !== undefined ? {version} : {}),
    ...(anchorEvent ? {anchorEvent} : {}),
    ...(anchor ? {anchor} : {}),
    ...(resolvedBy !== undefined ? {resolvedBy} : {}),
  };
}
