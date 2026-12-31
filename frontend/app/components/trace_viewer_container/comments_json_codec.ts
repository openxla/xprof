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
  type CommentThread,
} from './comments_store';
import {
  asPlainRecord,
  MAX_ANCHOR_LABEL_LENGTH,
  MAX_COMMENT_BODY_LENGTH,
  MAX_DETAIL_SNIPPET_LENGTH,
  MAX_IMPORTED_REPLIES_PER_THREAD,
  parseValidatedCommentThread,
  utf8ByteLength,
} from './comments_validation';

export {
  MAX_ANCHOR_LABEL_LENGTH,
  MAX_COMMENT_BODY_LENGTH,
  MAX_DETAIL_SNIPPET_LENGTH,
  MAX_IMPORTED_REPLIES_PER_THREAD,
};

/** Current version of the portable annotations JSON export schema. */
export const COMMENTS_JSON_SCHEMA_VERSION = 1;
/** Maximum allowed size in bytes for an imported annotations JSON payload. */
export const MAX_IMPORT_FILE_BYTES = 2 * 1024 * 1024;
/** Maximum number of threads retained when importing or merging annotations. */
export const MAX_IMPORTED_THREADS = 200;
/** Maximum length for `exportedAtIso` in an imported annotations document. */
export const MAX_EXPORTED_AT_ISO_LENGTH = 64;

/** Mode controlling how imported threads combine with existing annotations. */
export type ImportAnnotationsMode = 'merge' | 'replace';

/** Serialized portable annotations document (`schemaVersion: 1`). */
export declare interface ExportedAnnotationsDocument {
  readonly schemaVersion: number;
  readonly exportedAtIso: string;
  readonly sourceSessionId: string;
  readonly threads: readonly CommentThread[];
}

/** Result of parsing and validating an imported annotations JSON string. */
export type ParseAnnotationsJsonResult =
  | {
      readonly ok: true;
      readonly threads: readonly CommentThread[];
      readonly sourceSessionId: string;
      readonly exportedAtIso: string;
      readonly skippedCount: number;
      readonly capSkippedCount: number;
      readonly crossSessionWarning: boolean;
    }
  | {readonly ok: false; readonly error: string};

/** Result of merging or replacing existing annotations with imported threads. */
export interface MergeAnnotationsResult {
  readonly threads: readonly CommentThread[];
  readonly addedCount: number;
  readonly duplicateCount: number;
  readonly divergentCount: number;
  readonly capSkippedCount: number;
}

/** Result of checking whether threads can round-trip through JSON export/import. */
export type ExportPortabilityResult =
  | {readonly ok: true}
  | {readonly ok: false; readonly error: string; readonly invalidCount: number};

/**
 * Counts UTF-8 bytes of `text` without allocating an encoded byte buffer,
 * stopping early as soon as `maxBytes` is exceeded.
 */
export function exceedsUtf8ByteLimit(text: string, maxBytes: number): boolean {
  // Each UTF-16 code unit encodes to at least 1 UTF-8 byte (surrogate pairs
  // are 2 code units -> 4 bytes >= 2), so length > maxBytes always exceeds.
  if (text.length > maxBytes) return true;
  let bytes = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code <= 0x7f) {
      bytes += 1;
    } else if (code <= 0x7ff) {
      bytes += 2;
    } else if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) {
      const next = text.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        bytes += 4;
        i += 1;
      } else {
        bytes += 3;
      }
    } else {
      bytes += 3;
    }
    if (bytes > maxBytes) return true;
  }
  return false;
}

/**
 * Validates that `threads` can be exported and re-imported without dropping
 * threads or exceeding the 2 MiB JSON payload limit.
 */
export function checkAnnotationsExportPortability(
  sessionId: string,
  threads: readonly CommentThread[],
  exportedAtIso: string = new Date().toISOString(),
): ExportPortabilityResult {
  if (threads.length > MAX_IMPORTED_THREADS) {
    return {
      ok: false,
      error: `Cannot export ${threads.length} annotations: limit is ${MAX_IMPORTED_THREADS}.`,
      invalidCount: threads.length - MAX_IMPORTED_THREADS,
    };
  }
  let invalidCount = 0;
  const seenIds = new Set<string>();
  let duplicateIdCount = 0;
  for (const thread of threads) {
    const validated = parseValidatedCommentThread(thread);
    if (!validated) {
      invalidCount += 1;
    } else if (seenIds.has(validated.id)) {
      duplicateIdCount += 1;
    } else {
      seenIds.add(validated.id);
    }
  }
  if (invalidCount > 0) {
    return {
      ok: false,
      error: `${invalidCount} ${invalidCount === 1 ? 'annotation fails' : 'annotations fail'} portable JSON validation (length, reply count, anchor bounds, or reply IDs) and cannot be exported losslessly.`,
      invalidCount,
    };
  }
  if (duplicateIdCount > 0) {
    return {
      ok: false,
      error: `${duplicateIdCount} ${duplicateIdCount === 1 ? 'annotation has a' : 'annotations have'} duplicate ID and cannot be exported losslessly.`,
      invalidCount: duplicateIdCount,
    };
  }
  if (exportedAtIso.length > MAX_EXPORTED_AT_ISO_LENGTH) {
    return {
      ok: false,
      error: `Export time exceeds the ${MAX_EXPORTED_AT_ISO_LENGTH}-character limit.`,
      invalidCount: 0,
    };
  }
  const serialized = exportAnnotationsToJson(sessionId, threads, exportedAtIso);
  if (exceedsUtf8ByteLimit(serialized, MAX_IMPORT_FILE_BYTES)) {
    return {
      ok: false,
      error: 'Exported annotations JSON exceeds the 2 MiB portable size limit.',
      invalidCount: 0,
    };
  }
  return {ok: true};
}

/** Returns a safe `.json` filename for exporting a session's annotations. */
export function formatAnnotationsJsonFilename(sessionId: string): string {
  const sanitized = sessionId
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, '-')
    .replace(/^[.-]+|[.-]+$/g, '');
  return `${sanitized || 'trace'}-annotations.json`;
}

/**
 * Serializes a session's annotations into a versioned portable JSON string. A
 * session ID that is too long for `parseAnnotationsJson` is left out, so the
 * file can still be imported, as one from an unknown session.
 */
export function exportAnnotationsToJson(
  sessionId: string,
  threads: readonly CommentThread[],
  exportedAtIso: string = new Date().toISOString(),
): string {
  const doc: ExportedAnnotationsDocument = {
    schemaVersion: COMMENTS_JSON_SCHEMA_VERSION,
    exportedAtIso,
    sourceSessionId:
      utf8ByteLength(sessionId) <= MAX_ANCHOR_LABEL_LENGTH ? sessionId : '',
    threads,
  };
  return `${JSON.stringify(doc, null, 2)}\n`;
}

/** Returns the `maxCount` newest threads in their original order. */
function keepNewestThreads(
  threads: readonly CommentThread[],
  maxCount: number,
): readonly CommentThread[] {
  if (threads.length <= maxCount) return threads;
  const newest = new Set(
    [...threads]
      .sort((a, b) => b.createdAtMs - a.createdAtMs)
      .slice(0, maxCount),
  );
  return threads.filter((thread) => newest.has(thread));
}

/** Parses and validates a versioned annotations JSON export payload. */
export function parseAnnotationsJson(
  rawJson: string,
  currentSessionId = '',
): ParseAnnotationsJsonResult {
  if (exceedsUtf8ByteLimit(rawJson, MAX_IMPORT_FILE_BYTES)) {
    return {ok: false, error: 'Import file exceeds the 2 MiB size limit.'};
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    return {ok: false, error: 'Invalid JSON file.'};
  }
  const root = asPlainRecord(parsed);
  if (!root) return {ok: false, error: 'Annotations JSON must be an object.'};
  const schemaVersion = root['schemaVersion'];
  if (schemaVersion !== COMMENTS_JSON_SCHEMA_VERSION) {
    return {
      ok: false,
      error:
        typeof schemaVersion === 'number'
          ? `Unsupported annotations schemaVersion: ${schemaVersion}.`
          : 'Annotations JSON must have a numeric schemaVersion.',
    };
  }
  if (!Array.isArray(root['threads'])) {
    return {ok: false, error: 'Annotations JSON must contain a threads array.'};
  }
  const sourceSessionId =
    typeof root['sourceSessionId'] === 'string' ? root['sourceSessionId'] : '';
  if (utf8ByteLength(sourceSessionId) > MAX_ANCHOR_LABEL_LENGTH) {
    return {
      ok: false,
      error: `Annotations JSON sourceSessionId exceeds the ${MAX_ANCHOR_LABEL_LENGTH}-byte limit.`,
    };
  }
  const exportedAtIso =
    typeof root['exportedAtIso'] === 'string' ? root['exportedAtIso'] : '';
  if (exportedAtIso.length > MAX_EXPORTED_AT_ISO_LENGTH) {
    return {
      ok: false,
      error: `Annotations JSON exportedAtIso exceeds the ${MAX_EXPORTED_AT_ISO_LENGTH}-character limit.`,
    };
  }
  const validThreads: CommentThread[] = [];
  for (const item of root['threads']) {
    const thread = parseValidatedCommentThread(item);
    if (thread) validThreads.push(thread);
  }
  const threads = keepNewestThreads(validThreads, MAX_IMPORTED_THREADS);
  return {
    ok: true,
    threads,
    sourceSessionId,
    exportedAtIso,
    skippedCount: root['threads'].length - validThreads.length,
    capSkippedCount: validThreads.length - threads.length,
    crossSessionWarning:
      Boolean(currentSessionId) &&
      Boolean(sourceSessionId) &&
      sourceSessionId !== currentSessionId,
  };
}

function canonicalAnchorEventTuple(
  event: CommentAnchorEvent,
): readonly unknown[] {
  return [
    event.name,
    event.startUs,
    event.durationUs,
    event.pid ?? null,
    event.trackName ?? null,
  ];
}

function canonicalAnchorTuple(
  anchor: AnnotationAnchor | undefined,
  anchorOp: string,
): readonly unknown[] {
  if (!anchor) return ['op', anchorOp.trim()];
  switch (anchor.kind) {
    case 'event':
      return ['event', canonicalAnchorEventTuple(anchor.event)];
    case 'time_range':
    case 'view':
      return [
        anchor.kind,
        Math.min(anchor.startUs, anchor.endUs),
        Math.max(anchor.startUs, anchor.endUs),
      ];
    case 'bookmark':
      return ['bookmark', anchor.timeUs];
    case 'flow':
      return [
        'flow',
        anchor.direction,
        canonicalAnchorEventTuple(anchor.fromEvent),
        canonicalAnchorEventTuple(anchor.toEvent),
      ];
    case 'detail_field':
      return [
        'detail_field',
        canonicalAnchorEventTuple(anchor.event),
        anchor.field,
        anchor.snippet ?? null,
      ];
    case 'region':
      return [
        'region',
        Math.min(anchor.startUs, anchor.endUs),
        Math.max(anchor.startUs, anchor.endUs),
        anchor.eventCount,
      ];
    case 'counter':
      return [
        'counter',
        anchor.name,
        anchor.timeUs,
        anchor.value,
        anchor.valueFormatted,
        anchor.pid ?? null,
      ];
    default: {
      const exhaustive: never = anchor;
      return exhaustive;
    }
  }
}

function resolveThreadAnchor(
  thread: CommentThread,
): AnnotationAnchor | undefined {
  return (
    thread.anchor ??
    (thread.anchorEvent
      ? ({kind: 'event', event: thread.anchorEvent} as const)
      : undefined)
  );
}

function threadConversationKey(thread: CommentThread): string {
  return JSON.stringify([
    thread.author,
    canonicalAnchorTuple(resolveThreadAnchor(thread), thread.anchorOp),
    thread.text.trim(),
    thread.createdAtMs,
  ]);
}

function threadExactFingerprint(thread: CommentThread): string {
  return JSON.stringify([
    thread.author,
    canonicalAnchorTuple(resolveThreadAnchor(thread), thread.anchorOp),
    thread.text.trim(),
    thread.createdAtMs,
    thread.resolved,
    thread.replies.map((reply) => [
      reply.author,
      reply.createdAtMs,
      reply.text.trim(),
    ]),
  ]);
}

/** Returns an ID that none of the merged threads has. */
function allocateUnusedId(usedIds: ReadonlySet<string>): string {
  let index = 1;
  while (usedIds.has(`imported-${index}`)) index += 1;
  return `imported-${index}`;
}

function isUnnotedCanvasThread(thread: CommentThread): boolean {
  const kind = thread.anchor?.kind;
  return (
    (kind === 'time_range' || kind === 'bookmark') &&
    !thread.text.trim() &&
    thread.replies.length === 0 &&
    !thread.resolved
  );
}

function findOldestUnnotedCanvasIndex(
  threads: readonly CommentThread[],
): number {
  let oldestIdx = -1;
  let oldestMs = Number.POSITIVE_INFINITY;
  for (let i = 0; i < threads.length; i++) {
    const t = threads[i];
    if (isUnnotedCanvasThread(t) && t.createdAtMs < oldestMs) {
      oldestMs = t.createdAtMs;
      oldestIdx = i;
    }
  }
  return oldestIdx;
}

/**
 * Merges or replaces annotation threads with canonical tuple deduplication.
 * In `merge` mode, exact duplicates are skipped and divergent conversations are
 * imported under fresh IDs and counted in `divergentCount`. In `replace` mode,
 * distinct thread IDs are preserved losslessly without content collapsing. The
 * returned list is ordered newest-first so subsequent storage trimming evicts
 * genuinely oldest threads first.
 */
export function mergeImportedThreads(
  existing: readonly CommentThread[],
  imported: readonly CommentThread[],
  mode: ImportAnnotationsMode,
  maxThreads: number = MAX_IMPORTED_THREADS,
): MergeAnnotationsResult {
  const result: CommentThread[] = mode === 'merge' ? [...existing] : [];
  const seenIds = new Set<string>(result.map((t) => t.id));
  const seenExact = new Set<string>(result.map(threadExactFingerprint));
  const seenExactById = new Map<string, string>(
    result.map((t) => [t.id, threadExactFingerprint(t)]),
  );
  const seenConversations = new Set<string>(result.map(threadConversationKey));
  // Process newest imported threads first when nearing the cap so newer notes
  // are prioritized over older ones.
  const orderedImported = [...imported].sort(
    (a, b) => b.createdAtMs - a.createdAtMs,
  );
  let addedCount = 0;
  let duplicateCount = 0;
  let divergentCount = 0;
  let capSkippedCount = 0;
  for (const thread of orderedImported) {
    const exactFp = threadExactFingerprint(thread);
    const isDuplicate =
      mode === 'merge'
        ? seenExact.has(exactFp)
        : seenExactById.get(thread.id) === exactFp;
    if (isDuplicate) {
      duplicateCount += 1;
      continue;
    }
    if (result.length >= maxThreads) {
      const evictIdx =
        mode === 'merge' && !isUnnotedCanvasThread(thread)
          ? findOldestUnnotedCanvasIndex(result)
          : -1;
      if (evictIdx < 0) {
        capSkippedCount += 1;
        continue;
      }
      result.splice(evictIdx, 1);
    }
    const convKey = threadConversationKey(thread);
    if (mode === 'merge' && seenConversations.has(convKey)) {
      divergentCount += 1;
    }
    // IDs that are counted up in each browser are the same for threads that
    // have nothing to do with each other, so only the content tells
    // whether a thread is already there.
    const id = seenIds.has(thread.id) ? allocateUnusedId(seenIds) : thread.id;
    seenIds.add(id);
    seenExact.add(exactFp);
    seenExactById.set(id, exactFp);
    seenConversations.add(convKey);
    result.push(id === thread.id ? thread : {...thread, id});
    addedCount += 1;
  }
  result.sort((a, b) => b.createdAtMs - a.createdAtMs);
  return {
    threads: result,
    addedCount,
    duplicateCount,
    divergentCount,
    capSkippedCount,
  };
}
