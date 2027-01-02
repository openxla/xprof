/**
 * @license
 * Copyright 2027 The OpenXLA Authors.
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

import {HostMetadata} from 'org_xprof/frontend/app/common/interfaces/hosts';
import {
  type JsonTraceMetadata,
  type TraceViewerV2Module,
} from 'org_xprof/frontend/app/components/trace_viewer_v2/main';

import {formatTimeUs} from './time_utils';

/** Key-value row rendered in the Trace Metadata summary table. */
export interface TraceMetadataEntry {
  readonly label: string;
  readonly value: string;
}

/** Snapshot displayed by the Trace Metadata dialog, computed on demand. */
export interface TraceMetadataSnapshot {
  readonly summary: readonly TraceMetadataEntry[];
  readonly rawMetadata: Readonly<Record<string, unknown>>;
}

/** Lightweight viewer state read on demand to build a metadata snapshot. */
export interface TraceMetadataInput {
  readonly sessionId?: string;
  readonly tool?: string;
  readonly isUploadMode?: boolean;
  readonly usePb?: boolean;
  readonly enableFastMode?: boolean;
  readonly mpmdPipelineView?: boolean;
  readonly resolution?: number;
  readonly hostMetadataList?: readonly HostMetadata[];
  readonly selectedHosts?: readonly string[];
  readonly processNames?: readonly string[];
  readonly flowCategories?: readonly string[];
  readonly traceDetails?: ReadonlyMap<string, boolean>;
  readonly activeFilters?: readonly string[];
  readonly tags?: readonly string[];
  readonly visibleRangeMs?: {readonly minMs: number; readonly maxMs: number};
  readonly sparseCoreFreqHz?: number;
  readonly traceViewerModule?: TraceViewerV2Module | null;
}

const MAX_SUMMARY_METADATA_ENTRIES = 64;
const MAX_SUMMARY_METADATA_CHARS = 4096;

function formatByteSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }
  return `${bytes} B`;
}

function formatFrequencyHz(freqHz: number): string {
  if (freqHz >= 1e9) {
    return `${(freqHz / 1e9).toFixed(2)} GHz`;
  }
  if (freqHz >= 1e6) {
    return `${(freqHz / 1e6).toFixed(1)} MHz`;
  }
  return `${freqHz} Hz`;
}

function formatRangeUs(startUs: number, endUs: number): string {
  return `${formatTimeUs(startUs)} - ${formatTimeUs(endUs)} (${formatTimeUs(Math.max(0, endUs - startUs))})`;
}

function toRawRangeUs(startUs: number, endUs: number): Record<string, number> {
  return {
    'startUs': startUs,
    'endUs': endUs,
    'durationUs': Math.max(0, endUs - startUs),
  };
}

function readProcessNames(
  module: TraceViewerV2Module | null | undefined,
  fallback: readonly string[] | undefined,
): string[] {
  try {
    const dict = module?.application
      ?.instance?.()
      .dataProvider?.()
      .getProcessNames?.();
    if (dict && typeof dict === 'object') {
      const names = Object.values(dict).filter(
        (name): name is string => typeof name === 'string' && name.length > 0,
      );
      if (names.length > 0) {
        return Array.from(new Set(names)).sort();
      }
    }
  } catch {
    // Ignore errors when the WASM module is uninitialized or shut down.
  }
  return fallback ? Array.from(new Set(fallback)).sort() : [];
}

function resolveLoaderMode(
  input: TraceMetadataInput,
  jsonMeta: JsonTraceMetadata | null,
): string {
  if (input.isUploadMode) {
    if (jsonMeta?.uploadedFormat === 'perfetto') {
      return 'Local Upload (Perfetto)';
    }
    return jsonMeta?.uploadedFormat === 'json'
      ? 'Local Upload (JSON)'
      : 'Local Upload';
  }
  if (input.usePb) {
    return input.enableFastMode
      ? 'Streaming Protobuf (XChunk / Fast Mode)'
      : 'Protobuf (.pb)';
  }
  return 'JSON (.json)';
}

function resolveRangeUs(
  wasmRange: readonly [number, number] | undefined,
  fallbackMs: readonly [number, number] | undefined,
): readonly [number, number] | undefined {
  if (
    wasmRange &&
    Number.isFinite(wasmRange[0]) &&
    Number.isFinite(wasmRange[1]) &&
    wasmRange[1] >= wasmRange[0]
  ) {
    return wasmRange;
  }
  if (
    fallbackMs &&
    Number.isFinite(fallbackMs[0]) &&
    Number.isFinite(fallbackMs[1]) &&
    fallbackMs[1] >= fallbackMs[0]
  ) {
    return [fallbackMs[0] * 1000, fallbackMs[1] * 1000];
  }
  return undefined;
}

function readWasmRanges(module: TraceViewerV2Module | null | undefined): {
  readonly dataRangeUs?: readonly [number, number];
  readonly visibleRangeUs?: readonly [number, number];
} {
  try {
    const app = module?.application?.instance?.();
    const rawData = app?.getDataTimeRange?.();
    const dataRangeUs: readonly [number, number] | undefined =
      Array.isArray(rawData) && rawData.length === 2
        ? [rawData[0], rawData[1]]
        : undefined;
    const rawVisible = app?.getVisibleRange?.();
    const visibleRangeUs: readonly [number, number] | undefined = rawVisible
      ? [rawVisible.startUs, rawVisible.endUs]
      : undefined;
    return {dataRangeUs, visibleRangeUs};
  } catch {
    return {};
  }
}

/**
 * Computes a lightweight `TraceMetadataSnapshot` on demand from already-loaded
 * viewer state and optional WASM getters without retaining trace event arrays.
 */
export function buildTraceMetadataSnapshot(
  input: TraceMetadataInput,
): TraceMetadataSnapshot {
  const summary: TraceMetadataEntry[] = [];
  const raw: Record<string, unknown> = {'viewer': 'Trace Viewer v2'};
  const add = (
    label: string,
    value: string,
    rawKey: string,
    rawValue: unknown,
  ): void => {
    summary.push({label, value});
    raw[rawKey] = rawValue;
  };
  const jsonMeta = input.traceViewerModule?.getTraceMetadata?.() ?? null;

  if (input.isUploadMode) {
    const fileLabel = jsonMeta?.uploadedFileName
      ? jsonMeta.uploadedFileSizeBytes !== undefined
        ? `${jsonMeta.uploadedFileName} (${formatByteSize(jsonMeta.uploadedFileSizeBytes)})`
        : jsonMeta.uploadedFileName
      : 'Local file upload';
    add('Source', fileLabel, 'source', 'upload');
    if (jsonMeta?.uploadedFileName) {
      raw['uploadedFile'] = {
        'name': jsonMeta.uploadedFileName,
        ...(jsonMeta.uploadedFileSizeBytes !== undefined
          ? {'sizeBytes': jsonMeta.uploadedFileSizeBytes}
          : {}),
        ...(jsonMeta.uploadedFormat ? {'format': jsonMeta.uploadedFormat} : {}),
      };
    }
  } else if (input.sessionId) {
    add('Session', input.sessionId, 'sessionId', input.sessionId);
  }

  if (input.tool) {
    add('Tool', input.tool, 'tool', input.tool);
  }
  const loaderMode = resolveLoaderMode(input, jsonMeta);
  add('Loader Mode', loaderMode, 'loaderMode', loaderMode);

  const wasmRanges = readWasmRanges(input.traceViewerModule);
  const traceRangeUs = resolveRangeUs(
    wasmRanges.dataRangeUs,
    jsonMeta?.fullTimespan,
  );
  if (traceRangeUs) {
    add(
      'Trace Timespan',
      formatRangeUs(traceRangeUs[0], traceRangeUs[1]),
      'traceTimespanUs',
      toRawRangeUs(traceRangeUs[0], traceRangeUs[1]),
    );
  }

  const visibleRangeUs = resolveRangeUs(
    wasmRanges.visibleRangeUs,
    input.visibleRangeMs
      ? [input.visibleRangeMs.minMs, input.visibleRangeMs.maxMs]
      : undefined,
  );
  if (visibleRangeUs) {
    add(
      'Visible Range',
      formatRangeUs(visibleRangeUs[0], visibleRangeUs[1]),
      'visibleRangeUs',
      toRawRangeUs(visibleRangeUs[0], visibleRangeUs[1]),
    );
  }

  const hosts = input.isUploadMode ? [] : (input.hostMetadataList ?? []);
  const selectedHosts = input.isUploadMode ? [] : (input.selectedHosts ?? []);
  if (hosts.length > 0) {
    const deviceCount = hosts.filter((h) => h.hasDeviceTrace).length;
    const hostCount =
      selectedHosts.length > 0 && selectedHosts.length < hosts.length
        ? `${selectedHosts.length} of ${hosts.length} selected`
        : `${hosts.length}`;
    add(
      'Hosts',
      `${hostCount} (${deviceCount} with device trace)`,
      'hosts',
      hosts.map((h) => ({
        'hostname': h.hostname,
        'hasDeviceTrace': h.hasDeviceTrace,
      })),
    );
    if (selectedHosts.length > 0) {
      raw['selectedHosts'] = [...selectedHosts];
    }
  } else if (selectedHosts.length > 0) {
    add('Hosts', selectedHosts.join(', '), 'selectedHosts', [...selectedHosts]);
  }

  const processes = readProcessNames(
    input.traceViewerModule,
    input.processNames,
  );
  if (processes.length > 0) {
    add('Processes', `${processes.length}`, 'processes', processes);
  }

  if (input.flowCategories?.length) {
    add(
      'Flow Categories',
      `${input.flowCategories.length} (${input.flowCategories.join(', ')})`,
      'flowCategories',
      [...input.flowCategories],
    );
  }

  if (!input.isUploadMode && input.traceDetails?.size) {
    const detailsObj: Record<string, boolean> = {};
    const entries = Array.from(input.traceDetails.entries()).sort((a, b) =>
      a[0].localeCompare(b[0]),
    );
    for (const [key, value] of entries) {
      detailsObj[key] = value;
    }
    add(
      'Trace Details',
      entries.map(([k, v]) => `${k}=${v}`).join(', '),
      'traceDetails',
      detailsObj,
    );
  }

  if (!input.isUploadMode && input.activeFilters?.length) {
    add('Active Filters', input.activeFilters.join('; '), 'activeFilters', [
      ...input.activeFilters,
    ]);
  }
  if (!input.isUploadMode && input.resolution !== undefined) {
    add(
      'Resolution',
      input.resolution === 0 ? 'Full (0)' : String(input.resolution),
      'resolution',
      input.resolution,
    );
  }
  if (!input.isUploadMode && input.mpmdPipelineView) {
    add('MPMD Pipeline View', 'Enabled', 'mpmdPipelineView', true);
  }
  if (!input.isUploadMode && input.tags?.length) {
    add('Tags', input.tags.join(', '), 'tags', [...input.tags]);
  }
  if (
    !input.isUploadMode &&
    input.sparseCoreFreqHz !== undefined &&
    Number.isFinite(input.sparseCoreFreqHz) &&
    input.sparseCoreFreqHz > 0
  ) {
    add(
      'SparseCore Clock',
      formatFrequencyHz(input.sparseCoreFreqHz),
      'sparseCoreFreqHz',
      input.sparseCoreFreqHz,
    );
  }

  if (jsonMeta?.displayTimeUnit) {
    add(
      'Display Time Unit',
      jsonMeta.displayTimeUnit,
      'displayTimeUnit',
      jsonMeta.displayTimeUnit,
    );
  }
  if (jsonMeta?.returnedEventsSize !== undefined) {
    add(
      'Returned Events',
      jsonMeta.returnedEventsSize.toLocaleString('en-US'),
      'returnedEventsSize',
      jsonMeta.returnedEventsSize,
    );
  }
  if (jsonMeta?.filteredByVisibility !== undefined) {
    raw['filteredByVisibility'] = jsonMeta.filteredByVisibility;
  }
  if (jsonMeta?.snapshotBaselineNs !== undefined) {
    raw['snapshotBaselineNs'] = jsonMeta.snapshotBaselineNs;
  }
  if (jsonMeta?.tasks?.length) {
    add(
      'Tasks',
      `${jsonMeta.tasks.length} task record${jsonMeta.tasks.length === 1 ? '' : 's'}`,
      'tasks',
      jsonMeta.tasks,
    );
  }
  if (jsonMeta?.metadata) {
    const metaParts: string[] = [];
    let inspected = 0;
    let totalChars = 0;
    for (const key in jsonMeta.metadata) {
      if (!Object.prototype.hasOwnProperty.call(jsonMeta.metadata, key)) {
        continue;
      }
      if (inspected >= MAX_SUMMARY_METADATA_ENTRIES) break;
      inspected += 1;
      const value = jsonMeta.metadata[key];
      if (
        key.length > MAX_SUMMARY_METADATA_CHARS ||
        (typeof value === 'string' && value.length > MAX_SUMMARY_METADATA_CHARS)
      ) {
        continue;
      }
      const formatted =
        typeof value === 'object' && value !== null
          ? JSON.stringify(value)
          : String(value);
      const part = `${key}: ${formatted}`;
      if (totalChars + part.length > MAX_SUMMARY_METADATA_CHARS) break;
      totalChars += part.length;
      metaParts.push(part);
    }
    if (metaParts.length > 0) {
      summary.push({label: 'Trace Metadata', value: metaParts.join(', ')});
    }
    raw['traceMetadata'] = jsonMeta.metadata;
  }

  return {summary, rawMetadata: raw};
}
