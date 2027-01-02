import {
  RawEventItem,
  SelectedEventOccurrence,
  type SelectedEvent as ContainerSelectedEvent,
} from 'org_xprof/frontend/app/components/trace_viewer_container/trace_viewer_container';
import {getStoredFeatureFlag} from 'org_xprof/frontend/app/components/trace_viewer_v2/feature_flags';
import {
  parseBooleanParam,
  TraceViewerV2Module,
} from 'org_xprof/frontend/app/components/trace_viewer_v2/main';
import {
  HLO_MODULE,
  HLO_MODULE_ID,
  PROGRAM_ID,
} from 'org_xprof/frontend/app/components/trace_viewer_v2/trace_helper/event_args_keys';
import {
  ENABLE_FAST_MODE_KEY,
  FILTER_OPERATORS,
  SIDE_PANEL_FLAG_ID,
  USE_TRACE_VIEWER_V2_KEY,
} from './constants';
import {
  AggregatedEventProperty,
  CounterSelectionItem,
  EventsSelectedData,
  MetricsItem,
} from './interfaces';
import {
  FilterField,
  FilterOperator,
  SelectedEvent,
  StackFrame,
} from './trace_viewer_typings';

function isMetricsItem(item: unknown): item is MetricsItem {
  if (typeof item !== 'object' || item === null) return false;
  const record = item as Record<string, unknown>;
  return (
    typeof record['name'] === 'string' &&
    (record['eventIndex'] === undefined ||
      typeof record['eventIndex'] === 'number') &&
    (record['startUs'] === undefined ||
      typeof record['startUs'] === 'number') &&
    (record['durationUs'] === undefined ||
      typeof record['durationUs'] === 'number') &&
    typeof record['count'] === 'number' &&
    typeof record['wallTimeUs'] === 'number' &&
    typeof record['selfTimeUs'] === 'number' &&
    typeof record['avgWallDurationUs'] === 'number'
  );
}

function isCounterSelectionItem(item: unknown): item is CounterSelectionItem {
  if (typeof item !== 'object' || item === null) return false;
  const record = item as Record<string, unknown>;
  return (
    typeof record['counter'] === 'string' &&
    typeof record['series'] === 'string' &&
    typeof record['time'] === 'number' &&
    typeof record['value'] === 'number'
  );
}

function isRawEventItem(item: unknown): item is RawEventItem {
  if (typeof item !== 'object' || item === null) return false;
  const record = item as Record<string, unknown>;
  return (
    typeof record['name'] === 'string' &&
    typeof record['eventIndex'] === 'number' &&
    typeof record['startUs'] === 'number' &&
    typeof record['durationUs'] === 'number'
  );
}

function isEventsSelectedData(data: unknown): data is EventsSelectedData {
  if (typeof data !== 'object' || data === null) return false;
  const record = data as Record<string, unknown>;

  const metrics = record['metrics'];
  if (Array.isArray(metrics) && !metrics.every(isMetricsItem)) return false;

  const counters = record['counters'];
  if (Array.isArray(counters) && !counters.every(isCounterSelectionItem)) {
    return false;
  }

  const rawEvents = record['rawEvents'];
  if (Array.isArray(rawEvents) && !rawEvents.every(isRawEventItem)) {
    return false;
  }

  return (
    (record['selectionStartUs'] === undefined ||
      typeof record['selectionStartUs'] === 'number') &&
    (record['selectionExtentUs'] === undefined ||
      typeof record['selectionExtentUs'] === 'number')
  );
}

function isMetricsItemArray(data: unknown): data is MetricsItem[] {
  return Array.isArray(data) && data.every(isMetricsItem);
}

/** Keys of the optional duration statistics of a metrics item. */
const DURATION_STAT_KEYS = [
  'minDurationUs',
  'maxDurationUs',
  'stdDurationUs',
  'p50DurationUs',
  'p90DurationUs',
] as const;

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isNonNegativeNumber(value: unknown): value is number {
  return isFiniteNumber(value) && value >= 0;
}

function isSelectedEventOccurrence(
  item: unknown,
): item is SelectedEventOccurrence {
  if (typeof item !== 'object' || item === null) return false;
  const record = item as Record<string, unknown>;
  return (
    isNonNegativeNumber(record['eventIndex']) &&
    Number.isInteger(record['eventIndex']) &&
    isFiniteNumber(record['startUs']) &&
    isNonNegativeNumber(record['durationUs']) &&
    (record['selfTimeUs'] === undefined ||
      isNonNegativeNumber(record['selfTimeUs'])) &&
    (record['track'] === undefined || typeof record['track'] === 'string')
  );
}

/**
 * Copies the optional duration statistics and occurrences of a metrics item to
 * its aggregated property. A malformed value only drops its own field, so that
 * it cannot hide the rest of the selection.
 */
function addGroupDetails(
  prop: AggregatedEventProperty,
  item: MetricsItem,
): void {
  for (const key of DURATION_STAT_KEYS) {
    const value = item[key];
    if (isNonNegativeNumber(value)) {
      prop[key] = value;
    }
  }
  const histogramBins = item['histogramBins'];
  if (
    Array.isArray(histogramBins) &&
    histogramBins.length > 0 &&
    histogramBins.every(isNonNegativeNumber)
  ) {
    prop.histogramBins = histogramBins;
  }
  const instances = item['instances'];
  if (Array.isArray(instances)) {
    const occurrences = instances.filter(isSelectedEventOccurrence);
    if (occurrences.length > 0) {
      prop.instances = occurrences;
    }
  }
}

/**
 * Parses events selected data JSON string and returns aggregated properties and formatted time ranges.
 * @param dataString The JSON string containing events selected data.
 * @return An object containing aggregated properties and formatted time ranges.
 */
export function parseEventsSelectedData(dataString: string): {
  properties: AggregatedEventProperty[];
  rawEvents?: RawEventItem[];
  selectionStartFormat?: string;
  selectionExtentFormat?: string;
  isCounter?: boolean;
} {
  const properties: AggregatedEventProperty[] = [];
  let selectionStartFormat: string | undefined;
  let selectionExtentFormat: string | undefined;
  let rawEventsData: RawEventItem[] | undefined;
  let isCounter = false;

  try {
    const data = JSON.parse(dataString) as unknown;

    let metricsData: MetricsItem[] = [];
    let countersData: CounterSelectionItem[] = [];
    let selectionStartUs: number | undefined;
    let selectionExtentUs: number | undefined;

    if (isMetricsItemArray(data)) {
      metricsData = data;
    } else if (isEventsSelectedData(data)) {
      metricsData = (data['metrics'] as MetricsItem[]) ?? [];
      countersData = (data['counters'] as CounterSelectionItem[]) ?? [];
      rawEventsData = data['rawEvents'] as RawEventItem[] | undefined;
      selectionStartUs = data['selectionStartUs'] as number | undefined;
      selectionExtentUs = data['selectionExtentUs'] as number | undefined;
    } else {
      throw new Error('Invalid events selected data format');
    }

    isCounter = countersData.length > 0;

    for (const item of countersData) {
      properties.push({
        'property': item['counter'],
        'counter': item['counter'],
        'series': item['series'],
        'time': item['time'],
        'value': item['value'],
      });
    }

    for (const item of metricsData) {
      const name = item['name'] as string;
      const prop: AggregatedEventProperty = {
        'property': name,
        'value': '',
        'name': name,
        'occurrences': item['count'] as number,
        'wallDuration': item['wallTimeUs'] as number,
        'selfTime': item['selfTimeUs'] as number,
        'avgWallDuration': item['avgWallDurationUs'] as number,
      };
      if (typeof item['eventIndex'] === 'number') {
        prop.eventIndex = item['eventIndex'];
      }
      if (typeof item['startUs'] === 'number') {
        prop.startUs = item['startUs'];
      }
      if (typeof item['durationUs'] === 'number') {
        prop.durationUs = item['durationUs'];
      }
      addGroupDetails(prop, item);
      properties.push(prop);
    }

    selectionStartFormat =
      selectionStartUs !== undefined
        ? `${(selectionStartUs * 1000).toFixed(0)} ns`
        : undefined;
    selectionExtentFormat =
      selectionExtentUs !== undefined
        ? `${(selectionExtentUs * 1000).toFixed(0)} ns`
        : undefined;
  } catch (e) {
    console.error('Failed to parse events_selected_data:', e);
    throw e;
  }

  return {
    properties,
    rawEvents: rawEventsData,
    selectionStartFormat,
    selectionExtentFormat,
    isCounter,
  };
}

/**
 * Extracts and parses process mappings from the WASM module.
 */
export function getProcessMappingsFromWasm(
  traceViewerModule: TraceViewerV2Module | null,
): Map<number, string> {
  const result = new Map<number, string>();
  if (!traceViewerModule || !traceViewerModule.application) {
    return result;
  }
  try {
    const dict = traceViewerModule.application
      .instance()
      .dataProvider()
      .getProcessMappings();

    if (dict) {
      const keys = Object.keys(dict);
      for (const pidStr of keys) {
        const host = (dict as Record<string, string>)[pidStr];
        result.set(Number(pidStr), host);
      }
    }
  } catch (e) {
    console.warn('Failed to get process mappings from WASM:', e);
  }
  return result;
}

/**
 * Lookup FilterOperator by operator value.
 * By default set regex operator to match string input.
 */
export function lookupFilterOperator(operatorValue: string): FilterOperator {
  return (
    FILTER_OPERATORS.find((operator) => operator.value === operatorValue) ||
    FILTER_OPERATORS[1]
  );
}

/**
 * Generate unique tracking key for filter field.
 */
export function filterFieldKey(field: FilterField): string {
  if (field.info?.name === undefined) {
    return field.info?.category || '';
  }
  return `${field.info.category}_${field.info.name}`;
}

/**
 * Returns true when the loaded WASM module exposes
 * `DataProvider.getProcessNames()`.
 */
export function hasWasmProcessNamesBinding(
  traceViewerModule: TraceViewerV2Module | null,
): boolean {
  if (!traceViewerModule || !traceViewerModule.application) {
    return false;
  }
  try {
    const dataProvider = traceViewerModule.application
      .instance()
      .dataProvider();
    return typeof dataProvider?.getProcessNames === 'function';
  } catch {
    return false;
  }
}

/**
 * Extracts and parses process names from the WASM module.
 */
export function getProcessNamesFromWasm(
  traceViewerModule: TraceViewerV2Module | null,
): Map<number, string> {
  const result = new Map<number, string>();
  if (!traceViewerModule || !traceViewerModule.application) {
    return result;
  }
  try {
    const dataProvider = traceViewerModule.application
      .instance()
      .dataProvider();
    if (dataProvider && typeof dataProvider.getProcessNames === 'function') {
      const dict = dataProvider.getProcessNames();
      if (dict) {
        const keys = Object.keys(dict);
        for (const pidStr of keys) {
          const processName = (dict as Record<string, string>)[pidStr];
          result.set(Number(pidStr), processName);
        }
      }
    }
  } catch (e) {
    console.warn('Failed to get process names from WASM:', e);
  }
  return result;
}

/**
 * Splits a `<host> <device>` process name when the leading token identifies a
 * host (either present in `knownHosts` or followed by a `/` or `#` device
 * path). Returns null for unprefixed or multi-word device names.
 */
export function extractHostPrefix(
  processName: string,
  knownHosts: ReadonlySet<string>,
): {host: string; device: string} | null {
  const spaceIdx = processName.indexOf(' ');
  if (spaceIdx <= 0) {
    return null;
  }
  const leadingToken = processName.slice(0, spaceIdx);
  const remainder = processName.slice(spaceIdx + 1).trim();
  if (
    !remainder ||
    leadingToken.startsWith('/') ||
    leadingToken.startsWith('#')
  ) {
    return null;
  }
  if (
    knownHosts.has(leadingToken) ||
    remainder.startsWith('/') ||
    remainder.startsWith('#')
  ) {
    return {host: leadingToken, device: remainder};
  }
  return null;
}

/**
 * Extracts the device name from a displayed process filter entry (e.g.,
 * `host1 /device:TPU:0 (pid: 1003)`, `/device:TPU:0 SparseCore 0 (pid 301)`,
 * `Host CPUs (pid: 0)`, or a raw device name).
 */
export function extractProcessFilterDeviceName(
  deviceString: string,
  knownHosts: ReadonlySet<string>,
): string {
  const trimmed = deviceString.trim();
  const pidMatch = trimmed.match(/^(.+?)\s+\(pid:?\s+(\d+)\)$/);
  if (!pidMatch) {
    return trimmed;
  }
  const nameWithoutPid = pidMatch[1];
  const hostPrefix = extractHostPrefix(nameWithoutPid, knownHosts);
  return hostPrefix ? hostPrefix.device : nameWithoutPid;
}

/**
 * Groups WASM process names by host using a two-pass algorithm:
 * 1. Discover all host prefixes across all entries first so host attribution
 *    does not depend on PID iteration order (e.g., `0: "host2 Host CPUs"`
 *    before `1003: "host2 /device:TPU:0"`).
 * 2. Group trimmed process names as `<name> (pid <pid>)` under their resolved
 *    host (or `fallbackHost || trimmedName`).
 */
export function groupProcessNamesByHost(
  processNames: ReadonlyMap<number, string>,
  initialKnownHosts: ReadonlySet<string>,
  fallbackHost: string,
): {
  discoveredHosts: Set<string>;
  hostToProcessList: Map<string, string[]>;
} {
  const knownHosts = new Set<string>(initialKnownHosts);
  const discoveredHosts = new Set<string>();
  const trimmedEntries: Array<[number, string]> = [];

  for (const [pid, processName] of processNames.entries()) {
    const trimmedName = processName?.trim();
    if (!trimmedName) {
      continue;
    }
    trimmedEntries.push([pid, trimmedName]);
    const hostPrefix = extractHostPrefix(trimmedName, knownHosts);
    if (hostPrefix) {
      discoveredHosts.add(hostPrefix.host);
      knownHosts.add(hostPrefix.host);
    }
  }

  const hostToProcessSets = new Map<string, Set<string>>();
  for (const [pid, trimmedName] of trimmedEntries) {
    const hostPrefix = extractHostPrefix(trimmedName, knownHosts);
    const host = hostPrefix ? hostPrefix.host : fallbackHost || trimmedName;
    let entries = hostToProcessSets.get(host);
    if (!entries) {
      entries = new Set<string>();
      hostToProcessSets.set(host, entries);
    }
    entries.add(`${trimmedName} (pid ${pid})`);
  }

  const hostToProcessList = new Map<string, string[]>();
  for (const [host, entries] of hostToProcessSets.entries()) {
    hostToProcessList.set(host, Array.from(entries).sort());
  }
  return {discoveredHosts, hostToProcessList};
}

/**
 * Parses a same-origin `processes-list` postMessage event from the legacy
 * Trace Viewer iframe, returning string entries or `null` when invalid.
 */
export function parseProcessesListMessage(
  event: MessageEvent,
): string[] | null {
  if (event.origin !== window.location.origin) {
    return null;
  }
  const payload: unknown = event.data;
  if (
    typeof payload !== 'object' ||
    payload === null ||
    Array.isArray(payload) ||
    !('type' in payload) ||
    !('data' in payload) ||
    payload['type'] !== 'processes-list' ||
    !Array.isArray(payload['data'])
  ) {
    return null;
  }
  return payload['data'].filter(
    (item: unknown): item is string => typeof item === 'string',
  );
}

/**
 * Display label under which the resolved stack frame (for HLO ops, the HLO
 * expression including input/output tensor shapes) is surfaced in the
 * selected-event details panel. Matches the "Start Stack Trace" field shown by
 * the v1 trace viewer.
 */
export const STACK_TRACE_ARG_KEY = 'Start Stack Trace';

/**
 * Resolves the stack frame(s) referenced by an event's `sf` id into a single
 * newline-joined string, walking the parent chain. Details responses carry
 * stack frames in a separate `stackFrames` map (keyed by id); for HLO ops this
 * holds the full HLO expression, which includes the input/output tensor shapes.
 * Mirrors the v1 "Start Stack Trace" field. Returns undefined when `sf` is
 * unset, the `stackFrames` map is missing, or no frames resolve.
 */
export function resolveStackTrace(
  sf: number | undefined,
  stackFrames: {[id: string]: StackFrame} | undefined,
): string | undefined {
  if (sf === undefined || !stackFrames) {
    return undefined;
  }
  const lines: string[] = [];
  const visited = new Set<string>();
  let frameId: string | undefined = String(sf);
  while (frameId !== undefined && !visited.has(frameId)) {
    visited.add(frameId);
    const frame: StackFrame | undefined = stackFrames[frameId];
    if (!frame) {
      break;
    }
    lines.push(frame.name);
    frameId = frame.parent;
  }
  return lines.length > 0 ? lines.join('\n') : undefined;
}

/** A trace event of a backend response, as is. */
export type RawTraceEvent = Omit<SelectedEvent, 'dur' | 'name'> & {
  dur?: number;
  name?: string;
  [key: string]: unknown;
};

/**
 * The backend event details fetched for a hovered or selected event.
 *
 * The event is the last one of the response. Its stack trace is not part of the
 * event but referenced by `sf` from the response-level `stackFrames` map, e.g.:
 *
 * ```
 * {
 *   "traceEvents": [
 *     ...,  // Metadata (`ph: 'M'`) events.
 *     {
 *       "pid": 3, "tid": 3, "name": "fusion.1", "ts": 10051071.979,
 *       "dur": 19.721429, "ph": "X", "args": {"hlo_category": "loop fusion"},
 *       "sf": 1
 *     }
 *   ],
 *   "stackFrames": {
 *     "1": {"name": "%fusion.1 = f32[576,8,128]{2,1,0} fusion(...)"}
 *   }
 * }
 * ```
 *
 * Only the resolved stack trace is kept, since `stackFrames` may hold frames of
 * other events as well.
 */
export interface EventDetails {
  /** The event as returned by the backend, left unmodified. */
  rawEvent: RawTraceEvent;
  /** The stack trace referenced by `rawEvent.sf`, if any. */
  stackTrace?: string;
}

function hasRoundedId(event: RawTraceEvent): boolean {
  const id = event['id'];
  return typeof id === 'number' && !Number.isSafeInteger(id);
}

function asyncNamesMatch(
  a: string | undefined,
  b: string | undefined,
): boolean {
  return a === undefined || b === undefined || a === b;
}

function hasMatchingAsyncKey(
  candidate: RawTraceEvent,
  reference: RawTraceEvent,
): boolean {
  if (candidate.pid !== reference.pid) {
    return false;
  }
  // `JSON.parse` rounds 64-bit ids above `Number.MAX_SAFE_INTEGER`, so two
  // different slices can have the same id here. Do not guess between them.
  if (hasRoundedId(candidate) || hasRoundedId(reference)) {
    return false;
  }
  if (
    (reference['id'] !== undefined || candidate['id'] !== undefined) &&
    candidate['id'] !== reference['id']
  ) {
    return false;
  }
  return (
    (reference['cat'] === undefined && candidate['cat'] === undefined) ||
    candidate['cat'] === reference['cat']
  );
}

/**
 * Returns the details of an async record that stands for its whole slice. Such
 * records often carry a placeholder `dur: 0`; omit it so callers preserve the
 * known slice duration from WASM.
 */
function getStandaloneAsyncDetails(
  event: RawTraceEvent,
  stackFrames: {[id: string]: StackFrame} | undefined,
): EventDetails | undefined {
  if (!event.args) {
    return undefined;
  }
  const rawEvent: RawTraceEvent =
    event.dur === 0 ? (({dur: _unusedDur, ...rest}) => rest)(event) : event;
  return {rawEvent, stackTrace: resolveStackTrace(event.sf, stackFrames)};
}

/**
 * Parses an event details response. Supports complete (`ph: 'X'`) events as
 * well as async events: a `ph: 'b'`/`'e'` pair, or a `ph: 'b'` or `ph: 'e'`
 * record on its own. Returns undefined if the response has no matching event
 * with args.
 */
export function parseEventDetails(
  data: {
    traceEvents?: RawTraceEvent[];
    stackFrames?: {[id: string]: StackFrame};
  } | null,
): EventDetails | undefined {
  const traceEvents = data?.traceEvents;
  if (!traceEvents?.length) {
    return undefined;
  }
  // TODO: Once fully migrated to Trace Viewer v2, refactor this to return
  // a single event details object instead of returning an entire Catapult
  // TraceData array where the slice event is implicitly assumed to be the
  // last element.
  const lastEvent = traceEvents[traceEvents.length - 1];
  if (lastEvent.ph === 'X') {
    if (!lastEvent.args) {
      return undefined;
    }
    return {
      rawEvent: lastEvent,
      stackTrace: resolveStackTrace(lastEvent.sf, data?.stackFrames),
    };
  }
  if (lastEvent.ph === 'b') {
    return getStandaloneAsyncDetails(lastEvent, data?.stackFrames);
  }
  if (lastEvent.ph === 'e') {
    let beginEvent: RawTraceEvent | undefined;
    const pendingEndNames: Array<string | undefined> = [];
    for (let i = traceEvents.length - 2; i >= 0; i--) {
      const candidate = traceEvents[i];
      if (!hasMatchingAsyncKey(candidate, lastEvent)) {
        continue;
      }
      if (candidate.ph === 'e') {
        if (asyncNamesMatch(candidate.name, lastEvent.name)) {
          pendingEndNames.push(candidate.name);
        }
      } else if (candidate.ph === 'b') {
        if (pendingEndNames.length > 0) {
          if (
            asyncNamesMatch(
              candidate.name,
              pendingEndNames[pendingEndNames.length - 1],
            )
          ) {
            pendingEndNames.pop();
          }
        } else if (asyncNamesMatch(candidate.name, lastEvent.name)) {
          beginEvent = candidate;
          break;
        }
      }
    }
    if (!beginEvent) {
      // A lookup of a single event returns only the end record of a slice.
      return getStandaloneAsyncDetails(lastEvent, data?.stackFrames);
    }
    if (!beginEvent.args && !lastEvent.args) {
      return undefined;
    }
    const derivedDur =
      typeof beginEvent.ts === 'number' &&
      Number.isFinite(beginEvent.ts) &&
      typeof lastEvent.ts === 'number' &&
      Number.isFinite(lastEvent.ts) &&
      lastEvent.ts >= beginEvent.ts
        ? lastEvent.ts - beginEvent.ts
        : undefined;
    const {dur: _beginDur, ...beginBase} = beginEvent;
    const mergedArgs = !lastEvent.args
      ? beginEvent.args
      : !beginEvent.args || Object.keys(lastEvent.args).length > 0
        ? {...lastEvent.args, ...beginEvent.args}
        : beginEvent.args;
    const rawEvent: RawTraceEvent = {
      ...beginBase,
      ...(derivedDur !== undefined ? {dur: derivedDur} : {}),
      ...(mergedArgs !== undefined ? {args: mergedArgs} : {}),
    };
    const sf = beginEvent.sf ?? lastEvent.sf;
    return {
      rawEvent,
      stackTrace: resolveStackTrace(sf, data?.stackFrames),
    };
  }
  return undefined;
}

/**
 * Returns the args of an event to show in the details panel: the raw args with
 * the resolved stack trace under `STACK_TRACE_ARG_KEY`.
 */
export function getEventDetailsArgs({rawEvent, stackTrace}: EventDetails): {
  [key: string]: string;
} {
  const args = {...rawEvent.args};
  if (stackTrace !== undefined) {
    args[STACK_TRACE_ARG_KEY] = stackTrace;
  }
  return args;
}

/** Truncates a uid formatted as a float by WASM, e.g. "12.0", to an integer. */
export function sanitizeUid(uid: string): string {
  return uid.includes('.') && !Number.isNaN(Number(uid))
    ? Math.floor(Number(uid)).toString()
    : uid;
}

/**
 * Returns the key under which the details of an event are cached. Shared by the
 * hover and selection paths, so the details fetched by one are reused by the
 * other. Includes the uid, since events with the same name and start time,
 * e.g. the same HLO op on different devices, have different details.
 */
export function getEventDetailsCacheKey(
  sanitizedUid: string,
  name: string,
  startUs: number,
): string {
  return `${sanitizedUid}:${name}:${startUs}`;
}

/** Options for {@link extractFastModeFromQueryParams}. */
export interface ExtractFastModeOptions {
  searchParams?: Pick<URLSearchParams, 'get'> | null;
  queryParams?: Record<string, unknown>;
}

/**
 * Extracts and normalizes the `enable_fast_mode` query parameter from route
 * `queryParams`, `searchParams` (`URLSearchParams` or Angular `HttpParams`), or
 * `window.location.search`, returning `false` by default when absent or
 * malformed.
 */
export function extractFastModeFromQueryParams(
  options: ExtractFastModeOptions = {},
): boolean {
  const {searchParams, queryParams} = options;
  if (
    queryParams &&
    Object.prototype.hasOwnProperty.call(queryParams, ENABLE_FAST_MODE_KEY)
  ) {
    const raw = queryParams[ENABLE_FAST_MODE_KEY];
    const parsed = parseBooleanParam(
      typeof raw === 'string' ? raw : raw != null ? String(raw) : null,
      {emptyStringAsTrue: true},
    );
    if (parsed !== undefined) {
      return parsed;
    }
  }
  const fromSearchParams = searchParams
    ? parseBooleanParam(searchParams.get(ENABLE_FAST_MODE_KEY), {
        emptyStringAsTrue: true,
      })
    : undefined;
  if (fromSearchParams !== undefined) {
    return fromSearchParams;
  }
  const urlSearchParams = new URLSearchParams(window.location.search);
  return (
    parseBooleanParam(urlSearchParams.get(ENABLE_FAST_MODE_KEY), {
      emptyStringAsTrue: true,
    }) ?? false
  );
}

/** Options for {@link resolveUseTraceViewerV2}. */
export interface ResolveUseTraceViewerV2Options {
  enableFastMode?: boolean;
  defaultWhenUnset?: boolean;
}

/**
 * Resolves whether Trace Viewer V2 should be active, allowing an explicit URL
 * `use_trace_viewer_v2=true` or `enable_fast_mode=true` opt-in to override a
 * stored `use_trace_viewer_v2=false` preference unless `use_trace_viewer_v2` is
 * explicitly set to `'false'` in the URL.
 */
export function resolveUseTraceViewerV2(
  explicitUseV2Param: string | null | undefined,
  options: ResolveUseTraceViewerV2Options = {},
): boolean {
  const {enableFastMode = false, defaultWhenUnset = true} = options;
  if (explicitUseV2Param === 'false') {
    return false;
  }
  if (explicitUseV2Param === 'true' || enableFastMode) {
    return true;
  }
  try {
    const stored = window.localStorage.getItem(USE_TRACE_VIEWER_V2_KEY);
    return defaultWhenUnset ? stored !== 'false' : stored === 'true';
  } catch {
    return defaultWhenUnset;
  }
}

/**
 * Resolves whether the Trace Viewer side panel is enabled.
 * Explicit URL query parameter (`?enable_right_side_panel=true|false`) overrides
 * the persisted feature flag value.
 */
export function resolveSidePanelEnabled(
  queryParam: string | null | undefined,
  storedEnabled: boolean = getStoredFeatureFlag(SIDE_PANEL_FLAG_ID),
): boolean {
  if (queryParam === 'true') return true;
  if (queryParam === 'false') return false;
  return storedEnabled;
}

/** Recognizes SparseCore operation tracks with or without a device prefix. */
export function isSparseCoreOpTrack(trackName = ''): boolean {
  return /(?:^| )Sparse Core Ops$/.test(trackName);
}

/** Uses time-based module matches only for links, not for graph fetches. */
export function resolveHloLinkModule(event: ContainerSelectedEvent): string {
  const module = resolveHloModule(event.hloModule, event.args);
  if (!isInvalidHloModule(module)) return module;
  return event.containingModuleName || module;
}

// Matches a trailing compilation program ID suffix, e.g.
// "(8623923867354161468)" in "jit_generate(8623923867354161468)".
const PROGRAM_ID_SUFFIX_REGEX = /\(\d+\)$/;

/**
 * Returns true if an HLO module name is absent or a placeholder ('default' or
 * 'NO_MODULE').
 */
export function isInvalidHloModule(hloModule?: string | null): boolean {
  return !hloModule || hloModule === 'default' || hloModule === 'NO_MODULE';
}

/** Strips a trailing `(<program_id>)` suffix from an HLO module name. */
export function stripProgramIdSuffix(hloModule: string): string {
  return hloModule.replace(PROGRAM_ID_SUFFIX_REGEX, '').trim();
}

function normalizeModuleId(rawId: unknown): string {
  if (typeof rawId === 'string') {
    return rawId.trim();
  }
  if (typeof rawId === 'number' && Number.isFinite(rawId)) {
    return String(rawId);
  }
  return '';
}

/**
 * Resolves the HLO module name from WASM metadata and backend event args in
 * priority order (ignoring absent, `'default'`, and `'NO_MODULE'` values):
 * 1. `args['hlo_module']` qualified with `(<id>)` (either already suffixed or
 *    combined with `args['hlo_module_id']` || `args['program_id']`).
 * 2. `wasmModule` with a `(<program_id>)` suffix when `args['hlo_module']` is
 *    absent/invalid or matches `stripProgramIdSuffix(wasmModule)`.
 * 3. Bare `args['hlo_module']`.
 * 4. Bare `wasmModule`.
 * 5. `'default'`.
 */
export function resolveHloModule(
  wasmModule?: string,
  args?: Readonly<Record<string, unknown>>,
): string {
  const validWasm = isInvalidHloModule(wasmModule) ? undefined : wasmModule;
  const rawArgsModule = args?.[HLO_MODULE];
  const validArgsModule =
    typeof rawArgsModule === 'string' && !isInvalidHloModule(rawArgsModule)
      ? rawArgsModule
      : undefined;
  const moduleId =
    normalizeModuleId(args?.[HLO_MODULE_ID]) ||
    normalizeModuleId(args?.[PROGRAM_ID]);
  const argsModule =
    validArgsModule !== undefined &&
    moduleId &&
    !PROGRAM_ID_SUFFIX_REGEX.test(validArgsModule) &&
    !validArgsModule.endsWith(`(${moduleId})`)
      ? `${validArgsModule}(${moduleId})`
      : validArgsModule;
  if (argsModule !== undefined && PROGRAM_ID_SUFFIX_REGEX.test(argsModule)) {
    return argsModule;
  }
  if (
    validWasm !== undefined &&
    PROGRAM_ID_SUFFIX_REGEX.test(validWasm) &&
    (argsModule === undefined || stripProgramIdSuffix(validWasm) === argsModule)
  ) {
    return validWasm;
  }
  return argsModule ?? validWasm ?? 'default';
}
