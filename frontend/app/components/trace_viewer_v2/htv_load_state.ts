/**
 * @fileoverview Hierarchical trace viewer (HTV) track-loading state and URL
 * parameter helpers.
 */

/** The feature flag that enables the hierarchical trace viewer (HTV). */
export const HIERARCHICAL_TRACE_VIEWER_FLAG =
  'enable_hierarchical_trace_viewer';

/** Query parameter listing deferred HTV tracks to load (`<pid>` or `<pid>:<tid>,...`). */
export const HTV_LOAD_PARAM = 'htv_load';

/** Query parameter carrying the visible time window (`startMs,endMs`) for HTV loads. */
export const HTV_WINDOW_MS_PARAM = 'htv_window_ms';

/**
 * The name of the custom event dispatched from WASM when the user clicks a
 * hierarchical trace viewer track whose events are not loaded yet.
 */
export const HTV_LOAD_TRACK_EVENT_NAME = 'htv_load_track';

/**
 * The detail of an 'htv_load_track' custom event: the track to load, and the
 * visible range in the units of `start_time_ms` / `end_time_ms`.
 */
export declare interface HtvLoadTrackEventDetail {
  pid: number;
  tid: number;
  pinned: boolean;
  start_time_ms: number;
  end_time_ms: number;
}

/** Type guard for the 'htv_load_track' custom event. */
export function isHtvLoadTrackEvent(
  event: Event,
): event is CustomEvent<HtvLoadTrackEventDetail> {
  if (!(event instanceof CustomEvent)) return false;
  const detail = event.detail as
    | Partial<HtvLoadTrackEventDetail>
    | null
    | undefined;
  return (
    typeof detail === 'object' &&
    detail !== null &&
    typeof detail.pid === 'number' &&
    Number.isInteger(detail.pid) &&
    detail.pid >= 0 &&
    typeof detail.tid === 'number' &&
    Number.isInteger(detail.tid) &&
    detail.tid >= 0 &&
    typeof detail.pinned === 'boolean' &&
    typeof detail.start_time_ms === 'number' &&
    Number.isFinite(detail.start_time_ms) &&
    typeof detail.end_time_ms === 'number' &&
    Number.isFinite(detail.end_time_ms) &&
    detail.end_time_ms >= detail.start_time_ms
  );
}

/**
 * The hierarchical trace viewer tracks to load, by process ID: `undefined`
 * loads all deferred tracks of the process, and a set loads those threads.
 */
export type HtvLoadItems = Map<number, Set<number> | undefined>;

/**
 * Adds a clicked track to `items`: the whole process for a placeholder row,
 * or the thread for a pinned row.
 */
export function addHtvLoadItem(
  items: HtvLoadItems,
  track: Pick<HtvLoadTrackEventDetail, 'pid' | 'tid' | 'pinned'>,
): void {
  if (!track.pinned) {
    items.set(track.pid, undefined);
    return;
  }
  if (!items.has(track.pid)) {
    items.set(track.pid, new Set([track.tid]));
    return;
  }
  items.get(track.pid)?.add(track.tid);
}

/**
 * Writes a clamped, valid `htv_window_ms` query parameter (`startMs >= 0` and
 * `endMs > startMs`), or deletes it if the range is invalid or empty.
 */
export function setHtvWindowMsParam(
  params: URLSearchParams,
  startMs: number,
  endMs: number,
): void {
  const clampedStart = Math.max(0, startMs);
  if (
    Number.isFinite(clampedStart) &&
    Number.isFinite(endMs) &&
    endMs > clampedStart
  ) {
    params.set(HTV_WINDOW_MS_PARAM, `${clampedStart},${endMs}`);
  } else {
    params.delete(HTV_WINDOW_MS_PARAM);
  }
}

/**
 * Sets the hierarchical trace viewer parameters of a trace request, removing
 * them all if HTV is disabled. Otherwise sets
 * `enable_hierarchical_trace_viewer=1`, and, if there are tracks to load,
 * `htv_load` (`<pid>` or `<pid>:<tid>,<tid>...` items separated by semicolons)
 * and `htv_window_ms`.
 */
export function applyHtvParams(
  urlObj: URL,
  enabled: boolean,
  items: HtvLoadItems,
  windowMs?: readonly [number, number],
): void {
  const params = urlObj.searchParams;
  for (const key of [
    HIERARCHICAL_TRACE_VIEWER_FLAG,
    HTV_LOAD_PARAM,
    HTV_WINDOW_MS_PARAM,
  ]) {
    params.delete(key);
  }
  if (!enabled) return;
  params.set(HIERARCHICAL_TRACE_VIEWER_FLAG, '1');
  if (items.size === 0) return;
  const loadItems = Array.from(items, ([pid, tids]) =>
    tids === undefined ? `${pid}` : `${pid}:${Array.from(tids).join(',')}`,
  );
  params.set(HTV_LOAD_PARAM, loadItems.join(';'));
  if (windowMs !== undefined) {
    setHtvWindowMsParam(params, windowMs[0], windowMs[1]);
  }
}

/**
 * Parses a valid `[startMs, endMs]` range (`endMs > startMs`) from the
 * `htv_window_ms` query parameter of `urlObj`, or returns `undefined` if
 * missing or malformed.
 */
export function parseHtvWindowMs(urlObj: URL): [number, number] | undefined {
  const raw = urlObj.searchParams.get(HTV_WINDOW_MS_PARAM);
  if (!raw) return undefined;
  const parts = raw.split(',');
  if (parts.length !== 2) return undefined;
  const startRaw = parts[0].trim();
  const endRaw = parts[1].trim();
  if (!startRaw || !endRaw) return undefined;
  const start = Number(startRaw);
  const end = Number(endRaw);
  if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
    return undefined;
  }
  return [start, end];
}

function replaceHtvLoadItems(dst: HtvLoadItems, src: HtvLoadItems): void {
  dst.clear();
  for (const [pid, tids] of src) {
    dst.set(pid, tids === undefined ? undefined : new Set(tids));
  }
}

function cloneHtvLoadItems(src: HtvLoadItems): HtvLoadItems {
  const copy: HtvLoadItems = new Map();
  replaceHtvLoadItems(copy, src);
  return copy;
}

/** Snapshot of the tracks and window requested by a single HTV reload. */
export declare interface HtvReloadSnapshot {
  readonly url: string;
  readonly generation: number;
  readonly pendingVersion: number;
  readonly items: HtvLoadItems;
  readonly windowMs?: readonly [number, number];
}

/**
 * Manages the pending and committed hierarchical trace viewer track-load state
 * for the currently loaded trace, including coalescing deferred click-to-load
 * timers and generation-guarded commit/rollback.
 */
export class HtvLoadState<TOptions = unknown> {
  private sourceUrlValue?: string;
  private loadOptionsValue?: TOptions;
  private readonly items: HtvLoadItems = new Map();
  private readonly committedItems: HtvLoadItems = new Map();
  private windowMsValue?: readonly [number, number];
  private committedWindowMs?: readonly [number, number];
  private generation = 0;
  private pendingVersion = 0;
  private pendingTimerId?: ReturnType<typeof setTimeout>;

  get sourceUrl(): string | undefined {
    return this.sourceUrlValue;
  }

  get loadOptions(): TOptions | undefined {
    return this.loadOptionsValue;
  }

  get windowMs(): readonly [number, number] | undefined {
    return this.windowMsValue;
  }

  setLoadOptions(loadOptions?: TOptions): void {
    this.loadOptionsValue = loadOptions;
  }

  reset(sourceUrl?: string): void {
    if (this.pendingTimerId !== undefined) {
      clearTimeout(this.pendingTimerId);
      this.pendingTimerId = undefined;
    }
    this.generation++;
    this.pendingVersion++;
    this.sourceUrlValue = sourceUrl;
    this.loadOptionsValue = undefined;
    this.items.clear();
    this.committedItems.clear();
    this.windowMsValue = undefined;
    this.committedWindowMs = undefined;
  }

  addTrack(detail: HtvLoadTrackEventDetail): void {
    addHtvLoadItem(this.items, detail);
    this.windowMsValue = [detail.start_time_ms, detail.end_time_ms];
    this.pendingVersion++;
  }

  /**
   * Schedules a deferred reload on the next macrotask, coalescing rapid clicks
   * in the same frame and ignoring callbacks invalidated by `reset()`.
   */
  scheduleReload(
    callback: (url: string, snapshot: HtvReloadSnapshot) => void,
  ): void {
    const url = this.sourceUrlValue;
    if (url === undefined) return;
    if (this.pendingTimerId !== undefined) {
      clearTimeout(this.pendingTimerId);
    }
    const scheduledGen = this.generation;
    this.pendingTimerId = setTimeout(() => {
      this.pendingTimerId = undefined;
      if (this.isCurrent(url, scheduledGen)) {
        callback(url, {
          url,
          generation: scheduledGen,
          pendingVersion: this.pendingVersion,
          items: cloneHtvLoadItems(this.items),
          windowMs: this.windowMsValue,
        });
      }
    }, 0);
  }

  isCurrent(url: string, generation: number): boolean {
    return this.sourceUrlValue === url && this.generation === generation;
  }

  /**
   * Commits the reload's snapshotted tracks and window if `snapshot` still
   * belongs to the current session, returning the committed window (if any).
   */
  commit(snapshot: HtvReloadSnapshot): readonly [number, number] | undefined {
    if (!this.isCurrent(snapshot.url, snapshot.generation)) return undefined;
    replaceHtvLoadItems(this.committedItems, snapshot.items);
    this.committedWindowMs = snapshot.windowMs;
    return this.committedWindowMs;
  }

  /**
   * Restores pending tracks and window from the last committed state when
   * `snapshot` is still the latest pending reload for the current session.
   */
  rollback(snapshot: HtvReloadSnapshot): void {
    if (
      !this.isCurrent(snapshot.url, snapshot.generation) ||
      this.pendingVersion !== snapshot.pendingVersion
    ) {
      return;
    }
    replaceHtvLoadItems(this.items, this.committedItems);
    this.windowMsValue = this.committedWindowMs;
  }

  applyTo(urlObj: URL, enabled: boolean): void {
    applyHtvParams(urlObj, enabled, this.items, this.windowMsValue);
  }
}

/**
 * Coordinates the `keepOldView` reload lifecycle: keeps the prior dataset
 * shown until `beforeIngest` runs, and invokes `onFailure` at most once when
 * the reload fails to settle cleanly.
 */
export class KeepOldViewReload {
  private didReset = false;
  private succeeded = false;
  private failureHandled = false;

  constructor(
    private readonly keepOldView: boolean,
    private readonly reset: () => void,
    private readonly onSuccess?: () => void,
    private readonly onFailure?: () => void,
  ) {}

  isOldViewStillShown(): boolean {
    return this.keepOldView && !this.didReset;
  }

  beforeIngest(): void {
    this.didReset = true;
    this.reset();
  }

  succeed(): void {
    this.succeeded = true;
    this.onSuccess?.();
  }

  // Invoked before dispatching terminal `ERROR`/`IDLE` status (so synchronous
  // status listeners observe rolled-back HTV state) and again from `finally`
  // as a safety net if an unexpected throw bypasses terminal status dispatch.
  failIfIncomplete(): void {
    if (!this.keepOldView || this.succeeded || this.failureHandled) return;
    this.failureHandled = true;
    this.onFailure?.();
  }
}
