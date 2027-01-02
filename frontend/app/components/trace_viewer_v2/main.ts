
import {getDefaultFeatureFlag} from './feature_flags';
import {
  HIERARCHICAL_TRACE_VIEWER_FLAG,
  HTV_LOAD_PARAM,
  HTV_LOAD_TRACK_EVENT_NAME,
  HTV_WINDOW_MS_PARAM,
  HtvLoadState,
  KeepOldViewReload,
  isHtvLoadTrackEvent,
  parseHtvWindowMs,
  setHtvWindowMsParam,
} from './htv_load_state';
import {
  getFetchErrorMessage,
  isAbortError,
  isClientOpfsBypassRequested,
  loadCompressedTraceDataInternal,
  shouldBypassOpfsCache,
  streamCompressedTraceFrames,
  type TraceDataFetcher,
  type TraceStreamWorkerFactory,
} from './trace_stream_worker';

export type {TraceDataFetcher, TraceStreamWorkerFactory};

/**
 * The over-fetching factor for trace events.
 *
 * We request ZOOM_RATIO times more events (resolution bins) than the current
 * viewport width requires. This ensures that we have enough data to allow the
 * user to zoom in up to this factor without losing detail (i.e., having to
 * re-fetch data because the resolution became too coarse).
 */
export const ZOOM_RATIO = 8;

/**
 * The over-fetching factor for the initial fetch.
 *
 * We request FETCH_RATIO times more data than the current viewport width
 * requires for the initial fetch.
 */
export const FETCH_RATIO = 3.0;

/**
 * The minimum duration of a fetch request in milliseconds (= 1 microsecond).
 *
 * The initial fetch for a URL time range must cover the same window that the
 * WASM timeline records as fetched; otherwise the timeline assumes it already
 * has data that was never requested and does not fetch it on pan or zoom.
 */
export const MIN_FETCH_DURATION_MS = 0.001;

/**
 * The width of the left-side label column in the trace viewer in pixels.
 *
 * This corresponds to the `label_width_` in `timeline.h`.
 */
export const HEADING_WIDTH = 250;

/**
 * Minimum event width in logical pixels used for calculating resolution.
 *
 * Events smaller than this threshold are generally not visible and difficult to
 * interact with. The backend uses this to downsample events to improve
 * loading performance.
 */
export const MIN_EVENT_WIDTH = 2;

/**
 * URL parameters corresponding to `TraceOptions`.
 *
 * See third_party/xprof/convert/trace_viewer/trace_options.h
 */
export const TRACE_OPTIONS = {
  SELECTED_GROUP_IDS: 'selected_group_ids',
  MPMD_PIPELINE_VIEW_PARAM: 'mpmd_pipeline_view',
} as const;

/**
 * URL parameters corresponding to `TraceViewOption`.
 *
 * See third_party/xprof/convert/xplane_to_tools_data.cc
 */
export const TRACE_VIEW_OPTION = {
  RESOLUTION: 'resolution',
  START_TIME_MS: 'start_time_ms',
  END_TIME_MS: 'end_time_ms',
} as const;

/**
 * URL parameters for initial view start.
 *
 * This is used to set the initial view when the trace viewer is first loaded.
 */
export const VIEW_START = 'view_start';

/**
 * URL parameters for initial view end.
 *
 * This is used to set the initial view when the trace viewer is first loaded.
 */
export const VIEW_END = 'view_end';

/**
 * URL parameter for enabling end-to-end fast trace streaming mode.
 */
export const ENABLE_FAST_MODE_KEY = 'enable_fast_mode';

const USE_XCHUNK_PARAM = 'use_xchunk';
const STREAM_PARAM = 'stream';
const NON_NEGATIVE_DECIMAL_RE = /^\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

/**
 * The name of the loading status update custom event, dispatched from WASM in
 * Trace Viewer v2.
 */
export const LOADING_STATUS_UPDATE_EVENT_NAME = 'loadingstatusupdate';

/**
 * Event dispatched when details (like full_dma) are returned by the backend.
 */
export const DETAILS_RECEIVED_EVENT_NAME = 'details_received';

/** Ordered list of trace detail options for display in menus. */
export const TRACE_DETAIL_OPTIONS = [
  {key: 'full_dma', label: 'Full DMA', defaultValue: false},
  {key: 'overlay', label: 'Overlay', defaultValue: false},
  {
    key: 'show_hlo_cost_model',
    label: 'Show HLO Cost Model',
    defaultValue: false,
  },
  {key: 'derived_timeline', label: 'Derived Timeline', defaultValue: true},
  {key: 'raw_gpu_streams', label: 'Raw GPU Streams', defaultValue: true},
  {
    key: 'mpmd_single_device_per_stage',
    label: 'MPMD Single Device Per Stage',
    defaultValue: false,
  },
] as const;

/** Supported trace detail key type. */
export type TraceDetailKey = (typeof TRACE_DETAIL_OPTIONS)[number]['key'];

const TRACE_DETAIL_DEFAULT_VALUES: ReadonlyMap<TraceDetailKey, boolean> =
  new Map(
    TRACE_DETAIL_OPTIONS.map((option) => [option.key, option.defaultValue]),
  );

/** Returns the backend default boolean value for a supported trace detail. */
export function getTraceDetailDefaultValue(key: TraceDetailKey): boolean {
  return TRACE_DETAIL_DEFAULT_VALUES.get(key) ?? false;
}

const SUPPORTED_TRACE_DETAIL_KEY_SET: ReadonlySet<string> = new Set<string>(
  TRACE_DETAIL_OPTIONS.map((option) => option.key),
);

function isTraceDetailKey(key: string): key is TraceDetailKey {
  return SUPPORTED_TRACE_DETAIL_KEY_SET.has(key);
}

/** Represents trace details toggles. */
export type TraceDetails = Map<TraceDetailKey, boolean>;

function addSupportedDetail(
  details: TraceDetails,
  key: unknown,
  value: unknown,
): void {
  if (
    typeof key === 'string' &&
    isTraceDetailKey(key) &&
    typeof value === 'boolean'
  ) {
    details.set(key, value);
  }
}

/** Filters a trace details map to only supported trace detail keys. */
export function filterSupportedDetails(
  details: ReadonlyMap<unknown, unknown>,
): TraceDetails {
  const filtered: TraceDetails = new Map();
  for (const [key, value] of details.entries()) {
    addSupportedDetail(filtered, key, value);
  }
  return filtered;
}

/** Detail of the event dispatched when trace details are received. */
export declare interface DetailsReceivedEventDetail {
  details: TraceDetails;
}

/** Type guard for DetailsReceivedEvent. */
export function isDetailsReceivedEvent(
  event: Event,
): event is CustomEvent<DetailsReceivedEventDetail> {
  return (
    event instanceof CustomEvent &&
    !!event.detail &&
    event.detail.details instanceof Map
  );
}

/**
 * The name of the request data custom event, dispatched from the UI when the
 * user requests new data (e.g. by zooming or panning).
 */
export const FETCH_DATA_EVENT_NAME = 'fetch_data';

/**
 * The name of the cancel-fetch custom event, dispatched from WASM when
 * restoring the cached full overview supersedes an in-flight zoom/pan refetch.
 */
export const CANCEL_FETCH_DATA_EVENT_NAME = 'cancel_fetch_data';

/**
 * The name of the search event, dispatched from WASM when a search is
 * requested.
 */
export const SEARCH_EVENTS_EVENT_NAME = 'search_events';

/**
 * The name of the selected event dependencies custom event, dispatched from
 * WASM in Trace Viewer v2 after resolving HLO dependencies on the timeline.
 */
export const SELECTED_EVENT_DEPENDENCIES_EVENT_NAME =
  'selected_event_dependencies';

/**
 * The detail of a 'selected_event_dependencies' custom event, emitted by C++
 * `Timeline::EmitSelectedEventDependencies`.
 */
export declare interface SelectedEventDependenciesDetail {
  eventIndex: number;
  operandNames: string[];
  consumerNames: string[];
}

/** Type guard for the 'selected_event_dependencies' custom event. */
export function isSelectedEventDependenciesEvent(
  event: Event,
): event is CustomEvent<SelectedEventDependenciesDetail> {
  if (!(event instanceof CustomEvent)) return false;
  const detail = event.detail as
    | Partial<SelectedEventDependenciesDetail>
    | null
    | undefined;
  return (
    typeof detail === 'object' &&
    detail !== null &&
    typeof detail.eventIndex === 'number' &&
    Array.isArray(detail.operandNames) &&
    Array.isArray(detail.consumerNames)
  );
}

/**
 * The loading status of the trace viewer, used to update the loading status
 * indicator in the UI.
 */
export enum TraceViewerV2LoadingStatus {
  IDLE = 'Idle',
  INITIALIZING = 'Initializing',
  LOADING_DATA = 'Loading data',
  PROCESSING_DATA = 'Processing data',
  STREAMING_DATA = 'Loading more data…',
  ERROR = 'Error',
}

/**
 * Detail of the `loadingstatusupdate` custom event.
 *
 * When `status` is `ERROR`, `message` carries the failure details shown in the
 * error state. When `status` is `STREAMING_DATA`, `message` provides optional
 * custom toolbar status text overriding the enum's default label.
 */
export declare interface LoadingStatusUpdateEventDetail {
  status: TraceViewerV2LoadingStatus;
  message?: string;
}

/** Type guard for the `loadingstatusupdate` custom event. */
export function isLoadingStatusUpdateEvent(
  event: Event,
): event is CustomEvent<LoadingStatusUpdateEventDetail> {
  if (!(event instanceof CustomEvent)) return false;
  const detail: unknown = event.detail;
  if (typeof detail !== 'object' || detail === null) return false;
  if (!('status' in detail)) return false;
  const status: unknown = detail.status;
  const message: unknown = 'message' in detail ? detail.message : undefined;
  return (
    Object.values(TraceViewerV2LoadingStatus).some(
      (validStatus) => validStatus === status,
    ) &&
    (message === undefined || typeof message === 'string')
  );
}

function dispatchLoadingStatus(
  status: TraceViewerV2LoadingStatus,
  options?: Omit<LoadingStatusUpdateEventDetail, 'status'>,
): void {
  window.dispatchEvent(
    new CustomEvent<LoadingStatusUpdateEventDetail>(
      LOADING_STATUS_UPDATE_EVENT_NAME,
      {
        detail: {
          status,
          ...options,
        },
      },
    ),
  );
}

/**
 * Dispatches a loading status event and returns whether the load is still
 * active afterward, since synchronous status listeners may cancel or reset it.
 */
function dispatchStatusAndCheckActive(
  status: TraceViewerV2LoadingStatus,
  isAbortRequested: () => boolean,
): boolean {
  if (isAbortRequested()) {
    return false;
  }
  dispatchLoadingStatus(status);
  return !isAbortRequested();
}

declare function loadWasmTraceViewerModule(
  options?: object,
): Promise<TraceViewerV2Module>;

/**
 * Whether `RevealEventByIdentity` found the event: exactly one loaded event
 * matched, none did, or several did and none of them could be preferred.
 */
export type EventLookupStatus = 'found' | 'not_found' | 'ambiguous';

/**
 * A time range that `SetTemporaryHighlight` highlights on the timeline, or a
 * timestamp if `endUs` equals `startUs`. Times are in microseconds.
 *
 * WASM reads the properties of a target by name, so the targets are `declare
 * interface`s to keep their property names from being renamed by the compiler.
 */
export declare interface TemporaryHighlightTimeRange {
  kind: 'time_range';
  startUs: number;
  endUs: number;
}

/**
 * An event that `SetTemporaryHighlight` highlights on the timeline. Its name,
 * start and duration identify it, because its index changes when trace data
 * is reloaded. `pid` and `trackName` tell it apart from an event with the
 * same name and time on another track; without them, any track matches.
 */
export declare interface TemporaryHighlightEvent {
  kind: 'event';
  name: string;
  startUs: number;
  durationUs: number;
  pid?: number;
  trackName?: string;
}

/**
 * A sample of the counter track `name` that `SetTemporaryHighlight` highlights
 * on the timeline.
 */
export declare interface TemporaryHighlightCounter {
  kind: 'counter';
  name: string;
  timeUs: number;
  pid?: number;
}

/** What `SetTemporaryHighlight` highlights on the timeline. */
export type TemporaryHighlightTarget =
  | TemporaryHighlightTimeRange
  | TemporaryHighlightEvent
  | TemporaryHighlightCounter;

declare global {
  interface Window {
    wasmMemoryBytes: number;
    getFeatureFlag?: (name: string) => boolean;
  }
}

  export declare interface TraceViewerV2Module extends EmscriptenModule {
  HEAPU8: Uint8Array;
  _malloc(size: number): number;
  _free(ptr: number): void;
  getFeatureFlag?(name: string): boolean;
  SetPalette(paletteName: string): void;
  SetPanningSpeed?(speed: number): void;
  SetZoomSpeed?(speed: number): void;
  SetMouseWheelZoomSpeed?(speed: number): void;
  SetSmoothNavigationEnabled?(enabled: boolean): void;
  SetNavigationAccelerationEnabled?(enabled: boolean): void;
  /**
   * Enables/disables `fetch_data` requests for time-range refetching. Turn off
   * when the backend always returns the full dataset.
   */
  SetIncrementalFetchEnabled?(enabled: boolean): void;
  /**
   * Clears only C++ per-dataset state (data, viewport, selection, search, track
   * metadata) without cancelling JS loader state. Internal WASM binding; call
   * `resetDataset()` instead.
   */
  ResetDataset?(): void;
  /**
   * Like `ResetDataset`, but preserves transient track pin/unpin/hide and role
   * section expanded states for in-session HTV click-to-load reloads (still
   * resetting selection, search, bookmarks, view history, and scroll).
   */
  ResetDatasetPreservingTrackState?(): void;
  SetCustomTraceColors?(colors: number[]): void;
  RequestRedraw?(): void;
  SetPlaybackState?(
    isPlaying: boolean,
    currentTime: number,
    playSpeed: number,
  ): void;
  GetPresetPalettes?(): Array<{
    name: string;
    previewColors: string[];
    backgroundColor?: string;
  }>;
  /**
   * Shows or hides the built-in tooltip of hovered events. On by default;
   * hosts that render their own tooltip from the `eventhovered` event turn it
   * off. Hover highlighting, hover events and selection are unaffected.
   */
  SetEventTooltipEnabled?(enabled: boolean): void;
  /**
   * Whether selecting an event also draws a temporary time range curtain
   * spanning it. Off by default; the Kernel Viewer turns it on.
   */
  SetSelectedEventTimeRangeEnabled?(enabled: boolean): void;
  /** Enables or disables reordering tracks by their drag handle. */
  SetTrackReorderingEnabled?(enabled: boolean): void;
  /** Enables or disables process-level track management headers and buttons. */
  SetTrackManagementEnabled?(enabled: boolean): void;
  /** Enables or disables adding and rendering timeline bookmarks. */
  SetBookmarksEnabled?(enabled: boolean): void;
  /** Enables or disables clicking canvas pills to edit annotation labels. */
  SetAnnotationLabelEditingEnabled?(enabled: boolean): void;
  /** Enables or disables timeline overview minimap updates. */
  SetMinimapEnabled?(enabled: boolean): void;
  /**
   * Notifies the timeline whether the user is actively dragging the minimap
   * lens or resize handles, suppressing intermediate refetch requests.
   */
  SetMinimapDragging?(dragging: boolean): void;
  /**
   * Sets the `localStorage` key used for saving and restoring the track order
   * (`xprof_trace_viewer_track_order` by default), and immediately restores
   * the order saved under the new key.
   */
  SetTrackOrderStorageKey?(key: string): void;
  /**
   * Expands every process track by default instead of only the first process.
   * Off by default; the Kernel Viewer turns it on so `Memory` and `Utilization`
   * start expanded alongside the schedule.
   */
  SetExpandAllProcessesByDefault?(enabled: boolean): void;
  /**
   * Configures thread-level tracks that start collapsed to a single line when
   * they span multiple levels. Empty by default.
   */
  SetDefaultCollapsedTracks?(trackNames: readonly string[]): void;
  /**
   * Keeps the tracks set by `SetDefaultCollapsedTracks` expanded by default
   * while they span at most `levels` levels. 1 by default, so every
   * multi-level one starts collapsed.
   */
  SetDefaultCollapsedTrackMaxExpandedLevels?(levels: number): void;
  // Sets the visible time range of the timeline. Both arguments are in
  // microseconds. Registered as a module-level Emscripten function (see
  // `SetVisibleRange` in application.cc). Used by the Live Trace Viewer to
  // auto-follow the newest sliding window as streaming data arrives.
  setVisibleRange(startUs: number, endUs: number): void;
  /**
   * Passes the HLO operand and consumer names of the selected event, so that
   * the timeline resolves them, emits `selected_event_dependencies` with the
   * navigable neighbors, and draws HLO dependency arrows (behind the
   * `enable_hlo_dependency_arrows` feature flag). Registered as a module-level
   * Emscripten function (see `SetSelectedEventDependencies` in
   * application.cc). Call once the names of the selected op are known.
   */
  SetSelectedEventDependencies?(
    operandNames: string[],
    consumerNames: string[],
  ): void;
  /**
   * Resolves `opName` as an HLO operand (`isOperand = true`) or consumer
   * (`isOperand = false`) of the selected event and focuses the timeline on
   * it. Registered as a module-level Emscripten function (see
   * `SelectAdjacentEvent` in application.cc).
   */
  SelectAdjacentEvent?(opName: string, isOperand: boolean): void;
  /**
   * Selects the loaded event with this name, start and duration and brings it
   * into view without changing the zoom level. A negative `pid` and an empty
   * `trackName` match any process and any track. Selects nothing if no event
   * or several events match, and shows no notification then, so the caller is
   * to tell the user. Registered as a module-level Emscripten function (see
   * `RevealEventByIdentity` in application.cc).
   */
  RevealEventByIdentity?(
    name: string,
    startUs: number,
    durationUs: number,
    pid: number,
    trackName: string,
  ): EventLookupStatus;
  /**
   * Highlights `targets` on the timeline until they are replaced or cleared,
   * for example while a related item is hovered: a translucent column marks
   * the time of each target, and a ring the event of an event target if
   * exactly one loaded event matches it. This only draws. It does not select,
   * scroll, zoom or pan, so a target that is out of view stays out of view.
   * Registered as a module-level Emscripten function, like the three below
   * (see `SetTemporaryHighlight` in application.cc).
   */
  SetTemporaryHighlight?(targets: readonly TemporaryHighlightTarget[]): void;
  /**
   * Highlights the event that `SelectAdjacentEvent(opName, isOperand)` would
   * focus the timeline on. Returns whether there is one, and clears the
   * highlight if not.
   */
  SetTemporaryHighlightAdjacentEvent?(
    opName: string,
    isOperand: boolean,
  ): boolean;
  /**
   * Highlights the selected event. Returns whether there is one, and clears
   * the highlight if not.
   */
  SetTemporaryHighlightSelectedEvent?(): boolean;
  /** Removes the highlight that the three functions above set. */
  ClearTemporaryHighlight?(): void;
  /**
   * Enables or disables semantic op-category coloring on `XLA Ops` tracks.
   */
  SetOpCategoryColoringEnabled?(enabled: boolean): void;
  /**
   * Sets the op-name to semantic category ID (`0..4`) mapping used on
   * `XLA Ops` tracks when op-category coloring is enabled.
   */
  SetOpNameCategories?(
    opNames: readonly string[],
    categoryIds: readonly number[],
  ): void;
  /**
   * Returns the five `#rrggbb` base hex colors (`Compute`, `Collectives`,
   * `Data movement`, `Waiting`, `Other`) for the active Light or Dark palette.
   */
  GetOpCategoryLegendColors?(): string[];
  canvas: HTMLCanvasElement;
  callMain(args: string[]): void;
  preinitializedWebGPUDevice: GPUDevice | null;
  processTraceEvents(
    data: TraceData,
    timeRangeFromUrl?: [number, number],
  ): void;
  /**
   * Passes compressed protobuf trace events from a memory buffer in the WASM heap.
   * @param dataPtr A pointer to the memory address in the WASM heap where
   *     the compressed trace data is stored.
   * @param dataSize The size of the compressed trace data in bytes.
   * @param timeRangeFromUrl Optional initial visible time range [start, end]
   *     in milliseconds.
   */
  processCompressedTraceEvents(
    dataPtr: number,
    dataSize: number,
    timeRangeFromUrl?: [number, number],
  ): void;
  beginIncrementalTraceEvents?(timeRangeFromUrl?: [number, number]): void;
  beginPartialIncrementalTraceEvents?(
    timeRangeFromUrl?: [number, number],
  ): void;
  hasCachedTraceEventsIncremental?(): boolean;
  hasFlushedIncrementalTraceEvents?(): boolean;
  shouldEnqueueCompressedFrameIncremental?(): boolean;
  appendCompressedTraceEventsIncremental?(
    dataPtr: number,
    dataSize: number,
  ): void;
  stepIncrementalTraceEvents?(maxEventsPerStep: number): boolean;
  finishIncrementalTraceEvents?(): boolean | void;
  cancelIncrementalTraceEvents?(): void;
  failIncrementalTraceEvents?(): void;
  resetIncrementalTraceEvents?(): void;
  restoreFullTraceOverviewIfAvailable?(): boolean;
  /**
   * Passes Perfetto trace events from a memory buffer in the WASM heap.
   * @param dataPtr A pointer to the memory address in the WASM heap where
   *     the Perfetto trace data is stored.
   * @param dataSize The size of the Perfetto trace data in bytes.
   * @param timeRangeFromUrl Optional initial visible time range [start, end]
   *     in milliseconds.
   * @param normalizeTimestamps If true, timestamps will be normalized to
   *     start from 0 if they seem to be absolute.
   */
  processPerfettoTraceEvents(
    dataPtr: number,
    dataSize: number,
    timeRangeFromUrl: [number, number] | undefined,
    normalizeTimestamps: boolean,
  ): void;
  getAllFlowCategories(): Array<{id: number; name: string}>;
  setCompressedSearchResultsInWasm(data: Uint8Array): void;
  setSearchResultsInWasm(data: TraceData): void;
  /**
   * Loads and shows the trace at a URL. A call with the URL that is already
   * loading returns that load, and a call with another URL replaces it.
   */
  loadTraceData?(url: string, options?: LoadTraceDataOptions): Promise<void>;
  loadSearchResults?(url: string): Promise<void>;
  /**
   * Aborts in-flight trace loads, refetches, and search result requests,
   * cancels active local file uploads and incremental streaming, clears cached
   * loader state, resets C++ WASM state, and dispatches
   * `TraceViewerV2LoadingStatus.IDLE`. No-op after `shutdownTraceViewerV2()` or
   * once a subsequent `traceViewerV2Main()` supersedes this module.
   */
  resetDataset?(): void;
  /**
   * Returns lightweight non-event metadata captured from the active JSON or
   * uploaded trace, or `null` when unavailable (for example, protobuf loads).
   */
  getTraceMetadata?(): JsonTraceMetadata | null;
  StringVector: {
    size(): number;
    get(index: number): string;
    toArray(): string[];
  };
  IntVector: {size(): number; get(index: number): number};
  application: {
    instance(): {
      shutdown(): void;
      dataProvider(): {
        getFlowCategories(): TraceViewerV2Module['IntVector'];
        getProcessMappings(): Record<number, string>;
        getProcessNames(): Record<number, string>;
      };
      getCurrentSearchResultIndex(): number;
      getSearchResultsCount(): number;
      navigateToNextSearchResult(): void;
      navigateToPrevSearchResult(): void;
      /** Reveals the flow-connected event in the timeline by its index. */
      revealEvent?(eventIndex: number): void;
      revealEvent?(
        eventIndex: number,
        name: string,
        startUs: number,
        durationUs: number,
      ): void;
      resize(dpr: number, width: number, height: number): void;
      /**
       * Re-applies the track order saved in `localStorage`, which all sessions
       * share, so that a newly loaded trace uses the latest layout.
       */
      restoreSavedTrackOrder?(): void;
      setSearchQuery(query: string): void;
      selectEvent(eventIndex: number): void;
      setMouseMode(mode: number): void;
      setVisibleRange?(startUs: number, endUs: number): void;
      /**
       * Records that the loaded data is that of a request for the time range
       * [`startUs`, `endUs`] of the trace. A bound that the request does not
       * have is infinite.
       */
      setLoadedRequestRange?(startUs: number, endUs: number): void;
      setUserVisibleRange?(startUs: number, endUs: number): void;
      getDataTimeRange?(): [number, number] | undefined;
      setVisibleFlowCategory(categoryId: number): void;
      setVisibleFlowCategories(categoryIds: number[]): void;
      scheduleForcedRedraw(): void;
      zoomIn(): void;
      zoomOut(): void;
      /** Animates the visible range to the full time range of the trace. */
      resetView?(): void;
      /** Zooms to the selected event. Does nothing if none is selected. */
      zoomToSelection?(): void;
      /**
       * Shows the view that the user visited before the current one. Does
       * nothing if there is none.
       */
      goToPreviousView?(): void;
      /**
       * Shows the view that the user visited after the current one, which is
       * the view that `goToPreviousView()` left. Does nothing if there is none.
       */
      goToNextView?(): void;
      /**
       * Enables or disables recording and navigating view history. Live
       * streaming hosts disable it so rolling auto-follow windows do not fill
       * the history stack.
       */
      setViewHistoryEnabled?(enabled: boolean): void;
      /**
       * Smoothly navigates to `[startUs, endUs]` without extra padding and
       * emits a viewport-changed event so host URL state stays in sync.
       */
      showTimeRange?(startUs: number, endUs: number): void;
      /** Returns the current target visible timeline range in microseconds. */
      getVisibleRange?(): {startUs: number; endUs: number} | undefined;
      /** Smoothly frames a time range (or centers a point timestamp when start == end). */
      focusTimeRange?(startUs: number, endUs: number): void;
      /**
       * Restores a saved selected time range without recording undo or emitting
       * change events. Clears existing undo/redo history when a range is added.
       */
      restoreSelectedTimeRange?(startUs: number, endUs: number): boolean;
      /**
       * Removes all selected time ranges matching [startUs, endUs] within
       * tolerance (1e-6 us) without emitting change events. Clears existing
       * undo/redo history when any range is removed.
       */
      removeSelectedTimeRange?(startUs: number, endUs: number): boolean;
      /** Restores a saved bookmark without emitting change events. */
      restoreBookmark?(timeUs: number): boolean;
      /**
       * Removes all bookmarks matching `timeUs` within tolerance (1e-6 us)
       * without emitting change events.
       */
      removeBookmark?(timeUs: number): boolean;
      /** Replaces all selected time ranges silently using flat [start, end, ...] pairs. */
      setSelectedTimeRanges?(flatBounds: readonly number[]): void;
      /** Replaces all bookmarks silently without emitting change events. */
      setBookmarks?(times: readonly number[]): void;
      /** Enables or disables native canvas Ctrl/Cmd+Z and Redo interception. */
      setCanvasUndoRedoEnabled?(enabled: boolean): void;
      /** Cancels an in-progress time-range edge resize, returning true if reverted. */
      cancelActiveTimeRangeResize?(): boolean;
      /** Sets optional user note labels displayed on selected time range pills. */
      setSelectedTimeRangeLabels?(
        flatBounds: readonly number[],
        labels: readonly string[],
      ): void;
      /** Sets optional user note labels displayed on bookmark pills. */
      setBookmarkLabels?(
        times: readonly number[],
        labels: readonly string[],
      ): void;
      /**
       * Reveals and selects the nearest counter sample on the matching track.
       * Pass a negative integer `pid` (e.g. `-1`) to match any process;
       * non-finite or fractional `pid` values return `false`. Returns `true`
       * when either selected immediately or deferred during incremental loading.
       */
      revealCounterSample?(name: string, timeUs: number, pid: number): boolean;
    };
  };
}

/**
 * Options for `TraceViewerV2Module.loadTraceData`.
 */
export interface LoadTraceDataOptions {
  /**
   * Downloads the trace in place of `fetch`, for example to serve it from a
   * cache. Receives the URL that the viewer would fetch, including the
   * parameters that the viewer adds. To report an error, rejects or resolves
   * with a failed response; to cancel the load without reporting an error,
   * rejects with an `AbortError` `DOMException`, like an aborted `fetch`.
   * Applies to this load only: time-range refetches and search results still
   * use `fetch`. A call with a URL that is already loading joins that load and
   * ignores its options.
   */
  fetchData?: TraceDataFetcher;
  /**
   * Optional factory used to construct the dedicated trace-streaming Web
   * Worker (for example, to inject an isolated worker test harness). Defaults
   * to creating a standard browser `Worker` from the inline worker Blob URL.
   */
  createStreamWorker?: TraceStreamWorkerFactory;
}

/** Explicit non-zero `start_time_ms` / `end_time_ms` bounds from a URL. */
interface ExplicitTimeFilter {
  readonly startMs?: number;
  readonly endMs?: number;
}

/** Classification of `start_time_ms` / `end_time_ms` query parameters. */
type ParsedTimeFilter = 'none' | 'invalid' | 'open' | ExplicitTimeFilter;

/** Parsed URL and Fast Mode options derived from a `loadTraceData` URL. */
interface ParsedTraceLoadRequest {
  readonly urlObj: URL;
  readonly explicitResolution: number | undefined;
  readonly fastMode: boolean;
  readonly isPb: boolean;
  readonly hasTimeParam: boolean;
  readonly activeTimeFilter: ExplicitTimeFilter | undefined;
  readonly canUseFastFullSession: boolean;
}

/** Result of parsing a `loadTraceData` URL string. */
interface ParseTraceLoadRequestResult {
  readonly request?: ParsedTraceLoadRequest;
  readonly error?: unknown;
}

/**
 * State retained when cancelling in-flight requests while reusing the cached
 * full-session trace for a client-side time-filter update.
 */
interface PreservedCachedTraceState {
  readonly url: string;
  readonly hasTimeFilter: boolean;
}

/**
 * Lightweight non-event metadata extracted from a loaded JSON or uploaded
 * trace without retaining the raw trace payload or event arrays.
 */
export interface JsonTraceMetadata {
  readonly displayTimeUnit?: string;
  readonly metadata?: Readonly<Record<string, unknown>>;
  readonly tasks?: ReadonlyArray<Readonly<Record<string, unknown>>>;
  readonly fullTimespan?: readonly [number, number];
  readonly returnedEventsSize?: number;
  readonly filteredByVisibility?: boolean;
  readonly useNewBackend?: boolean;
  readonly mpmdPipelineView?: boolean;
  readonly snapshotBaselineNs?: number;
  readonly uploadedFileName?: string;
  readonly uploadedFileSizeBytes?: number;
  readonly uploadedFormat?: 'json' | 'perfetto';
}

const MAX_TRACE_METADATA_DEPTH = 3;
const MAX_TRACE_METADATA_ENTRIES = 64;
const MAX_TRACE_METADATA_NODES = 256;
const MAX_TRACE_METADATA_STRING_LENGTH = 4096;
const MAX_TRACE_METADATA_TOTAL_CHARS = 32 * 1024;

interface TraceMetadataBudget {
  nodesRemaining: number;
  charsRemaining: number;
}

function takeBoundedString(
  value: unknown,
  budget: TraceMetadataBudget,
): string | undefined {
  if (typeof value !== 'string') return undefined;
  if (
    value.length > MAX_TRACE_METADATA_STRING_LENGTH ||
    value.length > budget.charsRemaining
  ) {
    return undefined;
  }
  budget.charsRemaining -= value.length;
  return value;
}

function cloneBoundedJsonValue(
  value: unknown,
  depth: number,
  budget: TraceMetadataBudget,
): unknown {
  if (budget.nodesRemaining <= 0) return undefined;
  budget.nodesRemaining -= 1;
  if (value === null || typeof value === 'boolean') {
    return value;
  }
  if (typeof value === 'string') {
    return takeBoundedString(value, budget);
  }
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : undefined;
  }
  if (depth <= 0 || typeof value !== 'object') return undefined;
  if (Array.isArray(value)) {
    const out: unknown[] = [];
    const limit = Math.min(value.length, MAX_TRACE_METADATA_ENTRIES);
    for (let i = 0; i < limit && budget.nodesRemaining > 0; ++i) {
      const item = cloneBoundedJsonValue(value[i], depth - 1, budget);
      if (item !== undefined) out.push(item);
    }
    return value.length > 0 && out.length === 0 ? undefined : out;
  }
  return cloneBoundedRecord(value, depth, budget);
}

function cloneBoundedRecord(
  value: unknown,
  depth: number,
  budget: TraceMetadataBudget,
): Record<string, unknown> | undefined {
  if (
    value === null ||
    typeof value !== 'object' ||
    Array.isArray(value) ||
    budget.nodesRemaining <= 0
  ) {
    return undefined;
  }
  const record = value as Record<string, unknown>;
  const out: Record<string, unknown> = {};
  let inspected = 0;
  let count = 0;
  for (const key in record) {
    if (!Object.prototype.hasOwnProperty.call(record, key)) continue;
    if (inspected >= MAX_TRACE_METADATA_ENTRIES || budget.nodesRemaining <= 0) {
      break;
    }
    inspected += 1;
    if (
      key.length > MAX_TRACE_METADATA_STRING_LENGTH ||
      key.length > budget.charsRemaining
    ) {
      continue;
    }
    budget.charsRemaining -= key.length;
    const item = cloneBoundedJsonValue(record[key], depth - 1, budget);
    if (item !== undefined) {
      out[key] = item;
      count += 1;
    } else {
      budget.charsRemaining += key.length;
    }
  }
  return count > 0 ? out : undefined;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

/**
 * Extracts bounded non-event metadata from a parsed JSON trace object without
 * referencing `traceEvents`, `stackFrames`, or `details`.
 */
export function extractJsonTraceMetadata(
  jsonData: TraceData,
): JsonTraceMetadata | null {
  const budget: TraceMetadataBudget = {
    nodesRemaining: MAX_TRACE_METADATA_NODES,
    charsRemaining: MAX_TRACE_METADATA_TOTAL_CHARS,
  };
  const rawDisplayTimeUnit = jsonData['displayTimeUnit'];
  let displayTimeUnit: string | undefined;
  if (
    typeof rawDisplayTimeUnit === 'string' &&
    rawDisplayTimeUnit.length > 0 &&
    budget.nodesRemaining > 0
  ) {
    const taken = takeBoundedString(rawDisplayTimeUnit, budget);
    if (taken !== undefined) {
      budget.nodesRemaining -= 1;
      displayTimeUnit = taken;
    }
  }
  const metadata = cloneBoundedRecord(
    jsonData['metadata'],
    MAX_TRACE_METADATA_DEPTH,
    budget,
  );
  const rawTasks = jsonData['tasks'];
  const tasks: Array<Record<string, unknown>> = [];
  if (Array.isArray(rawTasks)) {
    const limit = Math.min(rawTasks.length, MAX_TRACE_METADATA_ENTRIES);
    for (let i = 0; i < limit && budget.nodesRemaining > 0; ++i) {
      const task = cloneBoundedRecord(
        rawTasks[i],
        MAX_TRACE_METADATA_DEPTH - 1,
        budget,
      );
      if (task !== undefined) {
        tasks.push(task);
      }
    }
  }
  const rawSpan = jsonData['fullTimespan'];
  const fullTimespan: readonly [number, number] | undefined =
    Array.isArray(rawSpan) &&
    rawSpan.length === 2 &&
    isFiniteNumber(rawSpan[0]) &&
    isFiniteNumber(rawSpan[1])
      ? [rawSpan[0], rawSpan[1]]
      : undefined;
  const returnedEventsSize = jsonData['returnedEventsSize'];
  const filteredByVisibility = jsonData['filteredByVisibility'];
  const useNewBackend = jsonData['useNewBackend'];
  const mpmdPipelineView = jsonData['mpmdPipelineView'];
  const snapshotBaselineNs = jsonData['snapshot_baseline_ns'];

  const result: JsonTraceMetadata = {
    ...(displayTimeUnit ? {displayTimeUnit} : {}),
    ...(metadata ? {metadata} : {}),
    ...(tasks.length > 0 ? {tasks} : {}),
    ...(fullTimespan ? {fullTimespan} : {}),
    ...(isFiniteNumber(returnedEventsSize) ? {returnedEventsSize} : {}),
    ...(typeof filteredByVisibility === 'boolean'
      ? {filteredByVisibility}
      : {}),
    ...(typeof useNewBackend === 'boolean' ? {useNewBackend} : {}),
    ...(typeof mpmdPipelineView === 'boolean' ? {mpmdPipelineView} : {}),
    ...(isFiniteNumber(snapshotBaselineNs) ? {snapshotBaselineNs} : {}),
  };
  return Object.keys(result).length > 0 ? result : null;
}

/**
 * Interface for the trace data loaded by the trace viewer.
 */
export declare interface TraceData {
  traceEvents: Array<{[key: string]: unknown}>;
  fullTimespan?: [number, number];
  details?: unknown;
  [key: string]: unknown;
}

/**
 * Type guard to check if an object conforms to the TraceData interface.
 * @param data The object to check.
 * @return True if the object is a TraceData object.
 */
export function isTraceData(data: unknown): data is TraceData {
  return (
    typeof data === 'object' &&
    data !== null &&
    Object.prototype.hasOwnProperty.call(data, 'traceEvents') &&
    Array.isArray((data as Record<string, unknown>)['traceEvents'])
  );
}

/**
 * Dispatches a DETAILS_RECEIVED_EVENT if the trace data contains details.
 */
function maybeDispatchDetailsReceivedEvent(jsonData: TraceData) {
  const rawDetails = jsonData['details'];
  if (!rawDetails) return;

  const details: TraceDetails = new Map();
  if (Array.isArray(rawDetails)) {
    for (const d of rawDetails) {
      if (d && typeof d === 'object') {
        const item = d as Record<string, unknown>;
        addSupportedDetail(details, item['name'], item['value']);
      }
    }
  } else if (typeof rawDetails === 'object' && rawDetails !== null) {
    const rawDetailsObj = rawDetails as Record<string, unknown>;
    for (const [key, value] of Object.entries(rawDetailsObj)) {
      addSupportedDetail(details, key, value);
    }
  }

  if (details.size > 0) {
    window.dispatchEvent(
      new CustomEvent(DETAILS_RECEIVED_EVENT_NAME, {
        detail: {details},
      }),
    );
  }
}

// Global state to track active WASM module and event listeners for cleanup.
let activeWasmModule: TraceViewerV2Module | null = null;
let activeWasmIncrementalSessionId = 0;
let activeLoadAbortController: AbortController | null = null;
let activeRefetchAbortController: AbortController | null = null;
let activeSearchAbortController: AbortController | null = null;

/**
 * Tracks an event listener attached to a target so `shutdownTraceViewerV2` can
 * detach it cleanly.
 */
interface RegisteredListener {
  readonly target: EventTarget;
  readonly type: string;
  readonly listener: EventListener;
}

const MAX_CACHED_COMPRESSED_BYTES = 512 * 1024 * 1024;
let cachedFullTraceUrl: string | null = null;
let cachedFullTraceFrames: Uint8Array[] | null = null;

function clearCachedFullTrace(): void {
  cachedFullTraceUrl = null;
  cachedFullTraceFrames = null;
}

const htvState = new HtvLoadState<LoadTraceDataOptions>();

function isHtvEnabled(traceviewerModule: TraceViewerV2Module): boolean {
  return (
    traceviewerModule.getFeatureFlag?.(HIERARCHICAL_TRACE_VIEWER_FLAG) === true
  );
}

/**
 * Sets the hierarchical trace viewer parameters of `urlObj`, or removes them
 * if HTV is disabled.
 */
function maybeApplyHtvParams(
  urlObj: URL,
  traceviewerModule: TraceViewerV2Module,
): void {
  htvState.applyTo(urlObj, isHtvEnabled(traceviewerModule));
}

/**
 * Prepares `htvState` before parsing a trace load request.
 *
 * Non-`keepOldView` loads start a fresh HTV session (cancelling any pending
 * click-to-load timer and clearing prior tracks) so `parseTraceLoadRequest`
 * writes HTV query parameters once. Returns the prior `loadOptions` so a
 * cached-full-session time-filter reuse can preserve them when the caller
 * omitted `loadOptions`.
 */
function prepareHtvStateForLoad(
  url: string,
  loadOptions: LoadTraceDataOptions | undefined,
  keepOldView: boolean,
): LoadTraceDataOptions | undefined {
  const previousLoadOptions = htvState.loadOptions;
  if (!keepOldView) {
    htvState.reset(url);
    htvState.setLoadOptions(loadOptions);
  }
  return previousLoadOptions;
}

function isUnfilteredFullResolutionUrl(urlObj: URL): boolean {
  return (
    urlObj.searchParams.get(TRACE_VIEW_OPTION.RESOLUTION) === '0' &&
    !urlObj.searchParams.has(TRACE_VIEW_OPTION.START_TIME_MS) &&
    !urlObj.searchParams.has(TRACE_VIEW_OPTION.END_TIME_MS) &&
    !urlObj.searchParams.has(TRACE_OPTIONS.SELECTED_GROUP_IDS)
  );
}

function getCanonicalTraceCacheKey(urlObj: URL, fastMode = false): string {
  const copy = new URL(urlObj.toString());
  copy.searchParams.delete(TRACE_VIEW_OPTION.RESOLUTION);
  copy.searchParams.delete(TRACE_VIEW_OPTION.START_TIME_MS);
  copy.searchParams.delete(TRACE_VIEW_OPTION.END_TIME_MS);
  copy.searchParams.delete(VIEW_START);
  copy.searchParams.delete(VIEW_END);
  copy.searchParams.delete(USE_XCHUNK_PARAM);
  copy.searchParams.delete(STREAM_PARAM);
  copy.searchParams.delete('use_saved_result');
  copy.searchParams.delete('nocache');
  // The hierarchical trace viewer parameters
  // (`enable_hierarchical_trace_viewer`, `htv_load`, and `htv_window_ms`) are
  // kept, because they change the returned tracks.
  // Key OPFS entries on `fastMode` rather than server-side `use_xchunk`, which
  // is never forwarded from browser URLs by TraceViewer.
  if (fastMode) {
    copy.searchParams.set(ENABLE_FAST_MODE_KEY, 'true');
  }
  copy.searchParams.sort();
  const seen = new Set<string>();
  const unique = new URLSearchParams();
  copy.searchParams.forEach((value, key) => {
    const entry = `${key.length}:${key}=${value}`;
    if (!seen.has(entry)) {
      seen.add(entry);
      unique.append(key, value);
    }
  });
  copy.search = unique.toString();
  return copy.toString();
}

const registeredEventListeners: RegisteredListener[] = [];

function registerEventListener(
  target: EventTarget,
  type: string,
  listener: EventListener,
): void {
  target.addEventListener(type, listener);
  registeredEventListeners.push({target, type, listener});
}

function registerWindowListener(type: string, listener: EventListener) {
  registerEventListener(window, type, listener);
}

/**
 * Shuts down the active Trace Viewer v2 WASM application and cleans up
 * resources, including event listeners and WASM memory.
 */
export function shutdownTraceViewerV2() {
  ++activeWasmIncrementalSessionId;
  htvState.reset();
  const moduleToShutdown = activeWasmModule;
  activeWasmModule = null;
  const loadController = activeLoadAbortController;
  const refetchController = activeRefetchAbortController;
  const searchController = activeSearchAbortController;
  activeLoadAbortController = null;
  activeRefetchAbortController = null;
  activeSearchAbortController = null;
  clearCachedFullTrace();
  for (const {target, type, listener} of registeredEventListeners) {
    target.removeEventListener(type, listener);
  }
  registeredEventListeners.length = 0;

  loadController?.abort();
  refetchController?.abort();
  searchController?.abort();
  if (moduleToShutdown) {
    try {
      moduleToShutdown.application.instance().shutdown();
    } catch (e) {
      console.error('Error during WASM shutdown:', e);
    }
  }
}

/**
 * Returns the currently active Trace Viewer v2 WASM module, or null if
 * the module has not been initialized or has been shut down.
 */
export function getActiveWasmModule(): TraceViewerV2Module | null {
  return activeWasmModule;
}

/**
 * Extension of GPUDevice that includes the lost promise for device disconnection handling.
 */
export interface GPUDeviceWithLost extends GPUDevice {
  readonly lost: Promise<GPUDeviceLostInfo>;
}

/**
 * Monitors a WebGPU device for disconnection and dispatches an error status event when lost.
 */
export function monitorDeviceLost(device: GPUDeviceWithLost): void {
  void device.lost
    .then((info) => {
      const msg = `WebGPU device was lost: ${
        info?.message ?? 'unknown'
      }. Please reload the page.`;
      dispatchErrorStatus(msg, new Error(msg));
    })
    .catch(() => {});
}

/**
 * Returns an actionable error message when `navigator.gpu` is unavailable,
 * distinguishing insecure plain-HTTP remote origins from browser support issues.
 */
export function getWebGpuUnavailableMessage(
  isSecureContext = typeof window !== 'undefined'
    ? window.isSecureContext
    : true,
  protocol = typeof window !== 'undefined' ? window.location.protocol : '',
): string {
  if (!isSecureContext && protocol === 'http:') {
    return (
      'WebGPU requires a secure context (HTTPS or localhost) and is unavailable ' +
      'over plain HTTP on a remote host. Open XProf over HTTPS, forward the port ' +
      'to localhost (e.g. `ssh -L 6006:localhost:6006 <host>`), or switch to Trace Viewer v1.'
    );
  }
  return 'WebGPU is not supported on this browser. Please use a WebGPU-compatible browser (e.g. Chrome) and ensure hardware acceleration is enabled.';
}

async function getWebGpuDevice(): Promise<GPUDevice> {
  const gpu = navigator.gpu;
  if (!gpu) {
    throw new Error(getWebGpuUnavailableMessage());
  }
  const adapter = await gpu.requestAdapter();
  if (!adapter) {
    throw new Error(
      'WebGPU cannot be initialized: graphics adapter not found. Please ensure hardware acceleration is enabled in your browser settings (e.g. chrome://settings/system).',
    );
  }
  const device = await adapter.requestDevice();
  if (!device) {
    throw new Error(
      'WebGPU cannot be initialized: failed to get WebGPU device. Please ensure hardware acceleration is enabled.',
    );
  }
  monitorDeviceLost(device as GPUDeviceWithLost);
  return device;
}

function configureCanvas(canvas: HTMLCanvasElement, device: GPUDevice) {
  const context = canvas.getContext('webgpu') as GPUCanvasContext | null;
  if (!context) {
    throw new Error('Context not found for canvas.');
  }
  context.configure({
    device,
    format: navigator.gpu.getPreferredCanvasFormat(),
  });
}

/**
 * Selector for the `<script>` element that loads the Emscripten glue code of
 * the WASM module.
 */
const WASM_GLUE_SCRIPT_SELECTOR = 'script[src*="trace_viewer_v2.js"]';

/**
 * Returns the query string (e.g. `?v=123`) of the WASM glue script URL, or an
 * empty string if the script is not found or its URL has no query.
 */
function getWasmGlueScriptQuery(): string {
  const script = document.querySelector<HTMLScriptElement>(
    WASM_GLUE_SCRIPT_SELECTOR,
  );
  return script ? new URL(script.src, document.baseURI).search : '';
}

async function loadAndStartWasm(
  canvas: HTMLCanvasElement,
  device: GPUDevice,
): Promise<TraceViewerV2Module> {
  // The glue code and the WASM binary must come from the same build, otherwise
  // the initialization fails with `ASM_CONSTS[code] is not a function`. Fetch
  // the binary with the same query (e.g. a cache-busting version) as the glue
  // script, so that browser and intermediary caches serve a matching pair.
  const glueScriptQuery = getWasmGlueScriptQuery();
  const moduleConfig = {
    canvas,
    print: console.log,
    printErr: console.error,
    setStatus: console.debug,
    noInitialRun: true,
    locateFile: (path: string, scriptDirectory: string) =>
      `${scriptDirectory}${path}${glueScriptQuery}`,
  };

  performance.mark('wasmLoadStart');

  const traceviewerModule = await loadWasmTraceViewerModule(moduleConfig);

  performance.mark('wasmLoadEnd');
  performance.measure('wasmModuleLoadTime', 'wasmLoadStart', 'wasmLoadEnd');

  traceviewerModule.preinitializedWebGPUDevice = device;

  performance.mark('appInitStart');

  traceviewerModule.callMain([]);

  performance.mark('appInitEnd');
  performance.measure('appInitializationTime', 'appInitStart', 'appInitEnd');

  return traceviewerModule;
}

async function ensureWasmModuleIsLoaded(): Promise<void> {
  // tslint:disable-next-line:no-any
  if (typeof (window as any).loadWasmTraceViewerModule !== 'undefined') {
    return;
  }
  return new Promise((resolve, reject) => {
    const existingScript = document.querySelector(WASM_GLUE_SCRIPT_SELECTOR);
    if (existingScript) {
      existingScript.addEventListener('load', () => {
        resolve();
      });
      existingScript.addEventListener('error', () => {
        reject(new Error('Failed to load WASM module.'));
      });
      return;
    }
    const script = document.createElement('script');
    script.src = 'trace_viewer_v2.js';
    script.onload = () => {
      resolve();
    };
    script.onerror = () => {
      reject(new Error('Failed to load WASM module.'));
    };
    document.body.appendChild(script);
  });
}

async function initGpuAndStartWasmApp(
  options?: TraceViewerV2Options,
): Promise<TraceViewerV2Module> {
  await ensureWasmModuleIsLoaded();
  const canvas = document.querySelector('#canvas') as HTMLCanvasElement;
  if (!canvas) {
    throw new Error('Could not find canvas element with id="canvas"');
  }
  if (options?.offscreen) {
    canvas.dataset['offscreen'] = 'true';
  }
  const device = await getWebGpuDevice();
  if (!canvas.dataset['offscreen']) {
    configureCanvas(canvas, device);
  }
  return loadAndStartWasm(canvas, device);
}

/** Handle tracking whether an in-flight local file upload has been cancelled. */
interface FileUploadHandle {
  readonly isCancelled: () => boolean;
}

/** Lifecycle hooks invoked around processing an uploaded trace file. */
interface FileUploadHooks {
  /**
   * Runs synchronously before reading the uploaded file. Returns a handle
   * whose `isCancelled()` becomes `true` once this upload is cancelled or
   * superseded (e.g., during async reading or decompression).
   */
  readonly beginUpload?: () => FileUploadHandle;
  /** Runs after the uploaded file has been parsed and handed to WASM. */
  readonly onFileProcessed?: (metadata: JsonTraceMetadata | null) => void;
}

/**
 * Sets up drag-and-drop and file input handlers for uploading trace files.
 *
 * @param traceviewerModule The initialized Trace Viewer v2 WASM module.
 * @param hooks Optional lifecycle callbacks invoked before and after file
 *     processing.
 */
function setupFileInputHandler(
  traceviewerModule: TraceViewerV2Module,
  hooks?: FileUploadHooks,
) {
  const fileInput = document.getElementById('fileInput') as HTMLInputElement;
  if (fileInput) {
    registerEventListener(fileInput, 'change', async (event: Event) => {
      const file = (event.target as HTMLInputElement).files?.[0];
      if (!file) {
        return;
      }
      await processUploadedFile(file, traceviewerModule, hooks);
    });
  }

  function isDragEvent(event: Event): event is DragEvent {
    return event instanceof DragEvent;
  }

  // Set up drag-and-drop on the window/document body or canvas.
  const handleDragOver = (event: Event) => {
    if (!isDragEvent(event)) {
      return;
    }
    event.preventDefault();
    if (event.dataTransfer) {
      event.dataTransfer.dropEffect = 'copy';
    }
  };

  const handleDrop = async (event: Event) => {
    if (!isDragEvent(event)) {
      return;
    }
    event.preventDefault();
    const file = event.dataTransfer?.files?.[0];
    if (!file) {
      return;
    }
    await processUploadedFile(file, traceviewerModule, hooks);
  };

  registerWindowListener('dragover', handleDragOver);
  registerWindowListener('drop', handleDrop);
}

/**
 * Dispatches an ERROR loading status event to the window and logs the message.
 */
function dispatchErrorStatus(msg: string, error: unknown) {
  console.error(msg, error);

  dispatchLoadingStatus(TraceViewerV2LoadingStatus.ERROR, {message: msg});
}

function hasGzipMagicNumber(data: Uint8Array): boolean {
  return data.length > 2 && data[0] === 0x1f && data[1] === 0x8b;
}

// DecompressionStream is a standard Web API, but its types might be missing
// in some TypeScript environments (e.g. presubmit). We declare it here to
// fix compilation errors without using 'any'.
declare class DecompressionStream {
  constructor(format: 'gzip' | 'deflate');
  readonly readable: ReadableStream;
  readonly writable: WritableStream;
}

async function decompressGzip(data: Uint8Array): Promise<Uint8Array> {
  const ds = new DecompressionStream('gzip');
  const response = new Response(data.buffer as ArrayBuffer);
  if (!response.body) {
    throw new Error('Failed to create response body for decompression');
  }
  const decompressedStream = response.body.pipeThrough(ds);
  const decompressedArrayBuffer = await new Response(
    decompressedStream,
  ).arrayBuffer();
  return new Uint8Array(decompressedArrayBuffer as ArrayBuffer);
}

function isPerfettoTrace(data: Uint8Array, fileName: string): boolean {
  return (
    fileName.endsWith('.pftrace') ||
    fileName.endsWith('.perfetto-trace') ||
    !isJsonContent(data, fileName)
  );
}

const TRACE_PARSING_ERROR_EVENT_NAME = 'trace_parsing_error';

function processPerfettoTrace(
  data: Uint8Array,
  traceviewerModule: TraceViewerV2Module,
): void {
  let dataPtr: number | undefined;
  let parsingErrorMessage: string | undefined;
  const onParsingError = (event: Event): void => {
    const detail: unknown =
      event instanceof CustomEvent ? event.detail : undefined;
    const rawMessage: unknown =
      typeof detail === 'object' && detail !== null && 'message' in detail
        ? detail['message']
        : undefined;
    parsingErrorMessage =
      typeof rawMessage === 'string' && rawMessage.length > 0
        ? rawMessage
        : 'Failed to parse Perfetto trace';
  };
  window.addEventListener(TRACE_PARSING_ERROR_EVENT_NAME, onParsingError);
  try {
    dataPtr = traceviewerModule._malloc(data.length);
    if (!dataPtr) {
      throw new Error('Failed to allocate WASM memory buffer');
    }
    traceviewerModule.HEAPU8.set(data, dataPtr);

    traceviewerModule.processPerfettoTraceEvents(
      dataPtr,
      data.length,
      undefined,
      true,
    );
    if (parsingErrorMessage !== undefined) {
      throw new Error(parsingErrorMessage);
    }
  } finally {
    window.removeEventListener(TRACE_PARSING_ERROR_EVENT_NAME, onParsingError);
    if (dataPtr !== undefined && dataPtr !== 0) {
      traceviewerModule._free(dataPtr);
    }
  }
}

function isJsonContent(data: Uint8Array, fileName: string): boolean {
  if (fileName.endsWith('.json')) {
    return true;
  }
  for (let i = 0; i < Math.min(data.length, 100); i++) {
    const char = String.fromCharCode(data[i]);
    if (char === '{' || char === '[') {
      return true;
    }
    if (!/\s/.test(char)) {
      break;
    }
  }
  return false;
}

function processJsonTrace(
  data: Uint8Array,
  traceviewerModule: TraceViewerV2Module,
): JsonTraceMetadata | null {
  const decoder = new TextDecoder('utf-8');
  const fileContent = decoder.decode(data);
  const jsonData = JSON.parse(fileContent) as unknown;

  if (!isTraceData(jsonData)) {
    throw new Error('File does not contain valid trace events.');
  }

  const metadata = extractJsonTraceMetadata(jsonData);
  traceviewerModule.processTraceEvents(jsonData, undefined);
  return metadata;
}

/**
 * Processes an uploaded file containing trace data.
 *
 * If the file is a Perfetto trace (.pftrace or .perfetto-trace), it is
 * processed as a binary file. Otherwise, it is assumed to be a JSON file,
 * read, parsed, validated, and then passed to the WebAssembly module for
 * processing. It also handles dispatching status updates in case of errors.
 *
 * @param file The uploaded file to process.
 * @param traceviewerModule The initialized Trace Viewer v2 WASM module.
 * @param hooks Optional lifecycle callbacks invoked before and after file
 *     processing.
 */
async function processUploadedFile(
  file: File,
  traceviewerModule: TraceViewerV2Module,
  hooks?: FileUploadHooks,
) {
  let uploadHandle: FileUploadHandle = {isCancelled: () => false};
  try {
    uploadHandle = hooks?.beginUpload?.() ?? uploadHandle;
    if (uploadHandle.isCancelled()) {
      return;
    }
    const arrayBuffer = await file.arrayBuffer();
    if (uploadHandle.isCancelled()) {
      return;
    }
    let uint8Array: Uint8Array = new Uint8Array(arrayBuffer);

    if (hasGzipMagicNumber(uint8Array)) {
      let decompressed: Uint8Array;
      try {
        decompressed = await decompressGzip(uint8Array);
      } catch (error) {
        if (uploadHandle.isCancelled()) {
          return;
        }
        dispatchErrorStatus('Failed to decompress gzipped file.', error);
        return;
      }
      if (uploadHandle.isCancelled()) {
        return;
      }
      uint8Array = decompressed;
    }

    traceviewerModule.application.instance().restoreSavedTrackOrder?.();
    let uploadedMetadata: JsonTraceMetadata | null = null;
    try {
      if (isPerfettoTrace(uint8Array, file.name)) {
        processPerfettoTrace(uint8Array, traceviewerModule);
        uploadedMetadata = {
          uploadedFileName: file.name,
          uploadedFileSizeBytes: file.size,
          uploadedFormat: 'perfetto',
        };
      } else {
        const jsonMetadata = processJsonTrace(uint8Array, traceviewerModule);
        uploadedMetadata = {
          ...(jsonMetadata ?? {}),
          uploadedFileName: file.name,
          uploadedFileSizeBytes: file.size,
          uploadedFormat: 'json',
        };
      }
    } catch (error) {
      if (uploadHandle.isCancelled()) {
        return;
      }
      dispatchErrorStatus(
        error instanceof Error ? error.message : String(error),
        error,
      );
      return;
    }

    if (!uploadHandle.isCancelled()) {
      hooks?.onFileProcessed?.(uploadedMetadata);
    }
  } catch (error) {
    if (uploadHandle.isCancelled()) {
      return;
    }
    dispatchErrorStatus(
      `Error processing file: ${
        error instanceof Error ? error.message : String(error)
      }`,
      error,
    );
  }
}

/**
 * Updates a URL object in-place with a `resolution` parameter based on the
 * canvas width.
 *
 * The resolution is calculated to optimize the number of trace events fetched
 * from the backend, preventing over-fetching of data that would not be visible.
 * If certain trace options are present (like filtering), resolution is set to 0
 * to fetch all data.
 *
 * @param urlObj The URL object to update with resolution parameter.
 * @param canvas The canvas element used to determine the viewer width.
 */
export function updateUrlWithResolution(
  urlObj: URL,
  canvas: HTMLCanvasElement | null | undefined,
): void {
  const params = urlObj.searchParams;

  // Default resolution to 0, which fetches all data.
  let resolution = 0;

  if (!params.has(TRACE_OPTIONS.SELECTED_GROUP_IDS)) {
    if (canvas) {
      const viewerWidth = canvas.clientWidth - HEADING_WIDTH;

      if (viewerWidth > 0) {
        // Calculate resolution based on the number of visual bins and multiply
        // by ZOOM_RATIO. This requests more data than strictly needed for the
        // current view (over-fetching), allowing the user to zoom in up to
        // ZOOM_RATIO times without losing detail (bins remain <=
        // MIN_EVENT_WIDTH in the zoomed view), avoiding immediate re-fetches.
        resolution = Math.round(viewerWidth / MIN_EVENT_WIDTH) * ZOOM_RATIO;
      }
    }
  }

  params.set(TRACE_VIEW_OPTION.RESOLUTION, resolution.toString());
}

function getTimeRangeFromUrl(urlObj: URL): [number, number] | undefined {
  const params = urlObj.searchParams;
  const viewStart = params.get(VIEW_START);
  const viewEnd = params.get(VIEW_END);
  if (viewStart && viewEnd) {
    const start = Number(viewStart);
    const end = Number(viewEnd);
    if (isFinite(start) && isFinite(end)) {
      return [start, end];
    }
  }
  return undefined;
}

function parseTimeMsParam(raw: string | null): number | 'invalid' | undefined {
  if (raw === null) return undefined;
  const trimmed = raw.trim();
  const parsed = NON_NEGATIVE_DECIMAL_RE.test(trimmed) ? Number(trimmed) : NaN;
  return Number.isFinite(parsed) ? parsed : 'invalid';
}

function parseExplicitTimeFilter(urlObj: URL): ParsedTimeFilter {
  const rawStart = urlObj.searchParams.get(TRACE_VIEW_OPTION.START_TIME_MS);
  const rawEnd = urlObj.searchParams.get(TRACE_VIEW_OPTION.END_TIME_MS);
  if (rawStart === null && rawEnd === null) return 'none';
  const parsedStart = parseTimeMsParam(rawStart);
  const parsedEnd = parseTimeMsParam(rawEnd);
  if (
    parsedStart === 'invalid' ||
    parsedEnd === 'invalid' ||
    (parsedStart !== undefined &&
      parsedEnd !== undefined &&
      parsedStart > parsedEnd)
  ) {
    return 'invalid';
  }
  // Match backend `BuildVisibilityWindow`: `start_time_ms=0` without
  // `end_time_ms` is unconstrained, while `end_time_ms=0` preserves `0`.
  const startMs =
    parsedStart === 0 && parsedEnd === undefined ? undefined : parsedStart;
  const endMs = parsedEnd;
  return startMs !== undefined || endMs !== undefined
    ? {startMs, endMs}
    : 'open';
}

function parseTraceLoadRequest(
  url: string,
  traceviewerModule: TraceViewerV2Module,
): ParseTraceLoadRequestResult {
  let urlObj: URL;
  try {
    urlObj = new URL(url, window.location.href);
  } catch (error) {
    return {error};
  }
  propagateBrowserTraceOptions(urlObj);
  maybeApplyHtvParams(urlObj, traceviewerModule);
  const explicitResolution = sanitizeResolutionParam(urlObj);
  const fastMode = sanitizeFastModeParam(urlObj);
  const timeFilter = parseExplicitTimeFilter(urlObj);
  const isPb =
    urlObj.pathname.endsWith('.pb') ||
    urlObj.searchParams.get('format') === 'pb';
  const canUseFastFullSession =
    fastMode &&
    isPb &&
    explicitResolution === undefined &&
    !urlObj.searchParams.has(TRACE_OPTIONS.SELECTED_GROUP_IDS) &&
    parseBooleanParam(urlObj.searchParams.get(STREAM_PARAM)) !== false &&
    timeFilter !== 'invalid' &&
    supportsIncrementalTraceEvents(traceviewerModule);
  return {
    request: {
      urlObj,
      explicitResolution,
      fastMode,
      isPb,
      hasTimeParam: timeFilter !== 'none',
      activeTimeFilter: typeof timeFilter === 'object' ? timeFilter : undefined,
      canUseFastFullSession,
    },
  };
}

function applyExplicitTimeFilterToViewport(
  traceviewerModule: TraceViewerV2Module,
  filter: ExplicitTimeFilter | undefined,
): void {
  const app = traceviewerModule.application.instance();
  if (filter === undefined) {
    traceviewerModule.restoreFullTraceOverviewIfAvailable?.();
    const dataRangeUs = app.getDataTimeRange?.();
    if (dataRangeUs && dataRangeUs[1] > dataRangeUs[0] && app.setVisibleRange) {
      app.setVisibleRange(dataRangeUs[0], dataRangeUs[1]);
    } else {
      app.resetView?.();
    }
    return;
  }
  if (typeof app.setVisibleRange !== 'function') return;
  const dataRangeUs = app.getDataTimeRange?.();
  if (dataRangeUs && dataRangeUs[1] > dataRangeUs[0]) {
    const [dataStartUs, dataEndUs] = dataRangeUs;
    const reqStartUs =
      filter.startMs !== undefined ? filter.startMs * 1000 : dataStartUs;
    const reqEndUs =
      filter.endMs !== undefined ? filter.endMs * 1000 : dataEndUs;
    const startUs = Math.min(dataEndUs, Math.max(dataStartUs, reqStartUs));
    app.setVisibleRange(
      startUs,
      Math.max(startUs, Math.min(dataEndUs, reqEndUs)),
    );
    return;
  }
  if (filter.startMs !== undefined && filter.endMs !== undefined) {
    const startUs = filter.startMs * 1000;
    const endUs = filter.endMs * 1000;
    // `parseExplicitTimeFilter` enforces 0 < startMs <= endMs, so finite endUs
    // guarantees startUs is also finite.
    if (Number.isFinite(endUs)) {
      app.setVisibleRange(startUs, endUs);
    }
  }
}

/**
 * Expands the time range of the given URL using the pre-defined FETCH_RATIO,
 * with a minimum of MIN_FETCH_DURATION_MS. The timeline is told of the
 * expanded range once the trace is loaded, see `reportRequestedTimeRange`.
 */
function expandUrlTimeRange(urlObj: URL, timeRange: [number, number]): void {
  const center = (timeRange[0] + timeRange[1]) / 2;
  const duration = timeRange[1] - timeRange[0];
  const fetchDuration = Math.max(duration * FETCH_RATIO, MIN_FETCH_DURATION_MS);
  const expandedStart = Math.max(0, center - fetchDuration / 2);
  const expandedEnd = center + fetchDuration / 2;

  urlObj.searchParams.set(
    TRACE_VIEW_OPTION.START_TIME_MS,
    String(expandedStart),
  );
  urlObj.searchParams.set(TRACE_VIEW_OPTION.END_TIME_MS, String(expandedEnd));
}

/**
 * Tells the timeline which time range of the trace the request of `urlObj`
 * asked for, so that it knows where the loaded data ends. Does nothing for a
 * request of the whole trace.
 */
function reportRequestedTimeRange(
  traceviewerModule: TraceViewerV2Module,
  urlObj: URL,
): void {
  const timeFilter = parseExplicitTimeFilter(urlObj);
  if (typeof timeFilter !== 'object') return;
  const {startMs = Number.NEGATIVE_INFINITY, endMs = Number.POSITIVE_INFINITY} =
    timeFilter;
  traceviewerModule.application
    .instance()
    .setLoadedRequestRange?.(startMs * 1000, endMs * 1000);
}

/**
 * Parses a raw `resolution` query parameter into a non-negative finite number,
 * or `undefined` when absent or malformed.
 *
 * Parsing philosophy and edge cases handled:
 * - Absent (`null`), empty (`""`), or whitespace-only (`"  "`) strings return
 *   `undefined` before `Number(...)` runs, because `Number("")` coerces to `0`
 *   and would otherwise silently trigger an unfiltered full-resolution load.
 * - Non-numeric (`"invalid"`), non-finite (`"Infinity"`), or negative (`"-1"`)
 *   values return `undefined` (backend `resolution` is an unsigned bin count).
 * - Valid numeric strings (such as `"0"`, whitespace-padded `" 0 "`, or
 *   scientific notation like `"1e3"`) are parsed to a `number` so callers can
 *   compare numerically and `sanitizeResolutionParam` can write `String(value)`
 *   back onto `urlObj.searchParams` as a canonical, trimmed numeric string.
 */
function parseFiniteResolution(value: string | null): number | undefined {
  const trimmed = value?.trim();
  if (!trimmed) {
    return undefined;
  }
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : undefined;
}

/**
 * Extracts, validates, and normalizes the `resolution` `TraceViewOption` on
 * `urlObj` (falling back to the browser URL when absent or invalid on
 * `urlObj`), updating `urlObj.searchParams` in place to hold either a canonical
 * numeric string or no `resolution` parameter.
 *
 * Downstream data-loading behavior by return value:
 * - `0`: Explicit opt-in to full-resolution (`resolution=0`) initial loading.
 *   Unfiltered `.pb` loads stream the full session into the in-memory cache so
 *   subsequent zoom/pan navigation replays locally without network refetches.
 * - Positive finite `number` (`> 0`): Explicit event-bin downsampling count
 *   requested by the caller/URL; preserved on the initial request instead of
 *   overwriting with the canvas-derived resolution.
 * - `undefined`: No valid `resolution` override was supplied (`resolution` is
 *   deleted from `urlObj.searchParams`), so `fetchAndProcessTraceData` computes
 *   the default viewport-based resolution from the canvas width.
 */
function sanitizeResolutionParam(urlObj: URL): number | undefined {
  const browserUrl = new URL(window.location.href);
  const normalized =
    parseFiniteResolution(
      urlObj.searchParams.get(TRACE_VIEW_OPTION.RESOLUTION),
    ) ??
    parseFiniteResolution(
      browserUrl.searchParams.get(TRACE_VIEW_OPTION.RESOLUTION),
    );
  if (normalized === undefined) {
    urlObj.searchParams.delete(TRACE_VIEW_OPTION.RESOLUTION);
    return undefined;
  }
  urlObj.searchParams.set(TRACE_VIEW_OPTION.RESOLUTION, String(normalized));
  return normalized;
}

/** Options for {@link parseBooleanParam}. */
export interface ParseBooleanParamOptions {
  emptyStringAsTrue?: boolean;
}

/**
 * Parses a raw boolean URL parameter (`'true'`/`'1'` -> `true`,
 * `'false'`/`'0'` -> `false`), treating an empty string (`""`) as `true` when
 * `emptyStringAsTrue` is true, and returning `undefined` when absent or
 * malformed.
 */
export function parseBooleanParam(
  value: string | null | undefined,
  options: ParseBooleanParamOptions = {},
): boolean | undefined {
  const {emptyStringAsTrue = false} = options;
  if (value === '' && emptyStringAsTrue) {
    return true;
  }
  const trimmed = value?.trim().toLowerCase();
  if (trimmed === 'true' || trimmed === '1') {
    return true;
  }
  if (trimmed === 'false' || trimmed === '0') {
    return false;
  }
  return undefined;
}

/**
 * Extracts and strips `enable_fast_mode` on `urlObj` (falling back to
 * `window.location.href` when absent or invalid on `urlObj`), returning `true`
 * when enabled (`?enable_fast_mode`, `true`, or `1`) and `false` otherwise.
 */
function sanitizeFastModeParam(urlObj: URL): boolean {
  const browserUrl = new URL(window.location.href);
  const fastMode =
    parseBooleanParam(urlObj.searchParams.get(ENABLE_FAST_MODE_KEY), {
      emptyStringAsTrue: true,
    }) ??
    parseBooleanParam(browserUrl.searchParams.get(ENABLE_FAST_MODE_KEY), {
      emptyStringAsTrue: true,
    }) ??
    false;
  urlObj.searchParams.delete(ENABLE_FAST_MODE_KEY);
  return fastMode;
}

function propagateBrowserTraceOptions(urlObj: URL): void {
  const browserUrl = new URL(window.location.href);
  if (
    browserUrl.searchParams.get(TRACE_OPTIONS.MPMD_PIPELINE_VIEW_PARAM) ===
    'true'
  ) {
    urlObj.searchParams.set(TRACE_OPTIONS.MPMD_PIPELINE_VIEW_PARAM, 'true');
  }
}

/**
 * Fetches JSON data from the given URL. The `response.json()` method returns
 * `any`, so this function returns `unknown`. Validation of the data structure
 * (e.g., using `isTraceData`) is expected to be done by the caller. When no
 * custom `fetchData` is provided, forwards `abortSignal` to `fetch` so session
 * switches or cancellations immediately abort an in-flight download.
 */
async function loadJsonDataInternal(
  url: string,
  fetchData?: TraceDataFetcher,
  abortSignal?: AbortSignal,
): Promise<unknown> {
  try {
    const response = fetchData
      ? await fetchData(url)
      : abortSignal
        ? await fetch(url, {signal: abortSignal})
        : await fetch(url);
    if (!response.ok) {
      throw new Error(getFetchErrorMessage(response));
    }
    return await response.json();
  } catch (e) {
    if (!isAbortError(e) && !abortSignal?.aborted) {
      console.error('Failed to load JSON data:', e);
    }
    throw e;
  }
}

declare interface FetchDataEventDetail {
  start_time_ms: number;
  end_time_ms: number;
}

/**
 * The detail of an 'SearchEvents' custom event. The properties are quoted to
 * prevent renaming during minification.
 */
export declare interface SearchEventsEventDetail {
  events_query: string;
}

/**
 * Type guard for the 'SearchEvents' custom event.
 */
export function isSearchEventsEvent(
  event: Event,
): event is CustomEvent<SearchEventsEventDetail> {
  return (
    event instanceof CustomEvent &&
    event.detail &&
    typeof event.detail.events_query === 'string'
  );
}

function isFetchDataEvent(
  event: Event,
): event is CustomEvent<FetchDataEventDetail> {
  return (
    event instanceof CustomEvent &&
    event.detail &&
    typeof event.detail.start_time_ms === 'number' &&
    typeof event.detail.end_time_ms === 'number'
  );
}

function hasValidFetchRange(detail: FetchDataEventDetail): boolean {
  return (
    Number.isFinite(detail.start_time_ms) &&
    Number.isFinite(detail.end_time_ms) &&
    detail.end_time_ms > detail.start_time_ms
  );
}

type RefetchSettlementMode = 'cancel' | 'fail';

function settleRefetchSession(
  traceviewerModule: TraceViewerV2Module,
  mode: RefetchSettlementMode,
): void {
  if (
    mode === 'fail' &&
    typeof traceviewerModule.failIncrementalTraceEvents === 'function'
  ) {
    traceviewerModule.failIncrementalTraceEvents();
  } else {
    traceviewerModule.cancelIncrementalTraceEvents?.();
  }
}

const INCREMENTAL_EVENTS_PER_STEP = 131072;

// Minimum byte size for a compressed frame to carry track events; smaller frames
// are XCHN header/timespan metadata only.
const MIN_EVENT_FRAME_BYTES = 256;

declare interface IncrementalTraceViewerModule extends TraceViewerV2Module {
  beginIncrementalTraceEvents(timeRangeFromUrl?: [number, number]): void;
  beginPartialIncrementalTraceEvents?(
    timeRangeFromUrl?: [number, number],
  ): void;
  appendCompressedTraceEventsIncremental(
    dataPtr: number,
    dataSize: number,
  ): void;
  stepIncrementalTraceEvents(maxEventsPerStep: number): boolean;
  finishIncrementalTraceEvents(): boolean | void;
}

function supportsIncrementalTraceEvents(
  module: TraceViewerV2Module,
): module is IncrementalTraceViewerModule {
  return (
    typeof module.beginIncrementalTraceEvents === 'function' &&
    typeof module.appendCompressedTraceEventsIncremental === 'function' &&
    typeof module.stepIncrementalTraceEvents === 'function' &&
    typeof module.finishIncrementalTraceEvents === 'function'
  );
}

function yieldToBrowserForNextSlice(): Promise<void> {
  return new Promise((resolve) => {
    if (
      typeof requestAnimationFrame === 'function' &&
      typeof document !== 'undefined' &&
      document.visibilityState !== 'hidden'
    ) {
      requestAnimationFrame(() => {
        setTimeout(resolve, 0);
      });
    } else {
      setTimeout(resolve, 0);
    }
  });
}

async function fetchAndProcessCompressedTraceDataIncremental({
  urlObj,
  traceviewerModule,
  isAbortRequested,
  isSuperseded = () => false,
  abortSignal,
  timeRange,
  isRefetch = false,
  fastMode = false,
  fetchData,
  createStreamWorker,
  beforeIngest,
}: {
  urlObj: URL;
  traceviewerModule: IncrementalTraceViewerModule;
  isAbortRequested: () => boolean;
  isSuperseded?: () => boolean;
  abortSignal?: AbortSignal;
  timeRange?: [number, number];
  isRefetch?: boolean;
  fastMode?: boolean;
  fetchData?: TraceDataFetcher;
  createStreamWorker?: TraceStreamWorkerFactory;
  beforeIngest?: () => void;
}): Promise<boolean> {
  let sessionId = activeWasmIncrementalSessionId;
  let startedIncrementalSession = false;
  let settledIncrementalSession = false;
  const localAbortController = new AbortController();
  const forwardParentAbort = () => {
    localAbortController.abort();
  };
  if (abortSignal) {
    if (abortSignal.aborted) {
      localAbortController.abort();
    } else {
      abortSignal.addEventListener('abort', forwardParentAbort, {once: true});
    }
  }
  const isAborted = () =>
    isAbortRequested() || localAbortController.signal.aborted;

  const settleIncrementalIfCurrent = (mode: RefetchSettlementMode) => {
    if (
      !settledIncrementalSession &&
      traceviewerModule === activeWasmModule &&
      sessionId === activeWasmIncrementalSessionId &&
      !isSuperseded() &&
      (startedIncrementalSession || isRefetch)
    ) {
      settledIncrementalSession = true;
      settleRefetchSession(traceviewerModule, mode);
    }
  };

  let streamPromise: Promise<void> = Promise.resolve();
  let didInvokeBeforeIngest = false;

  try {
    const cacheKey = getCanonicalTraceCacheKey(urlObj, fastMode);
    const hasInMemoryBlockCache =
      cachedFullTraceUrl === cacheKey &&
      typeof traceviewerModule.hasCachedTraceEventsIncremental === 'function' &&
      traceviewerModule.hasCachedTraceEventsIncremental();

    let effectiveTimeRange =
      timeRange &&
      timeRange.length === 2 &&
      isFinite(timeRange[0]) &&
      isFinite(timeRange[1]) &&
      timeRange[1] > timeRange[0]
        ? timeRange
        : undefined;
    if (!isRefetch && effectiveTimeRange === undefined) {
      effectiveTimeRange = parseHtvWindowMs(urlObj);
    }
    if (
      isRefetch &&
      hasInMemoryBlockCache &&
      effectiveTimeRange &&
      effectiveTimeRange.length === 2
    ) {
      const requestedDurationMs = effectiveTimeRange[1] - effectiveTimeRange[0];
      const minWindowMs = Math.min(100, requestedDurationMs * (ZOOM_RATIO - 1));
      if (requestedDurationMs < minWindowMs) {
        const mid = 0.5 * (effectiveTimeRange[0] + effectiveTimeRange[1]);
        const halfWindow = 0.5 * minWindowMs;
        effectiveTimeRange = [Math.max(0, mid - halfWindow), mid + halfWindow];
      }
    }

    const yieldBetweenSlices = () => {
      if (isRefetch) {
        return new Promise<void>((resolve) => {
          setTimeout(resolve, 0);
        });
      }
      return yieldToBrowserForNextSlice();
    };

    if (isRefetch) {
      await yieldBetweenSlices();
      if (isAborted()) {
        settleIncrementalIfCurrent('cancel');
        return false;
      }
    }

    if (isRefetch && hasInMemoryBlockCache) {
      performance.mark('traceProcessStart');
      sessionId = ++activeWasmIncrementalSessionId;
      startedIncrementalSession = true;
      traceviewerModule.beginIncrementalTraceEvents(effectiveTimeRange);
      while (
        !isAborted() &&
        traceviewerModule.stepIncrementalTraceEvents(
          INCREMENTAL_EVENTS_PER_STEP,
        )
      ) {
        await yieldToBrowserForNextSlice();
      }
      if (isAborted()) {
        settleIncrementalIfCurrent('cancel');
        return false;
      }
      const fullLoaded = traceviewerModule.finishIncrementalTraceEvents();
      settledIncrementalSession = true;
      return typeof fullLoaded === 'boolean' ? fullLoaded : false;
    }

    const pendingFrames: Uint8Array[] = [];
    let streamFinished = false;
    let recordedStreamError: Error | null = null;
    const getStreamError = (): Error | null => recordedStreamError;
    let wakeConsumer: (() => void) | null = null;
    const isFullSessionStream =
      !isRefetch &&
      isUnfilteredFullResolutionUrl(urlObj) &&
      !urlObj.searchParams.has(HTV_LOAD_PARAM) &&
      !urlObj.searchParams.has(HTV_WINDOW_MS_PARAM);
    const bypassOpfsCache =
      !isFullSessionStream || shouldBypassOpfsCache(urlObj);
    const persistOpfsCache =
      isFullSessionStream && !isClientOpfsBypassRequested(urlObj);

    // Use cached full-stream compressed frames on zoom/pan refetches when
    // available so zooming in or out on huge profiles takes ~150ms in memory
    // with zero backend round-trip.
    const canReplayFromCache =
      isRefetch &&
      cachedFullTraceUrl === cacheKey &&
      cachedFullTraceFrames !== null &&
      cachedFullTraceFrames.length > 0;

    const collectedFrames: Uint8Array[] = [];
    let collectedBytes = 0;
    let canCacheFullFrames = isFullSessionStream;

    const notifyConsumer = () => {
      if (wakeConsumer) {
        const fn = wakeConsumer;
        wakeConsumer = null;
        fn();
      }
    };
    localAbortController.signal.addEventListener('abort', notifyConsumer, {
      once: true,
    });

    if (canReplayFromCache && cachedFullTraceFrames) {
      pendingFrames.push(...cachedFullTraceFrames);
      streamFinished = true;
    } else {
      if (
        isRefetch &&
        !dispatchStatusAndCheckActive(
          TraceViewerV2LoadingStatus.STREAMING_DATA,
          isAborted,
        )
      ) {
        settleIncrementalIfCurrent('cancel');
        return false;
      }
      streamPromise = streamCompressedTraceFrames({
        urlObj,
        cacheKey,
        bypassCache: bypassOpfsCache,
        persistCache: persistOpfsCache,
        onFrame: (frame: Uint8Array) => {
          if (frame.byteLength === 0) return;
          pendingFrames.push(frame);
          if (canCacheFullFrames) {
            if (
              collectedBytes + frame.byteLength <=
              MAX_CACHED_COMPRESSED_BYTES
            ) {
              collectedFrames.push(frame);
              collectedBytes += frame.byteLength;
            } else {
              canCacheFullFrames = false;
              collectedFrames.length = 0;
            }
          }
          notifyConsumer();
        },
        isAbortRequested: isAborted,
        abortSignal: localAbortController.signal,
        fetchData,
        createStreamWorker,
      })
        .then(() => {
          if (
            !isAborted() &&
            canCacheFullFrames &&
            collectedFrames.length > 0
          ) {
            cachedFullTraceUrl = cacheKey;
            cachedFullTraceFrames = collectedFrames;
          }
          streamFinished = true;
          notifyConsumer();
        })
        .catch((err: unknown) => {
          recordedStreamError =
            err instanceof Error ? err : new Error(String(err));
          streamFinished = true;
          notifyConsumer();
        });

      // With `beforeIngest`, buffers the whole response before ingesting it.
      while (
        (pendingFrames.length === 0 || beforeIngest) &&
        !streamFinished &&
        !isAborted()
      ) {
        await new Promise<void>((resolve) => {
          wakeConsumer = resolve;
        });
      }
    }

    const initialStreamErr = getStreamError();
    if (initialStreamErr !== null) {
      throw initialStreamErr;
    }
    if (isAborted()) {
      settleIncrementalIfCurrent('cancel');
      return false;
    }

    if (!canReplayFromCache && !isRefetch) {
      dispatchLoadingStatus(TraceViewerV2LoadingStatus.PROCESSING_DATA);
      // Yield to the event loop so the UI can display `'Processing data'`
      // before starting the incremental processing pipeline.
      await yieldToEventLoop();
    }

    if (isAborted()) {
      settleIncrementalIfCurrent('cancel');
      return false;
    }

    performance.mark('traceProcessStart');
    if (beforeIngest) {
      didInvokeBeforeIngest = true;
      beforeIngest();
    }
    sessionId = ++activeWasmIncrementalSessionId;
    startedIncrementalSession = true;
    if (
      !isRefetch &&
      !isFullSessionStream &&
      typeof traceviewerModule.beginPartialIncrementalTraceEvents === 'function'
    ) {
      traceviewerModule.beginPartialIncrementalTraceEvents(effectiveTimeRange);
    } else {
      traceviewerModule.beginIncrementalTraceEvents(effectiveTimeRange);
    }

    let hasMoreInWasm = false;
    let firstSliceYielded = false;
    let hasEnqueuedEventFrame = false;
    let hasDispatchedStreamingStatus = isRefetch || canReplayFromCache;

    const enqueueNextPendingFrameIntoWasm = () => {
      const maxFramesToEnqueue = canReplayFromCache
        ? 2
        : firstSliceYielded
          ? 4
          : 1;
      let enqueued = 0;
      while (pendingFrames.length > 0 && enqueued < maxFramesToEnqueue) {
        const frame = pendingFrames.shift();
        if (!frame) break;
        if (frame.byteLength === 0) continue;
        if (
          canReplayFromCache &&
          typeof traceviewerModule.shouldEnqueueCompressedFrameIncremental ===
            'function' &&
          !traceviewerModule.shouldEnqueueCompressedFrameIncremental()
        ) {
          continue;
        }
        let dataPtr: number | undefined;
        try {
          dataPtr = traceviewerModule._malloc(frame.byteLength);
          if (!dataPtr) {
            throw new Error('Failed to allocate WASM memory buffer');
          }
          traceviewerModule.HEAPU8.set(frame, dataPtr);
          traceviewerModule.appendCompressedTraceEventsIncremental(
            dataPtr,
            frame.byteLength,
          );
          // Header-only frames (timespan metadata only, < MIN_EVENT_FRAME_BYTES)
          // do not contain track events and should not consume the initial
          // frame slot unless the stream has finished with no other frames pending.
          if (
            frame.byteLength >= MIN_EVENT_FRAME_BYTES ||
            (pendingFrames.length === 0 && streamFinished)
          ) {
            enqueued++;
            hasEnqueuedEventFrame = true;
          }
        } finally {
          if (dataPtr !== undefined && dataPtr !== 0) {
            traceviewerModule._free(dataPtr);
          }
        }
      }
    };

    while (!isAborted()) {
      const loopStreamErr = getStreamError();
      if (loopStreamErr !== null) {
        throw loopStreamErr;
      }
      if (!hasMoreInWasm) {
        enqueueNextPendingFrameIntoWasm();
      }
      const stepBudget = isRefetch
        ? INCREMENTAL_EVENTS_PER_STEP
        : INCREMENTAL_EVENTS_PER_STEP * 2;
      hasMoreInWasm = traceviewerModule.stepIncrementalTraceEvents(stepBudget);
      // TODO: Remove the `: hasEnqueuedEventFrame` fallback branch once all
      // WASM module mocks and builds implement
      // `hasFlushedIncrementalTraceEvents` (`hasEnqueuedEventFrame` itself
      // remains needed for `isRefetch` frame-batch ramp-up below).
      const hasFlushedFirstFrame =
        typeof traceviewerModule.hasFlushedIncrementalTraceEvents === 'function'
          ? traceviewerModule.hasFlushedIncrementalTraceEvents()
          : hasEnqueuedEventFrame;
      if (hasFlushedFirstFrame || (isRefetch && hasEnqueuedEventFrame)) {
        firstSliceYielded = true;
      }
      if (
        hasFlushedFirstFrame &&
        !hasDispatchedStreamingStatus &&
        (hasMoreInWasm || pendingFrames.length > 0 || !streamFinished)
      ) {
        hasDispatchedStreamingStatus = true;
        dispatchLoadingStatus(TraceViewerV2LoadingStatus.STREAMING_DATA);
      }
      if (hasMoreInWasm || pendingFrames.length > 0) {
        await yieldBetweenSlices();
        continue;
      }
      if (streamFinished || isAborted()) {
        break;
      }
      await new Promise<void>((resolve) => {
        wakeConsumer = resolve;
      });
      if (hasEnqueuedEventFrame && !streamFinished && !isAborted()) {
        await yieldBetweenSlices();
      }
    }

    await streamPromise;
    const postStreamErr = getStreamError();
    if (postStreamErr !== null) {
      throw postStreamErr;
    }
    while (!isAborted() && (hasMoreInWasm || pendingFrames.length > 0)) {
      if (!hasMoreInWasm) {
        enqueueNextPendingFrameIntoWasm();
      }
      hasMoreInWasm = traceviewerModule.stepIncrementalTraceEvents(
        isRefetch
          ? INCREMENTAL_EVENTS_PER_STEP
          : INCREMENTAL_EVENTS_PER_STEP * 4,
      );
      if (hasMoreInWasm || pendingFrames.length > 0) {
        await yieldBetweenSlices();
      }
    }
    if (isAborted()) {
      settleIncrementalIfCurrent('cancel');
      return false;
    }
    const fullLoaded = traceviewerModule.finishIncrementalTraceEvents();
    settledIncrementalSession = true;
    const resolvedFullLoaded =
      isFullSessionStream &&
      (typeof fullLoaded === 'boolean' ? fullLoaded : !isRefetch);
    if (
      isFullSessionStream &&
      (resolvedFullLoaded ||
        traceviewerModule.hasCachedTraceEventsIncremental?.() === true)
    ) {
      cachedFullTraceUrl = cacheKey;
      cachedFullTraceFrames = null;
    }
    return resolvedFullLoaded;
  } catch (e) {
    const mode: RefetchSettlementMode =
      !isRefetch || isAborted() || isAbortError(e) ? 'cancel' : 'fail';
    localAbortController.abort();
    if (
      !isRefetch &&
      !isAbortRequested() &&
      (!beforeIngest || didInvokeBeforeIngest)
    ) {
      clearCachedFullTrace();
    }
    settleIncrementalIfCurrent(mode);
    throw e;
  } finally {
    if (abortSignal) {
      abortSignal.removeEventListener('abort', forwardParentAbort);
    }
    localAbortController.abort();
    await Promise.allSettled([streamPromise]);
  }
}

/**
 * Yields once to the browser event loop so pending loading status updates can
 * render before synchronous or incremental WASM parsing begins.
 */
async function yieldToEventLoop(): Promise<void> {
  await new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

/**
 * Fetches and processes trace data (either .pb or .json) from the given URL.
 * Handles status dispatches, yielding to event loop, and latency measurement.
 * Returns `false` when the load is aborted or superseded (clearing
 * `currentDataUrl`), and `true` when it finishes or settles with an
 * invalid-data or non-abort error (preserving `currentDataUrl`).
 */
async function fetchAndProcessTraceData({
  urlObj,
  traceviewerModule,
  isAbortRequested,
  isSuperseded = () => false,
  abortSignal,
  timeRange,
  isRefetch = false,
  fastMode = false,
  errorContext,
  fetchData,
  createStreamWorker,
  onFullTraceLoaded,
  onTraceMetadata,
  onBeforeTerminalStatus,
  beforeIngest,
}: {
  urlObj: URL;
  traceviewerModule: TraceViewerV2Module;
  isAbortRequested: () => boolean;
  isSuperseded?: () => boolean;
  abortSignal?: AbortSignal;
  timeRange?: [number, number];
  isRefetch?: boolean;
  fastMode?: boolean;
  errorContext: string;
  fetchData?: TraceDataFetcher;
  createStreamWorker?: TraceStreamWorkerFactory;
  onFullTraceLoaded?: () => void;
  onTraceMetadata?: (metadata: JsonTraceMetadata | null) => void;
  onBeforeTerminalStatus?: (options: {
    readonly preserveDataUrl: boolean;
    readonly status:
      | TraceViewerV2LoadingStatus.IDLE
      | TraceViewerV2LoadingStatus.ERROR;
  }) => void;
  /**
   * If set, keeps the current dataset shown (with a non-blocking status)
   * until the whole response has downloaded, and calls this to reset it right
   * before ingesting the response.
   */
  beforeIngest?: () => void;
}): Promise<boolean> {
  const invokeBeforeIngest = beforeIngest
    ? () => {
        beforeIngest();
        if (!isRefetch) {
          // `beforeIngest` emits `dataset_reset`; re-emit `PROCESSING_DATA`
          // so listeners (such as annotation restoration) clear post-reset
          // gating before `IDLE` even on JSON or single-step protobuf reloads.
          dispatchLoadingStatus(TraceViewerV2LoadingStatus.PROCESSING_DATA);
        }
      }
    : undefined;
  const dispatchTerminalStatus = (
    status: TraceViewerV2LoadingStatus.IDLE | TraceViewerV2LoadingStatus.ERROR,
    {
      preserveDataUrl,
      statusOptions,
    }: {
      readonly preserveDataUrl: boolean;
      readonly statusOptions?: Omit<LoadingStatusUpdateEventDetail, 'status'>;
    },
  ): void => {
    onBeforeTerminalStatus?.({preserveDataUrl, status});
    dispatchLoadingStatus(status, statusOptions);
  };
  if (
    !isRefetch &&
    !dispatchStatusAndCheckActive(
      beforeIngest
        ? TraceViewerV2LoadingStatus.STREAMING_DATA
        : TraceViewerV2LoadingStatus.LOADING_DATA,
      isAbortRequested,
    )
  ) {
    return false;
  }

  if (isRefetch || !urlObj.searchParams.has(TRACE_VIEW_OPTION.RESOLUTION)) {
    updateUrlWithResolution(urlObj, traceviewerModule.canvas);
  }

  let incrementalPipelineUsed = false;
  const settleNonIncrementalRefetchIfCurrent = (
    mode: RefetchSettlementMode,
    superseded = isSuperseded(),
  ) => {
    if (
      isRefetch &&
      !incrementalPipelineUsed &&
      !superseded &&
      traceviewerModule === activeWasmModule
    ) {
      settleRefetchSession(traceviewerModule, mode);
    }
  };
  try {
    if (
      urlObj.pathname.endsWith('.pb') ||
      urlObj.searchParams.get('format') === 'pb'
    ) {
      const isUnfilteredFullResolutionLoad =
        isUnfilteredFullResolutionUrl(urlObj);
      const isHtvRequest =
        urlObj.searchParams.get(HIERARCHICAL_TRACE_VIEWER_FLAG) === '1';
      const useIncrementalPipeline =
        supportsIncrementalTraceEvents(traceviewerModule) &&
        (isRefetch || isUnfilteredFullResolutionLoad || isHtvRequest);
      if (fastMode || (isHtvRequest && useIncrementalPipeline)) {
        if (!urlObj.searchParams.has(USE_XCHUNK_PARAM)) {
          urlObj.searchParams.set(USE_XCHUNK_PARAM, 'true');
        }
        if (!urlObj.searchParams.has(STREAM_PARAM)) {
          urlObj.searchParams.set(
            STREAM_PARAM,
            String(useIncrementalPipeline && !isRefetch),
          );
        }
      }
      if (useIncrementalPipeline) {
        incrementalPipelineUsed = true;
        const fullLoaded = await fetchAndProcessCompressedTraceDataIncremental({
          urlObj,
          traceviewerModule,
          isAbortRequested,
          isSuperseded,
          abortSignal,
          timeRange,
          isRefetch,
          fastMode,
          fetchData,
          createStreamWorker,
          beforeIngest: invokeBeforeIngest,
        });
        if (isAbortRequested()) return false;
        if (fullLoaded) {
          onFullTraceLoaded?.();
        }
      } else {
        if (
          isRefetch &&
          !dispatchStatusAndCheckActive(
            TraceViewerV2LoadingStatus.STREAMING_DATA,
            isAbortRequested,
          )
        ) {
          return false;
        }
        const buffer = await loadCompressedTraceDataInternal(
          urlObj.toString(),
          fetchData,
          abortSignal,
        );
        if (isAbortRequested()) return false;

        if (!isRefetch) {
          dispatchLoadingStatus(TraceViewerV2LoadingStatus.PROCESSING_DATA);
        }
        // Yield once so the UI can paint `'Processing data'` (initial load) or
        // the pre-dispatched `'Loading more data…'` spinner (refetch, e.g. if
        // `fetch` resolved quickly or synchronously) before synchronous WASM
        // parsing runs.
        await yieldToEventLoop();

        if (isAbortRequested()) return false;
        invokeBeforeIngest?.();

        performance.mark('traceProcessStart');

        let dataPtr: number | undefined;
        try {
          dataPtr = traceviewerModule._malloc(buffer.byteLength);
          if (!dataPtr) {
            throw new Error('Failed to allocate WASM memory buffer');
          }
          traceviewerModule.HEAPU8.set(new Uint8Array(buffer), dataPtr);
          traceviewerModule.processCompressedTraceEvents(
            dataPtr,
            buffer.byteLength,
            timeRange,
          );
        } finally {
          if (dataPtr !== undefined && dataPtr !== 0) {
            traceviewerModule._free(dataPtr);
          }
        }
      }
    } else {
      if (
        isRefetch &&
        !dispatchStatusAndCheckActive(
          TraceViewerV2LoadingStatus.STREAMING_DATA,
          isAbortRequested,
        )
      ) {
        return false;
      }
      const jsonData = await loadJsonDataInternal(
        urlObj.toString(),
        fetchData,
        abortSignal,
      );
      if (isAbortRequested()) return false;

      if (!isTraceData(jsonData)) {
        console.error('File does not contain valid trace events.');
        settleNonIncrementalRefetchIfCurrent('fail');
        dispatchTerminalStatus(TraceViewerV2LoadingStatus.IDLE, {
          preserveDataUrl: true,
        });
        return true;
      }

      maybeDispatchDetailsReceivedEvent(jsonData);
      // Synchronous `detailsreceived` listeners may cancel or reset this load
      // before `PROCESSING_DATA` is dispatched.
      if (isAbortRequested()) return false;

      if (!isRefetch) {
        dispatchLoadingStatus(TraceViewerV2LoadingStatus.PROCESSING_DATA);
      }
      // Yield once so the UI can paint `'Processing data'` (initial load) or
      // the pre-dispatched `'Loading more data…'` spinner (refetch, e.g. if
      // `fetch` resolved quickly or synchronously) before synchronous WASM
      // parsing runs.
      await yieldToEventLoop();

      if (isAbortRequested()) return false;
      invokeBeforeIngest?.();

      performance.mark('traceProcessStart');

      const jsonMetadata =
        !isRefetch && onTraceMetadata
          ? extractJsonTraceMetadata(jsonData)
          : undefined;
      traceviewerModule.processTraceEvents(jsonData, timeRange);
      if (!isAbortRequested() && !isRefetch && onTraceMetadata) {
        onTraceMetadata(jsonMetadata ?? null);
      }
    }

    // Parsing can synchronously notify a listener that replaces this load.
    // Never report the old request's range to the replacement timeline.
    if (isAbortRequested()) return false;

    if (!isRefetch) {
      // Tell the timeline which explicit `start_time_ms`/`end_time_ms` range
      // an initial load asked for (no-op for unfiltered, full-session fast
      // mode, and `htv_window_ms` loads). A refetch does not need this because
      // the timeline asked for its time range.
      reportRequestedTimeRange(traceviewerModule, urlObj);
    }

    performance.mark('traceProcessEnd');
    performance.measure(
      'traceProcessingTime',
      'traceProcessStart',
      'traceProcessEnd',
    );

    // HEAPU8.length represents the total size of the WASM heap (the memory
    // reserved from the browser). Since ALLOW_MEMORY_GROWTH is enabled,
    // this value will effectively track the peak memory reservation reached
    // during processing. This is a good metric, but worth noting it might
    // differ from the actual active allocation size.
    window.wasmMemoryBytes = traceviewerModule.HEAPU8
      ? traceviewerModule.HEAPU8.length
      : 0;

    dispatchTerminalStatus(TraceViewerV2LoadingStatus.IDLE, {
      preserveDataUrl: true,
    });
    return true;
  } catch (e) {
    const superseded = isSuperseded();
    const mode: RefetchSettlementMode =
      isAbortRequested() || isAbortError(e) ? 'cancel' : 'fail';
    settleNonIncrementalRefetchIfCurrent(mode, superseded);
    if (isAbortRequested() || superseded) {
      return false;
    }
    if (isAbortError(e)) {
      dispatchTerminalStatus(TraceViewerV2LoadingStatus.IDLE, {
        preserveDataUrl: false,
      });
      return false;
    }
    console.error(`Error ${errorContext}:`, e);
    const errorMessage = e instanceof Error ? e.message : String(e);
    dispatchTerminalStatus(TraceViewerV2LoadingStatus.ERROR, {
      preserveDataUrl: true,
      statusOptions: {message: errorMessage},
    });
    return true;
  }
}

interface HandleFetchDataEventOptions {
  readonly event: CustomEvent<FetchDataEventDetail>;
  readonly getCurrentDataUrl: () => string | null;
  readonly traceviewerModule: TraceViewerV2Module;
  readonly isRefetchSuperseded: () => boolean;
  readonly abortSignal: AbortSignal;
  readonly createStreamWorker?: TraceStreamWorkerFactory;
  readonly clearActiveRefetch: () => void;
}

async function handleFetchDataEvent({
  event,
  getCurrentDataUrl,
  traceviewerModule,
  isRefetchSuperseded,
  abortSignal,
  createStreamWorker,
  clearActiveRefetch,
}: HandleFetchDataEventOptions): Promise<void> {
  const detail = event.detail;
  const initialDataUrl = getCurrentDataUrl();
  if (!initialDataUrl) {
    console.warn('Data URL not set, cannot fetch new data.');
    clearActiveRefetch();
    return;
  }

  const urlObj = new URL(initialDataUrl, window.location.href);
  urlObj.searchParams.delete('use_saved_result');
  propagateBrowserTraceOptions(urlObj);
  maybeApplyHtvParams(urlObj, traceviewerModule);
  const fastMode = sanitizeFastModeParam(urlObj);

  urlObj.searchParams.set(
    TRACE_VIEW_OPTION.START_TIME_MS,
    String(detail.start_time_ms),
  );
  urlObj.searchParams.set(
    TRACE_VIEW_OPTION.END_TIME_MS,
    String(detail.end_time_ms),
  );
  if (urlObj.searchParams.has(HTV_WINDOW_MS_PARAM)) {
    setHtvWindowMsParam(
      urlObj.searchParams,
      detail.start_time_ms,
      detail.end_time_ms,
    );
  }

  const isSuperseded = () =>
    initialDataUrl !== getCurrentDataUrl() || isRefetchSuperseded();
  await fetchAndProcessTraceData({
    urlObj,
    traceviewerModule,
    isAbortRequested: () =>
      abortSignal.aborted ||
      isSuperseded() ||
      traceviewerModule !== activeWasmModule,
    isSuperseded,
    abortSignal,
    timeRange: [detail.start_time_ms, detail.end_time_ms],
    isRefetch: true,
    fastMode,
    errorContext: 'fetching new data',
    createStreamWorker,
    onBeforeTerminalStatus: () => {
      clearActiveRefetch();
    },
  });
}

/**
 * Options for Trace Viewer v2 initialization.
 */
export declare interface TraceViewerV2Options {
  // Optional callback to execute when a file is successfully uploaded to the
  // application.
  onFileUploadedToXprof?: () => void;
  // Optional factory used to construct the dedicated trace-streaming Web
  // Worker during URL loads and zoom/pan refetches.
  createStreamWorker?: TraceStreamWorkerFactory;
  // If true, WebGPU renders to an offscreen texture and blits pixels to 2D canvas.
  offscreen?: boolean;
}

/**
 * Initializes the Trace Viewer v2 application.
 * This function sets up the necessary environment, including requesting a
 * WebGPU device, configuring a canvas for WebGPU rendering, and loading the
 * WebAssembly module for the trace viewer. It also exposes a method on the
 * returned module to load trace data from a JSON URL. This is the main entry
 * point for the Trace Viewer v2.
 *
 * @param options Options for configuring the Trace Viewer v2 module.
 * @return A promise that resolves with the initialized TraceViewerV2Module, or
 *     null if initialization fails.
 */
export async function traceViewerV2Main(
  options?: TraceViewerV2Options,
): Promise<TraceViewerV2Module | null> {
  // Shut down any existing WASM application and clean up event listeners
  // before starting a new one. This prevents leaking resources and having
  // multiple active instances fighting for the canvas or processing duplicate
  // events.
  shutdownTraceViewerV2();

  // Define getFeatureFlag on window so C++ can access it during initialization
  // before the WASM module fully loads.
  window.getFeatureFlag = (name: string): boolean => {
    // TODO(b/498744795): Now only supports boolean flags (true/false).
    // Will be extended in the future.
    try {
      const value = window.localStorage.getItem(`xprof_ff_${name}`);
      if (value !== null) {
        return value === 'true';
      }
    } catch (e) {
      // Handle potential SecurityError when accessing localStorage.
      console.warn(`Failed to read feature flag ${name} from localStorage:`, e);
    }
    // If the flag is not in local storage, use the default value.
    return getDefaultFeatureFlag(name);
  };

  let traceviewerModule: TraceViewerV2Module | null = null;
  let currentDataUrl: string | null = null;
  let currentDataUrlHadExplicitTimeFilter = false;
  let currentLoadingPromise: Promise<void> | null = null;
  let currentLoadingIsKeepOldView = false;
  let currentStreamWorkerFactory: TraceStreamWorkerFactory | undefined =
    options?.createStreamWorker;
  let fullTraceLoaded = false;
  let activeLoadId = 0;
  let activeRefetchId = 0;
  let activeSearchId = 0;
  let hasLoadedDataset = false;
  let currentTraceMetadata: JsonTraceMetadata | null = null;

  try {
    traceviewerModule = await initGpuAndStartWasmApp(options);
    traceviewerModule.getFeatureFlag = window.getFeatureFlag;
    activeWasmModule = traceviewerModule;
  } catch (e) {
    const errorMessage = e instanceof Error ? e.message : String(e);
    console.error('Application Initialization Failed:', e);
    dispatchLoadingStatus(TraceViewerV2LoadingStatus.ERROR, {
      message: errorMessage,
    });
    return null;
  }

  // Advances `activeWasmIncrementalSessionId` to disable any superseded async
  // loop's delayed `settleIncrementalIfCurrent()`, so active WASM incremental
  // buffers must be cancelled synchronously when
  // `hadActiveRequest || forceCancelIncremental`. Synchronous `AbortSignal`
  // listeners run during `.abort()` and may shut down, replace, or start a new
  // load/reset on this module, so `isActive` checks both module liveness and
  // `clearLoadId === activeLoadId` afterward.
  //
  // When `preserveCachedTrace` is provided, in-flight requests are aborted
  // while keeping the cached full-session trace intact and updating the active
  // URL/time-filter metadata for a local viewport update.
  const cancelAndClearLoaderState = ({
    forceCancelIncremental = false,
    preserveCachedTrace,
  }: {
    readonly forceCancelIncremental?: boolean;
    readonly preserveCachedTrace?: PreservedCachedTraceState;
  } = {}): {readonly isActive: boolean; readonly hadActiveRequest: boolean} => {
    if (traceviewerModule !== activeWasmModule) {
      return {isActive: false, hadActiveRequest: false};
    }
    const loadController = activeLoadAbortController;
    const refetchController = activeRefetchAbortController;
    const searchController = activeSearchAbortController;
    const hadActiveRequest =
      loadController !== null || refetchController !== null;
    activeLoadAbortController = null;
    activeRefetchAbortController = null;
    activeSearchAbortController = null;
    const clearLoadId = ++activeLoadId;
    ++activeRefetchId;
    ++activeWasmIncrementalSessionId;
    currentDataUrl = preserveCachedTrace ? preserveCachedTrace.url : null;
    currentDataUrlHadExplicitTimeFilter = preserveCachedTrace
      ? preserveCachedTrace.hasTimeFilter
      : false;
    currentLoadingPromise = null;
    currentLoadingIsKeepOldView = false;
    if (!preserveCachedTrace) {
      // NOMUTANTS(SBR): Releases any per-load worker factory on upload/reset;
      // loadTraceData overwrites it immediately on new loads.
      currentStreamWorkerFactory = options?.createStreamWorker;
      fullTraceLoaded = false;
      currentTraceMetadata = null;
      clearCachedFullTrace();
    }
    loadController?.abort();
    refetchController?.abort();
    searchController?.abort();
    const isActive =
      traceviewerModule === activeWasmModule && clearLoadId === activeLoadId;
    if ((hadActiveRequest || forceCancelIncremental) && isActive) {
      traceviewerModule.cancelIncrementalTraceEvents?.();
    }
    return {isActive, hadActiveRequest};
  };

  /**
   * Returns true when `request` only adds, updates, or clears client-side
   * `start_time_ms`/`end_time_ms` filters on the already-loaded full session
   * and can update the viewport locally without a backend round-trip.
   */
  const canReuseCachedFullSession = (
    request: ParsedTraceLoadRequest,
  ): boolean => {
    if (!request.canUseFastFullSession || activeLoadAbortController !== null) {
      return false;
    }
    const isTimeFilterChange =
      request.hasTimeParam || currentDataUrlHadExplicitTimeFilter;
    if (!isTimeFilterChange || shouldBypassOpfsCache(request.urlObj)) {
      return false;
    }
    const matchesLoadedSession =
      cachedFullTraceUrl ===
      getCanonicalTraceCacheKey(request.urlObj, request.fastMode);
    const hasCachedTraceData =
      fullTraceLoaded ||
      traceviewerModule.hasCachedTraceEventsIncremental?.() === true ||
      cachedFullTraceFrames !== null;
    return matchesLoadedSession && hasCachedTraceData;
  };

  setupFileInputHandler(traceviewerModule, {
    beginUpload: () => {
      const {isActive, hadActiveRequest} = cancelAndClearLoaderState();
      if (!isActive) {
        return {isCancelled: () => true};
      }
      htvState.reset();
      const uploadLoadId = ++activeLoadId;
      if (hasLoadedDataset) {
        traceviewerModule.resetIncrementalTraceEvents?.();
        traceviewerModule.ResetDataset?.();
        hasLoadedDataset = false;
      }
      if (hadActiveRequest) {
        dispatchLoadingStatus(TraceViewerV2LoadingStatus.IDLE);
      }
      return {
        isCancelled: () =>
          uploadLoadId !== activeLoadId ||
          traceviewerModule !== activeWasmModule,
      };
    },
    onFileProcessed: (metadata) => {
      currentTraceMetadata = metadata;
      hasLoadedDataset = true;
      options?.onFileUploadedToXprof?.();
    },
  });

  const resizeObserver = new ResizeObserver(() => {
    if (traceviewerModule?.canvas) {
      requestAnimationFrame(() => {
        // We use clientWidth/clientHeight to get the logical (CSS) pixel size
        // of the canvas element.
        const width = traceviewerModule.canvas.clientWidth;
        const height = traceviewerModule.canvas.clientHeight;
        if (width === 0 || height === 0) {
          return;
        }
        const dpr = window.devicePixelRatio;
        traceviewerModule.application.instance().resize(dpr, width, height);
      });
    }
  });
  resizeObserver.observe(traceviewerModule.canvas);
  // Track the resize observer to disconnect it on shutdown if needed. For now
  // it's tied to the canvas element.

  // Loads a trace from a URL. With `keepOldView`, the current dataset stays
  // shown until the new trace has downloaded (see `beforeIngest`).
  const loadTrace = (
    url: string,
    loadOptions?: LoadTraceDataOptions,
    {
      keepOldView = false,
      onSuccess,
      onFailure,
    }: {
      readonly keepOldView?: boolean;
      readonly onSuccess?: () => void;
      readonly onFailure?: () => void;
    } = {},
  ): Promise<void> => {
    if (traceviewerModule !== activeWasmModule) {
      return Promise.resolve();
    }
    if (
      !keepOldView &&
      !currentLoadingIsKeepOldView &&
      url === currentDataUrl &&
      currentLoadingPromise
    ) {
      return currentLoadingPromise;
    }
    const previousLoadOptions = prepareHtvStateForLoad(
      url,
      loadOptions,
      keepOldView,
    );

    const {request: parsedRequest, error: urlParseError} =
      parseTraceLoadRequest(url, traceviewerModule);
    if (
      !keepOldView &&
      parsedRequest !== undefined &&
      canReuseCachedFullSession(parsedRequest)
    ) {
      const {hasTimeParam, activeTimeFilter} = parsedRequest;
      const {isActive, hadActiveRequest} = cancelAndClearLoaderState({
        preserveCachedTrace: {url, hasTimeFilter: hasTimeParam},
      });
      if (!isActive) return Promise.resolve();
      htvState.setLoadOptions(loadOptions ?? previousLoadOptions);
      if (hadActiveRequest && activeTimeFilter !== undefined) {
        traceviewerModule.restoreFullTraceOverviewIfAvailable?.();
      }
      applyExplicitTimeFilterToViewport(traceviewerModule, activeTimeFilter);
      onSuccess?.();
      dispatchLoadingStatus(TraceViewerV2LoadingStatus.IDLE);
      return Promise.resolve();
    }

    const preservedForKeepOldView =
      keepOldView && currentDataUrl !== null
        ? {
            url: currentDataUrl,
            hasTimeFilter: currentDataUrlHadExplicitTimeFilter,
          }
        : undefined;
    if (
      !cancelAndClearLoaderState({
        preserveCachedTrace: preservedForKeepOldView,
      }).isActive
    ) {
      return Promise.resolve();
    }
    const loadId = ++activeLoadId;
    const loadAbortController = new AbortController();
    activeLoadAbortController = loadAbortController;
    currentDataUrl = url;
    const streamWorkerFactory =
      loadOptions?.createStreamWorker ?? options?.createStreamWorker;
    currentStreamWorkerFactory = streamWorkerFactory;
    const resetDataset = () => {
      if (keepOldView) {
        fullTraceLoaded = false;
        currentTraceMetadata = null;
        clearCachedFullTrace();
        currentDataUrlHadExplicitTimeFilter = false;
      }
      traceviewerModule.resetIncrementalTraceEvents?.();
      if (keepOldView && traceviewerModule.ResetDatasetPreservingTrackState) {
        traceviewerModule.ResetDatasetPreservingTrackState();
      } else {
        traceviewerModule.ResetDataset?.();
      }
    };
    const reload = new KeepOldViewReload(
      keepOldView,
      resetDataset,
      onSuccess,
      onFailure,
    );
    if (hasLoadedDataset && !keepOldView) {
      resetDataset();
    }
    hasLoadedDataset = true;

    let settled = false;
    let completed = false;
    const isLoadSuperseded = () =>
      loadId !== activeLoadId || url !== currentDataUrl;
    const settleActiveLoad = ({
      preserveDataUrl,
    }: {
      readonly preserveDataUrl: boolean;
    }): void => {
      if (settled) {
        return;
      }
      settled = true;
      if (activeLoadAbortController === loadAbortController) {
        activeLoadAbortController = null;
      }
      if (loadId === activeLoadId) {
        currentLoadingPromise = null;
        currentLoadingIsKeepOldView = false;
        if (!preserveDataUrl && !reload.isOldViewStillShown()) {
          currentDataUrl = null;
        }
      }
    };
    let resolveLoading = () => {};
    let rejectLoading: (reason?: unknown) => void = () => {};
    const loadingPromise = new Promise<void>((resolve, reject) => {
      resolveLoading = resolve;
      rejectLoading = reject;
    });
    currentLoadingPromise = loadingPromise;
    currentLoadingIsKeepOldView = keepOldView;

    void (async () => {
      try {
        if (parsedRequest === undefined) {
          console.error('Invalid URL:', url, urlParseError);
          const errorMessage = (urlParseError as Error).message;
          settleActiveLoad({preserveDataUrl: false});
          reload.failIfIncomplete();
          dispatchLoadingStatus(TraceViewerV2LoadingStatus.ERROR, {
            message: errorMessage,
          });
          return;
        }
        const {
          urlObj,
          fastMode,
          isPb,
          hasTimeParam,
          activeTimeFilter,
          canUseFastFullSession,
        } = parsedRequest;
        let {explicitResolution} = parsedRequest;
        if (!keepOldView) {
          currentDataUrlHadExplicitTimeFilter = hasTimeParam;
        }
        const clientTimeFilter =
          canUseFastFullSession && !keepOldView ? activeTimeFilter : undefined;
        if (
          keepOldView &&
          (urlObj.searchParams.has(HTV_LOAD_PARAM) ||
            urlObj.searchParams.has(HTV_WINDOW_MS_PARAM))
        ) {
          // HTV click-to-load uses `htv_window_ms` rather than stale deep-link
          // view_start/view_end or start_time_ms/end_time_ms from the initial URL.
          urlObj.searchParams.delete(VIEW_START);
          urlObj.searchParams.delete(VIEW_END);
          urlObj.searchParams.delete(TRACE_VIEW_OPTION.START_TIME_MS);
          urlObj.searchParams.delete(TRACE_VIEW_OPTION.END_TIME_MS);
        }
        if (canUseFastFullSession) {
          urlObj.searchParams.delete(TRACE_VIEW_OPTION.START_TIME_MS);
          urlObj.searchParams.delete(TRACE_VIEW_OPTION.END_TIME_MS);
          explicitResolution = 0;
          urlObj.searchParams.set(TRACE_VIEW_OPTION.RESOLUTION, '0');
        }

        const timeRangeFromUrl = getTimeRangeFromUrl(urlObj);
        const usesFullSessionIncrementalPb =
          explicitResolution === 0 &&
          isPb &&
          supportsIncrementalTraceEvents(traceviewerModule);
        if (timeRangeFromUrl && !usesFullSessionIncrementalPb) {
          expandUrlTimeRange(urlObj, timeRangeFromUrl);
        }

        traceviewerModule.application.instance().restoreSavedTrackOrder?.();

        completed = await fetchAndProcessTraceData({
          urlObj,
          traceviewerModule,
          isAbortRequested: () =>
            loadAbortController.signal.aborted ||
            isLoadSuperseded() ||
            traceviewerModule !== activeWasmModule,
          isSuperseded: isLoadSuperseded,
          abortSignal: loadAbortController.signal,
          timeRange: timeRangeFromUrl,
          fastMode,
          errorContext: 'loading data',
          fetchData: loadOptions?.fetchData,
          createStreamWorker: streamWorkerFactory,
          onFullTraceLoaded: () => {
            fullTraceLoaded = true;
          },
          onTraceMetadata: isPb
            ? undefined
            : (metadata) => {
                currentTraceMetadata = metadata;
              },
          beforeIngest: keepOldView
            ? () => {
                reload.beforeIngest();
              }
            : undefined,
          onBeforeTerminalStatus: ({preserveDataUrl, status}) => {
            settleActiveLoad({preserveDataUrl});
            if (
              loadId !== activeLoadId ||
              traceviewerModule !== activeWasmModule
            ) {
              return;
            }
            if (
              status === TraceViewerV2LoadingStatus.IDLE &&
              preserveDataUrl &&
              !reload.isOldViewStillShown()
            ) {
              if (
                clientTimeFilter !== undefined &&
                timeRangeFromUrl === undefined
              ) {
                applyExplicitTimeFilterToViewport(
                  traceviewerModule,
                  clientTimeFilter,
                );
              }
              reload.succeed();
            } else {
              reload.failIfIncomplete();
            }
          },
        });
      } finally {
        settleActiveLoad({preserveDataUrl: completed});
        if (loadId === activeLoadId && traceviewerModule === activeWasmModule) {
          reload.failIfIncomplete();
        }
      }
    })().then(resolveLoading, rejectLoading);

    return loadingPromise;
  };
  traceviewerModule.loadTraceData = (url, loadOptions) =>
    loadTrace(url, loadOptions);

  traceviewerModule.loadSearchResults = async (url: string) => {
    if (traceviewerModule !== activeWasmModule) {
      return;
    }
    const loadId = activeLoadId;
    const searchId = ++activeSearchId;
    const previousSearchController = activeSearchAbortController;
    activeSearchAbortController = null;
    previousSearchController?.abort();
    if (
      traceviewerModule !== activeWasmModule ||
      loadId !== activeLoadId ||
      searchId !== activeSearchId
    ) {
      return;
    }
    const searchAbortController = new AbortController();
    activeSearchAbortController = searchAbortController;
    const isSearchStale = () =>
      searchAbortController.signal.aborted ||
      searchId !== activeSearchId ||
      loadId !== activeLoadId ||
      traceviewerModule !== activeWasmModule;

    try {
      let urlObj: URL;
      try {
        urlObj = new URL(url, window.location.href);
        propagateBrowserTraceOptions(urlObj);
      } catch (e) {
        console.error('Invalid URL for search results:', url, e);
        return;
      }

      if (
        urlObj.pathname.endsWith('.pb') ||
        urlObj.searchParams.get('format') === 'pb'
      ) {
        const buffer = await loadCompressedTraceDataInternal(
          urlObj.toString(),
          undefined,
          searchAbortController.signal,
        );
        if (isSearchStale()) {
          return;
        }
        traceviewerModule.setCompressedSearchResultsInWasm(
          new Uint8Array(buffer),
        );
      } else {
        const jsonData = (await loadJsonDataInternal(
          urlObj.toString(),
          undefined,
          searchAbortController.signal,
        )) as Record<string, unknown>;
        if (isSearchStale()) {
          return;
        }
        // Mirror the legacy behavior: gently default to an empty array if
        // traceEvents is missing so that the WASM module can safely clear out
        // any previous search results.
        const normalizedData: TraceData = {
          ...jsonData,
          traceEvents: Array.isArray(jsonData?.['traceEvents'])
            ? (jsonData['traceEvents'] as Array<{[key: string]: unknown}>)
            : [],
        };
        traceviewerModule.setSearchResultsInWasm(normalizedData);
      }
    } catch (e) {
      if (isSearchStale() || isAbortError(e)) {
        return;
      }
      console.error('Error loading search results:', e);
      throw e;
    } finally {
      if (activeSearchAbortController === searchAbortController) {
        activeSearchAbortController = null;
      }
    }
  };

  traceviewerModule.getTraceMetadata = () => currentTraceMetadata;

  traceviewerModule.resetDataset = () => {
    if (!cancelAndClearLoaderState({forceCancelIncremental: true}).isActive) {
      return;
    }
    htvState.reset();
    hasLoadedDataset = false;
    traceviewerModule.resetIncrementalTraceEvents?.();
    traceviewerModule.ResetDataset?.();
    dispatchLoadingStatus(TraceViewerV2LoadingStatus.IDLE);
  };

  registerWindowListener(CANCEL_FETCH_DATA_EVENT_NAME, () => {
    const loadId = activeLoadId;
    const refetchId = ++activeRefetchId;
    const refetchController = activeRefetchAbortController;
    const hadInFlightRefetch = refetchController !== null;
    activeRefetchAbortController = null;
    refetchController?.abort();
    if (
      hadInFlightRefetch &&
      traceviewerModule === activeWasmModule &&
      loadId === activeLoadId &&
      refetchId === activeRefetchId
    ) {
      ++activeWasmIncrementalSessionId;
      traceviewerModule.cancelIncrementalTraceEvents?.();
      dispatchLoadingStatus(TraceViewerV2LoadingStatus.IDLE);
    }
  });

  registerWindowListener(FETCH_DATA_EVENT_NAME, (event: Event) => {
    if (
      !isFetchDataEvent(event) ||
      !hasValidFetchRange(event.detail) ||
      fullTraceLoaded ||
      activeLoadAbortController !== null
    ) {
      return;
    }
    const loadId = activeLoadId;
    const refetchId = ++activeRefetchId;
    const previousRefetchController = activeRefetchAbortController;
    activeRefetchAbortController = null;
    if (previousRefetchController !== null) {
      // Invalidate the superseded refetch's session immediately so its
      // delayed cancellation cannot clear Timeline's loading flags for the new
      // refetch before the new refetch starts its own WASM session.
      ++activeWasmIncrementalSessionId;
      previousRefetchController.abort();
    }
    if (
      traceviewerModule !== activeWasmModule ||
      loadId !== activeLoadId ||
      refetchId !== activeRefetchId
    ) {
      return;
    }
    const refetchAbortController = new AbortController();
    activeRefetchAbortController = refetchAbortController;
    const clearActiveRefetch = (): void => {
      if (activeRefetchAbortController === refetchAbortController) {
        activeRefetchAbortController = null;
      }
    };
    void handleFetchDataEvent({
      event,
      getCurrentDataUrl: () => currentDataUrl,
      traceviewerModule,
      isRefetchSuperseded: () => refetchId !== activeRefetchId,
      abortSignal: refetchAbortController.signal,
      createStreamWorker: currentStreamWorkerFactory,
      clearActiveRefetch,
    }).finally(clearActiveRefetch);
  });

  registerWindowListener(HTV_LOAD_TRACK_EVENT_NAME, (event: Event) => {
    if (
      !isHtvLoadTrackEvent(event) ||
      htvState.sourceUrl === undefined ||
      !isHtvEnabled(traceviewerModule)
    ) {
      return;
    }
    htvState.addTrack(event.detail);
    // WASM dispatches this event while it draws the timeline, so the reload,
    // which resets the timeline, waits until that frame returns.
    htvState.scheduleReload((url, snapshot) => {
      if (traceviewerModule !== activeWasmModule) {
        return;
      }
      // Reloads the trace with the new tracks while the current ones stay
      // shown (`loadTrace` cancels any superseded in-flight load while keeping
      // cached full-session state), then restores the visible range on success.
      void loadTrace(url, htvState.loadOptions, {
        keepOldView: true,
        onSuccess: () => {
          const committedWindow = htvState.commit(snapshot);
          if (committedWindow !== undefined) {
            traceviewerModule.application
              .instance()
              .setVisibleRange?.(
                committedWindow[0] * 1000,
                committedWindow[1] * 1000,
              );
          }
        },
        onFailure: () => {
          htvState.rollback(snapshot);
        },
      });
    });
  });

  return traceviewerModule;
}
