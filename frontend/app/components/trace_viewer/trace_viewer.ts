import 'org_xprof/frontend/app/common/interfaces/window';

import {PlatformLocation} from '@angular/common';
import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  computed,
  inject,
  Injector,
  OnDestroy,
  OnInit,
  signal,
  TemplateRef,
  ViewChild,
} from '@angular/core';
import {MatDialog, MatDialogRef} from '@angular/material/dialog';
import {ActivatedRoute, Router} from '@angular/router';
import {Store} from '@ngrx/store';
import {
  combineLatest,
  defer,
  Observable,
  of,
  ReplaySubject,
  Subject,
} from 'rxjs';
import {
  catchError,
  debounceTime,
  distinctUntilChanged,
  filter,
  finalize,
  map,
  switchMap,
  takeUntil,
  withLatestFrom,
} from 'rxjs/operators';

import {
  ALL_HOSTS,
  API_PREFIX,
  LLO_DEBUG_TAG,
  PLUGIN_NAME,
} from 'org_xprof/frontend/app/common/constants/constants';
import {HostMetadata} from 'org_xprof/frontend/app/common/interfaces/hosts';
import {NavigationEvent} from 'org_xprof/frontend/app/common/interfaces/navigation_event';
import {
  getGm3QueryParamOverride,
  GM3_QUERY_PARAM,
} from 'org_xprof/frontend/app/common/utils/gm3_flag';
import {
  escapeHtml,
  getKernelViewerLink,
} from 'org_xprof/frontend/app/common/utils/utils';
import {
  COLOR_PALETTE_ONBOARDING_STEP_ID,
  type EntrySelectedEventDetail,
  type EventsSelectedEventDetail,
  HloNeighborPreviews,
  type SelectedEvent,
  type SelectedEventProperty,
  TraceViewerContainer,
} from 'org_xprof/frontend/app/components/trace_viewer_container/trace_viewer_container';
import {
  FeatureFlag,
  getFeatureFlags,
  getStoredFeatureFlag,
  saveFeatureFlag,
} from 'org_xprof/frontend/app/components/trace_viewer_v2/feature_flags';
import {
  buildOpCategoryLegendItems,
  extractOpNameCategoriesFromHloStats,
  isDarkTracePaletteName,
  OP_CATEGORY_COLORING_FLAG_ID,
  type OpCategoryLegendItem,
  type OpNameCategoryMapping,
  resolveOpCategoryColoringEnabled,
} from 'org_xprof/frontend/app/components/trace_viewer_v2/op_category_coloring';
import {
  DETAILS_RECEIVED_EVENT_NAME,
  filterSupportedDetails,
  getTraceDetailDefaultValue,
  isDetailsReceivedEvent,
  isLoadingStatusUpdateEvent,
  LOADING_STATUS_UPDATE_EVENT_NAME,
  TraceData as MainTraceData,
  SearchEventsEventDetail,
  shutdownTraceViewerV2,
  TRACE_DETAIL_OPTIONS,
  TraceDetailKey,
  TraceDetails,
  TraceViewerV2LoadingStatus,
  traceViewerV2Main,
  TraceViewerV2Module,
} from 'org_xprof/frontend/app/components/trace_viewer_v2/main';
import {
  HLO_MODULE,
  HLO_MODULE_ID,
  HLO_OP,
  PROGRAM_ID,
} from 'org_xprof/frontend/app/components/trace_viewer_v2/trace_helper/event_args_keys';
import {DataServiceV2} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2';
import {SOURCE_CODE_SERVICE_INTERFACE_TOKEN} from 'org_xprof/frontend/app/services/source_code_service/source_code_service_interface';
import {
  getCurrentRun,
  getHostsState,
  getRunToolsMap,
  getTagsState,
} from 'org_xprof/frontend/app/store/selectors';
import {
  COLOR_PALETTE_STORAGE_KEY,
  COLOR_PALETTES,
  CUSTOM_CALL_HLO_CATEGORY,
  CUSTOM_COLORS_STORAGE_KEY,
  CUSTOM_PALETTE_NAME,
  DEFAULT_COLLAPSED_TRACK_MAX_EXPANDED_LEVELS,
  DEFAULT_COLLAPSED_TRACK_NAMES,
  DEFAULT_PALETTE,
  DEFAULT_PALETTE_BACKGROUND,
  ENABLE_FAST_MODE_KEY,
  FILTER_CONFIG,
  FILTER_FIELD_EVENT_DURATION,
  FILTER_FIELDS,
  FILTER_OPERATORS,
  FILTER_PROPERTY_SEPARATOR,
  FILTER_SEPARATOR,
  getConnectedStepGroupLinkText,
  getSingleStepGroupLinkText,
  HLO_OP_STATS_TOOL_NAME,
  KERNEL_VIEWER_TOOL_NAME,
  NAV_KEYBOARD_ACCELERATION_STORAGE_KEY,
  NAV_KEYBOARD_ZOOM_SPEED_STORAGE_KEY,
  NAV_PAN_SPEED_STORAGE_KEY,
  NAV_SMOOTH_NAVIGATION_STORAGE_KEY,
  NAV_WHEEL_ZOOM_SPEED_STORAGE_KEY,
  PALETTE_BACKGROUNDS,
  PALETTE_PREVIEWS,
  ROOFLINE_MODEL_TOOL_NAME,
  SettingsTab,
  SIDE_PANEL_FLAG_ID,
  STACK_TRACE_TOOL_NAME,
  TRACE_VIEWER_TOOL_NAME,
  USE_TRACE_VIEWER_V2_KEY,
} from './constants';
import {FilterInput} from './filter_input';
import {AdjacentNodesResponse} from './interfaces';
import {
  FilterChangeEvent,
  FilterEntry,
  FilterFieldCategory,
  FilterOperatorType,
  FilterRemoveEvent,
  FlowCategory,
  StackFrame,
  TraceEventFilter,
  TraceFilters,
} from './trace_viewer_typings';
import {
  EventDetails,
  extractFastModeFromQueryParams,
  extractProcessFilterDeviceName,
  getEventDetailsArgs,
  getEventDetailsCacheKey,
  getProcessMappingsFromWasm,
  getProcessNamesFromWasm,
  groupProcessNamesByHost,
  isInvalidHloModule,
  isSparseCoreOpTrack,
  parseEventDetails,
  parseEventsSelectedData,
  parseProcessesListMessage,
  RawTraceEvent,
  resolveHloLinkModule,
  resolveHloModule,
  resolveSidePanelEnabled,
  resolveUseTraceViewerV2,
  sanitizeUid,
  stripProgramIdSuffix,
} from './utils';

interface TraceData {
  traceEvents?: RawTraceEvent[];
  stackFrames?: {[id: string]: StackFrame};
  [key: string]: unknown;
}

/**
 * Represents a selected event in the trace viewer, extending the base
 * SelectedEvent with HLO and process metadata.
 */
export interface TraceViewerSelectedEvent extends SelectedEvent {
  hloModule?: string;
  hloOpName?: string;
  args?: Record<string, unknown>;
  pid?: number;
  uid?: string;
  [key: string]: unknown;
}

/**
 * An interface extending `FeatureFlag` to include the current boolean value
 * of the feature flag. This is used within the TraceViewer component to manage
 * and display feature flags, allowing users to toggle them and persist their
 * state in local storage.
 */
export declare interface FeatureFlagWithValue extends FeatureFlag {
  value: boolean;
}

function isAdjacentNodesResponse(data: unknown): data is AdjacentNodesResponse {
  if (typeof data !== 'object' || data === null) {
    return false;
  }
  const dict = data as Record<string, unknown>;
  return (
    Array.isArray(dict['operand_names']) &&
    Array.isArray(dict['consumer_names'])
  );
}

/** The name of the event triggered when a trace event is selected. */
export const EVENT_SELECTED_EVENT_NAME = 'eventselected';

const DEFAULT_EVENT_DETAIL_COLUMNS = Object.freeze(['property', 'value']);
const MAX_MULTI_HOST_COUNT = 10;

function parseHostsList(hosts: unknown): string[] {
  if (typeof hosts === 'string') {
    return hosts
      .split(',')
      .map((h) => h.trim())
      .filter(Boolean);
  }
  return Array.isArray(hosts) ? hosts : [];
}

function formatHostsParam(hosts: readonly string[]): string {
  return hosts.slice(0, MAX_MULTI_HOST_COUNT).join(',');
}

function resolveHostsFromFilter(
  hostFilterEntry: FilterEntry,
  hostList: readonly string[],
): string[] {
  if (hostFilterEntry.operator.value === FilterOperatorType.EXACT) {
    return parseHostsList(hostFilterEntry.value).sort();
  }
  if (
    hostFilterEntry.operator.value === FilterOperatorType.REGEX &&
    hostFilterEntry.value
  ) {
    try {
      const regex = new RegExp(hostFilterEntry.value);
      return hostList.filter((hostname) => regex.test(hostname)).sort();
    } catch {
      // Treat malformed regex patterns as matching no hosts while the user
      // finishes editing the filter expression.
      return [];
    }
  }
  return [];
}

function loadFeatureFlagsFromStorage(): FeatureFlagWithValue[] {
  return getFeatureFlags().map(
    (flag): FeatureFlagWithValue => ({
      ...flag,
      value: getStoredFeatureFlag(flag.id),
    }),
  );
}

/**
 * Flags that a `true` or `false` query parameter of the same name overrides,
 * e.g. `?enable_right_side_panel=false`.
 */
const QUERY_OVERRIDABLE_FLAG_IDS: ReadonlySet<string> = new Set([
  'use_pb',
  'enable_right_side_panel',
  GM3_QUERY_PARAM,
  OP_CATEGORY_COLORING_FLAG_ID,
]);

/**
 * Loads the feature flags as the Settings show them: with the value that the
 * page uses, which is the one of the query parameter for a flag that the URL
 * overrides.
 */
function loadFeatureFlagsForSettings(): FeatureFlagWithValue[] {
  const searchParams = new URLSearchParams(window.location.search);
  return loadFeatureFlagsFromStorage().map((flag) => {
    if (!QUERY_OVERRIDABLE_FLAG_IDS.has(flag.id)) return flag;
    // Only enable_gm3 falls back to window.parent.location.search at runtime.
    const override =
      flag.id === GM3_QUERY_PARAM
        ? getGm3QueryParamOverride()
        : searchParams.getAll(flag.id).pop();
    if (override !== 'true' && override !== 'false') return flag;
    return {...flag, value: override === 'true'};
  });
}

function removeQueryParamsFromWindow(
  targetWindow: Window,
  names: readonly string[],
): void {
  const url = new URL(targetWindow.location.href);
  const present = names.filter((name) => url.searchParams.has(name));
  if (present.length === 0) return;
  for (const name of present) {
    url.searchParams.delete(name);
  }
  targetWindow.history.replaceState(
    targetWindow.history.state,
    '',
    url.toString(),
  );
}

/**
 * Removes the given query parameters from the URL of the page, and also
 * clears `enable_gm3` from `window.parent` when running in a same-origin
 * iframe.
 */
function removeQueryParams(names: readonly string[]): void {
  removeQueryParamsFromWindow(window, names);
  const parentNames = names.filter((name) => name === GM3_QUERY_PARAM);
  if (parentNames.length === 0) return;
  try {
    if (window.parent && window.parent !== window) {
      removeQueryParamsFromWindow(window.parent, parentNames);
    }
  } catch {
    // Ignore cross-origin parent frame access failures.
  }
}

function getDefaultSmoothNavigation(): boolean {
  try {
    return !(
      window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches ?? false
    );
  } catch {
    return true;
  }
}

/** A trace viewer component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,
  standalone: false,
  selector: 'trace-viewer',
  templateUrl: './trace_viewer.ng.html',
  styleUrls: ['./trace_viewer.scss'],
})
export class TraceViewer implements OnInit, AfterViewInit, OnDestroy {
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly datasetReset = new Subject<void>();
  private isDestroyed = false;
  private isInitializing = false;
  private navigationEvent: NavigationEvent = {};
  private readonly injector = inject(Injector);
  private readonly store = inject(Store<{}>);
  private readonly dialog = inject(MatDialog);
  private readonly router = inject(Router);
  private readonly dataService = inject(DataServiceV2);
  private readonly platformLocation = inject(PlatformLocation);
  private readonly route = inject(ActivatedRoute);

  url = '';
  sessionId = '';
  /**
   * ID of the session the comments of the trace belong to, or an empty string
   * for a trace without a session, which has no comments.
   */
  commentsSessionId = '';
  pathPrefix = '';
  sourceCodeServiceIsAvailable = false;
  hostList: string[] = [];
  private tags: string[] = [];
  private readonly routeRun = signal('');
  private readonly currentRun = this.store.selectSignal(getCurrentRun);
  private readonly runToolsMap = this.store.selectSignal(getRunToolsMap);
  private readonly hasGraphViewerTool = computed(() => {
    const run: string = this.routeRun() || this.currentRun();
    const tools: readonly string[] | undefined = this.runToolsMap()?.[run];
    if (!Array.isArray(tools)) return false;
    return tools.some((tool: string) => tool.startsWith('graph_viewer'));
  });

  get hloDependencyArrowsAvailable(): boolean {
    return !this.isUploadMode && this.hasGraphViewerTool();
  }
  enableFastMode = extractFastModeFromQueryParams({
    searchParams: this.dataService.getSearchParams?.(),
  });
  useTraceViewerV2 = resolveUseTraceViewerV2(
    this.dataService.getSearchParams?.()?.get(USE_TRACE_VIEWER_V2_KEY) ??
      new URLSearchParams(window.location.search).get(USE_TRACE_VIEWER_V2_KEY),
    {enableFastMode: this.enableFastMode, defaultWhenUnset: false},
  );
  // The last value of a repeated query param wins.
  sidePanelEnabled = resolveSidePanelEnabled(
    this.dataService.getSearchParams?.()?.getAll(SIDE_PANEL_FLAG_ID).pop() ??
      new URLSearchParams(window.location.search)
        .getAll(SIDE_PANEL_FLAG_ID)
        .pop(),
  );
  opCategoryColoringEnabled = resolveOpCategoryColoringEnabled(
    this.dataService
      .getSearchParams?.()
      ?.getAll(OP_CATEGORY_COLORING_FLAG_ID)
      .pop() ??
      new URLSearchParams(window.location.search)
        .getAll(OP_CATEGORY_COLORING_FLAG_ID)
        .pop(),
  );
  opCategoryLegendItems: readonly OpCategoryLegendItem[] = [];
  private appliedDarkPalette = false;
  private hasOpCategoryMapping = false;
  private activeOpCategoryCacheKey = '';
  private cachedOpCategorySessionKey = '';
  private readonly opNameCategoriesCache = new Map<
    string,
    OpNameCategoryMapping
  >();
  private readonly pendingOpCategoryFetches = new Set<string>();

  get isDarkSelectedPalette(): boolean {
    return this.appliedDarkPalette;
  }
  activeRightSidePanelTab: string | null = null;
  traceViewerModule: TraceViewerV2Module | null = null;
  selectedEvent: SelectedEvent | null = null;
  hoveredEventArgs: Record<string, string> | null = null;
  selectedEventProperties: SelectedEventProperty[] = [];
  eventDetailColumns = [...DEFAULT_EVENT_DETAIL_COLUMNS];

  selectionStartFormat?: string;
  selectionExtentFormat?: string;
  private readonly eventArgsCache = new Map<string, EventDetails>();
  private readonly hloAdjacentNodesCache = new Map<
    string,
    AdjacentNodesResponse
  >();
  private readonly neighborPreviews = new HloNeighborPreviews();
  private readonly pendingAdjacentNodesFetches = new Set<string>();
  private queryString = '';
  private traceLoadToken = 0;
  searching = false;
  private readonly searchQuery = new ReplaySubject<string>(1);
  get usePb(): boolean {
    if (!this.useTraceViewerV2) {
      return false;
    }
    const searchParams = new URLSearchParams(window.location.search);
    const isJsonFormat =
      searchParams.get('format') === 'json' ||
      searchParams.get('use_pb') === 'false';
    if (isJsonFormat) {
      return false;
    }
    const isPbFormat =
      searchParams.get('format') === 'pb' ||
      searchParams.get('use_pb') === 'true' ||
      this.enableFastMode;
    if (isPbFormat) {
      return true;
    }
    return getStoredFeatureFlag('use_pb');
  }
  /** @export */
  get searchQueryForTesting(): Observable<string> {
    return this.searchQuery;
  }
  readonly availableDetails = TRACE_DETAIL_OPTIONS;
  traceDetails: TraceDetails = new Map();
  private activeTraceDetailsDatasetKey = '';
  private currentJsonUrl = '';

  @ViewChild(TraceViewerContainer, {static: false})
  container?: TraceViewerContainer;

  @ViewChild('settingsDialog', {static: false})
  settingsDialog!: TemplateRef<{}>;

  @ViewChild('paletteDialog', {static: false})
  paletteDialog!: TemplateRef<{}>;

  @ViewChild('featureFlagsDialog', {static: false})
  featureFlagsDialog!: TemplateRef<{}>;

  @ViewChild('filterInput', {static: false})
  filterInput?: FilterInput;

  settingsDialogRef: MatDialogRef<unknown> | null = null;

  selectedFilters: FilterEntry[] = [];
  validFilterFields = FILTER_FIELDS;
  processes = new Map<string, string[]>();
  processesListFromJson: string[] = [];
  isUploadMode = false;
  fileUploaded = false;

  readonly SettingsTab = SettingsTab;
  activeSettingsTab: SettingsTab = SettingsTab.GENERAL;
  palettePreviews: Record<string, string[]> = PALETTE_PREVIEWS;
  paletteBackgrounds: Record<string, string> = PALETTE_BACKGROUNDS;

  selectedPalette = DEFAULT_PALETTE;
  COLOR_PALETTES = COLOR_PALETTES;
  readonly CUSTOM_PALETTE_NAME = CUSTOM_PALETTE_NAME;
  customColors: string[] = [];

  panningSpeed = 1.0;
  keyboardZoomSpeed = 1.0;
  wheelZoomSpeed = 1.0;
  smoothNavigation = getDefaultSmoothNavigation();
  keyboardAcceleration = true;

  /**
   * Initial state of general navigation speeds to detect changes.
   */
  private initialPanningSpeed = 1.0;
  private initialKeyboardZoomSpeed = 1.0;
  private initialWheelZoomSpeed = 1.0;
  private initialSmoothNavigation = this.smoothNavigation;
  private initialKeyboardAcceleration = true;

  /**
   * Returns true if any general navigation setting has been modified.
   */
  get hasGeneralSettingsChanges(): boolean {
    if (this.panningSpeed !== this.initialPanningSpeed) {
      return true;
    }
    if (this.keyboardZoomSpeed !== this.initialKeyboardZoomSpeed) {
      return true;
    }
    if (this.wheelZoomSpeed !== this.initialWheelZoomSpeed) {
      return true;
    }
    if (this.smoothNavigation !== this.initialSmoothNavigation) {
      return true;
    }
    return this.keyboardAcceleration !== this.initialKeyboardAcceleration;
  }

  /**
   * Initial state of color settings to detect changes.
   */
  private initialSelectedPalette = DEFAULT_PALETTE;
  private initialCustomColors: string[] = [];

  /**
   * Returns true if color palette or custom colors have been modified.
   */
  get hasColorSettingsChanges(): boolean {
    if (this.selectedPalette !== this.initialSelectedPalette) {
      return true;
    }
    if (this.customColors.length !== this.initialCustomColors.length) {
      return true;
    }
    return this.customColors.some(
      (color, index) => color !== this.initialCustomColors[index],
    );
  }

  flowCategories: FlowCategory[] = [];
  allFlowCategories: FlowCategory[] = [];
  selectedFlowCategoryIds = new Set<number>();

  featureFlags: FeatureFlagWithValue[] = loadFeatureFlagsFromStorage();

  /**
   * Initial state of feature flags to detect changes.
   */
  private initialFeatureFlags = new Map<string, boolean>();

  /**
   * Returns true if any feature flag has been modified.
   */
  get hasFeatureFlagChanges(): boolean {
    return this.featureFlags.some((f): boolean => {
      const initialValue = this.initialFeatureFlags.get(f.id);
      return initialValue !== undefined && initialValue !== f.value;
    });
  }

  /**
   * Returns true if all feature flags are set to their default values.
   */
  get isFeatureFlagsDefault(): boolean {
    return this.featureFlags.every((f): boolean => f.value === f.default);
  }

  /**
   * Resets all feature flags in the dialog to their default values.
   */
  resetFeatureFlags(): void {
    for (const flag of this.featureFlags) {
      flag.value = flag.default;
    }
  }

  /**
   * Updates the local value of a feature flag.
   */
  onFeatureFlagChange(id: string, value: boolean): void {
    const flag = this.featureFlags.find((f) => f.id === id);
    if (flag) {
      flag.value = value;
    }
  }

  /**
   * Saves the current feature flag values to local storage and reloads the page.
   */
  saveFeatureFlags(): void {
    const changedFlagIds: string[] = [];
    for (const flag of this.featureFlags) {
      const initialValue = this.initialFeatureFlags.get(flag.id);
      // A flag that was not changed is not stored, because the value that the
      // Settings show for it may come from the URL instead of the storage.
      if (initialValue === flag.value) continue;
      if (initialValue !== undefined) {
        changedFlagIds.push(flag.id);
      }
      saveFeatureFlag(flag.id, flag.value, flag.default);
    }
    this.dialog.closeAll();
    // A feature flag in the URL overrides the stored one, so a flag that was
    // changed here would otherwise have no effect after the reload.
    removeQueryParams(changedFlagIds);
    this.reload();
  }

  /** @visibleForTesting */
  reload(): void {
    window.location.reload();
  }

  /**
   * Opens the feature flags settings dialog and captures initial state.
   */
  openFeatureFlagsSettings(): void {
    this.openSettings(SettingsTab.FLAGS);
  }

  get filterSelectedHosts(): string[] {
    const hostFilterEntry = this.getHostFilterEntry();
    return hostFilterEntry
      ? resolveHostsFromFilter(hostFilterEntry, this.hostList)
      : [];
  }

  get filterSelectedTimeRange(): [string | undefined, string | undefined] {
    const startTimeFilterEntry: FilterEntry | undefined =
      this.selectedFilters.find(
        (filterEntry) =>
          filterEntry.field?.info.category ===
          FilterFieldCategory.START_TIME_MS,
      );
    const endTimeFilterEntry: FilterEntry | undefined =
      this.selectedFilters.find(
        (filterEntry) =>
          filterEntry.field?.info.category === FilterFieldCategory.END_TIME_MS,
      );
    return [startTimeFilterEntry?.value, endTimeFilterEntry?.value];
  }

  get processesFilterValue() {
    const processFilterEntry: FilterEntry | undefined =
      this.selectedFilters.find(
        (filterEntry) =>
          filterEntry.field?.info.category === FilterFieldCategory.PROCESS,
      );

    if (processFilterEntry?.operator.value === FilterOperatorType.EXACT) {
      const knownHosts = this.getKnownHosts();
      return processFilterEntry.value
        .split(',')
        .map((deviceString) =>
          extractProcessFilterDeviceName(deviceString, knownHosts),
        )
        .filter(Boolean)
        .join(',');
    }
    return processFilterEntry?.value || '';
  }

  get threadsFilterValue() {
    const threadFilterEntry: FilterEntry | undefined =
      this.selectedFilters.find(
        (filterEntry) =>
          filterEntry.field?.info.category === FilterFieldCategory.THREAD,
      );
    return threadFilterEntry?.value || '';
  }

  get eventsFilterValue() {
    const eventFilterEntries: FilterEntry[] | undefined =
      this.selectedFilters.filter(
        (filterEntry) =>
          filterEntry.field?.info.category === FilterFieldCategory.EVENT,
      );

    let eventFilterValue = '';
    for (const eventFilterEntry of eventFilterEntries) {
      eventFilterValue +=
        eventFilterEntry.value +
        FILTER_PROPERTY_SEPARATOR +
        eventFilterEntry.operator.opId.toString() +
        FILTER_PROPERTY_SEPARATOR +
        eventFilterEntry.field.info.name! +
        FILTER_SEPARATOR;
    }

    return eventFilterValue.slice(0, -1);
  }

  get processList(): string[] {
    if (!this.useTraceViewerV2 && this.processesListFromJson.length > 0) {
      return this.processesListFromJson;
    }
    return Array.from(this.processes.values()).flat();
  }

  constructor() {
    if (
      String(this.platformLocation.pathname).includes(API_PREFIX + PLUGIN_NAME)
    ) {
      this.pathPrefix = String(this.platformLocation.pathname).split(
        API_PREFIX + PLUGIN_NAME,
      )[0];
    }
    combineLatest([
      this.route.params,
      this.route.queryParams,
      this.store.select(getHostsState),
    ])
      .pipe(takeUntil(this.destroyed))
      .subscribe(([params, queryParams, hostsMetadata]) => {
        if (hostsMetadata && hostsMetadata.length > 0) {
          this.hostList = hostsMetadata.map(
            (host: HostMetadata) => host.hostname,
          );
        }
        const searchParams = this.dataService.getSearchParams?.();
        const urlSearchParams = new URLSearchParams(window.location.search);
        const rawUseV2Param = queryParams[USE_TRACE_VIEWER_V2_KEY];
        const explicitUseV2Param =
          rawUseV2Param != null
            ? String(rawUseV2Param)
            : (searchParams?.get(USE_TRACE_VIEWER_V2_KEY) ??
              urlSearchParams.get(USE_TRACE_VIEWER_V2_KEY));
        this.enableFastMode = extractFastModeFromQueryParams({
          searchParams,
          queryParams,
        });
        this.useTraceViewerV2 = resolveUseTraceViewerV2(explicitUseV2Param, {
          enableFastMode: this.enableFastMode,
          defaultWhenUnset: false,
        });
        // The last value of a repeated query param wins. In the route query
        // params, a repeated one arrives as an array.
        const rawSidePanelParam: unknown = queryParams[SIDE_PANEL_FLAG_ID];
        const sidePanelParam: unknown = Array.isArray(rawSidePanelParam)
          ? rawSidePanelParam[rawSidePanelParam.length - 1]
          : rawSidePanelParam;
        this.sidePanelEnabled = resolveSidePanelEnabled(
          sidePanelParam != null
            ? String(sidePanelParam)
            : (searchParams?.getAll(SIDE_PANEL_FLAG_ID).pop() ??
                urlSearchParams.getAll(SIDE_PANEL_FLAG_ID).pop()),
        );
        const rawOpCategoryParam: unknown =
          queryParams[OP_CATEGORY_COLORING_FLAG_ID];
        const opCategoryParam: unknown = Array.isArray(rawOpCategoryParam)
          ? rawOpCategoryParam[rawOpCategoryParam.length - 1]
          : rawOpCategoryParam;
        this.opCategoryColoringEnabled = resolveOpCategoryColoringEnabled(
          opCategoryParam != null
            ? String(opCategoryParam)
            : (searchParams?.getAll(OP_CATEGORY_COLORING_FLAG_ID).pop() ??
                urlSearchParams.getAll(OP_CATEGORY_COLORING_FLAG_ID).pop()),
        );
        this.navigationEvent = {...params, ...queryParams};
        this.update(this.navigationEvent);
      });

    this.store
      .select(getTagsState)
      .pipe(
        withLatestFrom(this.store.select(getCurrentRun)),
        takeUntil(this.destroyed),
      )
      .subscribe(([tags, currentRun]: [string[], string]) => {
        const hadLloDebugTag = this.hasLloDebugTag;
        this.tags = tags ?? [];
        this.createKernelViewerLink();
        // Tags can arrive after the legacy viewer's URL is set; update only
        // when `llo_debug` flips for the active run so unrelated tag updates
        // or in-flight run switches do not reload a stale viewer.
        const isCurrentRun =
          !currentRun || currentRun === this.navigationEvent.run;
        if (
          !this.useTraceViewerV2 &&
          this.hasLloDebugTag !== hadLloDebugTag &&
          isCurrentRun &&
          this.url &&
          this.url !== 'about:blank'
        ) {
          this.url = this.url.replace(
            /([?&]llo_debug=)(true|false)/,
            `$1${this.hasLloDebugTag}`,
          );
        }
      });

    // Event listeners are handled by TraceViewerContainer.
    // WASM initialization is triggered via the child component's
    // (initializeWasm) output event once the canvas element is fully
    // mounted in the DOM.
    window.addEventListener(
      DETAILS_RECEIVED_EVENT_NAME,
      this.detailsReceivedEventListener,
    );
    window.addEventListener(
      LOADING_STATUS_UPDATE_EVENT_NAME,
      this.loadingStatusUpdateEventListener,
    );
    window.addEventListener('message', this.messageEventListener);

    const sourceCodeService = this.injector.get(
      SOURCE_CODE_SERVICE_INTERFACE_TOKEN,
      null,
    );
    // We don't need the source code service to be persistently available.
    // We temporarily use the service to check if it is available and show
    // UI accordingly.
    sourceCodeService
      ?.isAvailable()
      .pipe(distinctUntilChanged(), takeUntil(this.destroyed))
      .subscribe((isAvailable) => {
        const changed = this.sourceCodeServiceIsAvailable !== isAvailable;
        this.sourceCodeServiceIsAvailable = isAvailable;
        if (
          changed &&
          !this.useTraceViewerV2 &&
          this.url &&
          this.url !== 'about:blank'
        ) {
          this.update(this.navigationEvent);
        }
      });
  }

  ngOnInit(): void {
    this.loadCustomColors();
    this.loadGeneralSettings();
    // Tag each query with the active traceLoadToken before debouncing so
    // queries buffered during a dataset reload are dropped after debounceTime,
    // while identical queries on a new dataset pass distinctUntilChanged.
    // In-flight RPCs are canceled via datasetReset inside fetchSearchResults.
    this.searchQuery
      .pipe(
        map((query: string) => ({query, loadToken: this.traceLoadToken})),
        debounceTime(300),
        filter(({loadToken}) => loadToken === this.traceLoadToken),
        distinctUntilChanged(
          (prev, curr) =>
            prev.query === curr.query && prev.loadToken === curr.loadToken,
        ),
        switchMap(({query}) => this.fetchSearchResults(query)),
        takeUntil(this.destroyed),
      )
      .subscribe((data) => {
        if (this.traceViewerModule && data) {
          // Type contract is guaranteed by the backend response structure.
          const traceData = data as TraceData;
          this.traceViewerModule.setSearchResultsInWasm({
            ...traceData,
            traceEvents: traceData.traceEvents ?? [],
          } as MainTraceData);
          this.container?.updateSearchResultCountText();
        }
      });
  }

  private fetchSearchResults(query: string): Observable<unknown> {
    if (!query) {
      return of(undefined);
    }
    const host = this.getCurrentHost();
    if (!host) {
      return of(undefined);
    }
    // Defer setting `searching` until subscription so switchMap unsubscribes
    // any superseded request and runs its finalize() cleanup first.
    return defer(() => {
      this.searching = true;
      return this.dataService
        .getData(
          this.navigationEvent.run ?? '',
          this.navigationEvent.tag ?? '',
          host,
          new Map<string, string>([['search_prefix', query]]),
        )
        .pipe(
          takeUntil(this.datasetReset),
          catchError((error: unknown) => {
            console.error(
              'Failed to fetch trace data for search query:',
              error,
            );
            return of(undefined);
          }),
          finalize(() => {
            this.searching = false;
          }),
        );
    });
  }

  ngAfterViewInit(): void {}

  async initializeWasmApp(): Promise<void> {
    if (this.isInitializing || this.traceViewerModule !== null) {
      return;
    }
    this.isInitializing = true;
    try {
      this.traceViewerModule = await traceViewerV2Main({
        onFileUploadedToXprof: () => {
          if (this.isDestroyed) return;
          this.advanceDatasetGeneration();
          this.resetPerDatasetState();
          this.resetTraceDetailsState();
          this.cachedOpCategorySessionKey = '';
          this.opNameCategoriesCache.clear();
          // Clear any stale WASM op-category mapping without wiping the
          // uploaded dataset; disable first to avoid a double recolor.
          this.traceViewerModule?.SetOpCategoryColoringEnabled?.(false);
          this.traceViewerModule?.SetOpNameCategories?.([], []);
          this.currentJsonUrl = '';
          this.isUploadMode = true;
          // The uploaded trace does not belong to the session shown before.
          this.commentsSessionId = '';
          this.updateFlowCategories();
          this.updateWasmFlowCategories();
          this.updateWasmProcessMappings();
        },
      });
      if (this.isDestroyed) {
        if (this.traceViewerModule !== null) {
          shutdownTraceViewerV2();
          this.traceViewerModule = null;
        }
        return;
      }

      this.traceViewerModule?.SetDefaultCollapsedTracks?.(
        DEFAULT_COLLAPSED_TRACK_NAMES,
      );
      this.traceViewerModule?.SetDefaultCollapsedTrackMaxExpandedLevels?.(
        DEFAULT_COLLAPSED_TRACK_MAX_EXPANDED_LEVELS,
      );

      this.loadPresetPalettes();

      let savedPalette: string | null = null;
      try {
        savedPalette = window.localStorage.getItem(COLOR_PALETTE_STORAGE_KEY);
      } catch {}
      // Use '||' instead of '??' so an empty string in localStorage also falls
      // back to DEFAULT_PALETTE.
      const activePalette = savedPalette || DEFAULT_PALETTE;
      if (savedPalette === CUSTOM_PALETTE_NAME && this.traceViewerModule) {
        this.selectedPalette = CUSTOM_PALETTE_NAME;
        this.loadCustomColors();
        this.applyCustomColors();
      } else if (this.traceViewerModule) {
        this.selectedPalette = activePalette;
        this.appliedDarkPalette = isDarkTracePaletteName(activePalette);
        this.traceViewerModule?.SetPalette?.(activePalette);
      }

      this.traceViewerModule?.SetOpCategoryColoringEnabled?.(
        this.opCategoryColoringEnabled,
      );
      this.refreshOpCategoryLegend();

      this.loadGeneralSettings();
      this.applyNavigationSpeeds();

      if (
        this.traceViewerModule &&
        this.traceViewerModule.getAllFlowCategories
      ) {
        this.allFlowCategories = this.traceViewerModule.getAllFlowCategories();
        this.selectAllFlowCategories();
      }
      this.currentJsonUrl = '';
      this.update(this.navigationEvent);
    } finally {
      this.isInitializing = false;
    }
  }

  update(event: NavigationEvent): void {
    this.routeRun.set(event.run ?? '');
    this.isUploadMode = false;
    if (event.run) {
      this.sessionId = event.run;
    } else if ((event as Record<string, string>)['sessionId']) {
      this.sessionId = (event as Record<string, string>)['sessionId'];
    }
    // Unlike `sessionId`, this does not keep the session of the previous
    // trace when the new one has none.
    this.commentsSessionId =
      event.run ||
      (event as Record<string, string>)['sessionId'] ||
      event.session_path ||
      event.run_path ||
      '';
    const isStreaming = event.tag === 'trace_viewer@';
    const datasetKey = [
      this.commentsSessionId,
      event.tag || '',
      event.session_path || '',
      event.run_path || '',
    ].join('\0');
    if (
      this.activeTraceDetailsDatasetKey &&
      this.activeTraceDetailsDatasetKey !== datasetKey
    ) {
      this.traceDetails.clear();
    }
    this.activeTraceDetailsDatasetKey = datasetKey;
    const {currentHost, hostsString, isEmptyHostFilter} =
      this.resolveHostSelection(event, isStreaming);

    this.clearStaleHostSearchParams({currentHost, hostsString});

    if (isEmptyHostFilter) {
      this.advanceDatasetGeneration();
      this.resetPerDatasetState();
      this.clearActiveViewer();
      return;
    }

    const run = event.run || '';
    const tag = event.tag || '';
    const runPath = event.run_path || '';
    const sessionPath = event.session_path || '';
    const opCategorySessionKey = `${run}|${sessionPath}|${runPath}`;
    if (opCategorySessionKey !== this.cachedOpCategorySessionKey) {
      this.cachedOpCategorySessionKey = opCategorySessionKey;
      this.opNameCategoriesCache.clear();
    }
    this.queryString = `run=${run}&tag=${tag}`;

    if (sessionPath) {
      this.queryString += `&session_path=${sessionPath}`;
    } else if (runPath) {
      this.queryString += `&run_path=${runPath}`;
    }

    if (hostsString) {
      // Sort hosts to ensure stable query string
      this.queryString += `&hosts=${hostsString}`;
    } else {
      this.queryString += `&host=${currentHost}`;
    }

    const additionalParams = this.buildAdditionalParams({
      sessionPath,
      runPath,
      hostsString,
    });
    const traceDataUrl = this.dataService.getDataUrl(
      run,
      tag,
      currentHost,
      additionalParams,
    );

    if (this.useTraceViewerV2) {
      if (this.traceViewerModule && this.traceViewerModule.loadTraceData) {
        this.traceViewerModule.SetOpCategoryColoringEnabled?.(
          this.opCategoryColoringEnabled,
        );
        if (this.currentJsonUrl === traceDataUrl) {
          this.maybeFetchOpNameCategories(run, sessionPath, runPath);
          return;
        }
        const loadToken = this.advanceDatasetGeneration();
        this.resetPerDatasetState();
        this.currentJsonUrl = traceDataUrl;
        void this.traceViewerModule.loadTraceData(traceDataUrl).then(
          () => {
            if (this.isDestroyed || loadToken !== this.traceLoadToken) {
              return;
            }
            this.updateFlowCategories();
            this.updateWasmFlowCategories();
            this.updateWasmProcessMappings();
            this.maybeFetchOpNameCategories(run, sessionPath, runPath);
            this.container?.updateSearchResultCountText();
          },
          () => {
            if (loadToken === this.traceLoadToken) {
              this.currentJsonUrl = '';
            }
          },
        );
        // loadTraceData() synchronously clears WASM search state before
        // yielding, so refresh the badge immediately while the new trace loads.
        this.container?.updateSearchResultCountText();
      } else {
        this.advanceDatasetGeneration();
        this.resetPerDatasetState();
      }
    } else {
      this.currentJsonUrl = '';
      const nextUrl = `${this.pathPrefix}${API_PREFIX}${
        PLUGIN_NAME
      }/trace_viewer_index.html?is_streaming=${
        isStreaming
      }&is_oss=true&trace_data_url=${encodeURIComponent(
        traceDataUrl,
      )}&source_code_service=${
        this.sourceCodeServiceIsAvailable
      }&llo_debug=${this.hasLloDebugTag}`;
      this.advanceDatasetGeneration();
      this.resetPerDatasetState();
      if (this.url !== nextUrl) {
        this.processesListFromJson = [];
        this.url = nextUrl;
      }
    }
  }

  private advanceDatasetGeneration(): number {
    const loadToken = ++this.traceLoadToken;
    this.datasetReset.next();
    return loadToken;
  }

  private buildAdditionalParams(options: {
    sessionPath: string;
    runPath: string;
    hostsString: string;
  }): Map<string, string> {
    const additionalParams = new Map<string, string>();
    if (options.sessionPath) {
      additionalParams.set('session_path', options.sessionPath);
    } else if (options.runPath) {
      additionalParams.set('run_path', options.runPath);
    }

    if (options.hostsString) {
      additionalParams.set('hosts', options.hostsString);
    }

    const [startTimeMs, endTimeMs] = this.filterSelectedTimeRange;
    if (startTimeMs) {
      additionalParams.set('start_time_ms', startTimeMs);
    }
    if (endTimeMs) {
      additionalParams.set('end_time_ms', endTimeMs);
    }

    if (this.hasValidTraceFilters()) {
      additionalParams.set(
        FILTER_CONFIG,
        JSON.stringify(this.getTraceFilters()),
      );
    }

    // Sort keys to ensure stable query string regardless of insertion order
    const entries = Array.from(this.traceDetails.entries()).sort((a, b) =>
      a[0].localeCompare(b[0]),
    );
    for (const [key, value] of entries) {
      // Only non-default values are sent, so unchecking a default-on option
      // reaches the backend as an explicit `false`.
      if (value !== getTraceDetailDefaultValue(key)) {
        additionalParams.set(key, String(value));
      }
    }

    if (this.usePb) {
      additionalParams.set('format', 'pb');
    }
    if (this.useTraceViewerV2 && this.enableFastMode) {
      additionalParams.set(ENABLE_FAST_MODE_KEY, 'true');
    }
    return additionalParams;
  }

  private getHostFilterEntry(): FilterEntry | undefined {
    return this.selectedFilters.find(
      (filterEntry) =>
        filterEntry.field?.info.category === FilterFieldCategory.HOST,
    );
  }

  private resolveHosts(event: NavigationEvent): {
    currentHost: string;
    hosts: string[];
    isHostFilterActive: boolean;
  } {
    const hostFilterEntry = this.getHostFilterEntry();
    if (hostFilterEntry) {
      const selectedHosts = resolveHostsFromFilter(
        hostFilterEntry,
        this.hostList,
      );
      return {
        currentHost: selectedHosts[0] ?? '',
        hosts: selectedHosts,
        isHostFilterActive: true,
      };
    }
    const sortedHosts = [...parseHostsList(event.hosts)].sort();
    return {
      currentHost: sortedHosts[0] || event.host || this.hostList?.[0] || '',
      hosts: sortedHosts,
      isHostFilterActive: false,
    };
  }

  private resolveHostSelection(
    event: NavigationEvent,
    isStreaming: boolean,
  ): {currentHost: string; hostsString: string; isEmptyHostFilter: boolean} {
    const {currentHost, hosts, isHostFilterActive} = this.resolveHosts(event);
    if (isHostFilterActive) {
      // Only streaming trace_viewer@ supports multi-host aggregation via
      // hosts=; non-streaming trace_viewer loads a single host.
      return {
        currentHost,
        hostsString: isStreaming ? formatHostsParam(hosts) : '',
        isEmptyHostFilter: hosts.length === 0,
      };
    }
    return {
      currentHost,
      hostsString: formatHostsParam(hosts),
      isEmptyHostFilter: false,
    };
  }

  private clearStaleHostSearchParams({
    currentHost,
    hostsString,
  }: {
    currentHost: string;
    hostsString: string;
  }): void {
    if (hostsString && currentHost) {
      return;
    }
    // dataService.getDataUrl() merges persisted URL searchParams with
    // additionalParams, so stale 'hosts'/'host' entries must be cleared.
    const searchParams = this.dataService.getSearchParams?.();
    if (!searchParams) {
      return;
    }
    let updated = false;
    if (!hostsString && searchParams.has('hosts')) {
      searchParams.delete('hosts');
      updated = true;
    }
    if (!currentHost && searchParams.has('host')) {
      searchParams.delete('host');
      updated = true;
    }
    if (updated) {
      this.dataService.setSearchParams?.(searchParams);
    }
  }

  private resetTraceDetailsState(): void {
    this.traceDetails.clear();
    this.activeTraceDetailsDatasetKey = '';
  }

  private resetPerDatasetState(): void {
    this.selectedEvent = null;
    this.selectedEventProperties = [];
    this.selectionStartFormat = undefined;
    this.selectionExtentFormat = undefined;
    this.eventDetailColumns = [...DEFAULT_EVENT_DETAIL_COLUMNS];
    this.hoveredEventArgs = null;
    this.flowCategories = [];
    this.pidToHostMap.clear();
    this.processes.clear();
    this.eventArgsCache.clear();
    this.hloAdjacentNodesCache.clear();
    this.neighborPreviews.clear();
    this.hasOpCategoryMapping = false;
    this.opCategoryLegendItems = [];
    this.activeOpCategoryCacheKey = '';
    this.pendingOpCategoryFetches.clear();
  }

  private clearActiveViewer(): void {
    this.currentJsonUrl = '';
    this.traceViewerModule?.resetDataset?.();
    this.container?.updateSearchResultCountText();
    this.selectedFlowCategoryIds.clear();
    if (!this.useTraceViewerV2) {
      // Use 'about:blank' rather than '' so the legacy v1 iframe blanks cleanly
      // instead of resolving '' relative to the document URL and reloading XProf.
      this.url = 'about:blank';
      this.processesListFromJson = [];
    }
  }

  ngOnDestroy(): void {
    this.isDestroyed = true;
    try {
      if (this.useTraceViewerV2 || this.traceViewerModule !== null) {
        shutdownTraceViewerV2();
        this.traceViewerModule = null;
      }
    } finally {
      // Unsubscribes all pending subscriptions.
      this.advanceDatasetGeneration();
      this.datasetReset.complete();
      this.destroyed.next();
      this.destroyed.complete();
      window.removeEventListener(
        DETAILS_RECEIVED_EVENT_NAME,
        this.detailsReceivedEventListener,
      );
      window.removeEventListener(
        LOADING_STATUS_UPDATE_EVENT_NAME,
        this.loadingStatusUpdateEventListener,
      );
      window.removeEventListener('message', this.messageEventListener);
    }
  }

  private readonly loadingStatusUpdateEventListener = (event: Event) => {
    if (
      isLoadingStatusUpdateEvent(event) &&
      event.detail.status === TraceViewerV2LoadingStatus.ERROR
    ) {
      this.currentJsonUrl = '';
    }
  };

  private readonly messageEventListener = (event: MessageEvent) => {
    const list = parseProcessesListMessage(event);
    if (list) {
      this.processesListFromJson = list;
    }
  };

  private readonly detailsReceivedEventListener = (event: Event) => {
    if (!isDetailsReceivedEvent(event)) {
      return;
    }
    this.traceDetails = filterSupportedDetails(event.detail.details);
  };

  toggleDetail(name: TraceDetailKey, checked: boolean) {
    const searchParams = this.dataService.getSearchParams?.();
    if (searchParams?.has(name)) {
      searchParams.delete(name);
      this.dataService.setSearchParams?.(searchParams);
    }
    this.traceDetails.set(name, checked);
    void this.update(this.navigationEvent);
  }

  isDetailChecked(key: TraceDetailKey): boolean {
    return this.traceDetails.get(key) || false;
  }

  getCurrentHost(event: NavigationEvent = this.navigationEvent): string {
    return this.resolveHosts(event).currentHost;
  }

  // START Trace Viewer V2 WASM App Methods

  /** Monotonic token incremented on every selection change to drop stale args RPCs. */
  private selectionToken = 0;

  onEventSelected(event: EntrySelectedEventDetail | null) {
    this.selectionToken += 1;
    if (!event) {
      this.selectedEvent = null;
      this.selectedEventProperties = [];
      this.selectionStartFormat = undefined;
      this.selectionExtentFormat = undefined;
      return;
    }
    this.updateWasmProcessMappings();
    this.selectionStartFormat = undefined;
    this.selectionExtentFormat = undefined;
    this.eventDetailColumns = [...DEFAULT_EVENT_DETAIL_COLUMNS];

    const {
      name,
      startUsFormatted,
      durationUsFormatted,
      hloModuleName,
      hloOpName,
      uid,
      startUs,
      durationUs,
      pid,
      trackName,
    } = event;

    this.selectedEvent = {
      eventIndex: event.eventIndex,
      name,
      ...(event.isCounter ? {ph: 'C'} : {}),
      pid,
      ts: startUs,
      dur: event.isCounter ? undefined : durationUs,
      startUs,
      durationUs: event.isCounter ? undefined : durationUs,
      selfTimeUs: event.isCounter ? undefined : event.selfTimeUs,
      startUsFormatted,
      durationUsFormatted: event.isCounter ? undefined : durationUsFormatted,
      trackName,
      inboundFlows: event.inboundFlows,
      outboundFlows: event.outboundFlows,
      hloModule: hloModuleName,
      containingModuleName: event.containingModuleName,
      hloOpName,
      isCounter: event.isCounter,
      counterValue: event.counterValue,
      counterValueFormatted: event.counterValueFormatted,
    };

    const properties: SelectedEventProperty[] = [];
    properties.push({property: 'Name', value: name});
    if (event.isCounter) {
      properties.push({property: 'Timestamp', value: startUsFormatted});
      if (event.counterValueFormatted !== undefined) {
        properties.push({
          property: 'Value',
          value: event.counterValueFormatted,
        });
      }
      this.selectedEventProperties = properties;
      return;
    }
    properties.push({property: 'Start Time', value: startUsFormatted});
    properties.push({property: 'Duration', value: durationUsFormatted});
    if (hloModuleName) {
      properties.push({property: 'HLO Module', value: hloModuleName});
    }
    if (hloOpName) {
      properties.push({property: 'HLO Op', value: hloOpName});
    }
    this.selectedEventProperties = properties;

    if (uid) {
      this.maybeFetchEventArgs({name, startUs, durationUs, uid, pid});
    } else if (event.args) {
      this.addArgsToSelectedEvent(event.args);
    }
    if (this.isSourceCodeTrack()) {
      this.createCrossToolLinks();
    } else if (!this.selectedEvent.args && isSparseCoreOpTrack(trackName)) {
      this.createGraphViewerLink();
      this.createHloOpStatsLink();
    }
    this.maybeFetchAdjacentNodes();
  }

  private getKnownHosts(): Set<string> {
    const knownHosts = new Set<string>(this.hostList);
    const currentHost = this.getCurrentHost();
    if (currentHost) {
      knownHosts.add(currentHost);
    }
    return knownHosts;
  }

  updateWasmProcessMappings() {
    const mappings = getProcessMappingsFromWasm(this.traceViewerModule);
    for (const [pid, host] of mappings.entries()) {
      this.pidToHostMap.set(pid, host);
    }

    const processNames = getProcessNamesFromWasm(this.traceViewerModule);
    const {discoveredHosts, hostToProcessList} = groupProcessNamesByHost(
      processNames,
      this.getKnownHosts(),
      this.getCurrentHost(),
    );
    const uniqueHosts = new Set<string>([...this.hostList, ...discoveredHosts]);
    if (uniqueHosts.size > 0) {
      this.hostList = Array.from(uniqueHosts).sort();
    }

    if (processNames.size > 0) {
      this.processes = hostToProcessList;
    }
  }

  onEventsSelected(event: EventsSelectedEventDetail | null) {
    this.selectionToken += 1;
    if (!event) {
      this.selectedEvent = null;
      this.selectedEventProperties = [];
      this.selectionStartFormat = undefined;
      this.selectionExtentFormat = undefined;
      return;
    }

    this.selectedEvent = {
      name: 'Multiple Events Selected',
    };

    try {
      const result = parseEventsSelectedData(event.events_selected_data);
      this.selectedEventProperties = result.properties;
      this.selectionStartFormat = result.selectionStartFormat;
      this.selectionExtentFormat = result.selectionExtentFormat;

      if (result.isCounter) {
        this.eventDetailColumns = ['counter', 'series', 'time', 'value'];
      } else {
        this.eventDetailColumns = [
          'name',
          'occurrences',
          'wallDuration',
          'selfTime',
          'avgWallDuration',
        ];
      }
    } catch (e) {
      console.error('Failed to parse events selected data:', e);
      this.selectedEventProperties = [];
      this.eventDetailColumns = [...DEFAULT_EVENT_DETAIL_COLUMNS];
    }
  }

  onSearchEvents(detail: SearchEventsEventDetail): void {
    const query = detail.events_query ?? '';
    if (!this.traceViewerModule) return;

    const app = this.traceViewerModule.application.instance();
    app.setSearchQuery(query);
    this.container?.updateSearchResultCountText();
    this.searchQuery.next(query);
  }

  /** Selects the event that the details of a selection drill down to. */
  onDrillDownEvent(eventIndex: number): void {
    if (!this.traceViewerModule) return;
    const app = this.traceViewerModule.application.instance();
    app.selectEvent(eventIndex);
  }

  onInitializeWasm() {
    setTimeout(() => {
      this.initializeWasmApp();
    });
  }

  private readonly pidToHostMap = new Map<number, string>();

  onRequestHoveredEventArgs(event: SelectedEvent | null): void {
    if (!event) {
      this.hoveredEventArgs = null;
      return;
    }
    const {name, startUs, durationUs, uid, pid} = event;
    if (!uid || startUs === undefined || durationUs === undefined || !name) {
      return;
    }
    const sanitizedUid = sanitizeUid(uid);
    const cacheKey = getEventDetailsCacheKey(sanitizedUid, name, startUs);
    const cached = this.eventArgsCache.get(cacheKey);
    if (cached) {
      this.hoveredEventArgs = {...cached.rawEvent.args};
      return;
    }
    const params = new Map<string, string>();
    params.set('event_name', name);
    params.set('start_time_ms', (startUs / 1000).toString());
    params.set('duration_ms', (durationUs / 1000).toString());
    params.set('unique_id', sanitizedUid);
    let host = '';
    if (pid !== undefined) {
      host = this.pidToHostMap.get(pid) ?? '';
    }
    if (!host) {
      host = this.getCurrentHost();
    }
    this.dataService
      .getData(
        this.navigationEvent.run ?? this.sessionId ?? '',
        this.navigationEvent.tag ?? 'trace_viewer',
        host,
        params,
      )
      .pipe(takeUntil(this.datasetReset), takeUntil(this.destroyed))
      .subscribe((data) => {
        const details = parseEventDetails(data as TraceData | null);
        if (details) {
          this.eventArgsCache.set(cacheKey, details);
          this.hoveredEventArgs = {...details.rawEvent.args};
        }
      });
  }

  private maybeFetchEventArgs({
    name,
    startUs,
    durationUs,
    uid,
    pid,
  }: {
    name: string;
    startUs: number;
    durationUs: number;
    uid: string;
    pid?: number;
  }): void {
    const sanitizedUid = sanitizeUid(uid);
    const cacheKey = getEventDetailsCacheKey(sanitizedUid, name, startUs);
    const cached = this.eventArgsCache.get(cacheKey);
    if (cached) {
      this.applyEventDetails(cached);
      return;
    }

    const params = new Map<string, string>();
    params.set('event_name', name);
    params.set('start_time_ms', (startUs / 1000).toString());
    params.set('duration_ms', (durationUs / 1000).toString());
    params.set('unique_id', sanitizedUid);

    let host = '';
    // Use precise host from pidToHostMap if available
    if (pid !== undefined) {
      const pidHost = this.pidToHostMap.get(pid);
      if (pidHost !== undefined) {
        host = pidHost;
      }
    }
    if (!host) {
      host = this.getCurrentHost();
    }

    const requestToken = this.selectionToken;
    this.dataService
      .getData(
        this.navigationEvent.run ?? '',
        this.navigationEvent.tag ?? '',
        host,
        params,
      )
      .pipe(takeUntil(this.datasetReset), takeUntil(this.destroyed))
      .subscribe((data) => {
        const details = parseEventDetails(data as TraceData | null);
        if (details) {
          this.eventArgsCache.set(cacheKey, details);
          if (requestToken === this.selectionToken) {
            this.applyEventDetails(details);
          }
        }
      });
  }

  /**
   * Shows the event details returned by the backend in the details panel: the
   * raw event as is, and its args with the resolved stack trace.
   */
  private applyEventDetails(details: EventDetails): void {
    if (!this.selectedEvent) return;
    this.selectedEvent.rawEvent = details.rawEvent;
    this.addArgsToSelectedEvent(getEventDetailsArgs(details));
  }

  private addArgsToSelectedEvent(args: Record<string, string>): void {
    const event = this.selectedEvent;
    if (!event) return;
    const prevHlo = getHloNameAndModule(this.selectedEventProperties);
    let properties = [...this.selectedEventProperties];
    for (const key of Object.keys(args)) {
      properties.push({property: key, value: args[key]});
    }
    const nextHlo = getHloNameAndModule(properties);
    if (prevHlo.name !== nextHlo.name || prevHlo.module !== nextHlo.module) {
      if (event.adjacentNodes) {
        this.traceViewerModule?.SetSelectedEventDependencies?.([], []);
        event.adjacentNodes = undefined;
      }
      event.pendingGraphKey = undefined;
      properties = properties.filter(
        (prop) => prop.property !== 'Operands' && prop.property !== 'Consumers',
      );
    }
    this.selectedEventProperties = properties;
    // Expose the resolved args on the event and reassign it so Trace Viewer
    // v2 can render them as an auto-traversed JSON tree (see
    // TraceViewerContainer.buildSelectedEventJson).
    event.args = Object.assign({}, event.args, args);
    const resolvedModule = resolveHloModule(event.hloModule, event.args);
    if (!isInvalidHloModule(resolvedModule)) {
      event.hloModule = resolvedModule;
    }
    this.createCrossToolLinks();
    this.selectedEvent = Object.assign({}, event);
    this.createCrossToolLinks();
    this.maybeFetchAdjacentNodes();
  }
  private get hasLloDebugTag(): boolean {
    return this.tags.includes(LLO_DEBUG_TAG);
  }

  /**
   * Creates a cross-tool link `<div>` containing an anchor to the given
   * tool.
   */
  private createCrossToolLink(
    toolName: string,
    toolLabel: string,
    params: {[key: string]: string},
    text: string,
  ): string {
    const toolLinkHref = this.dataService.createToolUrl({
      toolName,
      sessionId: this.sessionId || this.navigationEvent.run || '',
      params,
    });
    return this.formatCrossToolLinkHtml(toolLabel, toolLinkHref, text);
  }

  private formatCrossToolLinkHtml(
    toolLabel: string,
    url: string,
    text: string,
  ): string {
    const escapedLabel = escapeHtml(toolLabel);
    if (!url) {
      return `<div>${escapedLabel}: Error creating link</div>`;
    }
    const escapedText = escapeHtml(text);
    return `<div>${escapedLabel}: <a href="${escapeHtml(
      url,
    )}" target="_blank" rel="noopener noreferrer" title="${escapedText}">${escapedText}</a></div>`;
  }

  private isSourceCodeTrack(): boolean {
    return this.selectedEvent?.trackName === 'Source code';
  }

  /**
   * Creates all cross-tool links for the selected event. Mirrors the legacy
   * trace viewer so every user gets the same links.
   *
   * Assumes `selectedEvent` and `selectedEvent.args` are populated.
   */
  private createCrossToolLinks() {
    if (
      !this.selectedEvent ||
      (!this.selectedEvent.args && !this.isSourceCodeTrack())
    ) {
      return;
    }
    this.createStackTraceSnippetLink();
    this.createRooflineModelLink();
    this.createGraphViewerLink();
    this.createHloOpStatsLink();
    this.createKernelViewerLink();
    this.createStepGroupLink();
  }

  /**
   * Sets the stack trace / source snippet cross-tool link when source
   * information is available for the selected event.
   */
  private createStackTraceSnippetLink() {
    if (!this.sourceCodeServiceIsAvailable || !this.selectedEvent) {
      return;
    }
    const args = (this.selectedEvent.args ?? {}) as Record<string, string>;
    const sourceFileAndLineNumber =
      args['source'] ??
      (this.isSourceCodeTrack() ? this.selectedEvent.name : undefined);
    const stackTrace = args['source_stack'];
    if (!sourceFileAndLineNumber && !stackTrace) {
      return;
    }

    const hloModule = resolveHloModule(this.selectedEvent.hloModule, args);
    const hloOp =
      args[HLO_OP] || (this.isSourceCodeTrack() ? '' : this.selectedEvent.name);
    const opCategory = args['hlo_category'];

    const hloModuleKey = 'hlo_module';
    const hloOpKey = 'hlo_op';
    const sourceKey = 'source';
    const stackTraceKey = 'stack_trace';
    const sessionIdKey = 'session_id';
    const opCategoryKey = 'op_category';

    this.selectedEvent.stackTraceLinkHtml = this.createCrossToolLink(
      STACK_TRACE_TOOL_NAME[0],
      STACK_TRACE_TOOL_NAME[1],
      {
        [hloModuleKey]: hloModule,
        [hloOpKey]: hloOp,
        [sourceKey]: sourceFileAndLineNumber || '',
        [stackTraceKey]: stackTrace || '',
        [sessionIdKey]: this.navigationEvent.run ?? '',
        [opCategoryKey]: opCategory || '',
      },
      'Open in a new page',
    );
  }

  /**
   * Sets the Roofline Model cross-tool link for the selected event's HLO op.
   */
  private createRooflineModelLink() {
    if (!this.selectedEvent?.args) {
      return;
    }
    const args = this.selectedEvent.args as Record<string, string>;
    const hloOp =
      args[HLO_OP] || (this.isSourceCodeTrack() ? '' : this.selectedEvent.name);

    if (!hloOp) {
      return;
    }

    this.selectedEvent.rooflineModelLinkHtml = this.createCrossToolLink(
      ROOFLINE_MODEL_TOOL_NAME[0],
      ROOFLINE_MODEL_TOOL_NAME[1],
      {'roofline_op_name': hloOp},
      `See op level analysis for ${hloOp}`,
    );
  }

  /**
   * Sets the Graph Viewer cross-tool link for the selected event's HLO op.
   */
  private createGraphViewerLink() {
    if (!this.selectedEvent) {
      return;
    }
    const op = this.selectedEvent.args?.[HLO_OP];
    const explicitOp = typeof op === 'string' ? op : '';
    const name = this.selectedEvent.hloOpName || this.selectedEvent.name;
    const hloOp = explicitOp || (this.isSourceCodeTrack() ? '' : name);
    if (!hloOp) {
      return;
    }
    const hloModule = resolveHloLinkModule(this.selectedEvent);
    // Only generate link if hlo_op argument is present or hloModule is not
    // default or NO_MODULE.
    if (!explicitOp && isInvalidHloModule(hloModule)) {
      return;
    }
    const graphViewParams: {[key: string]: string} = {'node_name': hloOp};
    if (!isInvalidHloModule(hloModule)) {
      graphViewParams['module_name'] = hloModule;
    }
    const graphViewText = `See HLO graph for ${hloOp} @ ${hloModule}`;
    this.selectedEvent.graphViewerLinkHtml = this.createCrossToolLink(
      'graph_viewer',
      'Graph Viewer',
      graphViewParams,
      graphViewText,
    );
  }

  /**
   * Sets the HLO Op Stats cross-tool link on the selected event when it has
   * an HLO op to filter on. Mirrors the legacy trace viewer so the link is
   * available to every user.
   */
  private createHloOpStatsLink() {
    if (!this.selectedEvent) {
      return;
    }
    const event = this.selectedEvent;
    const module = resolveHloLinkModule(event);
    const op = event.args?.[HLO_OP];
    const opTrack = isSparseCoreOpTrack(event.trackName);
    let hloOp = typeof op === 'string' ? op : '';
    if (!hloOp && opTrack && !isInvalidHloModule(module)) {
      hloOp = event.hloOpName || event.name;
    }
    // Only generate the link when the event has an HLO op to filter on.
    if (!hloOp) {
      return;
    }
    const params: Record<string, string> = {'hlo_op_name': hloOp};
    if (stripProgramIdSuffix(module) !== module) {
      params['program_id'] = module;
    }
    this.selectedEvent.hloOpStatsLinkHtml = this.createCrossToolLink(
      HLO_OP_STATS_TOOL_NAME[0],
      HLO_OP_STATS_TOOL_NAME[1],
      params,
      `See HLO op stats for ${hloOp}`,
    );
  }

  /**
   * Links custom call XLA ops, e.g. Pallas kernels, to their static schedule in
   * the Kernel Viewer when the session has kernel debug info (`llo_debug` tag).
   */
  private createKernelViewerLink() {
    if (!this.selectedEvent?.args) {
      return;
    }
    if (!this.hasLloDebugTag) {
      this.selectedEvent.kernelViewerLinkHtml = undefined;
      return;
    }
    const args = this.selectedEvent.args as Record<string, string>;
    if (args['hlo_category'] !== CUSTOM_CALL_HLO_CATEGORY) {
      return;
    }
    const hloOp =
      args[HLO_OP] || (this.isSourceCodeTrack() ? '' : this.selectedEvent.name);
    if (!hloOp) {
      return;
    }
    const pid = this.selectedEvent.pid;
    const host =
      (pid !== undefined ? this.pidToHostMap.get(pid) : '') ||
      this.filterSelectedHosts[0] ||
      this.getCurrentHost();
    const resolvedHloModule = resolveHloModule(
      this.selectedEvent.hloModule,
      args,
    );
    const {url, tooltip} = getKernelViewerLink({
      sessionId: this.sessionId || this.navigationEvent.run || '',
      dataService: this.dataService,
      kernelName: hloOp,
      hloModule: isInvalidHloModule(resolvedHloModule)
        ? undefined
        : resolvedHloModule,
      host,
    });
    this.selectedEvent.kernelViewerLinkHtml = this.formatCrossToolLinkHtml(
      KERNEL_VIEWER_TOOL_NAME[1],
      url,
      tooltip,
    );
  }

  private createStepGroupLink() {
    const sessionId = this.sessionId || this.navigationEvent.run || '';
    if (!sessionId || !this.selectedEvent?.args) {
      return;
    }
    const args = this.selectedEvent.args as Record<string, string>;
    const connectedGroupIds = args['connected_group_ids'];
    const groupId = args['group_id'];

    const hasConnectedGroupIds =
      connectedGroupIds !== undefined &&
      connectedGroupIds !== null &&
      connectedGroupIds !== '';
    const hasGroupId =
      groupId !== undefined && groupId !== null && groupId !== '';

    if (!hasConnectedGroupIds && !hasGroupId) {
      return;
    }

    const params: Record<string, string> = {};
    const selectedHosts = this.filterSelectedHosts;
    if (selectedHosts.length > 0) {
      params['hosts'] = selectedHosts.join(',');
    }

    if (hasConnectedGroupIds) {
      params['selected_group_ids'] = String(connectedGroupIds);
      const displayGroupId = hasGroupId ? groupId : connectedGroupIds;
      this.selectedEvent.stepGroupLinkHtml = this.createCrossToolLink(
        TRACE_VIEWER_TOOL_NAME[0],
        TRACE_VIEWER_TOOL_NAME[1],
        params,
        getConnectedStepGroupLinkText(displayGroupId),
      );
    } else if (hasGroupId) {
      params['selected_group_ids'] = String(groupId);
      this.selectedEvent.stepGroupLinkHtml = this.createCrossToolLink(
        TRACE_VIEWER_TOOL_NAME[0],
        TRACE_VIEWER_TOOL_NAME[1],
        params,
        getSingleStepGroupLinkText(groupId),
      );
    }
  }

  private maybeFetchAdjacentNodes(): void {
    if (
      this.selectedEventProperties.some(
        (prop) => prop.property === 'Operands' || prop.property === 'Consumers',
      )
    ) {
      return;
    }
    const {name, module} = getHloNameAndModule(this.selectedEventProperties);
    if (!name || isInvalidHloModule(module)) {
      return;
    }

    const key = JSON.stringify([module, name]);
    const cachedAdjNodes = this.hloAdjacentNodesCache.get(key);
    if (cachedAdjNodes) {
      this.injectAdjacentNodes({
        adjacentNodes: cachedAdjNodes,
        targetNodeName: name,
        targetModuleName: module,
      });
      return;
    }
    if (!this.selectedEvent || this.selectedEvent.pendingGraphKey === key) {
      return;
    }
    const preview = this.neighborPreviews.get(module, name);
    this.selectedEvent = {
      ...this.selectedEvent,
      pendingGraphKey: key,
      adjacentNodes: preview,
    };
    if (preview) {
      this.traceViewerModule?.SetSelectedEventDependencies?.(
        preview.operand_names,
        preview.consumer_names,
      );
    }
    if (this.pendingAdjacentNodesFetches.has(key)) return;

    this.pendingAdjacentNodesFetches.add(key);

    const params = new Map<string, string | boolean>();
    params.set('type', 'adj_nodes');
    params.set('node_name', name);
    params.set('module_name', module);

    this.dataService
      .getData(
        this.navigationEvent.run ?? '',
        'graph_viewer',
        this.getCurrentHost(),
        params,
      )
      .pipe(
        takeUntil(this.datasetReset),
        takeUntil(this.destroyed),
        catchError((error: unknown) => {
          console.warn('Failed to fetch adjacent nodes:', error);
          return of(null);
        }),
        finalize(() => {
          this.pendingAdjacentNodesFetches.delete(key);
          // A failed or canceled lookup must not leave a preview looking final.
          if (this.selectedEvent?.pendingGraphKey === key) {
            if (this.selectedEvent.adjacentNodes) {
              this.traceViewerModule?.SetSelectedEventDependencies?.([], []);
            }
            this.selectedEvent = {
              ...this.selectedEvent,
              pendingGraphKey: undefined,
              adjacentNodes: undefined,
            };
          }
        }),
      )
      .subscribe((data) => {
        if (isAdjacentNodesResponse(data)) {
          this.hloAdjacentNodesCache.set(key, data);
          this.injectAdjacentNodes({
            adjacentNodes: data,
            targetNodeName: name,
            targetModuleName: module,
          });
        }
      });
  }

  private injectAdjacentNodes({
    adjacentNodes,
    targetNodeName,
    targetModuleName,
  }: {
    adjacentNodes: AdjacentNodesResponse;
    targetNodeName: string;
    targetModuleName: string;
  }): void {
    if (!this.selectedEvent) return;
    const {name: currentName, module: currentModule} = getHloNameAndModule(
      this.selectedEventProperties,
    );
    if (currentName !== targetNodeName || currentModule !== targetModuleName) {
      return;
    }

    this.neighborPreviews.remember(
      targetModuleName,
      targetNodeName,
      adjacentNodes,
    );
    const properties = [...this.selectedEventProperties];
    properties.push({
      property: 'Operands',
      value: adjacentNodes.operand_names.join(', '),
    });
    properties.push({
      property: 'Consumers',
      value: adjacentNodes.consumer_names.join(', '),
    });
    this.selectedEventProperties = properties;
    this.selectedEvent = {
      ...this.selectedEvent,
      pendingGraphKey: undefined,
      adjacentNodes,
    };

    // The timeline resolves the names to events and draws the HLO dependency
    // arrows (behind the `enable_hlo_dependency_arrows` flag).
    this.traceViewerModule?.SetSelectedEventDependencies?.(
      adjacentNodes.operand_names,
      adjacentNodes.consumer_names,
    );
  }

  private refreshOpCategoryLegend(): void {
    if (
      !this.opCategoryColoringEnabled ||
      !this.useTraceViewerV2 ||
      !this.hasOpCategoryMapping
    ) {
      this.opCategoryLegendItems = [];
      return;
    }
    this.opCategoryLegendItems = buildOpCategoryLegendItems(
      this.traceViewerModule?.GetOpCategoryLegendColors?.(),
    );
  }

  private applyOpNameCategories(mapping: OpNameCategoryMapping): void {
    if (!this.opCategoryColoringEnabled || !this.traceViewerModule) {
      return;
    }
    this.hasOpCategoryMapping = mapping.opNames.length > 0;
    this.traceViewerModule.SetOpCategoryColoringEnabled?.(true);
    this.traceViewerModule.SetOpNameCategories?.(
      mapping.opNames,
      mapping.categoryIds,
    );
    this.refreshOpCategoryLegend();
  }

  private maybeFetchOpNameCategories(
    run: string = this.navigationEvent.run ?? '',
    sessionPath: string = this.navigationEvent.session_path ?? '',
    runPath: string = this.navigationEvent.run_path ?? '',
  ): void {
    if (
      !this.opCategoryColoringEnabled ||
      !this.useTraceViewerV2 ||
      !this.traceViewerModule ||
      !run ||
      this.isUploadMode
    ) {
      this.traceViewerModule?.SetOpCategoryColoringEnabled?.(false);
      this.activeOpCategoryCacheKey = '';
      this.hasOpCategoryMapping = false;
      this.refreshOpCategoryLegend();
      return;
    }
    const cacheKey = `${run}|${sessionPath}|${runPath}`;
    this.activeOpCategoryCacheKey = cacheKey;
    const cached = this.opNameCategoriesCache.get(cacheKey);
    if (cached !== undefined) {
      this.applyOpNameCategories(cached);
      return;
    }
    if (this.pendingOpCategoryFetches.has(cacheKey)) {
      return;
    }
    this.pendingOpCategoryFetches.add(cacheKey);
    const hloParams = new Map<string, string>();
    if (sessionPath) {
      hloParams.set('session_path', sessionPath);
    } else if (runPath) {
      hloParams.set('run_path', runPath);
    }
    this.dataService
      .getData(run, HLO_OP_STATS_TOOL_NAME[0], ALL_HOSTS, hloParams, {
        ignoreError: true,
        updateSearchParams: false,
      })
      .pipe(
        takeUntil(this.datasetReset),
        takeUntil(this.destroyed),
        catchError((error: unknown) => {
          console.warn(
            'Failed to fetch HLO Op Stats for category coloring:',
            error,
          );
          return of(null);
        }),
        finalize(() => {
          this.pendingOpCategoryFetches.delete(cacheKey);
        }),
      )
      .subscribe((data) => {
        const mapping = extractOpNameCategoriesFromHloStats(data);
        if (data != null) {
          this.opNameCategoriesCache.set(cacheKey, mapping);
        }
        if (this.activeOpCategoryCacheKey === cacheKey) {
          this.applyOpNameCategories(mapping);
        }
      });
  }

  // END Trace Viewer V2 WASM App Methods

  switchToOldFrontend(showSurvey = true): void {
    this.useTraceViewerV2 = false;
    if (this.traceViewerModule) {
      shutdownTraceViewerV2();
      this.traceViewerModule = null;
    }
    window.gtag &&
      window.gtag('event', 'switch-frontend', {
        'event_category': 'user_interaction',
        'event_label': 'switch_to_old',
        'screen_name': 'trace viewer',
        'tool_name': 'trace viewer',
      });
    const queryParams = this.dataService.getSearchParams();
    queryParams.set('use_trace_viewer_v2', 'false');
    // Store preference to stay on v1
    window.localStorage.removeItem('use_trace_viewer_v2');

    // Add a flag to tell the Angular to show the HaTS survey.
    // Set to true when user switches from v2 to v1 by clicking the "Switch to
    // old frontend" button.
    // Set to false when there is some error in v2 frontend and we force to
    // switch to v1.
    if (showSurvey) {
      queryParams.set('show_hats_survey', 'true');
    }
    this.dataService.setSearchParams(queryParams);
    this.router.navigate([], {
      queryParams: (() => {
        const params: Record<string, string> = {};
        queryParams.forEach((value, key) => {
          params[key] = value;
        });
        return params;
      })(),
      replaceUrl: true,
    });
  }

  switchToV2Frontend(): void {
    this.useTraceViewerV2 = true;
    window.gtag &&
      window.gtag('event', 'switch-frontend', {
        'event_category': 'user_interaction',
        'event_label': 'switch_to_v2',
        'screen_name': 'trace viewer',
        'tool_name': 'trace viewer',
      });
    const queryParams = this.dataService.getSearchParams();
    queryParams.set('use_trace_viewer_v2', 'true');
    window.localStorage.setItem('use_trace_viewer_v2', 'true');

    // Delete the survey flag in v2 to keep the url clean.
    queryParams.delete('show_hats_survey');
    this.dataService.setSearchParams(queryParams);
    this.router.navigate([], {
      queryParams: (() => {
        const params: Record<string, string> = {};
        queryParams.forEach((value, key) => {
          params[key] = value;
        });
        return params;
      })(),
      replaceUrl: true,
    });
    if (!this.traceViewerModule) {
      this.onInitializeWasm();
    }
  }

  switchVersion() {
    if (this.useTraceViewerV2) {
      this.switchToOldFrontend();
    } else {
      this.switchToV2Frontend();
    }
  }

  // END Trace Viewer V2 WASM App Methods

  // START Support of trace event filtering

  hasValidTraceFilters() {
    return (
      this.processesFilterValue.length > 0 ||
      this.threadsFilterValue.length > 0 ||
      this.eventsFilterValue.length > 0
    );
  }

  getTraceFilters(): TraceFilters {
    const eventFilters = [];
    const event = this.eventsFilterValue;

    const traceEventFilterStringList = event.split(FILTER_SEPARATOR);
    for (const tef of traceEventFilterStringList) {
      if (tef.length === 0) continue;
      const tefProps = tef.split(FILTER_PROPERTY_SEPARATOR);
      const opIdNumber = Number(tefProps[1]);
      if (tefProps?.[0]?.length > 0) {
        const filter: TraceEventFilter = {
          field_name: tefProps[2],
          op_id: opIdNumber,
        };
        if (opIdNumber === FILTER_OPERATORS[5].opId) {
          filter.regex_value = tefProps[0];
        } else if (tefProps[2] === FILTER_FIELD_EVENT_DURATION) {
          filter.double_value = String(Number(tefProps[0]));
        } else {
          filter.str_value = tefProps[0];
        }
        eventFilters.push(filter);
      }
    }

    return {
      device_regexes: this.processesFilterValue
        ? this.processesFilterValue.split(',')
        : [],
      resource_regexes: this.threadsFilterValue
        ? this.threadsFilterValue.split(',')
        : [],
      trace_event_filters: eventFilters,
    };
  }

  onFilterAdd(filter: FilterEntry) {
    this.selectedFilters.push(filter);
    this.refreshDataAfterFilterChange();
  }

  onFilterRemove(event: FilterRemoveEvent) {
    const {index} = event;
    this.selectedFilters.splice(index, 1);
    this.refreshDataAfterFilterChange();
  }

  onFiltersReset() {
    this.selectedFilters = [];
    if (this.filterInput) {
      this.filterInput.reset();
    }
    this.refreshDataAfterFilterChange();
  }

  onFilterEdit(event: FilterChangeEvent) {
    const {value, index} = event;
    if (!value.length || value === this.selectedFilters[index].value) {
      return;
    }
    this.selectedFilters[index].value = value;
    this.refreshDataAfterFilterChange();
  }

  refreshDataAfterFilterChange() {
    void this.update(this.navigationEvent);
  }

  // END Support of trace event filtering

  // START Support of flow categories view

  selectAllFlowCategories() {
    this.selectedFlowCategoryIds = new Set(
      this.flowCategories.map((c) => c.id),
    );
    this.updateWasmFlowCategories();
  }

  selectNoneFlowCategories() {
    this.selectedFlowCategoryIds.clear();
    this.updateWasmFlowCategories();
  }

  toggleFlowCategory(category: FlowCategory) {
    if (this.selectedFlowCategoryIds.has(category.id)) {
      this.selectedFlowCategoryIds.delete(category.id);
    } else {
      this.selectedFlowCategoryIds.add(category.id);
    }
    this.updateWasmFlowCategories();
  }

  isSelectedFlowCategory(category: FlowCategory) {
    return this.selectedFlowCategoryIds.has(category.id);
  }

  updateWasmFlowCategories() {
    if (!this.traceViewerModule || !this.traceViewerModule.application) {
      return;
    }
    const instance = this.traceViewerModule.application.instance?.();
    if (instance && instance.setVisibleFlowCategories) {
      const idsArray = Array.from(this.selectedFlowCategoryIds).map(Number);
      instance.setVisibleFlowCategories(idsArray);
    }
  }

  private updateFlowCategories() {
    if (!this.traceViewerModule || !this.traceViewerModule.application) return;
    const instance = this.traceViewerModule.application.instance?.();
    if (!instance || !instance.dataProvider) return;
    const dataProvider = instance.dataProvider();
    if (!dataProvider || !dataProvider.getFlowCategories) return;
    const presentCategories = dataProvider.getFlowCategories();
    if (!presentCategories) return;
    const presentCategoriesSet = new Set<number>();
    for (let i = 0; i < presentCategories.size(); i++) {
      presentCategoriesSet.add(presentCategories.get(i));
    }
    this.flowCategories = this.allFlowCategories.filter(
      (category: FlowCategory) => presentCategoriesSet.has(category.id),
    );
    for (const id of this.selectedFlowCategoryIds) {
      if (!presentCategoriesSet.has(id)) {
        this.selectedFlowCategoryIds.delete(id);
      }
    }
  }

  // END Support of flow categories view

  // START Support of color palettes selection

  get isNavigationSpeedDefault(): boolean {
    return (
      this.panningSpeed === 1.0 &&
      this.keyboardZoomSpeed === 1.0 &&
      this.wheelZoomSpeed === 1.0 &&
      this.smoothNavigation === getDefaultSmoothNavigation() &&
      this.keyboardAcceleration === true
    );
  }

  applyNavigationSpeeds(): void {
    if (this.traceViewerModule) {
      this.traceViewerModule.SetPanningSpeed?.(1000 * this.panningSpeed);
      this.traceViewerModule.SetZoomSpeed?.(1.5 * this.keyboardZoomSpeed);
      this.traceViewerModule.SetMouseWheelZoomSpeed?.(
        0.01 * this.wheelZoomSpeed,
      );
      this.traceViewerModule.SetSmoothNavigationEnabled?.(
        this.smoothNavigation,
      );
      this.traceViewerModule.SetNavigationAccelerationEnabled?.(
        this.keyboardAcceleration,
      );
    }
  }

  resetNavigationSpeed(): void {
    this.panningSpeed = 1.0;
    this.keyboardZoomSpeed = 1.0;
    this.wheelZoomSpeed = 1.0;
    this.smoothNavigation = getDefaultSmoothNavigation();
    this.keyboardAcceleration = true;
  }

  onPanningSpeedChange(event: Event): void {
    const input = event.target as HTMLInputElement;
    this.panningSpeed = Number(input.value);
  }

  onKeyboardZoomSpeedChange(event: Event): void {
    const input = event.target as HTMLInputElement;
    this.keyboardZoomSpeed = Number(input.value);
  }

  onWheelZoomSpeedChange(event: Event): void {
    const input = event.target as HTMLInputElement;
    this.wheelZoomSpeed = Number(input.value);
  }

  onSmoothNavigationChange(enabled: boolean): void {
    this.smoothNavigation = enabled;
  }

  onKeyboardAccelerationChange(enabled: boolean): void {
    this.keyboardAcceleration = enabled;
  }

  saveGeneralSettings(): void {
    window.localStorage.setItem(
      NAV_PAN_SPEED_STORAGE_KEY,
      this.panningSpeed.toFixed(1),
    );
    window.localStorage.setItem(
      NAV_KEYBOARD_ZOOM_SPEED_STORAGE_KEY,
      this.keyboardZoomSpeed.toFixed(1),
    );
    window.localStorage.setItem(
      NAV_WHEEL_ZOOM_SPEED_STORAGE_KEY,
      this.wheelZoomSpeed.toFixed(1),
    );
    if (this.smoothNavigation === getDefaultSmoothNavigation()) {
      window.localStorage.removeItem(NAV_SMOOTH_NAVIGATION_STORAGE_KEY);
    } else {
      window.localStorage.setItem(
        NAV_SMOOTH_NAVIGATION_STORAGE_KEY,
        String(this.smoothNavigation),
      );
    }
    window.localStorage.setItem(
      NAV_KEYBOARD_ACCELERATION_STORAGE_KEY,
      String(this.keyboardAcceleration),
    );
    this.initialPanningSpeed = this.panningSpeed;
    this.initialKeyboardZoomSpeed = this.keyboardZoomSpeed;
    this.initialWheelZoomSpeed = this.wheelZoomSpeed;
    this.initialSmoothNavigation = this.smoothNavigation;
    this.initialKeyboardAcceleration = this.keyboardAcceleration;
    this.applyNavigationSpeeds();
  }

  setSettingsTab(tab: SettingsTab): void {
    this.activeSettingsTab = tab;
  }

  private loadGeneralSettings(): void {
    try {
      const panSpeed = window.localStorage.getItem(NAV_PAN_SPEED_STORAGE_KEY);
      if (panSpeed !== null) {
        this.panningSpeed = Number(panSpeed) || 1.0;
      }
      const kbZoom = window.localStorage.getItem(
        NAV_KEYBOARD_ZOOM_SPEED_STORAGE_KEY,
      );
      if (kbZoom !== null) {
        this.keyboardZoomSpeed = Number(kbZoom) || 1.0;
      }
      const wheelZoom = window.localStorage.getItem(
        NAV_WHEEL_ZOOM_SPEED_STORAGE_KEY,
      );
      if (wheelZoom !== null) {
        this.wheelZoomSpeed = Number(wheelZoom) || 1.0;
      }
      const smoothNav = window.localStorage.getItem(
        NAV_SMOOTH_NAVIGATION_STORAGE_KEY,
      );
      this.smoothNavigation =
        smoothNav !== null
          ? smoothNav === 'true'
          : getDefaultSmoothNavigation();
      const kbAccel = window.localStorage.getItem(
        NAV_KEYBOARD_ACCELERATION_STORAGE_KEY,
      );
      this.keyboardAcceleration = kbAccel !== null ? kbAccel === 'true' : true;
    } catch {
      // Ignore storage errors.
    }
  }

  toggleSettings(tab?: SettingsTab): void {
    // The settings dialog is modal and is only dismissed via Cancel or Save.
    if (this.settingsDialogRef) {
      return;
    }
    this.openSettings(tab);
  }

  getPaletteBackgroundColor(palette: string): string {
    return this.paletteBackgrounds[palette] || DEFAULT_PALETTE_BACKGROUND;
  }

  loadPresetPalettes(): void {
    if (this.traceViewerModule?.GetPresetPalettes) {
      const presets = this.traceViewerModule.GetPresetPalettes();
      if (presets && presets.length > 0) {
        this.COLOR_PALETTES = presets.map((p) => p.name);
        const previews: Record<string, string[]> = {};
        const backgrounds: Record<string, string> = {
          ...this.paletteBackgrounds,
        };
        for (const p of presets) {
          previews[p.name] = p.previewColors;
          if (p.backgroundColor) {
            backgrounds[p.name] = p.backgroundColor;
          }
        }
        this.palettePreviews = previews;
        this.paletteBackgrounds = backgrounds;
      }
    }
  }

  openSettings(tab?: SettingsTab): void {
    const activeTourStep = this.container?.dismissFeatureOnboarding() ?? null;
    const resolvedTab =
      tab ??
      (activeTourStep === COLOR_PALETTE_ONBOARDING_STEP_ID
        ? SettingsTab.COLOR
        : SettingsTab.GENERAL);
    if (this.settingsDialogRef) {
      this.setSettingsTab(resolvedTab);
      return;
    }

    this.activeSettingsTab = resolvedTab;
    this.loadPresetPalettes();
    this.loadGeneralSettings();
    this.initialPanningSpeed = this.panningSpeed;
    this.initialKeyboardZoomSpeed = this.keyboardZoomSpeed;
    this.initialWheelZoomSpeed = this.wheelZoomSpeed;
    this.initialSmoothNavigation = this.smoothNavigation;
    this.initialKeyboardAcceleration = this.keyboardAcceleration;

    this.loadCustomColors();

    const savedPalette = window.localStorage.getItem(COLOR_PALETTE_STORAGE_KEY);
    // Use '||' instead of '??' so an empty string in localStorage also falls
    // back to DEFAULT_PALETTE.
    this.selectedPalette = savedPalette || DEFAULT_PALETTE;
    this.initialSelectedPalette = this.selectedPalette;
    this.initialCustomColors = [...this.customColors];

    this.featureFlags = loadFeatureFlagsForSettings();
    const newInitialFeatureFlags = new Map<string, boolean>();
    for (const f of this.featureFlags) {
      newInitialFeatureFlags.set(f.id, f.value);
    }
    this.initialFeatureFlags = newInitialFeatureFlags;

    const dialogTemplate =
      this.settingsDialog || this.paletteDialog || this.featureFlagsDialog;
    const dialogRef = this.dialog.open(dialogTemplate, {
      width: '760px',
      maxWidth: '95vw',
      panelClass: 'settings-dialog-mat-dialog-container',
      disableClose: true,
    });
    this.settingsDialogRef = dialogRef;

    dialogRef?.afterClosed().subscribe((result: string | undefined) => {
      this.settingsDialogRef = null;
      if (result && this.traceViewerModule) {
        this.selectedPalette = result;
        if (result === CUSTOM_PALETTE_NAME) {
          this.saveCustomColors();
          this.applyCustomColors();
        } else {
          this.appliedDarkPalette = isDarkTracePaletteName(result);
          this.traceViewerModule?.SetPalette?.(result);
        }
        this.refreshOpCategoryLegend();
        window.localStorage.setItem(COLOR_PALETTE_STORAGE_KEY, result);
      } else if (!result) {
        this.selectedPalette = this.initialSelectedPalette;
      }
      this.loadGeneralSettings();
      this.loadCustomColors();
      this.container?.onSettingsDialogClosed();
    });
  }

  saveColorSettings(): void {
    if (this.selectedPalette === CUSTOM_PALETTE_NAME) {
      this.saveCustomColors();
      this.applyCustomColors();
    } else if (this.traceViewerModule) {
      this.appliedDarkPalette = isDarkTracePaletteName(this.selectedPalette);
      this.traceViewerModule?.SetPalette?.(this.selectedPalette);
    }
    this.refreshOpCategoryLegend();
    window.localStorage.setItem(
      COLOR_PALETTE_STORAGE_KEY,
      this.selectedPalette,
    );
    this.initialSelectedPalette = this.selectedPalette;
    this.initialCustomColors = [...this.customColors];
  }

  openColorPaletteSettings() {
    this.openSettings(SettingsTab.COLOR);
  }

  onPaletteChange(palette: string) {
    this.selectedPalette = palette;
  }

  trackByIndex(index: number): number {
    return index;
  }

  // Custom color palette methods

  private loadCustomColors(): void {
    try {
      const stored = window.localStorage.getItem(CUSTOM_COLORS_STORAGE_KEY);
      if (stored) {
        const parsed = JSON.parse(stored) as string[];
        if (
          Array.isArray(parsed) &&
          parsed.length >= 4 &&
          parsed.every((c) => typeof c === 'string')
        ) {
          this.customColors = parsed.slice(0, 23);
          return;
        }
      }
    } catch {
      // Fall through to default initialization.
    }
    if (this.customColors.length < 4) {
      this.customColors = ['#c597ff', '#80da88', '#a1c9ff', '#ffe07c'];
    }
  }

  private saveCustomColors(): void {
    try {
      window.localStorage.setItem(
        CUSTOM_COLORS_STORAGE_KEY,
        JSON.stringify(this.customColors),
      );
    } catch {
      // Ignore storage errors.
    }
  }

  private applyCustomColors(): void {
    if (!this.traceViewerModule?.SetCustomTraceColors) return;
    const imU32Colors = this.customColors.map((hex) => hexToImU32(hex));
    this.traceViewerModule.SetCustomTraceColors(imU32Colors);
  }

  onCustomColorChange(index: number, event: Event): void {
    const input = event.target as HTMLInputElement;
    this.customColors[index] = input.value;
  }

  addCustomColor(): void {
    if (this.customColors.length < 23) {
      this.customColors = [...this.customColors, '#808080'];
    }
  }

  removeCustomColor(index: number): void {
    if (this.customColors.length > 4) {
      this.customColors = this.customColors.filter((_, i) => i !== index);
    }
  }

  // END Support of color palettes selection

  onOnboardingAction(stepId: string): void {
    if (stepId === COLOR_PALETTE_ONBOARDING_STEP_ID) {
      this.openSettings(SettingsTab.COLOR);
    }
  }
}
function getHloNameAndModule(properties: SelectedEventProperty[]): {
  name: string;
  module: string;
} {
  let name = '';
  let wasmModule: string | undefined;
  const propArgs: Record<string, unknown> = {};
  for (const prop of properties) {
    if (prop.value == null || prop.value === '') continue;
    const val = prop.value.toString();
    if (prop.property === HLO_OP || prop.property === 'HLO Op') {
      name = val;
    } else if (!name && prop.property === 'Name') {
      name = val;
    } else if (prop.property === 'HLO Module') {
      wasmModule = val;
    } else if (
      prop.property === HLO_MODULE ||
      prop.property === HLO_MODULE_ID ||
      prop.property === PROGRAM_ID
    ) {
      propArgs[prop.property] = val;
    }
  }
  return {name, module: resolveHloModule(wasmModule, propArgs)};
}

/**
 * Converts a hex color string (#RRGGBB or RRGGBB) to ImGui's ImU32 format (0xAABBGGRR).
 * Returns 0 for invalid inputs.
 */
export function hexToImU32(hex: string): number {
  if (!hex) return 0;
  const cleanHex = hex.startsWith('#') ? hex.slice(1) : hex;
  if (cleanHex.length !== 6) {
    return 0;
  }
  const r = Number('0x' + cleanHex.slice(0, 2));
  const g = Number('0x' + cleanHex.slice(2, 4));
  const b = Number('0x' + cleanHex.slice(4, 6));
  if (Number.isNaN(r) || Number.isNaN(g) || Number.isNaN(b)) {
    return 0;
  }
  // ImU32 layout: 0xAA_BB_GG_RR (alpha=0xFF for fully opaque)
  return ((0xff << 24) | (b << 16) | (g << 8) | r) >>> 0;
}
