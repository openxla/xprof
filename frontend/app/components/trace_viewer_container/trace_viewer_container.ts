import 'org_xprof/frontend/app/common/interfaces/window';
import 'org_xprof/frontend/app/components/trace_viewer_v2/help_dialog';

import {CommonModule} from '@angular/common';
import {
  AfterViewInit,
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  ContentChild,
  CUSTOM_ELEMENTS_SCHEMA,
  ElementRef,
  EventEmitter,
  inject,
  Input,
  NgZone,
  OnChanges,
  OnDestroy,
  OnInit,
  Output,
  SimpleChanges,
  ViewChild,
} from '@angular/core';
import {FormsModule} from '@angular/forms';
import {MatButtonModule} from '@angular/material/button';
import {MatFormFieldModule} from '@angular/material/form-field';
import {MatIconModule} from '@angular/material/icon';
import {MatInputModule} from '@angular/material/input';
import {MatMenuModule} from '@angular/material/menu';
import {MatProgressBarModule} from '@angular/material/progress-bar';
import {MatProgressSpinnerModule} from '@angular/material/progress-spinner';
import {MatSidenavModule} from '@angular/material/sidenav';
import {MatSort, MatSortModule} from '@angular/material/sort';
import {
  MatTable,
  MatTableDataSource,
  MatTableModule,
} from '@angular/material/table';
import {MatTabsModule} from '@angular/material/tabs';
import {
  MAT_TOOLTIP_DEFAULT_OPTIONS,
  MatTooltipModule,
} from '@angular/material/tooltip';
import {ActivatedRoute} from '@angular/router';
import {AngularSplitModule} from 'angular-split';

import {NgxJsonViewerModule} from 'ngx-json-viewer';
import {
  KernelMinimap,
  combineMinimapAnnotationMarkers,
  isDarkThemeBackground,
  MINIMAP_UPDATED_EVENT_NAME,
  type MinimapAnnotationMarker,
  type MinimapSelectedIndicator,
} from 'org_xprof/frontend/app/components/static_kernel_viewer/kernel_minimap';
import {TimelinePlayer} from 'org_xprof/frontend/app/components/timeline_player/timeline_player';
import {getDefaultFeatureFlag} from 'org_xprof/frontend/app/components/trace_viewer_v2/feature_flags';
import {OpCategoryLegendItem} from 'org_xprof/frontend/app/components/trace_viewer_v2/op_category_coloring';
import {
  getMouseModeStatusConfig,
  MOUSE_MODE_DEFINITIONS,
  MouseMode,
  MouseModeStatusConfig,
} from 'org_xprof/frontend/app/components/trace_viewer_v2/shortcuts';
import {ButtonKeyboardActivationDirective} from './button_keyboard_activation';
import {
  type AnnotationAnchor,
  type BookmarkAnnotationAnchor,
  bookmarksMatch,
  canvasAnchorsMatch,
  type CanvasSyncResult,
  type CommentAnchor,
  type CommentAnchorEvent,
  CommentDraftStore,
  COMMENTS_STORE_TOKEN,
  type CommentsChangeEvent,
  CommentsPanel,
  type CommentsSnapshot,
  type CommentsStore,
  CommentsStoreError,
  type CommentThread,
  type CounterAnnotationAnchor,
  extractCanvasAnnotationLabels,
  findCanvasNoteThread,
  formatAnnotationLabel,
  getThreadAnchor,
  LocalStorageCommentsStore,
  type LocateOutcome,
  normalizeCanvasTimeRange,
  rangesMatch,
  type RegionAnnotationAnchor,
  type ResizedCanvasRange,
  syncCanvasBookmarksWithResult,
  syncCanvasTimeRangesWithResult,
  type TimeRangeAnnotationAnchor,
  truncateAnnotationSnippet,
  updateCanvasAnnotationNoteWithResult,
} from './comments_panel';
import {MAX_COMMENT_BODY_LENGTH} from './comments_validation';
import {DurationHistogram} from './duration_histogram';
import {
  type FeatureOnboardingStep,
  FeatureOnboardingTour,
  filterUnseenOnboardingSteps,
  ONBOARDING_DISABLED_STORAGE_KEY,
} from './feature_onboarding_tour';
import {
  type AdjacentNodeInfo,
  type AdjacentNodesResponse,
  buildHloMiniGraph,
  DEFAULT_MINI_GRAPH_MAX_NEIGHBORS,
  EXPANDED_MINI_GRAPH_MAX_NEIGHBORS,
  type HloMiniGraph,
  type HloMiniGraphEdge,
  type HloMiniGraphInput,
  type HloMiniGraphNode,
  type HloMiniGraphNodeRole,
  HloNeighborPreviews,
  parseAdjacentNodeInfo,
  parseMiniGraphAdjacentNodes,
  type ValidatedMiniGraphAdjacentNodes,
} from './hlo_mini_graph';
import {
  formatHloArgsForJsonTree,
  prettyPrintHloStackTrace,
} from './hlo_pretty_printer';
import {MultiSelectOccurrences} from './multi_select_occurrences';
import {
  RightSidePanelRail,
  type RightSidePanelTab,
} from './right_side_panel_rail';
import {type SelectedEventOccurrence} from './selected_event_occurrence';
import {
  canvasAfterCommentsChange,
  type CanvasMirror,
  flattenUndoTimeRanges,
  keepAnnotatedMarks,
  normalizeUndoBookmarks,
  threadsEqual,
  type TraceUndoSnapshot,
  TraceUndoStack,
  undoBookmarksEqual,
  type UndoTimeRange,
  undoTimeRangesEqual,
} from './trace_undo_stack';
// Imported outside copybara strip block so shared helpers are available in OSS builds.
import {
  formatTimeUs,
  hasOpenOverlayDialog,
  isEditableKeyboardEventTarget,
  splitTimeUs,
} from './trace_viewer_utils';

import {
  isLoadingStatusUpdateEvent,
  isSearchEventsEvent,
  isSelectedEventDependenciesEvent,
  LOADING_STATUS_UPDATE_EVENT_NAME,
  type LoadingStatusUpdateEventDetail,
  SEARCH_EVENTS_EVENT_NAME,
  SearchEventsEventDetail,
  SELECTED_EVENT_DEPENDENCIES_EVENT_NAME,
  type SelectedEventDependenciesDetail,
  type TemporaryHighlightTarget,
  TraceViewerV2LoadingStatus,
  type TraceViewerV2Module,
} from 'org_xprof/frontend/app/components/trace_viewer_v2/main';

import {PipesModule} from 'org_xprof/frontend/app/pipes/pipes_module';
import {
  from,
  fromEvent,
  interval,
  ReplaySubject,
  Subject,
  Subscription,
} from 'rxjs';
import {debounceTime, distinctUntilChanged, takeUntil} from 'rxjs/operators';

export {
  buildHloMiniGraph,
  HloNeighborPreviews,
  ONBOARDING_DISABLED_STORAGE_KEY,
  parseAdjacentNodeInfo,
  parseMiniGraphAdjacentNodes,
  RightSidePanelRail,
  SELECTED_EVENT_DEPENDENCIES_EVENT_NAME,
};
export type {
  AdjacentNodeInfo,
  AdjacentNodesResponse,
  FeatureOnboardingStep,
  HloMiniGraph,
  HloMiniGraphEdge,
  HloMiniGraphInput,
  HloMiniGraphNode,
  HloMiniGraphNodeRole,
  RightSidePanelTab,
  SelectedEventDependenciesDetail,
  SelectedEventOccurrence,
  ValidatedMiniGraphAdjacentNodes,
};

/**
 * A feature that highlights targets on the timeline while one of its items is
 * hovered, see `TraceViewerContainer.setTemporaryHighlight`.
 */
export type TemporaryHighlightSource = 'mini_graph' | 'annotation';

function miniGraphNodeKey(
  node: Pick<HloMiniGraphNode, 'role' | 'name'>,
): string {
  return `${node.role}:${node.name}`;
}

interface MiniGraphEventIdentity {
  readonly name: string;
  readonly startUs: number;
  readonly durationUs: number;
  /** Process ID, or `-1` when unknown (matches `RevealEventByIdentity`). */
  readonly pid: number;
  /** Track name, or `''` when unknown (matches `RevealEventByIdentity`). */
  readonly trackName: string;
}

interface MiniGraphNavHistoryEntry extends MiniGraphEventIdentity {
  /** Normalized center node name for restoring focus after Back navigation. */
  readonly focusOpName?: string;
}

function sameMiniGraphEventIdentity(
  a: MiniGraphEventIdentity | undefined,
  b: MiniGraphEventIdentity | undefined,
): boolean {
  return (
    a !== undefined &&
    b !== undefined &&
    a.name === b.name &&
    a.startUs === b.startUs &&
    a.durationUs === b.durationUs &&
    a.pid === b.pid &&
    a.trackName === b.trackName
  );
}

/**
 * Extracts a `MiniGraphEventIdentity` from a selected timeline event payload,
 * returning `undefined` for counter selections or invalid/missing fields.
 */
function toMiniGraphEventIdentity(
  detail: EntrySelectedEventDetail,
): MiniGraphEventIdentity | undefined {
  if (
    detail.eventIndex === -1 ||
    detail.isCounter === true ||
    typeof detail.name !== 'string' ||
    !Number.isFinite(detail.startUs) ||
    !Number.isFinite(detail.durationUs)
  ) {
    return undefined;
  }
  return {
    name: detail.name,
    startUs: detail.startUs,
    durationUs: detail.durationUs,
    pid:
      typeof detail.pid === 'number' && Number.isFinite(detail.pid)
        ? detail.pid
        : -1,
    trackName: typeof detail.trackName === 'string' ? detail.trackName : '',
  };
}
const DEPRECATED_STORAGE_KEYS = [
  'trace_viewer_timing_prompted',
  'xprof_ff_enable_customization',
];

const DARK_CANVAS_PALETTES: ReadonlySet<string> = new Set([
  'Dracula',
  'Monokai',
  'Solarized Dark',
  'Material',
]);

/** Default height percentage for the drawer (bottom panel). */
export const DEFAULT_DRAWER_SIZE_PERCENT = 30;

/**
 * Minimum height percentage for the drawer (bottom panel) to ensure the drag
 * handle remains permanently visible and interactive.
 */
export const MIN_DRAWER_SIZE_PERCENT = 10;

/** ID of the Comments tab, which is built into the right side panel. */
export const COMMENTS_TAB_ID = 'comments';

/** ID of the Trace Colors onboarding tour step shared with host components. */
export const COLOR_PALETTE_ONBOARDING_STEP_ID = 'color_palette';

const HLO_DEPENDENCY_ARROWS_STEP_ID = 'hlo_dependency_arrows';
const FLOW_ISOLATION_STEP_ID = 'flow_isolation';
const VIEW_HISTORY_STEP_ID = 'view_history';
const SETTINGS_BUTTON_SELECTOR = 'button[aria-label="Settings"]';

const COMMENTS_TAB: RightSidePanelTab = {
  id: COMMENTS_TAB_ID,
  icon: 'chat_bubble_outline',
  label: 'Annotations',
  badgeCount: 0,
  badgeTone: 'info',
};

/** Returns a lightweight selected-event indicator for the overview minimap. */
function toMinimapSelectedIndicator(
  event: SelectedEvent | null | undefined,
): MinimapSelectedIndicator | undefined {
  if (
    !event ||
    typeof event.startUs !== 'number' ||
    !Number.isFinite(event.startUs)
  ) {
    return undefined;
  }
  const durationUs =
    typeof event.durationUs === 'number' && Number.isFinite(event.durationUs)
      ? Math.max(0, event.durationUs)
      : 0;
  return {
    startUs: event.startUs,
    endUs: event.startUs + durationUs,
  };
}

/** Projects an open `CommentThread` onto a minimap marker, or `undefined`. */
function toMinimapAnnotationMarker(thread: CommentThread):
  | {
      readonly marker: MinimapAnnotationMarker;
      readonly anchor: AnnotationAnchor;
    }
  | undefined {
  if (thread.resolved) return undefined;
  const anchor = getThreadAnchor(thread);
  if (!anchor) return undefined;
  let startUs: number;
  let endUs: number;
  let isRange = false;
  switch (anchor.kind) {
    case 'bookmark':
      startUs = anchor.timeUs;
      endUs = anchor.timeUs;
      break;
    case 'time_range':
    case 'region':
    case 'view':
      startUs = Math.min(anchor.startUs, anchor.endUs);
      endUs = Math.max(anchor.startUs, anchor.endUs);
      isRange = true;
      break;
    case 'event':
    case 'detail_field':
      startUs = anchor.event.startUs;
      endUs = anchor.event.startUs + Math.max(0, anchor.event.durationUs);
      break;
    case 'flow': {
      const target =
        anchor.direction === 'incoming' ? anchor.fromEvent : anchor.toEvent;
      startUs = target.startUs;
      endUs = target.startUs + Math.max(0, target.durationUs);
      break;
    }
    case 'counter':
      startUs = anchor.timeUs;
      endUs = anchor.timeUs;
      break;
    default: {
      const exhaustive: never = anchor;
      return exhaustive;
    }
  }
  if (!Number.isFinite(startUs) || !Number.isFinite(endUs)) {
    return undefined;
  }
  const rawPreview = thread.text.trim() || thread.replies[0]?.text.trim() || '';
  return {
    anchor,
    marker: {
      id: `thread:${thread.id}`,
      kind: anchor.kind,
      isRange,
      startUs,
      endUs,
      label: thread.anchorOp || formatAnnotationLabel(anchor),
      previewText: rawPreview ? truncateAnnotationSnippet(rawPreview) : '',
      replyCount: thread.replies.length,
      threadId: thread.id,
    },
  };
}

/** Maximum UTF-8 byte length for anchor label and event-identity strings. */
const MAX_ANCHOR_FIELD_BYTES = 512;

/**
 * Truncates `value` on a Unicode code-point boundary so its UTF-8 encoding
 * (and therefore also its UTF-16 `.length`) never exceeds `maxBytes`.
 */
function truncateUtf8(value: string, maxBytes: number): string {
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

/**
 * Returns what a comment on the selected event is anchored to, or null if no
 * single timeline event is selected.
 */
function toCommentAnchor(
  event: SelectedEvent | null | undefined,
): CommentAnchor | null {
  if (event?.isCounter) {
    const startUs = event.startUs;
    const counterValue = event.counterValue;
    if (
      typeof startUs !== 'number' ||
      !Number.isFinite(startUs) ||
      typeof counterValue !== 'number' ||
      !Number.isFinite(counterValue)
    ) {
      return null;
    }
    const anchor: CounterAnnotationAnchor = {
      kind: 'counter',
      name: truncateUtf8(event.name, MAX_ANCHOR_FIELD_BYTES),
      timeUs: startUs,
      value: counterValue,
      valueFormatted: truncateUtf8(
        event.counterValueFormatted ?? String(counterValue),
        MAX_ANCHOR_FIELD_BYTES,
      ),
      ...(typeof event.pid === 'number' && Number.isFinite(event.pid)
        ? {pid: event.pid}
        : {}),
    };
    return {
      label: truncateUtf8(formatAnnotationLabel(anchor), MAX_ANCHOR_FIELD_BYTES),
      annotation: anchor,
    };
  }
  // Only a single timeline event has a time. A selection of several events
  // does not, and a comment on it is anchored to the trace view instead.
  if (
    typeof event?.startUs !== 'number' ||
    typeof event.durationUs !== 'number'
  ) {
    return null;
  }
  const selectionId =
    event.eventIndex !== undefined || Boolean(event.uid)
      ? getSelectedEventId(event)
      : undefined;
  return {
    label: truncateUtf8(
      event.hloOpName || event.name,
      MAX_ANCHOR_FIELD_BYTES,
    ),
    ...(selectionId !== undefined ? {selectionId} : {}),
    event: {
      name: truncateUtf8(event.name, MAX_ANCHOR_FIELD_BYTES),
      startUs: event.startUs,
      durationUs: event.durationUs,
      pid: event.pid,
      trackName:
        event.trackName !== undefined
          ? truncateUtf8(event.trackName, MAX_ANCHOR_FIELD_BYTES)
          : undefined,
    },
  };
}

/** Returns what to highlight on the timeline for an annotation. */
function toHighlightTargets(
  anchor: AnnotationAnchor,
): readonly TemporaryHighlightTarget[] {
  switch (anchor.kind) {
    case 'event':
    case 'detail_field':
      return [{kind: 'event', ...anchor.event}];
    case 'flow':
      return [
        {kind: 'event', ...anchor.fromEvent},
        {kind: 'event', ...anchor.toEvent},
      ];
    case 'time_range':
    case 'region':
    case 'view':
      return [
        {kind: 'time_range', startUs: anchor.startUs, endUs: anchor.endUs},
      ];
    case 'bookmark':
      return [
        {kind: 'time_range', startUs: anchor.timeUs, endUs: anchor.timeUs},
      ];
    case 'counter':
      return [
        {
          kind: 'counter',
          name: anchor.name,
          timeUs: anchor.timeUs,
          pid: anchor.pid,
        },
      ];
    default: {
      const exhaustive: never = anchor;
      return exhaustive;
    }
  }
}

/** Returns whether the current browser platform is macOS or iOS. */
function detectMacPlatform(): boolean {
  if (typeof navigator === 'undefined') return false;
  const nav = navigator as Navigator & {userAgentData?: {platform?: string}};
  const platform =
    nav.userAgentData?.platform || nav.platform || nav.userAgent || '';
  return /mac|iphone|ipad|ipod/i.test(platform);
}

interface ParsedBoxSelectionPayload {
  isBoxSelection: boolean;
  // Whether events, and not only counter samples, are selected.
  hasEvents: boolean;
  anchor: RegionAnnotationAnchor | null;
}

function preferFinite(
  preferred: number | undefined,
  fallback: unknown,
): unknown {
  return Number.isFinite(preferred) ? preferred : fallback;
}

/**
 * Parses an `events_selected_data` JSON payload once, identifying whether it
 * came from a Select-mode box selection (carrying `metrics`, `rawEvents`, or
 * `counters` rather than a StaticKernelViewer Timing-mode range summary) and
 * extracting its `RegionAnnotationAnchor` when available.
 */
function parseSelectModeBoxSelection(
  dataString?: string,
  bounds?: Readonly<
    Pick<EventsSelectedEventDetail, 'selectionStartUs' | 'selectionExtentUs'>
  >,
): ParsedBoxSelectionPayload {
  if (!dataString) {
    return {isBoxSelection: false, hasEvents: false, anchor: null};
  }
  try {
    const parsed: unknown = JSON.parse(dataString);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return {isBoxSelection: false, hasEvents: false, anchor: null};
    }
    const obj = parsed as Record<string, unknown>;
    const isBoxSelection =
      'metrics' in obj || 'rawEvents' in obj || 'counters' in obj;
    if (!isBoxSelection) {
      return {isBoxSelection: false, hasEvents: false, anchor: null};
    }
    const hasEvents = [obj['metrics'], obj['rawEvents']].some(
      (events) => Array.isArray(events) && events.length > 0,
    );
    const startUs = preferFinite(
      bounds?.selectionStartUs,
      obj['selectionStartUs'],
    );
    const extentUs = preferFinite(
      bounds?.selectionExtentUs,
      obj['selectionExtentUs'],
    );
    if (
      typeof startUs !== 'number' ||
      !Number.isFinite(startUs) ||
      typeof extentUs !== 'number' ||
      !Number.isFinite(extentUs) ||
      extentUs < 0
    ) {
      return {isBoxSelection: true, hasEvents, anchor: null};
    }
    let eventCount = 0;
    const metrics = obj['metrics'];
    if (Array.isArray(metrics)) {
      for (const item of metrics) {
        if (item && typeof item === 'object') {
          const count = (item as Record<string, unknown>)['count'];
          if (
            typeof count === 'number' &&
            Number.isFinite(count) &&
            Number.isInteger(count) &&
            count > 0
          ) {
            eventCount += count;
          }
        }
      }
    }
    const counters = obj['counters'];
    if (Array.isArray(counters)) {
      eventCount += counters.length;
    }
    if (extentUs === 0 && eventCount === 0) {
      return {isBoxSelection: true, hasEvents, anchor: null};
    }
    return {
      isBoxSelection: true,
      hasEvents,
      anchor: {
        kind: 'region',
        startUs,
        endUs: startUs + extentUs,
        eventCount,
      },
    };
  } catch {
    return {isBoxSelection: false, hasEvents: false, anchor: null};
  }
}

function hasPrimaryModifier(event: KeyboardEvent, isMac: boolean): boolean {
  return isMac
    ? event.metaKey && !event.ctrlKey
    : event.ctrlKey && !event.metaKey;
}

/**
 * Returns whether `event` is the browser shortcut for "find in page": Cmd+F on
 * macOS, or Ctrl+F on other platforms.
 */
function isFindInPageShortcut(event: KeyboardEvent, isMac: boolean): boolean {
  return (
    hasPrimaryModifier(event, isMac) &&
    !event.altKey &&
    !event.shiftKey &&
    event.key.toLowerCase() === 'f'
  );
}

/**
 * Classifies a keyboard event as unified Undo (`Ctrl/Cmd+Z`), Redo
 * (`Ctrl/Cmd+Shift+Z` or non-macOS `Ctrl+Y`), or neither.
 */
function getUndoRedoShortcut(
  event: KeyboardEvent,
  isMac: boolean,
): 'undo' | 'redo' | null {
  if (event.altKey || !hasPrimaryModifier(event, isMac)) return null;
  const key = event.key.toLowerCase();
  if (key === 'z') return event.shiftKey ? 'redo' : 'undo';
  if (!isMac && !event.shiftKey && key === 'y') return 'redo';
  return null;
}

function getViewHistoryShortcut(
  event: KeyboardEvent,
): 'back' | 'forward' | null {
  if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) {
    return null;
  }
  if (event.key === 'ArrowLeft') return 'back';
  if (event.key === 'ArrowRight') return 'forward';
  return null;
}

/** Returns whether the user currently has a non-empty DOM text selection. */
function hasNonEmptyDomSelection(): boolean {
  const selection = window.getSelection();
  return Boolean(
    selection && selection.rangeCount > 0 && !selection.isCollapsed,
  );
}

function clearDeprecatedStorageKeys(): void {
  for (const key of DEPRECATED_STORAGE_KEYS) {
    window.localStorage.removeItem(key);
  }
}

/**
 * The name of the event selected custom event, dispatched from WASM in Trace
 * Viewer v2.
 */
export const EVENT_SELECTED_EVENT_NAME = 'eventselected';

/**
 * The name of the event hovered custom event, dispatched from WASM in Trace
 * Viewer v2.
 */
export const EVENT_HOVERED_EVENT_NAME = 'eventhovered';

/**
 * The name of the events selected custom event, dispatched from WASM in Trace
 * Viewer v2.
 */
export const EVENTS_SELECTED_EVENT_NAME = 'events_selected';

/**
 * The detail of an 'EventsSelected' custom event. The properties are quoted to
 * prevent renaming during minification.
 */
export declare interface EventsSelectedEventDetail {
  // tslint:disable-next-line:enforce-name-casing
  events_selected_data: string;
  selectionStartUs?: number;
  selectionExtentUs?: number;
}

// Type guard for the 'EventsSelected' custom event.
function isEventsSelectedEvent(
  event: Event,
): event is CustomEvent<EventsSelectedEventDetail> {
  if (!(event instanceof CustomEvent)) return false;
  const detail = event.detail as unknown;
  return (
    typeof detail === 'object' &&
    detail !== null &&
    'events_selected_data' in detail &&
    typeof (detail as EventsSelectedEventDetail).events_selected_data ===
      'string'
  );
}


/**
 * Represents a lightweight reference to a connected flow endpoint (inbound or
 * outbound) emitted by C++ `flow_event_data` (`event_data.h`).
 *
 * Unlike full event details (such as `EntrySelectedEventDetail` or
 * `SelectedEvent`), which contain heavy properties (`args`, `hloOpName`,
 * `hloModuleName`, full attributes, etc.) representing the selected event
 * itself, `FlowEventDetail` provides only minimal endpoint metadata
 * (`eventIndex`, `name`, `startUs`, `durationUs`, formatted timestamps, and
 * optional `pid`). This is used to render navigable flow links in the event
 * details drawer and jump to or select the target event via `revealEvent`
 * without transporting complete event payloads.
 */
export declare interface FlowEventDetail {
  eventIndex: number;
  name: string;
  startUs: number;
  durationUs: number;
  startUsFormatted: string;
  durationUsFormatted: string;
  pid?: number;
}

/**
 * The detail of an 'EntrySelected' custom event. The properties are quoted to
 * prevent renaming during minification.
 */
export declare interface EntrySelectedEventDetail {
  eventIndex: number;
  name: string;
  startUs: number;
  durationUs: number;
  selfTimeUs?: number;
  startUsFormatted: string;
  durationUsFormatted: string;
  pid?: number;
  uid?: string;
  hloModuleName?: string;
  containingModuleName?: string;
  hloOpName?: string;
  args?: Record<string, string>;
  trackName?: string;
  inboundFlows?: FlowEventDetail[];
  outboundFlows?: FlowEventDetail[];
  isCounter?: boolean;
  counterValue?: number;
  counterValueFormatted?: string;
}

// Type guard for the 'EntrySelected' custom event.
function isEntrySelectedEvent(
  event: Event,
): event is CustomEvent<EntrySelectedEventDetail> {
  if (!(event instanceof CustomEvent)) return false;
  const detail = event.detail as unknown;
  return (
    typeof detail === 'object' &&
    detail !== null &&
    'eventIndex' in detail &&
    (detail as {eventIndex: unknown}).eventIndex !== undefined
  );
}


/**
 * The interface for a selected event.
 */
export interface SelectedEvent {
  eventIndex?: number;
  name: string;
  startUs?: number;
  durationUs?: number;
  selfTimeUs?: number;
  startUsFormatted?: string;
  durationUsFormatted?: string;
  stackTraceLinkHtml?: string;
  rooflineModelLinkHtml?: string;
  graphViewerLinkHtml?: string;
  hloOpStatsLinkHtml?: string;
  kernelViewerLinkHtml?: string;
  stepGroupLinkHtml?: string;
  hloModule?: string;
  containingModuleName?: string;
  hloOpName?: string;
  adjacentNodes?: AdjacentNodesResponse;
  /** Set while the selected operation's full graph is loading. */
  pendingGraphKey?: string;
  args?: Record<string, unknown>;
  pid?: number;
  tid?: number;
  ts?: number;
  dur?: number;
  ph?: string;
  uid?: string;
  trackName?: string;
  source?: string;
  inboundFlows?: FlowEventDetail[];
  outboundFlows?: FlowEventDetail[];
  isCounter?: boolean;
  counterValue?: number;
  counterValueFormatted?: string;
  /**
   * The event as returned by the backend event details response, rendered as
   * is in the details panel.
   */
  rawEvent?: {[key: string]: unknown};
  [key: string]: unknown;
}

/** Returns an identity key for the given selected event. */
export function getSelectedEventId(
  event?: SelectedEvent | null,
): string | undefined {
  if (!event) {
    return undefined;
  }
  if (event.eventIndex !== undefined || event.uid !== undefined) {
    return `${event.eventIndex ?? ''}:${event.uid ?? ''}`;
  }
  return `${event.startUs ?? ''}:${event.durationUs ?? ''}`;
}

/**
 * The interface for selected event property.
 */
export declare interface SelectedEventProperty {
  property?: string;
  value?: string | number;
  name?: string;
  eventIndex?: number;
  startUs?: number;
  durationUs?: number;
  occurrences?: number;
  /** Shortest duration in a group of events that share a name. */
  minDurationUs?: number;
  maxDurationUs?: number;
  /** Population standard deviation of the durations in the group. */
  stdDurationUs?: number;
  p50DurationUs?: number;
  p90DurationUs?: number;
  /**
   * Number of events in each of the equal-width duration bins that span
   * `minDurationUs` to `maxDurationUs`.
   */
  histogramBins?: readonly number[];
  /** Occurrences of the group by start time. Long groups are truncated. */
  instances?: readonly SelectedEventOccurrence[];
  [key: string]:
    | string
    | number
    | readonly number[]
    | readonly SelectedEventOccurrence[]
    | undefined;
}

/** Represents a single trace event parsed from WASM rawEvents responses for Drill-down. */
export declare interface RawEventItem {
  name: string;
  eventIndex: number;
  startUs: number;
  durationUs: number;
}

/** A labeled value shown in the metrics strip of the source code tooltip. */
export declare interface TooltipStat {
  label: string;
  value: string;
  /** Optional secondary text rendered after the value in a muted style. */
  detail?: string;
  /** Explanation shown on hover when the tooltip is pinned. */
  title: string;
}

/** A clickable stack frame entry in the source code tooltip footer. */
export declare interface TooltipFrameCrumb {
  index: number;
  label: string;
  title: string;
}

/** Canonical display order for properties shown in the right details pane. */
export const RIGHT_SIDE_PROPERTY_ORDER: Record<string, number> = {
  'HLO Text': 1,
  'Stack Trace': 2,
  'Operands': 3,
  'Consumers': 4,
};

/**
 * Returns whether a selected event property represents HLO instruction text.
 * Matches properties named 'HLO Text' or 'hlo_text', as well as
 * 'Start Stack Trace' whose value looks like an HLO instruction.
 */
export function isHloTextProperty(prop: SelectedEventProperty): boolean {
  const p = prop['property'];
  if (p === 'HLO Text' || p === 'hlo_text') {
    return true;
  }
  if (p === 'Start Stack Trace') {
    const val = typeof prop['value'] === 'string' ? prop['value'] : '';
    return val.includes(' = ') || val.trim().startsWith('%');
  }
  return false;
}

/**
 * Returns a short single-line preview of a collapsed property (such as
 * HLO instruction or Stack Trace) with ellipsis when collapsed in the
 * details panel.
 */
export function getCollapsedPreview(value: string, maxLength = 60): string {
  if (!value) return '';
  const singleLine = value.replace(/\s+/g, ' ').trim();
  if (singleLine.length <= maxLength) {
    return `${singleLine} ...`;
  }
  let cutIndex = singleLine.lastIndexOf(', ', maxLength);
  if (cutIndex >= 20) {
    return `${singleLine.slice(0, cutIndex + 1).trim()} ...`;
  }
  cutIndex = singleLine.lastIndexOf(' ', maxLength);
  if (cutIndex >= 20) {
    return `${singleLine.slice(0, cutIndex).trim()} ...`;
  }
  return `${singleLine.slice(0, maxLength).trim()} ...`;
}

/**
 * Formats the search result counter shown in the search box, e.g. `3 of 128`.
 * Shows the number of matches before the user steps to the first one, and
 * `No results` when nothing matches.
 */
export function formatSearchResultCount(index: number, count: number): string {
  if (count <= 0) return 'No results';
  if (index < 0) return count === 1 ? '1 result' : `${count} results`;
  return `${index + 1} of ${count}`;
}

/** Event name for mouse mode changes. */
export const MOUSE_MODE_CHANGED_EVENT_NAME = 'mouse_mode_changed';

/** Detail for mouse mode changed event. */
export declare interface MouseModeChangedEventDetail {
  mouseMode: number;
}

/** Type guard for MouseModeChangedEvent. */
export function isMouseModeChangedEvent(
  event: Event,
): event is CustomEvent<MouseModeChangedEventDetail> {
  return !!(
    event instanceof CustomEvent &&
    event.detail &&
    typeof event.detail.mouseMode === 'number'
  );
}

/** Event emitted when the timeline's view back/forward availability changes. */
export const VIEW_HISTORY_CHANGED_EVENT_NAME = 'view_history_changed';

/** Detail for view history changed event. */
export declare interface ViewHistoryChangedEventDetail {
  canGoBack: boolean;
  canGoForward: boolean;
}

/** Type guard for ViewHistoryChangedEvent. */
export function isViewHistoryChangedEvent(
  event: Event,
): event is CustomEvent<ViewHistoryChangedEventDetail> {
  return !!(
    event instanceof CustomEvent &&
    event.detail &&
    typeof event.detail.canGoBack === 'boolean' &&
    typeof event.detail.canGoForward === 'boolean'
  );
}

/** Event emitted by WASM when the user edits selected time ranges on canvas. */
export const SELECTED_TIME_RANGES_CHANGED_EVENT_NAME =
  'selected_time_ranges_changed';

/** Detail for `selected_time_ranges_changed`. */
export declare interface SelectedTimeRangesChangedEventDetail {
  ranges: ReadonlyArray<{startUs: number; endUs: number}>;
  resizedRange?: ResizedCanvasRange;
}

/** Type guard for `selected_time_ranges_changed`. */
export function isSelectedTimeRangesChangedEvent(
  event: Event,
): event is CustomEvent<SelectedTimeRangesChangedEventDetail> {
  if (!(event instanceof CustomEvent) || !event.detail) return false;
  const detail = event.detail as Record<string, unknown>;
  const ranges = detail['ranges'];
  const resized = detail['resizedRange'];
  const validResized =
    resized === undefined ||
    (typeof resized === 'object' &&
      resized !== null &&
      typeof (resized as Record<string, unknown>)['fromStartUs'] === 'number' &&
      typeof (resized as Record<string, unknown>)['fromEndUs'] === 'number' &&
      typeof (resized as Record<string, unknown>)['toStartUs'] === 'number' &&
      typeof (resized as Record<string, unknown>)['toEndUs'] === 'number');
  return (
    validResized &&
    Array.isArray(ranges) &&
    ranges.every(
      (r) =>
        r &&
        typeof r === 'object' &&
        typeof (r as Record<string, unknown>)['startUs'] === 'number' &&
        typeof (r as Record<string, unknown>)['endUs'] === 'number',
    )
  );
}

/** Event emitted by WASM when the user adds or removes a bookmark on canvas. */
export const BOOKMARKS_CHANGED_EVENT_NAME = 'bookmarks_changed';

/** Event emitted by WASM when `Application::ResetDataset()` clears dataset state. */
export const DATASET_RESET_EVENT_NAME = 'dataset_reset';

/** Detail for `bookmarks_changed`. */
export declare interface BookmarksChangedEventDetail {
  bookmarks: ReadonlyArray<{timeUs: number}>;
}

/** Type guard for `bookmarks_changed`. */
export function isBookmarksChangedEvent(
  event: Event,
): event is CustomEvent<BookmarksChangedEventDetail> {
  if (!(event instanceof CustomEvent) || !event.detail) return false;
  const bookmarks = (event.detail as Record<string, unknown>)['bookmarks'];
  return (
    Array.isArray(bookmarks) &&
    bookmarks.every(
      (b) =>
        b &&
        typeof b === 'object' &&
        typeof (b as Record<string, unknown>)['timeUs'] === 'number',
    )
  );
}

/** Event emitted by WASM when clicking a canvas time-range or bookmark pill. */
export const EDIT_ANNOTATION_LABEL_EVENT_NAME = 'edit_annotation_label';

/** Detail for `edit_annotation_label` targeting a canvas time range. */
export declare interface EditTimeRangeAnnotationLabelEventDetail {
  kind: 'time_range';
  startUs: number;
  endUs: number;
  label?: string;
  screenX?: number;
  screenY?: number;
}

/** Detail for `edit_annotation_label` targeting a canvas bookmark. */
export declare interface EditBookmarkAnnotationLabelEventDetail {
  kind: 'bookmark';
  timeUs: number;
  label?: string;
  screenX?: number;
  screenY?: number;
}

/** Detail for `edit_annotation_label`. */
export type EditAnnotationLabelEventDetail =
  | EditTimeRangeAnnotationLabelEventDetail
  | EditBookmarkAnnotationLabelEventDetail;

/** State of the floating inline canvas label editor. */
export interface CanvasLabelEditorState {
  readonly anchor: TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor;
  readonly leftPx: number;
  readonly topPx: number;
  text: string;
  /**
   * The thread whose note the editor shows, as it was when it was shown, or
   * undefined if the mark had no thread.
   */
  readonly shownThread?: CommentThread;
  saveFailed?: boolean;
  /** Why the note was not saved, if the store that rejected it said so. */
  saveError?: string;
  /**
   * True when the draft collided with an unseen change and must not overwrite
   * it on passive blur/resize without explicit confirmation.
   */
  hasConflict?: boolean;
}

// Bound pending edits across sessions, including saves that may still fail.
const MAX_PENDING_CANVAS_NOTES = 16;
const MAX_PENDING_CANVAS_TEXT_BYTES = 64 * 1024;

/** A canvas note that could not be saved after its editor was closed. */
export interface UnsavedCanvasNote {
  readonly sessionId: string;
  readonly editor: CanvasLabelEditorState;
  readonly revision: number;
}

function isCanvasNoteEdited(editor: CanvasLabelEditorState): boolean {
  return editor.text.trim() !== (editor.shownThread?.text.trim() ?? '');
}

/**
 * Returns what to tell the user if the note of a canvas mark is not the one any
 * more that its editor has shown, or undefined if it still is.
 */
function describeCanvasNoteConflict(
  shown: CommentThread | undefined,
  latest: CommentThread | undefined,
): string | undefined {
  const shownText = shown?.text.trim() ?? '';
  const latestText = latest?.text.trim() ?? '';
  if (shownText === latestText && (!latestText || shown?.id === latest?.id)) {
    return undefined;
  }
  return latestText
    ? `This note was changed to “${truncateAnnotationSnippet(latestText)}”. Save again to replace it.`
    : 'This note was removed or resolved. Save again to add yours.';
}

/** Type guard for `edit_annotation_label`. */
export function isEditAnnotationLabelEvent(
  event: Event,
): event is CustomEvent<EditAnnotationLabelEventDetail> {
  if (!(event instanceof CustomEvent) || !event.detail) return false;
  const d = event.detail as Record<string, unknown>;
  if (d['kind'] === 'time_range') {
    return (
      typeof d['startUs'] === 'number' &&
      Number.isFinite(d['startUs']) &&
      typeof d['endUs'] === 'number' &&
      Number.isFinite(d['endUs'])
    );
  }
  if (d['kind'] === 'bookmark') {
    return typeof d['timeUs'] === 'number' && Number.isFinite(d['timeUs']);
  }
  return false;
}

/** `localStorage` key of the mouse mode that the user chose last. */
const MOUSE_MODE_STORAGE_KEY = 'xprof_trace_viewer_mouse_mode';

/**
 * Returns the mouse mode that the user chose last, or `MouseMode.PAN` if no
 * valid mode is saved.
 */
function loadSavedMouseMode(): MouseMode {
  let saved: string | null = null;
  try {
    saved = window.localStorage.getItem(MOUSE_MODE_STORAGE_KEY);
  } catch {
    // Storage can be unavailable, e.g. in sandboxed iframes.
  }
  const savedMode = Number(saved);
  return (
    MOUSE_MODE_DEFINITIONS.find(({mode}) => mode === savedMode)?.mode ??
    MouseMode.PAN
  );
}

/** Saves `mode` as the mouse mode that the user chose last. */
function saveMouseMode(mode: MouseMode): void {
  try {
    window.localStorage.setItem(MOUSE_MODE_STORAGE_KEY, String(mode));
  } catch {
    // Storage can be unavailable or full. The mode still applies until the
    // page is reloaded.
  }
}

// The tutorials to display while the trace viewer is loading.
const TUTORIALS = Object.freeze([
  'Pan: A/D or Shift+Scroll or Drag',
  'Zoom: W/S or Ctrl+Scroll',
  'Scroll: Up/Down Arrow or Scroll',
]);

// The interval at which to rotate the tutorials.
const TUTORIAL_ROTATION_INTERVAL_MS = 3_000;
const COLD_MINI_GRAPH_LOADING_DELAY_MS = 150;

/**
 * Duration (ms) to keep `.pulsing` on the toolbar Tour button after the tour
 * shrinks into it, matching the CSS pulse delay (180ms) + duration (900ms).
 */
const TOUR_BUTTON_PULSE_MS = 1_100;

declare interface TrackView extends Element {
  onEndPanScan_(event: Event): void;
  onEndSelection_(event: Event): void;
  onEndZoom_(event: Event): void;
}

declare interface TfTraceViewer {
  _traceViewer?: {trackView?: TrackView | null};
}

/** A trace viewer container component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,
  standalone: true,
  schemas: [CUSTOM_ELEMENTS_SCHEMA],
  selector: 'trace-viewer-container',
  templateUrl: './trace_viewer_container.ng.html',
  styleUrls: ['./trace_viewer_container.scss'],
  host: {
    '[class.dark-theme]': 'useTraceViewerV2 && isDarkTheme',
    '[attr.data-theme]': 'useTraceViewerV2 && isDarkTheme ? "dark" : null',
  },
  providers: [
    CommentDraftStore,
    {
      // Let the pointer pass through Material tooltips. Otherwise moving onto
      // a tooltip shown from inside the pinned source code tooltip counts as
      // leaving it (the overlay lives outside this component) and unpins it.
      provide: MAT_TOOLTIP_DEFAULT_OPTIONS,
      useValue: {
        showDelay: 0,
        hideDelay: 0,
        touchendHideDelay: 1500,
        disableTooltipInteractivity: true,
      },
    },
  ],
  imports: [
    AngularSplitModule,
    CommonModule,
    FeatureOnboardingTour,
    KernelMinimap,
    MatIconModule,
    MatProgressBarModule,
    PipesModule,
    TimelinePlayer,
    FormsModule,
    MatButtonModule,
    MatFormFieldModule,
    MatInputModule,
    MatMenuModule,
    MatProgressSpinnerModule,
    MatSidenavModule,
    MatSortModule,
    MatTableModule,
    MatTabsModule,
    MatTooltipModule,
    NgxJsonViewerModule,
    CommentsPanel,
    ButtonKeyboardActivationDirective,
    DurationHistogram,
    MultiSelectOccurrences,
    RightSidePanelRail,
  ],
})
export class TraceViewerContainer
  implements OnInit, OnDestroy, AfterViewInit, OnChanges
{
  private static readonly EMPTY_FLOWS: readonly FlowEventDetail[] =
    Object.freeze([]);
  static readonly MAX_DISPLAYED_FLOWS = 50;

  @Input() traceViewerModule: TraceViewerV2Module | null = null;
  /**
   * URL of the legacy (v1) `trace_viewer_index.html` page, used as the `src`
   * of the v1 iframe. Under `useTraceViewerV2` that iframe is hidden but still
   * rendered, so it still navigates to this URL: v2 hosts must leave it unset
   * and feed data via `traceViewerModule.loadTraceData` instead of binding a
   * raw trace-data URL here.
   */
  @Input() url = '';
  @Input() useTraceViewerV2 = true;
  @Input() showHelpButton = false;
  @Input() selectedEvent?: SelectedEvent | null;
  /**
   * The selected event rendered as an auto-traversed JSON tree in Trace
   * Viewer v2 (identity, timing and the full args map, with the stack trace
   * already resolved into args). Derived from `selectedEvent` whenever it
   * changes; `undefined` until the event's args are available.
   */
  selectedEventJson?: Record<string, unknown>;
  @Input() searching = false;

  /** Whether the timeline player applies */
  enableTimelinePlayer = false;

  /** Whether the timeline overview minimap bar is enabled via feature flag. */
  enableMinimap = false;

  /**
   * Compact 5-swatch category legend rendered above the canvas when semantic
   * op-category coloring is active. Empty when disabled.
   */
  @Input() opCategoryLegendItems: readonly OpCategoryLegendItem[] = [];

  /** Whether the active Trace Viewer v2 canvas palette is dark-themed. */
  @Input() isDarkPalette = false;

  /**
   * Opts a host (such as a live-streaming host) out of the built-in overview
   * minimap bar even when `enable_minimap` defaults to true.
   */
  @Input() disableMinimap = false;

  /** Projected minimap from hosts like StaticKernelViewer (avoids rendering a duplicate). */
  @ContentChild(KernelMinimap) projectedMinimap?: KernelMinimap;

  /** Cached annotation/bookmark markers bound to the overview minimap. */
  protected minimapAnnotationMarkers: readonly MinimapAnnotationMarker[] = [];

  /** Cached selected-event indicator bound to the overview minimap. */
  protected minimapSelectedIndicator?: MinimapSelectedIndicator;

  private readonly minimapMarkerAnchorById = new Map<
    string,
    AnnotationAnchor
  >();

  private cachedStoredThreads?: readonly CommentThread[];

  private get isBuiltInMinimapActive(): boolean {
    return (
      this.useTraceViewerV2 &&
      this.enableMinimap &&
      !this.disableMinimap &&
      !this.projectedMinimap
    );
  }

  onMinimapVisibleRangeChange(range: {startUs: number; endUs: number}): void {
    this.commitCanvasLabelEdit();
    const app = this.traceViewerModule?.application?.instance();
    if (app?.setUserVisibleRange) {
      app.setUserVisibleRange(range.startUs, range.endUs);
    } else {
      app?.setVisibleRange?.(range.startUs, range.endUs);
    }
  }

  onMinimapDraggingChange(dragging: boolean): void {
    this.traceViewerModule?.SetMinimapDragging?.(dragging);
  }

  onMinimapSelectEvent(eventIndex: number): void {
    this.traceViewerModule?.application?.instance()?.selectEvent?.(eventIndex);
  }

  onMinimapAnnotationMarkerClick(marker: MinimapAnnotationMarker): void {
    this.commitCanvasLabelEdit();
    const anchor = this.minimapMarkerAnchorById.get(marker.id);
    if (anchor) {
      this.locateAnnotation(anchor);
      return;
    }
    if (marker.kind === 'bookmark') {
      this.locateAnnotation({kind: 'bookmark', timeUs: marker.startUs});
    } else if (marker.kind === 'time_range') {
      this.locateAnnotation({
        kind: 'time_range',
        startUs: marker.startUs,
        endUs: marker.endUs,
      });
    }
  }

  private syncMinimapSelectedIndicator(): void {
    this.minimapSelectedIndicator = this.isBuiltInMinimapActive
      ? toMinimapSelectedIndicator(this.selectedEvent)
      : undefined;
  }

  private getCurrentAnnotationThreads(): readonly CommentThread[] {
    if (!this.isAnnotationsStorageActive) return [];
    if (
      this.commentsPanel?.sessionId() === this.commentsSessionId &&
      this.commentsPanel.hasLoadedSnapshot()
    ) {
      return this.commentsPanel.currentThreads();
    }
    return this.loadThreadsFromStore(this.commentsSessionId);
  }

  private refreshMinimapAnnotationMarkers(
    threads?: readonly CommentThread[],
    persisted = true,
  ): void {
    if (threads !== undefined && persisted && this.isAnnotationsStorageActive) {
      this.cachedStoredThreads = threads;
    }
    // The minimap still shows the outgoing trace until the next session's data
    // arrives, so markers of the next session would be on the wrong trace.
    if (!this.isBuiltInMinimapActive || this.canvasShowsPreviousSession) {
      if (this.minimapAnnotationMarkers.length > 0) {
        this.minimapAnnotationMarkers = [];
      }
      this.minimapMarkerAnchorById.clear();
      return;
    }
    const activeThreads = threads ?? this.getCurrentAnnotationThreads();
    this.minimapMarkerAnchorById.clear();
    const openMarkers: MinimapAnnotationMarker[] = [];
    for (const thread of activeThreads) {
      const projected = toMinimapAnnotationMarker(thread);
      if (!projected) continue;
      openMarkers.push(projected.marker);
      this.minimapMarkerAnchorById.set(projected.marker.id, projected.anchor);
    }
    this.minimapAnnotationMarkers = combineMinimapAnnotationMarkers(
      openMarkers,
      this.currentCanvasBookmarks,
      this.currentCanvasRanges,
      (timeUs) => formatAnnotationLabel({kind: 'bookmark', timeUs}),
      (startUs, endUs) =>
        formatAnnotationLabel({kind: 'time_range', startUs, endUs}),
    );
  }

  private handleTimelineRedrawRequest = () => {
    if (!this.traceViewerModule) return;
    this.traceViewerModule.application.instance().scheduleForcedRedraw();
  };

  hoveredEvent?: SelectedEvent | null;
  hoveredEventMouseX = 0;
  hoveredEventMouseY = 0;

  @Input() eventDetailColumns: string[] = [];
  @Input() selectionStartFormat?: string;
  @Input() selectionExtentFormat?: string;

  private readonly route: ActivatedRoute = inject(ActivatedRoute);
  private readonly cdRef = inject(ChangeDetectorRef);
  private sessionId: string | undefined = undefined;

  /** Whether the component is currently in fullscreen mode. */
  isFullscreen = false;

  private readFeatureFlag(flagName: string): boolean {
    try {
      const stored = window.localStorage.getItem(`xprof_ff_${flagName}`);
      if (stored !== null) {
        return stored === 'true';
      }
    } catch {
      // ignore
    }
    return getDefaultFeatureFlag(flagName);
  }

  /** Whether the `bookmarks` feature flag is enabled for this session. */
  protected bookmarksEnabled = getDefaultFeatureFlag('bookmarks');

  /** Toggles the fullscreen mode for the trace viewer component. */
  toggleFullscreen(): void {
    const element = this.el.nativeElement as HTMLElement;
    if (this.isFullscreen) {
      if (document.exitFullscreen) {
        void document.exitFullscreen();
      }
    } else {
      if (element.requestFullscreen) {
        void element.requestFullscreen();
      }
    }
  }

  isSingleEventTable(): boolean {
    return this.eventDetailColumns.length <= 2;
  }

  showMetricsTable(): boolean {
    return this.metricsDataSource.data.length > 0;
  }

  activeMultiEventTableCount(): number {
    let count =
      (this.showMetricsTable() ? 1 : 0) +
      (this.countersDataSource.data.length > 0 ? 1 : 0);
    return count;
  }

  getColumnHeader(col: string): string {
    if (this.isSingleEventTable()) {
      return '';
    }
    switch (col) {
      case 'wallDuration':
        return 'Wall Duration';
      case 'selfTime':
        return 'Self Time';
      case 'avgWallDuration':
        return 'Avg Wall Duration';
      case 'occurrences':
        return 'Occurrences';
      case 'counter':
        return 'Counter';
      case 'series':
        return 'Series';
      case 'time':
        return 'Time';
      case 'value':
        return 'Value';
      default:
        return 'Name';
    }
  }

  isPropertyBold(col: string): boolean {
    return this.isSingleEventTable() && col === 'property';
  }

  getCellContent(element: SelectedEventProperty, col: string): string {
    const val = element[col];
    if (val === undefined || val === null) {
      return '';
    }
    if (col === 'property' || col === 'value') {
      return String(val);
    }
    if (col.includes('Time') || col.includes('Duration')) {
      if (typeof val === 'number') {
        return `${val.toFixed(2)}us`;
      }
      return String(val) + 'us';
    }
    return String(val);
  }

  isEventLink(col: string, element: SelectedEventProperty): boolean {
    return (
      col === 'name' &&
      element.occurrences === 1 &&
      typeof element.name === 'string' &&
      element.name.length > 0 &&
      element.eventIndex !== undefined &&
      element.eventIndex >= 0 &&
      element.startUs !== undefined &&
      element.durationUs !== undefined
    );
  }

  private revealOrDrillDown(
    eventIndex: number,
    name: string,
    startUs: number,
    durationUs: number,
  ): void {
    const app = this.traceViewerModule?.application?.instance();
    if (app?.revealEvent) {
      app.revealEvent(eventIndex, name, startUs, durationUs);
      return;
    }
    this.drillDownEvent.emit(eventIndex);
  }

  onMetricsEventClick(element: SelectedEventProperty): void {
    if (
      element.eventIndex === undefined ||
      element.eventIndex < 0 ||
      !element.name ||
      element.startUs === undefined ||
      element.durationUs === undefined
    ) {
      return;
    }
    this.revealOrDrillDown(
      element.eventIndex,
      element.name,
      element.startUs,
      element.durationUs,
    );
  }

  /** The group of selected events whose details are shown below its row. */
  protected expandedGroup?: SelectedEventProperty;

  /** Row predicate of the details row, which only the expanded group has. */
  protected readonly isExpandedGroup = (
    index: number,
    group: SelectedEventProperty,
  ): boolean => group === this.expandedGroup;

  /**
   * Returns whether a group of several events has a duration distribution or
   * occurrences to show.
   */
  protected isExpandableGroup(group: SelectedEventProperty): boolean {
    return (
      (group.occurrences ?? 0) > 1 &&
      (group.minDurationUs !== undefined || group.instances !== undefined)
    );
  }

  /** Expands the details of a group, or collapses them if they are shown. */
  protected toggleGroup(
    group: SelectedEventProperty,
    table: MatTable<SelectedEventProperty>,
  ): void {
    this.expandedGroup = this.expandedGroup === group ? undefined : group;
    // The details row depends on the expanded group, which is not table data.
    table.renderRows();
  }

  /**
   * Goes to an occurrence of a group. The viewer finds the event by its name
   * and time as well as its index, because a refetch of the trace can move
   * the event to another index. A viewer that cannot do so gets the index.
   */
  protected onOccurrenceSelected(
    group: SelectedEventProperty,
    occurrence: SelectedEventOccurrence,
  ): void {
    if (group.name === undefined) {
      this.drillDownEvent.emit(occurrence.eventIndex);
      return;
    }
    this.revealOrDrillDown(
      occurrence.eventIndex,
      group.name,
      occurrence.startUs,
      occurrence.durationUs,
    );
  }

  leftSideProperties: SelectedEventProperty[] = [];
  rightSideProperties: SelectedEventProperty[] = [];

  get inboundFlows(): readonly FlowEventDetail[] {
    return this.selectedEvent?.inboundFlows ?? TraceViewerContainer.EMPTY_FLOWS;
  }

  get outboundFlows(): readonly FlowEventDetail[] {
    return (
      this.selectedEvent?.outboundFlows ?? TraceViewerContainer.EMPTY_FLOWS
    );
  }

  private truncateFlows(
    flows: readonly FlowEventDetail[],
  ): readonly FlowEventDetail[] {
    return flows.length > TraceViewerContainer.MAX_DISPLAYED_FLOWS
      ? flows.slice(0, TraceViewerContainer.MAX_DISPLAYED_FLOWS)
      : flows;
  }

  private calculateOverflowCount(flows: readonly FlowEventDetail[]): number {
    return Math.max(0, flows.length - TraceViewerContainer.MAX_DISPLAYED_FLOWS);
  }

  get displayedInboundFlows(): readonly FlowEventDetail[] {
    return this.truncateFlows(this.inboundFlows);
  }

  get displayedOutboundFlows(): readonly FlowEventDetail[] {
    return this.truncateFlows(this.outboundFlows);
  }

  get inboundOverflowCount(): number {
    return this.calculateOverflowCount(this.inboundFlows);
  }

  get outboundOverflowCount(): number {
    return this.calculateOverflowCount(this.outboundFlows);
  }

  selectedEventPropertiesDataSource =
    new MatTableDataSource<SelectedEventProperty>();
  metricsDataSource = new MatTableDataSource<SelectedEventProperty>();
  countersDataSource = new MatTableDataSource<SelectedEventProperty>();

  metricsColumns = [
    'name',
    'occurrences',
    'wallDuration',
    'selfTime',
    'avgWallDuration',
  ];
  counterColumns = ['counter', 'series', 'time', 'value'];

  @Input() set selectedEventProperties(data: SelectedEventProperty[]) {
    const prevHloTextProp = this.rightSideProperties.find(
      (p) => p.property === 'HLO Text',
    );
    const hadFocusInMiniGraph = this.isFocusInsideMiniGraph();
    const hadFocusOnBackBtn = this.isFocusOnMiniGraphBackButton();
    this.selectedEventPropertiesDataSource.data = data;

    const metrics = data.filter((prop) => prop.hasOwnProperty('occurrences'));
    const counters = data.filter((prop) => prop.hasOwnProperty('counter'));

    // A selection of events that all share one name shows its details at once.
    // This is set before the table data, which renders the rows.
    this.expandedGroup =
      metrics.length === 1 && this.isExpandableGroup(metrics[0])
        ? metrics[0]
        : undefined;
    this.metricsDataSource.data = metrics;
    this.countersDataSource.data = counters;

    this.leftSideProperties = data.filter((prop) => {
      const p = prop['property'];
      return (
        p !== 'Operands' &&
        p !== 'Consumers' &&
        p !== 'Start Stack Trace' &&
        !isHloTextProperty(prop)
      );
    });

    const seenProperties = new Set<string>();
    const rightProps: SelectedEventProperty[] = [];
    for (const prop of data) {
      const p = prop['property'];
      if (p === 'Operands' || p === 'Consumers') {
        rightProps.push(prop);
      } else if (isHloTextProperty(prop)) {
        if (!seenProperties.has('HLO Text')) {
          seenProperties.add('HLO Text');
          rightProps.push({
            ...prop,
            property: 'HLO Text',
            value:
              typeof prop['value'] === 'string'
                ? prettyPrintHloStackTrace(prop['value'])
                : prop['value'],
          });
        }
      } else if (p === 'Start Stack Trace') {
        rightProps.push({...prop, property: 'Stack Trace'});
      }
    }
    rightProps.sort((a, b) => {
      const orderA = RIGHT_SIDE_PROPERTY_ORDER[a.property ?? ''] ?? 100;
      const orderB = RIGHT_SIDE_PROPERTY_ORDER[b.property ?? ''] ?? 100;
      return orderA - orderB;
    });
    this.rightSideProperties = rightProps;
    const nextHloTextProp = this.rightSideProperties.find(
      (p) => p.property === 'HLO Text',
    );
    if (
      Boolean(prevHloTextProp) !== Boolean(nextHloTextProp) ||
      prevHloTextProp?.value !== nextHloTextProp?.value
    ) {
      // Switching or remounting the mini graph outlet destroys the `<svg>`
      // without firing `mouseleave` or `blur`.
      this.clearMiniGraphHighlight();
      if (hadFocusInMiniGraph && this.miniGraph) {
        if (this.pendingMiniGraphFocusBackButton) {
          // Let `ngOnChanges` -> `updateMiniGraph()` ->
          // `syncMiniGraphKeyboardFocus()` consume the pending Back-button
          // focus restore after `miniGraphFocusRestoreSeq` is bumped.
        } else if (hadFocusOnBackBtn && this.canGoBackMiniGraph) {
          this.scheduleMiniGraphBackButtonFocusRestore();
        } else {
          const prevCenterName = this.miniGraph.nodes.find(
            (n) => n.role === 'selected',
          )?.name;
          const expectedEventId = this.lastMiniGraphSelectedEventId;
          this.scheduleMiniGraphFocusRestore(
            prevCenterName,
            expectedEventId,
            (graph) =>
              graph.nodes.find((n) => this.isActiveMiniGraphNode(n)) ??
              graph.nodes.find((n) => n.role === 'selected'),
          );
        }
      }
    }
  }

  isHloTextCollapsed = true;
  isStackTraceCollapsed = true;
  miniGraph?: HloMiniGraph;
  protected showColdMiniGraphLoading = false;
  private coldMiniGraphLoadingTimer: ReturnType<typeof setTimeout> | null =
    null;
  private coldMiniGraphLoadingKey?: string;
  isDarkTheme = false;
  selectedEventIndex = -1;
  private selectedEventPresentInTimeline = true;
  private resolvedOperandNames?: ReadonlySet<string>;
  private resolvedConsumerNames?: ReadonlySet<string>;

  toggleHloTextCollapse() {
    this.isHloTextCollapsed = !this.isHloTextCollapsed;
  }

  toggleStackTraceCollapse() {
    this.isStackTraceCollapsed = !this.isStackTraceCollapsed;
  }

  isPropCollapsed(prop: SelectedEventProperty): boolean {
    if (prop.property === 'HLO Text') {
      return this.isHloTextCollapsed;
    }
    if (prop.property === 'Stack Trace') {
      return this.isStackTraceCollapsed;
    }
    return false;
  }

  hasHloTextProperty(): boolean {
    return this.rightSideProperties.some((p) => p.property === 'HLO Text');
  }

  /** The feature whose highlight the timeline shows, if it shows one. */
  private temporaryHighlightSource?: TemporaryHighlightSource;

  /**
   * Highlights `targets` on the timeline for `source`, in place of what any
   * feature highlighted before, until `source` clears them. This only draws:
   * it does not select or navigate, and a target that is out of view stays out
   * of view. To be called when an item is entered or focused, not on every
   * mouse move.
   */
  setTemporaryHighlight(
    source: TemporaryHighlightSource,
    targets: readonly TemporaryHighlightTarget[],
  ): void {
    if (targets.length === 0) {
      this.clearTemporaryHighlight(source);
      return;
    }
    this.temporaryHighlightSource = source;
    this.traceViewerModule?.SetTemporaryHighlight?.(targets);
  }

  /**
   * Removes the highlight that `source` set. Does nothing if another feature
   * has replaced it since, so that leaving an item of one feature late does
   * not remove the highlight of another. A removed element gets no
   * `mouseleave`, so a feature also has to call this when its hovered item
   * goes away.
   */
  clearTemporaryHighlight(source: TemporaryHighlightSource): void {
    if (this.temporaryHighlightSource === source) {
      this.resetTemporaryHighlight();
    }
  }

  /** Removes the highlight of whichever feature set it. */
  private resetTemporaryHighlight(): void {
    this.temporaryHighlightSource = undefined;
    this.traceViewerModule?.ClearTemporaryHighlight?.();
  }

  private static readonly MAX_MINI_GRAPH_NAV_HISTORY = 50;
  private readonly miniGraphNavHistory: MiniGraphNavHistoryEntry[] = [];
  private lastSelectedEventIdentity?: MiniGraphEventIdentity;
  private miniGraphHopInFlight = false;
  miniGraphHistoryStatus = '';

  get canGoBackMiniGraph(): boolean {
    return this.miniGraphNavHistory.length > 0;
  }

  private clearMiniGraphNavHistory(): void {
    this.miniGraphNavHistory.length = 0;
    this.miniGraphHopInFlight = false;
    this.miniGraphHistoryStatus = '';
    this.pendingMiniGraphFocusTargetName = undefined;
    this.pendingMiniGraphFocusBackButton = false;
    ++this.miniGraphFocusRestoreSeq;
  }

  private pushMiniGraphNavHistory(entry: MiniGraphNavHistoryEntry): void {
    this.miniGraphNavHistory.push(entry);
    if (
      this.miniGraphNavHistory.length >
      TraceViewerContainer.MAX_MINI_GRAPH_NAV_HISTORY
    ) {
      this.miniGraphNavHistory.shift();
    }
  }

  /**
   * Runs a synchronous mini-graph navigation call while guarding
   * `miniGraphNavHistory` from being cleared by the resulting `eventselected`
   * callback.
   */
  private runMiniGraphHop<T>(navigate: () => T): T {
    this.miniGraphHopInFlight = true;
    try {
      return navigate();
    } finally {
      this.miniGraphHopInFlight = false;
    }
  }

  onMiniGraphBackClick(): void {
    const restoreFocus = this.isFocusInsideMiniGraph();
    const prev = this.miniGraphNavHistory.pop();
    if (!prev) {
      return;
    }
    this.miniGraphHistoryStatus = '';
    const revealByIdentity = this.traceViewerModule?.RevealEventByIdentity;
    if (!revealByIdentity) {
      this.miniGraphHistoryStatus = 'Previous event unavailable';
      this.restoreMiniGraphFocusAfterBackFailure(restoreFocus);
      return;
    }
    const status = this.runMiniGraphHop(() =>
      revealByIdentity(
        prev.name,
        prev.startUs,
        prev.durationUs,
        prev.pid,
        prev.trackName,
      ),
    );
    if (status === 'found') {
      // Only move focus to the hopped center node when the Back button is
      // disappearing (`!canGoBackMiniGraph`); when more history remains,
      // preserve or restore focus on the Back button so repeated Enter presses
      // keep stepping back even if `HLO Text` or `miniGraph` remounts it.
      if (restoreFocus && !this.canGoBackMiniGraph) {
        this.pendingMiniGraphFocusTargetName = prev.focusOpName;
        this.pendingMiniGraphFocusBackButton = false;
      } else if (restoreFocus && this.canGoBackMiniGraph) {
        this.pendingMiniGraphFocusTargetName = undefined;
        this.pendingMiniGraphFocusBackButton = true;
      } else {
        this.pendingMiniGraphFocusTargetName = undefined;
        this.pendingMiniGraphFocusBackButton = false;
      }
      return;
    }
    this.pendingMiniGraphFocusTargetName = undefined;
    this.pendingMiniGraphFocusBackButton = false;
    this.miniGraphHistoryStatus =
      status === 'ambiguous'
        ? 'Previous event is ambiguous in loaded trace'
        : 'Previous event not in loaded trace';
    this.restoreMiniGraphFocusAfterBackFailure(restoreFocus);
  }

  private restoreMiniGraphFocusAfterBackFailure(restoreFocus: boolean): void {
    if (restoreFocus && !this.canGoBackMiniGraph && this.miniGraph) {
      const center = this.miniGraph.nodes.find((n) => n.role === 'selected');
      if (center) {
        this.setActiveMiniGraphNode(center);
        this.cdRef.detectChanges();
        this.focusMiniGraphNode(center);
        return;
      }
    }
    this.cdRef.markForCheck();
  }

  onMiniGraphNodeClick(node: HloMiniGraphNode, fromKeyboard = false): void {
    if (!node.clickable) {
      return;
    }
    this.setActiveMiniGraphNode(node);
    this.miniGraphHistoryStatus = '';
    if (node.role === 'overflow') {
      const side = node.overflowSide;
      if (side) {
        const restoreFocus = fromKeyboard && this.isFocusInsideMiniGraph();
        this.expandedMiniGraphSides.add(side);
        this.updateMiniGraph();
        if (restoreFocus && this.miniGraph) {
          const sideNodes = this.miniGraph.nodes.filter((n) => n.role === side);
          const focusTarget =
            sideNodes[DEFAULT_MINI_GRAPH_MAX_NEIGHBORS] ??
            this.miniGraph.nodes.find(
              (n) => n.role === 'overflow' && n.overflowSide === side,
            ) ??
            this.miniGraph.nodes.find((n) => n.role === 'selected');
          if (focusTarget) {
            this.setActiveMiniGraphNode(focusTarget);
            this.cdRef.detectChanges();
            this.focusMiniGraphNode(focusTarget);
          } else {
            this.cdRef.markForCheck();
          }
        } else {
          this.cdRef.markForCheck();
        }
      }
      return;
    }
    if (node.role === 'operand' || node.role === 'consumer') {
      this.pendingMiniGraphFocusBackButton = false;
      if (fromKeyboard && this.isFocusInsideMiniGraph()) {
        this.pendingMiniGraphFocusTargetName = node.name;
      } else {
        this.pendingMiniGraphFocusTargetName = undefined;
      }
      const prevIdentity = this.lastSelectedEventIdentity;
      const centerName = this.miniGraph?.nodes.find(
        (n) => n.role === 'selected',
      )?.name;
      const selected = this.runMiniGraphHop(() =>
        this.captureSelection(() => {
          this.traceViewerModule?.SelectAdjacentEvent?.(
            node.name,
            node.role === 'operand',
          );
        }),
      );
      if (
        selected !== undefined &&
        selected.eventIndex !== -1 &&
        selected.isCounter !== true
      ) {
        if (prevIdentity) {
          this.pushMiniGraphNavHistory({
            ...prevIdentity,
            focusOpName: centerName,
          });
        }
      } else {
        // SelectAdjacentEvent did not synchronously select a new event (e.g.
        // op not found); do not push or evict existing history entries.
        this.pendingMiniGraphFocusTargetName = undefined;
      }
    } else if (node.role === 'selected' && this.selectedEventIndex >= 0) {
      this.pendingMiniGraphFocusTargetName = undefined;
      this.pendingMiniGraphFocusBackButton = false;
      this.runMiniGraphHop(() => {
        this.traceViewerModule?.application
          ?.instance()
          ?.revealEvent?.(this.selectedEventIndex);
      });
    }
  }

  onMiniGraphNodeKeydown(event: Event, node: HloMiniGraphNode): void {
    if (
      !(event instanceof KeyboardEvent) ||
      event.isComposing ||
      event.altKey ||
      event.ctrlKey ||
      event.metaKey ||
      event.shiftKey
    ) {
      return;
    }
    const key = event.key;
    if (key === 'Enter' || key === ' ' || key === 'Spacebar') {
      event.preventDefault();
      event.stopPropagation();
      if (event.repeat || !node.clickable) {
        return;
      }
      this.onMiniGraphNodeClick(node, /*fromKeyboard=*/ true);
      return;
    }
    if (
      key === 'ArrowUp' ||
      key === 'ArrowDown' ||
      key === 'ArrowLeft' ||
      key === 'ArrowRight' ||
      key === 'Home' ||
      key === 'End'
    ) {
      // Align with `HasFocusedArrowKeyWidget()` in `input_handler.cc`:
      // mouse-focused nodes without `:focus-visible` leave arrow keys to the
      // timeline so panning continues to work after clicking a persistent node.
      if (
        key !== 'Home' &&
        key !== 'End' &&
        event.target instanceof Element &&
        !event.target.matches(':focus-visible')
      ) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      const target = this.findAdjacentMiniGraphNode(node, key);
      if (target) {
        this.focusMiniGraphNode(target);
      }
    }
  }

  /** Active node holding the roving tabindex in the graph (avoid per-CD string allocs). */
  private activeMiniGraphNodeRole?: HloMiniGraphNodeRole;
  private activeMiniGraphNodeName?: string;
  /**
   * Target op name awaiting focus restore after activating an operand/consumer
   * node or pressing Back while focus is inside the mini graph.
   */
  private pendingMiniGraphFocusTargetName?: string;
  /** Last `getSelectedEventId(selectedEvent)` committed to `miniGraph`. */
  private lastMiniGraphSelectedEventId?: string;
  /** Monotonic generation counter that invalidates stale queued focus restores. */
  private miniGraphFocusRestoreSeq = 0;
  /**
   * True after a Back hop with remaining history so focus returns to the Back
   * button if `HLO Text` or a transient `undefined` `miniGraph` remounts it.
   */
  private pendingMiniGraphFocusBackButton = false;
  /** Mini graph columns whose `+N more` overflow node has been expanded. */
  private readonly expandedMiniGraphSides = new Set<'operand' | 'consumer'>();

  getMiniGraphNodeTabIndex(node: HloMiniGraphNode): number {
    if (!this.miniGraph) {
      return -1;
    }
    if (this.activeMiniGraphNodeRole !== undefined) {
      return this.isActiveMiniGraphNode(node) ? 0 : -1;
    }
    return node.role === 'selected' ? 0 : -1;
  }

  private isActiveMiniGraphNode(
    node: Pick<HloMiniGraphNode, 'role' | 'name'>,
  ): boolean {
    return (
      this.activeMiniGraphNodeRole === node.role &&
      this.activeMiniGraphNodeName === node.name
    );
  }

  private setActiveMiniGraphNode(
    node: Pick<HloMiniGraphNode, 'role' | 'name'> | undefined,
  ): void {
    this.activeMiniGraphNodeRole = node?.role;
    this.activeMiniGraphNodeName = node?.name;
  }
  private getMiniGraphElement(): HTMLElement | null {
    // Keep the `.hlo-mini-graph-section` selector in sync with
    // `HasFocusedArrowKeyWidget()` in `trace_viewer_v2/input_handler.cc`.
    return this.el.nativeElement.querySelector(
      '.hlo-mini-graph-section',
    ) as HTMLElement | null;
  }

  private isFocusInsideMiniGraph(): boolean {
    const active = document.activeElement;
    const graphEl = this.getMiniGraphElement();
    return active !== null && graphEl !== null && graphEl.contains(active);
  }

  private isFocusOnMiniGraphBackButton(): boolean {
    const active = document.activeElement;
    const graphEl = this.getMiniGraphElement();
    return (
      active instanceof HTMLElement &&
      graphEl !== null &&
      graphEl.contains(active) &&
      active.classList.contains('hlo-mini-graph-back-btn')
    );
  }

  private focusMiniGraphBackButton(): boolean {
    const btn = this.getMiniGraphElement()?.querySelector(
      '.hlo-mini-graph-back-btn',
    );
    if (btn instanceof HTMLElement) {
      btn.focus();
      return true;
    }
    return false;
  }

  /**
   * Returns true if focus is inside the mini graph or fell back to
   * `document.body` (which happens when Angular destroys the focused `<g>`
   * element while re-rendering a hopped graph).
   */
  private isFocusInsideMiniGraphOrBody(): boolean {
    const active = document.activeElement;
    return (
      active === null ||
      active === document.body ||
      this.isFocusInsideMiniGraph()
    );
  }

  private findAdjacentMiniGraphNode(
    current: HloMiniGraphNode,
    key: string,
  ): HloMiniGraphNode | undefined {
    const nodes = this.miniGraph?.nodes;
    if (!nodes?.length) return undefined;
    const currentKey = miniGraphNodeKey(current);
    const columns = [
      nodes.filter(
        (n) =>
          n.role === 'operand' ||
          (n.role === 'overflow' && n.overflowSide === 'operand'),
      ),
      nodes.filter((n) => n.role === 'selected'),
      nodes.filter(
        (n) =>
          n.role === 'consumer' ||
          (n.role === 'overflow' && n.overflowSide === 'consumer'),
      ),
    ].filter((col) => col.length > 0);
    const colIdx = columns.findIndex((col) =>
      col.some((n) => miniGraphNodeKey(n) === currentKey),
    );
    if (colIdx === -1) return undefined;
    const col = columns[colIdx];
    const rowIdx = col.findIndex((n) => miniGraphNodeKey(n) === currentKey);
    if (key === 'ArrowUp') return col[Math.max(0, rowIdx - 1)];
    if (key === 'ArrowDown') return col[Math.min(col.length - 1, rowIdx + 1)];
    if (key === 'Home') return col[0];
    if (key === 'End') return col[col.length - 1];
    const nextCol = columns[key === 'ArrowLeft' ? colIdx - 1 : colIdx + 1];
    if (!nextCol) return undefined;
    return nextCol.reduce((best, item) =>
      Math.abs(item.y - current.y) < Math.abs(best.y - current.y) ? item : best,
    );
  }

  private focusMiniGraphNode(node: HloMiniGraphNode): void {
    const graphEl = this.getMiniGraphElement();
    if (!graphEl) return;
    const els = graphEl.querySelectorAll(
      '.mini-graph-node-group',
    ) as NodeListOf<SVGGElement>;
    for (const el of Array.from(els)) {
      if (
        el.getAttribute('data-role') === node.role &&
        el.getAttribute('data-name') === node.name
      ) {
        this.setActiveMiniGraphNode(node);
        this.cdRef.markForCheck();
        el.focus();
        break;
      }
    }
  }

  private scheduleMiniGraphBackButtonFocusRestore(): void {
    const seq = ++this.miniGraphFocusRestoreSeq;
    queueMicrotask(() => {
      if (
        seq === this.miniGraphFocusRestoreSeq &&
        this.miniGraph &&
        this.canGoBackMiniGraph &&
        this.isFocusInsideMiniGraphOrBody()
      ) {
        this.focusMiniGraphBackButton();
      }
    });
  }

  private scheduleMiniGraphFocusRestore(
    expectedCenterName: string | undefined,
    expectedEventId: string | undefined,
    resolveTarget: (graph: HloMiniGraph) => HloMiniGraphNode | undefined,
  ): void {
    const seq = ++this.miniGraphFocusRestoreSeq;
    queueMicrotask(() => {
      if (
        seq !== this.miniGraphFocusRestoreSeq ||
        !this.miniGraph ||
        !this.isFocusInsideMiniGraphOrBody() ||
        this.lastMiniGraphSelectedEventId !== expectedEventId ||
        this.miniGraph.nodes.find((n) => n.role === 'selected')?.name !==
          expectedCenterName
      ) {
        return;
      }
      const target = resolveTarget(this.miniGraph);
      if (target) {
        this.focusMiniGraphNode(target);
      }
    });
  }

  /**
   * The mini graph nodes under the pointer and with the keyboard focus. The
   * timeline highlights the event of the hovered one, or else of the focused
   * one.
   */
  private hoveredMiniGraphNode?: HloMiniGraphNode;
  private focusedMiniGraphNode?: HloMiniGraphNode;

  /** Called without a node when the pointer leaves the node it was over. */
  onMiniGraphNodeHover(node?: HloMiniGraphNode): void {
    this.hoveredMiniGraphNode = node;
    if (
      node === undefined &&
      this.temporaryHighlightSource !== undefined &&
      this.temporaryHighlightSource !== 'mini_graph'
    ) {
      return;
    }
    this.highlightMiniGraphNodeEvent();
  }

  /** Called without a node when the focused node loses the focus. */
  onMiniGraphNodeFocus(node?: HloMiniGraphNode, event?: FocusEvent): void {
    if (node) {
      this.setActiveMiniGraphNode(node);
    }
    const isFocusVisible =
      node !== undefined &&
      (!(event?.target instanceof Element) ||
        event.target.matches(':focus-visible'));
    this.focusedMiniGraphNode = isFocusVisible ? node : undefined;
    if (
      node === undefined &&
      this.temporaryHighlightSource !== undefined &&
      this.temporaryHighlightSource !== 'mini_graph'
    ) {
      return;
    }
    this.highlightMiniGraphNodeEvent();
  }

  /**
   * Clears mini graph hover/focus tracking and removes any `'mini_graph'`
   * timeline highlight (used when the graph is hidden, remounted, or reset
   * without firing `mouseleave` or `blur`).
   */
  private clearMiniGraphHighlight(): void {
    ++this.miniGraphFocusRestoreSeq;
    this.hoveredMiniGraphNode = undefined;
    this.focusedMiniGraphNode = undefined;
    this.clearTemporaryHighlight('mini_graph');
  }

  /**
   * Highlights on the timeline the event that a click on the hovered or
   * focused mini graph node would select, so that the user can see where it is
   * before going there.
   */
  private highlightMiniGraphNodeEvent(): void {
    const node = this.hoveredMiniGraphNode ?? this.focusedMiniGraphNode;
    if (!node?.clickable || node.role === 'overflow') {
      this.clearTemporaryHighlight('mini_graph');
      return;
    }
    const highlighted =
      node.role === 'selected'
        ? this.traceViewerModule?.SetTemporaryHighlightSelectedEvent?.()
        : this.traceViewerModule?.SetTemporaryHighlightAdjacentEvent?.(
            node.name,
            node.role === 'operand',
          );
    // Either call replaces the highlight of any feature, and removes it if
    // the node has no event after all.
    this.temporaryHighlightSource = highlighted ? 'mini_graph' : undefined;
  }

  /** Returns the node of the current mini graph that stands for `node`. */
  private findMiniGraphNode(
    node: HloMiniGraphNode | undefined,
  ): HloMiniGraphNode | undefined {
    return this.miniGraph?.nodes.find(
      (other) => other.role === node?.role && other.name === node?.name,
    );
  }

  trackByMiniGraphNode(index: number, node: HloMiniGraphNode): string {
    return miniGraphNodeKey(node);
  }

  trackByMiniGraphEdge(index: number, edge: HloMiniGraphEdge): string {
    return edge.id;
  }

  /**
   * Maintains the roving tabindex and restores focus to the hopped center node
   * once Angular finishes rendering the updated `<g>` elements.
   */
  private syncMiniGraphKeyboardFocus(): void {
    const center = this.miniGraph?.nodes.find((n) => n.role === 'selected');
    const hasActiveNode =
      this.activeMiniGraphNodeRole !== undefined &&
      this.miniGraph?.nodes.some((n) => this.isActiveMiniGraphNode(n)) === true;
    if (!hasActiveNode) {
      this.setActiveMiniGraphNode(center);
    }
    if (this.pendingMiniGraphFocusBackButton) {
      if (!this.canGoBackMiniGraph || !this.isFocusInsideMiniGraphOrBody()) {
        this.pendingMiniGraphFocusBackButton = false;
      } else if (this.miniGraph) {
        this.pendingMiniGraphFocusBackButton = false;
        this.scheduleMiniGraphBackButtonFocusRestore();
        return;
      }
    }
    if (this.pendingMiniGraphFocusTargetName === undefined) {
      return;
    }
    if (!this.isFocusInsideMiniGraphOrBody()) {
      this.pendingMiniGraphFocusTargetName = undefined;
      return;
    }
    if (!center || center.name !== this.pendingMiniGraphFocusTargetName) {
      return;
    }
    this.pendingMiniGraphFocusTargetName = undefined;
    this.setActiveMiniGraphNode(center);
    // Defer focusing until Angular commits the new SVG `<g>` elements.
    this.scheduleMiniGraphFocusRestore(
      center.name,
      this.lastMiniGraphSelectedEventId,
      (graph) => graph.nodes.find((n) => n.role === 'selected'),
    );
  }

  private miniGraphMaxNeighbors(side: 'operand' | 'consumer'): number {
    return this.expandedMiniGraphSides.has(side)
      ? EXPANDED_MINI_GRAPH_MAX_NEIGHBORS
      : DEFAULT_MINI_GRAPH_MAX_NEIGHBORS;
  }

  private updateMiniGraph(): void {
    const validated = parseMiniGraphAdjacentNodes(
      this.selectedEvent?.adjacentNodes,
    );
    this.miniGraph = validated
      ? buildHloMiniGraph({
          adjacentNodes: validated,
          selectedClickable: this.selectedEventPresentInTimeline,
          clickableOperandNames: this.resolvedOperandNames,
          clickableConsumerNames: this.resolvedConsumerNames,
          maxOperands: this.miniGraphMaxNeighbors('operand'),
          maxConsumers: this.miniGraphMaxNeighbors('consumer'),
        })
      : undefined;
    this.syncColdMiniGraphLoading();
    const hadMiniGraphTarget =
      this.hoveredMiniGraphNode !== undefined ||
      this.focusedMiniGraphNode !== undefined;
    // A node that the new graph no longer has got no `mouseleave` or `blur`.
    // One that it still has may now stand for another event.
    this.hoveredMiniGraphNode = this.findMiniGraphNode(
      this.hoveredMiniGraphNode,
    );
    const focused = this.findMiniGraphNode(this.focusedMiniGraphNode);
    this.focusedMiniGraphNode = focused?.clickable ? focused : undefined;
    this.syncMiniGraphKeyboardFocus();
    if (
      (hadMiniGraphTarget ||
        this.hoveredMiniGraphNode !== undefined ||
        this.focusedMiniGraphNode !== undefined) &&
      (this.temporaryHighlightSource === undefined ||
        this.temporaryHighlightSource === 'mini_graph')
    ) {
      this.highlightMiniGraphNodeEvent();
    }
  }

  private clearColdMiniGraphLoadingTimer(): void {
    if (this.coldMiniGraphLoadingTimer !== null) {
      clearTimeout(this.coldMiniGraphLoadingTimer);
      this.coldMiniGraphLoadingTimer = null;
    }
  }

  private syncColdMiniGraphLoading(): void {
    const pendingKey = !this.miniGraph
      ? this.selectedEvent?.pendingGraphKey
      : undefined;
    if (!pendingKey) {
      this.clearColdMiniGraphLoadingTimer();
      this.coldMiniGraphLoadingKey = undefined;
      this.showColdMiniGraphLoading = false;
      return;
    }
    if (this.coldMiniGraphLoadingKey === pendingKey) return;
    this.clearColdMiniGraphLoadingTimer();
    this.coldMiniGraphLoadingKey = pendingKey;
    this.showColdMiniGraphLoading = false;
    this.coldMiniGraphLoadingTimer = setTimeout(() => {
      this.coldMiniGraphLoadingTimer = null;
      if (
        !this.isContainerDestroyed &&
        !this.miniGraph &&
        this.selectedEvent?.pendingGraphKey === pendingKey
      ) {
        this.showColdMiniGraphLoading = true;
        this.cdRef.markForCheck();
      }
    }, COLD_MINI_GRAPH_LOADING_DELAY_MS);
  }

  getPropPreview(prop: SelectedEventProperty): string {
    if (typeof prop.value !== 'string') {
      return '';
    }
    const val =
      prop.property === 'Stack Trace'
        ? prop.value.split('\n', 1)[0]
        : prop.value;
    return getCollapsedPreview(val);
  }

  trackByProperty(index: number, prop: SelectedEventProperty): string {
    return `${prop.property ?? ''}:${prop.value ?? ''}`;
  }

  trackByFlowIndex(index: number, flow: FlowEventDetail): string {
    return `${flow.eventIndex}:${flow.name}`;
  }

  /**
   * Navigates to a flow event by revealing it in the WASM timeline.
   */
  navigateToFlowEvent(flow: FlowEventDetail, event?: Event): void {
    event?.preventDefault();
    event?.stopPropagation();
    if (flow === undefined || flow === null) {
      return;
    }
    if (
      flow.eventIndex === undefined ||
      flow.eventIndex === null ||
      flow.eventIndex < 0 ||
      isNaN(flow.eventIndex)
    ) {
      return;
    }
    this.traceViewerModule?.application
      ?.instance()
      ?.revealEvent?.(
        flow.eventIndex,
        flow.name,
        flow.startUs,
        flow.durationUs,
      );
  }

  protected composerFocusRequest = 0;
  private commentAnchorOverride: CommentAnchor | null = null;

  /**
   * Opens the Annotations tab pre-anchored to `anchor` and requests composer
   * focus.
   */
  protected openAnnotationsWithAnchor(anchor: AnnotationAnchor): void {
    this.commentAnchorOverride = {
      label: truncateUtf8(
        formatAnnotationLabel(anchor),
        MAX_ANCHOR_FIELD_BYTES,
      ),
      annotation: anchor,
    };
    this.commentAnchor = this.commentAnchorOverride;
    this.composerFocusRequest += 1;
    if (this.activeRightSidePanelTab !== COMMENTS_TAB_ID) {
      this.activeRightSidePanelTabChange.emit(COMMENTS_TAB_ID);
    }
    this.cdRef.markForCheck();
  }

  /** Resets any explicit sub-event anchor override back to the selected event. */
  protected clearCommentAnchorOverride(): void {
    if (!this.commentAnchorOverride) return;
    this.commentAnchorOverride = null;
    this.commentAnchor = this.resolveSelectionCommentAnchor();
    this.cdRef.markForCheck();
  }

  private resolveSelectionCommentAnchor(
    eventAnchor: CommentAnchor | null = toCommentAnchor(this.selectedEvent),
  ): CommentAnchor | null {
    return (
      eventAnchor ??
      (this.selectedEvent && this.selectedRegionAnchor
        ? {
            label: formatAnnotationLabel(this.selectedRegionAnchor),
            annotation: this.selectedRegionAnchor,
          }
        : null)
    );
  }

  /**
   * Opens the Annotations panel anchored to an incoming or outgoing flow row
   * of the currently selected event.
   */
  annotateFlow(
    flow: FlowEventDetail,
    direction: 'incoming' | 'outgoing',
    event?: Event,
  ): void {
    event?.preventDefault();
    event?.stopPropagation();
    const current = toCommentAnchor(this.selectedEvent)?.event;
    if (!current) return;
    const peer: CommentAnchorEvent = {
      name: truncateUtf8(flow.name, MAX_ANCHOR_FIELD_BYTES),
      startUs: flow.startUs,
      durationUs: flow.durationUs,
      ...(flow.pid !== undefined ? {pid: flow.pid} : {}),
    };
    const anchor: AnnotationAnchor =
      direction === 'incoming'
        ? {kind: 'flow', direction, fromEvent: peer, toEvent: current}
        : {kind: 'flow', direction, fromEvent: current, toEvent: peer};
    this.openAnnotationsWithAnchor(anchor);
  }

  /**
   * Opens the Annotations panel anchored to a property row in the details view.
   */
  annotateDetailField(
    field: string | undefined,
    value: unknown,
    event?: Event,
  ): void {
    event?.preventDefault();
    event?.stopPropagation();
    const current = toCommentAnchor(this.selectedEvent)?.event;
    if (!current || !field) return;
    const rawSnippet =
      typeof value === 'string' || typeof value === 'number'
        ? String(value).trim()
        : '';
    const singleLine =
      field === 'Stack Trace'
        ? rawSnippet.split('\n', 1)[0].trim()
        : rawSnippet.replace(/\s+/g, ' ').trim();
    const snippet = truncateAnnotationSnippet(singleLine);
    this.openAnnotationsWithAnchor({
      kind: 'detail_field',
      event: current,
      field: truncateUtf8(field, MAX_ANCHOR_FIELD_BYTES),
      ...(snippet ? {snippet} : {}),
    });
  }

  /** Tracks highlighted text inside the JSON details tree for annotation. */
  private updateJsonSelectionSnippet(): void {
    const container = this.jsonViewerContent?.nativeElement;
    if (
      !container ||
      !this.rightSidePanelEnabled ||
      !this.commentsSessionId ||
      !toCommentAnchor(this.selectedEvent)?.event
    ) {
      this.setSelectedJsonSnippet('');
      return;
    }
    const selection = window.getSelection();
    let nextSnippet = '';
    if (
      selection &&
      !selection.isCollapsed &&
      selection.anchorNode &&
      selection.focusNode &&
      container.contains(selection.anchorNode) &&
      container.contains(selection.focusNode)
    ) {
      nextSnippet = truncateAnnotationSnippet(
        selection.toString().replace(/\s+/g, ' '),
      );
    }
    this.setSelectedJsonSnippet(nextSnippet);
  }

  private setSelectedJsonSnippet(nextSnippet: string): void {
    const visibilityChanged =
      Boolean(nextSnippet) !== Boolean(this.selectedJsonSnippet);
    this.selectedJsonSnippet = nextSnippet;
    if (visibilityChanged) {
      this.ngZone.run(() => {
        this.cdRef.markForCheck();
      });
    }
  }

  /** Opens the Annotations panel anchored to the selected JSON snippet. */
  annotateJsonSelection(event?: Event): void {
    event?.preventDefault();
    event?.stopPropagation();
    const snippet = this.selectedJsonSnippet.trim();
    const current = toCommentAnchor(this.selectedEvent)?.event;
    if (!current || !snippet) return;
    this.selectedJsonSnippet = '';
    window.getSelection()?.removeAllRanges();
    this.openAnnotationsWithAnchor({
      kind: 'detail_field',
      event: current,
      field: 'JSON',
      snippet,
    });
  }

  /**
   * Selects the timeline event with the given name and time and brings it into
   * view. The event is identified by name and time, not by index, because its
   * index changes when trace data is reloaded. Returns whether it was found.
   */
  revealEvent(
    event: Pick<FlowEventDetail, 'name' | 'startUs' | 'durationUs'>,
  ): boolean {
    const selected = this.captureSelection(() => {
      this.traceViewerModule?.application
        ?.instance()
        ?.revealEvent?.(-1, event.name, event.startUs, event.durationUs);
    });
    return selected !== undefined && selected.eventIndex !== -1;
  }

  /**
   * Runs `navigate` and returns the selection that it made, if any. The
   * timeline reports a selection before `navigate` returns.
   */
  private captureSelection(
    navigate: () => void,
  ): EntrySelectedEventDetail | undefined {
    let selected: EntrySelectedEventDetail | undefined;
    const listener = (e: Event) => {
      if (isEntrySelectedEvent(e)) selected = e.detail;
    };
    window.addEventListener(EVENT_SELECTED_EVENT_NAME, listener);
    try {
      navigate();
    } finally {
      window.removeEventListener(EVENT_SELECTED_EVENT_NAME, listener);
    }
    return selected;
  }

  /** Highlights an annotation without moving the timeline to it. */
  protected onPreviewAnnotation(anchor: AnnotationAnchor | undefined): void {
    if (anchor) {
      this.setTemporaryHighlight('annotation', toHighlightTargets(anchor));
    } else {
      this.clearTemporaryHighlight('annotation');
    }
  }

  /** How the last annotation located from the Annotations panel was handled. */
  protected locateOutcome?: LocateOutcome;

  private locateEvent(event: CommentAnchorEvent): LocateOutcome {
    // The process and track tell apart events with the same name and time.
    const status = this.traceViewerModule?.RevealEventByIdentity?.(
      event.name,
      event.startUs,
      event.durationUs,
      event.pid ?? -1,
      event.trackName ?? '',
    );
    // Fall back to the legacy 4-arg reveal only when an older or stubbed module
    // omits `RevealEventByIdentity`; live WASM always binds it and never falls
    // back to name/time-only matching on `'ambiguous'` or `'not_found'`.
    const found =
      status === undefined ? this.revealEvent(event) : status === 'found';
    if (found) return 'exact';
    // An instant event can have no duration (`NaN`).
    const durationUs =
      Number.isFinite(event.durationUs) && event.durationUs > 0
        ? event.durationUs
        : 0;
    return this.locateTime(event.startUs, event.startUs + durationUs);
  }

  /** Returns whether `[startUs, endUs]` overlaps the loaded trace bounds. */
  private isInDataTimeRange(startUs: number, endUs: number): boolean {
    const app = this.traceViewerModule?.application?.instance?.();
    if (!app) return false;
    if (!app.getDataTimeRange) return true;
    const range = app.getDataTimeRange();
    return range !== undefined && endUs >= range[0] && startUs <= range[1];
  }

  /** Shows the time of an anchor that is not in the loaded trace data. */
  private locateTime(startUs: number, endUs: number): LocateOutcome {
    const app = this.traceViewerModule?.application?.instance();
    if (!app || !this.isInDataTimeRange(startUs, endUs)) return 'not_found';
    if (app.focusTimeRange) {
      app.focusTimeRange(startUs, endUs);
    } else {
      const halfWindow = 500;
      app.setVisibleRange?.(startUs - halfWindow, endUs + halfWindow);
    }
    return 'time_fallback';
  }

  /** Navigates the timeline to the target described by `anchor`. */
  locateAnnotation(anchor: AnnotationAnchor): LocateOutcome {
    switch (anchor.kind) {
      case 'event':
        return this.locateEvent(anchor.event);
      case 'flow':
        return this.locateEvent(
          anchor.direction === 'incoming' ? anchor.fromEvent : anchor.toEvent,
        );
      case 'detail_field':
        return this.locateEvent(anchor.event);
      case 'view': {
        const start = Math.min(anchor.startUs, anchor.endUs);
        const end = Math.max(anchor.startUs, anchor.endUs);
        if (!this.isInDataTimeRange(start, end)) return 'not_found';
        const app = this.traceViewerModule?.application?.instance?.();
        if (app?.showTimeRange) {
          app.showTimeRange(start, end);
        } else {
          app?.setVisibleRange?.(start, end);
        }
        return 'exact';
      }
      case 'time_range':
      case 'region': {
        const start = Math.min(anchor.startUs, anchor.endUs);
        const end = Math.max(anchor.startUs, anchor.endUs);
        if (!this.isInDataTimeRange(start, end)) return 'not_found';
        this.traceViewerModule?.application
          ?.instance()
          ?.focusTimeRange?.(anchor.startUs, anchor.endUs);
        return 'exact';
      }
      case 'bookmark': {
        if (!this.isInDataTimeRange(anchor.timeUs, anchor.timeUs)) {
          return 'not_found';
        }
        this.traceViewerModule?.application
          ?.instance()
          ?.focusTimeRange?.(anchor.timeUs, anchor.timeUs);
        return 'exact';
      }
      case 'counter': {
        let revealed = false;
        const selected = this.captureSelection(() => {
          revealed =
            this.traceViewerModule?.application
              ?.instance()
              ?.revealCounterSample?.(
                anchor.name,
                anchor.timeUs,
                anchor.pid ?? -1,
              ) ?? false;
        });
        if (!revealed) return this.locateTime(anchor.timeUs, anchor.timeUs);
        // The timeline selects the nearest sample when the original one is not
        // loaded. It selects nothing yet if it has to load the sample first.
        const isOriginalSample =
          !selected || Math.abs(selected.startUs - anchor.timeUs) < 1;
        return isOriginalSample ? 'exact' : 'time_fallback';
      }
      default: {
        const exhaustive: never = anchor;
        return exhaustive;
      }
    }
  }

  private readonly traceUndoStack = new TraceUndoStack();
  private currentCanvasRanges: readonly UndoTimeRange[] = [];
  private currentCanvasBookmarks: readonly number[] = [];
  private suppressCanvasSyncEvent = false;
  protected canvasLabelEditor: CanvasLabelEditorState | null = null;
  private unsavedCanvasNotes: readonly UnsavedCanvasNote[] = [];
  private nextCanvasNoteRevision = 0;
  protected canvasNoteLimitMessage = '';

  private pendingCanvasNote(
    sessionId: string,
    anchor: CanvasLabelEditorState['anchor'],
  ) {
    return this.unsavedCanvasNotes.find(
      (note) =>
        note.sessionId === sessionId &&
        canvasAnchorsMatch(note.editor.anchor, anchor),
    );
  }

  /** Reserves room for a full editor before the user starts typing. */
  private canvasNoteLimitReached(): boolean {
    let inFlight = 0;
    for (const queue of this.canvasNoteMutationQueues.values()) {
      inFlight += queue.length;
    }
    if (inFlight + this.unsavedCanvasNotes.length >= MAX_PENDING_CANVAS_NOTES) {
      return true;
    }
    // Budget two bytes per UTF-16 code unit of draft text.
    let units = (inFlight + 1) * MAX_COMMENT_BODY_LENGTH;
    for (const note of this.unsavedCanvasNotes) {
      units += note.editor.text.length;
    }
    return 2 * units > MAX_PENDING_CANVAS_TEXT_BYTES;
  }

  protected exportUnsavedCanvasNote(note: UnsavedCanvasNote): void {
    CommentsPanel.downloadAnnotationFile(note.editor.text, 'unsaved-note.txt');
  }

  private canvasLabelEditorFocusTimer: ReturnType<typeof setTimeout> | null =
    null;
  private canvasContainerResizeObserver?: ResizeObserver;

  private clearCanvasLabelEditorFocusTimer(): void {
    if (this.canvasLabelEditorFocusTimer !== null) {
      clearTimeout(this.canvasLabelEditorFocusTimer);
      this.canvasLabelEditorFocusTimer = null;
    }
  }

  private syncCanvasAnnotationLabels(threads?: readonly CommentThread[]): void {
    const app = this.traceViewerModule?.application?.instance();
    if (!app) return;
    const list =
      threads ??
      (this.rightSidePanelEnabled && this.commentsSessionId
        ? this.loadThreadsFromStore(this.commentsSessionId)
        : []);
    const {rangeBounds, rangeLabels, bookmarkTimes, bookmarkLabels} =
      extractCanvasAnnotationLabels(list);
    app.setSelectedTimeRangeLabels?.(rangeBounds, rangeLabels);
    app.setBookmarkLabels?.(bookmarkTimes, bookmarkLabels);
  }

  protected commitCanvasLabelEdit(options?: {
    readonly keepOpenOnFailure?: boolean;
    readonly explicitConfirm?: boolean;
  }): void {
    this.clearCanvasLabelEditorFocusTimer();
    const editor = this.canvasLabelEditor;
    if (!editor) return;
    // Keep an oversized paste editable rather than truncating the user's text.
    if (editor.text.length > MAX_COMMENT_BODY_LENGTH) {
      editor.saveFailed = true;
      editor.saveError = `Copy or shorten this note to ${MAX_COMMENT_BODY_LENGTH} characters before saving.`;
      this.cdRef.markForCheck();
      return;
    }
    this.canvasLabelEditor = null;
    this.cdRef.markForCheck();
    if (editor.hasConflict && !options?.explicitConfirm) {
      this.keepUnsavedCanvasNote(
        this.commentsSessionId,
        editor,
        /* reopen= */ false,
      );
      return;
    }
    if (!this.isAnnotationsStorageActive || !isCanvasNoteEdited(editor)) {
      if (this.isAnnotationsStorageActive && options?.explicitConfirm) {
        this.removePendingCanvasNote(this.commentsSessionId, editor.anchor);
      }
      return;
    }
    const confirmedEditor = editor.hasConflict
      ? {...editor, hasConflict: false}
      : editor;
    this.removePendingCanvasNote(
      this.commentsSessionId,
      confirmedEditor.anchor,
    );
    if (!this.isCanvasAnchorActiveFn(confirmedEditor.anchor)) {
      this.keepUnsavedCanvasNote(
        this.commentsSessionId,
        {
          ...confirmedEditor,
          saveError: 'Its mark is not on the timeline any more.',
        },
        /* reopen= */ false,
      );
      return;
    }
    this.saveCanvasNote(confirmedEditor, options?.keepOpenOnFailure ?? false);
  }

  private saveCanvasNote(
    editor: CanvasLabelEditorState,
    reopenOnFailure: boolean,
  ): void {
    if (!this.isAnnotationsStorageActive) return;
    const editRevision = ++this.nextCanvasNoteRevision;
    if (!this.isCanvasAnchorActiveFn(editor.anchor)) {
      this.keepUnsavedCanvasNote(
        this.commentsSessionId,
        {...editor, saveError: 'Its mark is not on the timeline any more.'},
        /* reopen= */ false,
        editRevision,
      );
      return;
    }
    if (this.commentsStore.mode !== 'local') {
      this.commitCanvasNoteToStore(editor, reopenOnFailure, editRevision);
      return;
    }
    const sessionId = this.commentsSessionId;
    const beforeThreads = this.currentLocalThreadsForWrite();
    const latest = findCanvasNoteThread(beforeThreads ?? [], editor.anchor);
    const conflict = describeCanvasNoteConflict(editor.shownThread, latest);
    if (conflict) {
      this.keepUnsavedCanvasNote(
        sessionId,
        {
          ...editor,
          shownThread: latest,
          saveError: conflict,
          hasConflict: true,
        },
        reopenOnFailure,
        editRevision,
      );
      return;
    }
    const result = updateCanvasAnnotationNoteWithResult(
      sessionId,
      editor.anchor,
      editor.text,
      {beforeThreads, persist: this.persistLocalThreadsFn},
    );
    if (!result.changed) return;
    if (!result.saved) {
      if (this.commentsPanel) {
        this.commentsPanel.applyExternalThreads(
          this.commentsPanel.currentThreads(),
          /* saveFailed= */ true,
        );
      }
      this.keepUnsavedCanvasNote(
        sessionId,
        {...editor, saveError: undefined, hasConflict: false},
        reopenOnFailure,
        editRevision,
      );
      return;
    }
    this.clearUndoHistoryIfOutdated(result.previous);
    this.traceUndoStack.record(
      {
        ranges: this.currentCanvasRanges,
        bookmarks: this.currentCanvasBookmarks,
        threads: result.previous,
      },
      {
        ranges: this.currentCanvasRanges,
        bookmarks: this.currentCanvasBookmarks,
        threads: result.threads,
      },
    );
    this.applySavedAnnotationThreads(result.threads);
  }

  /**
   * Offers a note that could not be saved again: in its editor if `reopen` is
   * set and no other note is being edited, or else in a message on the canvas.
   */
  private keepUnsavedCanvasNote(
    sessionId: string,
    editor: CanvasLabelEditorState,
    reopen: boolean,
    revision = ++this.nextCanvasNoteRevision,
  ): void {
    const existing = this.pendingCanvasNote(sessionId, editor.anchor);
    if (existing && existing.revision > revision) {
      return;
    }
    if (existing) this.discardUnsavedCanvasNote(existing);
    // Conflict detection only needs the original note, not its replies.
    const unsaved = {
      ...editor,
      saveFailed: true,
      shownThread: editor.shownThread
        ? {...editor.shownThread, replies: []}
        : undefined,
    };
    if (
      reopen &&
      !this.canvasLabelEditor &&
      this.commentsSessionId === sessionId &&
      this.isCanvasAnchorActiveFn(editor.anchor)
    ) {
      this.canvasLabelEditor = unsaved;
    } else {
      this.unsavedCanvasNotes = [
        ...this.unsavedCanvasNotes,
        {sessionId, editor: unsaved, revision},
      ];
    }
    this.cdRef.markForCheck();
  }

  /** The oldest note of the session that is still not saved, if there is one. */
  protected get unsavedCanvasNote(): UnsavedCanvasNote | undefined {
    return this.unsavedCanvasNotes.find(
      (note) => note.sessionId === this.commentsSessionId,
    );
  }

  protected isCanvasNoteAnchorActive(note: UnsavedCanvasNote): boolean {
    return (
      this.commentsSessionId === note.sessionId &&
      this.canEditCanvasAnnotationLabels &&
      this.isCanvasAnchorActiveFn(note.editor.anchor)
    );
  }

  protected retryUnsavedCanvasNote(note: UnsavedCanvasNote): void {
    if (this.isCanvasNoteAnchorActive(note) === false) return;
    this.discardUnsavedCanvasNote(note);
    this.saveCanvasNote(
      {...note.editor, hasConflict: false},
      /* reopenOnFailure= */ false,
    );
  }

  private removePendingCanvasNote(
    sessionId: string,
    anchor: CanvasLabelEditorState['anchor'],
    maxRevision?: number,
  ): void {
    const pending = this.pendingCanvasNote(sessionId, anchor);
    if (
      pending &&
      (maxRevision === undefined || pending.revision <= maxRevision)
    ) {
      this.discardUnsavedCanvasNote(pending);
    }
  }

  protected discardUnsavedCanvasNote(note: UnsavedCanvasNote): void {
    this.canvasNoteLimitMessage = '';
    this.unsavedCanvasNotes = this.unsavedCanvasNotes.filter((n) => n !== note);
  }

  private enqueueCanvasNoteMutation(
    queueKey: string,
    run: (done: () => void) => void,
  ): void {
    const queue = this.canvasNoteMutationQueues.get(queueKey) ?? [];
    const executeNext = () => {
      const next = queue[0];
      if (!next) {
        this.canvasNoteMutationQueues.delete(queueKey);
        this.canvasNoteChainState.delete(queueKey);
        return;
      }
      next();
    };
    queue.push(() => {
      let finished = false;
      const done = () => {
        if (finished) return;
        finished = true;
        queue.shift();
        if (
          this.canvasNoteLimitMessage &&
          this.canvasNoteLimitReached() === false
        ) {
          this.canvasNoteLimitMessage = '';
          this.cdRef.markForCheck();
        }
        executeNext();
      };
      run(done);
    });
    if (!this.canvasNoteMutationQueues.has(queueKey)) {
      this.canvasNoteMutationQueues.set(queueKey, queue);
      executeNext();
    }
  }

  /**
   * Sends the note of a canvas time range or bookmark to a store that is not
   * the browser's own storage. Such a store is only written by its own
   * methods, so the helpers that write to `localStorage` must not be used.
   */
  private commitCanvasNoteToStore(
    editor: CanvasLabelEditorState,
    reopenOnFailure: boolean,
    editRevision: number,
  ): void {
    const sessionId = this.commentsSessionId;
    const sessionGen = this.commentsSessionGeneration;
    const queueKey =
      editor.anchor.kind === 'bookmark'
        ? `${sessionId}|b|${editor.anchor.timeUs}`
        : `${sessionId}|r|${editor.anchor.startUs}|${editor.anchor.endUs}`;
    const keepNote = (
      saveError: string,
      shownThread = editor.shownThread,
      hasConflict = false,
    ) => {
      this.keepUnsavedCanvasNote(
        sessionId,
        {...editor, shownThread, saveError, hasConflict},
        reopenOnFailure &&
          this.commentsSessionGeneration === sessionGen &&
          this.canvasNoteMutationQueues.get(queueKey)?.length === 1,
        editRevision,
      );
    };
    this.enqueueCanvasNoteMutation(queueKey, (done) => {
      if (
        this.isContainerDestroyed ||
        this.commentsSessionGeneration !== sessionGen ||
        this.commentsSessionId !== sessionId
      ) {
        if (this.isContainerDestroyed === false) {
          keepNote('The session changed before this note could be saved.');
        }
        done();
        return;
      }
      if (this.commentsSnapshotStatus !== 'ready' || !this.cachedCanWrite) {
        keepNote(
          this.commentsSnapshotStatus === 'loading'
            ? 'Annotations are still loading. Please try again.'
            : 'Annotations are read-only or unavailable.',
        );
        done();
        return;
      }
      const text = editor.text.trim();
      const currentThreads = () =>
        this.commentsPanel?.hasLoadedSnapshot()
          ? this.commentsPanel.currentThreads()
          : (this.cachedStoredThreads ?? []);
      const thread = findCanvasNoteThread(currentThreads(), editor.anchor);
      const chained = this.canvasNoteChainState.get(queueKey);
      const effectiveShown =
        chained &&
        thread &&
        chained.saved.id === thread.id &&
        chained.saved.version === thread.version &&
        chained.prior?.id === editor.shownThread?.id &&
        chained.prior?.version === editor.shownThread?.version
          ? thread
          : editor.shownThread;
      const conflict = describeCanvasNoteConflict(effectiveShown, thread);
      if (conflict) {
        // From now on, `thread` is what the user knows to replace.
        keepNote(conflict, thread, /* hasConflict= */ true);
        done();
        return;
      }
      if (thread ? thread.text === text : !text) {
        done();
        return;
      }
      if (
        thread &&
        this.cachedViewerId !== undefined &&
        thread.author !== this.cachedViewerId
      ) {
        keepNote('Only the author of this note can change it.');
        done();
        return;
      }
      const request$ = thread
        ? this.commentsStore.updateThread(
            sessionId,
            thread.id,
            {text},
            thread.version,
          )
        : this.commentsStore.createThread(sessionId, {
            anchorOp: formatAnnotationLabel(editor.anchor),
            anchor: editor.anchor,
            text,
          });
      request$.pipe(takeUntil(this.destroyed)).subscribe({
        next: (saved) => {
          if (
            this.isContainerDestroyed ||
            this.commentsSessionGeneration !== sessionGen ||
            this.commentsSessionId !== sessionId
          ) {
            done();
            return;
          }
          this.removePendingCanvasNote(sessionId, editor.anchor, editRevision);
          this.canvasNoteChainState.set(queueKey, {
            prior: editor.shownThread,
            saved,
          });
          const threads = currentThreads();
          const existing = threads.find((c) => c.id === saved.id);
          if (
            existing?.version !== undefined &&
            saved.version !== undefined &&
            saved.version < existing.version
          ) {
            done();
            return;
          }
          this.applySavedAnnotationThreads(
            existing
              ? threads.map((c) => (c.id === saved.id ? saved : c))
              : [saved, ...threads],
          );
          done();
        },
        error: (err: unknown) => {
          if (this.isContainerDestroyed) {
            done();
            return;
          }
          const isConflict =
            err instanceof CommentsStoreError && err.code === 'conflict';
          keepNote(
            err instanceof CommentsStoreError
              ? err.message
              : 'Could not save note.',
            editor.shownThread,
            isConflict,
          );
          if (
            isConflict &&
            this.commentsSessionGeneration === sessionGen &&
            this.commentsSessionId === sessionId
          ) {
            this.reloadAnnotations();
          }
          done();
        },
        complete: () => {
          done();
        },
      });
    });
  }

  /** Reads the threads from the store again. */
  private reloadAnnotations(): void {
    if (this.commentsPanel) {
      this.annotationsRevision += 1;
      return;
    }
    this.commentsSnapshotStatus = 'idle';
    this.loadThreadsFromStore(this.commentsSessionId);
  }

  protected cancelCanvasLabelEdit(): void {
    this.clearCanvasLabelEditorFocusTimer();
    if (!this.canvasLabelEditor) return;
    this.canvasLabelEditor = null;
    this.cdRef.markForCheck();
  }

  protected onCanvasLabelEditorKeydown(event: KeyboardEvent): void {
    if (event.isComposing) return;
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      event.stopPropagation();
      this.commitCanvasLabelEdit({
        keepOpenOnFailure: true,
        explicitConfirm: true,
      });
    } else if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      this.cancelCanvasLabelEdit();
    }
  }

  private get isAnnotationsStorageActive(): boolean {
    return this.rightSidePanelEnabled && Boolean(this.commentsSessionId);
  }

  /**
   * Returns whether Annotations panel mutations may synchronize with the v2
   * canvas and unified undo stack.
   *
   * After `commentsSessionId` changes, `ngOnChanges` clears
   * `restoredAnnotationsSessionId` while the canvas still displays the outgoing
   * session's overlays until `restoreCanvasAnnotations()` runs on the next
   * `IDLE`/`STREAMING_DATA` update. Both guards are required:
   * `!canvasShowsPreviousSession` blocks writes while an outgoing trace canvas
   * is still mounted, and `restoredAnnotationsSessionId === commentsSessionId`
   * blocks writes until overlays for the active session have been restored.
   * Canvas-side listeners (`selectedTimeRangesChangedEventListener`,
   * `bookmarksChangedEventListener`) intentionally check only
   * `!canvasShowsPreviousSession` (and gate persistence in
   * `recordCanvasOverlaySync`) so canvas-only undo keeps working when the right
   * side panel is disabled.
   */
  private get canSyncAnnotationsWithCanvas(): boolean {
    return (
      this.isAnnotationsStorageActive &&
      !this.canvasShowsPreviousSession &&
      this.restoredAnnotationsSessionId === this.commentsSessionId
    );
  }

  private resetTraceUndoState(): void {
    this.traceUndoStack.clear();
    this.currentCanvasRanges = [];
    this.currentCanvasBookmarks = [];
    this.refreshMinimapAnnotationMarkers();
  }

  /**
   * Clears the undo history if `latest` has changes of another tab that this
   * tab has not shown yet. The recorded snapshots do not have these changes, so
   * restoring one of them would undo the work of the other tab.
   */
  private clearUndoHistoryIfOutdated(latest: readonly CommentThread[]): void {
    if (
      this.commentsStore.mode === 'local' &&
      this.cachedStoredThreads !== undefined &&
      !threadsEqual(this.cachedStoredThreads, latest)
    ) {
      this.traceUndoStack.clear();
    }
  }

  private applySavedAnnotationThreads(
    threads: readonly CommentThread[],
    saveFailed = false,
  ): void {
    this.invalidateCommentsLoad();
    this.cachedStoredThreads = threads;
    this.commentsSnapshotStatus = 'ready';
    if (this.commentsPanel) {
      this.commentsPanel.applyExternalThreads(threads, saveFailed);
    } else {
      this.annotationsRevision += 1;
    }
    this.setOpenCommentCount(threads.filter((c) => !c.resolved).length);
    this.syncCanvasAnnotationLabels(threads);
    this.refreshMinimapAnnotationMarkers(threads, /* persisted= */ !saveFailed);
    this.cdRef.markForCheck();
  }

  private get canEditCanvasAnnotationLabels(): boolean {
    return (
      this.useTraceViewerV2 &&
      this.isAnnotationsStorageActive &&
      (this.commentsStore.mode === 'local' ||
        (this.commentsSnapshotStatus === 'ready' && this.cachedCanWrite))
    );
  }

  private syncCanvasUndoRedoMode(): void {
    // TraceViewerContainer owns v2 undo/redo and keeps native canvas undo off.
    this.traceViewerModule?.application
      ?.instance()
      ?.setCanvasUndoRedoEnabled?.(false);
    this.traceViewerModule?.SetAnnotationLabelEditingEnabled?.(
      this.canEditCanvasAnnotationLabels,
    );
  }

  private withCanvasSyncSuppressed(mutate: () => void): void {
    const wasSuppressed = this.suppressCanvasSyncEvent;
    this.suppressCanvasSyncEvent = true;
    try {
      mutate();
    } finally {
      this.suppressCanvasSyncEvent = wasSuppressed;
    }
  }

  /** Removes the matching canvas primitive when deleted from the Annotations panel. */
  onDeleteAnnotation(anchor: AnnotationAnchor): void {
    if (!this.canSyncAnnotationsWithCanvas) return;
    const app = this.traceViewerModule?.application?.instance();
    if (!app) return;
    this.withCanvasSyncSuppressed(() => {
      if (anchor.kind === 'time_range') {
        app.removeSelectedTimeRange?.(anchor.startUs, anchor.endUs);
      } else if (anchor.kind === 'bookmark') {
        app.removeBookmark?.(anchor.timeUs);
      }
    });
  }

  /** Syncs container state when `CommentsPanel` finishes loading a snapshot. */
  onCommentsSnapshotLoaded(snapshot: CommentsSnapshot): void {
    if (!this.isAnnotationsStorageActive) return;
    this.invalidateCommentsLoad();
    this.clearUndoHistoryIfOutdated(snapshot.threads);
    const previous = this.cachedStoredThreads ?? [];
    this.cachedStoredThreads = snapshot.threads;
    this.cachedCanWrite = snapshot.canWrite;
    this.cachedViewerId = snapshot.viewerId;
    this.commentsSnapshotStatus = 'ready';
    this.setOpenCommentCount(
      snapshot.threads.filter((c) => !c.resolved).length,
    );
    this.syncCanvasUndoRedoMode();
    if (
      this.canvasOverlaysAwaitThreads &&
      this.datasetReadyForAnnotationRestore &&
      this.restoredAnnotationsSessionId !== this.commentsSessionId
    ) {
      this.canvasOverlaysAwaitThreads = false;
      this.restoredAnnotationsSessionId = this.commentsSessionId;
      this.restoreCanvasOverlays(snapshot.threads);
    } else {
      if (
        this.commentsStore.mode === 'remote' &&
        this.canSyncAnnotationsWithCanvas
      ) {
        this.reconcileRemoteCanvasOverlays(previous, snapshot.threads);
      }
      this.syncCanvasAnnotationLabels(snapshot.threads);
      this.refreshMinimapAnnotationMarkers(snapshot.threads);
    }
    this.cdRef.markForCheck();
  }

  /** Makes the canvas notes read-only until the threads are loaded again. */
  onCommentsSnapshotFailed(): void {
    this.invalidateCommentsLoad();
    this.cachedCanWrite = false;
    this.commentsSnapshotStatus = 'error';
    this.syncCanvasUndoRedoMode();
    this.cdRef.markForCheck();
  }

  private extractOpenCanvasAnchors(
    threads: readonly CommentThread[],
    base?: CanvasMirror,
  ): CanvasMirror {
    const ranges: UndoTimeRange[] = [...(base?.ranges ?? [])];
    const bookmarks: number[] = [...(base?.bookmarks ?? [])];
    for (const thread of threads) {
      if (thread.resolved) continue;
      const anchor = getThreadAnchor(thread);
      if (anchor?.kind === 'time_range') {
        const norm = normalizeCanvasTimeRange(anchor);
        if (!ranges.some((r) => rangesMatch(r, norm))) ranges.push(norm);
      } else if (anchor?.kind === 'bookmark') {
        if (!bookmarks.some((t) => bookmarksMatch({timeUs: t}, anchor))) {
          bookmarks.push(anchor.timeUs);
        }
      }
    }
    return {ranges, bookmarks: normalizeUndoBookmarks(bookmarks)};
  }

  /**
   * Computes the canvas mirror for Replace import by removing anchors owned by
   * open `previous` threads that are absent from `current`, keeping unrelated
   * canvas-only marks in `before`, and adding open anchors from `current`.
   */
  private replaceOpenCanvasAnchors(
    before: CanvasMirror,
    previous: readonly CommentThread[],
    current: readonly CommentThread[],
  ): CanvasMirror {
    const prevAnchors = this.extractOpenCanvasAnchors(previous);
    const nextAnchors = this.extractOpenCanvasAnchors(current);
    const base: CanvasMirror = {
      ranges: before.ranges.filter(
        (existing) =>
          !prevAnchors.ranges.some((r) => rangesMatch(r, existing)) ||
          nextAnchors.ranges.some((r) => rangesMatch(r, existing)),
      ),
      bookmarks: before.bookmarks.filter(
        (existing) =>
          !prevAnchors.bookmarks.some((b) =>
            bookmarksMatch({timeUs: b}, {timeUs: existing}),
          ) ||
          nextAnchors.bookmarks.some((b) =>
            bookmarksMatch({timeUs: b}, {timeUs: existing}),
          ),
      ),
    };
    return this.extractOpenCanvasAnchors(current, base);
  }

  /**
   * Reconciles remote-backed canvas overlays between `previous` and `current`
   * snapshots while preserving unrelated local canvas-only marks.
   */
  private reconcileRemoteCanvasOverlays(
    previous: readonly CommentThread[],
    current: readonly CommentThread[],
  ): void {
    const app = this.traceViewerModule?.application?.instance();
    if (!app) return;
    const prevAnchors = this.extractOpenCanvasAnchors(previous);
    const nextAnchors = this.extractOpenCanvasAnchors(current);
    const nextRanges: UndoTimeRange[] = [];
    let changed = false;

    this.withCanvasSyncSuppressed(() => {
      for (const existing of this.currentCanvasRanges) {
        const wasRemote = prevAnchors.ranges.some((r) =>
          rangesMatch(r, existing),
        );
        const stillRemote = nextAnchors.ranges.some((r) =>
          rangesMatch(r, existing),
        );
        if (wasRemote && !stillRemote) {
          app.removeSelectedTimeRange?.(existing.startUs, existing.endUs);
          changed = true;
        } else {
          nextRanges.push(existing);
        }
      }
      for (const added of nextAnchors.ranges) {
        if (!nextRanges.some((r) => rangesMatch(r, added))) {
          if (app.restoreSelectedTimeRange?.(added.startUs, added.endUs)) {
            nextRanges.push(added);
            changed = true;
          }
        }
      }

      const nextBookmarks: number[] = [];
      for (const existing of this.currentCanvasBookmarks) {
        const wasRemote = prevAnchors.bookmarks.some((b) =>
          bookmarksMatch({timeUs: b}, {timeUs: existing}),
        );
        const stillRemote = nextAnchors.bookmarks.some((b) =>
          bookmarksMatch({timeUs: b}, {timeUs: existing}),
        );
        if (wasRemote && !stillRemote) {
          app.removeBookmark?.(existing);
          changed = true;
        } else {
          nextBookmarks.push(existing);
        }
      }
      for (const added of nextAnchors.bookmarks) {
        if (
          !nextBookmarks.some((b) =>
            bookmarksMatch({timeUs: b}, {timeUs: added}),
          )
        ) {
          if (app.restoreBookmark?.(added)) {
            nextBookmarks.push(added);
            changed = true;
          }
        }
      }

      if (changed) {
        this.currentCanvasRanges = nextRanges;
        this.currentCanvasBookmarks = normalizeUndoBookmarks(nextBookmarks);
        this.traceUndoStack.clear();
      }
    });
  }

  /** Records user-initiated Annotations panel edits in the unified undo stack. */
  onCommentsChanged(event: CommentsChangeEvent): void {
    // The answer of a remote store can arrive while a note is typed on the
    // canvas. That note is kept, and checked for conflicts when it is saved.
    if (this.canvasLabelEditor && !isCanvasNoteEdited(this.canvasLabelEditor)) {
      this.cancelCanvasLabelEdit();
    }
    // Always keep the session snapshot, badge, and minimap in sync even before
    // the canvas dataset is ready for overlay mutations.
    if (this.isAnnotationsStorageActive) {
      const needsReload =
        this.commentsStore.mode === 'remote' &&
        this.commentsSnapshotStatus !== 'ready';
      this.invalidateCommentsLoad();
      this.clearUndoHistoryIfOutdated(event.previous);
      if (needsReload) {
        // The panel may lack pre-existing threads because the last load failed
        // or had not settled yet. Keep the previous overlay baseline intact
        // until the reload reconciles all threads and syncs the open panel.
        this.commentsSnapshotStatus = 'idle';
        this.loadThreadsFromStore(this.commentsSessionId);
        return;
      }
      this.cachedStoredThreads = event.current;
      this.commentsSnapshotStatus = 'ready';
      this.setOpenCommentCount(event.current.filter((c) => !c.resolved).length);
    }
    if (!this.useTraceViewerV2) return;
    if (!this.canSyncAnnotationsWithCanvas) {
      if (this.isAnnotationsStorageActive && !this.canvasShowsPreviousSession) {
        this.refreshMinimapAnnotationMarkers(event.current, !event.saveFailed);
      }
      return;
    }
    const before: CanvasMirror = {
      ranges: this.currentCanvasRanges,
      bookmarks: this.currentCanvasBookmarks,
    };
    let after: CanvasMirror;
    if (!event.syncCanvasOverlays) {
      after = canvasAfterCommentsChange(before, event);
    } else if (event.mergeCanvasOverlays) {
      after = this.extractOpenCanvasAnchors(event.current, before);
    } else {
      after = this.replaceOpenCanvasAnchors(
        before,
        event.previous,
        event.current,
      );
    }
    if (event.syncCanvasOverlays) {
      this.applyCanvasSnapshot(after);
    } else {
      this.currentCanvasRanges = after.ranges;
      this.currentCanvasBookmarks = after.bookmarks;
    }
    if (this.commentsStore.mode === 'local') {
      this.traceUndoStack.record(
        {...before, threads: event.previous},
        {...after, threads: event.current},
      );
    } else if (
      !undoTimeRangesEqual(before.ranges, after.ranges) ||
      !undoBookmarksEqual(before.bookmarks, after.bookmarks)
    ) {
      // Drop prior canvas undo snapshots so Ctrl+Z cannot resurrect a remotely
      // resolved or deleted overlay.
      this.traceUndoStack.clear();
    }
    this.syncCanvasAnnotationLabels(event.current);
    this.refreshMinimapAnnotationMarkers(event.current, !event.saveFailed);
  }

  private applyTraceUndoRedo(isRedo: boolean): void {
    if (
      !isRedo &&
      this.traceViewerModule?.application
        ?.instance()
        ?.cancelActiveTimeRangeResize?.()
    ) {
      return;
    }
    if (isRedo ? !this.traceUndoStack.canRedo : !this.traceUndoStack.canUndo) {
      return;
    }
    const isLocalStore = this.commentsStore.mode === 'local';
    const currentThreads = isLocalStore
      ? this.getCurrentAnnotationThreads()
      : [];
    const currentSnapshot: TraceUndoSnapshot = {
      ranges: this.currentCanvasRanges,
      bookmarks: this.currentCanvasBookmarks,
      threads: currentThreads,
    };
    const snapshot = isRedo
      ? this.traceUndoStack.redo(currentSnapshot)
      : this.traceUndoStack.undo(currentSnapshot);
    if (!snapshot) return;
    const stored =
      this.isAnnotationsStorageActive &&
      this.commentsStore instanceof LocalStorageCommentsStore
        ? this.commentsStore.readForWrite(this.commentsSessionId)
        : undefined;
    const latestThreads =
      stored?.threads ??
      (isLocalStore && this.isAnnotationsStorageActive
        ? (this.currentLocalThreadsForWrite() ?? currentThreads)
        : currentThreads);
    const changedByOtherTab = !threadsEqual(latestThreads, currentThreads);
    let threadsToPersist = snapshot.threads;
    if (changedByOtherTab) {
      // Only the edit of this tab is undone. The changes of the other tab stay.
      const threads =
        stored && this.commentsStore instanceof LocalStorageCommentsStore
          ? this.commentsStore.applyChangeToStored(
              stored,
              currentThreads,
              snapshot.threads,
            )
          : undefined;
      if (!threads) {
        const hasDirty =
          this.commentsStore instanceof LocalStorageCommentsStore &&
          this.commentsStore.hasDirtySession(this.commentsSessionId);
        this.traceUndoStack.clear();
        this.applySavedAnnotationThreads(latestThreads, hasDirty);
        return;
      }
      threadsToPersist = threads;
    }
    const result = this.persistUndoThreads(
      latestThreads,
      snapshot,
      threadsToPersist,
      isRedo,
    );
    if (result.status === 'rolledBack') return;
    // The remaining snapshots do not have the changes of the other tab.
    const reconciledExternal =
      changedByOtherTab ||
      ((result.status === 'saved' || result.status === 'unsaved') &&
        result.reconciled);
    if (reconciledExternal) this.traceUndoStack.clear();
    const nextThreads =
      result.status === 'saved' || result.status === 'unsaved'
        ? result.threads
        : threadsToPersist;

    this.cancelCanvasLabelEdit();
    this.applyCanvasSnapshot(
      reconciledExternal
        ? keepAnnotatedMarks(snapshot, currentSnapshot, nextThreads)
        : snapshot,
    );
    if (result.status === 'unchanged' && !changedByOtherTab) {
      // Restoring canvas primitives can reset their labels without changing
      // any annotation threads or the panel's unsaved state.
      const displayThreads = isLocalStore
        ? currentThreads
        : this.getCurrentAnnotationThreads();
      this.syncCanvasAnnotationLabels(displayThreads);
      this.refreshMinimapAnnotationMarkers(
        displayThreads,
        /* persisted= */ false,
      );
    } else {
      this.applySavedAnnotationThreads(
        nextThreads,
        /* saveFailed= */ result.status === 'unsaved',
      );
    }
  }

  private persistUndoThreads(
    currentThreads: readonly CommentThread[],
    rollbackSnapshot: TraceUndoSnapshot,
    targetThreads: readonly CommentThread[],
    isRedo: boolean,
  ):
    | {readonly status: 'unchanged' | 'rolledBack'}
    | {
        readonly status: 'saved' | 'unsaved';
        readonly threads: readonly CommentThread[];
        readonly reconciled: boolean;
      } {
    if (
      !this.isAnnotationsStorageActive ||
      threadsEqual(currentThreads, targetThreads)
    ) {
      return {status: 'unchanged'};
    }
    if (this.commentsStore.mode !== 'local') {
      return {status: 'unchanged'};
    }
    // Only an open panel can retain unsaved threads for the next edit.
    if (this.commentsPanel) {
      const result = this.commentsStore.replaceAll?.(
        this.commentsSessionId,
        targetThreads,
      );
      if (result?.status === 'saved') {
        return {
          status: 'saved',
          threads: result.threads,
          reconciled: result.reconciled,
        };
      }
      if (result?.status === 'staged') {
        return {
          status: 'unsaved',
          threads: result.threads,
          reconciled: result.reconciled,
        };
      }
      if (result?.status === 'merge_blocked') {
        return {
          status: 'unsaved',
          threads: result.threads,
          reconciled: false,
        };
      }
      this.commentsPanel.applyExternalThreads(
        this.commentsPanel.currentThreads(),
        /* saveFailed= */ true,
      );
    } else if (this.persistLocalThreadsFn(targetThreads)) {
      return {status: 'saved', threads: targetThreads, reconciled: false};
    }
    if (isRedo) {
      this.traceUndoStack.undo(rollbackSnapshot);
    } else {
      this.traceUndoStack.redo(rollbackSnapshot);
    }
    return {status: 'rolledBack'};
  }

  private applyCanvasSnapshot(snapshot: CanvasMirror): void {
    const rangesChanged = !undoTimeRangesEqual(
      this.currentCanvasRanges,
      snapshot.ranges,
    );
    const bookmarksChanged = !undoBookmarksEqual(
      this.currentCanvasBookmarks,
      snapshot.bookmarks,
    );
    this.currentCanvasRanges = snapshot.ranges;
    this.currentCanvasBookmarks = snapshot.bookmarks;
    if (!rangesChanged && !bookmarksChanged) return;
    const app = this.traceViewerModule?.application?.instance();
    if (!app) return;
    this.withCanvasSyncSuppressed(() => {
      if (rangesChanged) {
        app.setSelectedTimeRanges?.(flattenUndoTimeRanges(snapshot.ranges));
      }
      if (bookmarksChanged) {
        app.setBookmarks?.(snapshot.bookmarks);
      }
    });
  }

  /**
   * Syncs canvas overlay visibility when a time-range or bookmark annotation
   * is resolved or reopened in the Annotations panel.
   */
  onResolveAnnotation(event: {
    readonly anchor: AnnotationAnchor;
    readonly resolved: boolean;
  }): void {
    if (!this.canSyncAnnotationsWithCanvas) return;
    const app = this.traceViewerModule?.application?.instance();
    if (!app) return;
    const {anchor, resolved} = event;
    this.withCanvasSyncSuppressed(() => {
      if (anchor.kind === 'time_range') {
        if (resolved) {
          app.removeSelectedTimeRange?.(anchor.startUs, anchor.endUs);
        } else {
          app.restoreSelectedTimeRange?.(anchor.startUs, anchor.endUs);
        }
      } else if (anchor.kind === 'bookmark') {
        if (resolved) {
          app.removeBookmark?.(anchor.timeUs);
        } else {
          app.restoreBookmark?.(anchor.timeUs);
        }
      }
    });
  }

  /**
   * Restores open time-range and bookmark annotations for the active session
   * onto the WASM canvas once per dataset load (on first `STREAMING_DATA` or
   * `IDLE`).
   */
  private restoreCanvasAnnotations(): boolean {
    if (
      !this.rightSidePanelEnabled ||
      !this.commentsSessionId ||
      !this.datasetReadyForAnnotationRestore
    ) {
      return false;
    }
    const app = this.traceViewerModule?.application?.instance();
    if (!app) return false;
    if (this.restoredAnnotationsSessionId === this.commentsSessionId) {
      return false;
    }
    this.canvasOverlaysAwaitThreads = false;
    const stored = this.loadThreadsFromStore(this.commentsSessionId);
    if (
      this.commentsSnapshotStatus !== 'ready' ||
      this.cachedStoredThreads === undefined
    ) {
      // The store has not returned the threads yet. Their overlays are drawn
      // once both the dataset and the snapshot are ready.
      this.canvasOverlaysAwaitThreads = true;
      return false;
    }
    this.restoredAnnotationsSessionId = this.commentsSessionId;
    this.restoreCanvasOverlays(stored);
    return true;
  }

  /** Draws the open time ranges and bookmarks of `stored` onto the canvas. */
  private restoreCanvasOverlays(stored: readonly CommentThread[]): void {
    const app = this.traceViewerModule?.application?.instance();
    if (!app) return;
    const restoredRanges: UndoTimeRange[] = [...this.currentCanvasRanges];
    const restoredBookmarks: number[] = [...this.currentCanvasBookmarks];
    for (const thread of stored) {
      if (thread.resolved) continue;
      const anchor = getThreadAnchor(thread);
      if (anchor?.kind === 'time_range') {
        if (app.restoreSelectedTimeRange?.(anchor.startUs, anchor.endUs)) {
          restoredRanges.push(normalizeCanvasTimeRange(anchor));
        }
      } else if (anchor?.kind === 'bookmark') {
        if (app.restoreBookmark?.(anchor.timeUs)) {
          restoredBookmarks.push(anchor.timeUs);
        }
      }
    }
    this.currentCanvasRanges = restoredRanges;
    this.currentCanvasBookmarks = normalizeUndoBookmarks(restoredBookmarks);
    this.traceUndoStack.clear();
    this.syncCanvasAnnotationLabels(stored);
    this.cachedStoredThreads = stored;
    // Without `stored`, so that an open panel keeps the markers of edits that it
    // could not save.
    this.refreshMinimapAnnotationMarkers();
  }
  @Input() set rawEvents(data: RawEventItem[] | null | undefined) {
    this.rawEventsDataSource.data = data ?? [];
  }
  @Input() customDrawerOpen = false;
  @Input() rightSidePanelOpen = false;
  @Input() rightSidePanelEnabled = false;
  /** Whether to show the one-time onboarding tour for newly enabled features. */
  @Input() enableFeatureOnboarding = false;
  /**
   * Temporarily suppresses the onboarding tour overlay (for example, while a
   * host Settings dialog is open) without unmounting the toolbar tour button.
   */
  @Input() suppressFeatureOnboarding = false;
  /** Whether the host can resolve HLO operands and consumers via Graph Viewer. */
  @Input() hloDependencyArrowsAvailable = true;
  /** Whether the host provides a settings dialog step in the tour. */
  @Input() includeColorPaletteOnboarding = false;
  /** Emits the step id when the user clicks an onboarding step's action button. */
  @Output() readonly onboardingAction = new EventEmitter<string>();
  /** Tabs of the host. They are shown after the built-in Comments tab. */
  @Input() rightSidePanelTabs: readonly RightSidePanelTab[] = [];
  @Input() activeRightSidePanelTab: string | null = null;
  @Output()
  readonly activeRightSidePanelTabChange = new EventEmitter<string | null>();
  /**
   * ID of the session whose comments the Comments tab shows. A trace without
   * a session (e.g. an uploaded file) has no comments.
   */
  @Input() commentsSessionId = '';

  protected readonly commentsTabId = COMMENTS_TAB_ID;
  /** The built-in Comments tab followed by the tabs of the host. */
  protected railTabs: readonly RightSidePanelTab[] = [COMMENTS_TAB];
  /** What a new comment is anchored to: the selected event, if there is one. */
  protected commentAnchor: CommentAnchor | null = null;
  /** Supplies the visible viewport range when annotating the current view. */
  protected readonly getCurrentViewRangeFn = ():
    | {readonly startUs: number; readonly endUs: number}
    | undefined => {
    if (!this.datasetReadyForAnnotationRestore) return undefined;
    const range = this.traceViewerModule?.application
      ?.instance()
      ?.getVisibleRange?.();
    return range && range.endUs > range.startUs ? range : undefined;
  };
  /** Returns whether a canvas time-range or bookmark anchor is still active on canvas. */
  protected readonly isCanvasAnchorActiveFn = (
    anchor: TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor,
  ): boolean => {
    if (anchor.kind === 'time_range') {
      return this.currentCanvasRanges.some((r) => rangesMatch(r, anchor));
    }
    return this.currentCanvasBookmarks.some((b) =>
      bookmarksMatch({timeUs: b}, anchor),
    );
  };
  /** Bumped when canvas edits update stored annotations outside the panel. */
  protected annotationsRevision = 0;
  @ViewChild('jsonViewerContent')
  jsonViewerContent?: ElementRef<HTMLElement>;
  /** Currently highlighted text snippet inside the JSON details tree. */
  protected selectedJsonSnippet = '';
  private selectedRegionAnchor: RegionAnnotationAnchor | null = null;
  private restoredAnnotationsSessionId = '';
  private datasetReadyForAnnotationRestore = false;
  /**
   * Whether the overlays of the session are still to be drawn, because its
   * threads were not known when the dataset became ready.
   */
  private canvasOverlaysAwaitThreads = false;
  private openCommentCount = 0;
  private isContainerDestroyed = false;
  private readonly canvasNoteMutationQueues = new Map<
    string,
    Array<() => void>
  >();
  private readonly canvasNoteChainState = new Map<
    string,
    {
      readonly prior: CommentThread | undefined;
      readonly saved: CommentThread;
    }
  >();
  private commentsLoadSub?: Subscription;
  /** ID of the session whose threads the store has yet to return. */
  private pendingCommentsLoadSessionId?: string;
  private commentsSnapshotStatus: 'idle' | 'loading' | 'ready' | 'error' =
    'idle';
  private cachedCanWrite = false;
  private cachedViewerId?: string;
  private commentsLoadGeneration = 0;
  private commentsSessionGeneration = 0;
  private readonly commentsStore: CommentsStore =
    inject(COMMENTS_STORE_TOKEN, {optional: true}) ??
    inject(LocalStorageCommentsStore);
  private readonly persistLocalThreadsFn = (
    threads: readonly CommentThread[],
  ): boolean =>
    this.commentsStore instanceof LocalStorageCommentsStore
      ? this.commentsStore.trySaveWithoutStaging(this.commentsSessionId, threads)
      : this.commentsStore.replaceAll?.(this.commentsSessionId, threads)
          ?.status === 'saved';

  private invalidateCommentsLoad(): void {
    this.commentsLoadGeneration += 1;
    this.commentsLoadSub?.unsubscribe();
    this.commentsLoadSub = undefined;
    this.pendingCommentsLoadSessionId = undefined;
  }

  private resetCommentsSnapshotState(): void {
    this.invalidateCommentsLoad();
    this.cachedStoredThreads = undefined;
    this.cachedCanWrite = false;
    this.cachedViewerId = undefined;
    this.commentsSnapshotStatus = 'idle';
    this.canvasOverlaysAwaitThreads = false;
  }

  private loadThreadsFromStore(sessionId: string): readonly CommentThread[] {
    if (!sessionId || !this.rightSidePanelEnabled) return [];
    if (
      this.commentsSnapshotStatus === 'ready' &&
      this.cachedStoredThreads !== undefined
    ) {
      return this.cachedStoredThreads;
    }
    // A store that has not answered yet is not asked again.
    if (this.pendingCommentsLoadSessionId === sessionId) return [];
    let syncThreads: readonly CommentThread[] | undefined;
    this.invalidateCommentsLoad();
    const loadGen = this.commentsLoadGeneration;
    this.pendingCommentsLoadSessionId = sessionId;
    this.commentsSnapshotStatus = 'loading';
    this.commentsLoadSub = this.commentsStore.load(sessionId).subscribe({
      next: (snapshot) => {
        if (
          this.isContainerDestroyed ||
          loadGen !== this.commentsLoadGeneration ||
          !this.rightSidePanelEnabled ||
          this.commentsSessionId !== sessionId
        ) {
          return;
        }
        this.pendingCommentsLoadSessionId = undefined;
        const previous = this.cachedStoredThreads ?? [];
        syncThreads = snapshot.threads;
        this.clearUndoHistoryIfOutdated(snapshot.threads);
        this.cachedStoredThreads = snapshot.threads;
        this.cachedCanWrite = snapshot.canWrite;
        this.cachedViewerId = snapshot.viewerId;
        this.commentsSnapshotStatus = 'ready';
        this.syncCanvasUndoRedoMode();
        if (this.commentsStore.mode === 'remote') {
          this.commentsPanel?.syncLoadedSnapshot(sessionId, snapshot);
          this.setOpenCommentCount(
            snapshot.threads.filter((c) => !c.resolved).length,
          );
          if (
            this.canvasOverlaysAwaitThreads &&
            this.datasetReadyForAnnotationRestore &&
            this.restoredAnnotationsSessionId !== sessionId
          ) {
            this.canvasOverlaysAwaitThreads = false;
            this.restoredAnnotationsSessionId = sessionId;
            this.restoreCanvasOverlays(snapshot.threads);
          } else {
            if (this.canSyncAnnotationsWithCanvas) {
              this.reconcileRemoteCanvasOverlays(previous, snapshot.threads);
            }
            this.syncCanvasAnnotationLabels(snapshot.threads);
            this.refreshMinimapAnnotationMarkers(snapshot.threads);
          }
          this.cdRef.markForCheck();
        }
      },
      // A failed load is not cached, so that the next read asks again.
      error: () => {
        if (loadGen !== this.commentsLoadGeneration) return;
        this.pendingCommentsLoadSessionId = undefined;
        this.cachedCanWrite = false;
        this.commentsSnapshotStatus = 'error';
        this.syncCanvasUndoRedoMode();
      },
    });
    return syncThreads ?? [];
  }

  get isRightSidePanelOpen(): boolean {
    return (
      this.rightSidePanelOpen ||
      (this.rightSidePanelEnabled &&
        this.activeRightSidePanelTab !== null &&
        (Boolean(this.commentsSessionId) || this.rightSidePanelTabs.length > 0))
    );
  }

  /** Shows the number of open comments on the Comments tab. */
  protected setOpenCommentCount(count: number): void {
    this.openCommentCount = count;
    this.updateRailTabs();
  }

  private updateRailTabs(): void {
    this.railTabs = [
      {...COMMENTS_TAB, badgeCount: this.openCommentCount},
      ...this.rightSidePanelTabs,
    ];
  }

  get isDrawerVisible(): boolean {
    return Boolean(this.selectedEvent) || this.customDrawerOpen;
  }

  rawEventsDataSource = new MatTableDataSource<RawEventItem>();
  @Output()
  readonly drillDownEvent = new EventEmitter<number>();
  @Output()
  readonly eventSelected = new EventEmitter<EntrySelectedEventDetail | null>();
  @Output()
  readonly eventsSelected =
    new EventEmitter<EventsSelectedEventDetail | null>();
  @Output() readonly searchEvents = new EventEmitter<SearchEventsEventDetail>();
  @Output() readonly initializeWasm = new EventEmitter<void>();
  @Output() readonly toggleSettings = new EventEmitter<void>();

  @Output() readonly requestHoveredEventArgs =
    new EventEmitter<SelectedEvent>();
  @Input() set hoveredEventArgs(args: Record<string, string> | null) {
    if (!this.hoveredEvent || !args) {
      return;
    }
    this.hoveredEvent.args = {...this.hoveredEvent.args, ...args};
    this.cdRef.markForCheck();
  }

  getTotal(
    column: string,
    dataSource: MatTableDataSource<SelectedEventProperty> = this
      .selectedEventPropertiesDataSource,
  ): number {
    return dataSource.data
      .map((t) => Number(t[column]))
      .filter((n) => !isNaN(n))
      .reduce((acc, value) => acc + value, 0);
  }

  @ViewChild('tvIframe') tvIframe?: ElementRef<HTMLIFrameElement>;
  @ViewChild('searchContainer') searchContainer?: ElementRef<HTMLElement>;
  @ViewChild('searchBox') searchBox?: ElementRef<HTMLInputElement>;
  // Without `read`, a reference on a Material button is its component.
  @ViewChild('selectBtn', {read: ElementRef})
  selectBtn?: ElementRef<HTMLButtonElement>;
  @ViewChild('panBtn', {read: ElementRef})
  panBtn?: ElementRef<HTMLButtonElement>;
  @ViewChild('zoomBtn', {read: ElementRef})
  zoomBtn?: ElementRef<HTMLButtonElement>;
  @ViewChild('timingBtn', {read: ElementRef})
  timingBtn?: ElementRef<HTMLButtonElement>;
  @ViewChild('zoomOutBtn') zoomOutBtn?: ElementRef<HTMLButtonElement>;
  @ViewChild('zoomInBtn') zoomInBtn?: ElementRef<HTMLButtonElement>;
  @ViewChild('resetViewBtn') resetViewBtn?: ElementRef<HTMLButtonElement>;
  @ViewChild('zoomToSelectionBtn')
  zoomToSelectionBtn?: ElementRef<HTMLButtonElement>;
  @ViewChild(MatSort) set sort(matSort: MatSort | undefined) {
    if (matSort) {
      this.selectedEventPropertiesDataSource.sort = matSort;
      this.metricsDataSource.sort = matSort;
      this.countersDataSource.sort = matSort;
      this.rawEventsDataSource.sort = matSort;
    }
  }

  /**
   * Whether the JSON "Event details" title is currently stuck to the top of its
   * scroll container. Drives the elevation shadow and divider on the sticky
   * header (see the .is-sticky styles in the stylesheet).
   */
  isJsonTitleStuck = false;

  /** Watches the sticky-header sentinel to toggle {@link isJsonTitleStuck}. */
  private stickyTitleObserver?: IntersectionObserver;

  /**
   * Observes a sentinel at the top of the JSON scroll content to detect when the
   * "Event details" title becomes stuck. The JSON view is rendered behind an
   * *ngIf, so this setter runs whenever the sentinel is added or removed: it
   * (re)creates the observer when the sentinel is present and tears it down
   * otherwise. The observer runs outside the Angular zone and only triggers
   * change detection when the stuck state actually flips, so scrolling never
   * runs app-wide change detection.
   */
  @ViewChild('jsonStickySentinel')
  set jsonStickySentinel(sentinel: ElementRef<HTMLElement> | undefined) {
    this.stickyTitleObserver?.disconnect();
    this.stickyTitleObserver = undefined;
    this.isJsonTitleStuck = false;

    const sentinelEl = sentinel?.nativeElement;
    const scrollRoot = sentinelEl?.closest('.split-area-inner') ?? null;
    if (!sentinelEl || !scrollRoot) return;

    this.ngZone.runOutsideAngular(() => {
      this.stickyTitleObserver = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          if (!entry) return;
          const stuck = !entry.isIntersecting;
          if (stuck === this.isJsonTitleStuck) return;
          this.isJsonTitleStuck = stuck;
          this.cdRef.detectChanges();
        },
        {root: scrollRoot, threshold: 0},
      );
      this.stickyTitleObserver.observe(sentinelEl);
    });
  }

  readonly TraceViewerV2LoadingStatus = TraceViewerV2LoadingStatus;
  traceViewerV2LoadingStatus: TraceViewerV2LoadingStatus =
    TraceViewerV2LoadingStatus.IDLE;
  private traceViewerV2LoadingMessage?: string;
  traceViewerV2ErrorMessage?: string;

  /** Returns whether post-first-frame progressive or refetch streaming is active. */
  get isStreamingData(): boolean {
    return (
      this.traceViewerV2LoadingStatus ===
      TraceViewerV2LoadingStatus.STREAMING_DATA
    );
  }

  /** Whether the blocking full-screen loading overlay should be shown. */
  get showLoadingOverlay(): boolean {
    return (
      this.traceViewerV2LoadingStatus ===
        TraceViewerV2LoadingStatus.INITIALIZING ||
      this.traceViewerV2LoadingStatus ===
        TraceViewerV2LoadingStatus.LOADING_DATA ||
      this.traceViewerV2LoadingStatus ===
        TraceViewerV2LoadingStatus.PROCESSING_DATA
    );
  }

  /** Returns the human-readable loading status displayed in the toolbar pill. */
  get loadingStatusText(): string {
    if (!this.isStreamingData) {
      return '';
    }
    return this.traceViewerV2LoadingMessage || this.traceViewerV2LoadingStatus;
  }

  readonly MouseMode = MouseMode;
  currentMouseMode: MouseMode = loadSavedMouseMode();
  canGoToPreviousView = false;
  canGoToNextView = false;

  get currentMouseModeConfig(): MouseModeStatusConfig | undefined {
    return getMouseModeStatusConfig(this.currentMouseMode);
  }

  showFeatureOnboarding = false;
  isReplayOnboarding = false;
  isTourButtonPulsing = false;
  onboardingSteps: readonly FeatureOnboardingStep[] = [];
  private hasTriggeredFeatureOnboarding = false;
  private hasReachedIdle = false;
  private canvasShowsPreviousSession = false;
  /**
   * Set when Settings opens mid-tour with remaining steps so the host's
   * `onSettingsDialogClosed()` callback can resume the remaining steps.
   */
  private resumeTourAfterSettings = false;
  private pendingReplayResumeSteps: readonly FeatureOnboardingStep[] | null =
    null;
  private tourButtonPulseTimer?: ReturnType<typeof setTimeout>;
  private readonly TIMING_PROMPTED_STORAGE_KEY =
    'trace_viewer_timing_prompted_v2';
  private readonly COLOR_PALETTE_PROMPTED_STORAGE_KEY =
    'trace_viewer_palette_prompted';
  searchQuery = '';
  hoveredEventRequest$ = new Subject<SelectedEvent>();
  search$ = new Subject<string>();
  currentSearchQuery = '';
  searchResultCountText = '';
  /**
   * The number of events that match the current search query, or `undefined`
   * when there is no query or the count is not known yet.
   */
  searchResultCount?: number;
  /** Whether an event is selected in the timeline, for Zoom to selection. */
  hasSelectedEvent = false;
  readonly tutorials = TUTORIALS;
  currentTutorialIndex = 0;
  tutorialSubscription?: Subscription;
  drawerSizePercent = DEFAULT_DRAWER_SIZE_PERCENT;
  readonly minDrawerSizePercent = MIN_DRAWER_SIZE_PERCENT;
  timelineHeightPercent = 100;
  detailHeightPercent = 0;

  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly ngZone = inject(NgZone);
  private readonly el: ElementRef = inject(ElementRef);
  private readonly commentDraftStore = inject(CommentDraftStore);

  constructor() {
    this.search$
      .pipe(
        debounceTime(300),
        distinctUntilChanged(),
        takeUntil(this.destroyed),
      )
      .subscribe((query) => {
        this.currentSearchQuery = query;
        this.searchEvents.emit({events_query: query});
        if (this.traceViewerModule) {
          this.traceViewerModule.application.instance().setSearchQuery(query);
          this.updateSearchResultCountText();
        } else if (!query) {
          this.searchResultCountText = '';
          this.searchResultCount = undefined;
        }
      });

    this.hoveredEventRequest$
      .pipe(takeUntil(this.destroyed))
      .subscribe((event) => {
        this.ngZone.run(() => {
          this.requestHoveredEventArgs.emit(event);
        });
      });
  }

  ngOnInit() {
    this.route.params.pipe(takeUntil(this.destroyed)).subscribe((params) => {
      this.sessionId =
        (params || {})['sessionId'] || (params || {})['run'] || this.sessionId;
    });

    clearDeprecatedStorageKeys();

    this.enableTimelinePlayer = this.readFeatureFlag('enable_timeline_player');
    this.enableMinimap = this.readFeatureFlag('enable_minimap');
    this.bookmarksEnabled = this.readFeatureFlag('bookmarks');
    this.syncDarkThemeFromStorage();
    if (this.isBuiltInMinimapActive) {
      this.refreshMinimapAnnotationMarkers();
      this.syncMinimapSelectedIndicator();
    }

    this.handleTimelineRedrawRequest =
      this.handleTimelineRedrawRequest.bind(this);
    window.addEventListener(
      'timeline-player-redraw-request',
      this.handleTimelineRedrawRequest,
    );
    window.addEventListener(
      LOADING_STATUS_UPDATE_EVENT_NAME,
      this.loadingStatusUpdateEventListener,
    );
    window.addEventListener(
      EVENT_SELECTED_EVENT_NAME,
      this.eventSelectedEventListener,
    );
    window.addEventListener(
      EVENTS_SELECTED_EVENT_NAME,
      this.eventsSelectedEventListener,
    );
    window.addEventListener(
      SEARCH_EVENTS_EVENT_NAME,
      this.searchEventsEventListener,
    );
    window.addEventListener(
      MOUSE_MODE_CHANGED_EVENT_NAME,
      this.mouseModeChangedEventListener,
    );
    window.addEventListener(
      VIEW_HISTORY_CHANGED_EVENT_NAME,
      this.viewHistoryChangedEventListener,
    );
    window.addEventListener(
      SELECTED_TIME_RANGES_CHANGED_EVENT_NAME,
      this.selectedTimeRangesChangedEventListener,
    );
    window.addEventListener(
      BOOKMARKS_CHANGED_EVENT_NAME,
      this.bookmarksChangedEventListener,
    );
    window.addEventListener(
      DATASET_RESET_EVENT_NAME,
      this.datasetResetEventListener,
    );
    window.addEventListener(
      EDIT_ANNOTATION_LABEL_EVENT_NAME,
      this.editAnnotationLabelEventListener,
    );
    document.addEventListener(
      'fullscreenchange',
      this.fullscreenChangeEventListener,
    );
    this.ngZone.runOutsideAngular(() => {
      window.addEventListener(
        MINIMAP_UPDATED_EVENT_NAME,
        this.minimapThemeEventListener,
      );
      fromEvent(document, 'selectionchange')
        .pipe(takeUntil(this.destroyed))
        .subscribe(() => {
          this.updateJsonSelectionSnippet();
        });
      const commitOnViewportEvent = () => {
        if (this.canvasLabelEditor !== null) {
          this.ngZone.run(() => {
            this.commitCanvasLabelEdit();
          });
        }
      };
      fromEvent(window, 'viewport-changed')
        .pipe(takeUntil(this.destroyed))
        .subscribe(commitOnViewportEvent);
      fromEvent(window, 'resize')
        .pipe(takeUntil(this.destroyed))
        .subscribe(commitOnViewportEvent);
    });
    window.addEventListener(
      EVENT_HOVERED_EVENT_NAME,
      this.eventHoveredEventListener,
    );
    window.addEventListener(
      SELECTED_EVENT_DEPENDENCIES_EVENT_NAME,
      this.selectedEventDependenciesEventListener,
    );
  }

  ngAfterViewInit() {
    const canvasContainer =
      this.el.nativeElement.querySelector('.canvas-container');
    if (canvasContainer && typeof ResizeObserver !== 'undefined') {
      let lastWidth: number | null = null;
      let lastHeight: number | null = null;
      this.ngZone.runOutsideAngular(() => {
        this.canvasContainerResizeObserver = new ResizeObserver((entries) => {
          const rect = entries[0]?.contentRect;
          if (!rect) return;
          const width = Math.round(rect.width);
          const height = Math.round(rect.height);
          const resized =
            lastWidth !== null &&
            (width !== lastWidth || height !== lastHeight);
          lastWidth = width;
          lastHeight = height;
          if (resized && this.canvasLabelEditor !== null) {
            this.ngZone.run(() => {
              this.commitCanvasLabelEdit();
            });
          }
        });
        this.canvasContainerResizeObserver.observe(canvasContainer);
      });
    }

    window.addEventListener('keydown', this.keyDownEventListener);
    // Panels with buttons stop the propagation of Space keyup events.
    window.addEventListener('keyup', this.spacePanKeyUpListener, {
      capture: true,
    });
    window.addEventListener('blur', this.spacePanBlurListener);
    if (this.useTraceViewerV2) {
      this.initializeWasm.emit();
    }
    this.syncMouseUpListener();
  }

  ngOnDestroy() {
    this.isContainerDestroyed = true;
    this.invalidateCommentsLoad();
    clearTimeout(this.tourButtonPulseTimer);
    this.clearColdMiniGraphLoadingTimer();
    this.clearCanvasLabelEditorFocusTimer();
    this.canvasLabelEditor = null;
    this.canvasContainerResizeObserver?.disconnect();
    this.stickyTitleObserver?.disconnect();
    window.removeEventListener(
      'timeline-player-redraw-request',
      this.handleTimelineRedrawRequest,
    );
    window.removeEventListener(
      LOADING_STATUS_UPDATE_EVENT_NAME,
      this.loadingStatusUpdateEventListener,
    );
    window.removeEventListener(
      EVENT_SELECTED_EVENT_NAME,
      this.eventSelectedEventListener,
    );
    window.removeEventListener(
      EVENTS_SELECTED_EVENT_NAME,
      this.eventsSelectedEventListener,
    );
    window.removeEventListener(
      SEARCH_EVENTS_EVENT_NAME,
      this.searchEventsEventListener,
    );
    window.removeEventListener(
      MOUSE_MODE_CHANGED_EVENT_NAME,
      this.mouseModeChangedEventListener,
    );
    window.removeEventListener(
      VIEW_HISTORY_CHANGED_EVENT_NAME,
      this.viewHistoryChangedEventListener,
    );
    window.removeEventListener(
      SELECTED_TIME_RANGES_CHANGED_EVENT_NAME,
      this.selectedTimeRangesChangedEventListener,
    );
    window.removeEventListener(
      BOOKMARKS_CHANGED_EVENT_NAME,
      this.bookmarksChangedEventListener,
    );
    window.removeEventListener(
      DATASET_RESET_EVENT_NAME,
      this.datasetResetEventListener,
    );
    window.removeEventListener(
      MINIMAP_UPDATED_EVENT_NAME,
      this.minimapThemeEventListener,
    );
    window.removeEventListener(
      EDIT_ANNOTATION_LABEL_EVENT_NAME,
      this.editAnnotationLabelEventListener,
    );
    document.removeEventListener(
      'fullscreenchange',
      this.fullscreenChangeEventListener,
    );
    window.removeEventListener(
      EVENT_HOVERED_EVENT_NAME,
      this.eventHoveredEventListener,
    );
    window.removeEventListener(
      SELECTED_EVENT_DEPENDENCIES_EVENT_NAME,
      this.selectedEventDependenciesEventListener,
    );
    window.removeEventListener('keydown', this.keyDownEventListener);
    window.removeEventListener('keyup', this.spacePanKeyUpListener, {
      capture: true,
    });
    window.removeEventListener('blur', this.spacePanBlurListener);
    window.removeEventListener('mouseup', this.mouseUpEventListener);
    this.isMouseUpListenerAttached = false;
    ++this.miniGraphFocusRestoreSeq;
    this.resetTemporaryHighlight();
    // Unsubscribes all pending subscriptions.
    this.destroyed.next();
    this.destroyed.complete();
    this.stopTutorialRotation();
  }

  ngOnChanges(changes: SimpleChanges) {
    const isEnteringV2 =
      changes['useTraceViewerV2'] !== undefined && this.useTraceViewerV2;
    if (isEnteringV2) {
      // While Trace Viewer v1 is shown, its mode keys also set
      // `currentMouseMode`.
      this.currentMouseMode = loadSavedMouseMode();
    }
    if (changes['useTraceViewerV2']) {
      this.syncMouseUpListener();
    }
    if (changes['commentsSessionId'] || changes['rightSidePanelEnabled']) {
      this.resetCommentsSnapshotState();
    }
    if (changes['traceViewerModule']) {
      this.awaitingLoadAfterDatasetReset = false;
      // A new WASM module starts without a highlight.
      this.temporaryHighlightSource = undefined;
      this.hoveredMiniGraphNode = undefined;
      this.focusedMiniGraphNode = undefined;
      this.lastMiniGraphSelectedEventId = undefined;
      this.lastSelectedEventIdentity = undefined;
      this.clearMiniGraphNavHistory();
      // A new WASM module starts with an empty view history.
      this.canGoToPreviousView = false;
      this.canGoToNextView = false;
      this.restoredAnnotationsSessionId = '';
      this.datasetReadyForAnnotationRestore = false;
      this.resetTraceUndoState();
    }
    if (changes['rightSidePanelEnabled']) {
      this.traceUndoStack.clear();
    }
    if (
      changes['useTraceViewerV2'] ||
      changes['traceViewerModule'] ||
      changes['rightSidePanelEnabled'] ||
      changes['commentsSessionId']
    ) {
      this.cancelCanvasLabelEdit();
      this.syncCanvasUndoRedoMode();
    }
    if (
      this.useTraceViewerV2 &&
      (isEnteringV2 || changes['traceViewerModule'])
    ) {
      // A new module starts in pan mode, and a module that stayed attached
      // while Trace Viewer v1 was shown still has the mode it had before.
      this.traceViewerModule?.application
        ?.instance()
        ?.setMouseMode?.(this.currentMouseMode);
    }
    // Settings and viewer changes can arrive in the same cycle as tool data.
    // Refresh the cached steps before deciding whether to start or resume.
    const availability = changes['hloDependencyArrowsAvailable'];
    const arrowsChanged = availability && !availability.firstChange;
    if (arrowsChanged) {
      this.refreshOnboardingSteps(
        this.hloDependencyArrowsAvailable
          ? new Set([HLO_DEPENDENCY_ARROWS_STEP_ID])
          : new Set(),
      );
      if (this.hloDependencyArrowsAvailable && !this.showFeatureOnboarding) {
        this.hasTriggeredFeatureOnboarding = false;
      }
    }
    if (changes['useTraceViewerV2'] && !this.useTraceViewerV2) {
      this.pauseFeatureOnboarding();
      this.hasReachedIdle = false;
      this.cancelCanvasLabelEdit();
      this.clearMiniGraphHighlight();
      this.resetTemporaryHighlight();
      this.resumeTourAfterSettings = false;
      this.pendingReplayResumeSteps = null;
    } else if (
      changes['enableFeatureOnboarding'] &&
      !this.enableFeatureOnboarding
    ) {
      this.pauseFeatureOnboarding();
      this.resumeTourAfterSettings = false;
      this.pendingReplayResumeSteps = null;
    } else if (
      changes['suppressFeatureOnboarding'] &&
      this.suppressFeatureOnboarding
    ) {
      // Keep `resumeTourAfterSettings` and `pendingReplayResumeSteps` intact
      // during transient suppression (e.g. while Settings is open).
      this.pauseFeatureOnboarding();
    } else if (
      changes['enableFeatureOnboarding'] ||
      changes['suppressFeatureOnboarding'] ||
      isEnteringV2 ||
      (arrowsChanged && this.hloDependencyArrowsAvailable)
    ) {
      this.maybeTriggerFeatureOnboarding();
    }
    if (
      (changes['customDrawerOpen'] && this.customDrawerOpen) ||
      (changes['eventDetailColumns'] && !this.isSingleEventTable())
    ) {
      this.clearMiniGraphHighlight();
    }
    const hasRightSidePanel =
      this.rightSidePanelEnabled &&
      (Boolean(this.commentsSessionId) || this.rightSidePanelTabs.length > 0);
    if (
      (changes['rightSidePanelEnabled'] ||
        changes['commentsSessionId'] ||
        changes['rightSidePanelTabs']) &&
      !hasRightSidePanel &&
      this.activeRightSidePanelTab !== null
    ) {
      // A tab that stays active would reopen by itself when the panel is
      // enabled again. The host is told in a microtask, because it must not
      // change the `activeRightSidePanelTab` binding during change detection.
      from(Promise.resolve())
        .pipe(takeUntil(this.destroyed))
        .subscribe(() => {
          // The panel may have been enabled again in the meantime.
          const stillHidden =
            !this.rightSidePanelEnabled ||
            (!this.commentsSessionId && this.rightSidePanelTabs.length === 0);
          if (stillHidden && this.activeRightSidePanelTab !== null) {
            this.activeRightSidePanelTabChange.emit(null);
          }
        });
    }
    if (changes['rightSidePanelTabs']) {
      this.updateRailTabs();
    }
    const closedLocalCommentsTab =
      this.commentsStore.mode === 'local' &&
      changes['activeRightSidePanelTab']?.previousValue === COMMENTS_TAB_ID &&
      this.activeRightSidePanelTab !== COMMENTS_TAB_ID;
    const threadsBeforeCommentsTabClose = closedLocalCommentsTab
      ? this.commentsPanel?.hasLoadedSnapshot()
        ? this.commentsPanel.currentThreads()
        : this.cachedStoredThreads
      : undefined;
    if (closedLocalCommentsTab) {
      // Another browser tab may have changed the local threads by now.
      this.resetCommentsSnapshotState();
    }
    if (changes['useTraceViewerV2'] || changes['disableMinimap']) {
      this.refreshMinimapAnnotationMarkers();
      this.syncMinimapSelectedIndicator();
    }
    if (
      changes['commentsSessionId'] ||
      changes['rightSidePanelEnabled'] ||
      // While the Comments tab is open, CommentsPanel reports the count,
      // which includes comments that it could not store.
      changes['activeRightSidePanelTab']?.previousValue === COMMENTS_TAB_ID
    ) {
      if (changes['commentsSessionId']) {
        this.canvasNoteLimitMessage = '';
        this.commentsSessionGeneration += 1;
        // Local uploads clear the session after replacing the canvas and may
        // not send another loading status to enable canvas edits.
        this.canvasShowsPreviousSession =
          Boolean(changes['commentsSessionId'].previousValue) &&
          Boolean(this.commentsSessionId);
        this.restoredAnnotationsSessionId = '';
        // Wait for the new session's dataset load to reach STREAMING_DATA or
        // IDLE before painting its annotations onto the canvas.
        this.datasetReadyForAnnotationRestore = false;
        this.awaitingLoadAfterDatasetReset = false;
        this.selectedRegionAnchor = null;
        this.resetTraceUndoState();
        this.commentDraftStore.clear();
      }
      if (
        changes['commentsSessionId'] ||
        !this.rightSidePanelEnabled ||
        (changes['activeRightSidePanelTab']?.previousValue ===
          COMMENTS_TAB_ID &&
          this.activeRightSidePanelTab !== COMMENTS_TAB_ID)
      ) {
        this.composerFocusRequest = 0;
        this.locateOutcome = undefined;
        this.clearTemporaryHighlight('annotation');
        if (!this.rightSidePanelEnabled) {
          this.selectedRegionAnchor = null;
        }
        this.clearCommentAnchorOverride();
        this.commentAnchor = this.resolveSelectionCommentAnchor();
      }
      // Comments are only read from storage while the panel is enabled.
      const reloadedThreads = this.rightSidePanelEnabled
        ? this.loadThreadsFromStore(this.commentsSessionId)
        : [];
      // A remote store that failed or has not answered yet tells nothing about
      // the threads of the session, so what is shown of them stays.
      const keepsShownThreads =
        this.rightSidePanelEnabled &&
        !changes['commentsSessionId'] &&
        this.commentsSnapshotStatus !== 'ready';
      if (
        !keepsShownThreads &&
        threadsBeforeCommentsTabClose !== undefined &&
        this.rightSidePanelEnabled &&
        !threadsEqual(threadsBeforeCommentsTabClose, reloadedThreads)
      ) {
        this.traceUndoStack.clear();
      }
      if (!keepsShownThreads) {
        this.setOpenCommentCount(
          reloadedThreads.filter((c) => !c.resolved).length,
        );
      }
      if (
        (changes['rightSidePanelEnabled'] && !this.rightSidePanelEnabled) ||
        changes['commentsSessionId']
      ) {
        this.syncCanvasAnnotationLabels([]);
        // `changes['commentsSessionId']` already refreshed via resetTraceUndoState().
        if (!changes['commentsSessionId']) {
          this.refreshMinimapAnnotationMarkers();
        }
      } else if (
        changes['rightSidePanelEnabled'] &&
        this.rightSidePanelEnabled
      ) {
        const restored = this.restoreCanvasAnnotations();
        if (!restored && this.datasetReadyForAnnotationRestore) {
          this.syncCanvasAnnotationLabels();
        }
        if (!restored) {
          this.refreshMinimapAnnotationMarkers();
        }
      } else if (
        changes['activeRightSidePanelTab']?.previousValue === COMMENTS_TAB_ID &&
        this.activeRightSidePanelTab !== COMMENTS_TAB_ID &&
        this.rightSidePanelEnabled &&
        !keepsShownThreads
      ) {
        // Pass the threads explicitly because `commentsPanel` is still mounted
        // during `ngOnChanges` until Angular destroys the `@if` branch.
        if (this.datasetReadyForAnnotationRestore) {
          this.syncCanvasAnnotationLabels(reloadedThreads);
        }
        this.refreshMinimapAnnotationMarkers(reloadedThreads);
      }
    }
    if (changes['selectedEvent']) {
      this.syncMinimapSelectedIndicator();
      this.selectedJsonSnippet = '';
      const eventAnchor = toCommentAnchor(this.selectedEvent);
      if (!this.selectedEvent || eventAnchor) {
        this.selectedRegionAnchor = null;
      }
      const prevId = getSelectedEventId(changes['selectedEvent'].previousValue);
      const currId = getSelectedEventId(changes['selectedEvent'].currentValue);
      if (currId === undefined || currId !== prevId) {
        this.commentAnchorOverride = null;
        this.setActiveMiniGraphNode(undefined);
        ++this.miniGraphFocusRestoreSeq;
        this.expandedMiniGraphSides.clear();
      }
      this.lastMiniGraphSelectedEventId = currId;
      this.commentAnchor =
        this.commentAnchorOverride ??
        this.resolveSelectionCommentAnchor(eventAnchor);
      if (currId !== undefined && currId !== prevId) {
        this.isHloTextCollapsed = true;
        this.isStackTraceCollapsed = true;
      }
      if (!this.selectedEvent) {
        this.selectedEventIndex = -1;
        this.selectedEventPresentInTimeline = true;
        this.resolvedOperandNames = undefined;
        this.resolvedConsumerNames = undefined;
        this.lastSelectedEventIdentity = undefined;
        this.clearMiniGraphNavHistory();
      }
      this.selectedEventJson = this.buildSelectedEventJson();
      this.updateMiniGraph();
    }
    if (changes['selectedEvent'] || changes['customDrawerOpen']) {
      this.updateSplitSizes();
    }
  }

  /**
   * Builds the object rendered by the JSON tree view in the v2 details panel
   * from the selected event. The object is built as soon as an event is
   * selected, so the JSON tree renders immediately with the basic info from
   * WASM (pid, name, ts, dur, ph) and is then replaced by the backend event
   * details response as is once it is fetched, avoiding a jarring switch from
   * the flat property rows to the tree view. Data derived by the parent
   * component (e.g. the resolved stack trace, Operands and Consumers) is shown
   * in the right side instead.
   * Returns `undefined` only when there is no selected event.
   */
  private buildSelectedEventJson(): Record<string, unknown> | undefined {
    const event = this.selectedEvent;
    if (!event) {
      return undefined;
    }
    const selfTimeUs =
      !event.isCounter &&
      typeof event.selfTimeUs === 'number' &&
      Number.isFinite(event.selfTimeUs)
        ? event.selfTimeUs
        : undefined;
    if (event.rawEvent) {
      const json: Record<string, unknown> = {};
      let insertedSelfTime = false;
      for (const [key, val] of Object.entries(event.rawEvent)) {
        if ((key === 'ts' || key === 'dur') && typeof val === 'number') {
          const {value, unit} = splitTimeUs(val);
          json[`${key} (${unit})`] = value;
          if (key === 'dur' && selfTimeUs !== undefined) {
            const selfTime = splitTimeUs(selfTimeUs);
            json[`self_time (${selfTime.unit})`] = selfTime.value;
            insertedSelfTime = true;
          }
        } else {
          json[key] = val;
        }
      }
      if (
        (event.rawEvent['ph'] === 'b' || event.rawEvent['ph'] === 'e') &&
        event.rawEvent['dur'] == null &&
        typeof event.dur === 'number' &&
        Number.isFinite(event.dur)
      ) {
        const {value, unit} = splitTimeUs(event.dur);
        json[`dur (${unit})`] = value;
      }
      if (selfTimeUs !== undefined && !insertedSelfTime) {
        const selfTime = splitTimeUs(selfTimeUs);
        json[`self_time (${selfTime.unit})`] = selfTime.value;
      }
      return json;
    }
    // Uses the field names and order of the backend response. Fields that are
    // not known yet (e.g. `tid`) are omitted.
    const fields: Array<[string, unknown]> = [
      ['pid', event.pid],
      ['tid', event.tid],
      ['name', event.name],
    ];
    if (typeof event.ts === 'number') {
      const {value, unit} = splitTimeUs(event.ts);
      fields.push([`ts (${unit})`, value]);
    } else if (event.ts !== undefined) {
      fields.push(['ts', event.ts]);
    }
    if (typeof event.dur === 'number' && !event.isCounter) {
      const {value, unit} = splitTimeUs(event.dur);
      fields.push([`dur (${unit})`, value]);
    } else if (event.dur !== undefined && !event.isCounter) {
      fields.push(['dur', event.dur]);
    }
    if (selfTimeUs !== undefined) {
      const {value, unit} = splitTimeUs(selfTimeUs);
      fields.push([`self_time (${unit})`, value]);
    }
    if (event.counterValueFormatted !== undefined) {
      const match = event.counterValueFormatted.match(
        /^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$/,
      );
      const parsedNum = match ? Number(match[1]) : Number.NaN;
      if (match && Number.isFinite(parsedNum)) {
        const unit = match[2];
        if (unit) {
          fields.push([`value (${unit})`, parsedNum]);
        } else {
          const numericValue =
            typeof event.counterValue === 'number' &&
            Number.isFinite(event.counterValue)
              ? event.counterValue
              : parsedNum;
          fields.push(['value', numericValue]);
        }
      } else {
        fields.push(['value', event.counterValueFormatted]);
      }
    } else if (
      typeof event.counterValue === 'number' &&
      Number.isFinite(event.counterValue)
    ) {
      fields.push(['value', event.counterValue]);
    }
    fields.push(['ph', event.ph]);

    const json: Record<string, unknown> = {};
    for (const [key, value] of fields) {
      if (value !== undefined) {
        json[key] = value;
      }
    }
    if (event.args) {
      json['args'] = formatHloArgsForJsonTree(event.args);
    }
    return json;
  }

  private readonly keyDownEventListener = (event: KeyboardEvent) => {
    if (this.useTraceViewerV2) {
      this.handleV2KeyDown(event);
    } else {
      this.handleV1KeyDown(event);
    }
  };

  // WASM defers keyboard input while the tour is open. Let users try the
  // history shortcuts on the card that teaches them.
  private handleTourViewHistoryShortcut(event: KeyboardEvent): void {
    const direction = getViewHistoryShortcut(event);
    if (
      !direction ||
      this.featureOnboardingTour?.currentStep?.id !== VIEW_HISTORY_STEP_ID ||
      event.defaultPrevented ||
      event.isComposing ||
      hasNonEmptyDomSelection() ||
      this.isContainerHidden() ||
      hasOpenOverlayDialog(this.el.nativeElement, /* includeMenus= */ true)
    ) {
      return;
    }
    event.preventDefault();
    if (event.repeat) return;
    if (direction === 'back') {
      this.goToPreviousView();
    } else {
      this.goToNextView();
    }
  }

  private handleV2KeyDown(event: KeyboardEvent): void {
    if (isEditableKeyboardEventTarget(event)) return;
    const isSettingsShortcut =
      event.key === ';' && !event.ctrlKey && !event.metaKey && !event.altKey;
    if (this.showFeatureOnboarding) {
      if (isSettingsShortcut && !this.hasOpenModalDialog()) {
        this.toggleSettings.emit();
        event.preventDefault();
      } else {
        this.handleTourViewHistoryShortcut(event);
      }
      return;
    }

    const undoRedoAction = getUndoRedoShortcut(event, this.isMacPlatform);
    if (
      undoRedoAction &&
      !event.defaultPrevented &&
      !event.isComposing &&
      !this.showLoadingOverlay &&
      this.traceViewerV2LoadingStatus !== TraceViewerV2LoadingStatus.ERROR &&
      !this.hasOpenModalDialog() &&
      !this.isContainerHidden()
    ) {
      if (!event.repeat) {
        this.applyTraceUndoRedo(undoRedoAction === 'redo');
      }
      event.preventDefault();
      return;
    }

    // The browser's own find cannot see what is drawn on the canvas, so its
    // shortcut goes to the search box when focus is on the timeline. Text
    // panels, open dialogs, and active DOM selections keep browser find.
    const isFind =
      !event.defaultPrevented &&
      this.traceViewerV2LoadingStatus !== TraceViewerV2LoadingStatus.ERROR &&
      isFindInPageShortcut(event, this.isMacPlatform) &&
      !this.hasOpenModalDialog() &&
      !hasNonEmptyDomSelection() &&
      !this.isFocusInFindableTextPanel();
    if (event.key === '/') {
      this.searchBox?.nativeElement?.focus();
      this.searchBox?.nativeElement?.select();
      event.preventDefault();
    } else if (isFind) {
      if (this.focusSearchBox()) {
        event.preventDefault();
      }
    } else if (event.key === '?') {
      this.openHelpDialog();
      event.preventDefault();
    } else if (
      event.key === ' ' &&
      this.enableTimelinePlayer &&
      this.timelinePlayer
    ) {
      this.timelinePlayer.togglePlay();
      event.preventDefault();
    } else if (event.key === ' ') {
      if (this.startSpacePan(event)) {
        // Keep the page from scrolling, also when the key repeats.
        event.preventDefault();
      }
    } else if (isSettingsShortcut) {
      this.toggleSettings.emit();
      event.preventDefault();
    }
  }

  // The mode to return to when Space, which pans while it is held, is released.
  private modeBeforeSpacePan?: MouseMode;

  /**
   * Switches to pan mode until Space is released. Returns whether Space pans,
   * i.e. whether it is not meant for the control or dialog that has the focus.
   */
  private startSpacePan(event: KeyboardEvent): boolean {
    if (this.modeBeforeSpacePan !== undefined) return true;
    // `event.defaultPrevented` is not checked: the canvas captures the keyboard
    // while a mouse button is held on it.
    if (
      event.repeat ||
      event.isComposing ||
      event.ctrlKey ||
      event.metaKey ||
      event.altKey ||
      event.shiftKey ||
      this.isContainerHidden() ||
      hasOpenOverlayDialog(this.el.nativeElement, /* includeMenus= */ true) ||
      this.isFocusInFindableTextPanel() ||
      this.isSpaceForFocusedControl(event)
    ) {
      return false;
    }
    this.modeBeforeSpacePan = this.currentMouseMode;
    this.setTemporaryMouseMode(MouseMode.PAN);
    return true;
  }

  private endSpacePan(): void {
    const mode = this.modeBeforeSpacePan;
    if (mode === undefined) return;
    this.modeBeforeSpacePan = undefined;
    this.setTemporaryMouseMode(mode);
  }

  // Unlike `setMouseMode()`, neither saves the mode nor moves the focus.
  private setTemporaryMouseMode(mode: MouseMode): void {
    this.currentMouseMode = mode;
    this.traceViewerModule?.application.instance().setMouseMode(mode);
    this.cdRef.markForCheck();
  }

  private isSpaceForFocusedControl(event: KeyboardEvent): boolean {
    const target = event.composedPath()[0] ?? event.target;
    if (!(target instanceof Element)) return false;
    const control = target.closest(
      'a[href], button, select, summary, [role="button"], [role="checkbox"], ' +
        '[role="combobox"], [role="link"], [role="menuitem"], ' +
        '[role="option"], [role="radio"], [role="slider"], ' +
        '[role="switch"], [role="tab"]',
    );
    // Setting a mouse mode focuses its button, on which Space does nothing.
    return (
      control !== null && !control.matches('.mode-btn[aria-checked="true"]')
    );
  }

  private readonly spacePanKeyUpListener = (event: KeyboardEvent) => {
    // On macOS, `key` is a non-breaking space while Option is held.
    if (
      this.modeBeforeSpacePan === undefined ||
      (event.key !== ' ' && event.code !== 'Space')
    ) {
      return;
    }
    // Some browsers click a focused button on keyup.
    event.preventDefault();
    this.endSpacePan();
  };

  // The release is not reported to a window that lost the focus.
  private readonly spacePanBlurListener = () => {
    this.endSpacePan();
  };

  private handleV1KeyDown(event: KeyboardEvent): void {
    // Disable hotkey listening when typing in the input box
    const el = event.target as HTMLInputElement;
    if (el.type === 'text') return;
    switch (event.key) {
      case 'a':
      case 'd':
      case 's':
      case 'w':
        this.tvIframe?.nativeElement?.contentWindow?.focus();
        break;
      case '1':
        this.setMouseMode(MouseMode.SELECT);
        break;
      case '2':
        this.setMouseMode(MouseMode.PAN);
        break;
      case '3':
        this.setMouseMode(MouseMode.ZOOM);
        break;
      case '4':
        this.setMouseMode(MouseMode.TIMING);
        break;
      default:
        break;
    }
  }
  @ViewChild(TimelinePlayer) timelinePlayer?: TimelinePlayer;
  @ViewChild(CommentsPanel) commentsPanel?: CommentsPanel;
  @ViewChild(FeatureOnboardingTour)
  featureOnboardingTour?: FeatureOnboardingTour;

  onPlay() {
    if (!this.traceViewerModule || !this.timelinePlayer) return;
    this.traceViewerModule.SetPlaybackState?.(
      true,
      this.timelinePlayer.currentTime(),
      this.timelinePlayer.playbackRate(),
    );
  }

  onPause() {
    if (!this.traceViewerModule || !this.timelinePlayer) return;
    this.traceViewerModule.SetPlaybackState?.(
      false,
      this.timelinePlayer.currentTime(),
      this.timelinePlayer.playbackRate(),
    );
  }

  onSeek(time: number) {
    if (!this.traceViewerModule || !this.timelinePlayer) return;
    this.traceViewerModule.SetPlaybackState?.(
      this.timelinePlayer.isPlaying(),
      time,
      this.timelinePlayer.playbackRate(),
    );
  }

  onSpeedChange(speed: number) {
    if (!this.traceViewerModule || !this.timelinePlayer) return;
    this.traceViewerModule.SetPlaybackState?.(
      this.timelinePlayer.isPlaying(),
      this.timelinePlayer.currentTime(),
      speed,
    );
  }

  private isMouseUpListenerAttached = false;

  private syncMouseUpListener(): void {
    if (this.useTraceViewerV2) {
      if (this.isMouseUpListenerAttached) {
        window.removeEventListener('mouseup', this.mouseUpEventListener);
        this.isMouseUpListenerAttached = false;
      }
    } else if (!this.isMouseUpListenerAttached) {
      window.addEventListener('mouseup', this.mouseUpEventListener);
      this.isMouseUpListenerAttached = true;
    }
  }

  private readonly mouseUpEventListener = (event: Event) => {
    const tfViewer =
      this.tvIframe?.nativeElement?.contentDocument?.querySelector(
        'tf-trace-viewer',
      ) as TfTraceViewer | null;
    const trackView: TrackView | null | undefined =
      tfViewer?._traceViewer?.trackView;
    try {
      trackView?.onEndPanScan_(event);
      trackView?.onEndSelection_(event);
      trackView?.onEndZoom_(event);
    } catch (e) {}
  };

  private readonly loadingStatusUpdateEventListener = (event: Event) => {
    if (!isLoadingStatusUpdateEvent(event)) {
      return;
    }

    this.updateLoadingStatus(event.detail);
    const showedPreviousSession = this.canvasShowsPreviousSession;
    let restoredAnnotations = false;
    if (event.detail.status === TraceViewerV2LoadingStatus.IDLE) {
      this.canvasShowsPreviousSession = false;
      const app = this.traceViewerModule?.application?.instance?.();
      this.hasReachedIdle =
        typeof app?.getDataTimeRange !== 'function' ||
        app.getDataTimeRange() !== undefined;
      const hasLoadedDataset =
        app != null &&
        (typeof app.getDataTimeRange !== 'function' ||
          app.getDataTimeRange() !== undefined);
      this.hasReachedIdle =
        this.hasReachedIdle && !this.awaitingLoadAfterDatasetReset;
      if (hasLoadedDataset && !this.awaitingLoadAfterDatasetReset) {
        this.datasetReadyForAnnotationRestore = true;
        this.syncCanvasUndoRedoMode();
        restoredAnnotations = this.restoreCanvasAnnotations();
      } else {
        this.datasetReadyForAnnotationRestore = false;
        this.restoredAnnotationsSessionId = '';
      }
      this.maybeTriggerFeatureOnboarding();
    } else if (
      event.detail.status === TraceViewerV2LoadingStatus.STREAMING_DATA
    ) {
      // Restore as soon as the first frame becomes interactive so edits made
      // during progressive streaming cannot wipe saved unnoted annotations.
      this.canvasShowsPreviousSession = false;
      this.awaitingLoadAfterDatasetReset = false;
      this.datasetReadyForAnnotationRestore = true;
      this.syncCanvasUndoRedoMode();
      restoredAnnotations = this.restoreCanvasAnnotations();
    } else {
      if (this.showFeatureOnboarding) {
        this.hasTriggeredFeatureOnboarding = false;
      }
      if (
        event.detail.status === TraceViewerV2LoadingStatus.LOADING_DATA ||
        event.detail.status === TraceViewerV2LoadingStatus.PROCESSING_DATA
      ) {
        this.awaitingLoadAfterDatasetReset = false;
      }
      this.hasReachedIdle = false;
      this.datasetReadyForAnnotationRestore = false;
      this.restoredAnnotationsSessionId = '';
      this.showFeatureOnboarding = false;
      this.isReplayOnboarding = false;
      this.cancelCanvasLabelEdit();
      this.resumeTourAfterSettings = false;
      this.pendingReplayResumeSteps = null;
    }
    if (
      showedPreviousSession &&
      !this.canvasShowsPreviousSession &&
      !restoredAnnotations
    ) {
      this.refreshMinimapAnnotationMarkers();
    }
    this.cdRef.markForCheck();
  };

  private readonly mouseModeChangedEventListener = (e: Event) => {
    if (isMouseModeChangedEvent(e)) {
      this.setMouseMode(e.detail.mouseMode);
    }
  };

  private awaitingLoadAfterDatasetReset = false;
  private hasSelectedEvents = false;

  private syncDarkThemeFromStorage(): void {
    try {
      const saved = window.localStorage?.getItem('trace_viewer_palette') ?? '';
      if (saved === 'Custom') return;
      this.applyCanvasTheme(saved, undefined);
    } catch {
      // Ignore storage access failures.
    }
  }

  private applyCanvasTheme(
    paletteName: string,
    background: string | undefined,
  ): void {
    const isDark = background
      ? isDarkThemeBackground(background)
      : DARK_CANVAS_PALETTES.has(paletteName);
    if (this.isDarkTheme !== isDark) {
      this.ngZone.run(() => {
        this.isDarkTheme = isDark;
        this.cdRef.markForCheck();
      });
    }
  }

  private readonly minimapThemeEventListener = (e: Event) => {
    if (!(e instanceof CustomEvent)) return;
    const detail = e.detail;
    if (
      typeof detail !== 'object' ||
      detail === null ||
      Array.isArray(detail)
    ) {
      return;
    }
    const theme = (detail as Record<string, unknown>)['theme'];
    if (typeof theme !== 'object' || theme === null || Array.isArray(theme)) {
      return;
    }
    const themeObj = theme as Record<string, unknown>;
    const paletteName =
      typeof themeObj['paletteName'] === 'string'
        ? themeObj['paletteName']
        : '';
    const background =
      typeof themeObj['background'] === 'string'
        ? themeObj['background']
        : undefined;
    if (paletteName || background) {
      this.applyCanvasTheme(paletteName, background);
    }
  };

  private readonly datasetResetEventListener = () => {
    this.cancelCanvasLabelEdit();
    this.resetTraceUndoState();
    this.hoveredMiniGraphNode = undefined;
    this.focusedMiniGraphNode = undefined;
    this.resetTemporaryHighlight();
    this.locateOutcome = undefined;
    this.selectedEventIndex = -1;
    this.selectedEventPresentInTimeline = false;
    this.resolvedOperandNames = new Set();
    this.resolvedConsumerNames = new Set();
    this.hasSelectedEvent = false;
    this.selectedRegionAnchor = null;
    this.commentAnchorOverride = null;
    this.commentAnchor = null;
    this.selectedJsonSnippet = '';
    this.setActiveMiniGraphNode(undefined);
    this.pendingMiniGraphFocusTargetName = undefined;
    this.lastMiniGraphSelectedEventId = undefined;
    ++this.miniGraphFocusRestoreSeq;
    this.expandedMiniGraphSides.clear();
    this.lastSelectedEventIdentity = undefined;
    this.clearMiniGraphNavHistory();
    this.hoveredEvent = null;
    this.minimapSelectedIndicator = undefined;
    this.updateMiniGraph();
    this.eventSelected.emit(null);
    if (this.hasSelectedEvents) {
      this.hasSelectedEvents = false;
      this.eventsSelected.emit(null);
    }
    this.restoredAnnotationsSessionId = '';
    this.datasetReadyForAnnotationRestore = false;
    this.awaitingLoadAfterDatasetReset = true;
    this.cdRef.markForCheck();
  };

  private readonly viewHistoryChangedEventListener = (e: Event) => {
    if (isViewHistoryChangedEvent(e)) {
      this.canGoToPreviousView = e.detail.canGoBack;
      this.canGoToNextView = e.detail.canGoForward;
      this.cdRef.markForCheck();
    }
  };

  private recordCanvasOverlaySync(
    before: CanvasMirror,
    after: CanvasMirror,
    syncAnnotations: (
      beforeThreads: readonly CommentThread[] | undefined,
    ) => CanvasSyncResult,
  ): void {
    if (!this.isAnnotationsStorageActive) {
      this.traceUndoStack.record(
        {...before, threads: []},
        {...after, threads: []},
      );
      this.refreshMinimapAnnotationMarkers([]);
      this.cdRef.markForCheck();
      return;
    }
    if (this.restoredAnnotationsSessionId !== this.commentsSessionId) {
      this.refreshMinimapAnnotationMarkers();
      this.cdRef.markForCheck();
      return;
    }
    if (this.commentsStore.mode !== 'local') {
      // A store that is not the browser's own storage is only written by the
      // Annotations panel and the canvas note editor, so these overlays are
      // kept on the canvas alone.
      this.traceUndoStack.record(
        {...before, threads: []},
        {...after, threads: []},
      );
      this.refreshMinimapAnnotationMarkers();
      this.cdRef.markForCheck();
      return;
    }
    const result = syncAnnotations(this.currentLocalThreadsForWrite());
    this.clearUndoHistoryIfOutdated(result.previous);
    this.traceUndoStack.record(
      {...before, threads: result.previous},
      {...after, threads: result.threads},
    );
    if (!result.saved) {
      this.refreshMinimapAnnotationMarkers(
        result.threads,
        /* persisted= */ false,
      );
      this.cdRef.markForCheck();
      return;
    }
    this.applySavedAnnotationThreads(result.threads);
  }

  private currentLocalThreadsForWrite(): readonly CommentThread[] | undefined {
    if (this.commentsStore instanceof LocalStorageCommentsStore) {
      return this.commentsStore.currentThreads(this.commentsSessionId);
    }
    return this.commentsPanel?.currentThreads() ?? this.cachedStoredThreads;
  }
  private cancelCanvasLabelEditIfAnchorInactive(): void {
    if (
      this.canvasLabelEditor &&
      !this.isCanvasAnchorActiveFn(this.canvasLabelEditor.anchor)
    ) {
      this.cancelCanvasLabelEdit();
    }
  }

  private readonly selectedTimeRangesChangedEventListener = (e: Event) => {
    if (
      this.suppressCanvasSyncEvent ||
      !this.useTraceViewerV2 ||
      this.canvasShowsPreviousSession ||
      !isSelectedTimeRangesChangedEvent(e)
    ) {
      return;
    }
    const beforeRanges = this.currentCanvasRanges;
    const beforeBookmarks = this.currentCanvasBookmarks;
    const nextRanges = e.detail.ranges.map(normalizeCanvasTimeRange);
    this.currentCanvasRanges = nextRanges;
    this.cancelCanvasLabelEditIfAnchorInactive();

    this.recordCanvasOverlaySync(
      {ranges: beforeRanges, bookmarks: beforeBookmarks},
      {ranges: nextRanges, bookmarks: beforeBookmarks},
      (beforeThreads) =>
        syncCanvasTimeRangesWithResult(
          this.commentsSessionId,
          e.detail.ranges,
          {
            resizedRange: e.detail.resizedRange,
            beforeThreads,
            previousRanges: beforeRanges,
            persist: this.persistLocalThreadsFn,
          },
        ),
    );
  };

  private readonly bookmarksChangedEventListener = (e: Event) => {
    if (
      this.suppressCanvasSyncEvent ||
      !this.useTraceViewerV2 ||
      this.canvasShowsPreviousSession ||
      !isBookmarksChangedEvent(e)
    ) {
      return;
    }
    const beforeRanges = this.currentCanvasRanges;
    const beforeBookmarks = this.currentCanvasBookmarks;
    const nextBookmarks = normalizeUndoBookmarks(
      e.detail.bookmarks.map((b) => b.timeUs),
    );
    this.currentCanvasBookmarks = nextBookmarks;
    this.cancelCanvasLabelEditIfAnchorInactive();

    this.recordCanvasOverlaySync(
      {ranges: beforeRanges, bookmarks: beforeBookmarks},
      {ranges: beforeRanges, bookmarks: nextBookmarks},
      (beforeThreads) =>
        syncCanvasBookmarksWithResult(
          this.commentsSessionId,
          e.detail.bookmarks,
          {
            beforeThreads,
            previousBookmarks: beforeBookmarks.map((timeUs) => ({timeUs})),
            persist: this.persistLocalThreadsFn,
          },
        ),
    );
  };

  private readonly editAnnotationLabelEventListener = (e: Event) => {
    if (
      !this.useTraceViewerV2 ||
      !this.canSyncAnnotationsWithCanvas ||
      !this.canEditCanvasAnnotationLabels ||
      !isEditAnnotationLabelEvent(e)
    ) {
      return;
    }
    if (this.canvasLabelEditor) {
      this.commitCanvasLabelEdit();
      if (this.canvasLabelEditor) return;
    }
    if (this.canvasNoteLimitReached()) {
      this.canvasNoteLimitMessage = this.unsavedCanvasNote
        ? 'Unsaved note limit reached. Retry or discard a note before editing. Export a copy first if needed.'
        : 'Pending note limit reached. Wait for saves or return to a session with unsaved notes to retry, export or discard them.';
      this.cdRef.markForCheck();
      return;
    }
    this.canvasNoteLimitMessage = '';
    const d = e.detail;
    const anchor: TimeRangeAnnotationAnchor | BookmarkAnnotationAnchor =
      d.kind === 'time_range'
        ? {kind: 'time_range', ...normalizeCanvasTimeRange(d)}
        : {kind: 'bookmark', timeUs: d.timeUs};
    const containerEl = this.el.nativeElement.querySelector(
      '.canvas-container',
    ) as HTMLElement | null;
    const canvasEl = containerEl?.querySelector('canvas') as HTMLElement | null;
    const offsetLeft = canvasEl?.offsetLeft ?? 0;
    const offsetTop = canvasEl?.offsetTop ?? 0;
    const maxLeft = Math.max(8, (containerEl?.clientWidth ?? 640) - 240);
    const leftPx = Math.max(
      8,
      Math.min(maxLeft, offsetLeft + (d.screenX ?? 24)),
    );
    const topPx = Math.max(4, offsetTop + (d.screenY ?? 24) - 4);
    this.clearCanvasLabelEditorFocusTimer();
    const pending = this.pendingCanvasNote(this.commentsSessionId, anchor);
    const hasConflict = pending?.editor.hasConflict === true;
    this.canvasLabelEditor = {
      anchor,
      leftPx: Math.round(leftPx),
      topPx: Math.round(topPx),
      text: pending?.editor.text ?? d.label ?? '',
      shownThread: pending
        ? pending.editor.shownThread
        : findCanvasNoteThread(this.getCurrentAnnotationThreads(), anchor),
      ...(hasConflict
        ? {
            saveFailed: true,
            saveError: pending.editor.saveError,
            hasConflict: true,
          }
        : {}),
    };
    this.cdRef.markForCheck();
    this.canvasLabelEditorFocusTimer = setTimeout(() => {
      this.canvasLabelEditorFocusTimer = null;
      const inputEl = this.el.nativeElement.querySelector(
        '.canvas-label-editor-input',
      ) as HTMLTextAreaElement | null;
      inputEl?.focus();
      inputEl?.select();
    });
  };

  private readonly fullscreenChangeEventListener = () => {
    this.isFullscreen = !!document.fullscreenElement;
    this.commitCanvasLabelEdit();
  };

  private readonly eventHoveredEventListener = (e: Event) => {
    if (
      e instanceof CustomEvent &&
      e.detail &&
      e.detail.eventIndex !== undefined
    ) {
      this.applyHoveredEventDetail(e.detail as SelectedEvent);
    }
  };

  private applyHoveredEventDetail(detail: SelectedEvent) {
    if (detail.eventIndex === -1) {
      this.hoveredEvent = null;
      this.cdRef.markForCheck();
      return;
    }
    this.hoveredEvent = detail;
    this.hoveredEventMouseX = Number(detail['mouse_x']) || 0;
    this.hoveredEventMouseY = Number(detail['mouse_y']) || 0;
    this.cdRef.markForCheck();
  }

  private readonly eventSelectedEventListener = (e: Event) => {
    if (!isEntrySelectedEvent(e)) {
      return;
    }
    if (this.locateOutcome !== undefined) {
      this.locateOutcome = undefined;
      this.cdRef.markForCheck();
    }
    this.selectedRegionAnchor = null;
    if (this.commentAnchor?.annotation?.kind === 'region') {
      this.commentAnchor = null;
      this.cdRef.markForCheck();
    }
    this.selectedEventIndex = e.detail.eventIndex;
    this.selectedEventPresentInTimeline = e.detail.eventIndex !== -1;
    this.resolvedOperandNames = undefined;
    this.resolvedConsumerNames = undefined;
    this.updateSearchResultCountText();
    const isCounterSelection = e.detail.isCounter === true;
    const isValidSelection = e.detail.eventIndex !== -1 || isCounterSelection;
    const hadSelectedEvent = this.hasSelectedEvent;
    const nextIdentity = toMiniGraphEventIdentity(e.detail);
    this.hasSelectedEvent = e.detail.eventIndex !== -1;
    if (this.miniGraphHopInFlight) {
      if (e.detail.eventIndex === -1 || isCounterSelection) {
        this.clearMiniGraphNavHistory();
      }
    } else if (
      !hadSelectedEvent ||
      !nextIdentity ||
      !sameMiniGraphEventIdentity(nextIdentity, this.lastSelectedEventIdentity)
    ) {
      this.clearMiniGraphNavHistory();
    }
    this.lastSelectedEventIdentity = nextIdentity;
    if (!isValidSelection) {
      this.eventSelected.emit(null);
    } else {
      this.eventSelected.emit(e.detail);
    }
  };

  private readonly selectedEventDependenciesEventListener = (e: Event) => {
    if (!isSelectedEventDependenciesEvent(e)) {
      return;
    }
    if (e.detail.eventIndex === -1) {
      this.selectedEventIndex = -1;
      this.selectedEventPresentInTimeline = false;
      this.resolvedOperandNames = new Set();
      this.resolvedConsumerNames = new Set();
    } else {
      this.selectedEventIndex = e.detail.eventIndex;
      this.selectedEventPresentInTimeline = true;
      this.resolvedOperandNames = new Set(e.detail.operandNames);
      this.resolvedConsumerNames = new Set(e.detail.consumerNames);
    }
    this.updateMiniGraph();
    this.cdRef.markForCheck();
  };

  private readonly eventsSelectedEventListener = (e: Event) => {
    if (isEventsSelectedEvent(e)) {
      this.locateOutcome = undefined;
      const boxSelection = parseSelectModeBoxSelection(
        e.detail.events_selected_data,
        e.detail,
      );
      if (boxSelection.isBoxSelection) {
        this.hasSelectedEvent = boxSelection.hasEvents;
        this.lastSelectedEventIdentity = undefined;
        this.clearMiniGraphNavHistory();
      }
      if (this.rightSidePanelEnabled && this.commentsSessionId) {
        this.selectedRegionAnchor = boxSelection.anchor;
        if (this.selectedRegionAnchor) {
          this.commentAnchor = {
            label: formatAnnotationLabel(this.selectedRegionAnchor),
            annotation: this.selectedRegionAnchor,
          };
        } else if (this.commentAnchor?.annotation?.kind === 'region') {
          this.commentAnchor = toCommentAnchor(this.selectedEvent);
        }
      }
      this.hasSelectedEvents = true;
      this.eventsSelected.emit(e.detail);
      this.cdRef.markForCheck();
    } else if (
      e instanceof CustomEvent &&
      e.detail &&
      typeof e.detail === 'object' &&
      !Array.isArray(e.detail) &&
      Object.keys(e.detail as Record<string, unknown>).length === 0
    ) {
      // WASM emits an empty `{}` detail when a box selection is cleared (including
      // dragging an empty selection box while a single event was selected).
      this.locateOutcome = undefined;
      this.selectedRegionAnchor = null;
      this.hasSelectedEvent = false;
      this.hasSelectedEvents = false;
      this.lastSelectedEventIdentity = undefined;
      this.clearMiniGraphNavHistory();
      this.commentAnchor = null;
      this.eventsSelected.emit(null);
      this.cdRef.markForCheck();
    } else {
      console.warn(
        'TraceViewerContainer: Received event but failed type guard',
        e,
      );
    }
  };

  private readonly searchEventsEventListener = (e: Event) => {
    if (!isSearchEventsEvent(e)) {
      return;
    }
    this.searchEvents.emit(e.detail);
  };

  /**
   * Updates the split pane sizes.
   *
   * Sets the height percentages for the timeline and detail views based on
   * whether an event is currently selected.
   *
   * @param drawerSizePercent The new size of the drawer in percent. If
   *     provided, updates the `drawerSizePercent` property. This is undefined
   *     when called from ngOnChanges (i.e. when selectedEvent changes).
   */
  private updateSplitSizes(drawerSizePercent?: number) {
    if (drawerSizePercent !== undefined) {
      this.drawerSizePercent = Math.max(
        drawerSizePercent,
        this.minDrawerSizePercent,
      );
    } else if (this.drawerSizePercent < this.minDrawerSizePercent) {
      this.drawerSizePercent = DEFAULT_DRAWER_SIZE_PERCENT;
    }

    // If an event is selected or a custom drawer is open, the timeline height
    // is reduced to accommodate the detail view (drawer). Otherwise, the
    // timeline takes the full height.
    const isOpen = this.isDrawerVisible;
    this.timelineHeightPercent = isOpen ? 100 - this.drawerSizePercent : 100;
    this.detailHeightPercent = isOpen ? this.drawerSizePercent : 0;
  }

  /**
   * Updates the current loading status and optional status or error message,
   * toggling tutorial rotation while the blocking `.loading-overlay` is shown.
   */
  private updateLoadingStatus({
    status,
    message,
  }: LoadingStatusUpdateEventDetail) {
    const nextLoadingMessage =
      status === TraceViewerV2LoadingStatus.STREAMING_DATA
        ? message
        : undefined;
    const nextErrorMessage =
      status === TraceViewerV2LoadingStatus.ERROR ? message : undefined;
    if (
      this.traceViewerV2LoadingStatus === status &&
      this.traceViewerV2LoadingMessage === nextLoadingMessage &&
      this.traceViewerV2ErrorMessage === nextErrorMessage
    ) {
      return;
    }
    this.traceViewerV2LoadingStatus = status;
    this.traceViewerV2LoadingMessage = nextLoadingMessage;
    this.traceViewerV2ErrorMessage = nextErrorMessage;

    if (this.showLoadingOverlay) {
      this.startTutorialRotation();
    } else {
      this.stopTutorialRotation();
    }
  }

  onReload(): void {
    window.location.reload();
  }

  /**
   * Starts the tutorial rotation while the initial loading overlay is shown.
   */
  private startTutorialRotation() {
    if (this.tutorialSubscription) return;

    this.tutorialSubscription = interval(TUTORIAL_ROTATION_INTERVAL_MS)
      .pipe(takeUntil(this.destroyed))
      .subscribe(() => {
        this.currentTutorialIndex =
          (this.currentTutorialIndex + 1) % this.tutorials.length;
        this.cdRef.markForCheck();
      });
  }

  /** Stops the tutorial rotation and clears the active subscription. */
  private stopTutorialRotation() {
    if (this.tutorialSubscription) {
      this.tutorialSubscription.unsubscribe();
      this.tutorialSubscription = undefined;
    }
  }

  onSearchEvent(query: string): void {
    this.searchQuery = query;
    this.search$.next(query);
  }

  clearSearch(event?: Event): void {
    event?.stopPropagation();
    this.searchQuery = '';
    this.currentSearchQuery = '';
    this.searchResultCount = undefined;
    this.searchResultCountText = '';
    if (this.traceViewerModule) {
      this.traceViewerModule.application.instance().setSearchQuery('');
    }
    this.onSearchEvent('');
  }

  /** Returns whether the onboarding overlay is allowed to display. */
  protected get isFeatureOnboardingActive(): boolean {
    return this.enableFeatureOnboarding && !this.suppressFeatureOnboarding;
  }

  private pauseFeatureOnboarding(): void {
    if (this.showFeatureOnboarding) {
      this.hasTriggeredFeatureOnboarding = false;
    }
    this.showFeatureOnboarding = false;
    this.isReplayOnboarding = false;
  }

  private hasRemainingOnboardingSteps(): boolean {
    return Boolean(
      this.featureOnboardingTour && !this.featureOnboardingTour.isLast,
    );
  }

  replayFeatureOnboarding(): void {
    if (!this.isFeatureOnboardingActive) return;
    this.onboardingSteps = this.buildEnabledOnboardingSteps();
    if (this.onboardingSteps.length === 0) return;
    // Exit fullscreen first so sibling header targets (e.g. Settings button)
    // and modal dialogs remain reachable and visible above the tour.
    if (
      document.fullscreenElement &&
      typeof document.exitFullscreen === 'function'
    ) {
      void document.exitFullscreen().catch(() => {});
    }
    this.hasTriggeredFeatureOnboarding = true;
    this.resumeTourAfterSettings = false;
    this.pendingReplayResumeSteps = null;
    clearTimeout(this.tourButtonPulseTimer);
    this.isTourButtonPulsing = false;
    this.isReplayOnboarding = true;
    this.showFeatureOnboarding = true;
    this.cdRef.markForCheck();
  }

  onFeatureOnboardingClosed(shouldPulse = true): void {
    if (!shouldPulse && this.isReplayOnboarding) {
      const remaining =
        this.featureOnboardingTour?.remainingStepsAfterCurrent ?? [];
      this.pendingReplayResumeSteps = remaining.length > 0 ? remaining : null;
    } else {
      this.pendingReplayResumeSteps = null;
    }
    this.showFeatureOnboarding = false;
    this.isReplayOnboarding = false;
    clearTimeout(this.tourButtonPulseTimer);
    if (shouldPulse) {
      this.isTourButtonPulsing = true;
      this.tourButtonPulseTimer = setTimeout(() => {
        this.isTourButtonPulsing = false;
        this.cdRef.markForCheck();
      }, TOUR_BUTTON_PULSE_MS);
    } else {
      this.isTourButtonPulsing = false;
    }
    this.cdRef.markForCheck();
  }

  onFeatureOnboardingAction(step: FeatureOnboardingStep): void {
    this.resumeTourAfterSettings = this.hasRemainingOnboardingSteps();
    this.onboardingAction.emit(step.id);
  }

  /**
   * Resumes remaining onboarding steps when Settings closes after being opened
   * mid-tour (via a step action button, Settings button, or `;`), including
   * replayed tours whose steps were already marked seen.
   */
  onSettingsDialogClosed(): void {
    this.syncDarkThemeFromStorage();
    const shouldResume = this.resumeTourAfterSettings;
    this.resumeTourAfterSettings = false;
    // Re-arm when resuming mid-tour (including replayed tours); otherwise still
    // invoke `maybeTriggerFeatureOnboarding()` in case Settings was open when
    // IDLE arrived.
    if (shouldResume) {
      this.hasTriggeredFeatureOnboarding = false;
    }
    this.maybeTriggerFeatureOnboarding();
    if (this.showFeatureOnboarding) {
      this.cdRef.markForCheck();
    }
  }

  /**
   * Dismisses an active onboarding tour immediately (marking the current step
   * seen) before opening Settings, and returns the active step id if one was
   * visible. Resume any remaining steps when Settings closes.
   */
  dismissFeatureOnboarding(): string | null {
    const hasRemainingSteps = this.hasRemainingOnboardingSteps();
    const activeStepId = this.dismissCurrentTourStep();
    if (activeStepId !== null && hasRemainingSteps) {
      this.resumeTourAfterSettings = true;
    }
    return activeStepId;
  }

  /**
   * Cancels replay after dismissal because opening the menu does not trigger
   * `onSettingsDialogClosed()`.
   */
  protected dismissFeatureOnboardingForMenu(): void {
    this.dismissCurrentTourStep();
    this.resumeTourAfterSettings = false;
    this.pendingReplayResumeSteps = null;
  }

  private dismissCurrentTourStep(): string | null {
    const activeStepId =
      this.featureOnboardingTour?.dismissCurrentStep() ?? null;
    if (this.showFeatureOnboarding) {
      this.showFeatureOnboarding = false;
      this.isReplayOnboarding = false;
      this.cancelCanvasLabelEdit();
      this.cdRef.markForCheck();
    }
    return activeStepId;
  }

  /**
   * Rebuilds onboarding steps after input changes. During an active or paused
   * replay, keeps only remaining steps plus any IDs in `newlyEligibleIds`.
   */
  private refreshOnboardingSteps(newlyEligibleIds: ReadonlySet<string>): void {
    const enabled = this.buildEnabledOnboardingSteps();
    // A replay resumed after Settings contains only its remaining steps.
    const refreshReplay = (remaining: readonly FeatureOnboardingStep[]) =>
      enabled.filter(
        ({id}) =>
          newlyEligibleIds.has(id) || remaining.some((step) => step.id === id),
      );
    if (this.pendingReplayResumeSteps) {
      this.pendingReplayResumeSteps = refreshReplay(
        this.pendingReplayResumeSteps,
      );
    }
    if (
      !this.showFeatureOnboarding ||
      !this.useTraceViewerV2 ||
      !this.isFeatureOnboardingActive
    ) {
      // Rebuild from live inputs once the tour starts (e.g. after switching
      // from v1 to v2 or populating `commentsSessionId`).
      this.onboardingSteps = [];
      return;
    }
    this.onboardingSteps = this.isReplayOnboarding
      ? refreshReplay(this.onboardingSteps)
      : enabled;
    const steps = this.isReplayOnboarding
      ? this.onboardingSteps
      : filterUnseenOnboardingSteps(this.onboardingSteps);
    if (steps.length === 0) {
      this.showFeatureOnboarding = false;
      this.isReplayOnboarding = false;
    }
  }

  private maybeTriggerFeatureOnboarding(): void {
    if (
      !this.hasReachedIdle ||
      this.traceViewerV2LoadingStatus !== TraceViewerV2LoadingStatus.IDLE ||
      !this.useTraceViewerV2 ||
      !this.isFeatureOnboardingActive ||
      this.hasTriggeredFeatureOnboarding ||
      hasOpenOverlayDialog(this.el.nativeElement, /* includeMenus= */ true)
    ) {
      return;
    }
    this.hasTriggeredFeatureOnboarding = true;
    const replaySteps = this.pendingReplayResumeSteps;
    this.pendingReplayResumeSteps = null;
    if (replaySteps && replaySteps.length > 0) {
      this.onboardingSteps = replaySteps;
      this.isReplayOnboarding = true;
      this.showFeatureOnboarding = true;
      return;
    }
    if (this.onboardingSteps.length === 0) {
      this.onboardingSteps = this.buildEnabledOnboardingSteps();
    }
    if (filterUnseenOnboardingSteps(this.onboardingSteps).length > 0) {
      this.showFeatureOnboarding = true;
    }
  }

  /**
   * Builds the ordered onboarding steps for features that are active in this
   * session. Steps are registered by each feature's default-on launch CL.
   */
  protected buildEnabledOnboardingSteps(): FeatureOnboardingStep[] {
    const steps: FeatureOnboardingStep[] = [];
    if (this.enableMinimap && !this.disableMinimap && !this.projectedMinimap) {
      steps.push({
        id: 'minimap',
        eyebrow: 'Overview Minimap',
        isNew: true,
        title: 'Overview Minimap',
        body: 'Drag the lens to pan, drag its edges to zoom, or double-click the minimap (or press 0 when focused) to reset to the full timeline. Annotation and bookmark markers cluster into a numbered badge when dense: hover to preview, click to jump.',
        shortcuts: [{label: 'Reset view', keys: ['0']}],
        placement: 'bottom',
        targetSelector: 'kernel-minimap',
        illustration: 'minimap',
      });
    }
    const modifier = this.viewHistoryModifierLabel;
    steps.push({
      id: VIEW_HISTORY_STEP_ID,
      eyebrow: 'View History',
      isNew: true,
      title: 'Back & Forward',
      body: 'Zoomed in? Use Previous view to go back and Next view to return. Your bookmarks and notes stay put.',
      shortcuts: [
        {label: 'Back', keys: [modifier, '←']},
        {label: 'Forward', keys: [modifier, '→']},
      ],
      placement: 'bottom',
      targetSelector: '.view-history-actions, .overflow-menu-btn',
      illustration: 'view_history',
    });
    if (this.rightSidePanelEnabled && Boolean(this.commentsSessionId)) {
      const bookmarksEnabled = this.readFeatureFlag('bookmarks');
      steps.push({
        id: 'right_side_panel',
        version: 2,
        eyebrow: 'Annotations',
        isNew: true,
        title: 'Right Side Panel & Annotations',
        body: 'Open the Annotations panel to keep local notes (saved in this browser) and jump back to any spot in the trace:',
        details: [
          bookmarksEnabled
            ? 'Time ranges and bookmarks appear automatically, stay two-way synced, and restore on reload.'
            : 'Time ranges appear automatically, stay two-way synced, and restore on reload.',
          'Anchor notes to events, box-selected regions, counter samples, or the current view.',
          'Hover flow/details rows or highlight JSON text in Event details to annotate them.',
        ],
        shortcuts: [
          {label: 'Undo', keys: ['Ctrl/Cmd', 'Z']},
          {label: 'Redo', keys: ['Ctrl/Cmd', 'Shift', 'Z']},
        ],
        illustration: 'annotations',
        placement: 'left',
        targetSelector: `.rsp-rail-btn[data-tab-id="${COMMENTS_TAB_ID}"]`,
        spotlightPadding: 8,
      });
    }
    if (
      this.readFeatureFlag('enable_hlo_dependency_arrows') &&
      this.hloDependencyArrowsAvailable
    ) {
      steps.push({
        id: HLO_DEPENDENCY_ARROWS_STEP_ID,
        eyebrow: 'HLO Dependencies',
        isNew: true,
        title: 'HLO Dependency Arrows',
        body: 'Click an XLA op to see teal arrows from its operands above and orange arrows to its consumers below. The mini graph in Event details previews a neighbor on hover, retraces hops with Back, and expands with +N more.',
        placement: 'bottom',
        illustration: 'hlo_arrows',
      });
    }
    steps.push({
      id: FLOW_ISOLATION_STEP_ID,
      eyebrow: 'Flow Events',
      isNew: true,
      title: 'Focused Flow Lines',
      body: 'Selecting an event automatically focuses only its connected flow lines. Deselect it to restore the global Flow Events checkboxes.',
      placement: 'bottom',
      illustration: 'flow_isolation',
    });
    if (this.readFeatureFlag('enable_track_management')) {
      steps.push({
        id: 'track_management',
        version: 2,
        eyebrow: 'Track Controls',
        isNew: true,
        title: 'Track Column & Controls',
        body: 'Inspect and organize tracks directly from the left track-name column:',
        details: [
          'Drag the column divider to resize track names.',
          'Click a track label (or right-click an expandable track) to copy its name.',
          'Use the ALL header to expand or collapse all processes, and hover a process row to pin, hide, or drag to reorder it.',
        ],
        placement: 'right',
        targetSelector: '.canvas-container canvas, canvas',
        spotlightRegion: 'left-labels',
      });
    }
    if (this.readFeatureFlag('bookmarks')) {
      steps.push({
        id: 'bookmarks',
        eyebrow: 'Bookmarks',
        isNew: true,
        title: 'Bookmarks',
        body: 'Hover over the timeline and press B to drop a vertical bookmark at that timestamp. Click its × button to remove it.',
        shortcuts: [
          {label: 'Bookmark', keys: ['B']},
          {label: 'Undo', keys: ['Ctrl/Cmd', 'Z']},
          {label: 'Redo', keys: ['Ctrl/Cmd', 'Shift', 'Z']},
        ],
        placement: 'bottom',
        illustration: 'bookmarks',
      });
    }
    steps.push({
      id: 'same_name_selection',
      eyebrow: 'Quick Selection',
      isNew: true,
      title: 'Select Same-Named Events',
      body: 'Double-click an event to select events with the same name on the same track in the visible time range.',
      details: [
        'For repeated events, compare durations and jump to an occurrence.',
        'Use Ctrl/Cmd+Click to add or remove an event.',
        'Hold Space and drag to pan unless Timeline Player is enabled.',
      ],
      shortcuts: [
        {label: 'Same name', keys: ['Double-click']},
        {label: 'Toggle event', keys: ['Ctrl/Cmd', 'Click']},
      ],
      placement: 'bottom',
      illustration: 'same_name_selection',
    });
    steps.push({
      id: 'timing_measure',
      eyebrow: 'Measure Mode',
      title: 'Measure Multi Time Ranges',
      body: 'Click and drag on the timeline to measure multiple time ranges, and drag any edge to resize.',
      shortcuts: [
        {label: 'Measure', keys: ['4']},
        {label: 'Measure in Pan/Zoom', keys: ['Shift', 'Drag']},
        {label: 'Undo', keys: ['Ctrl/Cmd', 'Z']},
        {label: 'Redo', keys: ['Ctrl/Cmd', 'Shift', 'Z']},
      ],
      placement: 'bottom',
      targetSelector: 'button[aria-label="Measure mode"]',
      spotlightPadding: 8,
      illustration: 'time_range',
      legacySeenKey: this.TIMING_PROMPTED_STORAGE_KEY,
    });
    if (this.includeColorPaletteOnboarding) {
      steps.push({
        id: COLOR_PALETTE_ONBOARDING_STEP_ID,
        eyebrow: 'Settings',
        title: 'Navigation Speed & Trace Colors',
        body: 'Tune panning and zoom speeds (General) or switch light & dark preset and custom palettes (Colors) anytime in Settings. Saving a dark preset (Dracula, Monokai, Solarized Dark, Material) also turns the timeline and its panels dark without reloading.',
        shortcuts: [{label: 'Settings', keys: [';']}],
        placement: 'bottom',
        targetSelector: SETTINGS_BUTTON_SELECTOR,
        spotlightPadding: 8,
        illustrations: ['nav_speed', 'color_palette'],
        actionLabel: 'Open Settings',
        legacySeenKey: this.COLOR_PALETTE_PROMPTED_STORAGE_KEY,
      });
    }
    return steps;
  }

  blurActiveElement(event?: MouseEvent): void {
    this.pendingMiniGraphFocusTargetName = undefined;
    this.pendingMiniGraphFocusBackButton = false;
    ++this.miniGraphFocusRestoreSeq;
    // Read before blurring: `el.blur()` triggers `(blur)` -> commit (one retry)
    // and may reopen the editor with `saveFailed`, which must not be dismissed
    // by this same click.
    const failedEditor = this.canvasLabelEditor;
    if (
      failedEditor?.saveFailed &&
      failedEditor.text.length <= MAX_COMMENT_BODY_LENGTH
    ) {
      this.cancelCanvasLabelEdit();
      this.keepUnsavedCanvasNote(this.commentsSessionId, failedEditor, false);
    }
    const el = document.activeElement;
    if (
      (el instanceof HTMLElement || el instanceof SVGElement) &&
      el !== document.body &&
      el !== document.documentElement
    ) {
      el.blur();
    }
    if (!event || event.button === 0) {
      const selection = window.getSelection();
      if (selection && !selection.isCollapsed) {
        selection.removeAllRanges();
      }
    }
  }

  setMouseMode(mode: MouseMode): void {
    // A mode that is chosen while Space is held stays when it is released.
    this.modeBeforeSpacePan = undefined;
    this.currentMouseMode = mode;
    // Trace Viewer v1 keeps its own mouse mode, so a mode that is set while it
    // is shown neither reaches the v2 module nor is saved.
    if (this.useTraceViewerV2) {
      this.traceViewerModule?.application.instance().setMouseMode(mode);
      saveMouseMode(mode);
    }
    // Sync focus to the corresponding button, but only from another button of
    // the group. After a 1-4 shortcut on the canvas the focus stays there, so
    // that Tab keeps stepping through events.
    const button = this.getMouseModeButton(mode);
    if (
      button?.closest('.mouse-mode-container')?.contains(document.activeElement)
    ) {
      button.focus();
    }
  }

  private getMouseModeButton(mode: MouseMode): HTMLButtonElement | undefined {
    switch (mode) {
      case MouseMode.SELECT:
        return this.selectBtn?.nativeElement;
      case MouseMode.PAN:
        return this.panBtn?.nativeElement;
      case MouseMode.ZOOM:
        return this.zoomBtn?.nativeElement;
      case MouseMode.TIMING:
        return this.timingBtn?.nativeElement;
      default:
        return undefined;
    }
  }

  zoomIn(): void {
    this.traceViewerModule?.application?.instance().zoomIn();
  }

  zoomOut(): void {
    this.traceViewerModule?.application?.instance().zoomOut();
  }

  /** Zooms and pans the timeline out to show the whole trace. */
  resetView(): void {
    this.traceViewerModule?.application?.instance().resetView?.();
  }

  /** Zooms the timeline to the selected event. */
  zoomToSelection(): void {
    if (!this.hasSelectedEvent) return;
    this.traceViewerModule?.application?.instance().zoomToSelection?.();
  }

  /** Modifier key label shown in Previous/Next view tooltips and menu. */
  get viewHistoryModifierLabel(): string {
    return this.isMacPlatform ? 'Option' : 'Alt';
  }

  /** Shows the view that the user visited before the current one. */
  goToPreviousView(): void {
    if (!this.canGoToPreviousView) return;
    this.traceViewerModule?.application?.instance().goToPreviousView?.();
  }

  /** Shows the view that the user visited after the current one. */
  goToNextView(): void {
    if (!this.canGoToNextView) return;
    this.traceViewerModule?.application?.instance().goToNextView?.();
  }

  /**
   * Handles Escape in the search box: clears the query if there is one,
   * otherwise moves the focus back to the timeline.
   */
  onSearchEscape(event?: Event): void {
    event?.preventDefault();
    if (this.searchQuery || this.currentSearchQuery) {
      this.clearSearch(event);
      return;
    }
    this.searchBox?.nativeElement?.blur();
  }

  /** Whether the current search query is known to match no events. */
  get hasNoSearchResults(): boolean {
    return !!this.currentSearchQuery && this.searchResultCount === 0;
  }

  /**
   * Handles the drag end event from the split pane.
   *
   * @param event The event data containing the new sizes of the split areas.
   *     `event.sizes` is `IOutputAreaSizes` from `angular-split`.
   */
  onDragEnd({sizes}: {sizes: Array<number | '*'>}): void {
    if (this.isDrawerVisible && sizes.length > 1) {
      // This assumes the drawer is the second area (index 1). This is safe as
      // long as the template structure remains consistent (Canvas then Drawer).
      const size = sizes[1];

      // '*' represents a wildcard size (null). We ignore it because we need a
      // numeric percentage.
      if (typeof size === 'number') {
        this.updateSplitSizes(Math.max(size, this.minDrawerSizePercent));
      }
    }
  }

  private syncEffectiveSearchQuery(query?: string): void {
    if (!this.traceViewerModule) return;
    const effectiveQuery = query || this.currentSearchQuery;
    if (effectiveQuery !== this.currentSearchQuery) {
      this.currentSearchQuery = effectiveQuery;
      this.searchQuery = effectiveQuery;
      this.searchEvents.emit({events_query: effectiveQuery});
      this.traceViewerModule.application
        .instance()
        .setSearchQuery(effectiveQuery);
    }
  }

  nextSearchResult(query?: string, event?: Event): void {
    event?.stopPropagation();
    if (!this.traceViewerModule) return;
    this.syncEffectiveSearchQuery(query);
    this.traceViewerModule.application.instance().navigateToNextSearchResult();
    this.updateSearchResultCountText();
  }

  prevSearchResult(query?: string, event?: Event): void {
    event?.stopPropagation();
    if (!this.traceViewerModule) return;
    this.syncEffectiveSearchQuery(query);
    this.traceViewerModule.application.instance().navigateToPrevSearchResult();
    this.updateSearchResultCountText();
  }

  updateSearchResultCountText(): void {
    if (!this.traceViewerModule || !this.currentSearchQuery) {
      this.searchResultCountText = '';
      this.searchResultCount = undefined;
      return;
    }
    const instance = this.traceViewerModule.application.instance();
    const count = instance.getSearchResultsCount();
    const index = instance.getCurrentSearchResultIndex();
    this.searchResultCount = count;
    this.searchResultCountText = formatSearchResultCount(index, count);
  }

  /** Whether the user is on macOS, where Cmd is the primary modifier and Alt is Option. */
  isMacPlatform = detectMacPlatform();

  private getHelpDialog():
    | (HTMLElement & {
        openDialog?: () => void;
        closeDialog?: () => void;
        open?: boolean;
      })
    | null {
    return this.el.nativeElement.querySelector('trace-viewer-help-dialog');
  }

  private hasOpenModalDialog(): boolean {
    return hasOpenOverlayDialog(this.el.nativeElement);
  }

  private isContainerHidden(): boolean {
    return this.el.nativeElement.closest('.hidden-content') !== null;
  }

  private isFocusInFindableTextPanel(): boolean {
    const active = document.activeElement;
    if (
      !active ||
      active === document.body ||
      active === document.documentElement
    ) {
      return false;
    }
    const host = this.el.nativeElement as HTMLElement;
    if (!host.contains(active)) {
      return true;
    }
    return Boolean(
      active.closest('.drawer, .custom-drawer-container, .right-panel-drawer'),
    );
  }

  private focusSearchBox(): boolean {
    const input = this.searchBox?.nativeElement;
    if (!input || input.disabled || input.getClientRects().length === 0) {
      return false;
    }
    input.focus();
    if (document.activeElement !== input) {
      return false;
    }
    input.select();
    return true;
  }

  openHelpDialog(): void {
    const dialog = this.getHelpDialog();
    // Call openDialog() or closeDialog() on the upgraded Lit web component instance if available;
    // fallback to setting the \`open\` property directly if custom element definition
    // upgrade is still pending.
    if (dialog?.open) {
      if (dialog.closeDialog) {
        dialog.closeDialog();
      } else {
        dialog.open = false;
      }
    } else {
      if (dialog?.openDialog) {
        dialog.openDialog();
      } else if (dialog) {
        dialog.open = true;
      }
    }
  }
}
