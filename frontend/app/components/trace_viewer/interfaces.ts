import {
  AdjacentNodeInfo,
  AdjacentNodesResponse,
  RawEventItem,
  SelectedEventProperty,
} from 'org_xprof/frontend/app/components/trace_viewer_container/trace_viewer_container';

export type {AdjacentNodeInfo, AdjacentNodesResponse};

/** Represents an item in the metrics array of events selection data. */
export declare interface MetricsItem {
  [key: string]: unknown;
  name: string;
  eventIndex?: number;
  startUs?: number;
  durationUs?: number;
  count: number;
  wallTimeUs: number;
  selfTimeUs: number;
  avgWallDurationUs: number;
  // Optional duration statistics and occurrences of the group. They stay
  // `unknown` until they are parsed, because a malformed value must only drop
  // its own field instead of the whole payload.
  minDurationUs?: unknown;
  maxDurationUs?: unknown;
  stdDurationUs?: unknown;
  p50DurationUs?: unknown;
  p90DurationUs?: unknown;
  histogramBins?: unknown;
  instances?: unknown;
}

/** Represents an item in the counters array of events selection data. */
export declare interface CounterSelectionItem {
  [key: string]: string | number;
  counter: string;
  series: string;
  time: number;
  value: number;
}

/** Structure of the payload emitted from WASM when multiple events are selected. */
export declare interface EventsSelectedData {
  [key: string]:
    | number
    | MetricsItem[]
    | CounterSelectionItem[]
    | RawEventItem[]
    | undefined;
  selectionStartUs?: number;
  selectionExtentUs?: number;
  metrics?: MetricsItem[];
  counters?: CounterSelectionItem[];
  rawEvents?: RawEventItem[];
}

/** Represents an aggregated event property with specific metrics. */
export interface AggregatedEventProperty extends SelectedEventProperty {
  name?: string;
  eventIndex?: number;
  startUs?: number;
  durationUs?: number;
  occurrences?: number;
  wallDuration?: number;
  selfTime?: number;
  avgWallDuration?: number;
}
