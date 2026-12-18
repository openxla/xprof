import {
  AdjacentNodeInfo,
  AdjacentNodesResponse,
  RawEventItem,
  SelectedEventProperty,
} from 'org_xprof/frontend/app/components/trace_viewer_container/trace_viewer_container';

export type {AdjacentNodeInfo, AdjacentNodesResponse};

/** Represents an item in the metrics array of events selection data. */
export declare interface MetricsItem {
  [key: string]: string | number | undefined;
  name: string;
  eventIndex?: number;
  startUs?: number;
  durationUs?: number;
  count: number;
  wallTimeUs: number;
  selfTimeUs: number;
  avgWallDurationUs: number;
  minWallDurationUs?: number;
  maxWallDurationUs?: number;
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

/** Represents a parsed event selection row (including metrics and counters). */
export type AggregatedEventProperty = SelectedEventProperty;
