import {ENABLE_FAST_MODE_KEY} from 'org_xprof/frontend/app/components/trace_viewer_v2/main';
import {
  FilterField,
  FilterFieldCategory,
  FilterOperator,
  FilterOperatorId,
  FilterOperatorType,
} from './trace_viewer_typings';

export {ENABLE_FAST_MODE_KEY};

// LINT.IfChange
/** Filter field name for event duration, in ms. */
export const FILTER_FIELD_EVENT_DURATION = 'duration';

/** Constants of filter fields. */
// TODO(jonahweaver) strip start_time_ms and end_time_ms from the filter category
export const FILTER_FIELDS: FilterField[] = [
  {
    value: FilterFieldCategory.HOST,
    info: {category: FilterFieldCategory.HOST},
    displayName: 'host',
    operatorTypes: [FilterOperatorType.EXACT, FilterOperatorType.REGEX],
    hasMultiSelectOptions: true,
  },
  {
    value: FilterFieldCategory.PROCESS,
    info: {category: FilterFieldCategory.PROCESS},
    displayName: 'process',
    operatorTypes: [FilterOperatorType.EXACT, FilterOperatorType.REGEX],
    hasMultiSelectOptions: true,
  },
  {
    value: FilterFieldCategory.THREAD,
    info: {category: FilterFieldCategory.THREAD},
    displayName: 'thread',
    operatorTypes: [FilterOperatorType.REGEX],
  },
  {
    value: FilterFieldCategory.EVENT + '_name',
    info: {category: FilterFieldCategory.EVENT, name: 'name'},
    displayName: 'event',
    operatorTypes: [FilterOperatorType.REGEX],
  },
  {
    value: FilterFieldCategory.START_TIME_MS,
    info: {category: FilterFieldCategory.START_TIME_MS},
    displayName: 'start(ms)',
    operatorTypes: [FilterOperatorType.EXACT],
  },
  {
    value: FilterFieldCategory.END_TIME_MS,
    info: {category: FilterFieldCategory.END_TIME_MS},
    displayName: 'end(ms)',
    operatorTypes: [FilterOperatorType.EXACT],
  },
  {
    value: FilterFieldCategory.EVENT + '_duration',
    displayName: 'event_duration(ms)',
    info: {
      category: FilterFieldCategory.EVENT,
      name: FILTER_FIELD_EVENT_DURATION,
    },
    operatorTypes: [
      FilterOperatorType.EXACT,
      FilterOperatorType.GREATER_THAN,
      FilterOperatorType.GREATER_THAN_EQUAL,
      FilterOperatorType.LESS_THAN,
      FilterOperatorType.LESS_THAN_EQUAL,
    ],
  },
];

/** Array of filter operators.
 * Operators that are of length 2 will always end with an '='
 * If this changes, this logic will need to be updated.
 */
export const FILTER_OPERATORS: FilterOperator[] = [
  {
    displayName: 'Exact (=)',
    value: FilterOperatorType.EXACT,
    opId: FilterOperatorId.EQUAL,
  },
  {
    displayName: 'Less than (<)',
    value: FilterOperatorType.LESS_THAN,
    opId: FilterOperatorId.LESS_THAN,
  },
  {
    displayName: 'Greater than (>)',
    value: FilterOperatorType.GREATER_THAN,
    opId: FilterOperatorId.GREATER_THAN,
  },
  {
    displayName: 'Less than or equal to (<=)',
    value: FilterOperatorType.LESS_THAN_EQUAL,
    opId: FilterOperatorId.LESS_THAN_EQUAL,
  },
  {
    displayName: 'Greater than or equal to (>=)',
    value: FilterOperatorType.GREATER_THAN_EQUAL,
    opId: FilterOperatorId.GREATER_THAN_EQUAL,
  },
  {
    displayName: 'Regex (~)',
    value: FilterOperatorType.REGEX,
    opId: FilterOperatorId.REGEX,
  },
];

/** Query param name for trace filter config */
export const FILTER_CONFIG = 'trace_filter_config';

/** Query param name for session id */
export const SESSION_ID_QUERY_PARAM = 'session_id';

/** Host filter value for all hosts. */
export enum HostFilter {
  ALL = 'all',
  NONE = 'none',
}

/** Key for mpmd pipeline view query param. */
export const MPMD_PIPELINE_VIEW_PARAM = 'mpmd_pipeline_view';

/** Key for use_trace_viewer_v2 query param and local storage. */
export const USE_TRACE_VIEWER_V2_KEY = 'use_trace_viewer_v2';

/** Feature flag ID and URL query parameter for the Trace Viewer side panel. */
export const SIDE_PANEL_FLAG_ID = 'enable_right_side_panel';

/**
 * Tool name and label for stack trace page for cross-links.
 */
export const STACK_TRACE_TOOL_NAME = [
  'stack_trace_page',
  'Source Code Snippet with IR Text',
];
/**
 * Tool name and label for roofline model for cross-links.
 */
export const ROOFLINE_MODEL_TOOL_NAME = ['roofline_model', 'Roofline Model'];

/**
 * Tool name and label for HLO op stats for cross-links.
 */
export const HLO_OP_STATS_TOOL_NAME = ['hlo_stats', 'HLO Op Stats'];

/**
 * Tool name and label for trace viewer for cross-links.
 */
export const TRACE_VIEWER_TOOL_NAME = ['trace_viewer', 'Trace Viewer'];

/**
 * Tool name and label for the Kernel Viewer for cross-links.
 */
export const KERNEL_VIEWER_TOOL_NAME = ['kernel_viewer', 'Kernel Viewer'];

/**
 * The `hlo_category` arg value of custom call XLA ops, e.g. Pallas kernels,
 * which are the ops the Kernel Viewer shows.
 */
export const CUSTOM_CALL_HLO_CATEGORY = 'custom-call';

/**
 * Generates link description for viewing events for a step/group and connected groups.
 */
export function getConnectedStepGroupLinkText(
  displayGroupId: string | number,
): string {
  return `see events for step/group ${displayGroupId} and other steps/groups connected to it`;
}

/**
 * Generates link description for viewing events ONLY for a specific step/group.
 */
export function getSingleStepGroupLinkText(groupId: string | number): string {
  return `see events ONLY for this step/group ${groupId}`;
}

/**
 * UI messages dictionary for step/group cross-links for future i18n work.
 */
export const STEP_GROUP_LINK_MESSAGES = {
  TOOL_LABEL: 'Trace Viewer',
  connectedGroupsText: getConnectedStepGroupLinkText,
  onlyGroupText: getSingleStepGroupLinkText,
};

/**
 * Separates event filter properties in the string representation of the filter
 * config
 */
export const FILTER_SEPARATOR = '%';

/**
 * Separates event filters, represented as a collection of properties, in the
 * string representation of the filter config
 * String format:
 * <value1>@<operator1>@<field1>%<value2>@<operator2>@<field2>...
 *
 * Example for filtering event name by regex match of "memcpy":
 * memcpy@5@name
 *
 * Example for filtering event name by exact match of "memcpy" and duration longer
 * than 2 ms:
 * memcpy@0@name%2@2@duration
 */
export const FILTER_PROPERTY_SEPARATOR = '@';

/**
 * The id of the flow category that represents no flow category.
 */
export const NONE_FLOW_CATEGORY_ID = -2;

/**
 * The id of the flow category that represents all flow categories.
 */
export const ALL_FLOW_CATEGORY_ID = -1;

/**
 * The name of the viewport changed custom event, dispatched from WASM in Trace
 * Viewer v2.
 */
export const VIEWPORT_CHANGED_EVENT_NAME = 'viewport-changed';

/**
 * The name of the palette chosen for Trace Viewer v2.
 */
export const COLOR_PALETTE_STORAGE_KEY = 'trace_viewer_palette';

/**
 * The default palette name when no user preference is stored.
 */
export const DEFAULT_PALETTE = 'Catapult';

/**
 * The key to store whether the user has been prompted about the new color palette.
 */
export const COLOR_PALETTE_PROMPTED_STORAGE_KEY =
  'trace_viewer_palette_prompted';

/**
 * Local storage prefix for feature flag keys.
 */
export const FEATURE_FLAG_STORAGE_PREFIX = 'xprof_ff_';

/**
 * Available palettes for Trace Viewer v2.
 */
export const COLOR_PALETTES = [
  'Default',
  'Material',
  'Dracula',
  'Monokai',
  'Solarized Dark',
  'Solarized Light',
  'Catapult',
];

/**
 * Palette name for user-defined custom trace colors.
 */
export const CUSTOM_PALETTE_NAME = 'Custom';

/**
 * Local storage key for persisting custom trace colors as a JSON array of hex strings.
 */
export const CUSTOM_COLORS_STORAGE_KEY = 'trace_viewer_custom_colors';

/**
 * Local storage key for persisting panning navigation speed.
 */
export const NAV_PAN_SPEED_STORAGE_KEY = 'trace_viewer_nav_pan_speed';

/**
 * Local storage key for persisting keyboard zoom navigation speed.
 */
export const NAV_KEYBOARD_ZOOM_SPEED_STORAGE_KEY =
  'trace_viewer_nav_keyboard_zoom_speed';

/**
 * Local storage key for persisting mouse wheel zoom navigation speed.
 */
export const NAV_WHEEL_ZOOM_SPEED_STORAGE_KEY =
  'trace_viewer_nav_wheel_zoom_speed';

/**
 * Local storage key for persisting smooth viewport navigation toggle.
 */
export const NAV_SMOOTH_NAVIGATION_STORAGE_KEY =
  'trace_viewer_nav_smooth_navigation';

/**
 * Local storage key for persisting keyboard hold acceleration toggle.
 */
export const NAV_KEYBOARD_ACCELERATION_STORAGE_KEY =
  'trace_viewer_nav_keyboard_acceleration';

/**
 * Palette preview dot colors for Trace Viewer settings.
 */
export const PALETTE_PREVIEWS: Record<string, string[]> = {
  'Default': ['#c597ff', '#80da88', '#a1c9ff'],
  'Material': ['#82aaff', '#c3e88d', '#c792ea'],
  'Dracula': ['#268bd2', '#50fa7b', '#bd93f9'],
  'Monokai': ['#66d9ef', '#a6e22e', '#ff4689'],
  'Solarized Dark': ['#268bd2', '#859900', '#b58900'],
  'Solarized Light': ['#268bd2', '#859900', '#b58900'],
  'Catapult': ['#ffa1a1', '#96c1ff', '#b1d284'],
};

/**
 * Default background color for theme swatches without a dark or custom background.
 */
export const DEFAULT_PALETTE_BACKGROUND = '#ffffff';

/**
 * Palette preview background container colors for Trace Viewer settings.
 */
export const PALETTE_BACKGROUNDS: Record<string, string> = {
  'Default': '#ffffff',
  'Material': '#263238',
  'Dracula': '#282a36',
  'Monokai': '#272822',
  'Solarized Dark': '#002b36',
  'Solarized Light': '#fdf6e3',
  'Catapult': '#ffffff',
};

/**
 * Multi-level thread tracks that start collapsed to a single line in Trace
 * Viewer v2 so deeply nested scope hierarchies do not dominate the initial
 * viewport or amplify streaming layout shifts.
 */
export const DEFAULT_COLLAPSED_TRACK_NAMES: readonly string[] = [
  'Framework Name Scope',
];

/**
 * `DEFAULT_COLLAPSED_TRACK_NAMES` tracks stay expanded by default while they
 * span at most this many levels, so only deeply nested ones start collapsed.
 */
export const DEFAULT_COLLAPSED_TRACK_MAX_EXPANDED_LEVELS = 10;

/**
 * Tab options available in the Settings dialog.
 */
export enum SettingsTab {
  GENERAL = 'general',
  COLOR = 'color',
  FLAGS = 'flags',
}
