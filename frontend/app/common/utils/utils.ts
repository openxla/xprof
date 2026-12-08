import {Store} from '@ngrx/store';
import {
  API_PREFIX,
  KERNEL_SCHEDULE_TOOLTIP_PREFIX,
  KERNEL_VIEWER_TOOL_NAME,
  LLO_DEBUG_TAG,
  OPEN_KERNEL_VIEWER_LABEL,
  PLUGIN_NAME,
} from 'org_xprof/frontend/app/common/constants/constants';
import {ChartDataInfo} from 'org_xprof/frontend/app/common/interfaces/chart';
import {
  DataTableUnion,
  PodStatsRecord,
  SimpleDataTable,
} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {Diagnostics} from 'org_xprof/frontend/app/common/interfaces/diagnostics';
import {setLoadingStateAction} from 'org_xprof/frontend/app/store/actions';
import {Node as OpProfileNode} from 'org_xprof/frontend/app/common/interfaces/op_profile.jsonpb_decls';

const PRIMITIVE_TYPE_BYTE_SIZE: {[key: string]: number} = {
  'BF16': 2,
  'C64': 8,
  'F16': 2,
  'F32': 4,
  'F64': 8,
  'PRED': 1,
  'TOKEN': 0,
  'S8': 1,
  'S16': 2,
  'S32': 4,
  'S64': 8,
  'U8': 1,
  'U16': 2,
  'U32': 4,
  'U64': 8,
};

const SHUFFLED_MATERIAL_COLORS = [
  '#e91e63',
  '#2196f3',
  '#81c784',
  '#4dd0e1',
  '#3f51b5',
  '#e53935',
  '#ff9100',
  '#b39ddb',
  '#90a4ae',
  '#26c6da',
  '#ad1457',
  '#03a9f4',
  '#2196f3',
  '#c2185b',
  '#795548',
  '#f9a825',
  '#00bfa5',
  '#880e4f',
  '#d500f9',
  '#ce93d8',
  '#ec407a',
  '#4caf50',
  '#ff8f00',
  '#ffca28',
  '#ab47bc',
  '#00e5ff',
  '#ff9800',
  '#40c4ff',
  '#1e88e5',
  '#9fa8da',
  '#bf360c',
  '#00b8d4',
  '#f57f17',
  '#64b5f6',
  '#e040fb',
  '#ffab91',
  '#4caf50',
  '#01579b',
  '#66bb6a',
  '#ef9a9a',
  '#558b2f',
  '#fb8c00',
  '#ff4081',
  '#00e676',
  '#388e3c',
  '#424242',
  '#6d4c41',
  '#c62828',
  '#616161',
  '#00897b',
  '#448aff',
  '#0d47a1',
  '#607d8b',
  '#673ab7',
  '#00c853',
  '#2e7d32',
  '#ffa726',
  '#5e35b1',
  '#ba68c8',
  '#8d6e63',
  '#00bcd4',
  '#ff6f00',
  '#f4511e',
  '#ff1744',
  '#9e9e9e',
  '#d81b60',
  '#4a148c',
  '#26a69a',
  '#689f38',
  '#7b1fa2',
  '#b0bec5',
  '#304ffe',
  '#f48fb1',
  '#ffd600',
  '#ffb74d',
  '#8bc34a',
  '#303f9f',
  '#5d4037',
  '#80cbc4',
  '#ffcc80',
  '#00acc1',
  '#3e2723',
  '#ff5252',
  '#ff7043',
  '#e91e63',
  '#ea80fc',
  '#e65100',
  '#d84315',
  '#212121',
  '#ff5722',
  '#1976d2',
  '#2962ff',
  '#bdbdbd',
  '#3949ab',
  '#69f0ae',
  '#d50000',
  '#ffd740',
  '#c0ca33',
  '#ff6e40',
  '#00b0ff',
  '#2979ff',
  '#e64a19',
  '#7c4dff',
  '#607d8b',
  '#009688',
  '#ffb300',
  '#c51162',
  '#ffc400',
  '#29b6f6',
  '#3d5afe',
  '#76ff03',
  '#cddc39',
  '#b388ff',
  '#5c6bc0',
  '#9e9d24',
  '#7cb342',
  '#ef5350',
  '#fdd835',
  '#ef6c00',
  '#4fc3f7',
  '#6200ea',
  '#004d40',
  '#ff8a65',
  '#ffab00',
  '#80deea',
  '#0097a7',
  '#7e57c2',
  '#ff6d00',
  '#1565c0',
  '#455a64',
  '#ffc107',
  '#4527a0',
  '#ff5722',
  '#f44336',
  '#f57c00',
  '#827717',
  '#a5d6a7',
  '#82b1ff',
  '#9c27b0',
  '#ff80ab',
  '#e1bee7',
  '#78909c',
  '#311b92',
  '#00695c',
  '#4e342e',
  '#3f51b5',
  '#651fff',
  '#9e9e9e',
  '#81d4fa',
  '#f8bbd0',
  '#b71c1c',
  '#0091ea',
  '#673ab7',
  '#a1887f',
  '#4db6ac',
  '#ffa000',
  '#6a1b9a',
  '#43a047',
  '#bcaaa4',
  '#546e7a',
  '#aeea00',
  '#e57373',
  '#ffccbc',
  '#006064',
  '#fbc02d',
  '#ffeb3b',
  '#8bc34a',
  '#039be5',
  '#8e24aa',
  '#80d8ff',
  '#009688',
  '#9ccc65',
  '#512da8',
  '#ffc107',
  '#757575',
  '#0277bd',
  '#ff3d00',
  '#33691e',
  '#03a9f4',
  '#00838f',
  '#ff8a80',
  '#283593',
  '#f50057',
  '#1a237e',
  '#90caf9',
  '#9c27b0',
  '#aa00ff',
  '#aed581',
  '#afb42b',
  '#9575cd',
  '#d32f2f',
  '#64dd17',
  '#f44336',
  '#795548',
  '#cddc39',
  '#ff9e80',
  '#7986cb',
  '#dd2c00',
  '#0288d1',
  '#ff9800',
  '#263238',
  '#00796b',
  '#42a5f5',
  '#8c9eff',
  '#1b5e20',
  '#ffab40',
  '#536dfe',
  '#00bcd4',
  '#f06292',
];

const KNOWN_TOOLS = [
  'input_pipeline_analyzer',
  'memory_profile',
  'memory_viewer',
  'op_profile',
  'pod_viewer',
  'framework_op_stats',
  'trace_viewer',
];

/**
 * The limit for peak flop rate to be considered as readable.
 * If the peak flop rate is above this limit, it will be converted to TFLOP/s.
 */
export const PEAK_FLOP_RATE_READABLE_LIMIT = 1000.0;

/**
 * Re-define enum here since NumericMemBwType from
 * org_xprof/frontend/app/common/interfaces/op_metrics.jsonpb_decls
 * is not accessible anymore. See b/266687316.
 */
export enum MemBwType {
  MEM_BW_TYPE_FIRST = 0,
  MEM_BW_TYPE_HBM_RW = 0,
  MEM_BW_TYPE_SRAM_RD = 1,
  MEM_BW_TYPE_SRAM_WR = 2,
  MEM_BW_TYPE_MAX = 2,
}

/**
 * Returns the number of bytes of the primitive type.
 */
export function byteSizeOfPrimitiveType(type: string): number {
  if (!PRIMITIVE_TYPE_BYTE_SIZE.hasOwnProperty(type)) {
    console.error('Unhandled primitive type ' + type);
    return 0;
  }
  return PRIMITIVE_TYPE_BYTE_SIZE[type];
}

/**
 * Converts from number of bytes to MiB.
 */
export function bytesToMiB(numBytes: number): number {
  return numBytes / (1024 * 1024);
}

/**
 * Format the number as human-readable text.
 * @param num Number to convert.
 * @param options The conversion options.
 */
export function humanReadableText(
  num: number,
  options: {
    si?: boolean;
    dp?: number;
    suffix?: string;
    defaultValueIfNull?: string;
  } = {},
): string {
  const {si = false, dp = 2, suffix = 'B', defaultValueIfNull = '-'} = options;
  if (!Number.isFinite(num)) {
    return defaultValueIfNull;
  }
  const base = si ? 1000 : 1024;
  const units = si
    ? ['', 'K', 'M', 'G', 'T', 'P', 'E', 'Z', 'Y']
    : ['', 'Ki', 'Mi', 'Gi', 'Ti', 'Pi', 'Ei', 'Zi', 'Yi'];
  const sign = num < 0 ? '-' : '';
  const absNum = Math.abs(num);
  const i =
    absNum === 0
      ? 0
      : Math.min(
          units.length - 1,
          Math.max(0, Math.floor(Math.log(absNum) / Math.log(base))),
        );
  // Handle the case if 0 < |num| < 1 (e.g. 0.000123)
  // we should return 1.23e-4 for better readability.
  const n =
    0 < absNum && absNum < 1
      ? absNum.toExponential(dp)
      : Number(absNum / Math.pow(base, i)).toFixed(dp);
  return `${sign}${n} ${units[i]}${suffix}`;
}

/**
 * Returns a color for chart item by index.
 */
export function getChartItemColorByIndex(index: number): string {
  return SHUFFLED_MATERIAL_COLORS[index % SHUFFLED_MATERIAL_COLORS.length];
}

/**
 * Converts from string to number.
 */
export function toNumber(value: string | undefined): number {
  const num = Number(value);
  return isNaN(num) ? 0 : num;
}

/**
 * Returns a rgba string.
 */
function rgba(red: number, green: number, blue: number, alpha: number): string {
  return (
    'rgba(' +
    Math.round(red * 255).toString() +
    ',' +
    Math.round(green * 255).toString() +
    ',' +
    Math.round(blue * 255).toString() +
    ',' +
    alpha.toString() +
    ')'
  );
}

/**
 * Computes a flame color.
 */
export function flameColor(
  fraction: number,
  brightness?: number,
  opacity?: number,
  curve?: Function,
): string {
  if (brightness === void 0) {
    brightness = 1;
  }
  if (opacity === void 0) {
    opacity = 1;
  }
  if (curve === void 0) {
    curve = (x: number) => 1 - Math.sqrt(1 - x);
  }
  if (isNaN(fraction)) {
    return rgba(brightness, brightness, brightness, opacity);
  }
  fraction = curve(fraction);

  // Or everythin is depressing and red.
  return fraction < 0.5
    ? rgba(brightness, 2 * fraction * brightness, 0, opacity)
    : rgba(2 * (1 - fraction) * brightness, brightness, 0, opacity);
}

/**
 * Computes a Flops color.
 */
export function flopsColor(fraction: number): string {
  return flameColor(Math.min(fraction, 1), 0.7, 1, Math.sqrt);
}

/**
 * Computes a memory bandwidth color.
 */
export function bwColor(fraction: number): string {
  return flameColor(Math.max(1 - fraction, 0), 0.7, 1, Math.sqrt);
}

/**
 * Computes the fraction of time spent on this node relative to root node.
 */
export function timeFraction(
  node: OpProfileNode,
  rootNode: OpProfileNode,
): number {
  if (
    !node ||
    !node.metrics ||
    !node.metrics.rawTime ||
    !rootNode ||
    !rootNode.metrics ||
    !rootNode.metrics.rawTime
  ) {
    return 0;
  }
  return node.metrics.rawTime / rootNode.metrics.rawTime;
}

/**
 * Computes the DVFS time scale multiplier with the time scaling factor from
 * the normalized time for a node.
 */
function nodeDvfsMultiplier(node: OpProfileNode): number {
  if (!node || !node.metrics || !node.metrics.rawTime) {
    return 0;
  }
  if (!node.metrics.normalizedTimePs) {
    return 1;
  }
  return node.metrics.rawTime / node.metrics.normalizedTimePs;
}

/**
 * Computes the utilization for operations.
 * @param node The node to compute the utilization for.
 * @param rootNode The root node to base the utilization computation on.
 * @param applyScalingFactor Whether to apply the scaling factor to the reflect
 *     the evaluated device capability.
 */
export function flopsUtilization(
  node: OpProfileNode,
  rootNode: OpProfileNode,
  applyScalingFactor = false,
): number {
  // NaN indicates undefined utilization for fused operations (we can't
  // measure performance inside a fusion). It could also indicate operations
  // with zero time, but they currently don't appear in the profile.
  const timeFractionLocal = timeFraction(node, rootNode);
  if (!node || !node.metrics || !timeFractionLocal) return NaN;
  // Note the metrics.flops is the capped flops due to historical reasons, we
  // should use the uncapped raw flops instead.
  const uncappedFlops = (node.metrics.uncappedFlops || 0) / timeFractionLocal;
  return applyScalingFactor
    ? uncappedFlops * nodeDvfsMultiplier(node)
    : uncappedFlops;
}

/**
 * Computes the flops rate for operations.
 */
export function flopsRate(node: OpProfileNode): number {
  // NaN indicates undefined flops for fused operations (we can't
  // measure performance inside a fusion). It could also indicate operations
  // with zero time, but they currently don't appear in the profile.
  if (!node || !node.metrics || !node.metrics.rawTime) return NaN;
  // The unit of rawTime is picoseconds.
  return ((node.metrics.rawFlops || 0) * 1e12) / node.metrics.rawTime;
}

/**
 *  Computes the normalized flops rate for operations.
 */
export function normalizeToBf16FlopsRate(node: OpProfileNode): number {
  if (!node || !node.metrics || !node.metrics.rawTime) return NaN;
  // The unit of normalized bf16 flops is picoseconds.
  return ((node.metrics.bf16Flops || 0) * 1e12) / node.metrics.rawTime;
}

/**
 * Computes a memory bandwidth utilization.
 */
export function memoryBandwidthUtilization(
  node: OpProfileNode,
  memIndex: MemBwType,
  applyScalingFactor = false,
): number {
  // NaN indicates undefined memory bandwidth utilization (the profile was
  // collected from older versions of profiler).
  if (!node?.metrics?.bandwidthUtils?.[memIndex]) {
    return NaN;
  }
  return applyScalingFactor
    ? node.metrics.bandwidthUtils[memIndex] * nodeDvfsMultiplier(node)
    : node.metrics.bandwidthUtils[memIndex];
}

/**
 * Computes the memory bandwidth for operations.
 */
export function memoryBandwidth(
  node: OpProfileNode,
  memIndex: MemBwType,
): number {
  // NaN indicates undefined memory utilization (the profile was collected
  // from older versions of profiler).
  if (!node?.metrics?.rawTime || !node?.metrics?.rawBytesAccessedArray) {
    return NaN;
  }
  // The unit of rawTime is picoseconds.
  const bytes = node.metrics.rawBytesAccessedArray[memIndex];
  return ((bytes || 0) * 1e12) / node.metrics.rawTime;
}

/**
 * Returns whether a node has flops utilization.
 */
export function hasFlopsUtilization(node: OpProfileNode): boolean {
  return !!node && !!node.metrics && !!node.metrics.flops;
}

/**
 * Returns whether a node has memory bandwidth utilization.
 */
export function hasBandwidthUtilization(
  node: OpProfileNode,
  memIndex: MemBwType,
): boolean {
  return !!node?.metrics?.bandwidthUtils?.[memIndex];
}

/**
 * Computes a percent.
 */
export function percent(fraction: number, defaultValueIfNull = '-'): string {
  if (isNaN(fraction)) return defaultValueIfNull;

  if (fraction < 0.00001) {
    return '0.0%';
  } else {
    // Round to 2 decimal place.
    return `${(fraction * 100).toFixed(2)}%`;
  }
}

/**
 * Computes wasted time.
 */
export function timeWasted(
  node: OpProfileNode,
  rootNode: OpProfileNode,
  applyScalingFactor = false,
): number {
  if (!node || !node.metrics) return NaN;
  return (
    (timeFraction(node, rootNode) || 0) *
    (1 -
      Math.max(
        flopsUtilization(node, rootNode, applyScalingFactor),
        memoryBandwidthUtilization(
          node,
          MemBwType.MEM_BW_TYPE_HBM_RW,
          applyScalingFactor,
        ),
      ))
  );
}

/**
 * Returns podStatsRecord stepBreakdownUs field property.
 */
export function getPodStatsRecordBreakdownProperty(
  podStatsRecord: PodStatsRecord,
  key: string,
): number {
  if (podStatsRecord.stepBreakdownUs) {
    return podStatsRecord.stepBreakdownUs[key] || 0;
  }
  return 0;
}

/**
 * Scrolls to the bottom of sidenav to show detail views.
 */
export function scrollBottomOfSidenav() {
  const sidenavContainer = document.querySelector(
    '.mat-drawer-inner-container',
  );
  if (sidenavContainer) {
    setTimeout(() => {
      sidenavContainer.scrollTo(0, sidenavContainer.scrollHeight);
    }, 1);
  }
}

/**
 * Returns a string with an anchor tag in oss.
 */
export function addAnchorTag(
  value = '',
  run = '',
  sessionPath = '',
  runPath = '',
): string {
  const params = new URLSearchParams();
  params.set('tool', value);
  params.set('run', run);

  if (sessionPath) {
    params.set('session_path', sessionPath);
  }
  if (runPath) {
    params.set('run_path', runPath);
  }

  return `<a href="/?${params.toString()}#profile" target="_blank">${value}</a>`;
}

/**
 * Returns a string with the known tool name changed to an anchor tag.
 */
export function convertKnownToolToAnchorTag(
  value = '',
  run = '',
  sessionPath = '',
  runPath = '',
): string {
  KNOWN_TOOLS.forEach((tool) => {
    value = value.replace(
      new RegExp(tool, 'g'),
      addAnchorTag(tool, run, sessionPath, runPath),
    );
  });
  return value;
}

/**
 * Parse diagnostics data table and returns Diagnostics object.
 */
export function parseDiagnosticsDataTable(
  diagnosticsTable: SimpleDataTable | null,
): Diagnostics {
  const diagnostics: Diagnostics = {info: [], warnings: [], errors: []};
  if (!diagnosticsTable || !Array.isArray(diagnosticsTable.rows)) {
    return diagnostics;
  }
  for (const row of diagnosticsTable.rows) {
    const cells = row?.c;
    if (!Array.isArray(cells) || cells.length < 2) {
      continue;
    }
    const message = cells[1]?.v;
    if (message == null) {
      continue;
    }
    const severity = cells[0]?.v != null ? String(cells[0].v) : '';
    const text = String(message);
    if (severity === 'ERROR') {
      diagnostics.errors.push(text);
    } else if (severity === 'WARNING') {
      diagnostics.warnings.push(text);
    } else {
      diagnostics.info.push(text);
    }
  }
  return diagnostics;
}

/**
 * Sets the global loading state.
 */
export function setLoadingState(
  loading: boolean,
  store: Store<{}>,
  message = '',
) {
  if (loading) {
    message = message || 'Loading data';
    message =
      message + '. First-time session loads may take up to a few minutes.';
  }
  store.dispatch(
    setLoadingStateAction({
      loadingState: {
        loading,
        message,
      },
    }),
  );
}

/**
 * Convert bytes to Gibs
 */
export function bytesToGiBs(stat: string | number | undefined) {
  if (!Number(stat)) return 0;
  return Number(stat) / Math.pow(2, 30);
}

/**
 * Convert pico to milli (seconds)
 */
export function picoToMilli(timePs: string | undefined) {
  if (!Number(timePs)) return 0;
  return Number(timePs) / Math.pow(10, 9);
}

/**
 * Helper function to construct dataInfo given vague data type.
 * Need this because response data type from getData / getDataTable varies
 * But ChartDataInfo's data field has more strict typing restriction
 */
// tslint:disable-next-line:no-any
export function addDataToDataInfo(dataInfo: ChartDataInfo, data: any) {
  const isOneOfDataTableUnion = data && data.cols && data.rows;
  return {
    ...dataInfo,
    data: isOneOfDataTableUnion ? (data as DataTableUnion) : null,
  };
}

/**
 * Returns the string value of a column in a gviz.DataTableRow
 */
export function getStringColumnValue(
  row: google.visualization.DataObjectCell[],
  columnIndex: number,
): string {
  row = row || [];
  if (columnIndex < 0 || columnIndex >= row.length) {
    return '';
  }
  return String((row[columnIndex] || {}).v || '');
}

/**
 * Format the duration in picoseconds to a string with proper unit.
 * durationPs: duration in picoseconds
 * dp: number of decimal places to display, default is 2
 */
export function formatDurationPs(durationPs: number, dp = 2) {
  const units = ['ps', 'ns', 'us', 'ms', 's'];
  let i = 0;
  while (durationPs >= 1000 && i < units.length - 1) {
    durationPs /= 1000;
    i++;
  }
  return `${durationPs.toFixed(dp)} ${units[i]}`;
}

/**
 * Returns the source top line in the format of `fileName:lineNumber`.
 *
 * If `fileName` is `undefined` or empty, then `undefined` is returned.
 * Otherwise, if `lineNumber` is `undefined` or `-1`, then `fileName` is
 * returned.
 */
export function convertToSourceTopLine(
  fileName: string | undefined,
  lineNumber: number | undefined,
): string | undefined {
  if (!fileName) {
    return undefined;
  }
  if (lineNumber === undefined || lineNumber === -1) {
    return fileName;
  }
  return `${fileName}:${lineNumber}`;
}

/**
 * Converts a value from Gigaflops to Teraflops and formats it as a string.
 * @param value The value in Gigaflops (can be a string or a number).
 * @param options Optional. An object with a `dp` property specifying the number
 *     of decimal places (defaults to 2).
 * @returns The value in Teraflops, formatted to the specified number of decimal
 *     places.
 */
export function convertGigaflopsToTeraflops(
  value: number,
  {dp = 2} = {},
): number {
  return Number((value / 1000).toFixed(dp));
}

/**
 * Converts a value from Gigaflops to Teraflops if the value is above the
 * readable limit.
 * @param value The value in Gigaflops.
 * @returns An object with the new value and unit.
 */
export function getGigaflopsReadableString(value: number): string {
  if (value >= PEAK_FLOP_RATE_READABLE_LIMIT) {
    const convertedValue = convertGigaflopsToTeraflops(value);
    return `${convertedValue} TFLOP/s`;
  }
  return `${value} GFLOP/s`;
}

/**
 * Extracts the framework operation type from a provenance or tf_op_name string.
 * If the op_type after the colon is empty, falls back to deriving the op type
 * from the op_name path before the colon.
 *
 * * Examples:
 * - 'gradients/layer/Einsum_1:Einsum' -> 'Einsum'
 * - 'gradients/pointwise/dot_general:' -> 'dot_general' (fallback)
 * - 'model/layer/MatMul_1:' -> 'MatMul_1' (fallback)
 * - undefined or empty string -> '-'
 */
export function parseFrameworkOpType(provenance?: string): string {
  if (!provenance) return '-';
  let parsedOpType = provenance.replace(/^.*:/, '').replace(/^.*\//, '');
  if (!parsedOpType) {
    const opName = provenance.split(':')[0] || '';
    parsedOpType = opName.replace(/^.*\//, '');
  }
  return parsedOpType || '-';
}

/**
 * Sanitizes window.parent hash by stripping query parameters and dangling '#'
 * symbols.
 */
export function cleanParentHash(rawHash: string): string {
  const cleanHash = rawHash.split('?')[0].split('&')[0];
  return cleanHash && cleanHash !== '#' ? cleanHash : '';
}

function normalizeOrigin(origin: string | undefined): string {
  return origin && origin !== 'null' ? origin : '';
}

/**
 * Returns `window.parent.location.origin` when accessible, falling back to
 * `window.location.origin` in cross-origin or sandboxed iframes.
 */
export function getSafeParentOrigin(): string {
  try {
    const parentOrigin = normalizeOrigin(window.parent?.location?.origin);
    if (parentOrigin) {
      return parentOrigin;
    }
  } catch {
    // Fall back to current window origin in cross-origin iframes.
  }
  return normalizeOrigin(window.location.origin);
}

/** Ensures a URL path ends with `'/'`, mapping empty strings to `'/'`. */
export function ensureTrailingSlash(path: string): string {
  if (!path) {
    return '/';
  }
  return path.endsWith('/') ? path : `${path}/`;
}

/**
 * Extracts the path prefix preceding `API_PREFIX + PLUGIN_NAME` when present,
 * or returns `null` if `pathname` does not contain the plugin API suffix.
 */
export function extractPluginPathPrefix(pathname: string): string | null {
  const pluginPrefix = API_PREFIX + PLUGIN_NAME;
  if (!pathname.includes(pluginPrefix)) {
    return null;
  }
  return pathname.split(pluginPrefix)[0];
}

/**
 * Returns the base URL (`origin + pathname`) of `window.parent.location` when
 * embedded in an accessible iframe, falling back to
 * `window.location.origin + ensureTrailingSlash(fallbackPath)` when standalone
 * or inside cross-origin / sandboxed iframes.
 */
export function getParentBaseUrl(fallbackPath = ''): string {
  const fallbackBase = `${normalizeOrigin(window.location.origin)}${ensureTrailingSlash(fallbackPath)}`;
  try {
    const parent = window.parent;
    if (!parent || parent === window) {
      return fallbackBase;
    }
    const origin = normalizeOrigin(parent.location?.origin);
    if (!origin) {
      return fallbackBase;
    }
    const rawPathname = parent.location?.pathname || '/';
    const pluginPrefix = extractPluginPathPrefix(rawPathname);
    if (pluginPrefix !== null) {
      return `${origin}${ensureTrailingSlash(pluginPrefix)}`;
    }
    return `${origin}${rawPathname}`;
  } catch {
    return fallbackBase;
  }
}

/**
 * Returns whether targetKey appears with an explicit '=' in the query string.
 * Prevents substring collisions when query contains similar parameter names.
 */
function hasExplicitKeyEqual(query: string, targetKey: string): boolean {
  for (const part of query.split('&')) {
    const eqIndex = part.indexOf('=');
    if (eqIndex >= 0 && part.slice(0, eqIndex) === targetKey) {
      return true;
    }
  }
  return false;
}

/** Extracts query parameters from window.parent location search and hash. */
export function getParentLocationParams(): Map<string, string> {
  const parentParams = new Map<string, string>();
  let search = '';
  let hash = '';

  try {
    search = window.parent?.location?.search ?? '';
    hash = window.parent?.location?.hash ?? '';
  } catch {
    // Suppress cross-origin security exceptions
    return parentParams;
  }

  if (search) {
    const searchParams = new URLSearchParams(search);
    for (const [key, value] of searchParams) {
      parentParams.set(key, value);
    }
    const hosts = searchParams.getAll('hosts');
    if (hosts.length > 0) {
      parentParams.set('hosts', hosts.join(','));
    }
  }

  if (hash) {
    if (hash.startsWith('#')) {
      hash = hash.slice(1);
    }
    let hashQuery = '';
    const questionIndex = hash.indexOf('?');
    const ampersandIndex = hash.indexOf('&');
    if (questionIndex >= 0) {
      hashQuery = hash.slice(questionIndex + 1);
    } else if (ampersandIndex >= 0) {
      hashQuery = hash.slice(ampersandIndex + 1);
    }
    if (hashQuery) {
      const hashParams = new URLSearchParams(hashQuery);
      for (const [key, value] of hashParams) {
        if (value || hasExplicitKeyEqual(hashQuery, key)) {
          parentParams.set(key, value);
        }
      }
      const hashHosts = hashParams.getAll('hosts');
      if (hashHosts.length > 0) {
        parentParams.set('hosts', hashHosts.join(','));
      }
    }
  }

  return parentParams;
}

/** Synchronizes parameters to window.parent URL history, preserving hash. */
export function syncParentUrlParams(
  urlParamsToSync: Readonly<Record<string, string>>,
  legacyParamsToDelete: readonly string[] = [],
): void {
  let search = '';
  let pathname = '';
  let rawHash = '';

  try {
    search = window.parent?.location?.search ?? '';
    pathname = window.parent?.location?.pathname ?? '';
    rawHash = window.parent?.location?.hash ?? '';
  } catch {
    // Suppress cross-origin security exceptions
    return;
  }

  const parentParams = getParentLocationParams();
  const searchParams = new URLSearchParams(search);

  // Seed searchParams with existing parent parameters from hash/search
  for (const [key, value] of parentParams.entries()) {
    if (value && !searchParams.has(key)) {
      searchParams.set(key, value);
    }
  }

  for (const [key, value] of Object.entries(urlParamsToSync)) {
    if (value) {
      searchParams.set(key, value);
    } else {
      searchParams.delete(key);
    }
  }

  for (const legacyKey of legacyParamsToDelete) {
    searchParams.delete(legacyKey);
  }

  const hash = cleanParentHash(rawHash);
  const queryString = searchParams.toString();
  const url = `${pathname}${queryString ? `?${queryString}` : ''}${hash}`;

  try {
    window.parent?.history?.replaceState({}, '', url);
  } catch (error: unknown) {
    console.error('Failed to sync URL parameters:', error);
  }
}

/**
 * Creates links to other XProf tools. Matches `DataServiceV2Interface`, which
 * this file cannot import without a dependency cycle.
 */
export interface ToolUrlCreator {
  createToolUrl(options: {
    toolName: string;
    sessionId: string;
    params: Record<string, string>;
  }): string;
}

/** A link to the Kernel Viewer. An empty `url` means that there is no link. */
export interface KernelViewerLink {
  readonly url: string;
  readonly tooltip: string;
}

/** The `KernelViewerLink` of ops that do not link to the Kernel Viewer. */
export const NO_KERNEL_VIEWER_LINK: KernelViewerLink = {url: '', tooltip: ''};

/** The session that a Kernel Viewer link opens. */
export interface KernelViewerSession {
  readonly sessionId: string;
  readonly dataService: ToolUrlCreator;
}

/** Options for `getKernelViewerLink`. */
export interface KernelViewerLinkOptions extends KernelViewerSession {
  /** HLO op name of the kernel. Without it, the link selects no kernel. */
  readonly kernelName?: string;
  /** HLO module of the kernel, with or without the "(<program id>)" suffix. */
  readonly hloModule?: string;
  readonly host?: string;
}

/** Sources of the HLO module names of the programs in an op profile. */
export interface HloModuleLookup {
  /** Root node, with program children when grouped by program or provenance. */
  readonly rootNode?: OpProfileNode;
  /** HLO modules of the session, as "<module name>(<program id>)". */
  readonly moduleList?: readonly string[];
}

/** Options for `getOpProfileKernelViewerLink`. */
export interface OpProfileKernelViewerLinkOptions
  extends KernelViewerSession,
    HloModuleLookup {
  readonly node?: OpProfileNode;
  readonly tags: readonly string[];
}

/** Returns `value` as a finite number, or `fallback` when blank or non-finite. */
export function parseFiniteNumber(value: unknown, fallback: number): number {
  if (value == null || (typeof value === 'string' && value.trim() === '')) {
    return fallback;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

/** Strips duplicate-group suffix, tuple index suffix, and leading '%' from an HLO op name. */
export function cleanHloOpName(opName?: string): string {
  return (opName || '')
    .trim()
    .replace(/ and its duplicate\(s\)$/, '')
    .replace(/\{[^}]*\}$/, '')
    .replace(/^%/, '')
    .trim();
}

/** Strips a trailing '(program_id)' suffix from an HLO module name. */
export function stripHloModuleProgramId(moduleName?: string): string {
  return (moduleName || '')
    .trim()
    .replace(/\(\d+\)$/, '')
    .trim();
}

/**
 * Extracts the trailing numeric program ID from an HLO module name formatted as
 * `<name>(<program_id>)`, or returns an empty string if absent.
 */
export function extractProgramIdFromHloModuleName(moduleName?: string): string {
  const match = (moduleName ?? '').trim().match(/\((\d+)\)$/);
  return match ? match[1] : '';
}

/**
 * Returns the bare HLO module name of the program with `programId`, from the
 * program nodes of `rootNode` or else from `moduleList`.
 */
export function resolveBareHloModuleName(
  programId: string,
  {rootNode, moduleList}: HloModuleLookup,
): string {
  if (!programId) {
    return '';
  }
  const programIdSuffix = `(${programId})`;
  const moduleName =
    rootNode?.children?.find((child) => child.name?.endsWith(programIdSuffix))
      ?.name ??
    moduleList?.find((module) => module.endsWith(programIdSuffix)) ??
    '';
  return stripHloModuleProgramId(moduleName);
}

/** Returns whether an op profile node is the custom-call category row. */
export function isCustomCallCategoryNode(node?: OpProfileNode): boolean {
  return !node?.xla && node?.name === 'custom-call';
}

/** Returns whether an op profile node is a pallas_call custom-call op. */
export function isPallasCustomCallNode(node?: OpProfileNode): boolean {
  if (node?.xla?.category !== 'custom-call') {
    return false;
  }
  return parseFrameworkOpType(node.xla.provenance).startsWith('pallas_call');
}

/**
 * Returns the link that opens `kernelName` in the Kernel Viewer, or
 * `NO_KERNEL_VIEWER_LINK` if the data service cannot create the URL.
 */
export function getKernelViewerLink({
  sessionId,
  dataService,
  kernelName,
  hloModule,
  host,
}: KernelViewerLinkOptions): KernelViewerLink {
  // TODO(jiyaz): Also pass the program ID once the Kernel Viewer accepts it.
  // The module and kernel names are not unique if a module is compiled more
  // than once, in which case the Kernel Viewer opens the first match.
  const params: Record<string, string> = {};
  if (kernelName) {
    params['kernel_name'] = kernelName;
  }
  const bareHloModule = stripHloModuleProgramId(hloModule);
  if (bareHloModule && bareHloModule !== 'default') {
    params['hlo_module'] = bareHloModule;
  }
  if (host && host !== 'default') {
    params['host'] = host;
  }
  const url = dataService.createToolUrl({
    toolName: KERNEL_VIEWER_TOOL_NAME,
    sessionId,
    params,
  });
  if (!url) {
    return NO_KERNEL_VIEWER_LINK;
  }
  const tooltip = kernelName
    ? KERNEL_SCHEDULE_TOOLTIP_PREFIX + kernelName
    : OPEN_KERNEL_VIEWER_LABEL;
  return {url, tooltip};
}

/**
 * Returns the Kernel Viewer link of a pallas_call custom-call op or of the
 * custom-call category node, if the session has the `LLO_DEBUG_TAG` tag.
 */
export function getOpProfileKernelViewerLink(
  options: OpProfileKernelViewerLinkOptions,
): KernelViewerLink {
  const {node, tags, sessionId, dataService} = options;
  if (!tags.includes(LLO_DEBUG_TAG)) {
    return NO_KERNEL_VIEWER_LINK;
  }
  if (isCustomCallCategoryNode(node)) {
    return getKernelViewerLink({sessionId, dataService});
  }
  if (!isPallasCustomCallNode(node)) {
    return NO_KERNEL_VIEWER_LINK;
  }
  const expression = node?.xla?.expression ?? '';
  const expressionOpName = expression.includes('=')
    ? cleanHloOpName(expression.split('=')[0])
    : '';
  const kernelName = expressionOpName || cleanHloOpName(node?.name);
  if (!kernelName) {
    return NO_KERNEL_VIEWER_LINK;
  }
  return getKernelViewerLink({
    sessionId,
    dataService,
    kernelName,
    hloModule: resolveBareHloModuleName(node?.xla?.programId ?? '', options),
  });
}

/**
 * Escapes HTML special characters in plain text before embedding in markup.
 */
export function escapeHtml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/**
 * Returns whether the global Google Charts loader (`google.charts`) is ready.
 */
export function isGoogleChartsLoaded(): boolean {
  return typeof google !== 'undefined' && !!google?.charts;
}

/**
 * Loads the Google Charts `packages`, then calls `onLoad` once they are ready.
 *
 * The app can boot before the loader script defines `google.charts` on slow
 * networks, so this polls every 100ms until it does. Returns a function that
 * stops polling and skips `onLoad`, for components to call when destroyed.
 */
export function loadGoogleChartPackages(
  packages: string[],
  onLoad: () => void,
): () => void {
  let cancelled = false;
  let retryTimer: ReturnType<typeof setTimeout> | undefined;
  const load = () => {
    if (!isGoogleChartsLoaded()) {
      retryTimer = setTimeout(load, 100);
      return;
    }
    google.charts.safeLoad({'packages': packages});
    google.charts.setOnLoadCallback(() => {
      if (!cancelled) {
        onLoad();
      }
    });
  };
  load();
  return () => {
    cancelled = true;
    clearTimeout(retryTimer);
  };
}

/**
 * Resolves the active session ID from route and query parameter maps.
 *
 * Query parameters (`session_id`, `run`, `sessionId`) take precedence over
 * route parameters (`sessionId`, `run`) to match parent tool routing when
 * switching runs in-place, falling back to `fallbackSessionId`.
 */
export function getSessionIdFromParams(
  routeParams?: Readonly<Record<string, unknown>> | null,
  queryParams?: Readonly<Record<string, unknown>> | null,
  fallbackSessionId = '',
  sessionIdQueryKey = 'session_id',
): string {
  const candidates = [
    queryParams?.[sessionIdQueryKey],
    queryParams?.['run'],
    queryParams?.['sessionId'],
    routeParams?.['sessionId'],
    routeParams?.['run'],
  ];
  for (const candidate of candidates) {
    if (typeof candidate === 'string' && candidate) {
      return candidate;
    }
  }
  return fallbackSessionId;
}

/** Formats an unsuccessful HTTP response into a concise UI error detail. */
export async function formatFetchError(response: Response): Promise<string> {
  const contentType = response.headers.get('content-type') ?? '';
  const rawBody = contentType.toLowerCase().includes('text/html')
    ? ''
    : (await response.text()).trim();
  return rawBody
    ? escapeHtml(rawBody)
    : `HTTP ${response.status} ${response.statusText}`.trim();
}

/** Formats a thrown fetch exception into a concise UI error detail. */
export function formatFetchException(error: unknown): string {
  return error instanceof Error
    ? escapeHtml(error.message || error.name)
    : escapeHtml(String(error));
}

const MAX_HTTP_ERROR_DETAIL_LENGTH = 500;
const HTML_DOCUMENT_REGEX = /^\s*<(?:!doctype\b|html\b|head\b|body\b)/i;

/** Minimal structural shape of an HTTP error response. */
export interface HttpErrorLike {
  readonly status?: number;
  readonly statusText?: string;
  readonly message?: string;
  readonly url?: string | null;
  readonly error?: unknown;
  readonly headers?: {get(name: string): string | null} | null;
}

/**
 * Formats an HTTP error response into HTML-escaped banner markup shared by
 * data services.
 */
export function formatHttpErrorMessage(
  error: HttpErrorLike,
  requestUrl = '',
): string {
  if (error.status === 0) {
    return 'Request failed: Unable to get the profile data (network error).';
  }
  const displayUrl = resolveErrorUrlDisplay(error.url, requestUrl);
  const urlSuffix = displayUrl ? ` ${escapeHtml(displayUrl)}` : '';
  const message = escapeHtml(error.message ?? '');
  const status = escapeHtml(error.status != null ? String(error.status) : '');
  const statusText = escapeHtml(error.statusText ?? '');
  const detail = escapeHtml(extractHttpErrorDetail(error));
  return (
    `There was an error in the requested URL${urlSuffix}.<br><br>` +
    `<b>message:</b> ${message}<br>` +
    `<b>status:</b> ${status}<br>` +
    `<b>statusText:</b> ${statusText}<br>` +
    `<b>error:</b> ${detail}`
  );
}

function truncateErrorDetail(detail: string): string {
  if (detail.length <= MAX_HTTP_ERROR_DETAIL_LENGTH) {
    return detail;
  }
  return `${detail.slice(0, MAX_HTTP_ERROR_DETAIL_LENGTH)}...`;
}

function fallbackHttpErrorDetail(error: HttpErrorLike): string {
  const statusText = error.statusText?.trim();
  if (statusText && statusText.toUpperCase() !== 'OK') {
    return statusText;
  }
  if (error.status != null && error.status !== 0) {
    return `HTTP ${error.status}`;
  }
  return error.message?.trim() || 'Unknown error';
}

function hasBinaryControlChars(text: string): boolean {
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (
      (code < 0x20 && code !== 0x09 && code !== 0x0a && code !== 0x0d) ||
      code === 0x7f
    ) {
      return true;
    }
  }
  return false;
}

function extractTextFromStringError(raw: string, fallback: string): string {
  const trimmed = raw.trim();
  if (!trimmed || HTML_DOCUMENT_REGEX.test(trimmed)) {
    return fallback;
  }
  if (trimmed.startsWith('{')) {
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (parsed != null && typeof parsed === 'object') {
        return (
          extractTextFromObjectError(parsed as Record<string, unknown>) ??
          fallback
        );
      }
    } catch {
      // Not JSON; use text directly.
    }
  }
  return truncateErrorDetail(trimmed);
}

function extractTextFromObjectError(
  body: Record<string, unknown>,
): string | null {
  const nestedError = body['error'];
  if (nestedError != null && typeof nestedError === 'object') {
    const nestedMessage = (nestedError as Record<string, unknown>)['message'];
    if (typeof nestedMessage === 'string' && nestedMessage.trim()) {
      return truncateErrorDetail(nestedMessage.trim());
    }
  }
  if (typeof nestedError === 'string' && nestedError.trim()) {
    return truncateErrorDetail(nestedError.trim());
  }
  const message = body['message'];
  if (typeof message === 'string' && message.trim()) {
    return truncateErrorDetail(message.trim());
  }
  try {
    const serialized = JSON.stringify(body);
    if (serialized && serialized !== '{}') {
      return truncateErrorDetail(serialized);
    }
  } catch {
    // Ignore serialization errors (e.g. circular references).
  }
  return null;
}

function extractHttpErrorDetail(error: HttpErrorLike): string {
  const fallback = fallbackHttpErrorDetail(error);
  const contentType = error.headers?.get('content-type') ?? '';
  if (contentType.toLowerCase().includes('text/html')) {
    return fallback;
  }

  const body = error.error;
  if (body == null) {
    return fallback;
  }
  if (typeof body === 'string') {
    return extractTextFromStringError(body, fallback);
  }
  if (body instanceof ArrayBuffer || ArrayBuffer.isView(body)) {
    if (typeof TextDecoder !== 'undefined') {
      try {
        const decoded = new TextDecoder('utf-8', {fatal: true}).decode(body);
        if (!hasBinaryControlChars(decoded)) {
          return extractTextFromStringError(decoded, fallback);
        }
      } catch {
        // Fall back to binary summary.
      }
    }
    return body.byteLength > 0
      ? `Binary error response (${body.byteLength} bytes)`
      : fallback;
  }
  if (typeof Blob !== 'undefined' && body instanceof Blob) {
    return body.size > 0
      ? `Binary error response (${body.size} bytes)`
      : fallback;
  }
  if (body instanceof Error) {
    return body.message.trim()
      ? truncateErrorDetail(body.message.trim())
      : fallback;
  }
  if (typeof ProgressEvent !== 'undefined' && body instanceof ProgressEvent) {
    return fallback;
  }
  if (typeof body === 'object') {
    const extracted = extractTextFromObjectError(
      body as Record<string, unknown>,
    );
    return extracted ?? fallback;
  }
  return truncateErrorDetail(String(body));
}

function resolveErrorUrlDisplay(
  errorUrl: string | null | undefined,
  requestUrl: string,
): string {
  const rawUrl = errorUrl || requestUrl;
  if (!rawUrl) {
    return '';
  }
  try {
    const origin = typeof window !== 'undefined' ? window.location?.origin : '';
    const base = origin && origin !== 'null' ? origin : 'http://localhost';
    const parsed = new URL(rawUrl, base);
    return parsed.pathname + parsed.search;
  } catch {
    return rawUrl;
  }
}

/**
 * Creates a session ID resolver that skips repeated route params.
 *
 * Components combine route and query params, so every query param change
 * arrives with the latest route params again. If those repeated route params
 * counted, they would undo a session that a query param selected earlier. The
 * resolver uses the route session only on the first call and when it changes;
 * a query session always wins. It remembers the last route session, so each
 * component needs its own resolver.
 */
export function createSessionIdResolver(
  sessionIdQueryKey = 'session_id',
): (
  routeParams: Readonly<Record<string, unknown>> | null | undefined,
  queryParams: Readonly<Record<string, unknown>> | null | undefined,
  fallbackSessionId: string,
) => string {
  let lastRouteSessionId: string | undefined;
  return (routeParams, queryParams, fallbackSessionId) => {
    const routeSessionId = getSessionIdFromParams(routeParams);
    const routeSessionChanged = routeSessionId !== lastRouteSessionId;
    lastRouteSessionId = routeSessionId;
    return getSessionIdFromParams(
      routeSessionChanged ? routeParams : undefined,
      queryParams,
      fallbackSessionId,
      sessionIdQueryKey,
    );
  };
}

/**
 * Resolves the host parameter, clearing a carried-over host on session change.
 */
export function resolveHostFromParams(
  queryParams: Readonly<Record<string, unknown>> | null | undefined,
  prevSessionId: string,
  nextSessionId: string,
  currentHost: string,
): string {
  const host = queryParams?.['host'];
  if (typeof host === 'string') {
    return host;
  }
  return prevSessionId && nextSessionId !== prevSessionId ? '' : currentHost;
}
/**
 * The following comment is used to pin this file to prettier version 3.6.2
 * Please do not remove this comment block and ensure it remains at the end of the file.
 * See go/prettier_upgrade_pinning for more details.
 */
// g3-format-v_3_6_2
