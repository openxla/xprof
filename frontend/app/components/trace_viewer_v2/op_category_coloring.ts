/**
 * Helpers for mapping HLO Op Stats categories onto Trace Viewer v2's five
 * semantic op-category color slots and building its compact inline legend.
 */

import {getStoredFeatureFlag} from './feature_flags';

/** Feature flag ID and URL query parameter for semantic op-category coloring. */
export const OP_CATEGORY_COLORING_FLAG_ID = 'enable_op_category_coloring';

/**
 * Numeric op-category IDs matching `traceviewer::OpCategory` in
 * `color/op_category_colors.h`.
 */
export enum OpCategoryId {
  COMPUTE = 0,
  COLLECTIVES = 1,
  DATA_MOVEMENT = 2,
  WAITING = 3,
  OTHER = 4,
}

/** Single swatch entry shown in the compact XLA Ops category legend. */
export interface OpCategoryLegendItem {
  readonly id: OpCategoryId;
  readonly label: string;
  readonly color: string;
}

/** Parallel arrays passed directly to WASM `SetOpNameCategories`. */
export interface OpNameCategoryMapping {
  readonly opNames: readonly string[];
  readonly categoryIds: readonly OpCategoryId[];
}

const OP_CATEGORY_LABELS: readonly string[] = [
  'Compute',
  'Collectives',
  'Data movement',
  'Waiting',
  'Other',
];

const DARK_PALETTE_NAMES: ReadonlySet<string> = new Set([
  'Material',
  'Dracula',
  'Monokai',
  'Solarized Dark',
]);

const OTHER_EXACT_CATEGORIES: ReadonlySet<string> = new Set([
  '',
  'no category',
  'unknown',
  'while',
  'call',
  'conditional',
  'after-all',
]);

const WAITING_EXACT_CATEGORIES: ReadonlySet<string> = new Set([
  'infeed',
  'outfeed',
  'host send',
  'host send-done',
  'host recv',
  'host recv-done',
  'async-done',
  'megacore fusion',
]);

const COLLECTIVE_SUBSTRINGS: readonly string[] = [
  'all-reduce',
  'all-gather',
  'all-to-all',
  'reduce-scatter',
  'collective-permute',
];

const COLLECTIVE_EXACT_CATEGORIES: ReadonlySet<string> = new Set([
  'send',
  'recv',
  'send-start',
  'recv-start',
]);

const DATA_MOVEMENT_EXACT_CATEGORIES: ReadonlySet<string> = new Set([
  'data formatting',
  'copy',
  'copy-start',
  'reshape',
  'transpose',
  'dma',
]);

/**
 * Resolves whether op-category coloring is enabled. Explicit URL query
 * parameters (`?enable_op_category_coloring=true|false`) override the
 * persisted feature flag value.
 */
export function resolveOpCategoryColoringEnabled(
  queryParam: string | null | undefined,
  storedEnabled: boolean = getStoredFeatureFlag(OP_CATEGORY_COLORING_FLAG_ID),
): boolean {
  if (queryParam === 'true') {
    return true;
  }
  if (queryParam === 'false') {
    return false;
  }
  return storedEnabled;
}

/** Returns true if `paletteName` is one of the built-in dark presets. */
export function isDarkTracePaletteName(paletteName: string): boolean {
  return DARK_PALETTE_NAMES.has(paletteName);
}

/**
 * Maps an XProf HLO op category string to one of the five semantic op
 * categories. Waiting is evaluated before Collectives and Data movement so
 * `*-done` and host transfer wait categories are never misclassified.
 */
export function classifyHloOpCategory(rawCategory: string): OpCategoryId {
  const normalized = rawCategory.trim().toLowerCase();
  if (OTHER_EXACT_CATEGORIES.has(normalized)) {
    return OpCategoryId.OTHER;
  }
  if (
    WAITING_EXACT_CATEGORIES.has(normalized) ||
    normalized.endsWith('-done') ||
    normalized.endsWith(' done') ||
    normalized.includes('infeed') ||
    normalized.includes('outfeed')
  ) {
    return OpCategoryId.WAITING;
  }
  if (
    COLLECTIVE_EXACT_CATEGORIES.has(normalized) ||
    COLLECTIVE_SUBSTRINGS.some((token) => normalized.includes(token))
  ) {
    return OpCategoryId.COLLECTIVES;
  }
  if (
    DATA_MOVEMENT_EXACT_CATEGORIES.has(normalized) ||
    normalized.includes('data formatting') ||
    normalized.includes('copy-start') ||
    normalized.includes('dma') ||
    normalized.startsWith('copy ') ||
    normalized.startsWith('reshape ') ||
    normalized.startsWith('transpose ')
  ) {
    return OpCategoryId.DATA_MOVEMENT;
  }
  return OpCategoryId.COMPUTE;
}

/**
 * Builds the five compact legend items from the `#rrggbb` strings returned by
 * WASM `GetOpCategoryLegendColors()`. Returns an empty array when `wasmColors`
 * is missing, does not contain all five categories, or has an empty entry.
 */
export function buildOpCategoryLegendItems(
  wasmColors?: readonly string[] | null,
): readonly OpCategoryLegendItem[] {
  if (
    wasmColors == null ||
    wasmColors.length !== OP_CATEGORY_LABELS.length ||
    wasmColors.some((color) => !color)
  ) {
    return [];
  }
  return OP_CATEGORY_LABELS.map((label, index) => ({
    id: index as OpCategoryId,
    label,
    color: wasmColors[index],
  }));
}

interface ParsedRow {
  readonly c?: readonly unknown[];
}

interface ParsedTable {
  readonly cols: readonly unknown[];
  readonly rows: readonly unknown[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function unwrapHloStatsTable(data: unknown): ParsedTable | null {
  const candidate = Array.isArray(data) ? data[0] : data;
  if (!isRecord(candidate)) {
    return null;
  }
  const cols = candidate['cols'];
  const rows = candidate['rows'];
  if (!Array.isArray(cols) || !Array.isArray(rows)) {
    return null;
  }
  return {cols, rows};
}

function findColumnIndex(cols: readonly unknown[], columnId: string): number {
  for (let i = 0; i < cols.length; ++i) {
    const col = cols[i];
    if (isRecord(col) && col['id'] === columnId) {
      return i;
    }
  }
  return -1;
}

function readCellValue(row: ParsedRow, columnIndex: number): unknown {
  if (columnIndex < 0 || !Array.isArray(row.c)) {
    return undefined;
  }
  const cell = row.c[columnIndex];
  if (!isRecord(cell)) {
    return undefined;
  }
  return cell['v'];
}

function readNonNegativeNumber(value: unknown): number {
  if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
    return value;
  }
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isFinite(parsed) && parsed >= 0) {
      return parsed;
    }
  }
  return 0;
}

/**
 * Extracts a deduplicated op-name to semantic category mapping from an HLO Op
 * Stats `SimpleDataTable` response. When the same op name appears in multiple
 * modules with different categories, the category with higher accumulated self
 * time wins.
 */
export function extractOpNameCategoriesFromHloStats(
  data: unknown,
): OpNameCategoryMapping {
  const table = unwrapHloStatsTable(data);
  if (table === null) {
    return {opNames: [], categoryIds: []};
  }
  const opNameCol = findColumnIndex(table.cols, 'hlo_op_name');
  const categoryCol = findColumnIndex(table.cols, 'category');
  if (opNameCol < 0 || categoryCol < 0) {
    return {opNames: [], categoryIds: []};
  }
  const selfTimeCol = findColumnIndex(table.cols, 'total_self_time');
  const totalTimeCol = findColumnIndex(table.cols, 'total_time');
  const weightCol = selfTimeCol >= 0 ? selfTimeCol : totalTimeCol;

  // Map opName -> per-category accumulated self time (indexed by OpCategoryId).
  const weightsByOp = new Map<string, number[]>();
  for (const rawRow of table.rows) {
    if (!isRecord(rawRow)) {
      continue;
    }
    const row: ParsedRow = {
      c: Array.isArray(rawRow['c']) ? rawRow['c'] : undefined,
    };
    const rawName = readCellValue(row, opNameCol);
    if (typeof rawName !== 'string') {
      continue;
    }
    const opName = rawName.trim();
    if (opName === '') {
      continue;
    }
    const rawCategory = readCellValue(row, categoryCol);
    const categoryStr = typeof rawCategory === 'string' ? rawCategory : '';
    const categoryId = classifyHloOpCategory(categoryStr);
    const weight =
      weightCol >= 0
        ? Math.max(readNonNegativeNumber(readCellValue(row, weightCol)), 1e-6)
        : 1;

    let scores = weightsByOp.get(opName);
    if (scores === undefined) {
      scores = [0, 0, 0, 0, 0];
      weightsByOp.set(opName, scores);
    }
    scores[categoryId] += weight;
  }

  const opNames: string[] = [];
  const categoryIds: OpCategoryId[] = [];
  for (const [opName, scores] of weightsByOp.entries()) {
    let bestCategory = OpCategoryId.COMPUTE;
    let bestWeight = -1;
    for (let cat = 0; cat < scores.length; ++cat) {
      if (scores[cat] > bestWeight) {
        bestWeight = scores[cat];
        bestCategory = cat as OpCategoryId;
      }
    }
    opNames.push(opName);
    categoryIds.push(bestCategory);
  }
  return {opNames, categoryIds};
}
