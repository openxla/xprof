import {ChartClass} from 'org_xprof/frontend/app/common/interfaces/chart';
import {htmlEscape} from 'safevalues';

/** Configuration for formatting diff percentages and colors on a column range. */
export interface FormatDiffInfo {
  rangeMin?: number;
  rangeMax?: number;
  hasColor: boolean;
  isLargeBetter: boolean;
}

/** Configuration for formatting numeric values on a column range. */
export interface FormatValueInfo {
  rangeMin?: number;
  rangeMax?: number;
  multiplier: number;
  fixed: number;
  suffix: string;
}

interface MatchedColumn {
  oldIndex: number;
  newIndex: number;
  diffIndex: number;
  id: string;
  label: string;
  type: string;
}

const RANGE_MIN = 0;
const RANGE_MAX = 999;
const XNOR = (a: boolean, b: boolean): boolean => {
  return (a && b) || (!a && !b);
};

/**
 * Returns true if any cell filter references a column outside [0, numCols).
 */
export function hasInvalidCellFilter(
  filters: readonly google.visualization.DataTableCellFilter[] | undefined,
  numCols: number,
): boolean {
  if (!filters || filters.length === 0) {
    return false;
  }
  return filters.some(
    (filter) => filter.column < 0 || filter.column >= numCols,
  );
}

/**
 * Return the diffed pie-chart table based on category.
 */
export function computeCategoryDiffTable(
    groupView: google.visualization.DataView,
    baseGroupView: google.visualization.DataView,
    chart: ChartClass): google.visualization.DataTable|null {
  if (!groupView || !baseGroupView) {
    return null;
  }

  // Obtain a superset of categories, and the map from category to self time
  // in both baseline and current profiles.
  const categorySet = new Set();  // Assume set is unordered.
  const oldMap: {[key: string]: number} = {};
  const newMap: {[key: string]: number} = {};
  for (let i = 0; i < groupView.getNumberOfRows(); i++) {
    newMap[groupView.getValue(i, 0)] = groupView.getValue(i, 1);
    categorySet.add(groupView.getValue(i, 0));
  }
  for (let i = 0; i < baseGroupView.getNumberOfRows(); i++) {
    oldMap[baseGroupView.getValue(i, 0)] = baseGroupView.getValue(i, 1);
    categorySet.add(baseGroupView.getValue(i, 0));
  }

  // Initialize the oldTable and newTable with the superset of categories.
  const oldTable = new google.visualization.DataTable();
  for (let i = 0; i < baseGroupView.getNumberOfColumns(); i++) {
    oldTable.addColumn({
      'type': baseGroupView.getColumnType(i),
      'label': baseGroupView.getColumnLabel(i),
    });
  }
  oldTable.addRows(categorySet.size);
  let rowID = 0;
  for (const skey of categorySet.keys()) {
    oldTable.setCell(rowID, 0, skey);
    oldTable.setCell(rowID, 1, 0.0);
    rowID++;
  }
  const newTable = oldTable.clone();

  // Fill in the value in oldTable and newTable respectively.
  for (let i = 0; i < oldTable.getNumberOfRows(); i++) {
    if (oldTable.getValue(i, 0) in oldMap) {
      oldTable.setCell(i, 1, oldMap[oldTable.getValue(i, 0)]);
    }
  }
  for (let i = 0; i < newTable.getNumberOfRows(); i++) {
    if (newTable.getValue(i, 0) in newMap) {
      newTable.setCell(i, 1, newMap[newTable.getValue(i, 0)]);
    }
  }

  // Return the diffed pie-chart table.
  // tslint:disable-next-line:no-any
  return (chart as any)['computeDiff'](oldTable, newTable);
}

/**
 * Compute the stats difference between two tables. oldTable and newTable
 * need to be DataTable class, and function returns DataView class.
 * Columns are aligned by ID+type (falling back to label+type then index+type
 * for empty-ID columns), dropping mismatched columns; row counts can differ.
 * Column-index parameters (`referenceCol`, `comparisonCol`, `sortColumns`,
 * `hiddenColumns`, and `formatDiffInfo`/`formatValueInfo` ranges) are indexed
 * in `oldTable` column space, or in `newTable` column space only when
 * `oldTable` has 0 columns. Unmatched column indices are silently dropped, and
 * the returned `DataView` renumbers retained columns sequentially.
 * This function works for both main table and opType aggregation table.
 * @param oldTable Previous data table to be compared. It is used to calculate
 *        the difference from the new data table.
 * @param newTable Data table for current values. The increase or decrease is
 *        displayed based on this value.
 * @param referenceCol Input column index or composite list of column indices
 *        (in `oldTable` space, or `newTable` space if `oldTable` has 0
 *        columns) used to match rows between the old and new table.
 * @param comparisonCol Input column index (in `oldTable` space, or `newTable`
 *        space if `oldTable` has 0 columns) whose diff value will be appended
 *        as a new column in the merged table and used for sorting by default.
 * @param addColumnType The type of an additional column at the end for sorting
 *        purpose.
 * @param addColumnLabel The label of an additional column at the end for
 *        sorting purpose.
 * @param sortColumns Input column sort specs (in `oldTable` space, or
 *        `newTable` space if `oldTable` has 0 columns); unmatched columns are
 *        omitted.
 * @param hiddenColumns Input column indices to hide (in `oldTable` space, or
 *        `newTable` space if `oldTable` has 0 columns); unmatched columns are
 *        omitted.
 * @param formatDiffInfo Define hasColor and isLargeBetter for input column
 *        index ranges (in `oldTable` space, or `newTable` space if `oldTable`
 *        has 0 columns). If all values are true in 8 and false in all other
 *        ranges, it can be defined as follows. If rangeMin is not defined, 0
 *        is used. If rangeMax is not defined, 999 is used.
 *        [
 *          {
 *            rangeMax: 7,
 *            hasColor: false,
 *            isLargeBetter: false,
 *          },
 *          {
 *            rangeMin: 8,
 *            rangeMax: 8,
 *            hasColor: true,
 *            isLargeBetter: true,
 *          },
 *          {
 *            rangeMin: 9,
 *            hasColor: true,
 *            isLargeBetter: false,
 *          },
 *        ]
 * @param formatValueInfo Defines multiplier, fixed, and suffix for input
 *        column index ranges (in `oldTable` space, or `newTable` space if
 *        `oldTable` has 0 columns). For example, column 0 multiplies by 100,
 *        removes the decimal point, and adds a % sign. The remaining columns
 *        are displayed up to two decimal places. In this case, it is defined
 *        as follows. If rangeMin is not defined, 0 is used. If rangeMax is not
 *        defined, 999 is used.
 *        [
 *          {
 *            rangeMin: 0,
 *            rangeMax: 0,
 *            multiplier: 100,
 *            fixed: 0,
 *            suffix: '%',
 *          },
 *          {
 *            rangeMin: 1,
 *            multiplier: 1,
 *            fixed: 2,
 *            suffix: '',
 *          },
 *        ]
 */
export function computeDiffTable(
    oldTable: google.visualization.DataTable,
    newTable: google.visualization.DataTable, referenceCol: number|number[],
    comparisonCol: number, addColumnType: string, addColumnLabel: string,
    sortColumns: google.visualization.SortByColumn[], hiddenColumns: number[],
    formatDiffInfo: FormatDiffInfo[],
    formatValueInfo: FormatValueInfo[]): google.visualization.DataView {
  const matchedColumns = matchColumns(oldTable, newTable);
  const colsCount = matchedColumns.length;
  const diffTable = new google.visualization.DataTable();
  if (colsCount === 0) return new google.visualization.DataView(diffTable);
  for (const col of matchedColumns) {
    diffTable.addColumn(col.type, htmlEscape(col.label).toString(), col.id);
  }
  // Add additional column at the end for sorting purpose.
  diffTable.addColumn(addColumnType, htmlEscape(addColumnLabel).toString());
  const oldColsCount = Math.max(0, oldTable.getNumberOfColumns());
  diffTable.addRows(effectiveRowCount(oldTable) + effectiveRowCount(newTable));

  // Merge sort and diff the oldTable and newTable based on reference columns.
  const numDiffRows = mergeSortTables(
    diffTable,
    oldTable,
    newTable,
    referenceCol,
    comparisonCol,
    formatDiffInfo,
    formatValueInfo,
    matchedColumns,
  );

  const byInputCol = indexByInputColumn(matchedColumns, oldColsCount);

  // Hide the empty rows, and the last column in diffTable.
  const diffView = new google.visualization.DataView(diffTable);
  if (numDiffRows > 0) {
    diffView.setRows(0, numDiffRows - 1);
    const mappedSort = sortColumns.flatMap((s) => {
      const m = byInputCol.get(s.column);
      return m ? [{...s, column: m.diffIndex}] : [];
    });
    mappedSort.push({column: colsCount, desc: true});
    diffView.setRows(diffView.getSortedRows(mappedSort));
  }

  const mappedHidden = hiddenColumns.flatMap((c) => {
    const m = byInputCol.get(c);
    return m ? [m.diffIndex] : [];
  });
  mappedHidden.push(colsCount);
  diffView.hideColumns(mappedHidden);

  return diffView;
}

function effectiveRowCount(table: google.visualization.DataTable): number {
  return table.getNumberOfColumns() > 0
    ? Math.max(0, table.getNumberOfRows())
    : 0;
}

function indexByInputColumn(
  columns: MatchedColumn[],
  oldColsCount: number,
): Map<number, MatchedColumn> {
  const byInputCol = new Map<number, MatchedColumn>();
  for (const col of columns) {
    byInputCol.set(oldColsCount > 0 ? col.oldIndex : col.newIndex, col);
  }
  return byInputCol;
}

/**
 * Aligns columns between oldTable and newTable using column intersection.
 * Non-empty IDs match by ID+type; empty IDs fall back to label+type then
 * index+type. If one table has 0 columns, all columns of the other are kept.
 */
function matchColumns(
    oldTable: google.visualization.DataTable,
    newTable: google.visualization.DataTable): MatchedColumn[] {
  const oldColsCount = Math.max(0, oldTable.getNumberOfColumns());
  const newColsCount = Math.max(0, newTable.getNumberOfColumns());
  if (oldColsCount === 0 || newColsCount === 0) {
    const src = oldColsCount > 0 ? oldTable : newTable;
    const count = Math.max(oldColsCount, newColsCount);
    const matched: MatchedColumn[] = [];
    for (let i = 0; i < count; i++) {
      matched.push({
        oldIndex: oldColsCount > 0 ? i : -1,
        newIndex: oldColsCount > 0 ? -1 : i,
        diffIndex: i,
        id: src.getColumnId(i) || '',
        label: src.getColumnLabel(i) || '',
        type: src.getColumnType(i) || '',
      });
    }
    return matched;
  }

  const usedNewCols = new Set<number>();
  const matchedByOldIndex = new Array<number>(oldColsCount).fill(-1);
  // Pass 1: match by ID+type or non-empty label+type across all columns first
  // so index fallback cannot steal a column belonging to a later label match.
  for (let oldIndex = 0; oldIndex < oldColsCount; oldIndex++) {
    const id = oldTable.getColumnId(oldIndex) || '';
    const label = oldTable.getColumnLabel(oldIndex) || '';
    const type = oldTable.getColumnType(oldIndex) || '';
    for (let j = 0; j < newColsCount; j++) {
      if (usedNewCols.has(j) || newTable.getColumnType(j) !== type) continue;
      const newId = newTable.getColumnId(j) || '';
      if (
        id
          ? newId === id
          : !newId && label && newTable.getColumnLabel(j) === label
      ) {
        matchedByOldIndex[oldIndex] = j;
        usedNewCols.add(j);
        break;
      }
    }
  }
  // Pass 2: index+type fallback for remaining unmatched empty-ID columns.
  for (let oldIndex = 0; oldIndex < oldColsCount; oldIndex++) {
    if (matchedByOldIndex[oldIndex] !== -1) continue;
    const id = oldTable.getColumnId(oldIndex) || '';
    const type = oldTable.getColumnType(oldIndex) || '';
    if (
      !id &&
      oldIndex < newColsCount &&
      !usedNewCols.has(oldIndex) &&
      !newTable.getColumnId(oldIndex) &&
      newTable.getColumnType(oldIndex) === type
    ) {
      matchedByOldIndex[oldIndex] = oldIndex;
      usedNewCols.add(oldIndex);
    }
  }
  const matched: MatchedColumn[] = [];
  for (let oldIndex = 0; oldIndex < oldColsCount; oldIndex++) {
    const newIndex = matchedByOldIndex[oldIndex];
    if (newIndex === -1) continue;
    matched.push({
      oldIndex,
      newIndex,
      diffIndex: matched.length,
      id: oldTable.getColumnId(oldIndex) || '',
      label: oldTable.getColumnLabel(oldIndex) || '',
      type: oldTable.getColumnType(oldIndex) || '',
    });
  }
  return matched;
}

function compareReferenceTuples(
    oldTable: google.visualization.DataTable, oldRow: number,
    oldRefCols: number[], newTable: google.visualization.DataTable,
    newRow: number, newRefCols: number[]): number {
  const len = Math.min(oldRefCols.length, newRefCols.length);
  for (let i = 0; i < len; i++) {
    const oldVal = oldTable.getValue(oldRow, oldRefCols[i]);
    const newVal = newTable.getValue(newRow, newRefCols[i]);
    if (oldVal == null && newVal == null) continue;
    if (oldVal == null) return -1;
    if (newVal == null) return 1;
    if (oldVal < newVal) return -1;
    if (newVal < oldVal) return 1;
  }
  return 0;
}

function writeDiffRow(
  diffTable: google.visualization.DataTable,
  rowIndex: number,
  columns: MatchedColumn[],
  oldTable: google.visualization.DataTable,
  oldRow: number,
  newTable: google.visualization.DataTable,
  newRow: number,
  formatDiffInfo: FormatDiffInfo[],
  formatValueInfo: FormatValueInfo[],
) {
  const hasOld = oldRow >= 0;
  const hasNew = newRow >= 0;
  for (const col of columns) {
    const canReadOld = hasOld && col.oldIndex >= 0;
    const canReadNew = hasNew && col.newIndex >= 0;
    const inputCol = col.oldIndex >= 0 ? col.oldIndex : col.newIndex;
    if (inputCol !== 0 && col.type === 'number') {
      const baseVal =
        (canReadOld ? oldTable.getValue(oldRow, col.oldIndex) : 0) ?? 0;
      const newVal =
        (canReadNew ? newTable.getValue(newRow, col.newIndex) : 0) ?? 0;
      diffTable.setCell(
        rowIndex,
        col.diffIndex,
        baseVal,
        htmlEscape(
          functions.formatValue(baseVal, inputCol, formatValueInfo),
        ).toString() +
          functions.formatDiff(
            newVal - baseVal,
            baseVal,
            inputCol,
            formatDiffInfo,
            formatValueInfo,
          ),
      );
    } else {
      const val = canReadOld
        ? oldTable.getValue(oldRow, col.oldIndex)
        : canReadNew
          ? newTable.getValue(newRow, col.newIndex)
          : null;
      if (typeof val === 'string') {
        diffTable.setCell(
          rowIndex,
          col.diffIndex,
          val,
          htmlEscape(val).toString(),
        );
      } else {
        diffTable.setCell(rowIndex, col.diffIndex, val);
      }
    }
  }
}

/**
 * Sorts oldTable and newTable by referenceCol and fills their differences into
 * diffTable, writing comparisonCol's delta into the trailing sort column.
 */
function mergeSortTables(
    diffTable: google.visualization.DataTable,
    oldTable: google.visualization.DataTable,
    newTable: google.visualization.DataTable, referenceCol: number|number[],
    comparisonCol: number, formatDiffInfo: FormatDiffInfo[],
    formatValueInfo: FormatValueInfo[],
    matchedColumns?: MatchedColumn[]): number {
  const columns = matchedColumns ?? matchColumns(oldTable, newTable);
  const colsCount = columns.length;
  if (colsCount === 0) return 0;

  const oldColsCount = Math.max(0, oldTable.getNumberOfColumns());
  const byInputCol = indexByInputColumn(columns, oldColsCount);

  const refCols = Array.isArray(referenceCol) ? referenceCol : [referenceCol];
  const oldRefCols: number[] = [];
  const newRefCols: number[] = [];
  for (const ref of refCols) {
    const matched = byInputCol.get(ref);
    if (matched && matched.oldIndex >= 0) oldRefCols.push(matched.oldIndex);
    if (matched && matched.newIndex >= 0) newRefCols.push(matched.newIndex);
  }
  const hasFullKey =
    refCols.length > 0 &&
    oldRefCols.length === refCols.length &&
    newRefCols.length === refCols.length;

  const oldSize = effectiveRowCount(oldTable);
  const newSize = effectiveRowCount(newTable);
  const sortBy = (table: google.visualization.DataTable, cols: number[]) => {
    if (cols.length === 1) {
      table.sort({column: cols[0], desc: false});
    } else if (cols.length > 1) {
      table.sort(cols.map((column) => ({column, desc: false})));
    }
  };
  if (oldSize > 0) sortBy(oldTable, oldRefCols);
  if (newSize > 0) sortBy(newTable, newRefCols);

  const compMatched = byInputCol.get(comparisonCol);
  const oldCompCol = compMatched?.oldIndex ?? -1;
  const newCompCol = compMatched?.newIndex ?? -1;

  let rowIndex = 0;
  for (let oldRow = 0, newRow = 0; oldRow < oldSize || newRow < newSize;
       rowIndex++) {
    const cmp = oldRow < oldSize && newRow < newSize ?
        (hasFullKey ?
             compareReferenceTuples(
                 oldTable, oldRow, oldRefCols, newTable, newRow, newRefCols) :
             -1) :
        (oldRow < oldSize ? -1 : 1);
    const useOld = cmp <= 0;
    const useNew = cmp >= 0;
    writeDiffRow(
        diffTable, rowIndex, columns, oldTable, useOld ? oldRow : -1, newTable,
        useNew ? newRow : -1, formatDiffInfo, formatValueInfo);
    const oldCompVal =
      (useOld && oldCompCol >= 0 ? oldTable.getValue(oldRow, oldCompCol) : 0) ??
      0;
    const newCompVal =
      (useNew && newCompCol >= 0 ? newTable.getValue(newRow, newCompCol) : 0) ??
      0;
    diffTable.setCell(rowIndex, colsCount, newCompVal - oldCompVal);
    if (useOld) oldRow++;
    if (useNew) newRow++;
  }
  return rowIndex;
}

/**
 * Format value based on table column index.
 */
function formatValue(
    val: number, col: number, formatValueInfo: FormatValueInfo[]): string {
  for (const info of formatValueInfo) {
    const rangeMin = info.rangeMin ?? RANGE_MIN;
    const rangeMax = info.rangeMax ?? RANGE_MAX;
    if (col >= rangeMin && col <= rangeMax) {
      return (val * info.multiplier).toFixed(info.fixed) + info.suffix;
    }
  }
  return '';
}

/**
 * Format diff value.
 */
function formatDiff(
    diffVal: number, baseVal: number, colIndex: number,
    formatDiffInfo: FormatDiffInfo[],
    formatValueInfo: FormatValueInfo[] = []): string {
  for (const info of formatDiffInfo) {
    const rangeMin = info.rangeMin ?? RANGE_MIN;
    const rangeMax = info.rangeMax ?? RANGE_MAX;
    if (colIndex >= rangeMin && colIndex <= rangeMax) {
      return formatDiffWithColor(
          diffVal, baseVal, info.hasColor, info.isLargeBetter, colIndex,
          formatValueInfo);
    }
  }
  return '';
}

/**
 * Format diff value with color.
 */
function formatDiffWithColor(
    dividend: number, divisor: number, hasColor: boolean,
    isLargeBetter: boolean, colIndex = -1,
    formatValueInfo: FormatValueInfo[] = []): string {
  if (!Number.isFinite(dividend) || !Number.isFinite(divisor)) return '';
  // If dividend is 0, return 0.
  if (dividend === 0) return '<font color="grey">(0)</font>';

  let color: 'grey' | 'green' | 'red' | 'black';
  if (hasColor) {
    color = XNOR(dividend > 0, isLargeBetter) ? 'green' : 'red';
  } else {
    color = 'black';
  }

  let str: string;
  if (divisor === 0) {
    // If divisor is 0, format the delta using column rules.
    const formatted = formatValue(
      Math.abs(dividend),
      colIndex,
      formatValueInfo,
    );
    str = `(${dividend > 0 ? '+' : '-'}${
      formatted || Math.abs(dividend).toFixed(1)
    })`;
  } else {
    str = dividend > 0 ? '(+' : '(';
    str += ((dividend / Math.abs(divisor)) * 100).toFixed(0) + '%)';
  }

  return `<font color="${color}">${htmlEscape(str).toString()}</font>`;
}

/**
 * Return the diffed pie-chart table based on category.
 */
export function computePivotTable(
    dataTable: google.visualization.DataTable, columnLabel: string,
    rowLabel: string, valueLabel: string, newColumnLabel: string,
    sortByValue: boolean): google.visualization.DataTable|null {
  if (!dataTable) {
    return null;
  }

  const columnIndex = dataTable.getColumnIndex(columnLabel);
  const rowIndex = dataTable.getColumnIndex(rowLabel);
  const valueIndex = dataTable.getColumnIndex(valueLabel);

  if (sortByValue) {
    // Set sort columns
    dataTable.sort({column: valueIndex, desc: true});
  }

  // Creates pivotTable based on dataTable. The pivot table has one row for
  // each rowLabel column and one column for each columnLabel column.
  const pivotTable = new google.visualization.DataTable();
  pivotTable.addColumn('string', newColumnLabel);
  const columnValues = dataTable.getDistinctValues(columnIndex);
  const columnValuesMap = new Map<string, number>();
  columnValues.forEach(columnValue => {
    columnValuesMap.set(columnValue, pivotTable.getNumberOfColumns());
    pivotTable.addColumn('number', columnValue);
  });
  const rowValues = dataTable.getDistinctValues(rowIndex);
  const rowValuesMap = new Map<string, number>();
  rowValues.forEach(rowValue => {
    const row = pivotTable.getNumberOfRows();
    rowValuesMap.set(rowValue, row);
    pivotTable.addRow();
    pivotTable.setValue(row, 0, rowValue);
  });
  const numRows = dataTable.getNumberOfRows();
  for (let i = 0; i < numRows; ++i) {
    const rowValue = dataTable.getValue(i, rowIndex) as string;
    const columnValue = dataTable.getValue(i, columnIndex) as string;
    const value = dataTable.getValue(i, valueIndex);
    pivotTable.setValue(
        rowValuesMap.get(rowValue)!, columnValuesMap.get(columnValue)!, value);
  }

  return pivotTable;
}

/**
 * Create a group table with a group column and a value column.
 * @param dataTable The data table to be changed to a group.
 * @param filters Filters on the data to be displayed.
 * @param gColumn The column index to group the data.
 * @param vColumn The column index that has data value.
 * @param showSingleGroup If false, no data will be returned if only 1 group
 *     exists.
 */
export function computeGroupView(
    dataTable: google.visualization.DataTable,
    filters: google.visualization.DataTableCellFilter[], gColumn: number,
    vColumn: number,
    showSingleGroup: boolean = true): google.visualization.DataView {
  const numberFormatter =
      new google.visualization.NumberFormat({'fractionDigits': 0});
  const dataView = new google.visualization.DataView(dataTable);

  if (filters && filters.length > 0) {
    dataView.setRows(dataView.getFilteredRows(filters));
  }

  const dataGroup = google.visualization.data.group(
      dataView, [gColumn], [{
        'column': vColumn,
        'aggregation': google.visualization.data.sum,
        'type': 'number',
      }]);
  if (!showSingleGroup && dataGroup.getNumberOfRows() === 1) {
    dataGroup.removeRow(0);
  }
  dataGroup.sort({column: 1, desc: true});
  numberFormatter.format(dataGroup, 1);
  return new google.visualization.DataView(dataGroup);
}

/**
 * Export object used for testing dependency injection
 * So formatValue and formatDiff can be spyed
 */
export const functions = {
  formatValue,
  formatDiff,
  mergeSortTables,
};
