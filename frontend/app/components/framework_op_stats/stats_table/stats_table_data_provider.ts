import {EventEmitter} from '@angular/core';
import {ChartClass, ChartOptions} from 'org_xprof/frontend/app/common/interfaces/chart';
import {FrameworkOpStatsData, SimpleDataTable} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {DefaultDataProvider} from 'org_xprof/frontend/app/components/chart/default_data_provider';
import {computeDiffTable, FormatValueInfo} from 'org_xprof/frontend/app/components/chart/table_utils';

declare interface SortEvent {
  column: number;
  ascending: boolean;
}

// Column indices in the post-processed DataTable (after preProcessDataTable()
// inserts the Rank column at index 1).
const DATA_TABLE_RANK_INDEX = 1;
const DATA_TABLE_DEVICE_PERCENT_INDEX = 10;
const DATA_TABLE_CUMULATIVE_DEVICE_PERCENT_INDEX = 11;
const DATA_TABLE_HOST_PERCENT_INDEX = 12;
const DATA_TABLE_CUMULATIVE_HOST_PERCENT_INDEX = 13;
const DATA_VIEW_CUMULATIVE_DEVICE_PERCENT_INDEX = 10;
const DATA_VIEW_CUMULATIVE_HOST_PERCENT_INDEX = 12;

// Column indices in the raw server DataTable schema produced by
// TfStatsToDataTable (before preProcessDataTable() inserts Rank at index 1):
//   0-8:  rank, identity strings (host_or_device, type, operation),
//         occurrences, and microsecond time metrics ending at avg_self_time.
//   9-12: device and host self-time percentage columns.
//   13+:  roofline/throughput metrics starting at measured_flop_rate, followed
//         by optional gpu_tensorcore_utilization and trailing string columns.
const RAW_FIRST_COLUMN_INDEX = 0;
const RAW_AVG_SELF_TIME_COLUMN_INDEX = 8;
const RAW_PERCENT_COLUMNS_START_INDEX = 9;
const RAW_PERCENT_COLUMNS_END_INDEX = 12;
const RAW_FIRST_ROOFLINE_COLUMN_INDEX = 13;

const MAXIMUM_ROWS = 1000;
const MINIMUM_ROWS = 20;

function buildDiffFormatValueInfo(gpuTcCol: number): FormatValueInfo[] {
  const formatValueInfo: FormatValueInfo[] = [
    {
      rangeMin: RAW_FIRST_COLUMN_INDEX,
      rangeMax: RAW_AVG_SELF_TIME_COLUMN_INDEX,
      multiplier: 1,
      fixed: 0,
      suffix: '',
    },
    {
      rangeMin: RAW_PERCENT_COLUMNS_START_INDEX,
      rangeMax: RAW_PERCENT_COLUMNS_END_INDEX,
      multiplier: 100,
      fixed: 1,
      suffix: '%',
    },
  ];
  if (gpuTcCol >= RAW_FIRST_ROOFLINE_COLUMN_INDEX) {
    if (gpuTcCol > RAW_FIRST_ROOFLINE_COLUMN_INDEX) {
      formatValueInfo.push({
        rangeMin: RAW_FIRST_ROOFLINE_COLUMN_INDEX,
        rangeMax: gpuTcCol - 1,
        multiplier: 1,
        fixed: 1,
        suffix: '',
      });
    }
    formatValueInfo.push(
      {
        rangeMin: gpuTcCol,
        rangeMax: gpuTcCol,
        multiplier: 100,
        fixed: 1,
        suffix: '%',
      },
      {rangeMin: gpuTcCol + 1, multiplier: 1, fixed: 1, suffix: ''},
    );
  } else {
    formatValueInfo.push({
      rangeMin: RAW_FIRST_ROOFLINE_COLUMN_INDEX,
      multiplier: 1,
      fixed: 1,
      suffix: '',
    });
  }
  return formatValueInfo;
}

function accumulateClampedPercent(
  dataTable: google.visualization.DataTable,
  row: number,
  srcCol: number,
  dstCol: number,
  sum: number,
): number {
  const nextSum = Math.min(
    1,
    sum + Number(dataTable.getValue(row, srcCol) ?? 0),
  );
  dataTable.setCell(row, dstCol, nextSum);
  return nextSum;
}

/** A stats table data provider. */
export class StatsTableDataProvider extends DefaultDataProvider {
  diffTable?: google.visualization.DataTable;
  private rawDiffData: FrameworkOpStatsData | null = null;
  /**
   * Records the layout of `this.dataTable` as last produced by
   * `preProcessDataTable()` (`false`) or `preProcessDiffTable()` (`true`).
   * Used by formatting/rendering (`process()`) and layout-transition detection
   * in `parseData()` so formatting always matches the parsed table layout.
   */
  private parsedTableIsDiffLayout = false;
  hasDiff = false;
  sortAscending = true;
  sortColumn = -1;
  options = {
    allowHtml: true,
    alternatingRowStyle: false,
    showRowNumber: false,
    width: '100%',
    height: '600px',
    cssClassNames: {
      'headerCell': 'google-chart-table-header-cell',
      'tableCell': 'google-chart-table-table-cell',
    },
    sort: 'event',
    sortAscending: true,
    sortColumn: -1,
  };

  private readonly totalOperationsChanged = new EventEmitter<string>();

  override setChart(chart: ChartClass) {
    this.chart = chart;
    google.visualization.events.addListener(
        this.chart, 'sort', (event: SortEvent) => {
          this.sortColumn = event.column;
          this.sortAscending = event.ascending;
          this.update.emit();
        });
  }

  private clearDataTable() {
    this.dataTable = undefined;
    this.totalOperationsChanged.emit('');
  }

  private resetSort() {
    this.sortColumn = -1;
    this.sortAscending = true;
  }

  override parseData(data: SimpleDataTable|Array<Array<(string | number)>>|null) {
    if (!data) {
      this.pendingData = null;
      this.clearDataTable();
      return;
    }
    if (!this.ensureChartPackagesLoaded(data)) return;
    const dataTable = new google.visualization.DataTable(data);
    this.diffTable = this.rawDiffData
      ? new google.visualization.DataTable(this.rawDiffData)
      : undefined;
    const prevLayout = this.parsedTableIsDiffLayout;
    if (this.isDiffMode() && this.diffTable) {
      this.preProcessDiffTable(dataTable, this.diffTable);
    } else {
      this.preProcessDataTable(dataTable);
    }
    if (this.parsedTableIsDiffLayout !== prevLayout) {
      this.resetSort();
    }
  }

  /**
   * Returns whether current inputs (`hasDiff` and non-empty `rawDiffData`)
   * request diff mode. Used by external callers (e.g.,
   * `StatsTable.getTableColumnIndex()`) and `parseData()` when deciding how to
   * parse incoming data; formatting uses `parsedTableIsDiffLayout` instead.
   */
  isDiffMode(): boolean {
    return (
      this.hasDiff &&
      Boolean(this.rawDiffData?.cols && this.rawDiffData.cols.length > 0)
    );
  }

  setDiffData(diffData: FrameworkOpStatsData|null) {
    this.rawDiffData = diffData;
    if (diffData && this.isDataTableReady()) {
      this.diffTable = new google.visualization.DataTable(diffData);
    } else {
      this.diffTable = undefined;
    }
  }

  override setFilters(filters: google.visualization.DataTableCellFilter[]) {
    this.filters = filters;
    if (this.dataTable) {
      this.update.emit();
    }
  }

  override process(): google.visualization.DataTable|google.visualization.DataView|null {
    if (!this.dataTable) {
      return null;
    }

    let dataTable = this.dataTable;
    let dataView: google.visualization.DataView|null = null;

    if (this.filters && this.filters.length > 0) {
      const numColumns = this.dataTable.getNumberOfColumns();
      const validFilters = this.filters.filter(
        (filter) => filter.column >= 0 && filter.column < numColumns,
      );
      if (validFilters.length > 0) {
        dataView = new google.visualization.DataView(this.dataTable);
        dataView.setRows(this.dataTable.getFilteredRows(validFilters));
        dataTable = dataView.toDataTable();
      }
    }

    if (!this.parsedTableIsDiffLayout) {
      dataView = this.formatDataTable(dataTable);
    } else {
      dataView = this.formatDiffTable(dataTable);
    }

    this.options.height =
        dataView.getNumberOfRows() < MINIMUM_ROWS ? '' : '600px';

    return dataView;
  }

  override getOptions(): ChartOptions|null {
    this.options.sortAscending = this.sortAscending;
    this.options.sortColumn = this.sortColumn;
    return this.options;
  }

  setTotalOperationsChangedEventListener(callback: Function) {
    this.totalOperationsChanged.subscribe(callback);
  }

  preProcessDataTable(dataTable: google.visualization.DataTable) {
    if (dataTable.getNumberOfColumns() <= 0) {
      this.clearDataTable();
      return;
    }
    this.parsedTableIsDiffLayout = false;
    this.dataTable = dataTable.clone();
    this.updateTotalOperations(this.dataTable);

    const zeroDecimalPtFormatter =
        new google.visualization.NumberFormat({'fractionDigits': 0});
    zeroDecimalPtFormatter.format(this.dataTable, 5); /** total_time */
    zeroDecimalPtFormatter.format(this.dataTable, 6); /** avg_time */
    zeroDecimalPtFormatter.format(this.dataTable, 7); /** total_self_time */
    zeroDecimalPtFormatter.format(this.dataTable, 8); /** avg_self_time */

    const percentFormatter =
        new google.visualization.NumberFormat({pattern: '##.#%'});
    percentFormatter.format(
        this.dataTable, 9); /** device_total_self_time_percent */
    percentFormatter.format(
        this.dataTable, 11); /** host_total_self_time_percent */

    /**
     * Format tensorcore utilization column if it exists in dataTable.
     * This column does not exist in dataTable if the device is not GPU.
     */
    for (let i = 0; i < dataTable.getNumberOfColumns(); i++) {
      if (this.dataTable.getColumnId(i) === 'gpu_tensorcore_utilization') {
        percentFormatter.format(this.dataTable, i);
        break;
      }
    }

    // Insert column made the table filter column index drift by one
    // from 1,2,3 to 2,3,4
    this.dataTable.insertColumn(1, 'number', 'Rank');
  }

  preProcessDiffTable(
      dataTable: google.visualization.DataTable,
      diffTable: google.visualization.DataTable) {
    if (diffTable.getNumberOfColumns() <= 0) {
      this.preProcessDataTable(dataTable);
      return;
    }
    if (dataTable.getNumberOfColumns() <= 0) {
      this.clearDataTable();
      return;
    }
    const sortColumn = [{column: 1, desc: false}];
    // The column hiding made the filter column index drift
    // from 1,2,3 to 0,1,2
    const hiddenColumn = [0, 4, 5, 6, 7, 10, 12];
    const formatDiffInfo = [
      {
        rangeMin: RAW_FIRST_COLUMN_INDEX,
        rangeMax: RAW_AVG_SELF_TIME_COLUMN_INDEX - 1,
        hasColor: false,
        isLargeBetter: false,
      },
      {
        rangeMin: RAW_AVG_SELF_TIME_COLUMN_INDEX,
        rangeMax: RAW_PERCENT_COLUMNS_END_INDEX,
        hasColor: true,
        isLargeBetter: false,
      },
      {
        rangeMin: RAW_FIRST_ROOFLINE_COLUMN_INDEX,
        hasColor: true,
        isLargeBetter: true,
      },
    ];
    const gpuTcCol =
      dataTable.getColumnIndex('gpu_tensorcore_utilization') >= 0
        ? diffTable.getColumnIndex('gpu_tensorcore_utilization')
        : -1;
    const formatValueInfo = buildDiffFormatValueInfo(gpuTcCol);
    const dataView = computeDiffTable(
      /* oldTable= */ diffTable,
      /* newTable= */ dataTable,
      /* referenceCol= */ [1, 2, 3],
      /* comparisonCol= */ RAW_AVG_SELF_TIME_COLUMN_INDEX,
      /* addColumnType= */ 'number',
      /* addColumnLabel= */ 'Diff avg. self time',
      /* sortColumns= */ sortColumn,
      /* hiddenColumns= */ hiddenColumn,
      /* formatDiffInfo= */ formatDiffInfo,
      /* formatValueInfo= */ formatValueInfo,
    );
    const diffDataTable = dataView?.toDataTable();
    if (!diffDataTable || diffDataTable.getNumberOfColumns() <= 0) {
      this.clearDataTable();
      return;
    }

    this.parsedTableIsDiffLayout = true;
    this.dataTable = diffDataTable;
    this.updateTotalOperations(this.dataTable);
  }

  formatDataTable(dataTable: google.visualization.DataTable):
      google.visualization.DataView {
    let sortColumn = this.sortColumn + 1;
    if (this.sortColumn === 0 ||
        this.sortColumn === DATA_VIEW_CUMULATIVE_DEVICE_PERCENT_INDEX ||
        this.sortColumn === DATA_VIEW_CUMULATIVE_HOST_PERCENT_INDEX) {
      sortColumn = this.sortColumn;
    }
    if (sortColumn >= dataTable.getNumberOfColumns()) {
      this.resetSort();
      sortColumn = 0;
    }

    const sortedIndex = dataTable.getSortedRows({
      column: sortColumn,
      desc: !this.sortAscending,
    });
    let sumOfDevice = 0;
    let sumOfHost = 0;
    const isReverseRank = sortColumn === 0 && !this.sortAscending;
    const rowCount = sortedIndex.length;
    for (const [index, v] of sortedIndex.entries()) {
      dataTable.setCell(
        v,
        DATA_TABLE_RANK_INDEX,
        isReverseRank ? rowCount - index : index + 1,
      );
      sumOfDevice = accumulateClampedPercent(
        dataTable,
        v,
        DATA_TABLE_DEVICE_PERCENT_INDEX,
        DATA_TABLE_CUMULATIVE_DEVICE_PERCENT_INDEX,
        sumOfDevice,
      );
      sumOfHost = accumulateClampedPercent(
        dataTable,
        v,
        DATA_TABLE_HOST_PERCENT_INDEX,
        DATA_TABLE_CUMULATIVE_HOST_PERCENT_INDEX,
        sumOfHost,
      );
    }
    if (
      !this.sortAscending &&
      (this.sortColumn === DATA_VIEW_CUMULATIVE_DEVICE_PERCENT_INDEX ||
        this.sortColumn === DATA_VIEW_CUMULATIVE_HOST_PERCENT_INDEX)
    ) {
      const index =
        this.sortColumn === DATA_VIEW_CUMULATIVE_DEVICE_PERCENT_INDEX
          ? DATA_TABLE_CUMULATIVE_DEVICE_PERCENT_INDEX
          : DATA_TABLE_CUMULATIVE_HOST_PERCENT_INDEX;
      let sumOfPercent = 0;
      for (let i = sortedIndex.length - 1; i >= 0; --i) {
        sumOfPercent = accumulateClampedPercent(
          dataTable,
          sortedIndex[i],
          index - 1,
          index,
          sumOfPercent,
        );
      }
    }
    const percentFormatter =
        new google.visualization.NumberFormat({pattern: '##.#%'});
    percentFormatter.format(
        dataTable, DATA_TABLE_CUMULATIVE_DEVICE_PERCENT_INDEX);
    percentFormatter.format(
        dataTable, DATA_TABLE_CUMULATIVE_HOST_PERCENT_INDEX);

    const dataView = new google.visualization.DataView(dataTable);
    dataView.setRows(sortedIndex);

    dataView.hideColumns([0]);

    return dataView;
  }

  formatDiffTable(dataTable: google.visualization.DataTable):
      google.visualization.DataView {
    const dataView = new google.visualization.DataView(dataTable);
    if (this.sortColumn >= dataTable.getNumberOfColumns()) {
      this.resetSort();
    }
    if (this.sortColumn >= 0) {
      const sortedIndex = dataTable.getSortedRows({
        column: this.sortColumn,
        desc: !this.sortAscending,
      });
      dataView.setRows(sortedIndex);
    }
    return dataView;
  }

  updateTotalOperations(dataTable: google.visualization.DataTable) {
    const totalOperations = dataTable.getNumberOfRows();
    if (totalOperations > MAXIMUM_ROWS) {
      this.totalOperationsChanged.emit(String(totalOperations));
      dataTable.removeRows(MAXIMUM_ROWS, totalOperations - MAXIMUM_ROWS);
    } else {
      this.totalOperationsChanged.emit('');
    }
  }
}
