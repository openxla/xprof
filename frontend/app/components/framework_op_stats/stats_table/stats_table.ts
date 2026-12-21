import {Component, Input, OnChanges, OnInit, SimpleChanges, ChangeDetectionStrategy} from '@angular/core';
import {ChartDataInfo} from 'org_xprof/frontend/app/common/interfaces/chart';
import {type FrameworkOpStatsData} from 'org_xprof/frontend/app/common/interfaces/data_table';

import {StatsTableDataProvider} from './stats_table_data_provider';

declare interface SortEvent {
  column: number;
  ascending: boolean;
}

const TABLE_COLUMN_LABEL_EXECUTOR = 'Host/device';
const TABLE_COLUMN_LABEL_TYPE = 'Type';
const TABLE_COLUMN_LABEL_OPERATION = 'Operation';

/** A stats table view component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,standalone: false,
  selector: 'stats-table',
  templateUrl: './stats_table.ng.html',
  styleUrls: ['./stats_table.scss']
})
export class StatsTable implements OnChanges, OnInit {
  /**
   * The tensorflow stats data.
   *  TODO(tf-profiler) rename to "frameworkOpStatsData"
   */
  @Input() tensorflowStatsData: FrameworkOpStatsData|null = null;

  /** The tensorflow stats data for diff. */
  @Input() diffData: FrameworkOpStatsData|null = null;

  /** Whether to use diff. */
  @Input() hasDiff = false;

  filterExecutor = '';
  filterType = '';
  filterOperation = '';
  totalOperations = '';
  dataProvider = new StatsTableDataProvider();
  dataInfo: ChartDataInfo = {
    data: null,
    dataProvider: this.dataProvider,
  };

  ngOnInit() {
    this.dataProvider.setTotalOperationsChangedEventListener(
        (totalOperations: string) => {
          this.totalOperations = totalOperations;
        });
  }

  ngOnChanges(changes: SimpleChanges) {
    this.dataProvider.hasDiff = this.hasDiff;
    this.dataProvider.setDiffData(this.hasDiff ? this.diffData : null);
    this.dataInfo = {
      ...this.dataInfo,
      data: this.tensorflowStatsData,
      filters: this.buildFilters(),
    };
  }

  // Use label to choose the index due to lack of id
  getTableColumnIndex(columnLabel: string): number {
    const isDiff = this.dataProvider.isDiffMode();
    switch (columnLabel) {
      case TABLE_COLUMN_LABEL_EXECUTOR:
        return isDiff ? 0 : 2;
      case TABLE_COLUMN_LABEL_TYPE:
        return isDiff ? 1 : 3;
      case TABLE_COLUMN_LABEL_OPERATION:
        return isDiff ? 2 : 4;
      default:
        return -1;
    }
  }

  updateFilters() {
    const filters = this.buildFilters();
    this.dataInfo.filters = filters;
    this.dataProvider.setFilters(filters);
  }

  private buildSubstringFilter(
    query: string,
    columnLabel: string,
  ): google.visualization.DataTableCellFilter | null {
    const filter = query.trim().toLowerCase();
    if (!filter) {
      return null;
    }
    return {
      'column': this.getTableColumnIndex(columnLabel),
      'test': (value: unknown) =>
        value != null && String(value).toLowerCase().includes(filter),
    };
  }

  private buildFilters(): google.visualization.DataTableCellFilter[] {
    const filterSpecs: Array<[string, string]> = [
      [this.filterExecutor, TABLE_COLUMN_LABEL_EXECUTOR],
      [this.filterType, TABLE_COLUMN_LABEL_TYPE],
      [this.filterOperation, TABLE_COLUMN_LABEL_OPERATION],
    ];
    return filterSpecs
      .map(([query, label]) => this.buildSubstringFilter(query, label))
      .filter(
        (filter): filter is google.visualization.DataTableCellFilter =>
          filter !== null,
      );
  }
}
