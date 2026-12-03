import {ChartDataProvider, CustomChartDataProcessor, DataTableOrDataView} from 'org_xprof/frontend/app/common/interfaces/chart';

import {computeGroupView, hasInvalidCellFilter} from './table_utils';

/** A category table data processor. */
export class CategoryTableDataProcessor implements CustomChartDataProcessor {
  constructor(
      private readonly filters: google.visualization.DataTableCellFilter[],
      private readonly gColumn: number, private readonly vColumn: number,
      private readonly showSingleCategory: boolean = true) {}

  process(dataProvider: ChartDataProvider): DataTableOrDataView|null {
    if (!dataProvider) {
      return null;
    }

    const dataTable = dataProvider.getDataTable();
    if (!dataTable) {
      return null;
    }

    if (this.gColumn < 0 || this.vColumn < 0) {
      return null;
    }

    const numCols = dataTable.getNumberOfColumns();
    if (
      numCols <= Math.max(this.gColumn, this.vColumn) ||
      hasInvalidCellFilter(this.filters, numCols)
    ) {
      return null;
    }

    return computeGroupView(
        dataTable, this.filters || [], this.gColumn, this.vColumn,
        this.showSingleCategory);
  }
}
