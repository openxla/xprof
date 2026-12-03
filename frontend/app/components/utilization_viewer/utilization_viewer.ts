import {
  ChangeDetectionStrategy,
  Component,
  inject,
  OnDestroy,
} from '@angular/core';
import {ActivatedRoute, Params} from '@angular/router';
import {Store} from '@ngrx/store';
import {Throbber} from 'org_xprof/frontend/app/common/classes/throbber';
import {
  ChartDataInfo,
  ChartType,
} from 'org_xprof/frontend/app/common/interfaces/chart';
import {SimpleDataTable} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {alignTables} from 'org_xprof/frontend/app/common/utils/diff_utils';
import {
  createSessionIdResolver,
  escapeHtml,
  getSessionIdFromParams,
  parseFiniteNumber,
  resolveHostFromParams,
  setLoadingState,
} from 'org_xprof/frontend/app/common/utils/utils';
import {
  BAR_CHART_OPTIONS,
  PIE_CHART_OPTIONS,
} from 'org_xprof/frontend/app/components/chart/chart_options';
import {Dashboard} from 'org_xprof/frontend/app/components/chart/dashboard/dashboard';
import {DefaultDataProvider} from 'org_xprof/frontend/app/components/chart/default_data_provider';
import {FilterDataProcessor} from 'org_xprof/frontend/app/components/chart/filter_data_processor';
import {
  DATA_SERVICE_INTERFACE_TOKEN,
  DataServiceV2Interface,
} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {BaseDiffService} from 'org_xprof/frontend/app/services/data_service_v2/diff_service';
import {setCurrentToolStateAction} from 'org_xprof/frontend/app/store/actions';
import {combineLatest, ReplaySubject, Subscription} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

const UNIT_CHART_OPTIONS: google.visualization.BarChartOptions = {
  ...BAR_CHART_OPTIONS,
  width: 800,
  height: 700,
  chartArea: {left: '25%', width: '65%', height: 650},
  hAxis: {format: 'percent', minValue: 0.0, maxValue: 1.0},
  tooltip: {isHtml: true},
};

const UNIT_CHART_OPTIONS_BASELINE: google.visualization.BarChartOptions = {
  ...UNIT_CHART_OPTIONS,
  height: 1050,
  chartArea: {...UNIT_CHART_OPTIONS.chartArea, height: 975},
  colors: ['#1a73e8', '#adc6fa'],
  legend: {position: 'top'},
};

const BANDWIDTH_CHART_OPTIONS: google.visualization.BarChartOptions = {
  ...BAR_CHART_OPTIONS,
  width: 800,
  height: 700,
  chartArea: {left: '25%', width: '65%', height: 600},
  hAxis: {format: 'percent', minValue: 0.0, maxValue: 1.0},
  tooltip: {isHtml: true},
};

const BANDWIDTH_CHART_OPTIONS_BASELINE: google.visualization.BarChartOptions = {
  ...BANDWIDTH_CHART_OPTIONS,
  height: 1050,
  chartArea: {...BANDWIDTH_CHART_OPTIONS.chartArea, height: 950},
  colors: ['#1a73e8', '#adc6fa'],
  legend: {position: 'top'},
};

const HBM_CHART_OPTIONS: google.visualization.PieChartOptions = {
  ...PIE_CHART_OPTIONS,
  width: 800,
  height: 400,
};

const CORE_ID = 'node';
const NAME_ID = 'name';
const ACHIEVED_ID = 'achieved';
const PEAK_ID = 'peak';
const UNIT_ID = 'unit';
const HBM_READ_RATIO_NAME = 'HBM Read Ratio';
const HBM_WRITE_RATIO_NAME = 'HBM Write Ratio';
const DISPLAY_PRECISION = 2;
const DELTA_THRESHOLD = 0.5 * Math.pow(10, -DISPLAY_PRECISION); // 0.005

declare interface NodeChartDataInfoMap {
  [index: number]: ChartDataInfo;
}

/** Interface representing delta information between active and baseline metrics. */
export interface DeltaInfo {
  diffPct: number;
  formattedDelta: string;
  color: string;
}

/** Computes the percentage difference, formatted delta string, and color. */
export function getDeltaInfo(activePct: number, basePct: number): DeltaInfo {
  const diffPct = activePct - basePct;
  if (Math.abs(diffPct) < DELTA_THRESHOLD) {
    return {
      diffPct: 0,
      formattedDelta: (0).toFixed(DISPLAY_PRECISION) + '%',
      color: '#70757a',
    };
  } else if (diffPct > 0) {
    return {
      diffPct,
      formattedDelta: `+${diffPct.toFixed(DISPLAY_PRECISION)}%`,
      color: '#137333',
    };
  } else {
    return {
      diffPct,
      formattedDelta: `${diffPct.toFixed(DISPLAY_PRECISION)}%`,
      color: '#c5221f',
    };
  }
}

/** Generates the HTML tooltip content. */
export function getTooltipContent(
  achieved: number,
  peak: number,
  unit: string,
  activePct: number,
  hasBaseline: boolean,
  baseAchieved: number | null,
  basePeak: number | null,
): string {
  const safeAchieved = parseFiniteNumber(achieved, 0);
  const safePeak = parseFiniteNumber(peak, 0);
  const safeActivePct = parseFiniteNumber(activePct, 0);
  const safeUnit = escapeHtml(String(unit ?? ''));
  let tooltip = `<div>Active Achieved: <b>${safeAchieved.toLocaleString()}</b> ${safeUnit} (Peak: ${safePeak.toLocaleString()} ${safeUnit})</div>`;
  if (hasBaseline && baseAchieved !== null && basePeak !== null) {
    const safeBaseAchieved = parseFiniteNumber(baseAchieved, 0);
    const safeBasePeak = parseFiniteNumber(basePeak, 0);
    const basePct =
      safeBasePeak !== 0 ? (100 * safeBaseAchieved) / safeBasePeak : 0;
    const deltaInfo = getDeltaInfo(safeActivePct, basePct);
    tooltip += `<div>Baseline Achieved: <b>${safeBaseAchieved.toLocaleString()}</b> ${safeUnit} (Peak: ${safeBasePeak.toLocaleString()} ${safeUnit})</div>`;
    tooltip += `<div>Delta: <span style="color: ${deltaInfo.color}"><b>${deltaInfo.formattedDelta}</b></span></div>`;
  }
  return tooltip;
}

declare interface NodeFilterDataProcessorMap {
  [index: number]: FilterDataProcessor | null;
}

declare interface UtilizationColumns {
  core: number;
  name: number;
  achieved: number;
  peak: number;
  unit: number;
  baselineAchieved: number;
  baselinePeak: number;
}

/**
 * Utilization viewer component.
 * The utilization viewer displays unit and bandwidth utiization for each tensor
 * node in a TPU chip.
 */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,
  standalone: false,
  selector: 'utilization-viewer',
  templateUrl: './utilization_viewer.ng.html',
  styleUrls: ['./utilization_viewer.scss'],
  providers: [BaseDiffService],
})
export class UtilizationViewer extends Dashboard implements OnDestroy {
  readonly tool = 'utilization_viewer';
  readonly ChartType = ChartType;
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private dataSubscription?: Subscription;
  private readonly throbber = new Throbber(this.tool);

  sessionId = '';
  host = '';
  private readonly route = inject(ActivatedRoute);
  private readonly store: Store<{}> = inject(Store);
  dataService: DataServiceV2Interface = inject(DATA_SERVICE_INTERFACE_TOKEN);
  diffService: BaseDiffService = inject(BaseDiffService);
  dataProvider = new DefaultDataProvider();
  dataInfoTensorNodesUnit: Partial<NodeChartDataInfoMap> = {};
  dataProcessorTensorNodesUnit: Partial<NodeFilterDataProcessorMap> = {};
  dataInfoTensorNodesBandwidth: Partial<NodeChartDataInfoMap> = {};
  dataProcessorTensorNodesBandwidth: Partial<NodeFilterDataProcessorMap> = {};
  dataInfoHBMRatio: Partial<NodeChartDataInfoMap> = {};
  dataProcessorHBMRatio: Partial<NodeFilterDataProcessorMap> = {};
  unitCoreIndexes: number[] = [];
  bandwidthCoreIndexes: number[] = [];
  hbmCoreIndexes: number[] = [];
  isLoaded = false;

  get hasChartData(): boolean {
    return (
      this.unitCoreIndexes.length > 0 ||
      this.hbmCoreIndexes.length > 0 ||
      this.bandwidthCoreIndexes.length > 0
    );
  }

  constructor() {
    super();
    const resolveSessionId = createSessionIdResolver();
    combineLatest([this.route.params, this.route.queryParams])
      .pipe(takeUntil(this.destroyed))
      .subscribe(([params, queryParams]) => {
        const prevSessionId = this.sessionId;
        this.sessionId = resolveSessionId(params, queryParams, this.sessionId);
        this.processQueryParams(queryParams, prevSessionId);
        this.update();
      });
    this.store.dispatch(setCurrentToolStateAction({currentTool: this.tool}));
  }

  processQueryParams(params: Params, prevSessionId = this.sessionId) {
    this.sessionId = getSessionIdFromParams(undefined, params, this.sessionId);
    this.host = resolveHostFromParams(
      params,
      prevSessionId,
      this.sessionId,
      this.host,
    );
  }

  update() {
    this.dataSubscription?.unsubscribe();
    this.throbber.setActive(false);
    this.pendingData = null;
    this.isLoaded = false;
    setLoadingState(true, this.store, 'Loading utilization viewer data');
    this.throbber.start();

    this.dataSubscription = this.diffService
      .getDiffData<SimpleDataTable>(this.sessionId, this.tool, {
        host: this.host,
      })
      .pipe(takeUntil(this.destroyed))
      .subscribe(({active, baseline}) => {
        this.throbber.stop();
        setLoadingState(false, this.store);
        this.parseData(this.mergeTables(active, baseline));
      });
  }

  private resetState() {
    this.pendingData = null;
    this.dataTable = undefined;
    this.unitCoreIndexes = [];
    this.bandwidthCoreIndexes = [];
    this.hbmCoreIndexes = [];
    this.dataInfoTensorNodesUnit = {};
    this.dataProcessorTensorNodesUnit = {};
    this.dataInfoTensorNodesBandwidth = {};
    this.dataProcessorTensorNodesBandwidth = {};
    this.dataInfoHBMRatio = {};
    this.dataProcessorHBMRatio = {};
    this.filters.clear();
    this.dataProvider = new DefaultDataProvider();
    this.isLoaded = true;
  }

  initDataProcessors(hasBaseline = false) {
    this.dataInfoTensorNodesUnit = {};
    this.dataProcessorTensorNodesUnit = {};
    this.dataInfoTensorNodesBandwidth = {};
    this.dataProcessorTensorNodesBandwidth = {};
    this.dataInfoHBMRatio = {};
    this.dataProcessorHBMRatio = {};
    const unitOptions = hasBaseline
      ? UNIT_CHART_OPTIONS_BASELINE
      : UNIT_CHART_OPTIONS;
    const bandwidthOptions = hasBaseline
      ? BANDWIDTH_CHART_OPTIONS_BASELINE
      : BANDWIDTH_CHART_OPTIONS;
    this.unitCoreIndexes.forEach((index: number) => {
      this.dataInfoTensorNodesUnit[index] = {
        data: null,
        dataProvider: this.dataProvider,
        options: unitOptions,
      };
      this.dataProcessorTensorNodesUnit[index] = null;
    });
    this.bandwidthCoreIndexes.forEach((index: number) => {
      this.dataInfoTensorNodesBandwidth[index] = {
        data: null,
        dataProvider: this.dataProvider,
        options: bandwidthOptions,
      };
      this.dataProcessorTensorNodesBandwidth[index] = null;
    });
    this.hbmCoreIndexes.forEach((index: number) => {
      this.dataInfoHBMRatio[index] = {
        data: null,
        dataProvider: this.dataProvider,
        options: HBM_CHART_OPTIONS,
      };
      this.dataProcessorHBMRatio[index] = null;
    });
  }

  updateDataProcessors(
    visibleColumns: Array<number | google.visualization.ColumnSpec>,
    coreCol: number,
    unitCol: number,
  ) {
    this.unitCoreIndexes.forEach((index: number) => {
      const dataInfo = this.dataInfoTensorNodesUnit[index];
      if (dataInfo !== undefined) {
        dataInfo.customChartDataProcessor = this.dataProcessorTensorNodesUnit[
          index
        ] = new FilterDataProcessor(visibleColumns, [
          {column: coreCol, value: index},
          // A range filter intended to include "cycles" and
          // "instructions", but exclude "bytes"
          {
            column: unitCol,
            minValue: 'cycles',
            maxValue: 'instructions',
          },
        ]);
      }
    });
    this.bandwidthCoreIndexes.forEach((index: number) => {
      const dataInfo = this.dataInfoTensorNodesBandwidth[index];
      if (dataInfo !== undefined) {
        dataInfo.customChartDataProcessor =
          this.dataProcessorTensorNodesBandwidth[index] =
            new FilterDataProcessor(visibleColumns, [
              {column: coreCol, value: index},
              {column: unitCol, value: 'bytes'},
            ]);
      }
    });
  }

  updateHBMDataProcessors(
    nameCol: number,
    achievedCol: number,
    coreCol: number,
  ) {
    const visibleColumns = [nameCol, achievedCol];
    this.hbmCoreIndexes.forEach((index: number) => {
      const dataInfo = this.dataInfoHBMRatio[index];
      if (dataInfo !== undefined) {
        dataInfo.customChartDataProcessor = this.dataProcessorHBMRatio[index] =
          new FilterDataProcessor(visibleColumns, [
            {column: coreCol, value: index},
            // A range filter to select rows with HBM Read Ratio and HBM Write Ratio.
            {
              column: nameCol,
              minValue: HBM_READ_RATIO_NAME,
              maxValue: HBM_WRITE_RATIO_NAME,
            },
          ]);
      }
    });
  }

  mergeTables(
    active: SimpleDataTable | null,
    baseline: SimpleDataTable | null,
  ): SimpleDataTable | null {
    if (!active) return null;
    if (!baseline) return active;

    const activeCols = active.cols || [];
    const activeRows = active.rows || [];
    const baselineRows = baseline.rows || [];

    const getColIndex = (id: string) =>
      activeCols.findIndex((c) => c.id === id);
    const coreCol = getColIndex(CORE_ID);
    const nameCol = getColIndex(NAME_ID);
    const achievedCol = getColIndex(ACHIEVED_ID);
    const peakCol = getColIndex(PEAK_ID);
    const unitCol = getColIndex(UNIT_ID);
    const hostCol = getColIndex('host');
    const deviceCol = getColIndex('device');
    const sampleCol = getColIndex('sample');

    if (
      coreCol === -1 ||
      nameCol === -1 ||
      achievedCol === -1 ||
      peakCol === -1 ||
      unitCol === -1
    ) {
      return active;
    }

    const getRowKey = (row: google.visualization.DataObjectRow) => {
      const host = hostCol !== -1 ? (row.c?.[hostCol]?.v ?? '') : '';
      const device = deviceCol !== -1 ? (row.c?.[deviceCol]?.v ?? '') : '';
      const sample = sampleCol !== -1 ? (row.c?.[sampleCol]?.v ?? '') : '';
      const node = row.c?.[coreCol]?.v ?? '';
      const name = row.c?.[nameCol]?.v ?? '';
      const unit = row.c?.[unitCol]?.v ?? '';
      return `${host}_${device}_${sample}_${node}_${name}_${unit}`;
    };

    const aligned = alignTables(activeRows, baselineRows, getRowKey);

    const newCols = [...activeCols];
    const baselineAchievedColIndex = newCols.length;
    newCols.push({
      id: 'achieved_baseline',
      label: 'Baseline Achieved',
      type: 'number',
    });
    const baselinePeakColIndex = newCols.length;
    newCols.push({
      id: 'peak_baseline',
      label: 'Baseline Peak',
      type: 'number',
    });

    const newRows: google.visualization.DataObjectRow[] = [];

    for (const compRow of aligned.values()) {
      const activeRow = compRow.active;
      const baselineRow = compRow.baseline;

      if (activeRow) {
        const newCells = activeRow.c ? [...activeRow.c] : [];
        newCells[baselineAchievedColIndex] = {
          v: baselineRow?.c?.[achievedCol]?.v ?? 0,
          f: baselineRow?.c?.[achievedCol]?.f,
        };
        newCells[baselinePeakColIndex] = {
          v: baselineRow?.c?.[peakCol]?.v ?? 0,
          f: baselineRow?.c?.[peakCol]?.f,
        };
        newRows.push({c: newCells});
      } else if (baselineRow) {
        const newCells = baselineRow.c ? [...baselineRow.c] : [];
        newCells[achievedCol] = {v: 0};
        newCells[peakCol] = {v: 0};

        newCells[baselineAchievedColIndex] = {
          v: baselineRow.c?.[achievedCol]?.v ?? 0,
          f: baselineRow.c?.[achievedCol]?.f,
        };
        newCells[baselinePeakColIndex] = {
          v: baselineRow.c?.[peakCol]?.v ?? 0,
          f: baselineRow.c?.[peakCol]?.f,
        };
        newRows.push({c: newCells});
      }
    }

    return {
      cols: newCols,
      rows: newRows,
      p: active.p,
    };
  }

  override parseData(data: SimpleDataTable | null) {
    if (!data) {
      this.resetState();
      return;
    }
    if (!this.ensureChartPackagesLoaded(data)) return;
    this.filters.clear();
    this.dataProvider.parseData(data);
    const dataTable = this.dataProvider.getDataTable();
    if (!dataTable) {
      this.resetState();
      return;
    }
    const cols: UtilizationColumns = {
      core: dataTable.getColumnIndex(CORE_ID),
      name: dataTable.getColumnIndex(NAME_ID),
      achieved: dataTable.getColumnIndex(ACHIEVED_ID),
      peak: dataTable.getColumnIndex(PEAK_ID),
      unit: dataTable.getColumnIndex(UNIT_ID),
      baselineAchieved: dataTable.getColumnIndex('achieved_baseline'),
      baselinePeak: dataTable.getColumnIndex('peak_baseline'),
    };
    if (
      cols.core === -1 ||
      cols.name === -1 ||
      cols.achieved === -1 ||
      cols.peak === -1 ||
      cols.unit === -1 ||
      dataTable.getNumberOfRows() === 0
    ) {
      this.resetState();
      return;
    }
    this.dataTable = dataTable;
    this.collectCoreIndexes(dataTable, cols);

    const hasBaseline =
      !!this.diffService.getBaseSessionId() &&
      cols.baselineAchieved !== -1 &&
      cols.baselinePeak !== -1;
    const visibleColumns = this.buildVisibleColumns(cols, hasBaseline);

    this.initDataProcessors(hasBaseline);
    this.updateDataProcessors(visibleColumns, cols.core, cols.unit);
    this.updateHBMDataProcessors(cols.name, cols.achieved, cols.core);
    this.updateView();
    this.isLoaded = true;
  }

  private collectCoreIndexes(
    dataTable: google.visualization.DataTable,
    cols: UtilizationColumns,
  ) {
    const unitCoreSet = new Set<number>();
    const bandwidthCoreSet = new Set<number>();
    const hbmCoreSet = new Set<number>();
    for (let i = 0; i < dataTable.getNumberOfRows(); i++) {
      const coreIndex = dataTable.getValue(i, cols.core);
      if (!Number.isFinite(coreIndex)) {
        continue;
      }
      const unit = dataTable.getValue(i, cols.unit);
      const name = dataTable.getValue(i, cols.name);
      if (unit === 'cycles' || unit === 'instructions') {
        unitCoreSet.add(coreIndex);
      }
      if (unit === 'bytes') {
        bandwidthCoreSet.add(coreIndex);
      }
      if (name === HBM_READ_RATIO_NAME || name === HBM_WRITE_RATIO_NAME) {
        hbmCoreSet.add(coreIndex);
      }
    }
    const asc = (a: number, b: number) => a - b;
    this.unitCoreIndexes = Array.from(unitCoreSet).sort(asc);
    this.bandwidthCoreIndexes = Array.from(bandwidthCoreSet).sort(asc);
    this.hbmCoreIndexes = Array.from(hbmCoreSet).sort(asc);
  }

  private buildTooltipColumn(
    cols: UtilizationColumns,
    hasBaseline: boolean,
  ): google.visualization.ColumnSpec {
    return {
      calc: (data: google.visualization.DataTable, row: number) => {
        const achieved = parseFiniteNumber(data.getValue(row, cols.achieved), 0);
        const peak = parseFiniteNumber(data.getValue(row, cols.peak), 0);
        const unit = String(data.getValue(row, cols.unit) ?? '');
        const activePct = peak !== 0 ? (100 * achieved) / peak : 0;
        const rawBaseAchieved: unknown = hasBaseline
          ? data.getValue(row, cols.baselineAchieved)
          : null;
        const rawBasePeak: unknown = hasBaseline
          ? data.getValue(row, cols.baselinePeak)
          : null;
        const baseAchieved =
          rawBaseAchieved != null ? parseFiniteNumber(rawBaseAchieved, 0) : null;
        const basePeak =
          rawBasePeak != null ? parseFiniteNumber(rawBasePeak, 0) : null;
        return getTooltipContent(
          achieved,
          peak,
          unit,
          activePct,
          hasBaseline,
          baseAchieved,
          basePeak,
        );
      },
      type: 'string',
      role: 'tooltip',
      'properties': {'html': true},
    };
  }

  private buildVisibleColumns(
    cols: UtilizationColumns,
    hasBaseline: boolean,
  ): Array<number | google.visualization.ColumnSpec> {
    const calcRatio =
      (achCol: number, pkCol: number) =>
      (data: google.visualization.DataTable, row: number) => {
        const achieved = parseFiniteNumber(data.getValue(row, achCol), 0);
        const peak = parseFiniteNumber(data.getValue(row, pkCol), 0);
        return peak !== 0 ? achieved / peak : 0;
      };
    const visibleColumns: Array<number | google.visualization.ColumnSpec> = [
      cols.name,
      {
        calc: calcRatio(cols.achieved, cols.peak),
        type: 'number',
        label: hasBaseline ? 'Active % Active' : '% Active',
        id: 'active',
      },
      this.buildTooltipColumn(cols, hasBaseline),
      {
        calc: (data: google.visualization.DataTable, row: number) => {
          const achieved = parseFiniteNumber(
            data.getValue(row, cols.achieved),
            0,
          );
          const peak = parseFiniteNumber(data.getValue(row, cols.peak), 0);
          const activePct = peak !== 0 ? (100 * achieved) / peak : 0;
          if (hasBaseline) {
            const baseAchieved = parseFiniteNumber(
              data.getValue(row, cols.baselineAchieved),
              0,
            );
            const basePeak = parseFiniteNumber(
              data.getValue(row, cols.baselinePeak),
              0,
            );
            const basePct =
              basePeak !== 0 ? (100 * baseAchieved) / basePeak : 0;
            const deltaInfo = getDeltaInfo(activePct, basePct);
            return `${activePct.toFixed(2)}% (${deltaInfo.formattedDelta})`;
          }
          if (achieved === 0) return undefined;
          return `${activePct.toFixed(2)}%`;
        },
        type: 'string',
        role: 'annotation',
      },
    ];
    if (hasBaseline) {
      visibleColumns.push(
        {
          calc: calcRatio(cols.baselineAchieved, cols.baselinePeak),
          type: 'number',
          label: 'Baseline % Active',
          id: 'baseline',
        },
        this.buildTooltipColumn(cols, hasBaseline),
        {
          calc: (data: google.visualization.DataTable, row: number) => {
            const achieved = parseFiniteNumber(
              data.getValue(row, cols.baselineAchieved),
              0,
            );
            if (achieved === 0) return undefined;
            const peak = parseFiniteNumber(
              data.getValue(row, cols.baselinePeak),
              0,
            );
            const basePct = peak !== 0 ? (100 * achieved) / peak : 0;
            return `${basePct.toFixed(2)}%`;
          },
          type: 'string',
          role: 'annotation',
        },
      );
    }
    return visibleColumns;
  }

  override updateView() {
    const filters = this.getFilters();
    for (const processor of Object.values(this.dataProcessorTensorNodesUnit)) {
      if (processor) {
        processor.setFilters(filters);
      }
    }
    for (const processor of Object.values(
      this.dataProcessorTensorNodesBandwidth,
    )) {
      if (processor) {
        processor.setFilters(filters);
      }
    }
    this.hbmCoreIndexes.forEach((index: number) => {
      const processor = this.dataProcessorHBMRatio[index];
      if (processor) {
        processor.setFilters(filters);
      }
    });
    this.dataProvider.notifyCharts();
  }

  ngOnDestroy() {
    // Unsubscribes all pending subscriptions.
    this.pendingData = null;
    this.throbber.setActive(false);
    setLoadingState(false, this.store);
    this.destroyed.next();
    this.destroyed.complete();
  }
}
