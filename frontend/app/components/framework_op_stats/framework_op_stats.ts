import {Component, inject, Input, OnDestroy, ChangeDetectionStrategy} from '@angular/core';
import {Store} from '@ngrx/store';
import {IdleOption, OpExecutor, OpKind, OpType} from 'org_xprof/frontend/app/common/constants/enums';
import {ChartDataInfo} from 'org_xprof/frontend/app/common/interfaces/chart';
import {FrameworkOpStatsData} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {CategoryDiffTableDataProcessor} from 'org_xprof/frontend/app/components/chart/category_diff_table_data_processor';
import {CategoryTableDataProcessor} from 'org_xprof/frontend/app/components/chart/category_table_data_processor';
import {PIE_CHART_OPTIONS} from 'org_xprof/frontend/app/components/chart/chart_options';
import {DefaultDataProvider} from 'org_xprof/frontend/app/components/chart/default_data_provider';
import * as selectors from 'org_xprof/frontend/app/store/framework_op_stats/selectors';
import {ReplaySubject} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

const OP_EXECUTOR_ID = 'host_or_device';
const OP_TYPE_ID = 'type';
const OP_NAME_ID = 'operation';
const SELF_TIME_ID = 'total_self_time';
const MEASURED_FLOP_RATE_ID = 'measured_flop_rate';

/**
 * DataProvider that clears buffered and parsed data in place so mounted chart
 * update subscriptions remain attached across resets.
 */
class ResettableDataProvider extends DefaultDataProvider {
  clear() {
    this.pendingData = null;
    this.dataTable = undefined;
  }
}

function createPieChartDataInfo(
  dataProvider: DefaultDataProvider,
): ChartDataInfo {
  return {
    data: null,
    dataProvider,
    options: PIE_CHART_OPTIONS,
  };
}

/** A TensorFlow Stats component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,standalone: false,
  selector: 'framework-op-stats',
  templateUrl: './framework_op_stats.ng.html',
  styleUrls: ['./framework_op_stats.scss']
})
export class FrameworkOpStats implements OnDestroy {
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly store: Store<{}> = inject(Store);
  @Input() sessionId = '';
  @Input() tool = '';
  @Input() host = '';
  data: FrameworkOpStatsData[]|null = null;
  diffData: FrameworkOpStatsData[]|null = null;
  selectedData: FrameworkOpStatsData|null = null;
  selectedDiffData: FrameworkOpStatsData|null = null;
  idleMenuButtonLabel = IdleOption.NO;
  csvAdditionalParams = new Map<string, string>([['table_index', '1']]);
  idleOptionItems = [IdleOption.YES, IdleOption.NO];
  opExecutorDevice = OpExecutor.DEVICE;
  opExecutorHost = OpExecutor.HOST;
  opKindName = OpKind.NAME;
  opKindType = OpKind.TYPE;
  opType = OpType.TENSORFLOW;
  title = '';
  architecture = '';
  task = '';
  devicePprofLink = '';
  hostPprofLink = '';
  hasDeviceData = false;
  hasDiff = false;
  showFlopRateChart = false;
  flopRateChartXColumn = -1;
  flopRateChartYColumn = -1;
  showModelProperties = false;
  showPprofLink = false;
  readonly dataProvider = new ResettableDataProvider();
  dataInfoDeviceByType: ChartDataInfo = createPieChartDataInfo(
    this.dataProvider,
  );
  dataInfoDeviceByName: ChartDataInfo = createPieChartDataInfo(
    this.dataProvider,
  );
  dataInfoHostByType: ChartDataInfo = createPieChartDataInfo(this.dataProvider);
  dataInfoHostByName: ChartDataInfo = createPieChartDataInfo(this.dataProvider);

  constructor() {
    this.store
      .select(selectors.getTitleState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((title: string) => {
        this.title = title || '';
      });
    this.store
      .select(selectors.getHasDiffState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((hasDiff) => {
        const nextHasDiff = Boolean(hasDiff);
        if (this.hasDiff !== nextHasDiff) {
          this.hasDiff = nextHasDiff;
          this.setIdleOption(this.idleMenuButtonLabel);
        }
      });
    this.store
      .select(selectors.getShowFlopRateChartState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((showFlopRateChart) => {
        this.showFlopRateChart = Boolean(showFlopRateChart);
      });
    this.store
      .select(selectors.getShowModelPropertiesState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((showModelProperties) => {
        this.showModelProperties = Boolean(showModelProperties);
      });
    this.store
      .select(selectors.getShowPprofLinkState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((showPprofLink) => {
        this.showPprofLink = Boolean(showPprofLink);
      });
    this.store
      .select(selectors.getDiffDataState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((diffData: FrameworkOpStatsData[]) => {
        this.diffData = diffData || [];
        this.setIdleOption(this.idleMenuButtonLabel);
      });
    this.store
      .select(selectors.getDataState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((data: FrameworkOpStatsData[]) => {
        this.data = data || [];
        this.setIdleOption(this.idleMenuButtonLabel);
      });
  }

  ngOnDestroy() {
    this.destroyed.next();
    this.destroyed.complete();
  }

  setIdleOption(option: IdleOption = IdleOption.NO) {
    this.idleMenuButtonLabel = option;
    const dataIndex = option === IdleOption.YES ? 0 : 1;
    this.csvAdditionalParams = new Map<string, string>([
      ['table_index', String(dataIndex)],
    ]);
    const candidateData = this.data?.[dataIndex] || null;
    if (!candidateData?.cols || candidateData.cols.length === 0) {
      this.resetSelectionState();
      return;
    }

    this.selectedData = candidateData;
    const candidateDiffData = this.hasDiff
      ? this.diffData?.[dataIndex] || null
      : null;
    this.selectedDiffData =
      candidateDiffData?.cols && candidateDiffData.cols.length > 0
        ? candidateDiffData
        : null;

    // Four charts share one DataProvider. In order to prevent DataTable from
    // being created 4 times, it calls DataProvider function directly.
    this.dataProvider.parseData(this.selectedData);

    const dataTable = this.dataProvider.getDataTable();
    const getColumnIndex = (colId: string): number => {
      if (dataTable && dataTable.getColumnIndex) {
        return dataTable.getColumnIndex(colId);
      }
      return this.selectedData?.cols?.findIndex((col) => col.id === colId) ??
          -1;
    };
    this.flopRateChartXColumn = getColumnIndex(OP_NAME_ID);
    this.flopRateChartYColumn = getColumnIndex(MEASURED_FLOP_RATE_ID);
    const opTypeIndex = getColumnIndex(OP_TYPE_ID);
    const opNameIndex = getColumnIndex(OP_NAME_ID);
    const selfTimeIndex = getColumnIndex(SELF_TIME_ID);
    const opExecutorIndex = getColumnIndex(OP_EXECUTOR_ID);

    const filtersForDevice =
        [{column: opExecutorIndex, value: OpExecutor.DEVICE}];
    const filtersForHost = [{column: opExecutorIndex, value: OpExecutor.HOST}];

    this.dataInfoDeviceByType.customChartDataProcessor = this.selectedDiffData ?
        new CategoryDiffTableDataProcessor(
            this.selectedDiffData, filtersForDevice, opTypeIndex,
            selfTimeIndex) :
        new CategoryTableDataProcessor(
            filtersForDevice, opTypeIndex, selfTimeIndex);
    this.dataInfoDeviceByName.customChartDataProcessor =
        new CategoryTableDataProcessor(
            filtersForDevice, opNameIndex, selfTimeIndex);
    this.dataInfoHostByType.customChartDataProcessor = this.selectedDiffData ?
        new CategoryDiffTableDataProcessor(
            this.selectedDiffData, filtersForHost, opTypeIndex, selfTimeIndex) :
        new CategoryTableDataProcessor(
            filtersForHost, opTypeIndex, selfTimeIndex);
    this.dataInfoHostByName.customChartDataProcessor =
        new CategoryTableDataProcessor(
            filtersForHost, opNameIndex, selfTimeIndex);

    // Since the DataInfo has not been updated, the notifyCharts function is
    // called to redraw the graph.
    this.dataProvider.notifyCharts();

    this.architecture = '';
    this.task = '';
    this.devicePprofLink = '';
    this.hostPprofLink = '';
    if (this.selectedData && this.selectedData.p) {
      this.architecture = this.selectedData.p['architecture_type'] || '';
      this.task = this.selectedData.p['task_type'] || '';
      this.devicePprofLink = this.selectedData.p['device_tf_pprof_link'] || '';
      this.hostPprofLink = this.selectedData.p['host_tf_pprof_link'] || '';
    }
    this.hasDeviceData = false;
    if (this.selectedData && this.selectedData.rows) {
      this.hasDeviceData = !!this.selectedData.rows.find(row => {
        return row && row.c && row.c[1] && row.c[1].v === OpExecutor.DEVICE;
      });
    }
  }

  private resetSelectionState() {
    this.selectedData = null;
    this.selectedDiffData = null;
    this.hasDeviceData = false;
    this.architecture = '';
    this.task = '';
    this.devicePprofLink = '';
    this.hostPprofLink = '';
    this.flopRateChartXColumn = -1;
    this.flopRateChartYColumn = -1;
    this.dataProvider.clear();
    this.dataInfoDeviceByType.customChartDataProcessor = undefined;
    this.dataInfoDeviceByName.customChartDataProcessor = undefined;
    this.dataInfoHostByType.customChartDataProcessor = undefined;
    this.dataInfoHostByName.customChartDataProcessor = undefined;
  }
}
