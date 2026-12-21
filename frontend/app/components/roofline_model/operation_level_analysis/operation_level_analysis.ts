import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  EventEmitter,
  inject,
  Input,
  NgZone,
  OnChanges,
  OnInit,
  Output,
  Renderer2,
  SimpleChanges,
  ViewChild,
} from '@angular/core';
import {PIE_CHART_PALETTE} from 'org_xprof/frontend/app/common/constants/roofline_model_constants';
import {ChartDataInfo} from 'org_xprof/frontend/app/common/interfaces/chart';
import {SimpleDataTable} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {CategoryTableDataProcessor} from 'org_xprof/frontend/app/components/chart/category_table_data_processor';
import {
  PIE_CHART_OPTIONS,
  SCATTER_CHART_OPTIONS,
} from 'org_xprof/frontend/app/components/chart/chart_options';
import {Dashboard} from 'org_xprof/frontend/app/components/chart/dashboard/dashboard';
import {DefaultDataProvider} from 'org_xprof/frontend/app/components/chart/default_data_provider';
import {Table} from 'org_xprof/frontend/app/components/chart/table/table';

type ColumnIdxArr = Array<number | google.visualization.ColumnSpec>;

const CATEGORY_PIE_CHART_OPTIONS: google.visualization.PieChartOptions = {
  ...PIE_CHART_OPTIONS,
  width: 400,
  height: 400,
  chartArea: {
    width: '70%',
    height: '70%',
  },
  title: 'Percentage of self time per HLO op category',
  colors: PIE_CHART_PALETTE,
  sliceVisibilityThreshold: 0.01,
};

/**
 * An operation level analysis table view component (step appregation: total).
 */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,
  standalone: false,
  selector: 'operation-level-analysis',
  templateUrl: './operation_level_analysis.ng.html',
  styleUrls: ['./operation_level_analysis.scss'],
})
export class OperationLevelAnalysis
  extends Dashboard
  implements OnInit, OnChanges
{
  private readonly zone = inject(NgZone);
  private readonly hostElementRef: ElementRef<HTMLElement> = inject(ElementRef);
  /** The roofline model data, original dataset */
  // used for table chart and pie chart
  @Input() rooflineModelData?: google.visualization.DataTable | null = null;
  @Input() viewColumns: ColumnIdxArr = [];
  // data for scatter chart, heavey data preprocessing handled in parent
  @Input() rooflineSeriesData?: google.visualization.DataTable | null = null;
  @Input() scatterChartOptions: google.visualization.ScatterChartOptions = {};
  @Input() darkTheme = false;
  // Op name prepopulated from url
  @Input() selectedOp = '';
  // Whether the source code service is available.
  @Input() sourceCodeServiceIsAvailable = false;

  @Output()
  readonly filterUpdated = new EventEmitter<
    google.visualization.DataTableCellFilter[]
  >();

  pieChartDataProvider = new DefaultDataProvider();
  scatterChartDataProvider = new DefaultDataProvider();
  dataInfoCategoryPieChart: ChartDataInfo = {
    data: null,
    dataProvider: this.pieChartDataProvider,
    options: {...CATEGORY_PIE_CHART_OPTIONS},
  };
  dataInfoRooflineScatterChart: ChartDataInfo = {
    data: null,
    dataProvider: this.scatterChartDataProvider,
    options: SCATTER_CHART_OPTIONS,
  };

  @ViewChild('table', {read: Table, static: false})
  tableRef: Table | undefined = undefined;
  @ViewChild('table', {read: ElementRef, static: false})
  chartElementRef: ElementRef | undefined = undefined;
  private readonly renderer: Renderer2 = inject(Renderer2);
  sourceFileAndLineNumber = '';
  stackTrace = '';
  showStackTrace = false;

  constructor() {
    super();
  }

  ngOnInit() {
    this.update();
  }

  private applyPieChartTheme() {
    if (!this.darkTheme) {
      this.dataInfoCategoryPieChart.options = {...CATEGORY_PIE_CHART_OPTIONS};
      return;
    }
    const style = getComputedStyle(this.hostElementRef.nativeElement);
    const onSurface =
      style.getPropertyValue('--mat-sys-on-surface').trim() || '#e6e1e5';
    const surface =
      style.getPropertyValue('--mat-sys-surface').trim() || '#141218';
    const baseLegend =
      typeof CATEGORY_PIE_CHART_OPTIONS.legend === 'object'
        ? CATEGORY_PIE_CHART_OPTIONS.legend
        : undefined;
    const darkOptions: google.visualization.PieChartOptions = {
      ...CATEGORY_PIE_CHART_OPTIONS,
      titleTextStyle: {color: onSurface},
      pieSliceBorderColor: surface,
      legend: {
        ...baseLegend,
        textStyle: {...baseLegend?.textStyle, color: onSurface},
      },
    };
    this.dataInfoCategoryPieChart.options = darkOptions;
  }

  private addSourceInfoClickListener() {
    const chart = this.tableRef?.table;
    const chartElement = this.chartElementRef?.nativeElement;
    if (!chart || !chartElement) {
      // TODO: b/429036372 - Using setTimeout to detect change is inefficient.
      setTimeout(() => {
        this.addSourceInfoClickListener();
      }, 100);
      return;
    }
    google.visualization.events.addListener(chart, 'ready', () => {
      this.renderer.listen(chartElement, 'click', (event: Event) => {
        const target = event.target;
        if (target instanceof HTMLElement) {
          if (target.classList.contains('source-info-cell')) {
            this.zone.run(() => {
              this.sourceFileAndLineNumber = target.textContent || '';
              this.stackTrace = target.getAttribute('title') || '';
            });
          }
        }
      });
    });
  }

  toggleShowStackTrace() {
    this.showStackTrace = !this.showStackTrace;
  }

  ngOnChanges(changes: SimpleChanges) {
    if (
      changes['sourceCodeServiceIsAvailable'] &&
      this.sourceCodeServiceIsAvailable
    ) {
      this.addSourceInfoClickListener();
    }
    const onlyThemeChanges = Object.keys(changes).every(
      (key) => key === 'scatterChartOptions' || key === 'darkTheme',
    );
    if (onlyThemeChanges) {
      if (changes['scatterChartOptions']) {
        this.updateAndDrawScatterChart();
      }
      if (changes['darkTheme']) {
        this.updateAndDrawPieCharts();
      }
      return;
    }
    this.update();
  }

  update() {
    this.parseData();
    // call inheried method to update table chart view
    this.updateView();
  }

  override parseData() {
    // base data already preprocessed in parent component
    if (!this.rooflineModelData) {
      return;
    }

    // process data for table chart
    // columns are used in parent logic to set the dataView
    this.columns = this.viewColumns;
    this.dataTable = this.rooflineModelData;

    // process data for pie chart
    this.pieChartDataProvider.parseData(
      JSON.parse(this.dataTable.toJSON()) as SimpleDataTable,
    );
    this.updateAndDrawPieCharts();

    // process data for roofline scatter chart
    if (this.rooflineSeriesData) {
      this.scatterChartDataProvider.parseData(
        JSON.parse(this.rooflineSeriesData.toJSON()) as SimpleDataTable,
      );
      this.updateAndDrawScatterChart();
    }
  }

  /**
   * Triggered when filter update event is emited
   * this is a temp solutino to make other charts view updated as well as the
   * table chart when filters are changed
   * TODO: remove this function when the Dashboard generalization is done
   * building dashboard with multiple charts
   */
  onUpdateFilters(filter: google.visualization.DataTableCellFilter) {
    this.updateFilters(filter);
    this.updateAndDrawPieCharts();
    this.updateAndDrawScatterChart();
    this.filterUpdated.emit(this.getFilters());
  }

  /**
   * Helper functiont to update data for pie chart and refresh view
   * TODO: update either chart component or Dashboard base class to generalize
   * building dashboard with multiple charts this is a temp solutino to make
   */
  updateAndDrawPieCharts() {
    if (!this.dataTable) return;
    const opCategoryIndex = this.dataTable.getColumnIndex('category');
    const opTotalSelfTimeIndex =
      this.dataTable.getColumnIndex('total_self_time');
    this.applyPieChartTheme();
    this.dataInfoCategoryPieChart.customChartDataProcessor =
      new CategoryTableDataProcessor(
        this.getFilters(),
        opCategoryIndex,
        opTotalSelfTimeIndex,
      );
    this.dataInfoCategoryPieChart.dataProvider.notifyCharts();
  }

  updateAndDrawScatterChart() {
    if (!this.rooflineSeriesData) return;
    this.dataInfoRooflineScatterChart.options = {
      ...SCATTER_CHART_OPTIONS,
      ...this.scatterChartOptions,
    };
    this.dataInfoRooflineScatterChart.dataProvider.notifyCharts();
  }
}
