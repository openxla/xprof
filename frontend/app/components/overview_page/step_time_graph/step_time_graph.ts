import {AfterViewInit, ChangeDetectionStrategy, Component, DestroyRef, ElementRef, EventEmitter, HostListener, inject, Input, NgZone, OnChanges, Output, SimpleChanges, ViewChild} from '@angular/core';
import {STACK_CHART_FILL_COLORS} from 'org_xprof/frontend/app/common/constants/constants';
import {type InputPipelineAnalysis} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {clampDataTableNumericValues} from 'org_xprof/frontend/app/common/utils/chart_utils';
import {loadGoogleChartPackages} from 'org_xprof/frontend/app/common/utils/utils';

const MAX_CHART_WIDTH = 800;
const COLORS_FOR_GPU = [
  '#4b7b4b',
  '#8d6708',
  '#d252b2',
  '#2a7ab0',
  '#e65722',
  '#8b0000',
  '#000000',
  '#005555',
  '#483d8b',
];
const DARK_SERIES_COLOR_REMAP: Readonly<Record<string, string>> = {
  '#000000': '#c4c7c5',
  '#8b0000': '#f28b82',
  '#005555': '#4dd0e1',
  '#483d8b': '#a8a4ff',
  '#545454': '#a8a8a8',
};

function remapSeriesColorsForDarkTheme(colors: readonly string[]): string[] {
  return colors.map(
    (color) => DARK_SERIES_COLOR_REMAP[color.toLowerCase()] ?? color,
  );
}

const COLORS_FOR_GPU_DARK = remapSeriesColorsForDarkTheme(COLORS_FOR_GPU);

/** A step-time graph view component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,standalone: false,
  selector: 'step-time-graph',
  templateUrl: './step_time_graph.ng.html',
  styleUrls: ['./step_time_graph.scss']
})
export class StepTimeGraph implements AfterViewInit, OnChanges {
  /** The input pipeline analyis data. */
  @Input() inputPipelineAnalysis: InputPipelineAnalysis|null = null;

  /** The default column colors. */
  @Input() columnColors = STACK_CHART_FILL_COLORS;

  @ViewChild('chart', {static: false}) chartRef!: ElementRef;
  private readonly destroyRef = inject(DestroyRef);
  private readonly ngZone = inject(NgZone);
  @Output() readonly ready = new EventEmitter<void>();

  title = 'Step-time Graph';
  height = 300;
  width = 0;
  chart: google.visualization.AreaChart|null = null;

  ngAfterViewInit() {
    this.loadGoogleChart();
    this.observeThemeChanges();
  }

  ngOnChanges(changes: SimpleChanges) {
    this.width = 0;
    this.drawChart();
  }

  @HostListener('window:resize')
  onResize() {
    this.drawChart();
  }

  drawChart() {
    if (!this.chartRef) {
      return;
    }

    const newWidth =
        Math.min(MAX_CHART_WIDTH, this.chartRef.nativeElement.offsetWidth);

    if (!this.chart || !this.inputPipelineAnalysis || this.width === newWidth) {
      return;
    }

    const dataTable =
        new google.visualization.DataTable(this.inputPipelineAnalysis);
    const columnsIds =
        dataTable.getTableProperty('step_time_graph_column_ids').split(',');
    const isDark = this.isDarkTheme();
    let colors = isDark
      ? remapSeriesColorsForDarkTheme(this.columnColors)
      : this.columnColors;
    this.height = 300;
    this.inputPipelineAnalysis.p = this.inputPipelineAnalysis.p || {};
    if ((this.inputPipelineAnalysis.p['hardware_type'] || 'TPU') !== 'TPU') {
      colors = isDark ? COLORS_FOR_GPU_DARK : COLORS_FOR_GPU;
      this.height = 400;
    }

    let i = 0;
    while (i < dataTable.getNumberOfColumns()) {
      if (!columnsIds.includes(dataTable.getColumnId(i))) {
        dataTable.removeColumn(i);
        continue;
      }
      i++;
    }

    clampDataTableNumericValues(dataTable, /* startCol= */ 1);

    const showTextEvery =
        Math.max(1, Math.floor(dataTable.getNumberOfRows() / 10));
    const darkOptions = this.getDarkThemeChartOptions(showTextEvery);
    const options = {
      title: 'Step Time (in milliseconds)',
      titleTextStyle: {bold: true},
      hAxis: {
        title: 'Step Number',
        showTextEvery,
        textStyle: {bold: true},
      },
      vAxis: {
        format: '###.####',
        minValue: 0,
        viewWindow: {min: 0},
        textStyle: {bold: true},
      },
      chartArea: {left: 50, width: '60%'},
      colors: colors,
      height: this.height,
      isStacked: true,
      ...darkOptions,
    };
    this.chart.draw(dataTable, options);
  }

  private isDarkTheme(): boolean {
    const docEl = document.documentElement;
    const body = document.body;
    if (
      docEl.classList.contains('dark-theme') ||
      docEl.classList.contains('dark') ||
      docEl.getAttribute('data-theme') === 'dark' ||
      body.classList.contains('dark-theme') ||
      body.getAttribute('data-theme') === 'dark'
    ) {
      return true;
    }
    const chartEl = this.chartRef?.nativeElement;
    return (
      chartEl instanceof Element &&
      Boolean(chartEl.closest('[data-theme="dark"]'))
    );
  }

  private getDarkThemeChartOptions(showTextEvery: number): Partial<google.visualization.AreaChartOptions> {
    if (!this.isDarkTheme()) {
      return {};
    }
    const chartEl = this.chartRef?.nativeElement;
    const style =
      chartEl instanceof Element
        ? getComputedStyle(chartEl)
        : getComputedStyle(document.documentElement);
    const textColor =
      style.getPropertyValue('--mat-sys-on-surface').trim() || '#e6e1e5';
    const secondaryTextColor =
      style.getPropertyValue('--mat-sys-on-surface-variant').trim() ||
      '#cac4d0';
    const gridlineColor =
      style.getPropertyValue('--mat-sys-outline-variant').trim() || '#44474e';
    const minorGridlineColor =
      style.getPropertyValue('--mat-sys-surface-container-high').trim() ||
      'transparent';
    return {
      backgroundColor: 'transparent',
      titleTextStyle: {bold: true, color: textColor},
      legend: {textStyle: {color: textColor}},
      hAxis: {
        title: 'Step Number',
        showTextEvery,
        titleTextStyle: {color: textColor},
        textStyle: {bold: true, color: secondaryTextColor},
        gridlines: {color: gridlineColor},
        minorGridlines: {color: minorGridlineColor},
        baselineColor: gridlineColor,
      },
      vAxis: {
        format: '###.####',
        minValue: 0,
        viewWindow: {min: 0},
        textStyle: {bold: true, color: secondaryTextColor},
        gridlines: {color: gridlineColor},
        minorGridlines: {color: minorGridlineColor},
        baselineColor: gridlineColor,
      },
    };
  }

  private observeThemeChanges() {
    if (typeof MutationObserver === 'undefined') {
      return;
    }
    this.ngZone.runOutsideAngular(() => {
      let lastIsDark = this.isDarkTheme();
      const observer = new MutationObserver(() => {
        const nextIsDark = this.isDarkTheme();
        if (nextIsDark === lastIsDark) {
          return;
        }
        lastIsDark = nextIsDark;
        this.width = 0;
        this.drawChart();
      });
      const rootConfig = {
        attributes: true,
        attributeFilter: ['class', 'data-theme'],
      };
      observer.observe(document.documentElement, rootConfig);
      if (document.body) {
        observer.observe(document.body, rootConfig);
      }
      const chartEl = this.chartRef?.nativeElement;
      if (chartEl instanceof Element) {
        const ancestorConfig = {
          attributes: true,
          attributeFilter: ['data-theme'],
        };
        let ancestor = chartEl.parentElement;
        while (
          ancestor &&
          ancestor !== document.body &&
          ancestor !== document.documentElement
        ) {
          observer.observe(ancestor, ancestorConfig);
          ancestor = ancestor.parentElement;
        }
      }
      this.destroyRef.onDestroy(() => {
        observer.disconnect();
      });
    });
  }

  loadGoogleChart() {
    const cancelLoad = loadGoogleChartPackages(['corechart'], () => {
      this.chart = new google.visualization.AreaChart(
        this.chartRef.nativeElement,
      );
      google.visualization.events.addListener(this.chart, 'ready', () => {
        this.ready.emit();
      });
      this.drawChart();
    });
    this.destroyRef.onDestroy(cancelLoad);
  }
}
