import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  ElementRef,
  EventEmitter,
  HostListener,
  inject,
  Input,
  NgZone,
  OnChanges,
  Output,
  SimpleChanges,
  ViewChild,
} from '@angular/core';
import {type SimpleDataTable} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {loadGoogleChartPackages} from 'org_xprof/frontend/app/common/utils/utils';

const MAX_CHART_WIDTH = 800;
const DARK_LATENCY_SERIES_COLORS = ['orange', '#8ab4f8', 'red'];

/** An inference latency chart view component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,standalone: false,
  selector: 'inference-latency-chart',
  templateUrl: './inference_latency_chart.ng.html',
  styleUrls: ['./inference_latency_chart.scss'],
})
export class InferenceLatencyChart implements AfterViewInit, OnChanges {
  /** The inference latency data. */
  @Input() inferenceLatencyData?: SimpleDataTable;

  @ViewChild('chart', {static: false}) chartRef!: ElementRef;
  private readonly destroyRef = inject(DestroyRef);
  private readonly ngZone = inject(NgZone);
  @Output() readonly ready = new EventEmitter<void>();

  title = 'Inference Session Latency Breakdown';
  height = 300;
  width = 0;
  chart: google.visualization.ColumnChart | null = null;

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

    const newWidth = Math.min(
      MAX_CHART_WIDTH,
      this.chartRef.nativeElement.offsetWidth,
    );

    if (!this.chart || !this.inferenceLatencyData || this.width === newWidth) {
      return;
    }
    this.width = newWidth;

    const dataTable = new google.visualization.DataTable(
      this.inferenceLatencyData,
    );
    const dataView = new google.visualization.DataView(dataTable);
    dataView.setColumns([
      0,
      1,
      2,
      3,
      {
        calc: 'stringify',
        sourceColumn: 4,
        type: 'string',
        role: 'annotation',
      },
    ]);

    const darkOptions = this.getDarkThemeChartOptions();
    const options = {
      title: 'Inference Session Latency at Percentile',
      titleTextStyle: {bold: true},
      hAxis: {title: 'Percentile', showTextEvery: 1},
      vAxis: {
        title: 'Session Latency Breakdown',
        format: '###.####ms',
        minValue: 0,
      },
      legend: {position: 'right', maxLines: 3},
      bar: {groupWidth: '35%'},
      chartArea: {left: 100, width: '65%'},
      colors: ['orange', 'blue', 'red'],
      height: this.height,
      isStacked: true,
      annotations: {
        alwaysOutside: true,
        textStyle: {bold: true, color: 'black'},
      },
      ...darkOptions,
    };
    this.chart.draw(
      dataView,
      options as google.visualization.ColumnChartOptions,
    );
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

  private getDarkThemeChartOptions(): Partial<google.visualization.ColumnChartOptions> {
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
      colors: DARK_LATENCY_SERIES_COLORS,
      titleTextStyle: {bold: true, color: textColor},
      legend: {
        position: 'right',
        maxLines: 3,
        textStyle: {color: textColor},
      },
      hAxis: {
        title: 'Percentile',
        showTextEvery: 1,
        titleTextStyle: {color: textColor},
        textStyle: {color: secondaryTextColor},
        gridlines: {color: gridlineColor},
        minorGridlines: {color: minorGridlineColor},
        baselineColor: gridlineColor,
      },
      vAxis: {
        title: 'Session Latency Breakdown',
        format: '###.####ms',
        minValue: 0,
        titleTextStyle: {color: textColor},
        textStyle: {color: secondaryTextColor},
        gridlines: {color: gridlineColor},
        minorGridlines: {color: minorGridlineColor},
        baselineColor: gridlineColor,
      },
      annotations: {
        alwaysOutside: true,
        textStyle: {bold: true, color: textColor},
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
      this.chart = new google.visualization.ColumnChart(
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
