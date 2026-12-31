import {
  AfterViewChecked,
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  ComponentRef,
  DestroyRef,
  ElementRef,
  HostListener,
  inject,
  Input,
  inputBinding,
  OnChanges,
  OnDestroy,
  signal,
  SimpleChanges,
  viewChild,
  ViewChild,
  ViewContainerRef,
} from '@angular/core';
import {
  type HloModule,
  type MemoryProfileProto,
  MemoryProfileSnapshot,
} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {GM3_ROOT_CLASS} from 'org_xprof/frontend/app/common/utils/gm3_flag';
import {
  applyChartThemeOptions,
  observeDarkThemeChanges,
} from 'org_xprof/frontend/app/common/utils/chart_theme';
import {
  bytesToGiBs,
  loadGoogleChartPackages,
  picoToMilli,
} from 'org_xprof/frontend/app/common/utils/utils';
import {RackButton} from 'org_xprof/frontend/app/components/rack/button/index';

const MAX_CHART_WIDTH = 1500;

/** A Memory Timeline Graph view component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,
  standalone: false,
  selector: 'memory-timeline-graph',
  templateUrl: './memory_timeline_graph.ng.html',
  styleUrls: ['./memory_timeline_graph.scss'],
})
export class MemoryTimelineGraph
  implements AfterViewInit, AfterViewChecked, OnChanges, OnDestroy
{
  /** The memory profile data. */
  @Input() memoryProfileProto: MemoryProfileProto | null = null;

  /** The selected memory ID to show memory profile for. */
  @Input() memoryId = '';

  @ViewChild('chart', {static: false}) chartRef!: ElementRef;
  private readonly destroyRef = inject(DestroyRef);
  private readonly sortControlsEl =
    viewChild<ElementRef<HTMLElement>>('sortControls');

  /**
   * Hosts Material 3 sort buttons. Angular adds a comment node to the DOM when
   * this query is first read, so read it only while GM3 is active.
   */
  private readonly sortAnchor = viewChild('sortAnchor', {
    read: ViewContainerRef,
  });
  private sortIdButtonRef?: ComponentRef<RackButton>;
  private sortStartButtonRef?: ComponentRef<RackButton>;
  private legacyButtons: HTMLButtonElement[] = [];
  private renderedGm3 = false;
  private readonly sortByIdAscSignal = signal(true);
  private readonly sortByStartAscSignal = signal(true);
  private readonly handleSortIdClick = () => {
    this.sortHloModulesById();
  };
  private readonly handleSortStartClick = () => {
    this.sortHloModulesByStartTime();
  };

  /** Follows the application shell's active Material 3 root class. */
  get gm3Enabled(): boolean {
    return (
      typeof document !== 'undefined' &&
      document.documentElement.classList.contains(GM3_ROOT_CLASS)
    );
  }

  title = 'Memory Timeline Graph';
  height = 465;
  width = 0;
  chart: google.visualization.AreaChart | null = null;
  minHloStartTimeMs = 0;
  maxHloEndTimeMs = 0;
  allHloModules: HloModule[] = [];
  hloModules: HloModule[] = [];
  timeFilter = '';
  selectedHloModule: HloModule | null = null;
  readonly picoToMilli = picoToMilli;
  sortByStartTimeAscending = true;
  sortByIdAscending = true;

  ngAfterViewInit() {
    this.loadGoogleChart();
    this.syncSortButtons();
    this.destroyRef.onDestroy(
      observeDarkThemeChanges(() => {
        this.drawChart();
      }, this.chartRef?.nativeElement),
    );
  }

  ngAfterViewChecked() {
    this.syncSortButtons();
  }

  ngOnDestroy() {
    this.destroyRackButtons();
  }

  ngOnChanges(changes: SimpleChanges) {
    this.allHloModules = this.memoryProfileProto?.hloModules || [];
    if (this.allHloModules.length > 0) {
      this.minHloStartTimeMs = Math.min(
        ...this.allHloModules.map((m) => this.picoToMilli(m.startTimePs)),
      );
      this.maxHloEndTimeMs = Math.max(
        ...this.allHloModules.map((m) => this.picoToMilli(m.endTimePs)),
      );
    } else {
      this.minHloStartTimeMs = 0;
      this.maxHloEndTimeMs = 0;
    }
    this.hloModules = [...this.allHloModules];
    this.timeFilter = '';
    this.selectedHloModule = null;
    this.sortByStartTimeAscending = true;
    this.sortByIdAscending = true;
    setTimeout(() => {
      this.width = 0;
      this.drawChart();
    }, 100);
  }

  applyFilter() {
    const trimmedFilter = this.timeFilter.trim();
    const filterValue = Number(trimmedFilter);
    if (
      trimmedFilter === '' ||
      isNaN(filterValue) ||
      filterValue < this.minHloStartTimeMs ||
      filterValue > this.maxHloEndTimeMs
    ) {
      this.hloModules = [...this.allHloModules];
    } else {
      this.hloModules = this.allHloModules.filter((module) => {
        const startTimeMs = this.picoToMilli(module.startTimePs);
        const endTimeMs = this.picoToMilli(module.endTimePs);
        return filterValue >= startTimeMs && filterValue <= endTimeMs;
      });
    }
    this.sortByIdAscending = true;
    this.sortByStartTimeAscending = false;
    this.sortHloModulesByStartTime();
    if (
      this.selectedHloModule &&
      !this.hloModules.includes(this.selectedHloModule)
    ) {
      this.selectedHloModule = null;
      this.drawChart();
    }
  }

  @HostListener('window:resize')
  onResize() {
    this.drawChart();
  }

  selectHloModule(module: HloModule) {
    this.selectedHloModule = this.selectedHloModule === module ? null : module;
    this.drawChart();
  }

  sortHloModulesByStartTime() {
    this.sortByStartTimeAscending = !this.sortByStartTimeAscending;
    this.hloModules.sort((a, b) => {
      const result =
        (Number(a.startTimePs) || 0) - (Number(b.startTimePs) || 0);
      return this.sortByStartTimeAscending ? result : -result;
    });
  }

  sortHloModulesById() {
    this.sortByIdAscending = !this.sortByIdAscending;
    this.hloModules.sort((a, b) => {
      const result = (Number(a.id) || 0) - (Number(b.id) || 0);
      return this.sortByIdAscending ? result : -result;
    });
  }

  drawChart() {
    if (
      !this.chartRef ||
      !this.chart ||
      !this.memoryProfileProto ||
      !this.memoryProfileProto.memoryProfilePerAllocator
    ) {
      return;
    }

    if (this.memoryId === '') {
      this.chart.clearChart();
      return;
    }

    this.width = Math.min(
      MAX_CHART_WIDTH,
      this.chartRef.nativeElement.offsetWidth,
    );

    const allocatorProfile =
      this.memoryProfileProto.memoryProfilePerAllocator[this.memoryId];
    if (!allocatorProfile) {
      this.chart.clearChart();
      return;
    }

    let snapshots = allocatorProfile.memoryProfileSnapshots;
    // If version is set to 1, this means the backend is using the new snapshot
    // sampling algorithm, timeline data is stored in sampledTimelineSnapshots.
    if (this.memoryProfileProto.version === 1) {
      snapshots = allocatorProfile.sampledTimelineSnapshots;
    }

    if (!snapshots) {
      this.chart.clearChart();
      return;
    }
    snapshots.sort((a, b) => Number(a.timeOffsetPs) - Number(b.timeOffsetPs));

    // CPU allocator does not provide the free memory bytes stats, in this case,
    // do not display the free memory line in timeline graph.
    let hasFreeMemoryData = false;
    for (let i = 0; i < snapshots.length; i++) {
      const stats = snapshots[i].aggregationStats;
      if (stats && stats.freeMemoryBytes !== '0') {
        hasFreeMemoryData = true;
        break;
      }
    }

    const dataTable = new google.visualization.DataTable();
    dataTable.addColumn('number', 'timestamp(ps)');
    dataTable.addColumn('number', 'stack');
    dataTable.addColumn('number', 'heap');
    dataTable.addColumn({type: 'string', role: 'tooltip'});
    if (hasFreeMemoryData) {
      dataTable.addColumn('number', 'free');
    }
    dataTable.addColumn('number', 'fragmentation');

    for (let i = 0; i < snapshots.length; i++) {
      const stats = snapshots[i].aggregationStats;
      if (!stats || !snapshots[i].timeOffsetPs) {
        continue;
      }
      const row = [
        picoToMilli(snapshots[i].timeOffsetPs),
        bytesToGiBs(stats.stackReservedBytes),
        bytesToGiBs(stats.heapAllocatedBytes),
        this.getMetadataTooltip(snapshots[i]),
      ];
      if (hasFreeMemoryData) {
        row.push(bytesToGiBs(stats.freeMemoryBytes));
      }
      row.push((stats.fragmentation || 0) * 100);
      dataTable.addRow(row);
    }

    const fragmentationProperty = {
      'targetAxisIndex': 1, // Using string parameter to prevent renaming.
      type: 'line',
      lineDashStyle: [4, 4],
    };
    const lineProperty = {'targetAxisIndex': 0};
    const seriesWithFreeMemory = {
      0: lineProperty,
      1: lineProperty,
      2: lineProperty,
      3: fragmentationProperty,
    };
    const seriesWithoutFreeMemory = {
      0: lineProperty,
      1: lineProperty,
      2: fragmentationProperty,
    };

    const options = {
      curveType: 'none',
      chartArea: {left: 60, right: 60, width: '100%'},
      hAxis: {
        title: 'Timestamp (ms)',
        textStyle: {bold: true},
        viewWindow:
          this.selectedHloModule &&
          this.selectedHloModule.startTimePs &&
          this.selectedHloModule.endTimePs
            ? {
                min: picoToMilli(this.selectedHloModule.startTimePs),
                max: picoToMilli(this.selectedHloModule.endTimePs),
              }
            : {min: null, max: null},
      },
      vAxes: {
        0: {
          title: 'Memory Usage (GiBs)',
          minValue: 0,
          textStyle: {bold: true},
        },
        1: {
          title: 'Fragmentation (%)',
          minValue: 0,
          maxValue: 100,
          textStyle: {bold: true},
        },
      },
      series: hasFreeMemoryData
        ? seriesWithFreeMemory
        : seriesWithoutFreeMemory,
      // tslint:disable-next-line:no-any
      legend: {position: 'top' as any},
      tooltip: {
        trigger: 'selection',
      },
      colors: ['red', 'orange', 'green'],
      height: this.height,
      isStacked: true,
      explorer: {
        actions: ['dragToZoom', 'rightClickToReset'],
        maxZoomIn: 0.001,
        maxZoomOut: 10,
      },
    };
    const themedOptions = applyChartThemeOptions(
      options as google.visualization.AreaChartOptions,
      this.chartRef.nativeElement,
    );
    this.chart.draw(dataTable, themedOptions);
    return dataTable;
  }

  getMetadataTooltip(snapshot: MemoryProfileSnapshot | undefined) {
    if (!snapshot) return '';
    const timestampMs = picoToMilli(snapshot.timeOffsetPs);
    const stats = snapshot.aggregationStats;
    const metadata = snapshot.activityMetadata;
    if (
      !stats ||
      !metadata ||
      !metadata.requestedBytes ||
      !metadata.allocationBytes ||
      !metadata.memoryActivity
    ) {
      return '';
    }
    let requestedSizeGib = bytesToGiBs(metadata.requestedBytes);
    let allocationSizeGib = bytesToGiBs(metadata.allocationBytes);
    if (metadata.memoryActivity === 'DEALLOCATION') {
      requestedSizeGib = -requestedSizeGib;
      allocationSizeGib = -allocationSizeGib;
    }
    const memInUseGib = bytesToGiBs(
      Number(stats.stackReservedBytes) + Number(stats.heapAllocatedBytes),
    ).toFixed(4);
    let metadataTooltip = 'timestamp(ms): ' + timestampMs.toFixed(1);
    metadataTooltip += '\nevent: ' + metadata.memoryActivity.toLowerCase();
    if (Number(metadata.requestedBytes) > 0) {
      metadataTooltip +=
        '\nrequested_size(GiBs): ' + requestedSizeGib.toFixed(4);
    }
    metadataTooltip +=
      '\nallocation_size(GiBs): ' + allocationSizeGib.toFixed(4);
    if (metadata.tfOpName) {
      metadataTooltip += '\ntf_op: ' + metadata.tfOpName;
    }
    if (metadata.stepId) {
      metadataTooltip += '\nstep_id: ' + metadata.stepId;
    }
    if (metadata.regionType) {
      metadataTooltip += '\nregion_type: ' + metadata.regionType;
    }
    if (metadata.dataType && metadata.dataType !== 'INVALID') {
      metadataTooltip += '\ndata_type: ' + metadata.dataType;
    }
    if (metadata.tensorShape) {
      metadataTooltip += '\ntensor_shape: ' + metadata.tensorShape;
    }
    metadataTooltip += '\n\nmemory_in_use(GiBs): ' + memInUseGib;
    return metadataTooltip;
  }

  loadGoogleChart() {
    const cancelLoad = loadGoogleChartPackages(['corechart'], () => {
      this.chart = new google.visualization.AreaChart(
        this.chartRef.nativeElement,
      );
      this.drawChart();
    });
    this.destroyRef.onDestroy(cancelLoad);
  }

  private syncSortButtons(): void {
    this.sortByIdAscSignal.set(this.sortByIdAscending);
    this.sortByStartAscSignal.set(this.sortByStartTimeAscending);

    const controlsEl = this.sortControlsEl()?.nativeElement;
    if (!controlsEl) {
      this.destroyRackButtons();
      this.renderedGm3 = false;
      this.legacyButtons = [];
      return;
    }

    const enabled = this.gm3Enabled;
    if (enabled === this.renderedGm3) {
      return;
    }
    this.renderedGm3 = enabled;

    if (enabled) {
      if (this.legacyButtons.length === 0) {
        this.legacyButtons = Array.from(
          controlsEl.querySelectorAll<HTMLButtonElement>(
            'button[mat-stroked-button]',
          ),
        );
      }
      const anchor = this.sortAnchor();
      if (anchor) {
        this.sortIdButtonRef = this.createSortButton(
          anchor,
          'sort-by-id-button',
          'Sort by ID',
          () => (this.sortByIdAscSignal() ? 'arrow_upward' : 'arrow_downward'),
          () =>
            'Sort by ID ' +
            (this.sortByIdAscSignal() ? 'descending' : 'ascending'),
          this.handleSortIdClick,
        );
        this.sortStartButtonRef = this.createSortButton(
          anchor,
          'sort-by-start-time-button',
          'Sort by Start Time',
          () =>
            this.sortByStartAscSignal() ? 'arrow_upward' : 'arrow_downward',
          () =>
            'Sort by Start Time ' +
            (this.sortByStartAscSignal() ? 'descending' : 'ascending'),
          this.handleSortStartClick,
        );
      }
      for (const btn of this.legacyButtons) {
        btn.remove();
      }
    } else {
      this.destroyRackButtons();
      for (const btn of this.legacyButtons) {
        if (!btn.isConnected) {
          controlsEl.appendChild(btn);
        }
      }
    }
  }

  private createSortButton(
    anchor: ViewContainerRef,
    className: string,
    label: string,
    trailingIcon: () => string,
    ariaLabel: () => string,
    onClick: () => void,
  ): ComponentRef<RackButton> {
    const ref = anchor.createComponent(RackButton, {
      bindings: [
        inputBinding('variant', () => 'outlined'),
        inputBinding('size', () => 'compact'),
        inputBinding('color', () => 'primary'),
        inputBinding('label', () => label),
        inputBinding('trailingIcon', trailingIcon),
        inputBinding('aria-label', ariaLabel),
      ],
    });
    const host = ref.location.nativeElement as HTMLElement;
    host.classList.add(className);
    host.addEventListener('click', onClick);
    ref.changeDetectorRef.detectChanges();
    return ref;
  }

  private destroyRackButtons(): void {
    if (this.sortIdButtonRef) {
      (
        this.sortIdButtonRef.location.nativeElement as HTMLElement
      ).removeEventListener('click', this.handleSortIdClick);
      this.sortIdButtonRef.destroy();
      this.sortIdButtonRef = undefined;
    }
    if (this.sortStartButtonRef) {
      (
        this.sortStartButtonRef.location.nativeElement as HTMLElement
      ).removeEventListener('click', this.handleSortStartClick);
      this.sortStartButtonRef.destroy();
      this.sortStartButtonRef = undefined;
    }
  }
}
