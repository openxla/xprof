import {
  AfterViewChecked,
  AfterViewInit,
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  ComponentRef,
  ElementRef,
  input,
  Input,
  inputBinding,
  OnChanges,
  OnDestroy,
  SimpleChanges,
  viewChildren,
  ViewContainerRef,
} from '@angular/core';
import {MatIconModule} from '@angular/material/icon';
import {type MemoryProfileProto} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {GM3_ROOT_CLASS} from 'org_xprof/frontend/app/common/utils/gm3_flag';
import {humanReadableText} from 'org_xprof/frontend/app/common/utils/utils';
import {RackTooltip} from 'org_xprof/frontend/app/components/rack/tooltip/index';

interface SummaryTooltipSpec {
  readonly text: string;
  readonly label: string;
}

const SUMMARY_TOOLTIPS: readonly SummaryTooltipSpec[] = [
  {
    text: 'Where this happens on the Timeline Graph.',
    label: 'Timestamp info',
  },
  {
    text: 'Amount of memory (in GiBs) reserved on the stack',
    label: 'Stack Reservation info',
  },
  {
    text: 'Amount of memory (in GiBs) allocated on the heap',
    label: 'Heap Allocation info',
  },
  {
    text: 'Amount of memory (in GiBs) that is free (so Stack Reservation + Heap Allocation + Free Memory = Memory Capacity).',
    label: 'Free Memory info',
  },
  {
    text: 'The percentage of fragmentation (lower is better), It is defined as: Fragmentation = 100% * (1 - largest-chunk-of-free-memory / total-free-memory)',
    label: 'Fragmentation info',
  },
];

@Component({
  selector: 'gm3-summary-info-tooltip',
  standalone: true,
  imports: [MatIconModule, RackTooltip],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    rack-tooltip {
      margin-left: var(--spacing-1);
      vertical-align: middle;
    }

    .tooltip-trigger {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 0;
      border: none;
      border-radius: 50%;
      background: transparent;
      color: var(--mat-sys-on-surface-variant);
      cursor: pointer;
    }

    .tooltip-trigger:hover {
      color: var(--mat-sys-primary);
    }

    .tooltip-trigger:focus-visible {
      outline: 2px solid var(--mat-sys-primary);
      outline-offset: 2px;
    }
  `,
  template: `
    <rack-tooltip position="top" [text]="text()">
      <button type="button" class="tooltip-trigger" [attr.aria-label]="label()">
        <mat-icon
          fontSet="material-symbols-outlined"
          class="icon-md material-symbols-outlined"
          aria-hidden="true">info</mat-icon>
      </button>
    </rack-tooltip>
  `,
})
class Gm3SummaryInfoTooltip {
  readonly text = input.required<string>();
  readonly label = input.required<string>();
}

/** A memory profile summary view component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,standalone: false,
  selector: 'memory-profile-summary',
  templateUrl: './memory_profile_summary.ng.html',
  styleUrls: ['./memory_profile_summary.scss']
})
export class MemoryProfileSummary
  implements AfterViewInit, AfterViewChecked, OnChanges, OnDestroy
{
  /** The memory profile summary data. */
  @Input() data: MemoryProfileProto|null = null;

  /** The selected memory ID to show memory profile for. */
  @Input() memoryId = '';

  /**
   * Hosts Material 3 tooltip triggers. Angular adds a comment node to the DOM
   * when this query is first read, so read it only while GM3 is active.
   */
  private readonly tooltipAnchors = viewChildren('tooltipAnchor', {
    read: ViewContainerRef,
  });
  private readonly tooltipIcons = viewChildren('tooltipAnchor', {
    read: ElementRef,
  });
  private tooltipRefs: Array<ComponentRef<Gm3SummaryInfoTooltip>> = [];
  private legacyTooltips: Array<{parent: HTMLElement; icon: HTMLElement}> = [];
  private renderedGm3 = false;

  /** Follows the application shell's active Material 3 root class. */
  protected get gm3Enabled(): boolean {
    return (
      typeof document !== 'undefined' &&
      document.documentElement.classList.contains(GM3_ROOT_CLASS)
    );
  }

  constructor(private readonly changeDetector: ChangeDetectorRef) {}

  ngAfterViewInit() {
    this.memoryProfileSummary();
    this.syncTooltips();
    this.changeDetector.detectChanges();
  }

  ngAfterViewChecked() {
    this.syncTooltips();
  }

  ngOnDestroy() {
    this.destroyGm3Tooltips();
  }

  ngOnChanges(changes: SimpleChanges) {
    this.memoryProfileSummary();
  }

  memoryProfileSummary() {
    this.resetSummary();
    if (!this.data || !this.data.memoryIds || !this.data.memoryIds.length ||
        !this.data.memoryProfilePerAllocator) {
      return;
    }

    const allocatorProfile =
      this.data.memoryProfilePerAllocator[this.memoryId];
    if (!allocatorProfile) {
      return;
    }

    const summary = allocatorProfile.profileSummary;
    if (!summary || !summary.peakStats) {
      return;
    }
    const peakStats = summary.peakStats;

    let numAllocations = 0;
    let numDeallocations = 0;
    if (
      summary.numAllocations === undefined ||
      summary.numDeallocations === undefined
    ) {
      // If version is set to 1, this means the backend is using the new
      // snapshot sampling algorithm, timeline data is stored in
      // sampledTimelineSnapshots.
      const snapshots =
        (this.data.version === 1
          ? allocatorProfile.sampledTimelineSnapshots
          : allocatorProfile.memoryProfileSnapshots) || [];
      for (const snapshot of snapshots) {
        const activity = snapshot?.activityMetadata?.memoryActivity;
        if (activity === 'ALLOCATION') {
          numAllocations++;
        } else if (activity === 'DEALLOCATION') {
          numDeallocations++;
        }
      }
    }

    this.numAllocations =
      summary.numAllocations !== undefined
        ? Number(summary.numAllocations)
        : numAllocations;
    this.numDeallocations =
      summary.numDeallocations !== undefined
        ? Number(summary.numDeallocations)
        : numDeallocations;
    this.memoryCapacity =
        humanReadableText(Number(summary.memoryCapacity) || 0);
    this.peakHeapUsageLifetime =
        humanReadableText(Number(summary.peakBytesUsageLifetime) || 0);
    this.timestampAtPeakMs =
        this.picoToMilli(summary.peakStatsTimePs).toFixed(1);
    this.peakMemUsageProfile =
        humanReadableText(Number(peakStats.peakBytesInUse) || 0);
    this.stackAtPeak =
        humanReadableText(Number(peakStats.stackReservedBytes) || 0);
    this.heapAtPeak =
        humanReadableText(Number(peakStats.heapAllocatedBytes) || 0);
    this.freeAtPeak = humanReadableText(Number(peakStats.freeMemoryBytes) || 0);
    this.fragmentationAtPeakPct =
        ((peakStats.fragmentation || 0) * 100).toFixed(2) + '%';
  }

  private resetSummary() {
    this.numAllocations = 0;
    this.numDeallocations = 0;
    this.memoryCapacity = '';
    this.peakHeapUsageLifetime = '';
    this.peakMemUsageProfile = '';
    this.timestampAtPeakMs = '';
    this.stackAtPeak = '';
    this.heapAtPeak = '';
    this.freeAtPeak = '';
    this.fragmentationAtPeakPct = '';
  }

  picoToMilli(timePs: string|undefined) {
    if (!timePs) return 0;
    return Number(timePs) / Math.pow(10, 9);
  }

  private syncTooltips(): void {
    const enabled = this.gm3Enabled;
    if (enabled === this.renderedGm3) {
      return;
    }
    this.renderedGm3 = enabled;

    if (enabled) {
      if (this.legacyTooltips.length === 0) {
        const legacy: Array<{parent: HTMLElement; icon: HTMLElement}> = [];
        for (const ref of this.tooltipIcons()) {
          const icon: unknown = ref.nativeElement;
          if (icon instanceof HTMLElement && icon.parentElement) {
            legacy.push({parent: icon.parentElement, icon});
          }
        }
        this.legacyTooltips = legacy;
      }
      const anchors = this.tooltipAnchors();
      const refs: Array<ComponentRef<Gm3SummaryInfoTooltip>> = [];
      for (let index = 0; index < anchors.length; index++) {
        const spec = SUMMARY_TOOLTIPS[index];
        if (!spec) {
          continue;
        }
        const ref = anchors[index].createComponent(Gm3SummaryInfoTooltip, {
          bindings: [
            inputBinding('text', () => spec.text),
            inputBinding('label', () => spec.label),
          ],
        });
        ref.changeDetectorRef.detectChanges();
        refs.push(ref);
      }
      this.tooltipRefs = refs;
      for (const {icon} of this.legacyTooltips) {
        icon.remove();
      }
    } else {
      this.destroyGm3Tooltips();
      for (const {parent, icon} of this.legacyTooltips) {
        if (!icon.isConnected) {
          parent.appendChild(icon);
        }
      }
    }
  }

  private destroyGm3Tooltips(): void {
    for (const ref of this.tooltipRefs) {
      ref.destroy();
    }
    this.tooltipRefs = [];
  }

  title = 'Memory Profile Summary';
  numAllocations = 0;
  numDeallocations = 0;
  memoryCapacity = '';
  peakHeapUsageLifetime = '';
  peakMemUsageProfile = '';
  timestampAtPeakMs = '';
  stackAtPeak = '';
  heapAtPeak = '';
  freeAtPeak = '';
  fragmentationAtPeakPct = '';
}
