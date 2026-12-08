import {
  ChangeDetectionStrategy,
  Component,
  EventEmitter,
  inject,
  Input,
  OnChanges,
  OnDestroy,
  OnInit,
  Output,
  SimpleChanges,
} from '@angular/core';
import {Store} from '@ngrx/store';
import {type DiffNode} from 'org_xprof/frontend/app/common/interfaces/op_profile_diff';
import {
  formatServingBadge,
  formatServingTooltip,
  getServingMetadata,
  normalizeServingMetadata,
} from 'org_xprof/frontend/app/common/utils/serving_metadata_utils';
import * as utils from 'org_xprof/frontend/app/common/utils/utils';
import {DATA_SERVICE_INTERFACE_TOKEN} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {updateSelectedOpNodeChainAction} from 'org_xprof/frontend/app/store/actions';
import {getOpAnalysisState} from 'org_xprof/frontend/app/store/selectors';
import {OpAnalysisState} from 'org_xprof/frontend/app/store/state';
import {type Node} from 'org_xprof/frontend/app/common/interfaces/op_profile.jsonpb_decls';
import {ReplaySubject} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

interface RankedChild {
  readonly node: Node;
  readonly wasted: number;
}

interface WastedTimeMetrics {
  readonly values: readonly number[];
  readonly total: number;
}

function p90CutoffIndex(
  values: readonly number[],
  target: number,
  maxCount: number,
): number {
  const targetCount = Math.min(maxCount, values.length);
  let tot = 0;
  for (let i = 0; i < targetCount; i++) {
    if (tot >= target) {
      return i;
    }
    tot += values[i];
  }
  return maxCount;
}

/**
 * Returns cleaned non-negative wasted times and their total for Top 90%
 * slicing, or undefined when any timed child has unmeasured wasted time or
 * total wasted time is non-positive (signaling fallback to backend rawTime
 * ordering and rawTime Top 90% slicing).
 */
function measurableWastedTimes(
  ranked: readonly RankedChild[],
): WastedTimeMetrics | undefined {
  const values: number[] = [];
  let total = 0;
  for (const {node, wasted} of ranked) {
    if (!Number.isFinite(wasted)) {
      if ((node?.metrics?.rawTime ?? 0) > 0) {
        return undefined;
      }
      values.push(0);
    } else {
      const clamped = wasted > 0 ? wasted : 0;
      values.push(clamped);
      total += clamped;
    }
  }
  return total > 0 ? {values, total} : undefined;
}

/** An op table entry view component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,
  standalone: false,
  selector: 'op-table-entry',
  templateUrl: './op_table_entry.ng.html',
  styleUrls: ['./op_table_entry.scss'],
})
export class OpTableEntry implements OnChanges, OnDestroy, OnInit {
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly dataService = inject(DATA_SERVICE_INTERFACE_TOKEN);
  private readonly store = inject(Store);

  /** The depth of node. */
  @Input() level = 0;

  /** The main node. */
  @Input() node?: Node;

  /** The root node. */
  @Input() rootNode?: Node;

  /** The session id. */
  @Input() sessionId = '';

  /** The list of modules. */
  @Input() moduleList: string[] = [];

  /** Session tags inherited from the parent table. */
  @Input() tags: string[] = [];

  /** The selected node. */
  @Input() selectedNode?: Node;

  /** The property to sort by waste time. */
  @Input() byWasted = false;

  /** The property to show top 90%. */
  @Input() showP90 = false;

  /** The number of children nodes to be shown. */
  @Input() childrenCount = 10;

  /** The event when the mouse enter or leave. */
  @Output() readonly hover = new EventEmitter<Node | null>();

  /** The event when the selection is changed. */
  @Output() readonly selected = new EventEmitter<Node>();

  // TODO(xprof): rename the variable to be more self-explanatory or add
  // docstring
  children: Node[] = [];
  expanded = false;
  barWidth = '';
  flameColor = '';
  name = '';
  offset = '';
  percent = '';
  provenance = '-';
  timeWasted = '';
  hbmFraction = '';
  flopsUtilization = '';
  hbmUtilization = '';
  hbmFlameColor = '';
  numLeftOut = 0;
  applyScalingFactor = false;
  kernelViewerLink = utils.NO_KERNEL_VIEWER_LINK;
  programServingBadgeText = '';
  programServingTooltipText = '';
  programServingAccessibleText = '';

  constructor() {
    this.store
      .select(getOpAnalysisState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((opAnalysisState: OpAnalysisState) => {
        const prev = this.applyScalingFactor;
        this.applyScalingFactor = opAnalysisState.applyScalingFactor;
        if (this.applyScalingFactor !== prev) {
          this.updateProperties();
        }
      });
  }

  asDiffNode(node?: Node): DiffNode | undefined {
    if (!node) return undefined;
    return node as DiffNode;
  }

  ngOnInit() {
    this.updateProperties();
  }

  ngOnChanges(changes: SimpleChanges) {
    this.updateProperties();
  }

  ngOnDestroy() {
    this.destroyed.next();
    this.destroyed.complete();
  }

  private updateKernelViewerLink() {
    this.kernelViewerLink = utils.getOpProfileKernelViewerLink({
      node: this.node,
      tags: this.tags,
      sessionId: this.sessionId,
      dataService: this.dataService,
      rootNode: this.rootNode,
      moduleList: this.moduleList,
    });
  }

  private updateProperties() {
    this.updateProgramServingMetadata();
    if (!this.node || !this.rootNode) {
      this.children = [];
      this.kernelViewerLink = utils.NO_KERNEL_VIEWER_LINK;
      return;
    }

    this.updateKernelViewerLink();

    if (this.level === 0) {
      this.expanded = true;
    }
    this.children = this.getChildren();
    this.numLeftOut = this.getLeftOut();

    const diffNode = this.node as DiffNode | undefined;
    const diffRoot = this.rootNode as DiffNode | undefined;
    const hasBaseline =
      !!diffNode?.baseline ||
      diffNode?.activeOnly ||
      diffNode?.baselineOnly ||
      !!diffRoot?.baseline;

    const activeFraction =
      this.node && this.rootNode && this.node.metrics
        ? utils.timeFraction(this.node, this.rootNode)
        : 0;
    const baseFraction =
      hasBaseline && diffNode?.baseline && diffRoot?.baseline
        ? utils.timeFraction(diffNode.baseline, diffRoot.baseline)
        : 0;

    if (
      this.node &&
      this.rootNode &&
      (this.node.metrics || diffNode?.baselineOnly)
    ) {
      this.percent = this.formatMetricDiff(
        activeFraction,
        baseFraction,
        hasBaseline,
        diffNode,
      );
      this.barWidth = diffNode?.baselineOnly
        ? '0'
        : utils.percent(activeFraction);
    } else {
      this.barWidth = '0';
      this.percent = '';
    }

    const utilization = utils.flopsUtilization(
      this.node,
      this.rootNode,
      this.applyScalingFactor,
    );
    let baseUtilization = NaN;
    if (hasBaseline && diffNode?.baseline) {
      baseUtilization = utils.flopsUtilization(
        diffNode.baseline,
        diffRoot?.baseline || this.rootNode,
        this.applyScalingFactor,
      );
    }
    this.flopsUtilization = this.formatMetricDiff(
      utilization,
      baseUtilization,
      hasBaseline,
      diffNode,
    );
    const colorUtilization = diffNode?.baselineOnly
      ? baseUtilization
      : utilization;
    this.flameColor = utils.flameColor(colorUtilization, 0.7, 1, Math.sqrt);

    this.name = this.node && this.node.name ? this.node.name : '';
    this.offset = this.level.toString() + 'em';
    this.provenance = utils.parseFrameworkOpType(this.node?.xla?.provenance);

    const activeWasted = utils.timeWasted(
      this.node,
      this.rootNode,
      this.applyScalingFactor,
    );
    let baseWasted = NaN;
    if (hasBaseline && diffNode?.baseline) {
      baseWasted = utils.timeWasted(
        diffNode.baseline,
        diffRoot?.baseline || this.rootNode,
        this.applyScalingFactor,
      );
    }
    this.timeWasted = this.formatMetricDiff(
      activeWasted,
      baseWasted,
      hasBaseline,
      diffNode,
    );

    const hbmType = utils.MemBwType.MEM_BW_TYPE_HBM_RW;
    let activeHbmFrac = NaN;
    if (
      this.node?.metrics?.rawBytesAccessedArray &&
      this.rootNode?.metrics?.rawBytesAccessedArray &&
      this.node.metrics.rawBytesAccessedArray.length > hbmType &&
      this.rootNode.metrics.rawBytesAccessedArray.length > hbmType &&
      this.rootNode.metrics.rawBytesAccessedArray[hbmType] !== 0
    ) {
      activeHbmFrac =
        this.node.metrics.rawBytesAccessedArray[hbmType] /
        this.rootNode.metrics.rawBytesAccessedArray[hbmType];
    }

    let baseHbmFrac = NaN;
    if (hasBaseline && diffNode?.baseline) {
      const baseRoot = diffRoot?.baseline || this.rootNode;
      if (
        diffNode.baseline.metrics?.rawBytesAccessedArray &&
        baseRoot?.metrics?.rawBytesAccessedArray &&
        diffNode.baseline.metrics.rawBytesAccessedArray.length > hbmType &&
        baseRoot.metrics.rawBytesAccessedArray.length > hbmType &&
        baseRoot.metrics.rawBytesAccessedArray[hbmType] !== 0
      ) {
        baseHbmFrac =
          diffNode.baseline.metrics.rawBytesAccessedArray[hbmType] /
          baseRoot.metrics.rawBytesAccessedArray[hbmType];
      }
    }
    this.hbmFraction = this.formatMetricDiff(
      activeHbmFrac,
      baseHbmFrac,
      hasBaseline,
      diffNode,
      /* defaultValueIfNull= */ '',
    );

    const hbmUtilization = utils.memoryBandwidthUtilization(
      this.node,
      utils.MemBwType.MEM_BW_TYPE_HBM_RW,
      this.applyScalingFactor,
    );
    let baseHbmUtil = NaN;
    if (hasBaseline && diffNode?.baseline) {
      baseHbmUtil = utils.memoryBandwidthUtilization(
        diffNode.baseline,
        utils.MemBwType.MEM_BW_TYPE_HBM_RW,
        this.applyScalingFactor,
      );
    }
    this.hbmUtilization = this.formatMetricDiff(
      hbmUtilization,
      baseHbmUtil,
      hasBaseline,
      diffNode,
    );
    const colorHbmUtil = diffNode?.baselineOnly ? baseHbmUtil : hbmUtilization;
    this.hbmFlameColor = utils.bwColor(colorHbmUtil);
  }

  /** Builds the serving label, its hover text, and its screen reader text. */
  private updateProgramServingMetadata() {
    this.programServingBadgeText = '';
    this.programServingTooltipText = '';
    this.programServingAccessibleText = '';
    if (!this.node || !this.rootNode) {
      return;
    }

    const normalized = normalizeServingMetadata(getServingMetadata(this.node));
    if (!normalized) {
      return;
    }

    this.programServingBadgeText = formatServingBadge(normalized);
    this.programServingTooltipText = formatServingTooltip(normalized);
    this.programServingAccessibleText = ` (${this.programServingTooltipText})`;
  }

  /**
   * Formats a percentage diff string for active, baseline, added, or removed ops.
   */
  private formatMetricDiff(
    activeVal: number,
    baseVal: number,
    hasBaseline: boolean,
    diffNode?: DiffNode,
    defaultValueIfNull = '-',
  ): string {
    if (hasBaseline) {
      if (diffNode?.activeOnly) {
        return !isNaN(activeVal)
          ? `${(activeVal * 100).toFixed(2)}% (Added)`
          : '-';
      } else if (diffNode?.baselineOnly) {
        return !isNaN(baseVal)
          ? `0.00% (base: ${(baseVal * 100).toFixed(2)}%)`
          : '-';
      } else if (!isNaN(activeVal) && !isNaN(baseVal)) {
        const activePct = activeVal * 100;
        const basePct = baseVal * 100;
        const diffPct = activePct - basePct;
        const deltaStr =
          diffPct >= 0 ? `+${diffPct.toFixed(2)}%` : `${diffPct.toFixed(2)}%`;
        return `${activePct.toFixed(2)}% (${deltaStr})`;
      }
    }
    return utils.percent(activeVal, defaultValueIfNull);
  }

  private get90ChildrenIndex(
    children: readonly Node[],
    wastedTimes?: WastedTimeMetrics,
  ): number {
    if (!this.showP90 || !this.node || children.length === 0) {
      return this.childrenCount;
    }

    if (wastedTimes) {
      return p90CutoffIndex(
        wastedTimes.values,
        wastedTimes.total * 0.9,
        this.childrenCount,
      );
    }

    if (!this.node.metrics?.rawTime) {
      return this.childrenCount;
    }

    const childRawTimes = children.map((child) => child?.metrics?.rawTime ?? 0);
    return p90CutoffIndex(
      childRawTimes,
      this.node.metrics.rawTime * 0.9,
      this.childrenCount,
    );
  }

  private getChildren(): Node[] {
    if (!this.node || !this.node.children || !this.rootNode) {
      return [];
    }
    const rootNode = this.rootNode;
    const applyP90 = Boolean(this.level) && this.showP90;
    let children: Node[] = this.node.children.slice();
    let wastedTimes: WastedTimeMetrics | undefined;
    if (this.byWasted) {
      const ranked: RankedChild[] = children.map((node) => ({
        node,
        wasted: utils.timeWasted(node, rootNode, this.applyScalingFactor),
      }));
      ranked.sort((a, b) => {
        if (isNaN(a.wasted) && isNaN(b.wasted)) {
          return 0;
        }
        if (isNaN(a.wasted)) {
          return 1;
        } else if (isNaN(b.wasted)) {
          return -1;
        }
        return b.wasted - a.wasted;
      });
      if (applyP90) {
        wastedTimes = measurableWastedTimes(ranked);
      }
      if (!applyP90 || wastedTimes) {
        children = ranked.map((entry) => entry.node);
      }
    }
    if (!this.level) {
      return children;
    }
    const k = this.get90ChildrenIndex(children, wastedTimes);
    return children.slice(0, k);
  }

  private getLeftOut(): number {
    if (!this.level || !this.node || !this.node.numChildren) return 0;
    return (
      this.node.numChildren - Math.min(this.childrenCount, this.children.length)
    );
  }

  onSelect($event: Node) {
    this.selected.emit($event);
    this.store.dispatch(
      updateSelectedOpNodeChainAction({
        selectedOpNodeName: this.node?.name,
      }),
    );
  }

  toggleExpanded() {
    this.expanded = !this.expanded;
    this.selected.emit(this.node);
  }
}
