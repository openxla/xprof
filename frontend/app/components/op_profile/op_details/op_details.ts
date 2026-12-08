import {
  ChangeDetectionStrategy,
  Component,
  EventEmitter,
  inject,
  Input,
  OnDestroy,
  Output,
} from '@angular/core';
import {Store} from '@ngrx/store';
import {KERNEL_VIEWER_BUTTON_LABEL} from 'org_xprof/frontend/app/common/constants/constants';
import {NavigationEvent} from 'org_xprof/frontend/app/common/interfaces/navigation_event';
import {type DiffNode} from 'org_xprof/frontend/app/common/interfaces/op_profile_diff';
import {
  getServingMetadata,
  type NormalizedServingMetadata,
  normalizeServingMetadata,
} from 'org_xprof/frontend/app/common/utils/serving_metadata_utils';
import * as utils from 'org_xprof/frontend/app/common/utils/utils';
import {DATA_SERVICE_INTERFACE_TOKEN} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {
  getActiveOpProfileNodeState,
  getOpAnalysisState,
  getOpProfileRootNode,
  getProfilingGeneralState,
  getSelectedOpNodeChainState,
  getTagsState,
} from 'org_xprof/frontend/app/store/selectors';
import {
  OpAnalysisState,
  ProfilingGeneralState,
} from 'org_xprof/frontend/app/store/state';
import {Node} from 'org_xprof/frontend/app/common/interfaces/op_profile.jsonpb_decls';
import {ReplaySubject} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

/** An op details view component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,
  standalone: false,
  selector: 'op-details',
  templateUrl: './op_details.ng.html',
  styleUrls: ['./op_details.scss'],
})
export class OpDetails implements OnDestroy {
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly dataService = inject(DATA_SERVICE_INTERFACE_TOKEN);
  private readonly store = inject(Store);

  /** When updating app route to other tools through crosslink */
  @Output() readonly updateRoute = new EventEmitter<NavigationEvent>();

  /** the session id */
  @Input() sessionId = '';
  /** the list of modules */
  @Input() moduleList: string[] = [];

  rootNode?: Node;
  node?: Node | DiffNode;
  color = '';
  name = '';
  subheader = '';
  flopsRate = '';
  bf16FlopsRate = '';
  flopsUtilization = '';
  flopsColor = '';
  bandwidths: string[] = Array.from<string>({
    length: utils.MemBwType.MEM_BW_TYPE_MAX + 1,
  }).fill('');
  bandwidthUtilizations: string[] = Array.from<string>({
    length: utils.MemBwType.MEM_BW_TYPE_MAX + 1,
  }).fill('');
  bwColors: string[] = Array.from<string>({
    length: utils.MemBwType.MEM_BW_TYPE_MAX + 1,
  }).fill('');
  programId = '';
  expression = '';
  xprofKernelMetadata: unknown = null;
  provenance = '';
  sourceFile = '';
  sourceLine = -1;
  sourceStack = '';
  rawTimeMs = '';
  occurrences = 0;
  avgTime = '';
  fused = false;
  hasCategory = false;
  hasLayout = false;
  dimensions: Node.XLAInstruction.LayoutAnalysis.Dimension[] = [];
  computationPrimitiveSize = '';
  selectedOpNodeChain: string[] = [];
  readonly MemBwType = utils.MemBwType;
  showUtilizationWarning = false;
  deviceType = 'TPU';
  applyScalingFactor = false;
  tags: string[] = [];
  readonly kernelViewerButtonLabel = KERNEL_VIEWER_BUTTON_LABEL;

  constructor() {
    this.store
      .select(getActiveOpProfileNodeState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((node: Node | null) => {
        this.update(node);
      });
    this.store
      .select(getOpAnalysisState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((opAnalysisState: OpAnalysisState) => {
        const prev = this.applyScalingFactor;
        this.applyScalingFactor = opAnalysisState.applyScalingFactor;
        if (this.applyScalingFactor !== prev && this.node) {
          this.update(this.node);
        }
      });
    this.store
      .select(getSelectedOpNodeChainState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((nodeChain: string[]) => {
        this.selectedOpNodeChain = nodeChain;
      });
    this.store
      .select(getOpProfileRootNode)
      .pipe(takeUntil(this.destroyed))
      .subscribe((node: Node | null) => {
        this.rootNode = node || undefined;
      });
    this.store
      .select(getProfilingGeneralState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((generalState: ProfilingGeneralState | null) => {
        this.deviceType =
          generalState && generalState.deviceType
            ? generalState.deviceType
            : 'TPU';
      });
    this.store
      .select(getTagsState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((tags: string[]) => {
        this.tags = tags ?? [];
      });
  }

  getTitleByDeviceType(titlePrefix: string, titleSuffix: string) {
    if (this.deviceType === 'GPU') {
      return `${titlePrefix} (per gpu)${titleSuffix}`;
    } else if (this.deviceType === 'TPU') {
      return `${titlePrefix} (per core)${titleSuffix}`;
    } else {
      return `${titlePrefix}${titleSuffix}`;
    }
  }

  // expression format assumption: '%<op_name> = ...'
  get selectedOpName() {
    return this.expression.split('=')[0].trim().slice(1);
  }

  get selectedModuleName() {
    const aggregatedBy = this.selectedOpNodeChain[0];
    // 'by_program' or 'by_category'
    return aggregatedBy === 'by_program' ? this.selectedOpNodeChain[1] : '';
  }

  /**
   * Links custom call XLA ops, e.g. Pallas kernels, to their static schedule in
   * the Kernel Viewer when the session has kernel debug info (`llo_debug` tag).
   */
  get kernelViewerLink(): string {
    return utils.getOpProfileKernelViewerLink({
      node: this.node,
      tags: this.tags,
      sessionId: this.sessionId,
      dataService: this.dataService,
      rootNode: this.rootNode,
      moduleList: this.moduleList,
    }).url;
  }

  get graphViewerLink() {
    if (this.selectedModuleName) {
      return this.dataService.getGraphViewerLink(
        this.sessionId,
        this.selectedModuleName,
        this.selectedOpName,
        '',
      );
    }
    if (this.programId) {
      return this.dataService.getGraphViewerLink(
        this.sessionId,
        '',
        this.selectedOpName,
        this.programId,
      );
    }
    return '';
  }

  get isValidCustomCall() {
    return (
      this.deviceType === 'TPU' &&
      Boolean(this.node?.xla?.category?.includes('custom-call')) &&
      this.getCustomCallTextLink() !== ''
    );
  }

  get isRegvizAvailable(): boolean {
    return this.dataService.isRegvizAvailable?.() ?? true;
  }

  getCustomCallTextLink() {
    if (this.selectedModuleName) {
      return this.dataService.getCustomCallTextLink(
        this.sessionId,
        this.selectedModuleName,
        this.selectedOpName,
        '',
      );
    }
    if (this.programId) {
      return this.dataService.getCustomCallTextLink(
        this.sessionId,
        '',
        this.selectedOpName,
        this.programId,
      );
    }
    return '';
  }

  getCustomCallRegvizLink() {
    if (this.selectedModuleName) {
      return this.dataService.getCustomCallRegvizLink(
        this.sessionId,
        this.selectedModuleName,
        this.selectedOpName,
        '',
      );
    }
    if (this.programId) {
      return this.dataService.getCustomCallRegvizLink(
        this.sessionId,
        '',
        this.selectedOpName,
        this.programId,
      );
    }
    return '';
  }

  dimensionColor(
    dimension?: Node.XLAInstruction.LayoutAnalysis.Dimension,
  ): string {
    if (!dimension || !dimension.alignment) {
      return '';
    }
    const ratio = (dimension.size || 0) / dimension.alignment;
    // Colors should grade harshly: 50% in a dimension is already very bad.
    const harshCurve = (x: number) => 1 - Math.sqrt(1 - x);
    return utils.flameColor(ratio / Math.ceil(ratio), 1, 0.25, harshCurve);
  }

  dimensionHint(
    dimension?: Node.XLAInstruction.LayoutAnalysis.Dimension,
  ): string {
    if (!dimension || !dimension.alignment) {
      return '';
    }
    const size = dimension.size || 0;
    const mul = Math.ceil(size / dimension.alignment);
    const mulSuffix =
      mul === 1
        ? ''
        : ': ' + mul.toString() + ' x ' + dimension.alignment.toString();
    if (size % dimension.alignment === 0) {
      return 'Exact fit' + mulSuffix;
    }
    return 'Pad to ' + (mul * dimension.alignment).toString() + mulSuffix;
  }

  private getSubheader(): string {
    if (!this.node) {
      return '';
    }
    if (this.node.xla?.category) {
      return this.node.xla.category + ' operation';
    }
    if (this.node.category) {
      return 'Operation category';
    }
    if (this.programServingMetadata) {
      return 'Program';
    }
    return 'Unknown';
  }

  /** The validated serving metadata of the active program node, if any. */
  get programServingMetadata(): NormalizedServingMetadata | undefined {
    // Do not show serving metadata next to stale details.
    if (!this.rootNode) {
      return undefined;
    }
    return normalizeServingMetadata(getServingMetadata(this.node));
  }

  update(node: Node | DiffNode | null) {
    this.node = node ?? undefined;
    if (!this.node || !this.rootNode) {
      return;
    }
    this.showUtilizationWarning = false;
    this.color = utils.flameColor(
      utils.flopsUtilization(this.node, this.rootNode, this.applyScalingFactor),
      0.7,
      1,
      Math.sqrt,
    );
    this.name = this.node.name || '';
    this.subheader = this.getSubheader();

    if (utils.hasFlopsUtilization(this.node)) {
      const flopsUtilization = utils.flopsUtilization(
        this.node,
        this.rootNode,
        this.applyScalingFactor,
      );
      // Unlike bandwidthUtils below, flopsUtilization is computed from
      // uncappedFlops rather than a backend-capped field, so the warning
      // checks the scaled utilization directly.
      if (flopsUtilization === 1) {
        this.showUtilizationWarning = true;
      }
      this.flopsUtilization = utils.percent(flopsUtilization, '');
      this.flopsColor = utils.flopsColor(flopsUtilization);
    } else {
      this.flopsUtilization = '';
    }

    const flopsRate = utils.flopsRate(this.node);
    const bf16FlopsRate = utils.normalizeToBf16FlopsRate(this.node);
    if (isNaN(flopsRate)) {
      this.flopsRate = '';
      this.bf16FlopsRate = '';
    } else {
      this.flopsRate = utils.humanReadableText(flopsRate, {
        si: true,
        dp: 2,
        suffix: 'FLOP/s',
      });
      this.bf16FlopsRate = utils.humanReadableText(bf16FlopsRate, {
        si: true,
        dp: 2,
        suffix: 'FLOP/s',
      });
    }

    for (
      let i = utils.MemBwType.MEM_BW_TYPE_FIRST;
      i <= utils.MemBwType.MEM_BW_TYPE_MAX;
      i++
    ) {
      if (utils.hasBandwidthUtilization(this.node, i)) {
        // The 100%-cap warning must check the backend-capped, unscaled value;
        // the DVFS-scaled utilization used for display and color below can
        // drift away from (or independently reach) 1.0.
        const rawUtilization = utils.memoryBandwidthUtilization(this.node, i);
        if (rawUtilization === 1) {
          this.showUtilizationWarning = true;
        }
        const utilization = utils.memoryBandwidthUtilization(
          this.node,
          i,
          this.applyScalingFactor,
        );
        this.bandwidthUtilizations[i] = utils.percent(utilization, '');
        this.bwColors[i] = utils.bwColor(utilization);
      } else {
        this.bandwidthUtilizations[i] = '';
      }
      const memoryBW = utils.memoryBandwidth(this.node, i);
      if (isNaN(memoryBW)) {
        this.bandwidths[i] = '';
      } else {
        this.bandwidths[i] = utils.humanReadableText(memoryBW, {
          si: true,
          dp: 2,
          suffix: 'B/s',
        });
      }
    }

    this.programId = this.node.xla?.programId || '';
    this.expression = this.node.xla?.expression || '';
    this.xprofKernelMetadata = '';
    if (this.node.xla?.xprofKernelMetadata) {
      try {
        // Allow unknown structure to the JSON here (we do not care).
        this.xprofKernelMetadata = JSON.parse(
          this.node.xla?.xprofKernelMetadata || '',
        ) as unknown;
      } catch (e) {
        console.error('Failed to parse xprof kernel metadata: ', e);
        this.xprofKernelMetadata = this.node.xla?.xprofKernelMetadata;
      }
    }
    this.provenance = this.node.xla?.provenance || '';
    this.sourceFile = this.node.xla?.sourceInfo?.fileName || '';
    this.sourceLine = this.node.xla?.sourceInfo?.lineNumber || -1;
    this.sourceStack = this.node.xla?.sourceInfo?.stackFrame || '';

    if (this.node.metrics && this.node.metrics.rawTime) {
      this.rawTimeMs = utils.humanReadableText(
        this.node.metrics.rawTime / 1e9,
        {si: true, dp: 2, suffix: ' ms'},
      );
    } else {
      this.rawTimeMs = '';
    }
    this.occurrences = this.node.metrics?.occurrences || 0;

    if (this.node.metrics && this.node.metrics.avgTimePs) {
      this.avgTime = utils.formatDurationPs(this.node.metrics.avgTimePs);
    } else {
      this.avgTime = '';
    }

    this.fused = !!this.node.xla && !this.node.metrics;
    this.hasCategory = !!this.node.category;
    this.hasLayout =
      !!this.node.xla &&
      !!this.node.xla.layout &&
      !!this.node.xla.layout.dimensions &&
      this.node.xla.layout.dimensions.length > 0;
    if (this.node.xla && this.node.xla.layout) {
      this.dimensions = this.node.xla.layout.dimensions || [];
    }

    this.computationPrimitiveSize = this.node?.xla?.computationPrimitiveSize
      ? `${this.node.xla.computationPrimitiveSize} bits`
      : '';
  }

  /**
   * Returns an address to the first source line of this op if available.
   *
   * The address could be incomplete if not all the information is available.
   */
  get sourceTopLine(): string {
    return utils.convertToSourceTopLine(this.sourceFile, this.sourceLine) || '';
  }

  ngOnDestroy() {
    // Unsubscribes all pending subscriptions.
    this.destroyed.next();
    this.destroyed.complete();
  }
}
