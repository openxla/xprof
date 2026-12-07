import {
  ChangeDetectionStrategy,
  Component,
  EventEmitter,
  inject,
  Injector,
  Input,
  OnChanges,
  OnDestroy,
  OnInit,
  Output,
  SimpleChanges,
} from '@angular/core';
import {Params} from '@angular/router';
import {Store} from '@ngrx/store';
import {type OpProfileProto} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {NavigationEvent} from 'org_xprof/frontend/app/common/interfaces/navigation_event';
import {DATA_SERVICE_INTERFACE_TOKEN} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {SOURCE_CODE_SERVICE_INTERFACE_TOKEN} from 'org_xprof/frontend/app/services/source_code_service/source_code_service_interface';
import {
  setActiveOpProfileNodeAction,
  setCurrentToolStateAction,
  setOpAnalysisScalingFactorAction,
  setOpProfileRootNodeAction,
} from 'org_xprof/frontend/app/store/actions';
import {getActiveOpProfileNodeState} from 'org_xprof/frontend/app/store/selectors';
import {Node} from 'org_xprof/frontend/app/common/interfaces/op_profile.jsonpb_decls';
import {ReplaySubject} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

import {OpProfileData, OpProfileSummary} from './op_profile_data';

/** Rules to group by. */
const GROUP_BY_RULES = ['program', 'category', 'provenance'];

/** Base class of Op Profile component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,
  standalone: false,
  selector: 'op-profile-base',
  templateUrl: './op_profile_base.ng.html',
  styleUrls: ['./op_profile_common.scss'],
})
export class OpProfileBase implements OnDestroy, OnInit, OnChanges {
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly injector = inject(Injector);
  private readonly dataService = inject(DATA_SERVICE_INTERFACE_TOKEN);
  private readonly store = inject(Store);
  profile: OpProfileProto | null = null;
  rootNode?: Node;
  data = new OpProfileData();
  @Input() groupBy = GROUP_BY_RULES[0];
  readonly GROUP_BY_RULES = GROUP_BY_RULES;
  excludeIdle = true;
  byWasted = false;
  showP90 = false;
  childrenCount = 10;
  deviceType = 'TPU';
  dvfsTimeScaleMultiplier = 1.0;
  summary: OpProfileSummary[] = [];
  sourceCodeServiceIsAvailable = false;
  sourceFileAndLineNumber = '';
  stackTrace = '';
  focusedOpProgramId = '';
  focusedOpName = '';
  focusedOpCategory = '';
  showStackTrace = false;
  applyScalingFactor = false;

  @Input() sessionId = '';
  @Input() moduleList: string[] = [];
  @Input() opProfileData: OpProfileProto | null = null;
  @Output() readonly groupByChange = new EventEmitter<string>();

  ngOnInit() {
    // We don't need the source code service to be persistently available.
    // We temporarily use the service to check if it is available and show
    // UI accordingly.
    const sourceCodeService = this.injector.get(
      SOURCE_CODE_SERVICE_INTERFACE_TOKEN,
      null,
    );
    sourceCodeService
      ?.isAvailable()
      .pipe(takeUntil(this.destroyed))
      .subscribe((isAvailable) => {
        this.sourceCodeServiceIsAvailable = isAvailable;
      });
  }

  processQuery(params: Params) {}
  update(event: NavigationEvent) {}
  parseData(data: OpProfileProto | null) {
    this.profile = data;
    this.refreshRootMetrics();
  }

  constructor() {
    this.store.dispatch(
      setCurrentToolStateAction({currentTool: 'hlo_op_profile'}),
    );
    this.store
      .select(getActiveOpProfileNodeState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((node: Node | null) => {
        this.updateActiveNode(node);
      });
  }

  // Update state for source info given the active node selection in the
  // underneath table.
  private updateActiveNode(node: Node | null) {
    this.sourceFileAndLineNumber = `${node?.xla?.sourceInfo?.fileName || ''}:${
      node?.xla?.sourceInfo?.lineNumber || -1
    }`;
    this.stackTrace = node?.xla?.sourceInfo?.stackFrame || '';
    this.focusedOpProgramId = node?.xla?.programId || '';
    this.focusedOpName = node?.name || '';
    this.focusedOpCategory = node?.xla?.category || '';
  }

  ngOnChanges(changes: SimpleChanges) {
    const sessionChanged =
      Boolean(changes['sessionId']) && !changes['sessionId'].firstChange;
    if (sessionChanged) {
      this.resetScalingFactor();
    }
    if (changes['opProfileData']) {
      this.parseData(this.opProfileData);
    } else if (changes['groupBy'] || sessionChanged) {
      this.refreshRootMetrics();
    }
  }

  private resetScalingFactor() {
    if (this.applyScalingFactor) {
      this.applyScalingFactor = false;
      this.store.dispatch(
        setOpAnalysisScalingFactorAction({applyScalingFactor: false}),
      );
    }
  }

  private refreshRootMetrics() {
    this.updateRoot();
    this.data.update(this.rootNode, this.applyScalingFactor);
    this.summary = this.rootNode
      ? this.dataService.getOpProfileSummary(this.data)
      : [];
  }

  private updateRoot() {
    if (!this.profile) {
      this.rootNode = undefined;
      this.deviceType = 'TPU';
      this.dvfsTimeScaleMultiplier = 1.0;
      this.resetScalingFactor();
      this.store.dispatch(setOpProfileRootNodeAction({rootNode: undefined}));
      this.store.dispatch(
        setActiveOpProfileNodeAction({activeOpProfileNode: null}),
      );
      return;
    }

    const prevRootNode = this.rootNode;
    if (this.excludeIdle) {
      if (this.groupBy === 'category') {
        this.rootNode = this.profile.byCategoryExcludeIdle;
      } else if (this.groupBy === 'provenance') {
        this.rootNode = this.profile.byProvenanceExcludeIdle;
      } else {
        // 'program' is default
        this.rootNode = this.profile.byProgramExcludeIdle;
      }
    } else {
      if (this.groupBy === 'category') {
        this.rootNode = this.profile.byCategory;
      } else if (this.groupBy === 'provenance') {
        this.rootNode = this.profile.byProvenance;
      } else {
        // 'program' is default
        this.rootNode = this.profile.byProgram;
      }
    }

    // Fallback if the expected data for the selected grouping is not present
    // for some reason
    if (!this.rootNode) {
      if (this.excludeIdle) {
        this.rootNode =
          this.profile.byProgramExcludeIdle ||
          this.profile.byCategoryExcludeIdle;
      } else {
        this.rootNode = this.profile.byProgram || this.profile.byCategory;
      }
    }

    this.deviceType = this.profile.deviceType || 'TPU';
    this.dvfsTimeScaleMultiplier =
      this.profile.aggDvfsTimeScaleMultiplier || 1.0;
    if (!this.hasValidTimeScaleMultiplier()) {
      this.resetScalingFactor();
    }
    this.store.dispatch(setOpProfileRootNodeAction({rootNode: this.rootNode}));
    if (!this.rootNode || this.rootNode !== prevRootNode) {
      this.store.dispatch(
        setActiveOpProfileNodeAction({activeOpProfileNode: null}),
      );
    }
  }

  updateChildrenCount(event: Event) {
    const value = Number((event.target as HTMLInputElement).value);
    const rounded = Math.round(value / 10) * 10;

    this.childrenCount = Math.max(Math.min(rounded, 100), 10);
  }

  updateGroupBy(value: string) {
    this.groupBy = value;
    this.groupByChange.emit(value);
  }

  updateExcludeIdle() {
    this.excludeIdle = !this.excludeIdle;
    this.refreshRootMetrics();
  }

  updateShowStackTrace() {
    this.showStackTrace = !this.showStackTrace;
  }

  updateByWasted() {
    this.byWasted = !this.byWasted;
  }

  updateShowP90() {
    this.showP90 = !this.showP90;
  }

  toggleScalingFactor() {
    this.applyScalingFactor = !this.applyScalingFactor;
    this.store.dispatch(
      setOpAnalysisScalingFactorAction({
        applyScalingFactor: this.applyScalingFactor,
      }),
    );
    this.data.update(this.rootNode, this.applyScalingFactor);
    this.summary = this.rootNode
      ? this.dataService.getOpProfileSummary(this.data)
      : [];
  }

  hasValidTimeScaleMultiplier(): boolean {
    return (
      this.dvfsTimeScaleMultiplier > 0 && this.dvfsTimeScaleMultiplier !== 1.0
    );
  }

  ngOnDestroy() {
    // Unsubscribes all pending subscriptions.
    this.store.dispatch(setOpProfileRootNodeAction({rootNode: undefined}));
    this.store.dispatch(
      setOpAnalysisScalingFactorAction({applyScalingFactor: false}),
    );
    this.destroyed.next();
    this.destroyed.complete();
  }
}
