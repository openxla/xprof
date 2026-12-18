import {
  ChangeDetectionStrategy,
  Component,
  computed,
  inject,
  OnDestroy,
  signal,
} from '@angular/core';
import {ActivatedRoute, Params} from '@angular/router';
import {Store} from '@ngrx/store';
import {Throbber} from 'org_xprof/frontend/app/common/classes/throbber';
import {MemoryViewerPreprocessResult} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {NavigationEvent} from 'org_xprof/frontend/app/common/interfaces/navigation_event';
import {
  buildModuleServingDisplayMaps,
  type NormalizedServingMetadata,
} from 'org_xprof/frontend/app/common/utils/serving_metadata_utils';
import {
  createSessionIdResolver,
  extractProgramIdFromHloModuleName,
  getSessionIdFromParams,
  resolveHostFromParams,
  setLoadingState,
  syncParentUrlParams,
} from 'org_xprof/frontend/app/common/utils/utils';
import {CommunicationService} from 'org_xprof/frontend/app/services/communication_service/communication_service';
import {
  DATA_SERVICE_INTERFACE_TOKEN,
  DataServiceV2Interface,
} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {
  buildServingMetadataKey,
  ProgramServingMetadataService,
} from 'org_xprof/frontend/app/services/data_service_v2/program_serving_metadata_service';
import {setCurrentToolStateAction} from 'org_xprof/frontend/app/store/actions';
import {combineLatest, EMPTY, ReplaySubject, Subject, Subscription} from 'rxjs';
import {catchError, finalize, switchMap, takeUntil} from 'rxjs/operators';

const ROUTE_SESSION_PARAM_KEYS = new Set(['sessionId', 'run', 'session_id']);

interface ServingMetadataRequest {
  readonly key: string;
  readonly sessionId: string;
  readonly host: string;
  readonly bypassCache: boolean;
}

/** A memory viewer component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,
  standalone: false,
  selector: 'memory-viewer',
  templateUrl: './memory_viewer.ng.html',
  styleUrls: ['./memory_viewer.scss'],
})
export class MemoryViewer implements OnDestroy {
  tool = 'memory_viewer';
  private readonly dataService: DataServiceV2Interface = inject(
    DATA_SERVICE_INTERFACE_TOKEN,
  );
  private readonly programServingMetadataService = inject(
    ProgramServingMetadataService,
  );
  private readonly route = inject(ActivatedRoute);
  private readonly store = inject(Store<{}>);
  private readonly communicationService = inject(CommunicationService);
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly servingMetadataRequest$ = new Subject<
    ServingMetadataRequest | undefined
  >();
  private moduleListSubscription?: Subscription;
  private moduleDataSubscription?: Subscription;
  private servingMetadataKey?: string;
  private activeServingMetadataRequest?: ServingMetadataRequest;
  private initialLoadPending = false;
  sessionId = '';
  private loadedSessionId = '';
  host = '';
  loading = false;
  private readonly throbber = new Throbber(this.tool);
  memoryViewerPreprocessResult: MemoryViewerPreprocessResult | null = null;
  private readonly moduleListSignal = signal<string[]>([]);
  private readonly servingMetadataByProgramId = signal<
    ReadonlyMap<string, NormalizedServingMetadata>
  >(new Map());
  private readonly moduleServingDisplayMaps = computed(() =>
    buildModuleServingDisplayMaps(
      this.moduleListSignal(),
      this.servingMetadataByProgramId(),
    ),
  );
  selectedModule = '';
  firstLoadModuleIndex = 0;
  firstLoadMemorySpaceColor = '0';
  /*
   * The number associated with the selected memory space.
   * Is set as a string for frontend compatibility.
   * Is passed as a number to the backend via data service.
   */
  selectedMemorySpaceColor = '0';

  /** The HLO module list. */
  get moduleList(): string[] {
    return this.moduleListSignal();
  }
  set moduleList(value: string[]) {
    this.moduleListSignal.set([...value]);
  }

  get moduleSecondaryLabels(): ReadonlyMap<string, string> {
    return this.moduleServingDisplayMaps().secondaryLabels;
  }

  get moduleTooltips(): ReadonlyMap<string, string> {
    return this.moduleServingDisplayMaps().tooltips;
  }

  constructor() {
    this.servingMetadataRequest$
      .pipe(
        switchMap((request) => {
          if (!request) {
            return EMPTY;
          }
          return this.programServingMetadataService
            .getServingMetadata(request.sessionId, request.host, {
              bypassCache: request.bypassCache,
            })
            .pipe(
              catchError((error: unknown) => {
                console.error('Error loading program serving metadata:', error);
                return EMPTY;
              }),
              finalize(() => {
                if (this.activeServingMetadataRequest === request) {
                  this.activeServingMetadataRequest = undefined;
                }
              }),
            );
        }),
        takeUntil(this.destroyed),
      )
      .subscribe((metadata) => {
        this.servingMetadataByProgramId.set(metadata);
      });
    // TODO - b/552140753: Deprecate matrix params in route.params in favor of route.queryParams.
    const resolveSessionId = createSessionIdResolver();
    let prevRouteParams: Params | undefined;
    let routeParamsActive = false;
    combineLatest([this.route.params, this.route.queryParams])
      .pipe(takeUntil(this.destroyed))
      .subscribe(([params, queryParams]) => {
        const prevSessionId = this.sessionId;
        const routeParamsChanged = params !== prevRouteParams;
        prevRouteParams = params;
        this.sessionId = resolveSessionId(params, queryParams, this.sessionId);
        const routeSessionId = getSessionIdFromParams(params);
        if (routeParamsChanged) {
          routeParamsActive =
            !routeSessionId || routeSessionId === this.sessionId;
        } else if (prevSessionId && this.sessionId !== prevSessionId) {
          routeParamsActive = false;
        }
        const allowRouteHost = routeParamsChanged && routeParamsActive;
        const merged = this.mergeRouteAndQueryParams(params, queryParams, {
          allowRouteParams: routeParamsActive,
          allowRouteHost,
        });
        this.processQuery(merged, prevSessionId);
        this.load();
      });
    this.store.dispatch(
      setCurrentToolStateAction({currentTool: 'memory_viewer'}),
    );
  }

  /**
   * Merges legacy matrix route params into query params without overriding
   * query values or re-applying session keys. Matrix params are only merged
   * while `allowRouteParams` is true (i.e. route params belong to the active
   * session), and a route `host` param is only carried over when
   * `allowRouteHost` is true (i.e. route params changed for the active
   * session) so query-driven session switches do not inherit stale route
   * params or hosts from an earlier route.
   */
  private mergeRouteAndQueryParams(
    params: Params,
    queryParams: Params,
    {
      allowRouteParams,
      allowRouteHost,
    }: {allowRouteParams: boolean; allowRouteHost: boolean},
  ): Params {
    const merged: Params = {...queryParams};
    if (!allowRouteParams) {
      return merged;
    }
    for (const [key, value] of Object.entries(params)) {
      if (
        !(key in merged) &&
        !ROUTE_SESSION_PARAM_KEYS.has(key) &&
        (key !== 'host' || allowRouteHost)
      ) {
        merged[key] = value;
      }
    }
    return merged;
  }

  processQuery(params: Params, prevSessionId = this.sessionId) {
    this.sessionId = getSessionIdFromParams(undefined, params, this.sessionId);
    this.tool = params['tag'] || params['tool'] || this.tool;
    this.host = resolveHostFromParams(
      params,
      prevSessionId,
      this.sessionId,
      this.host,
    );
    this.selectedModule =
      params['moduleName'] || params['module_name'] || this.selectedModule;
    const memorySpace =
      params['memory_space'] ??
      params['memorySpace'] ??
      params['memorySpaceColor'];
    if (memorySpace !== undefined && memorySpace !== '') {
      this.selectedMemorySpaceColor = String(memorySpace);
    } else {
      this.selectedMemorySpaceColor = this.firstLoadMemorySpaceColor;
    }
  }

  /**
   * Resolves selected module and memory space color, falling back to default
   * values if none are currently selected or if the selected module is invalid.
   */
  private resolveSelectedModuleAndMemorySpace() {
    if (
      !this.selectedModule ||
      !this.moduleList.includes(this.selectedModule)
    ) {
      this.selectedModule = this.moduleList[this.firstLoadModuleIndex];
    }
    if (!this.selectedMemorySpaceColor && this.firstLoadMemorySpaceColor) {
      this.selectedMemorySpaceColor = this.firstLoadMemorySpaceColor;
    }
  }

  private completeInitialLoad(): void {
    if (!this.initialLoadPending) {
      return;
    }
    this.initialLoadPending = false;
    this.throbber.stop();
    setLoadingState(false, this.store);
  }

  private abortInitialLoad(): void {
    if (!this.initialLoadPending) {
      return;
    }
    this.initialLoadPending = false;
    this.throbber.setActive(false);
    setLoadingState(false, this.store);
  }

  private resetServingMetadataState(cancelInFlight = true): void {
    this.servingMetadataKey = undefined;
    this.activeServingMetadataRequest = undefined;
    this.servingMetadataByProgramId.set(new Map());
    if (cancelInFlight) {
      this.servingMetadataRequest$.next(undefined);
    }
  }

  private loadProgramServingMetadata(bypassCache: boolean): void {
    if (!this.sessionId) {
      this.resetServingMetadataState();
      return;
    }
    if (
      !this.moduleList.some((moduleName) =>
        Boolean(extractProgramIdFromHloModuleName(moduleName)),
      )
    ) {
      this.resetServingMetadataState();
      return;
    }
    const key = buildServingMetadataKey(this.sessionId, this.host);
    if (!bypassCache && this.activeServingMetadataRequest?.key === key) {
      return;
    }
    if (bypassCache) {
      this.resetServingMetadataState(/* cancelInFlight= */ false);
    }
    const request: ServingMetadataRequest = {
      key,
      sessionId: this.sessionId,
      host: this.host,
      bypassCache,
    };
    this.servingMetadataKey = key;
    this.activeServingMetadataRequest = request;
    this.servingMetadataRequest$.next(request);
  }

  load() {
    // Capture cache-bypass flag before primary tool calls consume it.
    const bypassCache = this.dataService.isCacheBypassEnabled();
    // Note that there could be 1-2 api calls depend on the session id
    // the latency measurement will cover all period
    // as measurement and loading stops only if:
    // 1. getModuleList returned empty results, no need for further operation
    // 2. loadModule is done
    this.moduleListSubscription?.unsubscribe();
    this.moduleDataSubscription?.unsubscribe();
    this.initialLoadPending = true;
    setLoadingState(true, this.store, 'Loading memory viewer data');
    this.throbber.setActive(false);
    this.throbber.start();
    const servingKey = buildServingMetadataKey(this.sessionId, this.host);
    if (this.sessionId !== this.loadedSessionId) {
      this.resetServingMetadataState();
      this.moduleList = [];
      this.loadedSessionId = this.sessionId;
    } else if (
      this.servingMetadataKey !== undefined &&
      servingKey !== this.servingMetadataKey
    ) {
      this.resetServingMetadataState();
    }
    // For xsymbol session, There is only 1 module so there is no need to call
    // getModuleList before calling the analysis code.
    if (this.sessionId === 'xsymbol') {
      // Module name is set to empty, the backend server will automatically
      // choose the only 1 module. Memory space color defaults to 0 (HBM).
      this.loadModule(
        '',
        this.selectedMemorySpaceColor || this.firstLoadMemorySpaceColor,
      );
    } else if (this.moduleList.length > 0) {
      this.resolveSelectedModuleAndMemorySpace();
      this.loadModule(this.selectedModule, this.selectedMemorySpaceColor);
      this.loadProgramServingMetadata(bypassCache);
    } else {
      this.moduleListSubscription = this.dataService
        .getModuleList(this.sessionId)
        .pipe(takeUntil(this.destroyed))
        .subscribe({
          next: (moduleList: string) => {
            if (moduleList) {
              // `getModuleList` has more than one server-side implementation and
              // not all of them sort, so order the list before defaulting to [0].
              this.moduleList = moduleList.split(',').sort();
              // No need to regenerate modules.
              this.dataService.disableCacheRegeneration();
              this.resolveSelectedModuleAndMemorySpace();
              this.loadModule(
                this.selectedModule,
                this.selectedMemorySpaceColor,
              );
              this.loadProgramServingMetadata(bypassCache);
            } else {
              this.clearLoadedState();
            }
          },
          error: () => {
            this.clearLoadedState(/* emitTiming= */ false);
          },
        });
    }
  }

  private clearLoadedState(emitTiming = true): void {
    if (emitTiming) {
      this.completeInitialLoad();
    } else {
      this.abortInitialLoad();
    }
    this.resetServingMetadataState();
    this.loading = false;
    this.moduleList = [];
    this.selectedModule = '';
    this.memoryViewerPreprocessResult = null;
  }

  /**
   * Handles changes emitted by the `changed` emitter of the
   * `memory-viewer-control` component.
   *
   * This is invoked whenever one of the controls in `memory-viewer-control` is
   * updated (providing either a `moduleName` or a `memorySpaceColor` change).
   * Synchronizes the updated module to the parent URL history and reloads the
   * module data.
   */
  update(event: NavigationEvent) {
    const moduleChanged =
      Boolean(event.moduleName) && event.moduleName !== this.selectedModule;
    const memorySpaceChanged =
      Boolean(event.memorySpaceColor) &&
      event.memorySpaceColor !== this.selectedMemorySpaceColor;

    if (!moduleChanged && !memorySpaceChanged) {
      return;
    }

    const urlUpdates: {[key: string]: string} = {};
    if (moduleChanged) {
      this.selectedModule = event.moduleName ?? '';
      urlUpdates['moduleName'] = this.selectedModule;
    }

    if (memorySpaceChanged) {
      this.selectedMemorySpaceColor = event.memorySpaceColor ?? '0';
      urlUpdates['memory_space'] = this.selectedMemorySpaceColor;
    }

    if (Object.keys(urlUpdates).length > 0) {
      syncParentUrlParams(urlUpdates);
      this.communicationService.onToolQueryParamsChange(urlUpdates);
    }

    this.loadModule(this.selectedModule, this.selectedMemorySpaceColor || '0');
  }

  loadModule(module: string, memorySpaceColor: string) {
    this.moduleDataSubscription?.unsubscribe();
    this.loading = true;
    this.selectedModule = module;
    this.selectedMemorySpaceColor = memorySpaceColor;
    this.moduleDataSubscription = this.dataService
      .getDataByModuleNameAndMemorySpace(
        'memory_viewer',
        this.sessionId,
        this.host,
        module,
        Number(memorySpaceColor),
      )
      .pipe(takeUntil(this.destroyed))
      .subscribe({
        next: (data) => {
          // Page start latency  = initial load of module list + module data
          this.completeInitialLoad();
          this.loading = false;

          this.memoryViewerPreprocessResult =
            (data as MemoryViewerPreprocessResult | null) ?? null;

          // If the caller of loadModule does not provide the module name (like
          // in xsymbol use case), parse and set selectedModule and moduleList
          // using the data from backend.
          if (module === '') {
            if (this.memoryViewerPreprocessResult) {
              this.selectedModule =
                this.memoryViewerPreprocessResult.moduleName || '';
              this.moduleList = [this.selectedModule];
            } else {
              this.selectedModule = '';
              this.moduleList = [];
            }
          }
        },
        error: () => {
          this.abortInitialLoad();
          this.loading = false;
          this.memoryViewerPreprocessResult = null;
          if (module === '') {
            this.moduleList = [];
          }
        },
      });
  }

  ngOnDestroy() {
    // Unsubscribes all pending subscriptions.
    this.initialLoadPending = false;
    this.throbber.setActive(false);
    setLoadingState(false, this.store);
    this.destroyed.next();
    this.destroyed.complete();
  }
}
