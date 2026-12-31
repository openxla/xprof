import 'org_xprof/frontend/app/common/interfaces/window';

import {
  ChangeDetectionStrategy,
  Component,
  computed,
  ElementRef,
  inject,
  Injector,
  NgZone,
  OnDestroy,
  signal,
  ViewChild,
} from '@angular/core';
import {MatSnackBar} from '@angular/material/snack-bar';
import {ActivatedRoute, Params, Router} from '@angular/router';
import {Store} from '@ngrx/store';
import {Throbber} from 'org_xprof/frontend/app/common/classes/throbber';
import {
  GRAPH_CENTER_NODE_COLOR,
  GRAPH_OP_COLORS,
} from 'org_xprof/frontend/app/common/constants/colors';
import {
  DIAGNOSTICS_DEFAULT,
  GRAPH_TYPE_DEFAULT,
  GRAPHVIZ_PAN_ZOOM_CONTROL,
  LLO_DEBUG_TAG,
} from 'org_xprof/frontend/app/common/constants/constants';
import {OpProfileProto} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {Diagnostics} from 'org_xprof/frontend/app/common/interfaces/diagnostics';
import {
  GraphTypeObject,
  GraphViewerQueryParams,
} from 'org_xprof/frontend/app/common/interfaces/graph_viewer';
import {
  buildModuleServingDisplayMaps,
  type NormalizedServingMetadata,
} from 'org_xprof/frontend/app/common/utils/serving_metadata_utils';
import * as utils from 'org_xprof/frontend/app/common/utils/utils';
import {OpProfileData} from 'org_xprof/frontend/app/components/op_profile/op_profile_data';
import {
  DATA_SERVICE_INTERFACE_TOKEN,
  DataServiceV2Interface,
} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {
  buildServingMetadataKey,
  ProgramServingMetadataService,
} from 'org_xprof/frontend/app/services/data_service_v2/program_serving_metadata_service';
import {SOURCE_CODE_SERVICE_INTERFACE_TOKEN} from 'org_xprof/frontend/app/services/source_code_service/source_code_service_interface';
import {
  setActiveOpProfileNodeAction,
  setCurrentToolStateAction,
  setOpProfileRootNodeAction,
  setProfilingDeviceTypeAction,
} from 'org_xprof/frontend/app/store/actions';
import {getTagsState} from 'org_xprof/frontend/app/store/selectors';
import {Node} from 'org_xprof/frontend/app/common/interfaces/op_profile.jsonpb_decls';
import {
  combineLatest,
  EMPTY,
  firstValueFrom,
  merge,
  ReplaySubject,
  Subject,
  Subscription,
} from 'rxjs';
import {
  catchError,
  defaultIfEmpty,
  finalize,
  switchMap,
  takeUntil,
} from 'rxjs/operators';
import {locationReplace} from 'safevalues/dom';

const GRAPH_HTML_THRESHOLD = 1000000; // bytes
const CENTER_NODE_GROUP_KEY = 'centerNode';
const MAX_TRY_RENDER_RETRIES = 25;
const MAX_GRAPH_HTML_LOAD_RETRIES = 120;

interface DefaultGraphOption {
  moduleName: string;
  opName: string;
  tooltip: string;
}

interface ServingMetadataRequest {
  readonly key: string;
  readonly sessionId: string;
  readonly host: string;
  readonly bypassCache: boolean;
}

function createDefaultGraphTypes(): GraphTypeObject[] {
  return [{label: 'Hlo Graph', value: GRAPH_TYPE_DEFAULT}];
}

/** A graph viewer component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,
  standalone: false,
  selector: 'graph-viewer',
  templateUrl: './graph_viewer.ng.html',
  styleUrls: ['./graph_viewer.scss'],
})
export class GraphViewer implements OnDestroy {
  readonly tool = 'graph_viewer';
  private readonly throbber = new Throbber(this.tool);
  private readonly dataService: DataServiceV2Interface = inject(
    DATA_SERVICE_INTERFACE_TOKEN,
  );
  private readonly programServingMetadataService = inject(
    ProgramServingMetadataService,
  );
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly routeChanged$ = new Subject<void>();
  private readonly graphTypeChanged$ = new Subject<void>();
  private readonly servingMetadataRequest$ = new Subject<
    ServingMetadataRequest | undefined
  >();
  private readonly routeOrDestroy$ = merge(this.routeChanged$, this.destroyed);
  private readonly graphTypeOrDestroy$ = merge(
    this.graphTypeChanged$,
    this.routeChanged$,
    this.destroyed,
  );
  private isDestroyed = false;
  private routeLoadToken = 0;
  private graphTypeLoadToken = 0;
  private servingMetadataKey?: string;
  private activeServingMetadataRequest?: ServingMetadataRequest;
  private defaultGraphOptionsSubscription?: Subscription;
  private tryRenderTimerId?: ReturnType<typeof setTimeout>;
  private checkHtmlLoadedTimerId?: ReturnType<typeof setTimeout>;

  @ViewChild('iframe', {static: false})
  graphRef!: ElementRef<HTMLIFrameElement>;

  sessionId = '';
  host = '';
  private readonly moduleListSignal = signal<string[]>([]);
  private readonly selectedModuleSignal = signal('');
  private readonly servingMetadataByProgramId = signal<
    ReadonlyMap<string, NormalizedServingMetadata>
  >(new Map());
  private readonly moduleListOptionsSignal = computed<string[]>(() => {
    const modules = this.moduleListSignal();
    if (modules.length > 0) {
      return modules;
    }
    const selected = this.selectedModuleSignal();
    return selected ? [selected] : [];
  });
  private readonly moduleServingDisplayMaps = computed(() =>
    buildModuleServingDisplayMaps(
      this.moduleListOptionsSignal(),
      this.servingMetadataByProgramId(),
    ),
  );
  opName = '';
  programId = '';
  graphWidth = 1;
  graphType = GRAPH_TYPE_DEFAULT;
  symbolId = '';
  symbolType = '';
  showMetadata = false;
  mergeFusion = false;
  opProfileLimit = 300;
  /** The graphviz url. */
  url = '';
  diagnostics: Diagnostics = {...DIAGNOSTICS_DEFAULT};
  graphvizUri = '';
  graphTypes: GraphTypeObject[] = createDefaultGraphTypes();
  loadingGraph = false;
  loadingModuleList = false;
  loadingOpProfile = false;
  loadingOpProfileLight = false;
  loadingGraphvizUrl = false;
  opProfile: OpProfileProto | null = null;
  // Root node in the by program exclude idle tree
  defaultGraphOptions: DefaultGraphOption[] = [];
  rootNode?: Node;
  data = new OpProfileData();
  selectedNode: Node | null = null;
  runtimeDataInjected = false;
  tags: string[] = [];
  /** `rootNode` that `cachedModuleOpMap` was built from, for invalidation. */
  private cachedModuleRoot?: Node;
  /**
   * `selectedModule` that `cachedModuleOpMap` was built for, for invalidation.
   */
  private cachedModuleName = '';
  /**
   * Map from op name to op profile node for the ops of module
   * `cachedModuleName` in `cachedModuleRoot`. `updateCachedModuleOpMap()`
   * rebuilds it when `rootNode` or `selectedModule` changes.
   */
  private cachedModuleOpMap = new Map<string, Node>();

  // ME related variables
  showMeGraph = false;

  private readonly injector: Injector = inject(Injector);
  sourceCodeServiceIsAvailable = false;
  sourceFileAndLineNumber = '';
  stackTrace = '';
  opNameForSourceMapper = '';
  programIdForSourceMapper = '';
  opCategoryForSourceMapper = '';

  zone: NgZone = inject(NgZone);
  private readonly route: ActivatedRoute = inject(ActivatedRoute);
  private readonly store: Store<{}> = inject(Store);
  private readonly router: Router = inject(Router);
  private readonly snackBar: MatSnackBar = inject(MatSnackBar);

  constructor() {
    this.store
      .select(getTagsState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((tags: string[]) => {
        this.tags = tags ?? [];
      });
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
                // Compare by identity so teardown of a superseded request
                // (e.g., same-key bypassCache) does not clear its replacement.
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
    const resolveSessionId = utils.createSessionIdResolver();
    combineLatest([this.route.params, this.route.queryParams])
      .pipe(takeUntil(this.destroyed))
      .subscribe(async ([params, queryParams]) => {
        const routeToken = ++this.routeLoadToken;
        const graphTypeToken = ++this.graphTypeLoadToken;
        this.routeChanged$.next();
        const prevSessionId = this.sessionId;
        this.sessionId = resolveSessionId(params, queryParams, this.sessionId);
        this.resetPage();
        this.parseQueryParams(queryParams, prevSessionId);
        if (prevSessionId && this.sessionId !== prevSessionId) {
          this.resetSessionScopedState();
        }
        // Don't load graph if session id / run is not populated yet.
        // TODO(xprof) apply the same early return logic for other tools, or
        // verify why an empty run string is send through the observable.
        if (!this.sessionId) {
          this.resetServingMetadataState();
          this.loadingModuleList = false;
          this.loadingOpProfile = false;
          this.throbber.setActive(false);
          return;
        }
        // Capture cache-bypass flag before primary tool calls consume it.
        const bypassCache = this.dataService.isCacheBypassEnabled();
        this.loadDefaultGraphOptionsFromOpProfile(graphTypeToken);
        // Start initData first so deep-linked op-profile loads consume cache
        // bypass params before serving metadata while keeping both in flight.
        const initDataPromise = this.initData(routeToken, graphTypeToken);
        this.loadProgramServingMetadata(bypassCache);
        await initDataPromise;
        if (
          this.isStaleRouteLoad(routeToken) ||
          this.isStaleGraphTypeLoad(graphTypeToken)
        ) {
          return;
        }
        // Any graph viewer url query param change should trigger a potential
        // reload
        this.onPlot();
      });
    this.store.dispatch(setCurrentToolStateAction({currentTool: this.tool}));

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

  // process query params from in component navigation event
  parseQueryParams(params: Params, prevSessionId = this.sessionId) {
    this.sessionId = utils.getSessionIdFromParams(
      undefined,
      params,
      this.sessionId,
    );
    this.host = utils.resolveHostFromParams(
      params,
      prevSessionId,
      this.sessionId,
      this.host,
    );
    this.showMeGraph = params['show_me_graph'] === 'true';
    // Plot the graph if node_name (op name) is provided in URL.
    this.opName = params['node_name'] || params['opName'] || '';
    this.opName = this.opName.trim();
    this.selectedModule = params['module_name'] || params['moduleName'] || '';
    this.programId = params['program_id'] || params['programId'] || '';
    this.graphWidth = Number(params['graph_width']) || 1;
    this.showMetadata = params['show_metadata'] === 'true';
    this.mergeFusion = params['merge_fusion'] === 'true';
    this.graphType =
      params['graph_type'] || params['graphType'] || GRAPH_TYPE_DEFAULT;
    this.symbolId = params['symbol_id'] || '';
    this.symbolType = params['symbol_type'] || '';
    this.opProfileLimit = params['op_profile_limit'] || 300;
  }

  private isStaleRouteLoad(loadToken: number): boolean {
    return loadToken !== this.routeLoadToken;
  }

  private isStaleGraphTypeLoad(loadToken: number): boolean {
    return loadToken !== this.graphTypeLoadToken;
  }

  private resetSessionScopedState() {
    this.graphTypes = createDefaultGraphTypes();
    this.moduleList = [];
    this.resetOpProfileState();
    this.resetServingMetadataState();
    this.defaultGraphOptions = [];
    this.updateSourceInfo(null);
    this.data.update(undefined);
    this.store.dispatch(
      setActiveOpProfileNodeAction({activeOpProfileNode: null}),
    );
  }

  async initData(
    routeToken = this.routeLoadToken,
    graphTypeToken = this.graphTypeLoadToken,
  ) {
    const graphTypesPromise = this.loadGraphTypes(routeToken);
    const moduleListPromise = this.loadModuleList(graphTypeToken);
    const hloOpProfileDataPromise = this.loadHloOpProfileData(routeToken);
    return Promise.all([
      graphTypesPromise,
      moduleListPromise,
      hloOpProfileDataPromise,
    ]);
  }

  async loadGraphTypes(loadToken = this.routeLoadToken) {
    try {
      const types = await firstValueFrom(
        this.dataService
          .getGraphTypes(this.sessionId)
          .pipe(takeUntil(this.routeOrDestroy$), defaultIfEmpty(null)),
      );
      if (this.isStaleRouteLoad(loadToken)) return;
      if (types && types.length > 0) {
        this.graphTypes = types;
      }
    } catch (error) {
      if (this.isStaleRouteLoad(loadToken)) return;
      console.error('Error loading graph types:', error);
    }
  }

  /** The hlo module list. */
  get moduleList(): string[] {
    return this.moduleListSignal();
  }
  set moduleList(value: string[]) {
    this.moduleListSignal.set([...value]);
  }

  get selectedModule(): string {
    return this.selectedModuleSignal();
  }
  set selectedModule(value: string) {
    this.selectedModuleSignal.set(value);
  }

  get moduleListOptions(): string[] {
    return this.moduleListOptionsSignal();
  }

  get moduleSecondaryLabels(): ReadonlyMap<string, string> {
    return this.moduleServingDisplayMaps().secondaryLabels;
  }

  get moduleTooltips(): ReadonlyMap<string, string> {
    return this.moduleServingDisplayMaps().tooltips;
  }

  async loadModuleList(loadToken = this.graphTypeLoadToken) {
    // Graph Viewer initial loading complete: module list loaded
    this.throbber.setActive(false);
    this.throbber.start();
    this.loadingModuleList = true;
    try {
      const moduleList = await firstValueFrom(
        this.dataService
          .getModuleList(this.sessionId, this.graphType)
          .pipe(takeUntil(this.graphTypeOrDestroy$), defaultIfEmpty(null)),
      );
      if (this.isStaleGraphTypeLoad(loadToken)) return;
      this.throbber.stop();
      if (moduleList) {
        const modules = moduleList.split(',');
        this.moduleList = this.sortModules(modules);
        if (!this.selectedModule) {
          // If moduleName not set in url, use default and try plot
          // again
          if (this.programId) {
            this.selectedModule =
              this.moduleList.find((module: string) =>
                module.includes(this.programId),
              ) || this.moduleList[0];
          } else {
            this.selectedModule = this.moduleList[0];
          }
        } else if (!modules.includes(this.selectedModule)) {
          this.selectedModule =
            modules.find((module: string) =>
              module.includes(this.selectedModule),
            ) || this.selectedModule;
        }
      } else {
        this.moduleList = [];
      }
      this.loadingModuleList = false;
    } catch (error) {
      if (this.isStaleGraphTypeLoad(loadToken)) return;
      this.throbber.setActive(false);
      this.moduleList = [];
      this.loadingModuleList = false;
      // Handle error appropriately
      console.error('Error loading module list:', error);
    }
  }

  private sortModules(modules: string[]): string[] {
    return modules.sort((a, b) => {
      const nameA = this.getModuleName(a);
      const nameB = this.getModuleName(b);
      return nameA.localeCompare(nameB);
    });
  }

  // Helper function to extract the module name without the program ID
  private getModuleName(fullName: string): string {
    if (!fullName) {
      return '';
    }
    const openParenIndex = fullName.indexOf('(');
    if (openParenIndex > -1) {
      return fullName.substring(0, openParenIndex).trim();
    }
    return fullName.trim();
  }

  // Check if a graph is already loaded or is currently loading.
  // used as a signal to show hints for users to start with empty page.
  hasGraphOrLoading() {
    return this.loadingGraph || this.graphIframeLoaded() ||
        this.graphCollections.length > 0;
  }

  showDefaultGraphOptions() {
    return !this.hasGraphOrLoading() && this.defaultGraphOptions.length > 0;
  }

  defaultGraphOptionLabel(option: DefaultGraphOption) {
    return `${option.moduleName} - ${option.opName}`;
  }

  onClickDefaultGraphOption(option: DefaultGraphOption) {
    const {moduleName, opName} = option;
    this.selectedModule = moduleName;
    this.programId = utils.extractProgramIdFromHloModuleName(moduleName);
    this.opName = opName;
    this.clearSymbolSelection();
    this.onSearchGraph();
  }

  // Helper function to get the top ranking ops from the op profile data.
  // Parsing based on the assumptions that op profile proto structure is not
  // changed.
  getDefaultGraphOptions(opProfileData: OpProfileProto | null) {
    const options: DefaultGraphOption[] = [];
    const maybeAddOp = (op: Node, program: Node) => {
      const flopFraction = utils.flopsUtilization(op, program);
      if (isNaN(flopFraction) || flopFraction < 0.0001) {
        return;
      }
      const flopUtils = utils.percent(utils.flopsUtilization(op, program));
      const timeFraction = utils.percent(utils.timeFraction(op, program));
      const tooltip = `Flops Utilization: ${flopUtils}; \n Time Fraction: ${
        timeFraction
      } \n`;
      options.push({
        moduleName: program.name || '',
        opName: op.name || '',
        tooltip,
      });
    };
    if (opProfileData) {
      opProfileData.byProgramExcludeIdle?.children?.forEach((program) => {
        program.children?.forEach((category) => {
          category.children?.forEach((opOrDuplicates) => {
            if (opOrDuplicates.name?.includes('and its duplicate(s)')) {
              opOrDuplicates.children?.forEach((op) => {
                maybeAddOp(op, program);
              });
            } else {
              maybeAddOp(opOrDuplicates, program);
            }
          });
        });
      });
    }
    return options;
  }

  // Data service call to get light op profile data for default graph painting.
  // TODO(xprof) Support default options for other graph types.
  loadDefaultGraphOptionsFromOpProfile(loadToken = this.graphTypeLoadToken) {
    this.defaultGraphOptionsSubscription?.unsubscribe();
    this.defaultGraphOptionsSubscription = undefined;
    this.loadingOpProfileLight = false;
    // No need to fetch for options if required params for graph loading is
    // already specified.
    if (this.selectedModule !== '' && this.opName !== '') {
      return;
    }
    if (this.graphType === GRAPH_TYPE_DEFAULT) {
      this.loadingOpProfileLight = true;
      const params = new Map<string, string>();
      params.set('op_profile_limit', '1');
      params.set('use_xplane', '1');
      this.defaultGraphOptionsSubscription = this.dataService
        .getOpProfileData(this.sessionId, this.host, params)
        .pipe(takeUntil(this.graphTypeOrDestroy$))
        .subscribe({
          next: (data) => {
            if (this.isStaleGraphTypeLoad(loadToken)) return;
            if (data) {
              this.defaultGraphOptions = this.getDefaultGraphOptions(
                data as OpProfileProto | null,
              );
            }
            this.loadingOpProfileLight = false;
          },
          error: (error) => {
            if (this.isStaleGraphTypeLoad(loadToken)) return;
            this.loadingOpProfileLight = false;
            console.error('Error loading default graph options:', error);
          },
        });
    } else {
      this.defaultGraphOptions = [];
    }
  }

  private resetOpProfileState(): void {
    this.opProfile = null;
    this.rootNode = undefined;
    this.store.dispatch(setOpProfileRootNodeAction({rootNode: null}));
    this.loadingOpProfile = false;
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
    const key = buildServingMetadataKey(this.sessionId, this.host);
    // Skip active same-key non-bypass requests so switchMap does not
    // unsubscribe and drop the service's shareReplay({refCount: true}) to 0.
    // Settled keys still flow through so uncached null, error, or sync-throw
    // failures retry (cache hits synchronously emit the same Map reference).
    if (!bypassCache && this.activeServingMetadataRequest?.key === key) {
      return;
    }
    if (bypassCache || key !== this.servingMetadataKey) {
      this.resetServingMetadataState(/* cancelInFlight= */ false);
    }
    const request: ServingMetadataRequest = {
      key,
      sessionId: this.sessionId,
      host: this.host,
      bypassCache,
    };
    this.servingMetadataKey = key;
    // Assign before next() so synchronous teardown and synchronous cache-hit
    // completion match this request.
    this.activeServingMetadataRequest = request;
    this.servingMetadataRequest$.next(request);
  }

  async loadHloOpProfileData(loadToken = this.routeLoadToken) {
    this.loadingOpProfile = true;
    const params = new Map<string, string>();
    params.set('op_profile_limit', this.opProfileLimit.toString());
    // TODO: b/428756831 - Remove once `use_xplane=1` becomes the default.
    params.set('use_xplane', '1');
    try {
      const data = await firstValueFrom(
        this.dataService
          .getOpProfileData(this.sessionId, this.host, params)
          .pipe(takeUntil(this.routeOrDestroy$), defaultIfEmpty(null)),
      );
      if (this.isStaleRouteLoad(loadToken)) return;
      const opProfile = data as OpProfileProto | null;
      if (!opProfile) {
        this.resetOpProfileState();
        return;
      }
      this.opProfile = opProfile;
      this.store.dispatch(
        setProfilingDeviceTypeAction({
          deviceType: opProfile.deviceType,
        }),
      );
      // The root node will be ONLY used to calculate the TimeFraction
      // and this info will be used to
      // determine the FLOPS utilization of a node. However, unlike hlo op
      // profile, users can't speicify the root node. To have a consistent
      // result, use the default root node in hlo op profile.
      this.rootNode = opProfile.byProgramExcludeIdle;
      this.store.dispatch(
        setOpProfileRootNodeAction({rootNode: this.rootNode}),
      );
      this.loadingOpProfile = false;
      this.injectRuntimeData();
    } catch (error) {
      if (this.isStaleRouteLoad(loadToken)) return;
      this.resetOpProfileState();
      console.error('Error loading HLO op profile data:', error);
    }
  }

  installEventListeners() {
    const doc: Document | null = this.getGraphIframeDocument();
    if (!doc) return;

    const nodeElements = Array.from(doc.getElementsByClassName('node'));
    for (const e of nodeElements) {
      e.addEventListener('mouseenter', this.onHoverGraphvizNode.bind(this, e));
      e.addEventListener(
        'mouseleave',
        this.onHoverGraphvizNode.bind(this, null),
      );
      e.addEventListener(
        'dblclick',
        this.onDoubleClickGraphvizNode.bind(this, e),
      );
      e.addEventListener('click', this.onClickGraphvizNode.bind(this, e));
    }
    const clusterElements = Array.from(doc.getElementsByClassName('cluster'));
    for (const e of clusterElements) {
      e.addEventListener(
        'mouseenter',
        this.onHoverGraphvizCluster.bind(this, e),
      );
      e.addEventListener(
        'mouseleave',
        this.onHoverGraphvizCluster.bind(this, null),
      );
      e.addEventListener(
        'dblclick',
        this.onDoubleClickGraphvizCluster.bind(this, e),
      );
      e.addEventListener('click', this.onClickGraphvizCluster.bind(this, e));
    }
  }

  getGraphvizNodeOpName(element: HTMLElement | Element | null) {
    const opNameWithAvgTime =
      element?.getElementsByTagName('text')?.[0]?.textContent || '';
    // Split on space to remove the appended info (eg. avgTime)
    return opNameWithAvgTime.split(' ')[0];
  }

  getGraphvizClusterOpName(element: HTMLElement | Element | null) {
    const opNameWithAvgTime =
      element?.getElementsByTagName('text')?.[1]?.textContent || '';
    // Split on space to remove the appended info (eg. avgTime)
    return opNameWithAvgTime.split(' ')[0];
  }

  // Single click pin the op detail to the selected node
  onClickGraphvizNode(element: HTMLElement | Element, event: Event) {
    const opName = this.getGraphvizNodeOpName(element);
    this.selectedNode = this.getOpNodeInGraphviz(opName) || null;
    this.updateSourceInfo(this.selectedNode);
    event.preventDefault();
  }

  onClickGraphvizCluster(element: HTMLElement | Element, event: Event) {
    const opName = this.getGraphvizClusterOpName(element);
    this.selectedNode = this.getOpNodeInGraphviz(opName) || null;
    this.updateSourceInfo(this.selectedNode);
    event.preventDefault();
  }

  // Double click reload the graph centered on the selected node
  onDoubleClickGraphvizCluster(element: HTMLElement | Element, event: Event) {
    const opName = this.getGraphvizClusterOpName(element);
    this.onRecenterOpNode(opName);
  }

  onDoubleClickGraphvizNode(element: HTMLElement | Element, event: Event) {
    const opName = this.getGraphvizNodeOpName(element);
    this.onRecenterOpNode(opName);
  }

  onRecenterOpNode(opName: string) {
    // Don't re-navigate if click on the same center node
    if (this.opName === opName) return;
    this.zone.run(() => {
      this.opName = opName;
      this.onSearchGraph();
    });
  }

  private updateStackTrace(node: Node | null) {
    this.zone.run(() => {
      this.sourceFileAndLineNumber = `${node?.xla?.sourceInfo?.fileName || ''}:${
        node?.xla?.sourceInfo?.lineNumber || -1
      }`;
      this.stackTrace = node?.xla?.sourceInfo?.stackFrame || '';
    });
  }

  private updateSourceInfo(node: Node | null) {
    this.programIdForSourceMapper = node?.xla?.programId || '';
    this.opNameForSourceMapper = node?.name || '';
    this.opCategoryForSourceMapper = node?.xla?.category || '';
    this.updateStackTrace(node);
  }

  // Hover display the op detail of the hovered node
  onHoverGraphvizNode(element: HTMLElement | Element | null) {
    // The node will display the op name in index 0 of "text" tag.
    const opName = this.getGraphvizNodeOpName(element);
    this.handleGraphvizHover(element, opName);
  }

  onHoverGraphvizCluster(element: HTMLElement | Element | null) {
    // The cluster will display the op name in index 1 of "text" tag.
    const opName = this.getGraphvizClusterOpName(element);
    this.handleGraphvizHover(element, opName);
  }

  updateAnchorOpNode = (node: Node | null) => {
    this.data.update(node || undefined);
    this.zone.run(() => {
      this.store.dispatch(
        setActiveOpProfileNodeAction({
          activeOpProfileNode: node || this.selectedNode || null,
        }),
      );
    });
  };

  handleGraphvizHover = (
    event: HTMLElement | Element | null,
    opName: string,
  ) => {
    if (!event) {
      this.updateAnchorOpNode(null);
      return;
    }
    if (opName) {
      const node = this.getOpNodeInGraphviz(opName);
      this.updateAnchorOpNode(node || null);
    }
  };

  /**
   * Adds the XLA op nodes in `children` and their descendants to `opMap` by
   * name, keeping the first node of each name.
   */
  private addOpNodesToMap(
    children: Node[] | null | undefined,
    opMap: Map<string, Node>,
  ) {
    if (!children) return;
    for (const node of children) {
      if (node.xla && node.name && !opMap.has(node.name)) {
        opMap.set(node.name, node);
      }
      this.addOpNodesToMap(node.children, opMap);
    }
  }

  /**
   * Rebuilds `cachedModuleOpMap` for `selectedModule` in `rootNode`. No-op if
   * neither has changed since the last build.
   */
  private updateCachedModuleOpMap() {
    if (
      this.cachedModuleRoot === this.rootNode &&
      this.cachedModuleName === this.selectedModule
    ) {
      return;
    }
    const opMap = new Map<string, Node>();
    for (const topLevelNode of this.rootNode?.children || []) {
      // Find the program id from HloOpProfile by the selected XLA module.
      // Assuming that the XLA modules and program ids are the same.
      if (topLevelNode.name === this.selectedModule) {
        this.addOpNodesToMap(topLevelNode.children, opMap);
      }
    }
    this.cachedModuleRoot = this.rootNode;
    this.cachedModuleName = this.selectedModule;
    this.cachedModuleOpMap = opMap;
  }

  getOpNodeInGraphviz(nodeName: string): Node | null | undefined {
    if (!this.opProfile || !this.rootNode) return null;
    this.updateCachedModuleOpMap();
    return this.cachedModuleOpMap.get(nodeName) || null;
  }

  findNode(
    children: Node[] | null | undefined,
    name: string,
  ): Node | null | undefined {
    if (!children) return null;
    for (const node of children) {
      // Only looking for xla instruction node, as that is what's visualized in
      // the grpah. Assumptions: only instruction node has xla field.
      if (
        node.xla &&
        (node.name === name || node.name === `${name} and its duplicate(s)`)
      ) {
        return node;
      }
      const findChildren = this.findNode(node.children, name);
      if (findChildren) return findChildren;
    }
    return null;
  }

  private openSnackBar(message: string) {
    this.snackBar.open(message, 'Close.', {duration: 5000});
  }

  onOpNameChange(opName: string) {
    this.opName = opName;
    this.selectedNode = null;
  }

  /**
   * Kernel Viewer link of the first custom call among the selected op and the
   * center op, if the session has kernels (`LLO_DEBUG_TAG`).
   */
  get kernelViewerLink(): utils.KernelViewerLink {
    if (!this.tags.includes(LLO_DEBUG_TAG)) {
      return utils.NO_KERNEL_VIEWER_LINK;
    }
    const kernelName = this.getCustomCallOpName();
    if (!kernelName) {
      return utils.NO_KERNEL_VIEWER_LINK;
    }
    return utils.getKernelViewerLink({
      sessionId: this.sessionId,
      dataService: this.dataService,
      kernelName,
      hloModule: this.selectedModule,
      host: this.host,
    });
  }

  /**
   * Returns the name of the first custom call among the selected op and the
   * center op, or '' if neither is a custom call.
   */
  private getCustomCallOpName(): string {
    if (this.selectedNode?.xla?.category === 'custom-call') {
      return utils.cleanHloOpName(this.selectedNode.name);
    }
    const centerOpName = utils.cleanHloOpName(this.opName);
    return this.isCustomCallOp(centerOpName) ? centerOpName : '';
  }

  /** Returns whether `opName` is a custom call op of the selected module. */
  private isCustomCallOp(opName: string): boolean {
    const category = this.getOpNodeInGraphviz(opName)?.xla?.category;
    return category
      ? category === 'custom-call'
      : opName.startsWith('custom-call');
  }

  getOpAvgTime(node: Node | null | undefined) {
    if (node?.metrics?.avgTimePs) {
      return ` (${utils.formatDurationPs(node.metrics.avgTimePs)})`;
    }
    return '';
  }

  // Add avgTime info to the node svg
  updateGraphvizNodeText(element: Element) {
    const opName = this.getGraphvizNodeOpName(element);
    const node = this.getOpNodeInGraphviz(opName);
    if (!node) return;
    const svgEls = element.getElementsByTagName('text');
    if (!svgEls[0]) return;
    svgEls[0].textContent = `${svgEls[0].textContent}${this.getOpAvgTime(node)}`;
  }

  // Add avgTime info to the cluster svg
  updateGraphvizClusterText(element: Element) {
    const opName = this.getGraphvizClusterOpName(element);
    const node = this.getOpNodeInGraphviz(opName);
    if (!node) return;
    const svgEls = element.getElementsByTagName('text');
    if (!svgEls[1]) return;
    svgEls[1].textContent = `${svgEls[1].textContent}${this.getOpAvgTime(node)}`;
  }

  // Add runtime data (eg. AvgTime) to the graph node to help with perf
  // debugging.
  injectRuntimeData() {
    if (
      !this.opProfile ||
      this.runtimeDataInjected ||
      !this.graphIframeLoaded()
    ) {
      return;
    }
    const doc: Document | null = this.getGraphIframeDocument();
    if (!doc) return;
    const nodeElements = Array.from(doc.getElementsByClassName('node'));
    for (const e of nodeElements) {
      this.updateGraphvizNodeText(e);
    }
    const clusterElements = Array.from(doc.getElementsByClassName('cluster'));
    for (const e of clusterElements) {
      this.updateGraphvizClusterText(e);
    }
    this.runtimeDataInjected = true;
  }

  // Function called whenever user click the search graph button
  // or any event that triggers the graph re-search/plot.
  // Only update the url when the search graph is triggered.
  onSearchGraph() {
    history.pushState(
      null,
      '',
      this.router.serializeUrl(
        this.router.createUrlTree([], {
          queryParams: this.getGraphSearchParams(),
        }),
      ),
    );
    this.onPlot();
  }

  onGraphTypeSelectionChange(graphType: string) {
    const graphTypeToken = ++this.graphTypeLoadToken;
    this.graphTypeChanged$.next();
    this.graphType = graphType;
    this.zone.run(() => {
      this.moduleList = [];
      this.selectedModule = '';
      this.opName = '';
      this.programId = '';
      this.clearSymbolSelection();
      this.resetPage();
    });
    // TODO(xprof) Cache the module list for the selected graph type.
    this.loadModuleList(graphTypeToken);
    // TODO(yinzz) Cache the default graph options for the selected graph type.
    this.loadDefaultGraphOptionsFromOpProfile(graphTypeToken);
  }

  // Event handler for module selection change in graph config form,
  // so we can handle the hlo text loading correctly.
  onModuleSelectionChange(moduleName: string) {
    this.selectedModule = moduleName;
    this.programId = utils.extractProgramIdFromHloModuleName(
      this.selectedModule,
    );
    this.opName = '';
    this.clearSymbolSelection();
    this.resetPage();
    this.loadDefaultGraphOptionsFromOpProfile();
  }

  private clearSymbolSelection() {
    this.symbolId = '';
    this.symbolType = '';
  }

  validToPlot() {
    // Parameter and ROOT node is not identified as an op in the HLO Graph
    if (this.isParameterOrRootOpName()) {
      return false;
    }
    return this.opName && (this.selectedModule || this.programId);
  }

  /** Returns whether `opName` names a parameter or ROOT node. */
  private isParameterOrRootOpName(): boolean {
    return /(^|::)(parameter|root)(\.\d+)?$/i.test(this.opName.trim());
  }

  get meGraphEnabled(): boolean {
    return this.dataService.meGraphEnabled();
  }

  get shouldRenderMeGraph() {
    return (
      this.meGraphEnabled &&
      this.showMeGraph &&
      this.graphType === GRAPH_TYPE_DEFAULT
    );
  }

  onPlot() {
    if (this.isParameterOrRootOpName()) {
      this.openSnackBar('Invalid Op Name.');
      return;
    }
    if (!this.validToPlot()) return;
    if (this.showMeGraph && this.graphType !== GRAPH_TYPE_DEFAULT) {
      this.openSnackBar('ME graph is only supported for HLO graphs.');
    }
    // Always reset before new rendering
    this.resetPage();
    // - For graphvizHtml: clear the iframe so the `graphIframeLoaded`
    // detection is accurate
    if (this.shouldRenderMeGraph) {
      console.error('ME graph rendering is not implemented yet.');
    } else {
      this.renderGraphvizHtml();
    }
  }

  renderGraphvizHtml() {
    this.loadingGraph = true;
    const searchParams = new Map<string, string>();
    for (const [key, value] of Object.entries(this.getGraphSearchParams())) {
      searchParams.set(key, value.toString());
    }
    this.tryRenderGraphvizHtml(searchParams);
  }

  // Get the query params to construct payload of the fetch request.
  getGraphSearchParams(): GraphViewerQueryParams {
    // Update the query parameters in url after form updates
    const queryParams: GraphViewerQueryParams = {
      'node_name': this.opName,
      'module_name': this.selectedModule,
      'graph_width': this.graphWidth,
      'show_metadata': this.showMetadata,
      'merge_fusion': this.mergeFusion,
      'graph_type': this.graphType,
    };
    if (this.programId !== '') {
      queryParams.program_id = this.programId;
    }
    if (this.symbolId !== '') {
      queryParams.symbol_id = this.symbolId;
    }
    if (this.symbolType !== '') {
      queryParams.symbol_type = this.symbolType;
    }
    if (this.showMeGraph) {
      queryParams.show_me_graph = true;
    }
    const searchParams = this.dataService.getSearchParams();
    const sessionPath = searchParams.get('session_path');
    const runPath = searchParams.get('run_path');
    const run = this.sessionId || searchParams.get('run');
    const host = this.host;
    if (sessionPath) {
      queryParams.session_path = sessionPath;
    }
    if (runPath) {
      queryParams.run_path = runPath;
    }
    if (run) {
      queryParams.run = run;
    }
    queryParams.tag = 'graph_viewer';
    if (host) {
      queryParams.host = host;
    }
    return queryParams;
  }

  private clearTimer(timerId?: ReturnType<typeof setTimeout>): undefined {
    if (timerId !== undefined) {
      clearTimeout(timerId);
    }
    return undefined;
  }

  private getGraphIframe(): HTMLIFrameElement | null {
    return (
      this.graphRef?.nativeElement ??
      (document.getElementById('graph-html') as HTMLIFrameElement | null)
    );
  }

  tryRenderGraphvizHtml(
    searchParams: Map<string, string>,
    retriesLeft = MAX_TRY_RENDER_RETRIES,
  ) {
    if (this.isDestroyed) return;
    this.tryRenderTimerId = this.clearTimer(this.tryRenderTimerId);
    const iframe = this.getGraphIframe();
    if (!iframe) {
      if (retriesLeft <= 0) {
        this.loadingGraph = false;
        this.onCompleteLoad({
          errors: ['Timed out waiting for graph container to initialize.'],
        });
        return;
      }
      this.tryRenderTimerId = setTimeout(() => {
        this.tryRenderTimerId = undefined;
        this.tryRenderGraphvizHtml(searchParams, retriesLeft - 1);
      }, 200);
      return;
    }
    this.graphvizUri =
      this.dataService.getGraphVizUri(this.sessionId, searchParams) ||
      'about:blank';
    if (iframe.contentWindow?.location) {
      locationReplace(iframe.contentWindow.location, this.graphvizUri);
    }

    this.onCheckGraphHtmlLoaded();
  }

  getGraphIframeDocument() {
    return this.getGraphIframe()?.contentDocument ?? null;
  }

  graphIframeLoaded() {
    const doc = this.getGraphIframeDocument();
    if (!doc) return false;
    // This is the feature we observed from html/svg generated by
    // third_party/tensorflow/compiler/xla/service/hlo_graph_dumper.cc to
    // determine if the graph has been loaded completedly.
    // We need add a test to detect the breaking change ahread.
    const loadingIdentifierNode = (doc.getElementsByTagName('head') || [])[0];
    return loadingIdentifierNode && loadingIdentifierNode.childElementCount > 0;
  }

  // Append diagnostic message after data loaded for each sections
  onCompleteLoad(diagnostics?: Partial<Diagnostics>) {
    this.diagnostics = {
      info: [...(diagnostics?.info || [])],
      errors: [...(diagnostics?.errors || [])],
      warnings: [...(diagnostics?.warnings || [])],
    };
  }

  clearGraphIframeHtml() {
    const doc = this.getGraphIframeDocument();
    if (!doc) return;
    doc.firstElementChild?.remove();
  }

  private cancelGraphIframeNavigation() {
    this.graphvizUri = 'about:blank';
    const iframe = this.getGraphIframe();
    if (iframe?.contentWindow?.location) {
      locationReplace(iframe.contentWindow.location, 'about:blank');
    }
  }

  onCheckGraphHtmlLoaded(retriesLeft = MAX_GRAPH_HTML_LOAD_RETRIES) {
    if (this.isDestroyed) return;
    this.checkHtmlLoadedTimerId = this.clearTimer(this.checkHtmlLoadedTimerId);
    if (!this.graphIframeLoaded()) {
      if (retriesLeft <= 0) {
        this.loadingGraph = false;
        this.cancelGraphIframeNavigation();
        this.onCompleteLoad({
          errors: [
            'Timed out waiting for graph to load. Please retry or lower the graph width.',
          ],
        });
        return;
      }
      this.checkHtmlLoadedTimerId = setTimeout(() => {
        this.checkHtmlLoadedTimerId = undefined;
        this.onCheckGraphHtmlLoaded(retriesLeft - 1);
      }, 1000);
      return;
    }
    this.loadingGraph = false;
    const iframe = this.getGraphIframe();
    const htmlSize =
      iframe?.contentDocument?.documentElement?.innerHTML?.length || 0;
    if (htmlSize > GRAPH_HTML_THRESHOLD) {
      this.onCompleteLoad({
        warnings: [
          "Your graph is large. If you can't see the graph, please lower the width and retry.",
        ],
      });
    }
    this.installEventListeners();
    this.injectRuntimeData();
  }

  private clearPollingTimers() {
    this.tryRenderTimerId = this.clearTimer(this.tryRenderTimerId);
    this.checkHtmlLoadedTimerId = this.clearTimer(this.checkHtmlLoadedTimerId);
  }

  // Resetting url, iframe, diagnostic messages per graph search
  resetPage() {
    const hasActiveGraphNavigation =
      this.loadingGraph ||
      (Boolean(this.graphvizUri) && this.graphvizUri !== 'about:blank');
    this.clearPollingTimers();
    this.loadingGraph = false;
    if (hasActiveGraphNavigation) {
      this.cancelGraphIframeNavigation();
    }
    // Clear iframe html so the rule to detect `graphIframeLoaded` can satisfy
    this.clearGraphIframeHtml();
    this.selectedNode = null;
    this.runtimeDataInjected = false;
    this.url = '';
    this.diagnostics = {...DIAGNOSTICS_DEFAULT};
    this.defaultGraphOptionsSubscription?.unsubscribe();
    this.defaultGraphOptionsSubscription = undefined;
    this.loadingOpProfileLight = false;
  }

  ngOnDestroy() {
    this.isDestroyed = true;
    ++this.routeLoadToken;
    ++this.graphTypeLoadToken;
    this.clearPollingTimers();
    // Unsubscribes all pending subscriptions.
    this.servingMetadataRequest$.complete();
    this.graphTypeChanged$.next();
    this.graphTypeChanged$.complete();
    this.routeChanged$.next();
    this.routeChanged$.complete();
    this.destroyed.next();
    this.destroyed.complete();
  }
}
