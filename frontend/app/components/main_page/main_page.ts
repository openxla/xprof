import {
  AfterViewInit,
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  ComponentRef,
  HostListener,
  inject,
  inputBinding,
  OnDestroy,
  outputBinding,
  viewChild,
  ViewChild,
  ViewContainerRef,
} from '@angular/core';
import {MatSidenav} from '@angular/material/sidenav';
import {NavigationEnd, Params, Router} from '@angular/router';
import {Store} from '@ngrx/store';
import {
  ALL_HOSTS,
  CANONICAL_CATEGORY_ORDER,
  filterUiTools,
  getToolBadge,
  KERNEL_VIEWER_QUERY_PARAMS,
  SESSION_STORAGE_SEARCH_PARAMS_KEY,
  stripToolSuffix,
  TOOL_CATEGORIES,
  ToolCategory,
} from 'org_xprof/frontend/app/common/constants/constants';
import {Diagnostics} from 'org_xprof/frontend/app/common/interfaces/diagnostics';
import {NavigationEvent} from 'org_xprof/frontend/app/common/interfaces/navigation_event';
import {RunToolsMap} from 'org_xprof/frontend/app/common/interfaces/tool';
import {
  DARK_THEME_QUERY_PARAM,
  extractUrlSearch,
} from 'org_xprof/frontend/app/common/utils/dark_theme_preference';
import {
  getGm3QueryParamOverride,
  GM3_QUERY_PARAM,
  GM3_ROOT_CLASS,
  isGm3Enabled,
} from 'org_xprof/frontend/app/common/utils/gm3_flag';
import {CommunicationService} from 'org_xprof/frontend/app/services/communication_service/communication_service';
import {DarkThemeService} from 'org_xprof/frontend/app/services/dark_theme_service/dark_theme_service';
import {
  DATA_SERVICE_INTERFACE_TOKEN,
  DataServiceV2Interface,
} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {registerXprofNavigationTools} from 'org_xprof/frontend/app/services/webmcp/navigation_tools';
import {
  getCurrentRun,
  getErrorMessage,
  getLoadingState,
  getRunToolsMap,
} from 'org_xprof/frontend/app/store/selectors';
import {LoadingState} from 'org_xprof/frontend/app/store/state';
import {ReplaySubject} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

import {DarkModeToggle} from './dark_mode_toggle';

/** Representation of a categorized tool group for the rack navigation. */
export interface CategorizedTools {
  category: ToolCategory;
  tools: string[];
}

const TRANSIENT_TOOL_QUERY_PARAMS: ReadonlySet<string> = new Set([
  'opName',
  'node_name',
  'program_id',
  'programId',
  'moduleName',
  'module_name',
  ...KERNEL_VIEWER_QUERY_PARAMS,
  DARK_THEME_QUERY_PARAM,
  'tool',
  'sessionId',
  'firstLoad',
]);

const ALL_HOSTS_ONLY_TOOLS: ReadonlySet<string> = new Set([
  'events_db',
  'overview_page',
  'pod_viewer',
  'smart_suggestion',
]);

const ALL_HOSTS_SUPPORTED_TOOLS: ReadonlySet<string> = new Set([
  'events_db',
  'input_pipeline_analyzer',
  'input_pipeline',
  'framework_op_stats',
  'tensorflow_stats',
  'kernel_stats',
  'overview_page',
  'pod_viewer',
  'megascale_stats',
  'smart_suggestion',
]);

/** A main page component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,
  standalone: false,
  selector: 'main-page',
  templateUrl: './main_page.ng.html',
  styleUrls: ['./main_page.scss'],
  host: {
    '[class.xprof-gm3]': 'isGm3Enabled',
  },
})
export class MainPage implements AfterViewInit, OnDestroy {
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly dataService: DataServiceV2Interface = inject(
    DATA_SERVICE_INTERFACE_TOKEN,
  );
  private readonly store: Store<{}> = inject(Store);
  private readonly communicationService = inject(CommunicationService);
  private readonly darkThemeService = inject(DarkThemeService);
  private readonly router = inject(Router);
  private readonly cdr = inject(ChangeDetectorRef);

  @ViewChild(MatSidenav) sidenav?: MatSidenav;
  /**
   * Hosts the dark mode toggle. Angular adds a comment node to the DOM when
   * this query is first read, so read it only while Material 3 is on.
   */
  private readonly toolbarSpacer = viewChild('toolbarSpacer', {
    read: ViewContainerRef,
  });
  private darkModeToggle?: ComponentRef<DarkModeToggle>;
  loading = true;
  loadingMessage = '';
  isSideNavOpen = true;
  isSmallScreen = window.innerWidth < 960;
  navigationReady = false;
  /** Run from the most recent settled `navigationReady` event. */
  private readyRun: string | undefined = undefined;
  errorMessages: string[] = [];
  /** The version string of the XProf plugin. */
  pluginVersion = '';

  isNewNavEnabled = false;
  isGm3Enabled = false;
  readonly isDarkTheme = this.darkThemeService.isDarkTheme;
  private gm3QueryOverride: 'true' | 'false' | undefined;
  currentRun = '';
  currentTag = '';
  runToolsMap: RunToolsMap = {};

  collapsedCategories = new Set<string>();
  pinnedTools = new Set<string>();

  private readonly toolIconMap: {[key: string]: string} = {
    'overview_page': 'home',
    'trace_viewer': 'view_object_track',
    'trace_viewer@': 'view_object_track',
    'graph_viewer': 'graph_2',
    'kernel_viewer': 'code_blocks',
    'op_profile': 'bar_chart',
    'hlo_stats': 'query_stats',
    'input_pipeline_analyzer': 'input',
    'kernel_stats': 'memory',
    'memory_profile': 'monitoring',
    'memory_viewer': 'overview_key',
    'roofline_model': 'stacked_line_chart',
    'events_db': 'database',
    'pod_viewer': 'hive',
    'framework_op_stats': 'pie_chart',
    'inference_profile': 'avg_pace',
    'perf_counters': 'av_timer',
    'utilization_viewer': 'bar_chart_4_bars',
    'megascale_stats': 'monitoring',
  };

  private readonly toolsDisplayMap = new Map<string, string>([
    ['overview_page', 'Overview Page'],
    ['framework_op_stats', 'Framework Op Stats'],
    ['input_pipeline_analyzer', 'Input Pipeline Analysis'],
    ['memory_profile', 'Memory Profile'],
    ['pod_viewer', 'Pod Viewer'],
    ['op_profile', 'HLO Op Profile'],
    ['memory_viewer', 'Memory Viewer'],
    ['graph_viewer', 'Graph Viewer'],
    ['kernel_viewer', 'Kernel Viewer'],
    ['hlo_stats', 'HLO Op Stats'],
    ['inference_profile', 'Inference Profile'],
    ['roofline_model', 'Roofline Model'],
    ['events_db', 'Events DB'],
    ['kernel_stats', 'Kernel Stats'],
    ['trace_viewer', 'Trace Viewer'],
    ['megascale_stats', 'Megascale Viewer'],
    ['perf_counters', 'Perf Counters'],
    ['utilization_viewer', 'Utilization Viewer'],
  ]);

  constructor() {
    this.loadNavPreferences();
    const searchParams = new URLSearchParams(window.location.search);
    const newNavParam = searchParams.get('new_nav');
    this.isNewNavEnabled = newNavParam === 'true' || newNavParam === '1';
    const startupOverride = getGm3QueryParamOverride();
    this.applyGm3State(startupOverride);
    this.darkThemeService.initialize(this.isGm3Enabled);

    this.router.events.pipe(takeUntil(this.destroyed)).subscribe((event) => {
      if (!(event instanceof NavigationEnd)) {
        return;
      }
      const navSearch = extractUrlSearch(event.urlAfterRedirects);
      const navOverride =
        getGm3QueryParamOverride(navSearch) ?? getGm3QueryParamOverride();
      if (navOverride !== undefined) {
        this.applyGm3State(navOverride);
        this.syncGm3SessionParam(navOverride);
      }
      this.darkThemeService.syncOnNavigation(navSearch, this.isGm3Enabled);
      this.syncDarkModeToggle();
      if (navOverride !== undefined || this.isGm3Enabled) {
        this.cdr.markForCheck();
      }
    });

    searchParams.delete('use_pb');
    // `DarkThemeService` already read this one-time override above.
    searchParams.delete(DARK_THEME_QUERY_PARAM);
    let deletedInvalidGm3 = false;
    if (searchParams.has(GM3_QUERY_PARAM)) {
      if (startupOverride !== undefined) {
        searchParams.set(GM3_QUERY_PARAM, startupOverride);
      } else {
        searchParams.delete(GM3_QUERY_PARAM);
        deletedInvalidGm3 = true;
      }
    }
    if (searchParams.toString()) {
      window.sessionStorage.setItem(
        SESSION_STORAGE_SEARCH_PARAMS_KEY,
        searchParams.toString(),
      );
      this.dataService.setSearchParams(searchParams);
    } else if (deletedInvalidGm3) {
      window.sessionStorage.removeItem(SESSION_STORAGE_SEARCH_PARAMS_KEY);
    }
    this.store
      .select(getLoadingState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((loadingState: LoadingState) => {
        this.loading = loadingState.loading;
        this.loadingMessage = loadingState.message;
      });
    this.store
      .select(getErrorMessage)
      .pipe(takeUntil(this.destroyed))
      .subscribe((errorMessage: string) => {
        if (!errorMessage) {
          this.errorMessages = [];
          return;
        }
        if (this.errorMessages.includes(errorMessage)) {
          return;
        }
        this.errorMessages.push(errorMessage);
      });
    this.store
      .select(getRunToolsMap)
      .pipe(takeUntil(this.destroyed))
      .subscribe((runTools: RunToolsMap) => {
        this.runToolsMap = runTools || {};
      });
    this.store
      .select(getCurrentRun)
      .pipe(takeUntil(this.destroyed))
      .subscribe((run: string) => {
        const previousRun = this.currentRun;
        this.currentRun = run || '';
        if (this.currentRun !== previousRun) {
          this.readyRun = undefined;
        }
      });
    this.communicationService.navigationReady
      .pipe(takeUntil(this.destroyed))
      .subscribe((navigationEvent: NavigationEvent) => {
        this.navigationReady = true;
        this.isSmallScreen = window.innerWidth < 960;
        this.currentRun = navigationEvent.run || this.currentRun;
        this.readyRun = this.currentRun;
        this.currentTag = navigationEvent.tag || '';
        if (!this.isNewNavEnabled) {
          const hasSideNavControls = this.isToolWithSideNav(
            navigationEvent?.tag,
          );
          if (
            this.isSmallScreen &&
            navigationEvent?.tag &&
            navigationEvent.tag !== 'empty' &&
            !hasSideNavControls
          ) {
            this.isSideNavOpen = false;
            this.sidenav?.close();
          } else {
            this.isSideNavOpen =
              Boolean(navigationEvent.firstLoad) || hasSideNavControls;
          }
        }
      });
    this.dataService
      .getPluginVersion()
      .pipe(takeUntil(this.destroyed))
      .subscribe((version: string | null) => {
        this.pluginVersion = version || '';
      });
    registerXprofNavigationTools({
      getSnapshot: () => ({
        sessionId: this.currentRun,
        activeTool: this.currentTag === 'empty' ? '' : this.currentTag,
        // Standalone routes (e.g. megascale_perfetto, stack_trace_page) emit
        // navigationReady before their background tool-list fetch settles, so
        // toolsReady can be true with an empty tool list during that fetch.
        toolsReady: this.readyRun === this.currentRun,
        loading: this.loading,
        availableTools: filterUiTools(this.availableTools)
          .filter((tag) => tag !== 'empty')
          .map((tag) => ({key: tag, label: this.getToolLabel(tag)})),
      }),
      navigateToTool: async (toolKey: string) => {
        const navigated = await this.router.navigate([toolKey], {
          queryParams: this.getToolQueryParams(toolKey),
        });
        if (navigated) {
          this.currentTag = toolKey;
        }
        return navigated;
      },
    });
  }

  get activeTool(): string {
    return this.currentTag || 'overview_page';
  }

  get availableTools(): string[] {
    return this.runToolsMap[this.currentRun] || [];
  }

  getCategorizedTools(): CategorizedTools[] {
    const activeTools = filterUiTools(this.availableTools).filter(
      (tag) => tag !== 'empty',
    );
    const groupsMap = new Map<ToolCategory, string[]>();
    for (const category of CANONICAL_CATEGORY_ORDER) {
      groupsMap.set(category, []);
    }

    for (const tag of activeTools) {
      const cleanTag = stripToolSuffix(tag);
      const category =
        CANONICAL_CATEGORY_ORDER.find((cat) =>
          TOOL_CATEGORIES[cat].includes(cleanTag),
        ) || ToolCategory.OTHER;
      groupsMap.get(category)!.push(tag);
    }

    const result: CategorizedTools[] = [];
    for (const category of CANONICAL_CATEGORY_ORDER) {
      const tools = groupsMap.get(category) || [];
      if (tools.length > 0) {
        const canonicalOrder = TOOL_CATEGORIES[category];
        tools.sort((a, b) => {
          const cleanA = a && a.endsWith('@') ? a.slice(0, -1) : a || '';
          const cleanB = b && b.endsWith('@') ? b.slice(0, -1) : b || '';
          return (
            canonicalOrder.indexOf(cleanA) - canonicalOrder.indexOf(cleanB)
          );
        });
        result.push({category, tools});
      }
    }
    return result;
  }

  /**
   * Returns the Material Symbol ligature name for a tool tag, or up to 3
   * uppercase word initials when the tool has no mapped icon.
   */
  getToolIcon(tag: string): string {
    if (this.toolIconMap[tag]) {
      return this.toolIconMap[tag];
    }
    const label = this.getToolLabel(tag);
    // Build up to 3 uppercase initials from space-, hyphen-, or underscore-
    // separated words (e.g. 'Megascale Viewer' -> 'MV', or 'unknown_tool' ->
    // 'UT') for tools without a dedicated Material Symbol icon.
    return label
      .split(/[\s\-_]+/)
      .filter((word) => !!word)
      .map((word) => word.charAt(0).toUpperCase())
      .join('')
      .substring(0, 3);
  }

  getToolLabel(tag: string): string {
    const cleanTag = stripToolSuffix(tag);
    return this.toolsDisplayMap.get(cleanTag) || cleanTag;
  }

  getToolBadge(tag: string): string {
    return getToolBadge(tag);
  }

  getToolQueryParams(tag: string): Params {
    const queryParams: Params = {};
    const searchParams = new URLSearchParams(window.location.search);
    searchParams.forEach((value, key) => {
      if (!TRANSIENT_TOOL_QUERY_PARAMS.has(key)) {
        queryParams[key] = value;
      }
    });
    const activeQueryParams =
      this.router.routerState?.snapshot?.root?.queryParams;
    if (activeQueryParams) {
      for (const [key, value] of Object.entries(activeQueryParams)) {
        if (value != null && !TRANSIENT_TOOL_QUERY_PARAMS.has(key)) {
          queryParams[key] = String(value);
        }
      }
    }
    const cleanTag = stripToolSuffix(tag);
    const host = queryParams['host'];
    if (
      (host === ALL_HOSTS && !ALL_HOSTS_SUPPORTED_TOOLS.has(cleanTag)) ||
      (Boolean(host) &&
        host !== ALL_HOSTS &&
        ALL_HOSTS_ONLY_TOOLS.has(cleanTag))
    ) {
      delete queryParams['host'];
    }
    if (cleanTag !== 'trace_viewer') {
      delete queryParams['hosts'];
    }
    queryParams['run'] = this.currentRun;
    queryParams['tag'] = tag;
    if (this.isNewNavEnabled) {
      queryParams['new_nav'] = 'true';
    }
    // The loops above already copied a live `enable_gm3` value. Only fall back
    // to the override captured at startup when the URL no longer carries one.
    const gm3Param: unknown = queryParams[GM3_QUERY_PARAM];
    if (gm3Param !== 'true' && gm3Param !== 'false') {
      if (this.gm3QueryOverride !== undefined) {
        queryParams[GM3_QUERY_PARAM] = this.gm3QueryOverride;
      } else if (gm3Param !== undefined) {
        delete queryParams[GM3_QUERY_PARAM];
      }
    }
    return queryParams;
  }

  private isToolWithSideNav(tag?: string): boolean {
    // TODO(fe-unification): Remove this constraint once the sidepanel
    // content of the tools are moved out from sidenav with consolidated
    // templates.
    const toolsWithSideNav = [
      'op_profile',
      'memory_viewer',
      'pod_viewer',
      'megascale_stats',
    ];
    return toolsWithSideNav.some((tool) => tag?.startsWith(tool));
  }

  @HostListener('window:resize')
  onResize() {
    const wasSmallScreen = this.isSmallScreen;
    this.isSmallScreen = window.innerWidth < 960;
    // Close the overlay side panel only when the window shrinks below the
    // breakpoint, so resizing an already narrow window keeps a panel that the
    // user opened.
    if (
      !wasSmallScreen &&
      this.isSmallScreen &&
      !this.isNewNavEnabled &&
      this.navigationReady &&
      this.currentTag &&
      this.currentTag !== 'empty' &&
      !this.isToolWithSideNav(this.currentTag)
    ) {
      this.isSideNavOpen = false;
      this.sidenav?.close();
    }
  }

  get sideNavMode(): 'over' | 'side' {
    return !this.isNewNavEnabled && this.isSmallScreen ? 'over' : 'side';
  }

  get sideNavWidthPx(): number | null {
    if (!this.isNewNavEnabled) {
      return null;
    }
    return this.isSideNavOpen ? 240 : 64;
  }

  get contentMarginLeftPx(): number {
    if (this.isNewNavEnabled) {
      return this.isSideNavOpen ? 240 : 64;
    }
    return this.sideNavMode === 'side' && this.isSideNavOpen ? 340 : 0;
  }

  onSideNavOpenedChange(opened: boolean) {
    if (!this.isNewNavEnabled) {
      if (!opened) {
        this.isSideNavOpen = false;
      } else if (!this.isSideNavOpen) {
        this.sidenav?.close();
      }
    }
  }

  isCategoryExpanded(category: string): boolean {
    return !this.collapsedCategories.has(category);
  }

  onCategoryExpandedChange(category: string, expanded: boolean) {
    if (expanded) {
      this.collapsedCategories.delete(category);
    } else {
      this.collapsedCategories.add(category);
    }
    this.saveNavPreferences();
  }

  isToolPinned(tag: string): boolean {
    const cleanTag = tag && tag.endsWith('@') ? tag.slice(0, -1) : tag || '';
    return this.pinnedTools.has(cleanTag);
  }

  onToolPinnedChange(tag: string, pinned: boolean) {
    const cleanTag = tag && tag.endsWith('@') ? tag.slice(0, -1) : tag || '';
    if (pinned) {
      this.pinnedTools.add(cleanTag);
    } else {
      this.pinnedTools.delete(cleanTag);
    }
    this.saveNavPreferences();
  }

  private loadNavPreferences() {
    try {
      const collapsedJson = window.localStorage.getItem(
        'xprof_collapsed_categories',
      );
      if (collapsedJson) {
        this.collapsedCategories = new Set(
          (JSON.parse(collapsedJson) as string[]) || [],
        );
      }
      const pinnedJson = window.localStorage.getItem('xprof_pinned_tools');
      if (pinnedJson) {
        this.pinnedTools = new Set((JSON.parse(pinnedJson) as string[]) || []);
      }
    } catch {
      // Ignore JSON parse errors.
    }
  }

  private saveNavPreferences() {
    try {
      window.localStorage.setItem(
        'xprof_collapsed_categories',
        JSON.stringify([...this.collapsedCategories]),
      );
      window.localStorage.setItem(
        'xprof_pinned_tools',
        JSON.stringify([...this.pinnedTools]),
      );
    } catch {
      // Ignore quota/security errors.
    }
  }

  get diagnostics(): Diagnostics {
    return {
      errors: this.errorMessages,
      info: [],
      warnings: [],
    };
  }

  private applyGm3State(override: 'true' | 'false' | undefined): void {
    this.gm3QueryOverride = override;
    this.isGm3Enabled =
      override !== undefined ? override === 'true' : isGm3Enabled();
    document.documentElement.classList.toggle(
      GM3_ROOT_CLASS,
      this.isGm3Enabled,
    );
  }

  private syncGm3SessionParam(navOverride: 'true' | 'false'): void {
    try {
      const storedParams = new URLSearchParams(
        window.sessionStorage.getItem(SESSION_STORAGE_SEARCH_PARAMS_KEY) || '',
      );
      if (storedParams.get(GM3_QUERY_PARAM) !== navOverride) {
        storedParams.set(GM3_QUERY_PARAM, navOverride);
        window.sessionStorage.setItem(
          SESSION_STORAGE_SEARCH_PARAMS_KEY,
          storedParams.toString(),
        );
      }
    } catch {
      // Ignore sessionStorage access failures (e.g. sandboxed iframe).
    }
  }

  /**
   * Mounts the toggle from code because an `@if` block in the template would
   * leave a comment node in the toolbar even when Material 3 is off.
   */
  private syncDarkModeToggle(): void {
    if (!this.isGm3Enabled) {
      this.darkModeToggle?.destroy();
      this.darkModeToggle = undefined;
      return;
    }
    if (!this.darkModeToggle) {
      const toggle = this.toolbarSpacer()?.createComponent(DarkModeToggle, {
        bindings: [
          inputBinding('isDark', this.isDarkTheme),
          outputBinding('toggled', () => {
            this.darkThemeService.toggle();
          }),
        ],
      });
      if (toggle) {
        this.darkModeToggle = toggle;
        toggle.changeDetectorRef.detectChanges();
      }
    }
  }

  ngAfterViewInit(): void {
    this.syncDarkModeToggle();
  }

  ngOnDestroy() {
    // Keep the root theme classes: `App` owns their cleanup, so a
    // `tensorboard-reload` does not flash the light theme while this component
    // is remounted.

    // Unsubscribes all pending subscriptions.
    this.destroyed.next();
    this.destroyed.complete();
  }
}
