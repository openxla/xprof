import {
  ChangeDetectionStrategy,
  Component,
  HostListener,
  inject,
  OnDestroy,
  ViewChild,
} from '@angular/core';
import {MatSidenav} from '@angular/material/sidenav';
import {Params, Router} from '@angular/router';
import {Store} from '@ngrx/store';
import {
  ALL_HOSTS,
  CANONICAL_CATEGORY_ORDER,
  getToolBadge,
  KERNEL_VIEWER_QUERY_PARAMS,
  normalizeToolTag,
  normalizeUiTools,
  stripToolSuffix,
  TOOL_CATEGORIES,
  TOOL_DISPLAY_INFO,
  ToolCategory,
} from 'org_xprof/frontend/app/common/constants/constants';
import {Diagnostics} from 'org_xprof/frontend/app/common/interfaces/diagnostics';
import {NavigationEvent} from 'org_xprof/frontend/app/common/interfaces/navigation_event';
import {RunToolsMap} from 'org_xprof/frontend/app/common/interfaces/tool';
import {CommunicationService} from 'org_xprof/frontend/app/services/communication_service/communication_service';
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
})
export class MainPage implements OnDestroy {
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly dataService: DataServiceV2Interface = inject(
    DATA_SERVICE_INTERFACE_TOKEN,
  );
  private readonly store: Store<{}> = inject(Store);
  private readonly communicationService = inject(CommunicationService);
  private readonly router = inject(Router);

  @ViewChild(MatSidenav) sidenav?: MatSidenav;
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
  currentRun = '';
  currentTag = '';
  runToolsMap: RunToolsMap = {};

  collapsedCategories = new Set<string>();
  pinnedTools = new Set<string>();

  constructor() {
    this.loadNavPreferences();
    const searchParams = new URLSearchParams(window.location.search);
    const newNavParam = searchParams.get('new_nav');
    this.isNewNavEnabled = newNavParam === 'true' || newNavParam === '1';

    searchParams.delete('use_pb');
    if (searchParams.toString()) {
      window.sessionStorage.setItem('searchParams', searchParams.toString());
      this.dataService.setSearchParams(searchParams);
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
    return normalizeToolTag(this.currentTag || 'overview_page');
  }

  get availableTools(): string[] {
    return this.runToolsMap[this.currentRun] || [];
  }

  getCategorizedTools(): CategorizedTools[] {
    const activeTools = normalizeUiTools(this.availableTools).filter(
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
    const cleanTag = normalizeToolTag(stripToolSuffix(tag));
    const mappedIcon = TOOL_DISPLAY_INFO.get(cleanTag)?.icon;
    if (mappedIcon) {
      return mappedIcon;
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
    const cleanTag = normalizeToolTag(stripToolSuffix(tag));
    return TOOL_DISPLAY_INFO.get(cleanTag)?.label || cleanTag;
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
    const normalizedTag = normalizeToolTag(tag);
    const cleanTag = stripToolSuffix(normalizedTag);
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
    queryParams['tag'] = normalizedTag;
    if (this.isNewNavEnabled) {
      queryParams['new_nav'] = 'true';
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
    const cleanTag = normalizeToolTag(stripToolSuffix(tag));
    return this.pinnedTools.has(cleanTag);
  }

  onToolPinnedChange(tag: string, pinned: boolean) {
    const cleanTag = normalizeToolTag(stripToolSuffix(tag));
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
        this.pinnedTools = new Set(
          ((JSON.parse(pinnedJson) as string[]) || []).map((tag) =>
            normalizeToolTag(stripToolSuffix(tag)),
          ),
        );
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

  ngOnDestroy() {
    // Unsubscribes all pending subscriptions.
    this.destroyed.next();
    this.destroyed.complete();
  }
}
