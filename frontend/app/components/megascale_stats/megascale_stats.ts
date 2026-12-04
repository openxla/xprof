import {
  ChangeDetectionStrategy,
  Component,
  inject,
  OnDestroy,
} from '@angular/core';
import {ActivatedRoute, Params, Router} from '@angular/router';
import {Store} from '@ngrx/store';
import {Throbber} from 'org_xprof/frontend/app/common/classes/throbber';
import {ChartDataInfo} from 'org_xprof/frontend/app/common/interfaces/chart';
import {SimpleDataTable} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {Diagnostics} from 'org_xprof/frontend/app/common/interfaces/diagnostics';
import {HostMetadata} from 'org_xprof/frontend/app/common/interfaces/hosts';
import {
  createSessionIdResolver,
  getSessionIdFromParams,
  parseDiagnosticsDataTable,
  resolveHostFromParams,
  setLoadingState,
} from 'org_xprof/frontend/app/common/utils/utils';
import {TABLE_OPTIONS} from 'org_xprof/frontend/app/components/chart/chart_options';
import {Dashboard} from 'org_xprof/frontend/app/components/chart/dashboard/dashboard';
import {DefaultDataProvider} from 'org_xprof/frontend/app/components/chart/default_data_provider';
import {
  DATA_SERVICE_INTERFACE_TOKEN,
  DataServiceV2Interface,
} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {setCurrentToolStateAction} from 'org_xprof/frontend/app/store/actions';
import {getHostsState} from 'org_xprof/frontend/app/store/selectors';
import {combineLatest, ReplaySubject, Subscription} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

const MEGASCALE_STATS_INDEX = 0;
const DIAGNOSTICS_INDEX = 1;

/** A Megascale Stats page component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,
  standalone: false,
  selector: 'megascale-stats',
  templateUrl: './megascale_stats.ng.html',
  styleUrls: ['./megascale_stats.scss'],
})
export class MegascaleStats extends Dashboard implements OnDestroy {
  tool = 'megascale_stats';
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private dataSubscription?: Subscription;
  private readonly throbber = new Throbber(this.tool);
  private readonly dataService: DataServiceV2Interface = inject(
    DATA_SERVICE_INTERFACE_TOKEN,
  );

  sessionId = '';
  host = '';
  hostList: string[] = [];

  diagnostics: Diagnostics = parseDiagnosticsDataTable(null);

  isExpanded = false;

  dataInfo: ChartDataInfo = {
    data: null,
    dataProvider: new DefaultDataProvider(),
    filters: [],
    options: {
      ...TABLE_OPTIONS,
      showRowNumber: false,
    },
  };

  private readonly route: ActivatedRoute = inject(ActivatedRoute);
  private readonly store: Store<{}> = inject(Store);
  private readonly router: Router = inject(Router);

  constructor() {
    super();
    const resolveSessionId = createSessionIdResolver();
    combineLatest([this.route.params, this.route.queryParams])
      .pipe(takeUntil(this.destroyed))
      .subscribe(([params, queryParams]) => {
        const prevSessionId = this.sessionId;
        this.sessionId = resolveSessionId(params, queryParams, this.sessionId);
        this.processQueryParams(queryParams, prevSessionId);
        this.update();
      });
    this.store.dispatch(setCurrentToolStateAction({currentTool: this.tool}));
    this.store
      .select(getHostsState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((hostsmetadata: HostMetadata[]) => {
        if (!hostsmetadata || hostsmetadata.length === 0) return;
        this.hostList = hostsmetadata.map((host) => host.hostname);

        if (!this.host && this.hostList.length > 0) {
          this.host =
            hostsmetadata.find((hostMetadata) => hostMetadata.hasDeviceTrace)
              ?.hostname || this.hostList[0];
          this.update();
        }
      });
  }

  processQueryParams(params: Params, prevSessionId = this.sessionId) {
    this.sessionId = getSessionIdFromParams(undefined, params, this.sessionId);
    this.tool = params['tag'] || this.tool;
    this.host = resolveHostFromParams(
      params,
      prevSessionId,
      this.sessionId,
      this.host,
    );
  }

  update() {
    if (!this.isExpanded) {
      this.cancelInFlightRequest();
      return;
    }

    this.dataSubscription?.unsubscribe();
    this.throbber.setActive(false);
    setLoadingState(true, this.store, 'Loading Megascale Stats data');

    this.throbber.start();

    this.dataSubscription = this.dataService
      .getData(this.sessionId, this.tool, this.host)
      .pipe(takeUntil(this.destroyed))
      .subscribe({
        next: (data) => {
          this.throbber.stop();
          setLoadingState(false, this.store);
          this.applyData(data as SimpleDataTable[] | null);
        },
        error: (err: unknown) => {
          console.error('Failed to load Megascale Stats data:', err);
          this.throbber.setActive(false);
          setLoadingState(false, this.store);
          this.clearData();
        },
      });
  }

  override updateView() {
    this.dataInfo = {
      ...this.dataInfo,
      filters: this.getFilters(),
    };
  }

  onPanelOpened() {
    this.isExpanded = true;
    this.update();
  }

  onPanelClosed() {
    this.isExpanded = false;
    this.cancelInFlightRequest();
  }

  private cancelInFlightRequest(): void {
    if (this.dataSubscription && !this.dataSubscription.closed) {
      this.dataSubscription.unsubscribe();
      this.throbber.setActive(false);
      setLoadingState(false, this.store);
    }
  }

  openPerfetto() {
    const searchParams = this.dataService.getSearchParams();
    const queryParams: Params = {};
    searchParams.forEach((value, key) => {
      queryParams[key] = value;
    });
    delete queryParams['tag'];
    delete queryParams['tool'];

    if (this.host) {
      queryParams['host'] = this.host;
    }

    this.router.navigate(['/megascale_perfetto', this.sessionId], {
      queryParams,
    });
  }

  ngOnDestroy() {
    // Unsubscribes all pending subscriptions.
    this.throbber.setActive(false);
    setLoadingState(false, this.store);
    this.pendingData = null;
    this.destroyed.next();
    this.destroyed.complete();
  }

  private applyData(data: SimpleDataTable[] | null): void {
    if (!data) {
      this.clearData();
      return;
    }

    this.diagnostics = parseDiagnosticsDataTable(
      data[DIAGNOSTICS_INDEX] ?? null,
    );

    if (data[MEGASCALE_STATS_INDEX] != null) {
      this.parseData(data[MEGASCALE_STATS_INDEX]);
      this.dataInfo = {
        ...this.dataInfo,
        data: data[MEGASCALE_STATS_INDEX],
      };
    } else {
      this.clearTableData();
    }
  }

  private clearTableData(): void {
    this.filters.clear();
    this.parseData(null);
    this.dataInfo = {
      ...this.dataInfo,
      data: null,
      dataProvider: new DefaultDataProvider(),
      filters: [],
    };
  }

  private clearData(): void {
    this.diagnostics = parseDiagnosticsDataTable(null);
    this.clearTableData();
  }
}
