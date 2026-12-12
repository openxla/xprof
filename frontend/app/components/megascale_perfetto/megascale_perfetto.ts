import {ChangeDetectionStrategy, Component, OnDestroy} from '@angular/core';
import {ActivatedRoute, Params} from '@angular/router';
import {Store} from '@ngrx/store';
import {Throbber} from 'org_xprof/frontend/app/common/classes/throbber';
import {DATA_API} from 'org_xprof/frontend/app/common/constants/constants';
import {PerfettoController} from 'org_xprof/frontend/app/common/utils/perfetto_controller';
import {
  getSessionIdFromParams,
  resolveHostFromParams,
} from 'org_xprof/frontend/app/common/utils/utils';
import {setCurrentToolStateAction} from 'org_xprof/frontend/app/store/actions';
import {ReplaySubject, combineLatest} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

/** A megascale perfetto viewer component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,
  standalone: false,
  selector: 'megascale-perfetto',
  templateUrl: './megascale_perfetto.ng.html',
  styleUrls: ['./megascale_perfetto.scss'],
})
export class MegascalePerfetto implements OnDestroy {
  readonly tool = 'megascale_perfetto';
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly throbber = new Throbber(this.tool);
  private readonly controller: PerfettoController;

  perfettoDataUrl = '';
  sessionId = '';
  host = '';
  groupTinyEvents = '';
  private latestQueryParams: Params = {};

  constructor(
    route: ActivatedRoute,
    private readonly store: Store<{}>,
  ) {
    this.controller = new PerfettoController({
      store: this.store,
      throbber: this.throbber,
      getDataUrl: () => this.perfettoDataUrl,
      getSessionId: () => this.sessionId,
      getHost: () => this.host,
      requiresHost: () => true,
      getShareToolName: () => this.tool,
      getShareSearch: () => this.buildShareSearch(),
    });
    combineLatest([route.params, route.queryParams])
      .pipe(takeUntil(this.destroyed))
      .subscribe(([params, queryParams]) => {
        this.latestQueryParams = queryParams;
        const prevSessionId = this.sessionId;
        // Prefer the route session, because query params copied from saved
        // search params can carry a stale session. A bare route falls back to
        // the query session.
        this.sessionId =
          getSessionIdFromParams(params) ||
          getSessionIdFromParams(undefined, queryParams, this.sessionId);
        this.host = resolveHostFromParams(
          queryParams,
          prevSessionId,
          this.sessionId,
          this.host,
        );
        this.groupTinyEvents = queryParams['group_tiny_events'] || '';
        this.perfettoDataUrl = this.buildPerfettoDataURL();
        this.controller.onRouteChange();
      });
    this.store.dispatch(setCurrentToolStateAction({currentTool: this.tool}));
  }

  protected get perfettoUrl(): string {
    return this.controller.perfettoUrl;
  }

  async initPerfetto(): Promise<void> {
    await this.controller.initPerfetto();
  }

  private buildShareSearch(): string {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(this.latestQueryParams)) {
      if (
        key === 'session_id' ||
        key === 'run' ||
        key === 'sessionId' ||
        key === 'host' ||
        key === 'group_tiny_events'
      ) {
        continue;
      }
      if (Array.isArray(value)) {
        for (const item of value) {
          if (item !== undefined && item !== null) {
            params.append(key, String(item));
          }
        }
      } else if (value !== undefined && value !== null) {
        params.set(key, String(value));
      }
    }
    if (this.host) {
      params.set('host', this.host);
    }
    if (this.groupTinyEvents !== '') {
      params.set('group_tiny_events', this.groupTinyEvents);
    }
    const serialized = params.toString();
    return serialized ? `?${serialized}` : '';
  }

  buildPerfettoDataURL(): string {
    const requestURL = new URL(
      `${DATA_API}${this.buildShareSearch()}`,
      window.location.href,
    );
    requestURL.searchParams.set('session_id', this.sessionId);
    requestURL.searchParams.set('run', this.sessionId);
    requestURL.searchParams.set('perfetto', 'true');
    requestURL.searchParams.set('tag', 'megascale_stats');
    return requestURL.toString();
  }

  ngOnDestroy(): void {
    this.controller.destroy();
    // Unsubscribes all pending subscriptions.
    this.destroyed.next();
    this.destroyed.complete();
  }
}
