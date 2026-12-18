import {
  ChangeDetectionStrategy,
  Component,
  inject,
  NgModule,
  OnDestroy,
} from '@angular/core';
import {ActivatedRoute, Params} from '@angular/router';
import {Store} from '@ngrx/store';
import {DataRequestType} from 'org_xprof/frontend/app/common/constants/enums';
import {
  createSessionIdResolver,
  getSessionIdFromParams,
  resolveHostFromParams,
} from 'org_xprof/frontend/app/common/utils/utils';
import {
  setCurrentToolStateAction,
  setDataRequestStateAction,
} from 'org_xprof/frontend/app/store/actions';
import {combineLatest, ReplaySubject} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

import {KernelStatsModule} from './kernel_stats_module';

/** A kernel stats adapter component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,
  standalone: false,
  selector: 'kernel-stats-adapter',
  template:
    '<kernel-stats [sessionId]="sessionId" [tool]="tool" [host]="host"></kernel-stats>',
})
export class KernelStatsAdapter implements OnDestroy {
  /** Handles on-destroy Subject, used to unsubscribe. */
  private readonly destroyed = new ReplaySubject<void>(1);
  readonly tool = 'kernel_stats';
  sessionId = '';
  host = '';

  private readonly route: ActivatedRoute = inject(ActivatedRoute);
  private readonly store: Store<{}> = inject(Store);

  constructor() {
    const resolveSessionId = createSessionIdResolver();
    let lastRouteParams: Params | undefined;
    combineLatest([this.route.params, this.route.queryParams])
      .pipe(takeUntil(this.destroyed))
      .subscribe(([params, queryParams]) => {
        if (queryParams['tag'] && queryParams['tag'] !== this.tool) {
          return;
        }
        const prevSessionId = this.sessionId;
        this.sessionId = resolveSessionId(params, queryParams, this.sessionId);
        const routeParamsChanged = params !== lastRouteParams;
        lastRouteParams = params;
        const routeSessionId = getSessionIdFromParams(params);
        const effectiveQueryParams: Params =
          queryParams['host'] === undefined &&
          routeParamsChanged &&
          params['host'] !== undefined &&
          (!routeSessionId || routeSessionId === this.sessionId)
            ? {...queryParams, 'host': params['host']}
            : queryParams;
        this.processQuery(effectiveQueryParams, prevSessionId);
        this.update();
      });
    this.store.dispatch(setCurrentToolStateAction({currentTool: this.tool}));
  }

  processQuery(params: Params, prevSessionId = this.sessionId) {
    this.sessionId = getSessionIdFromParams(undefined, params, this.sessionId);
    this.host = resolveHostFromParams(
      params,
      prevSessionId,
      this.sessionId,
      this.host,
    );
  }

  update() {
    const params = {
      sessionId: this.sessionId,
      tool: this.tool,
      host: this.host,
    };
    this.store.dispatch(
      setDataRequestStateAction({
        dataRequest: {type: DataRequestType.KERNEL_STATS, params},
      }),
    );
  }

  ngOnDestroy() {
    // Unsubscribes all pending subscriptions.
    this.destroyed.next();
    this.destroyed.complete();
  }
}

@NgModule({
  declarations: [KernelStatsAdapter],
  imports: [KernelStatsModule],
  exports: [KernelStatsAdapter],
})
export class KernelStatsAdapterModule {}
