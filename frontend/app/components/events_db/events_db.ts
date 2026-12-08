import {
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  inject,
  OnDestroy,
} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {MatIconModule} from '@angular/material/icon';
import {MatTooltipModule} from '@angular/material/tooltip';
import {ActivatedRoute} from '@angular/router';
import {Store} from '@ngrx/store';
import {
  createSessionIdResolver,
  setLoadingState,
} from 'org_xprof/frontend/app/common/utils/utils';
import {
  DATA_SERVICE_INTERFACE_TOKEN,
  DataServiceV2Interface,
} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {setCurrentToolStateAction} from 'org_xprof/frontend/app/store/actions';
import {combineLatest, defer, of, ReplaySubject} from 'rxjs';
import {
  catchError,
  distinctUntilChanged,
  filter,
  map,
  switchMap,
  takeUntil,
  tap,
} from 'rxjs/operators';

/** Parsed response payload from `/data?tag=events_db`. */
export interface EventsDbResponse {
  readonly sessionPath: string;
  readonly totalHosts: number;
}

const COPY_FEEDBACK_MS = 1500;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Parses and validates the JSON payload returned by `/data?tag=events_db`. */
export function parseEventsDbResponse(
  raw: unknown,
): EventsDbResponse | undefined {
  let candidate: unknown = raw;
  if (typeof candidate === 'string') {
    try {
      candidate = JSON.parse(candidate) as unknown;
    } catch {
      return undefined;
    }
  }
  if (!isRecord(candidate)) {
    return undefined;
  }
  const sessionPath = candidate['session_path'];
  if (typeof sessionPath !== 'string' || !sessionPath) {
    return undefined;
  }
  const totalHosts =
    typeof candidate['total_hosts'] === 'number' &&
    Number.isFinite(candidate['total_hosts'])
      ? candidate['total_hosts']
      : 0;
  return {sessionPath, totalHosts};
}

/** Component displaying where the Events DB Parquet files of a run are. */
@Component({
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'events-db',
  templateUrl: './events_db.ng.html',
  styleUrls: ['./events_db.scss'],
  imports: [MatButtonModule, MatIconModule, MatTooltipModule],
})
export class EventsDb implements OnDestroy {
  private readonly tool = 'events_db';
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly route = inject(ActivatedRoute);
  private readonly store: Store<{}> = inject(Store);
  private readonly dataService: DataServiceV2Interface = inject(
    DATA_SERVICE_INTERFACE_TOKEN,
  );
  private readonly cdr = inject(ChangeDetectorRef);

  private copyFeedbackTimer?: ReturnType<typeof setTimeout>;

  protected sessionPath = '';
  protected totalHosts = 0;
  protected hasError = false;
  /** The Clipboard API is only available in secure contexts. */
  protected readonly canCopy = navigator.clipboard !== undefined;
  protected copiedKey = '';

  constructor() {
    this.store.dispatch(setCurrentToolStateAction({currentTool: this.tool}));

    const resolveSessionId = createSessionIdResolver();
    combineLatest([this.route.params, this.route.queryParams])
      .pipe(
        map(([params, queryParams]) =>
          resolveSessionId(params, queryParams, ''),
        ),
        filter((run) => run !== ''),
        distinctUntilChanged(),
        tap(() => {
          setLoadingState(
            true,
            this.store,
            'Generating Events DB Parquet files',
          );
        }),
        switchMap((run) =>
          this.dataService
            .getData(run, this.tool, '')
            .pipe(catchError(() => of(null))),
        ),
        takeUntil(this.destroyed),
      )
      .subscribe((data) => {
        setLoadingState(false, this.store);
        const parsed = parseEventsDbResponse(data);
        this.sessionPath = parsed?.sessionPath ?? '';
        this.totalHosts = parsed?.totalHosts ?? 0;
        this.hasError = !parsed;
        this.cdr.markForCheck();
      });
  }

  protected copyText(text: string, key: string) {
    defer(() => navigator.clipboard.writeText(text))
      .pipe(takeUntil(this.destroyed))
      .subscribe({
        next: () => {
          this.showCopiedFeedback(key);
        },
        error: (error: unknown) => {
          // Copying fails when clipboard access is denied. The copy icon stays
          // as is.
          console.error('Failed to copy to the clipboard:', error);
        },
      });
  }

  private showCopiedFeedback(key: string) {
    this.copiedKey = key;
    clearTimeout(this.copyFeedbackTimer);
    this.copyFeedbackTimer = setTimeout(() => {
      this.copiedKey = '';
      this.cdr.markForCheck();
    }, COPY_FEEDBACK_MS);
    this.cdr.markForCheck();
  }

  ngOnDestroy() {
    clearTimeout(this.copyFeedbackTimer);
    setLoadingState(false, this.store);
    this.destroyed.next();
    this.destroyed.complete();
  }
}
