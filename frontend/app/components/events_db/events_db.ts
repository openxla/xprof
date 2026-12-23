import {NgTemplateOutlet} from '@angular/common';
import {
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  inject,
  OnDestroy,
} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {MatDividerModule} from '@angular/material/divider';
import {MatExpansionModule} from '@angular/material/expansion';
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
  readonly perfCounterSessionPath?: string;
  readonly hloOpsSessionPath?: string;
}

const COPY_FEEDBACK_MS = 1500;

// Runs the SQL statements that it reads from stdin with the DuckDB Python
// package, which XProf depends on, and prints each result. The page passes it
// to `python3 -c` in single quotes, so it must not contain any.
const RUN_SQL_PYTHON_SCRIPT = [
  'import duckdb, sys',
  'for statement in duckdb.extract_statements(sys.stdin.read()):',
  '    result = duckdb.sql(statement.query)',
  '    if result is not None:',
  '        result.show(max_rows=100, max_width=200)',
].join('\n');

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function hasControlChar(value: string): boolean {
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code <= 0x1f || (code >= 0x7f && code <= 0x9f)) {
      return true;
    }
  }
  return false;
}

function parseParquetPath(value: unknown): string | undefined {
  // The page puts the path in a shell heredoc, where line breaks or terminal
  // control characters (C0/DEL/C1) could break out of bracketed paste or the
  // heredoc and run arbitrary shell commands when pasted.
  if (typeof value !== 'string' || !value || hasControlChar(value)) {
    return undefined;
  }
  return value;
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
  const sessionPath = parseParquetPath(candidate['session_path']);
  if (sessionPath === undefined) {
    return undefined;
  }
  const totalHosts =
    typeof candidate['total_hosts'] === 'number' &&
    Number.isFinite(candidate['total_hosts'])
      ? candidate['total_hosts']
      : 0;
  const perfCounterSessionPath = parseParquetPath(
    candidate['perf_counter_session_path'],
  );
  const hloOpsSessionPath = parseParquetPath(candidate['hlo_ops_session_path']);
  return {
    sessionPath,
    totalHosts,
    ...(perfCounterSessionPath !== undefined ? {perfCounterSessionPath} : {}),
    ...(hloOpsSessionPath !== undefined ? {hloOpsSessionPath} : {}),
  };
}

function escapeSqlLiteral(value: string): string {
  return value.replace(/'/g, "''");
}

/** Returns example DuckDB queries over the Parquet files at `parquetGlob`. */
function buildDuckDbSqlExamples(parquetGlob: string): string {
  const source = escapeSqlLiteral(parquetGlob);
  return [
    '-- Inspect the Events DB Parquet schema:',
    `DESCRIBE SELECT * FROM read_parquet('${source}', union_by_name=true);`,
    '',
    '-- List the hosts (one file each), devices, and timeline lines. Events of',
    '-- different devices or lines can overlap, so aggregate one at a time:',
    'SELECT',
    '  filename,',
    '  device,',
    '  category,',
    '  COUNT(*) AS num_events,',
    '  SUM(self_time_ns) / 1e6 AS self_time_ms',
    `FROM read_parquet('${source}', union_by_name=true, filename=true)`,
    'GROUP BY filename, device, category',
    'ORDER BY filename, device, category;',
    '',
    '-- Top 10 framework ops by self time on one device and timeline line',
    '-- (pick both from the list above):',
    'SELECT',
    '  filename,',
    '  tf_op_name,',
    '  SUM(self_time_ns) / 1e6 AS self_time_ms,',
    '  SUM(end_ns - start_ns) / 1e6 AS inclusive_time_ms,',
    '  COUNT(*) AS invocations',
    `FROM read_parquet('${source}', union_by_name=true, filename=true)`,
    "WHERE device = 'TPU:0' AND category = 'XLA Ops' AND tf_op_name != ''",
    'GROUP BY filename, tf_op_name',
    'ORDER BY self_time_ms DESC',
    'LIMIT 10;',
    '',
    '-- Duration and event count of each step on one device and timeline line:',
    'SELECT',
    '  filename,',
    '  step,',
    '  (MAX(end_ns) - MIN(start_ns)) / 1e6 AS step_duration_ms,',
    '  COUNT(*) AS num_events',
    `FROM read_parquet('${source}', union_by_name=true, filename=true)`,
    "WHERE device = 'TPU:0' AND category = 'XLA Ops' AND step != ''",
    'GROUP BY filename, step',
    'ORDER BY filename, MIN(start_ns);',
  ].join('\n');
}

/**
 * Returns example DuckDB queries over the Performance Counter Parquet files at
 * `parquetGlob`.
 */
function buildPerfCounterDuckDbSqlExamples(parquetGlob: string): string {
  const source = escapeSqlLiteral(parquetGlob);
  return [
    '-- Inspect the Performance Counter Parquet schema:',
    `DESCRIBE SELECT * FROM read_parquet('${source}', union_by_name=true);`,
    '',
    '-- Summarize samples per host (one file each), device, counter, and unit:',
    'WITH samples AS (',
    '  SELECT',
    '    filename,',
    '    device,',
    '    counter_name,',
    '    unit,',
    '    COALESCE(',
    '      double_value,',
    '      CAST(uint64_value AS DOUBLE),',
    '      CAST(int64_value AS DOUBLE)',
    '    ) AS value',
    `  FROM read_parquet('${source}', union_by_name=true, filename=true)`,
    ')',
    'SELECT',
    '  filename,',
    '  device,',
    '  counter_name,',
    '  unit,',
    '  COUNT(*) AS num_samples,',
    '  MIN(value) AS min_value,',
    '  AVG(value) AS avg_value,',
    '  MAX(value) AS max_value',
    'FROM samples',
    'GROUP BY filename, device, counter_name, unit',
    'ORDER BY filename, device, counter_name, unit;',
  ].join('\n');
}

/**
 * Returns example DuckDB queries over the HLO ops metadata Parquet file at
 * `hloOpsParquetPath`, joined with trace events at `eventsParquetGlob`.
 */
function buildHloOpsDuckDbSqlExamples(
  eventsParquetGlob: string,
  hloOpsParquetPath: string,
): string {
  const events = escapeSqlLiteral(eventsParquetGlob);
  const hloOps = escapeSqlLiteral(hloOpsParquetPath);
  return [
    '-- Inspect the HLO Ops Metadata Parquet schema:',
    `DESCRIBE SELECT * FROM read_parquet('${hloOps}');`,
    '',
    '-- Top 10 HLO ops by self time on one device and timeline line, joined',
    '-- with deduplicated HLO metadata (change device and category to match',
    "-- your trace, such as 'gpu:0' and 'device' on GPUs). For an exact TPU",
    '-- join, group meta by module_name, op_name and join on',
    '-- e.hlo_module = m.module_name AND e.hlo_op = m.op_name (GPU',
    '-- events.hlo_module omits (program_id)):',
    'WITH meta AS (',
    '  SELECT',
    '    op_fingerprint,',
    '    op_name,',
    '    ANY_VALUE(op_category) AS op_category,',
    '    ANY_VALUE(dedup_op_name) AS dedup_op_name,',
    '    ANY_VALUE(source_line) AS source_line',
    `  FROM read_parquet('${hloOps}')`,
    '  GROUP BY op_fingerprint, op_name',
    ')',
    'SELECT',
    '  e.filename,',
    '  m.op_name,',
    '  m.op_category,',
    '  m.dedup_op_name,',
    '  m.source_line,',
    '  SUM(e.self_time_ns) / 1e6 AS self_time_ms,',
    '  SUM(e.end_ns - e.start_ns) / 1e6 AS inclusive_time_ms,',
    '  COUNT(*) AS invocations',
    `FROM read_parquet('${events}', union_by_name=true, filename=true) AS e`,
    'JOIN meta AS m',
    '  ON e.hlo_fingerprint = m.op_fingerprint AND e.hlo_op = m.op_name',
    "WHERE e.device = 'TPU:0' AND e.category = 'XLA Ops'",
    'GROUP BY',
    '  e.filename,',
    '  m.op_name,',
    '  m.op_category,',
    '  m.dedup_op_name,',
    '  m.source_line',
    'ORDER BY self_time_ms DESC',
    'LIMIT 10;',
  ].join('\n');
}

function wrapDuckDbCommand(sql: string): string {
  return ["python3 -c '", RUN_SQL_PYTHON_SCRIPT, "' <<'SQL'", sql, 'SQL'].join(
    '\n',
  );
}

/** Returns a bash command that runs the example queries, read from a heredoc. */
function buildDuckDbCommand(parquetGlob: string): string {
  return wrapDuckDbCommand(buildDuckDbSqlExamples(parquetGlob));
}

/**
 * Returns a bash command that runs the performance counter example queries,
 * read from a heredoc.
 */
function buildPerfCounterDuckDbCommand(parquetGlob: string): string {
  return wrapDuckDbCommand(buildPerfCounterDuckDbSqlExamples(parquetGlob));
}

/**
 * Returns a bash command that runs the HLO ops metadata example queries, read
 * from a heredoc.
 */
function buildHloOpsDuckDbCommand(
  eventsParquetGlob: string,
  hloOpsParquetPath: string,
): string {
  return wrapDuckDbCommand(
    buildHloOpsDuckDbSqlExamples(eventsParquetGlob, hloOpsParquetPath),
  );
}

/** Component explaining how to query the Events DB Parquet files of a run. */
@Component({
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'events-db',
  templateUrl: './events_db.ng.html',
  styleUrls: ['./events_db.scss'],
  imports: [
    MatButtonModule,
    MatDividerModule,
    MatExpansionModule,
    MatIconModule,
    MatTooltipModule,
    NgTemplateOutlet,
  ],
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
  protected duckDbCommand = '';
  protected perfCounterSessionPath = '';
  protected perfCounterDuckDbCommand = '';
  protected hloOpsSessionPath = '';
  protected hloOpsDuckDbCommand = '';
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
        this.duckDbCommand = parsed
          ? buildDuckDbCommand(parsed.sessionPath)
          : '';
        this.perfCounterSessionPath = parsed?.perfCounterSessionPath ?? '';
        this.perfCounterDuckDbCommand =
          parsed?.perfCounterSessionPath !== undefined
            ? buildPerfCounterDuckDbCommand(parsed.perfCounterSessionPath)
            : '';
        this.hloOpsSessionPath = parsed?.hloOpsSessionPath ?? '';
        this.hloOpsDuckDbCommand =
          parsed?.hloOpsSessionPath !== undefined
            ? buildHloOpsDuckDbCommand(
                parsed.sessionPath,
                parsed.hloOpsSessionPath,
              )
            : '';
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
