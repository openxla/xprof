import {inject, Injectable} from '@angular/core';
import {Store} from '@ngrx/store';
import {ProfilerConfig} from 'org_xprof/frontend/app/common/interfaces/capture_profile';
import {getProfilerConfig} from 'org_xprof/frontend/app/store/selectors';
import {EMPTY, Observable, of, throwError} from 'rxjs';
import {filter, map, switchMap, take} from 'rxjs/operators';

import {
  Address,
  Content,
  SourceCodeServiceInterface,
} from './source_code_service_interface';

const CODE_SEARCH_HOSTS: ReadonlySet<string> = new Set([
  'cs.opensource.google',
]);

/**
 * Parses and validates an HTTP(S) source path prefix, returning the parsed
 * `URL`, or `undefined` when the prefix is empty or not an HTTP(S) URL.
 */
function parseHttpPrefix(
  pathPrefix: string | null | undefined,
): URL | undefined {
  const trimmedPrefix = pathPrefix?.trim();
  if (!trimmedPrefix) {
    return undefined;
  }
  let parsedUrl: URL;
  try {
    parsedUrl = new URL(trimmedPrefix);
  } catch {
    return undefined;
  }
  if (parsedUrl.protocol !== 'http:' && parsedUrl.protocol !== 'https:') {
    return undefined;
  }
  return parsedUrl;
}

/**
 * Formats a source link URL from an HTTP(S) prefix, file path, and optional
 * line number, joining the file path onto the URL pathname while normalizing
 * slashes only at the join boundary and preserving query parameters (and any
 * existing fragment when no `#L` anchor is added). Returns `undefined` for
 * empty or non-HTTP(S) prefixes.
 */
function buildSourceUrl(
  pathPrefix: string,
  fileName: string,
  lineNumber: number,
): string | undefined {
  const parsedUrl = parseHttpPrefix(pathPrefix);
  if (!parsedUrl) {
    return undefined;
  }
  const cleanFile = fileName.trim().replace(/^\/+/, '');
  if (!cleanFile) {
    return undefined;
  }
  const basePath = parsedUrl.pathname.replace(/\/+$/, '');
  let pathname = `${basePath}/${cleanFile}`;
  if (Number.isFinite(lineNumber) && lineNumber >= 1) {
    const line = Math.floor(lineNumber);
    if (CODE_SEARCH_HOSTS.has(parsedUrl.hostname.toLowerCase())) {
      pathname += `;l=${line}`;
    } else {
      parsedUrl.hash = `L${line}`;
    }
  }
  parsedUrl.pathname = pathname;
  return parsedUrl.toString();
}

/**
 * A service for loading source code for Xprof.
 *
 * This service is responsible for loading source code around a stack frame.
 */
@Injectable()
export class SourceCodeService implements SourceCodeServiceInterface {
  private readonly store = inject(Store);

  loadContent(sessionId: string, addr: Address): Observable<Content> {
    return throwError(() => new Error('Not implemented'));
  }

  codeSearchLink(
    sessionId: string,
    fileName: string,
    lineNumber: number,
    pathPrefix = '',
  ): Observable<string> {
    if (!fileName) {
      return throwError(() => new Error('File name is empty'));
    }
    if (pathPrefix.trim()) {
      const url = buildSourceUrl(pathPrefix, fileName, lineNumber);
      return url ? of(url) : EMPTY;
    }
    return this.store.select(getProfilerConfig).pipe(
      filter(
        (config): config is ProfilerConfig =>
          config !== null && config !== undefined,
      ),
      take(1),
      switchMap((config) => {
        const url = buildSourceUrl(
          config.srcPathPrefix ?? '',
          fileName,
          lineNumber,
        );
        return url ? of(url) : EMPTY;
      }),
    );
  }

  isAvailable(): Observable<boolean> {
    return this.store
      .select(getProfilerConfig)
      .pipe(
        map(
          (config: ProfilerConfig | null | undefined) =>
            parseHttpPrefix(config?.srcPathPrefix) !== undefined,
        ),
      );
  }

  isCodeFetchEnabled(): boolean {
    return false;
  }
}
