/**
 * @license
 * Copyright 2026 The OpenXLA Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import {inject, Injectable} from '@angular/core';
import {USE_SAVED_RESULT} from 'org_xprof/frontend/app/common/constants/constants';
import {
  DataTable,
  OpProfileProto,
} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {
  buildServingMetadataByProgramId,
  type NormalizedServingMetadata,
} from 'org_xprof/frontend/app/common/utils/serving_metadata_utils';
import {
  DATA_SERVICE_INTERFACE_TOKEN,
  DataServiceV2Interface,
} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {defer, Observable, of} from 'rxjs';
import {catchError, finalize, map, shareReplay} from 'rxjs/operators';

/** Read-only map from XLA program ID string to normalized serving metadata. */
export type ServingMetadataMap = ReadonlyMap<string, NormalizedServingMetadata>;

/** Options for {@link ProgramServingMetadataService.getServingMetadata}. */
export interface ServingMetadataFetchOptions {
  /**
   * When true, evicts any cached entry for `(sessionId, host)`, detaches any
   * in-flight request without canceling existing subscribers, and passes
   * `use_saved_result=0` when refetching.
   */
  readonly bypassCache?: boolean;
}

/** Builds a collision-free cache key for a `(sessionId, host)` pair. */
export function buildServingMetadataKey(
  sessionId: string,
  host: string,
): string {
  return `${sessionId}\0${host}`;
}

const EMPTY_SERVING_METADATA: ServingMetadataMap = new Map();
const MAX_CACHE_ENTRIES = 16;

/**
 * Shared root-scoped service that fetches and caches program serving metadata
 * (`program_id -> {modelId, batchSize}`) per `(sessionId, host)` across tools.
 *
 * Resolved non-null responses (including empty maps for runs without serving
 * metadata) are kept in a bounded LRU cache so switching across tools avoids
 * recomputing serving metadata on the backend. Concurrent callers share an
 * in-flight request that is canceled once all subscribers unsubscribe, while
 * `null` and error responses are never cached so transient failures can
 * recover.
 */
@Injectable({providedIn: 'root'})
export class ProgramServingMetadataService {
  private readonly dataService: DataServiceV2Interface = inject(
    DATA_SERVICE_INTERFACE_TOKEN,
  );
  private readonly cache = new Map<string, ServingMetadataMap>();
  private readonly inFlight = new Map<string, Observable<ServingMetadataMap>>();

  /**
   * Returns a deferred observable that loads program serving metadata for
   * `(sessionId, host)` on each subscription, returning a cached map
   * synchronously when available or sharing an in-flight request.
   *
   * `null` and error responses are swallowed into an empty map without caching.
   * Subscribe after dispatching the primary tool request so this background
   * fetch does not consume one-shot cache-bypass flags first.
   */
  getServingMetadata(
    sessionId: string,
    host = '',
    options: ServingMetadataFetchOptions = {},
  ): Observable<ServingMetadataMap> {
    if (!sessionId) {
      return of(EMPTY_SERVING_METADATA);
    }

    const key = buildServingMetadataKey(sessionId, host);
    const bypassCache = Boolean(options.bypassCache);

    return defer(() => {
      if (bypassCache) {
        this.cache.delete(key);
        this.inFlight.delete(key);
      } else {
        const cached = this.getCached(key);
        if (cached !== undefined) {
          return of(cached);
        }
        const existing = this.inFlight.get(key);
        if (existing) {
          return existing;
        }
      }

      const params = new Map<string, string>([
        ['op_profile_limit', '1'],
        ['use_xplane', '1'],
        ['group_by', 'program'],
        ['program_serving_metadata', 'true'],
      ]);
      if (bypassCache) {
        params.set(USE_SAVED_RESULT, '0');
      }

      let request$: Observable<DataTable | null>;
      try {
        request$ = this.dataService.getOpProfileData(sessionId, host, params, {
          ignoreError: true,
        });
      } catch (error) {
        console.error('Error loading program serving metadata:', error);
        return of(EMPTY_SERVING_METADATA);
      }

      const shared$: Observable<ServingMetadataMap> = request$.pipe(
        catchError((error) => {
          console.error('Error loading program serving metadata:', error);
          return of(null);
        }),
        map((data) => {
          const opProfile = data as OpProfileProto | null;
          if (opProfile == null) {
            return EMPTY_SERVING_METADATA;
          }
          const metadata = buildServingMetadataByProgramId(
            opProfile.byProgramExcludeIdle ?? opProfile.byProgram,
          );
          if (this.inFlight.get(key) === shared$) {
            this.setCached(key, metadata);
          }
          return metadata;
        }),
        finalize(() => {
          if (this.inFlight.get(key) === shared$) {
            this.inFlight.delete(key);
          }
        }),
        shareReplay({bufferSize: 1, refCount: true}),
      );

      this.inFlight.set(key, shared$);
      return shared$;
    });
  }

  private getCached(key: string): ServingMetadataMap | undefined {
    const cached = this.cache.get(key);
    if (cached === undefined) {
      return undefined;
    }
    // Refresh recency for LRU ordering.
    this.cache.delete(key);
    this.cache.set(key, cached);
    return cached;
  }

  private setCached(key: string, metadata: ServingMetadataMap): void {
    this.cache.delete(key);
    if (this.cache.size >= MAX_CACHE_ENTRIES) {
      const oldestKey = this.cache.keys().next().value;
      if (oldestKey !== undefined) {
        this.cache.delete(oldestKey);
      }
    }
    this.cache.set(key, metadata);
  }
}
