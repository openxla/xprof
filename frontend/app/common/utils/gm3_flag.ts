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

// Kept zero-dep from trace_viewer_v2 so standalone bundles (e.g.
// trace_viewer_v2:app_bundle_ts) do not take cross-package edges. IFTTT guards
// below keep constants aligned internally (stripped on OSS export).
const GM3_STORAGE_PREFIX = 'xprof_ff_';

/** URL query parameter name used to override Material 3 styling at runtime. */
export const GM3_QUERY_PARAM = 'enable_gm3';

/** Default value when neither URL query parameter nor storage sets a value. */
const GM3_DEFAULT_ENABLED = false;

/** Browser storage key shared with the feature flag registry. */
export const GM3_STORAGE_KEY = `${GM3_STORAGE_PREFIX}${GM3_QUERY_PARAM}`;

/** Root CSS class applied to the application shell when Material 3 is active. */
export const GM3_ROOT_CLASS = 'xprof-gm3';

/**
 * Safely reads `window.parent.location.search` when running inside a
 * same-origin iframe, returning `''` for top-level windows or cross-origin
 * parents.
 */
export function readParentWindowSearch(): string {
  if (typeof window === 'undefined') {
    return '';
  }
  try {
    if (!window.parent || window.parent === window) {
      return '';
    }
    return window.parent.location?.search ?? '';
  } catch {
    return '';
  }
}

function parseGm3QueryParamOverride(
  rawSearch: string,
): 'true' | 'false' | undefined {
  if (!rawSearch) {
    return undefined;
  }

  let override: 'true' | 'false' | undefined = undefined;
  const params = new URLSearchParams(rawSearch);
  for (const value of params.getAll(GM3_QUERY_PARAM)) {
    if (value === 'true' || value === 'false') {
      override = value;
    }
  }
  return override;
}

/**
 * Returns the last explicit `enable_gm3` query parameter value (`'true'` or
 * `'false'`), or `undefined` when absent or invalid.
 *
 * When `search` is omitted, checks `window.location.search` first and falls
 * back to `window.parent.location.search` for embedded iframe hosts.
 */
export function getGm3QueryParamOverride(
  search?: string,
): 'true' | 'false' | undefined {
  if (search !== undefined) {
    return parseGm3QueryParamOverride(search);
  }
  return (
    parseGm3QueryParamOverride(readWindowSearch()) ??
    parseGm3QueryParamOverride(readParentWindowSearch())
  );
}

/**
 * Returns whether Material 3 styling is enabled for the current session.
 *
 * Precedence:
 * - Last explicit `?enable_gm3=true|false` URL query parameter.
 * - Stored `'true'` / `'false'` value in `localStorage` under
 *   `xprof_ff_enable_gm3`.
 * - Default `false`.
 */
export function isGm3Enabled(
  search?: string,
  storage?: Pick<Storage, 'getItem'> | null,
): boolean {
  const queryOverride = getGm3QueryParamOverride(search);
  if (queryOverride !== undefined) {
    return queryOverride === 'true';
  }

  const stored = readStoredFlag(GM3_STORAGE_KEY, storage);
  if (stored === 'true') {
    return true;
  }
  if (stored === 'false') {
    return false;
  }
  return GM3_DEFAULT_ENABLED;
}

/** Safely reads `window.location.search`, returning `''` when unavailable. */
export function readWindowSearch(): string {
  if (typeof window === 'undefined' || !window.location) {
    return '';
  }
  try {
    return window.location.search;
  } catch {
    return '';
  }
}

/**
 * Safely reads the raw value stored under `key`, returning `null` when it is
 * absent or storage is blocked. `storage` defaults to `window.localStorage`;
 * pass `null` to skip storage.
 */
export function readStoredFlag(
  key: string,
  storage?: Pick<Storage, 'getItem'> | null,
): string | null {
  if (storage === null) {
    return null;
  }
  try {
    const resolvedStorage =
      storage ??
      (typeof window !== 'undefined' ? window.localStorage : undefined);
    return resolvedStorage?.getItem(key) ?? null;
  } catch {
    return null;
  }
}
