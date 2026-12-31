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

import {SESSION_STORAGE_SEARCH_PARAMS_KEY} from 'org_xprof/frontend/app/common/constants/constants';
import {
  readParentWindowSearch,
  readStoredFlag,
  readWindowSearch,
} from './gm3_flag';

/** URL query parameter name used to override light or dark theme at runtime. */
export const DARK_THEME_QUERY_PARAM = 'theme';

/** Browser storage key persisting the user's dark mode toggle choice. */
export const DARK_THEME_STORAGE_KEY = 'xprof_dark_mode';

/** Root CSS class toggled on the document root when dark theme is active. */
export const DARK_THEME_CLASS = 'dark-theme';

/** Root HTML attribute set to `'dark'` when dark theme is active. */
export const DARK_THEME_ATTRIBUTE = 'data-theme';

/** Value assigned to `DARK_THEME_ATTRIBUTE` when dark theme is active. */
export const DARK_THEME_ATTRIBUTE_VALUE = 'dark';

/**
 * Returns the last explicit `theme` query parameter value (`'dark'` or
 * `'light'`), or `undefined` when absent or invalid.
 *
 * When `search` is omitted, checks `window.location.search` first and falls
 * back to `window.parent.location.search` for embedded iframe hosts.
 */
export function getDarkThemeQueryParamOverride(
  search?: string,
): 'dark' | 'light' | undefined {
  if (search !== undefined) {
    return parseThemeOverride(search);
  }
  return (
    parseThemeOverride(readWindowSearch()) ??
    parseThemeOverride(readParentWindowSearch())
  );
}

/**
 * Returns whether an explicit URL query parameter or stored preference selects
 * light or dark mode.
 */
export function hasExplicitDarkThemePreference(
  search?: string,
  storage?: Pick<Storage, 'getItem'> | null,
): boolean {
  return getExplicitDarkThemePreference(search, storage) !== undefined;
}

/**
 * Returns whether dark theme is preferred for the current session.
 *
 * Precedence:
 * - Last explicit `?theme=dark|light` URL query parameter (with safe parent
 *   window fallback when `search` is omitted).
 * - Stored `'true'` / `'false'` value in `localStorage` under
 *   `xprof_dark_mode`.
 * - Default `false` (light mode).
 */
export function isDarkThemePreferred(
  search?: string,
  storage?: Pick<Storage, 'getItem'> | null,
): boolean {
  return getExplicitDarkThemePreference(search, storage) ?? false;
}

/** Result returned by `initializeDarkThemeFromPreference`. */
export interface DarkThemeInitResult {
  /** Effective dark mode state after resolving preference or host scope. */
  readonly isDark: boolean;
  /**
   * Whether an explicit URL or `localStorage` preference applied the theme
   * (false when dark mode was inherited from a host-owned root class or
   * attribute).
   */
  readonly appliedByPreference: boolean;
}

/**
 * Extracts the `?query` string from a URL, ignoring any `#fragment`.
 */
export function extractUrlSearch(url: string): string {
  if (!url) {
    return '';
  }
  try {
    return new URL(url, 'http://localhost').search;
  } catch {
    return '';
  }
}

/**
 * Applies or clears the root dark theme class and `data-theme="dark"`
 * attribute on `root` (defaulting to `document.documentElement`).
 *
 * When clearing dark mode, also removes host-applied dark markers (the `dark`
 * class on `root`, and the class and attribute on `document.body` when `root`
 * is omitted) so users are not left stuck in dark mode after toggling to light
 * mode.
 */
export function applyDarkTheme(
  isDark: boolean,
  root?: HTMLElement | null,
): void {
  const target = resolveRootElement(root);
  if (!target) {
    return;
  }
  target.classList.toggle(DARK_THEME_CLASS, isDark);
  if (isDark) {
    target.setAttribute(DARK_THEME_ATTRIBUTE, DARK_THEME_ATTRIBUTE_VALUE);
    return;
  }
  target.classList.remove('dark');
  target.removeAttribute(DARK_THEME_ATTRIBUTE);
  if (root === undefined && document.body) {
    document.body.classList.remove(DARK_THEME_CLASS);
    document.body.removeAttribute(DARK_THEME_ATTRIBUTE);
  }
}

/**
 * Persists the dark theme preference to `localStorage` and applies it to the
 * root element immediately.
 */
export function setDarkThemePreference(
  isDark: boolean,
  storage?: Pick<Storage, 'setItem'> | null,
  root?: HTMLElement | null,
): void {
  writeStoredPreference(isDark, storage);
  applyDarkTheme(isDark, root);
}

/**
 * Removes any `theme` query parameter from `window.sessionStorage` under
 * `SESSION_STORAGE_SEARCH_PARAMS_KEY` so a manual toggle does not revert on
 * subsequent data loads.
 *
 * Updates `sessionStorage` directly rather than going through `DataServiceV2`
 * so every toolbar that hosts the toggle can call this stateless helper from
 * `common/utils` without depending on Angular services.
 */
function clearDarkThemeFromSessionStorage(): void {
  if (typeof window === 'undefined') {
    return;
  }
  try {
    const storedSearch = window.sessionStorage?.getItem(
      SESSION_STORAGE_SEARCH_PARAMS_KEY,
    );
    if (!storedSearch) {
      return;
    }
    const storedParams = new URLSearchParams(storedSearch);
    if (!storedParams.has(DARK_THEME_QUERY_PARAM)) {
      return;
    }
    storedParams.delete(DARK_THEME_QUERY_PARAM);
    const nextStored = storedParams.toString();
    if (nextStored) {
      window.sessionStorage.setItem(
        SESSION_STORAGE_SEARCH_PARAMS_KEY,
        nextStored,
      );
    } else {
      window.sessionStorage.removeItem(SESSION_STORAGE_SEARCH_PARAMS_KEY);
    }
  } catch {
    // Ignore storage access errors in restricted contexts.
  }
}

/**
 * Removes any `theme` query parameter from `window.location` (via
 * `history.replaceState`, so no Angular `Router` navigation runs) and from
 * `sessionStorage` so a manual toggle does not revert on reload.
 */
export function clearDarkThemeQueryParamFromUrl(): void {
  if (typeof window === 'undefined') {
    return;
  }
  try {
    if (window.location && window.history) {
      const params = new URLSearchParams(window.location.search);
      if (params.has(DARK_THEME_QUERY_PARAM)) {
        params.delete(DARK_THEME_QUERY_PARAM);
        const query = params.toString();
        const nextUrl =
          window.location.pathname +
          (query ? `?${query}` : '') +
          window.location.hash;
        window.history.replaceState(window.history.state, '', nextUrl);
      }
    }
  } catch {
    // Ignore history security errors in restricted contexts.
  }
  clearDarkThemeFromSessionStorage();
}

/**
 * Initializes the root dark theme from URL or stored preferences, returning
 * both the effective dark mode state and whether an explicit preference applied
 * it. Preserves any host-applied dark scope when no explicit preference is set.
 *
 * Call this only when Material 3 styling is active; legacy sessions have no
 * dark theme.
 */
export function initializeDarkThemeFromPreference(
  search?: string,
  storage?: Pick<Storage, 'getItem'> | null,
  root?: HTMLElement | null,
): DarkThemeInitResult {
  const explicitPreference = getExplicitDarkThemePreference(search, storage);
  if (explicitPreference !== undefined) {
    applyDarkTheme(explicitPreference, root);
    return {isDark: explicitPreference, appliedByPreference: true};
  }

  return {isDark: isRootDark(root), appliedByPreference: false};
}

function getExplicitDarkThemePreference(
  search?: string,
  storage?: Pick<Storage, 'getItem'> | null,
): boolean | undefined {
  const queryOverride = getDarkThemeQueryParamOverride(search);
  if (queryOverride !== undefined) {
    return queryOverride === 'dark';
  }

  const stored = readStoredFlag(DARK_THEME_STORAGE_KEY, storage);
  if (stored === 'true') {
    return true;
  }
  if (stored === 'false') {
    return false;
  }
  return undefined;
}

/**
 * Returns whether `root` carries a dark scope honored by the shared
 * stylesheets, also checking `document.body` when `root` is omitted.
 */
function isRootDark(root?: HTMLElement | null): boolean {
  const target = resolveRootElement(root);
  if (!target) {
    return false;
  }
  return (
    hasDarkThemeMarker(target) ||
    target.classList.contains('dark') ||
    (root === undefined &&
      Boolean(document.body) &&
      hasDarkThemeMarker(document.body))
  );
}

function hasDarkThemeMarker(element: HTMLElement): boolean {
  return (
    element.classList.contains(DARK_THEME_CLASS) ||
    element.getAttribute(DARK_THEME_ATTRIBUTE) === DARK_THEME_ATTRIBUTE_VALUE
  );
}

function parseThemeOverride(rawSearch: string): 'dark' | 'light' | undefined {
  if (!rawSearch) {
    return undefined;
  }
  let override: 'dark' | 'light' | undefined = undefined;
  const params = new URLSearchParams(rawSearch);
  for (const value of params.getAll(DARK_THEME_QUERY_PARAM)) {
    const normalized = value.trim().toLowerCase();
    if (normalized === 'dark' || normalized === 'light') {
      override = normalized;
    }
  }
  return override;
}

function resolveRootElement(root?: HTMLElement | null): HTMLElement | null {
  if (root !== undefined) {
    return root;
  }
  return typeof document !== 'undefined' ? document.documentElement : null;
}

function writeStoredPreference(
  isDark: boolean,
  storage?: Pick<Storage, 'setItem'> | null,
): void {
  if (storage === null) {
    return;
  }
  try {
    (storage ?? window.localStorage).setItem(
      DARK_THEME_STORAGE_KEY,
      isDark ? 'true' : 'false',
    );
  } catch {
    // Ignore storage quota or security errors in restricted contexts.
  }
}
