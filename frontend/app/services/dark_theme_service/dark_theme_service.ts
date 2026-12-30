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

import {Injectable, OnDestroy, signal} from '@angular/core';
import {
  applyDarkTheme,
  clearDarkThemeQueryParamFromUrl,
  getDarkThemeQueryParamOverride,
  initializeDarkThemeFromPreference,
  setDarkThemePreference,
} from 'org_xprof/frontend/app/common/utils/dark_theme_preference';

/**
 * Holds the dark theme state shared by every toolbar that hosts the toggle.
 *
 * Callers pass the shell's own Material 3 state, because dark theme only
 * applies on top of Material 3 styling and the shell already resolved it.
 */
@Injectable({providedIn: 'root'})
export class DarkThemeService implements OnDestroy {
  private readonly darkTheme = signal(false);

  /** Whether the toggle should show the page as dark. */
  readonly isDarkTheme = this.darkTheme.asReadonly();

  /** Whether this service, rather than the host page, turned dark mode on. */
  private appliedDarkTheme = false;
  private startupOverrideRead = false;
  private queryOverride: 'dark' | 'light' | undefined;
  private manualOverride: boolean | undefined;
  /** `?theme=` value of the last settled navigation. */
  private navigationOverride: 'dark' | 'light' | undefined;

  /**
   * Applies the startup theme. Safe to call again when the shell remounts: the
   * startup `?theme=` override is read once and never undoes a later toggle.
   */
  initialize(gm3Enabled: boolean): void {
    if (gm3Enabled && !this.startupOverrideRead) {
      this.startupOverrideRead = true;
      this.queryOverride ??= getDarkThemeQueryParamOverride();
    }
    this.applyTheme(gm3Enabled);
  }

  /** Re-applies the theme once the router settles on a URL with `search`. */
  syncOnNavigation(search: string, gm3Enabled: boolean): void {
    const navOverride = getDarkThemeQueryParamOverride(search);
    if (
      this.manualOverride !== undefined &&
      navOverride !== undefined &&
      navOverride === this.navigationOverride
    ) {
      // `toggle` does not tell the router that it dropped `?theme=`, so links
      // built from the active route can bring the old value back.
      clearDarkThemeQueryParamFromUrl();
    } else if (navOverride !== undefined) {
      this.queryOverride = navOverride;
      this.manualOverride = undefined;
    }
    this.navigationOverride = navOverride;
    this.applyTheme(gm3Enabled);
  }

  /** Flips the theme, saves the choice, and drops any `?theme=` override. */
  toggle(): void {
    const nextDark = !this.darkTheme();
    this.manualOverride = nextDark;
    this.queryOverride = undefined;
    setDarkThemePreference(nextDark);
    this.setDarkTheme(nextDark);
    // Only rewrite the address bar. A router navigation would make tools that
    // listen to query params fetch their data again, and would drop params that
    // were written straight to `window.history`.
    clearDarkThemeQueryParamFromUrl();
  }

  ngOnDestroy(): void {
    this.clearAppliedTheme();
  }

  private applyTheme(gm3Enabled: boolean): void {
    if (!gm3Enabled) {
      this.clearAppliedTheme();
      return;
    }
    // Precedence: manual toggle > explicit `?theme=` override (navigation or
    // startup) > stored preference or host-applied dark scope. The first two
    // are kept in memory so they survive navigations that omit `theme`, and
    // blocked `localStorage`.
    if (this.manualOverride !== undefined) {
      this.setDarkTheme(this.manualOverride);
    } else if (this.queryOverride !== undefined) {
      this.setDarkTheme(this.queryOverride === 'dark');
    } else {
      const {isDark, appliedByPreference} = initializeDarkThemeFromPreference();
      this.darkTheme.set(isDark);
      // A dark scope set by the host page is not ours to clear later.
      this.appliedDarkTheme =
        isDark && (this.appliedDarkTheme || appliedByPreference);
    }
  }

  private setDarkTheme(isDark: boolean): void {
    applyDarkTheme(isDark);
    this.darkTheme.set(isDark);
    this.appliedDarkTheme = isDark;
  }

  private clearAppliedTheme(): void {
    if (this.appliedDarkTheme) {
      this.setDarkTheme(false);
    }
  }
}
