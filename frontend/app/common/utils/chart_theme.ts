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

import {
  type ChartOptions,
  ChartType,
} from 'org_xprof/frontend/app/common/interfaces/chart';

type Axis = google.visualization.ChartAxis;

/** Scroll arrow colors of multi-page legends, which the gviz typings omit. */
declare interface ChartLegendScrollArrows {
  activeColor?: string;
  inactiveColor?: string;
}

/** Pager options of multi-page legends, which the gviz typings leave out. */
declare interface PagedChartLegend extends google.visualization.ChartLegend {
  pagingTextStyle?: google.visualization.ChartTextStyle;
  scrollArrows?: ChartLegendScrollArrows;
}

/** Subset of Google Charts options overridden by dark theme tokens. */
export type DarkChartThemeOptions = Pick<
  google.visualization.BarChartOptions,
  | 'backgroundColor'
  | 'titleTextStyle'
  | 'hAxis'
  | 'vAxis'
  | 'hAxes'
  | 'vAxes'
> & {legend?: PagedChartLegend};

interface IndexedAxes {
  [key: string]: Axis;
}

/** Returns whether a root dark theme selector is active for `element`. */
export function isDarkThemeActive(element?: Element | null): boolean {
  if (typeof document === 'undefined') return false;
  const isDark = (el: Element | null, shortClass: boolean) =>
    el != null &&
    (el.classList.contains('dark-theme') ||
      (shortClass && el.classList.contains('dark')) ||
      el.getAttribute('data-theme') === 'dark');
  return (
    isDark(document.documentElement, true) ||
    isDark(document.body, false) ||
    Boolean(element?.closest("[data-theme='dark']"))
  );
}

/**
 * Returns resolved dark-mode Google Charts options from active `--mat-sys-*`
 * tokens, or `{}` when Light mode is active.
 */
export function getDarkChartThemeOptions(
  element?: Element | null,
): DarkChartThemeOptions {
  if (!isDarkThemeActive(element) || typeof getComputedStyle !== 'function') {
    return {};
  }
  const s = getComputedStyle(
    element ?? document.body ?? document.documentElement,
  );
  const fg = s.getPropertyValue('--mat-sys-on-surface').trim();
  const muted = s.getPropertyValue('--mat-sys-on-surface-variant').trim() || fg;
  const grid = s.getPropertyValue('--mat-sys-outline-variant').trim();
  const minorGrid =
    s.getPropertyValue('--mat-sys-surface-container-high').trim() ||
    'transparent';
  const buildAxis = (): Axis => {
    const axis: Axis = {};
    if (muted) axis.textStyle = {color: muted};
    if (fg) axis.titleTextStyle = {color: fg};
    if (grid) {
      axis.gridlines = {color: grid};
      axis.minorGridlines = {color: minorGrid};
      axis.baselineColor = grid;
    }
    return axis;
  };
  const theme: DarkChartThemeOptions = {backgroundColor: 'transparent'};
  if (fg) {
    theme.titleTextStyle = {color: fg};
    theme.legend = {
      textStyle: {color: fg},
      pagingTextStyle: {color: fg},
      scrollArrows: {activeColor: fg, inactiveColor: grid || muted},
    };
  }
  if (muted || fg || grid) {
    theme.hAxis = buildAxis();
    theme.vAxis = buildAxis();
  }
  return theme;
}

/**
 * Merges dark-mode theme colors into `options` without mutating caller objects.
 * Returns `options` unchanged in Light mode or for table charts.
 */
export function applyChartThemeOptions<T extends ChartOptions>(
  options: T,
  element?: Element | null,
  chartType?: ChartType,
): T;
export function applyChartThemeOptions<T extends ChartOptions>(
  options: T | undefined,
  element?: Element | null,
  chartType?: ChartType,
): T | undefined;
export function applyChartThemeOptions(
  options: ChartOptions | undefined,
  element?: Element | null,
  chartType?: ChartType,
): ChartOptions | undefined {
  if (chartType === ChartType.TABLE || !isDarkThemeActive(element)) {
    return options;
  }
  const theme = getDarkChartThemeOptions(element);
  const out: DarkChartThemeOptions = {backgroundColor: theme.backgroundColor};
  if (theme.titleTextStyle) {
    const title =
      options && 'titleTextStyle' in options
        ? options.titleTextStyle
        : undefined;
    out.titleTextStyle = {...title, ...theme.titleTextStyle};
  }
  if (theme.legend) {
    const leg = options && 'legend' in options ? options.legend : undefined;
    if (leg !== 'none') {
      const pagedLeg: PagedChartLegend | undefined = leg;
      out.legend = {
        ...pagedLeg,
        ...theme.legend,
        textStyle: {...pagedLeg?.textStyle, ...theme.legend.textStyle},
        pagingTextStyle: {
          ...pagedLeg?.pagingTextStyle,
          ...theme.legend.pagingTextStyle,
        },
        scrollArrows: {
          ...pagedLeg?.scrollArrows,
          ...theme.legend.scrollArrows,
        },
      };
    }
  }
  if (chartType !== ChartType.PIE_CHART && theme.hAxis) {
    const hAxis = options && 'hAxis' in options ? options.hAxis : undefined;
    out.hAxis = mergeAxis(hAxis, theme.hAxis);
    const vAxis = options && 'vAxis' in options ? options.vAxis : undefined;
    out.vAxis = mergeAxis(vAxis, theme.vAxis ?? theme.hAxis);
    const hAxes =
      options && 'hAxes' in options
        ? mergeAxes(
            options.hAxes,
            theme.hAxis,
            hAxis,
            hasVisibleMinorGridlines(out.hAxis),
          )
        : undefined;
    const vAxes =
      options && 'vAxes' in options
        ? mergeAxes(
            options.vAxes,
            theme.vAxis ?? theme.hAxis,
            vAxis,
            hasVisibleMinorGridlines(out.vAxis),
          )
        : undefined;
    if (hAxes) {
      out.hAxes = hAxes;
    }
    if (vAxes) {
      out.vAxes = vAxes;
    }
  }
  return options ? {...options, ...out} : out;
}

/**
 * Observes root dark-theme class and `data-theme` attribute changes and invokes
 * `onThemeChange` whenever active dark-mode state flips.
 */
export function observeDarkThemeChanges(
  onThemeChange: () => void,
  element?: Element | null,
): () => void {
  if (
    typeof MutationObserver === 'undefined' ||
    typeof document === 'undefined'
  ) {
    return () => {};
  }
  let wasDark = isDarkThemeActive(element);
  const observer = new MutationObserver(() => {
    const isDark = isDarkThemeActive(element);
    if (isDark !== wasDark) {
      wasDark = isDark;
      onThemeChange();
    }
  });
  const rootCfg = {attributes: true, attributeFilter: ['class', 'data-theme']};
  observer.observe(document.documentElement, rootCfg);
  if (document.body) {
    observer.observe(document.body, rootCfg);
  }
  const scopedCfg = {attributes: true, attributeFilter: ['data-theme']};
  let cur: Element | null = element ?? null;
  while (cur && cur !== document.body && cur !== document.documentElement) {
    observer.observe(cur, scopedCfg);
    cur = cur.parentElement;
  }
  return () => {
    observer.disconnect();
  };
}

function isHiddenLineColor(color: string | undefined): boolean {
  if (!color) {
    return false;
  }
  const normalized = color.trim().toLowerCase();
  return normalized === 'transparent' || normalized === 'none';
}

function hasVisibleMinorGridlines(axis: Axis | undefined): boolean {
  const color = axis?.minorGridlines?.color;
  return Boolean(color) && !isHiddenLineColor(color);
}

function mergeAxis(
  axis: Axis | undefined,
  theme: Axis,
  baseAxis?: Axis,
  baseHasVisibleMinorGrid = false,
): Axis {
  const res: Axis = {...axis};
  const effectiveBaseline = axis?.baselineColor ?? baseAxis?.baselineColor;
  const effectiveGridColor = axis?.gridlines?.color ?? baseAxis?.gridlines?.color;
  const effectiveMinorColor =
    axis?.minorGridlines?.color ?? baseAxis?.minorGridlines?.color;
  if (theme.baselineColor && !isHiddenLineColor(effectiveBaseline)) {
    res.baselineColor = theme.baselineColor;
  }
  if (theme.textStyle) res.textStyle = {...axis?.textStyle, ...theme.textStyle};
  if (theme.titleTextStyle) {
    res.titleTextStyle = {...axis?.titleTextStyle, ...theme.titleTextStyle};
  }
  if (theme.gridlines && !isHiddenLineColor(effectiveGridColor)) {
    res.gridlines = {...axis?.gridlines, ...theme.gridlines};
  }
  if (theme.minorGridlines && !isHiddenLineColor(effectiveMinorColor)) {
    if (!effectiveMinorColor && isHiddenLineColor(effectiveGridColor)) {
      if (baseHasVisibleMinorGrid) {
        res.minorGridlines = {
          ...axis?.minorGridlines,
          color: effectiveGridColor,
        };
      }
    } else {
      res.minorGridlines = {...axis?.minorGridlines, ...theme.minorGridlines};
    }
  }
  return res;
}

function mergeAxes(
  axes: IndexedAxes | Axis[] | undefined,
  theme: Axis,
  baseAxis?: Axis,
  baseHasVisibleMinorGrid = false,
): IndexedAxes | Axis[] | undefined {
  if (!axes || typeof axes !== 'object') {
    return undefined;
  }
  if (Array.isArray(axes)) {
    return axes.map((axis) =>
      mergeAxis(axis, theme, baseAxis, baseHasVisibleMinorGrid),
    );
  }
  const res: IndexedAxes = {};
  for (const key of Object.keys(axes)) {
    res[key] = mergeAxis(axes[key], theme, baseAxis, baseHasVisibleMinorGrid);
  }
  return res;
}
