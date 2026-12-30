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

/**
 * Accessible Material 3 dark-mode qualitative palette for Google Charts series
 * (scatter plots, pie charts, bar/column charts). Every swatch achieves >= 6.5:1
 * WCAG contrast against `#141218` (`--mat-sys-surface`), `#191c20`
 * (`--mat-sys-surface-container-low`), and `#1e2024`
 * (`--mat-sys-surface-container`), as well as dark slice labels (`#141218`).
 */
export const DARK_CHART_SERIES_PALETTE: readonly string[] = [
  '#8ab4f8',
  '#f28b82',
  '#fdd663',
  '#81c995',
  '#c58af9',
  '#78d9ec',
  '#fcad70',
  '#ff8bcb',
  '#a8dab5',
  '#aecbfa',
  '#f6aea9',
  '#fde293',
  '#d7aefb',
  '#a1e4f2',
  '#fdc69c',
  '#fba9d6',
];

const DEFAULT_DARK_SURFACE_COLOR = '#141218';

/** Returns a fresh mutable copy of the M3 dark-mode chart series palette. */
export function getDarkChartSeriesColors(): string[] {
  return [...DARK_CHART_SERIES_PALETTE];
}

/** Returns the M3 dark-mode series color for `index`, wrapping cyclically. */
export function getDarkChartSeriesColor(index: number): string {
  if (!Number.isFinite(index)) {
    return DARK_CHART_SERIES_PALETTE[0];
  }
  const len = DARK_CHART_SERIES_PALETTE.length;
  const normalized = ((Math.trunc(index) % len) + len) % len;
  return DARK_CHART_SERIES_PALETTE[normalized];
}

/**
 * Returns dark-mode pie chart palette, slice border, and high-contrast dark
 * slice text options using `surfaceColor` (resolved from `--mat-sys-surface`).
 */
export function getDarkPieSliceOptions(
  surfaceColor?: string,
): Pick<
  google.visualization.PieChartOptions,
  'colors' | 'pieSliceBorderColor' | 'pieSliceTextStyle'
> {
  const resolvedSurface = surfaceColor?.trim() || DEFAULT_DARK_SURFACE_COLOR;
  return {
    colors: getDarkChartSeriesColors(),
    pieSliceBorderColor: resolvedSurface,
    pieSliceTextStyle: {color: resolvedSurface},
  };
}
