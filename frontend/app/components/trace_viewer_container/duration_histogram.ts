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
  ChangeDetectionStrategy,
  Component,
  computed,
  input,
} from '@angular/core';

import {formatTimeUs} from './time_utils';

/**
 * Duration statistics of a group of selected events that share a name. They
 * come from the JSON selection payload that the WebAssembly trace viewer emits.
 */
export declare interface DurationHistogramMetric {
  name?: string;
  occurrences?: number;
  avgWallDuration?: unknown;
  minDurationUs?: number;
  maxDurationUs?: number;
  stdDurationUs?: number;
  p50DurationUs?: number;
  p90DurationUs?: number;
  /**
   * Number of events in each of the equal-width duration bins that span
   * `minDurationUs` to `maxDurationUs`.
   */
  histogramBins?: readonly number[];
}

/** A labeled duration in the statistics summary. */
interface DurationStat {
  label: string;
  value: string;
}

/** A histogram bar in SVG user units. Each bin is one unit wide. */
interface HistogramBar {
  x: number;
  y: number;
  height: number;
  /** Duration range and number of events of the bin. */
  label: string;
}

/** The histogram of a group whose durations differ. */
interface HistogramChart {
  viewBox: string;
  summary: string;
  bars: readonly HistogramBar[];
  /** Durations at the start, middle and end of the horizontal axis. */
  ticks: readonly string[];
}

/** Height of the chart in SVG user units. */
const CHART_HEIGHT = 100;

/** Shortest bar of a bin that has events, so that outliers stay visible. */
const MIN_BAR_HEIGHT = 4;

/** Share of a bin that is left empty between two bars. */
const BAR_GAP = 0.1;

function isFiniteDuration(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function formatDuration(valueUs: number): string {
  return formatTimeUs(valueUs, 3);
}

/**
 * Creates a formatter for histogram bin edges and axis ticks in a single unit
 * with enough decimal places that neighbouring bins remain distinguishable.
 */
function createChartDurationFormatter(
  minUs: number,
  maxUs: number,
  binWidthUs: number,
): (valueUs: number) => string {
  const maxAbsUs = Math.max(Math.abs(minUs), Math.abs(maxUs));
  let unit: 's' | 'ms' | 'us' | 'ns' = 'ns';
  let divisor = 1e-3;
  if (maxAbsUs >= 1e6) {
    unit = 's';
    divisor = 1e6;
  } else if (maxAbsUs >= 1e3) {
    unit = 'ms';
    divisor = 1e3;
  } else if (maxAbsUs >= 1) {
    unit = 'us';
    divisor = 1;
  }
  const stepInUnit = binWidthUs / divisor;
  const minFractionDigits = 3;
  const maxFractionDigits = 12;
  const fractionDigits =
    stepInUnit > 0
      ? Math.min(
          maxFractionDigits,
          Math.max(minFractionDigits, Math.ceil(-Math.log10(stepInUnit))),
        )
      : minFractionDigits;
  return (valueUs: number) => {
    let formatted = (valueUs / divisor).toFixed(fractionDigits);
    if (formatted.includes('.')) {
      formatted = formatted.replace(/\.?0+$/, '');
    }
    if (formatted === '-0') {
      formatted = '0';
    }
    return `${formatted} ${unit}`;
  };
}

/** Describes a bin by its duration range and its number of events. */
function formatBin(
  startUs: number,
  endUs: number,
  count: number,
  formatChartDuration: (valueUs: number) => string,
): string {
  const events = count === 1 ? '1 event' : `${count} events`;
  return `${formatChartDuration(startUs)} – ${formatChartDuration(endUs)}: ${events}`;
}

function buildStats(metric?: DurationHistogramMetric | null): DurationStat[] {
  const durations: Array<[label: string, valueUs: unknown]> = [
    ['Min', metric?.minDurationUs],
    ['Max', metric?.maxDurationUs],
    ['Avg', metric?.avgWallDuration],
    ['Std', metric?.stdDurationUs],
    ['P50', metric?.p50DurationUs],
    ['P90', metric?.p90DurationUs],
  ];
  const stats: DurationStat[] = [];
  for (const [label, valueUs] of durations) {
    if (isFiniteDuration(valueUs)) {
      stats.push({label, value: formatDuration(valueUs)});
    }
  }
  return stats;
}

function buildChart(
  metric?: DurationHistogramMetric | null,
): HistogramChart | undefined {
  const bins = metric?.histogramBins ?? [];
  const minUs = metric?.minDurationUs;
  const maxUs = metric?.maxDurationUs;
  if (
    !isFiniteDuration(minUs) ||
    !isFiniteDuration(maxUs) ||
    !(maxUs > minUs) ||
    bins.length === 0
  ) {
    return undefined;
  }
  let peak = 0;
  for (const count of bins) {
    if (!isFiniteDuration(count) || count < 0) {
      return undefined;
    }
    if (count > peak) {
      peak = count;
    }
  }
  const binWidthUs = (maxUs - minUs) / bins.length;
  if (!(peak > 0) || !Number.isFinite(binWidthUs) || !(binWidthUs > 0)) {
    return undefined;
  }
  const formatChartDuration = createChartDurationFormatter(
    minUs,
    maxUs,
    binWidthUs,
  );
  const bars = bins.map((count, index) => {
    const height =
      count > 0 ? Math.max((count / peak) * CHART_HEIGHT, MIN_BAR_HEIGHT) : 0;
    const startUs = minUs + index * binWidthUs;
    const endUs =
      index === bins.length - 1 ? maxUs : minUs + (index + 1) * binWidthUs;
    return {
      x: index + BAR_GAP / 2,
      y: CHART_HEIGHT - height,
      height,
      label: formatBin(startUs, endUs, count, formatChartDuration),
    };
  });
  return {
    viewBox: `0 0 ${bins.length} ${CHART_HEIGHT}`,
    summary: `Duration distribution of ${metric?.name ?? 'events'}`,
    bars,
    ticks: [minUs, minUs + (maxUs - minUs) / 2, maxUs].map(formatChartDuration),
  };
}

/**
 * Summarizes how the durations of a group of selected events are distributed:
 * a row of statistics and, when the durations differ, a histogram.
 */
@Component({
  standalone: true,
  selector: 'duration-histogram',
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './duration_histogram.ng.html',
  styleUrls: ['./duration_histogram.scss'],
})
export class DurationHistogram {
  /** The group of events to summarize. */
  readonly metric = input<DurationHistogramMetric | null>();

  protected readonly barWidth = 1 - BAR_GAP;
  protected readonly stats = computed(() => buildStats(this.metric()));
  protected readonly chart = computed(() => buildChart(this.metric()));
}
