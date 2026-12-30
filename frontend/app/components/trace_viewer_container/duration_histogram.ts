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
}

/** A labeled duration in the statistics summary. */
interface DurationStat {
  label: string;
  value: string;
}

function formatDuration(valueUs: number): string {
  return formatTimeUs(valueUs, 3);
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
    if (typeof valueUs === 'number' && Number.isFinite(valueUs)) {
      stats.push({label, value: formatDuration(valueUs)});
    }
  }
  return stats;
}

/**
 * Summarizes the durations of a group of selected events that share a name in
 * a row of statistics.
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

  protected readonly stats = computed(() => buildStats(this.metric()));
}
