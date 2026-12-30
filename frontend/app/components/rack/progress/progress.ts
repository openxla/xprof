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
  booleanAttribute,
  ChangeDetectionStrategy,
  Component,
  computed,
  input,
  numberAttribute,
} from '@angular/core';

/** Visual state and semantic color variant for progress indicators. */
export type ProgressVariant = 'primary' | 'success' | 'warning' | 'error';

/** Spacing and height density for progress indicators and metric bars. */
export type ProgressDensity = 'comfortable' | 'compact' | 'micro';

/** Layout arrangement for metric bars: inline (single-row) or stacked (vertical). */
export type MetricBarLayout = 'inline' | 'stacked';

function optionalNumberAttribute(value: unknown): number | undefined {
  if (value === undefined || value === null || value === '') {
    return undefined;
  }
  return numberAttribute(value);
}

function computePercentage(value: number, max: number): number {
  if (!Number.isFinite(value) || !Number.isFinite(max) || max <= 0) {
    return 0;
  }
  return Math.min(100, Math.max(0, (value / max) * 100));
}

/**
 * Linear progress bar component.
 */
@Component({
  selector: 'rack-progress-bar',
  standalone: true,
  imports: [],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./progress.scss'],
  host: {
    '[attr.variant]': 'variant()',
    '[attr.density]': 'density()',
    '[attr.indeterminate]': 'indeterminate() ? "" : null',
    '[attr.aria-label]': 'null',
  },
  template: `
    <div
      class="progress-track"
      part="track"
      role="progressbar"
      [attr.aria-label]="ariaLabel() || null"
      [attr.aria-valuenow]="indeterminate() ? null : safeValue()"
      aria-valuemin="0"
      [attr.aria-valuemax]="max()">
      <div
        class="progress-indicator"
        part="indicator"
        [style.width.%]="indeterminate() ? null : percentage()">
      </div>
    </div>
  `,
})
export class RackProgressBar {
  readonly value = input<number>(0);
  readonly max = input<number>(100);
  readonly indeterminate = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly variant = input<ProgressVariant>('primary');
  readonly density = input<ProgressDensity>('compact');
  readonly ariaLabel = input<string | null>(null, {alias: 'aria-label'});

  readonly safeValue = computed(() => {
    const val = this.value();
    return Number.isFinite(val) ? val : 0;
  });

  readonly percentage = computed(() =>
    computePercentage(this.value(), this.max()),
  );
}

/**
 * Circular spinner / loading indicator component.
 */
@Component({
  selector: 'rack-spinner',
  standalone: true,
  imports: [],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./progress.scss'],
  host: {
    '[attr.variant]': 'variant()',
    '[attr.aria-label]': 'null',
  },
  template: `
    <div
      class="spinner-container"
      part="spinner"
      [style.--rack-spinner-size.px]="size()"
      role="progressbar"
      [attr.aria-label]="ariaLabel() || 'Loading'">
      <svg class="spinner-svg" viewBox="25 25 50 50">
        <circle
          class="spinner-track"
          cx="50"
          cy="50"
          r="20"
          fill="none"
          stroke-width="4">
        </circle>
        <circle
          class="spinner-circle"
          cx="50"
          cy="50"
          r="20"
          fill="none"
          stroke-width="4">
        </circle>
      </svg>
    </div>
  `,
})
export class RackSpinner {
  readonly size = input<number>(20);
  readonly variant = input<ProgressVariant>('primary');
  readonly ariaLabel = input<string | null>(null, {alias: 'aria-label'});
}

/**
 * High-density telemetry metric bar for table cells, navigation rails, and utilization cards.
 * Supports both inline (`[track] [72%]`) and stacked (`MXU 72%` over a micro bar) layouts,
 * and either custom semantic unit colors (`[color]`) or automatic threshold coloring.
 */
@Component({
  selector: 'rack-metric-bar',
  standalone: true,
  imports: [],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./progress.scss'],
  host: {
    '[attr.density]': 'density()',
    '[attr.layout]': 'layout()',
    '[attr.aria-label]': 'null',
    '[style.--rack-metric-bar-fill]': 'color() || null',
  },
  template: `
    <div class="metric-bar-container" part="container">
      @if (layout() === 'stacked' && (label() || effectiveShowText())) {
        <div class="metric-bar-header" part="header">
          @if (label()) {
            <span class="metric-bar-label" part="label">{{ label() }}</span>
          }
          @if (effectiveShowText()) {
            <span class="metric-bar-value" part="text">
              {{ displayValue() }}{{ unit() }}
            </span>
          }
        </div>
      }
      <div
        class="metric-bar-track"
        part="track"
        role="meter"
        [attr.aria-valuenow]="safeValue()"
        aria-valuemin="0"
        [attr.aria-valuemax]="max()"
        [attr.aria-label]="ariaLabel() || label() || null">
        <div
          class="metric-bar-fill {{ statusClass() }}"
          [class.custom-color]="!!color()"
          part="fill"
          [style.width.%]="percentage()">
        </div>
      </div>
      @if (layout() !== 'stacked' && effectiveShowText()) {
        <span class="metric-bar-value" part="text">
          {{ displayValue() }}{{ unit() }}
        </span>
      }
    </div>
  `,
})
export class RackMetricBar {
  readonly value = input<number>(0);
  readonly max = input<number>(100);
  readonly unit = input<string>('%');
  readonly label = input<string>('');
  readonly ariaLabel = input<string | null>(null, {alias: 'aria-label'});
  readonly color = input<string | undefined>(undefined);
  readonly layout = input<MetricBarLayout>('inline');
  readonly density = input<ProgressDensity>('compact');
  readonly showText = input<boolean, unknown>(true, {
    transform: booleanAttribute,
  });
  readonly showTextKebab = input<boolean, unknown>(true, {
    alias: 'show-text',
    transform: booleanAttribute,
  });
  readonly effectiveShowText = computed(
    () => this.showText() && this.showTextKebab(),
  );

  readonly thresholdWarning = input<number>(80);
  readonly thresholdWarningKebab = input<number | undefined, unknown>(
    undefined,
    {
      alias: 'threshold-warning',
      transform: optionalNumberAttribute,
    },
  );
  readonly effectiveThresholdWarning = computed(
    () => this.thresholdWarningKebab() ?? this.thresholdWarning(),
  );

  readonly thresholdError = input<number>(95);
  readonly thresholdErrorKebab = input<number | undefined, unknown>(undefined, {
    alias: 'threshold-error',
    transform: optionalNumberAttribute,
  });
  readonly effectiveThresholdError = computed(
    () => this.thresholdErrorKebab() ?? this.thresholdError(),
  );

  readonly safeValue = computed(() => {
    const val = this.value();
    return Number.isFinite(val) ? val : 0;
  });

  readonly percentage = computed(() =>
    computePercentage(this.value(), this.max()),
  );

  readonly statusClass = computed(() => {
    const pct = this.percentage();
    if (pct >= this.effectiveThresholdError()) {
      return 'error';
    }
    if (pct >= this.effectiveThresholdWarning()) {
      return 'warning';
    }
    return 'normal';
  });

  readonly displayValue = computed(() => {
    const val = this.safeValue();
    return val % 1 === 0 ? `${val}` : val.toFixed(1);
  });
}
