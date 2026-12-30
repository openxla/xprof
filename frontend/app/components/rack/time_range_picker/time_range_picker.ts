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

import {ConnectedPosition, OverlayModule} from '@angular/cdk/overlay';
import {NgTemplateOutlet} from '@angular/common';
import {
  afterNextRender,
  booleanAttribute,
  ChangeDetectionStrategy,
  Component,
  computed,
  effect,
  ElementRef,
  inject,
  Injector,
  input,
  model,
  output,
  signal,
  untracked,
  viewChild,
} from '@angular/core';
import {MatRippleModule} from '@angular/material/core';
import {MatIconModule} from '@angular/material/icon';
import {RackButton} from '../button';

/** Supported display timezone modes for `<rack-time-range-picker>`. */
export type RackTimezoneMode = 'browser' | 'America/Los_Angeles' | 'UTC';

/** Supported trigger density scales for `<rack-time-range-picker>`. */
export type RackTimeRangeDensity = 'comfortable' | 'compact';

/** Active docked sub-popover inside the time range picker card. */
export type RackSubPopoverType =
  | 'start-date'
  | 'end-date'
  | 'start-time'
  | 'end-time';

/** Quick range preset option rendered in the top section of the popover. */
export interface RackTimeRangePreset {
  value: string;
  label: string;
  durationHours?: number;
}

/** Experiment or telemetry run bounds defining the selectable timeframe. */
export interface RackExperimentTimeframe {
  id: string;
  label: string;
  /** Inclusive experiment start timestamp in epoch milliseconds. */
  startMs: number;
  /** Inclusive experiment end timestamp in epoch milliseconds. */
  endMs: number;
  /** Total duration of the experiment run in hours. */
  totalHours: number;
  /** Optional reference timezone label for metadata display. */
  baseTimezone?: string;
}

/** Committed selection payload emitted by `<rack-time-range-picker>`. */
export interface RackTimeRangeSelection {
  preset: string;
  startMs: number;
  endMs: number;
  timezone: RackTimezoneMode;
  formattedSummary: string;
  durationHours: number;
  durationMinutes: number;
}

/** Day cell model for the docked GM3 monthly calendar popover. */
export interface RackCalendarDayCell {
  dayNumber: number | null;
  dateStr: string;
  isSelected: boolean;
  isInRange: boolean;
  isDisabled: boolean;
}

/** Option cell model for the 4-column GM3 time picker sub-popover. */
export interface RackTimePickerOption {
  value: number;
  label: string;
  disabled: boolean;
}

/** Formatted date/time decomposition in a target timezone. */
export interface FormattedTzDateTime {
  dateStr: string;
  time24Str: string;
  time12Str: string;
  tzShort: string;
  year: number;
  month: number;
  day: number;
  hour24: number;
  minute: number;
  second: number;
}

/**
 * Sample telemetry experiment timeframes covering multi-day (> 12h) and
 * short (<= 12h) runs.
 */
export const SAMPLE_EXPERIMENT_TIMEFRAMES: readonly RackExperimentTimeframe[] =
  [
    {
      id: 'exp1',
      label: 'training-run-86h',
      startMs: Date.parse('2026-07-18T08:30:00-07:00'),
      endMs: Date.parse('2026-07-21T22:30:00-07:00'),
      totalHours: 86,
      baseTimezone: 'PDT',
    },
    {
      id: 'exp2',
      label: 'training-run-270h',
      startMs: Date.parse('2026-08-01T14:15:00-07:00'),
      endMs: Date.parse('2026-08-12T20:15:00-07:00'),
      totalHours: 270,
      baseTimezone: 'PDT',
    },
    {
      id: 'exp3',
      label: 'training-run-11h',
      startMs: Date.parse('2026-09-05T09:00:00-07:00'),
      endMs: Date.parse('2026-09-05T20:00:00-07:00'),
      totalHours: 11,
      baseTimezone: 'PDT',
    },
    {
      id: 'exp4',
      label: 'training-run-18.8h',
      startMs: Date.parse('2026-10-11T16:45:00-07:00'),
      endMs: Date.parse('2026-10-12T11:30:00-07:00'),
      totalHours: 18.8,
      baseTimezone: 'PDT',
    },
  ];

const WEEKDAY_HEADERS = ['S', 'M', 'T', 'W', 'T', 'F', 'S'];

const HOURS_12_ORDER = [12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const OVERLAY_POSITIONS: ConnectedPosition[] = [
  {
    originX: 'start',
    originY: 'bottom',
    overlayX: 'start',
    overlayY: 'top',
    offsetY: 6,
  },
  {
    originX: 'end',
    originY: 'bottom',
    overlayX: 'end',
    overlayY: 'top',
    offsetY: 6,
  },
  {
    originX: 'start',
    originY: 'top',
    overlayX: 'start',
    overlayY: 'bottom',
    offsetY: -6,
  },
  {
    originX: 'end',
    originY: 'top',
    overlayX: 'end',
    overlayY: 'bottom',
    offsetY: -6,
  },
];

/**
 * Builds the canonical telemetry quick-range preset list for a given experiment duration:
 * - When `totalHours > 12`: provides `Last 12 hours` (default) and `Full experiment run (<totalHours>h)`.
 * - When `totalHours <= 12`: hides `Last 12 hours` and provides `Full experiment run (<totalHours>h)` as the sole preset.
 */
export function buildDefaultQuickRangePresets(
  totalHours: number,
): RackTimeRangePreset[] {
  const presets: RackTimeRangePreset[] = [];
  if (totalHours > 12) {
    presets.push({
      value: '12h',
      label: 'Last 12 hours',
      durationHours: 12,
    });
  }
  presets.push({
    value: 'all',
    label: `Full experiment run (${totalHours}h)`,
    durationHours: totalHours,
  });
  return presets;
}

/**
 * Converts a 24-hour time string (`HH:MM:SS` or `HH:MM`) to a 12-hour string (`HH:MM:SS AM/PM`).
 */
export function formatTime24To12(time24Str: string): string {
  if (!time24Str) {
    return '12:00:00 AM';
  }
  const parts = time24Str.trim().split(':');
  let h = Number(parts[0] || '0');
  const m = (parts[1] || '00').padStart(2, '0');
  const s = (parts[2] || '00').padStart(2, '0');
  if (!Number.isFinite(h)) {
    h = 0;
  }
  const ampm = h >= 12 ? 'PM' : 'AM';
  h = h % 12;
  if (h === 0) {
    h = 12;
  }
  return `${String(h).padStart(2, '0')}:${m}:${s} ${ampm}`;
}

/**
 * Parses a 12-hour (`10:30:00 AM`) or 24-hour (`22:30:00`) time string into 24-hour components.
 * Returns `null` if the string is malformed or out of clock bounds.
 */
export function parseTime12To24(timeStr: string): {
  hour24: number;
  minute: number;
  second: number;
  formatted24: string;
} | null {
  if (!timeStr) {
    return null;
  }
  const trimmed = timeStr.trim();
  const match = trimmed.match(
    /^(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?(?:\s*([AaPp][Mm]))?$/,
  );
  if (!match) {
    return null;
  }

  let h = Number(match[1]);
  const m = Number(match[2]);
  const s = match[3] !== undefined ? Number(match[3]) : 0;
  const meridiem = match[4] ? match[4].toUpperCase() : null;

  if (m < 0 || m > 59 || s < 0 || s > 59) {
    return null;
  }

  if (meridiem) {
    if (h < 1 || h > 12) {
      return null;
    }
    if (meridiem === 'PM' && h < 12) {
      h += 12;
    }
    if (meridiem === 'AM' && h === 12) {
      h = 0;
    }
  } else {
    if (h < 0 || h > 23) {
      return null;
    }
  }

  const formatted24 = `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  return {hour24: h, minute: m, second: s, formatted24};
}

/**
 * Resolves the IANA timezone identifier for a `RackTimezoneMode`.
 */
function resolveIanaTimeZone(tzMode: RackTimezoneMode): string {
  if (tzMode === 'browser') {
    return (
      Intl.DateTimeFormat().resolvedOptions().timeZone || 'America/Los_Angeles'
    );
  }
  return tzMode;
}

/**
 * Formats an epoch millisecond timestamp in the specified `RackTimezoneMode`.
 * Note: `dateStr` and `time24Str` are used for exact input fields and boundary comparisons;
 * use `formatHumanReadableRange` and `formatHumanReadableDate` for end-user UI display.
 */
export function formatDateTimeInTimezone(
  ms: number,
  tzMode: RackTimezoneMode,
): FormattedTzDateTime {
  const safeMs = Number.isFinite(ms) ? ms : Date.now();
  const date = new Date(safeMs);
  const targetTz = resolveIanaTimeZone(tzMode);

  try {
    const formatted = new Intl.DateTimeFormat('en-US', {
      timeZone: targetTz,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
      timeZoneName: 'short',
    }).format(date);
    const match = formatted.match(
      /(\d{2})\/(\d{2})\/(\d{4}),?\s+(\d{2}):(\d{2}):(\d{2})\s*(.*)/,
    );
    if (!match) {
      throw new Error('Unexpected Intl.DateTimeFormat output');
    }
    const monthStr = match[1];
    const dayStr = match[2];
    const yearStr = match[3];
    let hourNum = Number(match[4] || '0');
    if (hourNum === 24) {
      hourNum = 0;
    }
    const hourStr = String(hourNum).padStart(2, '0');
    const minStr = (match[5] || '00').padStart(2, '0');
    const secStr = (match[6] || '00').padStart(2, '0');
    const rawTzName = (match[7] || '').trim();
    const dateStr = `${yearStr}-${monthStr}-${dayStr}`;
    const time24Str = `${hourStr}:${minStr}:${secStr}`;
    const tzShort = tzMode === 'UTC' ? 'UTC' : rawTzName || 'PDT';

    return {
      dateStr,
      time24Str,
      time12Str: formatTime24To12(time24Str),
      tzShort,
      year: Number(yearStr),
      month: Number(monthStr) - 1,
      day: Number(dayStr),
      hour24: hourNum,
      minute: Number(minStr),
      second: Number(secStr),
    };
  } catch {
    const iso = date.toISOString();
    const dateStr = iso.slice(0, 10);
    const time24Str = iso.slice(11, 19);
    return {
      dateStr,
      time24Str,
      time12Str: formatTime24To12(time24Str),
      tzShort: 'UTC',
      year: date.getUTCFullYear(),
      month: date.getUTCMonth(),
      day: date.getUTCDate(),
      hour24: date.getUTCHours(),
      minute: date.getUTCMinutes(),
      second: date.getUTCSeconds(),
    };
  }
}

/**
 * Formats a `[startMs, endMs]` interval into a concise, human-readable, locale-aware
 * date/time range string using `Intl.DateTimeFormat`:
 * - Collapses the date when start and end fall on the same calendar day in `tzMode`
 *   (e.g., `Jul 21, 10:30 AM – 10:30 PM PDT`).
 * - Omits `:00` seconds unless either endpoint has non-zero seconds.
 * - Shows the year only when start and end span different calendar years.
 */
export function formatHumanReadableRange(
  startMs: number,
  endMs: number,
  tzMode: RackTimezoneMode,
): string {
  if (!Number.isFinite(startMs) || !Number.isFinite(endMs)) {
    return '';
  }
  const sFmt = formatDateTimeInTimezone(startMs, tzMode);
  const eFmt = formatDateTimeInTimezone(endMs, tzMode);
  const targetTz = resolveIanaTimeZone(tzMode);

  const hasSeconds = sFmt.second !== 0 || eFmt.second !== 0;
  const sameYear = sFmt.year === eFmt.year;
  const sameDay = sFmt.dateStr === eFmt.dateStr;

  const startDate = new Date(startMs);
  const endDate = new Date(endMs);

  const timeOpts: Intl.DateTimeFormatOptions = {
    timeZone: targetTz,
    hour: 'numeric',
    minute: '2-digit',
    ...(hasSeconds ? {second: '2-digit'} : {}),
  };
  const timeFormatter = new Intl.DateTimeFormat(undefined, timeOpts);

  const startTzSuffix = sFmt.tzShort !== eFmt.tzShort ? ` ${sFmt.tzShort}` : '';

  if (sameDay) {
    const dateFormatter = new Intl.DateTimeFormat(undefined, {
      timeZone: targetTz,
      month: 'short',
      day: 'numeric',
    });
    return `${dateFormatter.format(startDate)}, ${timeFormatter.format(startDate)}${startTzSuffix} – ${timeFormatter.format(endDate)} ${eFmt.tzShort}`;
  }

  const dateTimeOpts: Intl.DateTimeFormatOptions = {
    timeZone: targetTz,
    month: 'short',
    day: 'numeric',
    ...(sameYear ? {} : {year: 'numeric'}),
    hour: 'numeric',
    minute: '2-digit',
    ...(hasSeconds ? {second: '2-digit'} : {}),
  };
  const dateTimeFormatter = new Intl.DateTimeFormat(undefined, dateTimeOpts);
  return `${dateTimeFormatter.format(startDate)}${startTzSuffix} – ${dateTimeFormatter.format(endDate)} ${eFmt.tzShort}`;
}

/**
 * Formats a `YYYY-MM-DD` date string into a human-readable localized date preview
 * (e.g., `Tue, Jul 21, 2026`) using `Intl.DateTimeFormat`.
 */
export function formatHumanReadableDate(dateStr: string): string {
  const match = dateStr.trim().match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!match) {
    return dateStr;
  }
  const year = Number(match[1]);
  const month = Number(match[2]) - 1;
  const day = Number(match[3]);
  const utcDate = new Date(Date.UTC(year, month, day, 12, 0, 0));
  if (
    utcDate.getUTCFullYear() !== year ||
    utcDate.getUTCMonth() !== month ||
    utcDate.getUTCDate() !== day
  ) {
    return dateStr;
  }
  return new Intl.DateTimeFormat(undefined, {
    timeZone: 'UTC',
    weekday: 'short',
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  }).format(utcDate);
}

/**
 * Parses a `YYYY-MM-DD` date string and 12h/24h time string in `tzMode` into epoch milliseconds.
 * Returns `null` if either date or time is invalid.
 */
export function parseDateAndTimeInTimezone(
  dateStr: string,
  timeStr: string,
  tzMode: RackTimezoneMode,
): number | null {
  if (!dateStr || !timeStr) {
    return null;
  }
  const dateMatch = dateStr.trim().match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!dateMatch) {
    return null;
  }

  const year = Number(dateMatch[1]);
  const month = Number(dateMatch[2]);
  const day = Number(dateMatch[3]);
  if (month < 1 || month > 12 || day < 1 || day > 31) {
    return null;
  }

  const checkDate = new Date(Date.UTC(year, month - 1, day));
  if (
    checkDate.getUTCFullYear() !== year ||
    checkDate.getUTCMonth() !== month - 1 ||
    checkDate.getUTCDate() !== day
  ) {
    return null;
  }

  const parsedTime = parseTime12To24(timeStr);
  if (!parsedTime) {
    return null;
  }

  const isoBase = `${dateStr.trim()}T${parsedTime.formatted24}`;
  if (tzMode === 'UTC') {
    const ms = Date.parse(`${isoBase}Z`);
    return Number.isNaN(ms) ? null : ms;
  }

  if (tzMode === 'browser') {
    const ms = new Date(isoBase).getTime();
    if (Number.isNaN(ms)) {
      return null;
    }
    const local = formatDateTimeInTimezone(ms, 'browser');
    return `${local.dateStr}T${local.time24Str}` === isoBase ? ms : null;
  }

  // Pacific time switches within March and November. Round-trip both offsets
  // through Intl, preferring the earlier instant when a clock time repeats.
  for (const offset of ['-07:00', '-08:00']) {
    const ms = Date.parse(`${isoBase}${offset}`);
    const local = formatDateTimeInTimezone(ms, tzMode);
    if (`${local.dateStr}T${local.time24Str}` === isoBase) {
      return ms;
    }
  }
  // The skipped hour at the spring transition has no matching instant.
  return null;
}

let nextTimeRangePickerId = 0;

/**
 * Material 3 Time Range Picker Molecule (`<rack-time-range-picker>`).
 *
 * Implements the single-card 384px telemetry time range selector with:
 * 1. Top-layer CDK Overlay portal (`cdkConnectedOverlay`) so the floating menu escapes
 *    overflow-clipping parent containers, with Level 3 M3 elevation (`--elevation-3`).
 * 2. Dynamic Quick Ranges (`Last 12 hours` when experiment > 12h, and `Full experiment run`)
 *    with live human-readable range previews.
 * 3. Inline 3-option segmented timezone selector (`Local`, `PDT`, `UTC`) that dynamically converts
 *    start and end timestamps in place.
 * 4. Custom Start & End date (`YYYY-MM-DD`) and 12-hour time (`HH:MM:SS AM/PM`) input pairs.
 * 5. Docked GM3 monthly calendar date picker sub-popover bounded to the experiment's run dates.
 * 6. Docked GM3 4-column (`HR`, `MIN`, `SEC`, `AM/PM`) scrollable time picker sub-popover.
 * 7. Human-readable duration & validation banner (`--mat-sys-error-container`).
 * 8. Staged `Reset`, `Cancel`, and `Apply` action footer.
 */
@Component({
  selector: 'rack-time-range-picker',
  standalone: true,
  imports: [
    MatIconModule,
    MatRippleModule,
    NgTemplateOutlet,
    OverlayModule,
    RackButton,
  ],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./time_range_picker.scss'],
  exportAs: 'rackTimeRangePicker',
  host: {
    '[attr.density]': 'density()',
    '[class.is-inline]': 'inline()',
    '[class.is-open]': 'isOpen() || inline()',
    '[class.disabled]': 'disabled()',
    '[attr.disabled]': 'disabled() ? "" : null',
  },
  template: `
    <div class="rack-tr-container" #pickerRoot>
      <!-- Trigger Button + CDK Connected Overlay (rendered when not in inline static mode) -->
      @if (!inline()) {
        <button
          #triggerOrigin="cdkOverlayOrigin"
          #triggerButton
          cdkOverlayOrigin
          type="button"
          class="rack-tr-trigger"
          matRipple
          [disabled]="disabled()"
          [class.is-open]="isOpen()"
          [attr.aria-expanded]="isOpen()"
          [attr.title]="committedIsoTooltip()"
          aria-haspopup="dialog"
          data-testid="tr-trigger-button"
          (click)="togglePopover($event)">
          <mat-icon class="trigger-leading-icon" aria-hidden="true">schedule</mat-icon>
          <span class="trigger-summary-text">{{ committedSummaryLabel() }}</span>
          <mat-icon
            class="trigger-caret-icon"
            [class.rotated]="isOpen()"
            aria-hidden="true">
            arrow_drop_down
          </mat-icon>
        </button>

        <ng-template
          cdkConnectedOverlay
          [cdkConnectedOverlayOrigin]="triggerOrigin"
          [cdkConnectedOverlayOpen]="isOpen() && !disabled()"
          [cdkConnectedOverlayPositions]="overlayPositions"
          [cdkConnectedOverlayHasBackdrop]="true"
          [cdkConnectedOverlayDisableClose]="true"
          [cdkConnectedOverlayFlexibleDimensions]="true"
          [cdkConnectedOverlayPush]="true"
          [cdkConnectedOverlayViewportMargin]="12"
          cdkConnectedOverlayBackdropClass="cdk-overlay-transparent-backdrop"
          (overlayKeydown)="onOverlayKeydown($event)"
          (backdropClick)="closePopover()"
          (detach)="onOverlayDetach()">
          <ng-container *ngTemplateOutlet="popoverCardTemplate"></ng-container>
        </ng-template>
      }

      <!-- Static Inline Card Mode (for stickersheet inspection & tests) -->
      @if (inline()) {
        <ng-container *ngTemplateOutlet="popoverCardTemplate"></ng-container>
      }

      <!-- 384px Single-Card Time Range Popover Template -->
      <ng-template #popoverCardTemplate>
        <div
          #popoverCardEl
          class="rack-tr-popover"
          [class.is-inline-card]="inline()"
          role="dialog"
          aria-label="Select telemetry time range"
          data-testid="tr-popover-card"
          (keydown.escape)="onEscapeKey($event)"
          (keydown)="onPopoverKeydown($event)">
          <!-- 1. Quick Ranges Section -->
          <div class="tr-section">
            <div class="tr-section-header">Quick ranges</div>
            <div
              class="tr-preset-list"
              role="listbox"
              aria-label="Quick time ranges"
              data-testid="tr-preset-list">
              @for (preset of presetRows(); track preset.value) {
                <button
                  type="button"
                  class="tr-preset-item"
                  matRipple
                  role="option"
                  [class.selected]="stagedPreset() === preset.value"
                  [attr.aria-selected]="stagedPreset() === preset.value"
                  [attr.data-preset]="preset.value"
                  (click)="selectPreset(preset.value, $event)">
                  <span class="tr-check-slot" aria-hidden="true">
                    @if (stagedPreset() === preset.value) {
                      <mat-icon class="tr-check-icon" aria-hidden="true">check</mat-icon>
                    }
                  </span>
                  <span class="tr-preset-copy">
                    <span class="tr-preset-label">{{ preset.label }}</span>
                    <span class="tr-preset-range-hint">{{ preset.range }}</span>
                  </span>
                </button>
              }
            </div>
          </div>

          <div class="tr-divider" role="separator"></div>

          <!-- 2. Custom Start & End Times + Inline 3-Option Segmented Timezone Pill -->
          <div class="tr-section tr-custom-section">
            <div class="tr-custom-header-row">
              <span class="tr-section-header">Start and end times</span>
              <div
                class="tr-tz-segmented"
                role="radiogroup"
                aria-label="Display time zone"
                data-testid="tr-tz-segmented">
                <button
                  type="button"
                  class="tr-tz-seg-btn"
                  role="radio"
                  [class.active]="stagedTimezone() === 'browser'"
                  [attr.aria-checked]="stagedTimezone() === 'browser'"
                  data-tz="browser"
                  (click)="selectTimezone('browser', $event)">
                  Local ({{ browserTzShort() }})
                </button>
                <button
                  type="button"
                  class="tr-tz-seg-btn"
                  role="radio"
                  [class.active]="stagedTimezone() === 'America/Los_Angeles'"
                  [attr.aria-checked]="stagedTimezone() === 'America/Los_Angeles'"
                  data-tz="America/Los_Angeles"
                  (click)="selectTimezone('America/Los_Angeles', $event)">
                  {{ pacificTzShort() }}
                </button>
                <button
                  type="button"
                  class="tr-tz-seg-btn"
                  role="radio"
                  [class.active]="stagedTimezone() === 'UTC'"
                  [attr.aria-checked]="stagedTimezone() === 'UTC'"
                  data-tz="UTC"
                  (click)="selectTimezone('UTC', $event)">
                  UTC
                </button>
              </div>
            </div>

            <!-- Start Time Block -->
            <div class="tr-field-group">
              <div class="tr-field-label-row">
                <label class="tr-field-label" [attr.for]="startDateInputId">Start time</label>
                <span class="tr-tz-pill" data-testid="tr-start-tz-pill">
                  {{ startTzShortLabel() }}
                </span>
              </div>
              <div class="tr-datetime-pair">
                <div
                  class="tr-input-box tr-date-box"
                  [class.has-error]="validationError() !== null"
                  [class.is-focused]="activeSubPopover() === 'start-date'">
                  <input
                    [id]="startDateInputId"
                    type="text"
                    class="tr-native-input"
                    placeholder="YYYY-MM-DD"
                    aria-label="Start date YYYY-MM-DD"
                    data-testid="tr-start-date-input"
                    [value]="stagedStartDateStr()"
                    (input)="onStartDateInput($event)" />
                  <button
                    type="button"
                    class="tr-field-icon-btn"
                    [class.active]="activeSubPopover() === 'start-date'"
                    aria-label="Open start date calendar"
                    data-testid="tr-start-date-btn"
                    (click)="toggleSubPopover('start-date', $event)">
                    <mat-icon aria-hidden="true">calendar_today</mat-icon>
                  </button>
                </div>

                <div
                  class="tr-input-box tr-time-box"
                  [class.has-error]="validationError() !== null"
                  [class.is-focused]="activeSubPopover() === 'start-time'">
                  <input
                    type="text"
                    class="tr-native-input"
                    placeholder="HH:MM:SS AM"
                    aria-label="Start time HH:MM:SS AM/PM"
                    data-testid="tr-start-time-input"
                    [value]="stagedStartTimeStr()"
                    (input)="onStartTimeInput($event)" />
                  <button
                    type="button"
                    class="tr-field-icon-btn"
                    [class.active]="activeSubPopover() === 'start-time'"
                    aria-label="Open start time picker"
                    data-testid="tr-start-time-btn"
                    (click)="toggleSubPopover('start-time', $event)">
                    <mat-icon aria-hidden="true">schedule</mat-icon>
                  </button>
                </div>
              </div>
            </div>

            <!-- End Time Block -->
            <div class="tr-field-group">
              <div class="tr-field-label-row">
                <label class="tr-field-label" [attr.for]="endDateInputId">End time</label>
                <span class="tr-tz-pill" data-testid="tr-end-tz-pill">
                  {{ endTzShortLabel() }}
                </span>
              </div>
              <div class="tr-datetime-pair">
                <div
                  class="tr-input-box tr-date-box"
                  [class.has-error]="validationError() !== null"
                  [class.is-focused]="activeSubPopover() === 'end-date'">
                  <input
                    [id]="endDateInputId"
                    type="text"
                    class="tr-native-input"
                    placeholder="YYYY-MM-DD"
                    aria-label="End date YYYY-MM-DD"
                    data-testid="tr-end-date-input"
                    [value]="stagedEndDateStr()"
                    (input)="onEndDateInput($event)" />
                  <button
                    type="button"
                    class="tr-field-icon-btn"
                    [class.active]="activeSubPopover() === 'end-date'"
                    aria-label="Open end date calendar"
                    data-testid="tr-end-date-btn"
                    (click)="toggleSubPopover('end-date', $event)">
                    <mat-icon aria-hidden="true">calendar_today</mat-icon>
                  </button>
                </div>

                <div
                  class="tr-input-box tr-time-box"
                  [class.has-error]="validationError() !== null"
                  [class.is-focused]="activeSubPopover() === 'end-time'">
                  <input
                    type="text"
                    class="tr-native-input"
                    placeholder="HH:MM:SS PM"
                    aria-label="End time HH:MM:SS AM/PM"
                    data-testid="tr-end-time-input"
                    [value]="stagedEndTimeStr()"
                    (input)="onEndTimeInput($event)" />
                  <button
                    type="button"
                    class="tr-field-icon-btn"
                    [class.active]="activeSubPopover() === 'end-time'"
                    aria-label="Open end time picker"
                    data-testid="tr-end-time-btn"
                    (click)="toggleSubPopover('end-time', $event)">
                    <mat-icon aria-hidden="true">schedule</mat-icon>
                  </button>
                </div>
              </div>
            </div>

            <!-- Sub-Popover A: Docked GM3 Monthly Calendar Date Picker -->
            @if (activeSubPopover() === 'start-date' || activeSubPopover() === 'end-date') {
              <div
                #subPopoverEl
                class="gm3-dp-popover"
                role="region"
                [attr.aria-label]="activeSubPopover() === 'start-date' ? 'Select start date' : 'Select end date'"
                data-testid="tr-date-subpopover">
                <div class="gm3-dp-header">
                  <span class="gm3-dp-title">
                    {{ activeSubPopover() === 'start-date' ? 'Select start date' : 'Select end date' }}
                  </span>
                  <span class="gm3-dp-preview">
                    {{ calendarPreviewDateLabel() }}
                  </span>
                </div>

                <div class="gm3-dp-nav-bar">
                  <span class="gm3-dp-month-label">{{ calendarMonthYearLabel() }}</span>
                  <div class="gm3-dp-nav-btns">
                    <button
                      type="button"
                      class="gm3-dp-nav-btn"
                      aria-label="Previous month"
                      [disabled]="!canGoPrevMonth()"
                      (click)="navigateCalendarMonth(-1, $event)">
                      <mat-icon aria-hidden="true">chevron_left</mat-icon>
                    </button>
                    <button
                      type="button"
                      class="gm3-dp-nav-btn"
                      aria-label="Next month"
                      [disabled]="!canGoNextMonth()"
                      (click)="navigateCalendarMonth(1, $event)">
                      <mat-icon aria-hidden="true">chevron_right</mat-icon>
                    </button>
                  </div>
                </div>

                <div class="gm3-dp-weekdays" aria-hidden="true">
                  @for (wd of weekdayHeaders; track $index) {
                    <span>{{ wd }}</span>
                  }
                </div>

                <div class="gm3-dp-grid" role="grid" aria-label="Calendar dates">
                  @for (cell of calendarDays(); track $index) {
                    @if (cell.dayNumber === null) {
                      <span class="gm3-dp-empty" aria-hidden="true"></span>
                    } @else {
                      <button
                        type="button"
                        class="gm3-dp-day"
                        [class.selected]="cell.isSelected"
                        [class.in-range]="cell.isInRange && !cell.isSelected"
                        [disabled]="cell.isDisabled"
                        [attr.aria-label]="cell.dateStr"
                        [attr.aria-selected]="cell.isSelected"
                        (click)="selectCalendarDate(cell.dateStr, $event)">
                        {{ cell.dayNumber }}
                      </button>
                    }
                  }
                </div>

                <div class="gm3-dp-footer">
                  <rack-button
                    variant="text"
                    color="primary"
                    size="compact"
                    label="Close"
                    (click)="closeSubPopover($event)">
                  </rack-button>
                </div>
              </div>
            }

            <!-- Sub-Popover B: Docked GM3 4-Column Scrollable Time Picker -->
            @if (activeSubPopover() === 'start-time' || activeSubPopover() === 'end-time') {
              <div
                #subPopoverEl
                class="gm3-tp-popover"
                role="region"
                [attr.aria-label]="activeSubPopover() === 'start-time' ? 'Select start time' : 'Select end time'"
                data-testid="tr-time-subpopover">
                <div class="gm3-tp-header">
                  <span class="gm3-tp-title">
                    {{ activeSubPopover() === 'start-time' ? 'Select start time' : 'Select end time' }}
                  </span>
                  <span class="gm3-tp-preview">{{ timePickerPreviewStr() }}</span>
                </div>

                <div class="gm3-tp-col-headers" aria-hidden="true">
                  <span>HR</span>
                  <span>MIN</span>
                  <span>SEC</span>
                  <span>AM/PM</span>
                </div>

                <div class="gm3-tp-columns">
                  <div class="gm3-tp-col" role="listbox" aria-label="Hours">
                    @for (hrOpt of timePickerHourOptions(); track hrOpt.value) {
                      <button
                        type="button"
                        class="gm3-tp-cell"
                        role="option"
                        [class.selected]="tpHour12() === hrOpt.value"
                        [attr.aria-selected]="tpHour12() === hrOpt.value"
                        [disabled]="hrOpt.disabled"
                        (click)="selectTpHour(hrOpt.value, $event)">
                        {{ hrOpt.label }}
                      </button>
                    }
                  </div>

                  <div class="gm3-tp-col" role="listbox" aria-label="Minutes">
                    @for (minOpt of timePickerMinuteOptions(); track minOpt.value) {
                      <button
                        type="button"
                        class="gm3-tp-cell"
                        role="option"
                        [class.selected]="tpMinute() === minOpt.value"
                        [attr.aria-selected]="tpMinute() === minOpt.value"
                        [disabled]="minOpt.disabled"
                        (click)="selectTpMinute(minOpt.value, $event)">
                        {{ minOpt.label }}
                      </button>
                    }
                  </div>

                  <div class="gm3-tp-col" role="listbox" aria-label="Seconds">
                    @for (secOpt of timePickerSecondOptions(); track secOpt.value) {
                      <button
                        type="button"
                        class="gm3-tp-cell"
                        role="option"
                        [class.selected]="tpSecond() === secOpt.value"
                        [attr.aria-selected]="tpSecond() === secOpt.value"
                        [disabled]="secOpt.disabled"
                        (click)="selectTpSecond(secOpt.value, $event)">
                        {{ secOpt.label }}
                      </button>
                    }
                  </div>

                  <div class="gm3-tp-col gm3-tp-ampm-col" role="listbox" aria-label="AM or PM">
                    @for (period of timePickerPeriodOptions(); track period.label) {
                      <button
                        type="button"
                        class="gm3-tp-cell"
                        role="option"
                        [class.selected]="tpPeriod() === period.label"
                        [attr.aria-selected]="tpPeriod() === period.label"
                        [disabled]="period.disabled"
                        (click)="selectTpPeriod(period.label, $event)">
                        {{ period.label }}
                      </button>
                    }
                  </div>
                </div>

                <div class="gm3-tp-footer">
                  <rack-button
                    variant="text"
                    color="neutral"
                    size="compact"
                    label="Cancel"
                    (click)="closeSubPopover($event)">
                  </rack-button>
                  <rack-button
                    variant="filled"
                    size="compact"
                    label="OK"
                    (click)="confirmTimePicker($event)">
                  </rack-button>
                </div>
              </div>
            }

            <!-- 3. Duration & Validation Banner -->
            <div
              class="tr-duration-banner"
              [class.is-error]="validationError() !== null"
              [attr.role]="validationError() !== null ? 'alert' : 'status'"
              data-testid="tr-duration-banner">
              <mat-icon class="tr-banner-icon" aria-hidden="true">
                {{ validationError() !== null ? 'error' : 'timer' }}
              </mat-icon>
              <span class="tr-banner-text">
                {{ validationError() !== null ? validationError() : durationBannerText() }}
              </span>
            </div>
          </div>

          <!-- 4. Staged Action Footer (Reset / Cancel / Apply) -->
          <div class="tr-actions-footer">
            <rack-button
              variant="text"
              color="neutral"
              size="compact"
              label="Reset"
              data-testid="tr-reset-btn"
              (click)="onReset($event)">
            </rack-button>
            <div class="tr-actions-right">
              @if (!inline()) {
                <rack-button
                  variant="text"
                  color="neutral"
                  size="compact"
                  label="Cancel"
                  data-testid="tr-cancel-btn"
                  (click)="onCancel($event)">
                </rack-button>
              }
              <rack-button
                variant="filled"
                size="compact"
                label="Apply"
                [disabled]="validationError() !== null"
                data-testid="tr-apply-btn"
                (click)="onApply($event)">
              </rack-button>
            </div>
          </div>
        </div>
      </ng-template>
    </div>
  `,
})
export class RackTimeRangePicker {
  private readonly injector = inject(Injector);
  private readonly instanceId = nextTimeRangePickerId++;
  readonly startDateInputId = `rack-tr-start-date-${this.instanceId}`;
  readonly endDateInputId = `rack-tr-end-date-${this.instanceId}`;
  readonly weekdayHeaders = WEEKDAY_HEADERS;
  readonly overlayPositions = OVERLAY_POSITIONS;
  readonly pickerRootRef = viewChild<ElementRef<HTMLDivElement>>('pickerRoot');
  readonly triggerButtonRef =
    viewChild<ElementRef<HTMLButtonElement>>('triggerButton');
  readonly popoverCardRef =
    viewChild<ElementRef<HTMLDivElement>>('popoverCardEl');
  readonly subPopoverRef =
    viewChild<ElementRef<HTMLDivElement>>('subPopoverEl');

  readonly experiment = input<RackExperimentTimeframe>(
    SAMPLE_EXPERIMENT_TIMEFRAMES[0],
  );
  readonly customPresets = input<RackTimeRangePreset[] | null>(null);
  readonly activePreset = model<string>('12h');
  readonly timezone = model<RackTimezoneMode>('browser');
  readonly customStartMs = model<number | null>(null);
  readonly customEndMs = model<number | null>(null);

  readonly density = input<RackTimeRangeDensity>('compact');
  readonly inline = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly immediatePresetApply = input<boolean, unknown>(true, {
    transform: booleanAttribute,
  });
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  readonly rangeApplied = output<RackTimeRangeSelection>();
  readonly rangeReset = output<RackTimeRangeSelection>();
  readonly rangeCanceled = output<void>();

  readonly isOpen = signal<boolean>(false);
  readonly activeSubPopover = signal<RackSubPopoverType | null>(null);
  private subPopoverTriggerEl: HTMLElement | null = null;

  // Staged state inside the open popover
  readonly stagedPreset = signal<string>('12h');
  readonly stagedTimezone = signal<RackTimezoneMode>('browser');
  readonly stagedStartDateStr = signal<string>('');
  readonly stagedStartTimeStr = signal<string>('');
  readonly stagedEndDateStr = signal<string>('');
  readonly stagedEndTimeStr = signal<string>('');
  private readonly stagedExactStart = signal<{
    ms: number;
    dateStr: string;
    timeStr: string;
    tz: RackTimezoneMode;
  } | null>(null);
  private readonly stagedExactEnd = signal<{
    ms: number;
    dateStr: string;
    timeStr: string;
    tz: RackTimezoneMode;
  } | null>(null);

  // Docked Calendar sub-popover month/year navigation state
  readonly calendarViewYear = signal<number>(2026);
  readonly calendarViewMonth = signal<number>(6);

  // Docked 4-Column Time Picker sub-popover state
  readonly tpHour12 = signal<number>(10);
  readonly tpMinute = signal<number>(30);
  readonly tpSecond = signal<number>(0);
  readonly tpPeriod = signal<'AM' | 'PM'>('AM');

  /** Browser's local timezone short code (e.g., `PDT`, `EDT`, `UTC`). */
  readonly browserTzShort = computed<string>(() => {
    return formatDateTimeInTimezone(this.experiment().endMs, 'browser').tzShort;
  });

  /** DST-aware Pacific timezone short code (`PST` or `PDT`) for the experiment end time. */
  readonly pacificTzShort = computed<string>(() => {
    return formatDateTimeInTimezone(
      this.experiment().endMs,
      'America/Los_Angeles',
    ).tzShort;
  });

  /** Short timezone label for the currently staged timezone pill (`PDT`, `UTC`, etc.). */
  readonly activeTzShortLabel = computed<string>(() => {
    return formatDateTimeInTimezone(
      this.experiment().endMs,
      this.stagedTimezone(),
    ).tzShort;
  });

  /** Short timezone label for the staged start timestamp (accurate across DST transitions). */
  readonly startTzShortLabel = computed<string>(() => {
    const ms = this.stagedStartMs() ?? this.committedBounds().startMs;
    return formatDateTimeInTimezone(ms, this.stagedTimezone()).tzShort;
  });

  /** Short timezone label for the staged end timestamp (accurate across DST transitions). */
  readonly endTzShortLabel = computed<string>(() => {
    const ms = this.stagedEndMs() ?? this.committedBounds().endMs;
    return formatDateTimeInTimezone(ms, this.stagedTimezone()).tzShort;
  });

  /**
   * Quick range presets filtered for the active experiment.
   * Automatically hides `Last 12 hours` when `experiment().totalHours <= 12`.
   */
  readonly effectivePresets = computed<RackTimeRangePreset[]>(() => {
    const custom = this.customPresets();
    if (custom && custom.length > 0) {
      return custom;
    }
    return buildDefaultQuickRangePresets(this.experiment().totalHours);
  });

  protected readonly presetRows = computed(() =>
    this.effectivePresets().map((preset) => ({
      ...preset,
      range: this.getPresetHumanRange(preset),
    })),
  );

  /** Default preset for the active experiment (`'12h'` if > 12h, else `'all'`, honoring `customPresets`). */
  readonly defaultPresetForExperiment = computed<string>(() => {
    const presets = this.effectivePresets();
    const preferred = this.experiment().totalHours > 12 ? '12h' : 'all';
    if (presets.some((p) => p.value === preferred)) {
      return preferred;
    }
    return presets[0]?.value ?? preferred;
  });

  private resolvePresetBounds(
    presetValue: string,
    exp: RackExperimentTimeframe,
  ): {startMs: number; endMs: number} {
    const matched = this.effectivePresets().find(
      (p) => p.value === presetValue,
    );
    if (
      presetValue === 'all' ||
      (matched &&
        (matched.durationHours === undefined ||
          !Number.isFinite(matched.durationHours))) ||
      (!matched && exp.totalHours <= 12)
    ) {
      return {startMs: exp.startMs, endMs: exp.endMs};
    }
    const hours = matched?.durationHours ?? 12;
    const startMs = Math.max(exp.startMs, exp.endMs - hours * 3600 * 1000);
    return {startMs, endMs: exp.endMs};
  }

  /** Committed start and end timestamps in epoch milliseconds. */
  readonly committedBounds = computed<{startMs: number; endMs: number}>(() => {
    const exp = this.experiment();
    const preset = this.activePreset();
    const explicitStart = this.customStartMs();
    const explicitEnd = this.customEndMs();

    if (preset === 'custom' && explicitStart !== null && explicitEnd !== null) {
      return {startMs: explicitStart, endMs: explicitEnd};
    }

    return this.resolvePresetBounds(preset, exp);
  });

  /**
   * Human-readable trigger summary string reflecting the committed state
   * (e.g., `Last 12 hours · Jul 21, 10:30 AM – 10:30 PM PDT`).
   */
  readonly committedSummaryLabel = computed<string>(() => {
    const exp = this.experiment();
    const preset = this.activePreset();
    const tz = this.timezone();
    const {startMs, endMs} = this.committedBounds();
    const humanRange = formatHumanReadableRange(startMs, endMs, tz);

    if (preset === 'custom') {
      return humanRange;
    }

    const matchedPreset = this.effectivePresets().find(
      (p) => p.value === preset,
    );
    const presetTitle =
      matchedPreset?.label ??
      (exp.totalHours <= 12
        ? `Full experiment run (${exp.totalHours}h)`
        : 'Last 12 hours');
    return `${presetTitle} · ${humanRange}`;
  });

  /**
   * Full second-precision ISO timestamp tooltip exposed on trigger hover for engineers
   * who need exact machine coordinates (`2026-07-21 10:30:00 – 2026-07-21 22:30:00 PDT`).
   */
  readonly committedIsoTooltip = computed<string>(() => {
    const tz = this.timezone();
    const {startMs, endMs} = this.committedBounds();
    const sFmt = formatDateTimeInTimezone(startMs, tz);
    const eFmt = formatDateTimeInTimezone(endMs, tz);
    const startTzSuffix = sFmt.tzShort !== eFmt.tzShort ? ` ${sFmt.tzShort}` : '';
    return `${sFmt.dateStr} ${sFmt.time24Str}${startTzSuffix} – ${eFmt.dateStr} ${eFmt.time24Str} ${eFmt.tzShort}`;
  });

  /** Returns the human-readable date/time range preview for a quick-range preset row. */
  getPresetHumanRange(preset: RackTimeRangePreset): string {
    const {startMs, endMs} = this.resolvePresetBounds(
      preset.value,
      this.experiment(),
    );
    return formatHumanReadableRange(startMs, endMs, this.stagedTimezone());
  }

  /** Parsed staged start timestamp in epoch milliseconds (or `null` if invalid). */
  readonly stagedStartMs = computed<number | null>(() => {
    const dateStr = this.stagedStartDateStr();
    const timeStr = this.stagedStartTimeStr();
    const tz = this.stagedTimezone();
    const exact = this.stagedExactStart();
    if (
      exact &&
      exact.dateStr === dateStr &&
      exact.timeStr === timeStr &&
      exact.tz === tz
    ) {
      return exact.ms;
    }
    return parseDateAndTimeInTimezone(dateStr, timeStr, tz);
  });

  /** Parsed staged end timestamp in epoch milliseconds (or `null` if invalid). */
  readonly stagedEndMs = computed<number | null>(() => {
    const dateStr = this.stagedEndDateStr();
    const timeStr = this.stagedEndTimeStr();
    const tz = this.stagedTimezone();
    const exact = this.stagedExactEnd();
    if (
      exact &&
      exact.dateStr === dateStr &&
      exact.timeStr === timeStr &&
      exact.tz === tz
    ) {
      return exact.ms;
    }
    return parseDateAndTimeInTimezone(dateStr, timeStr, tz);
  });

  /**
   * Validation error message when staged inputs are malformed, inverted (`start >= end`),
   * or outside the experiment's `[startMs, endMs]` bounds. Returns `null` when valid.
   */
  readonly validationError = computed<string | null>(() => {
    const sMs = this.stagedStartMs();
    const eMs = this.stagedEndMs();
    if (sMs === null || !Number.isFinite(sMs)) {
      return 'Invalid start date or time format (use YYYY-MM-DD and HH:MM:SS AM/PM)';
    }
    if (eMs === null || !Number.isFinite(eMs)) {
      return 'Invalid end date or time format (use YYYY-MM-DD and HH:MM:SS AM/PM)';
    }
    if (sMs >= eMs) {
      return 'Start time must be earlier than end time';
    }

    const exp = this.experiment();
    // Allow 999ms tolerance for second-level rounding
    if (sMs < exp.startMs - 999 || eMs > exp.endMs + 999) {
      const tz = this.stagedTimezone();
      const allowedRange = formatHumanReadableRange(exp.startMs, exp.endMs, tz);
      return `Outside experiment run (${allowedRange})`;
    }
    return null;
  });

  /**
   * Live human-readable duration & window summary for the preview banner
   * (e.g., `12h window · Jul 21, 10:30 AM – 10:30 PM PDT`).
   */
  readonly durationBannerText = computed<string>(() => {
    const sMs = this.stagedStartMs();
    const eMs = this.stagedEndMs();
    if (
      sMs === null ||
      eMs === null ||
      !Number.isFinite(sMs) ||
      !Number.isFinite(eMs) ||
      eMs <= sMs
    ) {
      return 'Invalid time range';
    }
    const diffMs = eMs - sMs;
    let durationLabel = '';
    if (diffMs < 60000) {
      const secs = Math.max(1, Math.round(diffMs / 1000));
      durationLabel = `${secs}s`;
    } else {
      const diffMinutes = Math.round(diffMs / 60000);
      const hrs = Math.floor(diffMinutes / 60);
      const mins = diffMinutes % 60;
      if (hrs > 0 && mins > 0) {
        durationLabel = `${hrs}h ${mins}m`;
      } else if (hrs > 0) {
        durationLabel = `${hrs}h`;
      } else {
        durationLabel = `${mins}m`;
      }
    }
    const humanRange = formatHumanReadableRange(
      sMs,
      eMs,
      this.stagedTimezone(),
    );
    return `${durationLabel} window · ${humanRange}`;
  });

  /** Human-readable date preview inside the docked calendar sub-popover header (`Tue, Jul 21, 2026`). */
  readonly calendarPreviewDateLabel = computed<string>(() => {
    const raw =
      this.activeSubPopover() === 'start-date'
        ? this.stagedStartDateStr()
        : this.stagedEndDateStr();
    return formatHumanReadableDate(raw);
  });

  /** Localized Month + Year title for the docked calendar sub-popover via `Intl.DateTimeFormat`. */
  readonly calendarMonthYearLabel = computed<string>(() => {
    const m = this.calendarViewMonth();
    const y = this.calendarViewYear();
    const utcMidMonth = new Date(Date.UTC(y, m, 15, 12, 0, 0));
    return new Intl.DateTimeFormat(undefined, {
      timeZone: 'UTC',
      month: 'long',
      year: 'numeric',
    }).format(utcMidMonth);
  });

  /** Whether the user can navigate to the previous month within the experiment bounds. */
  readonly canGoPrevMonth = computed<boolean>(() => {
    const expStartFmt = formatDateTimeInTimezone(
      this.experiment().startMs,
      this.stagedTimezone(),
    );
    const minVal = expStartFmt.year * 12 + expStartFmt.month;
    const curVal = this.calendarViewYear() * 12 + this.calendarViewMonth();
    return curVal > minVal;
  });

  /** Whether the user can navigate to the next month within the experiment bounds. */
  readonly canGoNextMonth = computed<boolean>(() => {
    const expEndFmt = formatDateTimeInTimezone(
      this.experiment().endMs,
      this.stagedTimezone(),
    );
    const maxVal = expEndFmt.year * 12 + expEndFmt.month;
    const curVal = this.calendarViewYear() * 12 + this.calendarViewMonth();
    return curVal < maxVal;
  });

  /** 7-column calendar day cells for `calendarViewYear()` and `calendarViewMonth()`. */
  readonly calendarDays = computed<RackCalendarDayCell[]>(() => {
    const year = this.calendarViewYear();
    const month = this.calendarViewMonth();
    const tz = this.stagedTimezone();
    const exp = this.experiment();

    const minDateStr = formatDateTimeInTimezone(exp.startMs, tz).dateStr;
    const maxDateStr = formatDateTimeInTimezone(exp.endMs, tz).dateStr;

    const firstDayIndex = new Date(year, month, 1).getDay();
    const daysInMonth = new Date(year, month + 1, 0).getDate();

    const targetIsStart = this.activeSubPopover() === 'start-date';
    const activeTargetDate = targetIsStart
      ? this.stagedStartDateStr()
      : this.stagedEndDateStr();
    const rangeStartStr = this.stagedStartDateStr();
    const rangeEndStr = this.stagedEndDateStr();

    const cells: RackCalendarDayCell[] = [];
    for (let i = 0; i < firstDayIndex; i++) {
      cells.push({
        dayNumber: null,
        dateStr: '',
        isSelected: false,
        isInRange: false,
        isDisabled: true,
      });
    }

    for (let d = 1; d <= daysInMonth; d++) {
      const dateStr = `${year}-${String(month + 1).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
      const isDisabled = dateStr < minDateStr || dateStr > maxDateStr;
      const isSelected = dateStr === activeTargetDate;
      const isInRange =
        Boolean(rangeStartStr && rangeEndStr) &&
        dateStr >= rangeStartStr &&
        dateStr <= rangeEndStr;
      cells.push({
        dayNumber: d,
        dateStr,
        isSelected,
        isInRange,
        isDisabled,
      });
    }
    return cells;
  });

  /** Live 12-hour preview string inside the 4-column time picker header. */
  readonly timePickerPreviewStr = computed<string>(() => {
    const h = String(this.tpHour12()).padStart(2, '0');
    const m = String(this.tpMinute()).padStart(2, '0');
    const s = String(this.tpSecond()).padStart(2, '0');
    return `${h}:${m}:${s} ${this.tpPeriod()}`;
  });

  /** Allowed `[minSecOfDay, maxSecOfDay]` for the active time picker target date. */
  private readonly timePickerBoundsForDate = computed<{
    minSec: number;
    maxSec: number;
  }>(() => {
    const isStart = this.activeSubPopover() === 'start-time';
    const dateStr = isStart
      ? this.stagedStartDateStr()
      : this.stagedEndDateStr();
    const tz = this.stagedTimezone();
    const exp = this.experiment();
    const expStartFmt = formatDateTimeInTimezone(exp.startMs, tz);
    const expEndFmt = formatDateTimeInTimezone(exp.endMs, tz);

    let minSec = 0;
    let maxSec = 86399;
    if (dateStr === expStartFmt.dateStr) {
      minSec =
        expStartFmt.hour24 * 3600 +
        expStartFmt.minute * 60 +
        expStartFmt.second;
    }
    if (dateStr === expEndFmt.dateStr) {
      maxSec =
        expEndFmt.hour24 * 3600 + expEndFmt.minute * 60 + expEndFmt.second;
    }
    if (minSec > maxSec) {
      // Short experiment spanning the DST fall-back repeated hour on one local date.
      return {minSec: 0, maxSec: 86399};
    }
    return {minSec, maxSec};
  });

  /** Hour column options (`12, 01..11`) with out-of-bounds hours disabled. */
  readonly timePickerHourOptions = computed<RackTimePickerOption[]>(() => {
    const {minSec, maxSec} = this.timePickerBoundsForDate();
    const period = this.tpPeriod();
    return HOURS_12_ORDER.map((hr12) => {
      const h24 = this.to24Hour(hr12, period);
      const hrStartSec = h24 * 3600;
      const hrEndSec = h24 * 3600 + 3599;
      const disabled = hrEndSec < minSec || hrStartSec > maxSec;
      return {
        value: hr12,
        label: String(hr12).padStart(2, '0'),
        disabled,
      };
    });
  });

  /** Minute column options (`00..59`) with out-of-bounds minutes disabled. */
  readonly timePickerMinuteOptions = computed<RackTimePickerOption[]>(() => {
    const {minSec, maxSec} = this.timePickerBoundsForDate();
    const h24 = this.to24Hour(this.tpHour12(), this.tpPeriod());
    const options: RackTimePickerOption[] = [];
    for (let m = 0; m < 60; m++) {
      const mStartSec = h24 * 3600 + m * 60;
      const mEndSec = mStartSec + 59;
      options.push({
        value: m,
        label: String(m).padStart(2, '0'),
        disabled: mEndSec < minSec || mStartSec > maxSec,
      });
    }
    return options;
  });

  /** Second column options (`00..59`) with out-of-bounds seconds disabled. */
  readonly timePickerSecondOptions = computed<RackTimePickerOption[]>(() => {
    const {minSec, maxSec} = this.timePickerBoundsForDate();
    const h24 = this.to24Hour(this.tpHour12(), this.tpPeriod());
    const m = this.tpMinute();
    const options: RackTimePickerOption[] = [];
    for (let s = 0; s < 60; s++) {
      const secTotal = h24 * 3600 + m * 60 + s;
      options.push({
        value: s,
        label: String(s).padStart(2, '0'),
        disabled: secTotal < minSec || secTotal > maxSec,
      });
    }
    return options;
  });

  /** AM/PM column options with out-of-bounds period disabled. */
  readonly timePickerPeriodOptions = computed<
    Array<{label: 'AM' | 'PM'; disabled: boolean}>
  >(() => {
    const {minSec, maxSec} = this.timePickerBoundsForDate();
    return [
      {label: 'AM', disabled: 43199 < minSec || 0 > maxSec},
      {label: 'PM', disabled: 86399 < minSec || 43200 > maxSec},
    ];
  });

  constructor() {
    // Keep committed preset valid when switching experiments or custom presets,
    // and propagate external model updates (preset, timezone, custom bounds)
    // into staged inputs (including inline mode).
    effect(() => {
      const exp = this.experiment();
      const presets = this.effectivePresets();
      const defaultPreset = this.defaultPresetForExperiment();
      const currentPreset = this.activePreset();
      this.timezone();
      const customStart = this.customStartMs();
      const customEnd = this.customEndMs();
      const customOutOfRange =
        currentPreset === 'custom' &&
        (customStart === null ||
          customEnd === null ||
          !Number.isFinite(customStart) ||
          !Number.isFinite(customEnd) ||
          customStart < exp.startMs - 999 ||
          customEnd > exp.endMs + 999 ||
          customStart >= customEnd);
      const effectivePreset =
        customOutOfRange ||
        (currentPreset !== 'custom' &&
          !presets.some((p) => p.value === currentPreset))
          ? defaultPreset
          : currentPreset;
      if (customOutOfRange) {
        this.customStartMs.set(null);
        this.customEndMs.set(null);
      }
      if (effectivePreset !== currentPreset) {
        this.activePreset.set(effectivePreset);
      }
      untracked(() => {
        this.syncStagedFromCommitted();
      });
    });
  }

  /** Synchronizes staged popover inputs from the committed signals. */
  syncStagedFromCommitted(): void {
    const presets = this.effectivePresets();
    let preset = this.activePreset();
    if (preset !== 'custom' && !presets.some((p) => p.value === preset)) {
      preset = this.defaultPresetForExperiment();
    }
    const tz = this.timezone();
    const {startMs, endMs} = this.committedBounds();

    this.stagedPreset.set(preset);
    this.stagedTimezone.set(tz);
    this.writeTimestampsToStagedInputs(startMs, endMs, tz);
    this.activeSubPopover.set(null);
  }

  private writeTimestampsToStagedInputs(
    startMs: number,
    endMs: number,
    tz: RackTimezoneMode,
  ): void {
    const sFmt = formatDateTimeInTimezone(startMs, tz);
    const eFmt = formatDateTimeInTimezone(endMs, tz);
    this.stagedStartDateStr.set(sFmt.dateStr);
    this.stagedStartTimeStr.set(sFmt.time12Str);
    this.stagedEndDateStr.set(eFmt.dateStr);
    this.stagedEndTimeStr.set(eFmt.time12Str);
    this.stagedExactStart.set({
      ms: startMs,
      dateStr: sFmt.dateStr,
      timeStr: sFmt.time12Str,
      tz,
    });
    this.stagedExactEnd.set({
      ms: endMs,
      dateStr: eFmt.dateStr,
      timeStr: eFmt.time12Str,
      tz,
    });
  }

  togglePopover(event?: Event): void {
    event?.stopPropagation();
    if (this.disabled()) {
      return;
    }
    if (this.isOpen()) {
      this.closePopover();
    } else {
      this.openPopover();
    }
  }

  openPopover(): void {
    if (this.disabled()) {
      return;
    }
    this.syncStagedFromCommitted();
    this.isOpen.set(true);
    afterNextRender(
      () => {
        this.focusFirstInPopover();
      },
      {injector: this.injector},
    );
  }

  closePopover(restoreFocus = true): void {
    const wasOpen = this.isOpen();
    this.isOpen.set(false);
    this.activeSubPopover.set(null);
    if (wasOpen && restoreFocus && !this.inline()) {
      this.triggerButtonRef()?.nativeElement.focus();
    }
  }

  onOverlayDetach(): void {
    this.closePopover(false);
  }

  onOverlayKeydown(event: KeyboardEvent): void {
    if (event.key === 'Escape') {
      this.onEscapeKey(event);
    }
  }

  onPopoverKeydown(event: KeyboardEvent): void {
    if (this.inline() || !this.isOpen() || event.key !== 'Tab') {
      return;
    }
    const focusables = this.popoverFocusableElements();
    if (focusables.length === 0) {
      return;
    }
    event.preventDefault();
    const currentIndex = focusables.indexOf(
      document.activeElement as HTMLElement,
    );
    const nextIndex = event.shiftKey
      ? currentIndex <= 0
        ? focusables.length - 1
        : currentIndex - 1
      : currentIndex < 0
        ? 0
        : (currentIndex + 1) % focusables.length;
    focusables[nextIndex]?.focus();
  }

  onEscapeKey(event: Event): void {
    if (this.activeSubPopover() !== null) {
      event.preventDefault();
      event.stopPropagation();
      this.dismissSubPopover();
      return;
    }
    if (!this.inline() && this.isOpen()) {
      event.preventDefault();
      event.stopPropagation();
      this.closePopover();
    }
  }

  private focusFirstInPopover(): void {
    const focusables = this.popoverFocusableElements();
    focusables[0]?.focus();
  }

  private popoverFocusableElements(): HTMLElement[] {
    const card = this.popoverCardRef()?.nativeElement;
    if (!card) {
      return [];
    }
    return Array.from(
      card.querySelectorAll<HTMLElement>(
        'button:not(:disabled), input:not(:disabled), [tabindex]:not([tabindex="-1"])',
      ),
    );
  }

  /**
   * Selects a quick-range preset (`'12h'` or `'all'`), recalculates start and end
   * inputs in the staged timezone, and commits immediately if `immediatePresetApply()` is true.
   */
  selectPreset(presetValue: string, event?: Event): void {
    event?.stopPropagation();
    const tz = this.stagedTimezone();
    const {startMs, endMs} = this.resolvePresetBounds(
      presetValue,
      this.experiment(),
    );

    this.stagedPreset.set(presetValue);
    this.writeTimestampsToStagedInputs(startMs, endMs, tz);
    this.activeSubPopover.set(null);

    if (this.immediatePresetApply()) {
      this.commitStagedSelection();
    }
  }

  /**
   * Switches the display timezone (`'browser'`, `'America/Los_Angeles'`, or `'UTC'`)
   * and converts the currently staged start and end timestamps into the new timezone.
   */
  selectTimezone(newTz: RackTimezoneMode, event?: Event): void {
    event?.stopPropagation();
    const prevTz = this.stagedTimezone();
    if (prevTz === newTz) {
      return;
    }

    const currentStartMs =
      this.stagedStartMs() ?? this.committedBounds().startMs;
    const currentEndMs = this.stagedEndMs() ?? this.committedBounds().endMs;

    this.stagedTimezone.set(newTz);
    this.writeTimestampsToStagedInputs(currentStartMs, currentEndMs, newTz);
    this.activeSubPopover.set(null);
  }

  onStartDateInput(event: Event): void {
    const val =
      event.target instanceof HTMLInputElement ? event.target.value : '';
    this.stagedStartDateStr.set(val);
    this.stagedPreset.set('custom');
  }

  onStartTimeInput(event: Event): void {
    const val =
      event.target instanceof HTMLInputElement ? event.target.value : '';
    this.stagedStartTimeStr.set(val);
    this.stagedPreset.set('custom');
  }

  onEndDateInput(event: Event): void {
    const val =
      event.target instanceof HTMLInputElement ? event.target.value : '';
    this.stagedEndDateStr.set(val);
    this.stagedPreset.set('custom');
  }

  onEndTimeInput(event: Event): void {
    const val =
      event.target instanceof HTMLInputElement ? event.target.value : '';
    this.stagedEndTimeStr.set(val);
    this.stagedPreset.set('custom');
  }

  /** Opens or closes a docked date/time sub-popover (`'start-date'`, `'end-date'`, `'start-time'`, `'end-time'`). */
  toggleSubPopover(type: RackSubPopoverType, event?: Event): void {
    event?.stopPropagation();
    if (this.activeSubPopover() === type) {
      this.dismissSubPopover();
      return;
    }
    this.subPopoverTriggerEl =
      event?.currentTarget instanceof HTMLElement
        ? event.currentTarget
        : document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null;

    if (type === 'start-date' || type === 'end-date') {
      const targetStr =
        type === 'start-date'
          ? this.stagedStartDateStr()
          : this.stagedEndDateStr();
      const match = targetStr.match(/^(\d{4})-(\d{2})-(\d{2})$/);
      const matchedMonth = match ? Number(match[2]) : Number.NaN;
      if (match && matchedMonth >= 1 && matchedMonth <= 12) {
        this.calendarViewYear.set(Number(match[1]));
        this.calendarViewMonth.set(matchedMonth - 1);
      } else {
        const fallbackFmt = formatDateTimeInTimezone(
          this.experiment().endMs,
          this.stagedTimezone(),
        );
        this.calendarViewYear.set(fallbackFmt.year);
        this.calendarViewMonth.set(fallbackFmt.month);
      }
    } else if (type === 'start-time' || type === 'end-time') {
      const targetTimeStr =
        type === 'start-time'
          ? this.stagedStartTimeStr()
          : this.stagedEndTimeStr();
      const parsed = parseTime12To24(targetTimeStr);
      const h24 = parsed?.hour24 ?? 12;
      const m = parsed?.minute ?? 0;
      const s = parsed?.second ?? 0;
      const period: 'AM' | 'PM' = h24 >= 12 ? 'PM' : 'AM';
      let h12 = h24 % 12;
      if (h12 === 0) {
        h12 = 12;
      }
      this.tpHour12.set(h12);
      this.tpMinute.set(m);
      this.tpSecond.set(s);
      this.tpPeriod.set(period);
    }

    this.activeSubPopover.set(type);
    if (type === 'start-time' || type === 'end-time') {
      this.snapTimePickerToValidBounds();
    }
    afterNextRender(
      () => {
        this.subPopoverRef()?.nativeElement.scrollIntoView({
          block: 'nearest',
          behavior: 'smooth',
        });
      },
      {injector: this.injector},
    );
  }

  closeSubPopover(event?: Event): void {
    event?.stopPropagation();
    this.dismissSubPopover();
  }

  private dismissSubPopover(): void {
    const subEl = this.subPopoverRef()?.nativeElement;
    const focusWasInside =
      subEl !== undefined &&
      document.activeElement instanceof Node &&
      subEl.contains(document.activeElement);
    const triggerEl = this.subPopoverTriggerEl;
    this.subPopoverTriggerEl = null;
    this.activeSubPopover.set(null);
    if (focusWasInside && triggerEl?.isConnected) {
      triggerEl.focus();
    }
  }

  navigateCalendarMonth(delta: number, event?: Event): void {
    event?.stopPropagation();
    let m = this.calendarViewMonth() + delta;
    let y = this.calendarViewYear();
    if (m < 0) {
      m = 11;
      y--;
    } else if (m > 11) {
      m = 0;
      y++;
    }
    this.calendarViewMonth.set(m);
    this.calendarViewYear.set(y);
  }

  selectCalendarDate(dateStr: string, event?: Event): void {
    event?.stopPropagation();
    if (!dateStr) {
      return;
    }
    const sub = this.activeSubPopover();
    if (sub === 'start-date') {
      this.stagedStartDateStr.set(dateStr);
      this.clampTimeIfOnBoundaryDate('start');
    } else if (sub === 'end-date') {
      this.stagedEndDateStr.set(dateStr);
      this.clampTimeIfOnBoundaryDate('end');
    }
    this.stagedPreset.set('custom');
    this.dismissSubPopover();
  }

  private clampTimeIfOnBoundaryDate(which: 'start' | 'end'): void {
    const exp = this.experiment();
    const tz = this.stagedTimezone();
    const dateStr =
      which === 'start' ? this.stagedStartDateStr() : this.stagedEndDateStr();
    const timeStr =
      which === 'start' ? this.stagedStartTimeStr() : this.stagedEndTimeStr();
    const ms = parseDateAndTimeInTimezone(dateStr, timeStr, tz);
    if (ms === null) {
      return;
    }

    if (ms < exp.startMs) {
      const clampedFmt = formatDateTimeInTimezone(exp.startMs, tz);
      if (which === 'start') {
        this.stagedStartTimeStr.set(clampedFmt.time12Str);
      } else {
        this.stagedEndTimeStr.set(clampedFmt.time12Str);
      }
    } else if (ms > exp.endMs) {
      const clampedFmt = formatDateTimeInTimezone(exp.endMs, tz);
      if (which === 'start') {
        this.stagedStartTimeStr.set(clampedFmt.time12Str);
      } else {
        this.stagedEndTimeStr.set(clampedFmt.time12Str);
      }
    }
  }

  selectTpHour(hour12: number, event?: Event): void {
    event?.stopPropagation();
    this.tpHour12.set(hour12);
    this.snapTimePickerToValidBounds();
  }

  selectTpMinute(minute: number, event?: Event): void {
    event?.stopPropagation();
    this.tpMinute.set(minute);
    this.snapTimePickerToValidBounds();
  }

  selectTpSecond(second: number, event?: Event): void {
    event?.stopPropagation();
    this.tpSecond.set(second);
  }

  selectTpPeriod(period: 'AM' | 'PM', event?: Event): void {
    event?.stopPropagation();
    this.tpPeriod.set(period);
    this.snapTimePickerToValidBounds();
  }

  private snapTimePickerToValidBounds(): void {
    const {minSec, maxSec} = this.timePickerBoundsForDate();
    const h24 = this.to24Hour(this.tpHour12(), this.tpPeriod());
    const currentSec = h24 * 3600 + this.tpMinute() * 60 + this.tpSecond();

    let clampedSec = currentSec;
    if (currentSec < minSec) {
      clampedSec = minSec;
    }
    if (currentSec > maxSec) {
      clampedSec = maxSec;
    }

    if (clampedSec !== currentSec) {
      const newH24 = Math.floor(clampedSec / 3600);
      const rem = clampedSec % 3600;
      const newMin = Math.floor(rem / 60);
      const newSec = rem % 60;
      const newPeriod: 'AM' | 'PM' = newH24 >= 12 ? 'PM' : 'AM';
      let newH12 = newH24 % 12;
      if (newH12 === 0) {
        newH12 = 12;
      }

      this.tpHour12.set(newH12);
      this.tpMinute.set(newMin);
      this.tpSecond.set(newSec);
      this.tpPeriod.set(newPeriod);
    }
  }

  confirmTimePicker(event?: Event): void {
    event?.stopPropagation();
    const formatted = this.timePickerPreviewStr();
    if (this.activeSubPopover() === 'start-time') {
      this.stagedStartTimeStr.set(formatted);
    } else if (this.activeSubPopover() === 'end-time') {
      this.stagedEndTimeStr.set(formatted);
    }
    this.stagedPreset.set('custom');
    this.dismissSubPopover();
  }

  /** Resets the time range picker to its default preset (`'12h'` or `'all'`) and `'browser'` timezone. */
  onReset(event?: Event): void {
    event?.stopPropagation();
    const defaultPreset = this.defaultPresetForExperiment();
    const defaultTz: RackTimezoneMode = 'browser';
    const {startMs, endMs} = this.resolvePresetBounds(
      defaultPreset,
      this.experiment(),
    );

    this.activePreset.set(defaultPreset);
    this.timezone.set(defaultTz);
    this.customStartMs.set(null);
    this.customEndMs.set(null);

    this.stagedPreset.set(defaultPreset);
    this.stagedTimezone.set(defaultTz);
    this.writeTimestampsToStagedInputs(startMs, endMs, defaultTz);
    this.activeSubPopover.set(null);

    const payload = this.buildSelectionPayload(
      defaultPreset,
      startMs,
      endMs,
      defaultTz,
    );
    this.rangeReset.emit(payload);
  }

  /** Cancels staged edits, reverts to committed state, and closes the popover. */
  onCancel(event?: Event): void {
    event?.stopPropagation();
    this.syncStagedFromCommitted();
    this.closePopover();
    this.rangeCanceled.emit();
  }

  /** Validates and commits the staged selection, emitting `rangeApplied`. */
  onApply(event?: Event): void {
    event?.stopPropagation();
    if (this.validationError() !== null) {
      return;
    }
    this.commitStagedSelection();
  }

  private commitStagedSelection(): void {
    const sMs = this.stagedStartMs();
    const eMs = this.stagedEndMs();
    if (
      sMs === null ||
      eMs === null ||
      !Number.isFinite(sMs) ||
      !Number.isFinite(eMs) ||
      sMs >= eMs
    ) {
      return;
    }

    const preset = this.stagedPreset();
    const tz = this.stagedTimezone();

    this.activePreset.set(preset);
    this.timezone.set(tz);
    if (preset === 'custom') {
      this.customStartMs.set(sMs);
      this.customEndMs.set(eMs);
    } else {
      this.customStartMs.set(null);
      this.customEndMs.set(null);
    }

    const payload = this.buildSelectionPayload(preset, sMs, eMs, tz);
    this.rangeApplied.emit(payload);
    if (!this.inline()) {
      this.closePopover();
    }
  }

  private buildSelectionPayload(
    preset: string,
    startMs: number,
    endMs: number,
    timezone: RackTimezoneMode,
  ): RackTimeRangeSelection {
    const diffMinutes = Math.max(0, Math.round((endMs - startMs) / 60000));
    const durationHours = Math.floor(diffMinutes / 60);
    const durationMinutes = diffMinutes % 60;
    return {
      preset,
      startMs,
      endMs,
      timezone,
      formattedSummary: this.committedSummaryLabel(),
      durationHours,
      durationMinutes,
    };
  }

  private to24Hour(hour12: number, period: 'AM' | 'PM'): number {
    let h = hour12 % 12;
    if (period === 'PM') {
      h += 12;
    }
    return h;
  }
}
