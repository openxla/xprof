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
  input,
} from '@angular/core';
import {MatIconModule} from '@angular/material/icon';

/**
 * Static, non-interactive inline chip (`<rack-value-chip>`) that marks an exact
 * identifier token (op name, register, buffer, shape) in dense telemetry rows.
 *
 * Uses proportional `--mat-sys-label-small` typography so chips align on the
 * same baseline as surrounding sans-serif measurements. Wrap `<rack-value-chip>`
 * in a native `<button>` when `dropdown` is enabled to handle menu focus.
 */
@Component({
  selector: 'rack-value-chip',
  standalone: true,
  imports: [MatIconModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./value_chip.scss'],
  host: {
    'class': 'rack-value-chip',
    '[class.inactive]': 'inactive()',
    '[class.current]': 'current()',
    '[class.has-dropdown]': 'dropdown()',
    '[attr.title]': 'title() || null',
  },
  template: `
    <span class="value-chip-label">{{ label() }}</span>
    @if (meta()) {
      <span class="value-chip-meta">· {{ meta() }}</span>
    }
    @if (count() > 1 || (showCountOne() && count() === 1)) {
      <span class="value-chip-count">×{{ count().toLocaleString('en-US') }}</span>
    }
    @if (dropdown()) {
      <mat-icon class="value-chip-dropdown-icon" aria-hidden="true">arrow_drop_down</mat-icon>
    }
  `,
})
export class RackValueChip {
  /** Exact identifier text (e.g. `%v63`, `#alloc202`, `vadd.f32`). */
  readonly label = input.required<string>();
  /** Optional muted qualifier rendered after `·` (e.g. `vreg · out`). */
  readonly meta = input<string>('');
  /** Optional multiplicity rendered as `×N` when > 1 (or >= 1 with `showCountOne`). */
  readonly count = input<number>(0);
  /** Also renders `×1` when `count() === 1` (e.g. in instruction count grids). */
  readonly showCountOne = input(false, {transform: booleanAttribute});
  /** Renders the chip in a muted dashed inactive state. */
  readonly inactive = input(false, {transform: booleanAttribute});
  /** Emphasizes the chip as the current or active token in a sequence. */
  readonly current = input(false, {transform: booleanAttribute});
  /** Renders a trailing dropdown glyph indicating that a parent trigger opens a menu. */
  readonly dropdown = input(false, {transform: booleanAttribute});
  /** Optional native tooltip (e.g. full untruncated identifier). */
  readonly title = input<string>('');
}
