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
 * RackValueChip (`<rack-value-chip>`):
 * Static, non-interactive inline chip that marks an exact identifier token
 * (op name, register, buffer, shape) inside dense telemetry rows.
 *
 * Typography rule: the chip's shape (hairline border + low surface fill), not
 * a monospace font, signals "exact token". Text uses the proportional
 * `--mat-sys-label-small` scale so chips can sit on the same line as sans
 * measurements without breaking the baseline or x-height.
 *
 * Variants:
 * - `current`: emphasized outline + medium weight for the active token in a
 *   sequence (e.g. the leaf op at the end of a scope trail).
 * - `dropdown`: trailing `arrow_drop_down` glyph for chips that open a menu
 *   (e.g. a collapsed `… 17` scope segment). The chip itself stays static;
 *   wrap it in a native `<button>` that owns the menu trigger and focus.
 */
@Component({
  selector: 'rack-value-chip',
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
  /** Optional muted qualifier rendered after a `·` separator (e.g. `vreg · out`). */
  readonly meta = input<string>('');
  /** Optional multiplicity rendered as `×N` when greater than 1 (or >= 1 when `showCountOne` is true). */
  readonly count = input<number>(0);
  /** When true, also renders `×1` when `count() === 1` (e.g. in 8-unit instruction count grids). */
  readonly showCountOne = input(false, {transform: booleanAttribute});
  /** When true, renders the chip in a muted dashed inactive state (e.g. 0-instruction hardware lane). */
  readonly inactive = input(false, {transform: booleanAttribute});
  /** When true, emphasizes the chip as the current / active token in a sequence. */
  readonly current = input(false, {transform: booleanAttribute});
  /** When true, renders a trailing dropdown glyph signalling that the chip opens a menu. */
  readonly dropdown = input(false, {transform: booleanAttribute});
  /** Optional native tooltip (e.g. full untruncated identifier). */
  readonly title = input<string>('');
}
