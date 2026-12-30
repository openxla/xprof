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
} from '@angular/core';

/** Semantic color variant for RackBadge. */
export type BadgeVariant =
  | 'primary'
  | 'error'
  | 'warning'
  | 'success'
  | 'info'
  | 'neutral';

/** Visual container style for RackBadge. */
export type BadgeStyleType = 'tonal' | 'filled' | 'outlined';

/**
 * Badge component displays small numerical counts, compact status/feature text (e.g. "Beta", "New"),
 * or status dots.
 * Supports standalone rendering or anchoring over slotted icons/buttons.
 */
@Component({
  selector: 'rack-badge',
  standalone: true,
  imports: [],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./badge.scss'],
  host: {
    '[attr.variant]': 'variant()',
    '[attr.style-type]': 'effectiveStyleType()',
    '[attr.anchor]': 'anchor() ? "" : null',
    '[attr.dot]': 'dot() ? "" : null',
    '[class.has-text]': 'isTextBadge()',
  },
  template: `
    <ng-content></ng-content>
    <span
      class="badge"
      part="badge"
      [attr.role]="ariaLabel() ? 'img' : null"
      [attr.aria-label]="ariaLabel() || null">
      {{ formattedValue() }}
    </span>
  `,
})
export class RackBadge {
  readonly variant = input<BadgeVariant>('error');
  readonly styleType = input<BadgeStyleType | undefined>(undefined);
  readonly styleTypeKebab = input<BadgeStyleType | undefined>(undefined, {
    alias: 'style-type',
  });
  readonly text = input<string>('');
  readonly value = input<number | undefined>(undefined);
  readonly max = input<number>(99);
  readonly dot = input<boolean, unknown>(false, {transform: booleanAttribute});
  readonly anchor = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  readonly isTextBadge = computed(() => !!this.text() && !this.dot());

  readonly effectiveStyleType = computed<BadgeStyleType>(() => {
    const explicit = this.styleTypeKebab() ?? this.styleType();
    if (explicit) {
      return explicit;
    }
    // Smart defaults based on content type:
    // Text badges (e.g. Beta, New) default to 'tonal'.
    // Numeric counts and indicator dots default to 'filled'.
    return this.isTextBadge() ? 'tonal' : 'filled';
  });

  readonly formattedValue = computed(() => {
    if (this.dot()) {
      return '';
    }
    if (this.text()) {
      return this.text();
    }
    const val = this.value();
    if (val === undefined) {
      return '';
    }
    if (val > this.max()) {
      return `${this.max()}+`;
    }
    return `${val}`;
  });

  readonly ariaLabel = computed(() => {
    if (this.dot()) {
      return 'Status indicator';
    }
    if (this.text()) {
      return this.text();
    }
    if (this.value() !== undefined) {
      return `${this.value()}`;
    }
    return '';
  });
}
