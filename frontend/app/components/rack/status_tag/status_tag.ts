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

/** Semantic color variant for RackStatusTag. */
export type TagVariant = 'success' | 'warning' | 'error' | 'info' | 'neutral';
/** Visual container style for RackStatusTag. */
export type TagStyleType = 'tonal' | 'outlined' | 'filled';
/** Density size preset for status tags (`micro` collapses height for 24px table rows). */
export type TagSize = 'default' | 'micro';

/**
 * Status Tag component displays concise semantic status indicators.
 * Supports leading dot indicators, slotted icons, and 3 visual styles.
 */
@Component({
  selector: 'rack-status-tag',
  standalone: true,
  imports: [],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./status_tag.scss'],
  host: {
    '[attr.variant]': 'variant()',
    '[attr.style-type]': 'effectiveStyleType()',
    '[attr.size]': 'size()',
    '[class.has-dot]': 'dot()',
  },
  template: `
    <span class="status-tag" part="container">
      @if (dot()) {
        <span class="status-dot" part="dot"></span>
      }
      <span class="status-icon-slot">
        <ng-content select="[slot=icon],[icon]"></ng-content>
      </span>
      <span class="status-label" part="label">
        @if (text()) {
          {{ text() }}
        }
        <ng-content></ng-content>
      </span>
    </span>
  `,
})
export class RackStatusTag {
  readonly variant = input<TagVariant>('info');
  readonly styleType = input<TagStyleType>('tonal');
  readonly styleTypeKebab = input<TagStyleType | undefined>(undefined, {
    alias: 'style-type',
  });
  readonly effectiveStyleType = computed(
    () => this.styleTypeKebab() ?? this.styleType(),
  );
  readonly text = input<string>('');
  readonly size = input<TagSize>('default');
  readonly dot = input<boolean, unknown>(false, {transform: booleanAttribute});
}
