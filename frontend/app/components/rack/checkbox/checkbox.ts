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
  afterRenderEffect,
  booleanAttribute,
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  inject,
  input,
  output,
} from '@angular/core';
import {MatCheckboxChange, MatCheckboxModule} from '@angular/material/checkbox';

/** Size tier for `<rack-checkbox>`: `comfortable` (18px), `compact` (16px), or `micro` (14px). */
export type CheckboxSize = 'micro' | 'compact' | 'comfortable';

/** Detail payload emitted by `<rack-checkbox>` on selection changes. */
export interface RackCheckboxChangeEventDetail {
  checked: boolean;
  indeterminate: boolean;
  value?: string;
}

/**
 * Level 1 primitive selection checkbox component.
 * Supports checked, unchecked, and indeterminate states across 3 size tiers
 * (`comfortable` 18px, `compact` 16px default, and `micro` 14px).
 */
@Component({
  selector: 'rack-checkbox',
  standalone: true,
  imports: [MatCheckboxModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./checkbox.scss'],
  host: {
    '[attr.size]': 'size()',
    '[attr.aria-label]': 'null',
    '[attr.aria-labelledby]': 'null',
    '[attr.aria-describedby]': 'null',
  },
  template: `
    <mat-checkbox
      [checked]="checked()"
      [indeterminate]="indeterminate()"
      [disabled]="disabled()"
      [required]="required()"
      [value]="value()"
      [name]="name()"
      [aria-label]="ariaLabel() ?? ''"
      [aria-labelledby]="ariaLabelledby()"
      (change)="onChange($event)"
      (indeterminateChange)="indeterminateChange.emit($event)">
      <ng-content></ng-content>
    </mat-checkbox>
  `,
})
export class RackCheckbox {
  private readonly elementRef = inject<ElementRef<HTMLElement>>(ElementRef);
  private lastAppliedDescribedbyTokens: string[] = [];

  readonly size = input<CheckboxSize>('compact');
  readonly checked = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly indeterminate = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly required = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly value = input<string>('on');
  readonly name = input<string>('');
  readonly ariaLabel = input<string | null>(null, {alias: 'aria-label'});
  readonly ariaLabelledby = input<string | null>(null, {
    alias: 'aria-labelledby',
  });
  readonly ariaDescribedby = input<string | null>(null, {
    alias: 'aria-describedby',
  });

  readonly change = output<boolean>();
  readonly checkedChange = output<boolean>();
  readonly indeterminateChange = output<boolean>();
  readonly rackChange = output<RackCheckboxChangeEventDetail>();

  constructor() {
    // Merge aria-describedby tokens onto the native input so omitted values
    // never render aria-describedby="" while preserving externally managed IDs
    // such as CDK AriaDescriber tooltip references.
    afterRenderEffect(() => {
      const nextTokens = (this.ariaDescribedby() ?? '')
        .trim()
        .split(/\s+/)
        .filter((token) => token.length > 0);
      const inputEl = this.elementRef.nativeElement.querySelector<HTMLElement>(
        'input[type="checkbox"]',
      );
      if (!inputEl) {
        return;
      }
      const prevSet = new Set(this.lastAppliedDescribedbyTokens);
      const existingAttr = inputEl.getAttribute('aria-describedby') ?? '';
      const existingTokens = existingAttr
        .trim()
        .split(/\s+/)
        .filter((token) => token.length > 0 && !prevSet.has(token));
      const mergedTokens = [...existingTokens];
      for (const token of nextTokens) {
        if (!mergedTokens.includes(token)) {
          mergedTokens.push(token);
        }
      }
      this.lastAppliedDescribedbyTokens = nextTokens;
      if (mergedTokens.length > 0) {
        const mergedValue = mergedTokens.join(' ');
        if (existingAttr !== mergedValue) {
          inputEl.setAttribute('aria-describedby', mergedValue);
        }
      } else if (inputEl.hasAttribute('aria-describedby')) {
        inputEl.removeAttribute('aria-describedby');
      }
    });
  }

  onChange(event: MatCheckboxChange) {
    this.change.emit(event.checked);
    this.checkedChange.emit(event.checked);
    this.rackChange.emit({
      checked: event.checked,
      indeterminate: false,
      value: this.value(),
    });
  }
}
