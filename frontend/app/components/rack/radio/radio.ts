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
  output,
} from '@angular/core';
import {MatRadioChange, MatRadioModule} from '@angular/material/radio';

/** Detail payload emitted by `<rack-radio>` on selection changes. */
export interface RackRadioChangeEventDetail {
  checked: boolean;
  value: string;
}

let nextRackRadioId = 0;

/**
 * Level 1 primitive selection radio button component.
 * Allows users to select a single option from a set.
 *
 * Standalone usage: pass a shared non-empty `name` to mutually exclusive
 * `<rack-radio>` instances (omitting `name` assigns a unique per-instance
 * fallback name so unrelated radios do not collide). Do not wrap `<rack-radio>`
 * inside `<mat-radio-group>`, because `<mat-radio-button>` lives in the view
 * template and is not discovered by `<mat-radio-group>`'s content query.
 */
@Component({
  selector: 'rack-radio',
  standalone: true,
  imports: [MatRadioModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./radio.scss'],
  host: {
    '[attr.aria-label]': 'null',
  },
  template: `
    <!-- Bind [name] before [checked] so MatRadioButton notifies the right group. -->
    <mat-radio-button
      [name]="effectiveName()"
      [checked]="checked()"
      [disabled]="disabled()"
      [required]="required()"
      [value]="value()"
      [aria-label]="ariaLabel()"
      (change)="onChange($event)">
      <ng-content></ng-content>
    </mat-radio-button>
  `,
})
export class RackRadio {
  private readonly fallbackName = `rack-radio-${nextRackRadioId++}`;

  readonly checked = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly required = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly name = input<string>('');
  readonly effectiveName = computed(() => this.name() || this.fallbackName);
  readonly value = input<string>('on');
  readonly ariaLabel = input<string | null>(null, {alias: 'aria-label'});

  readonly change = output<string>();
  readonly rackChange = output<RackRadioChangeEventDetail>();

  onChange(event: MatRadioChange) {
    this.change.emit(event.value);
    this.rackChange.emit({
      checked: true,
      value: event.value,
    });
  }
}
