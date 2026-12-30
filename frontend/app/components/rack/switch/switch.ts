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
import {
  MatSlideToggleChange,
  MatSlideToggleModule,
} from '@angular/material/slide-toggle';

/** Detail payload emitted by `<rack-switch>` on toggle changes. */
export interface RackSwitchChangeEventDetail {
  selected: boolean;
}

/**
 * Level 1 primitive selection switch component.
 * Allows users to toggle a single state or setting on/off.
 */
@Component({
  selector: 'rack-switch',
  standalone: true,
  imports: [MatSlideToggleModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./switch.scss'],
  host: {
    '[attr.aria-label]': 'null',
    '[attr.aria-labelledby]': 'null',
    '[attr.aria-describedby]': 'null',
  },
  template: `
    <mat-slide-toggle
      [checked]="selected()"
      [disabled]="disabled()"
      [required]="required()"
      [name]="name()"
      [hideIcon]="hideIcon()"
      [aria-label]="ariaLabel()"
      [aria-labelledby]="ariaLabelledby()"
      (change)="onToggle($event)">
      <ng-content></ng-content>
    </mat-slide-toggle>
  `,
})
export class RackSwitch {
  private readonly elementRef = inject<ElementRef<HTMLElement>>(ElementRef);
  private lastAppliedDescribedbyTokens: string[] = [];

  readonly selected = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly required = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly name = input<string | null>(null);
  readonly hideIcon = input<boolean, unknown>(true, {
    transform: booleanAttribute,
  });
  readonly ariaLabel = input<string | null>(null, {alias: 'aria-label'});
  readonly ariaLabelledby = input<string | null>(null, {
    alias: 'aria-labelledby',
  });
  readonly ariaDescribedby = input<string | null>(null, {
    alias: 'aria-describedby',
  });
  readonly change = output<boolean>();
  readonly selectedChange = output<boolean>();
  readonly rackChange = output<RackSwitchChangeEventDetail>();

  constructor() {
    // Merge aria-describedby tokens onto the native switch button so omitted
    // values never render aria-describedby="" while preserving externally
    // managed IDs such as CDK AriaDescriber tooltip references.
    afterRenderEffect(() => {
      const nextTokens = (this.ariaDescribedby() ?? '')
        .trim()
        .split(/\s+/)
        .filter((token) => token.length > 0);
      const buttonEl = this.elementRef.nativeElement.querySelector<HTMLElement>(
        'button[role="switch"]',
      );
      if (!buttonEl) {
        return;
      }
      const prevSet = new Set(this.lastAppliedDescribedbyTokens);
      const existingAttr = buttonEl.getAttribute('aria-describedby') ?? '';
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
          buttonEl.setAttribute('aria-describedby', mergedValue);
        }
      } else if (buttonEl.hasAttribute('aria-describedby')) {
        buttonEl.removeAttribute('aria-describedby');
      }
    });
  }

  onToggle(event: MatSlideToggleChange) {
    this.change.emit(event.checked);
    this.selectedChange.emit(event.checked);
    this.rackChange.emit({selected: event.checked});
  }
}
