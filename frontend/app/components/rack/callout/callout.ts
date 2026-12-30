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
  forwardRef,
  input,
  model,
  output,
} from '@angular/core';
import {MatIconModule} from '@angular/material/icon';
import {BUTTON_COLOR_CONTEXT, ButtonColorContext} from '../button/button';

/** Semantic color variant for a callout banner. */
export type CalloutVariant = 'info' | 'warning' | 'error' | 'success';
/** Density tier for callout padding, typography, and icon sizing. */
export type CalloutDensity = 'comfortable' | 'compact' | 'micro';

/**
 * Callout component displays informational, warning, error or success messages.
 */
@Component({
  selector: 'rack-callout',
  standalone: true,
  imports: [MatIconModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./callout.scss'],
  providers: [
    {
      provide: BUTTON_COLOR_CONTEXT,
      useExisting: forwardRef(() => RackCallout),
    },
  ],
  host: {
    '[attr.variant]': 'variant()',
    '[attr.density]': 'density()',
    '[class.callout-outlined]': 'outlined()',
    '[style.display]': 'dismissed() ? "none" : "block"',
  },
  template: `
    @if (!dismissed()) {
      <div
        class="rack-callout callout-{{ variant() }}"
        [class.callout-outlined]="outlined()">
        <mat-icon class="callout-icon" aria-hidden="true">{{ icon() }}</mat-icon>

        <div class="callout-content">
          <ng-content></ng-content>
        </div>

        <div class="callout-actions">
          <ng-content select="[slot=actions],[actions]"></ng-content>
        </div>

        @if (dismissible()) {
          <button
            type="button"
            class="close-button"
            aria-label="Dismiss"
            (click)="dismiss()">
            <mat-icon class="close-icon" aria-hidden="true">close</mat-icon>
          </button>
        }
      </div>
    }
  `,
})
export class RackCallout implements ButtonColorContext {
  readonly variant = input<CalloutVariant>('info');
  readonly density = input<CalloutDensity>('compact');
  readonly icon = input<string>('info');
  readonly dismissible = input<boolean, unknown>(true, {
    transform: booleanAttribute,
  });
  readonly outlined = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly dismissed = model<boolean>(false);

  readonly dismissedEvent = output<void>({alias: 'dismissed'});

  dismiss() {
    this.dismissed.set(true);
    this.dismissedEvent.emit();
  }
}
