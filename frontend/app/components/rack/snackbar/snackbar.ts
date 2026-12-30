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
  effect,
  input,
  model,
  numberAttribute,
  output,
} from '@angular/core';
import {MatRippleModule} from '@angular/material/core';
import {MatIconModule} from '@angular/material/icon';

/**
 * Snackbar layout variants.
 *
 * - `inline`: message and actions share one row.
 * - `stacked`: the action sits on its own row under the message.
 */
export type SnackbarLayout = 'inline' | 'stacked';

/**
 * Snackbar: a brief, low-priority message about a process the app has
 * performed or will perform. It appears on an inverse surface near the bottom
 * of the viewport, does not interrupt the user, and can auto-dismiss.
 *
 * Follows the Material 3 snackbar specification (inline/stacked layout,
 * single/multi-line text, optional text action and close affordance).
 */
@Component({
  selector: 'rack-snackbar',
  standalone: true,
  imports: [MatIconModule, MatRippleModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./snackbar.scss'],
  host: {
    'role': 'status',
    'aria-live': 'polite',
    '[attr.layout]': 'layout()',
    '[attr.data-open]': 'open()',
  },
  template: `
    @if (open()) {
      <div
        class="rack-snackbar"
        [class.snackbar-stacked]="layout() === 'stacked'"
        [class.snackbar-has-action]="!!actionLabel()"
        [class.snackbar-has-close]="dismissible()">
        <div class="snackbar-label">
          <ng-content></ng-content>
        </div>

        @if (actionLabel() || dismissible()) {
          <div class="snackbar-actions">
            @if (actionLabel()) {
              <button
                type="button"
                class="snackbar-action"
                matRipple
                [matRippleColor]="'color-mix(in srgb, currentColor 10%, transparent)'"
                (click)="triggerAction()">
                {{ actionLabel() }}
              </button>
            }
            @if (dismissible()) {
              <button
                type="button"
                class="snackbar-close"
                [attr.aria-label]="closeLabel()"
                (click)="dismiss()">
                <span
                  class="snackbar-close-container"
                  matRipple
                  [matRippleCentered]="true"
                  [matRippleColor]="'color-mix(in srgb, currentColor 10%, transparent)'">
                  <mat-icon class="snackbar-close-icon" aria-hidden="true">close</mat-icon>
                </span>
              </button>
            }
          </div>
        }
      </div>
    }
  `,
})
export class RackSnackbar {
  /** Label of the optional text action. Empty hides it. */
  readonly actionLabel = input<string>('');
  /** Shows the trailing close affordance. */
  readonly dismissible = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  /** Inline or stacked layout configuration. */
  readonly layout = input<SnackbarLayout>('inline');
  /** Auto-dismiss delay in ms. `0` keeps the snackbar open until dismissed. */
  readonly duration = input<number, unknown>(0, {transform: numberAttribute});
  /** Accessible label for the close affordance. */
  readonly closeLabel = input<string>('Dismiss');
  /** Two-way visibility state. */
  readonly open = model<boolean>(true);

  /** Emits when the action is clicked (the snackbar then closes). */
  readonly action = output<void>();
  /** Emits whenever the snackbar closes (action, close button or timeout). */
  readonly dismissed = output<void>();

  constructor() {
    effect((onCleanup) => {
      const ms = this.duration();
      if (!this.open() || !Number.isFinite(ms) || ms <= 0) {
        return;
      }
      const timer = setTimeout(() => {
        this.close();
      }, ms);
      onCleanup(() => {
        clearTimeout(timer);
      });
    });
  }

  triggerAction() {
    this.action.emit();
    this.close();
  }

  dismiss() {
    this.close();
  }

  private close() {
    if (!this.open()) {
      return;
    }
    this.open.set(false);
    this.dismissed.emit();
  }
}
