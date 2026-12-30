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
  ChangeDetectionStrategy,
  Component,
  computed,
  input,
  output,
} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {MatIconModule} from '@angular/material/icon';
import {MatTooltipModule} from '@angular/material/tooltip';

/**
 * Toolbar icon button that toggles between light and dark themes.
 *
 * Kept standalone so `MatButtonModule` does not alter the legacy menu toggle
 * button in `MainPage`.
 */
@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  standalone: true,
  selector: 'dark-mode-toggle',
  imports: [MatButtonModule, MatIconModule, MatTooltipModule],
  styleUrl: './dark_mode_toggle.scss',
  template: `
    <button
      type="button"
      mat-icon-button
      data-test-id="dark-mode-toggle"
      aria-label="Dark mode"
      [attr.aria-pressed]="isDark()"
      [matTooltip]="tooltip()"
      (click)="toggled.emit()">
      <mat-icon>{{icon()}}</mat-icon>
    </button>
  `,
})
export class DarkModeToggle {
  readonly isDark = input.required<boolean>();
  readonly toggled = output<void>();

  protected readonly tooltip = computed(() =>
    this.isDark() ? 'Switch to light mode' : 'Switch to dark mode',
  );
  protected readonly icon = computed(() =>
    this.isDark() ? 'light_mode' : 'dark_mode',
  );
}
