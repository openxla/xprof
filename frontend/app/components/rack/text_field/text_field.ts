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
  ElementRef,
  input,
  model,
  output,
  viewChild,
} from '@angular/core';
import {MatIconModule} from '@angular/material/icon';

/** Visual variant for `<rack-text-field>`. */
export type TextFieldVariant = 'outlined' | 'filled';
/** Supported native `<input type>` values for `<rack-text-field>`. */
export type TextFieldType =
  | 'text'
  | 'password'
  | 'email'
  | 'number'
  | 'search'
  | 'tel'
  | 'url';

/** Detail payload emitted by `<rack-text-field>` on input/change events. */
export interface RackTextFieldInputEventDetail {
  value: string;
}

/** Detail payload emitted by `<rack-search-bar>` on search queries. */
export interface RackSearchEventDetail {
  query: string;
}

let nextTextFieldId = 0;

/**
 * Level 1 primitive text field component for compact forms and parameter inputs.
 */
@Component({
  selector: 'rack-text-field',
  standalone: true,
  imports: [],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./text_field.scss'],
  host: {
    '[attr.data-density]': 'density()',
    '[attr.disabled]': 'disabled() ? "" : null',
    '[attr.aria-label]': 'null',
  },
  template: `
    <div
      class="rack-text-field-container"
      [class.outlined]="variant() === 'outlined'"
      [class.filled]="variant() === 'filled'"
      [class.disabled]="disabled()"
      [class.error]="error()">
      @if (label()) {
        <label class="rack-field-label" [attr.for]="inputId">{{ label() }}</label>
      }
      <div class="rack-input-wrapper">
        <ng-content select="[slot=leading-icon],[leading-icon]"></ng-content>
        @if (effectivePrefixText()) {
          <span class="affix prefix">{{ effectivePrefixText() }}</span>
        }
        <input
          [id]="inputId"
          [type]="type()"
          [value]="value()"
          [placeholder]="placeholder()"
          [disabled]="disabled()"
          [required]="required()"
          [attr.aria-label]="ariaLabel() || null"
          [attr.aria-invalid]="error() ? 'true' : null"
          [attr.aria-describedby]="describedById()"
          (input)="onInput($event)"
          (change)="onChange($event)" />
        @if (effectiveSuffixText()) {
          <span class="affix suffix">{{ effectiveSuffixText() }}</span>
        }
        <ng-content select="[slot=trailing-icon],[trailing-icon]"></ng-content>
      </div>
      @if (error() && effectiveErrorText()) {
        <span class="error-text" [id]="errorId">{{ effectiveErrorText() }}</span>
      } @else if (effectiveSupportingText()) {
        <span class="supporting-text" [id]="supportingId">{{ effectiveSupportingText() }}</span>
      }
    </div>
  `,
})
export class RackTextField {
  readonly inputId = `rack-text-field-input-${nextTextFieldId++}`;
  readonly errorId = `${this.inputId}-error`;
  readonly supportingId = `${this.inputId}-supporting`;
  readonly density = input<'comfortable' | 'compact'>('compact');
  readonly value = model<string>('');
  readonly label = input<string>('');
  readonly ariaLabel = input<string | null>(null, {alias: 'aria-label'});
  readonly placeholder = input<string>('');
  readonly type = input<TextFieldType>('text');
  readonly variant = input<TextFieldVariant>('outlined');
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly required = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly error = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  readonly errorText = input<string>('');
  readonly errorTextKebab = input<string>('', {alias: 'error-text'});
  readonly effectiveErrorText = computed(
    () => this.errorText() || this.errorTextKebab() || '',
  );

  readonly supportingText = input<string>('');
  readonly supportingTextKebab = input<string>('', {alias: 'supporting-text'});
  readonly effectiveSupportingText = computed(
    () => this.supportingText() || this.supportingTextKebab() || '',
  );

  readonly describedById = computed<string | null>(() => {
    if (this.error() && this.effectiveErrorText()) {
      return this.errorId;
    }
    if (this.effectiveSupportingText()) {
      return this.supportingId;
    }
    return null;
  });

  readonly prefixText = input<string>('');
  readonly prefixTextKebab = input<string>('', {alias: 'prefix-text'});
  readonly effectivePrefixText = computed(
    () => this.prefixText() || this.prefixTextKebab() || '',
  );

  readonly suffixText = input<string>('');
  readonly suffixTextKebab = input<string>('', {alias: 'suffix-text'});
  readonly effectiveSuffixText = computed(
    () => this.suffixText() || this.suffixTextKebab() || '',
  );

  readonly rackInput = output<RackTextFieldInputEventDetail>();
  readonly rackChange = output<RackTextFieldInputEventDetail>();

  onInput(event: Event) {
    const target = event.target as HTMLInputElement;
    this.value.set(target.value);
    this.rackInput.emit({value: target.value});
  }

  onChange(event: Event) {
    const target = event.target as HTMLInputElement;
    this.value.set(target.value);
    this.rackChange.emit({value: target.value});
  }
}

/**
 * Compact search bar tailored for table filtering, log queries, and regex search.
 */
@Component({
  selector: 'rack-search-bar',
  standalone: true,
  imports: [MatIconModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./text_field.scss'],
  host: {
    '[attr.data-density]': 'density()',
    '[attr.disabled]': 'disabled() ? "" : null',
    '[attr.aria-label]': 'null',
  },
  template: `
    <div class="rack-search-bar" [class.disabled]="disabled()">
      <mat-icon class="search-icon" aria-hidden="true">search</mat-icon>
      <input
        #searchInput
        type="search"
        [value]="value()"
        [placeholder]="placeholder()"
        [disabled]="disabled()"
        [attr.aria-label]="ariaLabel() || null"
        (input)="onInput($event)" />
      @if (value()) {
        <button
          type="button"
          class="clear-btn"
          aria-label="Clear search"
          [disabled]="disabled()"
          (click)="onClear($event)">
          <mat-icon class="clear-icon" aria-hidden="true">close</mat-icon>
        </button>
      }
    </div>
  `,
})
export class RackSearchBar {
  private readonly searchInputRef =
    viewChild<ElementRef<HTMLInputElement>>('searchInput');

  readonly density = input<'comfortable' | 'compact'>('compact');
  readonly value = model<string>('');
  readonly placeholder = input<string>('Filter or search...');
  readonly ariaLabel = input<string | null>(null, {alias: 'aria-label'});
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  readonly rackSearch = output<RackSearchEventDetail>();
  readonly rackClear = output<void>();

  onInput(event: Event) {
    const target = event.target as HTMLInputElement;
    this.value.set(target.value);
    this.rackSearch.emit({query: target.value});
  }

  onClear(event: MouseEvent) {
    if (this.disabled()) {
      return;
    }
    event.stopPropagation();
    this.value.set('');
    this.rackSearch.emit({query: ''});
    this.rackClear.emit();
    this.searchInputRef()?.nativeElement.focus();
  }
}
