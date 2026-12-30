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

import {NgTemplateOutlet} from '@angular/common';
import {
  booleanAttribute,
  ChangeDetectionStrategy,
  Component,
  computed,
  effect,
  inject,
  InjectionToken,
  input,
  isDevMode,
  OnInit,
  output,
  signal,
  Signal,
  untracked,
} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {MatRippleModule} from '@angular/material/core';
import {MatIconModule} from '@angular/material/icon';
import {MatMenuModule, MatMenuPanel} from '@angular/material/menu';

/** Visual emphasis variants supported by Component Rack buttons. */
export type ButtonVariant =
  | 'filled'
  | 'outlined'
  | 'text'
  | 'tonal'
  | 'elevated';
/** Density scales supported by Component Rack buttons. */
export type ButtonSize = 'micro' | 'compact' | 'comfortable';
/** Semantic color roles supported by Component Rack buttons. */
export type ButtonColor =
  | 'primary'
  | 'neutral'
  | 'error'
  | 'warning'
  | 'info'
  | 'success';

/** Parent color context provided by alert containers to nested buttons. */
export interface ButtonColorContext {
  readonly variant?: Signal<string | undefined>;
  readonly color?: Signal<ButtonColor | undefined>;
}

/** Injection token for inheriting semantic color from a parent container. */
export const BUTTON_COLOR_CONTEXT = new InjectionToken<ButtonColorContext>(
  'BUTTON_COLOR_CONTEXT',
);

/**
 * Level 1 primitive filled button component.
 * Provides high-emphasis primary actions conforming to the 4dp layout grid.
 */
@Component({
  selector: 'rack-filled-button',
  standalone: true,
  imports: [MatButtonModule, NgTemplateOutlet],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./button.scss'],
  host: {
    '[attr.data-color]': 'effectiveColor()',
  },
  template: `
    <ng-template #content>
      <ng-content select="[slot=icon],[icon]"></ng-content>
      <ng-content></ng-content>
    </ng-template>
    @if (href()) {
      <a
        mat-flat-button
        [attr.href]="disabled() ? null : href()"
        [attr.target]="target() || null"
        [attr.rel]="target() === '_blank' ? 'noopener noreferrer' : null"
        [attr.data-color]="effectiveColor()"
        [disabled]="disabled()"
        (click)="handleClick($event)">
        <ng-container [ngTemplateOutlet]="content"></ng-container>
      </a>
    } @else {
      <button
        type="button"
        mat-flat-button
        [attr.data-color]="effectiveColor()"
        [disabled]="disabled()"
        (click)="handleClick($event)">
        <ng-container [ngTemplateOutlet]="content"></ng-container>
      </button>
    }
  `,
})
export class RackFilledButton {
  readonly color = input<ButtonColor | undefined>(undefined);
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly href = input<string>('');
  readonly target = input<string>('');
  readonly trailingIcon = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  private readonly parentColorContext = inject(BUTTON_COLOR_CONTEXT, {
    optional: true,
  });
  readonly effectiveColor = computed<ButtonColor>(() => {
    const explicit = this.color();
    if (explicit) return explicit;
    const parent =
      this.parentColorContext?.color?.() ??
      (this.parentColorContext?.variant?.() as ButtonColor);
    if (
      parent &&
      ['primary', 'error', 'warning', 'info', 'success'].includes(parent)
    ) {
      return parent as ButtonColor;
    }
    return 'primary';
  });

  handleClick(e: MouseEvent): void {
    if (this.disabled()) {
      e.preventDefault();
      e.stopImmediatePropagation();
    }
  }
}

/**
 * Level 1 primitive outlined button component.
 * Provides medium-emphasis secondary actions with border styling.
 */
@Component({
  selector: 'rack-outlined-button',
  standalone: true,
  imports: [MatButtonModule, NgTemplateOutlet],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./button.scss'],
  host: {
    '[attr.data-color]': 'effectiveColor()',
  },
  template: `
    <ng-template #content>
      <ng-content select="[slot=icon],[icon]"></ng-content>
      <ng-content></ng-content>
    </ng-template>
    @if (href()) {
      <a
        mat-stroked-button
        [attr.href]="disabled() ? null : href()"
        [attr.target]="target() || null"
        [attr.rel]="target() === '_blank' ? 'noopener noreferrer' : null"
        [attr.data-color]="effectiveColor()"
        [disabled]="disabled()"
        (click)="handleClick($event)">
        <ng-container [ngTemplateOutlet]="content"></ng-container>
      </a>
    } @else {
      <button
        type="button"
        mat-stroked-button
        [attr.data-color]="effectiveColor()"
        [disabled]="disabled()"
        (click)="handleClick($event)">
        <ng-container [ngTemplateOutlet]="content"></ng-container>
      </button>
    }
  `,
})
export class RackOutlinedButton {
  readonly color = input<ButtonColor | undefined>(undefined);
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly href = input<string>('');
  readonly target = input<string>('');
  readonly trailingIcon = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  private readonly parentColorContext = inject(BUTTON_COLOR_CONTEXT, {
    optional: true,
  });
  readonly effectiveColor = computed<ButtonColor>(() => {
    const explicit = this.color();
    if (explicit) return explicit;
    const parent =
      this.parentColorContext?.color?.() ??
      (this.parentColorContext?.variant?.() as ButtonColor);
    if (
      parent &&
      ['primary', 'error', 'warning', 'info', 'success'].includes(parent)
    ) {
      return parent as ButtonColor;
    }
    return 'primary';
  });

  handleClick(e: MouseEvent): void {
    if (this.disabled()) {
      e.preventDefault();
      e.stopImmediatePropagation();
    }
  }
}

/**
 * Level 1 primitive text button component.
 * Provides low-emphasis contextual actions inside alert containers and toolbars.
 */
@Component({
  selector: 'rack-text-button',
  standalone: true,
  imports: [MatButtonModule, NgTemplateOutlet],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./button.scss'],
  host: {
    '[attr.data-color]': 'effectiveColor()',
  },
  template: `
    <ng-template #content>
      <ng-content select="[slot=icon],[icon]"></ng-content>
      <ng-content></ng-content>
    </ng-template>
    @if (href()) {
      <a
        mat-button
        [attr.href]="disabled() ? null : href()"
        [attr.target]="target() || null"
        [attr.rel]="target() === '_blank' ? 'noopener noreferrer' : null"
        [attr.data-color]="effectiveColor()"
        [disabled]="disabled()"
        (click)="handleClick($event)">
        <ng-container [ngTemplateOutlet]="content"></ng-container>
      </a>
    } @else {
      <button
        type="button"
        mat-button
        [attr.data-color]="effectiveColor()"
        [disabled]="disabled()"
        (click)="handleClick($event)">
        <ng-container [ngTemplateOutlet]="content"></ng-container>
      </button>
    }
  `,
})
export class RackTextButton {
  readonly color = input<ButtonColor | undefined>(undefined);
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly href = input<string>('');
  readonly target = input<string>('');
  readonly trailingIcon = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  private readonly parentColorContext = inject(BUTTON_COLOR_CONTEXT, {
    optional: true,
  });
  readonly effectiveColor = computed<ButtonColor>(() => {
    const explicit = this.color();
    if (explicit) return explicit;
    const parent =
      this.parentColorContext?.color?.() ??
      (this.parentColorContext?.variant?.() as ButtonColor);
    if (
      parent &&
      ['primary', 'error', 'warning', 'info', 'success'].includes(parent)
    ) {
      return parent as ButtonColor;
    }
    return 'primary';
  });

  handleClick(e: MouseEvent): void {
    if (this.disabled()) {
      e.preventDefault();
      e.stopImmediatePropagation();
    }
  }
}

/**
 * Unified Level 1 button component supporting all M3 variants, density scales,
 * leading/trailing icons, icon-only mode, and dropdown trigger carets.
 * Uses a single root button element to prevent Angular embedded-view <ng-content> projection loss.
 */
@Component({
  selector: 'rack-button',
  standalone: true,
  imports: [
    MatButtonModule,
    MatIconModule,
    MatRippleModule,
    MatMenuModule,
    NgTemplateOutlet,
  ],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./button.scss'],
  host: {
    '[attr.data-color]': 'effectiveColor()',
    '[attr.data-size]': 'size()',
    '[attr.data-variant]': 'variant()',
    '[class.micro]': 'size() === "micro"',
    '[class.compact]': 'size() === "compact"',
    '[class.comfortable]': 'size() === "comfortable"',
    '[class.icon-only]': 'isIconOnly()',
    '[class.dropdown]': 'dropdown()',
    '[attr.open]': 'dropdown() && isOpen() ? "" : null',
    '[attr.disabled]': 'disabled() ? "" : null',
    // The label belongs on the inner <button>; drop the copy Angular leaves
    // on the host from a static aria-label="..." attribute.
    '[attr.aria-label]': 'null',
  },
  template: `
    <ng-template #btnContent>
      @if (effectiveLeadingIcon() || (isIconOnly() && icon())) {
        <mat-icon
          class="btn-icon"
          [class.leading-icon]="!isIconOnly()"
          aria-hidden="true">{{ effectiveLeadingIcon() || icon() }}</mat-icon>
      }
      <ng-content select="[slot=leading],[slot=icon],[slot=start],[leading]"></ng-content>
      @if (label()) {
        <span class="btn-label">{{ label() }}</span>
      }
      <ng-content></ng-content>
      @if (effectiveTrailingIcon()) {
        <mat-icon class="btn-icon trailing-icon" aria-hidden="true">{{ effectiveTrailingIcon() }}</mat-icon>
      }
      <ng-content select="[slot=trailing],[slot=end],[trailing]"></ng-content>
      @if (dropdown()) {
        <mat-icon class="btn-icon dropdown-caret" aria-hidden="true">{{ effectiveDropdownIcon() }}</mat-icon>
      }
    </ng-template>
    @if (href()) {
      <a
        matRipple
        [matRippleDisabled]="disabled()"
        [matRippleColor]="effectiveRippleColor()"
        class="rack-btn"
        [attr.href]="disabled() ? null : href()"
        [attr.target]="target() || null"
        [attr.rel]="target() === '_blank' ? 'noopener noreferrer' : null"
        [class.variant-filled]="variant() === 'filled'"
        [class.variant-elevated]="variant() === 'elevated'"
        [class.variant-outlined]="variant() === 'outlined'"
        [class.variant-text]="variant() === 'text'"
        [class.variant-tonal]="variant() === 'tonal'"
        [class.tonal-button]="variant() === 'tonal'"
        [class.size-micro]="size() === 'micro'"
        [class.size-compact]="size() === 'compact'"
        [class.size-comfortable]="size() === 'comfortable'"
        [class.is-icon-only]="isIconOnly()"
        [class.has-leading-icon]="!!effectiveLeadingIcon()"
        [class.has-trailing-icon]="!!effectiveTrailingIcon()"
        [class.has-dropdown]="dropdown()"
        [class.open]="isOpen()"
        [attr.data-color]="effectiveColor()"
        [attr.data-variant]="variant()"
        [attr.aria-label]="computedAriaLabel()"
        [attr.aria-disabled]="disabled() ? 'true' : null"
        [attr.disabled]="disabled() ? '' : null"
        (click)="handleClick($event)">
        <ng-container [ngTemplateOutlet]="btnContent"></ng-container>
      </a>
    } @else if (effectiveMatMenu()) {
      <button
        type="button"
        matRipple
        [matRippleDisabled]="disabled()"
        [matRippleColor]="effectiveRippleColor()"
        class="rack-btn"
        [matMenuTriggerFor]="effectiveMatMenu()"
        (menuOpened)="onMenuOpened()"
        (menuClosed)="onMenuClosed()"
        [class.variant-filled]="variant() === 'filled'"
        [class.variant-elevated]="variant() === 'elevated'"
        [class.variant-outlined]="variant() === 'outlined'"
        [class.variant-text]="variant() === 'text'"
        [class.variant-tonal]="variant() === 'tonal'"
        [class.tonal-button]="variant() === 'tonal'"
        [class.size-micro]="size() === 'micro'"
        [class.size-compact]="size() === 'compact'"
        [class.size-comfortable]="size() === 'comfortable'"
        [class.is-icon-only]="isIconOnly()"
        [class.has-leading-icon]="!!effectiveLeadingIcon()"
        [class.has-trailing-icon]="!!effectiveTrailingIcon()"
        [class.has-dropdown]="dropdown()"
        [class.open]="isOpen()"
        [attr.data-color]="effectiveColor()"
        [attr.data-variant]="variant()"
        [attr.aria-label]="computedAriaLabel()"
        [disabled]="disabled()"
        (click)="handleClick($event)">
        <ng-container [ngTemplateOutlet]="btnContent"></ng-container>
      </button>
    } @else {
      <button
        type="button"
        matRipple
        [matRippleDisabled]="disabled()"
        [matRippleColor]="effectiveRippleColor()"
        class="rack-btn"
        [class.variant-filled]="variant() === 'filled'"
        [class.variant-elevated]="variant() === 'elevated'"
        [class.variant-outlined]="variant() === 'outlined'"
        [class.variant-text]="variant() === 'text'"
        [class.variant-tonal]="variant() === 'tonal'"
        [class.tonal-button]="variant() === 'tonal'"
        [class.size-micro]="size() === 'micro'"
        [class.size-compact]="size() === 'compact'"
        [class.size-comfortable]="size() === 'comfortable'"
        [class.is-icon-only]="isIconOnly()"
        [class.has-leading-icon]="!!effectiveLeadingIcon()"
        [class.has-trailing-icon]="!!effectiveTrailingIcon()"
        [class.has-dropdown]="dropdown()"
        [class.open]="isOpen()"
        [attr.data-color]="effectiveColor()"
        [attr.data-variant]="variant()"
        [attr.aria-label]="computedAriaLabel()"
        [disabled]="disabled()"
        (click)="handleClick($event)">
        <ng-container [ngTemplateOutlet]="btnContent"></ng-container>
      </button>
    }
  `,
})
export class RackButton implements OnInit {
  readonly variant = input<ButtonVariant>('filled');
  readonly size = input<ButtonSize>('compact');
  readonly color = input<ButtonColor | undefined>(undefined);
  readonly label = input<string>('');
  readonly icon = input<string>('');

  // Support both camelCase and kebab-case bindings seamlessly
  readonly leadingIcon = input<string>('');
  readonly leadingIconKebab = input<string>('', {alias: 'leading-icon'});

  readonly trailingIcon = input<string>('');
  readonly trailingIconKebab = input<string>('', {alias: 'trailing-icon'});

  readonly dropdown = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly dropdownIcon = input<string>('');
  readonly dropdownIconKebab = input<string>('', {alias: 'dropdown-icon'});

  readonly open = input<boolean, unknown>(false, {transform: booleanAttribute});
  readonly menu = input<
    MatMenuPanel | {matMenu?: Signal<MatMenuPanel> | MatMenuPanel} | undefined
  >(undefined);
  readonly rackMenu = input<
    MatMenuPanel | {matMenu?: Signal<MatMenuPanel> | MatMenuPanel} | undefined
  >(undefined);

  readonly menuOpened = output<void>();
  readonly menuClosed = output<void>();

  private readonly isMenuOpen = signal(false);

  readonly isOpen = computed(() => {
    return Boolean(this.open() || this.isMenuOpen());
  });

  readonly effectiveMatMenu = computed<MatMenuPanel | null>(() => {
    const m = this.rackMenu() || this.menu();
    if (!m) return null;
    const matMenu = (
      m as {readonly matMenu?: Signal<MatMenuPanel> | MatMenuPanel}
    ).matMenu;
    if (matMenu) {
      return typeof matMenu === 'function' ? matMenu() : matMenu;
    }
    return m as MatMenuPanel;
  });

  onMenuOpened(): void {
    this.isMenuOpen.set(true);
    this.menuOpened.emit();
  }

  onMenuClosed(): void {
    this.isMenuOpen.set(false);
    this.menuClosed.emit();
  }

  constructor() {
    // MatMenuTriggerBase.ngOnDestroy disposes the overlay without emitting
    // menuClosed, so reset open state when the trigger branch tears down.
    effect(() => {
      if (
        (this.href() || !this.effectiveMatMenu()) &&
        untracked(this.isMenuOpen)
      ) {
        this.onMenuClosed();
      }
    });
  }
  readonly iconOnly = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly iconOnlyKebab = input<boolean, unknown>(false, {
    alias: 'icon-only',
    transform: booleanAttribute,
  });

  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly href = input<string>('');
  readonly target = input<string>('');
  readonly ariaLabel = input<string>('', {alias: 'aria-label'});

  readonly effectiveLeadingIcon = computed(() => {
    return (
      this.leadingIcon() ||
      this.leadingIconKebab() ||
      (!this.isIconOnly() ? this.icon() : '')
    );
  });

  readonly effectiveTrailingIcon = computed(() => {
    return this.trailingIcon() || this.trailingIconKebab() || '';
  });

  readonly effectiveDropdownIcon = computed(() => {
    return this.dropdownIcon() || this.dropdownIconKebab() || 'arrow_drop_down';
  });

  readonly isIconOnly = computed(() => {
    if (this.iconOnly() || this.iconOnlyKebab()) return true;
    return (
      !!this.icon() &&
      !this.label() &&
      !this.leadingIcon() &&
      !this.leadingIconKebab() &&
      !this.trailingIcon() &&
      !this.trailingIconKebab() &&
      !this.dropdown()
    );
  });

  readonly computedAriaLabel = computed(() => {
    if (this.ariaLabel()) return this.ariaLabel();
    if (this.isIconOnly()) return this.icon();
    return null;
  });

  ngOnInit(): void {
    if (isDevMode() && this.isIconOnly() && !this.ariaLabel()) {
      console.warn(
        `<rack-button icon="${this.icon()}"> has no aria-label, so screen ` +
          `readers announce the icon name. Add aria-label="...".`,
      );
    }
  }

  private readonly parentColorContext = inject(BUTTON_COLOR_CONTEXT, {
    optional: true,
  });
  readonly effectiveColor = computed<ButtonColor>(() => {
    const explicit = this.color();
    if (explicit) return explicit;
    const parent =
      this.parentColorContext?.color?.() ??
      (this.parentColorContext?.variant?.() as ButtonColor);
    if (
      parent &&
      ['primary', 'error', 'warning', 'info', 'success'].includes(parent)
    ) {
      return parent as ButtonColor;
    }
    if (this.variant() === 'text' && this.isIconOnly()) {
      return 'neutral';
    }
    return 'primary';
  });

  readonly effectiveRippleColor = computed(() => {
    const v = this.variant();
    const color = this.effectiveColor();
    if (v === 'filled' || v === 'elevated') {
      if (color === 'neutral') {
        return 'color-mix(in srgb, var(--mat-sys-on-surface) 24%, transparent)';
      }
      if (color === 'error') {
        return 'color-mix(in srgb, var(--mat-sys-on-error) 24%, transparent)';
      }
      if (color === 'warning') {
        return 'color-mix(in srgb, var(--mat-sys-on-warning) 24%, transparent)';
      }
      if (color === 'info') {
        return 'color-mix(in srgb, var(--mat-sys-on-info) 24%, transparent)';
      }
      if (color === 'success') {
        return 'color-mix(in srgb, var(--mat-sys-on-success) 24%, transparent)';
      }
      return 'color-mix(in srgb, var(--mat-sys-on-primary) 24%, transparent)';
    }
    if (v === 'tonal') {
      if (color === 'error') {
        return 'color-mix(in srgb, var(--mat-sys-on-error-container) 16%, transparent)';
      }
      if (color === 'warning') {
        return 'color-mix(in srgb, var(--mat-sys-on-warning-container) 16%, transparent)';
      }
      if (color === 'info') {
        return 'color-mix(in srgb, var(--mat-sys-on-info-container) 16%, transparent)';
      }
      if (color === 'success') {
        return 'color-mix(in srgb, var(--mat-sys-on-success-container) 16%, transparent)';
      }
      return 'color-mix(in srgb, var(--mat-sys-on-secondary-container) 16%, transparent)';
    }
    if (color === 'neutral') {
      return 'color-mix(in srgb, var(--mat-sys-on-surface) 16%, transparent)';
    }
    if (color === 'error') {
      return 'color-mix(in srgb, var(--mat-sys-error) 16%, transparent)';
    }
    if (color === 'warning') {
      return 'color-mix(in srgb, var(--mat-sys-warning) 16%, transparent)';
    }
    if (color === 'info') {
      return 'color-mix(in srgb, var(--mat-sys-info) 16%, transparent)';
    }
    if (color === 'success') {
      return 'color-mix(in srgb, var(--mat-sys-success) 16%, transparent)';
    }
    return 'color-mix(in srgb, var(--mat-sys-primary) 16%, transparent)';
  });

  handleClick(e: MouseEvent): void {
    if (this.disabled()) {
      e.preventDefault();
      e.stopImmediatePropagation();
    }
  }
}
