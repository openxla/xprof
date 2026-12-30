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
  afterRenderEffect,
  booleanAttribute,
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  computed,
  ElementRef,
  inject,
  input,
  linkedSignal,
  NgZone,
  output,
  signal,
} from '@angular/core';
import {MatRippleModule} from '@angular/material/core';
import {MatIconModule} from '@angular/material/icon';

/** Detail payload emitted when a chip selection state changes. */
export interface RackChipChangeEventDetail {
  selected: boolean;
  label?: string;
  value?: string;
}

/** Detail payload emitted when a removable chip is dismissed. */
export interface RackChipRemoveEventDetail {
  label?: string;
  value?: string;
}

/**
 * Chip set container managing a collection of chips.
 */
@Component({
  selector: 'rack-chip-set',
  standalone: true,
  imports: [],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./chips.scss'],
  template: `
    <div class="rack-chip-set">
      <ng-content></ng-content>
    </div>
  `,
})
export class RackChipSet {}

/**
 * Filter chip allows users to filter content or toggle multi-selection.
 */
@Component({
  selector: 'rack-filter-chip',
  standalone: true,
  imports: [MatIconModule, MatRippleModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./chips.scss'],
  host: {
    '[attr.role]': 'isDropdown ? "button" : "checkbox"',
    '[attr.aria-checked]': 'isDropdown ? null : isSelected',
    '[attr.aria-disabled]': 'disabled() ? "true" : null',
    '[attr.tabindex]': 'disabled() ? -1 : 0',
    '[attr.size]': 'size()',
    '[class.disabled]': 'disabled()',
    '[class.selected]': 'isSelected',
    '[class.has-checkmark]': 'shouldShowCheckmark()',
    '[class.has-icon]': '!!icon()',
    '(click)': 'onClick($event)',
    '(keydown.enter)': 'onKeydownActivate($event)',
    '(keydown.space)': 'onSpace($event)',
  },
  template: `
    <div
      class="rack-chip filter-chip"
      matRipple
      [matRippleDisabled]="disabled()"
      [class.selected]="isSelected"
      [class.disabled]="disabled()"
      [class.has-leading]="shouldShowCheckmark() || !!icon()"
      [class.has-dropdown]="isDropdown && !shouldShowRemove"
      [class.has-remove]="shouldShowRemove">
      @if (shouldShowCheckmark()) {
        <mat-icon class="leading-icon check-icon" aria-hidden="true">check</mat-icon>
      } @else if (icon()) {
        <mat-icon class="leading-icon" aria-hidden="true">{{ icon() }}</mat-icon>
      }
      <span class="slotted-icon-wrapper">
        <ng-content select="[slot=icon],[icon]"></ng-content>
      </span>
      @if (label()) {
        <span class="chip-label">{{ label() }}</span>
      }
      <ng-content></ng-content>
      @if (isDropdown && !shouldShowRemove) {
        <mat-icon class="trailing-icon" aria-hidden="true">arrow_drop_down</mat-icon>
      }
      @if (shouldShowRemove) {
        <button
          type="button"
          class="remove-btn"
          aria-label="Clear filter"
          [disabled]="disabled()"
          (keydown.enter)="$event.stopPropagation()"
          (keydown.space)="$event.stopPropagation()"
          (click)="onRemove($event)">
          <mat-icon aria-hidden="true">close</mat-icon>
        </button>
      }
    </div>
  `,
})
export class RackFilterChip {
  private readonly elementRef = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly cdr = inject(ChangeDetectorRef);
  private readonly ngZone = inject(NgZone);

  readonly label = input<string>('');
  readonly value = input<string>('');
  readonly icon = input<string>('');
  readonly size = input<'default' | 'micro'>('default');
  readonly dropdown = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly controlled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly showCheckmark = input<boolean, unknown>(true, {
    transform: booleanAttribute,
  });
  readonly selected = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly selectedChange = output<boolean>();
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly removable = input<boolean | undefined, unknown>(undefined, {
    transform: (val: unknown) =>
      val === undefined ? undefined : booleanAttribute(val),
  });

  protected defaultDropdownMode = false;

  private readonly localSelected = linkedSignal(() => Boolean(this.selected()));
  private readonly hasDomDropdownAttr = signal(this.readDomDropdownAttr());

  constructor() {
    afterRenderEffect((onCleanup) => {
      if (this.defaultDropdownMode) {
        return;
      }
      this.syncDomDropdownAttr();
      if (typeof MutationObserver === 'undefined') {
        return;
      }
      const el = this.elementRef.nativeElement;
      const observer = this.ngZone.runOutsideAngular(() => {
        const obs = new MutationObserver(() => {
          const next = this.readDomDropdownAttr();
          if (next !== this.hasDomDropdownAttr()) {
            this.ngZone.run(() => {
              this.hasDomDropdownAttr.set(next);
              this.cdr.markForCheck();
            });
          }
        });
        obs.observe(el, {
          attributes: true,
          attributeFilter: ['aria-haspopup', 'class'],
        });
        return obs;
      });
      onCleanup(() => {
        observer.disconnect();
      });
    });
  }

  private readDomDropdownAttr(): boolean {
    const el = this.elementRef.nativeElement;
    return (
      el.hasAttribute('aria-haspopup') ||
      el.classList.contains('mat-mdc-menu-trigger')
    );
  }

  private syncDomDropdownAttr(): void {
    this.hasDomDropdownAttr.set(this.readDomDropdownAttr());
  }

  /**
   * True when the filter chip acts as a Category Filter Chip (triggers a dropdown menu)
   * rather than a Binary Filter Chip (in-place boolean toggle).
   * Activated either via `dropdown` attribute or when `[matMenuTriggerFor]` attaches `aria-haspopup`.
   */
  get isDropdown(): boolean {
    return (
      this.defaultDropdownMode ||
      Boolean(this.dropdown()) ||
      this.hasDomDropdownAttr()
    );
  }

  /**
   * Category filter chips automatically display the trailing `close` (✕) button when active
   * so users can clear the category in one click without opening the menu.
   */
  get shouldShowRemove(): boolean {
    const explicitRemovable = this.removable();
    if (this.isDropdown) {
      return this.isSelected && explicitRemovable !== false;
    }
    return Boolean(explicitRemovable);
  }

  get isSelected(): boolean {
    if (this.isDropdown || this.controlled()) {
      return Boolean(this.selected());
    }
    return this.localSelected();
  }

  readonly shouldShowCheckmark = computed(() => {
    const sel =
      this.isDropdown || this.controlled()
        ? Boolean(this.selected())
        : this.localSelected();
    return sel && Boolean(this.showCheckmark());
  });

  readonly rackChange = output<RackChipChangeEventDetail>();
  readonly rackChangeKebab = output<RackChipChangeEventDetail>({
    alias: 'rack-change',
  });
  readonly rackRemove = output<RackChipRemoveEventDetail>();
  readonly rackRemoveKebab = output<RackChipRemoveEventDetail>({
    alias: 'rack-remove',
  });

  onSpace(event: Event) {
    event.preventDefault();
    this.onKeydownActivate(event);
  }

  onKeydownActivate(event: Event) {
    if (this.disabled()) {
      return;
    }
    if (this.isDropdown || this.controlled()) {
      this.elementRef.nativeElement.click();
      return;
    }
    this.onClick(event);
  }

  onClick(event: Event) {
    if (this.disabled()) {
      return;
    }
    if (this.isDropdown || this.controlled()) {
      // Dropdown or parent-controlled filter chips delegate selection state to their parent
      return;
    }
    const next = !this.isSelected;
    this.localSelected.set(next);
    this.cdr.markForCheck();
    const detail: RackChipChangeEventDetail = {
      selected: next,
      label: this.label(),
      value: this.value() || this.label(),
    };
    this.selectedChange.emit(next);
    this.rackChange.emit(detail);
    this.rackChangeKebab.emit(detail);
  }

  onRemove(event: MouseEvent) {
    event.stopPropagation();
    if (this.disabled()) {
      return;
    }
    const detail: RackChipRemoveEventDetail = {
      label: this.label(),
      value: this.value() || this.label(),
    };
    this.rackRemove.emit(detail);
    this.rackRemoveKebab.emit(detail);
  }
}

/**
 * Dropdown chip triggers a filter menu or contextual selector popover (`<rack-dropdown-chip>`).
 * Displays a trailing `arrow_drop_down` caret when unselected, and swaps to a leading checkmark
 * plus optional trailing `close` remove action when active filters are applied.
 */
@Component({
  selector: 'rack-dropdown-chip',
  standalone: true,
  imports: [MatIconModule, MatRippleModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./chips.scss'],
  host: {
    'aria-haspopup': 'menu',
    '[attr.aria-expanded]': 'expanded()',
  },
  template: `
    <div
      class="rack-chip dropdown-chip"
      matRipple
      [matRippleDisabled]="disabled()"
      [class.selected]="isSelected"
      [class.disabled]="disabled()"
      [class.has-leading]="shouldShowCheckmark() || !!icon()"
      [class.has-dropdown]="!shouldShowRemove"
      [class.has-remove]="shouldShowRemove">
      @if (shouldShowCheckmark()) {
        <mat-icon class="leading-icon check-icon" aria-hidden="true">check</mat-icon>
      } @else if (icon()) {
        <mat-icon class="leading-icon" aria-hidden="true">{{ icon() }}</mat-icon>
      }
      <span class="slotted-icon-wrapper">
        <ng-content select="[slot=icon],[icon]"></ng-content>
      </span>
      @if (label()) {
        <span class="chip-label">{{ label() }}</span>
      }
      <ng-content></ng-content>
      @if (!shouldShowRemove) {
        <mat-icon class="trailing-icon" aria-hidden="true">arrow_drop_down</mat-icon>
      }
      @if (shouldShowRemove) {
        <button
          type="button"
          class="remove-btn"
          aria-label="Clear filter"
          [disabled]="disabled()"
          (keydown.enter)="$event.stopPropagation()"
          (keydown.space)="$event.stopPropagation()"
          (click)="onRemove($event)">
          <mat-icon aria-hidden="true">close</mat-icon>
        </button>
      }
    </div>
  `,
})
export class RackDropdownChip extends RackFilterChip {
  protected override defaultDropdownMode = true;

  /** Whether the menu this chip controls is open (drives `aria-expanded`). */
  readonly expanded = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  override get shouldShowRemove(): boolean {
    return Boolean(this.removable()) && this.isSelected;
  }
}

/**
 * Input chip represents an item or token entered by user.
 */
@Component({
  selector: 'rack-input-chip',
  standalone: true,
  imports: [MatIconModule, MatRippleModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./chips.scss'],
  host: {
    'role': 'button',
    '[attr.aria-pressed]': 'isSelected',
    '[attr.aria-disabled]': 'disabled() ? "true" : null',
    '[attr.tabindex]': 'disabled() ? -1 : 0',
    '[attr.size]': 'size()',
    '[class.disabled]': 'disabled()',
    '[class.selected]': 'isSelected',
    '[class.has-icon]': '!!icon()',
    '(click)': 'onClick($event)',
    '(keydown.enter)': 'onClick($event)',
    '(keydown.space)': 'onSpace($event)',
  },
  template: `
    <div
      class="rack-chip input-chip"
      matRipple
      [matRippleDisabled]="disabled()"
      [class.selected]="isSelected"
      [class.disabled]="disabled()"
      [class.has-leading]="!!icon()"
      [class.has-remove]="true">
      @if (icon()) {
        <mat-icon class="leading-icon" aria-hidden="true">{{ icon() }}</mat-icon>
      }
      <span class="slotted-icon-wrapper">
        <ng-content select="[slot=icon],[icon]"></ng-content>
      </span>
      @if (label()) {
        <span class="chip-label">{{ label() }}</span>
      }
      <ng-content></ng-content>
      <button
        type="button"
        class="remove-btn"
        aria-label="Remove chip"
        [disabled]="disabled()"
        (keydown.enter)="$event.stopPropagation()"
        (keydown.space)="$event.stopPropagation()"
        (click)="onRemove($event)">
        <mat-icon aria-hidden="true">close</mat-icon>
      </button>
    </div>
  `,
})
export class RackInputChip {
  private readonly cdr = inject(ChangeDetectorRef);

  readonly label = input<string>('');
  readonly value = input<string>('');
  readonly icon = input<string>('');
  readonly size = input<'default' | 'micro'>('default');
  readonly selected = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly selectedChange = output<boolean>();
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly avatar = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  private readonly localSelected = linkedSignal(() => Boolean(this.selected()));

  get isSelected(): boolean {
    return this.localSelected();
  }

  readonly rackChange = output<RackChipChangeEventDetail>();
  readonly rackChangeKebab = output<RackChipChangeEventDetail>({
    alias: 'rack-change',
  });
  readonly rackRemove = output<RackChipRemoveEventDetail>();
  readonly rackRemoveKebab = output<RackChipRemoveEventDetail>({
    alias: 'rack-remove',
  });

  onSpace(event: Event) {
    event.preventDefault();
    this.onClick(event);
  }

  onClick(event: Event) {
    if (this.disabled()) {
      return;
    }
    const next = !this.isSelected;
    this.localSelected.set(next);
    this.cdr.markForCheck();
    const detail: RackChipChangeEventDetail = {
      selected: next,
      label: this.label(),
      value: this.value() || this.label(),
    };
    this.selectedChange.emit(next);
    this.rackChange.emit(detail);
    this.rackChangeKebab.emit(detail);
  }

  onRemove(event: MouseEvent) {
    event.stopPropagation();
    if (this.disabled()) {
      return;
    }
    const detail: RackChipRemoveEventDetail = {
      label: this.label(),
      value: this.value() || this.label(),
    };
    this.rackRemove.emit(detail);
    this.rackRemoveKebab.emit(detail);
  }
}

/**
 * Assist chip performs an action related to primary content.
 */
@Component({
  selector: 'rack-assist-chip',
  standalone: true,
  imports: [MatIconModule, MatRippleModule, NgTemplateOutlet],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./chips.scss'],
  host: {
    '[attr.role]': 'href() ? null : "button"',
    '[attr.aria-disabled]': 'href() ? null : (disabled() ? "true" : null)',
    '[attr.tabindex]': 'href() ? null : (disabled() ? -1 : 0)',
    '[attr.size]': 'size()',
    '[class.disabled]': 'disabled()',
    '[class.has-icon]': '!!icon()',
    '(click)': 'onClick($event)',
    '(keydown.enter)': 'onKeydown($event)',
    '(keydown.space)': 'onSpace($event)',
  },
  template: `
    <ng-template #chipContent>
      @if (icon()) {
        <mat-icon class="leading-icon" aria-hidden="true">{{ icon() }}</mat-icon>
      }
      <span class="slotted-icon-wrapper">
        <ng-content select="[slot=icon],[icon]"></ng-content>
      </span>
      @if (label()) {
        <span class="chip-label">{{ label() }}</span>
      }
      <ng-content></ng-content>
    </ng-template>
    @if (href()) {
      <a
        class="rack-chip assist-chip"
        matRipple
        [matRippleDisabled]="disabled()"
        [class.disabled]="disabled()"
        [class.has-leading]="!!icon()"
        [attr.href]="disabled() ? null : href()"
        [attr.target]="effectiveTarget()"
        [attr.rel]="effectiveRel()"
        [attr.tabindex]="disabled() ? -1 : null"
        [attr.aria-disabled]="disabled() ? 'true' : null">
        <ng-container [ngTemplateOutlet]="chipContent"></ng-container>
      </a>
    } @else {
      <div
        class="rack-chip assist-chip"
        matRipple
        [matRippleDisabled]="disabled()"
        [class.disabled]="disabled()"
        [class.has-leading]="!!icon()">
        <ng-container [ngTemplateOutlet]="chipContent"></ng-container>
      </div>
    }
  `,
})
export class RackAssistChip {
  readonly label = input<string>('');
  readonly icon = input<string>('');
  readonly size = input<'default' | 'micro'>('default');
  readonly href = input<string>('');
  readonly target = input<string>('');
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  readonly effectiveTarget = computed(() => this.target().trim() || null);

  readonly effectiveRel = computed(() => {
    const normalized = this.effectiveTarget()?.toLowerCase() ?? '';
    if (
      !normalized ||
      normalized === '_self' ||
      normalized === '_parent' ||
      normalized === '_top'
    ) {
      return null;
    }
    return 'noopener noreferrer';
  });

  readonly rackClick = output<{label: string}>();
  readonly rackClickKebab = output<{label: string}>({alias: 'rack-click'});

  onKeydown(event: Event) {
    if (this.href()) {
      return;
    }
    this.onClick(event);
  }

  onSpace(event: Event) {
    if (this.href()) {
      return;
    }
    event.preventDefault();
    this.onClick(event);
  }

  onClick(event: Event) {
    if (this.disabled()) {
      event.preventDefault();
      event.stopImmediatePropagation();
      return;
    }
    this.rackClick.emit({label: this.label()});
    this.rackClickKebab.emit({label: this.label()});
  }
}

/**
 * Suggestion chip provides contextual dynamic suggestions.
 */
@Component({
  selector: 'rack-suggestion-chip',
  standalone: true,
  imports: [MatIconModule, MatRippleModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./chips.scss'],
  host: {
    'role': 'button',
    '[attr.aria-disabled]': 'disabled() ? "true" : null',
    '[attr.tabindex]': 'disabled() ? -1 : 0',
    '[attr.size]': 'size()',
    '[class.disabled]': 'disabled()',
    '[class.has-icon]': '!!icon()',
    '(click)': 'onClick($event)',
    '(keydown.enter)': 'onClick($event)',
    '(keydown.space)': 'onSpace($event)',
  },
  template: `
    <div
      class="rack-chip suggestion-chip"
      matRipple
      [matRippleDisabled]="disabled()"
      [class.disabled]="disabled()"
      [class.has-leading]="!!icon()">
      @if (icon()) {
        <mat-icon class="leading-icon" aria-hidden="true">{{ icon() }}</mat-icon>
      }
      <span class="slotted-icon-wrapper">
        <ng-content select="[slot=icon],[icon]"></ng-content>
      </span>
      @if (label()) {
        <span class="chip-label">{{ label() }}</span>
      }
      <ng-content></ng-content>
    </div>
  `,
})
export class RackSuggestionChip {
  readonly label = input<string>('');
  readonly icon = input<string>('');
  readonly size = input<'default' | 'micro'>('default');
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  readonly rackSelect = output<{label: string}>();
  readonly rackSelectKebab = output<{label: string}>({alias: 'rack-select'});

  onSpace(event: Event) {
    event.preventDefault();
    this.onClick(event);
  }

  onClick(event: Event) {
    if (this.disabled()) {
      return;
    }
    this.rackSelect.emit({label: this.label()});
    this.rackSelectKebab.emit({label: this.label()});
  }
}
