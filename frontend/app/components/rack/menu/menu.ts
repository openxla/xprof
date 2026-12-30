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
  computed,
  contentChildren,
  inject,
  input,
  output,
  untracked,
  viewChild,
} from '@angular/core';
import {MatDividerModule} from '@angular/material/divider';
import {MatIconModule} from '@angular/material/icon';
import {
  MatMenu,
  MatMenuItem,
  MatMenuModule,
  MenuPositionX,
  MenuPositionY,
} from '@angular/material/menu';

/** Item height and type scale: 40px, 32px, or 24px rows. */
export type MenuDensity = 'comfortable' | 'compact' | 'micro';

/**
 * Menu container component wrapping Angular Material Menu.
 * Provides dropdown layout surface for displaying action lists and selection items.
 *
 * `density` sets the default for every projected `<rack-menu-item>`; an item's
 * own `density` still wins. To react to the menu opening, listen to
 * `(menuOpened)` on the element carrying `[matMenuTriggerFor]` — `mat-menu`
 * itself has no open event, so the panel cannot report it.
 */
@Component({
  selector: 'rack-menu',
  standalone: true,
  imports: [MatMenuModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./menu.scss'],
  exportAs: 'rackMenu',
  host: {
    '[attr.aria-label]': 'null',
    '[attr.aria-labelledby]': 'null',
  },
  template: `
    <mat-menu
      #matMenu="matMenu"
      [hasBackdrop]="hasBackdrop()"
      [xPosition]="xPosition()"
      [yPosition]="yPosition()"
      [aria-label]="ariaLabel()"
      [aria-labelledby]="ariaLabelledby()"
      (closed)="closed.emit()">
      <div class="rack-menu-content" [attr.density]="density()">
        <ng-content></ng-content>
      </div>
    </mat-menu>
  `,
})
export class RackMenu {
  readonly matMenu = viewChild.required(MatMenu);
  readonly items = contentChildren(RackMenuItem, {descendants: true});
  readonly xPosition = input<MenuPositionX>('after');
  readonly yPosition = input<MenuPositionY>('below');
  readonly density = input<MenuDensity>('comfortable');
  readonly hasBackdrop = input<boolean, unknown>(true, {
    transform: booleanAttribute,
  });
  readonly ariaLabel = input<string>('', {alias: 'aria-label'});
  readonly ariaLabelledby = input<string>('', {alias: 'aria-labelledby'});
  readonly closed = output<void>();

  constructor() {
    // Sync projected RackMenuItem inner MatMenuItem views into MatMenu after
    // MatMenu's ngAfterContentInit so FocusKeyManager arrow/typeahead
    // navigation and focusFirstItem() work.
    afterRenderEffect(() => {
      const menu = this.matMenu();
      const matItems = this.items()
        .filter((item) => item.parentMenu === this)
        .map((item) => item.matMenuItem())
        .filter((item): item is MatMenuItem => item !== undefined);
      untracked(() => {
        for (const item of matItems) {
          item._parentMenu = menu;
        }
        menu._directDescendantItems.reset(matItems);
        menu._directDescendantItems.notifyOnChanges();
      });
    });
  }
}

/**
 * Individual selectable or clickable menu item component.
 */
@Component({
  selector: 'rack-menu-item',
  standalone: true,
  imports: [MatMenuModule, MatIconModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./menu.scss'],
  host: {
    '[attr.density]': 'effectiveDensity()',
    '[attr.disabled]': 'disabled() ? "" : null',
    '[attr.selected]': 'selected() ? "" : null',
    '[class.selected]': 'selected()',
  },
  template: `
    <button
      type="button"
      mat-menu-item
      [disabled]="disabled()"
      [attr.aria-current]="selected() ? 'true' : null"
      (click)="onClick()">
      @if (icon()) {
        <mat-icon aria-hidden="true">{{ icon() }}</mat-icon>
      }
      <ng-content select="[slot=start],[start]"></ng-content>
      @if (headline()) {
        <span>{{ headline() }}</span>
      }
      <ng-content></ng-content>
      @if (effectiveSupportingText()) {
        <span class="supporting-text">{{ effectiveSupportingText() }}</span>
      }
      <ng-content select="[slot=end],[end]"></ng-content>
      @if (effectiveTrailingIcon()) {
        <mat-icon class="trailing-icon" aria-hidden="true">{{ effectiveTrailingIcon() }}</mat-icon>
      }
    </button>
  `,
})
export class RackMenuItem {
  readonly parentMenu = inject(RackMenu, {optional: true});
  readonly matMenuItem = viewChild(MatMenuItem);

  readonly headline = input<string>('');
  /** Overrides the parent `<rack-menu density>` for this item only. */
  readonly density = input<MenuDensity | undefined>(undefined);
  readonly effectiveDensity = computed<MenuDensity>(
    () => this.density() ?? this.parentMenu?.density() ?? 'comfortable',
  );

  readonly supportingText = input<string>('');
  readonly supportingTextKebab = input<string>('', {alias: 'supporting-text'});
  readonly effectiveSupportingText = computed(
    () => this.supportingText() || this.supportingTextKebab() || '',
  );

  readonly icon = input<string>('');

  readonly trailingIcon = input<string>('');
  readonly trailingIconKebab = input<string>('', {alias: 'trailing-icon'});
  readonly effectiveTrailingIcon = computed(
    () => this.trailingIcon() || this.trailingIconKebab() || '',
  );

  readonly value = input<string>('');
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly selected = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  readonly selectedEvent = output<{value: string}>({alias: 'selected'});

  onClick() {
    if (this.disabled()) {
      return;
    }
    const detail = {value: this.value() || this.headline()};
    this.selectedEvent.emit(detail);
  }
}

/**
 * Visual separator line component for dividing item groups inside `<rack-menu>`.
 */
@Component({
  selector: 'rack-menu-divider',
  standalone: true,
  imports: [MatDividerModule],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./menu.scss'],
  host: {
    '[attr.density]': 'effectiveDensity()',
  },
  template: `<mat-divider></mat-divider>`,
})
export class RackMenuDivider {
  private readonly parentMenu = inject(RackMenu, {optional: true});
  readonly density = input<MenuDensity | undefined>(undefined);
  readonly effectiveDensity = computed<MenuDensity>(
    () => this.density() ?? this.parentMenu?.density() ?? 'comfortable',
  );
}
