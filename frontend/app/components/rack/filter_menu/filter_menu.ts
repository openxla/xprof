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
  afterEveryRender,
  booleanAttribute,
  ChangeDetectionStrategy,
  Component,
  computed,
  DestroyRef,
  ElementRef,
  inject,
  input,
  linkedSignal,
  model,
  output,
  signal,
  viewChild,
} from '@angular/core';
import {MatRippleModule} from '@angular/material/core';
import {MatIconModule} from '@angular/material/icon';
import {
  MatMenu,
  MatMenuModule,
  MenuPositionX,
  MenuPositionY,
} from '@angular/material/menu';
import {RackButton} from '../button/button';

/**
 * Option item displayed inside a single-category `<rack-filter-menu>`.
 */
export interface RackFilterOption {
  value: string;
  label: string;
  count?: number | string;
  disabled?: boolean;
  /** Optional muted text shown after the label (e.g. `Matrix` for `MXU`). */
  description?: string;
  /** Optional hairline divider rendered before this option row (hidden while searching). */
  dividerBefore?: boolean;
  /**
   * Optional section heading, e.g. `Sort by` / `Group by`. Options of one
   * section sit together; in `single` mode each section keeps its own pick, so
   * one menu can hold several single choices.
   */
  section?: string;
}

/** Selection mode for the filter menu option list. */
export type FilterMenuMode = 'multi' | 'single';
/**
 * `staged`: changes apply on the `Apply` button (good for slow, server-side
 * filters). `instant`: every click applies right away and there is no footer
 * (good for fast, local filters where the list itself is the feedback).
 */
export type FilterMenuApplyMode = 'staged' | 'instant';
/** Density tier for filter menu surface width and option row height. */
export type FilterMenuDensity = 'comfortable' | 'compact' | 'micro';

/** Payload emitted when filter selections are committed. */
export interface RackFilterApplyEvent {
  selectedValues: string[];
  formattedLabel: string;
}

/**
 * Formats a filter chip label using the progressive summary pattern:
 * - 0 selected: `Category` (e.g., `Status`)
 * - 1 selected: `Category: ValueLabel` (e.g., `Status: Active`)
 * - 2+ selected: `Category (N)` (e.g., `Status (3)`)
 */
export function formatFilterChipLabel(
  categoryLabel: string,
  selectedValues: readonly string[],
  options: readonly RackFilterOption[] = [],
): string {
  if (!selectedValues || selectedValues.length === 0) {
    return categoryLabel;
  }
  if (selectedValues.length === 1) {
    const firstVal = selectedValues[0];
    const matched = options.find((opt) => opt.value === firstVal);
    const firstLabel = matched ? matched.label : firstVal;
    return `${categoryLabel}: ${firstLabel}`;
  }
  return `${categoryLabel} (${selectedValues.length})`;
}

/**
 * Single-Category Searchable Filter Menu Molecule (`<rack-filter-menu>`).
 *
 * Provides:
 * 1. Sticky top search input header (safe from `MatMenu` typeahead hijacking).
 * 2. Scrollable multi-select (checkbox) or single-select (radio) option list supporting 100+ items.
 * 3. Zero-match empty state ("No items match your search").
 * 4. Staged `Cancel` / `Apply` footer committing changes only on `Apply`, or
 *    `applyMode="instant"` to apply every click immediately with no footer.
 * 5. Optional leading "All" row (`allOptionLabel`) that clears the selection.
 */
@Component({
  selector: 'rack-filter-menu',
  standalone: true,
  imports: [MatMenuModule, MatIconModule, MatRippleModule, RackButton],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./filter_menu.scss'],
  exportAs: 'rackFilterMenu',
  host: {
    '[attr.density]': 'density()',
  },
  template: `
    <mat-menu
      #matMenu="matMenu"
      [hasBackdrop]="true"
      [xPosition]="xPosition()"
      [yPosition]="yPosition()"
      (closed)="onMenuClosed()">
      <div
        #surface
        class="rack-filter-menu-surface"
        [class.compact]="density() === 'compact'"
        [class.micro]="density() === 'micro'"
        [class.unbounded]="!searchable()"
        (click)="$event.stopPropagation()">
        <!-- 1. Sticky Search Input Header -->
        @if (searchable()) {
          <div class="filter-menu-header">
            <div class="search-input-container">
              <mat-icon class="search-icon" aria-hidden="true">search</mat-icon>
              <input
                #searchInput
                type="text"
                class="search-input"
                [placeholder]="searchPlaceholder()"
                [value]="searchQuery()"
                [attr.aria-label]="searchPlaceholder()"
                (input)="onSearchInput($event)"
                (keydown)="onSearchInputKeydown($event)" />
              @if (searchQuery()) {
                <button
                  type="button"
                  class="clear-search-btn"
                  aria-label="Clear search query"
                  (click)="clearSearch($event)">
                  <mat-icon aria-hidden="true">close</mat-icon>
                </button>
              }
            </div>

            @if (mode() === 'multi') {
              <div class="filter-menu-subheader">
                <span>{{ stagedValues().length }} selected ({{ filteredOptions().length }} shown)</span>
                @if (stagedValues().length > 0) {
                  <button
                    type="button"
                    class="subheader-action-btn"
                    (click)="clearStagedSelection($event)">
                    Clear
                  </button>
                } @else if (filteredOptions().length > 0) {
                  <button
                    type="button"
                    class="subheader-action-btn"
                    (click)="selectAllFiltered($event)">
                    Select shown
                  </button>
                }
              </div>
            }
          </div>
        }

        <!-- 2. Scrollable Options List Body -->
        <div
          class="filter-menu-list"
          [attr.role]="listRole()"
          [attr.aria-label]="categoryLabel() || 'Filter options'">
          @if (allOptionLabel() && !searchQuery()) {
            <button
              type="button"
              class="filter-option-row all-option-row"
              matRipple
              [class.is-selected]="stagedValues().length === 0"
              [attr.role]="optionRole()"
              [attr.aria-checked]="stagedValues().length === 0"
              (click)="selectAll($event)">
              <mat-icon class="selection-indicator" aria-hidden="true">
                {{ indicatorIcon(stagedValues().length === 0) }}
              </mat-icon>
              <span class="option-label">{{ allOptionLabel() }}</span>
              @if (allOptionCount() !== undefined) {
                <span class="option-count">{{ allOptionCount() }}</span>
              }
            </button>
            <div class="all-option-divider" role="separator"></div>
          }
          @for (opt of filteredOptions(); track opt.value; let i = $index) {
            @if (startsSection(i)) {
              @if (!$first) {
                <div class="option-group-divider" role="separator"></div>
              }
              <div class="option-section-label" role="presentation">{{ opt.section }}</div>
            } @else if (opt.dividerBefore && !$first && !searchQuery()) {
              <div class="option-group-divider" role="separator"></div>
            }
            <button
              type="button"
              class="filter-option-row"
              matRipple
              [disabled]="opt.disabled"
              [class.is-selected]="isStaged(opt.value)"
              [attr.role]="optionRole()"
              [attr.aria-checked]="isStaged(opt.value)"
              (click)="toggleOption(opt, $event)">
              <mat-icon class="selection-indicator" aria-hidden="true">
                {{ indicatorIcon(isStaged(opt.value)) }}
              </mat-icon>
              <span class="option-label" [title]="opt.label">
                <span class="option-primary" [class.has-description]="hasDescriptions()">{{ opt.label }}</span>
                @if (opt.description) {
                  <span class="option-description">{{ opt.description }}</span>
                }
              </span>
              @if (opt.count !== undefined) {
                <span class="option-count">{{ opt.count }}</span>
              }
            </button>
          } @empty {
            @if (!allOptionLabel() || searchQuery()) {
              <div class="filter-menu-empty" data-testid="filter-menu-empty">
                <mat-icon aria-hidden="true">search_off</mat-icon>
                <span>{{ emptyMessage() }}</span>
              </div>
            }
          }
        </div>

        <!-- 3. Staged Footer (Cancel / Apply) -->
        @if (applyMode() === 'staged') {
        <div class="filter-menu-footer">
          <rack-button
            variant="text"
            color="neutral"
            size="compact"
            label="Cancel"
            (click)="onCancel($event)">
          </rack-button>
          <rack-button
            variant="filled"
            size="compact"
            label="Apply"
            (click)="onApply($event)">
          </rack-button>
        </div>
        }
      </div>
    </mat-menu>
  `,
})
export class RackFilterMenu {
  private readonly destroyRef = inject(DestroyRef);
  readonly matMenu = viewChild.required(MatMenu);
  private readonly surfaceRef = viewChild<ElementRef<HTMLElement>>('surface');
  readonly searchInputRef =
    viewChild<ElementRef<HTMLInputElement>>('searchInput');

  readonly categoryLabel = input<string>('Filter');
  readonly options = input<RackFilterOption[]>([]);
  readonly selectedValues = model<string[]>([]);
  readonly mode = input<FilterMenuMode>('multi');
  readonly applyMode = input<FilterMenuApplyMode>('staged');
  /** Label of an optional leading row that clears the selection (e.g. `All units`). */
  readonly allOptionLabel = input<string>('');
  readonly allOptionCount = input<number | string | undefined>(undefined);
  readonly density = input<FilterMenuDensity>('comfortable');
  readonly searchable = input<boolean, unknown>(true, {
    transform: booleanAttribute,
  });
  readonly searchPlaceholder = input<string>('Search...');
  readonly emptyMessage = input<string>('No items match your search');
  readonly xPosition = input<MenuPositionX>('after');
  readonly yPosition = input<MenuPositionY>('below');

  readonly apply = output<RackFilterApplyEvent>();
  readonly cancel = output<void>();

  readonly searchQuery = signal<string>('');
  readonly stagedValues = linkedSignal<string[]>(() => [
    ...this.selectedValues(),
  ]);
  private readonly stagedValueSet = computed(() => new Set(this.stagedValues()));
  private readonly hasSections = computed(() =>
    this.options().some((opt) => opt.section !== undefined),
  );
  readonly listRole = computed<'group' | 'radiogroup'>(() =>
    this.mode() === 'multi' || this.hasSections() ? 'group' : 'radiogroup',
  );
  readonly optionRole = computed<'checkbox' | 'radio' | 'menuitemradio'>(() => {
    if (this.mode() === 'multi') {
      return 'checkbox';
    }
    return this.hasSections() ? 'menuitemradio' : 'radio';
  });
  private isApplying = false;
  private focusTimeoutId?: ReturnType<typeof setTimeout>;
  private boundKeydownTarget: HTMLElement | null = null;
  private readonly panelKeydownHandler = (event: KeyboardEvent) => {
    this.onSurfaceKeydown(event);
  };

  constructor() {
    this.destroyRef.onDestroy(() => {
      this.clearFocusTimeout();
      this.unbindPanelKeydown();
    });

    // Sync capture-phase keydown handling onto the live `.mat-mdc-menu-panel`
    // once MatMenu projects `#surface` into its overlay, so Arrow/Home/End/Tab
    // work even when focus sits on the panel itself (`searchable=false`,
    // omitted `prepareForOpen()`, or clicks on non-interactive text) before
    // MatMenu's FocusKeyManager closes the menu on Tab.
    afterEveryRender(() => {
      this.syncPanelKeydownTarget();
    });
  }

  private syncPanelKeydownTarget(): void {
    const surface = this.surfaceRef()?.nativeElement;
    const nextTarget =
      surface?.closest<HTMLElement>('.mat-mdc-menu-panel') ?? surface ?? null;
    if (nextTarget === this.boundKeydownTarget) {
      return;
    }
    this.unbindPanelKeydown();
    this.boundKeydownTarget = nextTarget;
    nextTarget?.addEventListener('keydown', this.panelKeydownHandler, true);
  }

  private unbindPanelKeydown(): void {
    this.boundKeydownTarget?.removeEventListener(
      'keydown',
      this.panelKeydownHandler,
      true,
    );
    this.boundKeydownTarget = null;
  }

  /**
   * Filtered options matching the current search query (case-insensitive).
   */
  readonly filteredOptions = computed(() => {
    const query = this.searchQuery().trim().toLowerCase();
    const all = this.options();
    if (!query) {
      return all;
    }
    return all.filter(
      (opt) =>
        opt.label.toLowerCase().includes(query) ||
        opt.value.toLowerCase().includes(query) ||
        (opt.description?.toLowerCase().includes(query) ?? false),
    );
  });

  /**
   * Formatted chip label computed from committed `selectedValues()`.
   */
  readonly formattedChipLabel = computed(() =>
    formatFilterChipLabel(
      this.categoryLabel(),
      this.selectedValues(),
      this.options(),
    ),
  );

  /**
   * Syncs staged state with committed `selectedValues` when the menu opens.
   */
  prepareForOpen(options: {focusOption?: boolean} = {}) {
    this.clearFocusTimeout();
    this.isApplying = false;
    this.stagedValues.set([...this.selectedValues()]);
    this.searchQuery.set('');
    this.focusTimeoutId = setTimeout(() => {
      this.focusTimeoutId = undefined;
      const search = this.searchInputRef()?.nativeElement;
      if (search) {
        search.focus();
        return;
      }
      // Without a search field, only move focus into the list when the menu
      // was opened from the keyboard, so mouse users don't get a focus ring.
      if (!options.focusOption) {
        return;
      }
      const rows = this.optionRows();
      (
        rows.find((row) => row.classList.contains('is-selected')) ?? rows[0]
      )?.focus();
    }, 50);
  }

  private clearFocusTimeout() {
    if (this.focusTimeoutId !== undefined) {
      clearTimeout(this.focusTimeoutId);
      this.focusTimeoutId = undefined;
    }
  }

  /** Clears the selection from the leading "All" row. */
  selectAll(event?: Event) {
    event?.stopPropagation();
    this.stagedValues.set([]);
    this.commitIfInstant();
  }

  /** True when any option has a description, so labels get a fixed column. */
  /** True when option `i` is the first visible option of a named section. */
  startsSection(i: number): boolean {
    const options = this.filteredOptions();
    const section = options[i]?.section;
    return (
      section !== undefined &&
      !this.searchQuery() &&
      (i === 0 || options[i - 1].section !== section)
    );
  }

  readonly hasDescriptions = computed(() =>
    this.options().some((opt) => !!opt.description),
  );

  /**
   * Multi-select shows checkboxes. Single-select shows only a checkmark on the
   * chosen row (blank on the rest), like a standard menu, instead of radios.
   */
  indicatorIcon(selected: boolean): string {
    if (this.mode() === 'multi') {
      return selected ? 'check_box' : 'check_box_outline_blank';
    }
    return selected ? 'check' : '';
  }

  isStaged(value: string): boolean {
    return this.stagedValueSet().has(value);
  }

  toggleOption(option: RackFilterOption, event?: Event) {
    event?.stopPropagation();
    if (option.disabled) {
      return;
    }

    if (this.mode() === 'single') {
      // One pick per section; menus without sections keep a single pick.
      const sectionOf = (value: string) =>
        this.options().find((o) => o.value === value)?.section;
      this.stagedValues.set([
        ...this.stagedValues().filter(
          (v) =>
            option.section !== undefined && sectionOf(v) !== option.section,
        ),
        option.value,
      ]);
      this.commitIfInstant();
      return;
    }

    const current = this.stagedValues();
    if (current.includes(option.value)) {
      this.stagedValues.set(current.filter((v) => v !== option.value));
    } else {
      this.stagedValues.set([...current, option.value]);
    }
    this.commitIfInstant();
  }

  /**
   * In `instant` mode, applies the staged selection right away. Single-select
   * menus close after a pick; multi-select menus stay open for more picks.
   */
  private commitIfInstant() {
    if (this.applyMode() !== 'instant') {
      return;
    }
    const committed = [...this.stagedValues()];
    this.selectedValues.set(committed);
    this.apply.emit({
      selectedValues: committed,
      formattedLabel: formatFilterChipLabel(
        this.categoryLabel(),
        committed,
        this.options(),
      ),
    });
    if (this.mode() === 'single') {
      this.isApplying = true;
      // MatMenu has no close() method; MatMenuTrigger listens to `closed`.
      // tslint:disable-next-line:angular-no-event-emitter-outside-declaring-class
      this.matMenu().closed.emit('click');
    }
  }

  private optionRows(): HTMLElement[] {
    const surface = this.surfaceRef()?.nativeElement;
    return surface
      ? Array.from(
          surface.querySelectorAll<HTMLElement>(
            '.filter-option-row:not(:disabled)',
          ),
        )
      : [];
  }

  selectAllFiltered(event?: Event) {
    event?.stopPropagation();
    const currentSet = new Set(this.stagedValues());
    for (const opt of this.filteredOptions()) {
      if (!opt.disabled) {
        currentSet.add(opt.value);
      }
    }
    this.stagedValues.set([...currentSet]);
    this.commitIfInstant();
  }

  clearStagedSelection(event?: Event) {
    event?.stopPropagation();
    this.stagedValues.set([]);
    this.commitIfInstant();
  }

  onSearchInput(event: Event) {
    const val = (event.target as HTMLInputElement)?.value ?? '';
    this.searchQuery.set(val);
  }

  clearSearch(event?: Event) {
    event?.stopPropagation();
    this.searchQuery.set('');
    this.searchInputRef()?.nativeElement?.focus();
  }

  /**
   * Prevents MatMenu's FocusKeyManager from hijacking typing or caret keys
   * while allowing Escape, ArrowDown/ArrowUp, and Tab to reach `onSurfaceKeydown`.
   */
  onSearchInputKeydown(event: KeyboardEvent) {
    if (
      event.key !== 'Escape' &&
      event.key !== 'ArrowDown' &&
      event.key !== 'ArrowUp' &&
      event.key !== 'Tab'
    ) {
      event.stopPropagation();
    }
  }

  /**
   * Keeps MatMenu's typeahead out of the search field, traps Tab inside the
   * menu surface, and adds arrow-key navigation across option rows (MatMenu
   * only manages `mat-menu-item`s).
   */
  onSurfaceKeydown(event: KeyboardEvent) {
    if (event.key === 'Escape') {
      return;
    }
    const isSearchInput =
      event.target === this.searchInputRef()?.nativeElement;
    if (event.key === 'Tab') {
      const focusables = this.focusableElements();
      if (focusables.length === 0) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      const idx = focusables.indexOf(event.target as HTMLElement);
      const next = event.shiftKey
        ? idx <= 0
          ? focusables.length - 1
          : idx - 1
        : idx < 0
          ? 0
          : (idx + 1) % focusables.length;
      focusables[next]?.focus();
      return;
    }
    if (
      isSearchInput &&
      event.key !== 'ArrowDown' &&
      event.key !== 'ArrowUp'
    ) {
      return;
    }
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) {
      return;
    }
    const rows = this.optionRows();
    if (rows.length === 0) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    const current = rows.indexOf(event.target as HTMLElement);
    let next = 0;
    if (event.key === 'End') {
      next = rows.length - 1;
    } else if (event.key === 'ArrowDown') {
      next = current < 0 ? 0 : (current + 1) % rows.length;
    } else if (event.key === 'ArrowUp') {
      next = current <= 0 ? rows.length - 1 : current - 1;
    }
    rows[next]?.focus();
  }

  private focusableElements(): HTMLElement[] {
    const surface = this.surfaceRef()?.nativeElement;
    return surface
      ? Array.from(
          surface.querySelectorAll<HTMLElement>(
            'button:not(:disabled), input:not(:disabled), [tabindex]:not([tabindex="-1"])',
          ),
        )
      : [];
  }

  onApply(event?: Event) {
    event?.stopPropagation();
    this.isApplying = true;
    const committed = [...this.stagedValues()];
    this.selectedValues.set(committed);
    const formattedLabel = formatFilterChipLabel(
      this.categoryLabel(),
      committed,
      this.options(),
    );
    this.apply.emit({
      selectedValues: committed,
      formattedLabel,
    });
    // MatMenu has no close() method; MatMenuTrigger listens to `closed`.
    // tslint:disable-next-line:angular-no-event-emitter-outside-declaring-class
    this.matMenu().closed.emit('click');
  }

  onCancel(event?: Event) {
    event?.stopPropagation();
    this.stagedValues.set([...this.selectedValues()]);
    this.searchQuery.set('');
    this.cancel.emit();
    // MatMenu has no close() method; MatMenuTrigger listens to `closed`.
    // tslint:disable-next-line:angular-no-event-emitter-outside-declaring-class
    this.matMenu().closed.emit('click');
  }

  onMenuClosed() {
    this.clearFocusTimeout();
    if (!this.isApplying) {
      // Roll back uncommitted staged changes on backdrop click or Escape key
      this.stagedValues.set([...this.selectedValues()]);
    }
    this.isApplying = false;
    this.searchQuery.set('');
  }
}
