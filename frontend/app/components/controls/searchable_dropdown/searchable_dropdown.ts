import {CommonModule} from '@angular/common';
import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  EventEmitter,
  Input,
  OnChanges,
  OnDestroy,
  Output,
  QueryList,
  SimpleChanges,
  ViewChild,
  ViewChildren,
} from '@angular/core';
import {MatOption, MatOptionModule} from '@angular/material/core';
import {MatFormFieldModule} from '@angular/material/form-field';
import {MatIconModule} from '@angular/material/icon';
import {MatSelect, MatSelectModule} from '@angular/material/select';

function arraysEqual(a: readonly string[], b: readonly string[]): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/**
 * A reusable standalone component for a searchable dropdown.
 */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,
  standalone: true,
  selector: 'app-searchable-dropdown',
  templateUrl: './searchable_dropdown.ng.html',
  styleUrls: ['./searchable_dropdown.scss'],
  imports: [
    CommonModule,
    MatSelectModule,
    MatFormFieldModule,
    MatIconModule,
    MatOptionModule,
  ],
})
export class SearchableDropdown implements AfterViewInit, OnChanges, OnDestroy {
  @Input() itemList: string[] = [];
  @Input() selectedItem = '';
  @Input() label = '';
  @Input() filterAriaLabel = 'Filter items';
  @Input() noMatchesText = 'No matching items';
  @Output() readonly selectionChange = new EventEmitter<string>();
  @ViewChild('searchBox') searchBox?: ElementRef<HTMLElement>;
  @ViewChild('searchInput') searchInput?: ElementRef<HTMLInputElement>;
  @ViewChild(MatSelect) matSelect?: MatSelect;
  @ViewChildren(MatOption) matOptions?: QueryList<MatOption>;
  @ViewChildren(MatOption, {read: ElementRef})
  matOptionElements?: QueryList<ElementRef<HTMLElement>>;

  itemMatches: boolean[] = [];
  hasMatchingItems = false;

  private filterTextInternal = '';
  private focusTimerId?: ReturnType<typeof setTimeout>;
  private activeSyncTimerId?: ReturnType<typeof setTimeout>;
  private matOptionsSub?: {unsubscribe(): void};
  protected isPanelOpen = false;
  private activeOptionIndex = -1;

  protected get activeOptionId(): string | null {
    if (!this.isPanelOpen || this.activeOptionIndex < 0) {
      return null;
    }
    return this.matOptions?.get(this.activeOptionIndex)?.id ?? null;
  }

  protected get panelId(): string | null {
    return this.isPanelOpen && this.matSelect
      ? `${this.matSelect.id}-panel`
      : null;
  }

  get filterText(): string {
    return this.filterTextInternal;
  }

  set filterText(value: string) {
    this.filterTextInternal = value;
    this.updateFilteredState();
  }

  ngAfterViewInit(): void {
    this.matOptionsSub = this.matOptions?.changes.subscribe(() => {
      if (this.isPanelOpen) {
        this.scheduleActiveOptionSync(true, true);
      }
    });
  }

  ngOnChanges(changes: SimpleChanges): void {
    const itemListChange = changes['itemList'];
    let listContentsChanged = false;
    if (itemListChange) {
      const isFirstChange = itemListChange.isFirstChange();
      listContentsChanged =
        !isFirstChange &&
        !arraysEqual(
          itemListChange.previousValue ?? [],
          itemListChange.currentValue ?? [],
        );
      if (isFirstChange || listContentsChanged) {
        if (listContentsChanged) {
          this.filterTextInternal = '';
          this.activeOptionIndex = -1;
        }
        this.updateFilteredState(isFirstChange);
        if (listContentsChanged && this.isPanelOpen) {
          this.scheduleActiveOptionSync(true, true);
        }
      }
    }

    const selectedItemChange = changes['selectedItem'];
    if (
      selectedItemChange &&
      !selectedItemChange.isFirstChange() &&
      !listContentsChanged &&
      this.isPanelOpen
    ) {
      this.scheduleActiveOptionSync(true, true);
    }
  }

  private updateFilteredState(syncActive = true): void {
    if (!this.itemList?.length) {
      this.itemMatches = [];
      this.hasMatchingItems = false;
      if (syncActive && this.isPanelOpen) {
        this.setActiveOptionIndex(-1);
      }
      return;
    }
    const filter = this.filterTextInternal.trim().toLowerCase();
    if (!filter) {
      this.itemMatches = this.itemList.map(() => true);
      this.hasMatchingItems = true;
      if (syncActive && this.isPanelOpen) {
        this.syncActiveOption(false);
        this.scheduleActiveOptionSync(false, true);
      }
      return;
    }
    let anyMatch = false;
    this.itemMatches = this.itemList.map((item) => {
      const matched = item.toLowerCase().includes(filter);
      if (matched) {
        anyMatch = true;
      }
      return matched;
    });
    this.hasMatchingItems = anyMatch;
    if (syncActive && this.isPanelOpen) {
      this.syncActiveOption(false);
      this.scheduleActiveOptionSync(false, true);
    }
  }

  onOpenedChange(opened: boolean): void {
    this.isPanelOpen = opened;
    this.clearFocusTimer();
    this.clearActiveSyncTimer();
    if (opened) {
      this.syncActiveOption(true);
      this.focusTimerId = setTimeout(() => {
        this.focusTimerId = undefined;
        if (this.isPanelOpen) {
          this.searchInput?.nativeElement.focus();
          this.syncActiveOption(false, true);
        }
      }, 0);
    } else {
      this.setActiveOptionIndex(-1);
      this.filterText = '';
    }
  }

  onFilterInput(event: Event): void {
    const target = event.target;
    if (target instanceof HTMLInputElement) {
      this.filterText = target.value;
    }
  }

  onSearchKeydown(event: KeyboardEvent): void {
    if (event.isComposing) {
      event.stopPropagation();
      return;
    }
    if (event.key === 'Tab') {
      event.stopPropagation();
      if (event.altKey || event.ctrlKey || event.metaKey) {
        return;
      }
      this.matSelect?.focus();
      this.matSelect?.close();
      return;
    }
    const hasModifier =
      event.altKey || event.ctrlKey || event.metaKey || event.shiftKey;
    if (event.key === 'Escape') {
      if (hasModifier) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      this.matSelect?.close();
      this.matSelect?.focus();
      return;
    }
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      event.stopPropagation();
      if (!hasModifier) {
        this.moveActiveOption(event.key === 'ArrowDown' ? 1 : -1);
      }
      return;
    }
    if (event.key === 'Enter') {
      event.preventDefault();
      event.stopPropagation();
      if (!hasModifier) {
        this.selectActiveOption();
      }
      return;
    }
    event.stopPropagation();
  }

  emitSelectionChange(): void {
    this.selectionChange.emit(this.selectedItem);
  }

  ngOnDestroy(): void {
    this.isPanelOpen = false;
    this.clearFocusTimer();
    this.clearActiveSyncTimer();
    this.matOptionsSub?.unsubscribe();
  }

  private clearFocusTimer(): void {
    if (this.focusTimerId !== undefined) {
      clearTimeout(this.focusTimerId);
      this.focusTimerId = undefined;
    }
  }

  private clearActiveSyncTimer(): void {
    if (this.activeSyncTimerId !== undefined) {
      clearTimeout(this.activeSyncTimerId);
      this.activeSyncTimerId = undefined;
    }
  }

  private scheduleActiveOptionSync(
    preferSelected: boolean,
    scrollIntoView = false,
  ): void {
    this.clearActiveSyncTimer();
    this.activeSyncTimerId = setTimeout(() => {
      this.activeSyncTimerId = undefined;
      if (this.isPanelOpen) {
        this.syncActiveOption(preferSelected, scrollIntoView);
      }
    }, 0);
  }

  private getMatchingIndices(): number[] {
    const indices: number[] = [];
    for (let i = 0; i < this.itemMatches.length; i++) {
      if (this.itemMatches[i]) {
        indices.push(i);
      }
    }
    return indices;
  }

  private syncActiveOption(
    preferSelected: boolean,
    scrollIntoView = false,
  ): void {
    const matching = this.getMatchingIndices();
    if (!matching.length) {
      this.setActiveOptionIndex(-1);
      return;
    }
    if (
      !preferSelected &&
      this.activeOptionIndex >= 0 &&
      this.itemMatches[this.activeOptionIndex]
    ) {
      this.setActiveOptionIndex(this.activeOptionIndex, scrollIntoView);
      return;
    }
    if (preferSelected) {
      const selectedIndex = this.itemList.indexOf(this.selectedItem);
      if (selectedIndex >= 0 && this.itemMatches[selectedIndex]) {
        this.setActiveOptionIndex(selectedIndex, scrollIntoView);
        return;
      }
    }
    this.setActiveOptionIndex(matching[0], scrollIntoView);
  }

  private moveActiveOption(delta: 1 | -1): void {
    this.clearActiveSyncTimer();
    const matching = this.getMatchingIndices();
    if (!matching.length) {
      this.setActiveOptionIndex(-1);
      return;
    }
    const currentPos = matching.indexOf(this.activeOptionIndex);
    let nextPos: number;
    if (currentPos === -1) {
      nextPos = delta > 0 ? 0 : matching.length - 1;
    } else {
      nextPos = Math.max(0, Math.min(matching.length - 1, currentPos + delta));
    }
    this.setActiveOptionIndex(matching[nextPos], true);
  }

  private selectActiveOption(): void {
    if (
      !this.hasMatchingItems ||
      this.activeOptionIndex < 0 ||
      !this.itemMatches[this.activeOptionIndex]
    ) {
      return;
    }
    this.matOptionElements?.get(this.activeOptionIndex)?.nativeElement.click();
  }

  private setActiveOptionIndex(index: number, scrollIntoView = false): void {
    this.matOptions?.forEach((option) => {
      option.setInactiveStyles();
    });
    this.activeOptionIndex = index;
    if (index < 0) {
      return;
    }
    this.matOptions?.get(index)?.setActiveStyles();
    const optionEl = this.matOptionElements?.get(index)?.nativeElement;
    if (scrollIntoView && optionEl) {
      this.scrollOptionIntoView(optionEl);
    }
  }

  private scrollOptionIntoView(optionEl: HTMLElement): void {
    const panel = this.matSelect?.panel?.nativeElement;
    if (!(panel instanceof HTMLElement)) {
      return;
    }
    const optionRect = optionEl.getBoundingClientRect();
    if (optionRect.height === 0 && optionRect.width === 0) {
      return;
    }
    const panelRect = panel.getBoundingClientRect();
    const searchBoxRect = this.searchBox?.nativeElement.getBoundingClientRect();
    const visibleTop = searchBoxRect
      ? Math.max(panelRect.top, searchBoxRect.bottom)
      : panelRect.top;
    if (optionRect.top < visibleTop) {
      panel.scrollTop -= visibleTop - optionRect.top;
    } else if (optionRect.bottom > panelRect.bottom) {
      panel.scrollTop += optionRect.bottom - panelRect.bottom;
    }
  }
}
