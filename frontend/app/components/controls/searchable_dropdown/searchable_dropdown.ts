import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  computed,
  ElementRef,
  EventEmitter,
  Input,
  OnDestroy,
  Output,
  QueryList,
  signal,
  Signal,
  ViewChild,
  ViewChildren,
  WritableSignal,
} from '@angular/core';
import {MatOption, MatOptionModule} from '@angular/material/core';
import {MatFormFieldModule} from '@angular/material/form-field';
import {MatIconModule} from '@angular/material/icon';
import {MatSelect, MatSelectModule} from '@angular/material/select';
import {MatTooltipModule} from '@angular/material/tooltip';

/** Per-item metadata text keyed by option value. */
export type ItemMetadataMap = ReadonlyMap<string, string>;

interface DropdownOption {
  readonly value: string;
  readonly trackKey: string;
  readonly secondaryLabel: string;
  readonly tooltip: string;
  readonly searchKeys: readonly string[];
}

function buildDropdownOption(
  value: string,
  secondaryLabels: ItemMetadataMap | null | undefined,
  tooltips: ItemMetadataMap | null | undefined,
  occurrence = 0,
): DropdownOption {
  const secondaryLabel = secondaryLabels?.get(value) ?? '';
  const tooltip = tooltips?.get(value) ?? '';
  return {
    value,
    // Combine occurrence count and value to avoid NG0955 on duplicate items
    // and prevent stale MatOption selection state across equal-length list
    // reorderings or replacements.
    trackKey: `${occurrence}:${value}`,
    secondaryLabel,
    tooltip,
    // Keep each searchable field separate to prevent cross-field substring
    // matches while avoiding per-keystroke lowercasing.
    searchKeys: [value, secondaryLabel, tooltip]
      .filter(Boolean)
      .map((key) => key.toLowerCase()),
  };
}

function arraysEqual(a: readonly string[], b: readonly string[]): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function mapsEqual(
  a: ItemMetadataMap | null | undefined,
  b: ItemMetadataMap | null | undefined,
): boolean {
  if (a === b) return true;
  if (!a || !b) {
    return (a?.size ?? 0) === (b?.size ?? 0);
  }
  if (a.size !== b.size) return false;
  for (const [key, value] of a) {
    if (b.get(key) !== value || !b.has(key)) return false;
  }
  return true;
}

/**
 * A reusable standalone component for a searchable dropdown.
 */
@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  standalone: true,
  selector: 'app-searchable-dropdown',
  templateUrl: './searchable_dropdown.ng.html',
  styleUrls: ['./searchable_dropdown.scss'],
  imports: [
    MatSelectModule,
    MatFormFieldModule,
    MatIconModule,
    MatOptionModule,
    MatTooltipModule,
  ],
})
export class SearchableDropdown implements AfterViewInit, OnDestroy {
  private readonly itemListSignal = signal<readonly string[]>([]);
  private hasInitializedItemList = false;
  private readonly selectedItemSignal = signal('');
  private readonly itemSecondaryLabelsSignal = signal<
    ItemMetadataMap | null | undefined
  >(undefined);
  private readonly itemTooltipsSignal = signal<
    ItemMetadataMap | null | undefined
  >(undefined);
  private readonly filterTextSignal = signal('');
  private readonly isPanelOpenSignal = signal(false);
  private readonly activeOptionIndexSignal = signal(-1);

  protected readonly isPanelOpen: Signal<boolean> =
    this.isPanelOpenSignal.asReadonly();

  protected readonly options: Signal<readonly DropdownOption[]> = computed(
    () => {
      const secondaryLabels = this.itemSecondaryLabelsSignal();
      const tooltips = this.itemTooltipsSignal();
      const seenCounts = new Map<string, number>();
      return this.itemListSignal().map((item) => {
        const occurrence = seenCounts.get(item) ?? 0;
        seenCounts.set(item, occurrence + 1);
        return buildDropdownOption(item, secondaryLabels, tooltips, occurrence);
      });
    },
  );

  protected readonly hasSecondaryLabels: Signal<boolean> = computed(() =>
    this.options().some((option) => Boolean(option.secondaryLabel)),
  );

  protected readonly selectedOption: Signal<DropdownOption> = computed(() =>
    buildDropdownOption(
      this.selectedItemSignal(),
      this.itemSecondaryLabelsSignal(),
      this.itemTooltipsSignal(),
    ),
  );

  protected readonly itemMatches: Signal<readonly boolean[]> = computed(() => {
    const options = this.options();
    if (!options.length) {
      return [];
    }
    const filter = this.filterTextSignal().trim().toLowerCase();
    if (!filter) {
      return options.map(() => true);
    }
    return options.map((option) =>
      option.searchKeys.some((key) => key.includes(filter)),
    );
  });

  protected readonly hasMatchingItems: Signal<boolean> = computed(() =>
    this.itemMatches().some(Boolean),
  );

  @Input()
  get itemList(): readonly string[] {
    return this.itemListSignal();
  }
  set itemList(value: readonly string[] | null | undefined) {
    const next = value ?? [];
    if (!this.hasInitializedItemList) {
      this.hasInitializedItemList = true;
      this.itemListSignal.set(next);
      if (this.isPanelOpenSignal()) {
        this.syncActiveOptionForFilter();
      }
      return;
    }
    if (arraysEqual(this.itemListSignal(), next)) {
      return;
    }
    this.itemListSignal.set(next);
    this.filterTextSignal.set('');
    this.activeOptionIndexSignal.set(-1);
    if (this.isPanelOpenSignal()) {
      this.scheduleActiveOptionSync(true);
    }
  }

  @Input()
  get selectedItem(): string {
    return this.selectedItemSignal();
  }
  set selectedItem(value: string | null | undefined) {
    const next = value ?? '';
    if (next === this.selectedItemSignal()) {
      return;
    }
    this.selectedItemSignal.set(next);
    if (this.isPanelOpenSignal()) {
      this.scheduleActiveOptionSync(true);
    }
  }

  @Input() label = '';
  @Input() filterAriaLabel = 'Filter items';
  @Input() noMatchesText = 'No matching items';

  /**
   * Optional secondary badge text keyed by item string.
   *
   * Pass a new `Map` reference on updates so `OnPush` change detection picks up
   * changes; equal-content copies are ignored. Entries render as visible badge
   * text and participate in case-insensitive filtering.
   */
  @Input()
  get itemSecondaryLabels(): ItemMetadataMap | null | undefined {
    return this.itemSecondaryLabelsSignal();
  }
  set itemSecondaryLabels(value: ItemMetadataMap | null | undefined) {
    this.updateMetadataSignal(this.itemSecondaryLabelsSignal, value);
  }

  /**
   * Optional hover tooltip text keyed by item string.
   *
   * Pass a new `Map` reference on updates so `OnPush` change detection picks up
   * changes; equal-content copies are ignored. Entries render as `MatTooltip`
   * hover tooltips (exposed via `aria-describedby`) and participate in
   * case-insensitive filtering.
   */
  @Input()
  get itemTooltips(): ItemMetadataMap | null | undefined {
    return this.itemTooltipsSignal();
  }
  set itemTooltips(value: ItemMetadataMap | null | undefined) {
    this.updateMetadataSignal(this.itemTooltipsSignal, value);
  }

  @Output() readonly selectionChange: EventEmitter<string> = new EventEmitter();
  @ViewChild('searchBox') searchBox?: ElementRef<HTMLElement>;
  @ViewChild('searchInput') searchInput?: ElementRef<HTMLInputElement>;
  @ViewChild(MatSelect) matSelect?: MatSelect;
  @ViewChildren(MatOption) matOptions?: QueryList<MatOption>;
  @ViewChildren(MatOption, {read: ElementRef})
  matOptionElements?: QueryList<ElementRef<HTMLElement>>;

  private focusTimerId?: ReturnType<typeof setTimeout>;
  private activeSyncTimerId?: ReturnType<typeof setTimeout>;
  private pendingPreferSelected = false;
  private matOptionsSub?: {unsubscribe(): void};

  protected get activeOptionId(): string | null {
    const activeIndex = this.activeOptionIndexSignal();
    if (!this.isPanelOpenSignal() || activeIndex < 0) {
      return null;
    }
    return this.matOptions?.get(activeIndex)?.id ?? null;
  }

  protected get panelId(): string | null {
    return this.isPanelOpenSignal() && this.matSelect
      ? `${this.matSelect.id}-panel`
      : null;
  }

  get filterText(): string {
    return this.filterTextSignal();
  }

  set filterText(value: string) {
    this.filterTextSignal.set(value);
    this.syncActiveOptionForFilter();
  }

  ngAfterViewInit(): void {
    this.matOptionsSub = this.matOptions?.changes.subscribe(() => {
      if (this.isPanelOpenSignal()) {
        this.scheduleActiveOptionSync(true);
      }
    });
  }

  private updateMetadataSignal(
    target: WritableSignal<ItemMetadataMap | null | undefined>,
    value: ItemMetadataMap | null | undefined,
  ): void {
    if (mapsEqual(target(), value)) {
      return;
    }
    target.set(value);
    this.syncActiveOptionForMetadataChange();
  }

  private syncActiveOptionForMetadataChange(): void {
    if (this.isPanelOpenSignal() && this.filterTextSignal().trim()) {
      this.syncActiveOptionForFilter();
    }
  }

  private syncActiveOptionForFilter(): void {
    if (!this.isPanelOpenSignal()) {
      return;
    }
    if (!this.options().length) {
      this.setActiveOptionIndex(-1);
      return;
    }
    // Preserve any pending selectedItem resync scheduled earlier in the same
    // change-detection cycle so a subsequent metadata update does not downgrade
    // preferSelected back to false.
    const preferSelected = this.pendingPreferSelected;
    // Sync immediately for synchronous keyboard/ARIA updates, then defer a
    // second pass with scrolling until Angular updates option visibility and
    // layout.
    this.syncActiveOption({preferSelected});
    this.scheduleActiveOptionSync(preferSelected);
  }

  onOpenedChange(opened: boolean): void {
    this.isPanelOpenSignal.set(opened);
    this.clearFocusTimer();
    this.clearActiveSyncTimer();
    if (opened) {
      this.syncActiveOption({preferSelected: true});
      this.focusTimerId = setTimeout(() => {
        this.focusTimerId = undefined;
        if (this.isPanelOpenSignal()) {
          this.searchInput?.nativeElement.focus();
          this.syncActiveOption({preferSelected: false, scrollIntoView: true});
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

  emitSelectionChange(value: string): void {
    this.selectedItemSignal.set(value);
    this.selectionChange.emit(value);
  }

  ngOnDestroy(): void {
    this.isPanelOpenSignal.set(false);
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
    this.pendingPreferSelected = false;
  }

  private scheduleActiveOptionSync(preferSelected: boolean): void {
    // Latch preferSelected across reschedules in the same turn so a follow-up
    // filter or metadata sync cannot overwrite an earlier selectedItem update.
    const effectivePreferSelected =
      this.pendingPreferSelected || preferSelected;
    this.clearActiveSyncTimer();
    this.pendingPreferSelected = effectivePreferSelected;
    this.activeSyncTimerId = setTimeout(() => {
      this.activeSyncTimerId = undefined;
      this.pendingPreferSelected = false;
      if (this.isPanelOpenSignal()) {
        this.syncActiveOption({
          preferSelected: effectivePreferSelected,
          scrollIntoView: true,
        });
      }
    }, 0);
  }

  private getMatchingIndices(): number[] {
    const matches = this.itemMatches();
    const indices: number[] = [];
    for (let i = 0; i < matches.length; i++) {
      if (matches[i]) {
        indices.push(i);
      }
    }
    return indices;
  }

  private syncActiveOption({
    preferSelected,
    scrollIntoView = false,
  }: {
    preferSelected: boolean;
    scrollIntoView?: boolean;
  }): void {
    const matching = this.getMatchingIndices();
    if (!matching.length) {
      this.setActiveOptionIndex(-1);
      return;
    }
    const matches = this.itemMatches();
    const activeIndex = this.activeOptionIndexSignal();
    if (!preferSelected && activeIndex >= 0 && matches[activeIndex]) {
      this.setActiveOptionIndex(activeIndex, scrollIntoView);
      return;
    }
    if (preferSelected) {
      const selectedIndex = this.itemListSignal().indexOf(
        this.selectedItemSignal(),
      );
      if (selectedIndex >= 0 && matches[selectedIndex]) {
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
    const currentPos = matching.indexOf(this.activeOptionIndexSignal());
    let nextPos: number;
    if (currentPos === -1) {
      nextPos = delta > 0 ? 0 : matching.length - 1;
    } else {
      nextPos = Math.max(0, Math.min(matching.length - 1, currentPos + delta));
    }
    this.setActiveOptionIndex(matching[nextPos], true);
  }

  private selectActiveOption(): void {
    const activeIndex = this.activeOptionIndexSignal();
    if (
      !this.hasMatchingItems() ||
      activeIndex < 0 ||
      !this.itemMatches()[activeIndex]
    ) {
      return;
    }
    this.matOptionElements?.get(activeIndex)?.nativeElement.click();
  }

  private setActiveOptionIndex(index: number, scrollIntoView = false): void {
    this.matOptions?.forEach((option) => {
      option.setInactiveStyles();
    });
    this.activeOptionIndexSignal.set(index);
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
