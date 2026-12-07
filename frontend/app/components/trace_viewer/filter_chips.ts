import {
  afterNextRender,
  ChangeDetectionStrategy,
  Component,
  EventEmitter,
  inject,
  Injector,
  Input,
  Output,
  viewChildren,
} from '@angular/core';
import {
  MatAutocomplete,
  MatAutocompleteTrigger,
} from '@angular/material/autocomplete';
import {MatCheckbox} from '@angular/material/checkbox';
import {MatChipEditedEvent, MatChipRow} from '@angular/material/chips';
import {BehaviorSubject} from 'rxjs';
import {
  FilterFieldCategory,
  FilterOperatorType,
  type FilterChangeEvent,
  type FilterEntry,
  type FilterRemoveEvent,
  type FilterValue,
} from './trace_viewer_typings';

const CHIP_TEXT_MAX_LENGTH = 15;

/**
 * Component to display a list of selected filter chips
 */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,
  standalone: false,
  selector: 'filter-chips',
  template: `
    <mat-chip-grid #chipGrid>
      <ng-container *ngFor="let filter of filters; let idx = index">
        <mat-chip-row
          matAutocompleteOrigin #origin="matAutocompleteOrigin"
          (removed)="remove(idx)"
          [editable]="!hasChipOptions(filter)"
          (edited)="edit(idx, $event)"
          [value]="filter.value"
          [aria-description]="getChipAriaDescription(filter)"
          [matTooltip]="getTooltip(filter)"
          (click)="onClickChip($event, filter, idx)"
          (keydown.enter)="onChipEnter($event, filter, idx)"
          class="filter-chip">
            {{getFilterShortenString(filter)}}
          <button matChipRemove [attr.aria-label]="'remove filter ' + filter.field.displayName">
            <mat-icon>cancel</mat-icon>
          </button>
          <input
            hidden
            #optionTrigger="matAutocompleteTrigger"
            [matAutocompleteConnectedTo]="origin"
            [matAutocomplete]="chipValueOptionsAuto"
            [attr.aria-label]="'Filter options for ' + filter.field.displayName"
            [id]="'chip-dummy-input-' + idx"
            class="chip-dummy-input" />
        </mat-chip-row>
        <!--
          Confirm sits outside <mat-option> and handles Enter/Space directly so
          capture-phase page-level key handlers calling preventDefault() cannot
          cancel confirmation, while stopPropagation() shields bubble-phase
          handlers. Each <mat-checkbox> shields both Space and Enter
          (keydown/keyup) ahead of MatOption's select-and-close handler and
          bubble-phase page-level key handlers (native checkbox <input>
          elements already bypass canvas key interception).
        -->
        <mat-autocomplete
          #chipValueOptionsAuto
          class="dense"
          panelWidth="fit-content"
          (closed)="onPanelClosed(chipValueOptionsAuto)">
          <div style="display:flex;flex-direction:column;">
            <button
              mat-stroked-button
              color="primary"
              style="margin:10px;"
              (click)="onChipMultiSelectUpdateConfirm()"
              (keydown.enter)="onConfirmKey($event)"
              (keydown.space)="onConfirmSpaceKeydown($event)"
              (keyup.space)="onConfirmKey($event)">
              Confirm
            </button>
            <mat-option>
              <mat-checkbox
                #selectAllCheckbox
                class="example-margin"
                [checked]="allOptionsSelected"
                (click)="onOperateAll($event)"
                (keydown.enter)="$event.preventDefault(); $event.stopPropagation()"
                (keyup.enter)="$event.stopPropagation()"
                (keydown.space)="$event.stopPropagation()"
                (keyup.space)="$event.stopPropagation()">
                {{allOptionsLabel}}
              </mat-checkbox>
            </mat-option>
            <mat-option *ngFor="let option of (autoChipValueOptions | async) trackBy:trackByValue"
              [value]="option.value" >
              <mat-checkbox
                class="example-margin"
                [(ngModel)]="option.checked"
                (click)="onClickChipOption($event)"
                (keydown.enter)="$event.preventDefault(); $event.stopPropagation()"
                (keyup.enter)="$event.stopPropagation()"
                (keydown.space)="$event.stopPropagation()"
                (keyup.space)="$event.stopPropagation()">
                {{option.value}}
              </mat-checkbox>
            </mat-option>
          </div>
        </mat-autocomplete>
      </ng-container>
    </mat-chip-grid>
`,
  styleUrls: ['./trace_viewer.scss'],
})
export class FilterChips {
  @Input() filters: FilterEntry[] = [];
  @Input() hosts: string[] = [];
  @Input() processes: string[] = [];

  @Output() readonly filterChanged = new EventEmitter<FilterChangeEvent>();
  @Output() readonly filterRemoved = new EventEmitter<FilterRemoveEvent>();
  private readonly optionTriggers =
    viewChildren<MatAutocompleteTrigger>('optionTrigger');
  private readonly selectAllCheckboxes =
    viewChildren<MatCheckbox>('selectAllCheckbox');
  private readonly chipRows = viewChildren(MatChipRow);
  private readonly injector = inject(Injector);

  autoChipValueOptions = new BehaviorSubject<FilterValue[]>([]);
  onEditChipIndex = -1;

  get allOptionsSelected(): boolean {
    const options = this.autoChipValueOptions.value;
    return options.length > 0 && options.every((option) => option.checked);
  }

  get allOptionsLabel() {
    return this.allOptionsSelected
      ? 'Deselect All'
      : 'Select All Displayed Options';
  }

  onOperateAll(e: Event) {
    e.stopPropagation();
    const allOptionsSelected = this.allOptionsSelected;
    this.autoChipValueOptions.value.forEach((option) => {
      option.checked = !allOptionsSelected;
    });
  }

  trackByValue(index: number, option: FilterValue): string {
    return option.value || '';
  }

  onClickChip(e: Event, filter: FilterEntry, index: number) {
    e.stopPropagation();
    this.toggleChipOptionsPanel(filter, index);
  }

  onClickChipOption(e: Event) {
    e.stopPropagation();
  }

  protected hasChipOptions(filter: FilterEntry): boolean {
    return this.getChipOptionValues(filter).length > 0;
  }

  protected getChipAriaDescription(filter: FilterEntry): string {
    const action = this.hasChipOptions(filter) ? 'open options for' : 'edit';
    return `press enter to ${action} filter ${filter.field.displayName}`;
  }

  /**
   * Toggles the options panel on Enter for a dropdown chip instead of
   * MatChipRow's default Enter-to-edit, moving focus into a newly opened panel
   * so its options are keyboard-operable. Chips without options fall through so
   * inline edit still works.
   */
  protected onChipEnter(e: Event, filter: FilterEntry, index: number): void {
    if (!this.hasChipOptions(filter)) return;
    e.preventDefault();
    e.stopPropagation();
    if (e instanceof KeyboardEvent && e.repeat) return;
    if (!this.toggleChipOptionsPanel(filter, index)) return;
    afterNextRender(
      () => {
        this.selectAllCheckboxes()[index]?.focus();
      },
      {
        injector: this.injector,
      },
    );
  }

  getChipOptions(filter: FilterEntry) {
    const selectedValues = new Set(filter.value.split(','));
    return this.getChipOptionValues(filter).map((value) => ({
      value,
      checked: selectedValues.has(value),
    }));
  }

  /**
   * Stops Space keydown on the Confirm button from scrolling or reaching
   * page-level key handlers; confirmation runs on Space keyup via onConfirmKey.
   */
  protected onConfirmSpaceKeydown(e: Event): void {
    e.preventDefault();
    e.stopPropagation();
  }

  /**
   * Confirms the selection on Enter keydown or Space keyup on the Confirm
   * button without relying on the native button click, which page-level key
   * handlers may cancel. Preventing the default also stops that click from
   * confirming a second time.
   */
  protected onConfirmKey(e: Event): void {
    e.preventDefault();
    e.stopPropagation();
    this.onChipMultiSelectUpdateConfirm();
  }

  onChipMultiSelectUpdateConfirm() {
    const updatedChipValue = this.autoChipValueOptions.value
      .filter((option) => option.checked)
      .map((option) => option.value)
      .join(',');
    const trigger = this.optionTriggers()[this.onEditChipIndex];
    if (this.onEditChipIndex >= 0) {
      this.filterChanged.next({
        value: updatedChipValue,
        index: this.onEditChipIndex,
      });
    }
    trigger?.closePanel();
    // Reset after closePanel(): its synchronous `closed` emit runs
    // onPanelClosed, which reads onEditChipIndex to restore chip focus.
    this.onEditChipIndex = -1;
  }

  /**
   * Returns focus to the invoking chip when the options panel closes with focus
   * inside it, so keyboard users are not left on the page body.
   */
  protected onPanelClosed(autocomplete: MatAutocomplete): void {
    const panel: HTMLElement | undefined = autocomplete.panel?.nativeElement;
    if (panel?.contains(document.activeElement)) {
      this.chipRows()[this.onEditChipIndex]?.focus();
    }
    this.onEditChipIndex = -1;
  }

  remove(index: number) {
    this.filterRemoved.next({index});
  }

  edit(index: number, event: MatChipEditedEvent) {
    this.filterChanged.next({value: event.value, index});
  }

  getTooltip(filter: FilterEntry) {
    return `${filter.field?.displayName}${filter.operator.value}${filter.value}`;
  }

  getFilterShortenString(filter: FilterEntry) {
    const filterString = this.getTooltip(filter);
    return filterString.length <= CHIP_TEXT_MAX_LENGTH
      ? filterString
      : filterString.substring(0, CHIP_TEXT_MAX_LENGTH) + '...';
  }

  private toggleChipOptionsPanel(filter: FilterEntry, index: number): boolean {
    const trigger = this.optionTriggers()[index];
    if (!trigger) return false;
    if (trigger.panelOpen) {
      // Reset before closePanel() so onPanelClosed skips refocusing the chip.
      this.onEditChipIndex = -1;
      trigger.closePanel();
      return false;
    }
    for (const otherTrigger of this.optionTriggers()) {
      if (otherTrigger.panelOpen) {
        this.onEditChipIndex = -1;
        otherTrigger.closePanel();
      }
    }
    const options = this.getChipOptions(filter);
    if (options.length === 0) return false;
    this.onEditChipIndex = index;
    this.autoChipValueOptions.next(options);
    trigger.openPanel();
    return true;
  }

  private getChipOptionValues(filter: FilterEntry): readonly string[] {
    if (
      !filter.field.hasMultiSelectOptions ||
      filter.operator.value !== FilterOperatorType.EXACT
    ) {
      return [];
    }
    const {category} = filter.field.info;
    if (category === FilterFieldCategory.HOST) return this.hosts;
    if (category === FilterFieldCategory.PROCESS) return this.processes;
    return [];
  }
}
