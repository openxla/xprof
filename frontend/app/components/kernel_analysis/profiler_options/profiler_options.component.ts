import {CommonModule} from '@angular/common';
import {
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  inject,
  Input,
  OnDestroy,
  OnInit,
} from '@angular/core';
import {FormGroup, ReactiveFormsModule} from '@angular/forms';
import {MatButtonModule} from '@angular/material/button';
import {MatButtonToggleModule} from '@angular/material/button-toggle';
import {MatCheckboxModule} from '@angular/material/checkbox';
import {MatDialog, MatDialogModule} from '@angular/material/dialog';
import {MatDividerModule} from '@angular/material/divider';
import {MatIconModule} from '@angular/material/icon';
import {type MatInput, MatInputModule} from '@angular/material/input';
import {MatRadioModule} from '@angular/material/radio';
import {MatSelectModule} from '@angular/material/select';
import {
  DATA_SERVICE_INTERFACE_TOKEN,
  type DataServiceV2Interface,
} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {EMPTY, Observable, of, ReplaySubject} from 'rxjs';
import {catchError, startWith, switchMap, takeUntil} from 'rxjs/operators';
import {
  COMPONENT_TO_GROUP_NAME,
  COMPONENT_TO_SEARCH_KEYWORD,
  ComponentType,
} from '../data/data_component_keywords';
import {
  filterValidCounterIndices,
  MIN_SAMPLING_INTERVAL_US,
} from '../data/data_sampling_info';
import {TPU_GENERATIONS, TpuGeneration} from '../data/data_tpu_generations';
import {CounterSelectionComponent} from '../shared/components/counter_selection/counter_selection.component';
import {
  Counter,
  CounterSelectionConfig,
} from '../shared/components/counter_selection/types';

function getDeviceId(gen: unknown): string | null {
  if (!(gen instanceof TpuGeneration)) {
    return null;
  }
  return gen.id.length > 0 ? gen.id : null;
}

/**
 * Component representing the "Profiler Options" step of a kernel analysis sequence.
 * Now customized for Periodic Counter Sampling.
 */
@Component({
  selector: 'app-profiler-options',
  standalone: true,
  imports: [
    CommonModule,
    ReactiveFormsModule,
    MatDialogModule,
    MatRadioModule,
    MatInputModule,
    MatCheckboxModule,
    MatIconModule,
    MatButtonModule,
    MatButtonToggleModule,
    MatSelectModule,
    MatDividerModule,
  ],
  templateUrl: './profiler_options.component.html',
  styleUrls: ['./profiler_options.component.css'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ProfilerOptionsComponent implements OnInit, OnDestroy {
  @Input() formGroup?: FormGroup;

  readonly componentTabs: ReadonlyArray<{
    readonly id: ComponentType;
    readonly groupName: string;
    readonly label: string;
  }> = Object.values(ComponentType).map((id) => ({
    id,
    groupName: COMPONENT_TO_GROUP_NAME[id],
    label: id.toUpperCase(),
  }));

  readonly invalidErrorStateMatcher: MatInput['errorStateMatcher'] = {
    isErrorState: (control) => Boolean(control?.invalid),
  };

  protected readonly minSamplingIntervalUs = MIN_SAMPLING_INTERVAL_US;

  selectedComponent: ComponentType = ComponentType.TC;
  tpuGenerations = TPU_GENERATIONS;
  allCounters: Counter[] = [];

  private readonly dataService: DataServiceV2Interface = inject(
    DATA_SERVICE_INTERFACE_TOKEN,
  );
  private readonly dialog = inject(MatDialog);
  private readonly cdr = inject(ChangeDetectorRef);
  private readonly destroyed = new ReplaySubject<void>(1);

  ngOnInit() {
    if (!this.formGroup) {
      throw new Error('formGroup is required');
    }
    this.formGroup.statusChanges
      .pipe(takeUntil(this.destroyed))
      .subscribe(() => {
        this.cdr.markForCheck();
      });

    const deviceNameControl = this.formGroup.get('device_name');
    if (deviceNameControl) {
      deviceNameControl.valueChanges
        .pipe(
          startWith(deviceNameControl.value),
          switchMap((tpuGen) => {
            const deviceId = getDeviceId(tpuGen);
            return deviceId ? this.fetchCounters(deviceId) : of([]);
          }),
          takeUntil(this.destroyed),
        )
        .subscribe((data: unknown) => {
          if (Array.isArray(data)) {
            this.allCounters = data;
            this.cdr.markForCheck();
          }
        });
    }
  }

  ngOnDestroy() {
    this.destroyed.next();
    this.destroyed.complete();
  }

  fetchCounters(deviceType: string): Observable<unknown> {
    this.allCounters = [];
    return this.dataService
      .getData(
        '',
        'perf_counters',
        '',
        new Map([
          ['names_only', '1'],
          ['device_type', deviceType],
        ]),
        {updateSearchParams: false},
      )
      .pipe(
        catchError((error: unknown) => {
          console.error('Failed to fetch counters:', error);
          return EMPTY;
        }),
      );
  }

  convertValuesToIndices(
    counters: Counter[],
  ): Array<{name: string; index: number}> {
    if (!counters || counters.length === 0) return [];

    const validCounters = counters.filter(
      (c) => c != null && typeof c.val === 'number' && Number.isFinite(c.val),
    );
    if (validCounters.length === 0) return [];

    let minVal = Infinity;
    for (const c of validCounters) {
      if (c.val < minVal) {
        minVal = c.val;
      }
    }

    return validCounters
      .map((c) => {
        const name = typeof c.name === 'string' ? c.name : '';
        const parts = name.split('unprivileged_');
        const shortName = parts[parts.length - 1];
        const index = Math.floor((c.val - minVal) / 8);
        return {name: shortName, index};
      })
      .sort((a, b) => a.index - b.index);
  }

  getCounters(groupName: string): Array<{name: string; index: number}> {
    const component = Object.values(ComponentType).find(
      (c) => COMPONENT_TO_GROUP_NAME[c as ComponentType] === groupName,
    ) as ComponentType | undefined;

    if (component) {
      const keyword = COMPONENT_TO_SEARCH_KEYWORD[component];
      const counters = this.allCounters.filter(
        (c) => typeof c?.name === 'string' && c.name.includes(keyword),
      );
      return this.convertValuesToIndices(counters);
    }
    return [];
  }

  isComponentInUse(groupName: string): boolean {
    return this.getSelectedCountersCount(groupName) > 0;
  }

  isComponentInvalid(groupName: string): boolean {
    return Boolean(this.formGroup?.get(groupName)?.invalid);
  }

  getIntervalError(groupName: string): string {
    const control = this.formGroup?.get(`${groupName}.interval_us`);
    if (control?.hasError('min') || control?.hasError('max')) {
      return `Must be between ${MIN_SAMPLING_INTERVAL_US} and 2147483647`;
    }
    if (control?.hasError('integer')) {
      return 'Must be a whole number';
    }
    return '';
  }

  getScalingError(groupName: string): string {
    const control = this.formGroup?.get(`${groupName}.scaling`);
    if (control?.hasError('min') || control?.hasError('max')) {
      return 'Must be between 0 and 63';
    }
    if (control?.hasError('integer')) {
      return 'Must be a whole number';
    }
    return '';
  }

  getSelectedCountersCount(groupName: string): number {
    if (!this.formGroup) {
      return 0;
    }
    const group = this.formGroup.get(groupName);
    return filterValidCounterIndices(group?.get('indices')?.value).length;
  }

  openCustomizeDialog(groupName: string) {
    if (!this.formGroup) {
      return;
    }
    const counters = this.getCounters(groupName);
    const config: CounterSelectionConfig = {
      exactMatchForPureNumbers: true,
      groups: [
        {
          name: 'Available Counters',
          counters: counters.map((c) => ({
            id: String(c.index),
            label: c.name,
          })),
          expandByDefault: true,
        },
      ],
    };

    const group = this.formGroup.get(groupName);
    const selectedIds = filterValidCounterIndices(
      group?.get('indices')?.value,
    ).map((v) => String(v));

    const dialogRef = this.dialog.open(CounterSelectionComponent, {
      width: '1150px',
      maxWidth: 'none',
      height: '650px',
      data: {
        config,
        selectedIds,
      },
    });

    dialogRef
      .afterClosed()
      .pipe(takeUntil(this.destroyed))
      .subscribe((result: string[] | undefined) => {
        if (result) {
          const numericIndices = result
            .map((id) => (id.trim() === '' ? Number.NaN : Number(id)))
            .filter((index) => Number.isInteger(index) && index >= 0)
            .sort((a, b) => a - b);
          group?.get('indices')?.setValue(numericIndices);
          this.cdr.markForCheck();
        }
      });
  }
}
