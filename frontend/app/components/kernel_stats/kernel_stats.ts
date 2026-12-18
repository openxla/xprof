import {ChangeDetectionStrategy, Component, inject, Input, OnDestroy} from '@angular/core';
import {Store} from '@ngrx/store';
import {SimpleDataTable} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {getKernelStatsDataState} from 'org_xprof/frontend/app/store/common_data_store/selectors';
import {ReplaySubject} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

/** A Kernel Stats component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,standalone: false,
  selector: 'kernel-stats',
  templateUrl: './kernel_stats.ng.html',
  styleUrls: ['./kernel_stats.scss']
})
export class KernelStats implements OnDestroy {
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly store: Store<{}> = inject(Store);
  data: SimpleDataTable|null = null;
  hasDataRow = false;
  @Input() sessionId = '';
  @Input() tool = '';
  @Input() host = '';

  constructor() {
    this.store
      .select(getKernelStatsDataState)
      .pipe(takeUntil(this.destroyed))
      .subscribe((data: SimpleDataTable | null) => {
        this.update(data);
      });
  }

  ngOnDestroy() {
    this.destroyed.next();
    this.destroyed.complete();
  }

  update(data: SimpleDataTable|null) {
    this.data = data;
    this.hasDataRow = !!(data) && !!(data.rows) && data.rows.length > 0;
  }
}
