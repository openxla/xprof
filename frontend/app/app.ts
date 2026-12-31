import {
  ChangeDetectionStrategy,
  Component,
  inject,
  OnDestroy,
  OnInit,
} from '@angular/core';
import {Store} from '@ngrx/store';
import {RunToolsMap} from 'org_xprof/frontend/app/common/interfaces/tool';
import {
  GM3_ROOT_CLASS,
  isGm3Enabled,
} from 'org_xprof/frontend/app/common/utils/gm3_flag';
import {DarkThemeService} from 'org_xprof/frontend/app/services/dark_theme_service/dark_theme_service';
import {DataDispatcher} from 'org_xprof/frontend/app/services/data_dispatcher/data_dispatcher';
import {DataServiceV2} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2';
import * as actions from 'org_xprof/frontend/app/store/actions';
import {firstValueFrom} from 'rxjs';

/** The root component. */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,standalone: false,
  selector: 'app',
  templateUrl: './app.ng.html',
  styleUrls: ['./app.scss'],
})
export class App implements OnInit, OnDestroy {
  loading = true;
  dataFound = false;

  constructor(
      // tslint:disable-next-line:no-unused-variable declare to instantiate
      private readonly dataDispatcher: DataDispatcher,
      private readonly dataService: DataServiceV2,
      private readonly store: Store<{}>) {
    // Apply the root theme classes before the first requests so users who saved
    // dark mode do not see a white loading page. `MainPage` keeps them in sync
    // with navigation once it is mounted.
    const gm3Enabled = isGm3Enabled();
    document.documentElement.classList.toggle(GM3_ROOT_CLASS, gm3Enabled);
    inject(DarkThemeService).initialize(gm3Enabled);

    document.addEventListener('tensorboard-reload', () => {
      if (!this.loading) {
        this.initRunsAndTools();
      }
    });
  }

  ngOnInit() {
    this.initRunsAndTools();
  }

  ngOnDestroy() {
    document.documentElement.classList.remove(GM3_ROOT_CLASS);
  }

  async initRunsAndTools() {
    this.loading = true;
    const runs = await firstValueFrom(this.dataService.getRuns());
    if (!runs || runs.length === 0) {
      this.loading = false;
      return;
    }
    this.dataFound = true;
    this.store.dispatch(actions.setCurrentRunAction({currentRun: runs[0]}));
    const tools = await firstValueFrom(this.dataService.getRunTools(runs[0]));
    const runToolsMap: RunToolsMap = {[runs[0]]: tools || []};
    for (let i = 1; i < runs.length; i++) {
      runToolsMap[runs[i]] = [];
    }
    this.store.dispatch(actions.setRunToolsMapAction({
      runToolsMap,
    }));
    this.loading = false;
  }
}
