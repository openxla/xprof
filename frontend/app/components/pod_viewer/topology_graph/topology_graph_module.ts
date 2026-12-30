import {CommonModule} from '@angular/common';
import {NgModule} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {MatFormFieldModule} from '@angular/material/form-field';
import {MatIconModule} from '@angular/material/icon';
import {MatInputModule} from '@angular/material/input';
import {MatMenuModule} from '@angular/material/menu';
import {MatSliderModule} from '@angular/material/slider';
import {RackButton} from 'org_xprof/frontend/app/components/rack/button/index';
import {
  RackMenu,
  RackMenuItem,
} from 'org_xprof/frontend/app/components/rack/menu/index';

import {TopologyGraph} from './topology_graph';

/** A topology graph view module. */
@NgModule({
  declarations: [TopologyGraph],
  imports: [
    CommonModule,
    MatButtonModule,
    MatFormFieldModule,
    MatIconModule,
    MatInputModule,
    MatMenuModule,
    MatSliderModule,
    RackButton,
    RackMenu,
    RackMenuItem,
  ],
  exports: [TopologyGraph],
})
export class TopologyGraphModule {}
