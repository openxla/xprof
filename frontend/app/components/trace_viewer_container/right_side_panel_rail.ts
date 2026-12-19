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
  ChangeDetectionStrategy,
  Component,
  EventEmitter,
  Input,
  Output,
} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {MatIconModule} from '@angular/material/icon';
import {MatTooltipModule} from '@angular/material/tooltip';
import {ButtonKeyboardActivationDirective} from './button_keyboard_activation';

/** Tab metadata displayed on the far-right companion rail. */
export interface RightSidePanelTab {
  readonly id: string;
  readonly icon: string;
  readonly label: string;
  readonly badgeCount?: number;
  readonly badgeTone?: 'warn' | 'info';
}

/**
 * Far-right companion rail for switching or collapsing tabs in the trace viewer
 * right side panel drawer.
 */
@Component({
  standalone: true,
  selector: 'right-side-panel-rail',
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './right_side_panel_rail.ng.html',
  styleUrls: ['./right_side_panel_rail.scss'],
  hostDirectives: [ButtonKeyboardActivationDirective],
  imports: [MatButtonModule, MatIconModule, MatTooltipModule],
})
export class RightSidePanelRail {
  @Input() tabs: readonly RightSidePanelTab[] = [];
  @Output() readonly activeTabChange = new EventEmitter<string | null>();

  private activeTabValue: string | null = null;
  private lastActiveTab: string | undefined;

  @Input()
  get activeTab(): string | null {
    return this.activeTabValue;
  }
  set activeTab(value: string | null) {
    this.activeTabValue = value;
    if (value !== null) {
      this.lastActiveTab = value;
    }
  }

  /** Clicking the active rail tab collapses the panel. */
  onSelectTab(tabId: string): void {
    this.lastActiveTab = tabId;
    if (this.activeTab === tabId) {
      this.activeTabChange.emit(null);
      return;
    }
    this.activeTabChange.emit(tabId);
  }

  onToggleCollapse(): void {
    if (this.activeTab !== null) {
      this.lastActiveTab = this.activeTab;
      this.activeTabChange.emit(null);
      return;
    }
    const lastValidTab = this.tabs.find(
      (tab) => tab.id === this.lastActiveTab,
    )?.id;
    this.activeTabChange.emit(lastValidTab ?? this.tabs[0]?.id ?? null);
  }
}
