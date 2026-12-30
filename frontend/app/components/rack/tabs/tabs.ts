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

import {NgTemplateOutlet} from '@angular/common';
import {
  afterRenderEffect,
  booleanAttribute,
  ChangeDetectionStrategy,
  Component,
  computed,
  contentChild,
  contentChildren,
  Directive,
  effect,
  ElementRef,
  inject,
  input,
  model,
  output,
  TemplateRef,
  viewChild,
} from '@angular/core';
import {MatTabGroup, MatTabsModule} from '@angular/material/tabs';

/** Event detail emitted when the active tab changes. */
export interface TabChangeEventDetail {
  index: number;
  label: string;
}

/**
 * Structural / template directive for projecting a custom badge or status tag
 * into the tab header.
 *
 * Usage:
 *   <rack-tab label="Kernels">
 *     <rack-badge *rackTabBadge variant="primary" styleType="filled" text="Beta"></rack-badge>
 *     ...
 *   </rack-tab>
 */
@Directive({
  selector: '[rackTabBadge], ng-template[slot=badge]',
  standalone: true,
})
export class RackTabBadge {
  readonly templateRef = inject(TemplateRef, {optional: true});
}

/**
 * A single tab content panel within a rack-tabs container.
 */
@Component({
  selector: 'rack-tab',
  standalone: true,
  imports: [],
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div [style.display]="active() ? 'block' : 'none'">
      <ng-content></ng-content>
    </div>
  `,
})
export class RackTab {
  readonly label = input<string>('');
  readonly active = model<boolean>(false);
  readonly badge = input<string>('');
  readonly badgeVariant = input<string>('primary');

  readonly badgeTemplate = contentChild(RackTabBadge, {read: TemplateRef});
}

/** Density scale for tab header height and spacing. */
export type TabsDensity = 'comfortable' | 'compact';
/** Horizontal alignment of tab headers. */
export type TabsAlign = 'start' | 'center' | 'end';

let nextRackTabsId = 0;

/**
 * An orchestrating tabs layout container wrapping Angular Material tabs.
 */
@Component({
  selector: 'rack-tabs',
  standalone: true,
  imports: [MatTabsModule, NgTemplateOutlet],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./tabs.scss'],
  host: {
    '[attr.density]': 'density()',
  },
  template: `
    <div class="tabs-container">
      <mat-tab-group
        [mat-stretch-tabs]="stretch()"
        [mat-align-tabs]="align()"
        [selectedIndex]="effectiveActiveTab()"
        (selectedIndexChange)="onIndexChange($event)">
        @for (tab of tabs(); track $index; let idx = $index) {
          <mat-tab>
            <ng-template mat-tab-label>
              <div class="rack-tab-label-wrapper" [id]="tabLabelId(idx)">
                <span class="rack-tab-text">{{ tab.label() }}</span>
                @if (tab.badgeTemplate(); as tpl) {
                  <span class="rack-tab-badge-slot">
                    <ng-container *ngTemplateOutlet="tpl" />
                  </span>
                } @else if (tab.badge()) {
                  <span
                    class="rack-tab-badge"
                    [attr.data-variant]="tab.badgeVariant()">
                    {{ tab.badge() }}
                  </span>
                }
              </div>
            </ng-template>
          </mat-tab>
        }
      </mat-tab-group>

      <div
        class="tabs-content"
        role="tabpanel"
        [id]="panelId"
        [attr.aria-labelledby]="activeTabLabelId()">
        <ng-content></ng-content>
      </div>
    </div>
  `,
})
export class RackTabs {
  private readonly elementRef = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly matTabGroup = viewChild.required(MatTabGroup);
  private lastProgrammaticIndex = -1;

  readonly panelId = `rack-tabs-panel-${nextRackTabsId++}`;
  readonly activeTab = model<number>(0);
  readonly density = input<TabsDensity>('compact');
  readonly stretch = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });
  readonly align = input<TabsAlign>('start');
  readonly tabChange = output<TabChangeEventDetail>();
  readonly tabChangeKebab = output<TabChangeEventDetail>({alias: 'tab-change'});

  readonly tabs = contentChildren(RackTab);

  /** Clamped active tab index kept in sync with `MatTabGroup` across out-of-bounds or async tabs. */
  readonly effectiveActiveTab = computed<number>(() => {
    const len = this.tabs().length;
    if (len === 0) {
      return -1;
    }
    const raw = this.activeTab();
    if (!Number.isFinite(raw)) {
      return 0;
    }
    return Math.min(Math.max(0, Math.trunc(raw)), len - 1);
  });

  readonly activeTabLabelId = computed<string | null>(() => {
    const idx = this.effectiveActiveTab();
    return idx >= 0 ? this.tabLabelId(idx) : null;
  });

  constructor() {
    effect(() => {
      const current = this.effectiveActiveTab();
      this.lastProgrammaticIndex = current;
      const allTabs = this.tabs();
      allTabs.forEach((t, idx) => {
        t.active.set(idx === current);
      });
    });

    // Point each rendered tab button's aria-controls at the visible .tabs-content
    // tabpanel instead of the hidden empty mat-tab-body element.
    afterRenderEffect(() => {
      this.tabs();
      this.effectiveActiveTab();
      const tabEls = this.elementRef.nativeElement.querySelectorAll<HTMLElement>(
        ':scope > .tabs-container > mat-tab-group > mat-tab-header [role="tab"]',
      );
      tabEls.forEach((tabEl) => {
        tabEl.setAttribute('aria-controls', this.panelId);
      });
    });
  }

  tabLabelId(index: number): string {
    return `${this.panelId}-label-${index}`;
  }

  onIndexChange(index: number) {
    if (
      index < 0 ||
      index >= this.tabs().length ||
      index === this.effectiveActiveTab() ||
      index === this.lastProgrammaticIndex ||
      index !== this.matTabGroup().selectedIndex
    ) {
      return;
    }
    this.activeTab.set(index);
    const tab = this.tabs()[index];
    const detail: TabChangeEventDetail = {
      index,
      label: tab ? tab.label() : '',
    };
    this.tabChange.emit(detail);
    this.tabChangeKebab.emit(detail);
  }
}
