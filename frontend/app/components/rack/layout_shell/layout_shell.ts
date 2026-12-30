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
  Directive,
  input,
  model,
  output,
  Signal,
} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {MatDividerModule} from '@angular/material/divider';
import {MatIconModule} from '@angular/material/icon';
import {MatListModule} from '@angular/material/list';
import {MatMenuModule} from '@angular/material/menu';
import {MatSidenavModule} from '@angular/material/sidenav';
import {MatToolbarModule} from '@angular/material/toolbar';
import {MatTooltipModule} from '@angular/material/tooltip';

/** Delegates theme selection to the application embedding the shell. */
export interface ThemeService {
  readonly theme: Signal<string>;
  toggleTheme(): void;
}

/**
 * Represents a navigation item in the shell.
 */
export interface NavItem {
  id: string;
  label: string;
  icon: string;
  disabled?: boolean;
}

/**
 * Applies `aria-current="page"` after `MatListItem`'s own host binding, which
 * clears `aria-current` on `<button mat-list-item>` during initial render.
 */
@Directive({
  selector: '[xprofNavCurrent]',
  standalone: true,
  host: {
    '[attr.aria-current]': "xprofNavCurrent() ? 'page' : null",
  },
})
class NavCurrentDirective {
  readonly xprofNavCurrent = input.required<boolean>();
}

/**
 * The layout shell component that provides the main structure of the app.
 */
@Component({
  selector: 'app-layout-shell',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [
    MatSidenavModule,
    MatToolbarModule,
    MatButtonModule,
    MatIconModule,
    MatDividerModule,
    MatListModule,
    MatMenuModule,
    MatTooltipModule,
    NavCurrentDirective,
  ],
  template: `
    <div class="app-container">
      <mat-toolbar class="app-toolbar">
        <button type="button" mat-icon-button (click)="isCollapsed.set(!isCollapsed())" aria-label="Toggle sidenav" [attr.aria-expanded]="!isCollapsed()">
          <mat-icon aria-hidden="true">menu</mat-icon>
        </button>
        <div class="logo-and-context">
          <span class="logo-container">{{shellTitle()}}</span>
          @if (currentProfileName(); as profileName) {
            <button type="button" class="profile-name-container" [matMenuTriggerFor]="profileMenu" aria-label="Profile Options">
              <span class="profile-name" [title]="profileName">/ {{ profileName }}</span>
              <mat-icon class="dropdown-icon icon-md" aria-hidden="true">arrow_drop_down</mat-icon>
            </button>
            <mat-menu #profileMenu="matMenu" xPosition="before">
              <button type="button" mat-menu-item (click)="copyProfileId.emit(profileName)">
                <mat-icon aria-hidden="true">content_copy</mat-icon>
                <span>Copy ID</span>
              </button>
              <mat-divider></mat-divider>
              <button type="button" mat-menu-item disabled>
                <mat-icon aria-hidden="true">share</mat-icon>
                <span>Share Profile</span>
              </button>
              <button type="button" mat-menu-item disabled>
                <mat-icon aria-hidden="true">info</mat-icon>
                <span>View Details</span>
              </button>
            </mat-menu>
          }
        </div>
        <span class="spacer"></span>
        <div class="actions-container">
          <button mat-icon-button aria-label="Report a Bug" type="button" disabled>
            <mat-icon aria-hidden="true">feedback</mat-icon>
          </button>
          <button mat-icon-button aria-label="Toggle Theme" type="button"
              [disabled]="!themeService()" (click)="themeService()?.toggleTheme()">
            <mat-icon aria-hidden="true">{{ themeService()?.theme() === 'light' ? 'dark_mode' : 'light_mode' }}</mat-icon>
          </button>
          <button mat-icon-button aria-label="Settings" type="button" [matMenuTriggerFor]="settingsMenu">
            <mat-icon aria-hidden="true">settings</mat-icon>
          </button>
          <button type="button" class="user-avatar" aria-label="User Profile" disabled>
            <span class="avatar-text">A</span>
            <mat-icon class="avatar-badge icon-sm" aria-hidden="true">arrow_drop_down</mat-icon>
          </button>
        </div>
        <mat-menu #settingsMenu="matMenu">
          <button type="button" mat-menu-item role="menuitemcheckbox"
              [attr.aria-checked]="useV2()" (click)="useV2Change.emit(!useV2())">
            <mat-icon aria-hidden="true">{{ useV2() ? 'check_box' : 'check_box_outline_blank' }}</mat-icon>
            <span>Use V2 Layout (Accordion)</span>
          </button>
        </mat-menu>
      </mat-toolbar>

      <mat-sidenav-container class="sidenav-container" [class.shell-collapsed]="isCollapsed()">
        @let railWidth = isCollapsed() ? 64 : 240;
        <mat-sidenav mode="side" opened disableClose role="navigation" class="sidenav" [style.width.px]="railWidth">
          <div class="nav-layout">
            <mat-action-list>
              @for (item of navItems(); track item.id) {
                <button type="button" mat-list-item (click)="navChange.emit(item.id)"
                    [attr.aria-label]="item.label"
                    [xprofNavCurrent]="activeNavId() === item.id"
                    [matTooltip]="isCollapsed() ? item.label : ''"
                    matTooltipPosition="after"
                    [disabled]="item.disabled">
                  <mat-icon matListItemIcon aria-hidden="true">{{item.icon}}</mat-icon>
                  <div matListItemTitle>{{item.label}}</div>
                </button>
              }
            </mat-action-list>

            <span class="sidenav-spacer"></span>

            <mat-action-list class="sidenav-footer">
              @for (item of footerNavItems(); track item.id) {
                <button type="button" mat-list-item (click)="navChange.emit(item.id)"
                    [attr.aria-label]="item.label"
                    [xprofNavCurrent]="activeNavId() === item.id"
                    [matTooltip]="isCollapsed() ? item.label : ''"
                    matTooltipPosition="after"
                    [disabled]="item.disabled">
                  <mat-icon matListItemIcon aria-hidden="true">{{item.icon}}</mat-icon>
                  <div matListItemTitle>{{item.label}}</div>
                </button>
              }
            </mat-action-list>
          </div>
        </mat-sidenav>

        <mat-sidenav-content class="main-content" role="main" [style.margin-inline-start.px]="railWidth" [style.margin-left]="null" [style.margin-right]="null">
          <div class="page-layout">
            <ng-content></ng-content>
          </div>
        </mat-sidenav-content>
      </mat-sidenav-container>
    </div>
  `,
  styleUrls: ['./layout_shell.scss'],
})
export class LayoutShellComponent {
  readonly shellTitle = input('Xprof Kernel');
  readonly useV2 = input(true);
  readonly navItems = input<readonly NavItem[]>([]);
  readonly footerNavItems = input<readonly NavItem[]>([]);
  readonly activeNavId = input('');
  readonly currentProfileName = input<string | null>(null);
  readonly themeService = input<ThemeService>();

  readonly useV2Change = output<boolean>();
  readonly navChange = output<string>();
  readonly copyProfileId = output<string | null>();

  readonly isCollapsed = model(false);
}
