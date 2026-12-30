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

import {AriaDescriber, FocusMonitor} from '@angular/cdk/a11y';
import {
  ConnectedPosition,
  FlexibleConnectedPositionStrategy,
  Overlay,
  OverlayRef,
} from '@angular/cdk/overlay';
import {TemplatePortal} from '@angular/cdk/portal';
import {
  afterRenderEffect,
  booleanAttribute,
  ChangeDetectionStrategy,
  Component,
  computed,
  ElementRef,
  inject,
  input,
  model,
  NgZone,
  OnDestroy,
  TemplateRef,
  viewChild,
  ViewContainerRef,
} from '@angular/core';

/** Preferred placement side for the tooltip relative to its trigger. */
export type TooltipPosition = 'top' | 'bottom' | 'left' | 'right';

/** Hover delay before the tooltip opens (focus opens immediately). */
const SHOW_DELAY_MS = 200;

/** Elements that can receive keyboard focus inside the trigger slot. */
const FOCUSABLE_SELECTOR = [
  'button:not([disabled])',
  'a[href]',
  'input:not([disabled])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
].join(',');

const POSITIONS: Record<TooltipPosition, ConnectedPosition[]> = {
  'top': [
    {
      originX: 'center',
      originY: 'top',
      overlayX: 'center',
      overlayY: 'bottom',
      offsetY: -8,
    },
  ],
  'bottom': [
    {
      originX: 'center',
      originY: 'bottom',
      overlayX: 'center',
      overlayY: 'top',
      offsetY: 8,
    },
  ],
  'left': [
    {
      originX: 'start',
      originY: 'center',
      overlayX: 'end',
      overlayY: 'center',
      offsetX: -8,
    },
  ],
  'right': [
    {
      originX: 'end',
      originY: 'center',
      overlayX: 'start',
      overlayY: 'center',
      offsetX: 8,
    },
  ],
};

const OPPOSITE: Record<TooltipPosition, TooltipPosition> = {
  'top': 'bottom',
  'bottom': 'top',
  'left': 'right',
  'right': 'left',
};

/**
 * RackTooltip (`<rack-tooltip>`): plain, text-only tooltip.
 *
 * - Material 3 inverse-surface tokens (dark background, `label-small` text).
 * - Opens after a 200ms hover delay, or immediately on keyboard focus.
 * - Renders in a CDK overlay, so it is never clipped by scrolling or
 *   `overflow: hidden` ancestors. Flips to the opposite side near viewport
 *   edges, follows its trigger while scrolling (`document` and `cdkScrollable`
 *   ancestors), and closes once the trigger scrolls out of view.
 * - Escape closes it from anywhere while open.
 * - Screen readers: the text is linked to the first focusable element in the
 *   trigger slot via `aria-describedby` (CDK `AriaDescriber`).
 *
 * Text only by design. For multi-line content, actions, or code blocks use
 * `<rack-rich-tooltip>`. The tooltip ignores the pointer, so it is meant for
 * short supplementary labels, never for essential information.
 */
@Component({
  selector: 'rack-tooltip',
  imports: [],
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrls: ['./tooltip.scss'],
  template: `
    <div
      #trigger
      class="trigger"
      (mouseenter)="onMouseEnter()"
      (mouseleave)="onMouseLeave()">
      <ng-content />
    </div>

    <ng-template #tooltipTemplate>
      <div class="tooltip-surface" role="tooltip">{{ text() }}</div>
    </ng-template>
  `,
})
export class RackTooltip implements OnDestroy {
  private readonly ariaDescriber = inject(AriaDescriber);
  private readonly focusMonitor = inject(FocusMonitor);
  private readonly overlay = inject(Overlay);
  private readonly viewContainerRef = inject(ViewContainerRef);
  private readonly ngZone = inject(NgZone);
  private readonly triggerRef =
    viewChild.required<ElementRef<HTMLElement>>('trigger');
  private readonly tooltipTemplateRef =
    viewChild.required<TemplateRef<unknown>>('tooltipTemplate');

  readonly open = model<boolean>(false);
  readonly position = input<TooltipPosition>('top');
  readonly text = input<string>('');
  readonly disabled = input<boolean, unknown>(false, {
    transform: booleanAttribute,
  });

  protected readonly isOpen = computed(
    () => this.open() && !this.disabled() && !!this.text(),
  );

  /**
   * Preferred position first, then the opposite side as a fallback so the
   * tooltip flips instead of being pushed off-screen near viewport edges.
   */
  readonly overlayPositions = computed<ConnectedPosition[]>(() => {
    const preferred = this.position();
    return [
      ...(POSITIONS[preferred] ?? POSITIONS['top']),
      ...POSITIONS[OPPOSITE[preferred] ?? 'bottom'],
    ];
  });

  private timeout?: ReturnType<typeof setTimeout>;
  private described?: {element: HTMLElement; message: string};
  private isHovered = false;
  private isFocused = false;
  private isDetaching = false;
  private triggerObserver?: MutationObserver;
  private monitoredTriggerEl?: HTMLElement;
  private focusSubscription?: {unsubscribe(): void};
  private overlayRef?: OverlayRef;
  private positionStrategy?: FlexibleConnectedPositionStrategy;
  private readonly overlaySubscriptions: Array<{unsubscribe(): void}> = [];

  private readonly overlayEventPredicate = (event: Event): boolean => {
    if (event.type === 'keydown') {
      return (
        this.isOpen() &&
        event instanceof KeyboardEvent &&
        event.key === 'Escape' &&
        !event.altKey &&
        !event.ctrlKey &&
        !event.metaKey &&
        !event.shiftKey
      );
    }
    return true;
  };

  constructor() {
    // Keep `aria-describedby` on the focusable trigger in sync with the text.
    // Runs after render so projected trigger content is in the DOM, and also
    // observes trigger subtree mutations (e.g. conditional @if or [disabled]).
    afterRenderEffect(() => {
      const host = this.triggerRef().nativeElement;
      this.syncDescription(host);
      this.ensureTriggerObserver(host);
      this.ensureFocusMonitor(host);
    });

    // Attach or detach the manual CDK OverlayRef whenever `isOpen()` or
    // `overlayPositions()` changes, keeping `eventPredicate` scoped strictly to
    // unmodified Escape without subscribing to `outsidePointerEvents()`.
    afterRenderEffect(() => {
      const shouldBeOpen = this.isOpen();
      const positions = this.overlayPositions();
      this.positionStrategy?.withPositions(positions);
      if (shouldBeOpen) {
        const overlayRef = this.ensureOverlayRef();
        if (!overlayRef.hasAttached()) {
          overlayRef.attach(
            new TemplatePortal(
              this.tooltipTemplateRef(),
              this.viewContainerRef,
            ),
          );
          // Re-apply after attach() because CDK OverlayRef enables pointer events on attach.
          overlayRef.overlayElement.style.setProperty('pointer-events', 'none');
        } else {
          overlayRef.updatePosition();
        }
      } else if (this.overlayRef?.hasAttached()) {
        this.isDetaching = true;
        try {
          this.overlayRef.detach();
        } finally {
          this.isDetaching = false;
        }
      }
    });
  }

  onMouseEnter() {
    this.isHovered = true;
    if (this.disabled() || !this.text()) {
      return;
    }
    clearTimeout(this.timeout);
    this.timeout = setTimeout(() => {
      if (this.isHovered && !this.disabled() && !!this.text()) {
        this.open.set(true);
      }
    }, SHOW_DELAY_MS);
  }

  onMouseLeave() {
    this.isHovered = false;
    clearTimeout(this.timeout);
    if (!this.isFocused) {
      this.open.set(false);
    }
  }

  show() {
    if (this.disabled() || !this.text()) {
      return;
    }
    clearTimeout(this.timeout);
    this.open.set(true);
  }

  hide() {
    this.isHovered = false;
    this.isFocused = false;
    clearTimeout(this.timeout);
    this.open.set(false);
  }

  ngOnDestroy() {
    clearTimeout(this.timeout);
    this.triggerObserver?.disconnect();
    this.focusSubscription?.unsubscribe();
    if (this.monitoredTriggerEl) {
      this.focusMonitor.stopMonitoring(this.monitoredTriggerEl);
      this.monitoredTriggerEl = undefined;
    }
    for (const sub of this.overlaySubscriptions) {
      sub.unsubscribe();
    }
    this.overlaySubscriptions.length = 0;
    this.overlayRef?.dispose();
    this.overlayRef = undefined;
    this.positionStrategy = undefined;
    this.clearDescription();
  }

  private ensureOverlayRef(): OverlayRef {
    if (this.overlayRef) {
      return this.overlayRef;
    }
    const triggerEl = this.triggerRef().nativeElement;
    this.positionStrategy = this.overlay
      .position()
      .flexibleConnectedTo(triggerEl)
      .withPositions(this.overlayPositions());
    const overlayRef = this.overlay.create({
      positionStrategy: this.positionStrategy,
      scrollStrategy: this.overlay.scrollStrategies.reposition({
        autoClose: true,
      }),
      eventPredicate: this.overlayEventPredicate,
    });
    this.overlaySubscriptions.push(
      overlayRef.keydownEvents().subscribe((event) => {
        event.preventDefault();
        event.stopPropagation();
        this.ngZone.run(() => {
          this.hide();
        });
      }),
      overlayRef.detachments().subscribe(() => {
        if (!this.isDetaching && this.isOpen()) {
          this.ngZone.run(() => {
            this.hide();
          });
        }
      }),
    );
    this.overlayRef = overlayRef;
    return overlayRef;
  }

  private ensureFocusMonitor(host: HTMLElement) {
    if (this.monitoredTriggerEl) {
      return;
    }
    this.monitoredTriggerEl = host;
    this.focusSubscription = this.focusMonitor
      .monitor(host, true)
      .subscribe((origin) => {
        this.ngZone.run(() => {
          if (origin === 'keyboard') {
            this.isFocused = true;
            this.show();
          } else {
            this.isFocused = false;
            if (origin === null && !this.isHovered) {
              this.open.set(false);
            }
          }
        });
      });
  }

  private ensureTriggerObserver(host: HTMLElement) {
    if (this.triggerObserver || typeof MutationObserver === 'undefined') {
      return;
    }
    this.ngZone.runOutsideAngular(() => {
      this.triggerObserver = new MutationObserver(() => {
        this.syncDescription(host);
      });
      this.triggerObserver.observe(host, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['disabled', 'tabindex', 'href'],
      });
    });
  }

  private syncDescription(host: HTMLElement) {
    const message = this.disabled() ? '' : this.text();
    const target = host.querySelector<HTMLElement>(FOCUSABLE_SELECTOR);
    if (
      this.described?.element === target &&
      this.described?.message === message
    ) {
      return;
    }
    this.clearDescription();
    if (target && message) {
      this.ariaDescriber.describe(target, message, 'tooltip');
      this.described = {element: target, message};
    }
  }

  private clearDescription() {
    if (this.described) {
      this.ariaDescriber.removeDescription(
        this.described.element,
        this.described.message,
        'tooltip',
      );
      this.described = undefined;
    }
  }
}
