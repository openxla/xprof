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
  ChangeDetectorRef,
  Component,
  ElementRef,
  EventEmitter,
  inject,
  Input,
  NgZone,
  OnChanges,
  OnDestroy,
  Output,
  SimpleChanges,
  ViewChild,
} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {MatIconModule} from '@angular/material/icon';
import {
  hasOpenOverlayDialog,
  isEditableKeyboardEventTarget,
} from './trace_viewer_utils';

/** Prefix of the `localStorage` key recording the last seen step version. */
export const ONBOARDING_SEEN_STORAGE_PREFIX = 'xprof_onboarding_seen_';

/** Default version number for steps that do not specify an explicit version. */
export const DEFAULT_ONBOARDING_STEP_VERSION = 1;

/**
 * `localStorage` key that suppresses all onboarding tour steps when set to
 * `'true'` (used by automated screenshot suites).
 */
export const ONBOARDING_DISABLED_STORAGE_KEY = 'xprof_onboarding_disabled';

/** Preferred side of the spotlighted target on which to anchor the card. */
export type OnboardingPlacement =
  | 'top'
  | 'bottom'
  | 'left'
  | 'right'
  | 'bottom-right';

/** Optional sub-region of a matched element to spotlight. */
export type OnboardingSpotlightRegion = 'element' | 'left-labels';

/** One labeled keyboard shortcut rendered with `<kbd>` keycaps. */
export interface OnboardingShortcutHint {
  readonly label: string;
  readonly keys: readonly string[];
}

/** Optional looping micro-illustration rendered at the top of the card. */
export type OnboardingIllustration =
  | 'minimap'
  | 'time_range'
  | 'bookmarks'
  | 'hlo_arrows'
  | 'color_palette'
  | 'annotations'
  | 'nav_speed';

/** One step of the multi-step "New in Trace Viewer" onboarding tour. */
export interface FeatureOnboardingStep {
  readonly id: string;
  /**
   * Positive integer version of this step (defaults to 1). Bump when an
   * existing feature gains a major update that returning users should see.
   */
  readonly version?: number;
  readonly eyebrow?: string;
  /** Whether to display a small "NEW" badge next to the eyebrow. */
  readonly isNew?: boolean;
  readonly title: string;
  readonly body: string;
  /** Optional concise bullet points explaining sub-features of this step. */
  readonly details?: readonly string[];
  readonly shortcut?: string;
  /** Optional structured shortcuts rendered as styled `<kbd>` keycap badges. */
  readonly shortcuts?: readonly OnboardingShortcutHint[];
  readonly placement: OnboardingPlacement;
  /** CSS selector for the live DOM control to spotlight and anchor to. */
  readonly targetSelector?: string;
  /** Sub-region of the target element to spotlight (defaults to full element). */
  readonly spotlightRegion?: OnboardingSpotlightRegion;
  /** Extra padding around the spotlight cutout in pixels (defaults to 6). */
  readonly spotlightPadding?: number;
  /** Optional looping micro-illustration displayed above the title. */
  readonly illustration?: OnboardingIllustration;
  /** Optional stacked looping micro-illustrations displayed above the title. */
  readonly illustrations?: readonly OnboardingIllustration[];
  /** Optional action button label (e.g. "Open Settings"). */
  readonly actionLabel?: string;
  /** Legacy `localStorage` key that also counts as having seen this step. */
  readonly legacySeenKey?: string;
}

/** Viewport rectangle in CSS pixels. */
export interface SpotlightRect {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

/** Computed card geometry and arrow placement in viewport coordinates. */
export interface TourCardLayout {
  readonly left: number;
  readonly top: number;
  readonly side: 'top' | 'bottom' | 'left' | 'right' | 'none';
  readonly arrowOffset: number;
}

const CARD_WIDTH_PX = 340;
const CARD_GAP_PX = 14;
const VIEWPORT_MARGIN_PX = 12;
// Keeps the card clear of the 64px top app bar with breathing room.
const VIEWPORT_TOP_MARGIN_PX = 72;
const ARROW_MIN_INSET_PX = 24;
const SPOTLIGHT_RADIUS_PX = 12;
const DEFAULT_SPOTLIGHT_PADDING_PX = 6;
// Default track label column width (250px) plus divider margin.
const DEFAULT_LABEL_COLUMN_WIDTH_PX = 258;
/** Duration of the shrink-into-button closing animation in milliseconds. */
export const ONBOARDING_CLOSE_DURATION_MS = 320;

let nextTourInstanceId = 0;

/** Returns whether onboarding tours are globally disabled in storage. */
export function isOnboardingDisabled(): boolean {
  try {
    return (
      window.localStorage.getItem(ONBOARDING_DISABLED_STORAGE_KEY) === 'true'
    );
  } catch {
    return true;
  }
}

function normalizeOnboardingStepVersion(version?: number): number {
  if (
    version !== undefined &&
    Number.isSafeInteger(version) &&
    version >= DEFAULT_ONBOARDING_STEP_VERSION
  ) {
    return version;
  }
  return DEFAULT_ONBOARDING_STEP_VERSION;
}

function parseSeenOnboardingVersion(rawValue: string | null): number {
  if (rawValue === null) return 0;
  if (rawValue === 'true') return DEFAULT_ONBOARDING_STEP_VERSION;
  if (/^[1-9]\d*$/.test(rawValue)) {
    const parsed = Number(rawValue);
    return Number.isSafeInteger(parsed) ? parsed : 0;
  }
  return 0;
}

/**
 * Returns the highest seen version recorded for `stepId` (0 if unseen).
 * Treats legacy `'true'` values and `legacySeenKey === 'true'` as version 1.
 */
export function getSeenOnboardingStepVersion(
  stepId: string,
  legacySeenKey?: string,
): number {
  try {
    let seenVersion = parseSeenOnboardingVersion(
      window.localStorage.getItem(
        `${ONBOARDING_SEEN_STORAGE_PREFIX}${stepId}`,
      ),
    );
    if (
      legacySeenKey &&
      window.localStorage.getItem(legacySeenKey) === 'true'
    ) {
      seenVersion = Math.max(seenVersion, DEFAULT_ONBOARDING_STEP_VERSION);
    }
    return seenVersion;
  } catch {
    // Fail closed when storage is unavailable so the tour does not repeat on
    // every load in sandboxed iframes or restricted-storage browsers.
    return Number.MAX_SAFE_INTEGER;
  }
}

/** Returns whether the user has already dismissed the given onboarding step. */
export function hasSeenOnboardingStep(
  stepId: string,
  legacySeenKey?: string,
  version = DEFAULT_ONBOARDING_STEP_VERSION,
): boolean {
  return (
    getSeenOnboardingStepVersion(stepId, legacySeenKey) >=
    normalizeOnboardingStepVersion(version)
  );
}

/** Records that the user has seen the given onboarding step version. */
export function markOnboardingStepSeen(
  stepId: string,
  legacySeenKey?: string,
  version = DEFAULT_ONBOARDING_STEP_VERSION,
): void {
  try {
    const storageKey = `${ONBOARDING_SEEN_STORAGE_PREFIX}${stepId}`;
    const existingVersion = parseSeenOnboardingVersion(
      window.localStorage.getItem(storageKey),
    );
    const nextVersion = Math.max(
      existingVersion,
      normalizeOnboardingStepVersion(version),
    );
    window.localStorage.setItem(storageKey, String(nextVersion));
    if (legacySeenKey) {
      window.localStorage.setItem(legacySeenKey, 'true');
    }
  } catch {
    // Storage can be unavailable or full (e.g. sandboxed iframe).
  }
}

/**
 * Returns the steps from `steps` that have not been seen yet, or an empty array
 * if onboarding is disabled.
 */
export function filterUnseenOnboardingSteps(
  steps: readonly FeatureOnboardingStep[],
): FeatureOnboardingStep[] {
  if (isOnboardingDisabled()) return [];
  return steps.filter(
    (step) =>
      !hasSeenOnboardingStep(step.id, step.legacySeenKey, step.version),
  );
}

/**
 * Builds an SVG `evenodd` path covering the viewport with a rounded-rectangle
 * cutout around `spotlight`, keeping the highlighted control sharp and
 * interactive.
 */
export function buildSpotlightBackdropPath(
  viewportWidth: number,
  viewportHeight: number,
  spotlight: SpotlightRect | null,
): string {
  const vw = Math.max(0, Math.round(viewportWidth));
  const vh = Math.max(0, Math.round(viewportHeight));
  const outer = `M 0 0 H ${vw} V ${vh} H 0 Z`;
  if (!spotlight || spotlight.width <= 0 || spotlight.height <= 0) {
    return `path(evenodd, '${outer}')`;
  }
  const x = Math.round(spotlight.left);
  const y = Math.round(spotlight.top);
  const w = Math.round(spotlight.width);
  const h = Math.round(spotlight.height);
  const r = Math.min(SPOTLIGHT_RADIUS_PX, Math.floor(w / 2), Math.floor(h / 2));
  const hole =
    `M ${x + r} ${y} ` +
    `H ${x + w - r} ` +
    `A ${r} ${r} 0 0 1 ${x + w} ${y + r} ` +
    `V ${y + h - r} ` +
    `A ${r} ${r} 0 0 1 ${x + w - r} ${y + h} ` +
    `H ${x + r} ` +
    `A ${r} ${r} 0 0 1 ${x} ${y + h - r} ` +
    `V ${y + r} ` +
    `A ${r} ${r} 0 0 1 ${x + r} ${y} Z`;
  return `path(evenodd, '${outer} ${hole}')`;
}

function clamp(value: number, min: number, max: number): number {
  if (max < min) return min;
  return Math.max(min, Math.min(max, value));
}

function rectsOverlap(
  aLeft: number,
  aTop: number,
  aWidth: number,
  aHeight: number,
  b: SpotlightRect,
): boolean {
  return (
    aLeft < b.left + b.width &&
    aLeft + aWidth > b.left &&
    aTop < b.top + b.height &&
    aTop + aHeight > b.top
  );
}

/**
 * Computes the viewport position and arrow offset of the tour card relative to
 * `spotlight`, trying all four sides when space is tight and clamping inside
 * the viewport.
 */
export function computeTourCardLayout(
  spotlight: SpotlightRect | null,
  preferredPlacement: OnboardingPlacement,
  cardWidth: number,
  cardHeight: number,
  viewportWidth: number,
  viewportHeight: number,
): TourCardLayout {
  const vw = Math.max(0, viewportWidth);
  const vh = Math.max(0, viewportHeight);
  const maxCardW = Math.max(0, vw - VIEWPORT_MARGIN_PX * 2);
  const maxCardH = Math.max(0, vh - VIEWPORT_MARGIN_PX * 2);
  const effectiveW = Math.min(cardWidth, maxCardW || cardWidth);
  const effectiveH = Math.min(cardHeight, maxCardH || cardHeight);
  const topMargin =
    vh - effectiveH - VIEWPORT_MARGIN_PX >= VIEWPORT_TOP_MARGIN_PX
      ? VIEWPORT_TOP_MARGIN_PX
      : VIEWPORT_MARGIN_PX;
  const maxLeft = Math.max(VIEWPORT_MARGIN_PX, vw - effectiveW - VIEWPORT_MARGIN_PX);
  const maxTop = Math.max(topMargin, vh - effectiveH - VIEWPORT_MARGIN_PX);

  if (!spotlight) {
    if (preferredPlacement === 'bottom-right') {
      return {
        left: Math.round(clamp(vw - effectiveW - 24, VIEWPORT_MARGIN_PX, maxLeft)),
        top: Math.round(clamp(vh - effectiveH - 24, topMargin, maxTop)),
        side: 'none',
        arrowOffset: 0,
      };
    }
    return {
      left: Math.round(clamp((vw - effectiveW) / 2, VIEWPORT_MARGIN_PX, maxLeft)),
      top: Math.round(clamp((vh - effectiveH) / 2, topMargin, maxTop)),
      side: 'none',
      arrowOffset: 0,
    };
  }

  type Side = 'top' | 'bottom' | 'left' | 'right';
  const preferredSide: Side =
    preferredPlacement === 'bottom-right' ? 'bottom' : preferredPlacement;

  const spaceBySide = new Map<Side, number>([
    ['bottom', vh - (spotlight.top + spotlight.height) - VIEWPORT_MARGIN_PX],
    ['top', spotlight.top - topMargin],
    ['right', vw - (spotlight.left + spotlight.width) - VIEWPORT_MARGIN_PX],
    ['left', spotlight.left - VIEWPORT_MARGIN_PX],
  ]);
  const neededBySide = new Map<Side, number>([
    ['bottom', effectiveH + CARD_GAP_PX],
    ['top', effectiveH + CARD_GAP_PX],
    ['right', effectiveW + CARD_GAP_PX],
    ['left', effectiveW + CARD_GAP_PX],
  ]);
  const orderByPreferred = new Map<Side, readonly Side[]>([
    ['bottom', ['bottom', 'top', 'right', 'left']],
    ['top', ['top', 'bottom', 'right', 'left']],
    ['right', ['right', 'left', 'bottom', 'top']],
    ['left', ['left', 'right', 'bottom', 'top']],
  ]);
  let chosenSide: Side = preferredSide;
  for (const candidate of orderByPreferred.get(preferredSide) ?? []) {
    if (
      (spaceBySide.get(candidate) ?? 0) >= (neededBySide.get(candidate) ?? 0)
    ) {
      chosenSide = candidate;
      break;
    }
  }

  const targetCenterX = spotlight.left + spotlight.width / 2;
  const targetCenterY = spotlight.top + spotlight.height / 2;

  let left: number;
  let top: number;
  let arrowOffset: number;
  let mainAxisClamped = false;

  if (chosenSide === 'bottom' || chosenSide === 'top') {
    left = clamp(targetCenterX - effectiveW / 2, VIEWPORT_MARGIN_PX, maxLeft);
    const idealTop =
      chosenSide === 'bottom'
        ? spotlight.top + spotlight.height + CARD_GAP_PX
        : spotlight.top - effectiveH - CARD_GAP_PX;
    top = clamp(idealTop, topMargin, maxTop);
    mainAxisClamped = Math.abs(top - idealTop) > 1;
    arrowOffset = clamp(
      targetCenterX - left,
      ARROW_MIN_INSET_PX,
      Math.max(ARROW_MIN_INSET_PX, effectiveW - ARROW_MIN_INSET_PX),
    );
  } else {
    const idealLeft =
      chosenSide === 'right'
        ? spotlight.left + spotlight.width + CARD_GAP_PX
        : spotlight.left - effectiveW - CARD_GAP_PX;
    left = clamp(idealLeft, VIEWPORT_MARGIN_PX, maxLeft);
    mainAxisClamped = Math.abs(left - idealLeft) > 1;
    top = clamp(targetCenterY - effectiveH / 2, topMargin, maxTop);
    arrowOffset = clamp(
      targetCenterY - top,
      ARROW_MIN_INSET_PX,
      Math.max(ARROW_MIN_INSET_PX, effectiveH - ARROW_MIN_INSET_PX),
    );
  }

  const vertical = chosenSide === 'top' || chosenSide === 'bottom';
  const arrowTip = (vertical ? left : top) + arrowOffset;
  const spanStart = vertical ? spotlight.left : spotlight.top;
  const spanEnd = spanStart + (vertical ? spotlight.width : spotlight.height);
  const arrowDetached =
    mainAxisClamped || arrowTip < spanStart || arrowTip > spanEnd;

  const finalSide: TourCardLayout['side'] =
    rectsOverlap(left, top, effectiveW, effectiveH, spotlight) || arrowDetached
      ? 'none'
      : chosenSide;

  return {
    left: Math.round(left),
    top: Math.round(top),
    side: finalSide,
    arrowOffset: Math.round(arrowOffset),
  };
}

/**
 * Lightweight, multi-step spotlight tour styled after Kernel Viewer Tour's GM3
 * surface card, spotlight cutout, and pulsing highlight ring. Each step is
 * persisted individually so future launches only show newly added steps.
 */
@Component({
  standalone: true,
  selector: 'feature-onboarding-tour',
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './feature_onboarding_tour.ng.html',
  styleUrls: ['./feature_onboarding_tour.scss'],
  imports: [MatButtonModule, MatIconModule],
})
export class FeatureOnboardingTour implements OnChanges, OnDestroy {
  private readonly cdRef = inject(ChangeDetectorRef);
  private readonly ngZone = inject(NgZone);
  private readonly hostEl = inject(ElementRef<HTMLElement>);

  private readonly instanceId = ++nextTourInstanceId;
  readonly titleId = `feature-onboarding-title-${this.instanceId}`;
  readonly bodyId = `feature-onboarding-body-${this.instanceId}`;

  @Input() steps: readonly FeatureOnboardingStep[] = [];
  @Input() open = false;
  /** When true, replays all provided steps regardless of seen state. */
  @Input() replayAll = false;
  /** Selector of the host toolbar button the closing card shrinks into. */
  @Input() closeTargetSelector = '';
  /**
   * Fires when closing starts (immediately for instant/reduced-motion closes,
   * or at the start of the `ONBOARDING_CLOSE_DURATION_MS` shrink animation).
   * Emits `true` for normal user dismissal (so the host can pulse its replay
   * button) and `false` for instant action/dialog-triggered dismissal.
   */
  @Output() readonly closed = new EventEmitter<boolean>();
  @Output() readonly actionClick = new EventEmitter<FeatureOnboardingStep>();

  @ViewChild('tourRoot') tourRoot?: ElementRef<HTMLElement>;
  @ViewChild('cardEl') cardEl?: ElementRef<HTMLElement>;

  activeSteps: FeatureOnboardingStep[] = [];
  currentIndex = 0;
  visible = false;
  hasMeasuredLayout = false;
  closing = false;
  closeTranslateX = 0;
  closeTranslateY = 0;

  spotlightRect: SpotlightRect | null = null;
  backdropClipPath = '';
  cardLayout: TourCardLayout = {
    left: VIEWPORT_MARGIN_PX,
    top: VIEWPORT_MARGIN_PX,
    side: 'none',
    arrowOffset: 0,
  };

  private layoutRafId: number | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private openListenersAttached = false;
  private previousFocus: HTMLElement | null = null;
  private spotlightTargetEl: Element | null = null;
  private closeTimer: ReturnType<typeof setTimeout> | null = null;

  get currentStep(): FeatureOnboardingStep | null {
    if (!this.visible || this.currentIndex >= this.activeSteps.length) {
      return null;
    }
    return this.activeSteps[this.currentIndex];
  }

  get isFirst(): boolean {
    return this.currentIndex === 0;
  }

  get isLast(): boolean {
    return this.currentIndex >= this.activeSteps.length - 1;
  }

  protected stepIllustrations(
    step: FeatureOnboardingStep,
  ): readonly OnboardingIllustration[] {
    if (step.illustrations && step.illustrations.length > 0) {
      return step.illustrations;
    }
    return step.illustration ? [step.illustration] : [];
  }

  /** Steps following the current index in the active session (used to resume replays). */
  get remainingStepsAfterCurrent(): readonly FeatureOnboardingStep[] {
    return this.activeSteps.slice(this.currentIndex + 1);
  }

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['open'] || changes['steps'] || changes['replayAll']) {
      if (this.open) {
        this.clearCloseTimer();
        const wasVisible = this.visible && !this.closing;
        this.closing = false;
        this.closeTranslateX = 0;
        this.closeTranslateY = 0;
        const stepsToShow = this.replayAll
          ? [...this.steps]
          : filterUnseenOnboardingSteps(this.steps);
        if (stepsToShow.length > 0) {
          const focused = document.activeElement;
          const focusedControl = this.cardEl?.nativeElement.contains(focused)
            ? focused
            : null;
          if (!wasVisible) {
            this.previousFocus =
              document.activeElement instanceof HTMLElement
                ? document.activeElement
                : null;
            this.hasMeasuredLayout = false;
          }
          if (wasVisible && changes['steps'] && !changes['replayAll']) {
            this.refreshActiveSteps(stepsToShow);
          } else {
            this.activeSteps = stepsToShow;
            this.currentIndex = 0;
          }
          this.visible = true;
          this.cdRef.detectChanges();
          this.showTopLayerPopover();
          this.updateSpotlightAndLayout();
          this.attachOpenListeners();
          this.refreshObservedElements();
          this.cdRef.detectChanges();
          this.hasMeasuredLayout = true;
          if (!wasVisible) {
            this.focusCardPrimaryControl();
          } else if (focusedControl) {
            this.restoreFocusAfterStepRefresh(focusedControl);
          }
          this.scheduleLayoutPass();
        } else {
          this.activeSteps = [];
          this.hideFromExternalChange();
        }
      } else if (!this.closing) {
        // Deliberately defer hiding while `closing` is true: `closed` fires at
        // the start of the shrink animation so the parent sets `open=false`
        // immediately, and the close timer hides the card once the animation
        // completes.
        this.hideFromExternalChange();
      }
    }
  }

  ngOnDestroy(): void {
    this.hideTourInternal();
  }

  private restoreFocusAfterStepRefresh(control: Element): void {
    // Angular may detach an embedded `@if` control (e.g. Back/Skip) in
    // a follow-up view check after `ngOnChanges` returns. Only restore
    // focus if that control actually disappeared and nothing took its place.
    queueMicrotask(() => {
      const active = document.activeElement;
      if (
        !control.isConnected &&
        (active === null || active === document.body) &&
        this.visible &&
        !this.closing &&
        !this.hasOtherOpenOverlay()
      ) {
        this.focusCardPrimaryControl();
      }
    });
  }

  private refreshActiveSteps(
    stepsToShow: readonly FeatureOnboardingStep[],
  ): void {
    // Keep this tour's order, including visited cards ahead of the user after
    // Back. Refresh their content and append only newly eligible cards.
    const enabled = new Map(this.steps.map((step) => [step.id, step]));
    const active: FeatureOnboardingStep[] = [];
    let keptBefore = 0;
    for (let i = 0; i < this.activeSteps.length; i++) {
      const step = enabled.get(this.activeSteps[i].id);
      if (step) {
        if (i < this.currentIndex) keptBefore++;
        active.push(step);
        enabled.delete(step.id);
      }
    }
    active.push(...stepsToShow.filter(({id}) => enabled.has(id)));
    this.activeSteps = active;
    this.currentIndex = Math.min(keptBefore, active.length - 1);
  }

  private readonly onKeydown = (event: KeyboardEvent): void => {
    if (
      !this.visible ||
      this.closing ||
      event.defaultPrevented ||
      event.isComposing
    ) {
      return;
    }
    if (isEditableKeyboardEventTarget(event) || this.hasOtherOpenOverlay()) {
      return;
    }
    if (event.key === 'Tab') {
      const card = this.cardEl?.nativeElement ?? null;
      if (!card) return;
      const focusables = Array.from(
        card.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      );
      if (focusables.length === 0) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement as HTMLElement | null;
      if (event.shiftKey) {
        if (!active || !card.contains(active) || active === first) {
          event.preventDefault();
          last.focus();
        }
      } else if (!active || !card.contains(active) || active === last) {
        event.preventDefault();
        first.focus();
      }
      return;
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopImmediatePropagation();
      this.ngZone.run(() => {
        this.skip();
        this.cdRef.markForCheck();
      });
    }
  };

  private readonly onFocusIn = (event: FocusEvent): void => {
    const target = event.target;
    if (!this.visible || this.closing || !(target instanceof Node)) return;
    if (
      this.hostEl.nativeElement.contains(target) ||
      this.spotlightTargetEl?.contains(target) ||
      this.hasOtherOpenOverlay()
    ) {
      return;
    }
    this.focusCardPrimaryControl();
  };

  private readonly onViewportMutated = (event?: Event): void => {
    if (!this.visible || this.closing) return;
    if (
      event &&
      (event.type === 'transitionend' || event.type === 'scroll') &&
      event.target instanceof Node &&
      this.hostEl.nativeElement.contains(event.target)
    ) {
      return;
    }
    this.scheduleLayoutPass();
  };

  private hasOtherOpenOverlay(): boolean {
    return hasOpenOverlayDialog(document, /* includeMenus= */ true);
  }

  private showTopLayerPopover(): void {
    const root = this.tourRoot?.nativeElement as
      | (HTMLElement & {showPopover?: () => void})
      | undefined;
    if (root && typeof root.showPopover === 'function') {
      try {
        root.showPopover();
      } catch {
        // Already shown or detached in unit tests.
      }
    }
  }

  private hideTopLayerPopover(): void {
    const root = this.tourRoot?.nativeElement as
      | (HTMLElement & {hidePopover?: () => void})
      | undefined;
    if (root && typeof root.hidePopover === 'function') {
      try {
        root.hidePopover();
      } catch {
        // Already hidden or detached.
      }
    }
  }

  private focusCardPrimaryControl(): void {
    const card = this.cardEl?.nativeElement;
    if (!card) return;
    const primaryBtn = card.querySelector<HTMLElement>(
      '.onboarding-primary-btn',
    );
    (primaryBtn ?? card).focus();
  }

  private restorePreviousFocus(): void {
    const target = this.previousFocus;
    this.previousFocus = null;
    if (target && target.isConnected) {
      target.focus();
    }
  }

  private attachOpenListeners(): void {
    if (this.openListenersAttached) return;
    this.openListenersAttached = true;
    this.ngZone.runOutsideAngular(() => {
      // Listen in capture phase so Escape dismisses the tour cleanly without
      // leaking to the timeline, and register only while open so a closed
      // mounted tour carries no global listeners.
      window.addEventListener('keydown', this.onKeydown, {capture: true});
      document.addEventListener('focusin', this.onFocusIn, {capture: true});
      window.addEventListener('resize', this.onViewportMutated);
      window.addEventListener('scroll', this.onViewportMutated, {
        capture: true,
        passive: true,
      });
      window.addEventListener('transitionend', this.onViewportMutated);
      document.addEventListener('fullscreenchange', this.onViewportMutated);
      if (typeof ResizeObserver !== 'undefined') {
        this.resizeObserver = new ResizeObserver(() => {
          this.onViewportMutated();
        });
      }
    });
  }

  private refreshObservedElements(): void {
    const observer = this.resizeObserver;
    if (!observer) return;
    observer.disconnect();
    const scope =
      this.hostEl.nativeElement.closest('trace-viewer') ?? document.body;
    const targets = new Set<Element>();
    if (scope) targets.add(scope);
    if (this.cardEl?.nativeElement) targets.add(this.cardEl.nativeElement);
    if (this.spotlightTargetEl) targets.add(this.spotlightTargetEl);
    for (const el of targets) {
      observer.observe(el);
    }
  }

  private detachOpenListeners(): void {
    if (!this.openListenersAttached) return;
    this.openListenersAttached = false;
    window.removeEventListener('keydown', this.onKeydown, {capture: true});
    document.removeEventListener('focusin', this.onFocusIn, {capture: true});
    window.removeEventListener('resize', this.onViewportMutated);
    window.removeEventListener('scroll', this.onViewportMutated, {
      capture: true,
    });
    window.removeEventListener('transitionend', this.onViewportMutated);
    document.removeEventListener('fullscreenchange', this.onViewportMutated);
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
  }

  private hideFromExternalChange(): void {
    const hadFocus = Boolean(
      this.cardEl?.nativeElement.contains(document.activeElement),
    );
    this.hideTourInternal();
    if (hadFocus) {
      this.restorePreviousFocus();
    } else {
      this.previousFocus = null;
    }
  }

  private hideTourInternal(): void {
    this.clearCloseTimer();
    this.hideTopLayerPopover();
    this.visible = false;
    this.hasMeasuredLayout = false;
    this.spotlightTargetEl = null;
    this.closing = false;
    this.closeTranslateX = 0;
    this.closeTranslateY = 0;
    this.cancelLayoutPass();
    this.detachOpenListeners();
  }

  next(): void {
    if (this.closing) return;
    const step = this.currentStep;
    if (!step) return;
    markOnboardingStepSeen(step.id, step.legacySeenKey, step.version);
    if (this.isLast) {
      this.close();
      return;
    }
    this.currentIndex += 1;
    this.cdRef.detectChanges();
    this.updateSpotlightAndLayout();
    this.refreshObservedElements();
    this.cdRef.markForCheck();
    this.scheduleLayoutPass();
  }

  previous(): void {
    if (!this.visible || this.closing || this.isFirst) return;
    this.currentIndex -= 1;
    this.cdRef.detectChanges();
    this.updateSpotlightAndLayout();
    this.refreshObservedElements();
    this.cdRef.markForCheck();
    if (this.isFirst) {
      this.focusCardPrimaryControl();
    }
    this.scheduleLayoutPass();
  }

  triggerAction(): void {
    if (this.closing) return;
    const step = this.currentStep;
    if (!step) return;
    this.dismissCurrentStep();
    this.actionClick.emit(step);
  }

  skip(): void {
    if (this.closing) return;
    for (const step of this.activeSteps) {
      markOnboardingStepSeen(step.id, step.legacySeenKey, step.version);
    }
    this.close();
  }

  /**
   * Dismisses the tour immediately (without restoring focus to the background)
   * when an external surface such as the Settings dialog is opening, marking
   * the active step seen and returning its step id.
   */
  dismissCurrentStep(): string | null {
    if (!this.visible) return null;
    if (this.closing) {
      this.previousFocus = null;
      this.hideTourInternal();
      this.cdRef.markForCheck();
      return null;
    }
    const step = this.currentStep;
    if (step) {
      markOnboardingStepSeen(step.id, step.legacySeenKey, step.version);
    }
    this.previousFocus = null;
    this.hideTourInternal();
    this.cdRef.markForCheck();
    this.closed.emit(false);
    return step?.id ?? null;
  }

  private close(): void {
    if (!this.visible || this.closing) return;
    this.cancelLayoutPass();
    const closeTarget = this.resolveCloseTarget();
    const card = this.cardEl?.nativeElement;
    const cardWidth = card?.offsetWidth ?? 0;
    const cardHeight = card?.offsetHeight ?? 0;
    const shouldAnimate =
      !this.prefersReducedMotion() &&
      closeTarget !== null &&
      cardWidth > 0 &&
      cardHeight > 0;

    if (!shouldAnimate) {
      this.hideTourInternal();
      this.restoreFocusAfterClose(closeTarget?.element ?? null);
      this.closed.emit(true);
      this.cdRef.markForCheck();
      return;
    }

    // Compute the shrink vector from the settled `cardLayout` coordinates and
    // layout dimensions (not an in-flight `getBoundingClientRect()` during a
    // 220 ms `left`/`top` transition) so the card lands accurately on the Tour
    // button.
    const targetRect = closeTarget.rect;
    this.closeTranslateX = Math.round(
      targetRect.left +
        targetRect.width / 2 -
        (this.cardLayout.left + cardWidth / 2),
    );
    this.closeTranslateY = Math.round(
      targetRect.top +
        targetRect.height / 2 -
        (this.cardLayout.top + cardHeight / 2),
    );
    this.closing = true;
    this.closed.emit(true);
    this.cdRef.markForCheck();

    const focusTarget = closeTarget.element;
    this.clearCloseTimer();
    this.closeTimer = setTimeout(() => {
      this.closeTimer = null;
      const active = document.activeElement;
      const shouldRestoreFocus =
        active === null ||
        active === document.body ||
        this.hostEl.nativeElement.contains(active);
      this.hideTourInternal();
      if (shouldRestoreFocus) {
        this.restoreFocusAfterClose(focusTarget);
      } else {
        this.previousFocus = null;
      }
      this.cdRef.markForCheck();
    }, ONBOARDING_CLOSE_DURATION_MS);
  }

  private restoreFocusAfterClose(closeTargetEl: HTMLElement | null): void {
    if (closeTargetEl && closeTargetEl.isConnected) {
      this.previousFocus = null;
      closeTargetEl.focus({preventScroll: true});
      return;
    }
    this.restorePreviousFocus();
  }

  private prefersReducedMotion(): boolean {
    return (
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
    );
  }

  private resolveCloseTarget(): {element: HTMLElement; rect: DOMRect} | null {
    if (!this.closeTargetSelector) return null;
    const root: ParentNode =
      this.hostEl.nativeElement.closest('trace-viewer') ?? document;
    const el = root.querySelector(this.closeTargetSelector);
    if (!(el instanceof HTMLElement)) return null;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0 ? {element: el, rect} : null;
  }

  private clearCloseTimer(): void {
    if (this.closeTimer !== null) {
      clearTimeout(this.closeTimer);
      this.closeTimer = null;
    }
  }

  private scheduleLayoutPass(): void {
    this.cancelLayoutPass();
    this.ngZone.runOutsideAngular(() => {
      this.layoutRafId = window.requestAnimationFrame(() => {
        this.layoutRafId = null;
        if (!this.visible || this.closing) return;
        if (this.updateSpotlightAndLayout()) {
          this.ngZone.run(() => {
            this.cdRef.markForCheck();
          });
        }
      });
    });
  }

  private cancelLayoutPass(): void {
    if (this.layoutRafId !== null) {
      window.cancelAnimationFrame(this.layoutRafId);
      this.layoutRafId = null;
    }
  }

  private updateSpotlightAndLayout(): boolean {
    const step = this.currentStep;
    if (!step) return false;
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 800;
    const nextSpotlight = this.resolveSpotlightRect(step, vw, vh);
    const nextBackdrop = buildSpotlightBackdropPath(vw, vh, nextSpotlight);
    const measuredWidth = this.cardEl?.nativeElement.offsetWidth || CARD_WIDTH_PX;
    const visualCount = this.stepIllustrations(step).length;
    const measuredHeight =
      this.cardEl?.nativeElement.offsetHeight ||
      (visualCount > 0 ? 210 + visualCount * 130 : 210) +
        (step.details ? step.details.length * 24 : 0) +
        (step.shortcuts ? 34 : 0);
    const nextCardLayout = computeTourCardLayout(
      nextSpotlight,
      step.placement,
      measuredWidth,
      measuredHeight,
      vw,
      vh,
    );
    const spotlightChanged =
      (this.spotlightRect === null) !== (nextSpotlight === null) ||
      (this.spotlightRect !== null &&
        nextSpotlight !== null &&
        (this.spotlightRect.left !== nextSpotlight.left ||
          this.spotlightRect.top !== nextSpotlight.top ||
          this.spotlightRect.width !== nextSpotlight.width ||
          this.spotlightRect.height !== nextSpotlight.height));
    const layoutChanged =
      spotlightChanged ||
      this.backdropClipPath !== nextBackdrop ||
      this.cardLayout.left !== nextCardLayout.left ||
      this.cardLayout.top !== nextCardLayout.top ||
      this.cardLayout.side !== nextCardLayout.side ||
      this.cardLayout.arrowOffset !== nextCardLayout.arrowOffset;
    this.spotlightRect = nextSpotlight;
    this.backdropClipPath = nextBackdrop;
    this.cardLayout = nextCardLayout;
    return layoutChanged;
  }

  private resolveSpotlightRect(
    step: FeatureOnboardingStep,
    vw: number,
    vh: number,
  ): SpotlightRect | null {
    if (!step.targetSelector) {
      this.spotlightTargetEl = null;
      return null;
    }
    const root: ParentNode =
      this.hostEl.nativeElement.closest('trace-viewer') ?? document;
    const candidates = Array.from(root.querySelectorAll(step.targetSelector));
    let matchedEl: Element | null = null;
    let matchedRect: DOMRect | null = null;
    for (const el of candidates) {
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) continue;
      if (
        rect.right <= 0 ||
        rect.bottom <= 0 ||
        rect.left >= vw ||
        rect.top >= vh
      ) {
        continue;
      }
      if (window.getComputedStyle(el).visibility === 'hidden') continue;
      matchedEl = el;
      matchedRect = rect;
      break;
    }
    if (!matchedRect) {
      this.spotlightTargetEl = null;
      return null;
    }

    const left = matchedRect.left;
    const top = matchedRect.top;
    let width = matchedRect.width;
    let height = matchedRect.height;

    if (step.spotlightRegion === 'left-labels') {
      // Cover both the ALL expand/collapse header and the resizable column edge.
      width = Math.min(DEFAULT_LABEL_COLUMN_WIDTH_PX, matchedRect.width * 0.32);
      height = Math.min(240, matchedRect.height);
    }

    if (
      left + width <= 0 ||
      top + height <= 0 ||
      left >= vw ||
      top >= vh
    ) {
      this.spotlightTargetEl = null;
      return null;
    }

    this.spotlightTargetEl = matchedEl;
    const pad = step.spotlightPadding ?? DEFAULT_SPOTLIGHT_PADDING_PX;
    const clampedLeft = clamp(left - pad, 4, vw - 8);
    const clampedTop = clamp(top - pad, 4, vh - 8);
    const clampedRight = clamp(left + width + pad, clampedLeft + 4, vw - 4);
    const clampedBottom = clamp(top + height + pad, clampedTop + 4, vh - 4);
    return {
      left: clampedLeft,
      top: clampedTop,
      width: clampedRight - clampedLeft,
      height: clampedBottom - clampedTop,
    };
  }
}
