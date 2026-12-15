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
  HostListener,
  inject,
  Input,
  OnChanges,
  OnDestroy,
  Output,
  SimpleChanges,
  ViewChild,
} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {MatIconModule} from '@angular/material/icon';

/** Prefix of the `localStorage` key recording that a user saw one step. */
export const ONBOARDING_SEEN_STORAGE_PREFIX = 'xprof_onboarding_seen_';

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
export type OnboardingSpotlightRegion =
  | 'element'
  | 'left-labels'
  | 'canvas-center';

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
  | 'annotations'
  | 'nav_speed';

/** One step of the multi-step "New in Trace Viewer" onboarding tour. */
export interface FeatureOnboardingStep {
  readonly id: string;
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
const VIEWPORT_TOP_MARGIN_PX = 72;
const ARROW_MIN_INSET_PX = 24;
const SPOTLIGHT_RADIUS_PX = 12;
const DEFAULT_SPOTLIGHT_PADDING_PX = 6;
/** Duration of the shrink-into-button closing animation in milliseconds. */
export const ONBOARDING_CLOSE_DURATION_MS = 320;

/** Returns whether onboarding tours are globally disabled in storage. */
export function isOnboardingDisabled(): boolean {
  try {
    return (
      window.localStorage.getItem(ONBOARDING_DISABLED_STORAGE_KEY) === 'true'
    );
  } catch {
    return false;
  }
}

/** Returns whether the user has already dismissed the given onboarding step. */
export function hasSeenOnboardingStep(
  stepId: string,
  legacySeenKey?: string,
): boolean {
  try {
    if (
      window.localStorage.getItem(
        `${ONBOARDING_SEEN_STORAGE_PREFIX}${stepId}`,
      ) === 'true'
    ) {
      return true;
    }
    if (
      legacySeenKey &&
      window.localStorage.getItem(legacySeenKey) === 'true'
    ) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

/** Records that the user has seen the given onboarding step. */
export function markOnboardingStepSeen(
  stepId: string,
  legacySeenKey?: string,
): void {
  try {
    window.localStorage.setItem(
      `${ONBOARDING_SEEN_STORAGE_PREFIX}${stepId}`,
      'true',
    );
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
    (step) => !hasSeenOnboardingStep(step.id, step.legacySeenKey),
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

/**
 * Computes the viewport position and arrow offset of the tour card relative to
 * `spotlight`, flipping to the opposite side when space is tight and clamping
 * inside the viewport.
 */
export function computeTourCardLayout(
  spotlight: SpotlightRect | null,
  preferredPlacement: OnboardingPlacement,
  cardWidth: number,
  cardHeight: number,
  viewportWidth: number,
  viewportHeight: number,
): TourCardLayout {
  const vw = Math.max(cardWidth + VIEWPORT_MARGIN_PX * 2, viewportWidth);
  const vh = Math.max(cardHeight + VIEWPORT_MARGIN_PX * 2, viewportHeight);
  const topMargin =
    vh - cardHeight - VIEWPORT_MARGIN_PX >= VIEWPORT_TOP_MARGIN_PX
      ? VIEWPORT_TOP_MARGIN_PX
      : VIEWPORT_MARGIN_PX;

  if (!spotlight) {
    if (preferredPlacement === 'bottom-right') {
      return {
        left: vw - cardWidth - 24,
        top: vh - cardHeight - 24,
        side: 'none',
        arrowOffset: 0,
      };
    }
    return {
      left: Math.round((vw - cardWidth) / 2),
      top: Math.round(clamp((vh - cardHeight) / 2, topMargin, vh)),
      side: 'none',
      arrowOffset: 0,
    };
  }

  let side: 'top' | 'bottom' | 'left' | 'right' =
    preferredPlacement === 'bottom-right' ? 'bottom' : preferredPlacement;

  const spaceBottom =
    vh - (spotlight.top + spotlight.height) - VIEWPORT_MARGIN_PX;
  const spaceTop = spotlight.top - topMargin;
  const spaceRight =
    vw - (spotlight.left + spotlight.width) - VIEWPORT_MARGIN_PX;
  const spaceLeft = spotlight.left - VIEWPORT_MARGIN_PX;

  if (
    side === 'bottom' &&
    spaceBottom < cardHeight + CARD_GAP_PX &&
    spaceTop >= cardHeight + CARD_GAP_PX
  ) {
    side = 'top';
  } else if (
    side === 'top' &&
    spaceTop < cardHeight + CARD_GAP_PX &&
    spaceBottom >= cardHeight + CARD_GAP_PX
  ) {
    side = 'bottom';
  } else if (
    side === 'right' &&
    spaceRight < cardWidth + CARD_GAP_PX &&
    spaceLeft >= cardWidth + CARD_GAP_PX
  ) {
    side = 'left';
  } else if (
    side === 'left' &&
    spaceLeft < cardWidth + CARD_GAP_PX &&
    spaceRight >= cardWidth + CARD_GAP_PX
  ) {
    side = 'right';
  }

  const targetCenterX = spotlight.left + spotlight.width / 2;
  const targetCenterY = spotlight.top + spotlight.height / 2;

  let left: number;
  let top: number;
  let arrowOffset: number;

  if (side === 'bottom' || side === 'top') {
    left = clamp(
      targetCenterX - cardWidth / 2,
      VIEWPORT_MARGIN_PX,
      vw - cardWidth - VIEWPORT_MARGIN_PX,
    );
    top =
      side === 'bottom'
        ? spotlight.top + spotlight.height + CARD_GAP_PX
        : spotlight.top - cardHeight - CARD_GAP_PX;
    top = clamp(top, topMargin, vh - cardHeight - VIEWPORT_MARGIN_PX);
    arrowOffset = clamp(
      targetCenterX - left,
      ARROW_MIN_INSET_PX,
      cardWidth - ARROW_MIN_INSET_PX,
    );
  } else {
    left =
      side === 'right'
        ? spotlight.left + spotlight.width + CARD_GAP_PX
        : spotlight.left - cardWidth - CARD_GAP_PX;
    left = clamp(left, VIEWPORT_MARGIN_PX, vw - cardWidth - VIEWPORT_MARGIN_PX);
    top = clamp(
      targetCenterY - cardHeight / 2,
      topMargin,
      vh - cardHeight - VIEWPORT_MARGIN_PX,
    );
    arrowOffset = clamp(
      targetCenterY - top,
      ARROW_MIN_INSET_PX,
      cardHeight - ARROW_MIN_INSET_PX,
    );
  }

  return {
    left: Math.round(left),
    top: Math.round(top),
    side,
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

  @Input() steps: readonly FeatureOnboardingStep[] = [];
  @Input() open = false;
  /** When true, replays all provided steps regardless of seen state. */
  @Input() replayAll = false;
  /** Selector of the toolbar button the closing card shrinks into. */
  @Input() closeTargetSelector = '.trace-tour-button';
  @Output() readonly closed = new EventEmitter<void>();
  @Output() readonly actionClick = new EventEmitter<FeatureOnboardingStep>();

  @ViewChild('cardEl') cardEl?: ElementRef<HTMLElement>;

  activeSteps: FeatureOnboardingStep[] = [];
  currentIndex = 0;
  visible = false;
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

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['open'] || changes['steps'] || changes['replayAll']) {
      if (this.open) {
        this.clearCloseTimer();
        this.closing = false;
        this.closeTranslateX = 0;
        this.closeTranslateY = 0;
        const stepsToShow = this.replayAll
          ? [...this.steps]
          : filterUnseenOnboardingSteps(this.steps);
        if (stepsToShow.length > 0) {
          this.activeSteps = stepsToShow;
          this.currentIndex = 0;
          this.visible = true;
          this.updateSpotlightAndLayout();
          this.scheduleLayoutPass();
        } else {
          this.activeSteps = [];
          this.visible = false;
        }
      } else if (!this.closing) {
        this.visible = false;
        this.cancelLayoutPass();
      }
    }
  }

  ngOnDestroy(): void {
    this.cancelLayoutPass();
    this.clearCloseTimer();
  }

  @HostListener('window:keydown.escape')
  onEscape(): void {
    if (this.visible && !this.closing) {
      this.dismissCurrentOrSkip();
    }
  }

  @HostListener('window:resize')
  onWindowResize(): void {
    if (this.visible && !this.closing) {
      this.updateSpotlightAndLayout();
      this.cdRef.markForCheck();
    }
  }

  next(): void {
    if (this.closing) return;
    const step = this.currentStep;
    if (!step) return;
    markOnboardingStepSeen(step.id, step.legacySeenKey);
    if (this.isLast) {
      this.close();
      return;
    }
    this.currentIndex += 1;
    this.updateSpotlightAndLayout();
    this.scheduleLayoutPass();
  }

  previous(): void {
    if (!this.visible || this.closing || this.isFirst) return;
    this.currentIndex -= 1;
    this.updateSpotlightAndLayout();
    this.scheduleLayoutPass();
  }

  triggerAction(): void {
    if (this.closing) return;
    const step = this.currentStep;
    if (!step) return;
    markOnboardingStepSeen(step.id, step.legacySeenKey);
    this.actionClick.emit(step);
    this.close();
  }

  skip(): void {
    if (this.closing) return;
    for (const step of this.activeSteps) {
      markOnboardingStepSeen(step.id, step.legacySeenKey);
    }
    this.close();
  }

  dismissCurrentOrSkip(): void {
    this.skip();
  }

  private close(): void {
    if (!this.visible || this.closing) return;
    this.cancelLayoutPass();
    const targetRect = this.resolveCloseTargetRect();
    const cardRect = this.cardEl?.nativeElement.getBoundingClientRect();
    const shouldAnimate =
      !this.prefersReducedMotion() &&
      targetRect !== null &&
      cardRect !== undefined &&
      cardRect.width > 0 &&
      cardRect.height > 0;

    if (!shouldAnimate) {
      this.visible = false;
      this.closing = false;
      this.closed.emit();
      this.cdRef.markForCheck();
      return;
    }

    // Shrink the card into the toolbar Tour button so users see where to
    // replay the tour later.
    this.closeTranslateX = Math.round(
      targetRect.left +
        targetRect.width / 2 -
        (cardRect.left + cardRect.width / 2),
    );
    this.closeTranslateY = Math.round(
      targetRect.top +
        targetRect.height / 2 -
        (cardRect.top + cardRect.height / 2),
    );
    this.closing = true;
    this.closed.emit();
    this.cdRef.markForCheck();

    this.clearCloseTimer();
    this.closeTimer = setTimeout(() => {
      this.closeTimer = null;
      this.visible = false;
      this.closing = false;
      this.closeTranslateX = 0;
      this.closeTranslateY = 0;
      this.cdRef.markForCheck();
    }, ONBOARDING_CLOSE_DURATION_MS);
  }

  private prefersReducedMotion(): boolean {
    return (
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
    );
  }

  private resolveCloseTargetRect(): DOMRect | null {
    if (!this.closeTargetSelector) return null;
    const el = document.querySelector(this.closeTargetSelector);
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0 ? rect : null;
  }

  private clearCloseTimer(): void {
    if (this.closeTimer !== null) {
      clearTimeout(this.closeTimer);
      this.closeTimer = null;
    }
  }

  private scheduleLayoutPass(): void {
    this.cancelLayoutPass();
    this.layoutRafId = window.requestAnimationFrame(() => {
      this.layoutRafId = null;
      if (!this.visible || this.closing) return;
      this.updateSpotlightAndLayout();
      this.cdRef.markForCheck();
    });
  }

  private cancelLayoutPass(): void {
    if (this.layoutRafId !== null) {
      window.cancelAnimationFrame(this.layoutRafId);
      this.layoutRafId = null;
    }
  }

  private updateSpotlightAndLayout(): void {
    const step = this.currentStep;
    if (!step) return;
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 800;
    this.spotlightRect = this.resolveSpotlightRect(step, vw, vh);
    this.backdropClipPath = buildSpotlightBackdropPath(
      vw,
      vh,
      this.spotlightRect,
    );
    const measuredWidth =
      this.cardEl?.nativeElement.offsetWidth || CARD_WIDTH_PX;
    const measuredHeight =
      this.cardEl?.nativeElement.offsetHeight ||
      (step.illustration ? 340 : 210) +
        (step.details ? step.details.length * 24 : 0) +
        (step.shortcuts ? 34 : 0);
    this.cardLayout = computeTourCardLayout(
      this.spotlightRect,
      step.placement,
      measuredWidth,
      measuredHeight,
      vw,
      vh,
    );
  }

  private resolveSpotlightRect(
    step: FeatureOnboardingStep,
    vw: number,
    vh: number,
  ): SpotlightRect | null {
    if (!step.targetSelector) return null;
    const el = document.querySelector(step.targetSelector);
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    let left = rect.left;
    let top = rect.top;
    let width = rect.width;
    let height = rect.height;

    if (step.spotlightRegion === 'left-labels') {
      // Cover both the ALL expand/collapse header and the resizable column edge.
      width = Math.min(258, rect.width * 0.32);
      height = Math.min(240, rect.height);
    } else if (step.spotlightRegion === 'canvas-center') {
      const insetLeft = Math.min(248, rect.width * 0.25);
      left = rect.left + insetLeft;
      top = rect.top + 28;
      width = Math.max(180, Math.min(460, rect.width - insetLeft - 48));
      height = Math.max(120, Math.min(210, rect.height - 56));
    }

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
