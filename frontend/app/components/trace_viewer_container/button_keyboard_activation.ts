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

import {Directive} from '@angular/core';

/**
 * Clicks focused `<button>` descendants on Enter and Space release while the
 * Trace Viewer v2 WASM canvas holds capture-phase keyboard listeners on
 * `window` (which suppress native button activation).
 */
@Directive({
  standalone: true,
  selector: '[xprofButtonKeyboardActivation]',
  host: {
    '(keydown.enter)': 'activateFocusedButton($event)',
    '(keydown.space)': 'holdButtonKey($event)',
    '(keyup.space)': 'releaseButtonKey($event)',
    '(focusout)': 'disarmButton($event)',
  },
})
export class ButtonKeyboardActivationDirective {
  /** The button on which Space is held down. Its release clicks the button. */
  private armedButton: HTMLButtonElement | undefined;

  /**
   * Clicks the focused button on Enter.
   *
   * While the Trace Viewer v2 canvas has the keyboard, it prevents the default
   * action of keys in the capture phase of the window. For a focused button
   * that default action is the click, so the click is done here instead.
   */
  protected activateFocusedButton(event: Event): void {
    const button = event.target;
    if (!(button instanceof HTMLButtonElement)) return;
    // The click below replaces the default action of the key, and the key
    // must not reach the keyboard shortcuts of the page.
    event.preventDefault();
    event.stopPropagation();
    if (button.disabled) return;
    if (event instanceof KeyboardEvent && event.repeat) return;
    button.click();
  }

  /**
   * Keeps Space that is pressed on a button from scrolling the panel and from
   * the keyboard shortcuts of the page. The button is clicked when the key is
   * released.
   */
  protected holdButtonKey(event: Event): void {
    const button = event.target;
    if (!(button instanceof HTMLButtonElement)) return;
    event.preventDefault();
    event.stopPropagation();
    this.armedButton = button.disabled ? undefined : button;
  }

  /**
   * Clicks the button on which Space is released, like the default action of
   * the key does: only if Space was also pressed on that button, and the
   * button kept the focus in between.
   */
  protected releaseButtonKey(event: Event): void {
    const armedButton = this.armedButton;
    this.armedButton = undefined;
    const button = event.target;
    if (!(button instanceof HTMLButtonElement)) return;
    event.preventDefault();
    event.stopPropagation();
    if (button !== armedButton || button.disabled) return;
    button.click();
  }

  /** Space that is held down does not click a button that lost the focus. */
  protected disarmButton(event: Event): void {
    if (event.target === this.armedButton) this.armedButton = undefined;
  }
}
