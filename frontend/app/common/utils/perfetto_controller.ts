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

import {Store} from '@ngrx/store';
import {
  formatFetchError,
  formatFetchException,
  setLoadingState,
} from 'org_xprof/frontend/app/common/utils/utils';
import {setErrorMessageStateAction} from 'org_xprof/frontend/app/store/actions';

const DEFAULT_PERFETTO_ORIGIN = 'https://ui.perfetto.dev';
const BLANK_IFRAME_URL = 'about:blank';
const PING_INTERVAL_MS = 250;
const PING_TIMEOUT_MS = 10_000;

function isLoopbackHostname(hostname: string): boolean {
  return (
    hostname === 'localhost' ||
    hostname === '127.0.0.1' ||
    hostname === '[::1]'
  );
}

function normalizePerfettoOrigin(origin: string): string {
  let parsed: URL;
  try {
    parsed = new URL(origin);
  } catch {
    throw new Error(`Invalid Perfetto origin: ${origin}`);
  }
  const isAllowedProtocol =
    parsed.protocol === 'https:' ||
    (parsed.protocol === 'http:' && isLoopbackHostname(parsed.hostname));
  if (
    !isAllowedProtocol ||
    parsed.pathname !== '/' ||
    parsed.search !== '' ||
    parsed.hash !== '' ||
    parsed.username !== '' ||
    parsed.password !== ''
  ) {
    throw new Error(`Invalid Perfetto origin: ${origin}`);
  }
  return parsed.origin;
}

/** Minimal latency throbber contract used during Perfetto trace loads. */
export interface PerfettoThrobber {
  start(): void;
  stop(): void;
}

/** Configuration callbacks bridging a host component to `PerfettoController`. */
export interface PerfettoControllerOptions {
  readonly store: Store<{}>;
  readonly throbber: PerfettoThrobber;
  readonly perfettoOrigin?: string;
  readonly getDataUrl: () => string;
  readonly getSessionId: () => string;
  readonly getHost: () => string;
  readonly requiresHost: () => boolean;
  readonly getShareToolName: () => string;
  readonly getShareSearch?: () => string;
  readonly getPerfettoWindow?: () => Window | null;
}

/** Returns the content window for the Perfetto iframe element, if mounted. */
export function getPerfettoIframeWindow(
  iframeId = 'perfetto-page',
): Window | null {
  const iframe = document.getElementById(iframeId);
  return iframe instanceof HTMLIFrameElement ? iframe.contentWindow : null;
}

/** Manages Perfetto iframe lifecycle, fetch cancellation, and PING/PONG. */
export class PerfettoController {
  readonly perfettoOrigin: string;
  perfettoUrl: string;
  private pingTimer: number | undefined;
  private pingTimeoutTimer: number | undefined;
  private isIframeLoaded = false;
  private isBlanked = false;
  private hasStartedLoad = false;
  private prevDataUrl = '';
  private prevHost = '';
  private prevRequiresHost: boolean;
  private inFlightDataUrl = '';
  private pendingHandshakeUrl = '';
  private fetchAbortController: AbortController | undefined;
  private activeLoadId = 0;
  private messageHandler: ((evt: MessageEvent) => void) | undefined;

  constructor(private readonly options: PerfettoControllerOptions) {
    this.perfettoOrigin = normalizePerfettoOrigin(
      options.perfettoOrigin ?? DEFAULT_PERFETTO_ORIGIN,
    );
    this.perfettoUrl = this.buildIframeUrl();
    this.prevRequiresHost = options.requiresHost();
  }

  /** Returns the default embedded Perfetto iframe URL. */
  buildIframeUrl(): string {
    return `${this.perfettoOrigin}?hideSidebar=true`;
  }

  /** Handles the iframe `load` event by triggering the initial trace load. */
  async initPerfetto(): Promise<void> {
    if (this.isBlanked) {
      this.isIframeLoaded = false;
      return;
    }
    this.isIframeLoaded = true;
    // Cross-origin Perfetto blocks document.readyState; rely on load + PING/PONG.
    await this.loadPerfetto();
  }

  /** Reconciles route parameter changes with iframe URL state and trace loads. */
  onRouteChange(): void {
    const dataUrl = this.options.getDataUrl();
    const host = this.options.getHost();
    const requiresHost = this.options.requiresHost();
    const {prevDataUrl, prevHost, prevRequiresHost} = this;
    this.prevDataUrl = dataUrl;
    this.prevHost = host;
    this.prevRequiresHost = requiresHost;

    // Blank the iframe whenever a required host disappears and a trace was or
    // is being loaded, so stale data does not remain visible behind the error.
    const hostCleared = requiresHost && !host;
    if (this.isBlanked) {
      if (hostCleared) return;
      this.isBlanked = false;
      this.perfettoUrl = this.buildIframeUrl();
      // If `about:blank` already loaded (`!isIframeLoaded`), wait for the
      // restored iframe's `(load)` event (`initPerfetto`) before fetching.
      if (!this.isIframeLoaded) return;
      void this.loadPerfetto();
      return;
    }

    if (!this.isIframeLoaded) return;

    const hasTraceToClear =
      Boolean(prevHost) || !prevRequiresHost || this.hasStartedLoad;
    if (hostCleared) {
      if (hasTraceToClear) {
        this.isBlanked = true;
        this.hasStartedLoad = false;
        this.perfettoUrl = BLANK_IFRAME_URL;
        void this.loadPerfetto();
      }
      return;
    }

    // Reload when the data URL changed, a required host returned, or host-gating
    // mode flipped (e.g., switching between standard and Megascale traces).
    const hostRestored = requiresHost && !prevHost;
    const shouldReload =
      dataUrl !== prevDataUrl ||
      hostRestored ||
      requiresHost !== prevRequiresHost;
    if (shouldReload) void this.loadPerfetto();
  }

  /** Fetches the active trace URL and aborts stale loads. */
  async loadPerfetto(): Promise<void> {
    const targetUrl = this.options.getDataUrl();
    if (this.options.requiresHost() && !this.options.getHost()) {
      this.destroy();
      this.setError('');
      this.setError('A host must be specified.');
      return;
    }
    if (
      targetUrl &&
      (this.inFlightDataUrl === targetUrl ||
        this.pendingHandshakeUrl === targetUrl)
    ) {
      return;
    }
    const loadId = ++this.activeLoadId;
    this.abortAndCleanup();
    if (!targetUrl) {
      this.stopLoading();
      return;
    }
    const abortController = new AbortController();
    const {signal} = abortController;
    const isStale = () => signal.aborted || loadId !== this.activeLoadId;
    this.fetchAbortController = abortController;
    this.inFlightDataUrl = targetUrl;
    this.hasStartedLoad = true;
    this.setError('');
    setLoadingState(true, this.options.store, 'Loading perfetto data');
    try {
      this.options.throbber.start();
      const response = await fetch(targetUrl, {signal});
      if (isStale()) return;
      if (!response.ok) {
        const msg = `Failed to load Perfetto data: ${await formatFetchError(response)}`;
        if (!isStale()) this.setError(msg);
        return;
      }
      const trace = await (await response.blob()).arrayBuffer();
      if (isStale()) return;
      if (trace.byteLength === 0) {
        this.setError('Trace data too big for perfetto.');
        return;
      }
      this.openPerfettoUI(trace, targetUrl);
    } catch (err) {
      if (
        isStale() ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        return;
      }
      this.setError(
        `Failed to load Perfetto data: ${formatFetchException(err)}`,
      );
    } finally {
      if (loadId === this.activeLoadId) {
        this.stopLoading();
        this.inFlightDataUrl = '';
        this.fetchAbortController = undefined;
      }
    }
  }

  /** Performs the `PING`/`PONG` handshake and posts `trace` to the iframe window. */
  openPerfettoUI(trace: ArrayBuffer, traceUrl = ''): void {
    this.cleanupPing();
    const perfettoWindow = this.options.getPerfettoWindow
      ? this.options.getPerfettoWindow()
      : getPerfettoIframeWindow();
    if (!perfettoWindow) {
      console.error('Perfetto window not identifiable. Try reload the data');
      return;
    }
    this.hasStartedLoad = true;
    this.pendingHandshakeUrl = traceUrl;
    this.messageHandler = (evt: MessageEvent) => {
      if (
        evt.origin !== this.perfettoOrigin ||
        evt.source !== perfettoWindow ||
        evt.data !== 'PONG'
      ) {
        return;
      }
      this.cleanupPing();
      const sessionId = this.options.getSessionId();
      const shareSearch =
        this.options.getShareSearch?.() ?? window.location.search;
      const shareUrl = new URL(
        `${this.options.getShareToolName()}/${encodeURIComponent(sessionId)}${shareSearch}`,
        document.baseURI,
      );
      perfettoWindow.postMessage(
        {
          'perfetto': {
            'buffer': trace,
            'title': `xprof session ${sessionId}`,
            'url': shareUrl.toString(),
            'keepApiOpen': true,
          },
        },
        this.perfettoOrigin,
      );
    };
    window.addEventListener('message', this.messageHandler);
    this.pingTimer = window.setInterval(() => {
      perfettoWindow.postMessage('PING', this.perfettoOrigin);
    }, PING_INTERVAL_MS);
    this.pingTimeoutTimer = window.setTimeout(() => {
      this.cleanupPing();
      this.setError(
        'Timed out waiting for Perfetto UI to respond. Please reload the page.',
      );
    }, PING_TIMEOUT_MS);
  }

  /** Cancels in-flight fetches, timers, listeners, and loading state. */
  destroy(): void {
    this.activeLoadId++;
    this.abortAndCleanup();
    this.stopLoading();
  }

  private setError(errorMessage: string): void {
    this.options.store.dispatch(setErrorMessageStateAction({errorMessage}));
  }
  private stopLoading(): void {
    this.options.throbber.stop();
    setLoadingState(false, this.options.store);
  }

  private abortAndCleanup(): void {
    this.fetchAbortController?.abort();
    this.fetchAbortController = undefined;
    this.inFlightDataUrl = '';
    this.cleanupPing();
  }

  private cleanupPing(): void {
    if (this.pingTimer !== undefined) window.clearInterval(this.pingTimer);
    if (this.pingTimeoutTimer !== undefined) {
      window.clearTimeout(this.pingTimeoutTimer);
    }
    if (this.messageHandler) {
      window.removeEventListener('message', this.messageHandler);
    }
    this.pendingHandshakeUrl = '';
    this.pingTimer = this.pingTimeoutTimer = this.messageHandler = undefined;
  }
}
