
/** Parses a numeric trace event argument, ignoring non-finite values. */
export function parseNumericArg(value: unknown): number | undefined {
  if (typeof value !== 'number' && typeof value !== 'string') return undefined;
  if (typeof value === 'string' && value.trim().length === 0) return undefined;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : undefined;
}

/** Formats a value with an SI prefix, e.g. `formatSi(1.2e12, 'FLOP/s')`. */
export function formatSi(value: number, unit: string, fractionDigits = 2) {
  const prefixes = ['', 'K', 'M', 'G', 'T', 'P', 'E'];
  let scaled = Math.abs(value);
  let index = 0;
  while (scaled >= 1000 && index < prefixes.length - 1) {
    scaled /= 1000;
    index++;
  }
  const sign = value < 0 ? '-' : '';
  return `${sign}${scaled.toFixed(fractionDigits)} ${prefixes[index]}${unit}`;
}

export {formatTimeUs, type SplitTime, splitTimeUs} from './time_utils';

/**
 * Returns whether the event originated from an editable element, including one
 * inside an open Shadow DOM.
 */
export function isEditableKeyboardEventTarget(event: KeyboardEvent): boolean {
  const path =
    typeof event.composedPath === 'function' ? event.composedPath() : [];
  const targets = path.length > 0 ? path : [event.target];
  for (const node of targets) {
    if (!(node instanceof HTMLElement)) continue;
    if (
      node.tagName === 'INPUT' ||
      node.tagName === 'TEXTAREA' ||
      node.isContentEditable
    ) {
      return true;
    }
  }
  return false;
}

/**
 * Returns whether the Trace Viewer help dialog or an Angular CDK overlay dialog
 * (and optionally a CDK menu) is currently open.
 */
export function hasOpenOverlayDialog(
  helpDialogRoot: ParentNode = document,
  includeMenus = false,
): boolean {
  const helpDialog = helpDialogRoot.querySelector(
    'trace-viewer-help-dialog',
  ) as (HTMLElement & {open?: boolean}) | null;
  if (helpDialog?.open === true) return true;
  const dialogSelector =
    'mat-dialog-container, .cdk-overlay-pane [role="dialog"], .cdk-overlay-container [role="dialog"]';
  const selector = includeMenus
    ? `${dialogSelector}, .cdk-overlay-container [role="menu"]`
    : dialogSelector;
  return document.querySelector(selector) !== null;
}

