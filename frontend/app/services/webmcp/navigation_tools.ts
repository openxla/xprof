import {
  declareExperimentalWebMcpTool,
  inject,
  Injector,
  NgZone,
  type WebMcpClient,
  type WebMcpToolDescriptor,
} from '@angular/core';
import {stripToolSuffix} from 'org_xprof/frontend/app/common/constants/constants';
import type {
  SetActiveToolError,
  SetActiveToolResult,
  WebMcpJsonSchema,
  WebMcpToolWithOutputSchema,
  XprofNavigationHost,
  XprofNavigationStateResult,
  XprofNavigationTool,
  XprofWebMcpNavErrorCode,
  XprofWebMcpToolEntry,
} from 'org_xprof/frontend/app/services/webmcp/types';

/** WebMCP tool name for switching the active XProf tool page. */
export const XPROF_SET_ACTIVE_TOOL_NAME = 'xprof_set_active_tool';

/** WebMCP tool name for reading the active XProf navigation state. */
export const XPROF_GET_NAVIGATION_STATE_NAME = 'xprof_get_navigation_state';

const SET_ACTIVE_TOOL_DESCRIPTION =
  'Switches the active XProf tool page for the current profile session. ' +
  'Accepts a tool key or display label; if unavailable, returns available ' +
  'tools.';

const SET_ACTIVE_TOOL_PARAM_DESCRIPTION =
  'Tool key or display label to open (for example, "overview_page" or ' +
  '"Trace Viewer").';

const SET_ACTIVE_TOOL_INPUT_SCHEMA: WebMcpJsonSchema = {
  type: 'object',
  properties: {
    'tool': {
      type: 'string',
      description: SET_ACTIVE_TOOL_PARAM_DESCRIPTION,
    },
  },
  required: ['tool'],
  additionalProperties: false,
};

const GET_NAVIGATION_STATE_DESCRIPTION =
  'Returns the active XProf session identifier, current tool key and label, ' +
  'switch readiness, loading status, and available tools (label omitted when ' +
  'obvious from key). Use before switching pages or to check what is open.';

const GET_NAVIGATION_STATE_INPUT_SCHEMA: WebMcpJsonSchema = {
  type: 'object',
  properties: {},
  additionalProperties: false,
};

const GET_NAVIGATION_STATE_OUTPUT_SCHEMA: WebMcpJsonSchema = {
  type: 'object',
  properties: {
    'ok': {type: 'boolean', enum: [true]},
    'sessionId': {type: 'string'},
    'activeTool': {type: 'string'},
    'activeToolLabel': {type: 'string'},
    'toolsReady': {type: 'boolean'},
    'loading': {type: 'boolean'},
    'availableTools': {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          'key': {type: 'string'},
          'label': {type: 'string'},
        },
        required: ['key'],
        additionalProperties: false,
      },
    },
  },
  required: [
    'ok',
    'sessionId',
    'activeTool',
    'activeToolLabel',
    'toolsReady',
    'loading',
    'availableTools',
  ],
  additionalProperties: false,
};

interface OutputSchemaToolDescriptor
  extends
    WebMcpToolDescriptor<WebMcpJsonSchema, WebMcpJsonSchema>,
    WebMcpToolWithOutputSchema {
  readonly outputSchema: WebMcpJsonSchema;
}

const ERROR_MESSAGES: Record<XprofWebMcpNavErrorCode, string> = {
  'INVALID_INPUT': 'The "tool" parameter must be a non-empty string.',
  'NO_SESSION': 'No profile session is currently active.',
  'NOT_READY':
    'XProf is not ready to switch tools yet. Retry once the page is ready.',
  'TOOL_NOT_AVAILABLE': 'The requested tool is not available for this session.',
  'NAVIGATION_FAILED': 'Navigation was cancelled or did not complete.',
  'ABORTED': 'The tool switch request was aborted.',
};

/**
 * Registers shared XProf navigation WebMCP tools for the active injection
 * context and ties unregistration to its destruction lifecycle.
 *
 * Must be called synchronously inside an Angular injection context (such as a
 * component constructor). Unexpected host registration rejections are logged
 * via `console.warn` and swallowed so they do not surface as unhandled promise
 * rejections.
 */
export function registerXprofNavigationTools(host: XprofNavigationHost): void {
  const ngZone = inject(NgZone);
  const injector = inject(Injector);
  const descriptor: WebMcpToolDescriptor<WebMcpJsonSchema> = {
    name: XPROF_SET_ACTIVE_TOOL_NAME,
    description: SET_ACTIVE_TOOL_DESCRIPTION,
    inputSchema: SET_ACTIVE_TOOL_INPUT_SCHEMA,
    annotations: {
      readOnlyHint: false,
      untrustedContentHint: true,
      consequentialHint: false,
    },
    execute: async (args, client) =>
      executeSetActiveTool(host, ngZone, args, client),
  };

  const getNavigationStateDescriptor: OutputSchemaToolDescriptor = {
    name: XPROF_GET_NAVIGATION_STATE_NAME,
    description: GET_NAVIGATION_STATE_DESCRIPTION,
    inputSchema: GET_NAVIGATION_STATE_INPUT_SCHEMA,
    outputSchema: GET_NAVIGATION_STATE_OUTPUT_SCHEMA,
    annotations: {
      readOnlyHint: true,
      untrustedContentHint: true,
      consequentialHint: false,
    },
    execute: async () => executeGetNavigationState(host),
  };

  // Register each tool independently so an unexpected rejection on one tool
  // neither blocks the other nor surfaces as an unhandled promise rejection.
  void declareExperimentalWebMcpTool(descriptor, injector).catch(
    (error: unknown) => {
      console.warn(
        `Failed to register WebMCP tool ${XPROF_SET_ACTIVE_TOOL_NAME}:`,
        error,
      );
    },
  );
  void declareExperimentalWebMcpTool(
    getNavigationStateDescriptor,
    injector,
  ).catch((error: unknown) => {
    console.warn(
      `Failed to register WebMCP tool ${XPROF_GET_NAVIGATION_STATE_NAME}:`,
      error,
    );
  });
}

function executeGetNavigationState(
  host: XprofNavigationHost,
): XprofNavigationStateResult {
  const snapshot = host.getSnapshot();
  const activeEntry = snapshot.availableTools.find(
    (tool) => tool.key === snapshot.activeTool,
  );
  return {
    ok: true,
    sessionId: snapshot.sessionId,
    activeTool: snapshot.activeTool,
    activeToolLabel: activeEntry?.label ?? '',
    toolsReady: snapshot.toolsReady,
    loading: snapshot.loading,
    availableTools: snapshot.toolsReady
      ? snapshot.availableTools.map(toWireToolEntry)
      : [],
  };
}

async function executeSetActiveTool(
  host: XprofNavigationHost,
  ngZone: NgZone,
  args: unknown,
  client?: WebMcpClient,
): Promise<SetActiveToolResult> {
  const snapshot = host.getSnapshot();
  if (client?.signal?.aborted) {
    return buildError('ABORTED', snapshot.activeTool);
  }
  const requestedTool = extractToolInput(args);
  if (requestedTool === undefined) {
    return buildError('INVALID_INPUT', snapshot.activeTool);
  }
  if (!snapshot.sessionId) {
    return buildError('NO_SESSION', snapshot.activeTool);
  }
  if (!snapshot.toolsReady) {
    return buildError('NOT_READY', snapshot.activeTool);
  }

  const matched = resolveTool(snapshot.availableTools, requestedTool);
  if (!matched) {
    return buildError(
      'TOOL_NOT_AVAILABLE',
      snapshot.activeTool,
      snapshot.availableTools.map(toWireToolEntry),
    );
  }
  if (matched.key === snapshot.activeTool) {
    return {
      ok: true,
      changed: false,
      previousTool: snapshot.activeTool,
      activeTool: matched.key,
      activeToolLabel: matched.label,
    };
  }

  let navigated = false;
  try {
    navigated = await ngZone.run(() => host.navigateToTool(matched.key));
  } catch {
    // Keep navigated false; the failure payload below avoids leaking errors.
  }
  if (!navigated) {
    return buildError(
      client?.signal?.aborted ? 'ABORTED' : 'NAVIGATION_FAILED',
      host.getSnapshot().activeTool,
    );
  }

  return {
    ok: true,
    changed: true,
    previousTool: snapshot.activeTool,
    activeTool: matched.key,
    activeToolLabel: matched.label,
  };
}

function buildError(
  code: XprofWebMcpNavErrorCode,
  activeTool: string,
  availableTools?: readonly XprofWebMcpToolEntry[],
): SetActiveToolError {
  if (availableTools === undefined) {
    return {
      ok: false,
      code,
      message: ERROR_MESSAGES[code],
      activeTool,
    };
  }
  return {
    ok: false,
    code,
    message: ERROR_MESSAGES[code],
    activeTool,
    availableTools,
  };
}

function extractToolInput(args: unknown): string | undefined {
  if (
    typeof args !== 'object' ||
    args === null ||
    Array.isArray(args) ||
    !('tool' in args) ||
    !Object.prototype.hasOwnProperty.call(args, 'tool')
  ) {
    return undefined;
  }
  const rawTool = args['tool'];
  if (typeof rawTool !== 'string') {
    return undefined;
  }
  const trimmed = rawTool.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function resolveTool(
  availableTools: readonly XprofNavigationTool[],
  trimmedInput: string,
): XprofNavigationTool | undefined {
  const lowerInput = trimmedInput.toLowerCase();

  // Stage 1: exact trimmed case-insensitive key match.
  const exactKeyMatch = availableTools.find(
    (tool) => tool.key.trim().toLowerCase() === lowerInput,
  );
  if (exactKeyMatch) {
    return exactKeyMatch;
  }

  // Stage 2: normalized key match (only when non-empty after stripping).
  // Matches pick the first entry in availableTools order as a defensive
  // tie-break if duplicate entries ever appear.
  const normalizedInput = normalizeToolKey(trimmedInput);
  if (normalizedInput.length > 0) {
    const normalizedKeyMatch = availableTools.find(
      (tool) => normalizeToolKey(tool.key) === normalizedInput,
    );
    if (normalizedKeyMatch) {
      return normalizedKeyMatch;
    }
  }

  // Stage 3: exact trimmed case-insensitive non-empty label match (first match
  // wins in availableTools order).
  return availableTools.find((tool) => {
    const trimmedLabel = tool.label.trim().toLowerCase();
    return trimmedLabel.length > 0 && trimmedLabel === lowerInput;
  });
}

function normalizeToolKey(value: string): string {
  return stripToolSuffix(value.trim())
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_');
}

function toWireToolEntry(tool: XprofNavigationTool): XprofWebMcpToolEntry {
  if (isRedundantLabel(tool.key, tool.label)) {
    return {key: tool.key};
  }
  return {key: tool.key, label: tool.label};
}

function isRedundantLabel(key: string, label: string): boolean {
  const normalizedLabel = label.trim().replace(/\s+/g, ' ').toLowerCase();
  if (!normalizedLabel) {
    return true;
  }
  const normalizedKey = stripToolSuffix(key)
    .replace(/_/g, ' ')
    .trim()
    .toLowerCase();
  return normalizedLabel === normalizedKey;
}
