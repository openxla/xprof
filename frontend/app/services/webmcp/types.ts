/**
 * JSON Schema object passed to the browser WebMCP API (`registerTool`).
 *
 * Defined as a plain-JSON external contract (rather than a generated protocol
 * buffer) and declared with `declare` so property-renaming compilers preserve
 * schema keys read by the browser and agents.
 */
export declare interface WebMcpJsonSchema {
  readonly type?: string;
  readonly properties?: Readonly<Record<string, WebMcpJsonSchema>>;
  readonly items?: WebMcpJsonSchema;
  readonly required?: readonly string[];
  readonly enum?: ReadonlyArray<string | number | boolean>;
  readonly additionalProperties?: boolean;
  readonly description?: string;
}

/**
 * Declaration for `outputSchema` on WebMCP tool descriptors.
 *
 * Declared with `declare` so property-renaming compilers preserve the
 * `outputSchema` key alongside `WebMcpToolDescriptor` metadata read by the
 * browser and agents.
 */
export declare interface WebMcpToolWithOutputSchema {
  readonly outputSchema?: WebMcpJsonSchema;
}

/**
 * Compact tool entry returned in WebMCP navigation payloads.
 *
 * `label` is omitted when empty or case-insensitively equal to the tool key
 * with any trailing streaming suffix stripped and underscores replaced by
 * spaces. Declared with `declare` because it crosses the plain-JSON WebMCP
 * browser boundary rather than a generated protocol buffer.
 */
export declare interface XprofWebMcpToolEntry {
  readonly key: string;
  readonly label?: string;
}

/** Stable error codes returned by `xprof_set_active_tool`. */
export type XprofWebMcpNavErrorCode =
  | 'INVALID_INPUT'
  | 'NO_SESSION'
  | 'NOT_READY'
  | 'TOOL_NOT_AVAILABLE'
  | 'NAVIGATION_FAILED'
  | 'ABORTED';

/**
 * Successful plain-JSON payload returned by `xprof_set_active_tool`.
 *
 * Declared with `declare` because the browser WebMCP API returns it as plain
 * JSON rather than a generated protocol buffer, preserving property names.
 */
export declare interface SetActiveToolSuccess {
  readonly ok: true;
  readonly changed: boolean;
  readonly previousTool: string;
  readonly activeTool: string;
  readonly activeToolLabel: string;
}

/**
 * Error plain-JSON payload returned by `xprof_set_active_tool`.
 *
 * `availableTools` is populated only when `code` is `'TOOL_NOT_AVAILABLE'`.
 * Declared with `declare` because the browser WebMCP API returns it as plain
 * JSON rather than a generated protocol buffer, preserving property names.
 */
export declare interface SetActiveToolError {
  readonly ok: false;
  readonly code: XprofWebMcpNavErrorCode;
  readonly message: string;
  readonly activeTool: string;
  readonly availableTools?: readonly XprofWebMcpToolEntry[];
}

/** Result payload returned by `xprof_set_active_tool`. */
export type SetActiveToolResult = SetActiveToolSuccess | SetActiveToolError;

/**
 * Plain-JSON navigation state payload returned by `xprof_get_navigation_state`.
 *
 * Declared with `declare` because the browser WebMCP API returns it as plain
 * JSON rather than a generated protocol buffer, preserving property names.
 */
export declare interface XprofNavigationStateResult {
  readonly ok: true;
  readonly sessionId: string;
  readonly activeTool: string;
  readonly activeToolLabel: string;
  readonly toolsReady: boolean;
  readonly loading: boolean;
  readonly availableTools: readonly XprofWebMcpToolEntry[];
}

/** Internal tool descriptor exposed by a navigation host. */
export interface XprofNavigationTool {
  readonly key: string;
  readonly label: string;
}

/** Internal snapshot of the active XProf navigation state. */
export interface XprofNavigationSnapshot {
  readonly sessionId: string;
  readonly activeTool: string;
  /**
   * Whether the page is ready to switch tools (the tool list is loaded and,
   * where applicable, initial navigation has settled).
   */
  readonly toolsReady: boolean;
  /**
   * Whether the active tool page is currently loading data. Informational only;
   * does not block switching tools.
   */
  readonly loading: boolean;
  readonly availableTools: readonly XprofNavigationTool[];
}

/** Host adapter supplying navigation state and routing for WebMCP tools. */
export interface XprofNavigationHost {
  /** Returns the current navigation snapshot. */
  getSnapshot(): XprofNavigationSnapshot;
  /** Navigates to an allow-listed tool key and resolves whether it succeeded. */
  navigateToTool(toolKey: string): Promise<boolean>;
}
