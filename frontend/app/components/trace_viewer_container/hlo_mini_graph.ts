/**
 * Pure layout model and SVG geometry builder for the one-hop HLO mini graph
 * shown in the Trace Viewer v2 event details panel.
 */

/** Structured metadata for an HLO node returned by the `adj_nodes` endpoint. */
export declare interface AdjacentNodeInfo {
  name: string;
  opcode: string;
  shape: string;
}

/** Response payload for `graph_viewer.json?type=adj_nodes`. */
export declare interface AdjacentNodesResponse {
  operand_names: string[];
  consumer_names: string[];
  center_node?: AdjacentNodeInfo;
  operands?: AdjacentNodeInfo[];
  consumers?: AdjacentNodeInfo[];
}

/**
 * Keeps references to recent lookups, not a second copy of each neighbor list.
 * B's response for A -> B -> C proves one consumer of A and one operand of C.
 * Neither observation is a complete lookup for that neighbor.
 */
export class HloNeighborPreviews {
  private readonly recent = new Map<string, AdjacentNodesResponse>();
  private module = '';

  clear(): void {
    this.recent.clear();
  }

  remember(module: string, name: string, nodes: AdjacentNodesResponse): void {
    if (module !== this.module) {
      this.clear();
      this.module = module;
    }
    const center = stripLeadingPercent(name);
    this.recent.delete(center);
    // Match the timeline's limit of eight arrows per side.
    if (this.recent.size === 8) {
      const oldest = this.recent.keys().next();
      if (!oldest.done) this.recent.delete(oldest.value);
    }
    this.recent.set(center, nodes);
  }

  /** Reverses only known edges in the current module on a full-cache miss. */
  get(module: string, name: string): AdjacentNodesResponse | undefined {
    if (module !== this.module || !this.recent.size) return undefined;
    const target = stripLeadingPercent(name);
    const operands: AdjacentNodeInfo[] = [];
    const consumers: AdjacentNodeInfo[] = [];
    const preview: AdjacentNodesResponse = {
      operand_names: [],
      consumer_names: [],
      operands,
      consumers,
    };
    for (const [center, nodes] of this.recent) {
      const isOperand = nodes.consumer_names.includes(target);
      const isConsumer = nodes.operand_names.includes(target);
      if (!isOperand && !isConsumer) continue;
      const neighbors = isOperand ? nodes.consumers : nodes.operands;
      if (!preview.center_node && Array.isArray(neighbors)) {
        preview.center_node = neighbors.find((node) => node?.name === target);
      }
      if (isOperand) {
        preview.operand_names.push(center);
        if (nodes.center_node) operands.push(nodes.center_node);
      } else {
        preview.consumer_names.push(center);
        if (nodes.center_node) consumers.push(nodes.center_node);
      }
    }
    return preview.operand_names.length || preview.consumer_names.length
      ? preview
      : undefined;
  }
}

/** Validated and normalized `adj_nodes` metadata for the one-hop mini graph. */
export interface ValidatedMiniGraphAdjacentNodes {
  centerNode: AdjacentNodeInfo;
  operands: AdjacentNodeInfo[];
  consumers: AdjacentNodeInfo[];
}

/** Role of a node in the one-hop HLO mini graph. */
export type HloMiniGraphNodeRole =
  | 'operand'
  | 'selected'
  | 'consumer'
  | 'overflow';

/** A positioned node in the one-hop HLO mini graph. */
export interface HloMiniGraphNode {
  /** Canonical HLO op name without leading '%'. */
  name: string;
  /** Display label with leading '%', truncated to fit the node box. */
  displayName: string;
  /** Secondary line shown under the op name (shape or opcode). */
  subtitle: string;
  /** Truncated subtitle that fits the node box. */
  displaySubtitle: string;
  /** Full tooltip text shown on hover. */
  tooltip: string;
  /** Role determining column position and color styling. */
  role: HloMiniGraphNodeRole;
  /** Column this overflow node belongs to, set only when `role === 'overflow'`. */
  overflowSide?: 'operand' | 'consumer';
  /** Number of hidden neighbors represented by an overflow node. */
  hiddenCount?: number;
  /** Whether a matching event exists on the loaded timeline. */
  clickable: boolean;
  /** Left X coordinate in SVG viewBox units. */
  x: number;
  /** Top Y coordinate in SVG viewBox units. */
  y: number;
  /** Width of the node box in SVG viewBox units. */
  width: number;
  /** Height of the node box in SVG viewBox units. */
  height: number;
}

/** A directed edge connecting two nodes in the one-hop HLO mini graph. */
export interface HloMiniGraphEdge {
  id: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  role: 'operand' | 'consumer';
  clickable: boolean;
}

/** Complete layout model for the one-hop HLO mini graph viewer. */
export interface HloMiniGraph {
  width: number;
  height: number;
  nodes: HloMiniGraphNode[];
  edges: HloMiniGraphEdge[];
  /** Number of operand entries omitted by `maxOperands`. */
  hiddenOperandCount: number;
  /** Number of consumer entries omitted by `maxConsumers`. */
  hiddenConsumerCount: number;
}

/** Input parameters for building the one-hop HLO mini graph. */
export interface HloMiniGraphInput {
  adjacentNodes: ValidatedMiniGraphAdjacentNodes;
  selectedClickable?: boolean;
  clickableOperandNames?: ReadonlySet<string>;
  clickableConsumerNames?: ReadonlySet<string>;
  /**
   * Maximum number of operand nodes to build before appending an overflow node.
   * When provided, values are floored and clamped to
   * `[0, EXPANDED_MINI_GRAPH_MAX_NEIGHBORS]` (`NaN` clamps to `0`); omitting
   * this field leaves the operand column uncapped.
   */
  maxOperands?: number;
  /**
   * Maximum number of consumer nodes to build before appending an overflow node.
   * When provided, values are floored and clamped to
   * `[0, EXPANDED_MINI_GRAPH_MAX_NEIGHBORS]` (`NaN` clamps to `0`); omitting
   * this field leaves the consumer column uncapped.
   */
  maxConsumers?: number;
}

/** Default visible neighbor cap per column before progressive disclosure. */
export const DEFAULT_MINI_GRAPH_MAX_NEIGHBORS = 6;
/**
 * Maximum explicit neighbor limit per column when `maxOperands`/`maxConsumers`
 * is specified, keeping expanded SVG columns bounded.
 */
export const EXPANDED_MINI_GRAPH_MAX_NEIGHBORS = 200;

const MAX_OVERFLOW_TOOLTIP_NAMES = 20;

const MINI_GRAPH_NODE_WIDTH = 168;
const MINI_GRAPH_NODE_HEIGHT = 38;
const MINI_GRAPH_COL_GAP = 10;
const MINI_GRAPH_ROW_GAP = 8;
const MINI_GRAPH_PAD_X = 2;
const MINI_GRAPH_PAD_Y = 4;
const MAX_NODE_TITLE_CHARS = 24;
const MAX_NODE_SUBTITLE_CHARS = 27;

function stripLeadingPercent(name: string): string {
  const trimmed = name.trim();
  return trimmed.startsWith('%') ? trimmed.slice(1).trim() : trimmed;
}

/**
 * Parses and normalizes a raw `AdjacentNodeInfo` entry, returning `undefined`
 * if `name` or `opcode` is missing/empty or `shape` is not a string.
 */
export function parseAdjacentNodeInfo(
  value: unknown,
): AdjacentNodeInfo | undefined {
  if (typeof value !== 'object' || value === null) {
    return undefined;
  }
  const record = value as Record<string, unknown>;
  if (
    typeof record['name'] !== 'string' ||
    typeof record['opcode'] !== 'string' ||
    typeof record['shape'] !== 'string'
  ) {
    return undefined;
  }
  const name = stripLeadingPercent(record['name']);
  const opcode = record['opcode'].trim();
  if (!name || !opcode) {
    return undefined;
  }
  return {
    name,
    opcode,
    shape: record['shape'].trim(),
  };
}

function parseAdjacentNodeList(
  values: unknown,
): AdjacentNodeInfo[] | undefined {
  if (!Array.isArray(values)) {
    return undefined;
  }
  const result: AdjacentNodeInfo[] = [];
  const seen = new Set<string>();
  for (const item of values) {
    const parsed = parseAdjacentNodeInfo(item);
    if (!parsed) {
      return undefined;
    }
    if (seen.has(parsed.name)) {
      continue;
    }
    seen.add(parsed.name);
    result.push(parsed);
  }
  return result;
}

/**
 * Validates, normalizes, and deduplicates a raw `adj_nodes` response into
 * `ValidatedMiniGraphAdjacentNodes`, returning `undefined` if `center_node`,
 * `operands`, or `consumers` is missing or malformed.
 */
export function parseMiniGraphAdjacentNodes(
  data: unknown,
): ValidatedMiniGraphAdjacentNodes | undefined {
  if (typeof data !== 'object' || data === null) {
    return undefined;
  }
  const record = data as Record<string, unknown>;
  const centerNode = parseAdjacentNodeInfo(record['center_node']);
  if (!centerNode) {
    return undefined;
  }
  const operands = parseAdjacentNodeList(record['operands']);
  if (!operands) {
    return undefined;
  }
  const consumers = parseAdjacentNodeList(record['consumers']);
  if (!consumers) {
    return undefined;
  }
  return {centerNode, operands, consumers};
}

function formatNodeDisplayName(name: string): string {
  const withPercent = `%${name}`;
  if (withPercent.length <= MAX_NODE_TITLE_CHARS) {
    return withPercent;
  }
  return `${withPercent.slice(0, MAX_NODE_TITLE_CHARS - 1)}…`;
}

function formatNodeSubtitle(subtitle: string): string {
  const clean = subtitle.replace(/\s+/g, ' ').trim();
  if (clean.length <= MAX_NODE_SUBTITLE_CHARS) {
    return clean;
  }
  return `${clean.slice(0, MAX_NODE_SUBTITLE_CHARS - 1)}…`;
}

function createMiniGraphNode(
  entry: AdjacentNodeInfo,
  role: HloMiniGraphNodeRole,
  clickable: boolean,
  x: number,
  y: number,
): HloMiniGraphNode {
  const subtitle = entry.shape || entry.opcode;
  const tooltipDetail = entry.shape
    ? `${entry.opcode}, ${entry.shape}`
    : entry.opcode;
  const action = clickable
    ? `Click to focus on ${role} event`
    : 'No matching event in loaded timeline';
  const tooltip = `%${entry.name} (${tooltipDetail}) — ${action}`;
  return {
    name: entry.name,
    displayName: formatNodeDisplayName(entry.name),
    subtitle,
    displaySubtitle: formatNodeSubtitle(subtitle),
    tooltip,
    role,
    clickable,
    x,
    y,
    width: MINI_GRAPH_NODE_WIDTH,
    height: MINI_GRAPH_NODE_HEIGHT,
  };
}

function createOverflowNode(
  side: 'operand' | 'consumer',
  hiddenEntries: readonly AdjacentNodeInfo[],
  shownCount: number,
  clickable: boolean,
  x: number,
  y: number,
): HloMiniGraphNode {
  const count = hiddenEntries.length;
  const label = `+${count} more`;
  const previewNames = hiddenEntries
    .slice(0, MAX_OVERFLOW_TOOLTIP_NAMES)
    .map((entry) => `%${entry.name}`)
    .join(', ');
  const moreSuffix =
    count > MAX_OVERFLOW_TOOLTIP_NAMES
      ? `, and ${count - MAX_OVERFLOW_TOOLTIP_NAMES} more`
      : '';
  const sideLabel = side === 'operand' ? 'operands' : 'consumers';
  const action = clickable
    ? `Click to show more ${sideLabel}`
    : `Display cap reached (${shownCount} ${sideLabel} shown)`;
  const subtitle = clickable ? `Show more ${sideLabel}` : 'Display cap reached';
  return {
    name: `overflow:${side}`,
    displayName: label,
    subtitle,
    displaySubtitle: subtitle,
    tooltip: `${count} more ${sideLabel}: ${previewNames}${moreSuffix} — ${action}`,
    role: 'overflow',
    overflowSide: side,
    hiddenCount: count,
    clickable,
    x,
    y,
    width: MINI_GRAPH_NODE_WIDTH,
    height: MINI_GRAPH_NODE_HEIGHT,
  };
}

interface SplitNeighbors {
  readonly visible: readonly AdjacentNodeInfo[];
  readonly hidden: readonly AdjacentNodeInfo[];
  readonly limit: number;
  readonly rowCount: number;
}

function splitAtLimit(
  entries: readonly AdjacentNodeInfo[],
  max: number | undefined,
): SplitNeighbors {
  let limit: number;
  if (max === undefined) {
    limit = entries.length;
  } else if (Number.isNaN(max)) {
    limit = 0;
  } else {
    limit = Math.min(
      Math.max(0, Math.floor(max)),
      EXPANDED_MINI_GRAPH_MAX_NEIGHBORS,
    );
  }
  const visible = entries.slice(0, limit);
  const hidden = entries.slice(limit);
  return {
    visible,
    hidden,
    limit,
    rowCount: visible.length + (hidden.length > 0 ? 1 : 0),
  };
}

function buildNeighborColumn(
  split: SplitNeighbors,
  role: 'operand' | 'consumer',
  clickableSet: ReadonlySet<string> | undefined,
  x: number,
  startY: number,
): {readonly opNodes: HloMiniGraphNode[]; readonly allNodes: HloMiniGraphNode[]} {
  const rowStride = MINI_GRAPH_NODE_HEIGHT + MINI_GRAPH_ROW_GAP;
  const opNodes: HloMiniGraphNode[] = [];
  const allNodes: HloMiniGraphNode[] = [];
  for (let i = 0; i < split.visible.length; i++) {
    const entry = split.visible[i];
    const clickable = clickableSet ? clickableSet.has(entry.name) : true;
    const node = createMiniGraphNode(
      entry,
      role,
      clickable,
      x,
      startY + i * rowStride,
    );
    opNodes.push(node);
    allNodes.push(node);
  }
  if (split.hidden.length > 0) {
    allNodes.push(
      createOverflowNode(
        role,
        split.hidden,
        split.visible.length,
        split.limit < EXPANDED_MINI_GRAPH_MAX_NEIGHBORS,
        x,
        startY + split.visible.length * rowStride,
      ),
    );
  }
  return {opNodes, allNodes};
}

/**
 * Builds the 3-column (operands -> selected op -> consumers) SVG layout for
 * the one-hop HLO mini graph from validated `adjacentNodes` metadata.
 */
export function buildHloMiniGraph(input: HloMiniGraphInput): HloMiniGraph {
  const {
    centerNode: centerEntry,
    operands: allOperands,
    consumers: allConsumers,
  } = input.adjacentNodes;

  const operandSplit = splitAtLimit(allOperands, input.maxOperands);
  const consumerSplit = splitAtLimit(allConsumers, input.maxConsumers);

  const maxRows = Math.max(1, operandSplit.rowCount, consumerSplit.rowCount);
  const contentHeight =
    maxRows * MINI_GRAPH_NODE_HEIGHT + (maxRows - 1) * MINI_GRAPH_ROW_GAP;
  const height = contentHeight + 2 * MINI_GRAPH_PAD_Y;

  const col0X = MINI_GRAPH_PAD_X;
  const col1X = MINI_GRAPH_PAD_X + MINI_GRAPH_NODE_WIDTH + MINI_GRAPH_COL_GAP;
  const col2X =
    MINI_GRAPH_PAD_X + 2 * (MINI_GRAPH_NODE_WIDTH + MINI_GRAPH_COL_GAP);
  const width = col2X + MINI_GRAPH_NODE_WIDTH + MINI_GRAPH_PAD_X;

  const columnStartY = (count: number): number => {
    const colHeight =
      count * MINI_GRAPH_NODE_HEIGHT +
      Math.max(0, count - 1) * MINI_GRAPH_ROW_GAP;
    return MINI_GRAPH_PAD_Y + (contentHeight - colHeight) / 2;
  };

  const clickableOperands = input.clickableOperandNames
    ? new Set(
        Array.from(input.clickableOperandNames, stripLeadingPercent).filter(
          (name) => name.length > 0,
        ),
      )
    : undefined;
  const clickableConsumers = input.clickableConsumerNames
    ? new Set(
        Array.from(input.clickableConsumerNames, stripLeadingPercent).filter(
          (name) => name.length > 0,
        ),
      )
    : undefined;
  const selectedClickable = input.selectedClickable ?? true;

  const operandCol = buildNeighborColumn(
    operandSplit,
    'operand',
    clickableOperands,
    col0X,
    columnStartY(operandSplit.rowCount),
  );
  const selectedNode = createMiniGraphNode(
    centerEntry,
    'selected',
    selectedClickable,
    col1X,
    columnStartY(1),
  );
  const consumerCol = buildNeighborColumn(
    consumerSplit,
    'consumer',
    clickableConsumers,
    col2X,
    columnStartY(consumerSplit.rowCount),
  );
  const nodes: HloMiniGraphNode[] = [
    ...operandCol.allNodes,
    selectedNode,
    ...consumerCol.allNodes,
  ];

  const edges: HloMiniGraphEdge[] = [];
  for (const opNode of operandCol.opNodes) {
    edges.push({
      id: `op:${opNode.name}->${selectedNode.name}`,
      x1: opNode.x + opNode.width,
      y1: opNode.y + opNode.height / 2,
      x2: selectedNode.x,
      y2: selectedNode.y + selectedNode.height / 2,
      role: 'operand',
      clickable: opNode.clickable && selectedNode.clickable,
    });
  }
  for (const consNode of consumerCol.opNodes) {
    edges.push({
      id: `cons:${selectedNode.name}->${consNode.name}`,
      x1: selectedNode.x + selectedNode.width,
      y1: selectedNode.y + selectedNode.height / 2,
      x2: consNode.x,
      y2: consNode.y + consNode.height / 2,
      role: 'consumer',
      clickable: consNode.clickable && selectedNode.clickable,
    });
  }

  return {
    width,
    height,
    nodes,
    edges,
    hiddenOperandCount: operandSplit.hidden.length,
    hiddenConsumerCount: consumerSplit.hidden.length,
  };
}
