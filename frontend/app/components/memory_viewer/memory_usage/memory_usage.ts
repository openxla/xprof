import {
  API_PREFIX,
  DATA_API,
  PLUGIN_NAME,
} from 'org_xprof/frontend/app/common/constants/constants';
import {MemoryViewerPreprocessResult} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {HeapObject} from 'org_xprof/frontend/app/common/interfaces/heap_object';
import * as utils from 'org_xprof/frontend/app/common/utils/utils';

interface MemoryUsageBytes {
  padded: number;
  unpadded: number;
}

/** Allocation and free indices for a logical buffer lifetime span. */
export interface BufferSpan {
  alloc: number;
  free: number;
}

/** Window-like location context used to resolve origin and path prefix safely. */
export interface WindowLocationContext {
  readonly location?: {readonly origin?: string; readonly pathname?: string};
  readonly parent?: {
    readonly location?: {readonly origin?: string; readonly pathname?: string};
  };
}

/**
 * Returns the parent window origin when accessible, falling back to the
 * current window origin inside cross-origin or sandboxed iframes.
 */
export function getSafeOrigin(win: WindowLocationContext = window): string {
  try {
    const parentOrigin = win.parent?.location?.origin;
    if (parentOrigin && parentOrigin !== 'null') {
      return parentOrigin;
    }
  } catch {
    // Cross-origin or sandboxed iframe blocks reading window.parent.location.
  }
  const currentOrigin = win.location?.origin;
  return currentOrigin && currentOrigin !== 'null' ? currentOrigin : '';
}

/** Derives any reverse-proxy path prefix preceding the plugin path. */
export function getPathPrefix(win: WindowLocationContext = window): string {
  const pluginPath = API_PREFIX + PLUGIN_NAME;
  const currentPathname = win.location?.pathname ?? '';
  if (currentPathname.includes(pluginPath)) {
    return currentPathname.split(pluginPath)[0];
  }
  try {
    const parentPathname = win.parent?.location?.pathname ?? '';
    if (parentPathname.includes(pluginPath)) {
      return parentPathname.split(pluginPath)[0];
    }
  } catch {
    // Cross-origin or sandboxed iframe blocks reading window.parent.location.
  }
  return '';
}

/**
 * Provides calculation of memory usage from xla buffer assignment.
 * @final
 */
export class MemoryUsage {
  private nColor: number;

  totalBufferAllocationBytes: number;
  peakHeapSizeBytes: number;
  paddingOverhead: number;
  hloTempSizeWithoutFragmentationBytes: number;
  hloTempSizeWithFragmentationBytes: number;
  hloTempFragmentation: number;
  totalArgumentSizeBytes: number;
  maxScopedVmemAllocationBytes: number;
  maxScopedVmemInstructionName: string;
  peakLogicalBuffers: number[];
  peakHeapSizePosition: number;
  indefiniteMemoryUsageBytes: MemoryUsageBytes;
  heapSizes: number[];
  unpaddedHeapSizes: number[];
  hloInstructionNames: string[];
  maxHeap: HeapObject[];
  maxHeapBySize: HeapObject[];
  maxHeapByPaddingSize: HeapObject[];
  bySizeToMaxHeap: number[];
  maxHeapToBySize: number[];
  byPaddingSizeToMaxHeap: number[];
  maxHeapToByPaddingSize: number[];
  logicalBufferSpans: {[key: number]: number[]};

  smallBufferSize: number;

  diagnostics: {errors: string[], warnings: string[], info: string[]};
  // module name string in format of `<hlo_module_name>(<program_id>)`, should
  // be consistent with the hlo proto file assets name.
  moduleName: string;
  timelineUrl: string;

  // Only one of hloProto or preprocess is valid to construct MemoryUsage.
  constructor(
      preprocess: MemoryViewerPreprocessResult|null, memorySpaceColor: number,
      currentRun: string|null, currentHost: string|null,
      currentModule: string|null, sessionPath?: string, runPath?: string) {
    this.nColor = 0;

    this.totalBufferAllocationBytes = 0;
    this.peakHeapSizeBytes = 0;
    this.paddingOverhead = 0;
    this.hloTempSizeWithoutFragmentationBytes = 0;
    this.hloTempSizeWithFragmentationBytes = 0;
    this.hloTempFragmentation = 0;
    this.totalArgumentSizeBytes = 0;
    this.maxScopedVmemAllocationBytes = 0;
    this.maxScopedVmemInstructionName = '';
    this.peakLogicalBuffers = [];
    this.peakHeapSizePosition = 0;
    this.indefiniteMemoryUsageBytes = {padded: 0, unpadded: 0};
    this.heapSizes = [];
    this.unpaddedHeapSizes = [];
    this.hloInstructionNames = [];
    this.maxHeap = [];
    this.maxHeapBySize = [];
    this.maxHeapByPaddingSize = [];
    this.bySizeToMaxHeap = [];
    this.maxHeapToBySize = [];
    this.byPaddingSizeToMaxHeap = [];
    this.maxHeapToByPaddingSize = [];
    this.logicalBufferSpans = {};
    this.smallBufferSize = 16 * 1024;
    this.diagnostics = {errors: [], warnings: [], info: []};
    this.moduleName = currentModule || '';
    this.timelineUrl = '';

    // Both input sources (HLOProto and preprocessed data) are invalid.
    if (!preprocess) {
      this.diagnostics.errors.push(
          'We failed to fetch a valid input. The input is empty or too large.');
      return;
    }

    if (preprocess) {
      // Initialize memory viewer from preprocessed data.
      this.initMemoryUsageFromPrecomputed(
          preprocess, memorySpaceColor, currentRun, currentHost, currentModule,
          sessionPath, runPath);
    }
  }

  /** Returns the allocation and free indices for a logical buffer ID. */
  getLogicalBufferSpan(index?: number): BufferSpan {
    if (index == null) {
      return {alloc: 0, free: 0};
    }
    const lastStep = Math.max(this.heapSizes.length - 1, 0);
    const span = this.logicalBufferSpans[index];
    if (!span) {
      return {alloc: 0, free: lastStep};
    }
    return {
      alloc: span[0],
      free: span[1] < 0 ? lastStep : span[1],
    };
  }

  /**
   * Initializes memory usage from precomputed results.
   */
  private initMemoryUsageFromPrecomputed(
      preprocess: MemoryViewerPreprocessResult, memorySpaceColor: number,
      currentRun: string|null, currentHost: string|null,
      currentModule: string|null, sessionPath?: string, runPath?: string) {
    // Copy the fields from preprocessed result.
    this.timelineUrl = preprocess.allocationTimeline || '';
    if (!this.timelineUrl.startsWith('/memory_viewer.json')) {
      // redirecting memory allocation timeline to this url on TensorBoard

      const params = new URLSearchParams();
      params.set('run', currentRun || '');
      params.set('tag', 'memory_viewer');
      params.set('module_name', currentModule || '');
      params.set('memory_space', String(memorySpaceColor));
      params.set('view_memory_allocation_timeline', 'true');

      if (currentHost) {
        params.set('host', currentHost);
      }
      if (sessionPath) {
        params.set('session_path', sessionPath);
      }
      if (runPath) {
        params.set('run_path', runPath);
      }

      this.timelineUrl = `${getSafeOrigin()}${getPathPrefix()}${DATA_API}?${params.toString()}`;
    }
    this.totalBufferAllocationBytes =
        (preprocess.totalBufferAllocationMib || 0) * 1024 * 1024;
    this.peakHeapSizeBytes = (preprocess.peakHeapMib || 0) * 1024 * 1024;
    this.paddingOverhead = this.peakHeapSizeBytes -
        (preprocess.peakUnpaddedHeapMib || 0) * 1024 * 1024;
    this.totalArgumentSizeBytes =
        (preprocess.entryComputationParametersMib || 0) * 1024 * 1024;
    this.hloTempSizeWithoutFragmentationBytes = this.peakHeapSizeBytes -
        (preprocess.indefiniteBufferAllocationMib || 0) * 1024 * 1024;
    this.hloTempSizeWithFragmentationBytes = this.totalBufferAllocationBytes -
        (preprocess.indefiniteBufferAllocationMib || 0) * 1024 * 1024;
    const fragmentationSizeBytes =
        this.totalBufferAllocationBytes - this.peakHeapSizeBytes;
    if (this.hloTempSizeWithFragmentationBytes) {
      this.hloTempFragmentation =
          fragmentationSizeBytes / this.hloTempSizeWithFragmentationBytes;
    }
    this.maxScopedVmemAllocationBytes =
        (preprocess.maxScopedVmemAllocationMib || 0) * 1024 * 1024;
    this.maxScopedVmemInstructionName =
        preprocess.maxScopedVmemInstructionName || '';

    this.peakHeapSizePosition = (preprocess.peakHeapSizePosition || 0);
    this.heapSizes = preprocess.heapSizes || [];
    this.unpaddedHeapSizes = preprocess.unpaddedHeapSizes || [];
    this.hloInstructionNames = preprocess.hloInstructionNames || [];
    if (preprocess.logicalBufferSpans) {
      for (const [key, value] of Object.entries(
               preprocess.logicalBufferSpans)) {
        this.logicalBufferSpans[utils.toNumber(key)] =
            [value.start || 0, value.limit || 0];
      }
    }
    const maxHeapObjects = preprocess.maxHeap || [];
    const usedColors = new Set<number>();
    for (const heapObject of maxHeapObjects) {
      const numbered = heapObject.numbered;
      if (typeof numbered === 'number' && Number.isInteger(numbered) &&
          numbered >= 0) {
        usedColors.add(numbered);
      }
    }
    for (const heapObject of maxHeapObjects) {
      // Prefer the backend-assigned color index when it is a valid
      // non-negative integer; otherwise allocate the next unused index that
      // does not collide with any numbered object.
      const numbered = heapObject.numbered;
      let color: number;
      if (typeof numbered === 'number' && Number.isInteger(numbered) &&
          numbered >= 0) {
        color = numbered;
      } else {
        while (usedColors.has(this.nColor)) {
          this.nColor++;
        }
        color = this.nColor;
        usedColors.add(color);
      }
      this.maxHeap.push({
        instructionName: heapObject.instructionName,
        shape: heapObject.shapeString,
        tfOpName: heapObject.tfOpName,
        sizeMiB: heapObject.logicalBufferSizeMib,
        unpaddedSizeMiB: heapObject.unpaddedShapeMib,
        color,
        groupName: heapObject.groupName,
        opcode: heapObject.opCode,
        logicalBufferId: heapObject.logicalBufferId ?? 0,
        sourceInfo: heapObject.sourceInfo,
      });
    }
    this.createMaxHeapIndex();
  }

  /**
   * Create index for this.maxHeap so it can be selected by size, unpadded size
   * and etc.
   */
  private createMaxHeapIndex() {
    const indexedMaxHeap = this.maxHeap.map((e, i) => {
      return {ind: i, val: e};
    });
    // Sort max heap objects by size and create index.
    indexedMaxHeap.sort((a, b) => {
      const sizeA = a && a.val && a.val.sizeMiB ? a.val.sizeMiB : 0;
      const sizeB = b && b.val && b.val.sizeMiB ? b.val.sizeMiB : 0;
      return sizeB - sizeA;
    });
    this.maxHeapBySize = indexedMaxHeap.map(e => e.val);
    this.bySizeToMaxHeap = indexedMaxHeap.map(e => e.ind);
    this.maxHeapToBySize.length = this.maxHeap.length;
    for (let i = 0; i < this.bySizeToMaxHeap.length; i++) {
      this.maxHeapToBySize[this.bySizeToMaxHeap[i]] = i;
    }
    // Sort max heap objects by padding size and create index.
    indexedMaxHeap.sort((a, b) => {
      const paddingA = a && a.val && a.val.sizeMiB && a.val.unpaddedSizeMiB ?
          a.val.sizeMiB - a.val.unpaddedSizeMiB :
          0;
      const paddingB = b && b.val && b.val.sizeMiB && b.val.unpaddedSizeMiB ?
          b.val.sizeMiB - b.val.unpaddedSizeMiB :
          0;
      return paddingB - paddingA;
    });
    this.maxHeapByPaddingSize = indexedMaxHeap.map(e => e.val);
    this.byPaddingSizeToMaxHeap = indexedMaxHeap.map(e => e.ind);
    this.maxHeapToByPaddingSize.length = this.maxHeap.length;
    for (let i = 0; i < this.byPaddingSizeToMaxHeap.length; i++) {
      this.maxHeapToByPaddingSize[this.byPaddingSizeToMaxHeap[i]] = i;
    }
  }
}
