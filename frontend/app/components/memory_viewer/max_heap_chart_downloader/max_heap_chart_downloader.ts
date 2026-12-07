import {Component, Input, ChangeDetectionStrategy} from '@angular/core';
import {type MemoryViewerPreprocessResult} from 'org_xprof/frontend/app/common/interfaces/data_table';
import {HeapObject} from 'org_xprof/frontend/app/common/interfaces/heap_object';
import {MemoryUsage} from 'org_xprof/frontend/app/components/memory_viewer/memory_usage/memory_usage';

/** A component to download hlo module in proto, text or json formats. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,standalone: false,
  selector: 'max-heap-chart-downloader',
  templateUrl: './max_heap_chart_downloader.ng.html',
  styleUrls: ['./max_heap_chart_downloader.scss'],
  providers: [],
})
export class MaxHeapChartDownloader {
  /** Preprocessed result for memory viewer */
  @Input()
  memoryViewerPreprocessResult: MemoryViewerPreprocessResult | null = null;

  /** XLA memory space color */
  @Input() memorySpaceColor = '0';

  /** Heap objects to download. */
  heapObjects: HeapObject[] = [];

  sessionId = '';

  async downloadMaxHeapChart() {
    const usage = new MemoryUsage(
        this.memoryViewerPreprocessResult,
        Number(this.memorySpaceColor),
        null,
        null,
        null,
    );
    if (usage.diagnostics.errors.length > 0) {
      console.error(usage.diagnostics.errors[0]);
      return;
    }

    this.heapObjects = usage.maxHeap || [];

    const moduleName = this.memoryViewerPreprocessResult?.moduleName || '';
    const fileName = moduleName + '.csv';
    const data: string[][] = [];
    data.push([
      'InstructionName',
      'UnpaddedSizeMiB',
      'SizeMiB',
      'AllocAt',
      'FreeAt',
      'TfOpName',
      'OpCode',
      'Shape',
      'AllocationType',
    ]);
    for (const heapObject of this.heapObjects) {
      const span = usage.getLogicalBufferSpan(heapObject.logicalBufferId);
      data.push([
        heapObject.instructionName || 'UNKNOWN',
        heapObject.unpaddedSizeMiB
          ? heapObject.unpaddedSizeMiB.toString()
          : 'UNKNOWN',
        heapObject.sizeMiB ? heapObject.sizeMiB.toString() : 'UNKNOWN',
        span.alloc.toString(),
        span.free.toString(),
        heapObject.tfOpName || 'UNKNOWN',
        heapObject.opcode || 'UNKNOWN',
        heapObject.shape || 'UNKNOWN',
        heapObject.groupName || 'UNKNOWN',
      ]);
    }
  }
}
