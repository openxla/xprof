/**
 * @license
 * Copyright 2027 The OpenXLA Authors.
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

import {Component, computed, DestroyRef, inject, signal} from '@angular/core';
import {MatButtonModule} from '@angular/material/button';
import {
  MAT_DIALOG_DATA,
  MatDialogModule,
  MatDialogRef,
} from '@angular/material/dialog';
import {MatIconModule} from '@angular/material/icon';

import {type TraceMetadataSnapshot} from './trace_metadata_snapshot';

type CopyStatus = 'idle' | 'copied' | 'failed';
const COPY_FEEDBACK_DURATION_MS = 2000;

/**
 * Dialog displaying structured Trace Metadata and a collapsible formatted JSON
 * preview for Trace Viewer v2.
 */
@Component({
  standalone: true,
  selector: 'trace-metadata-dialog',
  templateUrl: './trace_metadata_dialog.ng.html',
  styleUrls: ['./trace_metadata_dialog.scss'],
  imports: [MatButtonModule, MatDialogModule, MatIconModule],
})
export class TraceMetadataDialog {
  private readonly dialogRef = inject(MatDialogRef<TraceMetadataDialog>);
  private readonly destroyRef = inject(DestroyRef);
  readonly data = inject<TraceMetadataSnapshot>(MAT_DIALOG_DATA);

  readonly rawJsonExpanded = signal(false);
  readonly copyStatus = signal<CopyStatus>('idle');
  readonly rawJson = computed(() =>
    JSON.stringify(this.data.rawMetadata, null, 2),
  );

  private copyResetTimerId: ReturnType<typeof setTimeout> | null = null;
  private isDestroyed = false;

  readonly canCopy =
    typeof navigator !== 'undefined' &&
    typeof navigator.clipboard?.writeText === 'function';

  constructor() {
    this.destroyRef.onDestroy(() => {
      this.isDestroyed = true;
      if (this.copyResetTimerId !== null) {
        clearTimeout(this.copyResetTimerId);
        this.copyResetTimerId = null;
      }
    });
  }

  toggleRawJson(): void {
    this.rawJsonExpanded.update((expanded) => !expanded);
  }

  async copyJson(): Promise<void> {
    const clipboard =
      typeof navigator !== 'undefined' ? navigator.clipboard : undefined;
    if (!clipboard?.writeText) {
      this.setCopyStatus('failed');
      return;
    }
    try {
      await clipboard.writeText(this.rawJson());
      if (this.isDestroyed) return;
      this.setCopyStatus('copied');
    } catch {
      if (this.isDestroyed) return;
      this.setCopyStatus('failed');
    }
  }

  close(): void {
    this.dialogRef.close();
  }

  private setCopyStatus(status: CopyStatus): void {
    this.copyStatus.set(status);
    if (this.copyResetTimerId !== null) {
      clearTimeout(this.copyResetTimerId);
    }
    this.copyResetTimerId = setTimeout(() => {
      this.copyResetTimerId = null;
      if (!this.isDestroyed) {
        this.copyStatus.set('idle');
      }
    }, COPY_FEEDBACK_DURATION_MS);
  }
}
