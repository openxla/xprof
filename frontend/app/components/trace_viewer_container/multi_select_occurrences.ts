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
  Component,
  computed,
  input,
  output,
} from '@angular/core';
import {MatTableModule} from '@angular/material/table';

import {ButtonKeyboardActivationDirective} from './button_keyboard_activation';
import {type SelectedEventOccurrence} from './selected_event_occurrence';
import {formatTimeUs} from './time_utils';

/**
 * A group of selected events that share a name, with the occurrences that are
 * listed for it. It comes from the JSON selection payload that the WebAssembly
 * trace viewer emits.
 */
export declare interface SelectedEventGroup {
  name?: string;
  /** Number of selected events in the group. */
  occurrences?: number;
  /** Occurrences of the group by start time. Long groups are truncated. */
  instances?: readonly SelectedEventOccurrence[];
}

/** An occurrence with its times formatted for display. */
interface OccurrenceRow {
  occurrence: SelectedEventOccurrence;
  start: string;
  duration: string;
  selfTime: string;
  track: string;
}

function toRow(occurrence: SelectedEventOccurrence): OccurrenceRow {
  const selfTimeUs = occurrence.selfTimeUs;
  return {
    occurrence,
    // A start time needs more digits than a duration to tell two occurrences
    // apart.
    start: formatTimeUs(occurrence.startUs, 6),
    duration: formatTimeUs(occurrence.durationUs, 3),
    selfTime: selfTimeUs === undefined ? '' : formatTimeUs(selfTimeUs, 3),
    track: occurrence.track ?? '',
  };
}

/**
 * Lists the occurrences of a group of selected events that share a name, so
 * that the user can go to one of them.
 */
@Component({
  standalone: true,
  selector: 'multi-select-occurrences',
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './multi_select_occurrences.ng.html',
  styleUrls: ['./multi_select_occurrences.scss'],
  hostDirectives: [ButtonKeyboardActivationDirective],
  imports: [MatTableModule],
})
export class MultiSelectOccurrences {
  /** The group whose occurrences are listed. */
  readonly group = input<SelectedEventGroup | null>();

  /** Emits the occurrence that the user picks. */
  readonly occurrenceSelected = output<SelectedEventOccurrence>();

  protected readonly columns = ['start', 'duration', 'selfTime', 'track'];
  protected readonly rows = computed(() =>
    (this.group()?.instances ?? []).map(toRow),
  );
  protected readonly label = computed(
    () => `Occurrences of ${this.group()?.name ?? 'the selected events'}`,
  );

  /** Tells how many occurrences are listed when the group has more of them. */
  protected readonly caption = computed(() => {
    const listed = this.rows().length;
    const total = this.group()?.occurrences ?? 0;
    return listed < total ? `Showing ${listed} of ${total} occurrences` : '';
  });
}
