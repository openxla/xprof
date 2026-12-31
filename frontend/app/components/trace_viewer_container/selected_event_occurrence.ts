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

/**
 * One occurrence in a group of selected events that share a name. It comes
 * from the JSON selection payload that the WebAssembly trace viewer emits.
 */
export declare interface SelectedEventOccurrence {
  eventIndex: number;
  startUs: number;
  durationUs: number;
  selfTimeUs?: number;
  /** Name of the track that the event is drawn on. */
  track?: string;
}
