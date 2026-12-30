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

/** Microsecond tolerance when matching canvas time ranges and bookmarks. */
export const CANVAS_MATCH_TOLERANCE_US = 1e-6;

/** Two points in time, in microseconds. */
export interface TimeSpan {
  readonly startUs: number;
  readonly endUs: number;
}

/** Orders the endpoints of a canvas selection regardless of drag direction. */
export function normalizeCanvasTimeRange(range: TimeSpan): TimeSpan {
  return {
    startUs: Math.min(range.startUs, range.endUs),
    endUs: Math.max(range.startUs, range.endUs),
  };
}

/**
 * Finds items by time within a tolerance without comparing all of them. Buckets
 * are twice as wide as the tolerance, so the times of two matching items are
 * never more than one bucket apart, even after rounding.
 */
export class TimeToleranceIndex<T> {
  private readonly buckets = new Map<number, T[]>();
  /** 0 to find only items at exactly the same time. */
  private readonly bucketWidthUs: number;

  constructor(toleranceUs = CANVAS_MATCH_TOLERANCE_US) {
    const widthUs = 2 * toleranceUs;
    this.bucketWidthUs = widthUs > 0 && Number.isFinite(widthUs) ? widthUs : 0;
  }

  add(timeUs: number, item: T): void {
    const key = this.getKey(timeUs);
    const bucket = this.buckets.get(key);
    if (bucket) {
      bucket.push(item);
    } else {
      this.buckets.set(key, [item]);
    }
  }

  /**
   * Returns whether an item satisfies `matches`, which must never accept an
   * item whose time differs from `timeUs` by more than the tolerance.
   */
  has(timeUs: number, matches: (item: T) => boolean): boolean {
    const key = this.getKey(timeUs);
    // A match can be on the other side of a bucket boundary. The keys next to a
    // very large one can round to the same number.
    const keys =
      this.bucketWidthUs > 0 ? new Set([key - 1, key, key + 1]) : [key];
    for (const candidateKey of keys) {
      if (this.buckets.get(candidateKey)?.some((item) => matches(item))) {
        return true;
      }
    }
    return false;
  }

  private getKey(timeUs: number): number {
    return this.bucketWidthUs > 0
      ? Math.floor(timeUs / this.bucketWidthUs)
      : timeUs;
  }
}
