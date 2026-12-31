#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_EVENT_LOOKUP_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_EVENT_LOOKUP_H_

#include <cstddef>
#include <optional>

#include "absl/strings/string_view.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {

struct FlameChartTimelineData;

// How far the start and the duration of an event may be from those of an
// `EventIdentity` to still match it. An identity that the timeline emitted
// keeps its values exactly, so this only absorbs rounding.
inline constexpr Microseconds kEventIdentityToleranceUs = 1e-6;

// Default per-level cap on candidates that `FindEventByIdentity` inspects event
// by event, so lookups stay O(log N + kMaxCandidatesPerLevel) per level even on
// wide tolerances or dense bursts of overlapping/instant events.
inline constexpr size_t kMaxCandidatesPerLevel = 64;

// Annotations store at most this many UTF-8 bytes of an event or track name,
// see `MAX_ANCHOR_FIELD_BYTES` in trace_viewer_container.ts.
inline constexpr size_t kMaxStoredNameBytes = 512;

// Identifies a timeline event by what stays the same when trace data is
// fetched again or compacted, unlike its index. A name or track name that was
// cut to `kMaxStoredNameBytes` stands for all names that start with it. Does
// not own the strings, so it must not outlive them.
struct EventIdentity {
  absl::string_view name;
  Microseconds start_us = 0.0;
  Microseconds duration_us = 0.0;
  // If set, only an event of this process matches.
  std::optional<ProcessId> pid;
  // If not empty, only an event on a track with this name matches.
  absl::string_view track_name;
};

enum class EventLookupStatus {
  // Exactly one loaded event matches.
  kFound,
  // No loaded event matches.
  kNotFound,
  // Several loaded events match, or an allowed level exceeded the per-level
  // candidate cap so uniqueness could not be proven. Does not guarantee that
  // multiple events actually matched.
  kAmbiguous,
};

struct EventLookupResult {
  EventLookupStatus status = EventLookupStatus::kNotFound;
  // The index of the matching event, or -1 unless `status` is `kFound`.
  int event_index = -1;
  // First matching index among inspected candidates (preferring an exact match
  // over a near match), or -1 when no inspected candidate matched (which can
  // happen even when `status` is `kAmbiguous` due to per-level truncation).
  // Used only by legacy callers that need first-match tie-breaking.
  int first_match_index = -1;
  // True if any allowed level exceeded the per-level cap on exact-start
  // candidates, leaving some exact-start events uninspected.
  bool exact_candidates_truncated = false;
  // True if any allowed level exceeded the per-level cap on near candidates
  // within `tolerance_us`, leaving some near events uninspected.
  bool near_candidates_truncated = false;
};

// Finds the loaded event that `identity` identifies: the one with its name
// whose start and duration are within `tolerance_us` of it, on a track that
// `pid` and `track_name` allow. For example, with two events named `fusion.3`
// that start at 10 and at 10.5, the identity {"fusion.3", 10.5, ...} finds the
// second one. If several events match, the one that matches the start and
// the duration exactly is found; if there is not exactly one of those, the
// identity is ambiguous and no event is picked.
//
// Timing semantics:
// - Negative or non-finite `tolerance_us`, non-finite `start_us`, or unsorted
//   levels (`!all_levels_start_sorted`) are rejected without searching
//   (returning `kNotFound`).
// - `tolerance_us == 0.0` requires an exact start/duration match; positive
//   `tolerance_us` is strictly exclusive (`std::abs(diff) < tolerance_us`).
// - Marker (`NaN`) durations match each other and instant (`<= 0.0`) durations
//   match each other, both counting as exact duration matches (for example,
//   `-1.0` matches `0.0` even when `tolerance_us == 0.0`).
//
// Per-level candidate cap:
// - Events on a level are sorted by start time, so binary searches find the
//   candidate subrange. Per-level inspection is capped at
//   `max_candidates_per_level` to bound lookup cost on huge traces.
// - If a level has more events than the cap within `tolerance_us`, lookup
//   narrows to events around `identity.start_us` so a unique exact match still
//   succeeds when the events that share `identity.start_us` fit within the cap.
//   If they do not fit (or no exact match exists after a dense near-range
//   truncation), only the events within the cap are inspected on that level and
//   `kAmbiguous` is returned; uninspected candidates may hide a match or mask a
//   unique match on another level.
EventLookupResult FindEventByIdentity(
    const FlameChartTimelineData& data, const EventIdentity& identity,
    Microseconds tolerance_us = kEventIdentityToleranceUs,
    size_t max_candidates_per_level = kMaxCandidatesPerLevel);

// Returns whether the loaded event at `event_index` matches `identity`, using
// the same timing, `tolerance_us`, and duration rules as `FindEventByIdentity`
// (returning `false` for invalid timing/tolerance or out-of-range indices).
// Other events are not looked at, so this does not tell whether the identity
// is ambiguous.
bool MatchesEventIdentity(
    const FlameChartTimelineData& data, int event_index,
    const EventIdentity& identity,
    Microseconds tolerance_us = kEventIdentityToleranceUs);

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_EVENT_LOOKUP_H_
