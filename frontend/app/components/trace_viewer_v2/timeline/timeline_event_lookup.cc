// Finds a timeline event by its identity, which stays the same when trace data
// is fetched again or compacted, unlike its index.

#include "frontend/app/components/trace_viewer_v2/timeline/timeline_event_lookup.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "absl/strings/string_view.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

enum class TimingMatch { kNone, kWithinTolerance, kExact };

// Compares the start and the duration of the event at `index` with those of
// `identity`.
TimingMatch MatchTiming(const FlameChartTimelineData& data, size_t index,
                        const EventIdentity& identity,
                        Microseconds tolerance_us) {
  const Microseconds start = data.EntryStartUs(index);
  const Microseconds duration = data.EntryTotalUs(index);
  // A marker has no duration and an instant event has none to speak of, so
  // such durations only have to be of the same kind.
  const bool same_kind_of_duration =
      (std::isnan(duration) && std::isnan(identity.duration_us)) ||
      (duration <= 0.0 && identity.duration_us <= 0.0);
  if (start == identity.start_us &&
      (same_kind_of_duration || duration == identity.duration_us)) {
    return TimingMatch::kExact;
  }
  if (std::abs(start - identity.start_us) < tolerance_us &&
      (same_kind_of_duration ||
       std::abs(duration - identity.duration_us) < tolerance_us)) {
    return TimingMatch::kWithinTolerance;
  }
  return TimingMatch::kNone;
}

// Returns whether `stored` is `name`, or what is left of it when an annotation
// cuts it to `kMaxStoredNameBytes` without splitting a UTF-8 character.
bool MatchesStoredName(absl::string_view name, absl::string_view stored) {
  if (name == stored) return true;
  if (name.size() <= kMaxStoredNameBytes) return false;
  size_t length = kMaxStoredNameBytes;
  // Continuation bytes look like 0b10xxxxxx.
  while (length > 0 &&
         (static_cast<unsigned char>(name[length]) & 0xC0) == 0x80) {
    --length;
  }
  return name.substr(0, length) == stored;
}

// Returns whether `identity` allows an event on the track `group`, which is
// null for an event that is on no track.
bool AllowsTrack(const EventIdentity& identity, const Group* group) {
  if (!identity.pid.has_value() && identity.track_name.empty()) return true;
  if (group == nullptr) return false;
  return (!identity.pid.has_value() || group->pid == *identity.pid) &&
         (identity.track_name.empty() ||
          MatchesStoredName(group->name, identity.track_name));
}

absl::string_view EventName(const FlameChartTimelineData& data,
                            const Group* group, size_t index) {
  return group != nullptr ? data.GetEntryName(*group, index)
                          : data.GetEntryName(index);
}

bool HasValidLookupTiming(const EventIdentity& identity,
                          Microseconds tolerance_us) {
  return std::isfinite(identity.start_us) && std::isfinite(tolerance_us) &&
         tolerance_us >= 0.0;
}

// Returns whether `index` refers to a timed event. Corrupt level data can hold
// other indices, which have no start time to compare.
bool IsTimedEvent(const FlameChartTimelineData& data, int index) {
  return index >= 0 && static_cast<size_t>(index) < data.TimedEventCount();
}

struct StartRange {
  size_t begin = 0;
  size_t count = 0;
};

// Finds the `[begin, begin + count)` subrange of `events` whose start times
// fall within `tolerance_us` of `start_us` (exact match when `tolerance_us ==
// 0.0`). Compares differences rather than `start_us ± tolerance_us`, which
// rounds to `start_us` for large timestamps. An index without a timed event
// never cuts the subrange short.
StartRange FindStartRange(const FlameChartTimelineData& data,
                          const LevelEventsView& events, Microseconds start_us,
                          Microseconds tolerance_us) {
  const size_t begin = events.PartitionPoint([&](int i) {
    if (!IsTimedEvent(data, i)) return false;
    if (tolerance_us == 0.0) {
      return data.EntryStartUs(i) < start_us;
    }
    return start_us - data.EntryStartUs(i) >= tolerance_us;
  });
  const size_t count = events.Subrange(begin).PartitionPoint([&](int i) {
    if (!IsTimedEvent(data, i)) return true;
    if (tolerance_us == 0.0) {
      return data.EntryStartUs(i) <= start_us;
    }
    return data.EntryStartUs(i) - start_us < tolerance_us;
  });
  return {.begin = begin, .count = count};
}

struct CandidateWindow {
  LevelEventsView events;
  bool exceeded_exact_limit = false;
  bool exceeded_near_limit = false;
};

// Selects at most `max_candidates` candidates from `events` around `start_us`,
// prioritizing all exact-start events when they fit within the cap.
CandidateWindow SelectCandidateWindow(const FlameChartTimelineData& data,
                                      const LevelEventsView& events,
                                      Microseconds start_us,
                                      Microseconds tolerance_us,
                                      size_t max_candidates) {
  const StartRange range = FindStartRange(data, events, start_us, tolerance_us);
  const LevelEventsView window = events.Subrange(range.begin, range.count);
  if (window.size() <= max_candidates) {
    return {.events = window};
  }
  if (tolerance_us == 0.0) {
    return {.events = window.Subrange(0, max_candidates),
            .exceeded_exact_limit = true};
  }
  const StartRange exact =
      FindStartRange(data, window, start_us, /*tolerance_us=*/0.0);
  if (exact.count > max_candidates) {
    return {.events = window.Subrange(exact.begin, max_candidates),
            .exceeded_exact_limit = true,
            .exceeded_near_limit = true};
  }
  // Center the `max_candidates` slice on the exact-start subrange so all
  // exact-start events plus neighboring near candidates are inspected.
  const size_t take_left =
      std::min(exact.begin, (max_candidates - exact.count) / 2);
  const size_t offset =
      std::min(exact.begin - take_left, window.size() - max_candidates);
  return {.events = window.Subrange(offset, max_candidates),
          .exceeded_near_limit = true};
}

}  // namespace

EventLookupResult FindEventByIdentity(const FlameChartTimelineData& data,
                                      const EventIdentity& identity,
                                      Microseconds tolerance_us,
                                      size_t max_candidates_per_level) {
  if (!HasValidLookupTiming(identity, tolerance_us) ||
      !data.all_levels_start_sorted) {
    return {};
  }
  int exact_count = 0;
  int near_count = 0;
  int exact_index = -1;
  int near_index = -1;
  bool exceeded_exact_limit = false;
  bool exceeded_near_limit = false;
  for (int level = 0; level < data.total_levels(); ++level) {
    const Group* const group = data.FindGroupForLevel(level);
    if (!AllowsTrack(identity, group)) continue;
    const CandidateWindow window =
        SelectCandidateWindow(data, data.LevelEvents(level), identity.start_us,
                              tolerance_us, max_candidates_per_level);
    exceeded_exact_limit |= window.exceeded_exact_limit;
    exceeded_near_limit |= window.exceeded_near_limit;
    for (size_t k = 0; k < window.events.size(); ++k) {
      const int index = window.events[k];
      if (!IsTimedEvent(data, index) ||
          !MatchesStoredName(EventName(data, group, index), identity.name)) {
        continue;
      }
      switch (MatchTiming(data, index, identity, tolerance_us)) {
        case TimingMatch::kExact:
          if (exact_index == -1) exact_index = index;
          ++exact_count;
          break;
        case TimingMatch::kWithinTolerance:
          if (near_index == -1) near_index = index;
          ++near_count;
          break;
        case TimingMatch::kNone:
          break;
      }
    }
  }
  const int first_match = exact_index != -1 ? exact_index : near_index;
  if (exceeded_exact_limit) {
    return {.status = EventLookupStatus::kAmbiguous,
            .first_match_index = first_match,
            .exact_candidates_truncated = true,
            .near_candidates_truncated = exceeded_near_limit};
  }
  if (exact_count == 1) {
    return {.status = EventLookupStatus::kFound,
            .event_index = exact_index,
            .first_match_index = exact_index,
            .near_candidates_truncated = exceeded_near_limit};
  }
  if (exact_count > 1) {
    return {.status = EventLookupStatus::kAmbiguous,
            .first_match_index = exact_index,
            .near_candidates_truncated = exceeded_near_limit};
  }
  if (exceeded_near_limit) {
    return {.status = EventLookupStatus::kAmbiguous,
            .first_match_index = near_index,
            .near_candidates_truncated = true};
  }
  if (near_count == 1) {
    return {.status = EventLookupStatus::kFound,
            .event_index = near_index,
            .first_match_index = near_index};
  }
  return {.status = near_count == 0 ? EventLookupStatus::kNotFound
                                    : EventLookupStatus::kAmbiguous,
          .first_match_index = near_index};
}

bool MatchesEventIdentity(const FlameChartTimelineData& data, int event_index,
                          const EventIdentity& identity,
                          Microseconds tolerance_us) {
  if (!HasValidLookupTiming(identity, tolerance_us) ||
      !IsTimedEvent(data, event_index)) {
    return false;
  }
  const size_t index = static_cast<size_t>(event_index);
  if (MatchTiming(data, index, identity, tolerance_us) == TimingMatch::kNone) {
    return false;
  }
  const Group* const group =
      data.FindGroupForLevel(data.GetEntryLevelSafe(index));
  return AllowsTrack(identity, group) &&
         MatchesStoredName(EventName(data, group, index), identity.name);
}

}  // namespace traceviewer
