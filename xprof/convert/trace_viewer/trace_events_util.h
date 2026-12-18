/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_EVENTS_UTIL_H_
#define THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_EVENTS_UTIL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/timespan.h"
#include "plugin/xprof/protobuf/trace_events.pb.h"

namespace tensorflow {
namespace profiler {

// Returns the resource name for the given (device_id, resource_id) in trace.
inline absl::string_view ResourceName(const Trace& trace, uint32_t device_id,
                                      uint32_t resource_id) {
  return trace.devices().at(device_id).resources().at(resource_id).name();
}

// Returns true if the stat name indicates it is a utilization-based metric.
inline bool IsPerfCounterBasedStats(absl::string_view name) {
  return absl::EndsWith(name, "(util %)") || absl::EndsWith(name, " (MB/sec)");
}

// Returns the resource name for the given event in trace.
inline absl::string_view ResourceName(const Trace& trace,
                                      const TraceEvent& event) {
  return ResourceName(trace, event.device_id(), event.resource_id());
}

// Returns whether `event` is a counter event: an event that sets the value of
// a counter, which is held until the next counter event of that counter. It
// has no resource, and neither has an async event, which has a flow instead.
//
// `counter_hold_duration_ps` is for counter events only.
inline bool IsCounterEvent(const TraceEvent& event) {
  return !event.has_resource_id() && !event.has_flow_id();
}

// Returns the time in picoseconds for which the value of the counter event
// `event` is held, or 0 if it is not known. `counter_hold_duration_ps` is
// signed, and a negative value, which no hold has, also gives 0.
inline uint64_t CounterHoldDurationPs(const TraceEvent& event) {
  return static_cast<uint64_t>(
      std::max<int64_t>(0, event.counter_hold_duration_ps()));
}

// Sets the time in picoseconds for which the value of the counter event
// `event` is held to `duration_ps`, or clears it if `duration_ps` is 0, which
// means that the time is not known. `counter_hold_duration_ps` is signed, so
// a longer time than it can represent is set to the longest one that it can.
inline void SetCounterHoldDurationPs(uint64_t duration_ps, TraceEvent* event) {
  if (duration_ps == 0) {
    event->clear_counter_hold_duration_ps();
    return;
  }
  constexpr uint64_t kMaxHoldDurationPs = std::numeric_limits<int64_t>::max();
  event->set_counter_hold_duration_ps(
      static_cast<int64_t>(std::min(duration_ps, kMaxHoldDurationPs)));
}

// Functor that compares trace events for sorting.
// Trace events are sorted by timestamp_ps (ascending) and duration_ps
// (descending) so nested events are sorted from outer to innermost.
// Events that are otherwise equal are sorted by serial (ascending), which is
// the order in which they were stored.
struct TraceEventsComparator {
  bool operator()(const TraceEvent* a, const TraceEvent* b) const {
    if (a->timestamp_ps() != b->timestamp_ps()) {
      return a->timestamp_ps() < b->timestamp_ps();
    }
    if (a->duration_ps() != b->duration_ps()) {
      return a->duration_ps() > b->duration_ps();
    }
    if (a->device_id() != b->device_id()) {
      return a->device_id() < b->device_id();
    }
    if (a->has_resource_id() && !b->has_resource_id()) return true;
    if (!a->has_resource_id() && b->has_resource_id()) return false;
    if (a->has_resource_id()) {
      if (a->resource_id() != b->resource_id()) {
        return a->resource_id() < b->resource_id();
      }
    }
    if (a->name() != b->name()) {
      return a->name() < b->name();
    }
    // The events of a counter that have the same timestamp need this: the last
    // one sets the value, and they can be merged from different zoom levels.
    return a->serial() < b->serial();
  }
};

// Creates a tsl::profiler::Timespan from a TraceEvent.
inline tsl::profiler::Timespan EventSpan(const TraceEvent& event) {
  return tsl::profiler::Timespan(event.timestamp_ps(), event.duration_ps());
}

// Creates a tsl::profiler::Timespan from a Trace.
inline tsl::profiler::Timespan TraceSpan(const Trace& trace) {
  return tsl::profiler::Timespan::FromEndPoints(trace.min_timestamp_ps(),
                                                trace.max_timestamp_ps());
}

// A flow of events in the trace-viewer.
// All events in the flow have the same flow_id.
using TraceEventFlow = std::vector<TraceEvent*>;

// In case the flow_id was re-used, split into individual flows based on the
// flow_entry_type.
std::vector<TraceEventFlow> SplitEventFlow(TraceEventFlow&& flow);

// Returns whether the flow is complete.
inline bool IsCompleteFlow(const TraceEventFlow& flow) {
  DCHECK(!flow.empty());
  return flow.front()->flow_entry_type() == TraceEvent::FLOW_START &&
         flow.back()->flow_entry_type() == TraceEvent::FLOW_END;
}

// The latest timestamp in picoseconds that is on the timeline of a trace. A
// profile starts at or after 0, so this is enough for a profile of up to 106
// days. A later timestamp is not a time of the profile. A negative timestamp,
// such as that of an event before the start of the profile, is such a
// timestamp once it is stored as an unsigned integer.
inline constexpr uint64_t kMaxTimestampPs =
    std::numeric_limits<uint64_t>::max() / 2;

// Updates the timestamps of a Trace to ensure it includes the given
// tsl::profiler::Timespan. A bound of the span that is after `kMaxTimestampPs`
// is ignored.
void ExpandTraceSpan(const tsl::profiler::Timespan& span, Trace* trace);

// Nway-merge implementation.

// Reorders the elements of the range [first, last) to restore the heap
// condition (i.e. `std::is_heap(first, last, comp)`) following a change
// in the value of `*first`.
//
// REQUIRES: `first < last`, and [first, last) would be a valid heap if `*first`
// had a suitable value.
template <typename RandIt, typename Compare>
void push_down_root(RandIt first, RandIt last, Compare comp) {
  size_t size = last - first;
  size_t hole = 0;  // root.
  auto value = std::move(*first);
  while (true) {
    size_t l_child = 2 * hole + 1;
    size_t r_child = l_child + 1;
    size_t max_child = l_child;
    if (r_child < size && comp(first[l_child], first[r_child])) {
      max_child = r_child;
    }
    if (max_child >= size) break;
    if (!comp(value, first[max_child])) break;
    first[hole] = std::move(first[max_child]);
    hole = max_child;
  }
  first[hole] = std::move(value);
}

// ContainerContainer could be a container of pointers to container.
template <typename ContainerContainer, typename Out, typename Cmp>
Out nway_merge(const ContainerContainer& containers, Out out, Cmp cmp) {
  using std::begin;
  using std::end;
  using In = decltype(begin(**begin(containers)));  // The input iterator type.
  using Range = std::pair<In, In>;
  std::vector<Range> sources;
  for (const auto& container : containers) {
    Range r(begin(*container), end(*container));
    if (r.first != r.second) {
      sources.push_back(r);
    }
  }
  if (sources.empty()) return out;
  // Take a comparator for T and produce an inverse comparator
  // for std::pair<In<T>, In<T>>, inverted so as to produce a min-heap.
  auto heap_cmp = [&](const Range& a, const Range& b) {
    // Compares b < a instead of a < b.
    return cmp(*b.first, *a.first);
  };
  std::make_heap(sources.begin(), sources.end(), heap_cmp);
  while (true) {
    Range& r = sources.front();
    *out = *r.first;
    ++r.first;
    ++out;
    if (r.first == r.second) {
      if (sources.size() == 1) return out;
      r = std::move(sources.back());
      sources.pop_back();
    }
    push_down_root(sources.begin(), sources.end(), heap_cmp);
  }
}

// Interface that allows defining classes that map XLines within a single XPlane
// to multiple virtual devices in trace viewer.
class ResourceGrouperInterface {
 public:
  virtual ~ResourceGrouperInterface() = default;

  virtual std::vector<std::pair<uint32_t /*resource_id*/, absl::string_view>>
  Devices() const = 0;

  virtual uint32_t GetDeviceId(uint32_t resource_id) const = 0;
};

std::unique_ptr<ResourceGrouperInterface> CreateDefaultResourceGrouper(
    uint32_t device_id, absl::string_view name);

}  // namespace profiler
}  // namespace tensorflow

#endif  // THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_EVENTS_UTIL_H_
