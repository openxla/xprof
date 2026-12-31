/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#ifndef THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_FILTER_MATCHER_H_
#define THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_FILTER_MATCHER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "re2/re2.h"
#include "plugin/xprof/protobuf/trace_events.pb.h"
#include "plugin/xprof/protobuf/trace_events_raw.pb.h"
#include "plugin/xprof/protobuf/trace_filter_config.pb.h"

namespace tensorflow {
namespace profiler {

using DeviceResourcePair = std::pair<uint32_t, uint64_t>;

class RegexMatcher {
 public:
  explicit RegexMatcher(absl::string_view regex, bool negation = false,
                        bool case_sensitive = false)
      : negation_(negation) {
    RE2::Options options;
    options.set_case_sensitive(case_sensitive);
    regex_ = std::make_unique<RE2>(regex, options);
  }

  bool Match(absl::string_view name) const {
    if (!regex_->ok()) {
      return false;
    }
    return RE2::PartialMatch(name, *regex_) ^ negation_;
  }

 private:
  std::unique_ptr<RE2> regex_;
  bool negation_;
};

class TraceEventFilterMatcher {
 public:
  explicit TraceEventFilterMatcher(
      const tensorflow::profiler::TraceEventFilter& event_filter);

  bool Match(
      const tensorflow::profiler::TraceEventArguments::Argument& arg) const;

 private:
  const tensorflow::profiler::TraceEventFilter event_filter_;
  std::unique_ptr<RegexMatcher> regex_matcher_;

  template <typename T>
  bool BoolExpression(
      const tensorflow::profiler::TraceEventFilter::Operator& op,
      const T& filter_value, const T& event_value, bool negation) const;
};

// Returns `config` relaxed to match events whatever their duration: without
// its "duration" event filters, or matching every event if it has any and is
// negated (as some duration may fail them).
TraceFilterConfig IgnoreDurationFilters(const TraceFilterConfig& config);

// Matches trace events against a TraceFilterConfig.
//
// `config` is copied, but `trace` is stored by reference and read during
// Match() to resolve name_table references, so `trace` must outlive this
// matcher. Match() reuses internal scratch state and is not thread safe.
class TraceFilterMatcher {
 public:
  TraceFilterMatcher(
      const tensorflow::profiler::Trace& trace ABSL_ATTRIBUTE_LIFETIME_BOUND,
      const tensorflow::profiler::TraceFilterConfig& config);

  // Returns true if `event` passes the filter. Not thread safe.
  bool Match(const tensorflow::profiler::TraceEvent& event);

 private:
  struct FieldMatcherEntry {
    size_t index = 0;
    std::vector<std::unique_ptr<TraceEventFilterMatcher>> matchers;
  };

  tensorflow::profiler::TraceFilterConfig filter_config_;
  absl::flat_hash_map<std::string, FieldMatcherEntry> event_filter_matchers_;
  absl::flat_hash_map<std::string, FieldMatcherEntry>
      event_arg_filter_matchers_;

  absl::flat_hash_set<uint32_t> matching_devices_;
  absl::flat_hash_set<DeviceResourcePair> matching_resources_;
  std::vector<tensorflow::profiler::TraceEventArguments::Argument>
      trace_event_fields_;
  const tensorflow::profiler::Trace& trace_;

  bool has_filters_ = false;

  void PrecomputeMatchingDeviceResources();
  void SetupFilters();
  bool HasFilters() const;

  void ParseTraceEventFields(const tensorflow::profiler::TraceEvent& event);

  // Returns the event's raw_data arguments that have an arg filter, with
  // ref_value resolved to str_value. Returns no arguments if raw_data is
  // missing or malformed.
  std::vector<tensorflow::profiler::TraceEventArguments::Argument>
  GetTraceEventArgFields(const tensorflow::profiler::TraceEvent& event) const;

  bool MatchesDeviceAndResource(
      const DeviceResourcePair& device_resource_id_pair,
      bool has_resource_id) const;

  bool MatchByTraceEventFilters(
      const absl::flat_hash_map<std::string, FieldMatcherEntry>&
          event_filter_matchers,
      absl::Span<const tensorflow::profiler::TraceEventArguments::Argument>
          event_fields) const;
};

}  // namespace profiler
}  // namespace tensorflow

#endif  // THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_FILTER_MATCHER_H_
