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

#include "xprof/convert/trace_viewer/trace_filter_matcher.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "tsl/platform/protobuf.h"
#include "plugin/xprof/protobuf/trace_events.pb.h"
#include "plugin/xprof/protobuf/trace_events_raw.pb.h"
#include "plugin/xprof/protobuf/trace_filter_config.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

// The name of the duration field of trace events in filters.
// LINT.IfChange
constexpr absl::string_view kDurationFieldName = "duration";

// Prefix that TraceEventsContainerBase::MaybeInternTraceArgument() prepends to
// interned `long_name` and `hlo_text` values to mark them as stack frames.
constexpr absl::string_view kStackFramePrefix = "@@";

std::vector<RegexMatcher> MakeRegexMatchers(
    const tsl::protobuf::RepeatedPtrField<std::string>& regexes) {
  std::vector<RegexMatcher> regex_matchers;
  regex_matchers.reserve(regexes.size());
  for (const std::string& regex : regexes) {
    regex_matchers.push_back(RegexMatcher(regex));
  }
  return regex_matchers;
}

bool MatchAnyRegex(absl::string_view name,
                   absl::Span<const RegexMatcher> regex_matchers) {
  return absl::c_any_of(regex_matchers, [&](const RegexMatcher& regex_matcher) {
    return regex_matcher.Match(name);
  });
}

bool MatchAllRegexes(absl::string_view name,
                     absl::Span<const RegexMatcher> regex_matchers) {
  return absl::c_all_of(regex_matchers, [&](const RegexMatcher& regex_matcher) {
    return regex_matcher.Match(name);
  });
}

// Returns the name_table entry for `ref`, or "" if `ref` is not in the table.
absl::string_view LookupNameRef(const Trace& trace, uint64_t ref) {
  auto it = trace.name_table().find(ref);
  return it != trace.name_table().end() ? absl::string_view(it->second)
                                        : absl::string_view();
}

}  // namespace

TraceFilterConfig IgnoreDurationFilters(const TraceFilterConfig& config) {
  TraceFilterConfig relaxed = config;
  relaxed.clear_trace_event_filters();
  for (const TraceEventFilter& filter : config.trace_event_filters()) {
    if (filter.field_name() != kDurationFieldName) {
      *relaxed.add_trace_event_filters() = filter;
    }
  }
  if (relaxed.negation() &&
      relaxed.trace_event_filters_size() < config.trace_event_filters_size()) {
    return TraceFilterConfig();
  }
  return relaxed;
}

TraceEventFilterMatcher::TraceEventFilterMatcher(
    const TraceEventFilter& event_filter)
    : event_filter_(event_filter) {
  if (event_filter.value_case() == TraceEventFilter::kRegexValue) {
    regex_matcher_ = std::make_unique<RegexMatcher>(event_filter.regex_value(),
                                                    event_filter.negation());
  }
}

bool TraceEventFilterMatcher::Match(
    const TraceEventArguments::Argument& arg) const {
  bool matched = false;

  switch (event_filter_.value_case()) {
    case TraceEventFilter::kRegexValue:
      if (event_filter_.op_id() == TraceEventFilter::OP_REGEX &&
          arg.has_str_value()) {
        matched = regex_matcher_->Match(arg.str_value());
      }
      break;
    case TraceEventFilter::kStrValue:
      if (arg.has_str_value()) {
        matched =
            BoolExpression(event_filter_.op_id(), event_filter_.str_value(),
                           arg.str_value(), event_filter_.negation());
      }
      break;
    // TODO(wangjimmy): decide that how to compare between filter specification
    // and arg's value when their sign is different.
    case TraceEventFilter::kIntValue:
      if (arg.has_int_value()) {
        matched =
            BoolExpression(event_filter_.op_id(), event_filter_.int_value(),
                           arg.int_value(), event_filter_.negation());
      }
      break;
    case TraceEventFilter::kUintValue:
      if (arg.has_uint_value()) {
        matched =
            BoolExpression(event_filter_.op_id(), event_filter_.uint_value(),
                           arg.uint_value(), event_filter_.negation());
      }
      break;
    case TraceEventFilter::kDoubleValue:
      if (arg.has_double_value()) {
        matched =
            BoolExpression(event_filter_.op_id(), event_filter_.double_value(),
                           arg.double_value(), event_filter_.negation());
      }
      break;
    case TraceEventFilter::VALUE_NOT_SET:
      break;
  }

  return matched;
}

template <typename T>
bool TraceEventFilterMatcher::BoolExpression(
    const TraceEventFilter::Operator& op, const T& filter_value,
    const T& event_value, bool negation) const {
  bool matched = false;

  switch (op) {
    case TraceEventFilter::OP_EQ:
      matched = event_value == filter_value;
      break;
    case TraceEventFilter::OP_LT:
      matched = event_value < filter_value;
      break;
    case TraceEventFilter::OP_GT:
      matched = event_value > filter_value;
      break;
    case TraceEventFilter::OP_LE:
      matched = event_value <= filter_value;
      break;
    case TraceEventFilter::OP_GE:
      matched = event_value >= filter_value;
      break;
    default:
      return matched;
  }

  return matched ^ negation;
}

bool TraceFilterMatcher::MatchesDeviceAndResource(
    const DeviceResourcePair& device_resource_id_pair,
    bool has_resource_id) const {
  if (has_resource_id) {
    return matching_resources_.contains(device_resource_id_pair);
  }
  return filter_config_.resource_regexes().empty() &&
         filter_config_.mandatory_resource_regexes().empty() &&
         matching_devices_.contains(device_resource_id_pair.first);
}

bool TraceFilterMatcher::MatchByTraceEventFilters(
    const absl::flat_hash_map<std::string, FieldMatcherEntry>&
        event_filter_matchers,
    absl::Span<const TraceEventArguments::Argument> event_fields) const {
  if (event_filter_matchers.empty()) {
    return true;
  }
  absl::InlinedVector<uint8_t, 16> matched(event_filter_matchers.size(), 0);
  size_t matched_count = 0;

  for (const auto& arg : event_fields) {
    auto it = event_filter_matchers.find(arg.name());
    if (it != event_filter_matchers.end()) {
      for (const auto& event_filter : it->second.matchers) {
        if (!event_filter->Match(arg)) {
          return false;
        }
      }
      if (!matched[it->second.index]) {
        matched[it->second.index] = 1;
        ++matched_count;
      }
    }
  }

  return matched_count == event_filter_matchers.size();
}

TraceFilterMatcher::TraceFilterMatcher(const Trace& trace,
                                       const TraceFilterConfig& config)
    : trace_(trace) {
  filter_config_ = config;
  has_filters_ = HasFilters();
  if (!has_filters_) {
    // Match() accepts every event without reading any filter state.
    return;
  }
  SetupFilters();
  // trace_event_fields_ is reused by every Match() call, which only sets the
  // values. The field names follow the trace JSON keys written by
  // trace_events_to_json.h, not the trace_events.proto field names.
  TraceEventArguments::Argument name_arg;
  name_arg.set_name("name");
  trace_event_fields_.push_back(name_arg);
  TraceEventArguments::Argument dur_arg;
  dur_arg.set_name(kDurationFieldName);
  trace_event_fields_.push_back(dur_arg);
}

void TraceFilterMatcher::SetupFilters() {
  PrecomputeMatchingDeviceResources();
  for (const auto& event_filter : filter_config_.trace_event_filters()) {
    auto [it, inserted] = event_filter_matchers_.try_emplace(
        event_filter.field_name(),
        FieldMatcherEntry{event_filter_matchers_.size(), {}});
    it->second.matchers.push_back(
        std::make_unique<TraceEventFilterMatcher>(event_filter));
  }

  for (const auto& event_arg_filter :
       filter_config_.trace_event_arg_filters()) {
    auto [it, inserted] = event_arg_filter_matchers_.try_emplace(
        event_arg_filter.field_name(),
        FieldMatcherEntry{event_arg_filter_matchers_.size(), {}});
    it->second.matchers.push_back(
        std::make_unique<TraceEventFilterMatcher>(event_arg_filter));
  }
}

void TraceFilterMatcher::PrecomputeMatchingDeviceResources() {
  const std::vector<RegexMatcher> device_regex_matchers =
      MakeRegexMatchers(filter_config_.device_regexes());
  const std::vector<RegexMatcher> resource_regex_matchers =
      MakeRegexMatchers(filter_config_.resource_regexes());
  const std::vector<RegexMatcher> mandatory_device_regex_matchers =
      MakeRegexMatchers(filter_config_.mandatory_device_regexes());
  const std::vector<RegexMatcher> mandatory_resource_regex_matchers =
      MakeRegexMatchers(filter_config_.mandatory_resource_regexes());

  // A device (or resource) name matches if it matches at least one regex in
  // device_regexes (or resource_regexes), or that list is empty, and it also
  // matches every regex in mandatory_device_regexes (or
  // mandatory_resource_regexes).
  for (const auto& device : trace_.devices()) {
    if (!((device_regex_matchers.empty() ||
           MatchAnyRegex(device.second.name(), device_regex_matchers)) &&
          MatchAllRegexes(device.second.name(),
                          mandatory_device_regex_matchers))) {
      continue;
    }
    matching_devices_.insert(device.second.device_id());
    for (const auto& resource : device.second.resources()) {
      if (!((resource_regex_matchers.empty() ||
             MatchAnyRegex(resource.second.name(), resource_regex_matchers)) &&
            MatchAllRegexes(resource.second.name(),
                            mandatory_resource_regex_matchers))) {
        continue;
      }

      matching_resources_.insert(
          {device.second.device_id(), resource.second.resource_id()});
    }
  }
}

bool TraceFilterMatcher::HasFilters() const {
  return !filter_config_.trace_event_filters().empty() ||
         !filter_config_.trace_event_arg_filters().empty() ||
         !filter_config_.device_regexes().empty() ||
         !filter_config_.resource_regexes().empty() ||
         !filter_config_.mandatory_device_regexes().empty() ||
         !filter_config_.mandatory_resource_regexes().empty();
}

bool TraceFilterMatcher::Match(const TraceEvent& event) {
  if (!has_filters_) {
    return true;
  }

  if (!MatchesDeviceAndResource({event.device_id(), event.resource_id()},
                                event.has_resource_id())) {
    return filter_config_.negation();
  }

  if (!event_filter_matchers_.empty()) {
    ParseTraceEventFields(event);
    if (!MatchByTraceEventFilters(event_filter_matchers_,
                                  trace_event_fields_)) {
      return filter_config_.negation();
    }
  }

  if (event_arg_filter_matchers_.empty()) {
    return !filter_config_.negation();
  }

  std::vector<TraceEventArguments::Argument> trace_event_args_fields =
      GetTraceEventArgFields(event);
  const bool matched = MatchByTraceEventFilters(event_arg_filter_matchers_,
                                                trace_event_args_fields);
  return filter_config_.negation() ? !matched : matched;
}

void TraceFilterMatcher::ParseTraceEventFields(const TraceEvent& event) {
  // `name` and `name_ref` share a oneof. Without the has_name_ref() check, an
  // event with neither set would resolve name_ref() == 0 against name_table.
  if (event.has_name()) {
    trace_event_fields_[0].set_str_value(event.name());
  } else if (event.has_name_ref()) {
    trace_event_fields_[0].set_str_value(
        LookupNameRef(trace_, event.name_ref()));
  } else {
    trace_event_fields_[0].set_str_value("");
  }
  // The frontend filter uses duration in milliseconds.
  trace_event_fields_[1].set_double_value(event.duration_ps() / 1e9);
}

std::vector<TraceEventArguments::Argument>
TraceFilterMatcher::GetTraceEventArgFields(const TraceEvent& event) const {
  std::vector<TraceEventArguments::Argument> trace_event_args_fields;
  if (!event.has_raw_data()) {
    return trace_event_args_fields;
  }
  RawData data;
  if (!data.ParseFromString(event.raw_data()) ||
      data.raw_data_case() != RawData::kArgs) {
    return trace_event_args_fields;
  }
  // Only arguments with a filter are inspected by MatchByTraceEventFilters, so
  // skip copying and resolving the rest (e.g. large interned hlo_text values).
  for (auto& arg : *data.mutable_args()->mutable_arg()) {
    if (!event_arg_filter_matchers_.contains(arg.name())) {
      continue;
    }
    if (arg.has_ref_value()) {
      absl::string_view value = LookupNameRef(trace_, arg.ref_value());
      if (arg.name() == "long_name" || arg.name() == "hlo_text") {
        absl::ConsumePrefix(&value, kStackFramePrefix);
      }
      arg.set_str_value(value);
    }
    trace_event_args_fields.push_back(std::move(arg));
  }
  return trace_event_args_fields;
}

}  // namespace profiler
}  // namespace tensorflow
