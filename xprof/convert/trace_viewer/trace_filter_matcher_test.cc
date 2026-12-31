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

#include <string>

#include <gtest/gtest.h>
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "plugin/xprof/protobuf/trace_events.pb.h"
#include "plugin/xprof/protobuf/trace_events_raw.pb.h"
#include "plugin/xprof/protobuf/trace_filter_config.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::tsl::proto_testing::ParseTextProtoOrDie;

TEST(TraceFilterMatcherTest, MatchTest) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: {
        name: "device_0"
        device_id: 1
        resources {
          key: 1
          value: { name: "r1" resource_id: 1 }
        }
        resources {
          key: 2
          value: { name: "r2" resource_id: 2 }
        }
      }
    }
  )pb");
  TraceEvent event1 =
      ParseTextProtoOrDie(R"pb(
        device_id: 1 resource_id: 1 name: "all-reduce"
      )pb");
  TraceEvent event2 =
      ParseTextProtoOrDie(R"pb(
        device_id: 1 resource_id: 2 name: "matmul"
      )pb");

  // Test with 1 trace event name filter.
  TraceFilterConfig config = ParseTextProtoOrDie(R"pb(
    device_regexes: []
    resource_regexes: []
    trace_event_filters:
    [ { field_name: "name" regex_value: "all-reduce" op_id: OP_REGEX }]
    trace_event_arg_filters: []
  )pb");
  TraceFilterMatcher matcher(trace, config);
  EXPECT_TRUE(matcher.Match(event1));
  EXPECT_FALSE(matcher.Match(event2));

  // Test with empty filter.
  config = ParseTextProtoOrDie(R"pb(
    device_regexes: []
    resource_regexes: []
    trace_event_filters: []
    trace_event_arg_filters: []
  )pb");
  TraceFilterMatcher matcher2(trace, config);
  EXPECT_TRUE(matcher2.Match(event1));
  EXPECT_TRUE(matcher2.Match(event2));

  // Test with 1 event name filter but negated.
  config = ParseTextProtoOrDie(R"pb(
    device_regexes: []
    resource_regexes: []
    trace_event_filters:
    [ { field_name: "name" regex_value: "all-reduce" op_id: OP_REGEX }]
    trace_event_arg_filters: []
    negation: true
  )pb");
  TraceFilterMatcher matcher3(trace, config);
  EXPECT_FALSE(matcher3.Match(event1));
  EXPECT_TRUE(matcher3.Match(event2));

  // Test with multi filters.
  config = ParseTextProtoOrDie(R"pb(
    device_regexes: []
    resource_regexes: [ "r2" ]
    trace_event_filters:
    [ { field_name: "name" regex_value: "all-reduce" op_id: OP_REGEX }]
    trace_event_arg_filters: []
  )pb");
  TraceFilterMatcher matcher4(trace, config);
  EXPECT_FALSE(matcher4.Match(event1));
  EXPECT_FALSE(matcher4.Match(event2));

  // Test with multi filters negated.
  config = ParseTextProtoOrDie(R"pb(
    device_regexes: []
    resource_regexes: [ "r2" ]
    trace_event_filters:
    [ { field_name: "name" regex_value: "all-reduce" op_id: OP_REGEX }]
    trace_event_arg_filters: []
    negation: true
  )pb");
  TraceFilterMatcher matcher5(trace, config);
  EXPECT_TRUE(matcher5.Match(event1));
  EXPECT_TRUE(matcher5.Match(event2));
}

TEST(TraceFilterMatcherTest, MandatoryRegexTest) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: {
        name: "device_0"
        device_id: 1
        resources {
          key: 1
          value: { name: "r1" resource_id: 1 }
        }
      }
    }
    devices {
      key: 2
      value: {
        name: "device_1"
        device_id: 2
        resources {
          key: 2
          value: { name: "r1" resource_id: 2 }
        }
      }
    }
  )pb");
  TraceEvent event1 =
      ParseTextProtoOrDie(R"pb(
        device_id: 1 resource_id: 1 name: "event1"
      )pb");
  TraceEvent event2 =
      ParseTextProtoOrDie(R"pb(
        device_id: 2 resource_id: 2 name: "event2"
      )pb");

  // Test with only mandatory_device_regexes.
  TraceFilterConfig config = ParseTextProtoOrDie(R"pb(
    mandatory_device_regexes: [ "device_0" ]
  )pb");
  TraceFilterMatcher matcher1(trace, config);
  EXPECT_TRUE(matcher1.Match(event1));
  EXPECT_FALSE(matcher1.Match(event2));

  // Test with mandatory_device_regexes and mandatory_resource_regexes.
  config = ParseTextProtoOrDie(R"pb(
    mandatory_device_regexes: [ "device" ]
    mandatory_resource_regexes: [ "r1" ]
  )pb");
  TraceFilterMatcher matcher2(trace, config);
  EXPECT_TRUE(matcher2.Match(event1));
  EXPECT_TRUE(matcher2.Match(event2));

  // Test with device_regexes and mandatory_device_regexes.
  config = ParseTextProtoOrDie(R"pb(
    device_regexes: [ "0" ]
    mandatory_device_regexes: [ "device" ]
  )pb");
  TraceFilterMatcher matcher3(trace, config);
  EXPECT_TRUE(matcher3.Match(event1));
  EXPECT_FALSE(matcher3.Match(event2));
}

TEST(TraceFilterMatcherTest, InvalidRegexReturnsFalseEvenWhenNegated) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: { name: "device_0" device_id: 1 }
    }
  )pb");
  TraceEvent event = ParseTextProtoOrDie(R"pb(
    device_id: 1 name: "matmul"
  )pb");

  TraceFilterConfig config = ParseTextProtoOrDie(R"pb(
    trace_event_filters:
    [ {
      field_name: "name"
      regex_value: "[unclosed"
      op_id: OP_REGEX
      negation: true
    }]
  )pb");
  TraceFilterMatcher matcher(trace, config);
  EXPECT_FALSE(matcher.Match(event));
}

TEST(TraceFilterMatcherTest, ResourcelessEventMatching) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: {
        name: "device_0"
        device_id: 1
        resources {
          key: 1
          value: { name: "r1" resource_id: 1 }
        }
      }
    }
    devices {
      key: 2
      value: { name: "device_1" device_id: 2 }
    }
  )pb");
  TraceEvent event_on_dev0 = ParseTextProtoOrDie(R"pb(
    device_id: 1
    name: "async_op"
  )pb");
  TraceEvent event_on_dev1 = ParseTextProtoOrDie(R"pb(
    device_id: 2
    name: "async_op"
  )pb");

  // Matches when only device_regexes is set and matches device.
  TraceFilterConfig dev_only_cfg = ParseTextProtoOrDie(R"pb(
    device_regexes: [ "device_0" ]
  )pb");
  TraceFilterMatcher dev_only_matcher(trace, dev_only_cfg);
  EXPECT_TRUE(dev_only_matcher.Match(event_on_dev0));
  EXPECT_FALSE(dev_only_matcher.Match(event_on_dev1));

  // Fails when resource_regexes is non-empty.
  TraceFilterConfig res_cfg = ParseTextProtoOrDie(R"pb(
    device_regexes: [ "device_0" ]
    resource_regexes: [ "r1" ]
  )pb");
  TraceFilterMatcher res_matcher(trace, res_cfg);
  EXPECT_FALSE(res_matcher.Match(event_on_dev0));

  // Fails when mandatory_resource_regexes is non-empty.
  TraceFilterConfig mandatory_res_cfg = ParseTextProtoOrDie(R"pb(
    device_regexes: [ "device_0" ]
    mandatory_resource_regexes: [ "r1" ]
  )pb");
  TraceFilterMatcher mandatory_res_matcher(trace, mandatory_res_cfg);
  EXPECT_FALSE(mandatory_res_matcher.Match(event_on_dev0));
}

TEST(TraceFilterMatcherTest, DuplicateArgNameDeduplication) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: { name: "device_0" device_id: 1 }
    }
  )pb");
  RawData raw = ParseTextProtoOrDie(R"pb(
    args {
      arg { name: "k" str_value: "v1" }
      arg { name: "k" str_value: "v1" }
    }
  )pb");
  TraceEvent event = ParseTextProtoOrDie(R"pb(
    device_id: 1 name: "op"
  )pb");
  event.set_raw_data(raw.SerializeAsString());

  // Requires both "k" and "other"; duplicate "k" must not count as 2 fields.
  TraceFilterConfig config = ParseTextProtoOrDie(R"pb(
    trace_event_arg_filters:
    [ { field_name: "k" str_value: "v1" op_id: OP_EQ }
      , { field_name: "other" str_value: "v2" op_id: OP_EQ }]
  )pb");
  TraceFilterMatcher matcher(trace, config);
  EXPECT_FALSE(matcher.Match(event));

  // Single filter on "k" passes when all occurrences of "k" match, and fails
  // if one occurrence mismatches.
  TraceFilterConfig single_cfg = ParseTextProtoOrDie(R"pb(
    trace_event_arg_filters:
    [ { field_name: "k" str_value: "v1" op_id: OP_EQ }]
  )pb");
  TraceFilterMatcher single_matcher(trace, single_cfg);
  EXPECT_TRUE(single_matcher.Match(event));

  RawData mismatch_raw = ParseTextProtoOrDie(R"pb(
    args {
      arg { name: "k" str_value: "v1" }
      arg { name: "k" str_value: "v2" }
    }
  )pb");
  event.set_raw_data(mismatch_raw.SerializeAsString());
  EXPECT_FALSE(single_matcher.Match(event));
}

TEST(TraceFilterMatcherTest, MissingNameTableEntriesFallbackToEmptyString) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: { name: "device_0" device_id: 1 }
    }
    name_table { key: 1 value: "known_name" }
  )pb");
  RawData raw = ParseTextProtoOrDie(R"pb(
    args {
      arg { name: "arg_missing_ref" ref_value: 999 }
      arg { name: "arg_known_ref" ref_value: 1 }
    }
  )pb");
  TraceEvent event = ParseTextProtoOrDie(R"pb(
    device_id: 1 name_ref: 888
  )pb");
  event.set_raw_data(raw.SerializeAsString());

  TraceFilterConfig config = ParseTextProtoOrDie(R"pb(
    trace_event_filters:
    [ { field_name: "name" str_value: "" op_id: OP_EQ }]
    trace_event_arg_filters:
    [ { field_name: "arg_missing_ref" str_value: "" op_id: OP_EQ }
      , { field_name: "arg_known_ref" str_value: "known_name" op_id: OP_EQ }]
  )pb");
  TraceFilterMatcher matcher(trace, config);
  EXPECT_TRUE(matcher.Match(event));
}

TEST(TraceFilterMatcherTest, HighBitResourceIdAndOperators) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: {
        name: "device_0"
        device_id: 1
        resources {
          key: 1
          value: { name: "r_low" resource_id: 1 }
        }
        resources {
          key: 4294967297
          value: { name: "r_high" resource_id: 4294967297 }
        }
      }
    }
  )pb");
  TraceEvent low_event = ParseTextProtoOrDie(
      R"pb(
        device_id: 1 resource_id: 1 name: "op" duration_ps: 2500000000
      )pb");
  TraceEvent high_event = ParseTextProtoOrDie(R"pb(
    device_id: 1
    resource_id: 4294967297
    name: "op"
    duration_ps: 2500000000
  )pb");
  RawData raw = ParseTextProtoOrDie(R"pb(
    args {
      arg { name: "s" str_value: "abc" }
      arg { name: "i" int_value: -5 }
      arg { name: "u" uint_value: 10 }
      arg { name: "d" double_value: 3.5 }
    }
  )pb");
  high_event.set_raw_data(raw.SerializeAsString());

  // 64-bit resource_id distinguishes 0x100000001 from 0x1.
  TraceFilterConfig rid_cfg = ParseTextProtoOrDie(R"pb(
    resource_regexes: [ "r_high" ]
  )pb");
  TraceFilterMatcher rid_matcher(trace, rid_cfg);
  EXPECT_FALSE(rid_matcher.Match(low_event));
  EXPECT_TRUE(rid_matcher.Match(high_event));

  // Duration in ms (2500000000 ps = 2.5 ms) and all comparison operators.
  TraceFilterConfig ops_cfg = ParseTextProtoOrDie(R"pb(
    trace_event_filters:
    [ { field_name: "duration" double_value: 2.5 op_id: OP_EQ }
      , { field_name: "duration" double_value: 3.0 op_id: OP_LT }
      , { field_name: "duration" double_value: 2.0 op_id: OP_GT }
      , { field_name: "duration" double_value: 2.5 op_id: OP_LE }
      , { field_name: "duration" double_value: 2.5 op_id: OP_GE }]
    trace_event_arg_filters:
    [ { field_name: "s" str_value: "abc" op_id: OP_EQ }
      , { field_name: "i" int_value: -10 op_id: OP_GT }
      , { field_name: "u" uint_value: 10 op_id: OP_LE }
      , { field_name: "d" double_value: 4.0 op_id: OP_LT }
      , { field_name: "d" double_value: 5.0 op_id: OP_EQ negation: true }]
  )pb");
  TraceFilterMatcher ops_matcher(trace, ops_cfg);
  EXPECT_TRUE(ops_matcher.Match(high_event));
}

TEST(TraceFilterMatcherTest, UnsetNameDoesNotResolveNameRefZero) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: { name: "device_0" device_id: 1 }
    }
    name_table { key: 0 value: "zero" }
  )pb");
  TraceEvent event = ParseTextProtoOrDie(R"pb(
    device_id: 1
  )pb");

  TraceFilterConfig empty_name_cfg = ParseTextProtoOrDie(R"pb(
    trace_event_filters:
    [ { field_name: "name" str_value: "" op_id: OP_EQ }]
  )pb");
  TraceFilterMatcher empty_name_matcher(trace, empty_name_cfg);
  EXPECT_TRUE(empty_name_matcher.Match(event));

  TraceFilterConfig zero_name_cfg = ParseTextProtoOrDie(R"pb(
    trace_event_filters:
    [ { field_name: "name" str_value: "zero" op_id: OP_EQ }]
  )pb");
  TraceFilterMatcher zero_name_matcher(trace, zero_name_cfg);
  EXPECT_FALSE(zero_name_matcher.Match(event));
}

TEST(TraceFilterMatcherTest, MalformedRawDataMatchesNoArgs) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: { name: "device_0" device_id: 1 }
    }
  )pb");
  TraceEvent event = ParseTextProtoOrDie(R"pb(
    device_id: 1 name: "op"
  )pb");
  // A truncated varint tag, which ParseFromString rejects.
  event.set_raw_data(std::string("\xff\xff\xff", 3));

  TraceFilterConfig config = ParseTextProtoOrDie(R"pb(
    trace_event_arg_filters:
    [ { field_name: "a" str_value: "x" op_id: OP_EQ }]
  )pb");
  TraceFilterMatcher matcher(trace, config);
  EXPECT_FALSE(matcher.Match(event));

  config.set_negation(true);
  TraceFilterMatcher negated_matcher(trace, config);
  EXPECT_TRUE(negated_matcher.Match(event));
}

TEST(TraceFilterMatcherTest, CombinedEventAndArgFiltersWithNegation) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: { name: "device_0" device_id: 1 }
    }
  )pb");
  RawData raw_x = ParseTextProtoOrDie(R"pb(
    args {
      arg { name: "a" str_value: "x" }
      arg { name: "unfiltered" ref_value: 999 }
    }
  )pb");
  RawData raw_y = ParseTextProtoOrDie(R"pb(
    args { arg { name: "a" str_value: "y" } }
  )pb");
  TraceEvent keep_x = ParseTextProtoOrDie(R"pb(
    device_id: 1 name: "keep"
  )pb");
  keep_x.set_raw_data(raw_x.SerializeAsString());
  TraceEvent drop_x = keep_x;
  drop_x.set_name("drop");
  TraceEvent keep_y = keep_x;
  keep_y.set_raw_data(raw_y.SerializeAsString());

  TraceFilterConfig config = ParseTextProtoOrDie(R"pb(
    trace_event_filters:
    [ { field_name: "name" regex_value: "^keep" op_id: OP_REGEX }]
    trace_event_arg_filters:
    [ { field_name: "a" str_value: "x" op_id: OP_EQ }]
  )pb");
  TraceFilterMatcher matcher(trace, config);
  EXPECT_TRUE(matcher.Match(keep_x));
  // Rejected by the event filter before raw_data is decoded.
  EXPECT_FALSE(matcher.Match(drop_x));
  // Rejected by the arg filter.
  EXPECT_FALSE(matcher.Match(keep_y));

  config.set_negation(true);
  TraceFilterMatcher negated_matcher(trace, config);
  EXPECT_FALSE(negated_matcher.Match(keep_x));
  EXPECT_TRUE(negated_matcher.Match(drop_x));
  EXPECT_TRUE(negated_matcher.Match(keep_y));

  // Top-level negation with only arg filters.
  config.clear_trace_event_filters();
  TraceFilterMatcher negated_arg_matcher(trace, config);
  EXPECT_FALSE(negated_arg_matcher.Match(keep_x));
  EXPECT_FALSE(negated_arg_matcher.Match(drop_x));
  EXPECT_TRUE(negated_arg_matcher.Match(keep_y));
}

TEST(TraceFilterMatcherTest, InternedStackFrameArgsStripPrefix) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: { name: "device_0" device_id: 1 }
    }
    name_table { key: 1 value: "@@fusion.1 = f32[8] fusion(p0)" }
    name_table { key: 2 value: "@@ROOT add = f32[8] add(a, b)" }
    name_table { key: 3 value: "@@not_a_stack_frame_value" }
  )pb");
  RawData raw = ParseTextProtoOrDie(R"pb(
    args {
      arg { name: "long_name" ref_value: 1 }
      arg { name: "hlo_text" ref_value: 2 }
      arg { name: "other" ref_value: 3 }
    }
  )pb");
  TraceEvent event = ParseTextProtoOrDie(R"pb(
    device_id: 1 name: "fusion.1"
  )pb");
  event.set_raw_data(raw.SerializeAsString());

  TraceFilterConfig config = ParseTextProtoOrDie(R"pb(
    trace_event_arg_filters:
    [ {
      field_name: "long_name"
      str_value: "fusion.1 = f32[8] fusion(p0)"
      op_id: OP_EQ
    }
      , { field_name: "hlo_text" regex_value: "^ROOT add" op_id: OP_REGEX }
      , {
        field_name: "other"
        str_value: "@@not_a_stack_frame_value"
        op_id: OP_EQ
      }]
  )pb");
  TraceFilterMatcher matcher(trace, config);
  EXPECT_TRUE(matcher.Match(event));
}

TEST(TraceFilterMatcherTest, IgnoreDurationFiltersTest) {
  Trace trace = ParseTextProtoOrDie(R"pb(
    devices {
      key: 1
      value: {
        name: "device_0"
        device_id: 1
        resources {
          key: 1
          value: { name: "r1" resource_id: 1 }
        }
      }
    }
  )pb");
  TraceEvent matching_name_long = ParseTextProtoOrDie(
      R"pb(
        device_id: 1 resource_id: 1 name: "phased_op" duration_ps: 500
      )pb");
  TraceEvent other_name_short = ParseTextProtoOrDie(
      R"pb(
        device_id: 1 resource_id: 1 name: "other_op" duration_ps: 200
      )pb");

  // Strips duration filters while keeping name/device/resource filters.
  TraceFilterConfig min_max_and_name = ParseTextProtoOrDie(R"pb(
    device_regexes: [ "device_0" ]
    trace_event_filters:
    [ { field_name: "duration" op_id: OP_GE double_value: 0.0000001 }
      , { field_name: "duration" op_id: OP_LT double_value: 0.0000003 }
      , { field_name: "name" op_id: OP_REGEX regex_value: "phased" }]
  )pb");
  TraceFilterMatcher relaxed_matcher(trace,
                                     IgnoreDurationFilters(min_max_and_name));
  EXPECT_TRUE(relaxed_matcher.Match(matching_name_long));
  EXPECT_FALSE(relaxed_matcher.Match(other_name_short));

  // A negated config with a duration filter relaxes to match everything.
  TraceFilterConfig negated_with_duration = min_max_and_name;
  negated_with_duration.set_negation(true);
  TraceFilterMatcher negated_relaxed(
      trace, IgnoreDurationFilters(negated_with_duration));
  EXPECT_TRUE(negated_relaxed.Match(matching_name_long));
  EXPECT_TRUE(negated_relaxed.Match(other_name_short));

  // A negated config without duration filters keeps its negation and filters.
  TraceFilterConfig negated_name_only = ParseTextProtoOrDie(R"pb(
    trace_event_filters:
    [ { field_name: "name" op_id: OP_REGEX regex_value: "phased" }]
    negation: true
  )pb");
  TraceFilterMatcher negated_kept(trace,
                                  IgnoreDurationFilters(negated_name_only));
  EXPECT_FALSE(negated_kept.Match(matching_name_long));
  EXPECT_TRUE(negated_kept.Match(other_name_short));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
