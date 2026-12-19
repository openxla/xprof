#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event_parser.h"

#include <emscripten/val.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "tsl/platform/fingerprint.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/application.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

using ::testing::ElementsAre;
using ::testing::Field;

emscripten::val ParseJson(const std::string& json_str) {
  return emscripten::val::global("JSON").call<emscripten::val>(
      "parse", emscripten::val(json_str));
}

std::vector<std::string> GetEntryNames(const FlameChartTimelineData& data) {
  std::vector<std::string> names;
  names.reserve(data.total_events());
  for (size_t i = 0; i < data.total_events(); ++i) {
    names.emplace_back(data.GetEntryName(i));
  }
  return names;
}

TEST(TraceEventParserTest, CompleteEventWithFlowInArray) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "consumer_op",
        "pid": 1,
        "tid": 2,
        "ts": 100.0,
        "dur": 50.0,
        "flow_in": ["123", "456"]
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_EQ(result.flame_events[0].name, "consumer_op");

  ASSERT_EQ(result.flow_events.size(), 2);
  EXPECT_EQ(result.flow_events[0].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flow_events[0].id, "123");
  EXPECT_EQ(result.flow_events[0].flow_id, 123);
  EXPECT_EQ(result.flow_events[0].name, "consumer_op");
  EXPECT_DOUBLE_EQ(result.flow_events[0].ts, 100.0);

  EXPECT_EQ(result.flow_events[1].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flow_events[1].id, "456");
  EXPECT_EQ(result.flow_events[1].flow_id, 456);
  EXPECT_EQ(result.flow_events[1].name, "consumer_op");
  EXPECT_DOUBLE_EQ(result.flow_events[1].ts, 100.0);
}

TEST(TraceEventParserTest, CompleteEventWithFlowOutArray) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "producer_op",
        "pid": 1,
        "tid": 2,
        "ts": 50.0,
        "dur": 30.0,
        "flow_out": ["789"]
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_EQ(result.flame_events[0].name, "producer_op");

  ASSERT_EQ(result.flow_events.size(), 1);
  EXPECT_EQ(result.flow_events[0].ph, Phase::kFlowStart);
  EXPECT_EQ(result.flow_events[0].id, "789");
  EXPECT_EQ(result.flow_events[0].flow_id, 789);
  EXPECT_EQ(result.flow_events[0].name, "producer_op");
  EXPECT_DOUBLE_EQ(result.flow_events[0].ts, 50.0);
}

TEST(TraceEventParserTest, CompleteEventWithBothFlowInAndFlowOutArrays) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "step_op",
        "pid": 1,
        "tid": 2,
        "ts": 120.0,
        "dur": 40.0,
        "flow_in": ["123"],
        "flow_out": ["789"]
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_EQ(result.flame_events[0].name, "step_op");

  ASSERT_EQ(result.flow_events.size(), 2);
  EXPECT_EQ(result.flow_events[0].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flow_events[0].id, "123");
  EXPECT_EQ(result.flow_events[0].flow_id, 123);
  EXPECT_EQ(result.flow_events[0].name, "step_op");

  EXPECT_EQ(result.flow_events[1].ph, Phase::kFlowStart);
  EXPECT_EQ(result.flow_events[1].id, "789");
  EXPECT_EQ(result.flow_events[1].flow_id, 789);
  EXPECT_EQ(result.flow_events[1].name, "step_op");
}

TEST(TraceEventParserTest, FlowEventsWithNumericFlowIds) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "numeric_flow_op",
        "pid": 1,
        "tid": 2,
        "ts": 100.0,
        "dur": 50.0,
        "flow_in": [123, 456],
        "flow_out": [789]
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  ASSERT_EQ(result.flow_events.size(), 3);
  EXPECT_EQ(result.flow_events[0].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flow_events[0].id, "123");
  EXPECT_EQ(result.flow_events[0].flow_id, 123);
  EXPECT_EQ(result.flow_events[1].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flow_events[1].id, "456");
  EXPECT_EQ(result.flow_events[1].flow_id, 456);
  EXPECT_EQ(result.flow_events[2].ph, Phase::kFlowStart);
  EXPECT_EQ(result.flow_events[2].id, "789");
  EXPECT_EQ(result.flow_events[2].flow_id, 789);
}

TEST(TraceEventParserTest, CompleteEventWithBooleanFlowFlagsAndId) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "bool_flow_op",
        "pid": 1,
        "tid": 2,
        "id": "555",
        "ts": 100.0,
        "dur": 50.0,
        "flow_in": true,
        "flow_out": true
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  ASSERT_EQ(result.flow_events.size(), 2);
  EXPECT_EQ(result.flow_events[0].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flow_events[0].id, "555");
  EXPECT_EQ(result.flow_events[0].flow_id, 555);
  EXPECT_EQ(result.flow_events[1].ph, Phase::kFlowStart);
  EXPECT_EQ(result.flow_events[1].id, "555");
  EXPECT_EQ(result.flow_events[1].flow_id, 555);
}

TEST(TraceEventParserTest, CompleteEventWithBooleanFlowFlagsAndNumericBindId) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "bind_id_flow_op",
        "pid": 1,
        "tid": 2,
        "bind_id": 777,
        "ts": 100.0,
        "dur": 50.0,
        "flow_in": true,
        "flow_out": true
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_TRUE(result.flame_events[0].id.empty());
  EXPECT_EQ(result.flame_events[0].flow_id, 0);

  ASSERT_EQ(result.flow_events.size(), 2);
  EXPECT_EQ(result.flow_events[0].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flow_events[0].id, "777");
  EXPECT_EQ(result.flow_events[0].flow_id, 777);
  EXPECT_EQ(result.flow_events[1].ph, Phase::kFlowStart);
  EXPECT_EQ(result.flow_events[1].id, "777");
  EXPECT_EQ(result.flow_events[1].flow_id, 777);
}

TEST(TraceEventParserTest, EdgeCaseEmptyFlowArrays) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "empty_flow_op",
        "pid": 1,
        "tid": 2,
        "ts": 100.0,
        "dur": 50.0,
        "flow_in": [],
        "flow_out": []
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserTest, EdgeCaseFlowInWithoutMatchingFlowOut) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "consumer_only_op",
        "pid": 1,
        "tid": 2,
        "ts": 200.0,
        "dur": 50.0,
        "flow_in": ["unmatched_999"]
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  ASSERT_EQ(result.flow_events.size(), 1);
  EXPECT_EQ(result.flow_events[0].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flow_events[0].id, "unmatched_999");
  EXPECT_EQ(result.flow_events[0].flow_id, tsl::Fingerprint64("unmatched_999"));
}

TEST(TraceEventParserTest, AsyncBeginEndSetsIsAsyncAndClampsDuration) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "b",
        "name": "async_op",
        "pid": 1,
        "tid": 2,
        "id": 100,
        "ts": 10.0,
        "args": {"begin_k": "begin_v"}
      },
      {
        "ph": "e",
        "name": "async_op",
        "pid": 1,
        "tid": 2,
        "id": 100,
        "ts": 25.0,
        "args": {"end_k": "end_v"}
      },
      {
        "ph": "b",
        "name": "inverted_async_op",
        "pid": 1,
        "tid": 2,
        "id": 200,
        "ts": 50.0
      },
      {
        "ph": "e",
        "name": "inverted_async_op",
        "pid": 1,
        "tid": 2,
        "id": 200,
        "ts": 30.0
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 2);
  EXPECT_EQ(result.flame_events[0].ph, Phase::kComplete);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 10.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 15.0);
  EXPECT_EQ(result.flame_events[0].args.at("begin_k"), "begin_v");
  EXPECT_EQ(result.flame_events[0].args.at("end_k"), "end_v");

  EXPECT_EQ(result.flame_events[1].ph, Phase::kComplete);
  EXPECT_TRUE(result.flame_events[1].is_async);
  EXPECT_DOUBLE_EQ(result.flame_events[1].ts, 50.0);
  EXPECT_DOUBLE_EQ(result.flame_events[1].dur, 0.0);
}

TEST(TraceEventParserTest, ZeroDurationAsyncEventCompletedAndEmitted) {
  // A Begin/End pair sharing a timestamp is a valid zero-duration async event.
  // The trailing End has no open Begin left, so it must not emit a second
  // event.
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "b",
        "name": "zero_dur_op",
        "pid": 1,
        "tid": 2,
        "id": 300,
        "ts": 40.0
      },
      {
        "ph": "e",
        "name": "zero_dur_op",
        "pid": 1,
        "tid": 2,
        "id": 300,
        "ts": 40.0
      },
      {
        "ph": "e",
        "name": "zero_dur_op",
        "pid": 1,
        "tid": 2,
        "id": 300,
        "ts": 40.0
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_EQ(result.flame_events[0].name, "zero_dur_op");
  EXPECT_EQ(result.flame_events[0].ph, Phase::kComplete);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 40.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 0.0);
}

TEST(TraceEventParserTest, AsyncAndFlowEventsWithHexAndSymbolicStringIds) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "b",
        "name": "hex_async_op",
        "pid": 1,
        "tid": 2,
        "id": "0x2a",
        "ts": 10.0
      },
      {
        "ph": "e",
        "name": "hex_async_op",
        "pid": 1,
        "tid": 2,
        "id": "0x2a",
        "ts": 20.0
      },
      {
        "ph": "b",
        "name": "sym_async_op",
        "pid": 1,
        "tid": 2,
        "bind_id": "async_req_1",
        "ts": 30.0
      },
      {
        "ph": "e",
        "name": "sym_async_op",
        "pid": 1,
        "tid": 2,
        "bind_id": "async_req_1",
        "ts": 45.0
      },
      {
        "ph": "s",
        "name": "hex_flow_start",
        "pid": 1,
        "tid": 2,
        "id": "0x2a",
        "ts": 10.0
      },
      {
        "ph": "f",
        "name": "sym_flow_end",
        "pid": 1,
        "tid": 2,
        "bind_id": "async_req_1",
        "ts": 45.0
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 4);
  EXPECT_EQ(result.flame_events[0].name, "hex_async_op");
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_EQ(result.flame_events[0].id, "0x2a");
  EXPECT_EQ(result.flame_events[0].flow_id, 42);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 10.0);

  EXPECT_EQ(result.flame_events[1].name, "sym_async_op");
  EXPECT_TRUE(result.flame_events[1].is_async);
  EXPECT_EQ(result.flame_events[1].id, "async_req_1");
  EXPECT_EQ(result.flame_events[1].flow_id, tsl::Fingerprint64("async_req_1"));
  EXPECT_DOUBLE_EQ(result.flame_events[1].dur, 15.0);

  EXPECT_EQ(result.flame_events[2].ph, Phase::kFlowStart);
  EXPECT_EQ(result.flame_events[2].id, "0x2a");
  EXPECT_EQ(result.flame_events[2].flow_id, 42);

  EXPECT_EQ(result.flame_events[3].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flame_events[3].id, "async_req_1");
  EXPECT_EQ(result.flame_events[3].flow_id, tsl::Fingerprint64("async_req_1"));
}

TEST(TraceEventParserTest, ArgsFormattingAndNumericCategory) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "kernel_op",
        "pid": 1,
        "tid": 2,
        "ts": 100.0,
        "dur": 20.0,
        "cat": 12,
        "args": {
          "int_val": 42,
          "float_val": 3.5,
          "bool_true": true,
          "bool_false": false,
          "kernel_details": {"occupancy": 1}
        }
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  const TraceEvent& ev = result.flame_events[0];
  EXPECT_EQ(ev.category, tsl::profiler::ContextType::kTpuLaunch);
  EXPECT_EQ(ev.args.at("int_val"), "42");
  EXPECT_EQ(ev.args.at("float_val"), "3.5");
  EXPECT_EQ(ev.args.at("bool_true"), "true");
  EXPECT_EQ(ev.args.at("bool_false"), "false");
  EXPECT_EQ(ev.args.at("kernel_details"), "{\"occupancy\":1}");
}

TEST(TraceEventParserTest, DeprecatedInstantPhaseEmittedToFlameEvents) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "I",
        "name": "deprecated_instant_op",
        "pid": 1,
        "tid": 2,
        "ts": 100.0
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_EQ(result.flame_events[0].ph, Phase::kInstantDeprecated);
  EXPECT_EQ(result.flame_events[0].name, "deprecated_instant_op");
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 100.0);
}

TEST(TraceEventParserTest, ZeroFlowAndAsyncIdsArePreserved) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "b",
        "name": "zero_async_num",
        "pid": 1,
        "tid": 2,
        "id": 0,
        "ts": 10.0
      },
      {
        "ph": "e",
        "name": "zero_async_num",
        "pid": 1,
        "tid": 2,
        "id": 0,
        "ts": 25.0
      },
      {
        "ph": "s",
        "name": "zero_flow_start",
        "pid": 1,
        "tid": 2,
        "id": 0,
        "ts": 10.0
      },
      {
        "ph": "f",
        "name": "zero_flow_end",
        "pid": 1,
        "tid": 2,
        "id": "0",
        "ts": 25.0
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 3);
  EXPECT_EQ(result.flame_events[0].name, "zero_async_num");
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_EQ(result.flame_events[0].flow_id, 0);
  EXPECT_TRUE(result.flame_events[0].has_flow_id);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 15.0);

  EXPECT_EQ(result.flame_events[1].ph, Phase::kFlowStart);
  EXPECT_EQ(result.flame_events[1].flow_id, 0);
  EXPECT_TRUE(result.flame_events[1].has_flow_id);

  EXPECT_EQ(result.flame_events[2].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flame_events[2].flow_id, 0);
  EXPECT_TRUE(result.flame_events[2].has_flow_id);
}

TEST(TraceEventParserTest,
     ConcurrentAsyncEventsWithSamePidAndIdDifferentNamesDoNotCollide) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "b",
        "name": "op_a",
        "pid": 1,
        "tid": 2,
        "id": 42,
        "ts": 10.0
      },
      {
        "ph": "b",
        "name": "op_b",
        "pid": 1,
        "tid": 2,
        "id": 42,
        "ts": 15.0
      },
      {
        "ph": "e",
        "name": "op_a",
        "pid": 1,
        "tid": 2,
        "id": 42,
        "ts": 30.0
      },
      {
        "ph": "e",
        "name": "op_b",
        "pid": 1,
        "tid": 2,
        "id": 42,
        "ts": 50.0
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 2);
  EXPECT_EQ(result.flame_events[0].name, "op_a");
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 10.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 20.0);

  EXPECT_EQ(result.flame_events[1].name, "op_b");
  EXPECT_DOUBLE_EQ(result.flame_events[1].ts, 15.0);
  EXPECT_DOUBLE_EQ(result.flame_events[1].dur, 35.0);
}

TEST(TraceEventParserTest, CounterEventParsesEventStats) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "C",
        "name": "COUNT_MXU_BUSY_0",
        "pid": 1,
        "event_stats": "percentage",
        "entries": [[10.0, 25.0], [20.0, 75.0]]
      },
      {
        "ph": "C",
        "name": "Uncategorized Counter",
        "pid": 1,
        "entries": [[10.0, 1.0], [20.0, 2.0]]
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.counter_events.size(), 2);
  EXPECT_EQ(result.counter_events[0].name, "COUNT_MXU_BUSY_0");
  EXPECT_EQ(result.counter_events[0].event_stats, "percentage");
  ASSERT_EQ(result.counter_events[0].timestamps.size(), 2);
  EXPECT_DOUBLE_EQ(result.counter_events[0].timestamps[0], 10.0);
  EXPECT_DOUBLE_EQ(result.counter_events[0].timestamps[1], 20.0);
  ASSERT_EQ(result.counter_events[0].values.size(), 2);
  EXPECT_DOUBLE_EQ(result.counter_events[0].values[0], 25.0);
  EXPECT_DOUBLE_EQ(result.counter_events[0].values[1], 75.0);
  EXPECT_EQ(result.counter_events[1].name, "Uncategorized Counter");
  EXPECT_EQ(result.counter_events[1].event_stats, "");
}

TEST(TraceEventParserTest, CounterEventUnit) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {"ph": "C", "pid": 1, "name": "no unit", "entries": [[0, 1]]},
      {"ph": "C", "pid": 1, "name": "fraction", "unit": "fraction",
       "entries": [[0, 0.5]]},
      {"ph": "C", "pid": 1, "name": "bytes", "unit": "bytes",
       "entries": [[0, 1024]]},
      {"ph": "C", "pid": 1, "name": "unknown", "unit": "furlongs",
       "entries": [[0, 1]]},
      {"ph": "C", "pid": 1, "name": "not a string", "unit": 7,
       "entries": [[0, 1]]}
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  EXPECT_THAT(result.counter_events,
              ElementsAre(Field(&CounterEvent::unit, CounterUnit::kNone),
                          Field(&CounterEvent::unit, CounterUnit::kFraction),
                          Field(&CounterEvent::unit, CounterUnit::kBytes),
                          Field(&CounterEvent::unit, CounterUnit::kNone),
                          Field(&CounterEvent::unit, CounterUnit::kNone)));
}

TEST(TraceEventParserTest, CompleteEventWithIsAsyncFlag) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "async_op",
        "pid": 1,
        "tid": 2,
        "ts": 100.0,
        "dur": 50.0,
        "is_async": true
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_EQ(result.flame_events[0].name, "async_op");
  EXPECT_TRUE(result.flame_events[0].is_async);
}

TEST(TraceEventParserTest, CompleteEventWithoutIsAsyncFlagDefaultsToFalse) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "X",
        "name": "sync_op",
        "pid": 1,
        "tid": 2,
        "ts": 100.0,
        "dur": 50.0
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_EQ(result.flame_events[0].name, "sync_op");
  EXPECT_FALSE(result.flame_events[0].is_async);
}

TEST(TraceEventParserTest, LargeNumericFlowIdsAboveInt64MaxRemainDistinct) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "s",
        "name": "flow_start_large",
        "pid": 1,
        "tid": 2,
        "id": 9223372036854775808,
        "ts": 10.0
      },
      {
        "ph": "f",
        "name": "flow_end_larger",
        "pid": 1,
        "tid": 2,
        "bind_id": 9223372036854777856,
        "ts": 20.0
      },
      {
        "ph": "X",
        "name": "flow_array_task",
        "pid": 1,
        "tid": 2,
        "ts": 30.0,
        "dur": 10.0,
        "flow_out": [9223372036854775808],
        "flow_in": [9223372036854777856]
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 3);
  EXPECT_EQ(result.flame_events[0].flow_id, uint64_t{9223372036854775808ULL});
  EXPECT_EQ(result.flame_events[1].flow_id, uint64_t{9223372036854777856ULL});
  EXPECT_NE(result.flame_events[0].flow_id, result.flame_events[1].flow_id);

  ASSERT_EQ(result.flow_events.size(), 2);
  EXPECT_EQ(result.flow_events[0].ph, Phase::kFlowEnd);
  EXPECT_EQ(result.flow_events[0].flow_id, uint64_t{9223372036854777856ULL});
  EXPECT_EQ(result.flow_events[1].ph, Phase::kFlowStart);
  EXPECT_EQ(result.flow_events[1].flow_id, uint64_t{9223372036854775808ULL});
}

TEST(TraceEventParserTest,
     NegativeAndFractionalAndOutOfRangeNumericFlowIdsDoNotTriggerUb) {
  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "s",
        "name": "neg_numeric",
        "pid": 1,
        "tid": 2,
        "id": -5,
        "ts": 10.0
      },
      {
        "ph": "f",
        "name": "neg_string",
        "pid": 1,
        "tid": 2,
        "id": "-5",
        "ts": 20.0
      },
      {
        "ph": "s",
        "name": "fractional_num",
        "pid": 1,
        "tid": 2,
        "id": 1.5,
        "ts": 30.0
      },
      {
        "ph": "f",
        "name": "int_one",
        "pid": 1,
        "tid": 2,
        "id": 1,
        "ts": 40.0
      }
    ]
  })");

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  ASSERT_EQ(result.flame_events.size(), 4);
  EXPECT_TRUE(result.flame_events[0].has_flow_id);
  EXPECT_TRUE(result.flame_events[1].has_flow_id);
  EXPECT_EQ(result.flame_events[0].flow_id, result.flame_events[1].flow_id);
  EXPECT_EQ(result.flame_events[0].flow_id, ParseFlowIdString("-5"));

  EXPECT_TRUE(result.flame_events[2].has_flow_id);
  EXPECT_TRUE(result.flame_events[3].has_flow_id);
  EXPECT_EQ(result.flame_events[3].flow_id, 1u);
  EXPECT_NE(result.flame_events[2].flow_id, 1u);
  EXPECT_EQ(result.flame_events[2].flow_id, ParseFlowIdString("1.5"));
}

TEST(TraceEventParserTest, NonFiniteJsDoublesSafelyRejected) {
  emscripten::val global_obj = emscripten::val::global("Object");
  emscripten::val trace_events = emscripten::val::array();

  emscripten::val nan_event = global_obj.new_();
  nan_event.set("ph", std::string("s"));
  nan_event.set("name", std::string("nan_event"));
  nan_event.set("pid", 1);
  nan_event.set("tid", 2);
  nan_event.set("id", emscripten::val::global("NaN"));
  nan_event.set("ts", 10.0);
  trace_events.call<void>("push", nan_event);

  emscripten::val inf_event = global_obj.new_();
  inf_event.set("ph", std::string("f"));
  inf_event.set("name", std::string("inf_event"));
  inf_event.set("pid", 1);
  inf_event.set("tid", 2);
  inf_event.set("id", emscripten::val::global("Infinity"));
  inf_event.set("ts", 20.0);
  trace_events.call<void>("push", inf_event);

  emscripten::val trace_data = global_obj.new_();
  trace_data.set("traceEvents", trace_events);

  ParsedTraceEvents result =
      ParseTraceEvents(trace_data, emscripten::val::null());

  EXPECT_TRUE(result.flame_events.empty());
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserTest, ParseFlowIdStringCanonicalizationRules) {
  EXPECT_EQ(ParseFlowIdString("0"), 0u);
  EXPECT_EQ(ParseFlowIdString("42"), 42u);
  EXPECT_EQ(ParseFlowIdString("18446744073709551615"),
            std::numeric_limits<uint64_t>::max());

  EXPECT_EQ(ParseFlowIdString("0x2a"), 42u);
  EXPECT_EQ(ParseFlowIdString("0X2A"), 42u);
  EXPECT_EQ(ParseFlowIdString("0x0"), 0u);

  EXPECT_NE(ParseFlowIdString(" 42"), 42u);
  EXPECT_NE(ParseFlowIdString("+42"), 42u);
  EXPECT_NE(ParseFlowIdString("042"), 42u);
  EXPECT_NE(ParseFlowIdString("00"), 0u);
  EXPECT_NE(ParseFlowIdString("042"), ParseFlowIdString("42"));
  EXPECT_NE(ParseFlowIdString("00"), ParseFlowIdString("0"));

  EXPECT_NE(ParseFlowIdString("-5"), static_cast<uint64_t>(-5));
  EXPECT_EQ(ParseFlowIdString("-5"), tsl::Fingerprint64("-5"));
}

TEST(TraceEventParserTest,
     ParseAndProcessTraceEventsIgnoresStaleFilteredRefetchBeforeMutatingFlags) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(16);
  DataProvider data_provider;

  std::string events_json = R"({
    "fullTimespan": [0.0, 100.0],
    "traceEvents": [
      {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "P1"}},
      {"ph": "M", "name": "thread_name", "pid": 1, "tid": 10, "args": {"name": "T10"}})";
  for (int i = 0; i < 80; ++i) {
    events_json +=
        R"(,{"ph": "X", "name": "overview_op", "pid": 1, "tid": 10, "ts": )" +
        std::to_string(1000.0 + i * 100.0) + R"(, "dur": 50.0})";
  }
  events_json += "]}";
  emscripten::val overview_json = ParseJson(events_json);
  ParseAndProcessTraceEvents(overview_json, emscripten::val::null(),
                             data_provider, timeline);
  timeline.MarkCurrentDataAsFullOverview();
  ASSERT_TRUE(timeline.is_showing_full_overview());
  ASSERT_TRUE(timeline.is_compacted());
  ASSERT_FALSE(timeline.window_at_full_resolution());
  ASSERT_FALSE(timeline.full_trace_loaded());
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              ::testing::Contains("overview_op"));

  // Zoom in to start an in-flight refetch, then zoom out to restore overview.
  timeline.SetVisibleRange({1000.0, 2000.0}, /*animate=*/false);
  timeline.MaybeRequestData();
  timeline.SetVisibleRange({0.0, 100000.0}, /*animate=*/false);
  timeline.MaybeRequestData();
  ASSERT_TRUE(timeline.ShouldIgnoreStaleFilteredRefetch());

  emscripten::val stale_json = ParseJson(R"({
    "fullTimespan": [0.0, 100.0],
    "traceEvents": [
      {"ph": "X", "name": "stale_op", "pid": 1, "tid": 10, "ts": 1500.0, "dur": 50.0}
    ]
  })");
  emscripten::val stale_range = emscripten::val::array();
  stale_range.set(0, 1.0);
  stale_range.set(1, 2.0);
  timeline.set_is_incremental_loading(true);
  ParseAndProcessTraceEvents(stale_json, stale_range, data_provider, timeline);

  EXPECT_FALSE(timeline.is_incremental_loading());
  EXPECT_TRUE(timeline.is_showing_full_overview());
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.window_at_full_resolution());
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              ::testing::Not(::testing::Contains("stale_op")));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              ::testing::Contains("overview_op"));
}

TEST(TraceEventParserTest,
     ParseAndProcessTraceEventsRespectsFullFidelityModeWithAndWithoutUrlRange) {
  const std::string trace_json_str = R"({
    "fullTimespan": [0.0, 10.0],
    "traceEvents": [
      {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "P1"}},
      {"ph": "M", "name": "thread_name", "pid": 1, "tid": 10,
       "args": {"name": "T10"}},
      {"ph": "X", "name": "op_1", "pid": 1, "tid": 10,
       "ts": 1000.0, "dur": 500.0}
    ]
  })";
  ColorPalette palette = ColorPalette::Default();

  // Initial load in full_fidelity_mode without a URL range marks the full
  // trace loaded and uncompacted.
  {
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    timeline.set_full_fidelity_mode(true);
    DataProvider data_provider;
    ParseAndProcessTraceEvents(ParseJson(trace_json_str),
                               emscripten::val::null(), data_provider,
                               timeline);
    EXPECT_TRUE(timeline.full_trace_loaded());
    EXPECT_FALSE(timeline.is_compacted());
    EXPECT_TRUE(timeline.window_at_full_resolution());
  }

  // Initial load in full_fidelity_mode with an explicit URL range represents a
  // partial window, so full_trace_loaded remains false while the window stays
  // uncompacted and at full resolution.
  {
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    timeline.set_full_fidelity_mode(true);
    DataProvider data_provider;
    emscripten::val url_range = emscripten::val::array();
    url_range.set(0, 1.0);
    url_range.set(1, 2.0);
    ParseAndProcessTraceEvents(ParseJson(trace_json_str), url_range,
                               data_provider, timeline);
    EXPECT_FALSE(timeline.full_trace_loaded());
    EXPECT_FALSE(timeline.is_compacted());
    EXPECT_TRUE(timeline.window_at_full_resolution());
  }
}

TEST(TraceEventParserTest,
     EmbindGetProcessNamesReturnsFullProcessNamesAndResets) {
  DataProvider& provider = Application::Instance().data_provider();
  provider.Reset();

  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "M",
        "name": "process_name",
        "pid": 1,
        "tid": 0,
        "args": {"name": "hostNameA /device:TPU:0"}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 2,
        "tid": 0,
        "args": {"name": "hostNameB"}
      }
    ]
  })");
  ParsedTraceEvents parsed =
      ParseTraceEvents(trace_data, emscripten::val::null());
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  provider.ProcessTraceEvents(parsed, timeline);

  emscripten::val dp = emscripten::val::module_property("application")
                           .call<emscripten::val>("instance")
                           .call<emscripten::val>("dataProvider");
  emscripten::val names = dp.call<emscripten::val>("getProcessNames");
  emscripten::val keys =
      emscripten::val::global("Object").call<emscripten::val>("keys", names);

  EXPECT_EQ(keys["length"].as<int>(), 2);
  EXPECT_EQ(names["1"].as<std::string>(), "hostNameA /device:TPU:0");
  EXPECT_EQ(names["2"].as<std::string>(), "hostNameB");

  dp.call<void>("reset");
  emscripten::val names_after_reset =
      dp.call<emscripten::val>("getProcessNames");
  emscripten::val keys_after_reset =
      emscripten::val::global("Object").call<emscripten::val>(
          "keys", names_after_reset);
  EXPECT_EQ(keys_after_reset["length"].as<int>(), 0);
}

TEST(TraceEventParserTest,
     EmbindGetProcessNamesTrimsAndExcludesEmptyAndSyntheticNames) {
  DataProvider& provider = Application::Instance().data_provider();
  provider.Reset();

  emscripten::val trace_data = ParseJson(R"({
    "traceEvents": [
      {
        "ph": "M",
        "name": "process_name",
        "pid": 1,
        "tid": 0,
        "args": {"name": "hostNameA /device:TPU:0"}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 2,
        "tid": 0,
        "args": {"name": "hostNameB"}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 3,
        "tid": 0,
        "args": {"name": "Host CPUs"}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 4,
        "tid": 0,
        "args": {"name": "Async XLA Ops"}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 5,
        "tid": 0,
        "args": {"name": "Async Workers"}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 6,
        "tid": 0,
        "args": {"name": "Data motion layers utilization"}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 7,
        "tid": 0,
        "args": {"name": "/device:TPU:0"}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 8,
        "tid": 0,
        "args": {"name": "/host:CPU"}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 9,
        "tid": 0,
        "args": {"name": " /device:TPU:1 "}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 10,
        "tid": 0,
        "args": {"name": "   "}
      },
      {
        "ph": "M",
        "name": "process_name",
        "pid": 11,
        "tid": 0,
        "args": {"name": " Async XLA Ops "}
      }
    ]
  })");
  ParsedTraceEvents parsed =
      ParseTraceEvents(trace_data, emscripten::val::null());
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  provider.ProcessTraceEvents(parsed, timeline);

  emscripten::val dp = emscripten::val::module_property("application")
                           .call<emscripten::val>("instance")
                           .call<emscripten::val>("dataProvider");
  emscripten::val names = dp.call<emscripten::val>("getProcessNames");
  emscripten::val keys =
      emscripten::val::global("Object").call<emscripten::val>("keys", names);

  EXPECT_EQ(keys["length"].as<int>(), 6);
  EXPECT_EQ(names["1"].as<std::string>(), "hostNameA /device:TPU:0");
  EXPECT_EQ(names["2"].as<std::string>(), "hostNameB");
  EXPECT_EQ(names["3"].as<std::string>(), "Host CPUs");
  EXPECT_EQ(names["7"].as<std::string>(), "/device:TPU:0");
  EXPECT_EQ(names["8"].as<std::string>(), "/host:CPU");
  EXPECT_EQ(names["9"].as<std::string>(), "/device:TPU:1");

  dp.call<void>("reset");
}
}  // namespace
}  // namespace traceviewer
