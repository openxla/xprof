#include "xprof/convert/trace_viewer/trace_events_util.h"

#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include "xla/tsl/profiler/utils/timespan.h"
#include "plugin/xprof/protobuf/trace_events.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::tsl::profiler::Timespan;

TEST(ExpandTraceSpanTest, EmptyTraceSetsBounds) {
  Trace trace;
  ExpandTraceSpan(Timespan::FromEndPoints(10, 20), &trace);
  EXPECT_EQ(trace.min_timestamp_ps(), 10);
  EXPECT_EQ(trace.max_timestamp_ps(), 20);
}

TEST(ExpandTraceSpanTest, LargerSpanExpandsBounds) {
  Trace trace;
  trace.set_min_timestamp_ps(10);
  trace.set_max_timestamp_ps(20);
  ExpandTraceSpan(Timespan::FromEndPoints(5, 25), &trace);
  EXPECT_EQ(trace.min_timestamp_ps(), 5);
  EXPECT_EQ(trace.max_timestamp_ps(), 25);
  ExpandTraceSpan(
      Timespan::FromEndPoints(5, std::numeric_limits<uint64_t>::max() / 2),
      &trace);
  EXPECT_EQ(trace.min_timestamp_ps(), 5);
  EXPECT_EQ(trace.max_timestamp_ps(), std::numeric_limits<uint64_t>::max() / 2);
}

TEST(ExpandTraceSpanTest, SmallerSpanDoesNotChangeBounds) {
  Trace trace;
  trace.set_min_timestamp_ps(10);
  trace.set_max_timestamp_ps(20);
  ExpandTraceSpan(Timespan::FromEndPoints(12, 18), &trace);
  EXPECT_EQ(trace.min_timestamp_ps(), 10);
  EXPECT_EQ(trace.max_timestamp_ps(), 20);
}

TEST(ExpandTraceSpanTest, BadTimestampsAreIgnored) {
  Trace trace;
  trace.set_min_timestamp_ps(10);
  trace.set_max_timestamp_ps(20);
  ExpandTraceSpan(
      Timespan::FromEndPoints(5, 1 + std::numeric_limits<uint64_t>::max() / 2),
      &trace);
  EXPECT_EQ(trace.min_timestamp_ps(), 5);
  EXPECT_EQ(trace.max_timestamp_ps(), 20);
  // This will become
  // [std::numeric_limits<uint64_t>::max(),std::numeric_limits<uint64_t>::max()].
  // (end_time must be >= start_time)
  ExpandTraceSpan(
      Timespan::FromEndPoints(1 + std::numeric_limits<uint64_t>::max() / 2, 25),
      &trace);
  EXPECT_EQ(trace.min_timestamp_ps(), 5);
  EXPECT_EQ(trace.max_timestamp_ps(), 20);
}

TEST(IsCounterEventTest, EventWithoutResourceOrFlowIsCounterEvent) {
  TraceEvent counter;
  counter.set_name("State");
  TraceEvent complete;
  complete.set_resource_id(1);
  TraceEvent async;
  async.set_name("State");
  async.set_flow_id(1);

  EXPECT_TRUE(IsCounterEvent(counter));
  EXPECT_FALSE(IsCounterEvent(complete));
  EXPECT_FALSE(IsCounterEvent(async));
}

TEST(CounterHoldDurationPsTest, ReturnsHoldDurationOfEvent) {
  TraceEvent held;
  held.set_counter_hold_duration_ps(250);
  const TraceEvent not_held;

  EXPECT_EQ(CounterHoldDurationPs(held), 250);
  EXPECT_EQ(CounterHoldDurationPs(not_held), 0);
}

TEST(CounterHoldDurationPsTest, NegativeHoldDurationIsNoHold) {
  TraceEvent event;
  event.set_counter_hold_duration_ps(-1);

  EXPECT_EQ(CounterHoldDurationPs(event), 0);
}

TEST(SetCounterHoldDurationPsTest, SetsHoldDurationOfEvent) {
  TraceEvent event;

  SetCounterHoldDurationPs(250, &event);

  EXPECT_EQ(event.counter_hold_duration_ps(), 250);
}

TEST(SetCounterHoldDurationPsTest, NoDurationClearsHoldDuration) {
  TraceEvent event;
  event.set_counter_hold_duration_ps(250);

  SetCounterHoldDurationPs(0, &event);

  EXPECT_FALSE(event.has_counter_hold_duration_ps());
}

TEST(SetCounterHoldDurationPsTest, DurationAboveLongestOneIsLongestOne) {
  TraceEvent event;

  // `counter_hold_duration_ps` is signed. A duration that it cannot represent
  // must not become a negative one, which is no hold.
  SetCounterHoldDurationPs(std::numeric_limits<uint64_t>::max(), &event);

  EXPECT_EQ(event.counter_hold_duration_ps(),
            std::numeric_limits<int64_t>::max());
}

TEST(TraceEventsComparatorTest, OrdersEventsThatAreOtherwiseEqualBySerial) {
  TraceEvent first;
  first.set_timestamp_ps(100);
  first.set_device_id(1);
  first.set_name("State");
  TraceEvent second = first;
  second.set_serial(1);

  EXPECT_TRUE(TraceEventsComparator()(&first, &second));
  EXPECT_FALSE(TraceEventsComparator()(&second, &first));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
