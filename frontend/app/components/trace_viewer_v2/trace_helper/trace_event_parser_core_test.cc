#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event_parser_core.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {
namespace {

TEST(TraceEventParserCoreTest, ProcessMetadata) {
  // Input setup: A process with explicit sort_index=5 and a thread with
  // explicit sort_index=3.
  xprof::TraceDataResponse response;

  auto* process = response.mutable_metadata()->add_processes();
  process->set_id(1);
  process->set_name("Main Process");
  process->set_sort_index(5);

  auto* thread = process->add_threads();
  thread->set_id(10);
  thread->set_name("Worker Thread");
  thread->set_sort_index(3);

  ParsedTraceEvents result;
  ProcessMetadataEvents(response, result);

  // Expectation: Both process and thread emit their respective name and
  // sort_index metadata events.
  ASSERT_EQ(result.flame_events.size(), 4);

  EXPECT_EQ(result.flame_events[0].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[0].pid, 1);
  EXPECT_EQ(result.flame_events[0].name, kProcessName);
  EXPECT_EQ(result.flame_events[0].args.at(std::string(kName)), "Main Process");

  EXPECT_EQ(result.flame_events[1].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[1].pid, 1);
  EXPECT_EQ(result.flame_events[1].name, kProcessSortIndex);
  EXPECT_EQ(result.flame_events[1].args.at(std::string(kSortIndex)), "5");

  EXPECT_EQ(result.flame_events[2].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[2].pid, 1);
  EXPECT_EQ(result.flame_events[2].tid, 10);
  EXPECT_EQ(result.flame_events[2].name, kThreadName);
  EXPECT_EQ(result.flame_events[2].args.at(std::string(kName)),
            "Worker Thread");

  EXPECT_EQ(result.flame_events[3].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[3].pid, 1);
  EXPECT_EQ(result.flame_events[3].tid, 10);
  EXPECT_EQ(result.flame_events[3].name, kThreadSortIndex);
  EXPECT_EQ(result.flame_events[3].args.at(std::string(kSortIndex)), "3");
}

TEST(TraceEventParserCoreTest, ProcessMetadataDefaultSortIndexEmitted) {
  // Input setup: Process and thread with sort_index explicitly set to 0.
  xprof::TraceDataResponse response;

  auto* process = response.mutable_metadata()->add_processes();
  process->set_id(2);
  process->set_name("Default Process");
  process->set_sort_index(0);

  auto* thread = process->add_threads();
  thread->set_id(20);
  thread->set_name("Default Thread");
  thread->set_sort_index(0);

  ParsedTraceEvents result;
  ProcessMetadataEvents(response, result);

  // Expectation: A sort_index of 0 is explicitly emitted as "0" rather than
  // omitted, allowing track ordering at index 0.
  ASSERT_EQ(result.flame_events.size(), 4);

  EXPECT_EQ(result.flame_events[0].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[0].pid, 2);
  EXPECT_EQ(result.flame_events[0].name, kProcessName);
  EXPECT_EQ(result.flame_events[0].args.at(std::string(kName)),
            "Default Process");

  EXPECT_EQ(result.flame_events[1].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[1].pid, 2);
  EXPECT_EQ(result.flame_events[1].name, kProcessSortIndex);
  EXPECT_EQ(result.flame_events[1].args.at(std::string(kSortIndex)), "0");

  EXPECT_EQ(result.flame_events[2].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[2].pid, 2);
  EXPECT_EQ(result.flame_events[2].tid, 20);
  EXPECT_EQ(result.flame_events[2].name, kThreadName);
  EXPECT_EQ(result.flame_events[2].args.at(std::string(kName)),
            "Default Thread");

  EXPECT_EQ(result.flame_events[3].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[3].pid, 2);
  EXPECT_EQ(result.flame_events[3].tid, 20);
  EXPECT_EQ(result.flame_events[3].name, kThreadSortIndex);
  EXPECT_EQ(result.flame_events[3].args.at(std::string(kSortIndex)), "0");
}

TEST(TraceEventParserCoreTest, ProcessMetadataUnsetSortIndexNotEmitted) {
  // Input setup: Process and thread with names but no sort_index set on proto.
  xprof::TraceDataResponse response;

  auto* process = response.mutable_metadata()->add_processes();
  process->set_id(2);
  process->set_name("Unindexed Process");

  auto* thread = process->add_threads();
  thread->set_id(20);
  thread->set_name("Unindexed Thread");

  ParsedTraceEvents result;
  ProcessMetadataEvents(response, result);

  // Expectation: Only name metadata events are emitted; no sort_index events.
  ASSERT_EQ(result.flame_events.size(), 2);

  EXPECT_EQ(result.flame_events[0].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[0].pid, 2);
  EXPECT_EQ(result.flame_events[0].name, kProcessName);
  EXPECT_EQ(result.flame_events[0].args.at(std::string(kName)),
            "Unindexed Process");

  EXPECT_EQ(result.flame_events[1].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[1].pid, 2);
  EXPECT_EQ(result.flame_events[1].tid, 20);
  EXPECT_EQ(result.flame_events[1].name, kThreadName);
  EXPECT_EQ(result.flame_events[1].args.at(std::string(kName)),
            "Unindexed Thread");
}

TEST(TraceEventParserCoreTest, ProcessMetadataMixedThreadsSortIndex) {
  // Input setup: Process with sort_index=10 and four threads with varying
  // sort_index configurations:
  // - Thread 100: sort_index=5
  // - Thread 200: sort_index=0
  // - Thread 300: sort_index=20
  // - Thread 400: sort_index unset
  xprof::TraceDataResponse response;

  auto* process = response.mutable_metadata()->add_processes();
  process->set_id(1);
  process->set_name("Process 1");
  process->set_sort_index(10);

  // Thread 1: sort_index > 0
  auto* thread1 = process->add_threads();
  thread1->set_id(100);
  thread1->set_name("Thread 100");
  thread1->set_sort_index(5);

  // Thread 2: sort_index == 0 (explicitly set)
  auto* thread2 = process->add_threads();
  thread2->set_id(200);
  thread2->set_name("Thread 200");
  thread2->set_sort_index(0);

  // Thread 3: sort_index > 0
  auto* thread3 = process->add_threads();
  thread3->set_id(300);
  thread3->set_name("Thread 300");
  thread3->set_sort_index(20);

  // Thread 4: sort_index NOT set
  auto* thread4 = process->add_threads();
  thread4->set_id(400);
  thread4->set_name("Thread 400");

  ParsedTraceEvents result;
  ProcessMetadataEvents(response, result);

  // Expectation: All four threads emit name events, but only threads with
  // explicit sort_index set (threads 100, 200, 300) emit sort_index events.
  ASSERT_EQ(result.flame_events.size(), 9);

  EXPECT_EQ(result.flame_events[0].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[0].pid, 1);
  EXPECT_EQ(result.flame_events[0].name, kProcessName);
  EXPECT_EQ(result.flame_events[0].args.at(std::string(kName)), "Process 1");

  EXPECT_EQ(result.flame_events[1].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[1].pid, 1);
  EXPECT_EQ(result.flame_events[1].name, kProcessSortIndex);
  EXPECT_EQ(result.flame_events[1].args.at(std::string(kSortIndex)), "10");

  EXPECT_EQ(result.flame_events[2].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[2].pid, 1);
  EXPECT_EQ(result.flame_events[2].tid, 100);
  EXPECT_EQ(result.flame_events[2].name, kThreadName);
  EXPECT_EQ(result.flame_events[2].args.at(std::string(kName)), "Thread 100");

  EXPECT_EQ(result.flame_events[3].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[3].pid, 1);
  EXPECT_EQ(result.flame_events[3].tid, 100);
  EXPECT_EQ(result.flame_events[3].name, kThreadSortIndex);
  EXPECT_EQ(result.flame_events[3].args.at(std::string(kSortIndex)), "5");

  EXPECT_EQ(result.flame_events[4].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[4].pid, 1);
  EXPECT_EQ(result.flame_events[4].tid, 200);
  EXPECT_EQ(result.flame_events[4].name, kThreadName);
  EXPECT_EQ(result.flame_events[4].args.at(std::string(kName)), "Thread 200");

  EXPECT_EQ(result.flame_events[5].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[5].pid, 1);
  EXPECT_EQ(result.flame_events[5].tid, 200);
  EXPECT_EQ(result.flame_events[5].name, kThreadSortIndex);
  EXPECT_EQ(result.flame_events[5].args.at(std::string(kSortIndex)), "0");

  EXPECT_EQ(result.flame_events[6].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[6].pid, 1);
  EXPECT_EQ(result.flame_events[6].tid, 300);
  EXPECT_EQ(result.flame_events[6].name, kThreadName);
  EXPECT_EQ(result.flame_events[6].args.at(std::string(kName)), "Thread 300");

  EXPECT_EQ(result.flame_events[7].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[7].pid, 1);
  EXPECT_EQ(result.flame_events[7].tid, 300);
  EXPECT_EQ(result.flame_events[7].name, kThreadSortIndex);
  EXPECT_EQ(result.flame_events[7].args.at(std::string(kSortIndex)), "20");

  EXPECT_EQ(result.flame_events[8].ph, Phase::kMetadata);
  EXPECT_EQ(result.flame_events[8].pid, 1);
  EXPECT_EQ(result.flame_events[8].tid, 400);
  EXPECT_EQ(result.flame_events[8].name, kThreadName);
  EXPECT_EQ(result.flame_events[8].args.at(std::string(kName)), "Thread 400");
}

TEST(TraceEventParserCoreTest, ProcessCompleteEvents) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");            // index 0
  response.add_interned_strings("compute_op");  // index 1
  response.add_interned_strings("Tpu Launch");  // index 2

  auto* series = response.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(2);

  series->add_deltas(1000000);     // 1 us
  series->add_durations(5000000);  // 5 us
  series->add_name_refs(1);        // "compute_op"
  auto* meta1 = series->add_event_metadata();
  meta1->set_serial(123);

  series->add_deltas(2000000);     // +2 us = 3 us absolute
  series->add_durations(3000000);  // 3 us
  series->add_name_refs(1);
  auto* meta2 = series->add_event_metadata();
  meta2->set_flow_id(999);
  meta2->set_flow_category(2);  // "TpuLaunch"
  meta2->set_serial(124);

  ParsedTraceEvents result;
  ProcessCompleteEvents(response, result);

  ASSERT_EQ(result.flame_events.size(), 2);

  EXPECT_EQ(result.flame_events[0].ph, Phase::kComplete);
  EXPECT_EQ(result.flame_events[0].pid, 1);
  EXPECT_EQ(result.flame_events[0].tid, 2);
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 1.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 5.0);
  EXPECT_EQ(result.flame_events[0].name, "compute_op");
  EXPECT_EQ(result.flame_events[0].event_id,
            GenerateEventId("compute_op", 1.0, 5.0));
  EXPECT_TRUE(result.flame_events[0].has_serial);
  EXPECT_EQ(result.flame_events[0].serial, 123);

  EXPECT_EQ(result.flame_events[1].ph, Phase::kComplete);
  EXPECT_DOUBLE_EQ(result.flame_events[1].ts, 3.0);
  EXPECT_DOUBLE_EQ(result.flame_events[1].dur, 3.0);
  EXPECT_EQ(result.flame_events[1].event_id,
            GenerateEventId("compute_op", 3.0, 3.0));
  EXPECT_TRUE(result.flame_events[1].has_serial);
  EXPECT_EQ(result.flame_events[1].serial, 124);
  EXPECT_EQ(result.flame_events[1].flow_id, 999);
  EXPECT_EQ(result.flame_events[1].category,
            tsl::profiler::ContextType::kTpuLaunch);
}

TEST(TraceEventParserCoreTest, ProcessCounterEvents) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("MemoryUsage");

  auto* series = response.add_counter_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_name_ref(0);

  series->add_deltas(1000000);  // 1 us
  series->add_event_metadata()->set_counter_value_double(100.5);

  series->add_deltas(2000000);  // +2 us = 3 us
  series->add_event_metadata()->set_counter_value_double(50.2);

  ParsedTraceEvents result;
  ProcessCounterEvents(response, result);

  ASSERT_EQ(result.counter_events.size(), 1);
  const auto& counter = result.counter_events[0];
  EXPECT_EQ(counter.pid, 1);
  EXPECT_EQ(counter.name, "MemoryUsage");

  ASSERT_EQ(counter.timestamps.size(), 2);
  EXPECT_DOUBLE_EQ(counter.timestamps[0], 1.0);
  EXPECT_DOUBLE_EQ(counter.timestamps[1], 3.0);

  ASSERT_EQ(counter.values.size(), 2);
  EXPECT_DOUBLE_EQ(counter.values[0], 100.5);
  EXPECT_DOUBLE_EQ(counter.values[1], 50.2);

  EXPECT_DOUBLE_EQ(counter.min_value, 50.2);
  EXPECT_DOUBLE_EQ(counter.max_value, 100.5);
  EXPECT_EQ(counter.event_stats, "");
}

TEST(TraceEventParserCoreTest, ProcessCounterEventsWithEventStatsRef) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("MemoryUsage");
  response.add_interned_strings("MiB");

  auto* series = response.add_counter_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_name_ref(0);
  series->mutable_metadata()->set_event_stats_ref(1);

  series->add_deltas(1000000);  // 1 us
  series->add_event_metadata()->set_counter_value_double(100.5);

  ParsedTraceEvents result;
  ProcessCounterEvents(response, result);

  ASSERT_EQ(result.counter_events.size(), 1);
  const auto& counter = result.counter_events[0];
  EXPECT_EQ(counter.pid, 1);
  EXPECT_EQ(counter.name, "MemoryUsage");
  EXPECT_EQ(counter.event_stats, "MiB");
}

TEST(TraceEventParserCoreTest,
     ProcessCounterEventsWithOutOfBoundsEventStatsRef) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("MemoryUsage");

  auto* series = response.add_counter_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_name_ref(0);
  series->mutable_metadata()->set_event_stats_ref(999);

  series->add_deltas(1000000);  // 1 us
  series->add_event_metadata()->set_counter_value_double(100.5);

  ParsedTraceEvents result;
  ProcessCounterEvents(response, result);

  ASSERT_EQ(result.counter_events.size(), 1);
  const auto& counter = result.counter_events[0];
  EXPECT_EQ(counter.pid, 1);
  EXPECT_EQ(counter.name, "MemoryUsage");
  EXPECT_EQ(counter.event_stats, "");
}

TEST(TraceEventParserCoreTest, ProcessAsyncEventsWithDuration) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("async_op");

  auto* series = response.add_async_events();
  series->mutable_metadata()->set_name_ref(0);
  series->mutable_metadata()->set_process_id(1);

  series->add_deltas(1000000);     // 1 us
  series->add_durations(5000000);  // 5 us

  auto* meta = series->add_event_metadata();
  meta->set_flow_id(500);
  meta->set_serial(42);
  meta->set_group_id(99);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_EQ(result.flame_events[0].ph, Phase::kComplete);
  EXPECT_EQ(result.flame_events[0].pid, 1);
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 1.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 5.0);
  EXPECT_EQ(result.flame_events[0].name, "async_op");
  EXPECT_EQ(result.flame_events[0].event_id,
            GenerateEventId("async_op", 1.0, 5.0));
  EXPECT_TRUE(result.flame_events[0].id.empty());
  EXPECT_EQ(result.flame_events[0].flow_id, 500);
  EXPECT_TRUE(result.flame_events[0].has_flow_id);
  EXPECT_TRUE(result.flame_events[0].has_serial);
  EXPECT_EQ(result.flame_events[0].serial, 42);
  EXPECT_TRUE(result.flame_events[0].has_group_id);
  EXPECT_EQ(result.flame_events[0].group_id, 99);
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserCoreTest, ProcessAsyncEventsBeginEndPair) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("dma_transfer");

  auto* series = response.add_async_events();
  series->mutable_metadata()->set_name_ref(0);
  series->mutable_metadata()->set_process_id(1);

  series->add_deltas(1000000);  // 1 us
  series->add_durations(0);     // 0 duration -> part of Pair
  auto* meta1 = series->add_event_metadata();
  meta1->set_flow_id(777);
  meta1->set_serial(101);

  series->add_deltas(4000000);  // +4 us = 5 us absolute
  series->add_durations(0);
  auto* meta2 = series->add_event_metadata();
  meta2->set_flow_id(777);
  meta2->set_serial(102);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_EQ(result.flame_events[0].ph, Phase::kComplete);
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 1.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 4.0);
  EXPECT_EQ(result.flame_events[0].name, "dma_transfer");
  EXPECT_EQ(result.flame_events[0].event_id,
            GenerateEventId("dma_transfer", 1.0, 4.0));
  EXPECT_TRUE(result.flame_events[0].id.empty());
  EXPECT_EQ(result.flame_events[0].flow_id, 777);
  EXPECT_TRUE(result.flame_events[0].has_flow_id);
  EXPECT_TRUE(result.flame_events[0].has_serial);
  EXPECT_EQ(result.flame_events[0].serial, 101);
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserCoreTest, ProcessAsyncEventsWithoutFlowIdOrMetadata) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("async_no_meta");

  xprof::TraceEventSeries* series = response.add_async_events();
  series->mutable_metadata()->set_name_ref(0);
  series->mutable_metadata()->set_process_id(1);

  // Event 0: pre-paired async event (dur > 0) with flow_id == 0 in metadata.
  series->add_deltas(1000000);
  series->add_durations(2000000);
  xprof::TraceEventMetadata* meta = series->add_event_metadata();
  meta->set_flow_id(0);
  meta->set_serial(7);

  // Event 1: pre-paired async event (dur > 0) with omitted event_metadata.
  series->add_deltas(3000000);
  series->add_durations(1500000);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  ASSERT_EQ(result.flame_events.size(), 2u);
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 1.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 2.0);
  EXPECT_FALSE(result.flame_events[0].has_flow_id);
  EXPECT_TRUE(result.flame_events[0].has_serial);
  EXPECT_EQ(result.flame_events[0].serial, 7);
  EXPECT_DOUBLE_EQ(result.flame_events[1].ts, 4.0);
  EXPECT_DOUBLE_EQ(result.flame_events[1].dur, 1.5);
  EXPECT_FALSE(result.flame_events[1].has_flow_id);
  EXPECT_TRUE(result.flame_events[1].has_serial);
  EXPECT_EQ(result.flame_events[1].serial, 0);
}

TEST(TraceEventParserCoreTest, GenerateEventIdTest) {
  // Stable hashing: Identical inputs produce the same ID
  EventId id1 = GenerateEventId("event_a", 10.123456, 5.654321);
  EventId id2 = GenerateEventId("event_a", 10.123456, 5.654321);
  EXPECT_EQ(id1, id2);

  // Floating point precision normalization:
  // e.g. 10.123456 vs 10.123456000000001 (very close floats)
  // They should round to the same picosecond and yield the same ID.
  EventId id_approx =
      GenerateEventId("event_a", 10.123456000000001, 5.6543210000000004);
  EXPECT_EQ(id1, id_approx);

  // Different inputs produce different IDs
  EventId id_diff_name = GenerateEventId("event_b", 10.123456, 5.654321);
  EXPECT_NE(id1, id_diff_name);

  EventId id_diff_ts = GenerateEventId("event_a", 10.123457, 5.654321);
  EXPECT_NE(id1, id_diff_ts);

  EventId id_diff_dur = GenerateEventId("event_a", 10.123456, 5.654322);
  EXPECT_NE(id1, id_diff_dur);
}

TEST(TraceEventParserCoreTest, GenerateEventIdExactValues) {
  const EventId base = GenerateEventId("test_event", 1.0, 2.0);
  EXPECT_EQ(base, 16168300061312540288ULL);
  const EventId diff_name = GenerateEventId("test_event_2", 1.0, 2.0);
  const EventId diff_ts = GenerateEventId("test_event", 1.5, 2.0);
  const EventId diff_dur = GenerateEventId("test_event", 1.0, 2.5);
  EXPECT_NE(base, diff_name);
  EXPECT_NE(base, diff_ts);
  EXPECT_NE(base, diff_dur);
  EXPECT_NE(diff_name, diff_ts);
  EXPECT_NE(diff_ts, diff_dur);
}

TEST(TraceEventParserCoreTest, ProcessAsyncEventsWithDurationSetsFlowMetadata) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("async_transfer");

  auto* series = response.add_async_events();
  series->mutable_metadata()->set_name_ref(0);
  series->mutable_metadata()->set_process_id(1);

  series->add_deltas(1000000);     // 1 us
  series->add_durations(3000000);  // 3 us

  auto* meta = series->add_event_metadata();
  meta->set_flow_id(888);
  meta->set_serial(42);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_TRUE(result.flame_events[0].id.empty());
  EXPECT_EQ(result.flame_events[0].flow_id, 888);
  EXPECT_TRUE(result.flame_events[0].has_flow_id);
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserCoreTest, ProcessAsyncEventsBeginEndSetsFlowMetadata) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("async_transfer_pair");

  auto* series = response.add_async_events();
  series->mutable_metadata()->set_name_ref(0);
  series->mutable_metadata()->set_process_id(1);

  series->add_deltas(1000000);  // 1 us
  series->add_durations(0);     // Begin event
  auto* meta1 = series->add_event_metadata();
  meta1->set_flow_id(999);
  meta1->set_serial(10);

  series->add_deltas(2000000);  // +2 us = 3 us
  series->add_durations(0);     // End event
  auto* meta2 = series->add_event_metadata();
  meta2->set_flow_id(999);
  meta2->set_serial(11);
  meta2->set_group_id(77);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_TRUE(result.flame_events[0].id.empty());
  EXPECT_EQ(result.flame_events[0].flow_id, 999);
  EXPECT_TRUE(result.flame_events[0].has_flow_id);
  EXPECT_EQ(result.flame_events[0].name, "async_transfer_pair");
  EXPECT_TRUE(result.flame_events[0].has_group_id);
  EXPECT_EQ(result.flame_events[0].group_id, 77);
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserCoreTest,
     ProcessAsyncEventsBeginEndWithoutFlowIdDoesNotEmitFlowEvent) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("async_transfer_pair_no_flow");

  auto* series = response.add_async_events();
  series->mutable_metadata()->set_name_ref(0);
  series->mutable_metadata()->set_process_id(1);

  series->add_deltas(1000000);  // 1 us
  series->add_durations(0);     // Begin event
  auto* meta1 = series->add_event_metadata();
  meta1->set_serial(20);

  series->add_deltas(2000000);  // +2 us = 3 us
  series->add_durations(0);     // End event
  auto* meta2 = series->add_event_metadata();
  meta2->set_serial(21);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_TRUE(result.flame_events[0].id.empty());
  EXPECT_FALSE(result.flame_events[0].has_flow_id);
  EXPECT_FALSE(result.flame_events[0].has_group_id);
  EXPECT_EQ(result.flame_events[0].args.find("group_id"),
            result.flame_events[0].args.end());
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserCoreTest,
     ProcessAsyncEventsUnclosedZeroFlowIdCleanedUpAcrossChunks) {
  absl::flat_hash_map<AsyncEventKey, TraceEvent> open_async_events;

  // Chunk 1: Unclosed zero-duration event without flow_id.
  xprof::TraceDataResponse chunk1;
  chunk1.add_interned_strings("uncorrelated_async");
  auto* series1 = chunk1.add_async_events();
  series1->mutable_metadata()->set_name_ref(0);
  series1->mutable_metadata()->set_process_id(1);
  series1->add_deltas(1000000);  // 1 us
  series1->add_durations(0);
  series1->add_event_metadata()->set_serial(10);

  ParsedTraceEvents result1;
  ProcessAsyncEvents(chunk1, result1, &open_async_events);
  EXPECT_TRUE(open_async_events.empty());
  EXPECT_TRUE(result1.flame_events.empty());

  // Chunk 2: Another unclosed zero-duration event without flow_id with the
  // same name; must not pair with Chunk 1's unclosed event.
  xprof::TraceDataResponse chunk2;
  chunk2.add_interned_strings("uncorrelated_async");
  auto* series2 = chunk2.add_async_events();
  series2->mutable_metadata()->set_name_ref(0);
  series2->mutable_metadata()->set_process_id(1);
  series2->add_deltas(4000000);  // 4 us
  series2->add_durations(0);
  series2->add_event_metadata()->set_serial(11);

  ParsedTraceEvents result2;
  ProcessAsyncEvents(chunk2, result2, &open_async_events);
  EXPECT_TRUE(open_async_events.empty());
  EXPECT_TRUE(result2.flame_events.empty());
}

TEST(TraceEventParserCoreTest, ProcessAsyncEventsMultiChunk) {
  absl::flat_hash_map<AsyncEventKey, TraceEvent> open_async_events;

  // Chunk 1: Contains Only Async Begin (duration = 0, flow_id = 777)
  xprof::TraceDataResponse chunk1;
  chunk1.add_interned_strings("cross_chunk_dma");
  auto* series1 = chunk1.add_async_events();
  series1->mutable_metadata()->set_name_ref(0);
  series1->mutable_metadata()->set_process_id(1);
  series1->add_deltas(2000000);  // 2 us
  series1->add_durations(0);
  auto* meta1 = series1->add_event_metadata();
  meta1->set_flow_id(777);
  meta1->set_serial(101);

  ParsedTraceEvents result1;
  ProcessAsyncEvents(chunk1, result1, &open_async_events);

  // Begin event stays in open_async_events; nothing emitted yet.
  EXPECT_TRUE(result1.flame_events.empty());
  EXPECT_EQ(open_async_events.size(), 1);

  // Chunk 2: Uses a different interned string index for "cross_chunk_dma" to
  // verify pairing uses the resolved event name rather than name_ref.
  xprof::TraceDataResponse chunk2;
  chunk2.add_interned_strings("other_string");
  chunk2.add_interned_strings("cross_chunk_dma");
  auto* series2 = chunk2.add_async_events();
  series2->mutable_metadata()->set_name_ref(1);
  series2->mutable_metadata()->set_process_id(1);
  series2->add_deltas(10000000);  // 10 us
  series2->add_durations(0);
  auto* meta2 = series2->add_event_metadata();
  meta2->set_flow_id(777);
  meta2->set_serial(102);
  meta2->set_group_id(55);

  ParsedTraceEvents result2;
  ProcessAsyncEvents(chunk2, result2, &open_async_events);

  EXPECT_TRUE(open_async_events.empty());
  ASSERT_EQ(result2.flame_events.size(), 1);
  EXPECT_EQ(result2.flame_events[0].ph, Phase::kComplete);
  EXPECT_TRUE(result2.flame_events[0].is_async);
  EXPECT_EQ(result2.flame_events[0].name, "cross_chunk_dma");
  EXPECT_DOUBLE_EQ(result2.flame_events[0].ts, 2.0);
  EXPECT_DOUBLE_EQ(result2.flame_events[0].dur, 8.0);
  EXPECT_TRUE(result2.flame_events[0].has_group_id);
  EXPECT_EQ(result2.flame_events[0].group_id, 55);
  EXPECT_TRUE(result2.flame_events[0].has_flow_id);
  EXPECT_EQ(result2.flame_events[0].flow_id, 777);
  EXPECT_TRUE(result2.flow_events.empty());
}

TEST(TraceEventParserCoreTest, ProcessAsyncEventsDuplicateFetchIgnored) {
  absl::flat_hash_map<AsyncEventKey, TraceEvent> open_async_events;

  // Chunk 1: Async Begin at 5 us
  xprof::TraceDataResponse chunk1;
  chunk1.add_interned_strings("dup_dma");
  auto* series1 = chunk1.add_async_events();
  series1->mutable_metadata()->set_name_ref(0);
  series1->mutable_metadata()->set_process_id(1);
  series1->add_deltas(5000000);  // 5 us
  series1->add_durations(0);
  series1->add_event_metadata()->set_flow_id(888);

  ParsedTraceEvents result1;
  ProcessAsyncEvents(chunk1, result1, &open_async_events);
  EXPECT_TRUE(result1.flame_events.empty());
  EXPECT_EQ(open_async_events.size(), 1);

  // Overlapping Chunk 2: Re-fetches the same Async Begin at 5 us
  ParsedTraceEvents result2;
  ProcessAsyncEvents(chunk1, result2, &open_async_events);
  EXPECT_TRUE(result2.flame_events.empty());
  EXPECT_EQ(open_async_events.size(), 1);

  // Chunk 3: Async End at 12 us
  xprof::TraceDataResponse chunk3;
  chunk3.add_interned_strings("dup_dma");
  auto* series3 = chunk3.add_async_events();
  series3->mutable_metadata()->set_name_ref(0);
  series3->mutable_metadata()->set_process_id(1);
  series3->add_deltas(12000000);  // 12 us
  series3->add_durations(0);
  series3->add_event_metadata()->set_flow_id(888);

  ParsedTraceEvents result3;
  ProcessAsyncEvents(chunk3, result3, &open_async_events);
  EXPECT_TRUE(open_async_events.empty());
  ASSERT_EQ(result3.flame_events.size(), 1);
  EXPECT_DOUBLE_EQ(result3.flame_events[0].ts, 5.0);
  EXPECT_DOUBLE_EQ(result3.flame_events[0].dur, 7.0);
}

TEST(TraceEventParserCoreTest,
     ProcessAsyncEventsZeroDurationPairInOneCallCompleted) {
  absl::flat_hash_map<AsyncEventKey, TraceEvent> open_async_events;

  // Two endpoints with the same key and timestamp in one call form a valid
  // zero-duration async event.
  xprof::TraceDataResponse response;
  response.add_interned_strings("zero_dur_dma");
  auto* series = response.add_async_events();
  series->mutable_metadata()->set_name_ref(0);
  series->mutable_metadata()->set_process_id(1);
  series->add_deltas(3000000);  // 3 us
  series->add_durations(0);
  series->add_event_metadata()->set_flow_id(444);
  series->add_deltas(0);  // +0 us = 3 us
  series->add_durations(0);
  series->add_event_metadata()->set_flow_id(444);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result, &open_async_events);

  EXPECT_TRUE(open_async_events.empty());
  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_EQ(result.flame_events[0].ph, Phase::kComplete);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_EQ(result.flame_events[0].name, "zero_dur_dma");
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 3.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 0.0);
}

TEST(TraceEventParserCoreTest, ProcessAsyncEventsOutOfOrderArrivalSwapped) {
  absl::flat_hash_map<AsyncEventKey, TraceEvent> open_async_events;

  // User pans left: later chunk (End at 20 us) arrives first
  xprof::TraceDataResponse later_chunk;
  later_chunk.add_interned_strings("reverse_dma");
  auto* series_late = later_chunk.add_async_events();
  series_late->mutable_metadata()->set_name_ref(0);
  series_late->mutable_metadata()->set_process_id(1);
  series_late->add_deltas(20000000);  // 20 us
  series_late->add_durations(0);
  series_late->add_event_metadata()->set_flow_id(999);

  ParsedTraceEvents result1;
  ProcessAsyncEvents(later_chunk, result1, &open_async_events);
  EXPECT_TRUE(result1.flame_events.empty());
  EXPECT_EQ(open_async_events.size(), 1);

  // Earlier chunk (Begin at 6 us) arrives second
  xprof::TraceDataResponse earlier_chunk;
  earlier_chunk.add_interned_strings("reverse_dma");
  auto* series_early = earlier_chunk.add_async_events();
  series_early->mutable_metadata()->set_name_ref(0);
  series_early->mutable_metadata()->set_process_id(1);
  series_early->add_deltas(6000000);  // 6 us
  series_early->add_durations(0);
  series_early->add_event_metadata()->set_flow_id(999);

  ParsedTraceEvents result2;
  ProcessAsyncEvents(earlier_chunk, result2, &open_async_events);
  EXPECT_TRUE(open_async_events.empty());
  ASSERT_EQ(result2.flame_events.size(), 1);
  EXPECT_DOUBLE_EQ(result2.flame_events[0].ts, 6.0);
  EXPECT_DOUBLE_EQ(result2.flame_events[0].dur, 14.0);
}

TEST(TraceEventParserCoreTest,
     ProcessAsyncEventsWithFlowIdAndCategoryStringInterning) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("async_transfer_interned");
  response.add_interned_strings("Tpu Stream");

  auto* series = response.add_async_events();
  series->mutable_metadata()->set_name_ref(0);
  series->mutable_metadata()->set_process_id(1);

  series->add_deltas(1000000);     // 1 us
  series->add_durations(5000000);  // 5 us (complete event)
  auto* meta = series->add_event_metadata();
  meta->set_flow_id(12345);
  meta->set_flow_category(1);  // references "Tpu Stream"
  meta->set_serial(100);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_TRUE(result.flame_events[0].id.empty());
  EXPECT_EQ(result.flame_events[0].flow_id, 12345);
  EXPECT_TRUE(result.flame_events[0].has_flow_id);
  EXPECT_EQ(result.flame_events[0].name, "async_transfer_interned");
  EXPECT_EQ(result.flame_events[0].category,
            tsl::profiler::ContextType::kTpuStream);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 5.0);
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserCoreTest, ProcessAsyncEventsMultipleSeriesWithFlowEvents) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("series_with_flow");
  response.add_interned_strings("series_without_flow");
  response.add_interned_strings("series_begin_end_flow");
  response.add_interned_strings("Tpu Launch");

  // Series 1: complete event with flow_id and flow_category
  auto* series1 = response.add_async_events();
  series1->mutable_metadata()->set_name_ref(0);
  series1->mutable_metadata()->set_process_id(1);
  series1->add_deltas(1000000);
  series1->add_durations(2000000);
  auto* meta1 = series1->add_event_metadata();
  meta1->set_flow_id(101);
  meta1->set_flow_category(3);  // "Tpu Launch"
  meta1->set_serial(1);

  // Series 2: complete event without flow_id
  auto* series2 = response.add_async_events();
  series2->mutable_metadata()->set_name_ref(1);
  series2->mutable_metadata()->set_process_id(1);
  series2->add_deltas(4000000);
  series2->add_durations(1000000);
  auto* meta2 = series2->add_event_metadata();
  meta2->set_serial(2);

  // Series 3: begin/end pair with flow_id
  auto* series3 = response.add_async_events();
  series3->mutable_metadata()->set_name_ref(2);
  series3->mutable_metadata()->set_process_id(1);
  series3->add_deltas(6000000);
  series3->add_durations(0);  // begin
  auto* meta3_1 = series3->add_event_metadata();
  meta3_1->set_flow_id(202);
  meta3_1->set_serial(3);

  series3->add_deltas(3000000);
  series3->add_durations(0);  // end
  auto* meta3_2 = series3->add_event_metadata();
  meta3_2->set_flow_id(202);
  meta3_2->set_serial(4);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  ASSERT_EQ(result.flame_events.size(), 3);
  EXPECT_TRUE(result.flow_events.empty());

  EXPECT_EQ(result.flame_events[0].flow_id, 101);
  EXPECT_TRUE(result.flame_events[0].has_flow_id);
  EXPECT_EQ(result.flame_events[0].name, "series_with_flow");
  EXPECT_EQ(result.flame_events[0].category,
            tsl::profiler::ContextType::kTpuLaunch);

  EXPECT_EQ(result.flame_events[1].flow_id, 0);
  EXPECT_FALSE(result.flame_events[1].has_flow_id);
  EXPECT_EQ(result.flame_events[1].name, "series_without_flow");

  EXPECT_EQ(result.flame_events[2].flow_id, 202);
  EXPECT_TRUE(result.flame_events[2].has_flow_id);
  EXPECT_EQ(result.flame_events[2].name, "series_begin_end_flow");
  EXPECT_EQ(result.flame_events[2].category,
            tsl::profiler::ContextType::kGeneric);
}

TEST(TraceEventParserCoreTest,
     ProcessAsyncEventsUnclosedZeroFlowIdDoesNotCollideAcrossSeries) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("series_1_unclosed");
  response.add_interned_strings("series_2_unclosed");

  xprof::TraceEventSeries* series1 = response.add_async_events();
  series1->mutable_metadata()->set_name_ref(0);
  series1->mutable_metadata()->set_process_id(1);
  series1->add_deltas(1000000);
  series1->add_durations(0);

  xprof::TraceEventSeries* series2 = response.add_async_events();
  series2->mutable_metadata()->set_name_ref(1);
  series2->mutable_metadata()->set_process_id(1);
  series2->add_deltas(4000000);
  series2->add_durations(0);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  EXPECT_TRUE(result.flame_events.empty());
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserCoreTest,
     ProcessCompleteAndAsyncEventsReservesExactFlameEventsCapacity) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("proc_0");
  response.add_interned_strings("sync_op");
  response.add_interned_strings("async_op");

  xprof::Process* process = response.mutable_metadata()->add_processes();
  process->set_id(1);
  process->set_name("Process 1");

  xprof::TraceEventSeries* complete_series = response.add_complete_events();
  complete_series->mutable_metadata()->set_process_id(1);
  complete_series->mutable_metadata()->set_thread_id(10);
  complete_series->mutable_metadata()->set_name_ref(1);
  for (int i = 0; i < 4; ++i) {
    complete_series->add_deltas(1000000);
    complete_series->add_durations(500000);
  }

  xprof::TraceEventSeries* async_series = response.add_async_events();
  async_series->mutable_metadata()->set_process_id(1);
  async_series->mutable_metadata()->set_name_ref(2);
  for (int i = 0; i < 3; ++i) {
    async_series->add_deltas(1000000);
    async_series->add_durations(500000);
    async_series->add_event_metadata()->set_flow_id(100 + i);
  }

  ParsedTraceEvents result;
  ProcessMetadataEvents(response, result);
  const size_t metadata_count = result.flame_events.size();
  ASSERT_EQ(metadata_count, 1u);

  ProcessCompleteEvents(response, result);
  const size_t expected_total = metadata_count + 4u + 3u;
  EXPECT_GE(result.flame_events.capacity(), expected_total);
  const TraceEvent* const data_ptr_before = result.flame_events.data();

  ProcessAsyncEvents(response, result);
  EXPECT_EQ(result.flame_events.size(), expected_total);
  EXPECT_GE(result.flame_events.capacity(), expected_total);
  EXPECT_EQ(result.flame_events.data(), data_ptr_before);
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserCoreTest,
     ProcessAsyncEventsSamePidAndFlowIdDifferentSeriesDoNotCollide) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("dma_ch0");
  response.add_interned_strings("dma_ch1");

  // Single series with per-event name_refs where two concurrent Begin/End pairs
  // share (pid = 1, flow_id = 777) on different async tracks ("dma_ch0" vs
  // "dma_ch1").
  xprof::TraceEventSeries* series = response.add_async_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_name_ref(0);

  // t = 1 us: Begin dma_ch0 (flow_id 777)
  series->add_deltas(1000000);
  series->add_durations(0);
  series->add_name_refs(0);
  series->add_event_metadata()->set_flow_id(777);

  // t = 2 us: Begin dma_ch1 (flow_id 777)
  series->add_deltas(1000000);
  series->add_durations(0);
  series->add_name_refs(1);
  series->add_event_metadata()->set_flow_id(777);

  // t = 5 us: End dma_ch0 (flow_id 777) -> dur = 4 us
  series->add_deltas(3000000);
  series->add_durations(0);
  series->add_name_refs(0);
  series->add_event_metadata()->set_flow_id(777);

  // t = 9 us: End dma_ch1 (flow_id 777) -> dur = 7 us
  series->add_deltas(4000000);
  series->add_durations(0);
  series->add_name_refs(1);
  series->add_event_metadata()->set_flow_id(777);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  ASSERT_EQ(result.flame_events.size(), 2u);
  EXPECT_EQ(result.flame_events[0].name, "dma_ch0");
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 1.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 4.0);
  EXPECT_EQ(result.flame_events[1].name, "dma_ch1");
  EXPECT_DOUBLE_EQ(result.flame_events[1].ts, 2.0);
  EXPECT_DOUBLE_EQ(result.flame_events[1].dur, 7.0);
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserCoreTest,
     ProcessCompleteEventsDecodesSparseMetadataRleGroupIdsAndHloRefs) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");           // 0
  response.add_interned_strings("op_plain");   // 1
  response.add_interned_strings("op_sparse");  // 2
  response.add_interned_strings("fusion.1");   // 3
  response.add_interned_strings("mod(1)");     // 4

  xprof::TraceEventSeries* series = response.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);
  series->add_deltas(1000000);
  series->add_durations(500000);
  series->add_name_refs(1);

  series->add_deltas(1000000);
  series->add_durations(500000);
  series->add_name_refs(2);
  series->add_event_metadata_indices(1);
  xprof::TraceEventMetadata* meta = series->add_event_metadata();
  meta->set_serial(42);
  meta->set_hlo_op_ref(3);
  meta->set_hlo_module_ref(4);

  series->add_group_id_run_values(-1);
  series->add_group_id_run_lengths(1);
  series->add_group_id_run_values(7);
  series->add_group_id_run_lengths(1);

  ParsedTraceEvents result;
  ProcessCompleteEvents(response, result);
  ASSERT_EQ(result.flame_events.size(), 2u);
  EXPECT_FALSE(result.flame_events[0].has_group_id);
  EXPECT_EQ(result.flame_events[0].serial, 0u);
  EXPECT_TRUE(result.flame_events[1].has_group_id);
  EXPECT_EQ(result.flame_events[1].group_id, 7);
  EXPECT_EQ(result.flame_events[1].serial, 42u);
  ASSERT_NE(result.flame_events[1].args.find("hlo_op"),
            result.flame_events[1].args.end());
  EXPECT_EQ(result.flame_events[1].args.at("hlo_op"), "fusion.1");
  ASSERT_NE(result.flame_events[1].args.find("hlo_module"),
            result.flame_events[1].args.end());
  EXPECT_EQ(result.flame_events[1].args.at("hlo_module"), "mod(1)");
}

TEST(TraceEventParserCoreTest,
     ProcessAsyncEventsDecodesSparseMetadataRleGroupIdsAndHloRefs) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");              // 0
  response.add_interned_strings("async_track");   // 1
  response.add_interned_strings("all_reduce");    // 2
  response.add_interned_strings("mod_async(2)");  // 3

  xprof::TraceEventSeries* series = response.add_async_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_name_ref(1);
  // Event 0: pre-paired async event (dur > 0) with sparse HLO refs
  series->add_deltas(1000000);
  series->add_durations(500000);
  series->add_event_metadata_indices(0);
  xprof::TraceEventMetadata* m0 = series->add_event_metadata();
  m0->set_serial(11);
  m0->set_hlo_op_ref(2);
  m0->set_hlo_module_ref(3);
  // Event 1 & 2: Begin/End pair (dur == 0) where End supplies serial and HLO
  series->add_deltas(1000000);
  series->add_durations(0);
  series->add_event_metadata_indices(1);
  xprof::TraceEventMetadata* m1 = series->add_event_metadata();
  m1->set_flow_id(99);
  series->add_deltas(500000);
  series->add_durations(0);
  series->add_event_metadata_indices(2);
  xprof::TraceEventMetadata* m2 = series->add_event_metadata();
  m2->set_flow_id(99);
  m2->set_serial(22);
  m2->set_hlo_op_ref(2);
  m2->set_hlo_module_ref(3);

  series->add_group_id_run_values(5);
  series->add_group_id_run_lengths(1);
  series->add_group_id_run_values(8);
  series->add_group_id_run_lengths(2);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);
  ASSERT_EQ(result.flame_events.size(), 2u);
  EXPECT_EQ(result.flame_events[0].group_id, 5);
  EXPECT_EQ(result.flame_events[0].serial, 11u);
  EXPECT_EQ(result.flame_events[0].args.at("hlo_op"), "all_reduce");
  EXPECT_EQ(result.flame_events[0].args.at("hlo_module"), "mod_async(2)");

  EXPECT_EQ(result.flame_events[1].group_id, 8);
  EXPECT_EQ(result.flame_events[1].serial, 22u);
  EXPECT_EQ(result.flame_events[1].args.at("hlo_op"), "all_reduce");
  EXPECT_EQ(result.flame_events[1].args.at("hlo_module"), "mod_async(2)");
}

TEST(TraceEventParserCoreTest,
     ProcessCompleteEventSeriesSliceDecodesOpenSpanPhasesAndFiltersRange) {
  constexpr uint64_t kDurationPhaseBeginBit = 1ULL << 61;
  constexpr uint64_t kDurationPhaseEndBit = 1ULL << 62;

  std::vector<std::string> interned = {"", "while_loop", "body_op", "late_op"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(10);

  // Event 0: open-span begin at 1000 us, partial duration 500 us.
  series.add_deltas(1000000000ULL);
  series.add_durations(500000000ULL | kDurationPhaseBeginBit);
  series.add_name_refs(1);
  series.add_event_metadata()->set_serial(10);

  // Event 1: complete event at 1100 us, duration 200 us.
  series.add_deltas(100000000ULL);
  series.add_durations(200000000ULL);
  series.add_name_refs(2);
  series.add_event_metadata()->set_serial(11);

  // Event 2: open-span end at 2500 us, full duration 1500 us.
  series.add_deltas(1400000000ULL);
  series.add_durations(1500000000ULL | kDurationPhaseEndBit);
  series.add_name_refs(1);
  series.add_event_metadata()->set_serial(12);

  // Event 3: complete event at 5000 us, duration 100 us (outside filter range).
  series.add_deltas(2500000000ULL);
  series.add_durations(100000000ULL);
  series.add_name_refs(3);
  series.add_event_metadata()->set_serial(13);

  ParsedTraceEvents sliced;
  uint64_t current_ts_ps = 0;
  const size_t step1 = ProcessCompleteEventSeriesSlice(series, interned, 0, 2,
                                                       current_ts_ps, sliced);
  EXPECT_EQ(step1, 2u);
  ASSERT_EQ(sliced.flame_events.size(), 2u);
  EXPECT_EQ(sliced.flame_events[0].ph, Phase::kDurationBegin);
  EXPECT_DOUBLE_EQ(sliced.flame_events[0].ts, 1000.0);
  EXPECT_DOUBLE_EQ(sliced.flame_events[0].dur, 500.0);
  EXPECT_EQ(sliced.flame_events[1].ph, Phase::kComplete);

  const size_t step2 = ProcessCompleteEventSeriesSlice(
      series, interned, 2, 2, current_ts_ps, sliced,
      std::make_pair(0ULL, 3000000000ULL));
  EXPECT_EQ(step2, 2u);
  ASSERT_EQ(sliced.flame_events.size(), 3u);
  EXPECT_EQ(sliced.flame_events[2].ph, Phase::kDurationEnd);
  EXPECT_DOUBLE_EQ(sliced.flame_events[2].ts, 2500.0);
  EXPECT_DOUBLE_EQ(sliced.flame_events[2].dur, 1500.0);
}

TEST(TraceEventParserCoreTest,
     ProcessCompleteEventSeriesSliceGrowsSharedBatchGeometrically) {
  // An incremental step appends one slice per series to the same batch.
  // Reserving exactly `size() + count` per slice would reallocate (and move
  // every buffered event) on nearly every call.
  constexpr size_t kNumSeries = 1000;
  const std::vector<std::string> interned = {"", "op"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(10);
  series.add_deltas(1000000ULL);
  series.add_durations(500000ULL);
  series.add_name_refs(1);

  ParsedTraceEvents batch;
  int reallocations = 0;
  for (size_t i = 0; i < kNumSeries; ++i) {
    const size_t capacity_before = batch.flame_events.capacity();
    uint64_t current_ts_ps = 0;
    ASSERT_EQ(ProcessCompleteEventSeriesSlice(series, interned, 0, 1,
                                              current_ts_ps, batch),
              1u);
    if (batch.flame_events.capacity() != capacity_before) ++reallocations;
  }

  EXPECT_EQ(batch.flame_events.size(), kNumSeries);
  // Geometric growth reallocates about log2(kNumSeries) = 10 times.
  EXPECT_LE(reallocations, 16);
}

TEST(TraceEventParserCoreTest,
     ProcessOverviewSampledSeriesSliceCoalescesDenseLeafBursts) {
  std::vector<std::string> interned = {"", "parent_step", "sc_sub_us_op"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(2);
  series.mutable_metadata()->set_thread_id(20);

  // Parent event covering [1000 us, 3000 us] (duration 2000 us).
  series.add_deltas(1000000000ULL);
  series.add_durations(2000000000ULL);
  series.add_name_refs(1);
  series.add_event_metadata()->set_serial(1);

  // 200 closely packed 0.5 us leaf events inside [1000 us, 1120 us].
  for (int i = 0; i < 200; ++i) {
    series.add_deltas(i == 0 ? 0ULL : 600000ULL);  // +0.6 us stride
    series.add_durations(500000ULL);               // 0.5 us duration
    series.add_name_refs(2);
    series.add_event_metadata()->set_serial(static_cast<uint32_t>(100 + i));
  }

  ParsedTraceEvents result;
  uint64_t current_ts_ps = 0;
  bool did_coalesce = false;
  const size_t processed = ProcessOverviewSampledSeriesSlice(
      series, interned, 0, static_cast<size_t>(series.deltas_size()),
      current_ts_ps, result, did_coalesce);

  EXPECT_EQ(processed, 201u);
  EXPECT_TRUE(did_coalesce);
  ASSERT_GT(result.flame_events.size(), 2u);
  EXPECT_LT(result.flame_events.size(), 150u);
  // Parent event is preserved intact at index 0.
  EXPECT_EQ(result.flame_events[0].name, "parent_step");
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 1000.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 2000.0);
  EXPECT_TRUE(result.flame_events[0].has_serial);
  EXPECT_EQ(result.flame_events[0].serial, 1u);
  bool saw_coalesced_burst = false;
  for (size_t i = 1; i < result.flame_events.size(); ++i) {
    if (result.flame_events[i].dur > 0.5) {
      saw_coalesced_burst = true;
      EXPECT_FALSE(result.flame_events[i].has_serial);
      EXPECT_EQ(result.flame_events[i].serial, 0u);
    }
  }
  EXPECT_TRUE(saw_coalesced_burst);
}

TEST(TraceEventParserCoreTest,
     ProcessOverviewSampledSeriesSliceCancelDoesNotSplitBursts) {
  // A parent [1000, 3000] us with 40 dense 0.5 us leaves every 0.6 us, with or
  // without a cancellation of another span between leaves 10 and 11, starting
  // in leaf 10. Returns the events other than the cancellation, as (name, ts,
  // dur).
  auto overview = [](bool with_cancel) {
    const std::vector<std::string> interned = {"", "parent_step", "leaf",
                                               "region"};
    xprof::TraceEventSeries series;
    series.mutable_metadata()->set_process_id(2);
    series.mutable_metadata()->set_thread_id(20);
    series.add_deltas(1000000000ULL);
    series.add_durations(2000000000ULL);
    series.add_name_refs(1);
    series.add_event_metadata();
    for (int i = 0; i < 40; ++i) {
      if (with_cancel && i == 11) {
        // 0.3 us after leaf 10 starts, before it ends: leaf 10 still doesn't
        // enclose the next event laid out.
        series.add_deltas(300000ULL);
        series.add_durations(100000000ULL | (1ULL << 61) | (1ULL << 62));
        series.add_name_refs(3);
        series.add_event_metadata();
        series.add_deltas(300000ULL);
      } else {
        series.add_deltas(i == 0 ? 0ULL : 600000ULL);
      }
      series.add_durations(500000ULL);
      series.add_name_refs(2);
      series.add_event_metadata();
    }
    ParsedTraceEvents result;
    uint64_t ts_ps = 0;
    bool did_coalesce = false;
    EXPECT_EQ(
        ProcessOverviewSampledSeriesSlice(
            series, interned, 0, static_cast<size_t>(series.deltas_size()),
            ts_ps, result, did_coalesce),
        static_cast<size_t>(series.deltas_size()));
    EXPECT_TRUE(did_coalesce);
    std::vector<std::tuple<std::string, double, double>> events;
    int cancels = 0;
    for (const TraceEvent& ev : result.flame_events) {
      if (ev.ph == Phase::kDurationCancel) {
        ++cancels;
        EXPECT_EQ(ev.name, "region");
        continue;
      }
      events.emplace_back(std::string(ev.name), ev.ts, ev.dur);
    }
    EXPECT_EQ(cancels, with_cancel ? 1 : 0);
    std::sort(events.begin(), events.end());
    return events;
  };
  EXPECT_EQ(overview(/*with_cancel=*/true), overview(/*with_cancel=*/false));
}

TEST(TraceEventParserCoreTest,
     SeriesSliceApisSetFlowIdWithoutDuplicatingFlowEvents) {
  // A flow ID with the high bit set must round-trip without sign issues.
  constexpr uint32_t kFlowId = 0x80000001u;
  std::vector<std::string> interned = {"", "op_a", "op_b", "TF Executor"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(10);

  // Event 0: flow-carrying complete event at 1 us, duration 2 us.
  series.add_deltas(1000000ULL);
  series.add_durations(2000000ULL);
  series.add_name_refs(1);
  xprof::TraceEventMetadata* flow_meta = series.add_event_metadata();
  flow_meta->set_flow_id(kFlowId);
  flow_meta->set_flow_category(3);
  flow_meta->set_serial(5);

  // Event 1: complete event without a flow at 6 us, duration 1 us.
  series.add_deltas(5000000ULL);
  series.add_durations(1000000ULL);
  series.add_name_refs(2);
  series.add_event_metadata()->set_serial(6);

  ParsedTraceEvents sliced;
  uint64_t sliced_ts_ps = 0;
  EXPECT_EQ(ProcessCompleteEventSeriesSlice(series, interned, 0, 2,
                                            sliced_ts_ps, sliced),
            2u);
  ASSERT_EQ(sliced.flame_events.size(), 2u);
  EXPECT_EQ(sliced.flame_events[0].flow_id, kFlowId);
  EXPECT_TRUE(sliced.flame_events[0].has_flow_id);
  EXPECT_TRUE(sliced.flame_events[0].id.empty());
  EXPECT_EQ(sliced.flame_events[0].category,
            tsl::profiler::ContextType::kTfExecutor);
  EXPECT_FALSE(sliced.flame_events[1].has_flow_id);
  EXPECT_TRUE(sliced.flow_events.empty());

  ParsedTraceEvents overview;
  uint64_t overview_ts_ps = 0;
  bool did_coalesce = false;
  EXPECT_EQ(ProcessOverviewSampledSeriesSlice(
                series, interned, 0, 2, overview_ts_ps, overview, did_coalesce),
            2u);
  EXPECT_FALSE(did_coalesce);
  ASSERT_EQ(overview.flame_events.size(), 2u);
  EXPECT_EQ(overview.flame_events[0].flow_id, kFlowId);
  EXPECT_TRUE(overview.flame_events[0].has_flow_id);
  EXPECT_TRUE(overview.flame_events[0].id.empty());
  EXPECT_FALSE(overview.flame_events[1].has_flow_id);
  EXPECT_TRUE(overview.flow_events.empty());
}

TEST(TraceEventParserCoreTest,
     ProcessAsyncEventSeriesPairsByFlowIdWithoutDuplicatingFlowEvents) {
  std::vector<std::string> interned = {"", "dma"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(2);
  series.mutable_metadata()->set_name_ref(1);

  // Interleaved begin/end pairs for flows 7 and 8 without durations:
  // begin(7) at 1 us, begin(8) at 2 us, end(7) at 5 us, end(8) at 9 us.
  const uint64_t deltas_ps[] = {1000000ULL, 1000000ULL, 3000000ULL, 4000000ULL};
  const uint64_t flow_ids[] = {7, 8, 7, 8};
  for (int i = 0; i < 4; ++i) {
    series.add_deltas(deltas_ps[i]);
    series.add_event_metadata()->set_flow_id(flow_ids[i]);
  }

  ParsedTraceEvents result;
  ProcessAsyncEventSeries(series, interned, result);

  ASSERT_EQ(result.flame_events.size(), 2u);
  EXPECT_EQ(result.flame_events[0].flow_id, 7u);
  EXPECT_TRUE(result.flame_events[0].has_flow_id);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_EQ(result.flame_events[0].name, "dma");
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 1.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 4.0);
  EXPECT_EQ(result.flame_events[1].flow_id, 8u);
  EXPECT_DOUBLE_EQ(result.flame_events[1].ts, 2.0);
  EXPECT_DOUBLE_EQ(result.flame_events[1].dur, 7.0);
  EXPECT_TRUE(result.flow_events.empty());
}

TEST(TraceEventParserCoreTest, ProcessAsyncEventSeriesStripsDurationPhaseBits) {
  std::vector<std::string> interned = {"", "dma"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(2);
  series.mutable_metadata()->set_name_ref(1);

  series.add_deltas(1000000ULL);
  series.add_durations(1ULL << 63);
  series.add_event_metadata()->set_flow_id(9);

  series.add_deltas(4000000ULL);
  series.add_durations(1ULL << 61);
  series.add_event_metadata()->set_flow_id(9);

  ParsedTraceEvents result;
  ProcessAsyncEventSeries(series, interned, result);

  ASSERT_EQ(result.flame_events.size(), 1u);
  EXPECT_EQ(result.flame_events[0].ph, Phase::kComplete);
  EXPECT_TRUE(result.flame_events[0].is_async);
  EXPECT_EQ(result.flame_events[0].flow_id, 9u);
  EXPECT_DOUBLE_EQ(result.flame_events[0].ts, 1.0);
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 4.0);
}

TEST(TraceEventParserCoreTest,
     ProcessAsyncEventsTruncatedNameRefsCleansUpFallbackZeroFlowKey) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("per_event_op");  // 0
  response.add_interned_strings("fallback_op");   // 1

  // Series 1: has metadata.name_ref = 1 ("fallback_op"), but only 1 entry in
  // name_refs ("per_event_op") for 2 deltas. Event 1 falls back to metadata
  // name_ref = 1 and is an unclosed Begin (dur = 0, flow_id = 0).
  xprof::TraceEventSeries* series1 = response.add_async_events();
  series1->mutable_metadata()->set_process_id(1);
  series1->mutable_metadata()->set_name_ref(1);

  series1->add_deltas(1000000);     // 1 us
  series1->add_durations(5000000);  // 5 us (complete)
  series1->add_name_refs(0);        // "per_event_op"

  series1->add_deltas(2000000);  // 3 us
  series1->add_durations(0);     // Unclosed Begin with flow_id = 0.

  // Series 2: same process, starts with an event with flow_id = 0 on
  // "fallback_op". Because Series 1 cleaned up the fallback key, this should
  // be treated as a new Begin, NOT pair with the unclosed Begin from Series 1.
  xprof::TraceEventSeries* series2 = response.add_async_events();
  series2->mutable_metadata()->set_process_id(1);
  series2->mutable_metadata()->set_name_ref(1);

  series2->add_deltas(10000000);  // 10 us
  series2->add_durations(0);

  ParsedTraceEvents result;
  ProcessAsyncEvents(response, result);

  // Only the first event from Series 1 produced a flame event.
  // The unclosed Begin from Series 1 must NOT have paired with the event from
  // Series 2.
  ASSERT_EQ(result.flame_events.size(), 1);
  EXPECT_EQ(result.flame_events[0].name, "per_event_op");
  EXPECT_DOUBLE_EQ(result.flame_events[0].dur, 5.0);
}

TEST(TraceEventParserCoreTest,
     ProcessOverviewSampledSeriesSlicePreservesParentNestingAcrossSlices) {
  constexpr size_t kSliceBoundary = 32768;
  constexpr size_t kTotalEvents = kSliceBoundary + 64;
  constexpr uint64_t kStepPs = 1'000'000ULL;  // 1 us spacing
  constexpr uint64_t kLeafDurPs = 500'000ULL;
  // Parent starts at idx 32760 (32760 us) and ends at 32776 us, straddling the
  // 32,768 slice boundary so trailing child leaves sit in slice 2 before
  // post-parent siblings start at 32776 us.
  constexpr size_t kParentIdx = kSliceBoundary - 8;
  constexpr uint64_t kParentStartPs = kParentIdx * kStepPs;
  constexpr uint64_t kParentEndPs = (kSliceBoundary + 8) * kStepPs;

  const std::vector<std::string> interned = {"", "parent_op", "child_leaf",
                                             "sibling_leaf"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(10);
  series.mutable_deltas()->Reserve(kTotalEvents);
  series.mutable_durations()->Reserve(kTotalEvents);
  series.mutable_name_refs()->Reserve(kTotalEvents);
  for (size_t i = 0; i < kTotalEvents; ++i) {
    series.add_deltas(i == 0 ? 0ULL : kStepPs);
    if (i == kParentIdx) {
      series.add_durations(kParentEndPs - kParentStartPs);
      series.add_name_refs(1);
    } else if (i > kParentIdx && i < kSliceBoundary + 8) {
      series.add_durations(kLeafDurPs);
      series.add_name_refs(2);
    } else {
      series.add_durations(kLeafDurPs);
      series.add_name_refs(3);
    }
  }

  ParsedTraceEvents result;
  uint64_t current_ts_ps = 0;
  bool did_coalesce = false;
  std::vector<uint64_t> active_parent_ends;

  const size_t n1 = ProcessOverviewSampledSeriesSlice(
      series, interned, /*start_idx=*/0, /*max_events=*/kSliceBoundary,
      current_ts_ps, result, did_coalesce, &active_parent_ends);
  ASSERT_EQ(n1, kSliceBoundary);
  ASSERT_FALSE(active_parent_ends.empty());
  EXPECT_EQ(active_parent_ends.back(), kParentEndPs);

  const size_t n2 = ProcessOverviewSampledSeriesSlice(
      series, interned, /*start_idx=*/kSliceBoundary,
      /*max_events=*/kTotalEvents - kSliceBoundary, current_ts_ps, result,
      did_coalesce, &active_parent_ends);
  ASSERT_EQ(n2, kTotalEvents - kSliceBoundary);
  EXPECT_TRUE(active_parent_ends.empty());

  const double parent_end_us = kParentEndPs / 1000000.0;
  for (const TraceEvent& ev : result.flame_events) {
    if (ev.name == "parent_op") continue;
    // No child rect may be coalesced across the parent's end boundary into
    // post-parent siblings.
    if (ev.ts < parent_end_us) {
      EXPECT_LE(ev.ts + ev.dur, parent_end_us)
          << "Leaf rect '" << ev.name << "' starting at " << ev.ts
          << " us crossed parent end " << parent_end_us << " us";
    }
  }
}

TEST(TraceEventParserCoreTest,
     SeriesEventMetadataCursorSupportsSparseJumpIdempotencyAndRleGroupIds) {
  xprof::TraceEventSeries series;
  for (int i = 0; i < 100; ++i) series.add_deltas(1000ULL);
  const auto add_sparse = [&](int idx, uint32_t serial, int32_t hlo_op = 0) {
    series.add_event_metadata_indices(idx);
    xprof::TraceEventMetadata* m = series.add_event_metadata();
    m->set_serial(serial);
    if (hlo_op != 0) m->set_hlo_op_ref(hlo_op);
  };
  // Leading negative sparse index (-1) is skipped; 5 and 80 verify idempotency
  // and binary-search jumps.
  add_sparse(-1, 999);
  add_sparse(5, 11);
  add_sparse(80, 77, /*hlo_op=*/2);

  for (const std::pair<int64_t, int32_t> run :
       {std::pair<int64_t, int32_t>{0, 50}, {-1, 25}, {9, 25}}) {
    series.add_group_id_run_values(run.first);
    series.add_group_id_run_lengths(run.second);
  }

  SeriesEventMetadataCursor cursor(series);
  EXPECT_EQ(cursor.MetadataAt(-1), nullptr);
  EXPECT_EQ(cursor.RleGroupIdAt(-1), -1);
  const xprof::TraceEventMetadata* at_5 = cursor.MetadataAt(5);
  ASSERT_NE(at_5, nullptr);
  EXPECT_EQ(at_5->serial(), 11u);
  EXPECT_EQ(cursor.MetadataAt(5), at_5);  // Idempotent non-decreasing lookup.
  EXPECT_EQ(cursor.MetadataAt(79), nullptr);
  EXPECT_EQ(cursor.RleGroupIdAt(79), 9);
  const xprof::TraceEventMetadata* at_80 = cursor.MetadataAt(80);
  ASSERT_NE(at_80, nullptr);
  EXPECT_EQ(at_80->serial(), 77u);
  EXPECT_EQ(at_80->hlo_op_ref(), 2);
  EXPECT_EQ(cursor.MetadataAt(80), at_80);
  EXPECT_EQ(cursor.RleGroupIdAt(80), 9);
}

TEST(TraceEventParserCoreTest,
     SeriesEventMetadataCursorDenseNegativeRleAndBounds) {
  xprof::TraceEventSeries sparse_s;
  for (const std::pair<int, uint32_t> e :
       {std::pair{5, 101u}, {10, 102u}, {50, 103u}}) {
    sparse_s.add_event_metadata_indices(e.first);
    sparse_s.add_event_metadata()->set_serial(e.second);
  }
  sparse_s.add_event_metadata_indices(0);  // Extra index beyond metadata count.
  SeriesEventMetadataCursor sparse_cur(sparse_s);
  ASSERT_NE(sparse_cur.MetadataAt(5), nullptr);
  EXPECT_EQ(sparse_cur.MetadataAt(5)->serial(), 101u);
  EXPECT_EQ(sparse_cur.MetadataAt(40), nullptr);
  ASSERT_NE(sparse_cur.MetadataAt(50), nullptr);
  EXPECT_EQ(sparse_cur.MetadataAt(50)->serial(), 103u);
  EXPECT_EQ(sparse_cur.MetadataAt(51), nullptr);

  xprof::TraceEventSeries dense_s;
  dense_s.add_event_metadata()->set_serial(101);
  dense_s.add_event_metadata()->set_serial(202);
  for (const std::pair<int64_t, int32_t> run :
       {std::pair<int64_t, int32_t>{99, -1},
        {11, 0},
        {7, 2},
        {88, -5},
        {13, 1}}) {
    dense_s.add_group_id_run_values(run.first);
    dense_s.add_group_id_run_lengths(run.second);
  }
  SeriesEventMetadataCursor dense_cur(dense_s);
  ASSERT_NE(dense_cur.MetadataAt(0), nullptr);
  EXPECT_EQ(dense_cur.MetadataAt(0)->serial(), 101u);
  ASSERT_NE(dense_cur.MetadataAt(1), nullptr);
  EXPECT_EQ(dense_cur.MetadataAt(1)->serial(), 202u);
  EXPECT_EQ(dense_cur.MetadataAt(2), nullptr);
  EXPECT_EQ(dense_cur.RleGroupIdAt(0), 7);
  EXPECT_EQ(dense_cur.RleGroupIdAt(1), 7);
  EXPECT_EQ(dense_cur.RleGroupIdAt(2), 13);
  EXPECT_EQ(dense_cur.RleGroupIdAt(3), -1);
  EXPECT_EQ(dense_cur.RleGroupIdAt(0), 7);  // Rewind across negative run 0.

  xprof::TraceEventSeries mismatch_rle;
  mismatch_rle.add_group_id_run_values(10);
  mismatch_rle.add_group_id_run_lengths(2);
  mismatch_rle.add_group_id_run_lengths(2);
  EXPECT_EQ(SeriesEventMetadataCursor(mismatch_rle).RleGroupIdAt(0), -1);
}

TEST(TraceEventParserCoreTest,
     HloArgsIgnoreZeroNegativeAndOobRefsAndGroupIdPrecedence) {
  // Non-empty string at index 0 verifies ref == 0 is treated as unset.
  const std::vector<std::string> interned = {"zero_sentinel", "op", "hlo_op",
                                             "hlo_mod"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(2);
  series.mutable_metadata()->set_name_ref(1);
  for (int i = 0; i < 6; ++i) {
    series.add_deltas(1000ULL);
    // Give event 4 a larger duration (600) than event 3 (400) so event 4
    // updates dominant HLO args on the in-burst dominance branch.
    series.add_durations(i == 3 ? 400ULL : (i == 4 ? 600ULL : 500ULL));
  }
  const auto add_m = [&](int idx, int32_t op, int32_t mod, uint64_t gid,
                         uint64_t flow = 0) {
    series.add_event_metadata_indices(idx);
    xprof::TraceEventMetadata* m = series.add_event_metadata();
    m->set_hlo_op_ref(op);
    m->set_hlo_module_ref(mod);
    if (gid != 0) m->set_group_id(gid);
    if (flow != 0) m->set_flow_id(flow);
  };
  add_m(0, 0, 0, 0, /*flow=*/77);
  add_m(1, -1, -2, 7);
  add_m(2, 99, 99, 7);
  add_m(3, 0, 0, 9);
  add_m(4, 2, 3, 9);
  add_m(5, 2, 3, 12);

  ParsedTraceEvents overview;
  uint64_t ts_ps = 0;
  bool did_coalesce = false;
  ASSERT_EQ(ProcessOverviewSampledSeriesSlice(series, interned, 0, 6, ts_ps,
                                              overview, did_coalesce),
            6u);
  EXPECT_TRUE(did_coalesce);
  ASSERT_EQ(overview.flame_events.size(), 4u);
  EXPECT_FALSE(overview.flame_events[0].args.contains(kHloOp));
  EXPECT_FALSE(overview.flame_events[0].args.contains(kHloModule));
  EXPECT_TRUE(overview.flame_events[1].has_group_id);
  EXPECT_EQ(overview.flame_events[1].group_id, 7);
  EXPECT_FALSE(overview.flame_events[1].args.contains(kHloOp));
  EXPECT_FALSE(overview.flame_events[1].args.contains(kHloModule));
  EXPECT_TRUE(overview.flame_events[2].has_group_id);
  EXPECT_EQ(overview.flame_events[2].group_id, 9);
  EXPECT_EQ(overview.flame_events[2].args.at(kHloOp), "hlo_op");
  EXPECT_EQ(overview.flame_events[2].args.at(kHloModule), "hlo_mod");
  // Non-coalesced tail event (5) populates HLO args and group_id directly.
  EXPECT_TRUE(overview.flame_events[3].has_group_id);
  EXPECT_EQ(overview.flame_events[3].group_id, 12);
  EXPECT_EQ(overview.flame_events[3].args.at(kHloOp), "hlo_op");
  EXPECT_EQ(overview.flame_events[3].args.at(kHloModule), "hlo_mod");

  series.add_group_id_run_values(15);
  series.add_group_id_run_lengths(1);
  series.add_group_id_run_values(0);
  series.add_group_id_run_lengths(1);
  ParsedTraceEvents complete;
  uint64_t complete_ts_ps = 0;
  ASSERT_EQ(ProcessCompleteEventSeriesSlice(series, interned, 0, 5,
                                            complete_ts_ps, complete),
            5u);
  ASSERT_EQ(complete.flame_events.size(), 5u);
  EXPECT_TRUE(complete.flame_events[0].has_flow_id);
  EXPECT_EQ(complete.flame_events[0].category,
            tsl::profiler::ContextType::kGeneric);
  EXPECT_TRUE(complete.flame_events[0].has_group_id);
  EXPECT_EQ(complete.flame_events[0].group_id, 15);
  EXPECT_TRUE(complete.flame_events[1].has_group_id);
  EXPECT_EQ(complete.flame_events[1].group_id, 0);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_FALSE(complete.flame_events[i].args.contains(kHloOp));
    EXPECT_FALSE(complete.flame_events[i].args.contains(kHloModule));
  }
  EXPECT_EQ(complete.flame_events[4].args.at(kHloOp), "hlo_op");
  EXPECT_EQ(complete.flame_events[4].args.at(kHloModule), "hlo_mod");

  xprof::TraceDataResponse resp;
  for (const std::string& s : interned) resp.add_interned_strings(s);
  const auto add_single = [&](xprof::TraceEventSeries* s, uint32_t tid,
                              uint64_t meta_gid, int64_t rle_gid = -1) {
    s->mutable_metadata()->set_process_id(1);
    if (tid != 0) s->mutable_metadata()->set_thread_id(tid);
    s->mutable_metadata()->set_name_ref(1);
    s->add_deltas(1000000);
    s->add_durations(500000);
    s->add_event_metadata()->set_group_id(meta_gid);
    if (rle_gid >= 0) {
      s->add_group_id_run_values(rle_gid);
      s->add_group_id_run_lengths(1);
    }
  };
  add_single(resp.add_complete_events(), 10, 42);
  add_single(resp.add_async_events(), 0, 77);
  add_single(resp.add_async_events(), 0, 99, /*rle_gid=*/0);
  ParsedTraceEvents parsed;
  ProcessCompleteEvents(resp, parsed);
  ProcessAsyncEvents(resp, parsed);
  ASSERT_EQ(parsed.flame_events.size(), 3u);
  EXPECT_TRUE(parsed.flame_events[0].has_group_id);
  EXPECT_EQ(parsed.flame_events[0].group_id, 42);
  EXPECT_TRUE(parsed.flame_events[1].has_group_id);
  EXPECT_EQ(parsed.flame_events[1].group_id, 77);
  EXPECT_TRUE(parsed.flame_events[2].has_group_id);
  EXPECT_EQ(parsed.flame_events[2].group_id, 0);
}

TEST(TraceEventParserCoreTest,
     ProcessOverviewSampledSeriesSliceStepBoundariesAndGapFlush) {
  const std::vector<std::string> interned = {"", "op", "hlo_op_1", "hlo_mod_1"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(2);
  series.mutable_metadata()->set_name_ref(1);

  // 9 events -> overview stride = 2:
  // 0: head with RLE group_id=0 (non-coalesced),
  // 1: RLE group_id=0 overrides meta 99 (burst, must NOT coalesce with 2=-1),
  // 2: group_id=-1,
  // 3+4: exact 500,000 ps gap boundary coalesces & keeps event 3's HLO args,
  // 5+6: 2 ms gap flushes mid-stride,
  // 7: extra group 9, 8: uncoalesced tail without group_id.
  const uint64_t deltas[] = {1000ULL, 1000ULL,    1000ULL, 1000ULL, 500600ULL,
                             1000ULL, 2000000ULL, 1000ULL, 1000ULL};
  const uint64_t durs[] = {500ULL, 600ULL, 500ULL, 600ULL, 400ULL,
                           500ULL, 500ULL, 500ULL, 500ULL};
  for (int i = 0; i < 9; ++i) {
    series.add_deltas(deltas[i]);
    series.add_durations(durs[i]);
  }
  for (const std::pair<int64_t, int32_t> run :
       {std::pair<int64_t, int32_t>{0, 2}, {-1, 1}, {9, 5}}) {
    series.add_group_id_run_values(run.first);
    series.add_group_id_run_lengths(run.second);
  }
  series.add_event_metadata_indices(1);
  series.add_event_metadata()->set_group_id(99);
  series.add_event_metadata_indices(3);
  xprof::TraceEventMetadata* m3 = series.add_event_metadata();
  m3->set_hlo_op_ref(2);
  m3->set_hlo_module_ref(3);

  ParsedTraceEvents overview;
  uint64_t overview_ts_ps = 0;
  bool did_coalesce = false;
  ASSERT_EQ(ProcessOverviewSampledSeriesSlice(
                series, interned, 0, 9, overview_ts_ps, overview, did_coalesce),
            9u);
  EXPECT_TRUE(did_coalesce);
  ASSERT_EQ(overview.flame_events.size(), 7u);
  EXPECT_TRUE(overview.flame_events[0].has_group_id);
  EXPECT_EQ(overview.flame_events[0].group_id, 0);
  EXPECT_TRUE(overview.flame_events[1].has_group_id);
  EXPECT_EQ(overview.flame_events[1].group_id, 0);
  EXPECT_DOUBLE_EQ(overview.flame_events[1].dur, 0.0006);
  EXPECT_FALSE(overview.flame_events[2].has_group_id);
  EXPECT_TRUE(overview.flame_events[3].has_group_id);
  EXPECT_EQ(overview.flame_events[3].group_id, 9);
  EXPECT_DOUBLE_EQ(overview.flame_events[3].dur, 0.501);
  EXPECT_EQ(overview.flame_events[3].args.at(kHloOp), "hlo_op_1");
  EXPECT_EQ(overview.flame_events[3].args.at(kHloModule), "hlo_mod_1");
  EXPECT_DOUBLE_EQ(overview.flame_events[4].dur, 0.0005);
  EXPECT_DOUBLE_EQ(overview.flame_events[5].dur, 0.0015);
  EXPECT_FALSE(overview.flame_events[6].has_group_id);
}

TEST(TraceEventParserCoreTest,
     ProcessOverviewSampledSeriesSliceStripsDurationPhaseBits) {
  const std::vector<std::string> interned = {"", "split_op"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(2);
  series.mutable_metadata()->set_name_ref(1);
  series.add_deltas(1000000ULL);
  series.add_durations(200000ULL);
  series.add_deltas(1000000ULL);
  series.add_durations(500000ULL | (1ULL << 61));
  series.add_deltas(1000000ULL);
  series.add_durations(800000ULL | (1ULL << 62));
  series.add_deltas(1000000ULL);
  series.add_durations(200000ULL);

  ParsedTraceEvents overview;
  uint64_t ts_ps = 0;
  bool did_coalesce = false;
  ASSERT_EQ(ProcessOverviewSampledSeriesSlice(series, interned, 0, 4, ts_ps,
                                              overview, did_coalesce),
            4u);
  EXPECT_FALSE(did_coalesce);
  ASSERT_EQ(overview.flame_events.size(), 4u);
  EXPECT_EQ(overview.flame_events[0].ph, Phase::kComplete);
  EXPECT_DOUBLE_EQ(overview.flame_events[0].dur, 0.2);
  EXPECT_EQ(overview.flame_events[1].ph, Phase::kDurationBegin);
  EXPECT_DOUBLE_EQ(overview.flame_events[1].ts, 2.0);
  EXPECT_DOUBLE_EQ(overview.flame_events[1].dur, 0.5);
  EXPECT_EQ(overview.flame_events[2].ph, Phase::kDurationEnd);
  EXPECT_DOUBLE_EQ(overview.flame_events[2].ts, 3.0);
  EXPECT_DOUBLE_EQ(overview.flame_events[2].dur, 0.8);
  EXPECT_EQ(overview.flame_events[3].ph, Phase::kComplete);
  EXPECT_DOUBLE_EQ(overview.flame_events[3].dur, 0.2);
}

TEST(TraceEventParserCoreTest,
     DecodeCounterEventSeriesNegativeDeltasSortAndTrackPeak) {
  const std::vector<std::string> interned = {"", "hbm_usage", "bytes"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(3);
  series.mutable_metadata()->set_name_ref(1);
  series.mutable_metadata()->set_event_stats_ref(2);

  // Sample 0: 500000 ps (0.5 us) -> 10.0
  // Sample 1: -300000 ps -> 200000 ps (0.2 us) -> 20.0
  // Sample 2: -500000 ps -> clamped to 0 ps (0.0 us) -> 30.0
  // Sample 3: +0 ps -> 0 ps (0.0 us) -> 40.0 (checks stable tie ordering)
  series.add_deltas(500000ULL);
  series.add_deltas(static_cast<uint64_t>(-300000LL));
  series.add_deltas(static_cast<uint64_t>(-500000LL));
  series.add_deltas(0ULL);
  series.add_event_metadata()->set_counter_value_double(10.0);
  series.add_event_metadata()->set_counter_value_double(20.0);
  series.add_event_metadata()->set_counter_value_uint64(30ULL);
  series.add_event_metadata()->set_counter_value_double(40.0);

  uint64_t max_end_ps = 100000ULL;
  CounterEvent ev = DecodeCounterEventSeries(
      series,
      [&](uint32_t ref) -> absl::string_view {
        return ref < interned.size() ? absl::string_view(interned[ref]) : "";
      },
      &max_end_ps);

  EXPECT_EQ(ev.pid, 3u);
  EXPECT_EQ(ev.name, "hbm_usage");
  EXPECT_EQ(ev.event_stats, "bytes");
  EXPECT_EQ(max_end_ps, 500000ULL);
  EXPECT_THAT(ev.timestamps, ::testing::ElementsAre(0.0, 0.0, 0.2, 0.5));
  EXPECT_THAT(ev.values, ::testing::ElementsAre(30.0, 40.0, 20.0, 10.0));
  EXPECT_DOUBLE_EQ(ev.min_value, 10.0);
  EXPECT_DOUBLE_EQ(ev.max_value, 40.0);

  ParsedTraceEvents parsed;
  ProcessCounterEventSeries(series, interned, parsed);
  ASSERT_EQ(parsed.counter_events.size(), 1u);
  EXPECT_THAT(parsed.counter_events[0].timestamps,
              ::testing::ElementsAre(0.0, 0.0, 0.2, 0.5));
  EXPECT_THAT(parsed.counter_events[0].values,
              ::testing::ElementsAre(30.0, 40.0, 20.0, 10.0));
}

TEST(TraceEventParserCoreTest, ResolveSeriesEventGroupIdHandlesRleAndFallback) {
  xprof::TraceEventSeries series;
  for (int i = 0; i < 6; ++i) {
    series.add_deltas(1000ULL);
  }
  // Run 0: group_id 0 (valid non-negative RLE value) for events 0..1.
  // Run 1: group_id -1 (unset) for events 2..3.
  // Run 2: group_id -5 (other negative RLE sentinel) for events 4..5.
  series.add_group_id_run_values(0);
  series.add_group_id_run_lengths(2);
  series.add_group_id_run_values(-1);
  series.add_group_id_run_lengths(2);
  series.add_group_id_run_values(-5);
  series.add_group_id_run_lengths(2);

  // Sparse metadata on events 0, 2, 3; events 4..5 have null ev_meta.
  series.add_event_metadata_indices(0);
  series.add_event_metadata()->set_group_id(99);  // Overridden by RLE 0.
  series.add_event_metadata_indices(2);
  series.add_event_metadata()->set_group_id(42);  // Used when RLE is -1.
  series.add_event_metadata_indices(3);
  series.add_event_metadata()->set_group_id(0);  // Unset proto3 default -> -1.

  SeriesEventMetadataCursor cursor(series);
  EXPECT_EQ(ResolveSeriesEventGroupId(cursor, 0, cursor.MetadataAt(0)), 0);
  EXPECT_EQ(ResolveSeriesEventGroupId(cursor, 1, cursor.MetadataAt(1)), 0);
  EXPECT_EQ(ResolveSeriesEventGroupId(cursor, 2, cursor.MetadataAt(2)), 42);
  EXPECT_EQ(ResolveSeriesEventGroupId(cursor, 3, cursor.MetadataAt(3)), -1);
  EXPECT_EQ(ResolveSeriesEventGroupId(cursor, 4, cursor.MetadataAt(4)), -1);
  EXPECT_EQ(ResolveSeriesEventGroupId(cursor, 5, cursor.MetadataAt(5)), -1);
}

TEST(TraceEventParserCoreTest, AddHloArgsFromRefsValidatesIndicesAndStrings) {
  const std::vector<std::string> interned = {"", "fusion.1", "module_a(1)", ""};

  TraceEvent valid_ev;
  AddHloArgsFromRefs(/*hlo_op_ref=*/1U, /*hlo_module_ref=*/2U, interned,
                     valid_ev);
  EXPECT_THAT(valid_ev.args,
              ::testing::UnorderedElementsAre(
                  ::testing::Pair(std::string(kHloOp), "fusion.1"),
                  ::testing::Pair(std::string(kHloModule), "module_a(1)")));

  TraceEvent zero_ev;
  AddHloArgsFromRefs(/*hlo_op_ref=*/0U, /*hlo_module_ref=*/0U, interned,
                     zero_ev);
  EXPECT_TRUE(zero_ev.args.empty());

  TraceEvent empty_str_ev;
  AddHloArgsFromRefs(/*hlo_op_ref=*/3U, /*hlo_module_ref=*/3U, interned,
                     empty_str_ev);
  EXPECT_TRUE(empty_str_ev.args.empty());

  TraceEvent oob_ev;
  AddHloArgsFromRefs(/*hlo_op_ref=*/99U, /*hlo_module_ref=*/100U, interned,
                     oob_ev);
  EXPECT_TRUE(oob_ev.args.empty());
}

TEST(TraceEventParserCoreTest,
     ProcessCompleteEventSeriesSliceDecodesOpenSpanCancellation) {
  constexpr uint64_t kDurationPhaseBeginBit = 1ULL << 61;
  constexpr uint64_t kDurationPhaseEndBit = 1ULL << 62;

  const std::vector<std::string> interned = {"", "region", "body_op"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(10);
  // Event 0: open-span begin at 1000 us, partial duration 500 us.
  series.add_deltas(1000000000ULL);
  series.add_durations(500000000ULL | kDurationPhaseBeginBit);
  series.add_name_refs(1);
  series.add_event_metadata();
  // Event 1: cancellation (both phase bits) of the span opened at 1000 us,
  // which never closed.
  series.add_deltas(0ULL);
  series.add_durations(900000000ULL | kDurationPhaseBeginBit |
                       kDurationPhaseEndBit);
  series.add_name_refs(1);
  series.add_event_metadata();
  // Event 2: complete event at 1100 us, duration 200 us.
  series.add_deltas(100000000ULL);
  series.add_durations(200000000ULL);
  series.add_name_refs(2);
  series.add_event_metadata();

  ParsedTraceEvents sliced;
  uint64_t current_ts_ps = 0;
  ASSERT_EQ(ProcessCompleteEventSeriesSlice(series, interned, 0, 3,
                                            current_ts_ps, sliced),
            3u);
  ASSERT_EQ(sliced.flame_events.size(), 3u);
  EXPECT_EQ(sliced.flame_events[0].ph, Phase::kDurationBegin);
  EXPECT_EQ(sliced.flame_events[1].ph, Phase::kDurationCancel);
  EXPECT_EQ(sliced.flame_events[1].name, "region");
  EXPECT_DOUBLE_EQ(sliced.flame_events[1].ts, 1000.0);
  EXPECT_DOUBLE_EQ(sliced.flame_events[1].dur, 900.0);
  EXPECT_EQ(sliced.flame_events[2].ph, Phase::kComplete);
}

TEST(TraceEventParserCoreTest,
     ProcessOverviewSampledSeriesSliceDecodesOpenSpanCancellation) {
  const std::vector<std::string> interned = {"", "split_op"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(2);
  series.mutable_metadata()->set_name_ref(1);
  series.add_deltas(1000000ULL);
  series.add_durations(200000ULL);
  series.add_deltas(1000000ULL);
  series.add_durations(500000ULL | (1ULL << 61));
  series.add_deltas(0ULL);
  series.add_durations(800000ULL | (1ULL << 61) | (1ULL << 62));
  series.add_deltas(1000000ULL);
  series.add_durations(200000ULL);

  ParsedTraceEvents overview;
  uint64_t ts_ps = 0;
  bool did_coalesce = false;
  ASSERT_EQ(ProcessOverviewSampledSeriesSlice(series, interned, 0, 4, ts_ps,
                                              overview, did_coalesce),
            4u);
  EXPECT_FALSE(did_coalesce);
  ASSERT_EQ(overview.flame_events.size(), 4u);
  EXPECT_EQ(overview.flame_events[1].ph, Phase::kDurationBegin);
  EXPECT_EQ(overview.flame_events[2].ph, Phase::kDurationCancel);
  EXPECT_DOUBLE_EQ(overview.flame_events[2].ts, 2.0);
  EXPECT_DOUBLE_EQ(overview.flame_events[2].dur, 0.8);
  EXPECT_EQ(overview.flame_events[3].ph, Phase::kComplete);
}

TEST(TraceEventParserCoreTest,
     ProcessOverviewSampledSeriesSliceNegativeDeltaPreservesOverlap) {
  const std::vector<std::string> interned = {"", "anchor", "parent",
                                             "cancelled", "child", "leaf"};
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(2);
  // Event 0 (anchor): [1000, 1100] ps
  series.add_deltas(1000ULL);
  series.add_durations(100ULL);
  series.add_name_refs(1);
  // Event 1 (parent): [2000, 2500] ps
  series.add_deltas(1000ULL);
  series.add_durations(500ULL);
  series.add_name_refs(2);
  // Event 2 (cancel with negative two's-complement delta -200 -> ts=1800)
  series.add_deltas(static_cast<uint64_t>(int64_t{-200}));
  series.add_durations(300ULL | (1ULL << 61) | (1ULL << 62));
  series.add_name_refs(3);
  // Event 3 (child inside parent): delta +400 -> [2200, 2300] ps < 2500
  series.add_deltas(400ULL);
  series.add_durations(100ULL);
  series.add_name_refs(4);
  // Event 4 (adjacent leaf): [2300, 2400] ps
  series.add_deltas(100ULL);
  series.add_durations(100ULL);
  series.add_name_refs(5);
  // Event 5 (tail anchor): [5000, 5100] ps
  series.add_deltas(2700ULL);
  series.add_durations(100ULL);
  series.add_name_refs(1);

  ParsedTraceEvents overview;
  uint64_t ts_ps = 0;
  bool did_coalesce = false;
  ASSERT_EQ(ProcessOverviewSampledSeriesSlice(series, interned, 0, 6, ts_ps,
                                              overview, did_coalesce),
            6u);
  // `parent` overlaps `child` across the negative-delta cancel, so `parent`
  // must NOT be coalesced into a leaf burst.
  bool found_parent = false;
  for (const TraceEvent& ev : overview.flame_events) {
    if (ev.name == "parent") {
      found_parent = true;
      EXPECT_DOUBLE_EQ(ev.ts, 0.002);
      EXPECT_DOUBLE_EQ(ev.dur, 0.0005);
    }
  }
  EXPECT_TRUE(found_parent);
}
}  // namespace
}  // namespace traceviewer
