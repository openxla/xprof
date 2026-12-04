#include "frontend/app/components/trace_viewer_v2/trace_helper/perfetto_proto_parser.h"

#include <emscripten/val.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_lite.pb.h"

namespace traceviewer {
namespace {

void BuildTraceWithTimestamp(xprof::traceviewer::protos::Trace& trace,
                             uint64_t start_ns, uint64_t end_ns) {
  // Packet 1: TrackDescriptor (Thread)
  {
    auto* packet = trace.add_packet();
    packet->set_timestamp(0);
    auto* desc = packet->mutable_track_descriptor();
    desc->set_uuid(10);
    auto* thread = desc->mutable_thread();
    thread->set_pid(1);
    thread->set_tid(2);
    thread->set_thread_name("TestThread");
  }

  // Packet 2: Slice Begin
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(start_ns);
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_BEGIN);
    event->set_name("TestSlice");
  }

  // Packet 3: Slice End
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(end_ns);
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_END);
  }
}

TEST(PerfettoEventParserTest, BasicSlice) {
  xprof::traceviewer::protos::Trace trace;

  // Packet 1: TrackDescriptor (Thread)
  {
    auto* packet = trace.add_packet();
    packet->set_timestamp(0);
    auto* desc = packet->mutable_track_descriptor();
    desc->set_uuid(10);
    auto* thread = desc->mutable_thread();
    thread->set_pid(1);
    thread->set_tid(2);
    thread->set_thread_name("TestThread");
  }

  // Packet 1.5: TrackDescriptor (Process)
  {
    auto* packet = trace.add_packet();
    packet->set_timestamp(0);
    auto* desc = packet->mutable_track_descriptor();
    desc->set_uuid(20);
    auto* process = desc->mutable_process();
    process->set_pid(1);
    process->set_process_name("TestProcess");
  }

  // Packet 2: Slice Begin
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(1000);  // 1000 ns = 1 us
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_BEGIN);
    event->set_name("TestSlice");
  }

  // Packet 3: Slice End
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(3000);  // 3000 ns = 3 us
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_END);
  }

  std::string serialized_trace;
  ASSERT_TRUE(trace.SerializeToString(&serialized_trace));

  ParsedTraceEvents parsed_events = ParsePerfettoTraceEvents(
      serialized_trace.data(), serialized_trace.size());
  EXPECT_EQ(parsed_events.parsing_status, ParsingStatus::kSuccess);
  ASSERT_GE(parsed_events.flame_events.size(), 1);

  const TraceEvent* slice_event = nullptr;
  for (const auto& event : parsed_events.flame_events) {
    if (event.name == "TestSlice") {
      slice_event = &event;
      break;
    }
  }

  ASSERT_NE(slice_event, nullptr);
  EXPECT_EQ(slice_event->ts, 1.0);   // 1000 ns = 1 us
  EXPECT_EQ(slice_event->dur, 2.0);  // 3000 - 1000 = 2000 ns = 2 us
  EXPECT_EQ(slice_event->pid, 1);
  EXPECT_EQ(slice_event->tid, 2);
}

TEST(PerfettoEventParserTest, InternedStringsAndIncrementalState) {
  xprof::traceviewer::protos::Trace trace;

  // Packet 1: TrackDescriptor (Thread)
  {
    auto* packet = trace.add_packet();
    packet->set_timestamp(0);
    auto* desc = packet->mutable_track_descriptor();
    desc->set_uuid(10);
    auto* thread = desc->mutable_thread();
    thread->set_pid(1);
    thread->set_tid(2);
    thread->set_thread_name("TestThread");
  }

  // Packet 2: Interned String "FirstInterned" with iid 1
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(100);
    auto* interned_data = packet->mutable_interned_data();
    auto* event_name = interned_data->add_event_names();
    event_name->set_iid(1);
    event_name->set_name("FirstInterned");
  }

  // Packet 3: Slice using Interned String iid 1
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(200);  // 0.2 us
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_BEGIN);
    event->set_name_iid(1);
  }
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(300);  // 0.3 us
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_END);
  }

  // Packet 4: Incremental State Cleared
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(400);
    packet->set_incremental_state_cleared(true);
  }

  // Packet 5: Interned String "SecondInterned" with iid 1 (after clear)
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(500);
    auto* interned_data = packet->mutable_interned_data();
    auto* event_name = interned_data->add_event_names();
    event_name->set_iid(1);
    event_name->set_name("SecondInterned");
  }

  // Packet 6: Slice using Interned String iid 1 (should now be
  // "SecondInterned")
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(600);  // 0.6 us
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_BEGIN);
    event->set_name_iid(1);
  }
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(700);  // 0.7 us
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_END);
  }

  std::string serialized_trace;
  ASSERT_TRUE(trace.SerializeToString(&serialized_trace));

  ParsedTraceEvents parsed_events = ParsePerfettoTraceEvents(
      serialized_trace.data(), serialized_trace.size());
  EXPECT_EQ(parsed_events.parsing_status, ParsingStatus::kSuccess);
  ASSERT_EQ(parsed_events.flame_events.size(), 3);

  // First slice should use "FirstInterned"
  const TraceEvent& slice1 = parsed_events.flame_events[1];
  EXPECT_EQ(slice1.name, "FirstInterned");
  EXPECT_EQ(slice1.ts, 0.2);
  EXPECT_NEAR(slice1.dur, 0.1, 1e-9);

  // Second slice should use "SecondInterned" due to incremental state clear
  const TraceEvent& slice2 = parsed_events.flame_events[2];
  EXPECT_EQ(slice2.name, "SecondInterned");
  EXPECT_EQ(slice2.ts, 0.6);
  EXPECT_NEAR(slice2.dur, 0.1, 1e-9);
}

TEST(PerfettoEventParserTest, ParseFail) {
  std::string serialized_trace = "invalid trace";
  ParsedTraceEvents parsed_events = ParsePerfettoTraceEvents(
      serialized_trace.data(), serialized_trace.size());
  EXPECT_EQ(parsed_events.parsing_status, ParsingStatus::kFailed);
}

TEST(PerfettoProtoParserTest, ParsesProcessMetadata) {
  xprof::traceviewer::protos::Trace trace;
  auto* packet = trace.add_packet();
  auto* desc = packet->mutable_track_descriptor();
  auto* process = desc->mutable_process();
  process->set_pid(123);
  process->set_process_name("test_process");

  std::string buffer;

  ASSERT_TRUE(trace.SerializeToString(&buffer));

  ParsedTraceEvents parsed_events =
      ParsePerfettoTraceEvents(buffer.data(), buffer.size());

  ASSERT_EQ(parsed_events.flame_events.size(), 1);

  const auto& event = parsed_events.flame_events[0];

  EXPECT_EQ(event.ph, Phase::kMetadata);
  EXPECT_EQ(event.name, std::string(kProcessName));
  EXPECT_EQ(event.pid, 123);

  auto it = event.args.find("name");

  ASSERT_NE(it, event.args.end());
  EXPECT_EQ(it->second, "test_process");
}

TEST(PerfettoProtoParserTest, IncrementalTimestamp) {
  xprof::traceviewer::protos::Trace trace;

  // Packet 1: TrackDescriptor (Thread)
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_incremental_state_cleared(true);
    auto* desc = packet->mutable_track_descriptor();
    desc->set_uuid(10);
    auto* thread = desc->mutable_thread();
    thread->set_pid(1);
    thread->set_tid(2);
    thread->set_thread_name("TestThread");
  }

  // Packet 2: Slice Begin with delta
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_BEGIN);
    event->set_name("TestSlice1");
    event->set_timestamp_delta_us(10);  // 10 us = 10000 ns
  }

  // Packet 3: Slice End with delta
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_END);
    event->set_timestamp_delta_us(5);  // +5 us = 15 us total
  }

  // Packet 4: Slice Begin with delta for another slice
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_BEGIN);
    event->set_name("TestSlice2");
    event->set_timestamp_delta_us(5);  // +5 us = 20 us total
  }

  // Packet 5: Slice End with delta
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_END);
    event->set_timestamp_delta_us(10);  // +10 us = 30 us total
  }

  std::string serialized_trace;
  ASSERT_TRUE(trace.SerializeToString(&serialized_trace));

  ParsedTraceEvents parsed_events = ParsePerfettoTraceEvents(
      serialized_trace.data(), serialized_trace.size());

  // 1 thread metadata + 2 complete events = 3 flame events
  ASSERT_EQ(parsed_events.flame_events.size(), 3);

  const auto& thread_event = parsed_events.flame_events[0];
  EXPECT_EQ(thread_event.ph, Phase::kMetadata);
  EXPECT_EQ(thread_event.name, std::string(kThreadName));

  const auto& slice1 = parsed_events.flame_events[1];
  EXPECT_EQ(slice1.name, "TestSlice1");
  EXPECT_EQ(slice1.ts, 10.0);
  EXPECT_EQ(slice1.dur, 5.0);

  const auto& slice2 = parsed_events.flame_events[2];
  EXPECT_EQ(slice2.name, "TestSlice2");
  EXPECT_EQ(slice2.ts, 20.0);
  EXPECT_EQ(slice2.dur, 10.0);
}

TEST(PerfettoProtoParserTest, FallbackPidTid) {
  xprof::traceviewer::protos::Trace trace;

  // Packet 0: Process Descriptor
  {
    auto* packet = trace.add_packet();
    auto* desc = packet->mutable_track_descriptor();
    desc->set_uuid(1);
    auto* process = desc->mutable_process();
    process->set_pid(43);
    process->set_process_name("TestProcess");
  }

  // Packet 1: Slice Begin without descriptors
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(42);
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_BEGIN);
    event->set_name("TestSlice");
    event->set_timestamp_absolute_us(10);
  }

  // Packet 2: Slice End
  {
    auto* packet = trace.add_packet();
    packet->set_trusted_packet_sequence_id(42);
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(10);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_END);
    event->set_timestamp_absolute_us(20);
  }

  std::string serialized_trace;
  ASSERT_TRUE(trace.SerializeToString(&serialized_trace));

  ParsedTraceEvents parsed_events = ParsePerfettoTraceEvents(
      serialized_trace.data(), serialized_trace.size());

  ASSERT_EQ(parsed_events.flame_events.size(), 2);
  const auto& event = parsed_events.flame_events[1];
  EXPECT_EQ(event.name, "TestSlice");
  EXPECT_EQ(event.ts, 10);
  EXPECT_EQ(event.dur, 10);
  EXPECT_EQ(event.pid, 43);       // Should fall back to 43
  EXPECT_EQ(event.tid, 1000042);  // Should be 1000000 + 42
}

TEST(PerfettoEventParserTest, TimestampNormalization) {
  xprof::traceviewer::protos::Trace trace;
  // start_ns = 2,000,001,000 (2,000,001 us), end_ns = 2,000,003,000
  // (2,000,003 us)
  // min_ts = 2,000,001 us > 1,000,000 us threshold.
  BuildTraceWithTimestamp(trace, 2000001000, 2000003000);

  std::string serialized_trace;
  ASSERT_TRUE(trace.SerializeToString(&serialized_trace));

  // Case 1: normalize_timestamps = true, above threshold.
  ParsedTraceEvents parsed_events_norm =
      ParsePerfettoTraceEvents(serialized_trace.data(), serialized_trace.size(),
                               /*normalize_timestamps=*/true);
  EXPECT_EQ(parsed_events_norm.parsing_status, ParsingStatus::kSuccess);
  ASSERT_EQ(parsed_events_norm.flame_events.size(), 2);
  const TraceEvent* slice_event_norm = nullptr;
  for (const auto& event : parsed_events_norm.flame_events) {
    if (event.name == "TestSlice") {
      slice_event_norm = &event;
      break;
    }
  }
  ASSERT_NE(slice_event_norm, nullptr);
  EXPECT_EQ(slice_event_norm->ts, 0.0);  // Normalized
  EXPECT_EQ(slice_event_norm->dur, 2.0);

  // Case 2: normalize_timestamps = false, above threshold.
  ParsedTraceEvents parsed_events_nonorm =
      ParsePerfettoTraceEvents(serialized_trace.data(), serialized_trace.size(),
                               /*normalize_timestamps=*/false);
  EXPECT_EQ(parsed_events_nonorm.parsing_status, ParsingStatus::kSuccess);
  ASSERT_EQ(parsed_events_nonorm.flame_events.size(), 2);
  const TraceEvent* slice_event_nonorm = nullptr;
  for (const auto& event : parsed_events_nonorm.flame_events) {
    if (event.name == "TestSlice") {
      slice_event_nonorm = &event;
      break;
    }
  }
  ASSERT_NE(slice_event_nonorm, nullptr);
  EXPECT_EQ(slice_event_nonorm->ts, 2000001.0);  // Not normalized
  EXPECT_EQ(slice_event_nonorm->dur, 2.0);

  // Case 3: Timestamps below threshold, normalization should not occur even if
  // normalize_timestamps=true.
  xprof::traceviewer::protos::Trace trace_small_ts;
  // start_ns = 1,000 (1 us), end_ns = 3,000 (3 us)
  // min_ts = 1 us < 1,000,000 us threshold.
  BuildTraceWithTimestamp(trace_small_ts, 1000, 3000);
  std::string serialized_trace_small_ts;
  ASSERT_TRUE(trace_small_ts.SerializeToString(&serialized_trace_small_ts));
  ParsedTraceEvents parsed_events_small_ts = ParsePerfettoTraceEvents(
      serialized_trace_small_ts.data(), serialized_trace_small_ts.size(),
      /*normalize_timestamps=*/true);
  EXPECT_EQ(parsed_events_small_ts.parsing_status, ParsingStatus::kSuccess);
  ASSERT_EQ(parsed_events_small_ts.flame_events.size(), 2);
  const TraceEvent* slice_event_small_ts = nullptr;
  for (const auto& event : parsed_events_small_ts.flame_events) {
    if (event.name == "TestSlice") {
      slice_event_small_ts = &event;
      break;
    }
  }
  ASSERT_NE(slice_event_small_ts, nullptr);
  EXPECT_EQ(slice_event_small_ts->ts, 1.0);  // Not normalized
  EXPECT_EQ(slice_event_small_ts->dur, 2.0);
}

class ScopedParsingErrorCapture {
 public:
  ScopedParsingErrorCapture() : window_(emscripten::val::global("window")) {
    window_.call<void>("eval", std::string(R"(
      window.testParsingErrors = [];
      window.testParsingErrorListener = (e) => {
        window.testParsingErrors.push(e.detail && e.detail.message);
      };
      window.addEventListener('trace_parsing_error',
                              window.testParsingErrorListener);
    )"));
  }

  ~ScopedParsingErrorCapture() {
    window_.call<void>("eval", std::string(R"(
      window.removeEventListener('trace_parsing_error',
                                 window.testParsingErrorListener);
      delete window.testParsingErrorListener;
      delete window.testParsingErrors;
    )"));
  }

  emscripten::val errors() const { return window_["testParsingErrors"]; }

 private:
  emscripten::val window_;
};

TEST(PerfettoEventParserTest,
     ParseAndProcessReturnsFalseAndDispatchesErrorOnInvalidTrace) {
  ScopedParsingErrorCapture capture;

  std::string invalid_trace = "invalid trace";
  EXPECT_FALSE(ParseAndProcessPerfettoTraceEvents(
      reinterpret_cast<uintptr_t>(invalid_trace.data()), invalid_trace.size(),
      emscripten::val::undefined(), /*normalize_timestamps=*/true));

  emscripten::val errors = capture.errors();
  ASSERT_EQ(errors["length"].as<int>(), 1);
  EXPECT_EQ(errors[0].as<std::string>(), "Failed to parse Perfetto trace");
}

TEST(PerfettoEventParserTest,
     ParseAndProcessReturnsFalseWhenApplicationUninitialized) {
  ScopedParsingErrorCapture capture;

  xprof::traceviewer::protos::Trace trace;
  BuildTraceWithTimestamp(trace, 1000, 3000);
  std::string serialized_trace;
  ASSERT_TRUE(trace.SerializeToString(&serialized_trace));

  EXPECT_FALSE(ParseAndProcessPerfettoTraceEvents(
      reinterpret_cast<uintptr_t>(serialized_trace.data()),
      serialized_trace.size(), emscripten::val::undefined(),
      /*normalize_timestamps=*/true));

  emscripten::val errors = capture.errors();
  ASSERT_EQ(errors["length"].as<int>(), 1);
  EXPECT_EQ(errors[0].as<std::string>(),
            "Application is not initialized when parsing Perfetto trace");
}

std::vector<std::string> GetEntryNames(const FlameChartTimelineData& data) {
  std::vector<std::string> names;
  names.reserve(data.total_events());
  for (size_t i = 0; i < data.total_events(); ++i) {
    names.emplace_back(data.GetEntryName(i));
  }
  return names;
}

std::vector<std::string> GetGroupNames(const FlameChartTimelineData& data) {
  std::vector<std::string> names;
  names.reserve(data.groups.size());
  for (const auto& group : data.groups) {
    names.push_back(group.name);
  }
  return names;
}

void PopulatePriorDataset(DataProvider& data_provider, Timeline& timeline) {
  xprof::traceviewer::protos::Trace prior_trace;
  {
    auto* packet = prior_trace.add_packet();
    packet->set_timestamp(0);
    auto* desc = packet->mutable_track_descriptor();
    desc->set_uuid(98);
    auto* process = desc->mutable_process();
    process->set_pid(1);
    process->set_process_name("OldProcess");
  }
  {
    auto* packet = prior_trace.add_packet();
    packet->set_timestamp(0);
    auto* desc = packet->mutable_track_descriptor();
    desc->set_uuid(99);
    auto* thread = desc->mutable_thread();
    thread->set_pid(1);
    thread->set_tid(99);
    thread->set_thread_name("OldThread");
  }
  {
    auto* packet = prior_trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(100'000'000);
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(99);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_BEGIN);
    event->set_name("OldSlice");
  }
  {
    auto* packet = prior_trace.add_packet();
    packet->set_trusted_packet_sequence_id(1);
    packet->set_timestamp(200'000'000);
    auto* event = packet->mutable_track_event();
    event->set_track_uuid(99);
    event->set_type(xprof::traceviewer::protos::TrackEvent::TYPE_SLICE_END);
  }
  std::string serialized_prior;
  ASSERT_TRUE(prior_trace.SerializeToString(&serialized_prior));
  ParsedTraceEvents parsed_prior =
      ParsePerfettoTraceEvents(serialized_prior.data(), serialized_prior.size(),
                               /*normalize_timestamps=*/true);
  ASSERT_EQ(parsed_prior.parsing_status, ParsingStatus::kSuccess);
  data_provider.ProcessTraceEvents(parsed_prior, timeline);
  timeline.set_full_trace_loaded(false);
  timeline.set_is_compacted(true);
  timeline.set_window_at_full_resolution(false);
  timeline.set_is_incremental_loading(true);
}

TEST(PerfettoEventParserTest,
     ParseAndProcessResetsPriorDatasetAndSetsFullTraceFlags) {
  ScopedParsingErrorCapture capture;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  ASSERT_NO_FATAL_FAILURE(PopulatePriorDataset(data_provider, timeline));

  int redraw_count = 0;
  timeline.set_redraw_callback([&redraw_count] { ++redraw_count; });

  xprof::traceviewer::protos::Trace trace;
  BuildTraceWithTimestamp(trace, 1000, 3000);
  std::string serialized_trace;
  ASSERT_TRUE(trace.SerializeToString(&serialized_trace));

  EXPECT_TRUE(ParseAndProcessPerfettoTraceEvents(
      reinterpret_cast<uintptr_t>(serialized_trace.data()),
      serialized_trace.size(), emscripten::val::undefined(), data_provider,
      timeline, /*normalize_timestamps=*/true));

  EXPECT_EQ(capture.errors()["length"].as<int>(), 0);
  EXPECT_TRUE(timeline.full_trace_loaded());
  EXPECT_FALSE(timeline.is_compacted());
  EXPECT_TRUE(timeline.window_at_full_resolution());
  EXPECT_FALSE(timeline.is_incremental_loading());
  EXPECT_GE(redraw_count, 1);
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              ::testing::ElementsAre("TestSlice"));
  EXPECT_THAT(GetGroupNames(timeline.timeline_data()),
              ::testing::Not(::testing::Contains("OldProcess")));
  EXPECT_THAT(GetGroupNames(timeline.timeline_data()),
              ::testing::Not(::testing::Contains("OldThread")));
  EXPECT_EQ(timeline.last_fetch_request_range(), timeline.data_time_range());
}

TEST(PerfettoEventParserTest,
     ParseAndProcessInitializesLastFetchRequestRangeFromUrlRange) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::traceviewer::protos::Trace trace;
  // 1 ms (1,000 us) to 100 ms (100,000 us), below normalization threshold.
  BuildTraceWithTimestamp(trace, 1'000'000, 100'000'000);
  std::string serialized_trace;
  ASSERT_TRUE(trace.SerializeToString(&serialized_trace));

  emscripten::val url_range = emscripten::val::array();
  url_range.set(0, 40.0);
  url_range.set(1, 50.0);

  EXPECT_TRUE(ParseAndProcessPerfettoTraceEvents(
      reinterpret_cast<uintptr_t>(serialized_trace.data()),
      serialized_trace.size(), url_range, data_provider, timeline,
      /*normalize_timestamps=*/true));

  EXPECT_TRUE(timeline.full_trace_loaded());
  EXPECT_FALSE(timeline.is_compacted());
  EXPECT_TRUE(timeline.window_at_full_resolution());
  EXPECT_FALSE(timeline.is_incremental_loading());
  // [40 ms, 50 ms] = [40,000 us, 50,000 us], scaled by kFetchRatio (3.0).
  EXPECT_EQ(timeline.last_fetch_request_range(), TimeRange(30000.0, 60000.0));
}

TEST(PerfettoEventParserTest,
     ParseAndProcessInvalidTracePreservesPopulatedDataset) {
  ScopedParsingErrorCapture capture;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  ASSERT_NO_FATAL_FAILURE(PopulatePriorDataset(data_provider, timeline));
  const TimeRange initial_fetch_range = timeline.last_fetch_request_range();
  int redraw_count = 0;
  timeline.set_redraw_callback([&redraw_count] { ++redraw_count; });

  std::string invalid_trace = "invalid trace";
  EXPECT_FALSE(ParseAndProcessPerfettoTraceEvents(
      reinterpret_cast<uintptr_t>(invalid_trace.data()), invalid_trace.size(),
      emscripten::val::undefined(), data_provider, timeline,
      /*normalize_timestamps=*/true));

  emscripten::val errors = capture.errors();
  ASSERT_EQ(errors["length"].as<int>(), 1);
  EXPECT_EQ(errors[0].as<std::string>(), "Failed to parse Perfetto trace");
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.window_at_full_resolution());
  EXPECT_TRUE(timeline.is_incremental_loading());
  EXPECT_EQ(redraw_count, 0);
  EXPECT_EQ(timeline.last_fetch_request_range(), initial_fetch_range);
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              ::testing::ElementsAre("OldSlice"));
  EXPECT_THAT(GetGroupNames(timeline.timeline_data()),
              ::testing::Contains("OldProcess"));
  EXPECT_THAT(GetGroupNames(timeline.timeline_data()),
              ::testing::Contains("OldThread"));
}

}  // namespace
}  // namespace traceviewer
