#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_pb_event_parser.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/bind.h>
#include <emscripten/emscripten.h>
#include <emscripten/val.h>
#endif

#include <any>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "tsl/profiler/lib/context_types.h"
#include "xprof/convert/trace_viewer/delta_series/zstd_compression.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#ifdef __EMSCRIPTEN__
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event_parser_core.h"
#endif
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {
namespace {

using ::testing::AllOf;
using ::testing::Contains;
using ::testing::DoubleEq;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Field;
using ::testing::Not;

constexpr uint64_t kDurationPhaseBeginBit = 1ULL << 61;
constexpr uint64_t kDurationPhaseEndBit = 1ULL << 62;

std::vector<std::string> GetEntryNames(const FlameChartTimelineData& data) {
  std::vector<std::string> names;
  names.reserve(data.total_events());
  for (size_t i = 0; i < data.total_events(); ++i) {
    names.emplace_back(data.GetEntryName(i));
  }
  return names;
}
struct CompressedTestFrame {
  size_t uncompressed_size = 0;
  std::string compressed;
};

// Serializes and Zstd-compresses a TraceDataResponse for incremental frame
// tests.
absl::StatusOr<std::string> CompressTraceDataResponse(
    const xprof::TraceDataResponse& response,
    size_t* uncompressed_size = nullptr) {
  std::string serialized;
  if (!response.SerializeToString(&serialized)) {
    return absl::InternalError("Failed to serialize TraceDataResponse.");
  }
  if (uncompressed_size != nullptr) {
    *uncompressed_size = serialized.size();
  }
  return tensorflow::profiler::ZstdCompression::Compress(serialized);
}

absl::Status AppendCompressedXChunkFrame(const xprof::TraceDataResponse& frame,
                                         std::string& out) {
  absl::StatusOr<std::string> compressed = CompressTraceDataResponse(frame);
  if (!compressed.ok()) {
    return compressed.status();
  }
  const uint32_t len = static_cast<uint32_t>(compressed->size());
  const char len_bytes[4] = {
      static_cast<char>(len & 0xff),
      static_cast<char>((len >> 8) & 0xff),
      static_cast<char>((len >> 16) & 0xff),
      static_cast<char>((len >> 24) & 0xff),
  };
  out.append(len_bytes, 4);
  out.append(*compressed);
  return absl::OkStatus();
}

// Clears persistent static incremental parser cache state on scope exit so
// tests do not leak cached state to subsequent test cases.
class IncrementalCacheCleanup {
 public:
  IncrementalCacheCleanup() = default;
  IncrementalCacheCleanup(const IncrementalCacheCleanup&) = delete;
  IncrementalCacheCleanup& operator=(const IncrementalCacheCleanup&) = delete;
  ~IncrementalCacheCleanup() { Clear(); }

  void Clear() {
    if (cleared_) {
      return;
    }
    cleared_ = true;
    SetMaxCachedPackedBytesForTest(512ULL * 1024 * 1024);
    SetIncrementalStepTimeBudgetForTest(absl::Milliseconds(8));
    SetIncrementalStepClockForTest(nullptr);
    // Starting an initial session on a fresh DataProvider and Timeline triggers
    // ClearPersistentCache() (CancelIncrementalTraceEvents alone only resets
    // transient cursors).
    ColorPalette reset_palette = ColorPalette::Default();
    DataProvider reset_dp;
    Timeline reset_tl(reset_palette);
    BeginIncrementalTraceEvents(std::nullopt, reset_dp, reset_tl);
    CancelIncrementalTraceEvents(reset_dp, reset_tl);
  }

 private:
  bool cleared_ = false;
};

void AddCompleteEventTrack(xprof::TraceDataResponse& frame,
                           xprof::Process& proc, uint32_t tid,
                           absl::string_view thread_name, int num_events) {
  xprof::Thread* thread = proc.add_threads();
  thread->set_id(tid);
  thread->set_name(thread_name);
  xprof::TraceEventSeries* series = frame.add_complete_events();
  series->mutable_metadata()->set_process_id(proc.id());
  series->mutable_metadata()->set_thread_id(tid);
  for (int i = 0; i < num_events; ++i) {
    series->add_deltas(1'000'000'000ULL);
    series->add_durations(500'000'000ULL);
    series->add_name_refs(1);
    series->add_event_metadata();
  }
}

// Builds, serializes, and Zstd-compresses a single-event TraceDataResponse.
absl::StatusOr<CompressedTestFrame> CompressSingleEventFrame(
    absl::string_view event_name) {
  xprof::TraceDataResponse frame;
  frame.add_interned_strings("");
  frame.add_interned_strings(event_name);
  xprof::Process* proc = frame.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  AddCompleteEventTrack(frame, *proc, /*tid=*/10, "XLA Ops", /*num_events=*/1);

  size_t uncompressed_size = 0;
  absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame, &uncompressed_size);
  if (!compressed.ok()) {
    return compressed.status();
  }
  return CompressedTestFrame{
      .uncompressed_size = uncompressed_size,
      .compressed = *std::move(compressed),
  };
}

// Builds, serializes, and Zstd-compresses a two-track TraceDataResponse so
// incremental unmarshaling and cached-block replay span multiple steps.
absl::StatusOr<std::string> CompressMultiEventFrame(
    absl::string_view event_name, int events_per_track = 10,
    uint64_t full_timespan_end_ps = 20'000'000'000ULL) {
  xprof::TraceDataResponse frame;
  frame.set_full_timespan_start_ps(0ULL);
  frame.set_full_timespan_end_ps(full_timespan_end_ps);
  frame.add_interned_strings("");
  frame.add_interned_strings(event_name);
  xprof::Process* proc = frame.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  AddCompleteEventTrack(frame, *proc, /*tid=*/10, "XLA Ops", events_per_track);
  AddCompleteEventTrack(frame, *proc, /*tid=*/11, "XLA Ops 2",
                        events_per_track);
  return CompressTraceDataResponse(frame);
}

void AppendFramedBytes(std::string& out, absl::string_view payload) {
  const uint32_t len = static_cast<uint32_t>(payload.size());
  const char len_bytes[4] = {
      static_cast<char>(len & 0xff),
      static_cast<char>((len >> 8) & 0xff),
      static_cast<char>((len >> 16) & 0xff),
      static_cast<char>((len >> 24) & 0xff),
  };
  out.append(len_bytes, 4);
  out.append(payload.data(), payload.size());
}

absl::Status AppendFramedResponse(std::string& out,
                                  const xprof::TraceDataResponse& frame) {
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  if (!compressed.ok()) {
    return compressed.status();
  }
  AppendFramedBytes(out, *compressed);
  return absl::OkStatus();
}

}  // namespace

TEST(TracePbEventParserIncrementalTest,
     SkipsCorruptZstdAndInvalidProtobufFrames) {
  IncrementalCacheCleanup cleanup_guard;

  // Frame 1: invalid Zstd bytes (triggers !decompressed_view.ok() branch).
  const std::string bad_zstd = "not valid zstd data";

  // Frame 2: valid Zstd frame containing invalid protobuf bytes (triggers
  // !response->ParseFromString(*decompressed_view) branch).
  const absl::StatusOr<std::string> bad_proto_compressed =
      tensorflow::profiler::ZstdCompression::Compress("\x08");
  ASSERT_TRUE(bad_proto_compressed.ok());

  // Frame 3: valid compressed TraceDataResponse to confirm incremental
  // decoding continues cleanly after skipping corrupt frames.
  const absl::StatusOr<CompressedTestFrame> valid_frame =
      CompressSingleEventFrame("valid_after_corrupt");
  ASSERT_TRUE(valid_frame.ok());

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  AppendFramedBytes(xchn_payload, bad_zstd);
  AppendFramedBytes(xchn_payload, *bad_proto_compressed);
  AppendFramedBytes(xchn_payload, valid_frame->compressed);

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());
  while (StepIncrementalTraceEvents(100, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);

  ASSERT_EQ(timeline.GetEntryCount(), 1u);
  EXPECT_THAT(timeline.GetEventName(0), Eq("valid_after_corrupt"));
}

TEST(TracePbEventParserIncrementalTest,
     ResetAndClearPersistentCacheReleasesZstdDecompressorBuffer) {
  constexpr size_t kDefaultCapacity =
      tensorflow::profiler::ZstdDecompressorContext::kDefaultBufferSize;

  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // Step 1: Sub-default frame (<= kDefaultCapacity) stays reusable across
  // frames and releases back to 0 on FinishIncrementalTraceEvents
  // (session.Reset()).
  const absl::StatusOr<CompressedTestFrame> sub_default_frame =
      CompressSingleEventFrame(std::string(64 * 1024, 's'));
  ASSERT_TRUE(sub_default_frame.ok());
  ASSERT_LE(sub_default_frame->uncompressed_size, kDefaultCapacity);

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(sub_default_frame->compressed.data()),
      sub_default_frame->compressed.size());
  StepIncrementalTraceEvents(1, data_provider, timeline);
  ASSERT_GT(GetZstdDecompressorCapacityForTest(), 0u);
  ASSERT_LE(GetZstdDecompressorCapacityForTest(), kDefaultCapacity);

  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_EQ(GetZstdDecompressorCapacityForTest(), 0u);

  // Step 2: Sub-default frame (<= kDefaultCapacity) releases back to 0 on
  // CancelIncrementalTraceEvents (session.Reset()).
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(sub_default_frame->compressed.data()),
      sub_default_frame->compressed.size());
  StepIncrementalTraceEvents(1, data_provider, timeline);
  ASSERT_GT(GetZstdDecompressorCapacityForTest(), 0u);

  CancelIncrementalTraceEvents(data_provider, timeline);
  EXPECT_EQ(GetZstdDecompressorCapacityForTest(), 0u);

  // Step 3: Sub-default frame (<= kDefaultCapacity) releases back to 0 when
  // ParseAndProcessCompressedTraceEvents calls ClearPersistentCache().
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(sub_default_frame->compressed.data()),
      sub_default_frame->compressed.size());
  StepIncrementalTraceEvents(1, data_provider, timeline);
  ASSERT_GT(GetZstdDecompressorCapacityForTest(), 0u);

  xprof::TraceDataResponse small_frame;
  std::string serialized_small;
  ASSERT_TRUE(small_frame.SerializeToString(&serialized_small));
  const absl::StatusOr<std::string> compressed_small =
      tensorflow::profiler::ZstdCompression::Compress(serialized_small);
  ASSERT_TRUE(compressed_small.ok());

  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed_small->data()),
      compressed_small->size(), std::nullopt, data_provider, timeline);
  EXPECT_EQ(GetZstdDecompressorCapacityForTest(), 0u);

  // Step 4: Oversized frame (> kDefaultCapacity) releases immediately after
  // ParseFromString (and on truncated-body decode failure) without waiting for
  // FinishIncrementalTraceEvents or CancelIncrementalTraceEvents.
  const absl::StatusOr<CompressedTestFrame> large_frame =
      CompressSingleEventFrame(std::string(kDefaultCapacity + 1024, 'x'));
  ASSERT_TRUE(large_frame.ok());
  ASSERT_GT(large_frame->uncompressed_size, kDefaultCapacity);

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(large_frame->compressed.data()),
      large_frame->compressed.size());
  StepIncrementalTraceEvents(1, data_provider, timeline);
  EXPECT_EQ(GetZstdDecompressorCapacityForTest(), 0u);
  FinishIncrementalTraceEvents(data_provider, timeline);

  ASSERT_GT(large_frame->compressed.size(), 8u);
  const absl::string_view truncated_large(large_frame->compressed.data(),
                                          large_frame->compressed.size() - 5);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(truncated_large.data()),
      truncated_large.size());
  StepIncrementalTraceEvents(1, data_provider, timeline);
  EXPECT_EQ(GetZstdDecompressorCapacityForTest(), 0u);
  CancelIncrementalTraceEvents(data_provider, timeline);
}

TEST(TracePbEventParserIncrementalTest,
     IncrementalRefetchRetainsSparseCoreTecSubTracks) {
  using ::testing::AllOf;
  using ::testing::Contains;
  using ::testing::Field;

  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse initial_frame;
  initial_frame.add_interned_strings("");
  initial_frame.add_interned_strings("tec0_op");
  initial_frame.add_interned_strings("tec1_op");
  initial_frame.set_full_timespan_start_ps(0ULL);
  initial_frame.set_full_timespan_end_ps(100000000000ULL);  // 100 ms

  xprof::Process* proc = initial_frame.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("/device:TPU:0 SparseCore 0");
  // Process must be expanded (default for <5 processes) and have >=2 TEC
  // threads so DataProvider::PopulateTecTracks creates the "TEC Tracks"
  // container at kThreadNestingLevel and TEC 0..1 at kSubTrackNestingLevel.
  xprof::Thread* th0 = proc->add_threads();
  th0->set_id(85);
  th0->set_name("TEC 0");
  xprof::Thread* th1 = proc->add_threads();
  th1->set_id(86);
  th1->set_name("TEC 1");

  const auto populate_tec_series = [](xprof::TraceEventSeries* series,
                                      uint32_t pid, uint32_t tid,
                                      uint32_t name_ref) {
    series->mutable_metadata()->set_process_id(pid);
    series->mutable_metadata()->set_thread_id(tid);
    for (int i = 0; i < 20; ++i) {
      // Events spaced every 1 ms (1,000,000,000 ps), duration 0.5 ms.
      series->add_deltas(1000000000ULL);
      series->add_durations(500000000ULL);
      series->add_name_refs(name_ref);
      series->add_event_metadata();
    }
  };
  populate_tec_series(initial_frame.add_complete_events(), 1, 85, 1);
  populate_tec_series(initial_frame.add_complete_events(), 1, 86, 2);

  std::string serialized;
  ASSERT_TRUE(initial_frame.SerializeToString(&serialized));
  const absl::StatusOr<std::string> compressed =
      tensorflow::profiler::ZstdCompression::Compress(serialized);
  ASSERT_TRUE(compressed.ok());

  // Set threshold low enough that initial overview load arms the in-memory
  // block cache.
  timeline.set_max_uncompacted_overview_entries_for_test(16);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
  while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  // Verify the initial group hierarchy created "TEC Tracks" (collapsed by
  // default) and leaf sub-tracks "TEC 0" and "TEC 1" at kSubTrackNestingLevel.
  ASSERT_THAT(
      timeline.timeline_data().groups,
      AllOf(
          Contains(AllOf(Field("name", &Group::name, kTecTracksGroupName),
                         Field("nesting_level", &Group::nesting_level,
                               kThreadNestingLevel),
                         Field("has_children", &Group::has_children, true),
                         Field("expanded", &Group::expanded, false))),
          Contains(AllOf(Field("name", &Group::name, "TEC 0"),
                         Field("nesting_level", &Group::nesting_level,
                               kSubTrackNestingLevel),
                         Field("has_children", &Group::has_children, false))),
          Contains(AllOf(Field("name", &Group::name, "TEC 1"),
                         Field("nesting_level", &Group::nesting_level,
                               kSubTrackNestingLevel),
                         Field("has_children", &Group::has_children, false)))));

  // 1. Zoom-in cached refetch over [0.5, 5.5] ms while "TEC Tracks" is
  // collapsed: both TEC 0 and TEC 1 events in the window must be retained so
  // the collapsed "TEC Tracks" preview row stays populated.
  BeginIncrementalTraceEvents(std::make_pair(0.5, 5.5), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              Contains("tec0_op").Times(5));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              Contains("tec1_op").Times(5));

  // 2. Expand "TEC Tracks" (via RevealEvent) and perform another zoom-in
  // cached refetch over [1.6, 4.4] ms: visible leaf sub-tracks TEC 0 and TEC 1
  // at kSubTrackNestingLevel must remain in active_track_filter and retain
  // their in-window events (starting at 2.0, 3.0, and 4.0 ms).
  timeline.RevealEvent(0);
  ASSERT_THAT(timeline.timeline_data().groups,
              Contains(AllOf(Field("name", &Group::name, kTecTracksGroupName),
                             Field("expanded", &Group::expanded, true))));

  BeginIncrementalTraceEvents(std::make_pair(1.6, 4.4), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              Contains("tec0_op").Times(3));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              Contains("tec1_op").Times(3));

  cleanup_guard.Clear();
  EXPECT_FALSE(HasCachedTraceEventsIncremental());
}

TEST(TracePbEventParserIncrementalTest,
     HasFlushedIncrementalTraceEventsTracksFirstTimelineFlushAndResets) {
  using ::testing::Contains;
  using ::testing::Field;

  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // 1. Metadata-only frame (timespan/details/interned_strings plus
  // metadata.processes and threads, but no complete/async/counter events)
  // appends Phase::kMetadata batch events without flushing the timeline.
  xprof::TraceDataResponse metadata_only;
  metadata_only.set_full_timespan_start_ps(0ULL);
  metadata_only.set_full_timespan_end_ps(10'000'000'000ULL);
  metadata_only.add_interned_strings("");
  auto* detail = metadata_only.add_details();
  detail->set_name("mpmd_pipeline_view");
  detail->set_value(false);
  xprof::Process* metadata_proc =
      metadata_only.mutable_metadata()->add_processes();
  metadata_proc->set_id(1);
  metadata_proc->set_name("metadata_only_process");
  xprof::Thread* metadata_thread = metadata_proc->add_threads();
  metadata_thread->set_id(10);
  metadata_thread->set_name("XLA Ops");
  const absl::StatusOr<std::string> c_metadata =
      CompressTraceDataResponse(metadata_only);
  ASSERT_TRUE(c_metadata.ok());

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c_metadata->data()), c_metadata->size());
  EXPECT_FALSE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  EXPECT_TRUE(timeline.timeline_data().groups.empty());

  // 2. Multi-step Frame 1 exceeding max_events_per_step keeps
  // HasFlushedIncrementalTraceEvents() false on step 1 (at_frame_boundary ==
  // false) and sets it true once step 2 reaches the frame boundary and flushes.
  // Process 1 carries no metadata in this frame, so its group name must come
  // from the earlier metadata-only frame.
  xprof::TraceDataResponse multi_event_frame;
  multi_event_frame.add_interned_strings("");
  multi_event_frame.add_interned_strings("op_step");
  xprof::Process* proc = multi_event_frame.mutable_metadata()->add_processes();
  proc->set_id(2);
  proc->set_name("host:0 /device:TPU:1");
  xprof::Thread* thread = proc->add_threads();
  thread->set_id(10);
  thread->set_name("XLA Ops");
  for (uint32_t pid = 1; pid <= 2; ++pid) {
    xprof::TraceEventSeries* series = multi_event_frame.add_complete_events();
    series->mutable_metadata()->set_process_id(pid);
    series->mutable_metadata()->set_thread_id(10);
    for (int i = 0; i < 2; ++i) {
      series->add_deltas(1'000'000'000ULL);
      series->add_durations(500'000'000ULL);
      series->add_name_refs(1);
      series->add_event_metadata();
    }
  }
  const absl::StatusOr<std::string> c_events =
      CompressTraceDataResponse(multi_event_frame);
  ASSERT_TRUE(c_events.ok());

  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c_events->data()), c_events->size());
  EXPECT_TRUE(StepIncrementalTraceEvents(/*max_events_per_step=*/2,
                                         data_provider, timeline));
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());

  EXPECT_FALSE(StepIncrementalTraceEvents(/*max_events_per_step=*/10,
                                          data_provider, timeline));
  EXPECT_TRUE(HasFlushedIncrementalTraceEvents());
  EXPECT_THAT(timeline.timeline_data().groups,
              Contains(Field("name", &Group::name, "metadata_only_process")));

  // 3. FinishIncrementalTraceEvents resets the session and flush flag.
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());

  // 4. CancelIncrementalTraceEvents on a fresh initial load also resets the
  // flush flag.
  const absl::StatusOr<CompressedTestFrame> single_frame =
      CompressSingleEventFrame("cancel_op");
  ASSERT_TRUE(single_frame.ok());
  DataProvider cancel_data_provider;
  Timeline cancel_timeline(palette);
  BeginIncrementalTraceEvents(std::nullopt, cancel_data_provider,
                              cancel_timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(single_frame->compressed.data()),
      single_frame->compressed.size());
  EXPECT_FALSE(StepIncrementalTraceEvents(
      /*max_events_per_step=*/10, cancel_data_provider, cancel_timeline));
  EXPECT_TRUE(HasFlushedIncrementalTraceEvents());
  CancelIncrementalTraceEvents(cancel_data_provider, cancel_timeline);
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
}

TEST(TracePbEventParserIncrementalTest,
     HasFlushedIncrementalTraceEventsStaysFalseOnSubsequentUnfilteredSession) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  const absl::StatusOr<std::string> compressed =
      CompressMultiEventFrame("unfiltered_refetch_op");
  ASSERT_TRUE(compressed.ok());

  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size(),
      std::nullopt, data_provider, timeline);
  ASSERT_TRUE(data_provider.HasKnownTracks());
  ASSERT_FALSE(HasCachedTraceEventsIncremental());

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
  EXPECT_TRUE(StepIncrementalTraceEvents(/*max_events_per_step=*/5,
                                         data_provider, timeline));
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  EXPECT_FALSE(StepIncrementalTraceEvents(/*max_events_per_step=*/20,
                                          data_provider, timeline));
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
}

TEST(TracePbEventParserIncrementalTest,
     HasFlushedIncrementalTraceEventsStaysFalseOnFilteredUncachedSession) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  const absl::StatusOr<std::string> compressed =
      CompressMultiEventFrame("filtered_refetch_op");
  ASSERT_TRUE(compressed.ok());

  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size(),
      std::nullopt, data_provider, timeline);
  ASSERT_TRUE(data_provider.HasKnownTracks());
  ASSERT_FALSE(HasCachedTraceEventsIncremental());

  BeginIncrementalTraceEvents(std::make_pair(0.0, 10.0), data_provider,
                              timeline);
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
  EXPECT_TRUE(StepIncrementalTraceEvents(/*max_events_per_step=*/5,
                                         data_provider, timeline));
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  EXPECT_FALSE(StepIncrementalTraceEvents(/*max_events_per_step=*/20,
                                          data_provider, timeline));
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
}

TEST(TracePbEventParserIncrementalTest,
     HasFlushedIncrementalTraceEventsStaysFalseOnCachedStoreReplay) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  const absl::StatusOr<std::string> compressed =
      CompressMultiEventFrame("cached_op");
  ASSERT_TRUE(compressed.ok());

  timeline.set_max_uncompacted_overview_entries_for_test(8);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
  EXPECT_FALSE(StepIncrementalTraceEvents(/*max_events_per_step=*/50,
                                          data_provider, timeline));
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());

  BeginIncrementalTraceEvents(std::make_pair(1.0, 8.0), data_provider,
                              timeline);
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  EXPECT_TRUE(StepIncrementalTraceEvents(/*max_events_per_step=*/4,
                                         data_provider, timeline));
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  EXPECT_FALSE(StepIncrementalTraceEvents(/*max_events_per_step=*/20,
                                          data_provider, timeline));
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
}

TEST(TracePbEventParserIncrementalTest,
     CachedRefetchBinsSubPixelLeafRectsAndEmitsRawOnDeepZoom) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("wide_parent");
  f0.add_interned_strings("tiny_leaf");
  f0.add_interned_strings("flow_leaf");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(1000000000000ULL);  // 1000 ms

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  auto* series = f0.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);

  // Wide parent rect covering [0, 50] ms (50,000 us).
  series->add_deltas(0ULL);
  series->add_durations(50000000000ULL);
  series->add_name_refs(1);
  series->add_event_metadata();

  // 20,000 tiny 1 us leaf rects spaced 2 us apart across [0, 40] ms, with
  // flow-tagged leaves at indices 500 and 1500 that must never be coalesced.
  constexpr int kTinyEvents = 20000;
  for (int i = 0; i < kTinyEvents; ++i) {
    series->add_deltas(i == 0 ? 1000000ULL : 2000000ULL);  // +2 us each
    series->add_durations(1000000ULL);                     // 1 us
    auto* meta = series->add_event_metadata();
    if (i == 500 || i == 1500) {
      series->add_name_refs(3);
      meta->set_flow_id(42);
    } else {
      series->add_name_refs(2);
    }
  }

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  ASSERT_TRUE(c0.ok());

  timeline.set_max_uncompacted_overview_entries_for_test(512);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  // 1. Wide local refetch over [0, 800] ms (min_bin ~= 97.6 us >> 1 us):
  // sub-pixel leaf bursts coalesce down to ~400 bins, while the wide parent
  // and flow endpoints stay intact and window_at_full_resolution() stays true.
  BeginIncrementalTraceEvents(std::make_pair(0.0, 800.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_TRUE(timeline.window_at_full_resolution());
  const FlameChartTimelineData& wide_data = timeline.timeline_data();
  const size_t wide_count = wide_data.total_events();
  EXPECT_GT(wide_count, 10u);
  EXPECT_LT(wide_count, 2000u);
  EXPECT_TRUE(wide_data.flow_lines_by_flow_id.contains("42"));
  bool found_wide_parent = false;
  for (size_t i = 0; i < wide_count; ++i) {
    if (wide_data.GetEntryName(i) == "wide_parent") {
      found_wide_parent = true;
      break;
    }
  }
  EXPECT_TRUE(found_wide_parent);

  // 2. Deep local refetch over [0, 4] ms (min_bin ~= 0.49 us < 1 us): all raw
  // leaf rects inside [0, 4] ms emit unbinned (1 wide_parent + 2000 tiny).
  BeginIncrementalTraceEvents(std::make_pair(0.0, 4.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_EQ(timeline.timeline_data().total_events(), 2001u);
}

namespace {

// Streams a while_loop span that closes, enclosing a region span that never
// closes and is cancelled, enclosing child_1, then child_2 after region.
std::string MakeCancelledOpenSpanXchnPayload() {
  // Frame 1: while_loop starts at 1000 us and region at 1050 us, both still
  // open (partial durations tagged with kDurationPhaseBeginBit), and child_1
  // runs [1100, 1300] us inside region.
  xprof::TraceDataResponse frame1;
  frame1.add_interned_strings("");
  frame1.add_interned_strings("while_loop");
  frame1.add_interned_strings("region");
  frame1.add_interned_strings("child_1");
  auto* proc1 = frame1.mutable_metadata()->add_processes();
  proc1->set_id(1);
  proc1->set_name("host:0 /device:TPU:0");
  auto* th1 = proc1->add_threads();
  th1->set_id(10);
  th1->set_name("XLA Ops");
  auto* series1 = frame1.add_complete_events();
  series1->mutable_metadata()->set_process_id(1);
  series1->mutable_metadata()->set_thread_id(10);
  series1->add_deltas(1000000000ULL);
  series1->add_durations(500000000ULL | kDurationPhaseBeginBit);
  series1->add_name_refs(1);
  series1->add_event_metadata();
  series1->add_deltas(50000000ULL);
  series1->add_durations(450000000ULL | kDurationPhaseBeginBit);
  series1->add_name_refs(2);
  series1->add_event_metadata();
  series1->add_deltas(50000000ULL);
  series1->add_durations(200000000ULL);
  series1->add_name_refs(3);
  series1->add_event_metadata();

  // Frame 2: while_loop closes at 2500 us (kDurationPhaseEndBit), region never
  // closes and is cancelled (both phase bits), and child_2 runs [1600, 1900]
  // us.
  xprof::TraceDataResponse frame2;
  frame2.add_interned_strings("child_2");
  auto* series2 = frame2.add_complete_events();
  series2->mutable_metadata()->set_process_id(1);
  series2->mutable_metadata()->set_thread_id(10);
  series2->add_deltas(1000000000ULL);
  series2->add_durations(1500000000ULL | kDurationPhaseEndBit);
  series2->add_name_refs(1);
  series2->add_event_metadata();
  series2->add_deltas(50000000ULL);
  series2->add_durations(850000000ULL | kDurationPhaseBeginBit |
                         kDurationPhaseEndBit);
  series2->add_name_refs(2);
  series2->add_event_metadata();
  series2->add_deltas(550000000ULL);
  series2->add_durations(300000000ULL);
  series2->add_name_refs(4);
  series2->add_event_metadata();

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  EXPECT_TRUE(AppendCompressedXChunkFrame(frame1, xchn_payload).ok());
  EXPECT_TRUE(AppendCompressedXChunkFrame(frame2, xchn_payload).ok());
  return xchn_payload;
}

// Expects region gone after the stream finishes: child_1 moves up to level 1,
// and while_loop gets region's self time back.
void ExpectCancelledOpenSpanRemoved(const FlameChartTimelineData& data) {
  ASSERT_EQ(data.total_events(), 3u);
  EXPECT_EQ(data.GetEntryName(0), "while_loop");
  EXPECT_DOUBLE_EQ(data.EntryStartUs(0), 1000.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(0), 1500.0);
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(0), 1000.0);
  EXPECT_EQ(data.GetEntryName(1), "child_1");
  EXPECT_EQ(data.GetEntryName(2), "child_2");
  EXPECT_EQ(data.GetEntryLevelSafe(0), 0);
  EXPECT_EQ(data.GetEntryLevelSafe(1), 1);
  EXPECT_EQ(data.GetEntryLevelSafe(2), 1);
}

}  // namespace

TEST(TracePbEventParserIncrementalTest, XchnCancelRemovesAbandonedOpenSpan) {
  using ::testing::ElementsAre;
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  // Stay on the cached-track path, which commits every step.
  timeline.set_max_uncompacted_overview_entries_for_test(200'000);
  DataProvider data_provider;
  const std::string xchn_payload = MakeCancelledOpenSpanXchnPayload();

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());

  EXPECT_TRUE(StepIncrementalTraceEvents(1, data_provider, timeline));
  ASSERT_EQ(timeline.timeline_data().total_events(), 3u);
  EXPECT_EQ(timeline.timeline_data().GetEntryName(1), "region");
  EXPECT_EQ(timeline.timeline_data().entry_levels[2], 2);

  // The cancellation removes region before the end of the stream, which would
  // otherwise drop it only as a span that never closed.
  EXPECT_FALSE(StepIncrementalTraceEvents(1, data_provider, timeline));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              ElementsAre("while_loop", "child_1", "child_2"));
  FinishIncrementalTraceEvents(data_provider, timeline);
  ExpectCancelledOpenSpanRemoved(timeline.timeline_data());
}

TEST(TracePbEventParserIncrementalTest,
     XchnCancelRemovesAbandonedOpenSpanOnPackedPath) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  const std::string xchn_payload = MakeCancelledOpenSpanXchnPayload();

  // The default budget streams an unfiltered load straight into packed rows.
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());
  while (StepIncrementalTraceEvents(1, data_provider, timeline)) {
  }
  EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider, timeline));
  ExpectCancelledOpenSpanRemoved(timeline.timeline_data());
}

TEST(TracePbEventParserIncrementalTest, XchnCancelledSpanDrawsNoFlow) {
  // Frame 1: `region` opens at 1000 us with flow 7 of category 3, which `dst`
  // [3000, 3100] us on another track ends, and `child` runs [1100, 1200] us.
  // Frame 2: `region` is cancelled.
  xprof::TraceDataResponse frame1;
  frame1.add_interned_strings("");
  frame1.add_interned_strings("region");
  frame1.add_interned_strings("child");
  frame1.add_interned_strings("dst");
  auto* proc1 = frame1.mutable_metadata()->add_processes();
  proc1->set_id(1);
  proc1->set_name("host:0 /device:TPU:0");
  auto* ops = proc1->add_threads();
  ops->set_id(10);
  ops->set_name("XLA Ops");
  auto* other = proc1->add_threads();
  other->set_id(11);
  other->set_name("Other");
  auto* series1 = frame1.add_complete_events();
  series1->mutable_metadata()->set_process_id(1);
  series1->mutable_metadata()->set_thread_id(10);
  series1->add_deltas(1000000000ULL);
  series1->add_durations(500000000ULL | kDurationPhaseBeginBit);
  series1->add_name_refs(1);
  auto* region_meta = series1->add_event_metadata();
  region_meta->set_flow_id(7);
  region_meta->set_flow_category(3);
  series1->add_deltas(100000000ULL);
  series1->add_durations(100000000ULL);
  series1->add_name_refs(2);
  series1->add_event_metadata();
  auto* series_dst = frame1.add_complete_events();
  series_dst->mutable_metadata()->set_process_id(1);
  series_dst->mutable_metadata()->set_thread_id(11);
  series_dst->add_deltas(3000000000ULL);
  series_dst->add_durations(100000000ULL);
  series_dst->add_name_refs(3);
  series_dst->add_event_metadata()->set_flow_id(7);
  xprof::TraceDataResponse frame2;
  auto* series2 = frame2.add_complete_events();
  series2->mutable_metadata()->set_process_id(1);
  series2->mutable_metadata()->set_thread_id(10);
  series2->add_deltas(1000000000ULL);
  series2->add_durations(600000000ULL | kDurationPhaseBeginBit |
                         kDurationPhaseEndBit);
  series2->add_name_refs(1);
  series2->add_event_metadata();
  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame1, xchn_payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame2, xchn_payload).ok());

  // On both the cached-track path, which commits every step, and the packed
  // streaming path.
  for (const size_t max_uncompacted : {size_t{200'000}, size_t{0}}) {
    SCOPED_TRACE(max_uncompacted);
    IncrementalCacheCleanup cleanup_guard;
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    if (max_uncompacted > 0) {
      timeline.set_max_uncompacted_overview_entries_for_test(max_uncompacted);
    }
    DataProvider data_provider;
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());
    while (StepIncrementalTraceEvents(1, data_provider, timeline)) {
    }
    FinishIncrementalTraceEvents(data_provider, timeline);
    const FlameChartTimelineData& data = timeline.timeline_data();
    EXPECT_THAT(GetEntryNames(data),
                ::testing::UnorderedElementsAre("child", "dst"));
    EXPECT_THAT(data.flow_lines, ::testing::IsEmpty());
    EXPECT_THAT(data_provider.GetFlowCategories(),
                ::testing::Not(::testing::Contains(3)));
    EXPECT_DOUBLE_EQ(timeline.fetched_data_time_range().start(), 1100.0);
    EXPECT_DOUBLE_EQ(timeline.fetched_data_time_range().end(), 3100.0);
  }
}

TEST(TracePbEventParserIncrementalTest,
     XchnRemovingEverySpanShownResetsTimeRanges) {
  // Frame 1 holds only the begin piece of `region`, which Frame 2 cancels.
  xprof::TraceDataResponse frame1;
  frame1.add_interned_strings("");
  frame1.add_interned_strings("region");
  auto* proc1 = frame1.mutable_metadata()->add_processes();
  proc1->set_id(1);
  proc1->set_name("host:0 /device:TPU:0");
  auto* th1 = proc1->add_threads();
  th1->set_id(10);
  th1->set_name("XLA Ops");
  auto* series1 = frame1.add_complete_events();
  series1->mutable_metadata()->set_process_id(1);
  series1->mutable_metadata()->set_thread_id(10);
  series1->add_deltas(1000000000ULL);
  series1->add_durations(500000000ULL | kDurationPhaseBeginBit);
  series1->add_name_refs(1);
  series1->add_event_metadata();
  xprof::TraceDataResponse frame2;
  auto* series2 = frame2.add_complete_events();
  series2->mutable_metadata()->set_process_id(1);
  series2->mutable_metadata()->set_thread_id(10);
  series2->add_deltas(1000000000ULL);
  series2->add_durations(600000000ULL | kDurationPhaseBeginBit |
                         kDurationPhaseEndBit);
  series2->add_name_refs(1);
  series2->add_event_metadata();
  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame1, xchn_payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame2, xchn_payload).ok());

  // On both the cached-track path, which commits every step, and the packed
  // streaming path.
  for (const size_t max_uncompacted : {size_t{200'000}, size_t{0}}) {
    SCOPED_TRACE(max_uncompacted);
    IncrementalCacheCleanup cleanup_guard;
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    if (max_uncompacted > 0) {
      timeline.set_max_uncompacted_overview_entries_for_test(max_uncompacted);
    }
    DataProvider data_provider;
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());
    while (StepIncrementalTraceEvents(1, data_provider, timeline)) {
      if (timeline.timeline_data().total_events() > 0) {
        EXPECT_NE(timeline.fetched_data_time_range(), TimeRange::Zero());
      }
    }
    FinishIncrementalTraceEvents(data_provider, timeline);
    EXPECT_EQ(timeline.timeline_data().total_events(), 0u);
    EXPECT_EQ(timeline.fetched_data_time_range(), TimeRange::Zero());
    EXPECT_EQ(timeline.data_time_range(), TimeRange::Zero());
    EXPECT_EQ(timeline.visible_range(), TimeRange::Zero());
  }
}

TEST(TracePbEventParserIncrementalTest,
     CachedRefetchCancelDoesNotChangeBinning) {
  // Streams `wide_parent` [0, 50] ms with 1.5 us leaves every 2 us across
  // [0, 60] ms, some crossing the end of `wide_parent`, optionally with a lone
  // cancellation of `region` [10, 55] ms (as kept by the server when it
  // deduplicates the pieces of a cancelled span), then refetches a wide window
  // that bins the leaves. Returns the refetched entries in [9.5, 10.5] ms,
  // around the start of `region`, which the leaf before it overlaps, and in
  // [49.5, 57] ms, around the ends of `wide_parent` and `region`: the cached
  // blocks split every 4,096 events (8.192 ms of leaves), which the extra
  // cancellation shifts by one event, so the bins next to block boundaries
  // (e.g. at 49.15 and 57.34 ms) can differ. The cancellation keeps the flow,
  // group and HLO metadata of the span it cancels, which binning must skip.
  auto refetch = [](bool with_cancel)
      -> std::vector<std::pair<std::string, Microseconds>> {
    IncrementalCacheCleanup cleanup_guard;
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider data_provider;

    xprof::TraceDataResponse frame;
    frame.add_interned_strings("");
    frame.add_interned_strings("wide_parent");
    frame.add_interned_strings("leaf");
    frame.add_interned_strings("region");
    frame.add_interned_strings("region_op");
    frame.add_interned_strings("region_module");
    frame.set_full_timespan_start_ps(0ULL);
    frame.set_full_timespan_end_ps(1000000000000ULL);  // 1000 ms
    auto* proc = frame.mutable_metadata()->add_processes();
    proc->set_id(1);
    proc->set_name("host:0 /device:TPU:0");
    auto* th = proc->add_threads();
    th->set_id(10);
    th->set_name("XLA Ops");
    auto* series = frame.add_complete_events();
    series->mutable_metadata()->set_process_id(1);
    series->mutable_metadata()->set_thread_id(10);
    series->add_deltas(0ULL);
    series->add_durations(50000000000ULL);
    series->add_name_refs(1);
    series->add_event_metadata();
    uint64_t prev_ts_ps = 0;
    auto add_event = [&](uint64_t ts_ps, uint64_t dur_ps, int name_ref) {
      series->add_deltas(ts_ps - prev_ts_ps);
      series->add_durations(dur_ps);
      series->add_name_refs(name_ref);
      prev_ts_ps = ts_ps;
      return series->add_event_metadata();
    };
    for (uint64_t ts_ps = 1000000ULL; ts_ps < 60000000000ULL;
         ts_ps += 2000000ULL) {
      if (with_cancel && ts_ps == 10001000000ULL) {
        xprof::TraceEventMetadata* cancel_meta = add_event(
            10000000000ULL,
            45000000000ULL | kDurationPhaseBeginBit | kDurationPhaseEndBit, 3);
        cancel_meta->set_flow_id(42);
        cancel_meta->set_flow_category(3);
        cancel_meta->set_group_id(7);
        cancel_meta->set_hlo_op_ref(4);
        cancel_meta->set_hlo_module_ref(5);
      }
      add_event(ts_ps, 1500000ULL, 2);
    }

    const absl::StatusOr<std::string> compressed =
        CompressTraceDataResponse(frame);
    EXPECT_TRUE(compressed.ok()) << compressed.status();
    if (!compressed.ok()) return {};
    timeline.set_max_uncompacted_overview_entries_for_test(512);
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
    while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
    }
    FinishIncrementalTraceEvents(data_provider, timeline);
    EXPECT_TRUE(HasCachedTraceEventsIncremental());

    BeginIncrementalTraceEvents(std::make_pair(0.0, 800.0), data_provider,
                                timeline);
    while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
    }
    FinishIncrementalTraceEvents(data_provider, timeline);
    std::vector<std::pair<std::string, Microseconds>> entries;
    const auto& data = timeline.timeline_data();
    for (size_t i = 0; i < data.total_events(); ++i) {
      if ((data.entry_start_times[i] >= 9500.0 &&
           data.entry_start_times[i] < 10500.0) ||
          (data.entry_start_times[i] >= 49500.0 &&
           data.entry_start_times[i] < 57000.0)) {
        entries.emplace_back(data.GetEntryName(i), data.entry_start_times[i]);
      }
    }
    return entries;
  };

  const std::vector<std::pair<std::string, Microseconds>> without_cancel =
      refetch(/*with_cancel=*/false);
  const std::vector<std::pair<std::string, Microseconds>> with_cancel =
      refetch(/*with_cancel=*/true);
  ASSERT_GT(without_cancel.size(), 10u);
  EXPECT_LT(without_cancel.size(), 1000u);
  // The cancelled span is not drawn, and does not bound the binned leaves: the
  // leaf overlapping its start and the leaves crossing the end of
  // `wide_parent` at 50 ms are binned the same.
  EXPECT_EQ(with_cancel, without_cancel);
}

TEST(TracePbEventParserIncrementalTest,
     CachedRefetchSkipsOutOfRangeSplitBlocks) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("early_split_op");
  f0.add_interned_strings("late_op");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(100000000000ULL);  // 100 ms

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  // Early series block containing only split-phase events in [1, 2] ms.
  auto* early = f0.add_complete_events();
  early->mutable_metadata()->set_process_id(1);
  early->mutable_metadata()->set_thread_id(10);
  early->add_deltas(1000000000ULL);
  early->add_durations(500000000ULL | kDurationPhaseBeginBit);
  early->add_name_refs(1);
  early->add_event_metadata();
  early->add_deltas(0ULL);
  early->add_durations(1000000000ULL | kDurationPhaseEndBit);
  early->add_name_refs(1);
  early->add_event_metadata();

  // Late series block containing 64 normal events in [50, 56.4] ms.
  auto* late = f0.add_complete_events();
  late->mutable_metadata()->set_process_id(1);
  late->mutable_metadata()->set_thread_id(10);
  for (int i = 0; i < 64; ++i) {
    late->add_deltas(i == 0 ? 50000000000ULL : 100000000ULL);
    late->add_durations(50000000ULL);
    late->add_name_refs(2);
    late->add_event_metadata();
  }

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  ASSERT_TRUE(c0.ok());

  timeline.set_max_uncompacted_overview_entries_for_test(16);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  // Refetch [49, 60] ms: early split block [1, 2] ms is pruned by bounds and
  // only late_op events are decoded.
  BeginIncrementalTraceEvents(std::make_pair(49.0, 60.0), data_provider,
                              timeline);
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  const FlameChartTimelineData& split_data = timeline.timeline_data();
  ASSERT_EQ(split_data.total_events(), 64u);
  for (size_t i = 0; i < split_data.total_events(); ++i) {
    EXPECT_EQ(split_data.GetEntryName(i), "late_op");
  }
}

TEST(TracePbEventParserIncrementalTest,
     CachedRefetchRespectsRawScannedEventBudgetPerStep) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("tiny_op");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(10000000000000ULL);  // 10,000 ms

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  // 270,000 tiny 1 us rects (> 262,144 raw-scanned cap per step) that bin down
  // to far fewer than 131,072 emitted rects across [0, 8000] ms.
  constexpr int kTotalEvents = 270000;
  auto* series = f0.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);
  series->mutable_deltas()->Reserve(kTotalEvents);
  series->mutable_durations()->Reserve(kTotalEvents);
  series->mutable_name_refs()->Reserve(kTotalEvents);
  series->mutable_event_metadata()->Reserve(kTotalEvents);
  for (int i = 0; i < kTotalEvents; ++i) {
    series->add_deltas(i == 0 ? 1000000ULL : 2000000ULL);  // +2 us each
    series->add_durations(1000000ULL);                     // 1 us
    series->add_name_refs(1);
    series->add_event_metadata();
  }

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  ASSERT_TRUE(c0.ok());

  timeline.set_max_uncompacted_overview_entries_for_test(512);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  BeginIncrementalTraceEvents(std::make_pair(0.0, 8000.0), data_provider,
                              timeline);
  // First step must yield before decoding all 270,000 raw events even though
  // binned output count is well below 131,072.
  EXPECT_TRUE(StepIncrementalTraceEvents(131072, data_provider, timeline));
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_GT(timeline.timeline_data().total_events(), 0u);
  EXPECT_LT(timeline.timeline_data().total_events(), 2000u);
}

TEST(TracePbEventParserNativeTest,
     LocalReplayCoalescingPreservesIdleGapsAndDetailLookups) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("isolated_a");
  f0.add_interned_strings("isolated_b");
  f0.add_interned_strings("burst_op");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(10000000000000ULL);  // 10,000 ms

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  auto* series = f0.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);

  // Two 10 us leaf rects separated by a 500 us idle gap within the same ~976 us
  // bin of an [0, 8000] ms replay window must stay separate and retain serials.
  series->add_deltas(100000000ULL);    // 100 us
  series->add_durations(10000000ULL);  // 10 us
  series->add_name_refs(1);
  series->add_event_metadata()->set_serial(101);

  series->add_deltas(510000000ULL);    // 610 us (500 us idle gap)
  series->add_durations(10000000ULL);  // 10 us
  series->add_name_refs(2);
  series->add_event_metadata()->set_serial(202);

  // Ten tightly packed 1 us leaf rects (0.2 us gap) in a later bin coalesce
  // into a single synthetic burst without a stale single-event uid.
  for (int i = 0; i < 10; ++i) {
    series->add_deltas(i == 0 ? 1390000000ULL : 1200000ULL);  // 2000 us + 1.2us
    series->add_durations(1000000ULL);                        // 1 us
    series->add_name_refs(3);
    series->add_event_metadata()->set_serial(300 + i);
  }
  // Pad past max_uncompacted_overview_entries so block cache is built.
  for (int i = 0; i < 20; ++i) {
    series->add_deltas(10000000000ULL);  // +10 ms each
    series->add_durations(1000000ULL);
    series->add_name_refs(3);
    series->add_event_metadata()->set_serial(400 + i);
  }

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  ASSERT_TRUE(c0.ok());

  timeline.set_max_uncompacted_overview_entries_for_test(16);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  BeginIncrementalTraceEvents(std::make_pair(0.0, 8000.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));

  const FlameChartTimelineData& td = timeline.timeline_data();
  int found_a = -1;
  int found_b = -1;
  int found_burst = -1;
  for (size_t i = 0; i < td.total_events(); ++i) {
    if (td.GetEntryName(i) == "isolated_a") found_a = static_cast<int>(i);
    if (td.GetEntryName(i) == "isolated_b") found_b = static_cast<int>(i);
    if (td.GetEntryName(i) == "burst_op" && td.EntryStartUs(i) >= 1999.0 &&
        td.EntryStartUs(i) <= 2001.0) {
      found_burst = static_cast<int>(i);
    }
  }
  ASSERT_GE(found_a, 0);
  ASSERT_GE(found_b, 0);
  ASSERT_GE(found_burst, 0);
  EXPECT_DOUBLE_EQ(td.EntryTotalUs(found_a), 10.0);
  EXPECT_DOUBLE_EQ(td.EntryTotalUs(found_b), 10.0);
  EXPECT_EQ(td.GetEntryArgs(found_a).at("uid"), "101");
  EXPECT_EQ(td.GetEntryArgs(found_b).at("uid"), "202");
  EXPECT_GT(td.EntryTotalUs(found_burst), 10.0);
  EXPECT_FALSE(td.GetEntryArgs(found_burst).contains("uid"));
  EXPECT_FALSE(td.HasSerial(found_burst));
}

TEST(TracePbEventParserNativeTest,
     LocalReplayEmitsZeroUidForIsolatedEventsAndOmitsForBursts) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("isolated_zero");
  f0.add_interned_strings("burst_op");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(300000000000ULL);  // 300 ms

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  auto* series = f0.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);

  // Isolated event with default serial == 0 (omitted event_metadata).
  series->add_deltas(100000000ULL);    // 100 us
  series->add_durations(10000000ULL);  // 10 us
  series->add_name_refs(1);
  series->add_event_metadata();

  // Ten tightly packed 1 us leaf rects coalesce into a synthetic burst.
  for (int i = 0; i < 10; ++i) {
    series->add_deltas(i == 0 ? 1900000000ULL : 1200000ULL);  // 2000 us + 1.2us
    series->add_durations(1000000ULL);
    series->add_name_refs(2);
    series->add_event_metadata();
  }
  // Pad past max_uncompacted_overview_entries so block cache is built.
  for (int i = 0; i < 20; ++i) {
    series->add_deltas(10000000000ULL);
    series->add_durations(1000000ULL);
    series->add_name_refs(2);
    series->add_event_metadata();
  }

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  ASSERT_TRUE(c0.ok());

  timeline.set_max_uncompacted_overview_entries_for_test(16);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  BeginIncrementalTraceEvents(std::make_pair(0.0, 8000.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));

  const FlameChartTimelineData& td = timeline.timeline_data();
  int found_zero = -1;
  int found_burst = -1;
  for (size_t i = 0; i < td.total_events(); ++i) {
    if (td.GetEntryName(i) == "isolated_zero") found_zero = static_cast<int>(i);
    if (td.GetEntryName(i) == "burst_op" && td.EntryStartUs(i) >= 1999.0 &&
        td.EntryStartUs(i) <= 2001.0) {
      found_burst = static_cast<int>(i);
    }
  }
  ASSERT_GE(found_zero, 0);
  ASSERT_GE(found_burst, 0);
  EXPECT_TRUE(td.HasSerial(found_zero));
  EXPECT_FALSE(td.non_zero_uids_by_event_index.Contains(found_zero));
  EXPECT_FALSE(td.HasSerial(found_burst));

  EventData last_detail;
  timeline.set_event_callback([&](absl::string_view, const EventData& detail) {
    last_detail = detail;
  });
  timeline.RevealEvent(found_zero);
  ASSERT_TRUE(last_detail.contains(kEventSelectedUid));
  EXPECT_EQ(std::any_cast<std::string>(last_detail.at(kEventSelectedUid)), "0");

  last_detail.clear();
  timeline.RevealEvent(found_burst);
  EXPECT_FALSE(last_detail.contains(kEventSelectedUid));
}

TEST(TracePbEventParserNativeTest,
     OverviewSamplingEmitsZeroUidForIsolatedEventsAndOmitsForCoalescedBursts) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("isolated_zero");
  f0.add_interned_strings("burst_leaf");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(100000000000ULL);  // 100 ms

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  auto* series = f0.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);

  // Isolated event at index 0 (never coalesced by ProcessOverviewSampledSeries)
  // with default serial == 0.
  series->add_deltas(100000000ULL);    // 100 us
  series->add_durations(10000000ULL);  // 10 us
  series->add_name_refs(1);
  series->add_event_metadata();

  // > 8192 tightly packed 0.5 us leaf events (0.1 us gap) trigger
  // ProcessOverviewSampledSeriesSlice on the initial unfiltered overview pass.
  constexpr int kBurstEvents = 8200;
  for (int i = 0; i < kBurstEvents; ++i) {
    series->add_deltas(i == 0 ? 1900000000ULL : 600000ULL);
    series->add_durations(500000ULL);  // 0.5 us
    series->add_name_refs(2);
    series->add_event_metadata();
  }

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  ASSERT_TRUE(c0.ok());

  timeline.set_max_uncompacted_overview_entries_for_test(512);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));

  const FlameChartTimelineData& td = timeline.timeline_data();
  int found_isolated = -1;
  int found_coalesced_burst = -1;
  for (size_t i = 0; i < td.total_events(); ++i) {
    if (td.GetEntryName(i) == "isolated_zero") {
      found_isolated = static_cast<int>(i);
    } else if (td.GetEntryName(i) == "burst_leaf" && td.EntryTotalUs(i) > 0.6) {
      found_coalesced_burst = static_cast<int>(i);
    }
  }
  ASSERT_GE(found_isolated, 0);
  ASSERT_GE(found_coalesced_burst, 0);
  EXPECT_TRUE(td.HasSerial(found_isolated));
  EXPECT_FALSE(td.HasSerial(found_coalesced_burst));

  EventData last_detail;
  timeline.set_event_callback([&](absl::string_view, const EventData& detail) {
    last_detail = detail;
  });
  timeline.RevealEvent(found_isolated);
  ASSERT_TRUE(last_detail.contains(kEventSelectedUid));
  EXPECT_EQ(std::any_cast<std::string>(last_detail.at(kEventSelectedUid)), "0");

  last_detail.clear();
  timeline.RevealEvent(found_coalesced_burst);
  EXPECT_FALSE(last_detail.contains(kEventSelectedUid));
}

TEST(TracePbEventParserNativeTest,
     LocalReplayDisablesBinningForNarrowWidenedWindows) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("narrow_leaf");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(800000000000ULL);  // 800 ms

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  auto* series = f0.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);

  // Twenty tightly packed 1 us leaf rects (0.2 us gap) inside [1.0, 1.024] ms.
  // On a 42 ms widened deep-zoom replay window (<= 100 ms), binning must be
  // disabled so every rect emits raw with its original uid intact; on an 800 ms
  // wide replay (> 100 ms), they still coalesce into a synthetic burst.
  for (int i = 0; i < 20; ++i) {
    series->add_deltas(i == 0 ? 1000000000ULL : 1200000ULL);  // 1 ms + 1.2 us
    series->add_durations(1000000ULL);                        // 1 us
    series->add_name_refs(1);
    series->add_event_metadata()->set_serial(500 + i);
  }
  // Pad past max_uncompacted_overview_entries so block cache is built.
  for (int i = 0; i < 20; ++i) {
    series->add_deltas(10000000000ULL);  // +10 ms each
    series->add_durations(1000000ULL);
    series->add_name_refs(1);
    series->add_event_metadata()->set_serial(600 + i);
  }

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  ASSERT_TRUE(c0.ok());

  timeline.set_max_uncompacted_overview_entries_for_test(16);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  // 1. Widened narrow replay window [0, 42] ms (<= 100 ms): binning disabled;
  // all 20 tight 1 us rects inside [1, 1.024] ms emit raw with uid intact.
  BeginIncrementalTraceEvents(std::make_pair(0.0, 42.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  const FlameChartTimelineData& narrow_td = timeline.timeline_data();
  int raw_cluster_count = 0;
  for (size_t i = 0; i < narrow_td.total_events(); ++i) {
    if (narrow_td.EntryStartUs(i) >= 999.0 &&
        narrow_td.EntryStartUs(i) <= 1100.0) {
      ++raw_cluster_count;
      EXPECT_DOUBLE_EQ(narrow_td.EntryTotalUs(i), 1.0);
      EXPECT_TRUE(narrow_td.GetEntryArgs(i).contains("uid"));
    }
  }
  EXPECT_EQ(raw_cluster_count, 20);

  // 2. Wide replay window [0, 800] ms (> 100 ms): binning stays active and
  // collapses the 20 tight 1 us rects into a single synthetic burst.
  BeginIncrementalTraceEvents(std::make_pair(0.0, 800.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  const FlameChartTimelineData& wide_td = timeline.timeline_data();
  int wide_cluster_count = 0;
  for (size_t i = 0; i < wide_td.total_events(); ++i) {
    if (wide_td.EntryStartUs(i) >= 999.0 && wide_td.EntryStartUs(i) <= 1100.0) {
      ++wide_cluster_count;
      EXPECT_GT(wide_td.EntryTotalUs(i), 1.0);
      EXPECT_FALSE(wide_td.GetEntryArgs(i).contains("uid"));
    }
  }
  EXPECT_EQ(wide_cluster_count, 1);
}

TEST(TracePbEventParserNativeTest,
     LocalReplayPreservesShortNonLeafParentHierarchy) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("short_parent");
  f0.add_interned_strings("child_a");
  f0.add_interned_strings("child_b");
  f0.add_interned_strings("sibling_after");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(10000000000000ULL);

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  auto* series = f0.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);

  // Non-leaf parent [100, 200] us (< ~976 us min_bin_ps for [0, 8000] ms)
  // enclosing two children [110, 115] us and [116, 120] us, followed closely by
  // sibling_after [201, 205] us in the same bin.
  series->add_deltas(100000000ULL);     // 100 us
  series->add_durations(100000000ULL);  // 100 us -> ends at 200 us
  series->add_name_refs(1);
  series->add_event_metadata()->set_serial(1);

  series->add_deltas(10000000ULL);    // 110 us
  series->add_durations(5000000ULL);  // 5 us
  series->add_name_refs(2);
  series->add_event_metadata()->set_serial(2);

  series->add_deltas(6000000ULL);     // 116 us (1 us gap inside parent)
  series->add_durations(4000000ULL);  // 4 us
  series->add_name_refs(3);
  series->add_event_metadata()->set_serial(3);

  series->add_deltas(85000000ULL);    // 201 us (outside parent [100, 200])
  series->add_durations(4000000ULL);  // 4 us
  series->add_name_refs(4);
  series->add_event_metadata()->set_serial(4);

  for (int i = 0; i < 20; ++i) {
    series->add_deltas(10000000000ULL);
    series->add_durations(1000000ULL);
    series->add_name_refs(4);
    series->add_event_metadata()->set_serial(10 + i);
  }

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  ASSERT_TRUE(c0.ok());

  timeline.set_max_uncompacted_overview_entries_for_test(16);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  BeginIncrementalTraceEvents(std::make_pair(0.0, 8000.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));

  const FlameChartTimelineData& td = timeline.timeline_data();
  int parent_idx = -1;
  int child_idx = -1;
  int sibling_idx = -1;
  for (size_t i = 0; i < td.total_events(); ++i) {
    if (td.GetEntryName(i) == "short_parent") {
      parent_idx = static_cast<int>(i);
    } else if (td.EntryStartUs(i) >= 109.5 && td.EntryStartUs(i) <= 110.5) {
      child_idx = static_cast<int>(i);
    } else if (td.GetEntryName(i) == "sibling_after" &&
               td.EntryStartUs(i) >= 200.5 && td.EntryStartUs(i) <= 201.5) {
      sibling_idx = static_cast<int>(i);
    }
  }
  ASSERT_GE(parent_idx, 0);
  ASSERT_GE(child_idx, 0);
  ASSERT_GE(sibling_idx, 0);
  EXPECT_DOUBLE_EQ(td.EntryTotalUs(parent_idx), 100.0);
  EXPECT_GT(td.EntryLevel(child_idx), td.EntryLevel(parent_idx));
  EXPECT_LE(td.EntryStartUs(child_idx) + td.EntryTotalUs(child_idx), 200.0);
  EXPECT_EQ(td.EntryLevel(sibling_idx), td.EntryLevel(parent_idx));
}

TEST(TracePbEventParserNativeTest,
     LocalReplayPersistsParentStackAcrossBlockAndSplitBoundaries) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // Frame 1: Track 10 has a parent in Block 0 spanning [100, 10000] us with
  // 4,100 children crossing the 4,096-event CachedCompleteBlock boundary, then
  // a sibling at 10000.5 us right outside the parent end. Track 20 has a split
  // Begin span [1000, 1500] us that closes in Frame 2 at 2500 us.
  xprof::TraceDataResponse frame1;
  frame1.set_full_timespan_start_ps(0ULL);
  frame1.set_full_timespan_end_ps(10000000000000ULL);
  frame1.add_interned_strings("");
  frame1.add_interned_strings("cross_block_parent");
  frame1.add_interned_strings("block_child");
  frame1.add_interned_strings("block_sibling");
  frame1.add_interned_strings("split_parent");
  frame1.add_interned_strings("split_child");
  frame1.add_interned_strings("split_sibling");
  auto* proc = frame1.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th10 = proc->add_threads();
  th10->set_id(10);
  th10->set_name("Track Block");
  auto* th20 = proc->add_threads();
  th20->set_id(20);
  th20->set_name("Track Split");

  auto* s10 = frame1.add_complete_events();
  s10->mutable_metadata()->set_process_id(1);
  s10->mutable_metadata()->set_thread_id(10);
  s10->add_deltas(100000000ULL);      // 100 us
  s10->add_durations(9900000000ULL);  // ends at 10000 us
  s10->add_name_refs(1);
  s10->add_event_metadata()->set_serial(1);
  uint64_t ts_ps = 100000000ULL;
  // 4,100 children: 4,095 in Block 0, 5 in Block 1; last child is [9995, 9999].
  for (int i = 0; i < 4100; ++i) {
    const uint64_t next_ts_ps =
        (i == 4099) ? 9995000000ULL : (ts_ps + 2000000ULL);
    s10->add_deltas(next_ts_ps - ts_ps);
    s10->add_durations(i == 4099 ? 4000000ULL : 1000000ULL);
    s10->add_name_refs(2);
    s10->add_event_metadata()->set_serial(2 + i);
    ts_ps = next_ts_ps;
  }
  // Sibling starts at 10000.2 us (0.2 us after last child, across parent end).
  s10->add_deltas(10000200000ULL - ts_ps);
  s10->add_durations(4000000ULL);
  s10->add_name_refs(3);
  s10->add_event_metadata()->set_serial(5000);

  auto* s20_f1 = frame1.add_complete_events();
  s20_f1->mutable_metadata()->set_process_id(1);
  s20_f1->mutable_metadata()->set_thread_id(20);
  s20_f1->add_deltas(1000000000ULL);
  s20_f1->add_durations(500000000ULL | kDurationPhaseBeginBit);
  s20_f1->add_name_refs(4);
  s20_f1->add_event_metadata()->set_serial(6000);

  xprof::TraceDataResponse frame2;
  auto* s20_f2 = frame2.add_complete_events();
  s20_f2->mutable_metadata()->set_process_id(1);
  s20_f2->mutable_metadata()->set_thread_id(20);
  s20_f2->add_deltas(1000000000ULL);
  s20_f2->add_durations(1500000000ULL | kDurationPhaseEndBit);  // ends 2500 us
  s20_f2->add_name_refs(4);
  s20_f2->add_event_metadata()->set_serial(6000);
  s20_f2->add_deltas(1495000000ULL);  // 2495 us
  s20_f2->add_durations(4000000ULL);  // [2495, 2499] us inside split_parent
  s20_f2->add_name_refs(5);
  s20_f2->add_event_metadata()->set_serial(6001);
  s20_f2->add_deltas(5200000ULL);  // 2500.2 us outside split_parent
  s20_f2->add_durations(4000000ULL);
  s20_f2->add_name_refs(6);
  s20_f2->add_event_metadata()->set_serial(6002);

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendFramedResponse(xchn_payload, frame1).ok());
  ASSERT_TRUE(AppendFramedResponse(xchn_payload, frame2).ok());

  timeline.set_max_uncompacted_overview_entries_for_test(64);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  BeginIncrementalTraceEvents(std::make_pair(0.0, 8000.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));

  const FlameChartTimelineData& td = timeline.timeline_data();
  int block_parent_idx = -1;
  int block_sibling_idx = -1;
  int split_parent_idx = -1;
  int split_child_idx = -1;
  int split_sibling_idx = -1;
  for (size_t i = 0; i < td.total_events(); ++i) {
    if (td.GetEntryName(i) == "cross_block_parent") {
      block_parent_idx = static_cast<int>(i);
    } else if (td.GetEntryName(i) == "block_sibling") {
      block_sibling_idx = static_cast<int>(i);
    } else if (td.GetEntryName(i) == "split_parent") {
      split_parent_idx = static_cast<int>(i);
    } else if (td.GetEntryName(i) == "split_child") {
      split_child_idx = static_cast<int>(i);
    } else if (td.GetEntryName(i) == "split_sibling") {
      split_sibling_idx = static_cast<int>(i);
    }
  }
  ASSERT_GE(block_parent_idx, 0);
  ASSERT_GE(block_sibling_idx, 0);
  EXPECT_EQ(td.EntryLevel(block_sibling_idx), td.EntryLevel(block_parent_idx));
  EXPECT_DOUBLE_EQ(td.EntryStartUs(block_sibling_idx), 10000.2);

  ASSERT_GE(split_parent_idx, 0);
  ASSERT_GE(split_child_idx, 0);
  ASSERT_GE(split_sibling_idx, 0);
  EXPECT_GT(td.EntryLevel(split_child_idx), td.EntryLevel(split_parent_idx));
  EXPECT_EQ(td.EntryLevel(split_sibling_idx), td.EntryLevel(split_parent_idx));
  EXPECT_DOUBLE_EQ(td.EntryStartUs(split_sibling_idx), 2500.2);
}

TEST(
    TracePbEventParserIncrementalTest,
    IncrementalTraceEventsZoomRefetchPreservesClosingSplitFrameAndSkipsMiddle) {
  constexpr uint64_t kDurationPhaseBeginBit = 1ULL << 61;
  constexpr uint64_t kDurationPhaseEndBit = 1ULL << 62;

  // Frame 0: [1000, 1050] ms — while.2682 opens (B, dur=50 ms) + op_f0.
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("while.2682");
  f0.add_interned_strings("op_f0");
  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");
  auto* s0 = f0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(1000000000000ULL);
  s0->add_durations(50000000000ULL | kDurationPhaseBeginBit);
  s0->add_name_refs(1);
  s0->add_event_metadata();
  s0->add_deltas(10000000000ULL);
  s0->add_durations(10000000000ULL);
  s0->add_name_refs(2);
  s0->add_event_metadata();

  // Frame 1: [1200, 1250] ms — intermediate open update (B, dur=250 ms) + op_f1
  xprof::TraceDataResponse f1;
  f1.add_interned_strings("op_f1");
  auto* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(1000000000000ULL);
  s1->add_durations(250000000000ULL | kDurationPhaseBeginBit);
  s1->add_name_refs(1);
  s1->add_event_metadata();
  s1->add_deltas(210000000000ULL);
  s1->add_durations(10000000000ULL);
  s1->add_name_refs(3);
  s1->add_event_metadata();

  // Frame 2: [1400, 1450] ms — while.2682 closes (E, full dur=450 ms) + op_f2.
  xprof::TraceDataResponse f2;
  f2.add_interned_strings("op_f2");
  auto* s2 = f2.add_complete_events();
  s2->mutable_metadata()->set_process_id(1);
  s2->mutable_metadata()->set_thread_id(10);
  s2->add_deltas(1000000000000ULL);
  s2->add_durations(450000000000ULL | kDurationPhaseEndBit);
  s2->add_name_refs(1);
  s2->add_event_metadata();
  s2->add_deltas(410000000000ULL);
  s2->add_durations(10000000000ULL);
  s2->add_name_refs(4);
  s2->add_event_metadata();

  // Frame 3: [2000, 2050] ms — unrelated later frame.
  xprof::TraceDataResponse f3;
  f3.add_interned_strings("op_f3");
  auto* s3 = f3.add_complete_events();
  s3->mutable_metadata()->set_process_id(1);
  s3->mutable_metadata()->set_thread_id(10);
  s3->add_deltas(2010000000000ULL);
  s3->add_durations(10000000000ULL);
  s3->add_name_refs(5);
  s3->add_event_metadata();

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  ASSERT_TRUE(c0.ok()) << c0.status();
  const absl::StatusOr<std::string> c1 = CompressTraceDataResponse(f1);
  ASSERT_TRUE(c1.ok()) << c1.status();
  const absl::StatusOr<std::string> c2 = CompressTraceDataResponse(f2);
  ASSERT_TRUE(c2.ok()) << c2.status();
  const absl::StatusOr<std::string> c3 = CompressTraceDataResponse(f3);
  ASSERT_TRUE(c3.ok()) << c3.status();

  ColorPalette palette = ColorPalette::Default();
  IncrementalCacheCleanup cleanup_guard;

  // Verify both the cached-store local replay and spilled compressed-frame
  // refetch preserve Frame 2's closing kDurationEnd full duration while
  // skipping unrelated frames (and Frame 1's B-only frame on spilled replay).
  struct ScopedMaxPackedBytes {
    explicit ScopedMaxPackedBytes(size_t bytes) {
      SetMaxCachedPackedBytesForTest(bytes);
    }
    ~ScopedMaxPackedBytes() {
      SetMaxCachedPackedBytesForTest(512ULL * 1024 * 1024);
    }
  };
  for (const size_t max_cached_bytes : {512ULL * 1024 * 1024, 1ULL}) {
    ScopedMaxPackedBytes scoped_limit(max_cached_bytes);
    const bool expect_cached = (max_cached_bytes > 1ULL);

    DataProvider data_provider;
    Timeline timeline(palette);
    // Force overview compaction so initial load retains the cached block store
    // when within `max_cached_bytes` and spills otherwise.
    timeline.set_max_uncompacted_overview_entries_for_test(2);

    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(c0->data()), c0->size());
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(c1->data()), c1->size());
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(c2->data()), c2->size());
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(c3->data()), c3->size());
    while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
    }
    EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
    ASSERT_EQ(HasCachedTraceEventsIncremental(), expect_cached);

    BeginIncrementalTraceEvents(std::make_pair(1005.0, 1045.0), data_provider,
                                timeline);
    if (!expect_cached) {
      EXPECT_TRUE(ShouldEnqueueCompressedFrameIncremental());  // Frame 0 needed
      AppendCompressedTraceEventsIncremental(
          reinterpret_cast<uintptr_t>(c0->data()), c0->size());
      EXPECT_FALSE(
          ShouldEnqueueCompressedFrameIncremental());  // Frame 1 (B-only)
                                                       // skipped
      EXPECT_TRUE(
          ShouldEnqueueCompressedFrameIncremental());  // Frame 2 (E) needed
      AppendCompressedTraceEventsIncremental(
          reinterpret_cast<uintptr_t>(c2->data()), c2->size());
      EXPECT_FALSE(
          ShouldEnqueueCompressedFrameIncremental());  // Frame 3 skipped
    }
    while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
    }
    EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));

    const auto& data = timeline.timeline_data();
    ASSERT_EQ(data.total_events(), 2u);
    EXPECT_EQ(data.GetEntryName(0), "while.2682");
    EXPECT_DOUBLE_EQ(data.EntryTotalUs(0), 450000.0);
    EXPECT_EQ(data.GetEntryName(1), "op_f0");
  }
}

TEST(TracePbEventParserIncrementalTest,
     SpilledZoomRefetchReadsFrameWithCancelOfSpanInRange) {
  constexpr uint64_t kDurationPhaseBeginBit = 1ULL << 61;
  constexpr uint64_t kDurationPhaseEndBit = 1ULL << 62;

  // Frame 0: [1000, 1050] ms - while.2682 opens (B, dur=50 ms) + op_f0.
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("while.2682");
  f0.add_interned_strings("op_f0");
  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");
  auto* s0 = f0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(1000000000000ULL);
  s0->add_durations(50000000000ULL | kDurationPhaseBeginBit);
  s0->add_name_refs(1);
  s0->add_event_metadata();
  s0->add_deltas(10000000000ULL);
  s0->add_durations(10000000000ULL);
  s0->add_name_refs(2);
  s0->add_event_metadata();

  // Frame 1: while.2682 is cancelled (its span [1000, 1400] ms covers the
  // refetched window), and op_f1 [1400, 1410] ms is outside the window.
  xprof::TraceDataResponse f1;
  f1.add_interned_strings("op_f1");
  auto* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(1000000000000ULL);
  s1->add_durations(400000000000ULL | kDurationPhaseBeginBit |
                    kDurationPhaseEndBit);
  s1->add_name_refs(1);
  s1->add_event_metadata();
  s1->add_deltas(400000000000ULL);
  s1->add_durations(10000000000ULL);
  s1->add_name_refs(3);
  s1->add_event_metadata();

  // Frame 2: [2000, 2010] ms - unrelated later frame.
  xprof::TraceDataResponse f2;
  f2.add_interned_strings("op_f2");
  auto* s2 = f2.add_complete_events();
  s2->mutable_metadata()->set_process_id(1);
  s2->mutable_metadata()->set_thread_id(10);
  s2->add_deltas(2000000000000ULL);
  s2->add_durations(10000000000ULL);
  s2->add_name_refs(4);
  s2->add_event_metadata();

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  ASSERT_TRUE(c0.ok()) << c0.status();
  const absl::StatusOr<std::string> c1 = CompressTraceDataResponse(f1);
  ASSERT_TRUE(c1.ok()) << c1.status();
  const absl::StatusOr<std::string> c2 = CompressTraceDataResponse(f2);
  ASSERT_TRUE(c2.ok()) << c2.status();

  ColorPalette palette = ColorPalette::Default();
  IncrementalCacheCleanup cleanup_guard;
  // Spill the cached block store, so the refetch replays the compressed
  // frames, skipping those out of the window per their summaries.
  struct ScopedSpill {
    ScopedSpill() { SetMaxCachedPackedBytesForTest(1); }
    ~ScopedSpill() { SetMaxCachedPackedBytesForTest(512ULL * 1024 * 1024); }
  } scoped_spill;
  DataProvider data_provider;
  Timeline timeline(palette);
  timeline.set_max_uncompacted_overview_entries_for_test(2);

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c1->data()), c1->size());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c2->data()), c2->size());
  while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_FALSE(HasCachedTraceEventsIncremental());

  BeginIncrementalTraceEvents(std::make_pair(1005.0, 1045.0), data_provider,
                              timeline);
  EXPECT_TRUE(ShouldEnqueueCompressedFrameIncremental());  // Frame 0
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  // Frame 1 is read: the cancel bounds it, although its other event is out of
  // the window.
  EXPECT_TRUE(ShouldEnqueueCompressedFrameIncremental());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c1->data()), c1->size());
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());  // Frame 2
  while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));

  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              ::testing::ElementsAre("op_f0"));
}

namespace {

// Returns a copy of the data of the counter track `name` in `timeline`, or
// empty data if there is no such track.
CounterData GetCounterData(const Timeline& timeline, absl::string_view name) {
  const FlameChartTimelineData& data = timeline.timeline_data();
  for (size_t i = 0; i < data.groups.size(); ++i) {
    const Group& group = data.groups[i];
    if (group.type != Group::Type::kCounter || group.name != name) {
      continue;
    }
    if (const auto it =
            data.counter_data_by_group_index.find(static_cast<int>(i));
        it != data.counter_data_by_group_index.end()) {
      return it->second;
    }
  }
  return CounterData();
}

}  // namespace

TEST(TracePbEventParserIncrementalTest,
     CachedRefetchKeepsCounterValueHeldIntoWindow) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse frame0;
  frame0.add_interned_strings("");
  frame0.add_interned_strings("sync_op");
  frame0.add_interned_strings("state");
  frame0.set_full_timespan_start_ps(0ULL);
  frame0.set_full_timespan_end_ps(100000000000ULL);  // 100 ms

  xprof::Process* process = frame0.mutable_metadata()->add_processes();
  process->set_id(1);
  process->set_name("host:0 /device:TPU:0");
  xprof::Thread* thread = process->add_threads();
  thread->set_id(10);
  thread->set_name("XLA Ops");

  // Complete events every 0.15 ms until 6 ms: enough events to exceed
  // max_uncompacted_overview_entries (16) so the initial load caches the block
  // store.
  xprof::TraceEventSeries* sync_series = frame0.add_complete_events();
  sync_series->mutable_metadata()->set_process_id(1);
  sync_series->mutable_metadata()->set_thread_id(10);
  for (int i = 0; i < 40; ++i) {
    sync_series->add_deltas(150000000ULL);
    sync_series->add_durations(50000000ULL);
    sync_series->add_name_refs(1);
    sync_series->add_event_metadata();
  }

  // The "state" counter is split across the two frames: points at 1 ms and
  // 2 ms (values 10.0 and 20.0) in frame 0, at 2.5 ms and 90 ms (values 25.0
  // and 30.0) in frame 1.
  xprof::TraceEventSeries* counter_series0 = frame0.add_counter_events();
  counter_series0->mutable_metadata()->set_process_id(1);
  counter_series0->mutable_metadata()->set_name_ref(2);
  counter_series0->add_deltas(1000000000ULL);
  counter_series0->add_event_metadata()->set_counter_value_double(10.0);
  counter_series0->add_deltas(1000000000ULL);
  counter_series0->add_event_metadata()->set_counter_value_double(20.0);

  xprof::TraceDataResponse frame1;
  xprof::TraceEventSeries* counter_series1 = frame1.add_counter_events();
  counter_series1->mutable_metadata()->set_process_id(1);
  counter_series1->mutable_metadata()->set_name_ref(2);
  counter_series1->add_deltas(2500000000ULL);
  counter_series1->add_event_metadata()->set_counter_value_double(25.0);
  counter_series1->add_deltas(87500000000ULL);
  counter_series1->add_event_metadata()->set_counter_value_double(30.0);

  const absl::StatusOr<std::string> compressed0 =
      CompressTraceDataResponse(frame0);
  ASSERT_TRUE(compressed0.ok()) << compressed0.status();
  const absl::StatusOr<std::string> compressed1 =
      CompressTraceDataResponse(frame1);
  ASSERT_TRUE(compressed1.ok()) << compressed1.status();

  timeline.set_max_uncompacted_overview_entries_for_test(16);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed0->data()), compressed0->size());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed1->data()), compressed1->size());
  while (StepIncrementalTraceEvents(20000, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  // Runs a zoomed cached refetch over [start_ms, end_ms] and returns the data
  // of the counter track.
  const auto refetch_counter = [&](Milliseconds start_ms,
                                   Milliseconds end_ms) -> CounterData {
    BeginIncrementalTraceEvents(std::make_pair(start_ms, end_ms), data_provider,
                                timeline);
    while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
    }
    FinishIncrementalTraceEvents(data_provider, timeline);
    return GetCounterData(timeline, "state");
  };

  // 1. [3.0, 5.0] ms has no counter points. The counter holds the value of its
  // last point before the window, so that value is kept, at the start of the
  // window. Both frames have points before the window, and only the latest one
  // is kept.
  EXPECT_THAT(
      refetch_counter(3.0, 5.0),
      AllOf(Field("timestamps", &CounterData::timestamps, ElementsAre(3000.0)),
            Field("values", &CounterData::values, ElementsAre(25.0))));
  // The point that set the value is before the window, where no data is
  // loaded, so it does not extend the time range of the loaded data.
  EXPECT_GE(timeline.fetched_data_time_range().start(), 3000.0);

  // 2. [2.2, 3.0] ms has the point at 2.5 ms. The last point before the window
  // is in the other frame.
  EXPECT_THAT(
      refetch_counter(2.2, 3.0),
      AllOf(Field("timestamps", &CounterData::timestamps,
                  ElementsAre(2200.0, 2500.0)),
            Field("values", &CounterData::values, ElementsAre(20.0, 25.0))));
  EXPECT_GE(timeline.fetched_data_time_range().start(), 2200.0);

  // 3. [2.5, 5.0] ms starts at a point, which gives the value at the start of
  // the window, so no point before the window is kept.
  EXPECT_THAT(
      refetch_counter(2.5, 5.0),
      AllOf(Field("timestamps", &CounterData::timestamps, ElementsAre(2500.0)),
            Field("values", &CounterData::values, ElementsAre(25.0))));
}

namespace {

// A point of a counter.
struct CounterPoint {
  uint64_t time_us;
  double value;
};

// The events of the response to a refetch.
enum class WindowEvents {
  kCompleteEventsAndCounter,
  kCounterOnly,
};

// Loads a trace of complete events into `timeline`, then refetches
// [3.0, 5.0] ms with a response that has `window_events`. Its "state" counter
// has its points split across `counter_series`, in that order.
absl::Status RefetchWindow(
    const std::vector<std::vector<CounterPoint>>& counter_series,
    WindowEvents window_events, DataProvider& data_provider,
    Timeline& timeline) {
  // Complete events every 1 ms from 1 ms to 10 ms.
  xprof::TraceDataResponse response;
  response.add_interned_strings("");
  response.add_interned_strings("op");
  response.add_interned_strings("state");
  response.set_full_timespan_start_ps(0ULL);
  response.set_full_timespan_end_ps(20'000'000'000ULL);  // 20 ms
  xprof::Process* process = response.mutable_metadata()->add_processes();
  process->set_id(1);
  process->set_name("host:0 /device:TPU:0");
  AddCompleteEventTrack(response, *process, /*tid=*/10, "XLA Ops",
                        /*num_events=*/10);
  const absl::StatusOr<std::string> compressed_trace =
      CompressTraceDataResponse(response);
  if (!compressed_trace.ok()) {
    return compressed_trace.status();
  }

  if (window_events == WindowEvents::kCounterOnly) {
    response.clear_complete_events();
  }
  for (const std::vector<CounterPoint>& points : counter_series) {
    xprof::TraceEventSeries* series = response.add_counter_events();
    series->mutable_metadata()->set_process_id(1);
    series->mutable_metadata()->set_name_ref(2);
    uint64_t previous_time_ps = 0;
    for (const CounterPoint& point : points) {
      const uint64_t time_ps = point.time_us * 1'000'000;
      series->add_deltas(time_ps - previous_time_ps);
      series->add_event_metadata()->set_counter_value_double(point.value);
      previous_time_ps = time_ps;
    }
  }
  const absl::StatusOr<std::string> compressed_window =
      CompressTraceDataResponse(response);
  if (!compressed_window.ok()) {
    return compressed_window.status();
  }

  // The initial load does not cache the events, so that the refetch reads them
  // from its own response.
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed_trace->data()),
      compressed_trace->size(), std::nullopt, data_provider, timeline);
  if (HasCachedTraceEventsIncremental()) {
    return absl::FailedPreconditionError("The initial load cached the events");
  }
  BeginIncrementalTraceEvents(std::make_pair(3.0, 5.0), data_provider,
                              timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed_window->data()),
      compressed_window->size());
  while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  return absl::OkStatus();
}

// As RefetchWindow(), with a response that also has complete events in the
// window.
absl::Status RefetchWindowWithCounterSeries(
    const std::vector<std::vector<CounterPoint>>& counter_series,
    DataProvider& data_provider, Timeline& timeline) {
  return RefetchWindow(counter_series, WindowEvents::kCompleteEventsAndCounter,
                       data_provider, timeline);
}

}  // namespace

TEST(TracePbEventParserIncrementalTest,
     FilteredRefetchHoldsCounterValueInWindowWithoutOtherEvent) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // The response has a single point, before the window, and no other event.
  const absl::Status status =
      RefetchWindow({{{.time_us = 2500, .value = 25.0}}},
                    WindowEvents::kCounterOnly, data_provider, timeline);
  ASSERT_TRUE(status.ok()) << status;

  // The value that the counter holds when the window begins is the only event
  // of the window.
  EXPECT_THAT(
      GetCounterData(timeline, "state"),
      AllOf(Field("timestamps", &CounterData::timestamps, ElementsAre(3000.0)),
            Field("values", &CounterData::values, ElementsAre(25.0))));
  EXPECT_GE(timeline.fetched_data_time_range().start(), 3000.0);
}

TEST(TracePbEventParserIncrementalTest,
     FilteredRefetchHoldsCounterValueAtWindowStart) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // The response has points before the window, in two series.
  const absl::Status status = RefetchWindowWithCounterSeries(
      {{{.time_us = 1000, .value = 10.0}, {.time_us = 2000, .value = 20.0}},
       {{.time_us = 2500, .value = 25.0}, {.time_us = 4000, .value = 30.0}}},
      data_provider, timeline);
  ASSERT_TRUE(status.ok()) << status;

  // The latest point before the window sets the value that the counter holds
  // when the window begins. Only that value is kept, at the start of the
  // window, and the other points before the window do not count for the range
  // of the values.
  EXPECT_THAT(
      GetCounterData(timeline, "state"),
      AllOf(Field("timestamps", &CounterData::timestamps,
                  ElementsAre(3000.0, 4000.0)),
            Field("values", &CounterData::values, ElementsAre(25.0, 30.0)),
            Field("min_value", &CounterData::min_value, 25.0),
            Field("max_value", &CounterData::max_value, 30.0)));
  // The point that set that value is before the window, where no data is
  // loaded, so it does not extend the time range of the loaded data.
  EXPECT_GE(timeline.fetched_data_time_range().start(), 3000.0);
}

TEST(TracePbEventParserIncrementalTest,
     FilteredRefetchDropsCounterPointsAfterWindow) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // The response has points after the window, as when it is read from cached
  // frames: in a series that also has points in the window, the last one at
  // the end of the window, and in a series of its own.
  const absl::Status status =
      RefetchWindowWithCounterSeries({{{.time_us = 4000, .value = 20.0},
                                       {.time_us = 5000, .value = 25.0},
                                       {.time_us = 9000, .value = 90.0}},
                                      {{.time_us = 9500, .value = 95.0}}},
                                     data_provider, timeline);
  ASSERT_TRUE(status.ok()) << status;

  // Only the points in the window are kept, and the other ones do not count
  // for the range of the values.
  EXPECT_THAT(
      GetCounterData(timeline, "state"),
      AllOf(Field("timestamps", &CounterData::timestamps,
                  ElementsAre(4000.0, 5000.0)),
            Field("values", &CounterData::values, ElementsAre(20.0, 25.0)),
            Field("min_value", &CounterData::min_value, 20.0),
            Field("max_value", &CounterData::max_value, 25.0)));
  // The points after the window are where no other data is loaded, so they do
  // not extend the time range of the loaded data. The last value of a counter
  // is held until the end of that range.
  EXPECT_LT(timeline.fetched_data_time_range().end(), 9000.0);
}

TEST(TracePbEventParserIncrementalTest,
     FilteredRefetchHoldsLatestCounterValueOfSeriesOutOfOrder) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // The series that has the latest point before the window comes first.
  const absl::Status status =
      RefetchWindowWithCounterSeries({{{.time_us = 2500, .value = 25.0}},
                                      {{.time_us = 1000, .value = 10.0},
                                       {.time_us = 4000, .value = 20.0},
                                       {.time_us = 9000, .value = 30.0}}},
                                     data_provider, timeline);
  ASSERT_TRUE(status.ok()) << status;

  // The point after the window is dropped.
  EXPECT_THAT(
      GetCounterData(timeline, "state"),
      AllOf(Field("timestamps", &CounterData::timestamps,
                  ElementsAre(3000.0, 4000.0)),
            Field("values", &CounterData::values, ElementsAre(25.0, 20.0))));
}

TEST(TracePbEventParserIncrementalTest,
     FilteredRefetchKeepsCounterPointAtWindowStart) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // A later series has a point at the start of the window.
  const absl::Status status = RefetchWindowWithCounterSeries(
      {{{.time_us = 1000, .value = 10.0}},
       {{.time_us = 3000, .value = 15.0}, {.time_us = 4000, .value = 20.0}}},
      data_provider, timeline);
  ASSERT_TRUE(status.ok()) << status;

  // That point sets the value at the start of the window, so the point before
  // the window is dropped.
  EXPECT_THAT(
      GetCounterData(timeline, "state"),
      AllOf(Field("timestamps", &CounterData::timestamps,
                  ElementsAre(3000.0, 4000.0)),
            Field("values", &CounterData::values, ElementsAre(15.0, 20.0))));
}

TEST(TracePbEventParserIncrementalTest,
     FilteredRefetchDropsCounterWithoutPointUntilEndOfWindow) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // The points of the counter are all after the window.
  const absl::Status status = RefetchWindowWithCounterSeries(
      {{{.time_us = 9000, .value = 90.0}}}, data_provider, timeline);
  ASSERT_TRUE(status.ok()) << status;

  // The counter has no value in the window, so it is not a counter of the
  // loaded data: it gets no track.
  EXPECT_THAT(timeline.timeline_data().groups,
              Not(Contains(Field("name", &Group::name, "state"))));
}

#ifdef __EMSCRIPTEN__
class TracePbEventParserTest : public ::testing::Test {
 protected:
  void SetUp() override {
    EM_ASM({
      if (typeof global != 'undefined' &&
          typeof global.CustomEvent == 'undefined') {
        global.CustomEvent = function(type, params) {
          this.type = type;
          this.detail = params ? params.detail : null;
        };
      }
      if (typeof window == 'undefined') {
        global.window = {};
        global.window.testResults = {};
        global.window.listeners = {};
        global.window.addEventListener = function(type, listener) {
          global.window.listeners[type] = listener;
        };
        global.window.dispatchEvent = function(event) {
          if (global.window.listeners[event.type]) {
            global.window.listeners[event.type](event);
          }
        };
      } else {
        window.testResults = {};
        window.listeners = {};
        window.addEventListener = function(type, listener) {
          window.listeners[type] = listener;
        };
        window.dispatchEvent = function(event) {
          if (window.listeners[event.type]) {
            window.listeners[event.type](event);
          }
        };
      }
      window.addEventListener(
          'details_received', function(e) {
            window.testResults['details_received'] = {};
            window.testResults['details_received'].received = true;
            window.testResults['details_received'].details = e.detail.details;
          });
    });
  }

  ColorPalette palette_ = ColorPalette::Default();
  Timeline timeline_{palette_};
  DataProvider data_provider_;
  IncrementalCacheCleanup cache_cleanup_;
};

TEST_F(TracePbEventParserTest, InvalidZstdBuffer) {
  const std::string invalid_zstd = "invalid zstd buffer content";
  const emscripten::val visible_range = emscripten::val::null();
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(invalid_zstd.data()), invalid_zstd.size(),
      visible_range, data_provider_, timeline_);
  EXPECT_EQ(timeline_.data_time_range().duration(), 0);
}

TEST_F(TracePbEventParserTest, InvalidProtobufBuffer) {
  const std::string invalid_proto = "invalid protobuf buffer content";
  const std::string compressed_buffer =
      *tensorflow::profiler::ZstdCompression::Compress(invalid_proto);
  const emscripten::val visible_range = emscripten::val::null();
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed_buffer.data()),
      compressed_buffer.size(), visible_range, data_provider_, timeline_);
  EXPECT_EQ(timeline_.data_time_range().duration(), 0);
}

TEST_F(TracePbEventParserTest, ValidTraceDataWithDetailsAndTimespan) {
  xprof::TraceDataResponse response;
  response.set_full_timespan_start_ps(1000000000);  // 1 ms
  response.set_full_timespan_end_ps(5000000000);    // 5 ms

  auto* detail = response.add_details();
  detail->set_name("full_dma");
  detail->set_value(true);

  std::string serialized_proto;
  ASSERT_TRUE(response.SerializeToString(&serialized_proto));
  const std::string compressed_buffer =
      *tensorflow::profiler::ZstdCompression::Compress(serialized_proto);

  emscripten::val visible_range = emscripten::val::array();
  visible_range.call<void>("push", emscripten::val(2.0));
  visible_range.call<void>("push", emscripten::val(4.0));

  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed_buffer.data()),
      compressed_buffer.size(), visible_range, data_provider_, timeline_);

  const emscripten::val results =
      emscripten::val::global("window")["testResults"]["details_received"];
  ASSERT_TRUE(results["received"].as<bool>());
  const emscripten::val details_map = results["details"];
  EXPECT_TRUE(details_map.call<bool>("get", emscripten::val("full_dma")));
}

TEST_F(TracePbEventParserTest, ValidTraceDataWithInvalidTimespan) {
  xprof::TraceDataResponse response;
  response.set_full_timespan_start_ps(5000000000);  // 5 ms
  response.set_full_timespan_end_ps(1000000000);    // 1 ms (start > end)

  std::string serialized_proto;
  ASSERT_TRUE(response.SerializeToString(&serialized_proto));
  const std::string compressed_buffer =
      *tensorflow::profiler::ZstdCompression::Compress(serialized_proto);

  const emscripten::val visible_range = emscripten::val::undefined();

  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed_buffer.data()),
      compressed_buffer.size(), visible_range, data_provider_, timeline_);
}

TEST_F(TracePbEventParserTest, IncrementalTraceEventsXchnMultiFrame) {
  auto append_framed = [](std::string& out,
                          const xprof::TraceDataResponse& frame) {
    std::string serialized;
    ASSERT_TRUE(frame.SerializeToString(&serialized));
    const std::string compressed =
        *tensorflow::profiler::ZstdCompression::Compress(serialized);
    const uint32_t len = static_cast<uint32_t>(compressed.size());
    const char len_bytes[4] = {
        static_cast<char>(len & 0xff),
        static_cast<char>((len >> 8) & 0xff),
        static_cast<char>((len >> 16) & 0xff),
        static_cast<char>((len >> 24) & 0xff),
    };
    out.append(len_bytes, 4);
    out.append(compressed);
  };

  xprof::TraceDataResponse frame1;
  frame1.set_full_timespan_start_ps(1000000000);
  frame1.set_full_timespan_end_ps(5000000000);
  frame1.add_interned_strings("");
  frame1.add_interned_strings("op_a");
  auto* proc1 = frame1.mutable_metadata()->add_processes();
  proc1->set_id(1);
  proc1->set_name("host:0 /device:TPU:0");
  auto* th1 = proc1->add_threads();
  th1->set_id(10);
  th1->set_name("XLA Ops");
  auto* series1 = frame1.add_complete_events();
  series1->mutable_metadata()->set_process_id(1);
  series1->mutable_metadata()->set_thread_id(10);
  series1->add_deltas(1000000000);
  series1->add_durations(500000000);
  series1->add_name_refs(1);
  series1->add_event_metadata();

  xprof::TraceDataResponse frame2;
  frame2.add_interned_strings("op_b");
  auto* proc2 = frame2.mutable_metadata()->add_processes();
  proc2->set_id(2);
  proc2->set_name("host:0 /device:TPU:1");
  auto* th2 = proc2->add_threads();
  th2->set_id(20);
  th2->set_name("XLA Ops");
  auto* series2 = frame2.add_complete_events();
  series2->mutable_metadata()->set_process_id(2);
  series2->mutable_metadata()->set_thread_id(20);
  series2->add_deltas(2000000000);
  series2->add_durations(500000000);
  series2->add_name_refs(2);
  series2->add_event_metadata();

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  append_framed(xchn_payload, frame1);
  append_framed(xchn_payload, frame2);
  // Trailing frame length 0xFFFFFFF0 exercises the 32-bit size_t overflow guard
  // (frame_len > data_size - offset).
  xchn_payload.append("\xF0\xFF\xFF\xFF", 4);

  const emscripten::val visible_range = emscripten::val::undefined();
  BeginIncrementalTraceEvents(visible_range, data_provider_, timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());

  EXPECT_TRUE(StepIncrementalTraceEvents(1, data_provider_, timeline_));
  EXPECT_EQ(timeline_.timeline_data().total_events(), 1u);
  EXPECT_EQ(timeline_.timeline_data().GetEntryName(0), "op_a");

  EXPECT_FALSE(StepIncrementalTraceEvents(1, data_provider_, timeline_));
  // PID 2 is collapsed by default (and within the steady snapshot interval), so
  // mid-stream progressive snapshots defer its events until Finish().
  EXPECT_EQ(timeline_.timeline_data().total_events(), 1u);

  FinishIncrementalTraceEvents(data_provider_, timeline_);
  EXPECT_EQ(timeline_.timeline_data().total_events(), 2u);
  EXPECT_EQ(timeline_.timeline_data().GetEntryName(1), "op_b");
  EXPECT_EQ(timeline_.data_time_range().duration(), 4000.0);
  EXPECT_TRUE(timeline_.full_trace_loaded());
}

TEST_F(TracePbEventParserTest,
       IncrementalTraceEventsXchnOpenSpanExtensionAcrossFrames) {
  constexpr uint64_t kDurationPhaseBeginBit = 1ULL << 61;
  constexpr uint64_t kDurationPhaseEndBit = 1ULL << 62;

  auto append_framed = [](std::string& out,
                          const xprof::TraceDataResponse& frame) {
    std::string serialized;
    ASSERT_TRUE(frame.SerializeToString(&serialized));
    const std::string compressed =
        *tensorflow::profiler::ZstdCompression::Compress(serialized);
    const uint32_t len = static_cast<uint32_t>(compressed.size());
    const char len_bytes[4] = {
        static_cast<char>(len & 0xff),
        static_cast<char>((len >> 8) & 0xff),
        static_cast<char>((len >> 16) & 0xff),
        static_cast<char>((len >> 24) & 0xff),
    };
    out.append(len_bytes, 4);
    out.append(compressed);
  };

  // Frame 1: while_loop starts at 1000 us with partial duration 500 us (tagged
  // with kDurationPhaseBeginBit), and child_1 runs [1100, 1300] us (200 us).
  xprof::TraceDataResponse frame1;
  frame1.add_interned_strings("");
  frame1.add_interned_strings("while_loop");
  frame1.add_interned_strings("child_1");
  auto* proc1 = frame1.mutable_metadata()->add_processes();
  proc1->set_id(1);
  proc1->set_name("host:0 /device:TPU:0");
  auto* th1 = proc1->add_threads();
  th1->set_id(10);
  th1->set_name("XLA Ops");
  auto* series1 = frame1.add_complete_events();
  series1->mutable_metadata()->set_process_id(1);
  series1->mutable_metadata()->set_thread_id(10);
  series1->add_deltas(1000000000ULL);
  series1->add_durations(500000000ULL | kDurationPhaseBeginBit);
  series1->add_name_refs(1);
  series1->add_event_metadata();
  series1->add_deltas(100000000ULL);
  series1->add_durations(200000000ULL);
  series1->add_name_refs(2);
  series1->add_event_metadata();

  // Frame 2: while_loop closes at 2500 us with full duration 1500 us (tagged
  // with kDurationPhaseEndBit), and child_2 runs [1600, 1900] us (300 us).
  xprof::TraceDataResponse frame2;
  frame2.add_interned_strings("child_2");
  auto* series2 = frame2.add_complete_events();
  series2->mutable_metadata()->set_process_id(1);
  series2->mutable_metadata()->set_thread_id(10);
  series2->add_deltas(1000000000ULL);
  series2->add_durations(1500000000ULL | kDurationPhaseEndBit);
  series2->add_name_refs(1);
  series2->add_event_metadata();
  series2->add_deltas(600000000ULL);
  series2->add_durations(300000000ULL);
  series2->add_name_refs(3);
  series2->add_event_metadata();

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  append_framed(xchn_payload, frame1);
  append_framed(xchn_payload, frame2);
  // Trailing frame length 0xFFFFFFF0 exercises the 32-bit size_t overflow guard
  // (frame_len > data_size - offset).
  xchn_payload.append("\xF0\xFF\xFF\xFF", 4);

  const emscripten::val visible_range = emscripten::val::undefined();
  BeginIncrementalTraceEvents(visible_range, data_provider_, timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());

  EXPECT_TRUE(StepIncrementalTraceEvents(10, data_provider_, timeline_));
  ASSERT_EQ(timeline_.timeline_data().total_events(), 2u);
  EXPECT_DOUBLE_EQ(timeline_.timeline_data().EntryTotalUs(0), 500.0);
  EXPECT_DOUBLE_EQ(timeline_.timeline_data().GetEntrySelfTime(0), 300.0);

  EXPECT_FALSE(StepIncrementalTraceEvents(10, data_provider_, timeline_));
  FinishIncrementalTraceEvents(data_provider_, timeline_);

  const auto& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 3u);
  EXPECT_EQ(data.GetEntryName(0), "while_loop");
  EXPECT_DOUBLE_EQ(data.EntryStartUs(0), 1000.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(0), 1500.0);
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(0), 1000.0);
  EXPECT_EQ(data.EntryLevel(0), 0);
  EXPECT_EQ(data.EntryLevel(1), 1);
  EXPECT_EQ(data.EntryLevel(2), 1);
}

TEST_F(TracePbEventParserTest,
       IncrementalTraceEventsZoomRefetchFiltersEventsToWindow) {
  xprof::TraceDataResponse frame;
  frame.add_interned_strings("");
  frame.add_interned_strings("op_early");
  frame.add_interned_strings("op_middle");
  frame.add_interned_strings("op_late");
  auto* proc = frame.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");
  auto* series = frame.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);
  // op_early: [1000, 1200] us
  series->add_deltas(1000000000ULL);
  series->add_durations(200000000ULL);
  series->add_name_refs(1);
  series->add_event_metadata();
  // op_middle: [2000, 2200] us
  series->add_deltas(1000000000ULL);
  series->add_durations(200000000ULL);
  series->add_name_refs(2);
  series->add_event_metadata();
  // op_late: [3000, 3200] us
  series->add_deltas(1000000000ULL);
  series->add_durations(200000000ULL);
  series->add_name_refs(3);
  series->add_event_metadata();

  std::string serialized;
  ASSERT_TRUE(frame.SerializeToString(&serialized));
  const std::string compressed =
      *tensorflow::profiler::ZstdCompression::Compress(serialized);

  // Initial load: all 3 events loaded, full_trace_loaded == true.
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  ASSERT_EQ(timeline_.timeline_data().total_events(), 3u);
  EXPECT_DOUBLE_EQ(timeline_.data_time_range().start(), 1000.0);
  EXPECT_DOUBLE_EQ(timeline_.data_time_range().end(), 3200.0);

  // Zoom refetch for [1.8, 2.4] ms ([1800, 2400] us): only op_middle is kept,
  // while data_time_range preserves [1000, 3200] us.
  emscripten::val zoom_range = emscripten::val::array();
  zoom_range.set(0, 1.8);
  zoom_range.set(1, 2.4);
  BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  // Intermediate step during refetch must not replace existing timeline_data
  // until FinishIncrementalTraceEvents completes.
  EXPECT_FALSE(StepIncrementalTraceEvents(1, data_provider_, timeline_));
  EXPECT_EQ(timeline_.timeline_data().total_events(), 3u);

  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  ASSERT_EQ(timeline_.timeline_data().total_events(), 1u);
  EXPECT_EQ(timeline_.timeline_data().GetEntryName(0), "op_middle");
  EXPECT_DOUBLE_EQ(timeline_.data_time_range().start(), 1000.0);
  EXPECT_DOUBLE_EQ(timeline_.data_time_range().end(), 3200.0);
  EXPECT_TRUE(timeline_.window_at_full_resolution());
  EXPECT_DOUBLE_EQ(timeline_.last_fetch_request_range().start(), 1800.0);
  EXPECT_DOUBLE_EQ(timeline_.last_fetch_request_range().end(), 2400.0);

  // Zooming back out restores the stashed full-trace overview in O(1) without
  // re-decompressing or re-parsing frames.
  EXPECT_TRUE(RestoreFullTraceOverviewIfAvailable(data_provider_, timeline_));
  EXPECT_FALSE(data_provider_.HasPendingRefetchUpdate());
  ASSERT_EQ(timeline_.timeline_data().total_events(), 3u);
  EXPECT_EQ(timeline_.timeline_data().GetEntryName(0), "op_early");
  EXPECT_EQ(timeline_.timeline_data().GetEntryName(1), "op_middle");
  EXPECT_EQ(timeline_.timeline_data().GetEntryName(2), "op_late");
  EXPECT_DOUBLE_EQ(timeline_.last_fetch_request_range().start(), 1000.0);
  EXPECT_DOUBLE_EQ(timeline_.last_fetch_request_range().end(), 3200.0);
}

TEST_F(TracePbEventParserTest,
       IncrementalTraceEventsZoomRefetchSkipsNonOverlappingFrames) {
  auto compress_frame = [](const xprof::TraceDataResponse& frame) {
    std::string serialized;
    EXPECT_TRUE(frame.SerializeToString(&serialized));
    return *tensorflow::profiler::ZstdCompression::Compress(serialized);
  };

  // Frame 0: [100, 200] ms (100,000..200,000 us), interned strings ["", "op0"]
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("op0");
  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");
  auto* s0 = f0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(100000000000ULL);
  s0->add_durations(100000000000ULL);
  s0->add_name_refs(1);
  s0->add_event_metadata();

  // Frame 1: [2000, 2100] ms, cumulative interned string ["op1"] (id 2)
  xprof::TraceDataResponse f1;
  f1.add_interned_strings("op1");
  auto* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(2000000000000ULL);
  s1->add_durations(100000000000ULL);
  s1->add_name_refs(2);
  s1->add_event_metadata();

  // Frame 2: [5000, 5100] ms, cumulative interned string ["op2"] (id 3)
  xprof::TraceDataResponse f2;
  f2.add_interned_strings("op2");
  auto* s2 = f2.add_complete_events();
  s2->mutable_metadata()->set_process_id(1);
  s2->mutable_metadata()->set_thread_id(10);
  s2->add_deltas(5000000000000ULL);
  s2->add_durations(100000000000ULL);
  s2->add_name_refs(3);
  s2->add_event_metadata();

  const std::string c0 = compress_frame(f0);
  const std::string c1 = compress_frame(f1);
  const std::string c2 = compress_frame(f2);

  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c0.data()),
                                         c0.size());
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c1.data()),
                                         c1.size());
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c2.data()),
                                         c2.size());
  EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  ASSERT_EQ(timeline_.timeline_data().total_events(), 3u);

  // Zoom refetch for [1900, 2200] ms: Frame 0 ([100, 200] ms) and Frame 2
  // ([5000, 5100] ms) are outside the 500 ms margin around [1900, 2200] ms, so
  // ShouldEnqueueCompressedFrameIncremental() returns false for Frames 0 and 2
  // and true for Frame 1.
  emscripten::val zoom_range = emscripten::val::array();
  zoom_range.set(0, 1900.0);
  zoom_range.set(1, 2200.0);
  BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());  // Frame 0 skipped
  EXPECT_TRUE(ShouldEnqueueCompressedFrameIncremental());   // Frame 1 needed
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c1.data()),
                                         c1.size());
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());  // Frame 2 skipped
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));

  ASSERT_EQ(timeline_.timeline_data().total_events(), 1u);
  EXPECT_EQ(timeline_.timeline_data().GetEntryName(0), "op1");
}

TEST_F(
    TracePbEventParserTest,
    InitialOverviewLoadCompactsLargeTraceAndSubWindowPreservesFullResolution) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");
  response.add_interned_strings("op");
  response.set_full_timespan_start_ps(0);
  response.set_full_timespan_end_ps(5000000000ULL);  // 5 ms
  auto* process = response.mutable_metadata()->add_processes();
  process->set_id(1);
  process->set_name("Host");
  auto* thread = process->add_threads();
  thread->set_id(1);
  thread->set_name("Thread 1");

  auto* series = response.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(1);
  constexpr int kNumEvents = 500;
  for (int i = 0; i < kNumEvents; ++i) {
    series->add_deltas(10000000ULL);    // +10 us each
    series->add_durations(5000000ULL);  // 5 us duration
    series->add_name_refs(1);
    series->add_event_metadata();
  }

  std::string serialized_proto;
  ASSERT_TRUE(response.SerializeToString(&serialized_proto));
  const std::string compressed_buffer =
      *tensorflow::profiler::ZstdCompression::Compress(serialized_proto);

  timeline_.set_max_uncompacted_overview_entries_for_test(64);
  timeline_.set_incremental_fetch_enabled(true);

  // 1. Initial overview load (no visible_range_from_url) configures
  // is_compacted(true) and compacts the 500 events down to MIP dominant events.
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed_buffer.data()),
      compressed_buffer.size(), emscripten::val::undefined(), data_provider_,
      timeline_);
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.window_at_full_resolution());
  EXPECT_FALSE(timeline_.full_trace_loaded());
  EXPECT_LT(timeline_.timeline_data().total_events(), 300u);

  // 2. Subsequent sub-window fetch (with visible_range_from_url) configures
  // is_compacted(false) and preserves all 500 events at full resolution.
  emscripten::val fetch_range_ms = emscripten::val::array();
  fetch_range_ms.call<void>("push", emscripten::val(0.0));
  fetch_range_ms.call<void>("push", emscripten::val(5.0));
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed_buffer.data()),
      compressed_buffer.size(), fetch_range_ms, data_provider_, timeline_);
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_TRUE(timeline_.window_at_full_resolution());
  EXPECT_EQ(timeline_.timeline_data().total_events(), 500u);
}

TEST_F(TracePbEventParserTest, SortIndicesAndAsyncFlowExclusion) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");
  response.add_interned_strings("EventA");
  response.add_interned_strings("EventB");
  response.add_interned_strings("AsyncOp");

  // Process 20 has sort_index 0; Process 10 has sort_index 1.
  xprof::Process* p10 = response.mutable_metadata()->add_processes();
  p10->set_id(10);
  p10->set_name("Process 10");
  p10->set_sort_index(1);
  xprof::Thread* t100 = p10->add_threads();
  t100->set_id(100);
  t100->set_name("Thread 100");
  t100->set_sort_index(1);
  xprof::Thread* t200 = p10->add_threads();
  t200->set_id(200);
  t200->set_name("Thread 200");
  t200->set_sort_index(0);

  xprof::Process* p20 = response.mutable_metadata()->add_processes();
  p20->set_id(20);
  p20->set_name("Process 20");
  p20->set_sort_index(0);
  xprof::Thread* t300 = p20->add_threads();
  t300->set_id(300);
  t300->set_name("Thread 300");

  xprof::TraceEventSeries* s1 = response.add_complete_events();
  s1->mutable_metadata()->set_process_id(10);
  s1->mutable_metadata()->set_thread_id(100);
  s1->add_deltas(1000000);
  s1->add_durations(500000);
  s1->add_name_refs(1);
  s1->add_event_metadata();

  xprof::TraceEventSeries* s2 = response.add_complete_events();
  s2->mutable_metadata()->set_process_id(10);
  s2->mutable_metadata()->set_thread_id(200);
  s2->add_deltas(1000000);
  s2->add_durations(500000);
  s2->add_name_refs(2);
  s2->add_event_metadata();

  xprof::TraceEventSeries* s3 = response.add_complete_events();
  s3->mutable_metadata()->set_process_id(20);
  s3->mutable_metadata()->set_thread_id(300);
  s3->add_deltas(1000000);
  s3->add_durations(500000);
  s3->add_name_refs(1);
  s3->add_event_metadata();

  // Add an async event with flow_id set; it should not be treated as a flow
  // line endpoint.
  xprof::TraceEventSeries* async_series = response.add_async_events();
  async_series->mutable_metadata()->set_process_id(20);
  async_series->mutable_metadata()->set_name_ref(3);
  async_series->add_deltas(1000000);
  async_series->add_durations(500000);
  xprof::TraceEventMetadata* async_meta = async_series->add_event_metadata();
  async_meta->set_flow_id(42);

  data_provider_.ProcessTraceEvents(response, timeline_, std::nullopt);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(data.flow_lines.empty());
  EXPECT_EQ(data_provider_.GetFlowCategories(), std::vector<int>{0});
  // Process 20 (sort_index 0) must precede Process 10 (sort_index 1).
  // Within Process 10, Thread 200 (sort_index 0) must precede Thread 100
  // (sort_index 1).
  ASSERT_GE(data.groups.size(), 5);
  EXPECT_EQ(data.groups[0].name, "Process 20");
  int p10_idx = -1;
  int t200_idx = -1;
  int t100_idx = -1;
  for (size_t i = 0; i < data.groups.size(); ++i) {
    if (data.groups[i].name == "Process 10") p10_idx = static_cast<int>(i);
    if (data.groups[i].name == "Thread 200") t200_idx = static_cast<int>(i);
    if (data.groups[i].name == "Thread 100") t100_idx = static_cast<int>(i);
  }
  EXPECT_GT(p10_idx, 0);
  EXPECT_GT(t200_idx, p10_idx);
  EXPECT_GT(t100_idx, t200_idx);
}

TEST_F(TracePbEventParserTest,
       PrePairedAsyncEventsWithZeroFlowIdOrOmittedMetadataArePreserved) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");
  response.add_interned_strings("AsyncTrack");
  response.add_interned_strings("CustomAsyncEventName");

  xprof::Process* p1 = response.mutable_metadata()->add_processes();
  p1->set_id(1);
  p1->set_name("Process 1");

  // Series 1: pre-paired async event (dur > 0) with flow_id == 0 in metadata.
  xprof::TraceEventSeries* async_zero_flow = response.add_async_events();
  async_zero_flow->mutable_metadata()->set_process_id(1);
  async_zero_flow->mutable_metadata()->set_name_ref(1);
  async_zero_flow->add_deltas(1000000);
  async_zero_flow->add_durations(500000);
  xprof::TraceEventMetadata* meta = async_zero_flow->add_event_metadata();
  meta->set_flow_id(0);
  meta->set_serial(77);

  // Series 2: pre-paired async event (dur > 0) with omitted event_metadata
  // and per-event name_refs(i).
  xprof::TraceEventSeries* async_no_meta = response.add_async_events();
  async_no_meta->mutable_metadata()->set_process_id(1);
  async_no_meta->mutable_metadata()->set_name_ref(1);
  async_no_meta->add_deltas(2000000);
  async_no_meta->add_durations(400000);
  async_no_meta->add_name_refs(2);

  // Series 3: Begin/End async event pair (dur == 0) with flow_id != 0.
  xprof::TraceEventSeries* async_pair = response.add_async_events();
  async_pair->mutable_metadata()->set_process_id(1);
  async_pair->mutable_metadata()->set_name_ref(1);
  async_pair->add_deltas(3000000);
  async_pair->add_durations(0);
  xprof::TraceEventMetadata* begin_meta = async_pair->add_event_metadata();
  begin_meta->set_flow_id(99);
  async_pair->add_deltas(600000);
  async_pair->add_durations(0);
  xprof::TraceEventMetadata* end_meta = async_pair->add_event_metadata();
  end_meta->set_flow_id(99);
  end_meta->set_serial(88);

  data_provider_.ProcessTraceEvents(response, timeline_, std::nullopt);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 3u);
  // "AsyncTrack" events (Series 1 at 1.0 us and Series 3 at 3.0 us) precede
  // "CustomAsyncEventName" (Series 2 at 2.0 us) in async_groups btree_map.
  EXPECT_DOUBLE_EQ(data.EntryStartUs(0), 1.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(0), 0.5);
  EXPECT_EQ(data.non_zero_uids_by_event_index.Find(0), 77u);
  EXPECT_DOUBLE_EQ(data.EntryStartUs(1), 3.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(1), 0.6);
  EXPECT_EQ(data.non_zero_uids_by_event_index.Find(1), 88u);
  EXPECT_DOUBLE_EQ(data.EntryStartUs(2), 2.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(2), 0.4);
  EXPECT_EQ(data.EntryNameId(2), 2u);
}

TEST_F(TracePbEventParserTest, EarlyReturnsResetIncrementalLoading) {
  const emscripten::val visible_range = emscripten::val::null();

  timeline_.set_is_incremental_loading(true);
  ParseAndProcessCompressedTraceEvents(0, 0, visible_range, data_provider_,
                                       timeline_);
  EXPECT_FALSE(timeline_.is_incremental_loading());

  timeline_.set_is_incremental_loading(true);
  const std::string invalid_zstd = "not zstd";
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(invalid_zstd.data()), invalid_zstd.size(),
      visible_range, data_provider_, timeline_);
  EXPECT_FALSE(timeline_.is_incremental_loading());
}

TEST_F(TracePbEventParserTest,
       IncrementalSparseZeroMetadataAndDefaultNameRefCachesRefetchCleanly) {
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("sparse_default_op");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(10000000000ULL);  // 10 ms

  xprof::Process* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  // Exceed 8192 events so both AppendCompleteSeriesSliceToBlockCache and
  // ProcessOverviewSampledSeriesSlice run on a series with zero event_metadata
  // entries and omitted per-event name_refs.
  xprof::TraceEventSeries* s = f0.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->mutable_metadata()->set_name_ref(1);
  constexpr int kNumEvents = 9000;
  for (int i = 0; i < kNumEvents; ++i) {
    s->add_deltas(1000000ULL);    // 1 us stride -> [0.001, 9.000] ms
    s->add_durations(800000ULL);  // 0.8 us
  }
  s->add_group_id_run_values(0);
  s->add_group_id_run_lengths(4500);
  s->add_group_id_run_values(7);
  s->add_group_id_run_lengths(3000);
  s->add_group_id_run_values(-1);
  s->add_group_id_run_lengths(1500);

  std::string serialized;
  ASSERT_TRUE(f0.SerializeToString(&serialized));
  const std::string compressed =
      *tensorflow::profiler::ZstdCompression::Compress(serialized);

  timeline_.set_max_uncompacted_overview_entries_for_test(512);
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  while (StepIncrementalTraceEvents(4096, data_provider_, timeline_)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_GT(timeline_.timeline_data().total_events(), 0u);

  // Cached zoom refetch spanning [4.498, 7.502] ms crosses the 4096-event block
  // boundary and all three RLE group_id runs (0 -> 7 -> unset) while skipping
  // early events in block 1 via filter_range_ps.
  emscripten::val zoom_range = emscripten::val::array();
  zoom_range.set(0, 4.498);
  zoom_range.set(1, 7.502);
  timeline_.set_max_uncompacted_overview_entries_for_test(10000);
  BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
  while (StepIncrementalTraceEvents(4096, data_provider_, timeline_)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));

  const FlameChartTimelineData& zoomed = timeline_.timeline_data();
  const size_t count = zoomed.total_events();
  ASSERT_EQ(count, 3005u);
  EXPECT_EQ(zoomed.sparse_entry_group_ids.Find(0), std::optional<int64_t>(0));
  EXPECT_EQ(zoomed.sparse_entry_group_ids.Find(2), std::optional<int64_t>(0));
  EXPECT_EQ(zoomed.sparse_entry_group_ids.Find(3), std::optional<int64_t>(7));
  EXPECT_EQ(zoomed.sparse_entry_group_ids.Find(3002),
            std::optional<int64_t>(7));
  EXPECT_EQ(zoomed.sparse_entry_group_ids.Find(3003), std::nullopt);
  EXPECT_EQ(zoomed.sparse_entry_group_ids.Find(3004), std::nullopt);
}

TEST_F(TracePbEventParserTest,
       IncrementalSparseIndexedMetadataPreservesHloRefsGroupIdAnd64BitFlows) {
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");               // 0
  f0.add_interned_strings("fusion_kernel");  // 1
  f0.add_interned_strings("fusion.42");      // 2
  f0.add_interned_strings("jit_step(9)");    // 3
  f0.add_interned_strings("Tpu Launch");     // 4
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(10000000000ULL);

  xprof::Process* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  xprof::TraceEventSeries* s = f0.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  constexpr int kNumEvents = 9000;
  for (int i = 0; i < kNumEvents; ++i) {
    s->add_deltas(1000000ULL);
    s->add_durations(800000ULL);
    s->add_name_refs(1);
  }
  s->add_group_id_run_values(12);
  s->add_group_id_run_lengths(kNumEvents);

  // Populate sparse metadata on two events in the second 4096-event block
  // (indices 5000 and 5005, around 5.001..5.006 ms) with 64-bit flow_id,
  // serial, hlo_op_ref, and hlo_module_ref.
  constexpr uint64_t kFlowId64 = (uint64_t{1} << 40) + 99ULL;
  xprof::TraceEventMetadata* m0 = s->add_event_metadata();
  m0->set_flow_id(kFlowId64);
  m0->set_flow_category(4);
  m0->set_serial(31415);
  m0->set_hlo_op_ref(2);
  m0->set_hlo_module_ref(3);
  s->add_event_metadata_indices(5000);

  xprof::TraceEventMetadata* m1 = s->add_event_metadata();
  m1->set_flow_id(kFlowId64);
  m1->set_flow_category(4);
  m1->set_serial(31416);
  m1->set_hlo_op_ref(2);
  m1->set_hlo_module_ref(3);
  s->add_event_metadata_indices(5005);

  std::string serialized;
  ASSERT_TRUE(f0.SerializeToString(&serialized));
  const std::string compressed =
      *tensorflow::profiler::ZstdCompression::Compress(serialized);

  timeline_.set_max_uncompacted_overview_entries_for_test(512);
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  while (StepIncrementalTraceEvents(4096, data_provider_, timeline_)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  // Zoom into [5.000, 5.010] ms (skipping events 4096..4998 at the start of
  // block 1 before decoding events 4999..5009 from CachedCompleteBlock).
  emscripten::val zoom_range = emscripten::val::array();
  zoom_range.set(0, 5.000);
  zoom_range.set(1, 5.010);
  timeline_.set_max_uncompacted_overview_entries_for_test(10000);
  BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
  while (StepIncrementalTraceEvents(4096, data_provider_, timeline_)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));

  const FlameChartTimelineData& zoomed = timeline_.timeline_data();
  ASSERT_EQ(zoomed.total_events(), 11u);
  // Event 5000 is index 1 in [4999..5009]; event 5005 is index 6.
  const absl::flat_hash_map<std::string, std::string> args_5000 =
      zoomed.GetEntryArgs(1);
  EXPECT_EQ(args_5000.at("group_id"), "12");
  EXPECT_EQ(args_5000.at("uid"), "31415");
  EXPECT_EQ(args_5000.at("hlo_op"), "fusion.42");
  EXPECT_EQ(args_5000.at("hlo_module"), "jit_step(9)");

  const absl::flat_hash_map<std::string, std::string> args_5005 =
      zoomed.GetEntryArgs(6);
  EXPECT_EQ(args_5005.at("group_id"), "12");
  EXPECT_EQ(args_5005.at("uid"), "31416");
  EXPECT_EQ(args_5005.at("hlo_op"), "fusion.42");
  EXPECT_EQ(args_5005.at("hlo_module"), "jit_step(9)");

  EXPECT_TRUE(
      zoomed.flow_lines_by_flow_id.contains("1099511627875"));  // 2^40 + 99
}

TEST_F(TracePbEventParserTest, ProcessCompleteEventsDecodesRleGroupIds) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");
  response.add_interned_strings("StepOpA");
  response.add_interned_strings("StepOpB");

  xprof::TraceEventSeries* s = response.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->add_deltas(1000000);
  s->add_durations(500000);
  s->add_name_refs(1);
  s->add_deltas(1000000);
  s->add_durations(500000);
  s->add_name_refs(2);
  s->add_group_id_run_values(7);
  s->add_group_id_run_lengths(1);
  s->add_group_id_run_values(9);
  s->add_group_id_run_lengths(1);

  ParsedTraceEvents parsed;
  ProcessCompleteEvents(response, parsed);
  ASSERT_EQ(parsed.flame_events.size(), 2u);
  EXPECT_TRUE(parsed.flame_events[0].has_group_id);
  EXPECT_EQ(parsed.flame_events[0].group_id, 7);
  EXPECT_TRUE(parsed.flame_events[1].has_group_id);
  EXPECT_EQ(parsed.flame_events[1].group_id, 9);
}

TEST_F(TracePbEventParserTest,
       ParseAndProcessCompressedTraceEventsFreesOwnedMallocBuffer) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");
  response.add_interned_strings("OwnedOp");
  response.set_full_timespan_start_ps(0);
  response.set_full_timespan_end_ps(5000000000ULL);
  xprof::TraceEventSeries* series = response.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(1);
  series->add_deltas(1000000000ULL);
  series->add_durations(500000000ULL);
  series->add_name_refs(1);

  std::string serialized_proto;
  ASSERT_TRUE(response.SerializeToString(&serialized_proto));
  const std::string compressed_buffer =
      *tensorflow::profiler::ZstdCompression::Compress(serialized_proto);

  void* malloc_buf = std::malloc(compressed_buffer.size());
  ASSERT_NE(malloc_buf, nullptr);
  std::memcpy(malloc_buf, compressed_buffer.data(), compressed_buffer.size());

  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(malloc_buf), compressed_buffer.size(),
      emscripten::val::undefined(), data_provider_, timeline_,
      BufferOwnership::kTakeOwnershipAndFree);

  ASSERT_EQ(timeline_.timeline_data().total_events(), 1u);
  EXPECT_DOUBLE_EQ(timeline_.timeline_data().EntryStartUs(0), 1000.0);
  EXPECT_DOUBLE_EQ(timeline_.timeline_data().EntryTotalUs(0), 500.0);
}

TEST_F(TracePbEventParserTest,
       FailedIncrementalMonolithicLoadPreservesCompactedOverviewFlags) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");
  response.add_interned_strings("OverviewOp");
  response.set_full_timespan_start_ps(0);
  response.set_full_timespan_end_ps(5000000000ULL);  // 5 ms
  xprof::Process* process = response.mutable_metadata()->add_processes();
  process->set_id(1);
  process->set_name("Host");
  xprof::Thread* thread = process->add_threads();
  thread->set_id(1);
  thread->set_name("Thread 1");

  xprof::TraceEventSeries* series = response.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(1);
  constexpr int kNumEvents = 500;
  for (int i = 0; i < kNumEvents; ++i) {
    series->add_deltas(10000000ULL);
    series->add_durations(5000000ULL);
    series->add_name_refs(1);
    series->add_event_metadata();
  }

  std::string serialized_proto;
  ASSERT_TRUE(response.SerializeToString(&serialized_proto));
  const std::string compressed_overview =
      *tensorflow::profiler::ZstdCompression::Compress(serialized_proto);

  timeline_.set_max_uncompacted_overview_entries_for_test(64);
  timeline_.set_incremental_fetch_enabled(true);

  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed_overview.data()),
      compressed_overview.size(), emscripten::val::undefined(), data_provider_,
      timeline_);
  ASSERT_TRUE(timeline_.is_compacted());
  ASSERT_FALSE(timeline_.window_at_full_resolution());
  ASSERT_FALSE(timeline_.full_trace_loaded());
  const size_t compacted_count = timeline_.timeline_data().total_events();
  ASSERT_LT(compacted_count, 300u);

  emscripten::val fetch_range_ms = emscripten::val::array();
  fetch_range_ms.call<void>("push", emscripten::val(1.0));
  fetch_range_ms.call<void>("push", emscripten::val(2.0));

  // Failed ParseAndProcessCompressedTraceEvents (valid Zstd payload wrapping
  // corrupt protobuf wire bytes) during an incremental fetch must roll back
  // the compaction flags and clear is_incremental_loading.
  timeline_.set_is_incremental_loading(true);
  const std::string corrupt_wire =
      "\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\x02";
  const std::string compressed_corrupt =
      *tensorflow::profiler::ZstdCompression::Compress(corrupt_wire);
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed_corrupt.data()),
      compressed_corrupt.size(), fetch_range_ms, data_provider_, timeline_);
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.window_at_full_resolution());
  EXPECT_FALSE(timeline_.full_trace_loaded());
  EXPECT_FALSE(timeline_.is_incremental_loading());
  EXPECT_EQ(timeline_.timeline_data().total_events(), compacted_count);
}

TEST_F(TracePbEventParserTest,
       CompactsFullOverviewToMipPyramidsAndRestoresOnZoomOut) {
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("sc_op");
  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0 SparseCore:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("SparseCore Ops");
  auto* s0 = f0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);

  // Add 2000 closely-packed back-to-back events on the same level so that
  // BuildLevelMipPyramids merges multiple events into MIP tiles and
  // CompactTimelineDataToMipOverview compacts raw entries down to dominant
  // tile events.
  constexpr int kNumEvents = 2000;
  for (int i = 0; i < kNumEvents; ++i) {
    s0->add_deltas(i == 0 ? 1000000ULL : 1000000ULL);
    s0->add_durations(900000ULL);
    s0->add_name_refs(1);
    s0->add_event_metadata();
  }

  std::string serialized;
  ASSERT_TRUE(f0.SerializeToString(&serialized));
  const std::string c0 =
      *tensorflow::profiler::ZstdCompression::Compress(serialized);

  timeline_.set_max_uncompacted_overview_entries_for_test(512);
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c0.data()),
                                         c0.size());
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_TRUE(HasCachedTraceEventsIncremental());
  EXPECT_TRUE(timeline_.is_showing_full_overview());

  const size_t compacted_overview_entries =
      timeline_.timeline_data().entry_start_times.size();
  EXPECT_GT(compacted_overview_entries, 0u);
  EXPECT_LT(compacted_overview_entries, static_cast<size_t>(kNumEvents));
  ASSERT_FALSE(timeline_.level_mip_pyramids_for_test().empty());
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[0].raw_events_compacted);

  // Zoom in to a narrow window [0.0, 0.5] ms (~500 events, <= 512 so raw
  // uncompacted events are retained in the zoomed-in window). Because
  // HasCachedTraceEventsIncremental() is true, no compressed frame needs to be
  // re-enqueued or re-decompressed.
  emscripten::val zoom_range = emscripten::val::array();
  zoom_range.set(0, 0.0);
  zoom_range.set(1, 0.5);
  BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  EXPECT_FALSE(timeline_.is_showing_full_overview());
  EXPECT_TRUE(timeline_.HasSavedFullOverview());
  EXPECT_EQ(timeline_.timeline_data().entry_start_times.size(), 500u);

  // Zoom out and restore the mip-compacted full overview from memory.
  EXPECT_TRUE(RestoreFullTraceOverviewIfAvailable(data_provider_, timeline_));
  EXPECT_FALSE(data_provider_.HasPendingRefetchUpdate());
  EXPECT_TRUE(timeline_.is_showing_full_overview());
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_EQ(timeline_.timeline_data().entry_start_times.size(),
            compacted_overview_entries);
  ASSERT_FALSE(timeline_.level_mip_pyramids_for_test().empty());
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[0].raw_events_compacted);
}

TEST_F(TracePbEventParserTest,
       FiltersRefetchByExpandedTracksAndBorrowsOverviewPyramids) {
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("tc_op");
  f0.add_interned_strings("sc_op");

  // Process 1 (TensorCore, expanded by default) and Process 2 (SparseCore,
  // collapsed by default because its name contains "SparseCore").
  auto* proc1 = f0.mutable_metadata()->add_processes();
  proc1->set_id(1);
  proc1->set_name("host:0 /device:TPU:0");
  auto* th1 = proc1->add_threads();
  th1->set_id(10);
  th1->set_name("XLA Ops");

  auto* proc2 = f0.mutable_metadata()->add_processes();
  proc2->set_id(2);
  proc2->set_name("host:0 /device:TPU:0 SparseCore:0");
  auto* th2 = proc2->add_threads();
  th2->set_id(20);
  th2->set_name("SparseCore Ops");

  auto* s1 = f0.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  for (int i = 0; i < 100; ++i) {
    s1->add_deltas(10000000ULL);
    s1->add_durations(9000000ULL);
    s1->add_name_refs(1);
    s1->add_event_metadata();
  }

  auto* s2 = f0.add_complete_events();
  s2->mutable_metadata()->set_process_id(2);
  s2->mutable_metadata()->set_thread_id(20);
  for (int i = 0; i < 1000; ++i) {
    s2->add_deltas(1000000ULL);
    s2->add_durations(900000ULL);
    s2->add_name_refs(2);
    s2->add_event_metadata();
  }

  std::string serialized;
  ASSERT_TRUE(f0.SerializeToString(&serialized));
  const std::string c0 =
      *tensorflow::profiler::ZstdCompression::Compress(serialized);

  timeline_.set_max_uncompacted_overview_entries_for_test(512);
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c0.data()),
                                         c0.size());
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));

  // On zoom refetch into [0.0, 0.5] ms, only Process 1 (expanded) is in
  // ComputeActiveTracksForFetch(); Process 2 (SparseCore, collapsed) is
  // skipped, so only Process 1's 50 events are decoded into entry_names, while
  // Process 2's level borrows its overview MIP pyramid from
  // saved_full_overview_.
  emscripten::val zoom_range = emscripten::val::array();
  zoom_range.set(0, 0.0);
  zoom_range.set(1, 0.5);
  BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));

  EXPECT_EQ(timeline_.timeline_data().total_events(), 50u);
  for (size_t i = 0; i < timeline_.timeline_data().total_events(); ++i) {
    EXPECT_EQ(timeline_.timeline_data().GetEntryName(i), "tc_op");
  }
  ASSERT_GE(timeline_.level_mip_pyramids_for_test().size(), 2u);
  // Process 2's level borrowed its MIP pyramid from saved_full_overview_.
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test().back().has_pyramid);
  EXPECT_FALSE(
      timeline_.level_mip_pyramids_for_test().back().levels[1].tiles.empty());
  EXPECT_FALSE(timeline_.HasUnloadedVisibleExpandedTracks());
}

TEST_F(TracePbEventParserTest,
       ZoomInSynchronousRefetchThenZoomOutRestoresFullOverview) {
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("early_op");
  f0.add_interned_strings("late_op");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(10000000000000ULL);  // 10,000 ms

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  auto* s1 = f0.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);

  // Add 600 events in [0 ms, 1200 ms] ("early_op") and 600 events in
  // [8850 ms, 10000 ms] ("late_op") across a 10,000 ms trace.
  for (int i = 0; i < 600; ++i) {
    s1->add_deltas(i == 0 ? 1000000000ULL : 1000000000ULL);  // +1 ms each
    s1->add_durations(800000000ULL);                         // 0.8 ms
    s1->add_name_refs(1);
    s1->add_event_metadata();
  }
  for (int i = 0; i < 600; ++i) {
    // Jump from 600 ms to 8850 ms on the first late event (+8250 ms).
    s1->add_deltas(i == 0 ? 8250000000000ULL : 1000000000ULL);
    s1->add_durations(800000000ULL);
    s1->add_name_refs(2);
    s1->add_event_metadata();
  }

  std::string serialized;
  ASSERT_TRUE(f0.SerializeToString(&serialized));
  const std::string c0 =
      *tensorflow::profiler::ZstdCompression::Compress(serialized);

  timeline_.set_max_uncompacted_overview_entries_for_test(512);
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c0.data()),
                                         c0.size());
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  EXPECT_TRUE(timeline_.is_showing_full_overview());
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.is_incremental_loading());
  const size_t full_overview_count = timeline_.timeline_data().total_events();
  EXPECT_GT(full_overview_count, 0u);

  // Wire kFetchData to execute the incremental cached refetch synchronously,
  // reproducing the exact call order when stepIncrementalTraceEvents finishes
  // in a single synchronous step.
  int fetch_count = 0;
  timeline_.set_event_callback(
      [&](absl::string_view type, const EventData& detail) {
        if (type != kFetchData) return;
        ++fetch_count;
        const double start_ms =
            std::any_cast<double>(detail.at(std::string(kFetchDataStart)));
        const double end_ms =
            std::any_cast<double>(detail.at(std::string(kFetchDataEnd)));
        emscripten::val range = emscripten::val::array();
        range.set(0, start_ms);
        range.set(1, end_ms);
        BeginIncrementalTraceEvents(range, data_provider_, timeline_);
        while (StepIncrementalTraceEvents(65536, data_provider_, timeline_)) {
        }
        FinishIncrementalTraceEvents(data_provider_, timeline_);
      });

  // 1. Zoom into [9000 ms, 9500 ms] (500 ms window -> 1500 ms fetch window
  // [8500 ms, 10000 ms]).
  timeline_.SetVisibleRange({9000000.0, 9500000.0});
  timeline_.MaybeRequestData();
  EXPECT_EQ(fetch_count, 1);
  // Regression check: synchronous completion inside kFetchData callback must
  // NOT leave is_incremental_loading() stuck at true.
  EXPECT_FALSE(timeline_.is_incremental_loading());
  EXPECT_FALSE(timeline_.is_showing_full_overview());
  EXPECT_TRUE(timeline_.HasSavedFullOverview());
  EXPECT_EQ(timeline_.timeline_data().total_events(), 600u);
  for (size_t i = 0; i < timeline_.timeline_data().total_events(); ++i) {
    EXPECT_EQ(timeline_.timeline_data().GetEntryName(i), "late_op");
  }

  // 2. Zoom out to [550 ms, 9950 ms] (9400 ms visible window, 94% of the
  // 10,000 ms trace) and call MaybeRequestData(). This must immediately restore
  // the full overview including all "early_op" and "late_op" events.
  timeline_.SetVisibleRange({550000.0, 9950000.0});
  timeline_.MaybeRequestData();
  EXPECT_TRUE(timeline_.is_showing_full_overview());
  EXPECT_FALSE(timeline_.is_incremental_loading());
  EXPECT_EQ(timeline_.timeline_data().total_events(), full_overview_count);
  bool has_early_op = false;
  bool has_late_op = false;
  for (size_t i = 0; i < timeline_.timeline_data().total_events(); ++i) {
    const absl::string_view name = timeline_.timeline_data().GetEntryName(i);
    if (name == "early_op") has_early_op = true;
    if (name == "late_op") has_late_op = true;
  }
  EXPECT_TRUE(has_early_op);
  EXPECT_TRUE(has_late_op);

  // 3. Also verify that if a filtered refetch is in flight when the user zooms
  // out and restores the full overview, finishing the stale filtered refetch
  // does not overwrite the restored full overview.
  emscripten::val zoom_range = emscripten::val::array();
  zoom_range.set(0, 8850.0);
  zoom_range.set(1, 10000.0);
  BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
  StepIncrementalTraceEvents(100, data_provider_, timeline_);
  // User zooms out to [550 ms, 9950 ms] before FinishIncrementalTraceEvents:
  timeline_.SetVisibleRange({550000.0, 9950000.0});
  timeline_.MaybeRequestData();
  EXPECT_TRUE(timeline_.is_showing_full_overview());
  // Stale filtered refetch finishes late:
  FinishIncrementalTraceEvents(data_provider_, timeline_);
  EXPECT_TRUE(timeline_.is_showing_full_overview());
  EXPECT_EQ(timeline_.timeline_data().total_events(), full_overview_count);
}

TEST_F(TracePbEventParserTest,
       ZoomRefetchWhenAllVisibleProcessesCollapsedDoesNotDropAllEvents) {
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("sc_op");
  // SparseCore processes default to collapsed, so ComputeActiveTracksForFetch
  // returns an empty set when no other process is expanded.
  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(2);
  proc->set_name("host:0 /device:TPU:0 SparseCore:0");
  auto* th = proc->add_threads();
  th->set_id(20);
  th->set_name("SparseCore Ops");

  auto* s0 = f0.add_complete_events();
  s0->mutable_metadata()->set_process_id(2);
  s0->mutable_metadata()->set_thread_id(20);
  for (int i = 0; i < 100; ++i) {
    s0->add_deltas(10000000ULL);
    s0->add_durations(9000000ULL);
    s0->add_name_refs(1);
    s0->add_event_metadata();
  }

  std::string serialized;
  ASSERT_TRUE(f0.SerializeToString(&serialized));
  const std::string c0 =
      *tensorflow::profiler::ZstdCompression::Compress(serialized);

  timeline_.set_max_uncompacted_overview_entries_for_test(32);
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c0.data()),
                                         c0.size());
  FinishIncrementalTraceEvents(data_provider_, timeline_);
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  emscripten::val zoom_range = emscripten::val::array();
  zoom_range.set(0, 0.0);
  zoom_range.set(1, 0.5);
  BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
  FinishIncrementalTraceEvents(data_provider_, timeline_);

  EXPECT_EQ(timeline_.timeline_data().total_events(), 50u);
  EXPECT_FALSE(timeline_.HasUnloadedVisibleExpandedTracks());
}

TEST_F(TracePbEventParserTest,
       OverviewPreCompactionPreservedWhenExceedingMaxCachedPackedBytes) {
  struct ScopedMaxPackedBytes {
    explicit ScopedMaxPackedBytes(size_t bytes) {
      SetMaxCachedPackedBytesForTest(bytes);
    }
    ~ScopedMaxPackedBytes() {
      SetMaxCachedPackedBytesForTest(512ULL * 1024 * 1024);
    }
  } scoped_limit(60000);

  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("dense_op");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(10000000000ULL);

  auto* proc1 = f0.mutable_metadata()->add_processes();
  proc1->set_id(1);
  proc1->set_name("host:0 /device:TPU:0");
  auto* th1 = proc1->add_threads();
  th1->set_id(10);
  th1->set_name("XLA Ops 1");

  auto* proc2 = f0.mutable_metadata()->add_processes();
  proc2->set_id(2);
  proc2->set_name("host:0 /device:TPU:1");
  auto* th2 = proc2->add_threads();
  th2->set_id(20);
  th2->set_name("XLA Ops 2");

  // Process 1 has 9000 sub-quantum events (> 8192, ~54 KB packed) so
  // ProcessOverviewSampledSeriesSlice pre-compacts them and sets
  // overview_pre_compacted = true, while Process 2's packed blocks push
  // building_packed_bytes past the 60 KB test limit and trigger
  // ResetBuildingTraceStore().
  auto* s1 = f0.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  for (int i = 0; i < 9000; ++i) {
    s1->add_deltas(1000ULL);
    s1->add_durations(500ULL);
    s1->add_name_refs(1);
    s1->add_event_metadata();
  }

  auto* s2 = f0.add_complete_events();
  s2->mutable_metadata()->set_process_id(2);
  s2->mutable_metadata()->set_thread_id(20);
  for (int i = 0; i < 2000; ++i) {
    s2->add_deltas(1000000ULL + static_cast<uint64_t>(i) * 1000ULL);
    s2->add_durations(500000ULL + static_cast<uint64_t>(i) * 100ULL);
    s2->add_name_refs(1);
    auto* meta = s2->add_event_metadata();
    meta->set_serial(static_cast<uint64_t>(i + 1) * 1000ULL);
  }

  std::string serialized;
  ASSERT_TRUE(f0.SerializeToString(&serialized));
  const std::string c0 =
      *tensorflow::profiler::ZstdCompression::Compress(serialized);

  // Set a high uncompacted entry threshold so surviving post-sampled events are
  // well below max_uncompacted_overview_entries().
  timeline_.set_max_uncompacted_overview_entries_for_test(100000);
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c0.data()),
                                         c0.size());
  while (StepIncrementalTraceEvents(5000, data_provider_, timeline_)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  EXPECT_FALSE(HasCachedTraceEventsIncremental());
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.full_trace_loaded());
  EXPECT_FALSE(timeline_.window_at_full_resolution());
}

TEST_F(TracePbEventParserTest,
       InitialUrlVisibleRangeFullSessionLoadArmsCachedTraceStore) {
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("url_window_op");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(100000000000ULL);

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  auto* series = f0.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);
  for (int i = 0; i < 64; ++i) {
    series->add_deltas(1000000ULL);
    series->add_durations(500000ULL);
    series->add_name_refs(1);
    series->add_event_metadata();
  }

  std::string serialized;
  ASSERT_TRUE(f0.SerializeToString(&serialized));
  const std::string c0 =
      *tensorflow::profiler::ZstdCompression::Compress(serialized);

  timeline_.set_max_uncompacted_overview_entries_for_test(16);
  emscripten::val url_range = emscripten::val::array();
  url_range.set(0, 10.0);
  url_range.set(1, 20.0);
  BeginIncrementalTraceEvents(url_range, data_provider_, timeline_);
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c0.data()),
                                         c0.size());
  while (StepIncrementalTraceEvents(100, data_provider_, timeline_)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  EXPECT_TRUE(HasCachedTraceEventsIncremental());
}

TEST_F(TracePbEventParserTest,
       CachedRefetchFiltersAsyncFlowAndCounterEventsToWindow) {
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("sync_op");
  f0.add_interned_strings("async_op");
  f0.add_interned_strings("mem_bw");
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(100000000000ULL);

  auto* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  // In-window complete events at 1.0 ms and 2.0 ms linked by sync flow_id=777,
  // plus enough events to exceed max_uncompacted_overview_entries (16) so the
  // initial load caches the block store.
  auto* sync_series = f0.add_complete_events();
  sync_series->mutable_metadata()->set_process_id(1);
  sync_series->mutable_metadata()->set_thread_id(10);
  for (int i = 0; i < 40; ++i) {
    sync_series->add_deltas(100000ULL);
    sync_series->add_durations(50000ULL);
    sync_series->add_name_refs(1);
    auto* meta = sync_series->add_event_metadata();
    if (i == 10 || i == 20) {
      meta->set_flow_id(777);
    }
  }

  // >16384 out-of-window async flow events starting at 50 ms (50,000,000,000
  // ps). Without filtering cached_async_flow_events on a zoomed refetch, these
  // saturate kMaxIncrementalFlowEvents (16384) and drop sync flow_id=777.
  auto* async_series = f0.add_async_events();
  async_series->mutable_metadata()->set_process_id(1);
  async_series->mutable_metadata()->set_name_ref(2);
  for (int i = 0; i < 16500; ++i) {
    async_series->add_deltas(i == 0 ? 50000000000ULL : 1000ULL);
    async_series->add_durations(500ULL);
    auto* meta = async_series->add_event_metadata();
    meta->set_flow_id(static_cast<uint64_t>(1000 + i / 2));
  }

  // Counter series with in-window points at 1 ms / 2 ms (values 10.0, 20.0) and
  // an out-of-window spike at 90 ms (value 999.0).
  auto* counter_series = f0.add_counter_events();
  counter_series->mutable_metadata()->set_process_id(1);
  counter_series->mutable_metadata()->set_name_ref(3);
  counter_series->add_deltas(1000000000ULL);
  counter_series->add_event_metadata()->set_counter_value_double(10.0);
  counter_series->add_deltas(1000000000ULL);
  counter_series->add_event_metadata()->set_counter_value_double(20.0);
  counter_series->add_deltas(88000000000ULL);
  counter_series->add_event_metadata()->set_counter_value_double(999.0);

  std::string serialized;
  ASSERT_TRUE(f0.SerializeToString(&serialized));
  const std::string c0 =
      *tensorflow::profiler::ZstdCompression::Compress(serialized);

  timeline_.set_max_uncompacted_overview_entries_for_test(16);
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(reinterpret_cast<uintptr_t>(c0.data()),
                                         c0.size());
  while (StepIncrementalTraceEvents(20000, data_provider_, timeline_)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  // Zoomed cached refetch over [0.0, 5.0] ms ([0, 5000] us).
  emscripten::val zoom_range = emscripten::val::array();
  zoom_range.set(0, 0.0);
  zoom_range.set(1, 5.0);
  BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
  while (StepIncrementalTraceEvents(5000, data_provider_, timeline_)) {
  }
  FinishIncrementalTraceEvents(data_provider_, timeline_);

  EXPECT_TRUE(timeline_.timeline_data().flow_lines_by_flow_id.contains("777"));
  EXPECT_LE(timeline_.fetched_data_time_range().end(), 5000.0);
  bool found_counter = false;
  for (const auto& group : timeline_.timeline_data().groups) {
    if (group.type == Group::Type::kCounter && group.name == "mem_bw") {
      found_counter = true;
      const auto& counters =
          timeline_.timeline_data().counter_data_by_group_index;
      const auto it = counters.find(
          static_cast<int>(&group - timeline_.timeline_data().groups.data()));
      ASSERT_NE(it, counters.end());
      EXPECT_EQ(it->second.values.size(), 2);
      EXPECT_DOUBLE_EQ(it->second.min_value, 10.0);
      EXPECT_DOUBLE_EQ(it->second.max_value, 999.0);
    }
  }
  EXPECT_TRUE(found_counter);
}

TEST_F(TracePbEventParserTest,
       NetworkRefetchesWithWindowSpecificStringTablesPreserveEventNames) {
  auto build_window_response = [](absl::string_view name_1,
                                  absl::string_view name_2, uint64_t ts1_ps,
                                  uint64_t ts2_ps) {
    xprof::TraceDataResponse resp;
    resp.set_full_timespan_start_ps(0ULL);
    resp.set_full_timespan_end_ps(10000000000ULL);  // 10 ms
    resp.add_interned_strings("");
    resp.add_interned_strings(std::string(name_1));
    resp.add_interned_strings(std::string(name_2));
    auto* proc = resp.mutable_metadata()->add_processes();
    proc->set_id(1);
    proc->set_name("host:0 /device:TPU:0");
    auto* th = proc->add_threads();
    th->set_id(10);
    th->set_name("XLA Ops");
    auto* series = resp.add_complete_events();
    series->mutable_metadata()->set_process_id(1);
    series->mutable_metadata()->set_thread_id(10);
    series->add_deltas(ts1_ps);
    series->add_durations(100000000ULL);
    series->add_name_refs(1);
    series->add_event_metadata();
    series->add_deltas(ts2_ps - ts1_ps);
    series->add_durations(100000000ULL);
    series->add_name_refs(2);
    series->add_event_metadata();
    std::string serialized;
    EXPECT_TRUE(resp.SerializeToString(&serialized));
    return *tensorflow::profiler::ZstdCompression::Compress(serialized);
  };

  // 1. Initial load via ParseAndProcessCompressedTraceEvents (legacy overview
  // load when resolution > 0).
  const std::string overview_compressed = build_window_response(
      "overview_op_1", "overview_op_2", 1000000000ULL, 5000000000ULL);
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(overview_compressed.data()),
      overview_compressed.size(), emscripten::val::undefined(), data_provider_,
      timeline_);
  ASSERT_EQ(timeline_.GetEntryCount(), 2u);
  EXPECT_EQ(timeline_.GetEventName(0), "overview_op_1");
  EXPECT_EQ(timeline_.GetEventName(1), "overview_op_2");

  // 2. First zoom-in network refetch for [1.0, 3.0] ms with its own
  // window-specific interned_strings table.
  const std::string zoom1_compressed = build_window_response(
      "zoom1_op_a", "zoom1_op_b", 1200000000ULL, 2200000000ULL);
  emscripten::val zoom1_range = emscripten::val::array();
  zoom1_range.set(0, 1.0);
  zoom1_range.set(1, 3.0);
  BeginIncrementalTraceEvents(zoom1_range, data_provider_, timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(zoom1_compressed.data()),
      zoom1_compressed.size());
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  EXPECT_FALSE(HasCachedTraceEventsIncremental());
  ASSERT_EQ(timeline_.GetEntryCount(), 2u);
  EXPECT_EQ(timeline_.GetEventName(0), "zoom1_op_a");
  EXPECT_EQ(timeline_.GetEventName(1), "zoom1_op_b");

  // 3. Second zoom-out / pan network refetch for [0.5, 6.0] ms with a fresh
  // window-specific interned_strings table where indices 1 and 2 map to
  // completely different event names.
  const std::string zoom2_compressed = build_window_response(
      "zoom2_op_x", "zoom2_op_y", 800000000ULL, 4500000000ULL);
  emscripten::val zoom2_range = emscripten::val::array();
  zoom2_range.set(0, 0.5);
  zoom2_range.set(1, 6.0);
  BeginIncrementalTraceEvents(zoom2_range, data_provider_, timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(zoom2_compressed.data()),
      zoom2_compressed.size());
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  ASSERT_EQ(timeline_.GetEntryCount(), 2u);
  EXPECT_EQ(timeline_.GetEventName(0), "zoom2_op_x");
  EXPECT_EQ(timeline_.GetEventName(1), "zoom2_op_y");
}

TEST_F(TracePbEventParserTest,
       NetworkRefetchAfterUncachedIncrementalLoadUsesResponseStrings) {
  auto compress_frame = [](const xprof::TraceDataResponse& frame) {
    std::string serialized;
    EXPECT_TRUE(frame.SerializeToString(&serialized));
    return *tensorflow::profiler::ZstdCompression::Compress(serialized);
  };

  xprof::TraceDataResponse init_resp;
  init_resp.set_full_timespan_start_ps(0ULL);
  init_resp.set_full_timespan_end_ps(10000000000ULL);
  init_resp.add_interned_strings("");
  init_resp.add_interned_strings("initial_op");
  auto* proc = init_resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");
  auto* s0 = init_resp.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(1000000000ULL);
  s0->add_durations(200000000ULL);
  s0->add_name_refs(1);
  s0->add_event_metadata();

  const std::string c_init = compress_frame(init_resp);
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c_init.data()), c_init.size());
  EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  EXPECT_FALSE(HasCachedTraceEventsIncremental());
  ASSERT_EQ(timeline_.GetEntryCount(), 1u);
  EXPECT_EQ(timeline_.GetEventName(0), "initial_op");

  // Network refetch response with its own interned_strings table where index 1
  // is "refetch_window_op" (enqueued directly without calling
  // ShouldEnqueueCompressedFrameIncremental()).
  xprof::TraceDataResponse refetch_resp;
  refetch_resp.set_full_timespan_start_ps(0ULL);
  refetch_resp.set_full_timespan_end_ps(10000000000ULL);
  refetch_resp.add_interned_strings("");
  refetch_resp.add_interned_strings("refetch_window_op");
  auto* r_proc = refetch_resp.mutable_metadata()->add_processes();
  r_proc->set_id(1);
  r_proc->set_name("host:0 /device:TPU:0");
  auto* r_th = r_proc->add_threads();
  r_th->set_id(10);
  r_th->set_name("XLA Ops");
  auto* s1 = refetch_resp.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(2000000000ULL);
  s1->add_durations(200000000ULL);
  s1->add_name_refs(1);
  s1->add_event_metadata();

  const std::string c_refetch = compress_frame(refetch_resp);
  emscripten::val zoom_range = emscripten::val::array();
  zoom_range.set(0, 1.5);
  zoom_range.set(1, 2.5);
  BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c_refetch.data()), c_refetch.size());
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  ASSERT_EQ(timeline_.GetEntryCount(), 1u);
  EXPECT_EQ(timeline_.GetEventName(0), "refetch_window_op");
}

TEST_F(
    TracePbEventParserTest,
    DefaultThresholdsPreserveCompactedOverviewAbove200kAndBorrowMipsAbove16k) {
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);

  // 1. Bounded unpacked fallback (200K cap) with 17,332 overview events
  // (> 16,384 lazy MIP threshold): collapsed SparseCore:0 must still borrow
  // static GPU MIPs on zoom refetch.
  timeline_.set_max_uncompacted_overview_entries_for_test(200000);
  {
    xprof::TraceDataResponse resp;
    resp.add_interned_strings("");
    resp.add_interned_strings("tc_op");
    resp.add_interned_strings("sc_op");
    xprof::Process* p1 = resp.mutable_metadata()->add_processes();
    p1->set_id(1);
    p1->set_name("host:0 /device:TPU:0");
    xprof::Thread* t1 = p1->add_threads();
    t1->set_id(10);
    t1->set_name("XLA Ops");

    xprof::Process* p2 = resp.mutable_metadata()->add_processes();
    p2->set_id(2);
    p2->set_name("host:0 /device:TPU:0 SparseCore:0");
    xprof::Thread* t2 = p2->add_threads();
    t2->set_id(20);
    t2->set_name("SparseCore Ops");

    xprof::TraceEventSeries* s1 = resp.add_complete_events();
    s1->mutable_metadata()->set_process_id(1);
    s1->mutable_metadata()->set_thread_id(10);
    s1->mutable_metadata()->set_name_ref(1);
    for (int i = 0; i < 1000; ++i) {
      s1->add_deltas(160000ULL);
      s1->add_durations(80000ULL);
    }

    for (int s_idx = 0; s_idx < 3; ++s_idx) {
      xprof::TraceEventSeries* s2 = resp.add_complete_events();
      s2->mutable_metadata()->set_process_id(2);
      s2->mutable_metadata()->set_thread_id(20);
      s2->mutable_metadata()->set_name_ref(2);
      for (int i = 0; i < 5000; ++i) {
        const uint64_t base_ps =
            (i == 0) ? (static_cast<uint64_t>(s_idx) * 50000000ULL + 10000ULL)
                     : 10000ULL;
        s2->add_deltas(base_ps);
        s2->add_durations(8000ULL);
      }
    }
    xprof::TraceEventSeries* s2_tail = resp.add_complete_events();
    s2_tail->mutable_metadata()->set_process_id(2);
    s2_tail->mutable_metadata()->set_thread_id(20);
    s2_tail->mutable_metadata()->set_name_ref(2);
    for (int i = 0; i < 8200; ++i) {
      s2_tail->add_deltas(i == 0 ? 160000000ULL : 10000ULL);
      s2_tail->add_durations(8000ULL);
    }

    const std::string serialized = resp.SerializeAsString();
    const std::string compressed =
        *tensorflow::profiler::ZstdCompression::Compress(serialized);
    BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                                timeline_);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
    FinishIncrementalTraceEvents(data_provider_, timeline_);
    ASSERT_GT(timeline_.timeline_data().total_events(), 16384u);
    ASSERT_TRUE(HasCachedTraceEventsIncremental());

    emscripten::val zoom_range = emscripten::val::array();
    zoom_range.set(0, 0.0);
    zoom_range.set(1, 0.01);
    BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
    FinishIncrementalTraceEvents(data_provider_, timeline_);

    ASSERT_GE(timeline_.level_mip_pyramids_for_test().size(), 2u);
    const Timeline::LevelMipPyramid& borrowed_pyr =
        timeline_.level_mip_pyramids_for_test().back();
    EXPECT_TRUE(borrowed_pyr.has_pyramid);
    EXPECT_TRUE(borrowed_pyr.raw_events_compacted);
    size_t borrowed_tiles = 0;
    for (const Timeline::LevelMipLevel& mip_lvl : borrowed_pyr.levels) {
      borrowed_tiles += mip_lvl.tiles.size();
    }
    EXPECT_GE(borrowed_tiles, 640u);
  }

  // 2. Bounded unpacked fallback (200K cap) with > 200,000 overview events
  // across 30 tracks: zooming in and back out must stash and restore the
  // compacted overview (retaining all 30 early anchor events).
  timeline_.ResetForNewDataset();
  data_provider_ = DataProvider{};
  timeline_.set_max_uncompacted_overview_entries_for_test(200000);
  {
    xprof::TraceDataResponse resp;
    resp.add_interned_strings("");
    resp.add_interned_strings("EarlyAnchorOp");
    resp.add_interned_strings("FillerOp");
    resp.set_full_timespan_start_ps(0ULL);
    resp.set_full_timespan_end_ps(50000000000ULL);  // 50 ms
    xprof::Process* proc = resp.mutable_metadata()->add_processes();
    proc->set_id(1);
    proc->set_name("host:0 /device:TPU:0");

    constexpr int kNumTracks = 30;
    for (int t = 0; t < kNumTracks; ++t) {
      xprof::Thread* th = proc->add_threads();
      th->set_id(100 + t);
      th->set_name(absl::StrCat("Track ", t));

      xprof::TraceEventSeries* s = resp.add_complete_events();
      s->mutable_metadata()->set_process_id(1);
      s->mutable_metadata()->set_thread_id(100 + t);
      // Event 0: isolated early anchor at 1,000 ps.
      s->add_deltas(1000ULL);
      s->add_durations(500ULL);
      s->add_name_refs(1);
      // Events 1..6500: overlapping pairs kept uncoalesced (~6,500 per track).
      for (int i = 0; i < 6500; ++i) {
        s->add_deltas(i == 0 ? 1000000000ULL : 1000ULL);
        s->add_durations(1500ULL);
        s->add_name_refs(2);
      }
      // Events 6501..8800: non-overlapping leaf bursts (> 8,192 total_in_series
      // so ProcessOverviewSampledSeriesSlice coalesces at stride=4 and sets
      // overview_pre_compacted = true, yielding ~212,280 > 200,000 overview
      // events across the 30 tracks).
      for (int i = 0; i < 2300; ++i) {
        s->add_deltas(2000ULL);
        s->add_durations(500ULL);
        s->add_name_refs(2);
      }
    }

    const std::string serialized = resp.SerializeAsString();
    const std::string compressed =
        *tensorflow::profiler::ZstdCompression::Compress(serialized);
    BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                                timeline_);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
    EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
    ASSERT_TRUE(timeline_.is_compacted());

    // Zoom into [20.0, 25.0] ms (outside all 30 early anchors at 0.000001 ms).
    emscripten::val zoom_range = emscripten::val::array();
    zoom_range.set(0, 20.0);
    zoom_range.set(1, 25.0);
    BeginIncrementalTraceEvents(zoom_range, data_provider_, timeline_);
    EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider_, timeline_));
    EXPECT_TRUE(timeline_.HasSavedFullOverview());

    // Zoom out and verify all 30 early anchors are restored.
    ASSERT_TRUE(RestoreFullTraceOverviewIfAvailable(data_provider_, timeline_));
    EXPECT_TRUE(timeline_.is_showing_full_overview());
    EXPECT_TRUE(timeline_.is_compacted());
    timeline_.SetSearchQuery("EarlyAnchorOp");
    EXPECT_EQ(timeline_.get_search_results_count(), kNumTracks);

    // 3. Default 85M thresholds activate Packed XCHN and load all 264,030
    // events at full fidelity without compaction or zoom refetches.
    timeline_.ResetForNewDataset();
    data_provider_ = DataProvider{};
    timeline_.set_max_uncompacted_overview_entries_for_test(
        Timeline::kDefaultMaxUncompactedOverviewEntries);
    BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                                timeline_);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
    EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider_, timeline_));
    EXPECT_TRUE(timeline_.full_trace_loaded());
    EXPECT_FALSE(timeline_.is_compacted());
    EXPECT_EQ(timeline_.timeline_data().total_events(),
              static_cast<size_t>(kNumTracks) * 8801u);
    timeline_.SetSearchQuery("EarlyAnchorOp");
    EXPECT_EQ(timeline_.get_search_results_count(), kNumTracks);
  }
}

TEST_F(
    TracePbEventParserTest,
    SetCompressedSearchResultsInWasmDecompressesAndReconcilesPackedTimeline) {
  xprof::TraceDataResponse load_resp;
  load_resp.add_interned_strings("");
  load_resp.add_interned_strings("TargetFusionKernel");
  load_resp.set_full_timespan_start_ps(0ULL);
  load_resp.set_full_timespan_end_ps(10000000ULL);
  xprof::Process* proc = load_resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Device 0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("Stream 0");
  xprof::TraceEventSeries* s = load_resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->mutable_metadata()->set_name_ref(1);
  s->add_deltas(1000000ULL);
  s->add_durations(500000ULL);

  const std::string load_compressed =
      *tensorflow::profiler::ZstdCompression::Compress(
          load_resp.SerializeAsString());
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(load_compressed.data()),
      load_compressed.size(), emscripten::val::undefined(), data_provider_,
      timeline_);
  ASSERT_EQ(timeline_.timeline_data().total_events(), 1u);
  EXPECT_TRUE(timeline_.timeline_data().entry_names.empty());

  timeline_.SetSearchQuery("TargetFusion");
  const std::string search_compressed =
      *tensorflow::profiler::ZstdCompression::Compress(
          load_resp.SerializeAsString());
  emscripten::val js_bytes =
      emscripten::val::global("Uint8Array")
          .new_(emscripten::typed_memory_view(
              search_compressed.size(),
              reinterpret_cast<const uint8_t*>(search_compressed.data())));
  SetCompressedSearchResultsInWasm(js_bytes, timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 1);

  // Invalid Zstd payload is rejected cleanly without crashing and clears
  // backend prefix search results.
  const std::string bad_bytes = "not_zstd_bytes";
  emscripten::val bad_js_bytes =
      emscripten::val::global("Uint8Array")
          .new_(emscripten::typed_memory_view(
              bad_bytes.size(),
              reinterpret_cast<const uint8_t*>(bad_bytes.data())));
  SetCompressedSearchResultsInWasm(bad_js_bytes, timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);

  // Null, undefined, empty TypedArray, non-array objects, invalid/non-integral
  // lengths, oversized mock lengths, and valid Zstd wrapping corrupt protobuf
  // wire bytes are all rejected cleanly at the JS boundary.
  SetCompressedSearchResultsInWasm(emscripten::val::null(), timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);

  SetCompressedSearchResultsInWasm(emscripten::val::undefined(), timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);

  emscripten::val empty_bytes =
      emscripten::val::global("Uint8Array").new_(0);
  SetCompressedSearchResultsInWasm(empty_bytes, timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);

  emscripten::val empty_obj = emscripten::val::object();
  SetCompressedSearchResultsInWasm(empty_obj, timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);

  emscripten::val fake_array_like = emscripten::val::object();
  fake_array_like.set("length", 10);
  SetCompressedSearchResultsInWasm(fake_array_like, timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);

  emscripten::val negative_len_obj = emscripten::val::object();
  negative_len_obj.set("length", -1);
  SetCompressedSearchResultsInWasm(negative_len_obj, timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);

  emscripten::val nan_len_obj = emscripten::val::object();
  nan_len_obj.set("length", emscripten::val::global("NaN"));
  SetCompressedSearchResultsInWasm(nan_len_obj, timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);

  emscripten::val frac_len_obj = emscripten::val::object();
  frac_len_obj.set("length", 1.5);
  SetCompressedSearchResultsInWasm(frac_len_obj, timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);

  emscripten::val oversized_obj = emscripten::val::object();
  oversized_obj.set("length", 1e9);
  SetCompressedSearchResultsInWasm(oversized_obj, timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);

  const std::string corrupt_proto_zstd =
      *tensorflow::profiler::ZstdCompression::Compress("invalid protobuf wire");
  emscripten::val corrupt_proto_js =
      emscripten::val::global("Uint8Array")
          .new_(emscripten::typed_memory_view(
              corrupt_proto_zstd.size(),
              reinterpret_cast<const uint8_t*>(corrupt_proto_zstd.data())));
  SetCompressedSearchResultsInWasm(corrupt_proto_js, timeline_);
  EXPECT_EQ(timeline_.get_search_results_count(), 0);
}

TEST_F(TracePbEventParserTest,
       FinishIncrementalTraceEventsPreservesUncompactedFullFidelityMode) {
  timeline_.set_full_fidelity_mode(true);

  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");
  resp.add_interned_strings("FullFidelityOp");
  resp.set_full_timespan_start_ps(0ULL);
  resp.set_full_timespan_end_ps(10000000ULL);
  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Device 0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("Stream 0");
  xprof::TraceEventSeries* s = resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->mutable_metadata()->set_name_ref(1);
  for (int i = 0; i < 64; ++i) {
    s->add_deltas(10000ULL);
    s->add_durations(5000ULL);
  }

  const std::string compressed =
      *tensorflow::profiler::ZstdCompression::Compress(
          resp.SerializeAsString());
  BeginIncrementalTraceEvents(emscripten::val::undefined(), data_provider_,
                              timeline_);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider_, timeline_));
  EXPECT_EQ(timeline_.timeline_data().total_events(), 64u);
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_TRUE(timeline_.full_trace_loaded());
  EXPECT_TRUE(timeline_.window_at_full_resolution());
}

#endif  // __EMSCRIPTEN__

TEST(TracePbEventParserIncrementalTest,
     StreamingStepChunksLargeSeriesAndLocksFullTimespanViewport) {
  IncrementalCacheCleanup cleanup_guard;
  // Advance synthetic clock by 10 ms on each read so an 8 ms budget yields
  // deterministically after each 32,768-event slice regardless of CPU speed.
  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(10);
  SetIncrementalStepTimeBudgetForTest(absl::Milliseconds(8));
  SetIncrementalStepClockForTest([&fake_now]() {
    const absl::Time current = fake_now;
    fake_now += absl::Milliseconds(10);
    return current;
  });

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  // Exercise the bounded unpacked block-cache fallback threshold (<= 200K).
  timeline.set_max_uncompacted_overview_entries_for_test(200000);
  DataProvider data_provider;

  // Frame 1 spans [0, 49 ms] inside a [0, 500 ms] full_timespan across 70,000
  // complete events (> kMaxTimedSeriesSliceEvents = 32,768), with a wide parent
  // spanning across index 32,768 to verify cross-slice parent nesting.
  xprof::TraceDataResponse frame1;
  frame1.set_full_timespan_start_ps(0ULL);
  frame1.set_full_timespan_end_ps(500'000'000'000ULL);  // 500 ms
  frame1.add_interned_strings("");
  frame1.add_interned_strings("stream_op");
  frame1.add_interned_strings("cross_slice_parent");
  auto* proc = frame1.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(1);
  th->set_name("XLA Ops");
  auto* series = frame1.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(1);
  constexpr int kEvents = 70000;
  constexpr int kParentIdx = 32760;
  constexpr uint64_t kStepPs = 700'000ULL;
  // Event `i` starts at `(i + 1) * kStepPs` because delta[0] == kStepPs.
  constexpr uint64_t kParentEndPs = (32776ULL + 1) * kStepPs;
  for (int i = 0; i < kEvents; ++i) {
    series->add_deltas(kStepPs);
    if (i == kParentIdx) {
      series->add_durations((32776 - kParentIdx) * kStepPs);
      series->add_name_refs(2);
    } else {
      series->add_durations(500'000ULL);
      series->add_name_refs(1);
    }
    series->add_event_metadata();
  }

  // Frame 2 arrives later near 400 ms; viewport must stay locked at [0, 500 ms]
  // without rescaling horizontally.
  xprof::TraceDataResponse frame2;
  frame2.add_interned_strings("late_op");
  auto* s2 = frame2.add_complete_events();
  s2->mutable_metadata()->set_process_id(1);
  s2->mutable_metadata()->set_thread_id(1);
  s2->add_deltas(400'000'000'000ULL);  // 400 ms
  s2->add_durations(1'000'000'000ULL);
  // Frame 2's cumulative string index is 3 ([0]="", [1]="stream_op",
  // [2]="cross_slice_parent").
  s2->add_name_refs(3);
  s2->add_event_metadata();

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  absl::Status status = AppendCompressedXChunkFrame(frame1, xchn_payload);
  ASSERT_TRUE(status.ok()) << status;
  status = AppendCompressedXChunkFrame(frame2, xchn_payload);
  ASSERT_TRUE(status.ok()) << status;

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());

  // Pass a large event budget (> 32,768) so the 32,768 slice cap + 8 ms clock
  // deterministically split Frame 1 across multiple steps before flushing.
  int frame1_steps = 0;
  bool observed_mid_stream_flush = false;
  while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
    if (!observed_mid_stream_flush) {
      ++frame1_steps;
      if (HasFlushedIncrementalTraceEvents()) {
        observed_mid_stream_flush = true;
        EXPECT_EQ(timeline.visible_range(), TimeRange(0.0, 500000.0));
      }
    }
    ASSERT_LT(frame1_steps, 20);
  }
  EXPECT_GT(frame1_steps, 1);
  EXPECT_TRUE(observed_mid_stream_flush);
  EXPECT_EQ(timeline.visible_range(), TimeRange(0.0, 500000.0));

  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_EQ(timeline.visible_range(), TimeRange(0.0, 500000.0));
  EXPECT_TRUE(HasCachedTraceEventsIncremental());

  // Verify no overview child rect crossed the cross-slice parent end time.
  const double parent_end_us = kParentEndPs / 1000000.0;
  const FlameChartTimelineData& overview = timeline.timeline_data();
  for (size_t i = 0; i < overview.total_events(); ++i) {
    if (overview.GetEntryName(i) == "cross_slice_parent") continue;
    if (overview.EntryStartUs(i) < parent_end_us) {
      EXPECT_LE(overview.EntryStartUs(i) + overview.EntryTotalUs(i),
                parent_end_us);
    }
  }

  // Refetch across the 32,768 boundary ([22.5, 23.5] ms) and frame1 tail
  // ([48.99, 49.01] ms) plus frame2 ([399.0, 405.0] ms).
  BeginIncrementalTraceEvents(std::make_pair(22.5, 23.5), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(10000, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("stream_op"));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              Contains("cross_slice_parent"));

  BeginIncrementalTraceEvents(std::make_pair(48.99, 49.01), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(10000, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("stream_op"));

  BeginIncrementalTraceEvents(std::make_pair(399.0, 405.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(10000, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("late_op"));
}

namespace {

xprof::TraceDataResponse MakeSingleOpFrame(absl::string_view name,
                                           uint64_t ts_ps, uint64_t dur_ps,
                                           bool with_meta) {
  xprof::TraceDataResponse frame;
  if (with_meta) {
    frame.add_interned_strings("");
    frame.set_full_timespan_start_ps(0ULL);
    frame.set_full_timespan_end_ps(100'000'000'000ULL);
    xprof::Process* proc = frame.mutable_metadata()->add_processes();
    proc->set_id(1);
    proc->set_name("device:TPU:0");
    xprof::Thread* th = proc->add_threads();
    th->set_id(1);
    th->set_name("XLA Ops");
  }
  frame.add_interned_strings(std::string(name));
  xprof::TraceEventSeries* s = frame.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(1);
  s->add_deltas(ts_ps);
  s->add_durations(dur_ps);
  s->add_name_refs(with_meta ? 1 : 2);
  s->add_event_metadata();
  return frame;
}

}  // namespace

TEST(TracePbEventParserIncrementalTest,
     DeferredZoomFlushDoesNotAdvanceFlushedFrameCounter) {
  IncrementalCacheCleanup cleanup_guard;
  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(10);
  SetIncrementalStepClockForTest([&fake_now]() { return fake_now; });
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  for (int i = 1; i <= 4; ++i) {
    ASSERT_TRUE(AppendCompressedXChunkFrame(
                    MakeSingleOpFrame(absl::StrCat("op_f", i),
                                      static_cast<uint64_t>(i) * 1'000'000ULL,
                                      1'000'000ULL, /*with_meta=*/i == 1),
                    xchn_payload)
                    .ok());
  }

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());

  // Frame 1 flushes normally (frames_flushed == 1).
  EXPECT_TRUE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_TRUE(HasFlushedIncrementalTraceEvents());
  ASSERT_EQ(timeline.timeline_data().total_events(), 1u);

  // Start an animated zoom so Frames 2 and 3 defer their flushes even after
  // each progressive snapshot interval elapses.
  timeline.SetVisibleRange({1000.0, 5000.0}, /*animate=*/true);
  ASSERT_NE(timeline.visible_range(), timeline.visible_range_target());
  fake_now += absl::Milliseconds(300);
  EXPECT_TRUE(StepIncrementalTraceEvents(100, data_provider, timeline));
  fake_now += absl::Milliseconds(300);
  EXPECT_TRUE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_EQ(timeline.timeline_data().total_events(), 1u);

  // Settle the zoom animation before Frame 4: because deferred flushes did not
  // advance the flush clock/counter, Frame 4 immediately flushes all 4 events.
  timeline.SetVisibleRange({1000.0, 5000.0}, /*animate=*/false);
  EXPECT_FALSE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_EQ(timeline.timeline_data().total_events(), 4u);
  FinishIncrementalTraceEvents(data_provider, timeline);
}

TEST(TracePbEventParserIncrementalTest,
     StepDeadlineAppliesToAsyncAndCounterSeriesAndBypassesWhenUntimed) {
  IncrementalCacheCleanup cleanup_guard;
  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(10);
  SetIncrementalStepTimeBudgetForTest(absl::Milliseconds(8));
  SetIncrementalStepClockForTest([&fake_now]() {
    const absl::Time current = fake_now;
    fake_now += absl::Milliseconds(10);
    return current;
  });

  xprof::TraceDataResponse frame;
  frame.add_interned_strings("");
  frame.add_interned_strings("async_1");
  frame.add_interned_strings("async_2");
  frame.add_interned_strings("ctr_1");
  frame.add_interned_strings("ctr_2");
  auto* proc = frame.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  for (int s = 0; s < 2; ++s) {
    auto* async_s = frame.add_async_events();
    async_s->mutable_metadata()->set_process_id(1);
    async_s->mutable_metadata()->set_name_ref(1 + s);
    async_s->add_deltas(1'000'000ULL);
    async_s->add_durations(500'000ULL);
    async_s->add_event_metadata();

    auto* ctr_s = frame.add_counter_events();
    ctr_s->mutable_metadata()->set_process_id(1);
    ctr_s->mutable_metadata()->set_name_ref(3 + s);
    ctr_s->add_deltas(1'000'000ULL);
    ctr_s->add_event_metadata()->set_counter_value_double(42.0);
  }
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  // Timed step yields after the first async series once step_deadline passes.
  {
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider data_provider;
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
    EXPECT_TRUE(StepIncrementalTraceEvents(1000, data_provider, timeline,
                                           /*enforce_time_budget=*/true));
    while (StepIncrementalTraceEvents(1000, data_provider, timeline,
                                      /*enforce_time_budget=*/true)) {
    }
    FinishIncrementalTraceEvents(data_provider, timeline);
    EXPECT_EQ(timeline.timeline_data().total_events(), 2u);
  }

  // Untimed step (background tab) drains the entire frame in one step.
  {
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider data_provider;
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
    EXPECT_FALSE(StepIncrementalTraceEvents(1000, data_provider, timeline,
                                            /*enforce_time_budget=*/false));
    FinishIncrementalTraceEvents(data_provider, timeline);
    EXPECT_EQ(timeline.timeline_data().total_events(), 2u);
  }
}

namespace {

xprof::TraceDataResponse MakeSingleTrackBudgetTestFrame(
    absl::string_view event_name, absl::string_view thread_name) {
  xprof::TraceDataResponse frame;
  frame.add_interned_strings("");
  frame.add_interned_strings(event_name);
  xprof::Process* proc = frame.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  xprof::Thread* thread = proc->add_threads();
  thread->set_id(10);
  thread->set_name(thread_name);
  xprof::TraceEventSeries* series = frame.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);
  return frame;
}

void AppendUniformEvents(xprof::TraceEventSeries& series, int count,
                         uint64_t delta_ps, uint64_t duration_ps,
                         std::optional<int> serial_start = std::nullopt) {
  for (int i = 0; i < count; ++i) {
    series.add_deltas(delta_ps);
    series.add_durations(duration_ps);
    series.add_name_refs(1);
    if (serial_start.has_value()) {
      series.add_event_metadata()->set_serial(*serial_start + i);
    } else {
      series.add_event_metadata();
    }
  }
}

bool LoadSingleFrameWithByteBudget(
    absl::string_view compressed, size_t max_overview_bytes,
    DataProvider& data_provider, Timeline& timeline,
    std::optional<std::pair<double, double>> filter_range = std::nullopt) {
  timeline.set_max_uncompacted_overview_bytes_for_test(max_overview_bytes);
  BeginIncrementalTraceEvents(filter_range, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  while (StepIncrementalTraceEvents(131072, data_provider, timeline)) {
  }
  return FinishIncrementalTraceEvents(data_provider, timeline);
}

}  // namespace

TEST(TracePbEventParserIncrementalTest,
     FinishIncrementalTraceEventsCompactsUnpackedOverviewExceedingByteBudget) {
  IncrementalCacheCleanup cleanup_guard;
  constexpr int kNumEvents = 300;
  xprof::TraceDataResponse frame =
      MakeSingleTrackBudgetTestFrame("well_spaced_op", "Stream 0");
  AppendUniformEvents(*frame.mutable_complete_events(0), kNumEvents,
                      /*delta_ps=*/10'000'000'000ULL,
                      /*duration_ps=*/1'000'000ULL, /*serial_start=*/100);
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  // Use the bounded 200K unpacked fallback cap (still >> kNumEvents) so only
  // the byte-budget gate triggers compaction and local trace-store caching on
  // the unpacked SoA overview.
  timeline.set_max_uncompacted_overview_entries_for_test(
      Timeline::kMaxUncompactedOverviewStashEntries);
  DataProvider data_provider;
  EXPECT_FALSE(LoadSingleFrameWithByteBudget(*compressed,
                                             /*max_overview_bytes=*/1,
                                             data_provider, timeline));
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_LT(timeline.GetEntryCount(), static_cast<size_t>(kNumEvents));
  EXPECT_TRUE(HasCachedTraceEventsIncremental());
}

TEST(TracePbEventParserIncrementalTest,
     FinishIncrementalTraceEventsUncompactableOverBudgetArmsCacheOnly) {
  IncrementalCacheCleanup cleanup_guard;
  // Fewer than kMinEventsForMipPyramid (64) events on the level, so MIP
  // overview compaction cannot drop any entries even when over byte budget.
  constexpr int kNumEvents = 30;
  xprof::TraceDataResponse frame =
      MakeSingleTrackBudgetTestFrame("small_level_op", "Stream 0");
  AppendUniformEvents(*frame.mutable_complete_events(0), kNumEvents,
                      /*delta_ps=*/10'000'000'000ULL,
                      /*duration_ps=*/1'000'000ULL, /*serial_start=*/100);
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  // Exercise the bounded unpacked block-cache fallback threshold (<= 200K).
  timeline.set_max_uncompacted_overview_entries_for_test(200000);
  DataProvider data_provider;
  EXPECT_FALSE(LoadSingleFrameWithByteBudget(*compressed,
                                             /*max_overview_bytes=*/1,
                                             data_provider, timeline));
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_FALSE(timeline.is_compacted());
  EXPECT_TRUE(timeline.window_at_full_resolution());
  EXPECT_EQ(timeline.GetEntryCount(), static_cast<size_t>(kNumEvents));
  EXPECT_TRUE(HasCachedTraceEventsIncremental());
}

TEST(TracePbEventParserIncrementalTest,
     FinishIncrementalTraceEventsUpstreamCompactedUncompactablePreservesFlag) {
  IncrementalCacheCleanup cleanup_guard;
  xprof::TraceDataResponse frame =
      MakeSingleTrackBudgetTestFrame("tiny_sampled_op", "XLA Ops");
  frame.set_full_timespan_start_ps(0ULL);
  frame.set_full_timespan_end_ps(100'000'000'000ULL);
  // 8999 clustered sub-quantum events plus 1 anchor 100 s later (> 8192 total)
  // pre-compact into < 64 surviving overview events, setting
  // session.overview_pre_compacted = true while leaving the level
  // uncompactable by Timeline MIP compaction.
  xprof::TraceEventSeries& series = *frame.mutable_complete_events(0);
  AppendUniformEvents(series, 8999, /*delta_ps=*/1000ULL,
                      /*duration_ps=*/500ULL);
  AppendUniformEvents(series, 1, /*delta_ps=*/100'000'000'000ULL,
                      /*duration_ps=*/500ULL);
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  // Exercise the bounded unpacked block-cache fallback threshold (<= 200K).
  timeline.set_max_uncompacted_overview_entries_for_test(200000);
  DataProvider data_provider;
  EXPECT_FALSE(LoadSingleFrameWithByteBudget(*compressed,
                                             /*max_overview_bytes=*/1,
                                             data_provider, timeline));
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.window_at_full_resolution());
  EXPECT_LT(timeline.GetEntryCount(), 64u);
  EXPECT_TRUE(HasCachedTraceEventsIncremental());
}

TEST(TracePbEventParserIncrementalTest,
     FinishIncrementalTraceEventsDataProviderCompactedRefetchKeepsFullWindow) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  DataProvider data_provider;

  // Initial load registers known tracks so the subsequent filtered load is
  // classified as a refetch (`last_load_was_refetch() == true`).
  xprof::TraceDataResponse init_frame =
      MakeSingleTrackBudgetTestFrame("init_op", "Stream 0");
  AppendUniformEvents(*init_frame.mutable_complete_events(0), 1,
                      /*delta_ps=*/1'000'000ULL, /*duration_ps=*/5'000'000ULL);
  const absl::StatusOr<std::string> init_compressed =
      CompressTraceDataResponse(init_frame);
  ASSERT_TRUE(init_compressed.ok());
  EXPECT_TRUE(LoadSingleFrameWithByteBudget(
      *init_compressed, Timeline::kDefaultMaxUncompactedOverviewBytes,
      data_provider, timeline));

  // Filtered refetch exceeding DataProvider's per-track cap (262,144 events)
  // sets `data_provider.was_compacted() == true` while `last_load_was_refetch`
  // keeps `window_at_full_resolution() == true`.
  xprof::TraceDataResponse dense_frame =
      MakeSingleTrackBudgetTestFrame("dense_refetch_op", "Stream 0");
  AppendUniformEvents(*dense_frame.mutable_complete_events(0),
                      /*count=*/263000, /*delta_ps=*/10'000ULL,
                      /*duration_ps=*/5'000ULL);
  const absl::StatusOr<std::string> dense_compressed =
      CompressTraceDataResponse(dense_frame);
  ASSERT_TRUE(dense_compressed.ok());

  timeline.SetVisibleRange({0.0, 1000.0}, /*animate=*/false);
  EXPECT_FALSE(LoadSingleFrameWithByteBudget(
      *dense_compressed, Timeline::kDefaultMaxUncompactedOverviewBytes,
      data_provider, timeline, std::make_pair(0.0, 10000.0)));
  EXPECT_TRUE(data_provider.was_compacted());
  EXPECT_TRUE(data_provider.last_load_was_refetch());
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_TRUE(timeline.window_at_full_resolution());
}

namespace {

xprof::TraceDataResponse MakeTwoThreadTraceResponse() {
  xprof::TraceDataResponse response;
  response.set_full_timespan_start_ps(0ULL);
  response.set_full_timespan_end_ps(10'000'000'000ULL);  // 10 ms
  response.add_interned_strings("");
  response.add_interned_strings("op_t10");
  response.add_interned_strings("op_t11");

  xprof::Process* proc = response.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  xprof::Thread* th10 = proc->add_threads();
  th10->set_id(10);
  th10->set_name("Thread 10");
  xprof::Thread* th11 = proc->add_threads();
  th11->set_id(11);
  th11->set_name("Thread 11");

  // Emit 80 events on thread 10 (>= kMinEventsForMipPyramid = 64) spanning
  // [1.0 ms, 1.8 ms) so MIP overview compaction engages realistically.
  xprof::TraceEventSeries* s10 = response.add_complete_events();
  s10->mutable_metadata()->set_process_id(1);
  s10->mutable_metadata()->set_thread_id(10);
  for (int i = 0; i < 80; ++i) {
    s10->add_deltas(i == 0 ? 1'000'000'000ULL : 10'000'000ULL);
    s10->add_durations(5'000'000ULL);
    s10->add_name_refs(1);
    s10->add_event_metadata();
  }

  xprof::TraceEventSeries* s11 = response.add_complete_events();
  s11->mutable_metadata()->set_process_id(1);
  s11->mutable_metadata()->set_thread_id(11);
  s11->add_deltas(2'000'000'000ULL);  // 2 ms
  s11->add_durations(500'000'000ULL);
  s11->add_name_refs(2);
  s11->add_event_metadata();
  return response;
}

void LoadCompactedTwoThreadOverview(DataProvider& data_provider,
                                    Timeline& timeline,
                                    std::string* compressed_out = nullptr) {
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(16);

  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(MakeTwoThreadTraceResponse());
  ASSERT_TRUE(compressed.ok());

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
  while (StepIncrementalTraceEvents(100, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(timeline.is_compacted());
  ASSERT_FALSE(timeline.full_trace_loaded());
  ASSERT_FALSE(timeline.window_at_full_resolution());
  ASSERT_TRUE(HasCachedTraceEventsIncremental());
  if (compressed_out != nullptr) {
    *compressed_out = *compressed;
  }
}

absl::StatusOr<std::string> MakeCompressedLateFilteredResponse() {
  xprof::TraceDataResponse late_response;
  late_response.set_full_timespan_start_ps(0ULL);
  late_response.set_full_timespan_end_ps(10'000'000'000ULL);
  late_response.add_interned_strings("");
  late_response.add_interned_strings("stale_late_op");
  xprof::Process* late_proc = late_response.mutable_metadata()->add_processes();
  late_proc->set_id(1);
  late_proc->set_name("host:0 /device:TPU:0");
  xprof::Thread* late_thread = late_proc->add_threads();
  late_thread->set_id(10);
  late_thread->set_name("Thread 10");
  xprof::TraceEventSeries* late_series = late_response.add_complete_events();
  late_series->mutable_metadata()->set_process_id(1);
  late_series->mutable_metadata()->set_thread_id(10);
  late_series->add_deltas(2'000'000'000ULL);
  late_series->add_durations(500'000'000ULL);
  late_series->add_name_refs(1);
  late_series->add_event_metadata();
  return CompressTraceDataResponse(late_response);
}

}  // namespace

TEST(TracePbEventParserIncrementalTest,
     CancelIncrementalTraceEventsRestoresTimelinePendingRefetchState) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline));
  const TimeRange initial_range = timeline.last_fetch_request_range();

  BeginIncrementalTraceEvents(std::make_pair(1.0, 2.0), data_provider,
                              timeline);
  EXPECT_FALSE(timeline.is_compacted());
  EXPECT_TRUE(timeline.is_incremental_loading());

  CancelIncrementalTraceEvents(data_provider, timeline);

  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_FALSE(timeline.window_at_full_resolution());
  EXPECT_FALSE(timeline.is_incremental_loading());
  EXPECT_EQ(timeline.last_fetch_request_range(), initial_range);
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t10"));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t11"));
}

TEST(TracePbEventParserIncrementalTest,
     CancelIncrementalTraceEventsRestoresStateForUnfilteredNonInitialRefetch) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline));
  ASSERT_TRUE(data_provider.HasKnownTracks());
  ASSERT_NE(timeline.visible_range(), TimeRange::Zero());
  const TimeRange initial_range = timeline.last_fetch_request_range();

  // Start an unfiltered non-initial refetch (`!is_initial_load` with no URL
  // filter range) and cancel it before completion.
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  EXPECT_FALSE(timeline.is_compacted());
  EXPECT_TRUE(timeline.is_incremental_loading());

  CancelIncrementalTraceEvents(data_provider, timeline);

  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_FALSE(timeline.window_at_full_resolution());
  EXPECT_FALSE(timeline.is_incremental_loading());
  EXPECT_EQ(timeline.last_fetch_request_range(), initial_range);
}

TEST(TracePbEventParserIncrementalTest,
     PostCancelIncrementalCallsNoOpAndPreserveCompactedOverviewState) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  std::string compressed;
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline, &compressed));

  BeginIncrementalTraceEvents(std::make_pair(1.0, 2.0), data_provider,
                              timeline);
  CancelIncrementalTraceEvents(data_provider, timeline);

  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  EXPECT_FALSE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.window_at_full_resolution());
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t10"));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t11"));
}

TEST(TracePbEventParserIncrementalTest,
     StepCancelOnOverviewRestorePreservesCompactedOverviewState) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  std::string compressed;
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline, &compressed));

  BeginIncrementalTraceEvents(std::make_pair(1.0, 2.0), data_provider,
                              timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  ASSERT_TRUE(timeline.RestoreSavedFullOverview());

  EXPECT_FALSE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.window_at_full_resolution());
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t10"));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t11"));
}

TEST(TracePbEventParserIncrementalTest,
     RestoreFullTraceOverviewCancelsActiveSessionEvenWithSyncCallback) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  std::string compressed;
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline, &compressed));

  int cancel_events = 0;
  timeline.set_event_callback(
      [&](absl::string_view type, const EventData& /*detail*/) {
        if (type == kCancelFetchData) {
          ++cancel_events;
          CancelIncrementalTraceEvents(data_provider, timeline);
        }
      });
  timeline.PrepareForFilteredRefetch();
  BeginIncrementalTraceEvents(std::make_pair(1.0, 2.0), data_provider,
                              timeline);

  ASSERT_TRUE(RestoreFullTraceOverviewIfAvailable(data_provider, timeline));
  EXPECT_EQ(cancel_events, 1);
  EXPECT_FALSE(data_provider.HasPendingRefetchUpdate());
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  EXPECT_FALSE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.window_at_full_resolution());
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t10"));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t11"));
}

TEST(TracePbEventParserIncrementalTest,
     FailIncrementalTraceEventsPreventsRetryLoopUntilViewportChanges) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  int fetch_count = 0;
  timeline.set_event_callback(
      [&fetch_count](absl::string_view type, const EventData&) {
        if (type == kFetchData) {
          ++fetch_count;
        }
      });
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline));

  timeline.SetVisibleRange({1000.0, 2500.0}, /*animate=*/false);
  timeline.MaybeRequestData();
  ASSERT_EQ(fetch_count, 1);

  BeginIncrementalTraceEvents(std::make_pair(1.0, 2.5), data_provider,
                              timeline);
  FailIncrementalTraceEvents(data_provider, timeline);
  EXPECT_FALSE(timeline.is_incremental_loading());
  EXPECT_TRUE(timeline.is_compacted());

  // Re-checking at the same failed viewport must not re-emit kFetchData.
  timeline.MaybeRequestData();
  EXPECT_EQ(fetch_count, 1);

  // Moving to a different viewport clears the failed-fetch guard and retries.
  timeline.SetVisibleRange({5000.0, 6500.0}, /*animate=*/false);
  timeline.MaybeRequestData();
  EXPECT_EQ(fetch_count, 2);
}

TEST(TracePbEventParserIncrementalTest,
     ResetIncrementalTraceEventsClearsSessionAndPersistentCache) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  std::string compressed;
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline, &compressed));

  BeginIncrementalTraceEvents(std::make_pair(1.0, 2.0), data_provider,
                              timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  ResetIncrementalTraceEvents(data_provider);

  EXPECT_FALSE(HasCachedTraceEventsIncremental());
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed.data()), compressed.size());
  EXPECT_FALSE(StepIncrementalTraceEvents(100, data_provider, timeline));
}

TEST(TracePbEventParserIncrementalTest,
     DirectFilteredIncrementalRefetchSucceedsOnCleanOverview) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline));

  BeginIncrementalTraceEvents(std::make_pair(0.5, 1.8), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(100, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  const std::vector<std::string> names =
      GetEntryNames(timeline.timeline_data());
  EXPECT_FALSE(names.empty());
  EXPECT_THAT(names, Each("op_t10"));
}

TEST(TracePbEventParserIncrementalTest,
     LateNonIncrementalCompressedRefetchIgnoredWithoutClearingCache) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline));
  const absl::StatusOr<std::string> late_compressed =
      MakeCompressedLateFilteredResponse();
  ASSERT_TRUE(late_compressed.ok());

  BeginIncrementalTraceEvents(std::make_pair(1.8, 3.0), data_provider,
                              timeline);
  ASSERT_TRUE(RestoreFullTraceOverviewIfAvailable(data_provider, timeline));
  EXPECT_FALSE(data_provider.HasPendingRefetchUpdate());

  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(late_compressed->data()),
      late_compressed->size(), std::make_pair(1.8, 3.0), data_provider,
      timeline);
  EXPECT_TRUE(HasCachedTraceEventsIncremental());
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              Not(Contains("stale_late_op")));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t10"));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t11"));
}

TEST(TracePbEventParserIncrementalTest,
     LateIncrementalFilteredRefetchIgnoredWithoutClearingCache) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline));
  const absl::StatusOr<std::string> late_compressed =
      MakeCompressedLateFilteredResponse();
  ASSERT_TRUE(late_compressed.ok());

  BeginIncrementalTraceEvents(std::make_pair(1.8, 3.0), data_provider,
                              timeline);
  ASSERT_TRUE(RestoreFullTraceOverviewIfAvailable(data_provider, timeline));
  EXPECT_FALSE(data_provider.HasPendingRefetchUpdate());

  BeginIncrementalTraceEvents(std::make_pair(1.8, 3.0), data_provider,
                              timeline);
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(late_compressed->data()),
      late_compressed->size());
  EXPECT_FALSE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_TRUE(HasCachedTraceEventsIncremental());
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              Not(Contains("stale_late_op")));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t10"));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t11"));
}

TEST(TracePbEventParserIncrementalTest,
     StaleFilteredRefetchDoesNotApplyHeaderOnlyFullTimespanOnFinish) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  ASSERT_NO_FATAL_FAILURE(
      LoadCompactedTwoThreadOverview(data_provider, timeline));
  ASSERT_EQ(timeline.data_time_range(), TimeRange(0.0, 10'000.0));

  // Clear the persistent trace store so the subsequent filtered refetch
  // processes appended compressed network frames directly.
  ResetIncrementalTraceEvents(data_provider);
  ASSERT_FALSE(HasCachedTraceEventsIncremental());

  xprof::TraceDataResponse header_only;
  header_only.set_full_timespan_start_ps(5'000'000'000ULL);
  header_only.set_full_timespan_end_ps(50'000'000'000ULL);
  const absl::StatusOr<std::string> compressed_header =
      CompressTraceDataResponse(header_only);
  ASSERT_TRUE(compressed_header.ok());

  BeginIncrementalTraceEvents(std::make_pair(1.0, 2.0), data_provider,
                              timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed_header->data()),
      compressed_header->size());
  EXPECT_FALSE(StepIncrementalTraceEvents(100, data_provider, timeline,
                                          /*enforce_time_budget=*/false));

  // Restoring the overview latches the stale-refetch guard while the session
  // still holds a pending header-only full_timespan update.
  ASSERT_TRUE(timeline.RestoreSavedFullOverview());
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_EQ(timeline.data_time_range(), TimeRange(0.0, 10'000.0));
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_FALSE(timeline.window_at_full_resolution());
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t10"));
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()), Contains("op_t11"));
}

TEST(TracePbEventParserIncrementalTest,
     FinishAppliesHeaderOnlyFinalFullTimespanUpdate) {
  IncrementalCacheCleanup cleanup_guard;
  auto make_frame0 = [](uint64_t hint_end_ps) {
    xprof::TraceDataResponse frame0;
    frame0.set_full_timespan_start_ps(0ULL);
    frame0.set_full_timespan_end_ps(hint_end_ps);
    frame0.add_interned_strings("");
    frame0.add_interned_strings("op_0");
    auto* proc = frame0.mutable_metadata()->add_processes();
    proc->set_id(1);
    proc->set_name("device:TPU:0");
    auto* thread = proc->add_threads();
    thread->set_id(1);
    thread->set_name("XLA Ops");
    auto* series = frame0.add_complete_events();
    series->mutable_metadata()->set_process_id(1);
    series->mutable_metadata()->set_thread_id(1);
    series->add_name_refs(1);
    series->add_deltas(30'000'000'000ULL);     // 30 ms
    series->add_durations(65'000'000'000ULL);  // 65 ms -> end 95 ms
    series->add_event_metadata();
    return frame0;
  };

  // Long trace (> 3 s): data_time_range tracks the full 12 s hint and updates
  // to exact [30 ms, 10 s] on the header-only final frame, while visible_range
  // stays capped at [0, 3 s] without jumping.
  {
    xprof::TraceDataResponse final_header;
    final_header.set_full_timespan_start_ps(30'000'000'000ULL);
    final_header.set_full_timespan_end_ps(10'000'000'000'000ULL);
    const absl::StatusOr<std::string> compressed0 =
        CompressTraceDataResponse(make_frame0(12'000'000'000'000ULL));
    const absl::StatusOr<std::string> compressed_final =
        CompressTraceDataResponse(final_header);
    ASSERT_TRUE(compressed0.ok());
    ASSERT_TRUE(compressed_final.ok());

    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider data_provider;
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed0->data()), compressed0->size());
    while (StepIncrementalTraceEvents(1000, data_provider, timeline,
                                      /*enforce_time_budget=*/false)) {
    }
    EXPECT_EQ(timeline.data_time_range(), TimeRange(0.0, 12'000'000.0));
    EXPECT_EQ(timeline.visible_range(), TimeRange(0.0, 3'000'000.0));

    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed_final->data()),
        compressed_final->size());
    FinishIncrementalTraceEvents(data_provider, timeline);
    EXPECT_EQ(timeline.data_time_range(), TimeRange(30'000.0, 10'000'000.0));
    EXPECT_EQ(timeline.visible_range(), TimeRange(0.0, 3'000'000.0));
  }

  // Short trace (<= 3 s): header-only final frame updates both data_time_range
  // and visible_range when the difference exceeds the 2% finish tolerance.
  {
    xprof::TraceDataResponse final_header;
    final_header.set_full_timespan_start_ps(30'000'000'000ULL);
    final_header.set_full_timespan_end_ps(2'000'000'000'000ULL);
    const absl::StatusOr<std::string> compressed0 =
        CompressTraceDataResponse(make_frame0(2'500'000'000'000ULL));
    const absl::StatusOr<std::string> compressed_final =
        CompressTraceDataResponse(final_header);
    ASSERT_TRUE(compressed0.ok());
    ASSERT_TRUE(compressed_final.ok());

    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider data_provider;
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed0->data()), compressed0->size());
    while (StepIncrementalTraceEvents(1000, data_provider, timeline,
                                      /*enforce_time_budget=*/false)) {
    }
    EXPECT_EQ(timeline.data_time_range(), TimeRange(0.0, 2'500'000.0));
    EXPECT_EQ(timeline.visible_range(), TimeRange(0.0, 2'500'000.0));

    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed_final->data()),
        compressed_final->size());
    FinishIncrementalTraceEvents(data_provider, timeline);
    EXPECT_EQ(timeline.data_time_range(), TimeRange(30'000.0, 2'000'000.0));
    EXPECT_EQ(timeline.visible_range(), TimeRange(30'000.0, 2'000'000.0));
  }
}

TEST(TracePbEventParserIncrementalTest,
     YieldsAfterSlowFrameActivationAndDefersOverBudgetLateFlush) {
  IncrementalCacheCleanup cleanup_guard;
  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(10);
  bool advance_clock = false;
  SetIncrementalStepTimeBudgetForTest(absl::Milliseconds(8));
  SetIncrementalStepClockForTest([&]() {
    const absl::Time current = fake_now;
    if (advance_clock) {
      fake_now += absl::Milliseconds(10);
    }
    return current;
  });

  auto make_frame = [](absl::string_view name, uint64_t ts_ps, bool with_meta,
                       int name_ref) {
    xprof::TraceDataResponse frame;
    if (with_meta) {
      frame.add_interned_strings("");
      frame.set_full_timespan_start_ps(0ULL);
      frame.set_full_timespan_end_ps(100'000'000'000ULL);
      auto* proc = frame.mutable_metadata()->add_processes();
      proc->set_id(1);
      proc->set_name("device:TPU:0");
      auto* th = proc->add_threads();
      th->set_id(1);
      th->set_name("XLA Ops");
    }
    frame.add_interned_strings(std::string(name));
    auto* s = frame.add_complete_events();
    s->mutable_metadata()->set_process_id(1);
    s->mutable_metadata()->set_thread_id(1);
    s->add_deltas(ts_ps);
    s->add_durations(1'000'000ULL);
    s->add_name_refs(name_ref);
    s->add_event_metadata();
    return frame;
  };

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  // Exercise the bounded unpacked incremental parser path (<= 200K).
  timeline.set_max_uncompacted_overview_entries_for_test(200000);
  DataProvider data_provider;

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(
                  make_frame("op_f1", 1'000'000ULL, true, 1), xchn_payload)
                  .ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(
                  make_frame("op_f2", 2'000'000ULL, false, 2), xchn_payload)
                  .ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(
                  make_frame("op_f3", 3'000'000ULL, false, 3), xchn_payload)
                  .ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(
                  make_frame("op_f4", 4'000'000ULL, false, 4), xchn_payload)
                  .ok());

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());

  // Flush the first 3 frames normally with no clock stall.
  ASSERT_TRUE(StepIncrementalTraceEvents(100, data_provider, timeline));
  ASSERT_TRUE(StepIncrementalTraceEvents(100, data_provider, timeline));
  ASSERT_TRUE(StepIncrementalTraceEvents(100, data_provider, timeline));
  ASSERT_EQ(timeline.timeline_data().total_events(), 3u);

  // Now simulate a slow step (> 8 ms) on Frame 4:
  // Step 1 activates Frame 4 and yields before unmarshaling.
  advance_clock = true;
  EXPECT_TRUE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_EQ(timeline.timeline_data().total_events(), 3u);

  // Step 2 unmarshals Frame 4, clears it, sees the step budget exceeded with
  // frames_flushed >= 3, defers the flush rather than stacking it, and returns
  // true so a dedicated follow-up step flushes Frame 4 in its own frame.
  EXPECT_TRUE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_EQ(timeline.timeline_data().total_events(), 3u);
  EXPECT_TRUE(data_provider.HasPendingRefetchUpdate());

  // Step 3 runs the isolated deferred flush and returns false (no more frames).
  EXPECT_FALSE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_EQ(timeline.timeline_data().total_events(), 4u);
  EXPECT_FALSE(data_provider.HasPendingRefetchUpdate());

  // Final finish completes cleanly with all 4 frames flushed.
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_EQ(timeline.timeline_data().total_events(), 4u);
}

TEST(TracePbEventParserIncrementalTest,
     CachedReplayHonorsStepClockAndUntimedBypass) {
  IncrementalCacheCleanup cleanup_guard;
  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(10);
  bool advance_clock = false;
  SetIncrementalStepTimeBudgetForTest(absl::Milliseconds(8));
  SetIncrementalStepClockForTest([&]() {
    const absl::Time current = fake_now;
    if (advance_clock) {
      fake_now += absl::Milliseconds(10);
    }
    return current;
  });

  // Build 10 cached blocks (> 8 blocks so the `(blocks_decoded & 7) == 0`
  // check fires after 8 blocks) across 40,000 events, forcing compaction so
  // the in-memory cached trace store is populated on FinishIncrementalTrace.
  xprof::TraceDataResponse frame;
  frame.set_full_timespan_start_ps(0ULL);
  frame.set_full_timespan_end_ps(100'000'000'000ULL);
  frame.add_interned_strings("");
  frame.add_interned_strings("cached_op");
  auto* proc = frame.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  auto* th = proc->add_threads();
  th->set_id(1);
  th->set_name("XLA Ops");
  auto* series = frame.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(1);
  constexpr int kEvents = 40000;
  for (int i = 0; i < kEvents; ++i) {
    series->add_deltas(2'000'000ULL);
    series->add_durations(1'000'000ULL);
    series->add_name_refs(1);
    series->add_event_metadata();
  }
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(100);
  DataProvider data_provider;

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
  FinishIncrementalTraceEvents(data_provider, timeline);
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  // Timed cached replay yields after 8 blocks when the fake step clock exceeds
  // the 8 ms step budget.
  advance_clock = true;
  BeginIncrementalTraceEvents(std::make_pair(0.0, 100.0), data_provider,
                              timeline);
  EXPECT_TRUE(StepIncrementalTraceEvents(100000, data_provider, timeline,
                                         /*enforce_time_budget=*/true));
  FinishIncrementalTraceEvents(data_provider, timeline);

  // Untimed cached replay (background tab) drains all 10 blocks in one step.
  BeginIncrementalTraceEvents(std::make_pair(0.0, 100.0), data_provider,
                              timeline);
  EXPECT_FALSE(StepIncrementalTraceEvents(100000, data_provider, timeline,
                                          /*enforce_time_budget=*/false));
  FinishIncrementalTraceEvents(data_provider, timeline);
}

TEST(TracePbEventParserNativeTest,
     NativeCompressedEarlyReturnsVisibleRangeAndBlockCacheExtraMeta) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // 1. Empty and invalid compressed buffers reset incremental loading.
  timeline.set_is_incremental_loading(false);
  ParseAndProcessCompressedTraceEvents(0, 0, std::nullopt, data_provider,
                                       timeline);
  EXPECT_FALSE(timeline.is_incremental_loading());

  timeline.set_is_incremental_loading(true);
  ParseAndProcessCompressedTraceEvents(0, 16, std::nullopt, data_provider,
                                       timeline);
  EXPECT_FALSE(timeline.is_incremental_loading());

  const std::string invalid_zstd = "not zstd";
  timeline.set_is_incremental_loading(true);
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(invalid_zstd.data()), invalid_zstd.size(),
      std::nullopt, data_provider, timeline);
  EXPECT_FALSE(timeline.is_incremental_loading());

  // 2. Valid compressed trace with explicit visible_range_from_url and
  // BufferOwnership::kTakeOwnershipAndFree (malloc'd buffer freed cleanly).
  xprof::TraceDataResponse url_resp =
      MakeSingleOpFrame("op_url", 1'000'000ULL, 500'000ULL, /*with_meta=*/true);
  std::string url_wire;
  ASSERT_TRUE(url_resp.SerializeToString(&url_wire));
  absl::StatusOr<std::string> url_compressed =
      tensorflow::profiler::ZstdCompression::Compress(url_wire);
  ASSERT_TRUE(url_compressed.ok());
  Timeline url_tl(palette);
  DataProvider url_dp;
  void* owned_buf = std::malloc(url_compressed->size());
  ASSERT_NE(owned_buf, nullptr);
  std::memcpy(owned_buf, url_compressed->data(), url_compressed->size());
  ParseAndProcessCompressedTraceEvents(reinterpret_cast<uintptr_t>(owned_buf),
                                       url_compressed->size(),
                                       std::make_pair(0.0, 5.0), url_dp, url_tl,
                                       BufferOwnership::kTakeOwnershipAndFree);
  EXPECT_DOUBLE_EQ(url_tl.last_fetch_request_range().start(), 0.0);
  EXPECT_GT(url_tl.last_fetch_request_range().end(), 0.0);

  // Also test kTakeOwnershipAndFree on an empty/zero-size owned pointer and
  // non-ns_scaled block-cache events + OOB HLO refs + LeafBurstCoalescer gap
  // flush + full-fidelity FinishIncrementalTraceEvents path.
  void* empty_owned = std::malloc(1);
  ASSERT_NE(empty_owned, nullptr);
  ParseAndProcessCompressedTraceEvents(reinterpret_cast<uintptr_t>(empty_owned),
                                       0, std::nullopt, url_dp, url_tl,
                                       BufferOwnership::kTakeOwnershipAndFree);

  // 3. Incremental block cache + zoom replay with flow, group_id (from
  // ev_meta), hlo_op_ref, hlo_module_ref (valid & OOB), non-ns-scaled ps
  // timestamps, and LeafBurstCoalescer gap flush.
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");            // 0
  resp.add_interned_strings("op_meta");     // 1
  resp.add_interned_strings("hlo_op_1");    // 2
  resp.add_interned_strings("hlo_mod(1)");  // 3
  resp.add_interned_strings("Tpu Launch");  // 4
  resp.add_interned_strings("");            // 5 (empty non-zero ref)
  resp.set_full_timespan_start_ps(0ULL);
  resp.set_full_timespan_end_ps(10000000000ULL);
  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Device 0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("Stream 0");
  xprof::TraceEventSeries* s = resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->mutable_metadata()->set_name_ref(1);
  for (int i = 0; i < 600; ++i) {
    // Non-ns-scaled ps deltas/durations on odd events + periodic large gap to
    // hit LeafBurstCoalescer gap flush, cumulative gap flush, group-id flush,
    // and non-ns-scaled OverlapsSubsequent.
    const uint64_t delta = (i % 50 == 25)
                               ? 5'000'000ULL
                               : ((i % 2 == 1) ? 1'000'123ULL : 1'000'000ULL);
    const uint64_t dur = (i % 2 == 1) ? 500'456ULL : 500'000ULL;
    s->add_deltas(delta);
    // Omit duration on the last event to cover durations_size() <
    // deltas_size().
    if (i < 599) {
      s->add_durations(dur);
    }
  }
  // RLE group_id run covering events 0..9 (group_id = 7) and 10..599 (unset),
  // exercising raw_group_id >= 0 with ev_meta and LeafBurstCoalescer group_id
  // change flush.
  s->add_group_id_run_values(7);
  s->add_group_id_run_lengths(5);
  s->add_group_id_run_values(8);
  s->add_group_id_run_lengths(5);
  s->add_event_metadata_indices(0);
  xprof::TraceEventMetadata* m0 = s->add_event_metadata();
  m0->set_group_id(99);
  s->add_event_metadata_indices(10);
  xprof::TraceEventMetadata* m10 = s->add_event_metadata();
  m10->set_group_id(55);
  m10->set_flow_id(12345);
  m10->set_flow_category(4);
  m10->set_serial(99);
  m10->set_hlo_op_ref(2);
  m10->set_hlo_module_ref(3);
  s->add_event_metadata_indices(11);
  xprof::TraceEventMetadata* m11 = s->add_event_metadata();
  m11->set_hlo_op_ref(99);
  m11->set_hlo_module_ref(99);
  s->add_event_metadata_indices(12);
  xprof::TraceEventMetadata* m12 = s->add_event_metadata();
  m12->set_hlo_op_ref(-1);
  m12->set_hlo_module_ref(-2);
  s->add_event_metadata_indices(13);
  xprof::TraceEventMetadata* m13 = s->add_event_metadata();
  m13->set_hlo_op_ref(5);
  m13->set_hlo_module_ref(5);

  std::string serialized;
  ASSERT_TRUE(resp.SerializeToString(&serialized));
  absl::StatusOr<std::string> compressed =
      tensorflow::profiler::ZstdCompression::Compress(serialized);
  ASSERT_TRUE(compressed.ok());

  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(100);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
  while (StepIncrementalTraceEvents(4096, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  // Zoom replay over a wide window (> kMinLocalReplayBinningWindowPs so
  // min_bin_ps > 0) exercises OverlapsSubsequentEvent on non-ns_scaled next
  // events and LeafBurstCoalescer gap flush.
  BeginIncrementalTraceEvents(std::make_pair(0.0, 500.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(4096, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  // Verify LeafBurstCoalescer flushed across the group_id 7 -> 8 transition
  // rather than merging both runs into a single burst.
  EXPECT_THAT(timeline.timeline_data().sparse_entry_group_ids.runs(),
              AllOf(Contains(Field(&GroupIdRuns::Run::group_id, 7)),
                    Contains(Field(&GroupIdRuns::Run::group_id, 8))));

  timeline.set_max_uncompacted_overview_entries_for_test(10000);
  BeginIncrementalTraceEvents(std::make_pair(0.0, 0.05), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(4096, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_TRUE(timeline.window_at_full_resolution());

  // Filtered zoom replay with full_fidelity_mode enabled must keep
  // full_trace_loaded false so subsequent pan/zoom refetches remain enabled.
  timeline.set_full_fidelity_mode(true);
  BeginIncrementalTraceEvents(std::make_pair(0.0, 0.05), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(4096, data_provider, timeline)) {
  }
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_FALSE(timeline.is_compacted());
  timeline.set_full_fidelity_mode(false);
  const FlameChartTimelineData& zoomed = timeline.timeline_data();
  ASSERT_GT(zoomed.total_events(), 13u);
  EXPECT_THAT(
      data_provider.GetFlowCategories(),
      Contains(static_cast<int>(tsl::profiler::ContextType::kTpuLaunch)));
  const absl::flat_hash_map<std::string, std::string> args =
      zoomed.GetEntryArgs(10);
  EXPECT_EQ(args.at("group_id"), "55");
  EXPECT_EQ(args.at("hlo_op"), "hlo_op_1");
  EXPECT_EQ(args.at("hlo_module"), "hlo_mod(1)");
  for (size_t invalid_idx : {11u, 12u, 13u}) {
    EXPECT_EQ(zoomed.sparse_entry_group_ids.Find(invalid_idx), std::nullopt)
        << "idx=" << invalid_idx;
    EXPECT_FALSE(zoomed.sparse_entry_args.contains(invalid_idx))
        << "idx=" << invalid_idx;
    const absl::flat_hash_map<std::string, std::string> invalid_args =
        zoomed.GetEntryArgs(invalid_idx);
    EXPECT_FALSE(invalid_args.contains("hlo_op")) << "idx=" << invalid_idx;
    EXPECT_EQ(invalid_args.at("hlo_module"), kHloModuleDefault)
        << "idx=" << invalid_idx;
  }

  // 4. Full-fidelity FinishIncrementalTraceEvents native test:
  // (a) unfiltered initial load marks full_trace_loaded=true, uncompacted.
  // (b) true filtered refetch (after initial load populates known tracks) keeps
  //     full_trace_loaded=false so pan/zoom refetches remain enabled.
  {
    Timeline ff_tl(palette);
    ff_tl.set_full_fidelity_mode(true);
    DataProvider ff_dp;
    BeginIncrementalTraceEvents(std::nullopt, ff_dp, ff_tl);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(url_compressed->data()),
        url_compressed->size());
    EXPECT_TRUE(FinishIncrementalTraceEvents(ff_dp, ff_tl));
    EXPECT_TRUE(ff_tl.full_trace_loaded());
    EXPECT_FALSE(ff_tl.is_compacted());
    EXPECT_TRUE(ff_tl.window_at_full_resolution());

    ASSERT_TRUE(ff_dp.HasKnownTracks());
    BeginIncrementalTraceEvents(std::make_pair(0.0, 500.0), ff_dp, ff_tl);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(url_compressed->data()),
        url_compressed->size());
    EXPECT_FALSE(FinishIncrementalTraceEvents(ff_dp, ff_tl));
    EXPECT_FALSE(ff_tl.full_trace_loaded());
    EXPECT_FALSE(ff_tl.is_compacted());
  }
}

TEST(TracePbEventParserNativeTest,
     FullFidelitySkipsOverviewFastPathAndRespectsUpstreamCompaction) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();

  // Build a > 8,192-event leaf series that would normally trigger
  // `can_use_overview_fast_path` (ProcessOverviewSampledSeriesSlice).
  constexpr int kNumEvents = 9000;
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");
  resp.add_interned_strings("dense_leaf_op");
  resp.set_full_timespan_start_ps(0ULL);
  resp.set_full_timespan_end_ps(100'000'000'000ULL);
  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Device 0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("Stream 0");
  xprof::TraceEventSeries* s = resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->mutable_metadata()->set_name_ref(1);
  for (int i = 0; i < kNumEvents; ++i) {
    s->add_deltas(100'000ULL);
    s->add_durations(50'000ULL);
  }
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(resp);
  ASSERT_TRUE(compressed.ok());

  // 1. In full_fidelity_mode within budget, `can_use_overview_fast_path` is
  // bypassed so all 9,000 events remain uncompacted.
  {
    Timeline timeline(palette);
    timeline.set_full_fidelity_mode(true);
    timeline.set_max_uncompacted_overview_entries_for_test(20000);
    DataProvider data_provider;
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
    EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider, timeline));
    EXPECT_TRUE(timeline.full_trace_loaded());
    EXPECT_FALSE(timeline.is_compacted());
    EXPECT_EQ(timeline.timeline_data().total_events(),
              static_cast<size_t>(kNumEvents));
  }

  // 2. When upstream overview coalescing occurred (`overview_pre_compacted`),
  // FinishIncrementalTraceEvents must not mask `upstream_compacted` even if
  // `full_fidelity_mode` is enabled with a budget larger than the compacted
  // count; `building_complete_blocks` must remain cached for zoom refetches.
  {
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    timeline.set_full_fidelity_mode(false);
    timeline.set_max_uncompacted_overview_entries_for_test(20000);
    DataProvider data_provider;
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
    while (StepIncrementalTraceEvents(131072, data_provider, timeline,
                                      /*enforce_time_budget=*/false)) {
    }
    ASSERT_LT(timeline.timeline_data().total_events(),
              static_cast<size_t>(kNumEvents));
    timeline.set_full_fidelity_mode(true);
    EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
    EXPECT_FALSE(timeline.full_trace_loaded());
    EXPECT_TRUE(timeline.is_compacted());
    EXPECT_TRUE(HasCachedTraceEventsIncremental());
  }
}

TEST(TracePbEventParserNativeTest,
     BlockCachePackedByteBudgetRejectsUnnecessaryExtraMeta) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();

  // Four ns-scaled events with 1-byte varints (delta=1ns, dur=1ns, name_ref=1,
  // serial_delta=0) and zero extra metadata require exactly 4 * 4 = 16 packed
  // bytes. Negative hlo_op_ref / hlo_module_ref on event 1 must normalize to 0
  // and must not emit extra-meta bytes.
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");
  resp.add_interned_strings("tiny_op");
  resp.set_full_timespan_start_ps(0ULL);
  resp.set_full_timespan_end_ps(1'000'000ULL);
  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Device 0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("Stream 0");
  xprof::TraceEventSeries* s = resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->mutable_metadata()->set_name_ref(1);
  for (int i = 0; i < 4; ++i) {
    s->add_deltas(1'000ULL);
    s->add_durations(1'000ULL);
  }
  s->add_event_metadata_indices(1);
  xprof::TraceEventMetadata* m1 = s->add_event_metadata();
  m1->set_hlo_op_ref(-1);
  m1->set_hlo_module_ref(-2);

  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(resp);
  ASSERT_TRUE(compressed.ok());

  constexpr size_t kExactPackedBytes = 16;

  // Exact budget succeeds only when has_flow, has_hlo_op, and has_hlo_module
  // are all false and zero extra-meta bytes are written.
  {
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    timeline.set_max_uncompacted_overview_entries_for_test(1);
    DataProvider data_provider;
    SetMaxCachedPackedBytesForTest(kExactPackedBytes);
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
    EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
    EXPECT_TRUE(HasCachedTraceEventsIncremental());
  }

  // One byte under budget evicts the block cache, confirming kExactPackedBytes
  // is a tight boundary.
  {
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    timeline.set_max_uncompacted_overview_entries_for_test(1);
    DataProvider data_provider;
    SetMaxCachedPackedBytesForTest(kExactPackedBytes - 1);
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
    EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
    EXPECT_FALSE(HasCachedTraceEventsIncremental());
  }
}

TEST(TracePbEventParserNativeTest,
     ParseAndProcessCompressedPreservesLoadedTimelineOnErrorAndResetsAxisUnit) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(16);
  // Simulate switching from a unitless JSON trace to a compressed proto trace.
  timeline.set_time_axis_unit(TimeAxisUnit::kUnitless);
  DataProvider data_provider;

  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");
  resp.add_interned_strings("loaded_op");
  resp.set_full_timespan_start_ps(0ULL);
  resp.set_full_timespan_end_ps(100'000'000ULL);
  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Device 0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("Stream 0");
  xprof::TraceEventSeries* s = resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->mutable_metadata()->set_name_ref(1);
  for (int i = 0; i < 64; ++i) {
    s->add_deltas(1'000'000ULL);
    s->add_durations(500'000ULL);
  }
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(resp);
  ASSERT_TRUE(compressed.ok());

  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size(),
      std::nullopt, data_provider, timeline);
  EXPECT_EQ(timeline.time_axis_unit(), TimeAxisUnit::kTime);
  ASSERT_TRUE(data_provider.HasKnownTracks());
  ASSERT_FALSE(timeline.is_incremental_loading());
  ASSERT_TRUE(timeline.is_compacted());
  ASSERT_TRUE(timeline.is_showing_full_overview());

  // Zoom in and complete a filtered refetch so the full overview is stashed in
  // `saved_full_overview_`.
  timeline.SetVisibleRange({10.0, 20.0}, /*animate=*/false);
  timeline.MaybeRequestData();
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size(),
      std::make_pair(0.01, 0.02), data_provider, timeline);
  ASSERT_TRUE(timeline.HasSavedFullOverview());
  ASSERT_FALSE(timeline.is_incremental_loading());
  const bool prior_compacted = timeline.is_compacted();
  const bool prior_full_res = timeline.window_at_full_resolution();
  const size_t prior_events = timeline.timeline_data().total_events();
  ASSERT_GT(prior_events, 0u);

  // Subsequent corrupt compressed payload must preserve loaded timeline data,
  // saved full overview, and restored compaction flags.
  const std::string corrupt = "not_valid_zstd";
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(corrupt.data()), corrupt.size(),
      std::make_pair(0.0, 10.0), data_provider, timeline);
  EXPECT_EQ(timeline.timeline_data().total_events(), prior_events);
  EXPECT_TRUE(timeline.HasSavedFullOverview());
  EXPECT_EQ(timeline.is_compacted(), prior_compacted);
  EXPECT_EQ(timeline.window_at_full_resolution(), prior_full_res);
  EXPECT_FALSE(timeline.is_incremental_loading());

  // Subsequent empty (0, 0) call after a completed load must likewise avoid
  // wiping loaded timeline entries and saved full overview.
  ParseAndProcessCompressedTraceEvents(0, 0, std::nullopt, data_provider,
                                       timeline);
  EXPECT_EQ(timeline.timeline_data().total_events(), prior_events);
  EXPECT_TRUE(timeline.HasSavedFullOverview());
  EXPECT_EQ(timeline.is_compacted(), prior_compacted);
  EXPECT_EQ(timeline.window_at_full_resolution(), prior_full_res);
  EXPECT_FALSE(timeline.is_incremental_loading());
}

TEST(TracePbEventParserNativeTest,
     ParseAndProcessCompressedTakeOwnershipFreesOnceOnStaleAndErrorPaths) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(16);
  DataProvider data_provider;

  const auto alloc_owned = [](absl::string_view bytes) -> uintptr_t {
    void* buf = std::malloc(bytes.size());
    EXPECT_NE(buf, nullptr);
    if (buf != nullptr && !bytes.empty()) {
      std::memcpy(buf, bytes.data(), bytes.size());
    }
    return reinterpret_cast<uintptr_t>(buf);
  };

  // Load initial compacted trace so we can trigger a stale filtered refetch.
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");
  resp.add_interned_strings("initial_op");
  resp.set_full_timespan_start_ps(0ULL);
  resp.set_full_timespan_end_ps(100'000'000'000ULL);
  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Device 0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("Stream 0");
  xprof::TraceEventSeries* s = resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->mutable_metadata()->set_name_ref(1);
  for (int i = 0; i < 64; ++i) {
    s->add_deltas(1'000'000'000ULL);
    s->add_durations(500'000'000ULL);
  }
  const absl::StatusOr<std::string> valid_compressed =
      CompressTraceDataResponse(resp);
  ASSERT_TRUE(valid_compressed.ok());
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(valid_compressed->data()),
      valid_compressed->size(), std::nullopt, data_provider, timeline);
  ASSERT_TRUE(timeline.is_showing_full_overview());

  // (a) Stale filtered refetch early-return path frees owned buffer cleanly.
  timeline.SetVisibleRange({1'000.0, 2'000.0}, /*animate=*/false);
  timeline.MaybeRequestData();
  timeline.SetVisibleRange({0.0, 100'000.0}, /*animate=*/false);
  timeline.MaybeRequestData();
  ASSERT_TRUE(timeline.ShouldIgnoreStaleFilteredRefetch());
  const uintptr_t stale_ptr = alloc_owned(*valid_compressed);
  ParseAndProcessCompressedTraceEvents(
      stale_ptr, valid_compressed->size(), std::make_pair(1.0, 2.0),
      data_provider, timeline, BufferOwnership::kTakeOwnershipAndFree);
  EXPECT_FALSE(timeline.is_incremental_loading());

  // (b) Invalid Zstd buffer fails before on_compressed_consumed and frees in
  // finish_empty().
  const std::string invalid_zstd = "invalid zstd payload";
  const uintptr_t bad_zstd_ptr = alloc_owned(invalid_zstd);
  ParseAndProcessCompressedTraceEvents(
      bad_zstd_ptr, invalid_zstd.size(), std::nullopt, data_provider, timeline,
      BufferOwnership::kTakeOwnershipAndFree);
  EXPECT_FALSE(timeline.is_incremental_loading());

  // (c) Valid Zstd wrapping corrupt protobuf wire bytes frees inside
  // on_compressed_consumed and must not double-free in finish_empty().
  const absl::StatusOr<std::string> corrupt_proto_zstd =
      tensorflow::profiler::ZstdCompression::Compress("corrupt protobuf wire");
  ASSERT_TRUE(corrupt_proto_zstd.ok());
  const uintptr_t corrupt_proto_ptr = alloc_owned(*corrupt_proto_zstd);
  ParseAndProcessCompressedTraceEvents(
      corrupt_proto_ptr, corrupt_proto_zstd->size(), std::nullopt,
      data_provider, timeline, BufferOwnership::kTakeOwnershipAndFree);
  EXPECT_FALSE(timeline.is_incremental_loading());
}

TEST(TracePbEventParserNativeTest,
     ParseCompressedSearchResultsForTestEnforcesCapsAndHandlesErrors) {
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");
  resp.add_interned_strings("SearchHitComplete");
  resp.add_interned_strings("SearchHitAsync");
  resp.add_interned_strings("UnusedCounter");
  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Device 0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("Stream 0");
  xprof::TraceEventSeries* complete = resp.add_complete_events();
  complete->mutable_metadata()->set_process_id(1);
  complete->mutable_metadata()->set_thread_id(10);
  complete->mutable_metadata()->set_name_ref(1);
  complete->add_deltas(1'000'000ULL);
  complete->add_durations(500'000ULL);
  xprof::TraceEventSeries* async = resp.add_async_events();
  async->mutable_metadata()->set_process_id(1);
  async->mutable_metadata()->set_name_ref(2);
  async->add_deltas(2'000'000ULL);
  async->add_durations(250'000ULL);
  xprof::TraceEventSeries* counter = resp.add_counter_events();
  counter->mutable_metadata()->set_process_id(1);
  counter->mutable_metadata()->set_name_ref(3);
  counter->add_deltas(1'000'000ULL);
  counter->add_event_metadata()->set_counter_value_double(42.0);

  size_t uncompressed_size = 0;
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(resp, &uncompressed_size);
  ASSERT_TRUE(compressed.ok());
  ASSERT_GT(uncompressed_size, 16u);

  // Valid payload parses metadata, complete, and async events while skipping
  // unused counter_events.
  const ParsedTraceEvents ok_parsed = ParseCompressedSearchResultsForTest(
      *compressed, /*max_decompressed_bytes=*/uncompressed_size);
  EXPECT_THAT(ok_parsed.flame_events,
              AllOf(Contains(Field(&TraceEvent::name, "SearchHitComplete")),
                    Contains(Field(&TraceEvent::name, "SearchHitAsync"))));
  EXPECT_TRUE(ok_parsed.counter_events.empty());

  // Decompressed payload exceeding the explicit byte cap returns empty.
  const ParsedTraceEvents capped = ParseCompressedSearchResultsForTest(
      *compressed, /*max_decompressed_bytes=*/uncompressed_size - 1);
  EXPECT_TRUE(capped.flame_events.empty());

  // Empty input, invalid Zstd, and valid Zstd with corrupt protobuf wire bytes
  // all return empty cleanly.
  EXPECT_TRUE(
      ParseCompressedSearchResultsForTest("", /*max_decompressed_bytes=*/1024)
          .flame_events.empty());
  EXPECT_TRUE(ParseCompressedSearchResultsForTest(
                  "not_zstd", /*max_decompressed_bytes=*/1024)
                  .flame_events.empty());
  const absl::StatusOr<std::string> corrupt_proto_zstd =
      tensorflow::profiler::ZstdCompression::Compress("corrupt protobuf wire");
  ASSERT_TRUE(corrupt_proto_zstd.ok());
  EXPECT_TRUE(ParseCompressedSearchResultsForTest(
                  *corrupt_proto_zstd, /*max_decompressed_bytes=*/1024)
                  .flame_events.empty());
}

TEST(TracePbEventParserIncrementalTest, PackedXchnDelegationSmokeTest) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  DataProvider data_provider;

  xprof::TraceDataResponse frame;
  frame.set_full_timespan_start_ps(0ULL);
  frame.set_full_timespan_end_ps(10'000'000'000ULL);
  frame.add_interned_strings("");
  frame.add_interned_strings("smoke_op");
  xprof::DetailItem* detail = frame.add_details();
  detail->set_name("mpmd_pipeline_view");
  detail->set_value(true);
  xprof::Process* proc = frame.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");
  xprof::TraceEventSeries* s = frame.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->add_deltas(1'000'000ULL);
  s->add_durations(500'000ULL);
  s->add_name_refs(1);

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame, xchn_payload).ok());

  // 1. Direct Finish (without stepping first) exercises PackedXchn Finish
  // details callback and exact timestamp/duration/group/timespan parity.
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());
  EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_TRUE(timeline.full_trace_loaded());
  const FlameChartTimelineData& td = timeline.timeline_data();
  ASSERT_EQ(td.total_events(), 1u);
  EXPECT_EQ(td.GetEntryName(0), "smoke_op");
  EXPECT_THAT(td.EntryStartUs(0), DoubleEq(1.0));
  EXPECT_THAT(td.EntryTotalUs(0), DoubleEq(0.5));
  std::vector<std::string> group_names;
  for (const Group& g : td.groups) group_names.push_back(g.name);
  EXPECT_THAT(group_names, ElementsAre("device:TPU:0", "XLA Ops"));
  EXPECT_EQ(timeline.data_time_range(), TimeRange(0.0, 10000.0));

  // 2. Empty PackedXchn Finish (no frames appended -> 0 cumulative strings)
  // and BeginIncrementalTraceEvents with cached trace store active (skips
  // PackedXchn even when max_uncompacted_overview_entries > 200k).
  Timeline empty_tl(palette);
  DataProvider empty_dp;
  BeginIncrementalTraceEvents(std::nullopt, empty_dp, empty_tl);
  EXPECT_TRUE(FinishIncrementalTraceEvents(empty_dp, empty_tl));
  EXPECT_EQ(empty_tl.timeline_data().total_events(), 0u);

  Timeline cached_tl(palette);
  cached_tl.set_incremental_fetch_enabled(true);
  cached_tl.set_max_uncompacted_overview_entries_for_test(0);
  DataProvider cached_dp;
  BeginIncrementalTraceEvents(std::nullopt, cached_dp, cached_tl);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());
  EXPECT_FALSE(FinishIncrementalTraceEvents(cached_dp, cached_tl));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());
  cached_tl.set_max_uncompacted_overview_entries_for_test(300'000);
  BeginIncrementalTraceEvents(std::nullopt, cached_dp, cached_tl);
  EXPECT_TRUE(FinishIncrementalTraceEvents(cached_dp, cached_tl));
}

TEST(TracePbEventParserIncrementalTest,
     ParseCompressedDuringActivePackedXchnStepResetsSafely) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  DataProvider data_provider;

  xprof::TraceDataResponse frame;
  frame.set_full_timespan_start_ps(0ULL);
  frame.set_full_timespan_end_ps(10'000'000'000ULL);
  frame.add_interned_strings("");
  frame.add_interned_strings("step_op");
  xprof::Process* proc = frame.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");
  xprof::TraceEventSeries* s = frame.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  for (int i = 0; i < 64; ++i) {
    s->add_deltas(1'000'000ULL);
    s->add_durations(500'000ULL);
    s->add_name_refs(1);
  }
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
  ASSERT_TRUE(StepIncrementalTraceEvents(1, data_provider, timeline,
                                         /*enforce_time_budget=*/false));

  // Interleaving a monolithic compressed parse mid-frame must reset the active
  // incremental session before clearing caches/Zstd buffers so subsequent step
  // calls cannot read freed slices.
  ParseAndProcessCompressedTraceEvents(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size(),
      std::nullopt, data_provider, timeline);
  EXPECT_FALSE(StepIncrementalTraceEvents(100, data_provider, timeline,
                                          /*enforce_time_budget=*/false));
  EXPECT_EQ(timeline.timeline_data().total_events(), 64u);
}

TEST(TracePbEventParserIncrementalTest,
     PackedXchnFrameSummariesEnableZoomedRefetchSkipping) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  DataProvider data_provider;

  // Frame 0: [1000, 1050] ms + opening split B [1000, 1050] ms.
  xprof::TraceDataResponse f0;
  f0.set_full_timespan_start_ps(0ULL);
  f0.set_full_timespan_end_ps(3'000'000'000'000ULL);
  f0.add_interned_strings("");
  f0.add_interned_strings("op_f0");
  f0.add_interned_strings("long_split");
  f0.add_interned_strings("op_f1");
  f0.add_interned_strings("op_f2");
  f0.add_interned_strings("op_f3");
  f0.add_interned_strings("async_late");
  f0.add_interned_strings("ctr_late");
  xprof::Process* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");
  xprof::TraceEventSeries* s0 = f0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(1'000'000'000'000ULL);
  s0->add_durations(50'000'000'000ULL);
  s0->add_name_refs(1);
  s0->add_deltas(0ULL);
  s0->add_durations(50'000'000'000ULL | kDurationPhaseBeginBit);
  s0->add_name_refs(2);

  // Frame 1: [1200, 1250] ms + intermediate split B (must be skippable).
  xprof::TraceDataResponse f1;
  xprof::TraceEventSeries* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(1'000'000'000'000ULL);
  s1->add_durations(250'000'000'000ULL | kDurationPhaseBeginBit);
  s1->add_name_refs(2);
  s1->add_deltas(200'000'000'000ULL);
  s1->add_durations(50'000'000'000ULL);
  s1->add_name_refs(3);

  // Frame 2: [1400, 1450] ms + closing split E spanning [1000, 1450] ms (must
  // be kept for [1005, 1045] ms refetch).
  xprof::TraceDataResponse f2;
  xprof::TraceEventSeries* s2 = f2.add_complete_events();
  s2->mutable_metadata()->set_process_id(1);
  s2->mutable_metadata()->set_thread_id(10);
  s2->add_deltas(1'000'000'000'000ULL);
  s2->add_durations(450'000'000'000ULL | kDurationPhaseEndBit);
  s2->add_name_refs(2);
  s2->add_deltas(400'000'000'000ULL);
  s2->add_durations(50'000'000'000ULL);
  s2->add_name_refs(4);

  // Frame 3: [2000, 2050] ms + async + counter (must be skipped despite async
  // and counter events).
  xprof::TraceDataResponse f3;
  xprof::TraceEventSeries* s3 = f3.add_complete_events();
  s3->mutable_metadata()->set_process_id(1);
  s3->mutable_metadata()->set_thread_id(10);
  s3->add_deltas(2'000'000'000'000ULL);
  s3->add_durations(50'000'000'000ULL);
  s3->add_name_refs(5);
  xprof::TraceEventSeries* a3 = f3.add_async_events();
  a3->mutable_metadata()->set_process_id(1);
  a3->mutable_metadata()->set_name_ref(6);
  a3->add_deltas(2'010'000'000'000ULL);
  a3->add_durations(20'000'000'000ULL);
  xprof::TraceEventSeries* ctr3 = f3.add_counter_events();
  ctr3->mutable_metadata()->set_process_id(1);
  ctr3->mutable_metadata()->set_name_ref(7);
  ctr3->add_deltas(2'020'000'000'000ULL);
  ctr3->add_event_metadata()->set_counter_value_double(9.0);

  const absl::StatusOr<std::string> c0 = CompressTraceDataResponse(f0);
  const absl::StatusOr<std::string> c1 = CompressTraceDataResponse(f1);
  const absl::StatusOr<std::string> c2 = CompressTraceDataResponse(f2);
  const absl::StatusOr<std::string> c3 = CompressTraceDataResponse(f3);
  ASSERT_TRUE(c0.ok() && c1.ok() && c2.ok() && c3.ok());

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  for (const std::string& c : {*c0, *c1, *c2, *c3}) {
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(c.data()), c.size());
  }
  EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider, timeline));

  // Zoomed refetch for [1005, 1045] ms: Frame 0 and Frame 2 (closing split E)
  // are needed; Frame 1 (intermediate B) and Frame 3 (async+counter at 2000ms)
  // are skipped!
  BeginIncrementalTraceEvents(std::make_pair(1005.0, 1045.0), data_provider,
                              timeline);
  EXPECT_TRUE(ShouldEnqueueCompressedFrameIncremental());  // Frame 0
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0->data()), c0->size());
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());  // Frame 1 skipped
  EXPECT_TRUE(ShouldEnqueueCompressedFrameIncremental());   // Frame 2 kept
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c2->data()), c2->size());
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());  // Frame 3 skipped
  EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));

  const FlameChartTimelineData& td = timeline.timeline_data();
  std::vector<std::string> names;
  for (size_t i = 0; i < td.total_events(); ++i) {
    names.push_back(std::string(td.GetEntryName(i)));
  }
  EXPECT_THAT(names, Contains("op_f0"));
  EXPECT_THAT(names, Contains("long_split"));
}

TEST(TracePbEventParserIncrementalTest,
     PackedXchnStringsOnlyFrameSkipsEmptyCommittedPoolCache) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  DataProvider data_provider;

  // Strings-only frame with zero processes/events/counters commits an empty
  // `interned_string_pool`, exercising `copy_count == 0` when
  // `res.cumulative_interned_strings_count > 0`.
  xprof::TraceDataResponse frame;
  frame.add_interned_strings("");
  frame.add_interned_strings("unused_str");
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
  EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_TRUE(timeline.timeline_data().interned_string_pool.empty());
  EXPECT_EQ(timeline.timeline_data().total_events(), 0u);
}

TEST(TracePbEventParserIncrementalTest,
     UnpackedResetClearsStaleOpenAsyncEvents) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  // Bounded unpacked path (<= 200K entries) uses `unpacked_open_async_events`.
  timeline.set_max_uncompacted_overview_entries_for_test(200'000);
  DataProvider data_provider;

  xprof::TraceDataResponse begin_frame;
  begin_frame.add_interned_strings("");
  begin_frame.add_interned_strings("stale_async");
  xprof::Process* p1 = begin_frame.mutable_metadata()->add_processes();
  p1->set_id(1);
  p1->set_name("device:TPU:0");
  xprof::TraceEventSeries* ab = begin_frame.add_async_events();
  ab->mutable_metadata()->set_process_id(1);
  ab->mutable_metadata()->set_name_ref(1);
  ab->add_deltas(1'000'000ULL);
  ab->add_durations(0ULL);
  ab->add_event_metadata()->set_flow_id(42);

  xprof::TraceDataResponse end_frame;
  end_frame.add_interned_strings("");
  end_frame.add_interned_strings("stale_async");
  xprof::Process* p2 = end_frame.mutable_metadata()->add_processes();
  p2->set_id(1);
  p2->set_name("device:TPU:0");
  xprof::TraceEventSeries* ae = end_frame.add_async_events();
  ae->mutable_metadata()->set_process_id(1);
  ae->mutable_metadata()->set_name_ref(1);
  ae->add_deltas(2'000'000ULL);
  ae->add_durations(0ULL);
  ae->add_event_metadata()->set_flow_id(42);

  const absl::StatusOr<std::string> c_begin =
      CompressTraceDataResponse(begin_frame);
  const absl::StatusOr<std::string> c_end =
      CompressTraceDataResponse(end_frame);
  ASSERT_TRUE(c_begin.ok() && c_end.ok());

  // Session 1: ingest unpaired async Begin, then cancel (calling Reset()).
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c_begin->data()), c_begin->size());
  while (StepIncrementalTraceEvents(100, data_provider, timeline,
                                    /*enforce_time_budget=*/false)) {
  }
  CancelIncrementalTraceEvents(data_provider, timeline);

  // Session 2: ingest only async End with the same (pid, name, flow_id) — must
  // NOT pair with the cancelled session's stale Begin.
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c_end->data()), c_end->size());
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_EQ(timeline.timeline_data().total_events(), 0u);
}

TEST(TracePbEventParserIncrementalTest,
     PackedXchnCrossFrameCounterSegmentsSurviveZoomedRefetch) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  DataProvider data_provider;

  // Frame 0: counter "HBM" sample at 1000 ms.
  xprof::TraceDataResponse f0;
  f0.set_full_timespan_start_ps(1'000'000'000'000ULL);
  f0.set_full_timespan_end_ps(2'100'000'000'000ULL);
  f0.add_interned_strings("");
  f0.add_interned_strings("HBM");
  f0.add_interned_strings("op_mid");
  f0.add_interned_strings("op_late");
  f0.add_interned_strings("async_op");
  xprof::Process* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");
  xprof::TraceEventSeries* c0 = f0.add_counter_events();
  c0->mutable_metadata()->set_process_id(1);
  c0->mutable_metadata()->set_name_ref(1);
  c0->add_deltas(1'000'000'000'000ULL);
  c0->add_event_metadata()->set_counter_value_double(10.0);

  // Frame 1: complete event at [1200, 1220] ms, no counter events.
  xprof::TraceDataResponse f1;
  xprof::TraceEventSeries* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(1'200'000'000'000ULL);
  s1->add_durations(20'000'000'000ULL);
  s1->add_name_refs(2);

  // Frame 2: counter "HBM" continues at 1400 ms, and an async span at
  // [1400, 1410] ms.
  xprof::TraceDataResponse f2;
  xprof::TraceEventSeries* c2 = f2.add_counter_events();
  c2->mutable_metadata()->set_process_id(1);
  c2->mutable_metadata()->set_name_ref(1);
  c2->add_deltas(1'400'000'000'000ULL);
  c2->add_event_metadata()->set_counter_value_double(25.0);
  xprof::TraceEventSeries* a2 = f2.add_async_events();
  a2->mutable_metadata()->set_process_id(1);
  a2->mutable_metadata()->set_name_ref(4);
  a2->add_deltas(1'400'000'000'000ULL);
  a2->add_durations(10'000'000'000ULL);

  // Frame 3: late complete event at [2000, 2050] ms.
  xprof::TraceDataResponse f3;
  xprof::TraceEventSeries* s3 = f3.add_complete_events();
  s3->mutable_metadata()->set_process_id(1);
  s3->mutable_metadata()->set_thread_id(10);
  s3->add_deltas(2'000'000'000'000ULL);
  s3->add_durations(50'000'000'000ULL);
  s3->add_name_refs(3);

  const absl::StatusOr<std::string> c0_z = CompressTraceDataResponse(f0);
  const absl::StatusOr<std::string> c1_z = CompressTraceDataResponse(f1);
  const absl::StatusOr<std::string> c2_z = CompressTraceDataResponse(f2);
  const absl::StatusOr<std::string> c3_z = CompressTraceDataResponse(f3);
  ASSERT_TRUE(c0_z.ok() && c1_z.ok() && c2_z.ok() && c3_z.ok());

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  for (const std::string& c : {*c0_z, *c1_z, *c2_z, *c3_z}) {
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(c.data()), c.size());
  }
  EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider, timeline));
  ASSERT_THAT(GetEntryNames(timeline.timeline_data()), Contains("async_op"));

  // Zoomed refetch strictly between the two "HBM" samples ([1150, 1250] ms):
  // Frame 0 and Frame 2 are both kept as the frames of the [1000, 1400) ms
  // step segment, while Frame 3 at 2000 ms is skipped.
  BeginIncrementalTraceEvents(std::make_pair(1150.0, 1250.0), data_provider,
                              timeline);
  EXPECT_TRUE(ShouldEnqueueCompressedFrameIncremental());  // Frame 0 kept
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c0_z->data()), c0_z->size());
  EXPECT_TRUE(ShouldEnqueueCompressedFrameIncremental());  // Frame 1 kept
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c1_z->data()), c1_z->size());
  EXPECT_TRUE(ShouldEnqueueCompressedFrameIncremental());  // Frame 2 kept
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c2_z->data()), c2_z->size());
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());  // Frame 3 skipped
  FinishIncrementalTraceEvents(data_provider, timeline);

  // The window gets the value that "HBM" holds when it begins, that of the
  // sample at 1000 ms, as a sample at the start of the window. The sample at
  // 1400 ms is after the window, so it is dropped.
  EXPECT_THAT(GetCounterData(timeline, "HBM"),
              AllOf(Field("timestamps", &CounterData::timestamps,
                          ElementsAre(1'150'000.0)),
                    Field("values", &CounterData::values, ElementsAre(10.0))));
  // The async span of Frame 2 is all after the window, where no other data is
  // loaded, so it is dropped although its frame is kept.
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              Not(Contains("async_op")));
  EXPECT_LE(timeline.fetched_data_time_range().end(), 1'250'000.0);

  // Zoomed refetch for [2000, 2050] ms: skips Frames 0, 1 and 2 (proving
  // counter frames are NOT marked `always_process`). Frame 2 has the last
  // "HBM" sample, whose value is held until the end of the trace, and the
  // window gets that value without its frame.
  BeginIncrementalTraceEvents(std::make_pair(2000.0, 2050.0), data_provider,
                              timeline);
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());  // Frame 0 skipped
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());  // Frame 1 skipped
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());  // Frame 2 skipped
  EXPECT_TRUE(ShouldEnqueueCompressedFrameIncremental());   // Frame 3 kept
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(c3_z->data()), c3_z->size());
  FinishIncrementalTraceEvents(data_provider, timeline);

  // The window has the value that "HBM" holds when it begins, as a sample at
  // the start of the window.
  EXPECT_THAT(GetCounterData(timeline, "HBM"),
              AllOf(Field("timestamps", &CounterData::timestamps,
                          ElementsAre(2'000'000.0)),
                    Field("values", &CounterData::values, ElementsAre(25.0))));
  // No event of the skipped frames is loaded: the loaded data starts with the
  // window.
  EXPECT_THAT(GetEntryNames(timeline.timeline_data()),
              Not(Contains("async_op")));
  EXPECT_GE(timeline.fetched_data_time_range().start(), 2'000'000.0);
}

TEST(TracePbEventParserIncrementalTest, CachedBlockMasksBit63FromDurations) {
  IncrementalCacheCleanup cleanup_guard;
  xprof::TraceDataResponse frame =
      MakeSingleTrackBudgetTestFrame("bit63_op", "Stream 0");
  constexpr uint64_t kBit63 = 1ULL << 63;
  AppendUniformEvents(*frame.mutable_complete_events(0), /*count=*/1,
                      /*delta_ps=*/1'000'000'000ULL,
                      /*duration_ps=*/kBit63 | 5'000'000'000ULL);
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  // Use the bounded unpacked fallback cap so the unfiltered load stays off
  // PackedXchnIngestor and builds the local block cache.
  timeline.set_max_uncompacted_overview_entries_for_test(
      Timeline::kMaxUncompactedOverviewStashEntries);
  DataProvider data_provider;

  // Initial load exceeds byte budget -> stages into the incremental block
  // cache.
  EXPECT_FALSE(LoadSingleFrameWithByteBudget(
      *compressed, /*max_overview_bytes=*/1, data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  // Cached refetch over [0.5, 10.0] ms decodes the masked 5 ms duration.
  BeginIncrementalTraceEvents(std::make_pair(0.5, 10.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  const FlameChartTimelineData& td = timeline.timeline_data();
  ASSERT_EQ(td.total_events(), 1u);
  EXPECT_EQ(td.GetEntryName(0), "bit63_op");
  EXPECT_DOUBLE_EQ(td.EntryStartUs(0), 1000.0);
  EXPECT_DOUBLE_EQ(td.EntryTotalUs(0), 5000.0);

  // Refetch past [0.5, 10.0] ms confirms block.max_end_ps was not inflated by
  // bit 63 (2^63 ps).
  BeginIncrementalTraceEvents(std::make_pair(20.0, 30.0), data_provider,
                              timeline);
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());
  while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_EQ(timeline.timeline_data().total_events(), 0u);
}

TEST(TracePbEventParserIncrementalTest,
     CachedBlockMasksBit63FromNsScaledDurations) {
  IncrementalCacheCleanup cleanup_guard;
  xprof::TraceDataResponse frame =
      MakeSingleTrackBudgetTestFrame("bit63_ns_op", "Stream 0");
  constexpr uint64_t kBit63 = 1ULL << 63;
  // (2^63 + 5'000'000'192) % 1000 == 0, so unmasked ns_scaled remains true
  // and (packed_dur << 4) preserves bit 63.
  AppendUniformEvents(*frame.mutable_complete_events(0), /*count=*/1,
                      /*delta_ps=*/1'000'000'000ULL,
                      /*duration_ps=*/kBit63 | 5'000'000'192ULL);
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  // Use the bounded unpacked fallback cap so the unfiltered load stays off
  // PackedXchnIngestor and builds the local block cache.
  timeline.set_max_uncompacted_overview_entries_for_test(
      Timeline::kMaxUncompactedOverviewStashEntries);
  DataProvider data_provider;

  EXPECT_FALSE(LoadSingleFrameWithByteBudget(
      *compressed, /*max_overview_bytes=*/1, data_provider, timeline));
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  BeginIncrementalTraceEvents(std::make_pair(0.5, 10.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  const FlameChartTimelineData& td = timeline.timeline_data();
  ASSERT_EQ(td.total_events(), 1u);
  EXPECT_EQ(td.GetEntryName(0), "bit63_ns_op");
  EXPECT_DOUBLE_EQ(td.EntryStartUs(0), 1000.0);
  EXPECT_DOUBLE_EQ(td.EntryTotalUs(0), 5000.000192);

  BeginIncrementalTraceEvents(std::make_pair(20.0, 30.0), data_provider,
                              timeline);
  EXPECT_FALSE(ShouldEnqueueCompressedFrameIncremental());
  while (StepIncrementalTraceEvents(5000, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  EXPECT_EQ(timeline.timeline_data().total_events(), 0u);
}


TEST(TracePbEventParserIncrementalTest,
     CachedRefetchNegativeDeltaBehindCancelPreservesOverlap) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  // Wide 1000 ms timespan so refetching [0, 800] ms enables sub-pixel binning
  // (`min_bin_ps > 500_000` ps = 0.5 us) where `parent` (dur 0.2 us) checks
  // `OverlapsSubsequentEvent`.
  xprof::TraceDataResponse frame;
  frame.add_interned_strings("");
  frame.add_interned_strings("leaf");
  frame.add_interned_strings("parent");
  frame.add_interned_strings("cancelled");
  frame.add_interned_strings("child");
  frame.set_full_timespan_start_ps(0ULL);
  frame.set_full_timespan_end_ps(1'000'000'000'000ULL);
  xprof::Process* proc = frame.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  xprof::TraceEventSeries* series = frame.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);
  // Seed enough leaves so initial load caches blocks and refetches with binning
  // enabled, placing `parent` [10.000 ms, +200 ns], a negative-delta cancel
  // (-50 ns -> 9.99995 ms), and an overlapping `child` [10.00005 ms, +50 ns]
  // inside the same bin as neighboring leaves.
  uint64_t prev_ts = 0;
  auto add_ev = [&](uint64_t ts_ps, uint64_t dur_ps, uint32_t name_ref) {
    series->add_deltas(ts_ps - prev_ts);
    series->add_durations(dur_ps);
    series->add_name_refs(name_ref);
    series->add_event_metadata();
    prev_ts = ts_ps;
  };
  for (uint64_t ts = 1'000'000ULL; ts < 10'000'000'000ULL; ts += 2'000'000ULL) {
    add_ev(ts, 100'000ULL, 1);
  }
  // Leading leaf in the 10 ms bin, then `parent`, negative-delta cancel, and
  // overlapping `child`.
  add_ev(10'000'000'000ULL, 50'000ULL, 1);
  add_ev(10'000'100'000ULL, 200'000ULL, 2);  // parent [10000.1, 10000.3] us
  // Cancel with negative two's-complement delta (-50_000 ps -> 10000.05 us).
  series->add_deltas(static_cast<uint64_t>(int64_t{-50'000}));
  series->add_durations(300'000ULL | kDurationPhaseBeginBit |
                        kDurationPhaseEndBit);
  series->add_name_refs(3);
  series->add_event_metadata();
  // Child at 10000.15 us (+100_000 ps from cancel at 10000.05 us), overlapping
  // `parent` [10000.1, 10000.3] us.
  series->add_deltas(100'000ULL);
  series->add_durations(50'000ULL);
  series->add_name_refs(4);
  series->add_event_metadata();
  prev_ts = 10'000'150'000ULL;
  add_ev(10'000'350'000ULL, 50'000ULL, 1);

  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok()) << compressed.status();

  timeline.set_max_uncompacted_overview_entries_for_test(512);
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
  while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);
  ASSERT_TRUE(HasCachedTraceEventsIncremental());

  BeginIncrementalTraceEvents(std::make_pair(0.0, 800.0), data_provider,
                              timeline);
  while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
  }
  FinishIncrementalTraceEvents(data_provider, timeline);

  const FlameChartTimelineData& data = timeline.timeline_data();
  bool found_parent = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (data.GetEntryName(i) == "parent") {
      found_parent = true;
      EXPECT_NEAR(data.EntryTotalUs(i), 0.2, 1e-6);
    }
  }
  EXPECT_TRUE(found_parent);
}

TEST(TracePbEventParserIncrementalTest,
     PartialIncrementalLoadKeepsFullTraceLoadedFalseAndDisablesCache) {
  IncrementalCacheCleanup cleanup_guard;
  auto make_frame = []() {
    xprof::TraceDataResponse frame;
    frame.add_interned_strings("");
    frame.add_interned_strings("op");
    frame.set_full_timespan_start_ps(0);
    frame.set_full_timespan_end_ps(1'000'000'000'000ULL);  // 1000 ms
    xprof::Process* proc = frame.mutable_metadata()->add_processes();
    proc->set_id(1);
    proc->set_name("Host");
    xprof::Thread* thread = proc->add_threads();
    thread->set_id(1);
    thread->set_name("Thread 1");
    xprof::TraceEventSeries* series = frame.add_complete_events();
    series->mutable_metadata()->set_process_id(1);
    series->mutable_metadata()->set_thread_id(1);
    series->add_deltas(100'000'000'000ULL);  // 100 ms
    series->add_durations(50'000'000'000ULL);
    series->add_name_refs(1);
    series->add_event_metadata();
    return CompressTraceDataResponse(frame);
  };
  const absl::StatusOr<std::string> compressed = make_frame();
  ASSERT_TRUE(compressed.ok()) << compressed.status();

  // 1. Packed XCHN path (default overview budget > 200k) with a window range.
  {
    ColorPalette palette = ColorPalette::Default();
    DataProvider data_provider;
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    BeginIncrementalTraceEvents(std::make_pair(100.0, 200.0), data_provider,
                                timeline, IncrementalLoadScope::kPartial);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
    while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
    }
    EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
    EXPECT_FALSE(timeline.full_trace_loaded());
    EXPECT_FALSE(timeline.window_at_full_resolution());
    EXPECT_FALSE(HasCachedTraceEventsIncremental());
    EXPECT_DOUBLE_EQ(timeline.last_fetch_request_range().start(), 100'000.0);
    EXPECT_DOUBLE_EQ(timeline.last_fetch_request_range().end(), 200'000.0);
  }

  // 2. Non-packed path (small overview budget) without a window range.
  {
    ColorPalette palette = ColorPalette::Default();
    DataProvider data_provider;
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    timeline.set_max_uncompacted_overview_entries_for_test(512);
    BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline,
                                IncrementalLoadScope::kPartial);
    AppendCompressedTraceEventsIncremental(
        reinterpret_cast<uintptr_t>(compressed->data()), compressed->size());
    while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
    }
    EXPECT_FALSE(FinishIncrementalTraceEvents(data_provider, timeline));
    EXPECT_FALSE(timeline.full_trace_loaded());
    EXPECT_FALSE(timeline.window_at_full_resolution());
    EXPECT_FALSE(HasCachedTraceEventsIncremental());
  }
}
}  // namespace traceviewer
