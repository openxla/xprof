#include "xprof/convert/streaming_trace_viewer_processor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "file/base/path.h"
#include "file/util/temp_path.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "nlohmann/json.hpp"
#include "google/protobuf/arena.h"
#include "google/protobuf/util/message_differencer.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/lib/io/iterator.h"
#include "xla/tsl/lib/io/table.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/file_statistics.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/status.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/trace_view_options.h"
#include "xprof/convert/trace_viewer/lite_trace_events.h"

#include "xprof/convert/unified_session_snapshot.h"
#include "xprof/convert/xplane_to_trace_container.h"
#include "xprof/convert/xprof_thread_pool_executor.h"

namespace xprof {
using ::tensorflow::profiler::GetTraceViewOption;
using ::tensorflow::profiler::SessionSnapshot;
using ::tensorflow::profiler::ToolOptions;
using ::tensorflow::profiler::TraceViewOption;
using ::tensorflow::profiler::XEvent;
using ::tensorflow::profiler::XEventMetadata;
using ::tensorflow::profiler::XLine;
using ::tensorflow::profiler::XPlane;
using ::tensorflow::profiler::XSpace;
using ::tensorflow::profiler::XStat;
using ::tensorflow::profiler::XStatMetadata;
using ::testing::DoubleEq;
using ::testing::HasSubstr;
using ::testing::Optional;
using ::testing::status::StatusIs;
using ::tsl::profiler::kHostThreadsPlaneName;

// Helper function to create a simple XSpace for testing
XSpace CreateTestXSpace(int num_events) {
  XSpace space;
  XPlane* plane = space.add_planes();
  plane->set_name(kHostThreadsPlaneName);

  // Setup Event Metadata
  int64_t event1_id =
      static_cast<int64_t>(tsl::profiler::HostEventType::kTraceContext);
  XEventMetadata& event1_metadata =
      (*plane->mutable_event_metadata())[event1_id];
  event1_metadata.set_id(event1_id);
  event1_metadata.set_name(
      GetHostEventTypeStr(tsl::profiler::HostEventType::kTraceContext));

  int64_t event2_id =
      static_cast<int64_t>(tsl::profiler::HostEventType::kSessionRun);
  XEventMetadata& event2_metadata =
      (*plane->mutable_event_metadata())[event2_id];
  event2_metadata.set_id(event2_id);
  event2_metadata.set_name(
      GetHostEventTypeStr(tsl::profiler::HostEventType::kSessionRun));

  // Setup Stat Metadata
  const int64_t kGroupIdType =
      static_cast<int64_t>(tsl::profiler::StatType::kGroupId);
  XStatMetadata& group_id_metadata =
      (*plane->mutable_stat_metadata())[kGroupIdType];
  group_id_metadata.set_id(kGroupIdType);
  group_id_metadata.set_name(GetStatTypeStr(tsl::profiler::StatType::kGroupId));

  XLine* line = plane->add_lines();
  line->set_id(1);
  line->set_name("Test Line");

  if (num_events > 0) {
    XEvent* event = line->add_events();
    event->set_metadata_id(event1_id);
    event->set_offset_ps(1000000000);
    event->set_duration_ps(100000000);
    XStat* stat = event->add_stats();
    stat->set_metadata_id(kGroupIdType);
    stat->set_int64_value(123);
  }
  if (num_events > 1) {
    XEvent* event2 = line->add_events();
    event2->set_metadata_id(event2_id);
    event2->set_offset_ps(1200000000);
    event2->set_duration_ps(50000000);
    XStat* stat2 = event2->add_stats();
    stat2->set_metadata_id(kGroupIdType);
    stat2->set_int64_value(456);
  }
  return space;
}

XSpace CreateSingleEventXSpace() {
  XSpace space;
  XPlane* plane = space.add_planes();
  plane->set_name(kHostThreadsPlaneName);

  int64_t event2_id =
      static_cast<int64_t>(tsl::profiler::HostEventType::kSessionRun);
  XEventMetadata& event2_metadata =
      (*plane->mutable_event_metadata())[event2_id];
  event2_metadata.set_id(event2_id);
  event2_metadata.set_name(
      GetHostEventTypeStr(tsl::profiler::HostEventType::kSessionRun));

  XLine* line = plane->add_lines();
  line->set_id(1);
  line->set_name("Test Line");

  XEvent* event2 = line->add_events();
  event2->set_metadata_id(event2_id);
  event2->set_offset_ps(1200000000);
  event2->set_duration_ps(50000000);

  return space;
}

class StreamingTraceViewerProcessorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Create a temporary directory for test files.
    temp_path_ = std::make_unique<TempPath>(TempPath::Local);
    session_dir_ = file::JoinPath(temp_path_->path(), "session");
    TF_CHECK_OK(tsl::Env::Default()->CreateDir(session_dir_));
  }

  // Helper to create a SessionSnapshot by writing XSpaces to temp files
  absl::StatusOr<SessionSnapshot> CreateSnapshot(
      const absl::flat_hash_map<std::string, XSpace>& host_xspaces) {
    std::vector<std::string> xspace_paths;
    for (const auto& pair : host_xspaces) {
      const std::string& host_name = pair.first;
      const XSpace& xspace = pair.second;
      std::string xspace_path =
          file::JoinPath(session_dir_, host_name + ".xspace");
      TF_RETURN_IF_ERROR(
          xprof::WriteBinaryProto(xspace_path, xspace));
      xspace_paths.push_back(xspace_path);
    }
    std::sort(xspace_paths.begin(), xspace_paths.end());
    return SessionSnapshot::Create(std::move(xspace_paths),
                                   /*xspaces=*/std::nullopt);
  }

  absl::StatusOr<nlohmann::json> RunSingleHostReduce(
      const XSpace& space, const ToolOptions& tool_options) {
    absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
    absl::StatusOr<SessionSnapshot> snapshot = CreateSnapshot(host_xspaces);
    if (!snapshot.ok()) return snapshot.status();
    StreamingTraceViewerProcessor processor(tool_options);
    absl::StatusOr<std::string> map_output =
        processor.Map(*snapshot, "host1", space);
    if (!map_output.ok()) return map_output.status();
    TF_RETURN_IF_ERROR(processor.Reduce(*snapshot, {*map_output}));
    const std::string& json_output = processor.GetData();
    if (json_output.empty()) {
      return absl::InternalError("Reduce produced empty JSON output");
    }
    return nlohmann::json::parse(json_output);
  }

  std::string session_dir_;
  std::unique_ptr<TempPath> temp_path_;
};

namespace {

TEST_F(StreamingTraceViewerProcessorTest, GetTraceViewOptionValid) {
  ToolOptions options;
  options["start_time_ms"] = "100.5";
  options["end_time_ms"] = "200.0";
  options["resolution"] = "1000";
  options["event_name"] = "test_event";
  options["search_prefix"] = "prefix";
  options["duration_ms"] = "10.0";
  options["unique_id"] = "12345";
  options["search_metadata"] = false;

  TF_ASSERT_OK_AND_ASSIGN(TraceViewOption trace_option,
                          GetTraceViewOption(options));

  EXPECT_DOUBLE_EQ(trace_option.start_time_ms, 100.5);
  EXPECT_THAT(trace_option.end_time_ms, Optional(DoubleEq(200.0)));
  EXPECT_EQ(trace_option.resolution, 1000);
  EXPECT_EQ(trace_option.event_name, "test_event");
  EXPECT_EQ(trace_option.search_prefix, "prefix");
  EXPECT_DOUBLE_EQ(trace_option.duration_ms, 10.0);
  EXPECT_EQ(trace_option.unique_id, 12345);
  EXPECT_FALSE(trace_option.search_metadata);
}

TEST_F(StreamingTraceViewerProcessorTest,
       GetTraceViewOptionSearchMetadataTrue) {
  ToolOptions options;
  options["search_metadata"] = true;

  TF_ASSERT_OK_AND_ASSIGN(TraceViewOption trace_option,
                          GetTraceViewOption(options));

  EXPECT_TRUE(trace_option.search_metadata);
}

TEST_F(StreamingTraceViewerProcessorTest, GetTraceViewOptionSearchMetadata) {
  ToolOptions options;
  options["search_prefix"] = "prefix";
  options["search_metadata"] = true;

  TF_ASSERT_OK_AND_ASSIGN(TraceViewOption trace_option,
                          GetTraceViewOption(options));

  EXPECT_EQ(trace_option.search_prefix, "prefix");
  EXPECT_TRUE(trace_option.search_metadata);
}

TEST_F(StreamingTraceViewerProcessorTest, GetTraceViewOptionDefaults) {
  ToolOptions options;
  TF_ASSERT_OK_AND_ASSIGN(TraceViewOption trace_option,
                          GetTraceViewOption(options));

  EXPECT_DOUBLE_EQ(trace_option.start_time_ms, 0.0);
  EXPECT_EQ(trace_option.end_time_ms, std::nullopt);
  EXPECT_EQ(trace_option.resolution, 0);
  EXPECT_EQ(trace_option.event_name, "");
  EXPECT_EQ(trace_option.search_prefix, "");
  EXPECT_DOUBLE_EQ(trace_option.duration_ms, 0.0);
  EXPECT_EQ(trace_option.unique_id, 0);
  EXPECT_FALSE(trace_option.search_metadata);
}

TEST_F(StreamingTraceViewerProcessorTest, GetTraceViewOptionFloatFormatted) {
  ToolOptions options;
  options["start_time_ms"] = "100.5";
  options["end_time_ms"] = "200.0";
  options["resolution"] = "1000.000000";
  options["event_name"] = "test_event";
  options["search_prefix"] = "prefix";
  options["duration_ms"] = "10.0";
  options["unique_id"] = "12345.000000";

  TF_ASSERT_OK_AND_ASSIGN(TraceViewOption trace_option,
                          GetTraceViewOption(options));

  EXPECT_DOUBLE_EQ(trace_option.start_time_ms, 100.5);
  EXPECT_THAT(trace_option.end_time_ms, Optional(DoubleEq(200.0)));
  EXPECT_EQ(trace_option.resolution, 1000);
  EXPECT_EQ(trace_option.event_name, "test_event");
  EXPECT_EQ(trace_option.search_prefix, "prefix");
  EXPECT_DOUBLE_EQ(trace_option.duration_ms, 10.0);
  EXPECT_EQ(trace_option.unique_id, 12345);
}

TEST_F(StreamingTraceViewerProcessorTest, GetTraceViewOptionInvalidNumber) {
  ToolOptions options;
  options["resolution"] = "not_a_number";
  EXPECT_THAT(GetTraceViewOption(options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("resolution must be a number")));
}

TEST_F(StreamingTraceViewerProcessorTest, MapCreatesFiles) {
  XSpace space = CreateTestXSpace(2);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions empty_options;
  StreamingTraceViewerProcessor processor(empty_options);

  TF_ASSERT_OK_AND_ASSIGN([[maybe_unused]] std::string map_output,
                          processor.Map(snapshot, "host1", space));
}

TEST_F(StreamingTraceViewerProcessorTest, MapIsIdempotent) {
  XSpace space = CreateTestXSpace(2);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions empty_options;
  StreamingTraceViewerProcessor processor(empty_options);

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output_path,
                          processor.Map(snapshot, "host1", space));

  tsl::FileStatistics stat1;
  TF_ASSERT_OK(tsl::Env::Default()->Stat(map_output_path, &stat1));

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output_path_2,
                          processor.Map(snapshot, "host1", space));

  tsl::FileStatistics stat2;
  TF_ASSERT_OK(tsl::Env::Default()->Stat(map_output_path_2, &stat2));

  EXPECT_EQ(stat1.mtime_nsec, stat2.mtime_nsec);
}

TEST_F(StreamingTraceViewerProcessorTest, MapWithPath) {
  XSpace space = CreateTestXSpace(2);
  std::string host_name = "host1";
  std::string xspace_path =
      file::JoinPath(session_dir_, host_name + ".xplane.pb");
  TF_ASSERT_OK(tsl::WriteBinaryProto(tsl::Env::Default(), xspace_path, space));

  ToolOptions empty_options;
  StreamingTraceViewerProcessor processor(empty_options);

  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot snapshot_for_paths,
      SessionSnapshot::Create({xspace_path}, /*xspaces=*/std::nullopt));
  std::optional<std::string> trace_events_sstable_path =
      snapshot_for_paths.MakeHostDataFilePath(
          tensorflow::profiler::StoredDataType::TRACE_LEVELDB, host_name);
  ASSERT_TRUE(trace_events_sstable_path.has_value());
  EXPECT_TRUE(absl::IsNotFound(
      tsl::Env::Default()->FileExists(*trace_events_sstable_path)));

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output, processor.Map(xspace_path));

  TF_EXPECT_OK(tsl::Env::Default()->FileExists(*trace_events_sstable_path));
  EXPECT_EQ(map_output, *trace_events_sstable_path);

  tsl::FileStatistics stat1;
  TF_ASSERT_OK(tsl::Env::Default()->Stat(map_output, &stat1));
  TF_ASSERT_OK_AND_ASSIGN(std::string map_output2, processor.Map(xspace_path));
  tsl::FileStatistics stat2;
  TF_ASSERT_OK(tsl::Env::Default()->Stat(map_output2, &stat2));
  EXPECT_EQ(stat1.mtime_nsec, stat2.mtime_nsec);
  EXPECT_EQ(map_output2, *trace_events_sstable_path);
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceEmptyMapOutput) {
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {
      {"host1", CreateTestXSpace(0)}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));
  ToolOptions empty_options;
  StreamingTraceViewerProcessor processor(empty_options);
  EXPECT_THAT(processor.Reduce(snapshot, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("map_output_files cannot be empty")));
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceSingleHost) {
  XSpace space = CreateTestXSpace(2);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  tool_options["end_time_ms"] = "2000.0";
  tool_options["resolution"] = "1";
  StreamingTraceViewerProcessor processor(tool_options);

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output,
                          processor.Map(snapshot, "host1", space));

  TF_EXPECT_OK(processor.Reduce(snapshot, {map_output}));

  const std::string& json_output = processor.GetData();
  ASSERT_FALSE(json_output.empty());

  nlohmann::json parsed_json = nlohmann::json::parse(json_output);
  EXPECT_TRUE(parsed_json.contains("traceEvents"));

  const auto& trace_events = parsed_json["traceEvents"];
  bool session_run_event_found = false;
  for (const auto& event : trace_events) {
    if (event.value("name", "") == "SessionRun") {
      session_run_event_found = true;
      EXPECT_NEAR(event.value("ts", 0.0), 1200.0, 1.0);
      break;
    }
  }
  EXPECT_TRUE(session_run_event_found);
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceSingleHostStartTimeOnly) {
  ToolOptions tool_options;
  tool_options["start_time_ms"] = "1.15";
  tool_options["resolution"] = "1";

  TF_ASSERT_OK_AND_ASSIGN(
      nlohmann::json parsed_json,
      RunSingleHostReduce(CreateTestXSpace(2), tool_options));
  ASSERT_TRUE(parsed_json.contains("traceEvents"));

  bool trace_context_event_found = false;
  bool session_run_event_found = false;
  for (const auto& event : parsed_json["traceEvents"]) {
    if (event.value("name", "") == "TraceContext") {
      trace_context_event_found = true;
    }
    if (event.value("name", "") == "SessionRun") {
      session_run_event_found = true;
    }
  }
  EXPECT_FALSE(trace_context_event_found);
  EXPECT_TRUE(session_run_event_found);
}

struct TraceEventPhaseCounts {
  int metadata_events = 0;
  int complete_events = 0;
};

TraceEventPhaseCounts CountTraceEventPhases(
    const nlohmann::json& trace_events) {
  TraceEventPhaseCounts counts;
  for (const auto& event : trace_events) {
    const std::string phase = event.value("ph", "");
    if (phase == "M") {
      ++counts.metadata_events;
    } else if (phase == "X") {
      ++counts.complete_events;
    }
  }
  return counts;
}

TEST_F(StreamingTraceViewerProcessorTest,
       ReduceSingleHostStartTimePastTraceEnd) {
  ToolOptions tool_options;
  tool_options["start_time_ms"] = "10.0";
  tool_options["resolution"] = "1";

  TF_ASSERT_OK_AND_ASSIGN(
      nlohmann::json parsed_json,
      RunSingleHostReduce(CreateTestXSpace(2), tool_options));
  ASSERT_TRUE(parsed_json.contains("traceEvents"));

  const TraceEventPhaseCounts counts =
      CountTraceEventPhases(parsed_json["traceEvents"]);
  EXPECT_GT(counts.metadata_events, 0);
  EXPECT_EQ(counts.complete_events, 0);
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceSingleHostInvertedTimeBounds) {
  ToolOptions tool_options;
  tool_options["start_time_ms"] = "2.0";
  tool_options["end_time_ms"] = "1.0";
  tool_options["resolution"] = "1";

  TF_ASSERT_OK_AND_ASSIGN(
      nlohmann::json parsed_json,
      RunSingleHostReduce(CreateTestXSpace(2), tool_options));
  ASSERT_TRUE(parsed_json.contains("traceEvents"));

  const TraceEventPhaseCounts counts =
      CountTraceEventPhases(parsed_json["traceEvents"]);
  EXPECT_GT(counts.metadata_events, 0);
  EXPECT_EQ(counts.complete_events, 0);
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceSingleHostExplicitZeroEndTime) {
  XSpace space = CreateTestXSpace(2);
  space.mutable_planes(0)->mutable_lines(0)->mutable_events(0)->set_offset_ps(
      0);

  ToolOptions tool_options;
  tool_options["start_time_ms"] = "0.0";
  tool_options["end_time_ms"] = "0.0";
  tool_options["resolution"] = "1";

  TF_ASSERT_OK_AND_ASSIGN(nlohmann::json parsed_json,
                          RunSingleHostReduce(space, tool_options));
  ASSERT_TRUE(parsed_json.contains("traceEvents"));

  bool trace_context_event_found = false;
  bool session_run_event_found = false;
  for (const auto& event : parsed_json["traceEvents"]) {
    if (event.value("name", "") == "TraceContext") {
      trace_context_event_found = true;
    }
    if (event.value("name", "") == "SessionRun") {
      session_run_event_found = true;
    }
  }
  EXPECT_TRUE(trace_context_event_found);
  EXPECT_FALSE(session_run_event_found);
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceMultiHost) {
  XSpace space1 = CreateTestXSpace(1);
  XSpace space2 = CreateTestXSpace(1);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space1},
                                                           {"host2", space2}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  tool_options["end_time_ms"] = "2000.0";
  tool_options["resolution"] = "1";
  StreamingTraceViewerProcessor processor(tool_options);

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output1,
                          processor.Map(snapshot, "host1", space1));
  TF_ASSERT_OK_AND_ASSIGN(std::string map_output2,
                          processor.Map(snapshot, "host2", space2));

  TF_EXPECT_OK(processor.Reduce(snapshot, {map_output1, map_output2}));

  const std::string& json_output = processor.GetData();
  ASSERT_FALSE(json_output.empty());
  EXPECT_TRUE(nlohmann::json::parse(json_output).contains("traceEvents"));
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceMultiHostStressTest) {
  const int kNumHosts = 10;
  absl::flat_hash_map<std::string, XSpace> host_xspaces;
  std::vector<std::string> host_names;

  for (int i = 0; i < kNumHosts; ++i) {
    std::string host_name = absl::StrCat("host", i);
    host_names.push_back(host_name);

    XSpace space = CreateSingleEventXSpace();
    XEventMetadata& metadata =
        (*space.mutable_planes(0)
              ->mutable_event_metadata())[static_cast<int64_t>(
            tsl::profiler::HostEventType::kSessionRun)];
    metadata.set_name(absl::StrCat("EventFrom", host_name));

    host_xspaces[host_name] = std::move(space);
  }

  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  tool_options["end_time_ms"] = "5000.0";
  tool_options["resolution"] = "1";
  StreamingTraceViewerProcessor processor(tool_options);

  std::vector<std::string> map_outputs;
  for (const auto& host_name : host_names) {
    TF_ASSERT_OK_AND_ASSIGN(
        std::string path,
        processor.Map(snapshot, host_name, host_xspaces[host_name]));
    map_outputs.push_back(path);
  }

  TF_EXPECT_OK(processor.Reduce(snapshot, map_outputs));

  const std::string& json_output = processor.GetData();
  ASSERT_FALSE(json_output.empty());

  nlohmann::json parsed_json = nlohmann::json::parse(json_output);
  const auto& trace_events = parsed_json["traceEvents"];

  for (const auto& host_name : host_names) {
    std::string expected_event_name = absl::StrCat("EventFrom", host_name);
    bool found = false;
    for (const auto& event : trace_events) {
      if (event.value("name", "") == expected_event_name) {
        found = true;
        break;
      }
    }
    EXPECT_TRUE(found) << "Could not find event from " << host_name;
  }
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceWithMissingFiles) {
  XSpace space = CreateTestXSpace(2);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  StreamingTraceViewerProcessor processor(tool_options);

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output,
                          processor.Map(snapshot, "host1", space));

  std::optional<std::string> metadata_path = snapshot.MakeHostDataFilePath(
      tensorflow::profiler::StoredDataType::TRACE_EVENTS_METADATA_LEVELDB,
      "host1");
  if (metadata_path.has_value()) {
    TF_ASSERT_OK(tsl::Env::Default()->DeleteFile(*metadata_path));
  }

  EXPECT_THAT(
      processor.Reduce(snapshot, {map_output}),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("No hosts with valid trace data")));
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceWithSearchMetadata) {
  XSpace space = CreateTestXSpace(2);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  tool_options["search_prefix"] = "Sess";
  tool_options["search_metadata"] = true;
  StreamingTraceViewerProcessor processor(tool_options);

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output,
                          processor.Map(snapshot, "host1", space));
  TF_EXPECT_OK(processor.Reduce(snapshot, {map_output}));

  const std::string& json_output = processor.GetData();
  ASSERT_FALSE(json_output.empty());
  EXPECT_TRUE(nlohmann::json::parse(json_output).contains("traceEvents"));
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceWithSearchPrefix) {
  XSpace space = CreateTestXSpace(2);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  tool_options["search_prefix"] = "Sess";
  StreamingTraceViewerProcessor processor(tool_options);

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output,
                          processor.Map(snapshot, "host1", space));
  TF_EXPECT_OK(processor.Reduce(snapshot, {map_output}));

  const std::string& json_output = processor.GetData();
  ASSERT_FALSE(json_output.empty());
  EXPECT_TRUE(nlohmann::json::parse(json_output).contains("traceEvents"));
}

TEST_F(StreamingTraceViewerProcessorTest, ProcessSessionEndToEnd) {
  XSpace space1 = CreateTestXSpace(1);
  XSpace space2 = CreateTestXSpace(1);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space1},
                                                           {"host2", space2}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  tool_options["end_time_ms"] = "2000.0";
  tool_options["resolution"] = "1";
  StreamingTraceViewerProcessor processor(tool_options);

  TF_EXPECT_OK(processor.ProcessSession(snapshot, tool_options));
}

TEST_F(StreamingTraceViewerProcessorTest, ProcessSessionSingleHost) {
  XSpace space = CreateTestXSpace(1);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  tool_options["end_time_ms"] = "2000.0";
  tool_options["resolution"] = "1";
  StreamingTraceViewerProcessor processor(tool_options);

  TF_EXPECT_OK(processor.ProcessSession(snapshot, tool_options));
}

TEST_F(StreamingTraceViewerProcessorTest,
       ConcurrentProcessSessionOnUncachedHostIsRaceFree) {
  XSpace space = CreateTestXSpace(2);
  XLine* line = space.mutable_planes(0)->mutable_lines(0);
  int64_t event_id =
      static_cast<int64_t>(tsl::profiler::HostEventType::kSessionRun);
  for (int i = 0; i < 500; ++i) {
    XEvent* ev = line->add_events();
    ev->set_metadata_id(event_id);
    ev->set_offset_ps(2000000000LL + i * 1000000LL);
    ev->set_duration_ps(500000LL);
  }
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {
      {"concurrent_host", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  constexpr int kNumThreads = 8;
  std::vector<absl::Status> statuses(kNumThreads);
  std::vector<std::string> outputs(kNumThreads);
  {
    tensorflow::profiler::XprofThreadPoolExecutor executor(
        "ConcurrentProcessSessionTest", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      executor.Execute([&snapshot, &statuses, &outputs, t]() {
        ToolOptions opts;
        opts["end_time_ms"] = "5000.0";
        opts["resolution"] = "100";
        StreamingTraceViewerProcessor proc(opts);
        statuses[t] = proc.ProcessSession(snapshot, opts);
        if (statuses[t].ok()) {
          outputs[t] = proc.GetData();
        }
      });
    }
    executor.JoinAll();
  }

  for (int t = 0; t < kNumThreads; ++t) {
    TF_EXPECT_OK(statuses[t]) << "Thread " << t << " failed";
    ASSERT_FALSE(outputs[t].empty()) << "Thread " << t << " returned empty";
    EXPECT_TRUE(nlohmann::json::parse(outputs[t]).contains("traceEvents"));
  }

  TF_ASSERT_OK(snapshot.ClearCacheFiles());
  std::string xspace_path =
      file::JoinPath(snapshot.GetSessionRunDir(), "concurrent_host.xspace");
  std::vector<absl::StatusOr<std::string>> map_results(kNumThreads);
  {
    tensorflow::profiler::XprofThreadPoolExecutor executor(
        "ConcurrentMapTest", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      executor.Execute([&xspace_path, &map_results, t]() {
        StreamingTraceViewerProcessor proc((ToolOptions()));
        map_results[t] = proc.Map(xspace_path);
      });
    }
    executor.JoinAll();
  }
  for (int t = 0; t < kNumThreads; ++t) {
    TF_ASSERT_OK_AND_ASSIGN(std::string sstable_path, map_results[t]);
    TF_EXPECT_OK(tsl::Env::Default()->FileExists(sstable_path));
  }
  std::string hostname = snapshot.GetHostname(0);
  std::string metadata_path = *snapshot.MakeHostDataFilePath(
      tensorflow::profiler::StoredDataType::TRACE_EVENTS_METADATA_LEVELDB,
      hostname);
  std::string trie_path = *snapshot.MakeHostDataFilePath(
      tensorflow::profiler::StoredDataType::TRACE_EVENTS_PREFIX_TRIE_LEVELDB,
      hostname);
  TF_EXPECT_OK(tsl::Env::Default()->FileExists(metadata_path));
  TF_EXPECT_OK(tsl::Env::Default()->FileExists(trie_path));

  std::vector<std::string> children;
  TF_ASSERT_OK(tsl::Env::Default()->GetChildren(
      std::string(snapshot.GetSessionRunDir()), &children));
  for (const std::string& child : children) {
    EXPECT_EQ(child.find(".tmp."), std::string::npos) << child;
  }

  // Delete only .metadata.SSTABLE while primary .SSTABLE remains, and verify
  // the next ProcessSession regenerates all three tables cleanly.
  TF_ASSERT_OK(tsl::Env::Default()->DeleteFile(metadata_path));
  ToolOptions regen_opts;
  regen_opts["end_time_ms"] = "5000.0";
  regen_opts["resolution"] = "100";
  StreamingTraceViewerProcessor regen_proc(regen_opts);
  TF_EXPECT_OK(regen_proc.ProcessSession(snapshot, regen_opts));
  TF_EXPECT_OK(tsl::Env::Default()->FileExists(metadata_path));
  TF_EXPECT_OK(tsl::Env::Default()->FileExists(trie_path));

  // Force RenameFile failure by placing a non-empty directory at .SSTABLE path
  // and verify temporary files are cleaned up.
  TF_ASSERT_OK(snapshot.ClearCacheFiles());
  std::string primary_sstable =
      *snapshot.GetFilePath("trace_viewer@", hostname);
  TF_ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(primary_sstable));
  TF_ASSERT_OK(tsl::WriteStringToFile(
      tsl::Env::Default(), file::JoinPath(primary_sstable, "keep.txt"),
      "occupied"));
  StreamingTraceViewerProcessor fail_proc(regen_opts);
  EXPECT_FALSE(fail_proc.ProcessSession(snapshot, regen_opts).ok());
  children.clear();
  TF_ASSERT_OK(tsl::Env::Default()->GetChildren(
      std::string(snapshot.GetSessionRunDir()), &children));
  for (const std::string& child : children) {
    EXPECT_EQ(child.find(".tmp."), std::string::npos) << child;
  }
}

TEST_F(StreamingTraceViewerProcessorTest,
       EnsureTraceEventsSstablesLazyLoadsAndSanitizesWriteErrors) {
  std::string events_path = file::JoinPath(session_dir_, "host1.SSTABLE");
  std::string metadata_path =
      file::JoinPath(session_dir_, "host1.metadata.SSTABLE");
  std::string trie_path = file::JoinPath(session_dir_, "host1.trie.SSTABLE");
  XSpace space = CreateTestXSpace(2);
  int load_count = 0;
  auto load_fn = [&](google::protobuf::Arena* arena) -> absl::StatusOr<const XSpace*> {
    ++load_count;
    XSpace* copy = google::protobuf::Arena::Create<XSpace>(arena);
    *copy = space;
    return copy;
  };

  // Cache miss invokes loader once and publishes all three tables.
  TF_EXPECT_OK(EnsureTraceEventsSstables("host1", events_path, metadata_path,
                                         trie_path, load_fn));
  EXPECT_EQ(load_count, 1);

  // Cache hit skips loader completely.
  TF_EXPECT_OK(EnsureTraceEventsSstables("host1", events_path, metadata_path,
                                         trie_path, load_fn));
  EXPECT_EQ(load_count, 1);

  // Missing auxiliary table forces regeneration.
  TF_ASSERT_OK(tsl::Env::Default()->DeleteFile(trie_path));
  TF_EXPECT_OK(EnsureTraceEventsSstables("host1", events_path, metadata_path,
                                         trie_path, load_fn));
  EXPECT_EQ(load_count, 2);
  TF_EXPECT_OK(tsl::Env::Default()->FileExists(trie_path));

  // Write error to a missing directory is sanitized without exposing paths.
  std::string missing_dir = file::JoinPath(session_dir_, "no_such_subdir");
  absl::Status write_status = EnsureTraceEventsSstables(
      "host1", file::JoinPath(missing_dir, "host1.SSTABLE"),
      file::JoinPath(missing_dir, "host1.metadata.SSTABLE"),
      file::JoinPath(missing_dir, "host1.trie.SSTABLE"), load_fn);
  EXPECT_FALSE(write_status.ok());
  EXPECT_THAT(write_status.message(),
              HasSubstr("Failed to write trace cache files."));
  EXPECT_THAT(write_status.message(), ::testing::Not(HasSubstr(session_dir_)));
}

TEST_F(StreamingTraceViewerProcessorTest,
       EnsureTraceEventsSstablesDeletesStalePrimarySentinelBeforePublish) {
  tsl::Env* env = tsl::Env::Default();
  std::string events_path = file::JoinPath(session_dir_, "host1.SSTABLE");
  std::string metadata_path =
      file::JoinPath(session_dir_, "host1.metadata.SSTABLE");
  std::string trie_path = file::JoinPath(session_dir_, "host1.trie.SSTABLE");
  XSpace space = CreateTestXSpace(2);
  auto load_fn = [&](google::protobuf::Arena* arena) -> absl::StatusOr<const XSpace*> {
    XSpace* copy = google::protobuf::Arena::Create<XSpace>(arena);
    *copy = space;
    return copy;
  };

  // Partial cache: stale primary .SSTABLE exists while trie is missing and
  // metadata publish is blocked by a non-empty directory. The stale primary
  // sentinel must be removed before attempting to publish metadata so no
  // lock-free reader can observe torn tables.
  TF_ASSERT_OK(tsl::WriteStringToFile(env, events_path, "stale primary"));
  TF_ASSERT_OK(env->CreateDir(metadata_path));
  std::string blocker = file::JoinPath(metadata_path, "keep.txt");
  TF_ASSERT_OK(tsl::WriteStringToFile(env, blocker, "occupied"));

  absl::Status blocked_status = EnsureTraceEventsSstables(
      "host1", events_path, metadata_path, trie_path, load_fn);
  EXPECT_FALSE(blocked_status.ok());
  EXPECT_THAT(blocked_status.message(),
              HasSubstr("Failed to write trace cache files."));
  EXPECT_TRUE(absl::IsNotFound(env->FileExists(events_path)));

  // Remove the blocking directory and restore a stale primary sentinel;
  // regeneration must safely replace it with valid tables.
  TF_ASSERT_OK(env->DeleteFile(blocker));
  TF_ASSERT_OK(env->DeleteDir(metadata_path));
  TF_ASSERT_OK(tsl::WriteStringToFile(env, events_path, "stale primary"));

  TF_EXPECT_OK(EnsureTraceEventsSstables("host1", events_path, metadata_path,
                                         trie_path, load_fn));
  TF_EXPECT_OK(env->FileExists(events_path));
  TF_EXPECT_OK(env->FileExists(metadata_path));
  TF_EXPECT_OK(env->FileExists(trie_path));
  std::string published_bytes;
  TF_ASSERT_OK(tsl::ReadFileToString(env, events_path, &published_bytes));
  EXPECT_NE(published_bytes, "stale primary");
}

TEST_F(StreamingTraceViewerProcessorTest,
       EnsureTraceEventsSstablesForHostResolvesAndValidatesHostIndex) {
  XSpace space = CreateTestXSpace(2);
  std::string xspace_path = file::JoinPath(session_dir_, "host1.xplane.pb");
  TF_ASSERT_OK(xprof::WriteBinaryProto(xspace_path, space));
  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot snapshot,
      SessionSnapshot::Create({xspace_path}, /*xspaces=*/std::nullopt));

  TF_ASSERT_OK_AND_ASSIGN(
      tensorflow::profiler::TraceEventsLevelDbFilePaths paths,
      EnsureTraceEventsSstablesForHost(snapshot, /*host_index=*/0));
  tsl::Env* env = tsl::Env::Default();
  TF_EXPECT_OK(env->FileExists(paths.trace_events_file_path));
  TF_EXPECT_OK(env->FileExists(paths.trace_events_metadata_file_path));
  TF_EXPECT_OK(env->FileExists(paths.trace_events_prefix_trie_file_path));

  EXPECT_THAT(EnsureTraceEventsSstablesForHost(snapshot, /*host_index=*/-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EnsureTraceEventsSstablesForHost(snapshot, /*host_index=*/1),
              StatusIs(absl::StatusCode::kInvalidArgument));

  std::vector<std::unique_ptr<XSpace>> preloaded;
  preloaded.push_back(std::make_unique<XSpace>(space));
  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot preloaded_snapshot,
      SessionSnapshot::Create({xspace_path}, std::move(preloaded)));
  EXPECT_THAT(
      EnsureTraceEventsSstablesForHost(preloaded_snapshot, /*host_index=*/0),
      StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceWithEventName) {
  XSpace space = CreateTestXSpace(2);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  tool_options["event_name"] = "SessionRun";
  tool_options["start_time_ms"] = "1.2";
  tool_options["duration_ms"] = "0.05";
  tool_options["unique_id"] = "0";
  StreamingTraceViewerProcessor processor(tool_options);

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output,
                          processor.Map(snapshot, "host1", space));
  TF_EXPECT_OK(processor.Reduce(snapshot, {map_output}));

  const std::string& json_output = processor.GetData();
  ASSERT_FALSE(json_output.empty());

  nlohmann::json parsed_json = nlohmann::json::parse(json_output);
  ASSERT_TRUE(parsed_json.contains("traceEvents"));

  const auto& trace_events = parsed_json["traceEvents"];
  int complete_event_count = 0;
  bool session_run_found = false;

  for (const auto& event : trace_events) {
    if (event.value("ph", "") == "X") {
      complete_event_count++;
      if (event.value("name", "") == "SessionRun") {
        session_run_found = true;
      }
    }
  }

  EXPECT_EQ(complete_event_count, 1);
  EXPECT_TRUE(session_run_found);
}

TEST_F(StreamingTraceViewerProcessorTest, ProcessSessionWithSearchPrefix) {
  XSpace space = CreateTestXSpace(2);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  tool_options["search_prefix"] = "Sess";
  StreamingTraceViewerProcessor processor(tool_options);

  TF_EXPECT_OK(processor.ProcessSession(snapshot, tool_options));

  const std::string& json_output = processor.GetData();
  ASSERT_FALSE(json_output.empty());
  EXPECT_TRUE(nlohmann::json::parse(json_output).contains("traceEvents"));
}

TEST_F(StreamingTraceViewerProcessorTest, ShouldUseWorkerService) {
  StreamingTraceViewerProcessor processor({});

  // Verify false for a single-host snapshot.
  absl::flat_hash_map<std::string, XSpace> single_host = {{"host1", XSpace()}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot1,
                           CreateSnapshot(single_host));
  EXPECT_FALSE(processor.ShouldUseWorkerService(snapshot1, {}));

  // Verify true for a multi-host snapshot.
  absl::flat_hash_map<std::string, XSpace> multi_host = {
      {"host1", XSpace()}, {"host2", XSpace()}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot2,
                           CreateSnapshot(multi_host));
  EXPECT_TRUE(processor.ShouldUseWorkerService(snapshot2, {}));
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceWithCorruptedMapOutput) {
  XSpace space = CreateTestXSpace(1);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                           CreateSnapshot(host_xspaces));

  StreamingTraceViewerProcessor processor({});
  TF_ASSERT_OK_AND_ASSIGN(std::string map_output,
                          processor.Map(snapshot, "host1", space));

  TF_ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), map_output,
                                      "this is not a valid sstable file"));

  EXPECT_FALSE(processor.Reduce(snapshot, {map_output}).ok());
}

TEST_F(StreamingTraceViewerProcessorTest, MapWithEmptyXSpace) {
  XSpace empty_space = CreateTestXSpace(0);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {
      {"host1", empty_space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                           CreateSnapshot(host_xspaces));

  StreamingTraceViewerProcessor processor({});

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output,
                          processor.Map(snapshot, "host1", empty_space));
  TF_EXPECT_OK(processor.Reduce(snapshot, {map_output}));

  const std::string& json_output = processor.GetData();
  EXPECT_FALSE(json_output.empty());
  EXPECT_TRUE(nlohmann::json::parse(json_output).contains("traceEvents"));
}

TEST_F(StreamingTraceViewerProcessorTest, ReduceSingleHostPbFormat) {
  XSpace space = CreateTestXSpace(2);
  absl::flat_hash_map<std::string, XSpace> host_xspaces = {{"host1", space}};
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          CreateSnapshot(host_xspaces));

  ToolOptions tool_options;
  tool_options["format"] = "pb";
  StreamingTraceViewerProcessor processor(tool_options);

  TF_ASSERT_OK_AND_ASSIGN(std::string map_output,
                          processor.Map(snapshot, "host1", space));

  TF_EXPECT_OK(processor.Reduce(snapshot, {map_output}));

  const std::string& pb_output = processor.GetData();
  ASSERT_FALSE(pb_output.empty());

  // Verify it is not valid JSON
  EXPECT_FALSE(nlohmann::json::accept(pb_output));
}

class StringBackedWritableFile : public tsl::WritableFile {
 public:
  explicit StringBackedWritableFile(std::string* external_buffer)
      : buffer_(external_buffer) {}
  ~StringBackedWritableFile() override = default;

  absl::Status Append(absl::string_view data) override {
    buffer_->append(data.data(), data.size());
    return absl::OkStatus();
  }
  absl::Status Close() override { return absl::OkStatus(); }
  absl::Status Flush() override { return absl::OkStatus(); }
  absl::Status Name(absl::string_view* result) const override {
    return absl::OkStatus();
  }
  absl::Status Sync() override { return absl::OkStatus(); }
  absl::Status Tell(int64_t* position) override {
    *position = buffer_->size();
    return absl::OkStatus();
  }

 private:
  std::string* buffer_;
};

std::optional<tensorflow::profiler::Trace> ExtractTraceFromTable(
    tsl::table::Table* table) {
  std::unique_ptr<tsl::table::Iterator> it(table->NewIterator());

  it->Seek("/trace");
  if (it->Valid() && it->key() == "/trace") {
    tensorflow::profiler::Trace trace;
    if (trace.ParseFromString(std::string(it->value()))) {
      return trace;
    }
  }

  it->Seek("trace");
  if (it->Valid() && it->key() == "trace") {
    tensorflow::profiler::Trace trace;
    if (trace.ParseFromString(std::string(it->value()))) {
      return trace;
    }
  }

  return std::nullopt;
}

// Helper to compare two LevelDB tables logically using Iterators
void CompareLevelDbTables(
    const std::string& legacy_file, const std::string& lite_file,
    bool compare_trace,
    const std::function<void(absl::string_view key,
                             absl::string_view legacy_val,
                             absl::string_view lite_val)>& val_assert_fn) {
  tsl::Env* env = tsl::Env::Default();

  // Open Legacy Table
  tsl::table::Table* legacy_table = nullptr;
  std::unique_ptr<tsl::RandomAccessFile> legacy_raf;
  uint64_t legacy_size;
  TF_CHECK_OK(env->GetFileSize(legacy_file, &legacy_size));
  TF_CHECK_OK(env->NewRandomAccessFile(legacy_file, &legacy_raf));
  TF_CHECK_OK(tsl::table::Table::Open(tsl::table::Options(), legacy_raf.get(),
                                      legacy_size, &legacy_table));
  std::unique_ptr<tsl::table::Table> legacy_table_deleter(legacy_table);

  // Open Lite Table
  tsl::table::Table* lite_table = nullptr;
  std::unique_ptr<tsl::RandomAccessFile> lite_raf;
  uint64_t lite_size;
  TF_CHECK_OK(env->GetFileSize(lite_file, &lite_size));
  TF_CHECK_OK(env->NewRandomAccessFile(lite_file, &lite_raf));
  TF_CHECK_OK(tsl::table::Table::Open(tsl::table::Options(), lite_raf.get(),
                                      lite_size, &lite_table));
  std::unique_ptr<tsl::table::Table> lite_table_deleter(lite_table);

  // Instantiate Iterators
  std::unique_ptr<tsl::table::Iterator> legacy_it(legacy_table->NewIterator());
  std::unique_ptr<tsl::table::Iterator> lite_it(lite_table->NewIterator());

  legacy_it->SeekToFirst();
  lite_it->SeekToFirst();

  // Side-by-side record traversal
  while (legacy_it->Valid() && lite_it->Valid()) {
    // Skip the "trace" metadata key during the loop to avoid block layout
    // differences
    if (legacy_it->key() == "/trace") {
      legacy_it->Next();
      continue;
    }
    if (lite_it->key() == "trace") {
      lite_it->Next();
      continue;
    }

    // Assert that keys match lexicographically
    ASSERT_EQ(legacy_it->key(), lite_it->key());
    // Perform logical value comparisons
    val_assert_fn(legacy_it->key(), legacy_it->value(), lite_it->value());

    legacy_it->Next();
    lite_it->Next();
  }

  if (lite_it->Valid() && lite_it->key() == "trace") {
    lite_it->Next();
  }

  // Verify both iterators reached the end symmetrically
  EXPECT_FALSE(legacy_it->Valid());
  EXPECT_FALSE(lite_it->Valid());

  // Deep logical Protobuf Comparison
  if (compare_trace) {
    auto legacy_trace_opt = ExtractTraceFromTable(legacy_table);
    auto lite_trace_opt = ExtractTraceFromTable(lite_table);

    ASSERT_TRUE(legacy_trace_opt.has_value())
        << "Legacy table missing Trace metadata!";
    ASSERT_TRUE(lite_trace_opt.has_value())
        << "Lite table missing Trace metadata!";

    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(*lite_trace_opt,
                                                         *legacy_trace_opt))
        << "Logical unified Trace metadata mismatch!";
  }
}

class LiteTraceEventsParityTest : public ::testing::TestWithParam<std::string> {
};

TEST_P(LiteTraceEventsParityTest, TestLiteTraceEventsByLevel) {
  std::string xplane_path =
      devtools_build::GetDataDependencyFilepath(GetParam());
  XSpace space;
  TF_CHECK_OK(xprof::ReadBinaryProto(xplane_path, &space));

  std::vector<std::vector<const tensorflow::profiler::TraceEvent*>>
      legacy_events_by_level;
  std::vector<std::vector<const tensorflow::profiler::TraceEventLite*>>
      lite_events_by_level;
  tensorflow::profiler::TraceEventsContainer legacy_container;
  tensorflow::profiler::TraceEventLiteContainer lite_container;

  tensorflow::profiler::XprofThreadPoolExecutor executor("ParityTestPool", 2);
  executor.Execute([&]() {
    tensorflow::profiler::ConvertXSpaceToTraceEventsContainer(
        "localhost", space, &legacy_container);
    legacy_events_by_level = legacy_container.GetTraceEventsByLevel();
  });
  executor.Execute([&]() {
    tensorflow::profiler::ConvertXSpaceToLiteTraceEventsContainer(
        "localhost", space, &lite_container);
    lite_events_by_level =
        tensorflow::profiler::LiteTraceEventsByLevel(&lite_container);
  });
  executor.JoinAll();

  // 1. Verify total number of events matches perfectly using NumEvents()
  EXPECT_EQ(legacy_container.NumEvents(),
            tensorflow::profiler::NumEvents(lite_container));

  // 2. Verify number of visibility zoom levels matches
  EXPECT_EQ(legacy_events_by_level.size(), lite_events_by_level.size());

  // 3. Verify number of events at each level matches
  for (size_t i = 0;
       i < std::min(legacy_events_by_level.size(), lite_events_by_level.size());
       ++i) {
    if (legacy_events_by_level[i].size() != lite_events_by_level[i].size()) {
      LOG(ERROR) << "Level " << i << " MISMATCH DETAILS:";
      LOG(ERROR) << "Legacy size: " << legacy_events_by_level[i].size()
                 << ", Lite size: " << lite_events_by_level[i].size();
    }

    EXPECT_EQ(legacy_events_by_level[i].size(), lite_events_by_level[i].size())
        << "Mismatch at level " << i;
  }
}

TEST_P(LiteTraceEventsParityTest, TestEndToEndTableParity) {
  std::string xplane_path =
      devtools_build::GetDataDependencyFilepath(GetParam());
  tensorflow::profiler::XSpace space;
  TF_CHECK_OK(xprof::ReadBinaryProto(xplane_path, &space));

  // 1. Generate local temporary file paths on disk
  std::string legacy_fast_file, legacy_metadata_file, legacy_trie_file;
  std::string lite_fast_file, lite_metadata_file, lite_trie_file;

  tsl::Env* env = tsl::Env::Default();
  CHECK(env->LocalTempFilename(&legacy_fast_file));
  CHECK(env->LocalTempFilename(&legacy_metadata_file));
  CHECK(env->LocalTempFilename(&legacy_trie_file));
  CHECK(env->LocalTempFilename(&lite_fast_file));
  CHECK(env->LocalTempFilename(&lite_metadata_file));
  CHECK(env->LocalTempFilename(&lite_trie_file));

  // 2. Instantiate standard production WritableFile instances directly on disk!
  std::unique_ptr<tsl::WritableFile> legacy_fast;
  std::unique_ptr<tsl::WritableFile> legacy_metadata;
  std::unique_ptr<tsl::WritableFile> legacy_trie;
  TF_CHECK_OK(env->NewWritableFile(legacy_fast_file, &legacy_fast));
  TF_CHECK_OK(env->NewWritableFile(legacy_metadata_file, &legacy_metadata));
  TF_CHECK_OK(env->NewWritableFile(legacy_trie_file, &legacy_trie));

  std::unique_ptr<tsl::WritableFile> lite_fast;
  std::unique_ptr<tsl::WritableFile> lite_metadata;
  std::unique_ptr<tsl::WritableFile> lite_trie;
  TF_CHECK_OK(env->NewWritableFile(lite_fast_file, &lite_fast));
  TF_CHECK_OK(env->NewWritableFile(lite_metadata_file, &lite_metadata));
  TF_CHECK_OK(env->NewWritableFile(lite_trie_file, &lite_trie));

  // 3. Serialize Legacy sequentially directly to disk
  {
    tensorflow::profiler::TraceEventsContainer legacy_container;
    tensorflow::profiler::ConvertXSpaceToTraceEventsContainer(
        "localhost", space, &legacy_container);
    TF_CHECK_OK(legacy_container.StoreAsLevelDbTables(
        std::move(legacy_fast), std::move(legacy_metadata),
        std::move(legacy_trie)));
  }

  // 4. Serialize Lite sequentially directly to disk
  {
    tensorflow::profiler::TraceEventLiteContainer lite_container;
    tensorflow::profiler::ConvertXSpaceToLiteTraceEventsContainer(
        "localhost", space, &lite_container);

    auto converter_fn =
        [&](const tsl::profiler::XEventVisitor& event_visitor,
            const tensorflow::profiler::TraceEventLite& lite_event,
            absl::flat_hash_map<uint64_t, std::string>* local_name_table,
            tensorflow::profiler::TraceEvent* full_event,
            google::protobuf::Arena* arena) -> absl::Status {
      tensorflow::profiler::ConvertLiteTraceEventToFullTraceEvent(
          event_visitor, lite_event, lite_container, local_name_table,
          full_event, arena);
      return absl::OkStatus();
    };

    TF_CHECK_OK(tensorflow::profiler::StoreLiteEventsAsLevelDbTables(
        &lite_container, converter_fn, lite_fast, lite_metadata,
        lite_trie));
  }

  // 5. Verify the Fast Event Tables logically (comparing serialized events and
  // Trace metadata)
  CompareLevelDbTables(legacy_fast_file, lite_fast_file, /*compare_trace=*/true,
                       [](absl::string_view key, absl::string_view legacy_val,
                          absl::string_view lite_val) {
                         // Symmetrical event record assertion
                         EXPECT_EQ(legacy_val, lite_val);
                       });

  // 6. Verify the Metadata Tables logically (comparing stat arguments)
  CompareLevelDbTables(
      legacy_metadata_file, lite_metadata_file, /*compare_trace=*/false,
      [](absl::string_view key, absl::string_view legacy_val,
         absl::string_view lite_val) { EXPECT_EQ(legacy_val, lite_val); });

  // 7. Verify the Prefix Trie Indexes logically
  CompareLevelDbTables(legacy_trie_file, lite_trie_file,
                       /*compare_trace=*/false,
                       [](absl::string_view key, absl::string_view legacy_val,
                          absl::string_view lite_val) {
                         // Symmetrical prefix trie index assertion
                         EXPECT_EQ(legacy_val, lite_val);
                       });

  // 8. Cleanup temp files on disk
  env->DeleteFile(legacy_fast_file).IgnoreError();
  env->DeleteFile(legacy_metadata_file).IgnoreError();
  env->DeleteFile(legacy_trie_file).IgnoreError();
  env->DeleteFile(lite_fast_file).IgnoreError();
  env->DeleteFile(lite_metadata_file).IgnoreError();
  env->DeleteFile(lite_trie_file).IgnoreError();
}

INSTANTIATE_TEST_SUITE_P(
    TraceViewerParity, LiteTraceEventsParityTest,
    ::testing::Values("google3/third_party/xprof/convert/test_xplanes/"
                      "gpu_training_2.xplane.pb"));

}  // namespace



}  // namespace xprof
