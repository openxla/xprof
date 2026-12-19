/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/convert/xplane_to_perf_counters.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "nlohmann/json.hpp"  // from @com_github_nlohmann_json
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/status.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::tsl::profiler::StatType;
using ::tsl::profiler::XEventBuilder;
using ::tsl::profiler::XLineBuilder;
using ::tsl::profiler::XPlaneBuilder;

SessionSnapshot CreateSingleXSpaceSnapshot(std::unique_ptr<XSpace> xspace) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::unique_ptr<tsl::WritableFile> xplane_file_unused;
  tsl::Env::Default()
      ->NewAppendableFile(absl::StrCat(path, "hostname.xplane.pb"),
                          &xplane_file_unused)
      .IgnoreError();
  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(std::move(xspace));
  absl::StatusOr<SessionSnapshot> snapshot =
      SessionSnapshot::Create({path}, std::move(xspaces));
  TF_CHECK_OK(snapshot.status());
  return std::move(snapshot.value());
}

constexpr int kChipColumnIndex = 1;
constexpr int kCounterColumnIndex = 4;
constexpr int kValueColumnIndex = 5;

absl::flat_hash_map<std::string, nlohmann::json> CellByCounterName(
    const nlohmann::json& parsed, int column_index) {
  absl::flat_hash_map<std::string, nlohmann::json> cell_by_counter;
  for (const nlohmann::json& row : parsed["rows"]) {
    cell_by_counter[row["c"][kCounterColumnIndex]["v"].get<std::string>()] =
        row["c"][column_index];
  }
  return cell_by_counter;
}

absl::flat_hash_map<std::string, int64_t> ChipIdByCounterName(
    const nlohmann::json& parsed) {
  absl::flat_hash_map<std::string, int64_t> chip_by_counter;
  for (const auto& [counter, cell] :
       CellByCounterName(parsed, kChipColumnIndex)) {
    chip_by_counter[counter] = cell["v"].get<int64_t>();
  }
  return chip_by_counter;
}

SessionSnapshot CreateSessionSnapshot() {
  auto xspace = std::make_unique<XSpace>();
  XPlaneBuilder host_plane_builder(xspace->add_planes());
  host_plane_builder.SetName("host:0");

  XPlaneBuilder device_plane_builder(xspace->add_planes());
  device_plane_builder.SetName(std::string(tsl::profiler::kTpuPlanePrefix) +
                               "0");
  device_plane_builder.AddStatValue(
      *device_plane_builder.GetOrCreateStatMetadata(
          GetStatTypeStr(StatType::kGlobalChipId)),
      0);
  device_plane_builder.AddStatValue(
      *device_plane_builder.GetOrCreateStatMetadata(
          GetStatTypeStr(StatType::kDeviceTypeString)),
      "TPU v7x");

  XLineBuilder line_builder = device_plane_builder.GetOrCreateLine(0);
  line_builder.SetName("Stream 1");

  XEventMetadata* event_metadata =
      device_plane_builder.GetOrCreateEventMetadata("KernelA");
  XStat* id_stat = event_metadata->add_stats();
  id_stat->set_metadata_id(device_plane_builder
                               .GetOrCreateStatMetadata(GetStatTypeStr(
                                   StatType::kPerformanceCounterId))
                               ->id());
  id_stat->set_uint64_value(2701299720ULL);

  XEventBuilder event_builder = line_builder.AddEvent(*event_metadata);
  event_builder.AddStatValue(*device_plane_builder.GetOrCreateStatMetadata(
                                 GetStatTypeStr(StatType::kCounterValue)),
                             123ULL);

  XPlaneBuilder gpu_plane_builder(xspace->add_planes());
  gpu_plane_builder.SetName(std::string(tsl::profiler::kGpuPlanePrefix) + "0");
  gpu_plane_builder.AddStatValue(*gpu_plane_builder.GetOrCreateStatMetadata(
                                     GetStatTypeStr(StatType::kGlobalChipId)),
                                 1);
  XLineBuilder gpu_line_builder = gpu_plane_builder.GetOrCreateLine(0);
  gpu_line_builder.SetName("Stream GPU");
  XEventBuilder gpu_event_builder = gpu_line_builder.AddEvent(
      *gpu_plane_builder.GetOrCreateEventMetadata("GpuKernelB"));
  gpu_event_builder.AddStatValue(*gpu_plane_builder.GetOrCreateStatMetadata(
                                     GetStatTypeStr(StatType::kCounterValue)),
                                 456ULL);
  gpu_event_builder.AddStatValue(
      *gpu_plane_builder.GetOrCreateStatMetadata(
          GetStatTypeStr(StatType::kPerformanceCounterDescription)),
      "Fallback Description B");
  gpu_event_builder.AddStatValue(
      *gpu_plane_builder.GetOrCreateStatMetadata(
          GetStatTypeStr(StatType::kPerformanceCounterSets)),
      "Fallback Set B");

  XEventBuilder zero_event_builder = gpu_line_builder.AddEvent(
      *gpu_plane_builder.GetOrCreateEventMetadata("ZeroCounterC"));
  zero_event_builder.AddStatValue(*gpu_plane_builder.GetOrCreateStatMetadata(
                                      GetStatTypeStr(StatType::kCounterValue)),
                                  0ULL);

  return CreateSingleXSpaceSnapshot(std::move(xspace));
}

TEST(XPlaneToPerfCountersTest, ConvertMultiXSpacesToPerfCounters) {
  SessionSnapshot session_snapshot = CreateSessionSnapshot();
  absl::StatusOr<std::string> result =
      ConvertMultiXSpacesToPerfCounters(session_snapshot);
  EXPECT_TRUE(result.ok());
  std::string json = result.value();

  // Basic validation of JSON content.
  // For TPU kernels, we expect the counter description and set to be looked up
  // from the embedded CSV data.
  EXPECT_THAT(json, testing::HasSubstr("kernela"));
  EXPECT_THAT(
      json,
      testing::HasSubstr(
          "Insertion counter: incremented by 1 at each insertion to queue"));
  EXPECT_THAT(json, testing::HasSubstr("insertion queue_stats"));
  // 123.0 -> 0x7B
  EXPECT_THAT(json, testing::HasSubstr("0x7b"));

  // Validation of fallback description/set from XPlane stats.
  EXPECT_THAT(json, testing::HasSubstr("gpukernelb"));
  EXPECT_THAT(json, testing::HasSubstr("Fallback Description B"));
  EXPECT_THAT(json, testing::HasSubstr("Fallback Set B"));
  EXPECT_THAT(json, testing::HasSubstr("zerocounterc"));
}

TEST(XPlaneToPerfCountersTest, FiltersZeroValueCountersWhenShowZerosIsFalse) {
  SessionSnapshot session_snapshot = CreateSessionSnapshot();
  ToolOptions options = {{"show_zeros", false}};
  absl::StatusOr<std::string> result =
      ConvertMultiXSpacesToPerfCounters(session_snapshot, options);
  ASSERT_TRUE(result.ok());
  std::string json = result.value();

  EXPECT_THAT(json, testing::HasSubstr("kernela"));
  EXPECT_THAT(json, testing::HasSubstr("gpukernelb"));
  EXPECT_THAT(json, testing::Not(testing::HasSubstr("zerocounterc")));
}

TEST(XPlaneToPerfCountersTest, HandlesDoubleInt64NanInfAndMetadataFallback) {
  auto xspace = std::make_unique<XSpace>();
  XPlaneBuilder plane(xspace->add_planes());
  plane.SetName(absl::StrCat(tsl::profiler::kTpuPlanePrefix, "0"));
  plane.AddStatValue(
      *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kGlobalChipId)),
      0);
  XLineBuilder line = plane.GetOrCreateLine(0);
  line.SetName("Kernel1");
  const XStatMetadata& counter_val_meta =
      *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kCounterValue));

  auto add_double = [&](absl::string_view name, double val) {
    XEventBuilder ev = line.AddEvent(*plane.GetOrCreateEventMetadata(name));
    ev.AddStatValue(counter_val_meta, val);
  };
  add_double("RateDouble", 987654.25);
  add_double("FracDouble", 0.75);
  add_double("IntegralDouble", 50.0);
  add_double("NegDouble", -3.5);
  add_double("NegIntegralDouble", -5.0);
  add_double("OverflowDouble", 0x1p64);
  add_double("ZeroDouble", 0.0);
  add_double("NanDouble", std::numeric_limits<double>::quiet_NaN());
  add_double("InfDouble", std::numeric_limits<double>::infinity());
  add_double("NegInfDouble", -std::numeric_limits<double>::infinity());

  XEventBuilder neg_int =
      line.AddEvent(*plane.GetOrCreateEventMetadata("NegInt"));
  neg_int.AddStatValue(counter_val_meta, int64_t{-42});

  XEventBuilder pos_int =
      line.AddEvent(*plane.GetOrCreateEventMetadata("PosInt"));
  pos_int.AddStatValue(counter_val_meta, int64_t{42});

  XEventBuilder zero_int =
      line.AddEvent(*plane.GetOrCreateEventMetadata("ZeroInt"));
  zero_int.AddStatValue(counter_val_meta, int64_t{0});

  XEventBuilder non_numeric =
      line.AddEvent(*plane.GetOrCreateEventMetadata("NonNumericCounter"));
  non_numeric.AddStatValue(counter_val_meta, "not_a_number");

  // Event without kCounterValue stat should be skipped.
  line.AddEvent(*plane.GetOrCreateEventMetadata("MissingValueCounter"));

  // Counter value placed on EventMetadata rather than XEvent.
  XEventMetadata* meta_only = plane.GetOrCreateEventMetadata("MetadataCounter");
  XStat* meta_stat = meta_only->add_stats();
  meta_stat->set_metadata_id(counter_val_meta.id());
  meta_stat->set_double_value(12.5);
  line.AddEvent(*meta_only);

  SessionSnapshot snapshot = CreateSingleXSpaceSnapshot(std::move(xspace));

  absl::StatusOr<std::string> no_zeros =
      ConvertMultiXSpacesToPerfCounters(snapshot, {{"show_zeros", false}});
  ASSERT_TRUE(no_zeros.ok());
  const nlohmann::json parsed_no_zeros = nlohmann::json::parse(*no_zeros);
  absl::flat_hash_map<std::string, nlohmann::json> rows_by_name =
      CellByCounterName(parsed_no_zeros, kValueColumnIndex);

  EXPECT_FALSE(rows_by_name.contains("zerodouble"));
  EXPECT_FALSE(rows_by_name.contains("zeroint"));
  EXPECT_FALSE(rows_by_name.contains("nonnumericcounter"));
  EXPECT_FALSE(rows_by_name.contains("missingvaluecounter"));
  ASSERT_TRUE(rows_by_name.contains("ratedouble"));
  EXPECT_DOUBLE_EQ(rows_by_name["ratedouble"]["v"].get<double>(), 987654.25);
  EXPECT_EQ(rows_by_name["ratedouble"]["f"], "987654.25");

  ASSERT_TRUE(rows_by_name.contains("fracdouble"));
  EXPECT_DOUBLE_EQ(rows_by_name["fracdouble"]["v"].get<double>(), 0.75);
  EXPECT_EQ(rows_by_name["fracdouble"]["f"], "0.75");

  ASSERT_TRUE(rows_by_name.contains("integraldouble"));
  EXPECT_DOUBLE_EQ(rows_by_name["integraldouble"]["v"].get<double>(), 50.0);
  EXPECT_EQ(rows_by_name["integraldouble"]["f"], "0x32");

  ASSERT_TRUE(rows_by_name.contains("negdouble"));
  EXPECT_DOUBLE_EQ(rows_by_name["negdouble"]["v"].get<double>(), -3.5);
  EXPECT_EQ(rows_by_name["negdouble"]["f"], "-3.5");

  ASSERT_TRUE(rows_by_name.contains("negintegraldouble"));
  EXPECT_DOUBLE_EQ(rows_by_name["negintegraldouble"]["v"].get<double>(), -5.0);
  EXPECT_EQ(rows_by_name["negintegraldouble"]["f"], "-5");

  ASSERT_TRUE(rows_by_name.contains("overflowdouble"));
  EXPECT_DOUBLE_EQ(rows_by_name["overflowdouble"]["v"].get<double>(), 0x1p64);
  EXPECT_EQ(rows_by_name["overflowdouble"]["f"], "1.84467440737096e+19");

  ASSERT_TRUE(rows_by_name.contains("negint"));
  EXPECT_DOUBLE_EQ(rows_by_name["negint"]["v"].get<double>(), -42.0);
  EXPECT_EQ(rows_by_name["negint"]["f"], "-42");

  ASSERT_TRUE(rows_by_name.contains("posint"));
  EXPECT_DOUBLE_EQ(rows_by_name["posint"]["v"].get<double>(), 42.0);
  EXPECT_EQ(rows_by_name["posint"]["f"], "0x2a");

  ASSERT_TRUE(rows_by_name.contains("nandouble"));
  EXPECT_TRUE(rows_by_name["nandouble"]["v"].is_null());
  EXPECT_EQ(rows_by_name["nandouble"]["f"], "N/A");

  ASSERT_TRUE(rows_by_name.contains("infdouble"));
  EXPECT_TRUE(rows_by_name["infdouble"]["v"].is_null());
  EXPECT_EQ(rows_by_name["infdouble"]["f"], "N/A");

  ASSERT_TRUE(rows_by_name.contains("neginfdouble"));
  EXPECT_TRUE(rows_by_name["neginfdouble"]["v"].is_null());
  EXPECT_EQ(rows_by_name["neginfdouble"]["f"], "N/A");

  ASSERT_TRUE(rows_by_name.contains("metadatacounter"));
  EXPECT_DOUBLE_EQ(rows_by_name["metadatacounter"]["v"].get<double>(), 12.5);
  EXPECT_EQ(rows_by_name["metadatacounter"]["f"], "12.5");

  // With show_zeros=true, zero double and zero int64 counters are included,
  // while non-numeric and missing counter values remain skipped.
  absl::StatusOr<std::string> with_zeros =
      ConvertMultiXSpacesToPerfCounters(snapshot, {{"show_zeros", true}});
  ASSERT_TRUE(with_zeros.ok());
  const nlohmann::json parsed_with_zeros = nlohmann::json::parse(*with_zeros);
  absl::flat_hash_map<std::string, nlohmann::json> with_zeros_by_name =
      CellByCounterName(parsed_with_zeros, kValueColumnIndex);
  EXPECT_FALSE(with_zeros_by_name.contains("nonnumericcounter"));
  EXPECT_FALSE(with_zeros_by_name.contains("missingvaluecounter"));
  ASSERT_TRUE(with_zeros_by_name.contains("zerodouble"));
  EXPECT_DOUBLE_EQ(with_zeros_by_name["zerodouble"]["v"].get<double>(), 0.0);
  EXPECT_EQ(with_zeros_by_name["zerodouble"]["f"], "0x0");
  ASSERT_TRUE(with_zeros_by_name.contains("zeroint"));
  EXPECT_DOUBLE_EQ(with_zeros_by_name["zeroint"]["v"].get<double>(), 0.0);
  EXPECT_EQ(with_zeros_by_name["zeroint"]["f"], "0x0");
}

TEST(XPlaneToPerfCountersTest, FallsBackToPlaneNameOrdinalWhenChipIdMissing) {
  auto xspace = std::make_unique<XSpace>();
  auto add_chipless_plane = [&](absl::string_view plane_name,
                                absl::string_view counter_name, uint64_t val) {
    XPlaneBuilder plane(xspace->add_planes());
    plane.SetName(plane_name);
    XLineBuilder line = plane.GetOrCreateLine(0);
    line.SetName("Stream");
    XEventBuilder ev =
        line.AddEvent(*plane.GetOrCreateEventMetadata(counter_name));
    ev.AddStatValue(
        *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kCounterValue)),
        val);
  };

  add_chipless_plane(absl::StrCat(tsl::profiler::kTpuPlanePrefix, "1"),
                     "TpuCounter", 10ULL);
  add_chipless_plane(absl::StrCat(tsl::profiler::kGpuPlanePrefix, "2"),
                     "GpuCounter", 20ULL);
  add_chipless_plane(absl::StrCat(tsl::profiler::kTpuPlanePrefix, "-1"),
                     "NegOrdinalCounter", 30ULL);
  add_chipless_plane(absl::StrCat(tsl::profiler::kTpuPlanePrefix, "bad"),
                     "BadOrdinalCounter", 40ULL);

  SessionSnapshot snapshot = CreateSingleXSpaceSnapshot(std::move(xspace));
  absl::StatusOr<std::string> result =
      ConvertMultiXSpacesToPerfCounters(snapshot);
  ASSERT_TRUE(result.ok());

  const nlohmann::json parsed = nlohmann::json::parse(*result);
  ASSERT_EQ(parsed["rows"].size(), 2);
  absl::flat_hash_map<std::string, int64_t> chip_by_counter =
      ChipIdByCounterName(parsed);
  EXPECT_EQ(chip_by_counter["tpucounter"], 1);
  EXPECT_EQ(chip_by_counter["gpucounter"], 2);
}

TEST(XPlaneToPerfCountersTest, PrefersGlobalChipIdOverDeviceIdAndPlaneOrdinal) {
  auto xspace = std::make_unique<XSpace>();
  {
    XPlaneBuilder plane(xspace->add_planes());
    plane.SetName(absl::StrCat(tsl::profiler::kTpuPlanePrefix, "0"));
    plane.AddStatValue(
        *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kDeviceId)), 3);
    plane.AddStatValue(
        *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kGlobalChipId)),
        7);
    XLineBuilder line = plane.GetOrCreateLine(0);
    line.SetName("Stream");
    XEventBuilder ev =
        line.AddEvent(*plane.GetOrCreateEventMetadata("GlobalWinsCounter"));
    ev.AddStatValue(
        *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kCounterValue)),
        11ULL);
  }
  {
    XPlaneBuilder plane(xspace->add_planes());
    plane.SetName(absl::StrCat(tsl::profiler::kTpuPlanePrefix, "1"));
    plane.AddStatValue(
        *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kGlobalChipId)),
        9);
    plane.AddStatValue(
        *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kDeviceId)), 5);
    XLineBuilder line = plane.GetOrCreateLine(0);
    line.SetName("Stream");
    XEventBuilder ev = line.AddEvent(
        *plane.GetOrCreateEventMetadata("GlobalFirstWinsCounter"));
    ev.AddStatValue(
        *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kCounterValue)),
        33ULL);
  }
  {
    XPlaneBuilder plane(xspace->add_planes());
    plane.SetName(absl::StrCat(tsl::profiler::kTpuPlanePrefix, "0"));
    plane.AddStatValue(
        *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kDeviceId)), 4);
    XLineBuilder line = plane.GetOrCreateLine(0);
    line.SetName("Stream");
    XEventBuilder ev =
        line.AddEvent(*plane.GetOrCreateEventMetadata("DeviceWinsCounter"));
    ev.AddStatValue(
        *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kCounterValue)),
        22ULL);
  }

  SessionSnapshot snapshot = CreateSingleXSpaceSnapshot(std::move(xspace));
  absl::StatusOr<std::string> result =
      ConvertMultiXSpacesToPerfCounters(snapshot);
  ASSERT_TRUE(result.ok());

  const nlohmann::json parsed = nlohmann::json::parse(*result);
  ASSERT_EQ(parsed["rows"].size(), 3);
  absl::flat_hash_map<std::string, int64_t> chip_by_counter =
      ChipIdByCounterName(parsed);
  EXPECT_EQ(chip_by_counter["globalwinscounter"], 7);
  EXPECT_EQ(chip_by_counter["globalfirstwinscounter"], 9);
  EXPECT_EQ(chip_by_counter["devicewinscounter"], 4);
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
