/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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

#include "xprof/convert/events_db/perf_counter_parser.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "arrow/api.h"  // from @arrow
#include "arrow/io/api.h"  // from @arrow  // IWYU pragma: keep
#include "parquet/arrow/reader.h"  // from @arrow
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/arrow_utils.h"
#include "xprof/convert/events_db/parquet_record_consumer.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/executor.h"
#include "xprof/convert/executor_factory.h"
#include "xprof/convert/file_utils.h"

namespace xprof::events_db {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;
using ::xprof::events_db::internal::PerfCounterFieldIndices;

struct CounterRow {
  std::string device;
  std::string counter_name;
  int64_t timestamp_ns = 0;
  double self_time_ns = 0.0;
  std::optional<double> double_value;
  std::optional<uint64_t> uint64_value;
  std::optional<int64_t> int64_value;
  std::string unit;

  bool operator==(const CounterRow& other) const {
    return device == other.device && counter_name == other.counter_name &&
           timestamp_ns == other.timestamp_ns &&
           self_time_ns == other.self_time_ns &&
           double_value == other.double_value &&
           uint64_value == other.uint64_value &&
           int64_value == other.int64_value && unit == other.unit;
  }
};

class RowCollector {
 public:
  explicit RowCollector(const PerfCounterFieldIndices& indices)
      : indices_(indices) {}

  absl::StatusOr<StepControl> Consume(Record& record) {
    CounterRow row;
    if (const auto* v = record.TryGet(indices_.device)) row.device = *v;
    if (const auto* v = record.TryGet(indices_.counter_name)) {
      row.counter_name = *v;
    }
    if (const auto* v = record.TryGet(indices_.timestamp_ns)) {
      row.timestamp_ns = *v;
    }
    if (const auto* v = record.TryGet(indices_.self_time_ns)) {
      row.self_time_ns = *v;
    }
    if (const auto* v = record.TryGet(indices_.double_value)) {
      row.double_value = *v;
    }
    if (const auto* v = record.TryGet(indices_.uint64_value)) {
      row.uint64_value = *v;
    }
    if (const auto* v = record.TryGet(indices_.int64_value)) {
      row.int64_value = *v;
    }
    if (const auto* v = record.TryGet(indices_.unit)) row.unit = *v;

    absl::MutexLock lock(mu_);
    rows_.push_back(std::move(row));
    return StepControl::kContinue;
  }

  absl::Status Finalize(const absl::StatusOr<ParseStatus>& result) {
    absl::MutexLock lock(mu_);
    ++finalize_calls_;
    last_finalize_result_ = result;
    return absl::OkStatus();
  }

  std::vector<CounterRow> rows() const {
    absl::MutexLock lock(mu_);
    return rows_;
  }

  int finalize_calls() const {
    absl::MutexLock lock(mu_);
    return finalize_calls_;
  }

  std::optional<absl::StatusOr<ParseStatus>> last_finalize_result() const {
    absl::MutexLock lock(mu_);
    return last_finalize_result_;
  }

 private:
  PerfCounterFieldIndices indices_;
  mutable absl::Mutex mu_;
  std::vector<CounterRow> rows_;
  int finalize_calls_ = 0;
  std::optional<absl::StatusOr<ParseStatus>> last_finalize_result_;
};

void AddDoubleCounter(tensorflow::profiler::XPlane* plane,
                      absl::string_view counter_name, int64_t timestamp_ns,
                      int64_t duration_ns, absl::string_view unit,
                      double value) {
  tsl::profiler::XPlaneBuilder builder(plane);
  tsl::profiler::XLineBuilder line = builder.GetOrCreateLine(100);
  line.SetName(tsl::profiler::kCounterEventsLineName);
  line.SetTimestampNs(0);
  tsl::profiler::XEventBuilder event =
      line.AddEvent(*builder.GetOrCreateEventMetadata(counter_name));
  event.SetTimestampNs(timestamp_ns);
  event.SetDurationNs(duration_ns);
  event.AddStatValue(*builder.GetOrCreateStatMetadata(unit), value);
}

absl::StatusOr<std::shared_ptr<arrow::Table>> ReadParquetFile(
    absl::string_view file_path) {
  TF_ASSIGN_OR_RETURN(
      std::shared_ptr<arrow::io::ReadableFile>  // NOLINT(misc-include-cleaner)
          infile,
      internal::ToAbslStatusOr(
          arrow::io::ReadableFile::Open(  // NOLINT(misc-include-cleaner)
              std::string(file_path))));
  TF_ASSIGN_OR_RETURN(std::unique_ptr<parquet::arrow::FileReader> reader,
                      internal::ToAbslStatusOr(parquet::arrow::OpenFile(
                          infile, arrow::default_memory_pool())));
  std::shared_ptr<arrow::Table> table;
  TF_RETURN_IF_ERROR(internal::ToAbslStatus(reader->ReadTable(&table)));
  return table;
}

TEST(PerfCounterParserTest, PerfCounterColumnsHasEightFields) {
  Schema counter_schema;
  const std::vector<ColumnSpec> cols = PerfCounterColumns(counter_schema);
  EXPECT_EQ(counter_schema.size(), 8);

  const PerfCounterFieldIndices indices(counter_schema);
  EXPECT_THAT(
      cols,
      ElementsAre(
          ColumnSpec(indices.device.untyped(), "device", FieldType::kString),
          ColumnSpec(indices.counter_name.untyped(), "counter_name",
                     FieldType::kString),
          ColumnSpec(indices.timestamp_ns.untyped(), "timestamp_ns",
                     FieldType::kInt64),
          ColumnSpec(indices.self_time_ns.untyped(), "self_time_ns",
                     FieldType::kDouble),
          ColumnSpec(indices.double_value.untyped(), "double_value",
                     FieldType::kDouble),
          ColumnSpec(indices.uint64_value.untyped(), "uint64_value",
                     FieldType::kUint64),
          ColumnSpec(indices.int64_value.untyped(), "int64_value",
                     FieldType::kInt64),
          ColumnSpec(indices.unit.untyped(), "unit", FieldType::kString)));
}

TEST(PerfCounterParserTest, DeviceNamingPerPlaneKind) {
  tensorflow::profiler::XSpace xspace;

  // Host CPU plane.
  auto* host = xspace.add_planes();
  host->set_name(std::string(tsl::profiler::kHostThreadsPlaneName));
  AddDoubleCounter(host, "cpu_util", 100, 10, "pct", 42.5);

  // GPU plane (uses plane id).
  auto* gpu = xspace.add_planes();
  gpu->set_name("/device:GPU:2");
  gpu->set_id(2);
  AddDoubleCounter(gpu, "gpu_power", 200, 20, "W", 250.0);

  // TPU core plane.
  auto* tpu_core = xspace.add_planes();
  tpu_core->set_name("/device:TPU:0");
  AddDoubleCounter(tpu_core, "mxu_util", 300, 30, "pct", 88.0);

  // TPU non-core chip plane.
  auto* tpu_chip = xspace.add_planes();
  tpu_chip->set_name("#Chip 0");
  AddDoubleCounter(tpu_chip, "hbm_bw", 400, 40, "GB/s", 1200.0);

  // Extra caller-specified plane.
  auto* extra = xspace.add_planes();
  extra->set_name("/sensor:Thermal");
  AddDoubleCounter(extra, "board_temp", 500, 50, "C", 61.5);

  PerfCounterParseOptions options;
  options.extra_planes = {{"/sensor:Thermal", "thermal"}};

  EXPECT_TRUE(HasPerfCounterEvents(xspace, options));

  Schema schema;
  const PerfCounterFieldIndices indices(schema);
  RowCollector collector(indices);
  EXPECT_THAT(ParsePerfCounters(xspace, schema, collector, options),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(collector.finalize_calls(), 1);
  EXPECT_THAT(
      collector.rows(),
      UnorderedElementsAre(CounterRow{"cpu", "cpu_util", 100, 10.0, 42.5,
                                      std::nullopt, std::nullopt, "pct"},
                           CounterRow{"gpu:2", "gpu_power", 200, 20.0, 250.0,
                                      std::nullopt, std::nullopt, "W"},
                           CounterRow{"TPU:0", "mxu_util", 300, 30.0, 88.0,
                                      std::nullopt, std::nullopt, "pct"},
                           CounterRow{"#Chip 0", "hbm_bw", 400, 40.0, 1200.0,
                                      std::nullopt, std::nullopt, "GB/s"},
                           CounterRow{"thermal", "board_temp", 500, 50.0, 61.5,
                                      std::nullopt, std::nullopt, "C"}));
}

TEST(PerfCounterParserTest, ExtraPlanesCheckedBeforeBuiltInAndFirstMatchWins) {
  tensorflow::profiler::XSpace xspace;

  auto* host = xspace.add_planes();
  host->set_name(std::string(tsl::profiler::kHostThreadsPlaneName));
  AddDoubleCounter(host, "mem_used", 10, 5, "MB", 512.0);

  auto* custom_sensor = xspace.add_planes();
  custom_sensor->set_name("/custom:Sensors");
  AddDoubleCounter(custom_sensor, "fan_rpm", 20, 0, "rpm", 3000.0);

  PerfCounterParseOptions options;
  options.extra_planes = {
      {std::string(tsl::profiler::kHostThreadsPlaneName), "host_override"},
      {"/custom:Sensors", "first_match"},
      {"/custom:Sensors", "second_match"},
  };

  Schema schema;
  const PerfCounterFieldIndices indices(schema);
  RowCollector collector(indices);
  EXPECT_THAT(ParsePerfCounters(xspace, schema, collector, options),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_THAT(
      collector.rows(),
      UnorderedElementsAre(CounterRow{"host_override", "mem_used", 10, 5.0,
                                      512.0, std::nullopt, std::nullopt, "MB"},
                           CounterRow{"first_match", "fan_rpm", 20, 0.0, 3000.0,
                                      std::nullopt, std::nullopt, "rpm"}));
}

TEST(PerfCounterParserTest, ExtractsAllStatValueCasesAndMultipleStatsPerEvent) {
  tensorflow::profiler::XSpace xspace;
  auto* tpu = xspace.add_planes();
  tpu->set_name("/device:TPU:0");
  tsl::profiler::XPlaneBuilder builder(tpu);
  tsl::profiler::XLineBuilder line = builder.GetOrCreateLine(1);
  line.SetName(tsl::profiler::kCounterEventsLineName);
  line.SetTimestampNs(-1000);

  tsl::profiler::XEventBuilder event =
      line.AddEvent(*builder.GetOrCreateEventMetadata("multi_stat"));
  event.SetTimestampNs(-500);
  event.SetDurationNs(125);
  event.AddStatValue(*builder.GetOrCreateStatMetadata("u_double"), 0.0);
  event.AddStatValue(*builder.GetOrCreateStatMetadata("u_uint64"),
                     uint64_t{18446744073709551615ULL});
  event.AddStatValue(*builder.GetOrCreateStatMetadata("u_int64"), int64_t{-42});
  event.AddStatValue(*builder.GetOrCreateStatMetadata("u_string"),
                     absl::string_view("ignored_value"));

  Schema schema;
  const PerfCounterFieldIndices indices(schema);
  RowCollector collector(indices);
  EXPECT_THAT(ParsePerfCounters(xspace, schema, collector),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_THAT(
      collector.rows(),
      ElementsAre(CounterRow{"TPU:0", "multi_stat", -500, 125.0, 0.0,
                             std::nullopt, std::nullopt, "u_double"},
                  CounterRow{"TPU:0", "multi_stat", -500, 125.0, std::nullopt,
                             uint64_t{18446744073709551615ULL}, std::nullopt,
                             "u_uint64"},
                  CounterRow{"TPU:0", "multi_stat", -500, 125.0, std::nullopt,
                             std::nullopt, int64_t{-42}, "u_int64"},
                  CounterRow{"TPU:0", "multi_stat", -500, 125.0, std::nullopt,
                             std::nullopt, std::nullopt, "u_string"}));
}

TEST(PerfCounterParserTest,
     SkipsEmptyNamesAndIgnoresNonCounterLinesAndCustomPlanes) {
  tensorflow::profiler::XSpace xspace;

  // Selected plane with non-counter line + unnamed counter event + named event.
  auto* host = xspace.add_planes();
  host->set_name(std::string(tsl::profiler::kHostThreadsPlaneName));
  {
    tsl::profiler::XPlaneBuilder builder(host);
    tsl::profiler::XLineBuilder regular_line = builder.GetOrCreateLine(1);
    regular_line.SetName("Thread1");
    tsl::profiler::XEventBuilder regular_event =
        regular_line.AddEvent(*builder.GetOrCreateEventMetadata("work"));
    regular_event.AddStatValue(*builder.GetOrCreateStatMetadata("unit"), 9.0);

    tsl::profiler::XLineBuilder counter_line = builder.GetOrCreateLine(2);
    counter_line.SetName(tsl::profiler::kCounterEventsLineName);
    tsl::profiler::XEventBuilder unnamed =
        counter_line.AddEvent(*builder.GetOrCreateEventMetadata(""));
    unnamed.AddStatValue(*builder.GetOrCreateStatMetadata("u"), 1.0);

    tsl::profiler::XEventBuilder named =
        counter_line.AddEvent(*builder.GetOrCreateEventMetadata("valid_ctr"));
    named.SetTimestampNs(1000);
    named.SetDurationNs(50);
    named.AddStatValue(*builder.GetOrCreateStatMetadata("u"), 7.5);
  }

  // Custom plane with _counters_ line must be ignored unless in extra_planes.
  auto* custom = xspace.add_planes();
  custom->set_name("/device:CUSTOM:0");
  AddDoubleCounter(custom, "custom_ctr", 10, 1, "u", 99.0);

  // Unselected metadata plane with _counters_ line must be ignored.
  auto* metadata = xspace.add_planes();
  metadata->set_name(std::string(tsl::profiler::kMetadataPlaneName));
  AddDoubleCounter(metadata, "meta_ctr", 20, 1, "u", 88.0);

  Schema schema;
  const PerfCounterFieldIndices indices(schema);
  RowCollector collector(indices);
  EXPECT_THAT(ParsePerfCounters(xspace, schema, collector),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_THAT(collector.rows(),
              ElementsAre(CounterRow{"cpu", "valid_ctr", 1000, 50.0, 7.5,
                                     std::nullopt, std::nullopt, "u"}));
}

TEST(PerfCounterParserTest, EmptyProfileAndZeroRecordCounterLineEdgeCases) {
  // Completely empty XSpace.
  {
    tensorflow::profiler::XSpace empty;
    EXPECT_FALSE(HasPerfCounterEvents(empty));
    Schema schema;
    const PerfCounterFieldIndices indices(schema);
    RowCollector collector(indices);
    EXPECT_THAT(ParsePerfCounters(empty, schema, collector),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_THAT(collector.rows(), IsEmpty());
    EXPECT_EQ(collector.finalize_calls(), 1);
  }

  // Selected plane with only non-counter lines: HasPerfCounterEvents is false.
  {
    tensorflow::profiler::XSpace xspace;
    auto* host = xspace.add_planes();
    host->set_name(std::string(tsl::profiler::kHostThreadsPlaneName));
    tsl::profiler::XPlaneBuilder builder(host);
    tsl::profiler::XLineBuilder regular_line = builder.GetOrCreateLine(1);
    regular_line.SetName("Thread1");
    regular_line.AddEvent(*builder.GetOrCreateEventMetadata("work"));

    EXPECT_FALSE(HasPerfCounterEvents(xspace));
  }

  // Unselected planes with non-empty _counters_ lines: HasPerfCounterEvents is
  // false.
  {
    tensorflow::profiler::XSpace xspace;
    auto* custom = xspace.add_planes();
    custom->set_name("/device:CUSTOM:0");
    AddDoubleCounter(custom, "custom_ctr", 10, 1, "u", 1.0);
    auto* metadata = xspace.add_planes();
    metadata->set_name(std::string(tsl::profiler::kMetadataPlaneName));
    AddDoubleCounter(metadata, "meta_ctr", 20, 1, "u", 2.0);

    EXPECT_FALSE(HasPerfCounterEvents(xspace));
  }

  // Selected plane with an empty _counters_ line: HasPerfCounterEvents is
  // false.
  {
    tensorflow::profiler::XSpace xspace;
    auto* tpu = xspace.add_planes();
    tpu->set_name("/device:TPU:0");
    tsl::profiler::XPlaneBuilder builder(tpu);
    tsl::profiler::XLineBuilder counter_line = builder.GetOrCreateLine(1);
    counter_line.SetName(tsl::profiler::kCounterEventsLineName);

    EXPECT_FALSE(HasPerfCounterEvents(xspace));
  }

  // Selected plane with a _counters_ line containing only unnamed or stat-less
  // events: HasPerfCounterEvents is true, yet zero records are produced.
  {
    tensorflow::profiler::XSpace xspace;
    auto* tpu = xspace.add_planes();
    tpu->set_name("/device:TPU:0");
    tsl::profiler::XPlaneBuilder builder(tpu);
    tsl::profiler::XLineBuilder line = builder.GetOrCreateLine(1);
    line.SetName(tsl::profiler::kCounterEventsLineName);

    // Event 1: empty name with a stat.
    tsl::profiler::XEventBuilder unnamed =
        line.AddEvent(*builder.GetOrCreateEventMetadata(""));
    unnamed.AddStatValue(*builder.GetOrCreateStatMetadata("u"), 1.0);

    // Event 2: non-empty name with zero stats.
    line.AddEvent(*builder.GetOrCreateEventMetadata("statless_counter"));

    EXPECT_TRUE(HasPerfCounterEvents(xspace));
    Schema schema;
    const PerfCounterFieldIndices indices(schema);
    RowCollector collector(indices);
    EXPECT_THAT(ParsePerfCounters(xspace, schema, collector),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_THAT(collector.rows(), IsEmpty());
    EXPECT_EQ(collector.finalize_calls(), 1);
  }
}

TEST(PerfCounterParserTest, EarlyStopErrorPropagationAndNullExecutor) {
  tensorflow::profiler::XSpace xspace;
  auto* tpu = xspace.add_planes();
  tpu->set_name("/device:TPU:0");
  AddDoubleCounter(tpu, "c1", 10, 1, "u", 1.0);
  AddDoubleCounter(tpu, "c2", 20, 1, "u", 2.0);
  AddDoubleCounter(tpu, "c3", 30, 1, "u", 3.0);

  // Early stop after first record.
  {
    Schema schema;
    std::atomic<int> seen{0};
    std::optional<absl::StatusOr<ParseStatus>> finalized;
    struct StopConsumer {
      std::atomic<int>& seen;
      std::optional<absl::StatusOr<ParseStatus>>& finalized;
      absl::StatusOr<StepControl> Consume(Record&) {
        seen.fetch_add(1);
        return StepControl::kStop;
      }
      absl::Status Finalize(const absl::StatusOr<ParseStatus>& result) {
        finalized = result;
        return absl::OkStatus();
      }
    } consumer{seen, finalized};

    EXPECT_THAT(ParsePerfCounters(xspace, schema, consumer, /*options=*/{},
                                  tensorflow::profiler::InlineExecutorFactory),
                IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
    EXPECT_EQ(seen.load(), 1);
    ASSERT_TRUE(finalized.has_value());
    EXPECT_THAT(*finalized, IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
  }

  // Error propagation from Consume.
  {
    Schema schema;
    std::optional<absl::StatusOr<ParseStatus>> finalized;
    struct FailingConsumer {
      std::optional<absl::StatusOr<ParseStatus>>& finalized;
      absl::StatusOr<StepControl> Consume(Record&) {
        return absl::InternalError("boom");
      }
      absl::Status Finalize(const absl::StatusOr<ParseStatus>& result) {
        finalized = result;
        return absl::OkStatus();
      }
    } consumer{finalized};

    EXPECT_THAT(ParsePerfCounters(xspace, schema, consumer, /*options=*/{},
                                  tensorflow::profiler::InlineExecutorFactory),
                StatusIs(absl::StatusCode::kInternal, "boom"));
    ASSERT_TRUE(finalized.has_value());
    EXPECT_THAT(*finalized, StatusIs(absl::StatusCode::kInternal, "boom"));
  }

  // Error propagation from Finalize.
  {
    Schema schema;
    struct FailingFinalizeConsumer {
      absl::StatusOr<StepControl> Consume(Record&) {
        return StepControl::kContinue;
      }
      absl::Status Finalize(const absl::StatusOr<ParseStatus>&) {
        return absl::DataLossError("finalize failed");
      }
    } consumer;

    EXPECT_THAT(ParsePerfCounters(xspace, schema, consumer, /*options=*/{},
                                  tensorflow::profiler::InlineExecutorFactory),
                StatusIs(absl::StatusCode::kDataLoss, "finalize failed"));
  }

  // Custom executor_factory is always invoked even for <= 1 counter plane.
  {
    Schema schema;
    int factory_calls = 0;
    auto counting_factory =
        [&]() -> std::unique_ptr<tensorflow::profiler::Executor> {
      ++factory_calls;
      return tensorflow::profiler::InlineExecutorFactory();
    };
    auto noop = [](Record&) -> absl::StatusOr<StepControl> {
      return StepControl::kContinue;
    };
    EXPECT_THAT(ParsePerfCounters(xspace, schema, noop, /*options=*/{},
                                  counting_factory),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(factory_calls, 1);

    tensorflow::profiler::XSpace empty;
    EXPECT_THAT(ParsePerfCounters(empty, schema, noop, /*options=*/{},
                                  counting_factory),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(factory_calls, 2);
  }
  // Default overload runs inline on the calling thread when at most one plane
  // has counters, even if other selected planes without counters are present.
  {
    tensorflow::profiler::XSpace single_counter_plane = xspace;
    auto* host_no_counters = single_counter_plane.add_planes();
    host_no_counters->set_name(std::string(tsl::profiler::kHostThreadsPlaneName));
    tsl::profiler::XPlaneBuilder host_builder(host_no_counters);
    tsl::profiler::XLineBuilder thread_line = host_builder.GetOrCreateLine(1);
    thread_line.SetName("Thread1");
    thread_line.AddEvent(*host_builder.GetOrCreateEventMetadata("work"));

    Schema schema;
    const int64_t caller_thread = tsl::Env::Default()->GetCurrentThreadId();
    std::optional<int64_t> consumer_thread;
    auto capture_thread = [&](Record&) -> absl::StatusOr<StepControl> {
      consumer_thread = tsl::Env::Default()->GetCurrentThreadId();
      return StepControl::kContinue;
    };
    EXPECT_THAT(
        ParsePerfCounters(single_counter_plane, schema, capture_thread),
        IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(consumer_thread, caller_thread);
  }
  // Null executor_factory.
  {
    Schema schema;
    const PerfCounterFieldIndices indices(schema);
    RowCollector collector(indices);
    auto null_factory =
        []() -> std::unique_ptr<tensorflow::profiler::Executor> {
      return nullptr;
    };
    EXPECT_THAT(ParsePerfCounters(xspace, schema, collector, /*options=*/{},
                                  null_factory),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // Schema without enough capacity to register all performance counter fields.
  {
    Schema small_schema(/*max_field_count=*/2);
    auto noop = [](Record&) -> absl::StatusOr<StepControl> {
      return StepControl::kContinue;
    };
    EXPECT_THAT(ParsePerfCounters(xspace, small_schema, noop),
                StatusIs(absl::StatusCode::kResourceExhausted));
  }
}

TEST(PerfCounterParserTest, FilePathOverloadParsesAndHandlesMissingFile) {
  tensorflow::profiler::XSpace xspace;
  auto* gpu = xspace.add_planes();
  gpu->set_name("/device:GPU:0");
  gpu->set_id(0);
  AddDoubleCounter(gpu, "sm_clock", 1000, 10, "MHz", 1500.0);

  const std::string file_path =
      tsl::io::JoinPath(testing::TempDir(), "perf_counter_test.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(file_path, xspace));

  Schema schema;
  const PerfCounterFieldIndices indices(schema);
  RowCollector collector(indices);
  EXPECT_THAT(ParsePerfCounters(file_path, schema, collector),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_THAT(collector.rows(),
              ElementsAre(CounterRow{"gpu:0", "sm_clock", 1000, 10.0, 1500.0,
                                     std::nullopt, std::nullopt, "MHz"}));

  // Custom executor_factory overload.
  {
    Schema custom_schema;
    const PerfCounterFieldIndices custom_indices(custom_schema);
    RowCollector custom_collector(custom_indices);
    int factory_calls = 0;
    auto counting_factory =
        [&]() -> std::unique_ptr<tensorflow::profiler::Executor> {
      ++factory_calls;
      return tensorflow::profiler::InlineExecutorFactory();
    };
    EXPECT_THAT(ParsePerfCounters(file_path, custom_schema, custom_collector,
                                  /*options=*/{}, counting_factory),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(factory_calls, 1);
    EXPECT_THAT(custom_collector.rows(),
                ElementsAre(CounterRow{"gpu:0", "sm_clock", 1000, 10.0, 1500.0,
                                       std::nullopt, std::nullopt, "MHz"}));
  }

  Schema missing_schema;
  const PerfCounterFieldIndices missing_indices(missing_schema);
  RowCollector missing_collector(missing_indices);
  EXPECT_THAT(ParsePerfCounters("/nonexistent/path/missing.xplane.pb",
                                missing_schema, missing_collector),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(PerfCounterParserTest,
     TwoProfilesStreamedIntoOneParquetConsumerWithWithoutFinalize) {
  tensorflow::profiler::XSpace host_a;
  auto* tpu_a = host_a.add_planes();
  tpu_a->set_name("/device:TPU:0");
  AddDoubleCounter(tpu_a, "power", 100, 10, "W", 200.0);

  tensorflow::profiler::XSpace host_b;
  auto* tpu_b = host_b.add_planes();
  tpu_b->set_name("/device:TPU:1");
  AddDoubleCounter(tpu_b, "power", 200, 10, "W", 220.0);

  const std::string parquet_path =
      tsl::io::JoinPath(testing::TempDir(), "merged_counters.parquet");
  Schema schema;
  const std::vector<ColumnSpec> columns = PerfCounterColumns(schema);
  ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                       ParquetRecordConsumer::Build(columns, parquet_path));

  EXPECT_THAT(ParsePerfCounters(host_a, schema,
                                RecordConsumerRef(consumer).WithoutFinalize()),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(consumer.record_count(), 1);

  EXPECT_THAT(ParsePerfCounters(host_b, schema,
                                RecordConsumerRef(consumer).WithoutFinalize()),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(consumer.record_count(), 2);

  EXPECT_THAT(consumer.Finalize(ParseStatus::kComplete), IsOk());

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(parquet_path));
  EXPECT_EQ(table->num_rows(), 2);
  ASSERT_EQ(table->num_columns(), 8);
  EXPECT_EQ(table->schema()->field(0)->name(), "device");
  EXPECT_EQ(table->schema()->field(1)->name(), "counter_name");
  EXPECT_EQ(table->schema()->field(2)->name(), "timestamp_ns");
  EXPECT_EQ(table->schema()->field(3)->name(), "self_time_ns");
  EXPECT_EQ(table->schema()->field(4)->name(), "double_value");
  EXPECT_EQ(table->schema()->field(5)->name(), "uint64_value");
  EXPECT_EQ(table->schema()->field(6)->name(), "int64_value");
  EXPECT_EQ(table->schema()->field(7)->name(), "unit");
}

}  // namespace
}  // namespace xprof::events_db
