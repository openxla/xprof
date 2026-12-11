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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/platform/cpu_info.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/event_utils.h"
#include "xprof/convert/events_db/parse_task_runner.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/executor.h"
#include "xprof/convert/executor_factory.h"
#include "xprof/convert/file_utils.h"

namespace xprof::events_db {

namespace {

constexpr absl::string_view kPerfCounterDevice = "device";
constexpr absl::string_view kPerfCounterName = "counter_name";
constexpr absl::string_view kPerfCounterTimestampNs = "timestamp_ns";
constexpr absl::string_view kPerfCounterSelfTimeNs = "self_time_ns";
constexpr absl::string_view kPerfCounterDoubleValue = "double_value";
constexpr absl::string_view kPerfCounterUint64Value = "uint64_value";
constexpr absl::string_view kPerfCounterInt64Value = "int64_value";
constexpr absl::string_view kPerfCounterUnit = "unit";

}  // namespace

namespace internal {

static_assert(std::is_trivially_destructible_v<PerfCounterFieldIndices>);
static_assert(std::is_trivially_copyable_v<PerfCounterFieldIndices>);

PerfCounterFieldIndices::PerfCounterFieldIndices(Schema& schema) {
  schema.Register(device, kPerfCounterDevice);
  schema.Register(counter_name, kPerfCounterName);
  schema.Register(timestamp_ns, kPerfCounterTimestampNs);
  schema.Register(self_time_ns, kPerfCounterSelfTimeNs);
  schema.Register(double_value, kPerfCounterDoubleValue);
  schema.Register(uint64_value, kPerfCounterUint64Value);
  schema.Register(int64_value, kPerfCounterInt64Value);
  schema.Register(unit, kPerfCounterUnit);
}

}  // namespace internal

namespace {

std::optional<std::string> ResolveDeviceName(
    const tensorflow::profiler::XPlane& plane,
    const PerfCounterParseOptions& options) {
  const absl::string_view plane_name = plane.name();
  for (const PerfCounterParseOptions::ExtraPlane& extra :
       options.extra_planes) {
    if (plane_name == extra.plane_name) {
      return extra.device_name;
    }
  }
  switch (internal::ClassifyPlane(plane_name)) {
    case internal::PlaneKind::kHost:
      return std::string("cpu");
    case internal::PlaneKind::kGpu:
      return absl::StrCat("gpu:", plane.id());
    case internal::PlaneKind::kTpu:
      return std::string(internal::GetTpuDeviceName(plane_name));
    case internal::PlaneKind::kCustom:
    case internal::PlaneKind::kIgnored:
      break;
  }
  return std::nullopt;
}

bool PlaneHasCounterLine(const tensorflow::profiler::XPlane& plane) {
  for (const tensorflow::profiler::XLine& line : plane.lines()) {
    if (line.name() == tsl::profiler::kCounterEventsLineName &&
        !line.events().empty()) {
      return true;
    }
  }
  return false;
}

absl::StatusOr<ParseStatus> ParsePlanePerfCounters(
    const tensorflow::profiler::XPlane& plane, absl::string_view device_name,
    const internal::PerfCounterFieldIndices& indices,
    RecordConsumerRef consumer) {
  const tsl::profiler::XPlaneVisitor visitor(&plane);
  Record record;

  for (const tensorflow::profiler::XLine& raw_line : plane.lines()) {
    if (raw_line.name() != tsl::profiler::kCounterEventsLineName) continue;
    const tsl::profiler::XLineVisitor line(&visitor, &raw_line);
    for (const tensorflow::profiler::XEvent& raw_event : raw_line.events()) {
      const tsl::profiler::XEventVisitor event(&visitor, &raw_line, &raw_event);
      const absl::string_view counter_name = event.Name();
      if (counter_name.empty()) {
        LOG_FIRST_N(WARNING, 10)
            << "Counter name is empty for an event on line: " << line.Name();
        continue;
      }
      const int64_t timestamp_ns = event.TimestampNs();
      const double self_time_ns = static_cast<double>(event.DurationNs());
      for (const tensorflow::profiler::XStat& raw_stat : raw_event.stats()) {
        const tsl::profiler::XStatVisitor stat(&visitor, &raw_stat);
        record.clear();
        record[indices.device] = device_name;
        record[indices.counter_name] = counter_name;
        record[indices.timestamp_ns] = timestamp_ns;
        record[indices.self_time_ns] = self_time_ns;
        switch (stat.ValueCase()) {
          case tensorflow::profiler::XStat::kDoubleValue:
            record[indices.double_value] = stat.DoubleValue();
            break;
          case tensorflow::profiler::XStat::kInt64Value:
            record[indices.int64_value] = stat.IntValue();
            break;
          case tensorflow::profiler::XStat::kUint64Value:
            record[indices.uint64_value] = stat.UintValue();
            break;
          default:
            break;
        }
        record[indices.unit] = stat.Name();
        const absl::StatusOr<StepControl> step = consumer.Consume(record);
        if (!step.ok()) return step.status();
        if (*step == StepControl::kStop) return ParseStatus::kStoppedEarly;
      }
    }
  }
  return ParseStatus::kComplete;
}

absl::StatusOr<ParseStatus> ParsePerfCountersImpl(
    const tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer, const PerfCounterParseOptions& options,
    const tensorflow::profiler::ExecutorFactoryRef* custom_executor_factory) {
  const internal::PerfCounterFieldIndices indices(schema);
  if (!indices.AllValid()) {
    return absl::ResourceExhaustedError(
        "Schema max_field_count exceeded while registering performance counter "
        "fields.");
  }

  std::vector<internal::ParseTask> tasks;
  for (const tensorflow::profiler::XPlane& plane : xspace.planes()) {
    std::optional<std::string> device_name = ResolveDeviceName(plane, options);
    if (!device_name.has_value() || !PlaneHasCounterLine(plane)) continue;
    tasks.push_back([&plane, device_name = std::move(*device_name),
                     indices](RecordConsumerRef ref) {
      return ParsePlanePerfCounters(plane, device_name, indices, ref);
    });
  }

  std::unique_ptr<tensorflow::profiler::Executor> executor;
  if (custom_executor_factory != nullptr) {
    executor = (*custom_executor_factory)();
    if (executor == nullptr) {
      return absl::InvalidArgumentError("executor_factory returned nullptr.");
    }
  } else if (tasks.size() <= 1) {
    executor = tensorflow::profiler::InlineExecutorFactory();
  } else {
    const int max_threads = std::max(1, tsl::port::MaxParallelism());
    const int num_threads = static_cast<int>(
        std::min<size_t>(tasks.size(), static_cast<size_t>(max_threads)));
    executor = tensorflow::profiler::CreateXprofThreadPoolExecutor(
        "xprof_perf_counter_executor", num_threads);
  }

  absl::StatusOr<ParseStatus> result =
      internal::RunParseTasks(*executor, consumer, tasks);
  TF_RETURN_IF_ERROR(consumer.Finalize(result));
  return result;
}

}  // namespace

std::vector<ColumnSpec> PerfCounterColumns(Schema& schema) {
  const internal::PerfCounterFieldIndices indices(schema);
  return {
      ColumnSpec(indices.device, kPerfCounterDevice),
      ColumnSpec(indices.counter_name, kPerfCounterName),
      ColumnSpec(indices.timestamp_ns, kPerfCounterTimestampNs),
      ColumnSpec(indices.self_time_ns, kPerfCounterSelfTimeNs),
      ColumnSpec(indices.double_value, kPerfCounterDoubleValue),
      ColumnSpec(indices.uint64_value, kPerfCounterUint64Value),
      ColumnSpec(indices.int64_value, kPerfCounterInt64Value),
      ColumnSpec(indices.unit, kPerfCounterUnit),
  };
}

bool HasPerfCounterEvents(const tensorflow::profiler::XSpace& xspace,
                          const PerfCounterParseOptions& options) {
  for (const tensorflow::profiler::XPlane& plane : xspace.planes()) {
    if (!ResolveDeviceName(plane, options).has_value()) continue;
    if (PlaneHasCounterLine(plane)) return true;
  }
  return false;
}

absl::StatusOr<ParseStatus> ParsePerfCounters(
    const tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer, const PerfCounterParseOptions& options) {
  return ParsePerfCountersImpl(xspace, schema, consumer, options,
                               /*custom_executor_factory=*/nullptr);
}

absl::StatusOr<ParseStatus> ParsePerfCounters(
    const tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer, const PerfCounterParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory) {
  return ParsePerfCountersImpl(xspace, schema, consumer, options,
                               &executor_factory);
}

absl::StatusOr<ParseStatus> ParsePerfCounters(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    const PerfCounterParseOptions& options) {
  tensorflow::profiler::XSpace xspace;
  TF_RETURN_IF_ERROR(xprof::ReadBinaryProto(file_path, &xspace));
  return ParsePerfCountersImpl(xspace, schema, consumer, options,
                               /*custom_executor_factory=*/nullptr);
}

absl::StatusOr<ParseStatus> ParsePerfCounters(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    const PerfCounterParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory) {
  tensorflow::profiler::XSpace xspace;
  TF_RETURN_IF_ERROR(xprof::ReadBinaryProto(file_path, &xspace));
  return ParsePerfCountersImpl(xspace, schema, consumer, options,
                               &executor_factory);
}

}  // namespace xprof::events_db
