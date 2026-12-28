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

#include "xprof/convert/events_db/xspace_parser.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/optional_ref.h"
#include "xla/service/hlo.pb.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/profiler/utils/group_events.h"
#include "tsl/platform/cpu_info.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/custom_trace_parser.h"
#include "xprof/convert/events_db/event_utils.h"
#include "xprof/convert/events_db/gpu_trace_parser.h"
#include "xprof/convert/events_db/host_trace_parser.h"
#include "xprof/convert/events_db/parse_task_runner.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/events_db/tpu_trace_parser.h"
#include "xprof/convert/executor.h"
#include "xprof/convert/executor_factory.h"
#include "xprof/convert/file_utils.h"
#include "xprof/utils/hlo_module_map.h"
#include "xprof/utils/hlo_proto_map.h"

namespace xprof::events_db {
namespace {

constexpr absl::string_view kExecutorName = "xprof_xspace_executor";

struct DevicePlane {
  internal::PlaneKind kind;
  const tensorflow::profiler::XPlane* plane;
};

struct ClassifiedPlanes {
  const tensorflow::profiler::XPlane* host_trace = nullptr;
  std::vector<DevicePlane> device_traces;
  std::vector<const tensorflow::profiler::XPlane*> custom_traces;
};

ClassifiedPlanes ClassifyPlanes(const tensorflow::profiler::XSpace& space,
                                const XSpaceParseOptions& options) {
  absl::flat_hash_set<absl::string_view> extra_names;
  if (!options.extra_custom_plane_names.empty()) {
    extra_names.reserve(options.extra_custom_plane_names.size());
    for (const std::string& name : options.extra_custom_plane_names) {
      extra_names.insert(name);
    }
  }

  ClassifiedPlanes result;
  std::vector<const tensorflow::profiler::XPlane*> extra_custom_traces;
  for (const tensorflow::profiler::XPlane& plane : space.planes()) {
    if (!extra_names.empty() && extra_names.contains(plane.name())) {
      extra_custom_traces.push_back(&plane);
      continue;
    }
    const internal::PlaneKind kind = internal::ClassifyPlane(plane.name());
    switch (kind) {
      case internal::PlaneKind::kHost:
        result.host_trace = &plane;
        break;
      case internal::PlaneKind::kCustom:
        result.custom_traces.push_back(&plane);
        break;
      case internal::PlaneKind::kGpu:
      case internal::PlaneKind::kTpu:
        result.device_traces.push_back(DevicePlane{kind, &plane});
        break;
      case internal::PlaneKind::kIgnored:
        break;
    }
  }
  result.custom_traces.insert(result.custom_traces.end(),
                              extra_custom_traces.begin(),
                              extra_custom_traces.end());
  return result;
}

tsl::profiler::GroupMetadataMap BuildGroupMetadataMap(
    tensorflow::profiler::XSpace& space) {
  tsl::profiler::EventForest event_forest;
  tsl::profiler::GroupTfEvents(&space, &event_forest);
  return event_forest.GetGroupMetadataMap();
}

tensorflow::profiler::HloModuleMap BuildHloModuleMap(
    const tensorflow::profiler::XSpace& space) {
  tensorflow::profiler::HloModuleMap hlo_module_map;
  absl::flat_hash_map<uint64_t, std::unique_ptr<xla::HloProto>> hlo_protos =
      tensorflow::profiler::ParseHloProtosFromXSpace(space);
  for (const auto& [program_id, hlo_proto] : hlo_protos) {
    tensorflow::profiler::AddHloProto(hlo_module_map, program_id, *hlo_proto,
                                      /*cost_analysis=*/nullptr);
  }
  return hlo_module_map;
}

absl::StatusOr<ParseStatus> ParseDeviceTrace(
    const DevicePlane& device_plane,
    const tensorflow::profiler::HloModuleMap& hlo_module_map,
    const tsl::profiler::GroupMetadataMap& group_metadata_map,
    const internal::FieldIndices& indices, RecordConsumerRef consumer) {
  switch (device_plane.kind) {
    case internal::PlaneKind::kGpu:
      return internal::ParseGpuTrace(*device_plane.plane, hlo_module_map,
                                     group_metadata_map, indices, consumer);
    case internal::PlaneKind::kTpu:
      return internal::ParseTpuTrace(*device_plane.plane, hlo_module_map,
                                     indices, consumer);
    case internal::PlaneKind::kHost:
    case internal::PlaneKind::kCustom:
    case internal::PlaneKind::kIgnored:
      break;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Unsupported or unexpected device type for device plane: ",
      device_plane.plane->name()));
}

// Returns the executor for `task_count` plane tasks, preferring
// `custom_executor_factory` when provided and running inline for `<= 1` task.
absl::StatusOr<std::unique_ptr<tensorflow::profiler::Executor>> CreateExecutor(
    size_t task_count,
    const tensorflow::profiler::ExecutorFactoryRef* custom_executor_factory) {
  if (custom_executor_factory != nullptr) {
    std::unique_ptr<tensorflow::profiler::Executor> executor =
        (*custom_executor_factory)();
    if (executor == nullptr) {
      return absl::InvalidArgumentError("executor_factory returned nullptr.");
    }
    return executor;
  }
  if (task_count <= 1) {
    return tensorflow::profiler::InlineExecutorFactory();
  }
  const int max_threads = std::max(1, tsl::port::MaxParallelism());
  const int num_threads = static_cast<int>(
      std::min<size_t>(task_count, static_cast<size_t>(max_threads)));
  return tensorflow::profiler::CreateXprofThreadPoolExecutor(kExecutorName,
                                                             num_threads);
}

absl::StatusOr<ParseStatus> ParseXSpaceImpl(
    const tensorflow::profiler::XSpace& xspace,
    const tsl::profiler::GroupMetadataMap& group_metadata_map, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    const XSpaceParseOptions& options,
    const tensorflow::profiler::ExecutorFactoryRef* custom_executor_factory) {
  const internal::FieldIndices indices(schema);
  const ClassifiedPlanes planes = ClassifyPlanes(xspace, options);

  const tensorflow::profiler::HloModuleMap local_hlo_map =
      hlo_module_map.has_value() ? tensorflow::profiler::HloModuleMap()
                                 : BuildHloModuleMap(xspace);
  const tensorflow::profiler::HloModuleMap& active_hlo_map =
      hlo_module_map.has_value() ? *hlo_module_map : local_hlo_map;

  std::vector<internal::ParseTask> tasks;
  tasks.reserve((planes.host_trace != nullptr ? 1 : 0) +
                planes.custom_traces.size() + planes.device_traces.size());

  if (planes.host_trace != nullptr) {
    tasks.push_back([&](RecordConsumerRef ref) {
      return internal::ParseHostTrace(*planes.host_trace, group_metadata_map,
                                      indices, ref);
    });
  }

  for (const tensorflow::profiler::XPlane* plane : planes.custom_traces) {
    tasks.push_back([&, plane](RecordConsumerRef ref) {
      return internal::ParseCustomTrace(*plane, indices, ref);
    });
  }

  for (const DevicePlane& device_plane : planes.device_traces) {
    tasks.push_back([&, device_plane](RecordConsumerRef ref) {
      return ParseDeviceTrace(device_plane, active_hlo_map, group_metadata_map,
                              indices, ref);
    });
  }

  absl::StatusOr<std::unique_ptr<tensorflow::profiler::Executor>> executor =
      CreateExecutor(tasks.size(), custom_executor_factory);
  if (!executor.ok()) {
    return executor.status();
  }

  absl::StatusOr<ParseStatus> result =
      internal::RunParseTasks(**executor, consumer, tasks);
  TF_RETURN_IF_ERROR(consumer.Finalize(result));
  return result;
}

}  // namespace

std::vector<ColumnSpec> TraceEventColumns(Schema& schema) {
  return internal::TraceEventColumns(internal::FieldIndices(schema));
}

absl::StatusOr<ParseStatus> ParseXSpace(
    const tensorflow::profiler::XSpace& xspace,
    const tsl::profiler::GroupMetadataMap& group_metadata_map, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap>
        hlo_module_map) {
  return ParseXSpaceImpl(xspace, group_metadata_map, schema, consumer,
                         hlo_module_map, XSpaceParseOptions{},
                         /*custom_executor_factory=*/nullptr);
}

absl::StatusOr<ParseStatus> ParseXSpace(
    const tensorflow::profiler::XSpace& xspace,
    const tsl::profiler::GroupMetadataMap& group_metadata_map, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    tensorflow::profiler::ExecutorFactoryRef executor_factory) {
  return ParseXSpaceImpl(xspace, group_metadata_map, schema, consumer,
                         hlo_module_map, XSpaceParseOptions{},
                         &executor_factory);
}

absl::StatusOr<ParseStatus> ParseXSpace(
    const tensorflow::profiler::XSpace& xspace,
    const tsl::profiler::GroupMetadataMap& group_metadata_map, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    const XSpaceParseOptions& options) {
  return ParseXSpaceImpl(xspace, group_metadata_map, schema, consumer,
                         hlo_module_map, options,
                         /*custom_executor_factory=*/nullptr);
}

absl::StatusOr<ParseStatus> ParseXSpace(
    const tensorflow::profiler::XSpace& xspace,
    const tsl::profiler::GroupMetadataMap& group_metadata_map, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    const XSpaceParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory) {
  return ParseXSpaceImpl(xspace, group_metadata_map, schema, consumer,
                         hlo_module_map, options, &executor_factory);
}

absl::StatusOr<ParseStatus> ParseXSpace(
    tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    absl::optional_ref<const tsl::profiler::GroupMetadataMap>
        group_metadata_map) {
  if (group_metadata_map.has_value()) {
    return ParseXSpaceImpl(xspace, *group_metadata_map, schema, consumer,
                           hlo_module_map, XSpaceParseOptions{},
                           /*custom_executor_factory=*/nullptr);
  }
  return ParseXSpaceImpl(xspace, BuildGroupMetadataMap(xspace), schema,
                         consumer, hlo_module_map, XSpaceParseOptions{},
                         /*custom_executor_factory=*/nullptr);
}

absl::StatusOr<ParseStatus> ParseXSpace(
    tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    absl::optional_ref<const tsl::profiler::GroupMetadataMap>
        group_metadata_map,
    tensorflow::profiler::ExecutorFactoryRef executor_factory) {
  if (group_metadata_map.has_value()) {
    return ParseXSpaceImpl(xspace, *group_metadata_map, schema, consumer,
                           hlo_module_map, XSpaceParseOptions{},
                           &executor_factory);
  }
  return ParseXSpaceImpl(xspace, BuildGroupMetadataMap(xspace), schema,
                         consumer, hlo_module_map, XSpaceParseOptions{},
                         &executor_factory);
}

absl::StatusOr<ParseStatus> ParseXSpace(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    absl::optional_ref<const tsl::profiler::GroupMetadataMap>
        group_metadata_map) {
  tensorflow::profiler::XSpace xspace;
  TF_RETURN_IF_ERROR(xprof::ReadBinaryProto(file_path, &xspace));
  return ParseXSpace(xspace, schema, consumer, hlo_module_map,
                     group_metadata_map);
}

absl::StatusOr<ParseStatus> ParseXSpace(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    absl::optional_ref<const tsl::profiler::GroupMetadataMap>
        group_metadata_map,
    tensorflow::profiler::ExecutorFactoryRef executor_factory) {
  tensorflow::profiler::XSpace xspace;
  TF_RETURN_IF_ERROR(xprof::ReadBinaryProto(file_path, &xspace));
  return ParseXSpace(xspace, schema, consumer, hlo_module_map,
                     group_metadata_map, executor_factory);
}

}  // namespace xprof::events_db
