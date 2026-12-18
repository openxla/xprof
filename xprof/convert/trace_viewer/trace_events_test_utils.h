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
#ifndef THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_EVENTS_TEST_UTILS_H_
#define THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_EVENTS_TEST_UTILS_H_

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xprof/convert/trace_viewer/trace_events.h"
#include "xprof/convert/trace_viewer/trace_events_util.h"
#include "xprof/convert/trace_viewer/trace_viewer_visibility.h"
#include "plugin/xprof/protobuf/trace_events.pb.h"

namespace tensorflow {
namespace profiler {

// Converts the milliseconds in which tests state times to the picoseconds of
// trace events.
inline constexpr uint64_t kPicosPerMilli = 1'000'000'000;

// Writes `container` to LevelDB event, metadata, and prefix-trie table files
// under `temp_dir` prefixed with `file_prefix`, returning the resulting paths.
template <typename ContainerT>
absl::StatusOr<TraceEventsLevelDbFilePaths> StoreTraceContainerToLevelDbTables(
    absl::string_view temp_dir, absl::string_view file_prefix,
    const ContainerT& container) {
  const std::string base = absl::StrCat(temp_dir, "/", file_prefix);
  TraceEventsLevelDbFilePaths file_paths = {
      .trace_events_file_path = absl::StrCat(base, "_events.ldb"),
      .trace_events_metadata_file_path = absl::StrCat(base, "_metadata.ldb"),
      .trace_events_prefix_trie_file_path = absl::StrCat(base, "_trie.ldb"),
  };

  std::unique_ptr<tsl::WritableFile> events_file;
  std::unique_ptr<tsl::WritableFile> metadata_file;
  std::unique_ptr<tsl::WritableFile> trie_file;
  if (absl::Status status = tsl::Env::Default()->NewWritableFile(
          file_paths.trace_events_file_path, &events_file);
      !status.ok()) {
    return status;
  }
  if (absl::Status status = tsl::Env::Default()->NewWritableFile(
          file_paths.trace_events_metadata_file_path, &metadata_file);
      !status.ok()) {
    return status;
  }
  if (absl::Status status = tsl::Env::Default()->NewWritableFile(
          file_paths.trace_events_prefix_trie_file_path, &trie_file);
      !status.ok()) {
    return status;
  }
  if (absl::Status status = container.StoreAsLevelDbTables(
          std::move(events_file), std::move(metadata_file),
          std::move(trie_file));
      !status.ok()) {
    return status;
  }
  return file_paths;
}

// Loads into a `ContainerT` the events of the LevelDB table files `file_paths`
// that are visible in [start_ms, end_ms] at `resolution`, and returns the
// loaded counter events.
template <typename ContainerT>
absl::StatusOr<std::vector<TraceEvent>> LoadCounterEvents(
    const TraceEventsLevelDbFilePaths& file_paths, uint64_t start_ms,
    uint64_t end_ms, double resolution) {
  ContainerT container;
  if (absl::Status status = container.LoadFromLevelDbTable(
          file_paths, /*filter=*/nullptr,
          std::make_unique<TraceVisibilityFilter>(
              TraceViewerVisibility::Window::FromEndPoints(
                  start_ms * kPicosPerMilli, end_ms * kPicosPerMilli),
              resolution));
      !status.ok()) {
    return status;
  }
  std::vector<TraceEvent> counter_events;
  container.ForAllEvents([&counter_events](const TraceEvent& event) {
    if (IsCounterEvent(event)) {
      counter_events.push_back(event);
    }
  });
  return counter_events;
}

// Like LoadCounterEvents(), but returns the timestamps of the loaded counter
// events, in milliseconds.
template <typename ContainerT>
absl::StatusOr<std::vector<uint64_t>> LoadCounterTimestampsMs(
    const TraceEventsLevelDbFilePaths& file_paths, uint64_t start_ms,
    uint64_t end_ms, double resolution) {
  absl::StatusOr<std::vector<TraceEvent>> counter_events =
      LoadCounterEvents<ContainerT>(file_paths, start_ms, end_ms, resolution);
  if (!counter_events.ok()) {
    return counter_events.status();
  }
  std::vector<uint64_t> timestamps_ms;
  timestamps_ms.reserve(counter_events->size());
  for (const TraceEvent& event : *counter_events) {
    timestamps_ms.push_back(event.timestamp_ps() / kPicosPerMilli);
  }
  return timestamps_ms;
}

}  // namespace profiler
}  // namespace tensorflow

#endif  // THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_EVENTS_TEST_UTILS_H_
