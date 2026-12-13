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

#include "xprof/convert/events_db/parse_task_runner.h"

#include <atomic>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/executor.h"

namespace xprof::events_db::internal {

absl::StatusOr<ParseStatus> RunParseTasks(
    tensorflow::profiler::Executor& executor, RecordConsumerRef consumer,
    absl::Span<const ParseTask> tasks) {
  for (const ParseTask& task : tasks) {
    if (!task) {
      return absl::InvalidArgumentError("ParseTask must not be empty.");
    }
  }

  std::atomic<bool> stopped_early = false;
  std::atomic<bool> failure_occurred = false;
  absl::Status failure_status = absl::OkStatus();

  const auto wrapped_consumer =
      [&](Record& record) -> absl::StatusOr<StepControl> {
    if (stopped_early.load(std::memory_order_relaxed)) {
      return StepControl::kStop;
    }
    return consumer(record);
  };

  for (const ParseTask& task : tasks) {
    const ParseTask* task_ptr = &task;
    executor.Execute([&, task_ptr] {
      if (stopped_early.load(std::memory_order_relaxed)) return;
      absl::StatusOr<ParseStatus> status = (*task_ptr)(wrapped_consumer);
      if (!status.ok() || *status == ParseStatus::kStoppedEarly) {
        stopped_early.store(true, std::memory_order_relaxed);
      }
      if (!status.ok() &&
          !failure_occurred.exchange(true, std::memory_order_relaxed)) {
        failure_status.Update(status.status());
      }
    });
  }

  executor.JoinAll();

  if (failure_occurred.load(std::memory_order_relaxed)) {
    return std::move(failure_status);
  }
  if (stopped_early.load(std::memory_order_relaxed)) {
    return ParseStatus::kStoppedEarly;
  }
  return ParseStatus::kComplete;
}

}  // namespace xprof::events_db::internal
