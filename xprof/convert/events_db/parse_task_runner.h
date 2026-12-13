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

#ifndef THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_PARSE_TASK_RUNNER_H_
#define THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_PARSE_TASK_RUNNER_H_

#include <functional>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/executor.h"

namespace xprof::events_db::internal {

// A single unit of parsing work scheduled onto an `Executor`.
using ParseTask = std::function<absl::StatusOr<ParseStatus>(RecordConsumerRef)>;

// Executes `tasks` on `executor`, waits for all scheduled tasks to finish, and
// aggregates their outcomes.
//
// Each task receives a `RecordConsumerRef` that forwards records to `consumer`
// until any task stops early or fails. After that point, running tasks receive
// `StepControl::kStop` on their next record and pending tasks are skipped.
//
// Returns the first failure status encountered, else
// `ParseStatus::kStoppedEarly` if any task stopped early, else
// `ParseStatus::kComplete`. An empty `tasks` span returns
// `ParseStatus::kComplete`. Returns `absl::InvalidArgumentError` if any element
// in `tasks` is empty (`!task`). Does not invoke `Finalize` on `consumer`.
absl::StatusOr<ParseStatus> RunParseTasks(
    tensorflow::profiler::Executor& executor, RecordConsumerRef consumer,
    absl::Span<const ParseTask> tasks);

}  // namespace xprof::events_db::internal

#endif  // THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_PARSE_TASK_RUNNER_H_
