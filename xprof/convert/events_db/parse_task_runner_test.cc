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
#include <functional>
#include <memory>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/executor.h"
#include "xprof/convert/executor_factory.h"

namespace xprof::events_db::internal {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Eq;

struct CountingConsumer {
  std::atomic<int> consumed{0};
  std::atomic<int> finalized{0};

  absl::StatusOr<StepControl> Consume(Record&) {
    consumed.fetch_add(1, std::memory_order_relaxed);
    return StepControl::kContinue;
  }

  absl::Status Finalize(const absl::StatusOr<ParseStatus>&) {
    finalized.fetch_add(1, std::memory_order_relaxed);
    return absl::OkStatus();
  }
};

TEST(ParseTaskRunnerTest, EmptyTasksReturnsCompleteWithoutFinalizing) {
  std::unique_ptr<tensorflow::profiler::Executor> executor =
      tensorflow::profiler::InlineExecutorFactory();
  CountingConsumer consumer;

  EXPECT_THAT(RunParseTasks(*executor, consumer, {}),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(consumer.consumed.load(), 0);
  EXPECT_EQ(consumer.finalized.load(), 0);
}

TEST(ParseTaskRunnerTest, RunsAllTasksAndDoesNotFinalizeConsumer) {
  std::unique_ptr<tensorflow::profiler::Executor> executor =
      tensorflow::profiler::InlineExecutorFactory();
  CountingConsumer consumer;

  std::vector<ParseTask> tasks = {
      [](RecordConsumerRef ref) -> absl::StatusOr<ParseStatus> {
        Record record;
        if (!ref(record).ok()) return absl::InternalError("unexpected");
        return ParseStatus::kComplete;
      },
      [](RecordConsumerRef ref) -> absl::StatusOr<ParseStatus> {
        Record record;
        if (!ref(record).ok()) return absl::InternalError("unexpected");
        if (!ref(record).ok()) return absl::InternalError("unexpected");
        return ParseStatus::kComplete;
      },
  };

  EXPECT_THAT(RunParseTasks(*executor, consumer, tasks),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(consumer.consumed.load(), 3);
  EXPECT_EQ(consumer.finalized.load(), 0);
}

TEST(ParseTaskRunnerTest, EmptyTaskReturnsInvalidArgumentWithoutRunning) {
  std::unique_ptr<tensorflow::profiler::Executor> executor =
      tensorflow::profiler::InlineExecutorFactory();
  CountingConsumer consumer;
  bool ran_first = false;

  std::vector<ParseTask> tasks = {
      [&](RecordConsumerRef) -> absl::StatusOr<ParseStatus> {
        ran_first = true;
        return ParseStatus::kComplete;
      },
      ParseTask{},
  };

  EXPECT_THAT(RunParseTasks(*executor, consumer, tasks),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(ran_first);
  EXPECT_EQ(consumer.finalized.load(), 0);
}

TEST(ParseTaskRunnerTest, SkipsPendingTasksAfterEarlyStop) {
  std::unique_ptr<tensorflow::profiler::Executor> executor =
      tensorflow::profiler::InlineExecutorFactory();
  CountingConsumer consumer;
  bool second_task_ran = false;

  std::vector<ParseTask> tasks = {
      [](RecordConsumerRef ref) -> absl::StatusOr<ParseStatus> {
        Record record;
        if (!ref(record).ok()) return absl::InternalError("unexpected");
        return ParseStatus::kStoppedEarly;
      },
      [&](RecordConsumerRef) -> absl::StatusOr<ParseStatus> {
        second_task_ran = true;
        return ParseStatus::kComplete;
      },
  };

  EXPECT_THAT(RunParseTasks(*executor, consumer, tasks),
              IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
  EXPECT_FALSE(second_task_ran);
  EXPECT_EQ(consumer.consumed.load(), 1);
  EXPECT_EQ(consumer.finalized.load(), 0);
}

TEST(ParseTaskRunnerTest, SkipsPendingTasksAfterErrorAndPropagatesFirstError) {
  std::unique_ptr<tensorflow::profiler::Executor> executor =
      tensorflow::profiler::InlineExecutorFactory();
  CountingConsumer consumer;
  bool second_task_ran = false;

  std::vector<ParseTask> tasks = {
      [](RecordConsumerRef) -> absl::StatusOr<ParseStatus> {
        return absl::DataLossError("first failure");
      },
      [&](RecordConsumerRef) -> absl::StatusOr<ParseStatus> {
        second_task_ran = true;
        return absl::InternalError("second failure");
      },
  };

  EXPECT_THAT(RunParseTasks(*executor, consumer, tasks),
              StatusIs(absl::StatusCode::kDataLoss, "first failure"));
  EXPECT_FALSE(second_task_ran);
  EXPECT_EQ(consumer.finalized.load(), 0);
}

TEST(ParseTaskRunnerTest, RunningTaskStopsOnNextRecordAfterSiblingStops) {
  // Deterministic executor: starts task 0 on a worker thread, runs task 1 to
  // completion (including the runner's stop-flag update) while task 0 is
  // in flight, then unblocks task 0 so its next `Consume` must see `kStop`.
  absl::Notification task0_started;
  absl::Notification task1_finished;

  class OverlappingExecutor final : public tensorflow::profiler::Executor {
   public:
    OverlappingExecutor(absl::Notification& started,
                        absl::Notification& finished)
        : started_(started), finished_(finished) {}

    void Execute(std::function<void()> fn) override {
      fns_.push_back(std::move(fn));
    }

    void JoinAll() override {
      ASSERT_EQ(fns_.size(), 2);
      std::thread worker(std::move(fns_[0]));
      started_.WaitForNotification();
      fns_[1]();
      finished_.Notify();
      worker.join();
    }

   private:
    absl::Notification& started_;
    absl::Notification& finished_;
    std::vector<std::function<void()>> fns_;
  };

  OverlappingExecutor executor(task0_started, task1_finished);
  CountingConsumer consumer;
  std::atomic<bool> saw_stop{false};

  std::vector<ParseTask> tasks = {
      [&](RecordConsumerRef ref) -> absl::StatusOr<ParseStatus> {
        task0_started.Notify();
        task1_finished.WaitForNotification();
        Record record;
        absl::StatusOr<StepControl> step = ref(record);
        if (!step.ok()) return step.status();
        saw_stop.store(*step == StepControl::kStop, std::memory_order_relaxed);
        return *step == StepControl::kStop ? ParseStatus::kStoppedEarly
                                           : ParseStatus::kComplete;
      },
      [&](RecordConsumerRef) -> absl::StatusOr<ParseStatus> {
        return ParseStatus::kStoppedEarly;
      },
  };

  EXPECT_THAT(RunParseTasks(executor, consumer, tasks),
              IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
  EXPECT_TRUE(saw_stop.load());
  EXPECT_EQ(consumer.consumed.load(), 0);
  EXPECT_EQ(consumer.finalized.load(), 0);
}

TEST(ParseTaskRunnerTest, ErrorOverridesSiblingEarlyStop) {
  std::unique_ptr<tensorflow::profiler::Executor> executor =
      tensorflow::profiler::CreateXprofThreadPoolExecutor("test_runner", 2);
  CountingConsumer consumer;
  absl::Notification both_started_1;
  absl::Notification both_started_2;

  std::vector<ParseTask> tasks = {
      [&](RecordConsumerRef) -> absl::StatusOr<ParseStatus> {
        both_started_1.Notify();
        both_started_2.WaitForNotification();
        return ParseStatus::kStoppedEarly;
      },
      [&](RecordConsumerRef) -> absl::StatusOr<ParseStatus> {
        both_started_2.Notify();
        both_started_1.WaitForNotification();
        return absl::PermissionDeniedError("task failed");
      },
  };

  EXPECT_THAT(RunParseTasks(*executor, consumer, tasks),
              StatusIs(absl::StatusCode::kPermissionDenied, "task failed"));
  EXPECT_EQ(consumer.finalized.load(), 0);
}

TEST(ParseTaskRunnerTest, MultiThreadedTasksConsumeAllRecords) {
  std::unique_ptr<tensorflow::profiler::Executor> executor =
      tensorflow::profiler::DefaultExecutorFactory();
  CountingConsumer consumer;
  constexpr int kNumTasks = 8;
  constexpr int kRecordsPerTask = 50;

  std::vector<ParseTask> tasks;
  tasks.reserve(kNumTasks);
  for (int t = 0; t < kNumTasks; ++t) {
    tasks.push_back([](RecordConsumerRef ref) -> absl::StatusOr<ParseStatus> {
      Record record;
      for (int i = 0; i < kRecordsPerTask; ++i) {
        absl::StatusOr<StepControl> step = ref(record);
        if (!step.ok()) return step.status();
        if (*step == StepControl::kStop) return ParseStatus::kStoppedEarly;
      }
      return ParseStatus::kComplete;
    });
  }

  EXPECT_THAT(RunParseTasks(*executor, consumer, tasks),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(consumer.consumed.load(), kNumTasks * kRecordsPerTask);
  EXPECT_EQ(consumer.finalized.load(), 0);
}

}  // namespace
}  // namespace xprof::events_db::internal
