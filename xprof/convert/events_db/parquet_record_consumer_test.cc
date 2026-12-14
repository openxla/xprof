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

#include "xprof/convert/events_db/parquet_record_consumer.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "arrow/api.h"  // from @arrow
#include "arrow/io/api.h"  // from @arrow  // IWYU pragma: keep
#include "arrow/util/type_fwd.h"  // from @arrow
#include "parquet/arrow/reader.h"  // from @arrow
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xprof/convert/events_db/arrow_utils.h"
#include "xprof/convert/events_db/event_utils.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/executor.h"

namespace xprof::events_db {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Eq;
using ::xprof::events_db::internal::FieldIndices;

absl::StatusOr<std::shared_ptr<arrow::Table>> ReadParquetFile(
    absl::string_view file_path) {
  // `arrow::io::ReadableFile` is defined in `arrow/io/file.h` and provided
  // transitively via `arrow/io/api.h`; suppress `misc-include-cleaner` since
  // `file.h` is not exported for direct inclusion.
  TF_ASSIGN_OR_RETURN(
      std::shared_ptr<arrow::io::ReadableFile>  // NOLINT(misc-include-cleaner)
          infile_res,
      internal::ToAbslStatusOr(
          arrow::io::ReadableFile::Open(  // NOLINT(misc-include-cleaner)
              std::string(file_path))));
  TF_ASSIGN_OR_RETURN(std::unique_ptr<parquet::arrow::FileReader> reader,
                      internal::ToAbslStatusOr(parquet::arrow::OpenFile(
                          infile_res, arrow::default_memory_pool())));
  std::shared_ptr<arrow::Table> table;
  TF_RETURN_IF_ERROR(internal::ToAbslStatus(reader->ReadTable(&table)));
  return table;
}

TEST(ParquetExportOptionsTest, DefaultValues) {
  ParquetExportOptions options;
  EXPECT_FALSE(options.batch_size.has_value());
  EXPECT_FALSE(options.max_record_count.has_value());
  EXPECT_FALSE(options.compression_type.has_value());
  EXPECT_FALSE(options.compression_level.has_value());
}

TEST(ParquetRecordConsumerTest, DefaultBatchSizeNulloptUses2ToThe16) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/default_batch_2_to_16_test.parquet");
  Schema schema;
  const FieldIndices indices(schema);

  ParquetExportOptions options;
  ASSERT_FALSE(options.batch_size.has_value());

  ASSERT_OK_AND_ASSIGN(
      ParquetRecordConsumer consumer,
      ParquetRecordConsumer::Build(schema, file_path, options));

  constexpr uint32_t kDefaultBatchSize = 1 << 16;  // 65536 (2^16)
  for (uint32_t i = 0; i < kDefaultBatchSize + 1; ++i) {
    Record record;
    record[indices.kernel_name] = "kernel";
    record[indices.start_ns] = static_cast<uint64_t>(i);
    EXPECT_THAT(consumer.Consume(record),
                IsOkAndHolds(Eq(StepControl::kContinue)));
  }

  EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::io::ReadableFile> infile_res,
                       internal::ToAbslStatusOr(arrow::io::ReadableFile::Open(
                           std::string(file_path))));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<parquet::arrow::FileReader> reader,
                       internal::ToAbslStatusOr(parquet::arrow::OpenFile(
                           infile_res, arrow::default_memory_pool())));
  EXPECT_EQ(reader->num_row_groups(), 2);
  EXPECT_EQ(reader->parquet_reader()->metadata()->RowGroup(0)->num_rows(),
            kDefaultBatchSize);
  EXPECT_EQ(reader->parquet_reader()->metadata()->RowGroup(1)->num_rows(), 1);
}

TEST(ParquetRecordConsumerTest, InvalidBatchSizeReturnsError) {
  Schema schema;
  ParquetExportOptions options;
  options.batch_size = 0;
  EXPECT_THAT(ParquetRecordConsumer::Build(schema, "/tmp/out.parquet", options),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ParquetRecordConsumerTest, InvalidPathReturnsError) {
  Schema schema;
  EXPECT_THAT(ParquetRecordConsumer::Build(
                  schema, "/nonexistent_dir_12345/sub/test.parquet"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ParquetRecordConsumerTest, EmptyConsumerCreatesValidParquet) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/empty_test.parquet");
  Schema schema;
  ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                       ParquetRecordConsumer::Build(schema, file_path));

  EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  EXPECT_EQ(table->num_rows(), 0);
  EXPECT_EQ(table->num_columns(), 31);
}

TEST(ParquetRecordConsumerTest, WriteAndReadBackSingleBatch) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/single_batch_test.parquet");
  Schema schema;
  const FieldIndices indices(schema);

  ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                       ParquetRecordConsumer::Build(schema, file_path));

  // Row 0: Full record
  Record record0;
  record0[indices.kernel_name] = "matmul_kernel";
  record0[indices.step] = "step_42";
  record0[indices.start_ns] = 1000ULL;
  record0[indices.end_ns] = 2000ULL;
  record0[indices.input_tensors] = {"tensor_a", "tensor_b"};
  EXPECT_THAT(consumer.Consume(record0),
              IsOkAndHolds(Eq(StepControl::kContinue)));

  // Row 1: Partial record (missing step and input_tensors)
  Record record1;
  record1[indices.kernel_name] = "add_kernel";
  record1[indices.start_ns] = 3000ULL;
  record1[indices.end_ns] = 3500ULL;
  EXPECT_THAT(consumer.Consume(record1),
              IsOkAndHolds(Eq(StepControl::kContinue)));

  EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  EXPECT_EQ(table->num_rows(), 2);

  // Validate kernel_name column
  const std::shared_ptr<arrow::ChunkedArray> kernel_col =
      table->GetColumnByName("kernel_name");
  ASSERT_NE(kernel_col, nullptr);
  const std::shared_ptr<arrow::StringArray> kernel_array =
      std::static_pointer_cast<arrow::StringArray>(kernel_col->chunk(0));
  EXPECT_EQ(kernel_array->GetString(0), "matmul_kernel");
  EXPECT_EQ(kernel_array->GetString(1), "add_kernel");

  // Validate step column
  const std::shared_ptr<arrow::ChunkedArray> step_col =
      table->GetColumnByName("step");
  ASSERT_NE(step_col, nullptr);
  const std::shared_ptr<arrow::StringArray> step_array =
      std::static_pointer_cast<arrow::StringArray>(step_col->chunk(0));
  EXPECT_TRUE(step_array->IsValid(0));
  EXPECT_EQ(step_array->GetString(0), "step_42");
  EXPECT_TRUE(step_array->IsNull(1));

  // Validate start_ns column
  const std::shared_ptr<arrow::ChunkedArray> start_col =
      table->GetColumnByName("start_ns");
  ASSERT_NE(start_col, nullptr);
  const std::shared_ptr<arrow::UInt64Array> start_array =
      std::static_pointer_cast<arrow::UInt64Array>(start_col->chunk(0));
  EXPECT_EQ(start_array->Value(0), 1000ULL);
  EXPECT_EQ(start_array->Value(1), 3000ULL);

  // Validate input_tensors list column
  const std::shared_ptr<arrow::ChunkedArray> input_tensors_col =
      table->GetColumnByName("input_tensors");
  ASSERT_NE(input_tensors_col, nullptr);
  const std::shared_ptr<arrow::ListArray> list_array =
      std::static_pointer_cast<arrow::ListArray>(input_tensors_col->chunk(0));
  EXPECT_TRUE(list_array->IsValid(0));
  EXPECT_EQ(list_array->value_length(0), 2);
  EXPECT_TRUE(list_array->IsNull(1));
}

TEST(ParquetRecordConsumerTest, MultiBatchBufferingAndFlushing) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/multi_batch_test.parquet");
  Schema schema;
  const FieldIndices indices(schema);

  ParquetExportOptions options;
  options.batch_size = 2;  // Small batch size to trigger multiple flushes

  ASSERT_OK_AND_ASSIGN(
      ParquetRecordConsumer consumer,
      ParquetRecordConsumer::Build(schema, file_path, options));

  constexpr int kNumRecords = 5;
  for (int i = 0; i < kNumRecords; ++i) {
    Record record;
    record[indices.kernel_name] = absl::StrCat("kernel_", i);
    record[indices.start_ns] = static_cast<uint64_t>(i * 100);
    EXPECT_THAT(consumer.Consume(record),
                IsOkAndHolds(Eq(StepControl::kContinue)));
  }

  EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  EXPECT_EQ(table->num_rows(), kNumRecords);

  const std::shared_ptr<arrow::ChunkedArray> kernel_col =
      table->GetColumnByName("kernel_name");
  ASSERT_NE(kernel_col, nullptr);

  int current_idx = 0;
  for (int c = 0; c < kernel_col->num_chunks(); ++c) {
    const std::shared_ptr<arrow::StringArray> chunk =
        std::static_pointer_cast<arrow::StringArray>(kernel_col->chunk(c));
    for (int64_t r = 0; r < chunk->length(); ++r) {
      EXPECT_EQ(chunk->GetString(r), absl::StrCat("kernel_", current_idx++));
    }
  }
}

TEST(ParquetRecordConsumerTest, MaxRecordCountEarlyStopping) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/max_record_test.parquet");
  Schema schema;
  const FieldIndices indices(schema);

  ParquetExportOptions options;
  options.batch_size = 2;
  options.max_record_count = 3;

  ASSERT_OK_AND_ASSIGN(
      ParquetRecordConsumer consumer,
      ParquetRecordConsumer::Build(schema, file_path, options));

  Record record0;
  record0[indices.kernel_name] = "k0";
  EXPECT_THAT(consumer.Consume(record0),
              IsOkAndHolds(Eq(StepControl::kContinue)));

  Record record1;
  record1[indices.kernel_name] = "k1";
  EXPECT_THAT(consumer.Consume(record1),
              IsOkAndHolds(Eq(StepControl::kContinue)));

  Record record2;
  record2[indices.kernel_name] = "k2";
  EXPECT_THAT(consumer.Consume(record2),
              IsOkAndHolds(Eq(StepControl::kContinue)));

  // 4th record exceeds max_record_count (3)
  Record record3;
  record3[indices.kernel_name] = "k3";
  EXPECT_THAT(consumer.Consume(record3), IsOkAndHolds(Eq(StepControl::kStop)));

  EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  EXPECT_EQ(table->num_rows(), 3);
}

TEST(ParquetRecordConsumerTest, CompressionOptionsConfigured) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/compressed_test.parquet");
  Schema schema;
  const FieldIndices indices(schema);

  ParquetExportOptions options;
  options.batch_size = 2;
  options.compression_type = arrow::Compression::ZSTD;
  options.compression_level = 3;

  ASSERT_OK_AND_ASSIGN(
      ParquetRecordConsumer consumer,
      ParquetRecordConsumer::Build(schema, file_path, options));

  Record record;
  record[indices.kernel_name] = "compressed_kernel";
  EXPECT_THAT(consumer.Consume(record),
              IsOkAndHolds(Eq(StepControl::kContinue)));

  EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  EXPECT_EQ(table->num_rows(), 1);
  const std::shared_ptr<arrow::ChunkedArray> kernel_col =
      table->GetColumnByName("kernel_name");
  ASSERT_NE(kernel_col, nullptr);
  const std::shared_ptr<arrow::StringArray> kernel_array =
      std::static_pointer_cast<arrow::StringArray>(kernel_col->chunk(0));
  EXPECT_EQ(kernel_array->GetString(0), "compressed_kernel");
}

TEST(ParquetRecordConsumerTest, CompressionTypeWithoutLevel) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/compressed_no_level_test.parquet");
  Schema schema;
  const FieldIndices indices(schema);

  ParquetExportOptions options;
  options.batch_size = 2;
  options.compression_type = arrow::Compression::SNAPPY;
  // options.compression_level left as std::nullopt

  ASSERT_OK_AND_ASSIGN(
      ParquetRecordConsumer consumer,
      ParquetRecordConsumer::Build(schema, file_path, options));

  Record record;
  record[indices.kernel_name] = "compressed_kernel";
  EXPECT_THAT(consumer.Consume(record),
              IsOkAndHolds(Eq(StepControl::kContinue)));

  EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  EXPECT_EQ(table->num_rows(), 1);
}

TEST(ParquetRecordConsumerTest, CompressionLevelRequiresType) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/compression_level_no_type.parquet");
  Schema schema;
  ParquetExportOptions options;
  options.compression_level = 3;

  EXPECT_THAT(
      ParquetRecordConsumer::Build(schema, file_path, options),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "compression_level requires compression_type to be set."));
}

TEST(ParquetRecordConsumerTest, DestructorJoinsExecutorWithoutFinalize) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/dtor_join_test.parquet");
  Schema schema;
  std::atomic<bool> joined{false};

  class SpyExecutor : public tensorflow::profiler::Executor {
   public:
    SpyExecutor(std::atomic<bool>& joined) : joined_(joined) {}
    void Execute(std::function<void()> fn) override { fn(); }
    void JoinAll() override { joined_ = true; }
    std::atomic<bool>& joined_;
  };

  const auto factory =
      [&joined]() -> std::unique_ptr<tensorflow::profiler::Executor> {
    return std::make_unique<SpyExecutor>(joined);
  };

  {
    ASSERT_OK_AND_ASSIGN(
        ParquetRecordConsumer consumer,
        ParquetRecordConsumer::Build(schema, file_path, factory));
    EXPECT_FALSE(joined.load());
  }
  EXPECT_TRUE(joined.load());
}

TEST(ParquetRecordConsumerTest, FinalizeWithErrorPropagatesStatus) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/error_finalize_test.parquet");
  Schema schema;
  ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                       ParquetRecordConsumer::Build(schema, file_path));

  EXPECT_THAT(consumer.Finalize(absl::InternalError("parser failed")),
              StatusIs(absl::StatusCode::kInternal, "parser failed"));
}

TEST(ParquetRecordConsumerTest, MoveConstructible) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/move_test.parquet");
  Schema schema;
  const FieldIndices indices(schema);

  ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer1,
                       ParquetRecordConsumer::Build(schema, file_path));
  ParquetRecordConsumer consumer2 = std::move(consumer1);

  Record record;
  record[indices.kernel_name] = "moved_kernel";
  EXPECT_THAT(consumer2.Consume(record),
              IsOkAndHolds(Eq(StepControl::kContinue)));
  EXPECT_OK(consumer2.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  EXPECT_EQ(table->num_rows(), 1);
}

TEST(ParquetRecordConsumerTest, MoveAssignable) {
  const std::string file_path1 =
      absl::StrCat(testing::TempDir(), "/move_assign_test1.parquet");
  const std::string file_path2 =
      absl::StrCat(testing::TempDir(), "/move_assign_test2.parquet");
  Schema schema;
  const FieldIndices indices(schema);

  ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer1,
                       ParquetRecordConsumer::Build(schema, file_path1));
  ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer2,
                       ParquetRecordConsumer::Build(schema, file_path2));

  consumer2 = std::move(consumer1);

  Record record;
  record[indices.kernel_name] = "move_assigned_kernel";
  EXPECT_THAT(consumer2.Consume(record),
              IsOkAndHolds(Eq(StepControl::kContinue)));
  EXPECT_OK(consumer2.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path1));
  EXPECT_EQ(table->num_rows(), 1);
}

TEST(ParquetRecordConsumerTest, ConcurrentConsume) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/concurrent_consume_test.parquet");
  Schema schema;
  const FieldIndices indices(schema);

  ParquetExportOptions options;
  options.batch_size = 64;

  ASSERT_OK_AND_ASSIGN(
      ParquetRecordConsumer consumer,
      ParquetRecordConsumer::Build(schema, file_path, options));

  constexpr int kNumThreads = 8;
  constexpr int kRecordsPerThread = 200;
  constexpr int kTotalRecords = kNumThreads * kRecordsPerThread;

  std::vector<absl::StatusOr<StepControl>> thread_statuses(
      kNumThreads, StepControl::kContinue);
  // `std::thread` and explicit joining are used because third-party/open-source
  // builds are currently constrained to C++17. In C++20, `std::jthread` offers
  // a cleaner RAII-based auto-joining solution.
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&, t]() {
      for (int i = 0; i < kRecordsPerThread; ++i) {
        Record record;
        record[indices.kernel_name] = absl::StrCat("kernel_", t, "_", i);
        record[indices.thread_id] = static_cast<uint64_t>(t);
        record[indices.start_ns] = static_cast<uint64_t>(t * 1000000 + i);
        thread_statuses[t] = consumer.Consume(record);
        if (!thread_statuses[t].ok()) break;
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  for (int t = 0; t < kNumThreads; ++t) {
    EXPECT_THAT(thread_statuses[t], IsOkAndHolds(Eq(StepControl::kContinue)));
  }

  EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  ASSERT_EQ(table->num_rows(), kTotalRecords);

  const std::shared_ptr<arrow::ChunkedArray> kernel_col =
      table->GetColumnByName("kernel_name");
  ASSERT_NE(kernel_col, nullptr);

  absl::flat_hash_set<std::string> seen_kernels;
  seen_kernels.reserve(kTotalRecords);
  for (int c = 0; c < kernel_col->num_chunks(); ++c) {
    const std::shared_ptr<arrow::StringArray> chunk =
        std::static_pointer_cast<arrow::StringArray>(kernel_col->chunk(c));
    for (int64_t r = 0; r < chunk->length(); ++r) {
      seen_kernels.insert(chunk->GetString(r));
    }
  }

  absl::flat_hash_set<std::string> expected_kernels;
  expected_kernels.reserve(kTotalRecords);
  for (int t = 0; t < kNumThreads; ++t) {
    for (int i = 0; i < kRecordsPerThread; ++i) {
      expected_kernels.insert(absl::StrCat("kernel_", t, "_", i));
    }
  }

  EXPECT_EQ(seen_kernels, expected_kernels);
}

TEST(ParquetRecordConsumerTest, TraceEventSchemaPinnedToExact31Columns) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/pinned_trace_schema.parquet");
  Schema schema;
  ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                       ParquetRecordConsumer::Build(schema, file_path));
  EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  const std::vector<std::pair<std::string, std::shared_ptr<arrow::DataType>>>
      expected_fields = {
          {"device", arrow::utf8()},
          {"stream_id", arrow::uint32()},
          {"thread_id", arrow::uint32()},
          {"thread_name", arrow::utf8()},
          {"correlation_id", arrow::uint32()},
          {"kernel_name", arrow::utf8()},
          {"kernel_details", arrow::utf8()},
          {"tf_op_name", arrow::utf8()},
          {"tf_op_type", arrow::utf8()},
          {"hlo_op", arrow::utf8()},
          {"hlo_module", arrow::utf8()},
          {"start_ns", arrow::uint64()},
          {"end_ns", arrow::uint64()},
          {"self_time_ns", arrow::uint64()},
          {"step", arrow::utf8()},
          {"category", arrow::utf8()},
          {"flops", arrow::uint64()},
          {"memory_accessed", arrow::uint64()},
          {"input_tensors", arrow::list(arrow::utf8())},
          {"output_tensors", arrow::list(arrow::utf8())},
          {"trace_args", arrow::utf8()},
          {"hlo_fingerprint", arrow::uint64()},
          {"flow", arrow::uint64()},
          {"source_line", arrow::utf8()},
          {"dcn_src_slice_id", arrow::int64()},
          {"dcn_dst_slice_id", arrow::int64()},
          {"dcn_src_logical_device_id", arrow::int64()},
          {"dcn_dst_logical_device_id", arrow::int64()},
          {"dcn_collective_name", arrow::utf8()},
          {"dcn_duration_us", arrow::uint64()},
          {"dcn_payload_size_bytes", arrow::uint64()},
      };

  ASSERT_EQ(table->num_columns(), static_cast<int>(expected_fields.size()));
  for (size_t i = 0; i < expected_fields.size(); ++i) {
    const std::shared_ptr<arrow::Field>& field = table->schema()->field(i);
    EXPECT_EQ(field->name(), expected_fields[i].first) << "at index " << i;
    EXPECT_TRUE(field->type()->Equals(*expected_fields[i].second))
        << "at index " << i << " (" << field->name() << ")";
    EXPECT_TRUE(field->nullable()) << "at index " << i;
  }
}

TEST(ParquetRecordConsumerTest, CustomColumnsPreservesOrderAndAllTypes) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/custom_all_types.parquet");
  Schema schema;
  const TypedFieldIndex<std::string> f_str =
      schema.RegisterFieldName<std::string>("s");
  const TypedFieldIndex<int64_t> f_i64 =
      schema.RegisterFieldName<int64_t>("i64");
  const TypedFieldIndex<double> f_dbl = schema.RegisterFieldName<double>("dbl");
  const TypedFieldIndex<bool> f_bool = schema.RegisterFieldName<bool>("b");
  const TypedFieldIndex<int32_t> f_i32 =
      schema.RegisterFieldName<int32_t>("i32");
  const TypedFieldIndex<uint32_t> f_u32 =
      schema.RegisterFieldName<uint32_t>("u32");
  const TypedFieldIndex<uint64_t> f_u64 =
      schema.RegisterFieldName<uint64_t>("u64");
  const TypedFieldIndex<std::vector<int32_t>> f_vi32 =
      schema.RegisterFieldName<std::vector<int32_t>>("vi32");
  const TypedFieldIndex<std::vector<uint32_t>> f_vu32 =
      schema.RegisterFieldName<std::vector<uint32_t>>("vu32");
  const TypedFieldIndex<std::vector<int64_t>> f_vi64 =
      schema.RegisterFieldName<std::vector<int64_t>>("vi64");
  const TypedFieldIndex<std::vector<uint64_t>> f_vu64 =
      schema.RegisterFieldName<std::vector<uint64_t>>("vu64");
  const TypedFieldIndex<std::vector<double>> f_vdbl =
      schema.RegisterFieldName<std::vector<double>>("vdbl");
  const TypedFieldIndex<std::vector<std::string>> f_vstr =
      schema.RegisterFieldName<std::vector<std::string>>("vstr");

  // Interleave column types so bucket order differs from caller order.
  const std::vector<ColumnSpec> columns = {
      ColumnSpec(f_str, "col_str"),     ColumnSpec(f_i64, "col_i64"),
      ColumnSpec(f_dbl, "col_dbl"),     ColumnSpec(f_bool, "col_bool"),
      ColumnSpec(f_vstr, "col_vstr"),   ColumnSpec(f_i32, "col_i32"),
      ColumnSpec(f_u32, "col_u32"),     ColumnSpec(f_u64, "col_u64"),
      ColumnSpec(f_vi32, "col_vi32"),   ColumnSpec(f_vu32, "col_vu32"),
      ColumnSpec(f_vi64, "col_vi64"),   ColumnSpec(f_vu64, "col_vu64"),
      ColumnSpec(f_vdbl, "col_vdbl"),
  };

  ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                       ParquetRecordConsumer::Build(columns, file_path));
  EXPECT_EQ(consumer.record_count(), 0);

  Record row0;
  row0[f_str] = "alpha";
  row0[f_i64] = int64_t{-99};
  row0[f_dbl] = 2.5;
  row0[f_bool] = true;
  row0[f_vstr] = std::vector<std::string>{"x", "y"};
  row0[f_i32] = int32_t{-7};
  row0[f_u32] = uint32_t{11};
  row0[f_u64] = uint64_t{123456789012ULL};
  row0[f_vi32] = std::vector<int32_t>{-1, 2};
  row0[f_vu32] = std::vector<uint32_t>{3, 4};
  row0[f_vi64] = std::vector<int64_t>{-5, 6};
  row0[f_vu64] = std::vector<uint64_t>{7, 8};
  row0[f_vdbl] = std::vector<double>{1.25, 2.75};
  EXPECT_THAT(consumer.Consume(row0), IsOkAndHolds(Eq(StepControl::kContinue)));

  Record row1;
  row1[f_str] = "beta";
  row1[f_bool] = false;
  EXPECT_THAT(consumer.Consume(row1), IsOkAndHolds(Eq(StepControl::kContinue)));
  EXPECT_EQ(consumer.record_count(), 2);

  EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
  EXPECT_EQ(consumer.record_count(), 2);

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  ASSERT_EQ(table->num_rows(), 2);
  ASSERT_EQ(table->num_columns(), static_cast<int>(columns.size()));
  for (size_t i = 0; i < columns.size(); ++i) {
    EXPECT_EQ(table->schema()->field(i)->name(), columns[i].name)
        << "at index " << i;
  }

  const auto str_arr = std::static_pointer_cast<arrow::StringArray>(
      table->column(0)->chunk(0));
  EXPECT_EQ(str_arr->GetString(0), "alpha");
  EXPECT_EQ(str_arr->GetString(1), "beta");

  const auto i64_arr = std::static_pointer_cast<arrow::Int64Array>(
      table->column(1)->chunk(0));
  EXPECT_EQ(i64_arr->Value(0), -99);
  EXPECT_TRUE(i64_arr->IsNull(1));

  const auto dbl_arr = std::static_pointer_cast<arrow::DoubleArray>(
      table->column(2)->chunk(0));
  EXPECT_DOUBLE_EQ(dbl_arr->Value(0), 2.5);
  EXPECT_TRUE(dbl_arr->IsNull(1));

  const auto bool_arr = std::static_pointer_cast<arrow::BooleanArray>(
      table->column(3)->chunk(0));
  EXPECT_TRUE(bool_arr->Value(0));
  EXPECT_FALSE(bool_arr->Value(1));

  const auto i32_arr = std::static_pointer_cast<arrow::Int32Array>(
      table->column(5)->chunk(0));
  EXPECT_EQ(i32_arr->Value(0), -7);
  EXPECT_TRUE(i32_arr->IsNull(1));

  const auto u32_arr = std::static_pointer_cast<arrow::UInt32Array>(
      table->column(6)->chunk(0));
  EXPECT_EQ(u32_arr->Value(0), 11u);

  const auto u64_arr = std::static_pointer_cast<arrow::UInt64Array>(
      table->column(7)->chunk(0));
  EXPECT_EQ(u64_arr->Value(0), 123456789012ULL);

  const auto vstr_list = std::static_pointer_cast<arrow::ListArray>(
      table->column(4)->chunk(0));
  EXPECT_EQ(vstr_list->value_length(0), 2);
  EXPECT_TRUE(vstr_list->IsNull(1));
  const auto vstr_vals =
      std::static_pointer_cast<arrow::StringArray>(vstr_list->values());
  EXPECT_EQ(vstr_vals->GetString(0), "x");
  EXPECT_EQ(vstr_vals->GetString(1), "y");

  const auto vi32_list = std::static_pointer_cast<arrow::ListArray>(
      table->column(8)->chunk(0));
  EXPECT_EQ(vi32_list->value_length(0), 2);
  EXPECT_TRUE(vi32_list->IsNull(1));
  const auto vi32_vals =
      std::static_pointer_cast<arrow::Int32Array>(vi32_list->values());
  EXPECT_EQ(vi32_vals->Value(0), -1);
  EXPECT_EQ(vi32_vals->Value(1), 2);

  const auto vu32_list = std::static_pointer_cast<arrow::ListArray>(
      table->column(9)->chunk(0));
  EXPECT_EQ(vu32_list->value_length(0), 2);
  const auto vu32_vals =
      std::static_pointer_cast<arrow::UInt32Array>(vu32_list->values());
  EXPECT_EQ(vu32_vals->Value(0), 3u);
  EXPECT_EQ(vu32_vals->Value(1), 4u);

  const auto vi64_list = std::static_pointer_cast<arrow::ListArray>(
      table->column(10)->chunk(0));
  EXPECT_EQ(vi64_list->value_length(0), 2);
  const auto vi64_vals =
      std::static_pointer_cast<arrow::Int64Array>(vi64_list->values());
  EXPECT_EQ(vi64_vals->Value(0), -5);
  EXPECT_EQ(vi64_vals->Value(1), 6);

  const auto vu64_list = std::static_pointer_cast<arrow::ListArray>(
      table->column(11)->chunk(0));
  EXPECT_EQ(vu64_list->value_length(0), 2);
  const auto vu64_vals =
      std::static_pointer_cast<arrow::UInt64Array>(vu64_list->values());
  EXPECT_EQ(vu64_vals->Value(0), 7u);
  EXPECT_EQ(vu64_vals->Value(1), 8u);

  const auto vdbl_list = std::static_pointer_cast<arrow::ListArray>(
      table->column(12)->chunk(0));
  EXPECT_EQ(vdbl_list->value_length(0), 2);
  EXPECT_TRUE(vdbl_list->IsNull(1));
  const auto vdbl_vals =
      std::static_pointer_cast<arrow::DoubleArray>(vdbl_list->values());
  EXPECT_DOUBLE_EQ(vdbl_vals->Value(0), 1.25);
  EXPECT_DOUBLE_EQ(vdbl_vals->Value(1), 2.75);
}

TEST(ParquetRecordConsumerTest, CustomColumnsValidationRejectsBeforeOpening) {
  Schema schema;
  const TypedFieldIndex<int64_t> f1 = schema.RegisterFieldName<int64_t>("f1");
  const TypedFieldIndex<int64_t> f2 = schema.RegisterFieldName<int64_t>("f2");

  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/should_not_exist.parquet");

  // Empty columns.
  EXPECT_THAT(ParquetRecordConsumer::Build(absl::Span<const ColumnSpec>{},
                                           file_path),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Invalid FieldIndex.
  EXPECT_THAT(ParquetRecordConsumer::Build(
                  {ColumnSpec(FieldIndex(), "bad_idx", FieldType::kInt64)},
                  file_path),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Empty column name.
  EXPECT_THAT(ParquetRecordConsumer::Build({ColumnSpec(f1, "")}, file_path),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Unrecognized FieldType.
  EXPECT_THAT(ParquetRecordConsumer::Build(
                  {ColumnSpec(f1.untyped(), "bad_type",
                              static_cast<FieldType>(99))},
                  file_path),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Duplicate column name.
  EXPECT_THAT(ParquetRecordConsumer::Build(
                  {ColumnSpec(f1, "dup"), ColumnSpec(f2, "dup")}, file_path),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Duplicate FieldIndex.
  EXPECT_THAT(ParquetRecordConsumer::Build(
                  {ColumnSpec(f1, "col_a"), ColumnSpec(f1, "col_b")},
                  file_path),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Null executor factory.
  EXPECT_THAT(
      ParquetRecordConsumer::Build(
          {ColumnSpec(f1, "col_a")}, file_path,
          []() -> std::unique_ptr<tensorflow::profiler::Executor> {
            return nullptr;
          }),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // None of the rejected Build calls should have created the output file.
  EXPECT_THAT(tsl::Env::Default()->FileExists(file_path),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ParquetRecordConsumerTest, RecordCountTracksAcceptedRecords) {
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/record_count_test.parquet");
  Schema schema;
  const TypedFieldIndex<int64_t> id_field =
      schema.RegisterFieldName<int64_t>("id");

  ParquetExportOptions options;
  options.max_record_count = 2;
  ASSERT_OK_AND_ASSIGN(
      ParquetRecordConsumer consumer,
      ParquetRecordConsumer::Build({ColumnSpec(id_field, "id")}, file_path,
                                   options));
  EXPECT_EQ(consumer.record_count(), 0);

  for (int i = 0; i < 4; ++i) {
    Record record;
    record[id_field] = int64_t{i};
    const StepControl expected =
        i < 2 ? StepControl::kContinue : StepControl::kStop;
    EXPECT_THAT(consumer.Consume(record), IsOkAndHolds(Eq(expected)));
  }
  EXPECT_EQ(consumer.record_count(), 2);
  EXPECT_OK(consumer.Finalize(ParseStatus::kStoppedEarly));
  EXPECT_EQ(consumer.record_count(), 2);

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(file_path));
  EXPECT_EQ(table->num_rows(), 2);
}

}  // namespace
}  // namespace xprof::events_db
