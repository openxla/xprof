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
#include <limits>
#include <memory>
#include <optional>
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
#include "parquet/api/reader.h"  // from @arrow  // IWYU pragma: keep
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
using ::testing::ElementsAre;
using ::testing::Eq;
using ::xprof::events_db::internal::FieldIndices;

absl::StatusOr<std::unique_ptr<parquet::arrow::FileReader>> OpenParquetReader(
    absl::string_view file_path) {
  // `arrow::io::ReadableFile` is defined in `arrow/io/file.h` and provided
  // transitively via `arrow/io/api.h`; suppress `misc-include-cleaner` since
  // `file.h` is not exported for direct inclusion.
  TF_ASSIGN_OR_RETURN(
      std::shared_ptr<arrow::io::ReadableFile>  // NOLINT(misc-include-cleaner)
          infile,
      internal::ToAbslStatusOr(
          arrow::io::ReadableFile::Open(  // NOLINT(misc-include-cleaner)
              std::string(file_path))));
  return internal::ToAbslStatusOr(
      parquet::arrow::OpenFile(infile, arrow::default_memory_pool()));
}

absl::StatusOr<std::shared_ptr<arrow::Table>> ReadParquetFile(
    absl::string_view file_path) {
  TF_ASSIGN_OR_RETURN(std::unique_ptr<parquet::arrow::FileReader> reader,
                      OpenParquetReader(file_path));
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
  EXPECT_FALSE(options.dictionary_page_size_limit.has_value());
  EXPECT_FALSE(options.disable_statistics);
  EXPECT_FALSE(options.max_row_group_rows.has_value());
  EXPECT_FALSE(options.max_batch_bytes.has_value());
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

TEST(ParquetRecordConsumerTest,
     DictionaryPageSizeLimitValidationRejectsBeforeOpening) {
  Schema schema;
  const TypedFieldIndex<std::string> text_field =
      schema.RegisterFieldName<std::string>("text");
  const std::vector<ColumnSpec> columns = {ColumnSpec(text_field, "text")};
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/invalid_dict_limit.parquet");

  ParquetExportOptions zero_limit;
  zero_limit.dictionary_page_size_limit = 0;
  EXPECT_THAT(ParquetRecordConsumer::Build(schema, file_path, zero_limit),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParquetRecordConsumer::Build(columns, file_path, zero_limit),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ParquetExportOptions above_max;
  above_max.dictionary_page_size_limit = (1ULL << 30) + 1;
  EXPECT_THAT(ParquetRecordConsumer::Build(columns, file_path, above_max),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Unset dictionary_page_size_limit uses Parquet's 1 MiB default, which must
  // also be checked against `limits.max_dictionary_page_size_limit`.
  internal::ParquetWriteLimits small_limits;
  small_limits.max_arrow_slice_encoded_bytes = 16;
  small_limits.max_dictionary_page_size_limit = 64;
  small_limits.dict_slack_bytes = 8;
  small_limits.max_dict_encoded_bytes = 256;
  EXPECT_THAT(internal::BuildParquetRecordConsumerWithLimits(
                  columns, file_path, DefaultParquetWriterExecutorFactory,
                  ParquetExportOptions{}, small_limits),
              StatusIs(absl::StatusCode::kInvalidArgument));

  internal::ParquetWriteLimits bad_sum_limits;
  bad_sum_limits.max_arrow_slice_encoded_bytes = 8;
  bad_sum_limits.max_dictionary_page_size_limit = 100;
  bad_sum_limits.dict_slack_bytes = 28;
  bad_sum_limits.max_dict_encoded_bytes = 128;
  ParquetExportOptions small_opt;
  small_opt.dictionary_page_size_limit = 16;
  EXPECT_THAT(internal::BuildParquetRecordConsumerWithLimits(
                  columns, file_path, DefaultParquetWriterExecutorFactory,
                  small_opt, bad_sum_limits),
              StatusIs(absl::StatusCode::kInvalidArgument));

  internal::ParquetWriteLimits overflow_limits;
  overflow_limits.max_dict_encoded_bytes =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1;
  EXPECT_THAT(internal::BuildParquetRecordConsumerWithLimits(
                  columns, file_path, DefaultParquetWriterExecutorFactory,
                  small_opt, overflow_limits),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(tsl::Env::Default()->FileExists(file_path),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ParquetRecordConsumerTest,
     DictionaryPageSizeLimitRetainsDictionaryEncoding) {
  Schema schema;
  const TypedFieldIndex<std::string> text_field =
      schema.RegisterFieldName<std::string>("text");
  const std::vector<ColumnSpec> columns = {ColumnSpec(text_field, "text")};

  // Write > DEFAULT_WRITE_BATCH_SIZE (1024) rows so Parquet checks the
  // dictionary page size limit between write chunks and falls back to PLAIN
  // on subsequent chunks when the 1 MiB default is exceeded.
  constexpr int kDistinct = 256;
  constexpr int kRepeats = 8;
  constexpr int kTotalRows = kDistinct * kRepeats;
  std::vector<std::string> distinct;
  distinct.reserve(kDistinct);
  for (int i = 0; i < kDistinct; ++i) {
    const std::string prefix = absl::StrCat("val_", i, "_");
    distinct.push_back(
        absl::StrCat(prefix, std::string(8192 - prefix.size(), 'x')));
  }

  auto write_with_limit = [&](absl::string_view name,
                              std::optional<uint64_t> limit) {
    const std::string path = absl::StrCat(testing::TempDir(), "/", name);
    ParquetExportOptions options;
    options.batch_size = kTotalRows;
    options.dictionary_page_size_limit = limit;
    absl::StatusOr<ParquetRecordConsumer> consumer =
        ParquetRecordConsumer::Build(columns, path, options);
    EXPECT_OK(consumer);
    if (!consumer.ok()) return path;
    for (int r = 0; r < kRepeats; ++r) {
      for (int i = 0; i < kDistinct; ++i) {
        Record record;
        record[text_field] = distinct[i];
        EXPECT_THAT(consumer->Consume(record),
                    IsOkAndHolds(Eq(StepControl::kContinue)));
      }
    }
    EXPECT_OK(consumer->Finalize(ParseStatus::kComplete));
    return path;
  };

  // `parquet::ColumnChunkMetaData`, `parquet::Encoding`,
  // `parquet::PageEncodingStats`, and `parquet::PageType` are defined in
  // `parquet/metadata.h` and `parquet/types.h` and provided transitively via
  // `parquet/api/reader.h`; suppress `misc-include-cleaner` since those headers
  // are not exported for direct inclusion.
  // NOLINTBEGIN(misc-include-cleaner)
  auto has_data_page_encoding = [](const parquet::ColumnChunkMetaData& chunk,
                                   parquet::Encoding::type encoding) {
    for (const parquet::PageEncodingStats& stat : chunk.encoding_stats()) {
      if (stat.page_type == parquet::PageType::DATA_PAGE &&
          stat.encoding == encoding && stat.count > 0) {
        return true;
      }
    }
    return false;
  };
  // NOLINTEND(misc-include-cleaner)

  // Default 1 MiB limit falls back to PLAIN data pages for 2 MiB of distinct
  // strings.
  const std::string default_path =
      write_with_limit("dict_default.parquet", std::nullopt);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<parquet::arrow::FileReader> default_rdr,
                       OpenParquetReader(default_path));
  ASSERT_EQ(default_rdr->num_row_groups(), 1);
  const auto default_chunk =
      default_rdr->parquet_reader()->metadata()->RowGroup(0)->ColumnChunk(0);
  EXPECT_TRUE(has_data_page_encoding(*default_chunk, parquet::Encoding::PLAIN));

  // 4 MiB limit keeps all data pages dictionary-encoded without PLAIN fallback.
  const std::string large_path =
      write_with_limit("dict_4mib.parquet", 4ULL << 20);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<parquet::arrow::FileReader> large_rdr,
                       OpenParquetReader(large_path));
  ASSERT_EQ(large_rdr->num_row_groups(), 1);
  const auto chunk =
      large_rdr->parquet_reader()->metadata()->RowGroup(0)->ColumnChunk(0);
  EXPECT_TRUE(chunk->has_dictionary_page());
  EXPECT_TRUE(
      has_data_page_encoding(*chunk, parquet::Encoding::RLE_DICTIONARY));
  EXPECT_FALSE(has_data_page_encoding(*chunk, parquet::Encoding::PLAIN));
  EXPECT_LT(chunk->total_uncompressed_size(),
            default_chunk->total_uncompressed_size());

  std::shared_ptr<arrow::Table> table;
  ASSERT_OK(internal::ToAbslStatus(large_rdr->ReadTable(&table)));
  ASSERT_EQ(table->num_rows(), kTotalRows);
  const auto arr =
      std::static_pointer_cast<arrow::StringArray>(table->column(0)->chunk(0));
  EXPECT_EQ(arr->GetString(0), distinct[0]);
  EXPECT_EQ(arr->GetString(kTotalRows - 1), distinct[kDistinct - 1]);
}

TEST(ParquetRecordConsumerTest, DisableStatisticsOmitsStatsAndPageIndexes) {
  Schema schema;
  const TypedFieldIndex<std::string> text_field =
      schema.RegisterFieldName<std::string>("text");
  const TypedFieldIndex<int64_t> id_field =
      schema.RegisterFieldName<int64_t>("id");
  const std::vector<ColumnSpec> columns = {ColumnSpec(text_field, "text"),
                                           ColumnSpec(id_field, "id")};

  auto write_file = [&](absl::string_view name, bool disable_stats) {
    const std::string path = absl::StrCat(testing::TempDir(), "/", name);
    ParquetExportOptions options;
    options.batch_size = 4;
    options.disable_statistics = disable_stats;
    absl::StatusOr<ParquetRecordConsumer> consumer =
        ParquetRecordConsumer::Build(columns, path, options);
    EXPECT_OK(consumer);
    if (!consumer.ok()) return path;
    for (int i = 0; i < 4; ++i) {
      Record record;
      record[text_field] = absl::StrCat("row_", i);
      record[id_field] = int64_t{i};
      EXPECT_THAT(consumer->Consume(record),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    EXPECT_OK(consumer->Finalize(ParseStatus::kComplete));
    return path;
  };

  const std::string enabled_path = write_file("stats_enabled.parquet", false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<parquet::arrow::FileReader> enabled_rdr,
                       OpenParquetReader(enabled_path));
  const auto enabled_chunk =
      enabled_rdr->parquet_reader()->metadata()->RowGroup(0)->ColumnChunk(0);
  EXPECT_TRUE(enabled_chunk->is_stats_set());
  EXPECT_NE(enabled_chunk->size_statistics(), nullptr);
  EXPECT_TRUE(enabled_chunk->GetColumnIndexLocation().has_value());
  EXPECT_TRUE(enabled_chunk->GetOffsetIndexLocation().has_value());

  const std::string disabled_path = write_file("stats_disabled.parquet", true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<parquet::arrow::FileReader> disabled_rdr,
                       OpenParquetReader(disabled_path));
  ASSERT_EQ(disabled_rdr->num_row_groups(), 1);
  const auto rg = disabled_rdr->parquet_reader()->metadata()->RowGroup(0);
  // `parquet::RowGroupReader`, `parquet::PageReader`, and
  // `parquet::DataPageStats` are likewise provided transitively via
  // `parquet/api/reader.h` (from `parquet/file_reader.h` and
  // `parquet/column_reader.h`).
  // NOLINTNEXTLINE(misc-include-cleaner)
  const std::shared_ptr<parquet::RowGroupReader> rg_reader =
      disabled_rdr->parquet_reader()->RowGroup(0);
  for (int c = 0; c < rg->num_columns(); ++c) {
    const auto chunk = rg->ColumnChunk(c);
    EXPECT_FALSE(chunk->is_stats_set());
    EXPECT_EQ(chunk->size_statistics(), nullptr);
    // A row group has no page index when neither location is present.
    EXPECT_FALSE(chunk->GetColumnIndexLocation().has_value());
    EXPECT_FALSE(chunk->GetOffsetIndexLocation().has_value());
    // Also confirm page statistics were not relocated into data page headers.
    // NOLINTNEXTLINE(misc-include-cleaner)
    const std::unique_ptr<parquet::PageReader> pager =
        rg_reader->GetColumnPageReader(c);
    int data_pages_seen = 0;
    // NOLINTNEXTLINE(misc-include-cleaner)
    pager->set_data_page_filter([&](const parquet::DataPageStats& stats) {
      ++data_pages_seen;
      EXPECT_EQ(stats.encoded_statistics, nullptr);
      return false;
    });
    while (pager->NextPage() != nullptr) {
    }
    EXPECT_GT(data_pages_seen, 0);
  }
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                       ReadParquetFile(disabled_path));
  EXPECT_EQ(table->num_rows(), 4);
}

TEST(ParquetRecordConsumerTest, DefaultBatchDictEncoderLimitRejectsOversized) {
  Schema schema;
  const TypedFieldIndex<std::string> str_field =
      schema.RegisterFieldName<std::string>("s");
  const TypedFieldIndex<std::vector<std::string>> vstr_field =
      schema.RegisterFieldName<std::vector<std::string>>("vs");
  const TypedFieldIndex<std::vector<int32_t>> vi32_field =
      schema.RegisterFieldName<std::vector<int32_t>>("vi32");
  const TypedFieldIndex<std::vector<uint32_t>> vu32_field =
      schema.RegisterFieldName<std::vector<uint32_t>>("vu32");
  const TypedFieldIndex<std::vector<int64_t>> vi64_field =
      schema.RegisterFieldName<std::vector<int64_t>>("vi64");
  const TypedFieldIndex<std::vector<uint64_t>> vu64_field =
      schema.RegisterFieldName<std::vector<uint64_t>>("vu64");
  const TypedFieldIndex<std::vector<double>> vdbl_field =
      schema.RegisterFieldName<std::vector<double>>("vdbl");

  // max_default_dict_bytes = 24 - 4 = 20 (with 8 + 2*4 + 4 = 20 < 24, and above
  // dictionary_page_size_limit = 8 since each default-mode batch starts a fresh
  // row group dictionary).
  internal::ParquetWriteLimits limits;
  limits.max_arrow_slice_encoded_bytes = 4;
  limits.max_dictionary_page_size_limit = 8;
  limits.dict_slack_bytes = 4;
  limits.max_dict_encoded_bytes = 24;
  ParquetExportOptions options;
  options.batch_size = 2;
  options.dictionary_page_size_limit = 8;

  auto run = [&](absl::string_view name, const ColumnSpec& col,
                 std::vector<Record> records) -> absl::Status {
    const std::string path = absl::StrCat(testing::TempDir(), "/", name);
    TF_ASSIGN_OR_RETURN(
        ParquetRecordConsumer consumer,
        internal::BuildParquetRecordConsumerWithLimits(
            {col}, path, DefaultParquetWriterExecutorFactory, options, limits));
    for (Record& record : records) {
      TF_RETURN_IF_ERROR(consumer.Consume(record).status());
    }
    return consumer.Finalize(ParseStatus::kComplete);
  };

  auto make_str = [&](std::string a, std::string b) {
    std::vector<Record> rows(2);
    rows[0][str_field] = std::move(a);
    rows[1][str_field] = std::move(b);
    return rows;
  };
  // 2 * (6 + 4) = 20 fits; 2 * (7 + 4) = 22 exceeds 20.
  EXPECT_OK(run("dict_str_ok.parquet", ColumnSpec(str_field, "s"),
                make_str("abcdef", "123456")));
  EXPECT_THAT(run("dict_str_bad.parquet", ColumnSpec(str_field, "s"),
                  make_str("abcdefg", "1234567")),
              StatusIs(absl::StatusCode::kResourceExhausted));

  // list<utf8>: (7 + 4) * 2 = 22 exceeds 20.
  {
    std::vector<Record> rows(1);
    rows[0][vstr_field] = std::vector<std::string>{"abcdefg", "1234567"};
    EXPECT_THAT(run("dict_vstr_bad.parquet", ColumnSpec(vstr_field, "vs"),
                    std::move(rows)),
                StatusIs(absl::StatusCode::kResourceExhausted));
  }

  // list<uint32_t>: 5 * 4 = 20 fits; 6 * 4 = 24 exceeds 20.
  {
    std::vector<Record> ok_rows(1);
    ok_rows[0][vu32_field] = std::vector<uint32_t>{1, 2, 3, 4, 5};
    EXPECT_OK(run("dict_vu32_ok.parquet", ColumnSpec(vu32_field, "vu32"),
                  std::move(ok_rows)));
    std::vector<Record> bad_rows(1);
    bad_rows[0][vu32_field] = std::vector<uint32_t>{1, 2, 3, 4, 5, 6};
    EXPECT_THAT(run("dict_vu32_bad.parquet", ColumnSpec(vu32_field, "vu32"),
                    std::move(bad_rows)),
                StatusIs(absl::StatusCode::kResourceExhausted));
  }

  // list<int32_t>: 6 * 4 = 24 exceeds 20.
  {
    std::vector<Record> rows(1);
    rows[0][vi32_field] = std::vector<int32_t>{1, 2, 3, 4, 5, 6};
    EXPECT_THAT(run("dict_vi32_bad.parquet", ColumnSpec(vi32_field, "vi32"),
                    std::move(rows)),
                StatusIs(absl::StatusCode::kResourceExhausted));
  }

  // list<int64_t>, list<uint64_t>, and list<double>: 3 * 8 = 24 exceeds 20.
  {
    std::vector<Record> rows(1);
    rows[0][vi64_field] = std::vector<int64_t>{1, 2, 3};
    EXPECT_THAT(run("dict_vi64_bad.parquet", ColumnSpec(vi64_field, "vi64"),
                    std::move(rows)),
                StatusIs(absl::StatusCode::kResourceExhausted));
  }
  {
    std::vector<Record> rows(1);
    rows[0][vu64_field] = std::vector<uint64_t>{1, 2, 3};
    EXPECT_THAT(run("dict_vu64_bad.parquet", ColumnSpec(vu64_field, "vu64"),
                    std::move(rows)),
                StatusIs(absl::StatusCode::kResourceExhausted));
  }
  {
    std::vector<Record> rows(1);
    rows[0][vdbl_field] = std::vector<double>{1.0, 2.0, 3.0};
    EXPECT_THAT(run("dict_vdbl_bad.parquet", ColumnSpec(vdbl_field, "vdbl"),
                    std::move(rows)),
                StatusIs(absl::StatusCode::kResourceExhausted));
  }
}

std::vector<int64_t> ReadRowGroupSizes(absl::string_view file_path) {
  absl::StatusOr<std::unique_ptr<parquet::arrow::FileReader>> reader =
      OpenParquetReader(file_path);
  EXPECT_OK(reader);
  if (!reader.ok()) return {};
  std::vector<int64_t> sizes;
  const int num_rgs = (*reader)->num_row_groups();
  sizes.reserve(num_rgs);
  for (int i = 0; i < num_rgs; ++i) {
    sizes.push_back(
        (*reader)->parquet_reader()->metadata()->RowGroup(i)->num_rows());
  }
  return sizes;
}

std::vector<int64_t> ReadInt64Column(const arrow::Table& table,
                                     int column_index) {
  std::vector<int64_t> out;
  const std::shared_ptr<arrow::ChunkedArray>& col = table.column(column_index);
  out.reserve(col->length());
  for (const std::shared_ptr<arrow::Array>& chunk : col->chunks()) {
    const auto ints = std::static_pointer_cast<arrow::Int64Array>(chunk);
    for (int64_t i = 0; i < ints->length(); ++i) {
      EXPECT_TRUE(ints->IsValid(i));
      out.push_back(ints->Value(i));
    }
  }
  return out;
}

std::vector<std::optional<std::string>> ReadOptionalStringColumn(
    const arrow::Table& table, int column_index) {
  std::vector<std::optional<std::string>> out;
  const std::shared_ptr<arrow::ChunkedArray>& col = table.column(column_index);
  out.reserve(col->length());
  for (const std::shared_ptr<arrow::Array>& chunk : col->chunks()) {
    const auto strs = std::static_pointer_cast<arrow::StringArray>(chunk);
    for (int64_t i = 0; i < strs->length(); ++i) {
      if (strs->IsNull(i)) {
        out.push_back(std::nullopt);
      } else {
        out.push_back(strs->GetString(i));
      }
    }
  }
  return out;
}

TEST(ParquetRecordConsumerTest, MaxRowGroupRowsValidationRejectsBeforeOpening) {
  Schema schema;
  const TypedFieldIndex<int64_t> id_field =
      schema.RegisterFieldName<int64_t>("id");
  const std::vector<ColumnSpec> columns = {ColumnSpec(id_field, "id")};
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/invalid_rg_rows.parquet");

  ParquetExportOptions zero_rg;
  zero_rg.max_row_group_rows = 0;
  EXPECT_THAT(ParquetRecordConsumer::Build(columns, file_path, zero_rg),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ParquetExportOptions above_int32;
  above_int32.max_row_group_rows =
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1u;
  EXPECT_THAT(ParquetRecordConsumer::Build(columns, file_path, above_int32),
              StatusIs(absl::StatusCode::kInvalidArgument));

  internal::ParquetWriteLimits zero_buf;
  zero_buf.max_row_group_buffered_bytes = 0;
  EXPECT_THAT(internal::BuildParquetRecordConsumerWithLimits(
                  columns, file_path, DefaultParquetWriterExecutorFactory,
                  ParquetExportOptions{}, zero_buf),
              StatusIs(absl::StatusCode::kInvalidArgument));

  internal::ParquetWriteLimits huge_buf;
  huge_buf.max_row_group_buffered_bytes =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1u;
  EXPECT_THAT(internal::BuildParquetRecordConsumerWithLimits(
                  columns, file_path, DefaultParquetWriterExecutorFactory,
                  ParquetExportOptions{}, huge_buf),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(tsl::Env::Default()->FileExists(file_path),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ParquetRecordConsumerTest, BufferedRowGroupsSpanAndSplitBatches) {
  Schema schema;
  const TypedFieldIndex<int64_t> id_field =
      schema.RegisterFieldName<int64_t>("id");
  const TypedFieldIndex<std::string> label_field =
      schema.RegisterFieldName<std::string>("label");
  const std::vector<ColumnSpec> columns = {ColumnSpec(id_field, "id"),
                                           ColumnSpec(label_field, "label")};

  auto write_rows = [&](absl::string_view name, uint32_t batch_size,
                        uint32_t max_rg_rows, int count) {
    const std::string path = absl::StrCat(testing::TempDir(), "/", name);
    ParquetExportOptions options;
    options.batch_size = batch_size;
    options.max_row_group_rows = max_rg_rows;
    absl::StatusOr<ParquetRecordConsumer> consumer =
        ParquetRecordConsumer::Build(columns, path, options);
    EXPECT_OK(consumer);
    if (!consumer.ok()) return path;
    for (int i = 0; i < count; ++i) {
      Record record;
      record[id_field] = int64_t{i};
      if (i % 2 == 0) {
        record[label_field] = absl::StrCat("v", i);
      }
      EXPECT_THAT(consumer->Consume(record),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    EXPECT_OK(consumer->Finalize(ParseStatus::kComplete));
    return path;
  };

  auto expect_rows = [](absl::string_view path, int count) {
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                         ReadParquetFile(path));
    ASSERT_EQ(table->num_rows(), count);
    std::vector<int64_t> expected_ids;
    std::vector<std::optional<std::string>> expected_labels;
    expected_ids.reserve(count);
    expected_labels.reserve(count);
    for (int i = 0; i < count; ++i) {
      expected_ids.push_back(i);
      if (i % 2 == 0) {
        expected_labels.push_back(absl::StrCat("v", i));
      } else {
        expected_labels.push_back(std::nullopt);
      }
    }
    EXPECT_EQ(ReadInt64Column(*table, 0), expected_ids);
    EXPECT_EQ(ReadOptionalStringColumn(*table, 1), expected_labels);
  };

  // Batches {2, 2, 1} merge and split to row groups {3, 2}.
  const std::string span_path = write_rows("rg_span.parquet", 2, 3, 5);
  EXPECT_THAT(ReadRowGroupSizes(span_path), ElementsAre(3, 2));
  expect_rows(span_path, 5);

  // Batch larger than max_row_group_rows splits within the batch.
  const std::string split_path = write_rows("rg_split.parquet", 5, 2, 5);
  EXPECT_THAT(ReadRowGroupSizes(split_path), ElementsAre(2, 2, 1));
  expect_rows(split_path, 5);

  // Exact multiple emits no trailing zero-row group.
  const std::string exact_path = write_rows("rg_exact.parquet", 2, 4, 4);
  EXPECT_THAT(ReadRowGroupSizes(exact_path), ElementsAre(4));
  expect_rows(exact_path, 4);

  // Zero rows emits zero row groups.
  const std::string empty_path = write_rows("rg_empty.parquet", 2, 3, 0);
  EXPECT_THAT(ReadRowGroupSizes(empty_path), ElementsAre());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> empty_table,
                       ReadParquetFile(empty_path));
  EXPECT_EQ(empty_table->num_rows(), 0);
}

TEST(ParquetRecordConsumerTest, BufferedRowGroupRotatesOnMemoryLimit) {
  Schema schema;
  const TypedFieldIndex<std::string> text_field =
      schema.RegisterFieldName<std::string>("text");
  const std::vector<ColumnSpec> columns = {ColumnSpec(text_field, "text")};

  constexpr int kRows = 32;
  constexpr size_t kLen = 64 * 1024;
  auto make_incompressible = [](uint32_t seed) {
    std::string out(kLen, '\0');
    uint64_t state = 0x9e3779b97f4a7c15ULL ^ seed;
    for (size_t i = 0; i < kLen; ++i) {
      state ^= state >> 12;
      state ^= state << 25;
      state ^= state >> 27;
      // Keep valid printable ASCII so the string is valid UTF-8.
      out[i] = static_cast<char>(' ' + ((state * 0x2545F4914F6CDD1DULL) % 95));
    }
    return out;
  };

  internal::ParquetWriteLimits limits;
  limits.max_row_group_buffered_bytes = 512ULL << 10;
  ParquetExportOptions options;
  options.batch_size = 1;
  options.max_row_group_rows = 1000;
  options.compression_type = arrow::Compression::ZSTD;
  options.compression_level = 3;

  const std::string rand_path =
      absl::StrCat(testing::TempDir(), "/rg_mem_rand.parquet");
  ASSERT_OK_AND_ASSIGN(
      ParquetRecordConsumer rand_consumer,
      internal::BuildParquetRecordConsumerWithLimits(
          columns, rand_path, DefaultParquetWriterExecutorFactory, options,
          limits));
  std::vector<std::optional<std::string>> expected_rand;
  expected_rand.reserve(kRows);
  for (int i = 0; i < kRows; ++i) {
    std::string value = make_incompressible(static_cast<uint32_t>(i));
    expected_rand.push_back(value);
    Record record;
    record[text_field] = std::move(value);
    EXPECT_THAT(rand_consumer.Consume(record),
                IsOkAndHolds(Eq(StepControl::kContinue)));
  }
  EXPECT_OK(rand_consumer.Finalize(ParseStatus::kComplete));
  EXPECT_GT(ReadRowGroupSizes(rand_path).size(), 1u);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> rand_table,
                       ReadParquetFile(rand_path));
  EXPECT_EQ(ReadOptionalStringColumn(*rand_table, 0), expected_rand);

  const std::string same_path =
      absl::StrCat(testing::TempDir(), "/rg_mem_same.parquet");
  ASSERT_OK_AND_ASSIGN(
      ParquetRecordConsumer same_consumer,
      internal::BuildParquetRecordConsumerWithLimits(
          columns, same_path, DefaultParquetWriterExecutorFactory, options,
          limits));
  const std::string repeated = make_incompressible(0);
  for (int i = 0; i < kRows; ++i) {
    Record record;
    record[text_field] = repeated;
    EXPECT_THAT(same_consumer.Consume(record),
                IsOkAndHolds(Eq(StepControl::kContinue)));
  }
  EXPECT_OK(same_consumer.Finalize(ParseStatus::kComplete));
  EXPECT_THAT(ReadRowGroupSizes(same_path), ElementsAre(kRows));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> same_table,
                       ReadParquetFile(same_path));
  EXPECT_EQ(ReadOptionalStringColumn(*same_table, 0),
            std::vector<std::optional<std::string>>(kRows, repeated));
}

class CountingInlineExecutor : public tensorflow::profiler::Executor {
 public:
  explicit CountingInlineExecutor(std::atomic<int>& count) : count_(count) {}
  void Execute(std::function<void()> fn) override {
    count_.fetch_add(1, std::memory_order_relaxed);
    fn();
  }
  void JoinAll() override {}

 private:
  std::atomic<int>& count_;
};

TEST(ParquetRecordConsumerTest, WriteLimitsEnforceTwoSliceInvariant) {
  Schema schema;
  const TypedFieldIndex<std::string> text_field =
      schema.RegisterFieldName<std::string>("text");
  const std::vector<ColumnSpec> columns = {ColumnSpec(text_field, "text")};
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/invalid_two_slice.parquet");

  ParquetExportOptions options;
  options.dictionary_page_size_limit = 10;

  // dict (10) + S (20) + slack (5) = 35 < 50, but dict + 2*S + slack = 55
  // >= 50.
  internal::ParquetWriteLimits bad_two_slice;
  bad_two_slice.max_dictionary_page_size_limit = 10;
  bad_two_slice.max_arrow_slice_encoded_bytes = 20;
  bad_two_slice.dict_slack_bytes = 5;
  bad_two_slice.max_dict_encoded_bytes = 50;
  EXPECT_THAT(internal::BuildParquetRecordConsumerWithLimits(
                  columns, file_path, DefaultParquetWriterExecutorFactory,
                  options, bad_two_slice),
              StatusIs(absl::StatusCode::kInvalidArgument));

  internal::ParquetWriteLimits zero_slice = bad_two_slice;
  zero_slice.max_arrow_slice_encoded_bytes = 0;
  EXPECT_THAT(internal::BuildParquetRecordConsumerWithLimits(
                  columns, file_path, DefaultParquetWriterExecutorFactory,
                  options, zero_slice),
              StatusIs(absl::StatusCode::kInvalidArgument));

  internal::ParquetWriteLimits zero_list;
  zero_list.max_list_elements = 0;
  EXPECT_THAT(internal::BuildParquetRecordConsumerWithLimits(
                  columns, file_path, DefaultParquetWriterExecutorFactory,
                  options, zero_list),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(tsl::Env::Default()->FileExists(file_path),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ParquetRecordConsumerTest, BufferedSliceAndRotationGuards) {
  Schema schema;
  const TypedFieldIndex<std::string> str_field =
      schema.RegisterFieldName<std::string>("s");
  const TypedFieldIndex<std::vector<std::string>> vstr_field =
      schema.RegisterFieldName<std::vector<std::string>>("vs");
  const TypedFieldIndex<std::vector<uint32_t>> vu32_field =
      schema.RegisterFieldName<std::vector<uint32_t>>("vu32");

  // max_append_to_open_rg = 200 - 20 - 30 - 10 = 140; S = 30.
  internal::ParquetWriteLimits limits;
  limits.max_dictionary_page_size_limit = 20;
  limits.max_arrow_slice_encoded_bytes = 30;
  limits.dict_slack_bytes = 10;
  limits.max_dict_encoded_bytes = 200;
  limits.max_single_string_bytes = 180;
  limits.max_binary_bytes = 500;
  limits.max_list_elements = 100;
  limits.max_single_row_list_encoded_limit = 180;
  limits.max_single_row_numeric_list_bytes = 180;

  ParquetExportOptions options;
  options.batch_size = 10;
  options.max_row_group_rows = 100;
  options.dictionary_page_size_limit = 20;

  // Row 0: len 10 (enc 14 <= 30) -> open RG.
  // Row 1: len 50 (enc 54 > 30, <= 140) -> appends to open RG, then
  // post-rotates. Row 2: len 10 (enc 14 <= 30) -> new RG (rg_rows = 1). Row 3:
  // len 150 (enc 154 > 140) -> pre-rotates to own RG, then post-rotates. Row 4:
  // len 10 (enc 14 <= 30) -> new RG. Expected row groups: {2, 1, 1, 1}.
  {
    const std::string path =
        absl::StrCat(testing::TempDir(), "/slice_str_rot.parquet");
    ASSERT_OK_AND_ASSIGN(
        ParquetRecordConsumer consumer,
        internal::BuildParquetRecordConsumerWithLimits(
            {ColumnSpec(str_field, "s")}, path,
            DefaultParquetWriterExecutorFactory, options, limits));
    for (const size_t len : {10, 50, 10, 150, 10}) {
      Record r;
      r[str_field] = std::string(len, 'a');
      EXPECT_THAT(consumer.Consume(r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_THAT(ReadRowGroupSizes(path), ElementsAre(2, 1, 1, 1));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                         ReadParquetFile(path));
    std::vector<int64_t> got_lengths;
    const auto& col = table->column(0);
    for (int c = 0; c < col->num_chunks(); ++c) {
      const auto& arr = static_cast<const arrow::StringArray&>(*col->chunk(c));
      for (int64_t j = 0; j < arr.length(); ++j) {
        got_lengths.push_back(arr.value_length(j));
      }
    }
    EXPECT_THAT(got_lengths, ElementsAre(10, 50, 10, 150, 10));
  }

  // list<utf8> cumulative raw-bytes rotation across slices:
  // max_binary_bytes = 10; three rows of {"abcd"} (raw 4, enc 8 <= 30) -> {2,
  // 1}.
  {
    internal::ParquetWriteLimits vstr_limits = limits;
    vstr_limits.max_binary_bytes = 10;
    const std::string path =
        absl::StrCat(testing::TempDir(), "/slice_vstr_raw.parquet");
    ASSERT_OK_AND_ASSIGN(
        ParquetRecordConsumer consumer,
        internal::BuildParquetRecordConsumerWithLimits(
            {ColumnSpec(vstr_field, "vs")}, path,
            DefaultParquetWriterExecutorFactory, options, vstr_limits));
    for (int i = 0; i < 3; ++i) {
      Record r;
      r[vstr_field] = std::vector<std::string>{"abcd"};
      EXPECT_THAT(consumer.Consume(r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_THAT(ReadRowGroupSizes(path), ElementsAre(2, 1));
  }

  // list<uint32_t> cumulative level rotation (including null and empty lists,
  // each costing 1 level): max_list_elements = 4 -> rows of [2, 0, null, 2, 1]
  // have levels [2, 1, 1, 2, 1] -> row groups {3, 2}.
  {
    internal::ParquetWriteLimits lvl_limits = limits;
    lvl_limits.max_list_elements = 4;
    const std::string path =
        absl::StrCat(testing::TempDir(), "/slice_vu32_levels.parquet");
    ASSERT_OK_AND_ASSIGN(
        ParquetRecordConsumer consumer,
        internal::BuildParquetRecordConsumerWithLimits(
            {ColumnSpec(vu32_field, "vu32")}, path,
            DefaultParquetWriterExecutorFactory, options, lvl_limits));
    Record r0;
    r0[vu32_field] = std::vector<uint32_t>{1, 2};
    Record r1;
    r1[vu32_field] = std::vector<uint32_t>{};
    Record r2;  // null
    Record r3;
    r3[vu32_field] = std::vector<uint32_t>{3, 4};
    Record r4;
    r4[vu32_field] = std::vector<uint32_t>{5};
    for (Record* r : {&r0, &r1, &r2, &r3, &r4}) {
      EXPECT_THAT(consumer.Consume(*r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_THAT(ReadRowGroupSizes(path), ElementsAre(3, 2));
  }

  // Multiple small numeric-list rows exceeding S stay in one RG via slicing
  // when each row <= S (3 * 4 = 12 <= 30; 4 rows -> 2 slices of 2, 1 RG).
  {
    const std::string path =
        absl::StrCat(testing::TempDir(), "/slice_vu32_single_rg.parquet");
    ASSERT_OK_AND_ASSIGN(
        ParquetRecordConsumer consumer,
        internal::BuildParquetRecordConsumerWithLimits(
            {ColumnSpec(vu32_field, "vu32")}, path,
            DefaultParquetWriterExecutorFactory, options, limits));
    for (int i = 0; i < 4; ++i) {
      Record r;
      r[vu32_field] = std::vector<uint32_t>{1, 2, 3};
      EXPECT_THAT(consumer.Consume(r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_THAT(ReadRowGroupSizes(path), ElementsAre(4));
  }
}

TEST(ParquetRecordConsumerTest,
     StreamingRejectsOversizedRecordAndHandlesWriterFailure) {
  Schema schema;
  const TypedFieldIndex<std::string> str_field =
      schema.RegisterFieldName<std::string>("s");
  const TypedFieldIndex<std::vector<std::string>> vstr_field =
      schema.RegisterFieldName<std::vector<std::string>>("vs");
  const TypedFieldIndex<std::vector<uint32_t>> vnum_field =
      schema.RegisterFieldName<std::vector<uint32_t>>("vn");
  const std::vector<ColumnSpec> columns = {ColumnSpec(str_field, "s"),
                                           ColumnSpec(vstr_field, "vs"),
                                           ColumnSpec(vnum_field, "vn")};

  // In streaming mode, invalid oversized records are rejected directly inside
  // `Consume` without incrementing `record_count` or poisoning the consumer.
  auto expect_rejected = [&](absl::string_view name,
                             const internal::ParquetWriteLimits& limits,
                             Record bad, Record ok) {
    SCOPED_TRACE(name);
    ParquetExportOptions options;
    options.batch_size = 1;
    options.max_row_group_rows = 10;
    const std::string path =
        absl::StrCat(testing::TempDir(), "/stream_reject_", name, ".parquet");
    ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                         internal::BuildParquetRecordConsumerWithLimits(
                             columns, path, DefaultParquetWriterExecutorFactory,
                             options, limits));
    EXPECT_THAT(consumer.Consume(bad),
                StatusIs(absl::StatusCode::kResourceExhausted));
    EXPECT_EQ(consumer.record_count(), 0);
    EXPECT_THAT(consumer.Consume(ok), IsOkAndHolds(Eq(StepControl::kContinue)));
    EXPECT_EQ(consumer.record_count(), 1);
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_THAT(ReadRowGroupSizes(path), ElementsAre(1));
  };
  {
    internal::ParquetWriteLimits limits;
    limits.max_single_string_bytes = 5;
    Record bad;
    bad[str_field] = "toolong";
    Record ok;
    ok[str_field] = "ok";
    expect_rejected("single_string", limits, std::move(bad), std::move(ok));
  }
  {
    internal::ParquetWriteLimits limits;
    limits.max_single_string_bytes = 10;
    limits.max_binary_bytes = 5;
    Record bad;
    bad[str_field] = "123456";
    Record ok;
    ok[str_field] = "ok";
    expect_rejected("binary_bytes", limits, std::move(bad), std::move(ok));
  }
  {
    internal::ParquetWriteLimits limits;
    limits.max_single_row_list_encoded_limit = 10;
    Record bad;
    bad[vstr_field] = std::vector<std::string>{"abcd", "efgh"};
    Record ok;
    ok[vstr_field] = std::vector<std::string>{"a"};
    expect_rejected("string_list", limits, std::move(bad), std::move(ok));
  }
  {
    internal::ParquetWriteLimits limits;
    limits.max_list_elements = 2;
    Record bad;
    bad[vnum_field] = std::vector<uint32_t>{1, 2, 3};
    Record ok;
    ok[vnum_field] = std::vector<uint32_t>{1, 2};
    expect_rejected("list_elements", limits, std::move(bad), std::move(ok));
  }
  {
    internal::ParquetWriteLimits limits;
    limits.max_single_row_numeric_list_bytes = 8;
    Record bad;
    bad[vnum_field] = std::vector<uint32_t>{1, 2, 3};
    Record ok;
    ok[vnum_field] = std::vector<uint32_t>{1, 2};
    expect_rejected("numeric_list_bytes", limits, std::move(bad),
                    std::move(ok));
  }

  // NewBufferedRowGroup codec error (SNAPPY rejects explicit compression level)
  // preserves the exact original error across subsequent Consume calls and
  // Close without crashing, and releases buffered heap strings unconditionally.
  {
    std::atomic<int> flushes{0};
    ParquetExportOptions options;
    options.batch_size = 2;
    options.max_row_group_rows = 10;
    options.compression_type = arrow::Compression::SNAPPY;
    options.compression_level = 3;
    const std::string path =
        absl::StrCat(testing::TempDir(), "/buf_fail_snappy.parquet");
    ASSERT_OK_AND_ASSIGN(
        ParquetRecordConsumer consumer,
        ParquetRecordConsumer::Build(
            columns, path,
            [&] { return std::make_unique<CountingInlineExecutor>(flushes); },
            options));
    for (int i = 0; i < 2; ++i) {
      Record r;
      r[str_field] = std::string(128, 'x');
      EXPECT_THAT(consumer.Consume(r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    EXPECT_EQ(flushes.load(), 1);
    Record trigger;
    trigger[str_field] = std::string(128, 'x');
    absl::Status first_err = consumer.Consume(trigger).status();
    ASSERT_FALSE(first_err.ok());
    for (int i = 3; i < 6; ++i) {
      Record r;
      r[str_field] = std::string(128, 'x');
      EXPECT_EQ(consumer.Consume(r).status(), first_err);
    }
    EXPECT_EQ(flushes.load(), 3);
    EXPECT_EQ(consumer.Finalize(ParseStatus::kComplete), first_err);
  }
}

TEST(ParquetRecordConsumerTest, RejectsInvalidStreamingOptionsAndLimits) {
  Schema schema;
  const TypedFieldIndex<std::string> str_field =
      schema.RegisterFieldName<std::string>("s");
  const std::vector<ColumnSpec> columns = {ColumnSpec(str_field, "s")};
  const std::string path =
      absl::StrCat(testing::TempDir(), "/invalid_streaming.parquet");

  ParquetExportOptions zero_bytes;
  zero_bytes.max_batch_bytes = 0;
  EXPECT_THAT(ParquetRecordConsumer::Build(columns, path, zero_bytes),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ParquetExportOptions rg_only;
  rg_only.max_row_group_rows = 4;
  internal::ParquetWriteLimits zero_default_bytes;
  zero_default_bytes.default_streaming_max_batch_bytes = 0;
  EXPECT_THAT(internal::BuildParquetRecordConsumerWithLimits(
                  columns, path, DefaultParquetWriterExecutorFactory, rg_only,
                  zero_default_bytes),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(tsl::Env::Default()->FileExists(path),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ParquetRecordConsumerTest, StreamingPostSealAndSingleOptionActivation) {
  Schema schema;
  const TypedFieldIndex<std::string> str_field =
      schema.RegisterFieldName<std::string>("s");
  const std::vector<ColumnSpec> columns = {ColumnSpec(str_field, "s")};

  // Setting only `max_batch_bytes` enables streaming mode with post-seal
  // overshoot of at most 1 record: each 4-byte string has 8 encoded bytes, so
  // `max_batch_bytes = 10` flushes every 2 rows (16 >= 10) while buffering all
  // 4 rows into one default-sized row group. Also tests inline execution and
  // `Finalize` with `active_count == 0` (when `record_count % batch_size !=
  // 0`).
  {
    std::atomic<int> flushes{0};
    ParquetExportOptions options;
    options.batch_size = 10;
    options.max_batch_bytes = 10;
    const std::string path =
        absl::StrCat(testing::TempDir(), "/stream_post_seal.parquet");
    ASSERT_OK_AND_ASSIGN(
        ParquetRecordConsumer consumer,
        ParquetRecordConsumer::Build(
            columns, path,
            [&] { return std::make_unique<CountingInlineExecutor>(flushes); },
            options));
    for (int i = 0; i < 4; ++i) {
      Record r;
      r[str_field] = "abcd";
      EXPECT_THAT(consumer.Consume(r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    EXPECT_EQ(flushes.load(), 2);
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_EQ(flushes.load(), 2);
    EXPECT_THAT(ReadRowGroupSizes(path), ElementsAre(4));
  }

  // Setting only `max_row_group_rows` activates streaming mode using
  // `default_streaming_max_batch_bytes` (10 bytes here -> 2 flushes of 2 rows,
  // 1 row group of 4 rows).
  {
    std::atomic<int> flushes{0};
    internal::ParquetWriteLimits limits;
    limits.default_streaming_max_batch_bytes = 10;
    ParquetExportOptions options;
    options.batch_size = 10;
    options.max_row_group_rows = 100;
    const std::string path =
        absl::StrCat(testing::TempDir(), "/stream_rg_only.parquet");
    ASSERT_OK_AND_ASSIGN(
        ParquetRecordConsumer consumer,
        internal::BuildParquetRecordConsumerWithLimits(
            columns, path,
            [&] { return std::make_unique<CountingInlineExecutor>(flushes); },
            options, limits));
    for (int i = 0; i < 4; ++i) {
      Record r;
      r[str_field] = "abcd";
      EXPECT_THAT(consumer.Consume(r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    EXPECT_EQ(flushes.load(), 2);
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_THAT(ReadRowGroupSizes(path), ElementsAre(4));
  }

  // InlineExecutor with batch_size = 1 does not deadlock and reuses slots
  // across multiple epochs containing both non-empty SSO and heap strings.
  {
    std::atomic<int> flushes{0};
    ParquetExportOptions options;
    options.batch_size = 1;
    options.max_batch_bytes = 1024;
    const std::string path =
        absl::StrCat(testing::TempDir(), "/stream_inline_bs1.parquet");
    ASSERT_OK_AND_ASSIGN(
        ParquetRecordConsumer consumer,
        ParquetRecordConsumer::Build(
            columns, path,
            [&] { return std::make_unique<CountingInlineExecutor>(flushes); },
            options));
    for (int i = 0; i < 6; ++i) {
      Record r;
      r[str_field] = (i % 3 == 0)   ? "Add"
                     : (i % 3 == 1) ? std::string(128, 'z')
                                    : std::string();
      EXPECT_THAT(consumer.Consume(r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    EXPECT_EQ(flushes.load(), 6);
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_THAT(ReadRowGroupSizes(path), ElementsAre(6));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                         ReadParquetFile(path));
    std::vector<std::string> got_values;
    const auto& col = table->column(0);
    for (int c = 0; c < col->num_chunks(); ++c) {
      const auto& arr = static_cast<const arrow::StringArray&>(*col->chunk(c));
      for (int64_t j = 0; j < arr.length(); ++j) {
        got_values.push_back(arr.GetString(j));
      }
    }
    const std::string kHeap(128, 'z');
    EXPECT_THAT(got_values, ElementsAre("Add", kHeap, "", "Add", kHeap, ""));
  }
}

TEST(ParquetRecordConsumerTest, StreamingMaxRecordCountAndConcurrentConsume) {
  Schema schema;
  const TypedFieldIndex<int64_t> id_field =
      schema.RegisterFieldName<int64_t>("id");
  const TypedFieldIndex<std::string> str_field =
      schema.RegisterFieldName<std::string>("s");
  const TypedFieldIndex<std::vector<uint32_t>> list_field =
      schema.RegisterFieldName<std::vector<uint32_t>>("v");
  const std::vector<ColumnSpec> columns = {ColumnSpec(id_field, "id"),
                                           ColumnSpec(str_field, "s"),
                                           ColumnSpec(list_field, "v")};

  // `max_record_count == 0` returns kStop without inspecting the record.
  {
    internal::ParquetWriteLimits limits;
    limits.max_single_string_bytes = 2;
    ParquetExportOptions options;
    options.max_record_count = 0;
    options.max_batch_bytes = 16;
    const std::string path =
        absl::StrCat(testing::TempDir(), "/stream_max_zero.parquet");
    ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                         internal::BuildParquetRecordConsumerWithLimits(
                             columns, path, DefaultParquetWriterExecutorFactory,
                             options, limits));
    Record oversized;
    oversized[str_field] = "oversized";
    EXPECT_THAT(consumer.Consume(oversized),
                IsOkAndHolds(Eq(StepControl::kStop)));
    EXPECT_EQ(consumer.record_count(), 0);
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_THAT(ReadRowGroupSizes(path), testing::IsEmpty());
  }

  // `max_record_count` mid-row-group flushes the exact trailing count.
  {
    ParquetExportOptions options;
    options.batch_size = 8;
    options.max_batch_bytes = 1024;
    options.max_row_group_rows = 10;
    options.max_record_count = 5;
    const std::string path =
        absl::StrCat(testing::TempDir(), "/stream_max_mid.parquet");
    ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                         ParquetRecordConsumer::Build(columns, path, options));
    for (int i = 0; i < 5; ++i) {
      Record r;
      r[id_field] = static_cast<int64_t>(i);
      r[str_field] = "Add";
      EXPECT_THAT(consumer.Consume(r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    Record extra;
    extra[id_field] = int64_t{99};
    EXPECT_THAT(consumer.Consume(extra), IsOkAndHolds(Eq(StepControl::kStop)));
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_THAT(ReadRowGroupSizes(path), ElementsAre(5));
  }

  // 8-thread concurrent `Consume` without and with `max_record_count`.
  for (const std::optional<uint64_t> cap :
       {std::optional<uint64_t>(std::nullopt), std::optional<uint64_t>(123)}) {
    constexpr int kThreads = 8;
    constexpr int kPerThread = 50;
    const uint64_t expected_rows = cap.value_or(kThreads * kPerThread);
    ParquetExportOptions options;
    options.batch_size = 4;
    options.max_batch_bytes = 64;
    options.max_row_group_rows = 100;
    options.max_record_count = cap;
    const std::string path = absl::StrCat(
        testing::TempDir(), "/stream_concurrent_", expected_rows, ".parquet");
    ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                         ParquetRecordConsumer::Build(columns, path, options));
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t] {
        for (int i = 0; i < kPerThread; ++i) {
          Record r;
          r[id_field] = static_cast<int64_t>(t * kPerThread + i);
          if (i % 3 == 0) {
            r[str_field] = "Add";
          } else if (i % 3 == 1) {
            r[str_field] = std::string(40, 'a');
          }
          if (i % 2 == 0) {
            r[list_field] = std::vector<uint32_t>{1, 2, 3};
          }
          absl::StatusOr<StepControl> ctrl = consumer.Consume(r);
          EXPECT_OK(ctrl.status());
          if (!ctrl.ok() || *ctrl == StepControl::kStop) break;
        }
      });
    }
    for (std::thread& thread : threads) thread.join();
    EXPECT_EQ(consumer.record_count(), expected_rows);
    EXPECT_OK(consumer.Finalize(ParseStatus::kComplete));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                         ReadParquetFile(path));
    EXPECT_EQ(static_cast<uint64_t>(table->num_rows()), expected_rows);
    if (!cap.has_value()) {
      absl::flat_hash_set<int64_t> ids;
      const auto& col = table->column(0);
      for (int c = 0; c < col->num_chunks(); ++c) {
        const auto& arr = static_cast<const arrow::Int64Array&>(*col->chunk(c));
        for (int64_t j = 0; j < arr.length(); ++j) ids.insert(arr.Value(j));
      }
      EXPECT_EQ(ids.size(), expected_rows);
    }
  }
}

TEST(HloOpMetaParquetExportOptionsTest, Defaults) {
  constexpr uint64_t k64MiB = 64ULL << 20;

  const ParquetExportOptions defaults = HloOpMetaParquetExportOptions();
  EXPECT_EQ(defaults.batch_size, 1024u);
  EXPECT_EQ(defaults.max_row_group_rows, 262144u);
  EXPECT_EQ(defaults.max_batch_bytes, k64MiB);
  EXPECT_EQ(defaults.dictionary_page_size_limit, k64MiB);
  EXPECT_TRUE(defaults.disable_statistics);
  EXPECT_EQ(defaults.max_record_count, std::nullopt);
  EXPECT_EQ(defaults.compression_type, std::nullopt);
  EXPECT_EQ(defaults.compression_level, std::nullopt);
}

TEST(HloOpMetaParquetExportOptionsTest, BatchSizeAndRowGroupMapping) {
  struct Case {
    std::optional<uint32_t> in_batch;
    std::optional<uint32_t> in_rg;
    std::optional<uint32_t> out_batch;
    std::optional<uint32_t> out_rg;
  };
  const std::vector<Case> cases = {
      {std::nullopt, std::nullopt, 1024u, 262144u},
      {0u, std::nullopt, 0u, std::nullopt},
      {1u, std::nullopt, 1u, 1u},
      {128u, std::nullopt, 128u, 128u},
      {1024u, std::nullopt, 1024u, 1024u},
      {2000u, std::nullopt, 1024u, 2000u},
      {65536u, std::nullopt, 1024u, 65536u},
      {std::nullopt, 0u, std::nullopt, 0u},
      {std::nullopt, 50u, 50u, 50u},
      {std::nullopt, 5000u, 1024u, 5000u},
      {256u, 8192u, 256u, 8192u},
      {4096u, 512u, 4096u, 512u},
  };
  auto format_opt = [](std::optional<uint32_t> value) {
    return value.has_value() ? absl::StrCat(*value) : std::string("nullopt");
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(absl::StrCat("in_batch=", format_opt(c.in_batch),
                              ", in_rg=", format_opt(c.in_rg)));
    ParquetExportOptions base;
    base.batch_size = c.in_batch;
    base.max_row_group_rows = c.in_rg;
    const ParquetExportOptions got = HloOpMetaParquetExportOptions(base);
    EXPECT_EQ(got.batch_size, c.out_batch);
    EXPECT_EQ(got.max_row_group_rows, c.out_rg);
  }
}

TEST(HloOpMetaParquetExportOptionsTest, PreservesOverrides) {
  ParquetExportOptions custom;
  custom.max_record_count = 42;
  custom.compression_type = arrow::Compression::ZSTD;
  custom.compression_level = 3;
  custom.max_batch_bytes = 16ULL << 20;
  custom.dictionary_page_size_limit = 32ULL << 20;
  custom.disable_statistics = false;
  const ParquetExportOptions got = HloOpMetaParquetExportOptions(custom);
  EXPECT_EQ(got.max_record_count, 42u);
  EXPECT_EQ(got.compression_type, arrow::Compression::ZSTD);
  EXPECT_EQ(got.compression_level, 3);
  EXPECT_EQ(got.max_batch_bytes, 16ULL << 20);
  EXPECT_EQ(got.dictionary_page_size_limit, 32ULL << 20);
  EXPECT_TRUE(got.disable_statistics);
}

TEST(HloOpMetaParquetExportOptionsTest, RejectsZeroValues) {
  // Zero batch_size or zero max_row_group_rows stays invalid and is rejected.
  Schema schema;
  const TypedFieldIndex<std::string> str_field =
      schema.RegisterFieldName<std::string>("s");
  const std::vector<ColumnSpec> columns = {ColumnSpec(str_field, "s")};
  const std::string path =
      absl::StrCat(testing::TempDir(), "/hlo_preset_invalid.parquet");
  ParquetExportOptions zero_batch;
  zero_batch.batch_size = 0;
  EXPECT_THAT(ParquetRecordConsumer::Build(
                  columns, path, HloOpMetaParquetExportOptions(zero_batch)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ParquetExportOptions zero_rg;
  zero_rg.max_row_group_rows = 0;
  EXPECT_THAT(ParquetRecordConsumer::Build(
                  columns, path, HloOpMetaParquetExportOptions(zero_rg)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(tsl::Env::Default()->FileExists(path),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(HloOpMetaParquetExportOptionsTest,
     BuildRoundTripDefaultAndReenabledStats) {
  Schema schema;
  const TypedFieldIndex<std::string> str_field =
      schema.RegisterFieldName<std::string>("s");
  const std::vector<ColumnSpec> columns = {ColumnSpec(str_field, "s")};

  // Unmodified preset merges 1,025 rows across the 1,024-row batch boundary
  // into a single row group with statistics disabled.
  {
    constexpr int kRows = 1025;
    const std::string path =
        absl::StrCat(testing::TempDir(), "/hlo_preset_default.parquet");
    ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                         ParquetRecordConsumer::Build(
                             columns, path, HloOpMetaParquetExportOptions()));
    std::vector<std::optional<std::string>> expected;
    expected.reserve(kRows);
    for (int i = 0; i < kRows; ++i) {
      std::string value = absl::StrCat("op_", i);
      expected.push_back(value);
      Record r;
      r[str_field] = std::move(value);
      EXPECT_THAT(consumer.Consume(r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    ASSERT_OK(consumer.Finalize(ParseStatus::kComplete));
    EXPECT_THAT(ReadRowGroupSizes(path), ElementsAre(kRows));

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<parquet::arrow::FileReader> reader,
                         OpenParquetReader(path));
    EXPECT_FALSE(reader->parquet_reader()
                     ->metadata()
                     ->RowGroup(0)
                     ->ColumnChunk(0)
                     ->is_stats_set());
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<arrow::Table> table,
                         ReadParquetFile(path));
    EXPECT_EQ(ReadOptionalStringColumn(*table, 0), expected);
  }

  // Clearing `disable_statistics` on the returned options writes statistics.
  {
    const std::string path =
        absl::StrCat(testing::TempDir(), "/hlo_preset_stats.parquet");
    ParquetExportOptions opts = HloOpMetaParquetExportOptions();
    opts.disable_statistics = false;
    ASSERT_OK_AND_ASSIGN(ParquetRecordConsumer consumer,
                         ParquetRecordConsumer::Build(columns, path, opts));
    for (absl::string_view value : {"a", "b"}) {
      Record r;
      r[str_field] = std::string(value);
      EXPECT_THAT(consumer.Consume(r),
                  IsOkAndHolds(Eq(StepControl::kContinue)));
    }
    ASSERT_OK(consumer.Finalize(ParseStatus::kComplete));

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<parquet::arrow::FileReader> reader,
                         OpenParquetReader(path));
    EXPECT_TRUE(reader->parquet_reader()
                    ->metadata()
                    ->RowGroup(0)
                    ->ColumnChunk(0)
                    ->is_stats_set());
  }
}

}  // namespace
}  // namespace xprof::events_db
