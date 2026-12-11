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

#include "xprof/convert/events_db/python/pywrap_events_db_c_api.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <ios>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "arrow/util/compression.h"  // from @arrow
#include "arrow/util/type_fwd.h"  // from @arrow
#include "xla/tsl/platform/env.h"
#include "tsl/platform/path.h"
#include "tsl/platform/protobuf.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/parquet_record_consumer.h"

namespace {

using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::NotNull;
using ::testing::StartsWith;
using ::xprof::events_db::ParquetExportOptions;

std::string CreateTempParquetPath(std::string_view filename) {
  return tsl::io::JoinPath(testing::TempDir(), filename);
}

void CreateTestXSpaceFile(std::string_view path) {
  constexpr std::string_view kXSpaceText = R"pb(
    planes {
      name: "/host:CPU"
      lines {
        id: 1
        name: "Thread1"
        events { metadata_id: 1 offset_ps: 1000000 duration_ps: 5000000 }
        events { metadata_id: 2 offset_ps: 3000000 duration_ps: 0 }
      }
      event_metadata {
        key: 1
        value { name: "test_step" }
      }
    }
  )pb";
  tensorflow::profiler::XSpace xspace;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(kXSpaceText, &xspace));
  std::ofstream ofs(std::string(path), std::ios::binary);
  ASSERT_TRUE(xspace.SerializeToOstream(&ofs));
}

void CreateEmptyXSpaceFile(std::string_view path) {
  tensorflow::profiler::XSpace xspace;
  std::ofstream ofs(std::string(path), std::ios::binary);
  ASSERT_TRUE(xspace.SerializeToOstream(&ofs));
}

// ---------------------------------------------------------------------------
// Parametric Tests for Conversion Options
// ---------------------------------------------------------------------------

class XSpaceToParquetOptionsTest
    : public testing::TestWithParam<ParquetExportOptions> {};

TEST_P(XSpaceToParquetOptionsTest, ConvertsSuccessfullyWithParametricOptions) {
  const ParquetExportOptions& options = GetParam();
  std::string sanitized_test_name =
      testing::UnitTest::GetInstance()->current_test_info()->name();
  absl::c_replace(sanitized_test_name, '/', '_');
  const std::string input_path = CreateTempParquetPath(
      absl::StrCat("input_", sanitized_test_name, ".xplane.pb"));
  CreateTestXSpaceFile(input_path);
  const std::string output_path = CreateTempParquetPath(
      absl::StrCat("output_", sanitized_test_name, ".parquet"));

  const std::string codec_name =
      options.compression_type.has_value()
          ? arrow::util::Codec::GetCodecAsString(*options.compression_type)
          : "";

  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquet(
      input_path.c_str(), output_path.c_str(), options.batch_size.value_or(0),
      options.compression_type.has_value() ? codec_name.c_str() : nullptr,
      options.compression_level.value_or(-1),
      options.max_record_count.value_or(0), &error);

  EXPECT_TRUE(success);
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);

  // Verify that the parquet output file exists and has valid magic bytes.
  std::ifstream file(output_path, std::ios::binary);
  ASSERT_TRUE(file.is_open());
  const std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
  EXPECT_THAT(content, StartsWith("PAR1"));
  EXPECT_THAT(content, EndsWith("PAR1"));
  EXPECT_THAT(content, HasSubstr("test_step"));
}

std::string ParquetExportOptionsTestName(
    const testing::TestParamInfo<ParquetExportOptions>& info) {
  std::string name;
  if (info.param.compression_type.has_value()) {
    name += arrow::util::Codec::GetCodecAsString(*info.param.compression_type);
  } else {
    name += "DefaultCodec";
  }
  if (info.param.batch_size.has_value()) {
    absl::StrAppend(&name, "_Batch", *info.param.batch_size);
  } else {
    absl::StrAppend(&name, "_DefaultBatch");
  }
  if (info.param.compression_level.has_value()) {
    absl::StrAppend(&name, "_Level", *info.param.compression_level);
  } else {
    absl::StrAppend(&name, "_DefaultLevel");
  }
  if (info.param.max_record_count.has_value()) {
    absl::StrAppend(&name, "_MaxRecords", *info.param.max_record_count);
  } else {
    absl::StrAppend(&name, "_AllRecords");
  }
  return name;
}

INSTANTIATE_TEST_SUITE_P(
    AllOptionCombinations, XSpaceToParquetOptionsTest,
    testing::Values(
        // Default options (nullopt for max_records, compression_type, level,
        // and batch_size)
        ParquetExportOptions{
            /*max_record_count=*/std::nullopt,
            /*batch_size=*/std::nullopt,
            /*compression_type=*/std::nullopt,
            /*compression_level=*/std::nullopt,
        },
        // Standard default batch size (65536) with nullopt compression
        ParquetExportOptions{
            /*max_record_count=*/std::nullopt,
            /*batch_size=*/std::optional<uint32_t>(65536),
            /*compression_type=*/std::nullopt,
            /*compression_level=*/std::nullopt,
        },
        // Explicit SNAPPY compression with custom batch size
        ParquetExportOptions{
            /*max_record_count=*/std::nullopt,
            /*batch_size=*/std::optional<uint32_t>(512),
            /*compression_type=*/arrow::Compression::SNAPPY,
            /*compression_level=*/std::nullopt,
        },
        // Explicit ZSTD compression with default compression level
        ParquetExportOptions{
            /*max_record_count=*/std::nullopt,
            /*batch_size=*/std::optional<uint32_t>(1024),
            /*compression_type=*/arrow::Compression::ZSTD,
            /*compression_level=*/std::nullopt,
        },
        // Explicit ZSTD compression with explicit level and max record count
        // limit
        ParquetExportOptions{
            /*max_record_count=*/10,
            /*batch_size=*/std::optional<uint32_t>(512),
            /*compression_type=*/arrow::Compression::ZSTD,
            /*compression_level=*/3,
        },
        // Max record count early stopping test
        ParquetExportOptions{
            /*max_record_count=*/1,
            /*batch_size=*/std::optional<uint32_t>(65536),
            /*compression_type=*/arrow::Compression::SNAPPY,
            /*compression_level=*/std::nullopt,
        }),
    ParquetExportOptionsTestName);

TEST(XSpaceToParquetTest, EmptyCompressionStringTreatedAsDefault) {
  const std::string input_path =
      CreateTempParquetPath("input_empty_compression_string.xplane.pb");
  CreateTestXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("output_empty_compression_string.parquet");

  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquet(
      input_path.c_str(), output_path.c_str(), /*batch_size=*/0,
      /*compression_type=*/"", /*compression_level=*/-1,
      /*max_record_count=*/0, &error);

  EXPECT_TRUE(success);
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);

  std::ifstream file(output_path, std::ios::binary);
  ASSERT_TRUE(file.is_open());
  const std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
  EXPECT_THAT(content, StartsWith("PAR1"));
  EXPECT_THAT(content, EndsWith("PAR1"));
  EXPECT_THAT(content, HasSubstr("test_step"));
}

// ---------------------------------------------------------------------------
// Parametric Tests for Invalid Input / Output Paths
// ---------------------------------------------------------------------------

struct InvalidPathParams {
  const char* input_path;
  std::optional<std::string> output_path;
  std::string expected_substring;
  std::string test_name;
};

class XSpaceToParquetInvalidPathTest
    : public testing::TestWithParam<InvalidPathParams> {};

TEST_P(XSpaceToParquetInvalidPathTest, ReturnsExpectedError) {
  const InvalidPathParams& params = GetParam();

  std::string temp_output_path;
  const char* output_path = nullptr;
  if (params.output_path.has_value()) {
    if (params.output_path->empty()) {
      output_path = "";
    } else {
      temp_output_path = CreateTempParquetPath(*params.output_path);
      output_path = temp_output_path.c_str();
    }
  }

  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquet(
      params.input_path, output_path,
      /*batch_size=*/0, /*compression_type=*/nullptr,
      /*compression_level=*/-1, /*max_record_count=*/0, &error);

  EXPECT_FALSE(success);
  ASSERT_THAT(error, NotNull());
  EXPECT_THAT(error, HasSubstr(params.expected_substring));
  XProfEventsDbFreeString(error);
}

INSTANTIATE_TEST_SUITE_P(
    PathErrors, XSpaceToParquetInvalidPathTest,
    testing::Values(
        InvalidPathParams{
            /*input_path=*/nullptr,
            /*output_path=*/"null_input.parquet",
            /*expected_substring=*/"input_path must not be null or empty",
            /*test_name=*/"NullInputPath",
        },
        InvalidPathParams{
            /*input_path=*/"",
            /*output_path=*/"empty_input.parquet",
            /*expected_substring=*/"input_path must not be null or empty",
            /*test_name=*/"EmptyInputPath",
        },
        InvalidPathParams{
            /*input_path=*/"/valid/input.pb",
            /*output_path=*/std::nullopt,
            /*expected_substring=*/"output_path must not be null or empty",
            /*test_name=*/"NullOutputPath",
        },
        InvalidPathParams{
            /*input_path=*/"/valid/input.pb",
            /*output_path=*/"",
            /*expected_substring=*/"output_path must not be null or empty",
            /*test_name=*/"EmptyOutputPath",
        },
        InvalidPathParams{
            /*input_path=*/"/path/does/not/exist/missing.xplane.pb",
            /*output_path=*/"non_existent_input.parquet",
            /*expected_substring=*/"missing.xplane.pb",
            /*test_name=*/"NonExistentInputFile",
        }),
    [](const testing::TestParamInfo<InvalidPathParams>& info) {
      return info.param.test_name;
    });

// ---------------------------------------------------------------------------
// Tests for Invalid Codec & Memory Deallocation
// ---------------------------------------------------------------------------

TEST(XSpaceToParquetTest, InvalidCompressionTypeReturnsError) {
  const std::string input_path =
      CreateTempParquetPath("input_invalid_compression.xplane.pb");
  CreateTestXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("invalid_codec.parquet");

  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquet(
      input_path.c_str(), output_path.c_str(), /*batch_size=*/0,
      /*compression_type=*/"UNSUPPORTED_CODEC_XYZ",
      /*compression_level=*/-1, /*max_record_count=*/0, &error);

  EXPECT_FALSE(success);
  ASSERT_THAT(error, NotNull());
  EXPECT_THAT(error, HasSubstr("Invalid compression type"));
  XProfEventsDbFreeString(error);
}

TEST(XSpaceToParquetTest, CompressionLevelWithoutTypeReturnsError) {
  const std::string input_path =
      CreateTempParquetPath("input_compression_level.xplane.pb");
  CreateTestXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("compression_level_no_type.parquet");

  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquet(
      input_path.c_str(), output_path.c_str(), /*batch_size=*/0,
      /*compression_type=*/nullptr,
      /*compression_level=*/3, /*max_record_count=*/0, &error);

  EXPECT_FALSE(success);
  ASSERT_THAT(error, NotNull());
  EXPECT_THAT(
      error,
      HasSubstr("compression_level requires compression_type to be set"));
  XProfEventsDbFreeString(error);
}

TEST(XSpaceToParquetTest, NullOutErrorMessageSafelyIgnoredOnSuccess) {
  const std::string input_path =
      CreateTempParquetPath("input_null_out_error.xplane.pb");
  CreateTestXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("output_null_out_error.parquet");

  const bool success = XProfEventsDbXSpaceToParquet(
      input_path.c_str(), output_path.c_str(), /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, /*out_error_message=*/nullptr);

  EXPECT_TRUE(success);
}

TEST(XSpaceToParquetTest, NullOutErrorMessageSafelyIgnoredOnFailure) {
  const std::string output_path =
      CreateTempParquetPath("output_null_out_error_fail.parquet");

  const bool success = XProfEventsDbXSpaceToParquet(
      /*input_path=*/nullptr, output_path.c_str(), /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, /*out_error_message=*/nullptr);

  EXPECT_FALSE(success);
}

TEST(XSpaceToParquetTest, FreeStringHandlesNullSafely) {
  // FreeString(nullptr) should be a safe no-op like free(nullptr).
  XProfEventsDbFreeString(nullptr);
}

TEST(XSpaceToParquetTest, MaxRecordCountTruncatesOutput) {
  const std::string input_path =
      CreateTempParquetPath("truncate_input.xplane.pb");
  CreateTestXSpaceFile(input_path);

  const std::string output_path_1 =
      CreateTempParquetPath("output_max_record_count_1.parquet");
  char* error_1 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquet(
      input_path.c_str(), output_path_1.c_str(), /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/1, &error_1));
  EXPECT_EQ(error_1, nullptr);
  XProfEventsDbFreeString(error_1);

  const std::string output_path_all =
      CreateTempParquetPath("output_max_record_count_all.parquet");
  char* error_all = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquet(
      input_path.c_str(), output_path_all.c_str(), /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error_all));
  EXPECT_EQ(error_all, nullptr);
  XProfEventsDbFreeString(error_all);

  std::ifstream file_1(output_path_1, std::ios::binary);
  ASSERT_TRUE(file_1.is_open());
  const std::string content_1((std::istreambuf_iterator<char>(file_1)),
                              std::istreambuf_iterator<char>());

  std::ifstream file_all(output_path_all, std::ios::binary);
  ASSERT_TRUE(file_all.is_open());
  const std::string content_all((std::istreambuf_iterator<char>(file_all)),
                                std::istreambuf_iterator<char>());

  EXPECT_THAT(content_1, StartsWith("PAR1"));
  EXPECT_THAT(content_1, EndsWith("PAR1"));
  EXPECT_THAT(content_1, HasSubstr("test_step"));

  EXPECT_THAT(content_all, StartsWith("PAR1"));
  EXPECT_THAT(content_all, EndsWith("PAR1"));
  EXPECT_THAT(content_all, HasSubstr("test_step"));

  EXPECT_LT(content_1.size(), content_all.size());
}

TEST(XSpaceToParquetTest, ZeroMaxRecordCountExportsAllRecords) {
  const std::string input_path =
      CreateTempParquetPath("all_records_input.xplane.pb");
  CreateTestXSpaceFile(input_path);

  const std::string output_path =
      CreateTempParquetPath("output_max_record_count_0.parquet");
  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquet(
      input_path.c_str(), output_path.c_str(), /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error);

  EXPECT_TRUE(success);
  EXPECT_EQ(error, nullptr) << "error: " << (error ? error : "");
  XProfEventsDbFreeString(error);

  std::ifstream file(output_path, std::ios::binary);
  ASSERT_TRUE(file.is_open());
  const std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
  EXPECT_THAT(content, StartsWith("PAR1"));
  EXPECT_THAT(content, EndsWith("PAR1"));
  EXPECT_THAT(content, HasSubstr("test_step"));
}

// ---------------------------------------------------------------------------
// Tests for XProfEventsDbXSpaceToParquetTables
// ---------------------------------------------------------------------------

TEST(XSpaceToParquetTablesTest, ExportsEventsTableAndReturnsRecordCount) {
  const std::string input_path =
      CreateTempParquetPath("tables_events_input.xplane.pb");
  CreateTestXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("tables_events_output.parquet");

  XProfEventsDbTableExport table{/*table_name=*/"events",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/999};
  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error);

  EXPECT_TRUE(success);
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);
  EXPECT_EQ(table.record_count, 2);

  std::ifstream file(output_path, std::ios::binary);
  ASSERT_TRUE(file.is_open());
  const std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
  EXPECT_THAT(content, StartsWith("PAR1"));
  EXPECT_THAT(content, EndsWith("PAR1"));
  EXPECT_THAT(content, HasSubstr("test_step"));
}

TEST(XSpaceToParquetTablesTest, MaxRecordCountCapsReturnedRecordCount) {
  const std::string input_path =
      CreateTempParquetPath("tables_max_records_input.xplane.pb");
  CreateTestXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("tables_max_records_output.parquet");

  XProfEventsDbTableExport table{/*table_name=*/"events",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/0};
  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/"ZSTD", /*compression_level=*/3,
      /*max_record_count=*/1, &error);

  EXPECT_TRUE(success);
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);
  EXPECT_EQ(table.record_count, 1);

  std::ifstream file(output_path, std::ios::binary);
  ASSERT_TRUE(file.is_open());
  const std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
  EXPECT_THAT(content, StartsWith("PAR1"));
  EXPECT_THAT(content, EndsWith("PAR1"));
}

TEST(XSpaceToParquetTablesTest, EmptyProfileWithSkipIfEmptyDeletesOutput) {
  const std::string input_path =
      CreateTempParquetPath("tables_empty_skip_input.xplane.pb");
  CreateEmptyXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("tables_empty_skip_output.parquet");
  // A pre-existing file at `output_path` is overwritten and then deleted.
  {
    std::ofstream ofs(output_path, std::ios::binary);
    ofs << "sentinel";
  }
  ASSERT_TRUE(tsl::Env::Default()->FileExists(output_path).ok());

  XProfEventsDbTableExport table{/*table_name=*/"events",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/true,
                                 /*record_count=*/42};
  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error);

  EXPECT_TRUE(success);
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);
  EXPECT_EQ(table.record_count, 0);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(output_path)));
}

TEST(XSpaceToParquetTablesTest,
     EmptyProfileWithoutSkipIfEmptyWritesEmptyParquet) {
  const std::string input_path =
      CreateTempParquetPath("tables_empty_keep_input.xplane.pb");
  CreateEmptyXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("tables_empty_keep_output.parquet");

  XProfEventsDbTableExport table{/*table_name=*/"events",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/42};
  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error);

  EXPECT_TRUE(success);
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);
  EXPECT_EQ(table.record_count, 0);

  std::ifstream file(output_path, std::ios::binary);
  ASSERT_TRUE(file.is_open());
  const std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
  EXPECT_THAT(content, StartsWith("PAR1"));
  EXPECT_THAT(content, EndsWith("PAR1"));
}

TEST(XSpaceToParquetTablesTest, NonEmptyProfileWithSkipIfEmptyPreservesOutput) {
  const std::string input_path =
      CreateTempParquetPath("tables_nonempty_skip_input.xplane.pb");
  CreateTestXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("tables_nonempty_skip_output.parquet");

  XProfEventsDbTableExport table{/*table_name=*/"events",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/true,
                                 /*record_count=*/0};
  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error);

  EXPECT_TRUE(success);
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);
  EXPECT_EQ(table.record_count, 2);

  std::ifstream file(output_path, std::ios::binary);
  ASSERT_TRUE(file.is_open());
  const std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
  EXPECT_THAT(content, StartsWith("PAR1"));
  EXPECT_THAT(content, EndsWith("PAR1"));
}

TEST(XSpaceToParquetTablesTest, RejectsNullOrEmptyInputPath) {
  const std::string output_path =
      CreateTempParquetPath("tables_bad_input.parquet");
  for (const char* bad_input : {static_cast<const char*>(nullptr), ""}) {
    XProfEventsDbTableExport table{/*table_name=*/"events",
                                   /*output_path=*/output_path.c_str(),
                                   /*skip_if_empty=*/false,
                                   /*record_count=*/7};
    char* error = nullptr;
    EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
        bad_input, &table, /*num_tables=*/1, /*batch_size=*/0,
        /*compression_type=*/nullptr, /*compression_level=*/-1,
        /*max_record_count=*/0, &error));
    ASSERT_THAT(error, NotNull());
    EXPECT_THAT(error, HasSubstr("input_path must not be null or empty"));
    EXPECT_EQ(table.record_count, 0);
    XProfEventsDbFreeString(error);
  }
}

TEST(XSpaceToParquetTablesTest, RejectsNullTablesOrZeroCount) {
  const std::string input_path =
      CreateTempParquetPath("tables_null_or_zero.xplane.pb");
  CreateTestXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("tables_zero_count.parquet");
  XProfEventsDbTableExport table{/*table_name=*/"events",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/0};

  char* error_null = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), /*tables=*/nullptr, /*num_tables=*/1,
      /*batch_size=*/0, /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error_null));
  ASSERT_THAT(error_null, NotNull());
  EXPECT_THAT(error_null, HasSubstr("tables must not be null"));
  XProfEventsDbFreeString(error_null);

  char* error_zero = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/0, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error_zero));
  ASSERT_THAT(error_zero, NotNull());
  EXPECT_THAT(error_zero, HasSubstr("num_tables must be at least 1"));
  XProfEventsDbFreeString(error_zero);
}

TEST(XSpaceToParquetTablesTest, RejectsInvalidTableEntryFieldsBeforeIo) {
  const std::string missing_input =
      "/path/does/not/exist/should_not_be_read.xplane.pb";
  const std::string output_path =
      CreateTempParquetPath("tables_invalid_entry.parquet");

  struct Case {
    const char* table_name;
    const char* out_path;
    const char* expected_error;
  };
  const std::array<Case, 5> cases = {{
      {nullptr, output_path.c_str(), "table_name must not be null or empty"},
      {"", output_path.c_str(), "table_name must not be null or empty"},
      {"events", nullptr, "output_path must not be null or empty"},
      {"events", "", "output_path must not be null or empty"},
      {"unknown_table", output_path.c_str(),
       "Unknown table_name: 'unknown_table'"},
  }};

  for (const Case& c : cases) {
    XProfEventsDbTableExport table{/*table_name=*/c.table_name,
                                   /*output_path=*/c.out_path,
                                   /*skip_if_empty=*/false,
                                   /*record_count=*/11};
    char* error = nullptr;
    EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
        missing_input.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
        /*compression_type=*/nullptr, /*compression_level=*/-1,
        /*max_record_count=*/0, &error));
    ASSERT_THAT(error, NotNull());
    EXPECT_THAT(error, HasSubstr(c.expected_error));
    EXPECT_EQ(table.record_count, 0);
    XProfEventsDbFreeString(error);
  }
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(output_path)));
}

TEST(XSpaceToParquetTablesTest, RejectsDuplicateTableNameBeforeIo) {
  const std::string out_a = CreateTempParquetPath("tables_dup_name_a.parquet");
  const std::string out_b = CreateTempParquetPath("tables_dup_name_b.parquet");
  std::array<XProfEventsDbTableExport, 2> tables = {{
      {/*table_name=*/"events", /*output_path=*/out_a.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/5},
      {/*table_name=*/"events", /*output_path=*/out_b.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/6},
  }};

  char* error = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      "/path/does/not/exist/should_not_be_read.xplane.pb", tables.data(),
      static_cast<uint32_t>(tables.size()), /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error));
  ASSERT_THAT(error, NotNull());
  EXPECT_THAT(error, HasSubstr("Duplicate table_name: 'events'"));
  EXPECT_EQ(tables[0].record_count, 0);
  EXPECT_EQ(tables[1].record_count, 0);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(out_a)));
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(out_b)));
  XProfEventsDbFreeString(error);
}

TEST(XSpaceToParquetTablesTest, RejectsDuplicateOutputPathBeforeIo) {
  const std::string shared_out =
      CreateTempParquetPath("tables_dup_output_path.parquet");
  std::array<XProfEventsDbTableExport, 2> tables = {{
      {/*table_name=*/"events", /*output_path=*/shared_out.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/5},
      {/*table_name=*/"events", /*output_path=*/shared_out.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/6},
  }};

  char* error = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      "/path/does/not/exist/should_not_be_read.xplane.pb", tables.data(),
      static_cast<uint32_t>(tables.size()), /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error));
  ASSERT_THAT(error, NotNull());
  EXPECT_THAT(error, HasSubstr("Duplicate output_path"));
  EXPECT_EQ(tables[0].record_count, 0);
  EXPECT_EQ(tables[1].record_count, 0);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(shared_out)));
  XProfEventsDbFreeString(error);
}

TEST(XSpaceToParquetTablesTest, ValidatesOptionsBeforeReadingInput) {
  const std::string output_path =
      CreateTempParquetPath("tables_bad_options_output.parquet");
  XProfEventsDbTableExport table{/*table_name=*/"events",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/0};

  char* codec_error = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      "/path/does/not/exist/missing.xplane.pb", &table, /*num_tables=*/1,
      /*batch_size=*/0, /*compression_type=*/"UNSUPPORTED_CODEC_XYZ",
      /*compression_level=*/-1, /*max_record_count=*/0, &codec_error));
  ASSERT_THAT(codec_error, NotNull());
  EXPECT_THAT(codec_error, HasSubstr("Invalid compression type"));
  XProfEventsDbFreeString(codec_error);

  char* level_error = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      "/path/does/not/exist/missing.xplane.pb", &table, /*num_tables=*/1,
      /*batch_size=*/0, /*compression_type=*/nullptr,
      /*compression_level=*/3, /*max_record_count=*/0, &level_error));
  ASSERT_THAT(level_error, NotNull());
  EXPECT_THAT(
      level_error,
      HasSubstr("compression_level requires compression_type to be set"));
  XProfEventsDbFreeString(level_error);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(output_path)));
}

TEST(XSpaceToParquetTablesTest,
     MissingInputFileReturnsErrorWithoutCreatingOut) {
  const std::string output_path =
      CreateTempParquetPath("tables_missing_input_output.parquet");
  XProfEventsDbTableExport table{/*table_name=*/"events",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/3};

  char* error = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      "/path/does/not/exist/missing.xplane.pb", &table, /*num_tables=*/1,
      /*batch_size=*/0, /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error));
  ASSERT_THAT(error, NotNull());
  EXPECT_THAT(error, HasSubstr("missing.xplane.pb"));
  EXPECT_EQ(table.record_count, 0);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(output_path)));
  XProfEventsDbFreeString(error);
}

TEST(XSpaceToParquetTablesTest, NullOutErrorMessageSafelyIgnored) {
  const std::string input_path =
      CreateTempParquetPath("tables_null_err_input.xplane.pb");
  CreateTestXSpaceFile(input_path);
  const std::string output_path =
      CreateTempParquetPath("tables_null_err_output.parquet");
  XProfEventsDbTableExport table{/*table_name=*/"events",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/0};

  EXPECT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, /*out_error_message=*/nullptr));
  EXPECT_EQ(table.record_count, 2);

  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      /*input_path=*/nullptr, &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, /*out_error_message=*/nullptr));
}

// Writes an `XSpace` whose host plane has a thread line and a `_counters_`
// line. The `cpu:Utilization` counter is deliberately named like a TF op
// (`<name>:<OpType>`): the event grouping that the `events` export runs in
// place appends an `is_eager` stat to such events, so exporting
// `perf_counters` after `events` would emit an extra counter record.
void CreateXSpaceFileWithCounters(std::string_view path) {
  constexpr std::string_view kXSpaceText = R"pb(
    planes {
      name: "/host:CPU"
      lines {
        id: 1
        name: "Thread1"
        events { metadata_id: 1 offset_ps: 1000000 duration_ps: 5000000 }
      }
      lines {
        id: 2
        name: "_counters_"
        events {
          metadata_id: 2
          offset_ps: 2000000
          duration_ps: 1000000
          stats { metadata_id: 1 double_value: 42.5 }
        }
        events {
          metadata_id: 3
          offset_ps: 3000000
          duration_ps: 0
          stats { metadata_id: 2 uint64_value: 1000 }
        }
      }
      event_metadata {
        key: 1
        value { id: 1 name: "host_step" }
      }
      event_metadata {
        key: 2
        value { id: 2 name: "cpu:Utilization" }
      }
      event_metadata {
        key: 3
        value { id: 3 name: "cpu_cycles" }
      }
      stat_metadata {
        key: 1
        value { id: 1 name: "pct" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "count" }
      }
    }
  )pb";
  tensorflow::profiler::XSpace xspace;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(kXSpaceText, &xspace));
  std::ofstream ofs(std::string(path), std::ios::binary);
  ASSERT_TRUE(xspace.SerializeToOstream(&ofs));
}

void CreateXSpaceFileWithZeroRecordCounterLine(std::string_view path) {
  constexpr std::string_view kXSpaceText = R"pb(
    planes {
      name: "/device:TPU:0"
      lines {
        id: 1
        name: "_counters_"
        events {
          metadata_id: 1
          offset_ps: 1000000
          stats { metadata_id: 1 double_value: 1.0 }
        }
        events { metadata_id: 2 offset_ps: 2000000 }
      }
      event_metadata {
        key: 1
        value { id: 1 name: "" }
      }
      event_metadata {
        key: 2
        value { id: 2 name: "statless_counter" }
      }
      stat_metadata {
        key: 1
        value { id: 1 name: "unit" }
      }
    }
  )pb";
  tensorflow::profiler::XSpace xspace;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(kXSpaceText, &xspace));
  std::ofstream ofs(std::string(path), std::ios::binary);
  ASSERT_TRUE(xspace.SerializeToOstream(&ofs));
}

std::string ReadBinaryFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  EXPECT_TRUE(file.is_open()) << "Failed to open: " << path;
  return std::string((std::istreambuf_iterator<char>(file)),
                     std::istreambuf_iterator<char>());
}

TEST(XSpaceToParquetTablesTest,
     ExportsPerfCountersAndCombinedCallEqualsSoloExports) {
  const std::string input_path =
      CreateTempParquetPath("tables_with_counters.xplane.pb");
  CreateXSpaceFileWithCounters(input_path);

  const std::string events_solo_path =
      CreateTempParquetPath("tables_events_solo.parquet");
  XProfEventsDbTableExport events_solo{/*table_name=*/"events",
                                       /*output_path=*/events_solo_path.c_str(),
                                       /*skip_if_empty=*/false,
                                       /*record_count=*/0};
  char* err1 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &events_solo, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/"UNCOMPRESSED", /*compression_level=*/-1,
      /*max_record_count=*/0, &err1));
  EXPECT_EQ(err1, nullptr);
  XProfEventsDbFreeString(err1);

  const std::string counters_solo_path =
      CreateTempParquetPath("tables_counters_solo.parquet");
  XProfEventsDbTableExport counters_solo{
      /*table_name=*/"perf_counters",
      /*output_path=*/counters_solo_path.c_str(),
      /*skip_if_empty=*/true,
      /*record_count=*/0};
  char* err2 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &counters_solo, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/"UNCOMPRESSED", /*compression_level=*/-1,
      /*max_record_count=*/0, &err2));
  EXPECT_EQ(err2, nullptr);
  XProfEventsDbFreeString(err2);
  EXPECT_EQ(counters_solo.record_count, 2);

  // Request `events` first and `perf_counters` second; verify internal ordering
  // still produces identical outputs and preserves input-order record_counts.
  const std::string events_combined_path =
      CreateTempParquetPath("tables_events_combined.parquet");
  const std::string counters_combined_path =
      CreateTempParquetPath("tables_counters_combined.parquet");
  std::array<XProfEventsDbTableExport, 2> combined = {{
      {/*table_name=*/"events", /*output_path=*/events_combined_path.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/0},
      {/*table_name=*/"perf_counters",
       /*output_path=*/counters_combined_path.c_str(),
       /*skip_if_empty=*/true, /*record_count=*/0},
  }};
  char* err3 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), combined.data(),
      static_cast<uint32_t>(combined.size()), /*batch_size=*/0,
      /*compression_type=*/"UNCOMPRESSED", /*compression_level=*/-1,
      /*max_record_count=*/0, &err3));
  EXPECT_EQ(err3, nullptr);
  XProfEventsDbFreeString(err3);

  EXPECT_EQ(combined[0].record_count, events_solo.record_count);
  EXPECT_EQ(combined[1].record_count, counters_solo.record_count);

  const std::string events_solo_bytes = ReadBinaryFile(events_solo_path);
  const std::string events_combined_bytes =
      ReadBinaryFile(events_combined_path);
  const std::string counters_solo_bytes = ReadBinaryFile(counters_solo_path);
  const std::string counters_combined_bytes =
      ReadBinaryFile(counters_combined_path);

  // The `events` export mutated the TF-op-shaped counter event, so the equality
  // checks below fail unless `perf_counters` is exported first.
  EXPECT_THAT(events_solo_bytes, HasSubstr("is_eager"));
  EXPECT_EQ(events_combined_bytes, events_solo_bytes);
  EXPECT_EQ(counters_combined_bytes, counters_solo_bytes);
  EXPECT_THAT(counters_combined_bytes, StartsWith("PAR1"));
  EXPECT_THAT(counters_combined_bytes, EndsWith("PAR1"));
  EXPECT_THAT(counters_combined_bytes, HasSubstr("cpu:Utilization"));
  EXPECT_THAT(counters_combined_bytes, HasSubstr("cpu_cycles"));
}

TEST(XSpaceToParquetTablesTest,
     PerfCountersWithoutCountersRespectsSkipIfEmptyContract) {
  const std::string input_path =
      CreateTempParquetPath("tables_no_counters.xplane.pb");
  CreateTestXSpaceFile(input_path);

  // skip_if_empty=true on a new path creates no file.
  const std::string skipped_path =
      CreateTempParquetPath("tables_no_counters_skipped.parquet");
  XProfEventsDbTableExport skipped{/*table_name=*/"perf_counters",
                                   /*output_path=*/skipped_path.c_str(),
                                   /*skip_if_empty=*/true,
                                   /*record_count=*/77};
  char* err1 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &skipped, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err1));
  EXPECT_EQ(err1, nullptr);
  XProfEventsDbFreeString(err1);
  EXPECT_EQ(skipped.record_count, 0);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(skipped_path)));

  // skip_if_empty=true when HasPerfCounterEvents is false leaves a pre-existing
  // file untouched.
  const std::string preexisting_path =
      CreateTempParquetPath("tables_no_counters_preexisting.parquet");
  {
    std::ofstream ofs(preexisting_path, std::ios::binary);
    ofs << "sentinel";
  }
  XProfEventsDbTableExport preexisting{/*table_name=*/"perf_counters",
                                       /*output_path=*/preexisting_path.c_str(),
                                       /*skip_if_empty=*/true,
                                       /*record_count=*/99};
  char* err2 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &preexisting, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err2));
  EXPECT_EQ(err2, nullptr);
  XProfEventsDbFreeString(err2);
  EXPECT_EQ(preexisting.record_count, 0);
  EXPECT_EQ(ReadBinaryFile(preexisting_path), "sentinel");

  // skip_if_empty=false writes a valid empty Parquet file.
  const std::string kept_path =
      CreateTempParquetPath("tables_no_counters_kept.parquet");
  XProfEventsDbTableExport kept{/*table_name=*/"perf_counters",
                                /*output_path=*/kept_path.c_str(),
                                /*skip_if_empty=*/false,
                                /*record_count=*/55};
  char* err3 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &kept, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err3));
  EXPECT_EQ(err3, nullptr);
  XProfEventsDbFreeString(err3);
  EXPECT_EQ(kept.record_count, 0);
  const std::string kept_bytes = ReadBinaryFile(kept_path);
  EXPECT_THAT(kept_bytes, StartsWith("PAR1"));
  EXPECT_THAT(kept_bytes, EndsWith("PAR1"));
}

TEST(XSpaceToParquetTablesTest,
     PerfCountersZeroRecordCounterLineWithSkipIfEmptyDeletesCreatedFile) {
  const std::string input_path =
      CreateTempParquetPath("tables_zero_rec_counter_line.xplane.pb");
  CreateXSpaceFileWithZeroRecordCounterLine(input_path);
  const std::string output_path =
      CreateTempParquetPath("tables_zero_rec_counter_line.parquet");

  XProfEventsDbTableExport table{/*table_name=*/"perf_counters",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/true,
                                 /*record_count=*/13};
  char* error = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error));
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);
  EXPECT_EQ(table.record_count, 0);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(output_path)));
}

TEST(XSpaceToParquetTablesTest,
     RejectsDuplicateOutputPathAcrossDistinctTables) {
  const std::string shared_out =
      CreateTempParquetPath("tables_dup_out_distinct_tables.parquet");
  std::array<XProfEventsDbTableExport, 2> tables = {{
      {/*table_name=*/"events", /*output_path=*/shared_out.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/0},
      {/*table_name=*/"perf_counters", /*output_path=*/shared_out.c_str(),
       /*skip_if_empty=*/true, /*record_count=*/0},
  }};

  char* error = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      "/path/does/not/exist/should_not_be_read.xplane.pb", tables.data(),
      static_cast<uint32_t>(tables.size()), /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error));
  ASSERT_THAT(error, NotNull());
  EXPECT_THAT(error, HasSubstr("Duplicate output_path"));
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(shared_out)));
  XProfEventsDbFreeString(error);
}

}  // namespace
