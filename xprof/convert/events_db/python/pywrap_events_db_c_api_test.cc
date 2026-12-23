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
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "arrow/api.h"  // from @arrow
#include "arrow/io/api.h"  // from @arrow  // IWYU pragma: keep
#include "arrow/util/compression.h"  // from @arrow
#include "arrow/util/type_fwd.h"  // from @arrow
#include "parquet/arrow/reader.h"  // from @arrow
#include "xla/backends/profiler/cpu/metadata_utils.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/hlo.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/platform/path.h"
#include "tsl/platform/protobuf.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/arrow_utils.h"
#include "xprof/convert/events_db/parquet_record_consumer.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "xprof/utils/device_caps_utils.h"

namespace {

using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::NotNull;
using ::testing::Optional;
using ::testing::StartsWith;
using ::testing::UnorderedElementsAre;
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

constexpr uint64_t kSampleHloProgramId = 42;

constexpr absl::string_view kSampleHloModuleText = R"hlo(
HloModule sample_module
ENTRY main {
  lhs = f32[2,2]{1,0} parameter(0)
  rhs = f32[2,2]{1,0} parameter(1)
  sum = f32[2,2]{1,0} add(lhs, rhs), metadata={op_type="AddV2" op_name="layer/add" source_file="model.py" source_line=12 deduplicated_name="sum_dedup"}
  ROOT prod = f32[2,2]{1,0} dot(sum, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}, metadata={op_type="MatMul" op_name="layer/dot" source_file="model.py" source_line=13}
}
)hlo";

constexpr std::array<std::string_view, 25> kExpectedHloOpsColumns = {{
    "module_name",      "module_id",       "op_fingerprint",
    "op_name",          "dedup_op_name",   "op_fulltext",
    "tf_op_name",       "tf_op_type",      "source_line",
    "op_category",      "flops",           "bytes_accessed",
    "hbm_bytes_read",   "hbm_bytes_write", "cmem_bytes_read",
    "cmem_bytes_write", "vmem_bytes_read", "vmem_bytes_write",
    "precision_bits",   "input_shapes",    "output_shapes",
    "backend_config",   "device_flops",    "computational_primitive_bitwidth",
    "input_bitwidths",
}};

constexpr std::array<std::string_view, 11> kHloOpsCostColumns = {{
    "flops",
    "bytes_accessed",
    "hbm_bytes_read",
    "hbm_bytes_write",
    "cmem_bytes_read",
    "cmem_bytes_write",
    "vmem_bytes_read",
    "vmem_bytes_write",
    "device_flops",
    "computational_primitive_bitwidth",
    "input_bitwidths",
}};

struct ParquetFileData {
  std::shared_ptr<arrow::Table> table;
  std::vector<int64_t> row_group_sizes;
  bool has_any_statistics = false;
};

absl::StatusOr<ParquetFileData> ReadParquetFile(absl::string_view file_path) {
  // `arrow::io::ReadableFile` is defined in `arrow/io/file.h` and provided
  // transitively via `arrow/io/api.h`; suppress `misc-include-cleaner` since
  // `file.h` is not exported for direct inclusion.
  TF_ASSIGN_OR_RETURN(
      std::shared_ptr<arrow::io::ReadableFile>  // NOLINT(misc-include-cleaner)
          infile,
      xprof::events_db::internal::ToAbslStatusOr(
          arrow::io::ReadableFile::Open(  // NOLINT(misc-include-cleaner)
              std::string(file_path))));
  TF_ASSIGN_OR_RETURN(
      std::unique_ptr<parquet::arrow::FileReader> reader,
      xprof::events_db::internal::ToAbslStatusOr(
          parquet::arrow::OpenFile(infile, arrow::default_memory_pool())));
  const int num_row_groups = reader->num_row_groups();
  std::vector<int64_t> row_group_sizes;
  row_group_sizes.reserve(static_cast<size_t>(num_row_groups));
  bool has_any_statistics = false;
  for (int i = 0; i < num_row_groups; ++i) {
    // `parquet::FileMetaData`, `parquet::RowGroupMetaData`, and
    // `parquet::ColumnChunkMetaData` are transitive via
    // `parquet/arrow/reader.h`.
    auto rg = reader->parquet_reader()
                  ->metadata()  // NOLINT(misc-include-cleaner)
                  ->RowGroup(i);
    row_group_sizes.push_back(rg->num_rows());
    for (int c = 0; c < rg->num_columns(); ++c) {
      if (rg->ColumnChunk(c)->is_stats_set()) has_any_statistics = true;
    }
  }
  std::shared_ptr<arrow::Table> raw_table;
  TF_RETURN_IF_ERROR(
      xprof::events_db::internal::ToAbslStatus(reader->ReadTable(&raw_table)));
  TF_ASSIGN_OR_RETURN(
      std::shared_ptr<arrow::Table> table,
      xprof::events_db::internal::ToAbslStatusOr(raw_table->CombineChunks()));
  return ParquetFileData{std::move(table), std::move(row_group_sizes),
                         has_any_statistics};
}

std::string GetStringValue(const arrow::Table& table, const std::string& column,
                           int64_t row) {
  const std::shared_ptr<arrow::ChunkedArray> col =
      table.GetColumnByName(column);
  if (col == nullptr || col->num_chunks() == 0) return "";
  const auto& array = static_cast<const arrow::StringArray&>(*col->chunk(0));
  return array.GetString(row);
}

uint64_t GetUInt64Value(const arrow::Table& table, const std::string& column,
                        int64_t row) {
  const std::shared_ptr<arrow::ChunkedArray> col =
      table.GetColumnByName(column);
  if (col == nullptr || col->num_chunks() == 0) return 0;
  const auto& array = static_cast<const arrow::UInt64Array&>(*col->chunk(0));
  return array.Value(row);
}

uint32_t GetUInt32Value(const arrow::Table& table, const std::string& column,
                        int64_t row) {
  const std::shared_ptr<arrow::ChunkedArray> col =
      table.GetColumnByName(column);
  if (col == nullptr || col->num_chunks() == 0) return 0;
  const auto& array = static_cast<const arrow::UInt32Array&>(*col->chunk(0));
  return array.Value(row);
}

std::optional<std::vector<std::string>> GetStringListValue(
    const arrow::Table& table, const std::string& column, int64_t row) {
  const std::shared_ptr<arrow::ChunkedArray> col =
      table.GetColumnByName(column);
  if (col == nullptr || col->num_chunks() == 0) return std::nullopt;
  const auto& list_array = static_cast<const arrow::ListArray&>(*col->chunk(0));
  if (list_array.IsNull(row)) return std::nullopt;
  const auto& values =
      static_cast<const arrow::StringArray&>(*list_array.values());
  const int32_t start = list_array.value_offset(row);
  const int32_t length = list_array.value_length(row);
  std::vector<std::string> result;
  result.reserve(static_cast<size_t>(length));
  for (int32_t i = 0; i < length; ++i) {
    result.push_back(values.GetString(static_cast<int64_t>(start) + i));
  }
  return result;
}

void WriteXSpaceFile(std::string_view path,
                     const tensorflow::profiler::XSpace& xspace) {
  std::ofstream ofs(std::string(path), std::ios::binary);
  ASSERT_TRUE(xspace.SerializeToOstream(&ofs));
}

void AddHloModuleToXSpace(tensorflow::profiler::XSpace& xspace,
                          uint64_t program_id, absl::string_view hlo_text) {
  absl::StatusOr<std::unique_ptr<xla::HloModule>> module =
      xla::ParseAndReturnUnverifiedModule(hlo_text);
  ASSERT_TRUE(module.ok()) << module.status();
  xla::HloProto hlo_proto;
  *hlo_proto.mutable_hlo_module() = (*module)->ToProto();
  tensorflow::profiler::XPlane* metadata_plane =
      tsl::profiler::FindOrAddMutablePlaneWithName(
          &xspace, tsl::profiler::kMetadataPlaneName);
  xla::profiler::MetadataXPlaneBuilder builder(metadata_plane);
  builder.AddHloProto(program_id, hlo_proto);
}

void CreateXSpaceFileWithHloOps(std::string_view path) {
  tensorflow::profiler::XSpace xspace;
  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  host_builder.SetName(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XLineBuilder line = host_builder.GetOrCreateLine(1);
  line.SetName("Thread1");
  const tensorflow::profiler::XEventMetadata* event_metadata =
      host_builder.GetOrCreateEventMetadata("host_step");
  tsl::profiler::XEventBuilder event = line.AddEvent(*event_metadata);
  event.SetOffsetPs(1000000);
  event.SetDurationPs(5000000);
  ASSERT_NO_FATAL_FAILURE(
      AddHloModuleToXSpace(xspace, kSampleHloProgramId, kSampleHloModuleText));
  ASSERT_NO_FATAL_FAILURE(WriteXSpaceFile(path, xspace));
}

void CreateXSpaceFileWithCorruptHloProto(std::string_view path) {
  tensorflow::profiler::XSpace xspace;
  tensorflow::profiler::XPlane* metadata_plane = xspace.add_planes();
  tsl::profiler::XPlaneBuilder builder(metadata_plane);
  builder.SetName(tsl::profiler::kMetadataPlaneName);
  const tensorflow::profiler::XStatMetadata* hlo_proto_stat =
      builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto));
  tensorflow::profiler::XEventMetadata* event_meta =
      builder.GetOrCreateEventMetadata(1);
  event_meta->set_name("corrupt_module(1)");
  tensorflow::profiler::XStat* stat = event_meta->add_stats();
  stat->set_metadata_id(hlo_proto_stat->id());
  stat->set_bytes_value("\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01", 11);
  ASSERT_NO_FATAL_FAILURE(WriteXSpaceFile(path, xspace));
}

void CreateXSpaceFileWithManyHloOps(std::string_view path,
                                    int instruction_count,
                                    int host_event_count) {
  tensorflow::profiler::XSpace xspace;
  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  host_builder.SetName(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XLineBuilder line = host_builder.GetOrCreateLine(1);
  line.SetName("Thread1");
  const tensorflow::profiler::XEventMetadata* event_metadata =
      host_builder.GetOrCreateEventMetadata("step");
  for (int i = 0; i < host_event_count; ++i) {
    tsl::profiler::XEventBuilder event = line.AddEvent(*event_metadata);
    event.SetOffsetPs(static_cast<int64_t>(i) * 1000);
    event.SetDurationPs(500);
  }

  std::string hlo_text =
      "HloModule many_ops\nENTRY main {\n  n0 = f32[2]{0} parameter(0)\n";
  for (int i = 1; i < instruction_count; ++i) {
    const absl::string_view prefix =
        (i == instruction_count - 1) ? "  ROOT n" : "  n";
    absl::StrAppend(&hlo_text, prefix, i, " = f32[2]{0} negate(n", i - 1,
                    ")\n");
  }
  absl::StrAppend(&hlo_text, "}\n");
  ASSERT_NO_FATAL_FAILURE(
      AddHloModuleToXSpace(xspace, /*program_id=*/7, hlo_text));
  ASSERT_NO_FATAL_FAILURE(WriteXSpaceFile(path, xspace));
}

void ExpectHloOpsSchema(const arrow::Schema& schema) {
  ASSERT_EQ(schema.num_fields(),
            static_cast<int>(kExpectedHloOpsColumns.size()));
  for (size_t i = 0; i < kExpectedHloOpsColumns.size(); ++i) {
    EXPECT_EQ(schema.field(static_cast<int>(i))->name(),
              kExpectedHloOpsColumns[i])
        << "column index " << i;
  }
}

TEST(XSpaceToParquetTablesTest, ExportsHloOpsTableWithExpectedSchemaAndValues) {
  const std::string input_path = CreateTempParquetPath("hlo_ops.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateXSpaceFileWithHloOps(input_path));
  const std::string output_path =
      CreateTempParquetPath("tables_hlo_ops_solo.parquet");

  XProfEventsDbTableExport table{/*table_name=*/"hlo_ops",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/999};
  char* error = nullptr;
  const bool success = XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error);
  EXPECT_TRUE(success);
  EXPECT_EQ(error, nullptr) << (error ? error : "");
  XProfEventsDbFreeString(error);
  EXPECT_EQ(table.record_count, 4);

  const absl::StatusOr<ParquetFileData> parquet = ReadParquetFile(output_path);
  ASSERT_TRUE(parquet.ok()) << parquet.status();
  const arrow::Table& arrow_table = *parquet->table;
  EXPECT_EQ(arrow_table.num_rows(), 4);
  ASSERT_NO_FATAL_FAILURE(ExpectHloOpsSchema(*arrow_table.schema()));

  absl::flat_hash_map<std::string, int64_t> row_by_op;
  std::vector<std::string> op_names;
  for (int64_t row = 0; row < arrow_table.num_rows(); ++row) {
    const std::string op_name = GetStringValue(arrow_table, "op_name", row);
    row_by_op.emplace(op_name, row);
    op_names.push_back(op_name);
    EXPECT_EQ(GetStringValue(arrow_table, "module_name", row),
              "sample_module(42)");
    EXPECT_EQ(GetUInt64Value(arrow_table, "module_id", row),
              kSampleHloProgramId);
    EXPECT_NE(GetUInt64Value(arrow_table, "op_fingerprint", row), 0);
    EXPECT_FALSE(GetStringValue(arrow_table, "op_fulltext", row).empty());
    EXPECT_EQ(GetUInt32Value(arrow_table, "precision_bits", row), 32);
    EXPECT_THAT(GetStringListValue(arrow_table, "output_shapes", row),
                testing::Optional(ElementsAre("f32[2,2]")));
    EXPECT_EQ(GetStringValue(arrow_table, "backend_config", row), "");
  }
  ASSERT_THAT(op_names, UnorderedElementsAre("lhs", "rhs", "sum", "prod"));

  const int64_t lhs_row = row_by_op.at("lhs");
  EXPECT_EQ(GetStringValue(arrow_table, "op_category", lhs_row), "parameter");
  EXPECT_EQ(GetStringListValue(arrow_table, "input_shapes", lhs_row),
            std::nullopt);
  EXPECT_EQ(GetStringValue(arrow_table, "dedup_op_name", lhs_row), "");

  const int64_t sum_row = row_by_op.at("sum");
  EXPECT_EQ(GetStringValue(arrow_table, "dedup_op_name", sum_row), "sum_dedup");
  EXPECT_EQ(GetStringValue(arrow_table, "tf_op_type", sum_row), "AddV2");
  EXPECT_EQ(GetStringValue(arrow_table, "tf_op_name", sum_row), "layer/add");
  EXPECT_EQ(GetStringValue(arrow_table, "source_line", sum_row), "model.py:12");
  EXPECT_EQ(GetStringValue(arrow_table, "op_category", sum_row),
            "non-fusion elementwise");
  EXPECT_THAT(GetStringListValue(arrow_table, "input_shapes", sum_row),
              testing::Optional(ElementsAre("f32[2,2]", "f32[2,2]")));

  const int64_t prod_row = row_by_op.at("prod");
  EXPECT_EQ(GetStringValue(arrow_table, "dedup_op_name", prod_row), "");
  EXPECT_EQ(GetStringValue(arrow_table, "tf_op_type", prod_row), "MatMul");
  EXPECT_EQ(GetStringValue(arrow_table, "tf_op_name", prod_row), "layer/dot");
  EXPECT_EQ(GetStringValue(arrow_table, "source_line", prod_row),
            "model.py:13");
  EXPECT_EQ(GetStringValue(arrow_table, "op_category", prod_row), "dot");
  EXPECT_THAT(GetStringListValue(arrow_table, "input_shapes", prod_row),
              testing::Optional(ElementsAre("f32[2,2]", "f32[2,2]")));

  for (std::string_view cost_col : kHloOpsCostColumns) {
    const std::shared_ptr<arrow::ChunkedArray> col =
        arrow_table.GetColumnByName(std::string(cost_col));
    ASSERT_THAT(col, NotNull()) << cost_col;
    EXPECT_EQ(col->null_count(), 4) << cost_col;
  }
}

TEST(XSpaceToParquetTablesTest,
     ExportsHloOpsCombinedEqualsSoloAndRunsBeforeEvents) {
  const std::string input_path =
      CreateTempParquetPath("tables_hlo_ops_combined_input.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateXSpaceFileWithHloOps(input_path));

  const std::string events_solo_path =
      CreateTempParquetPath("tables_hlo_events_solo.parquet");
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

  const std::string hlo_solo_path =
      CreateTempParquetPath("tables_hlo_only_solo.parquet");
  XProfEventsDbTableExport hlo_solo{/*table_name=*/"hlo_ops",
                                    /*output_path=*/hlo_solo_path.c_str(),
                                    /*skip_if_empty=*/true,
                                    /*record_count=*/0};
  char* err2 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &hlo_solo, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/"UNCOMPRESSED", /*compression_level=*/-1,
      /*max_record_count=*/0, &err2));
  EXPECT_EQ(err2, nullptr);
  XProfEventsDbFreeString(err2);
  EXPECT_EQ(hlo_solo.record_count, 4);

  const std::string events_combined_path =
      CreateTempParquetPath("tables_hlo_events_combined.parquet");
  const std::string hlo_combined_path =
      CreateTempParquetPath("tables_hlo_only_combined.parquet");
  std::array<XProfEventsDbTableExport, 2> combined = {{
      {/*table_name=*/"events", /*output_path=*/events_combined_path.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/0},
      {/*table_name=*/"hlo_ops", /*output_path=*/hlo_combined_path.c_str(),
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
  EXPECT_EQ(combined[1].record_count, hlo_solo.record_count);
  const std::string events_solo_bytes = ReadBinaryFile(events_solo_path);
  const std::string events_combined_bytes =
      ReadBinaryFile(events_combined_path);
  const std::string hlo_solo_bytes = ReadBinaryFile(hlo_solo_path);
  const std::string hlo_combined_bytes = ReadBinaryFile(hlo_combined_path);
  EXPECT_EQ(events_combined_bytes, events_solo_bytes);
  EXPECT_EQ(hlo_combined_bytes, hlo_solo_bytes);

  // Verify `hlo_ops` executes before `events` even when listed second: failing
  // to open the `events` output still leaves the completed `hlo_ops` output.
  const std::string hlo_before_events_path =
      CreateTempParquetPath("tables_hlo_before_events.parquet");
  const std::string missing_dir_events_path = tsl::io::JoinPath(
      testing::TempDir(), "missing_hlo_events_dir/events.parquet");
  std::array<XProfEventsDbTableExport, 2> ordered = {{
      {/*table_name=*/"events",
       /*output_path=*/missing_dir_events_path.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/0},
      {/*table_name=*/"hlo_ops",
       /*output_path=*/hlo_before_events_path.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/0},
  }};
  char* err4 = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), ordered.data(), static_cast<uint32_t>(ordered.size()),
      /*batch_size=*/0, /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err4));
  ASSERT_THAT(err4, NotNull());
  XProfEventsDbFreeString(err4);
  EXPECT_EQ(ordered[0].record_count, 0);
  EXPECT_EQ(ordered[1].record_count, 4);
  EXPECT_TRUE(tsl::Env::Default()->FileExists(hlo_before_events_path).ok());
}

struct HloOpsSmallBatchCase {
  uint32_t batch_size;
  std::vector<int64_t> expected_row_groups;
  std::string test_name;
};

class HloOpsSmallBatchSizeTest
    : public testing::TestWithParam<HloOpsSmallBatchCase> {};

TEST_P(HloOpsSmallBatchSizeTest, ProducesExpectedRowGroups) {
  const HloOpsSmallBatchCase& params = GetParam();
  const std::string input_path = CreateTempParquetPath(
      absl::StrCat("tables_hlo_batch_in_", params.test_name, ".xplane.pb"));
  ASSERT_NO_FATAL_FAILURE(CreateXSpaceFileWithHloOps(input_path));
  const std::string output_path = CreateTempParquetPath(
      absl::StrCat("tables_hlo_batch_out_", params.test_name, ".parquet"));

  XProfEventsDbTableExport table{/*table_name=*/"hlo_ops",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/0};
  char* error = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, params.batch_size,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error));
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);
  EXPECT_EQ(table.record_count, 4);

  const absl::StatusOr<ParquetFileData> parquet = ReadParquetFile(output_path);
  ASSERT_TRUE(parquet.ok()) << parquet.status();
  EXPECT_EQ(parquet->row_group_sizes, params.expected_row_groups);
}

INSTANTIATE_TEST_SUITE_P(
    BatchSizes, HloOpsSmallBatchSizeTest,
    testing::Values(
        HloOpsSmallBatchCase{/*batch_size=*/0, /*expected_row_groups=*/{4},
                             /*test_name=*/"Zero"},
        HloOpsSmallBatchCase{/*batch_size=*/1,
                             /*expected_row_groups=*/{1, 1, 1, 1},
                             /*test_name=*/"One"},
        HloOpsSmallBatchCase{/*batch_size=*/2, /*expected_row_groups=*/{2, 2},
                             /*test_name=*/"Two"},
        HloOpsSmallBatchCase{/*batch_size=*/65536, /*expected_row_groups=*/{4},
                             /*test_name=*/"Large"}),
    [](const testing::TestParamInfo<HloOpsSmallBatchCase>& info) {
      return info.param.test_name;
    });

class HloOpsBatchSizePresetTest : public testing::TestWithParam<uint32_t> {};

TEST_P(HloOpsBatchSizePresetTest, UsesPresetWithoutAffectingEvents) {
  const uint32_t batch_size = GetParam();
  constexpr int kRecordCount = 1025;
  const std::string input_path = CreateTempParquetPath(
      absl::StrCat("tables_hlo_clamp_in_", batch_size, ".xplane.pb"));
  ASSERT_NO_FATAL_FAILURE(
      CreateXSpaceFileWithManyHloOps(input_path, kRecordCount, kRecordCount));

  const std::string events_path = CreateTempParquetPath(
      absl::StrCat("tables_hlo_clamp_events_", batch_size, ".parquet"));
  const std::string hlo_path = CreateTempParquetPath(
      absl::StrCat("tables_hlo_clamp_hlo_", batch_size, ".parquet"));
  std::array<XProfEventsDbTableExport, 2> tables = {{
      {/*table_name=*/"events", /*output_path=*/events_path.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/0},
      {/*table_name=*/"hlo_ops", /*output_path=*/hlo_path.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/0},
  }};
  char* error = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), tables.data(), static_cast<uint32_t>(tables.size()),
      batch_size, /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &error));
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);
  EXPECT_EQ(tables[0].record_count, kRecordCount);
  EXPECT_EQ(tables[1].record_count, kRecordCount);

  const absl::StatusOr<ParquetFileData> events_parquet =
      ReadParquetFile(events_path);
  ASSERT_TRUE(events_parquet.ok()) << events_parquet.status();
  EXPECT_THAT(events_parquet->row_group_sizes, ElementsAre(kRecordCount));
  EXPECT_TRUE(events_parquet->has_any_statistics);

  const absl::StatusOr<ParquetFileData> hlo_parquet = ReadParquetFile(hlo_path);
  ASSERT_TRUE(hlo_parquet.ok()) << hlo_parquet.status();
  EXPECT_THAT(hlo_parquet->row_group_sizes, ElementsAre(kRecordCount));
  EXPECT_FALSE(hlo_parquet->has_any_statistics);
}

INSTANTIATE_TEST_SUITE_P(PresetValues, HloOpsBatchSizePresetTest,
                         testing::Values(0u, 2000u, 65536u),
                         [](const testing::TestParamInfo<uint32_t>& info) {
                           return absl::StrCat("Batch", info.param);
                         });

TEST(XSpaceToParquetTablesTest,
     HloOpsWithoutMetadataRespectsSkipIfEmptyContract) {
  const std::string input_path =
      CreateTempParquetPath("tables_no_hlo.xplane.pb");
  CreateTestXSpaceFile(input_path);

  const std::string skipped_path =
      CreateTempParquetPath("tables_no_hlo_skipped.parquet");
  XProfEventsDbTableExport skipped{/*table_name=*/"hlo_ops",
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

  // Fast-path skip via `HasHloOpMetas` leaves a pre-existing file untouched.
  const std::string preexisting_path =
      CreateTempParquetPath("tables_no_hlo_preexisting.parquet");
  {
    std::ofstream ofs(preexisting_path, std::ios::binary);
    ofs << "sentinel";
  }
  XProfEventsDbTableExport preexisting{/*table_name=*/"hlo_ops",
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

  const std::string kept_path =
      CreateTempParquetPath("tables_no_hlo_kept.parquet");
  XProfEventsDbTableExport kept{/*table_name=*/"hlo_ops",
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

  const absl::StatusOr<ParquetFileData> parquet = ReadParquetFile(kept_path);
  ASSERT_TRUE(parquet.ok()) << parquet.status();
  EXPECT_EQ(parquet->table->num_rows(), 0);
  ASSERT_NO_FATAL_FAILURE(ExpectHloOpsSchema(*parquet->table->schema()));
}

TEST(XSpaceToParquetTablesTest,
     HloOpsCorruptMetadataRespectsSkipIfEmptyContract) {
  const std::string input_path =
      CreateTempParquetPath("tables_corrupt_hlo.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateXSpaceFileWithCorruptHloProto(input_path));

  const std::string skipped_path =
      CreateTempParquetPath("tables_corrupt_hlo_skipped.parquet");
  XProfEventsDbTableExport skipped{/*table_name=*/"hlo_ops",
                                   /*output_path=*/skipped_path.c_str(),
                                   /*skip_if_empty=*/true,
                                   /*record_count=*/13};
  char* err1 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &skipped, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err1));
  EXPECT_EQ(err1, nullptr);
  XProfEventsDbFreeString(err1);
  EXPECT_EQ(skipped.record_count, 0);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(skipped_path)));

  // When metadata exists, the output file is opened and deleted after writing
  // zero records, so a pre-existing file is removed.
  const std::string preexisting_path =
      CreateTempParquetPath("tables_corrupt_hlo_preexisting.parquet");
  {
    std::ofstream ofs(preexisting_path, std::ios::binary);
    ofs << "sentinel";
  }
  XProfEventsDbTableExport preexisting{/*table_name=*/"hlo_ops",
                                       /*output_path=*/preexisting_path.c_str(),
                                       /*skip_if_empty=*/true,
                                       /*record_count=*/17};
  char* err2 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &preexisting, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err2));
  EXPECT_EQ(err2, nullptr);
  XProfEventsDbFreeString(err2);
  EXPECT_EQ(preexisting.record_count, 0);
  EXPECT_TRUE(
      absl::IsNotFound(tsl::Env::Default()->FileExists(preexisting_path)));

  const std::string kept_path =
      CreateTempParquetPath("tables_corrupt_hlo_kept.parquet");
  XProfEventsDbTableExport kept{/*table_name=*/"hlo_ops",
                                /*output_path=*/kept_path.c_str(),
                                /*skip_if_empty=*/false,
                                /*record_count=*/19};
  char* err3 = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &kept, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err3));
  EXPECT_EQ(err3, nullptr);
  XProfEventsDbFreeString(err3);
  EXPECT_EQ(kept.record_count, 0);

  const absl::StatusOr<ParquetFileData> parquet = ReadParquetFile(kept_path);
  ASSERT_TRUE(parquet.ok()) << parquet.status();
  EXPECT_EQ(parquet->table->num_rows(), 0);
  ASSERT_NO_FATAL_FAILURE(ExpectHloOpsSchema(*parquet->table->schema()));
}

TEST(XSpaceToParquetTablesTest, HloOpsMaxRecordCountTruncatesOutput) {
  const std::string input_path =
      CreateTempParquetPath("tables_hlo_max_records.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateXSpaceFileWithHloOps(input_path));
  const std::string output_path =
      CreateTempParquetPath("tables_hlo_max_records.parquet");

  XProfEventsDbTableExport table{/*table_name=*/"hlo_ops",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/0};
  char* error = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/2, &error));
  EXPECT_EQ(error, nullptr);
  XProfEventsDbFreeString(error);
  EXPECT_EQ(table.record_count, 2);

  const absl::StatusOr<ParquetFileData> parquet = ReadParquetFile(output_path);
  ASSERT_TRUE(parquet.ok()) << parquet.status();
  EXPECT_EQ(parquet->table->num_rows(), 2);
  ASSERT_NO_FATAL_FAILURE(ExpectHloOpsSchema(*parquet->table->schema()));
}

TEST(XSpaceToParquetTablesTest, RejectsDuplicateHloOpsTableAndSharedPath) {
  const std::string out_a = CreateTempParquetPath("tables_dup_hlo_a.parquet");
  const std::string out_b = CreateTempParquetPath("tables_dup_hlo_b.parquet");
  std::array<XProfEventsDbTableExport, 2> dup_tables = {{
      {/*table_name=*/"hlo_ops", /*output_path=*/out_a.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/5},
      {/*table_name=*/"hlo_ops", /*output_path=*/out_b.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/6},
  }};
  char* dup_err = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      "/path/does/not/exist/should_not_be_read.xplane.pb", dup_tables.data(),
      static_cast<uint32_t>(dup_tables.size()), /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &dup_err));
  ASSERT_THAT(dup_err, NotNull());
  EXPECT_THAT(dup_err, HasSubstr("Duplicate table_name: 'hlo_ops'"));
  EXPECT_EQ(dup_tables[0].record_count, 0);
  EXPECT_EQ(dup_tables[1].record_count, 0);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(out_a)));
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(out_b)));
  XProfEventsDbFreeString(dup_err);

  const std::string shared_out =
      CreateTempParquetPath("tables_dup_hlo_shared.parquet");
  std::array<XProfEventsDbTableExport, 2> shared_tables = {{
      {/*table_name=*/"events", /*output_path=*/shared_out.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/0},
      {/*table_name=*/"hlo_ops", /*output_path=*/shared_out.c_str(),
       /*skip_if_empty=*/true, /*record_count=*/0},
  }};
  char* shared_err = nullptr;
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTables(
      "/path/does/not/exist/should_not_be_read.xplane.pb", shared_tables.data(),
      static_cast<uint32_t>(shared_tables.size()), /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &shared_err));
  ASSERT_THAT(shared_err, NotNull());
  EXPECT_THAT(shared_err, HasSubstr("Duplicate output_path"));
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(shared_out)));
  XProfEventsDbFreeString(shared_err);
}

// ---------------------------------------------------------------------------
// Tests for XProfEventsDbHloOpsWriter
// ---------------------------------------------------------------------------

struct HloOpsWriterDeleter {
  void operator()(XProfEventsDbHloOpsWriter* writer) const {
    XProfEventsDbDestroyHloOpsWriter(writer);
  }
};

using ScopedHloOpsWriter =
    std::unique_ptr<XProfEventsDbHloOpsWriter, HloOpsWriterDeleter>;

struct ProgramSpec {
  uint64_t program_id;
  std::string_view module_name;
  std::string_view op_prefix;
  int instruction_count;
};

void CreateHostXSpaceFile(std::string_view path,
                          const std::vector<ProgramSpec>& programs,
                          int host_event_count) {
  tensorflow::profiler::XSpace xspace;
  if (host_event_count > 0) {
    tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
    tsl::profiler::XPlaneBuilder host_builder(host_plane);
    host_builder.SetName(tsl::profiler::kHostThreadsPlaneName);
    tsl::profiler::XLineBuilder line = host_builder.GetOrCreateLine(1);
    line.SetName("Thread1");
    const tensorflow::profiler::XEventMetadata* event_meta =
        host_builder.GetOrCreateEventMetadata("step");
    for (int i = 0; i < host_event_count; ++i) {
      tsl::profiler::XEventBuilder event = line.AddEvent(*event_meta);
      event.SetOffsetPs(static_cast<int64_t>(i) * 1000);
      event.SetDurationPs(500);
    }
  }
  for (const ProgramSpec& spec : programs) {
    std::string hlo =
        absl::StrCat("HloModule ", spec.module_name, "\nENTRY main {\n  ",
                     spec.op_prefix, "0 = f32[2]{0} parameter(0)\n");
    for (int i = 1; i < spec.instruction_count; ++i) {
      const absl::string_view root =
          (i == spec.instruction_count - 1) ? "  ROOT " : "  ";
      absl::StrAppend(&hlo, root, spec.op_prefix, i, " = f32[2]{0} negate(",
                      spec.op_prefix, i - 1, ")\n");
    }
    absl::StrAppend(&hlo, "}\n");
    ASSERT_NO_FATAL_FAILURE(AddHloModuleToXSpace(xspace, spec.program_id, hlo));
  }
  ASSERT_NO_FATAL_FAILURE(WriteXSpaceFile(path, xspace));
}

absl::StatusOr<arrow::Compression::type> ReadFirstColumnCompression(
    absl::string_view file_path) {
  TF_ASSIGN_OR_RETURN(
      std::shared_ptr<arrow::io::ReadableFile>  // NOLINT(misc-include-cleaner)
          infile,
      xprof::events_db::internal::ToAbslStatusOr(
          arrow::io::ReadableFile::Open(  // NOLINT(misc-include-cleaner)
              std::string(file_path))));
  TF_ASSIGN_OR_RETURN(
      std::unique_ptr<parquet::arrow::FileReader> reader,
      xprof::events_db::internal::ToAbslStatusOr(
          parquet::arrow::OpenFile(infile, arrow::default_memory_pool())));
  // `parquet::FileMetaData`, `parquet::RowGroupMetaData`, and
  // `parquet::ColumnChunkMetaData` are transitive via `parquet/arrow/reader.h`.
  return reader->parquet_reader()
      ->metadata()  // NOLINT(misc-include-cleaner)
      ->RowGroup(0)
      ->ColumnChunk(0)
      ->compression();
}

void WriteSentinelFile(const std::string& path) {
  std::ofstream ofs(path, std::ios::binary);
  ASSERT_TRUE(ofs.is_open());
  ofs << "sentinel";
}

TEST(HloOpsWriterTest, CreateValidationLazyOpenAndNullHandles) {
  const std::string out = CreateTempParquetPath("writer_valid_lazy.parquet");
  char* err = nullptr;
  EXPECT_EQ(
      XProfEventsDbCreateHloOpsWriter(nullptr, false, 0, nullptr, -1, 0, &err),
      nullptr);
  ASSERT_THAT(err, NotNull());
  EXPECT_THAT(err, HasSubstr("output_path"));
  XProfEventsDbFreeString(err);

  EXPECT_EQ(XProfEventsDbCreateHloOpsWriter("", false, 0, nullptr, -1, 0, &err),
            nullptr);
  ASSERT_THAT(err, NotNull());
  XProfEventsDbFreeString(err);

  EXPECT_EQ(XProfEventsDbCreateHloOpsWriter(out.c_str(), false, 0, "BOGUS", -1,
                                            0, &err),
            nullptr);
  ASSERT_THAT(err, NotNull());
  EXPECT_THAT(err, HasSubstr("Invalid compression type"));
  XProfEventsDbFreeString(err);

  EXPECT_EQ(XProfEventsDbCreateHloOpsWriter(out.c_str(), false, 0, nullptr, 3,
                                            0, nullptr),
            nullptr);

  constexpr uint32_t kMaxBatchSize =
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  EXPECT_EQ(XProfEventsDbCreateHloOpsWriter(out.c_str(), /*skip_if_empty=*/true,
                                            kMaxBatchSize + 1, nullptr, -1, 0,
                                            &err),
            nullptr);
  ASSERT_THAT(err, NotNull());
  EXPECT_THAT(err, HasSubstr("batch_size"));
  XProfEventsDbFreeString(err);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(out)));

  ScopedHloOpsWriter max_batch_writer(XProfEventsDbCreateHloOpsWriter(
      out.c_str(), /*skip_if_empty=*/true, kMaxBatchSize, nullptr, -1, 0,
      &err));
  ASSERT_NE(max_batch_writer, nullptr);
  EXPECT_EQ(err, nullptr);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(out)));

  // Valid creation clears a pre-populated error pointer and stays lazy.
  char sentinel_char = 'x';
  err = &sentinel_char;
  ScopedHloOpsWriter writer(XProfEventsDbCreateHloOpsWriter(
      out.c_str(), /*skip_if_empty=*/true, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err));
  ASSERT_NE(writer, nullptr);
  EXPECT_EQ(err, nullptr);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(out)));

  // Null destroy is a no-op; null finalize zeroes count and returns false.
  XProfEventsDbDestroyHloOpsWriter(nullptr);
  uint64_t count = 99;
  EXPECT_FALSE(XProfEventsDbFinalizeHloOpsWriter(nullptr, &count, &err));
  EXPECT_EQ(count, 0);
  ASSERT_THAT(err, NotNull());
  XProfEventsDbFreeString(err);
}

TEST(HloOpsWriterTest, NullWriterDelegatesAndRejectsInvalidArguments) {
  const std::string input = CreateTempParquetPath("writer_null_in.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateTestXSpaceFile(input));
  const std::string events_out =
      CreateTempParquetPath("writer_null_events.parquet");

  XProfEventsDbTableExport ev{/*table_name=*/"events",
                              /*output_path=*/events_out.c_str(),
                              /*skip_if_empty=*/false, /*record_count=*/9};
  char* err = nullptr;
  EXPECT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      input.c_str(), &ev, /*num_tables=*/1, /*hlo_ops_writer=*/nullptr, 0,
      nullptr, -1, 0, &err));
  EXPECT_EQ(err, nullptr);
  EXPECT_EQ(ev.record_count, 2);

  // num_tables == 0 and hlo_ops_writer == nullptr.
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      input.c_str(), nullptr, 0, nullptr, 0, nullptr, -1, 0, &err));
  ASSERT_THAT(err, NotNull());
  XProfEventsDbFreeString(err);

  // (num_tables > 0) != (tables != nullptr) fails and poisons writer.
  const std::string w1_out = CreateTempParquetPath("writer_bad_arg1.parquet");
  ScopedHloOpsWriter w1(XProfEventsDbCreateHloOpsWriter(
      w1_out.c_str(), true, 0, nullptr, -1, 0, nullptr));
  ASSERT_NE(w1, nullptr);
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      input.c_str(), nullptr, /*num_tables=*/1, w1.get(), 0, nullptr, -1, 0,
      &err));
  ASSERT_THAT(err, NotNull());
  EXPECT_THAT(err, HasSubstr("tables must not be null"));
  XProfEventsDbFreeString(err);
  uint64_t count = 7;
  EXPECT_FALSE(XProfEventsDbFinalizeHloOpsWriter(w1.get(), &count, &err));
  EXPECT_EQ(count, 0);
  XProfEventsDbFreeString(err);

  const std::string w2_out = CreateTempParquetPath("writer_bad_arg2.parquet");
  ScopedHloOpsWriter w2(XProfEventsDbCreateHloOpsWriter(
      w2_out.c_str(), true, 0, nullptr, -1, 0, nullptr));
  ASSERT_NE(w2, nullptr);
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      input.c_str(), &ev, /*num_tables=*/0, w2.get(), 0, nullptr, -1, 0, &err));
  ASSERT_THAT(err, NotNull());
  EXPECT_THAT(err, HasSubstr("tables must be null"));
  XProfEventsDbFreeString(err);

  // Rejects "hlo_ops" in tables when hlo_ops_writer is provided.
  const std::string w3_out = CreateTempParquetPath("writer_dup_hlo.parquet");
  const std::string other_out = CreateTempParquetPath("writer_other.parquet");
  ScopedHloOpsWriter w3(XProfEventsDbCreateHloOpsWriter(
      w3_out.c_str(), true, 0, nullptr, -1, 0, nullptr));
  ASSERT_NE(w3, nullptr);
  XProfEventsDbTableExport hlo_entry{/*table_name=*/"hlo_ops",
                                     /*output_path=*/other_out.c_str(),
                                     /*skip_if_empty=*/false,
                                     /*record_count=*/11};
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      input.c_str(), &hlo_entry, 1, w3.get(), 0, nullptr, -1, 0, &err));
  EXPECT_EQ(hlo_entry.record_count, 0);
  ASSERT_THAT(err, NotNull());
  EXPECT_THAT(err, HasSubstr("Cannot include 'hlo_ops' in tables"));
  XProfEventsDbFreeString(err);

  // Rejects output_path colliding with writer's output_path.
  const std::string w4_out = CreateTempParquetPath("writer_collide.parquet");
  ScopedHloOpsWriter w4(XProfEventsDbCreateHloOpsWriter(
      w4_out.c_str(), true, 0, nullptr, -1, 0, nullptr));
  ASSERT_NE(w4, nullptr);
  XProfEventsDbTableExport colliding{/*table_name=*/"events",
                                     /*output_path=*/w4_out.c_str(),
                                     /*skip_if_empty=*/false,
                                     /*record_count=*/12};
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      input.c_str(), &colliding, 1, w4.get(), 0, nullptr, -1, 0, &err));
  EXPECT_EQ(colliding.record_count, 0);
  ASSERT_THAT(err, NotNull());
  EXPECT_THAT(err, HasSubstr("colliding with hlo_ops_writer"));
  XProfEventsDbFreeString(err);
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(w4_out)));
}

TEST(HloOpsWriterTest, CrossHostDedupAndNumTablesZeroIgnoresPerCallOptions) {
  const std::string host1 = CreateTempParquetPath("writer_dedup_h1.xplane.pb");
  const std::string host2 = CreateTempParquetPath("writer_dedup_h2.xplane.pb");
  const std::string host3 = CreateTempParquetPath("writer_dedup_h3.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(
      CreateHostXSpaceFile(host1, {{1, "mod_a", "a", 2}}, 0));
  ASSERT_NO_FATAL_FAILURE(CreateHostXSpaceFile(
      host2, {{1, "mod_a", "a", 2}, {2, "mod_b", "b", 3}}, 0));
  ASSERT_NO_FATAL_FAILURE(CreateTestXSpaceFile(host3));

  const std::string out = CreateTempParquetPath("writer_dedup_out.parquet");
  ScopedHloOpsWriter writer(XProfEventsDbCreateHloOpsWriter(
      out.c_str(), /*skip_if_empty=*/true, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, nullptr));
  ASSERT_NE(writer, nullptr);

  // Per-call compression/batch/cap are ignored when num_tables == 0.
  for (const std::string* host : {&host1, &host2, &host3}) {
    char* err = nullptr;
    ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        host->c_str(), nullptr, 0, writer.get(), /*batch_size=*/1,
        /*compression_type=*/"BOGUS", /*compression_level=*/99,
        /*max_record_count=*/1, &err))
        << (err ? err : "");
    EXPECT_EQ(err, nullptr);
  }

  uint64_t count = 0;
  char* err = nullptr;
  ASSERT_TRUE(XProfEventsDbFinalizeHloOpsWriter(writer.get(), &count, &err))
      << (err ? err : "");
  EXPECT_EQ(err, nullptr);
  EXPECT_EQ(count, 5);
  writer.reset();

  const absl::StatusOr<ParquetFileData> parquet = ReadParquetFile(out);
  ASSERT_TRUE(parquet.ok()) << parquet.status();
  EXPECT_THAT(parquet->row_group_sizes, ElementsAre(5));
  ASSERT_NO_FATAL_FAILURE(ExpectHloOpsSchema(*parquet->table->schema()));
  std::vector<std::string> op_names;
  for (int64_t row = 0; row < parquet->table->num_rows(); ++row) {
    op_names.push_back(GetStringValue(*parquet->table, "op_name", row));
  }
  EXPECT_THAT(op_names, UnorderedElementsAre("a0", "a1", "b0", "b1", "b2"));
}

TEST(HloOpsWriterTest, CombinedWithEventsIndependentOptionsAndOrdering) {
  const std::string input = CreateTempParquetPath("writer_combo_in.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(
      CreateHostXSpaceFile(input, {{10, "mod_c", "c", 4}}, 5));
  const std::string events_out =
      CreateTempParquetPath("writer_combo_events.parquet");
  const std::string writer_out =
      CreateTempParquetPath("writer_combo_hlo.parquet");

  ScopedHloOpsWriter writer(XProfEventsDbCreateHloOpsWriter(
      writer_out.c_str(), /*skip_if_empty=*/true, /*batch_size=*/2,
      /*compression_type=*/"ZSTD", /*compression_level=*/3,
      /*max_record_count=*/0, nullptr));
  ASSERT_NE(writer, nullptr);

  XProfEventsDbTableExport ev{/*table_name=*/"events",
                              /*output_path=*/events_out.c_str(),
                              /*skip_if_empty=*/false, /*record_count=*/0};
  char* err = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      input.c_str(), &ev, 1, writer.get(), /*batch_size=*/200,
      /*compression_type=*/"UNCOMPRESSED", /*compression_level=*/-1,
      /*max_record_count=*/3, &err))
      << (err ? err : "");
  EXPECT_EQ(ev.record_count, 3);

  uint64_t hlo_count = 0;
  ASSERT_TRUE(XProfEventsDbFinalizeHloOpsWriter(writer.get(), &hlo_count, &err))
      << (err ? err : "");
  EXPECT_EQ(hlo_count, 4);
  writer.reset();

  const absl::StatusOr<ParquetFileData> ev_pq = ReadParquetFile(events_out);
  ASSERT_TRUE(ev_pq.ok()) << ev_pq.status();
  EXPECT_THAT(ev_pq->row_group_sizes, ElementsAre(3));
  const absl::StatusOr<arrow::Compression::type> ev_codec =
      ReadFirstColumnCompression(events_out);
  ASSERT_TRUE(ev_codec.ok()) << ev_codec.status();
  EXPECT_EQ(*ev_codec, arrow::Compression::UNCOMPRESSED);

  const absl::StatusOr<ParquetFileData> hlo_pq = ReadParquetFile(writer_out);
  ASSERT_TRUE(hlo_pq.ok()) << hlo_pq.status();
  EXPECT_THAT(hlo_pq->row_group_sizes, ElementsAre(2, 2));
  const absl::StatusOr<arrow::Compression::type> hlo_codec =
      ReadFirstColumnCompression(writer_out);
  ASSERT_TRUE(hlo_codec.ok()) << hlo_codec.status();
  EXPECT_EQ(*hlo_codec, arrow::Compression::ZSTD);

  // Writer batch_size=200 sets max_row_group_rows via the preset and disables
  // statistics, while events keeps per-call 200 and default stats.
  const std::string many_in = CreateTempParquetPath("writer_many_in.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateXSpaceFileWithManyHloOps(many_in, 130, 130));
  const std::string many_ev = CreateTempParquetPath("writer_many_ev.parquet");
  const std::string many_hlo = CreateTempParquetPath("writer_many_hlo.parquet");
  ScopedHloOpsWriter preset_writer(XProfEventsDbCreateHloOpsWriter(
      many_hlo.c_str(), true, /*batch_size=*/200, nullptr, -1, 0, nullptr));
  ASSERT_NE(preset_writer, nullptr);
  XProfEventsDbTableExport ev2{/*table_name=*/"events",
                               /*output_path=*/many_ev.c_str(),
                               /*skip_if_empty=*/false, /*record_count=*/0};
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      many_in.c_str(), &ev2, 1, preset_writer.get(), /*batch_size=*/200,
      nullptr, -1, 0, &err));
  uint64_t many_count = 0;
  ASSERT_TRUE(XProfEventsDbFinalizeHloOpsWriter(preset_writer.get(),
                                                &many_count, &err));
  EXPECT_EQ(many_count, 130);
  preset_writer.reset();
  const absl::StatusOr<ParquetFileData> many_ev_pq = ReadParquetFile(many_ev);
  ASSERT_TRUE(many_ev_pq.ok()) << many_ev_pq.status();
  EXPECT_THAT(many_ev_pq->row_group_sizes, ElementsAre(130));
  EXPECT_TRUE(many_ev_pq->has_any_statistics);
  const absl::StatusOr<ParquetFileData> many_hlo_pq = ReadParquetFile(many_hlo);
  ASSERT_TRUE(many_hlo_pq.ok()) << many_hlo_pq.status();
  EXPECT_THAT(many_hlo_pq->row_group_sizes, ElementsAre(130));
  EXPECT_FALSE(many_hlo_pq->has_any_statistics);

  // Writer executes before `events`: a failing events output path leaves the
  // writer's file opened and poisons the writer; destroy deletes it.
  const std::string ord_hlo = CreateTempParquetPath("writer_ord_hlo.parquet");
  const std::string missing_ev = tsl::io::JoinPath(
      testing::TempDir(), "missing_writer_ev_dir/events.parquet");
  ScopedHloOpsWriter ord(XProfEventsDbCreateHloOpsWriter(
      ord_hlo.c_str(), true, 0, nullptr, -1, 0, nullptr));
  ASSERT_NE(ord, nullptr);
  XProfEventsDbTableExport bad_ev{/*table_name=*/"events",
                                  /*output_path=*/missing_ev.c_str(),
                                  /*skip_if_empty=*/false, /*record_count=*/0};
  EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      input.c_str(), &bad_ev, 1, ord.get(), 0, nullptr, -1, 0, &err));
  ASSERT_THAT(err, NotNull());
  XProfEventsDbFreeString(err);
  EXPECT_TRUE(tsl::Env::Default()->FileExists(ord_hlo).ok());
  EXPECT_FALSE(XProfEventsDbFinalizeHloOpsWriter(ord.get(), &hlo_count, &err));
  XProfEventsDbFreeString(err);
  ord.reset();
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(ord_hlo)));
}

TEST(HloOpsWriterTest, RowCapSkipsSubsequentHloParsingAndReads) {
  const std::string h1 = CreateTempParquetPath("writer_cap_h1.xplane.pb");
  const std::string h2 = CreateTempParquetPath("writer_cap_h2.xplane.pb");
  const std::string h3 = CreateTempParquetPath("writer_cap_h3.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateHostXSpaceFile(h1, {{1, "m1", "a", 4}}, 0));
  ASSERT_NO_FATAL_FAILURE(CreateHostXSpaceFile(h2, {{2, "m2", "b", 4}}, 0));
  ASSERT_NO_FATAL_FAILURE(CreateHostXSpaceFile(h3, {{3, "m3", "c", 2}}, 1));

  // Cap of 5 reached mid-way through host 2 (4 + 4 -> 5).
  const std::string out = CreateTempParquetPath("writer_cap_out.parquet");
  const std::string ev_out = CreateTempParquetPath("writer_cap_ev.parquet");
  ScopedHloOpsWriter writer(XProfEventsDbCreateHloOpsWriter(
      out.c_str(), true, 0, nullptr, -1, /*max_record_count=*/5, nullptr));
  ASSERT_NE(writer, nullptr);
  char* err = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      h1.c_str(), nullptr, 0, writer.get(), 0, nullptr, -1, 0, &err));
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      h2.c_str(), nullptr, 0, writer.get(), 0, nullptr, -1, 0, &err));
  // With num_tables == 0 and cap reached, input_path is not read.
  EXPECT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      "/path/does/not/exist/skipped.xplane.pb", nullptr, 0, writer.get(), 0,
      nullptr, -1, 0, &err))
      << (err ? err : "");
  // With events requested and cap reached, events still exports.
  XProfEventsDbTableExport ev{/*table_name=*/"events",
                              /*output_path=*/ev_out.c_str(),
                              /*skip_if_empty=*/false, /*record_count=*/0};
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      h3.c_str(), &ev, 1, writer.get(), 0, nullptr, -1, 0, &err));
  EXPECT_EQ(ev.record_count, 1);
  uint64_t count = 0;
  ASSERT_TRUE(XProfEventsDbFinalizeHloOpsWriter(writer.get(), &count, &err));
  EXPECT_EQ(count, 5);
  writer.reset();
  const absl::StatusOr<ParquetFileData> pq = ReadParquetFile(out);
  ASSERT_TRUE(pq.ok()) << pq.status();
  EXPECT_EQ(pq->table->num_rows(), 5);

  // Exact-boundary cap (4 on 4-op host 1) also sets cap_reached.
  const std::string exact_out = CreateTempParquetPath("writer_cap_eq.parquet");
  ScopedHloOpsWriter exact(
      XProfEventsDbCreateHloOpsWriter(exact_out.c_str(), true, 0, nullptr, -1,
                                      /*max_record_count=*/4, nullptr));
  ASSERT_NE(exact, nullptr);
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      h1.c_str(), nullptr, 0, exact.get(), 0, nullptr, -1, 0, &err));
  EXPECT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      "/path/does/not/exist/skipped_exact.xplane.pb", nullptr, 0, exact.get(),
      0, nullptr, -1, 0, &err));
  ASSERT_TRUE(XProfEventsDbFinalizeHloOpsWriter(exact.get(), &count, &err));
  EXPECT_EQ(count, 4);
}

TEST(HloOpsWriterTest, SkipIfEmptyContractForZeroRows) {
  const std::string no_hlo = CreateTempParquetPath("writer_no_hlo.xplane.pb");
  const std::string corrupt = CreateTempParquetPath("writer_corrupt.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateTestXSpaceFile(no_hlo));
  ASSERT_NO_FATAL_FAILURE(CreateXSpaceFileWithCorruptHloProto(corrupt));
  char* err = nullptr;
  uint64_t count = 0;

  // skip_if_empty=true, never opened -> leaves sentinel untouched.
  const std::string skip_unopened =
      CreateTempParquetPath("writer_skip_unopened.parquet");
  ASSERT_NO_FATAL_FAILURE(WriteSentinelFile(skip_unopened));
  {
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        skip_unopened.c_str(), true, 0, nullptr, -1, 0, nullptr));
    ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        no_hlo.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err));
    count = 5;
    ASSERT_TRUE(XProfEventsDbFinalizeHloOpsWriter(w.get(), &count, &err));
    EXPECT_EQ(count, 0);
  }
  EXPECT_EQ(ReadBinaryFile(skip_unopened), "sentinel");

  // skip_if_empty=true, opened via corrupt HloProto -> deletes file.
  const std::string skip_opened =
      CreateTempParquetPath("writer_skip_opened.parquet");
  ASSERT_NO_FATAL_FAILURE(WriteSentinelFile(skip_opened));
  {
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        skip_opened.c_str(), true, 0, nullptr, -1, 0, nullptr));
    ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        corrupt.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err));
    count = 5;
    ASSERT_TRUE(XProfEventsDbFinalizeHloOpsWriter(w.get(), &count, &err));
    EXPECT_EQ(count, 0);
  }
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(skip_opened)));

  // skip_if_empty=false, never opened and opened-corrupt -> 0-row 25-col file.
  for (bool feed_corrupt : {false, true}) {
    const std::string kept =
        CreateTempParquetPath(feed_corrupt ? "writer_keep_corrupt.parquet"
                                           : "writer_keep_unopened.parquet");
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        kept.c_str(), /*skip_if_empty=*/false, 0, nullptr, -1, 0, nullptr));
    if (feed_corrupt) {
      ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
          corrupt.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err));
    }
    count = 5;
    ASSERT_TRUE(XProfEventsDbFinalizeHloOpsWriter(w.get(), &count, &err));
    EXPECT_EQ(count, 0);
    w.reset();
    const absl::StatusOr<ParquetFileData> pq = ReadParquetFile(kept);
    ASSERT_TRUE(pq.ok()) << pq.status();
    EXPECT_EQ(pq->table->num_rows(), 0);
    ASSERT_NO_FATAL_FAILURE(ExpectHloOpsSchema(*pq->table->schema()));
  }
}

TEST(HloOpsWriterTest, PoisoningDoubleFinalizeAndPostFinalizeWrite) {
  const std::string input = CreateTempParquetPath("writer_life_in.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateXSpaceFileWithHloOps(input));
  char* err = nullptr;
  uint64_t count = 0;

  // Failed write poisons subsequent write and finalize; destroy deletes file.
  const std::string poisoned = CreateTempParquetPath("writer_poisoned.parquet");
  {
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        poisoned.c_str(), false, 0, nullptr, -1, 0, nullptr));
    ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        input.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err));
    EXPECT_TRUE(tsl::Env::Default()->FileExists(poisoned).ok());
    EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        "/path/does/not/exist/missing.xplane.pb", nullptr, 0, w.get(), 0,
        nullptr, -1, 0, &err));
    ASSERT_THAT(err, NotNull());
    XProfEventsDbFreeString(err);
    EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        input.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err));
    ASSERT_THAT(err, NotNull());
    EXPECT_THAT(err, HasSubstr("poisoned"));
    XProfEventsDbFreeString(err);
    count = 77;
    EXPECT_FALSE(XProfEventsDbFinalizeHloOpsWriter(w.get(), &count, &err));
    EXPECT_EQ(count, 0);
    ASSERT_THAT(err, NotNull());
    EXPECT_THAT(err, HasSubstr("poisoned"));
    XProfEventsDbFreeString(err);
  }
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(poisoned)));

  // Double finalize and post-finalize write fail without deleting output.
  const std::string finalized = CreateTempParquetPath("writer_final.parquet");
  std::string expected_bytes;
  {
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        finalized.c_str(), true, 0, nullptr, -1, 0, nullptr));
    ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        input.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err));
    ASSERT_TRUE(XProfEventsDbFinalizeHloOpsWriter(w.get(), &count, &err));
    EXPECT_EQ(count, 4);
    expected_bytes = ReadBinaryFile(finalized);

    count = 88;
    EXPECT_FALSE(XProfEventsDbFinalizeHloOpsWriter(w.get(), &count, &err));
    EXPECT_EQ(count, 0);
    ASSERT_THAT(err, NotNull());
    EXPECT_THAT(err, HasSubstr("already been finalized"));
    XProfEventsDbFreeString(err);

    EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        input.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err));
    ASSERT_THAT(err, NotNull());
    EXPECT_THAT(err, HasSubstr("already been finalized"));
    XProfEventsDbFreeString(err);
  }
  EXPECT_EQ(ReadBinaryFile(finalized), expected_bytes);
}

TEST(HloOpsWriterTest, DestroyDeletesUnfinalizedAndFailedFinalizeOutputs) {
  const std::string input = CreateTempParquetPath("writer_dest_in.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateXSpaceFileWithHloOps(input));
  char* err = nullptr;

  // Destroy without finalize when never opened keeps sentinel intact.
  const std::string unopened = CreateTempParquetPath("writer_unopened.parquet");
  ASSERT_NO_FATAL_FAILURE(WriteSentinelFile(unopened));
  {
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        unopened.c_str(), true, 0, nullptr, -1, 0, nullptr));
    ASSERT_NE(w, nullptr);
  }
  EXPECT_EQ(ReadBinaryFile(unopened), "sentinel");

  // Destroy without finalize after opening deletes the file.
  const std::string opened = CreateTempParquetPath("writer_opened.parquet");
  {
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        opened.c_str(), false, 0, nullptr, -1, 0, nullptr));
    ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        input.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err));
    EXPECT_TRUE(tsl::Env::Default()->FileExists(opened).ok());
  }
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(opened)));

  // Destroy after failed finalize (SNAPPY rejects custom compression_level
  // when flushing the buffered batch in Finalize) deletes the opened file.
  const std::string failed = CreateTempParquetPath("writer_fail_fin.parquet");
  {
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        failed.c_str(), /*skip_if_empty=*/false, /*batch_size=*/128,
        /*compression_type=*/"SNAPPY", /*compression_level=*/3,
        /*max_record_count=*/0, &err));
    ASSERT_NE(w, nullptr) << (err ? err : "");
    ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        input.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err))
        << (err ? err : "");
    EXPECT_TRUE(tsl::Env::Default()->FileExists(failed).ok());
    uint64_t count = 19;
    EXPECT_FALSE(XProfEventsDbFinalizeHloOpsWriter(w.get(), &count, &err));
    EXPECT_EQ(count, 0);
    ASSERT_THAT(err, NotNull());
    XProfEventsDbFreeString(err);
  }
  EXPECT_TRUE(absl::IsNotFound(tsl::Env::Default()->FileExists(failed)));
}

TEST(HloOpsWriterTest, OpenFailurePoisonsWriterAndPreservesExistingDirectory) {
  const std::string input = CreateTempParquetPath("writer_open_in.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(CreateXSpaceFileWithHloOps(input));
  const std::string missing_parent = tsl::io::JoinPath(
      testing::TempDir(), "writer_missing_parent_dir/out.parquet");
  char* err = nullptr;

  // Missing parent directory fails on first write with unseen HLO and poisons.
  {
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        missing_parent.c_str(), /*skip_if_empty=*/true, 0, nullptr, -1, 0,
        nullptr));
    ASSERT_NE(w, nullptr);
    EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        input.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err));
    ASSERT_THAT(err, NotNull());
    XProfEventsDbFreeString(err);
    uint64_t count = 3;
    EXPECT_FALSE(XProfEventsDbFinalizeHloOpsWriter(w.get(), &count, &err));
    EXPECT_EQ(count, 0);
    ASSERT_THAT(err, NotNull());
    EXPECT_THAT(err, HasSubstr("poisoned"));
    XProfEventsDbFreeString(err);
  }
  EXPECT_TRUE(
      absl::IsNotFound(tsl::Env::Default()->FileExists(missing_parent)));

  // Missing parent directory with skip_if_empty=false and no writes fails in
  // Finalize.
  {
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        missing_parent.c_str(), /*skip_if_empty=*/false, 0, nullptr, -1, 0,
        nullptr));
    ASSERT_NE(w, nullptr);
    uint64_t count = 5;
    EXPECT_FALSE(XProfEventsDbFinalizeHloOpsWriter(w.get(), &count, &err));
    EXPECT_EQ(count, 0);
    ASSERT_THAT(err, NotNull());
    XProfEventsDbFreeString(err);
  }
  EXPECT_TRUE(
      absl::IsNotFound(tsl::Env::Default()->FileExists(missing_parent)));

  // Existing directory as output_path fails to open and is preserved on
  // Destroy.
  const std::string existing_dir =
      CreateTempParquetPath("writer_existing_output_dir");
  ASSERT_TRUE(tsl::Env::Default()->CreateDir(existing_dir).ok());
  {
    ScopedHloOpsWriter w(XProfEventsDbCreateHloOpsWriter(
        existing_dir.c_str(), /*skip_if_empty=*/true, 0, nullptr, -1, 0,
        nullptr));
    ASSERT_NE(w, nullptr);
    EXPECT_FALSE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
        input.c_str(), nullptr, 0, w.get(), 0, nullptr, -1, 0, &err));
    ASSERT_THAT(err, NotNull());
    XProfEventsDbFreeString(err);
  }
  EXPECT_TRUE(tsl::Env::Default()->IsDirectory(existing_dir).ok());
}

constexpr std::array<std::string_view, 4> kNonGpuMemoryCostColumns = {{
    "cmem_bytes_read",
    "cmem_bytes_write",
    "vmem_bytes_read",
    "vmem_bytes_write",
}};

constexpr absl::string_view kGpuSampleHloModuleText = R"hlo(
HloModule gpu_sample
ENTRY main {
  lhs = f32[2,2]{1,0} parameter(0)
  rhs = f32[2,2]{1,0} parameter(1)
  sum = f32[2,2]{1,0} add(lhs, rhs)
  prod = f32[2,2]{1,0} dot(sum, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  c_lhs = bf16[1,2,4]{2,1,0} parameter(2)
  c_rhs = s4[1,4,4]{2,1,0} parameter(3)
  conv = f32[1,2,4]{2,1,0} convolution(c_lhs, c_rhs), window={size=1}, dim_labels=b0f_0io->b0f
  q_lhs = s4[4]{0} parameter(4)
  q_rhs = s4[4]{0} parameter(5)
  q_sum = s4[4]{0} add(q_lhs, q_rhs)
  ROOT out = (f32[2,2]{1,0}, f32[1,2,4]{2,1,0}, s4[4]{0}) tuple(prod, conv, q_sum)
}
)hlo";

std::optional<uint64_t> GetOptionalUInt64Value(const arrow::Table& table,
                                               const std::string& column,
                                               int64_t row) {
  const std::shared_ptr<arrow::ChunkedArray> col =
      table.GetColumnByName(column);
  if (col == nullptr || col->num_chunks() == 0) return std::nullopt;
  const auto& array = static_cast<const arrow::UInt64Array&>(*col->chunk(0));
  if (array.IsNull(row)) return std::nullopt;
  return array.Value(row);
}

std::optional<uint32_t> GetOptionalUInt32Value(const arrow::Table& table,
                                               const std::string& column,
                                               int64_t row) {
  const std::shared_ptr<arrow::ChunkedArray> col =
      table.GetColumnByName(column);
  if (col == nullptr || col->num_chunks() == 0) return std::nullopt;
  const auto& array = static_cast<const arrow::UInt32Array&>(*col->chunk(0));
  if (array.IsNull(row)) return std::nullopt;
  return array.Value(row);
}

std::optional<std::vector<uint32_t>> GetUInt32ListValue(
    const arrow::Table& table, const std::string& column, int64_t row) {
  const std::shared_ptr<arrow::ChunkedArray> col =
      table.GetColumnByName(column);
  if (col == nullptr || col->num_chunks() == 0) return std::nullopt;
  const auto& list_array = static_cast<const arrow::ListArray&>(*col->chunk(0));
  if (list_array.IsNull(row)) return std::nullopt;
  const auto& values =
      static_cast<const arrow::UInt32Array&>(*list_array.values());
  const int32_t start = list_array.value_offset(row);
  const int32_t length = list_array.value_length(row);
  std::vector<uint32_t> result;
  result.reserve(static_cast<size_t>(length));
  for (int32_t i = 0; i < length; ++i) {
    result.push_back(values.Value(static_cast<int64_t>(start) + i));
  }
  return result;
}

tensorflow::profiler::DeviceCapabilities MakeNvidiaCc90Caps() {
  tensorflow::profiler::DeviceCapabilities caps;
  caps.set_clock_rate_in_ghz(1.98);
  caps.set_num_cores(132);
  caps.set_memory_bandwidth(3350000000000ULL);
  caps.set_memory_size_in_bytes(80000000000ULL);
  caps.mutable_compute_capability()->set_major(9);
  caps.mutable_compute_capability()->set_minor(0);
  caps.set_device_vendor(std::string(tsl::profiler::kDeviceVendorNvidia));
  return caps;
}

tensorflow::profiler::XPlane* AddDevicePlane(
    tensorflow::profiler::XSpace& xspace, absl::string_view name) {
  tensorflow::profiler::XPlane* plane = xspace.add_planes();
  plane->set_name(std::string(name));
  return plane;
}

absl::flat_hash_map<std::string, int64_t> IndexRowsByOpName(
    const arrow::Table& table) {
  absl::flat_hash_map<std::string, int64_t> rows;
  for (int64_t i = 0; i < table.num_rows(); ++i) {
    rows.emplace(GetStringValue(table, "op_name", i), i);
  }
  return rows;
}

void ExpectRowHasAllCostColumnsNull(const arrow::Table& table, int64_t row) {
  for (std::string_view col_name : kHloOpsCostColumns) {
    const std::shared_ptr<arrow::ChunkedArray> col =
        table.GetColumnByName(std::string(col_name));
    ASSERT_THAT(col, NotNull()) << col_name;
    EXPECT_TRUE(col->chunk(0)->IsNull(row)) << col_name << " row=" << row;
  }
}

void ExpectGpuSampleCosts(const arrow::Table& table,
                          uint64_t expected_q_sum_device_flops) {
  const absl::flat_hash_map<std::string, int64_t> by_op =
      IndexRowsByOpName(table);
  for (std::string_view col_name : kNonGpuMemoryCostColumns) {
    const std::shared_ptr<arrow::ChunkedArray> col =
        table.GetColumnByName(std::string(col_name));
    ASSERT_THAT(col, NotNull()) << col_name;
    EXPECT_EQ(col->null_count(), table.num_rows()) << col_name;
  }

  ASSERT_TRUE(by_op.contains("sum"));
  const int64_t sum_row = by_op.at("sum");
  // GpuHloCostAnalysis defaults to 3 FLOPs/element (4 elements -> 12).
  EXPECT_THAT(GetOptionalUInt64Value(table, "flops", sum_row), Optional(12));
  EXPECT_THAT(GetOptionalUInt64Value(table, "bytes_accessed", sum_row),
              Optional(48));
  EXPECT_THAT(GetOptionalUInt64Value(table, "device_flops", sum_row),
              Optional(12));
  EXPECT_THAT(GetOptionalUInt32Value(table, "computational_primitive_bitwidth",
                                     sum_row),
              Optional(0));
  EXPECT_THAT(GetUInt32ListValue(table, "input_bitwidths", sum_row),
              Optional(ElementsAre(32, 32)));
  EXPECT_THAT(GetOptionalUInt64Value(table, "hbm_bytes_read", sum_row),
              Optional(32));
  EXPECT_THAT(GetOptionalUInt64Value(table, "hbm_bytes_write", sum_row),
              Optional(16));

  ASSERT_TRUE(by_op.contains("prod"));
  const int64_t prod_row = by_op.at("prod");
  EXPECT_THAT(GetOptionalUInt64Value(table, "flops", prod_row),
              Optional(Gt(0)));
  EXPECT_THAT(GetOptionalUInt64Value(table, "bytes_accessed", prod_row),
              Optional(48));
  EXPECT_THAT(GetOptionalUInt64Value(table, "device_flops", prod_row),
              Optional(Gt(0)));
  EXPECT_THAT(GetOptionalUInt32Value(table, "computational_primitive_bitwidth",
                                     prod_row),
              Optional(0));
  EXPECT_THAT(GetUInt32ListValue(table, "input_bitwidths", prod_row),
              Optional(ElementsAre(32, 32)));
  EXPECT_THAT(GetOptionalUInt64Value(table, "hbm_bytes_read", prod_row),
              Optional(32));
  EXPECT_THAT(GetOptionalUInt64Value(table, "hbm_bytes_write", prod_row),
              Optional(16));

  ASSERT_TRUE(by_op.contains("conv"));
  const int64_t conv_row = by_op.at("conv");
  EXPECT_THAT(GetOptionalUInt64Value(table, "flops", conv_row),
              Optional(Gt(0)));
  EXPECT_THAT(GetOptionalUInt64Value(table, "bytes_accessed", conv_row),
              Optional(Gt(0)));
  EXPECT_THAT(GetOptionalUInt64Value(table, "device_flops", conv_row),
              Optional(Gt(0)));
  EXPECT_THAT(GetOptionalUInt32Value(table, "computational_primitive_bitwidth",
                                     conv_row),
              Optional(16));
  EXPECT_THAT(GetUInt32ListValue(table, "input_bitwidths", conv_row),
              Optional(ElementsAre(16, 4)));
  EXPECT_THAT(GetOptionalUInt64Value(table, "hbm_bytes_read", conv_row),
              Optional(Gt(0)));
  EXPECT_THAT(GetOptionalUInt64Value(table, "hbm_bytes_write", conv_row),
              Optional(Gt(0)));

  ASSERT_TRUE(by_op.contains("q_sum"));
  const int64_t q_sum_row = by_op.at("q_sum");
  EXPECT_THAT(GetOptionalUInt64Value(table, "flops", q_sum_row), Optional(12));
  EXPECT_THAT(GetOptionalUInt64Value(table, "device_flops", q_sum_row),
              Optional(expected_q_sum_device_flops));
}

TEST(HloOpsGpuCostAnalysisTest, PopulatesGpuCostsViaTablesAndWriter) {
  tensorflow::profiler::XSpace xspace;
  tensorflow::profiler::XPlane* gpu_plane =
      AddDevicePlane(xspace, "/device:GPU:0");
  tensorflow::profiler::SetDeviceCaps(MakeNvidiaCc90Caps(), gpu_plane);
  ASSERT_NO_FATAL_FAILURE(AddHloModuleToXSpace(xspace, kSampleHloProgramId,
                                               kGpuSampleHloModuleText));
  const std::string input_path =
      CreateTempParquetPath("gpu_cost_with_caps.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(WriteXSpaceFile(input_path, xspace));

  // Via XProfEventsDbXSpaceToParquetTables.
  const std::string tables_out =
      CreateTempParquetPath("gpu_cost_tables.parquet");
  XProfEventsDbTableExport table{/*table_name=*/"hlo_ops",
                                 /*output_path=*/tables_out.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/0};
  char* err = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err))
      << (err ? err : "");
  XProfEventsDbFreeString(err);
  EXPECT_EQ(table.record_count, 11);

  const absl::StatusOr<ParquetFileData> tables_parquet =
      ReadParquetFile(tables_out);
  ASSERT_TRUE(tables_parquet.ok()) << tables_parquet.status();
  // CC 9.0 has no native 4-bit FLOP scaling, so q_sum keeps device_flops == 12.
  ASSERT_NO_FATAL_FAILURE(ExpectGpuSampleCosts(
      *tables_parquet->table, /*expected_q_sum_device_flops=*/12));

  // Via XProfEventsDbHloOpsWriter.
  const std::string writer_out =
      CreateTempParquetPath("gpu_cost_writer.parquet");
  ScopedHloOpsWriter writer(XProfEventsDbCreateHloOpsWriter(
      writer_out.c_str(), /*skip_if_empty=*/false, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err));
  ASSERT_NE(writer, nullptr) << (err ? err : "");
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      input_path.c_str(), /*tables=*/nullptr, /*num_tables=*/0, writer.get(),
      /*batch_size=*/0, /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err))
      << (err ? err : "");
  uint64_t writer_count = 0;
  ASSERT_TRUE(
      XProfEventsDbFinalizeHloOpsWriter(writer.get(), &writer_count, &err))
      << (err ? err : "");
  XProfEventsDbFreeString(err);
  EXPECT_EQ(writer_count, 11);

  const absl::StatusOr<ParquetFileData> writer_parquet =
      ReadParquetFile(writer_out);
  ASSERT_TRUE(writer_parquet.ok()) << writer_parquet.status();
  ASSERT_NO_FATAL_FAILURE(ExpectGpuSampleCosts(
      *writer_parquet->table, /*expected_q_sum_device_flops=*/12));
}

TEST(HloOpsGpuCostAnalysisTest, GpuPlaneWithoutDeviceCapsFallsBackCleanly) {
  tensorflow::profiler::XSpace xspace;
  AddDevicePlane(xspace, "/device:GPU:0");
  ASSERT_NO_FATAL_FAILURE(AddHloModuleToXSpace(xspace, kSampleHloProgramId,
                                               kGpuSampleHloModuleText));
  const std::string input_path =
      CreateTempParquetPath("gpu_cost_no_caps.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(WriteXSpaceFile(input_path, xspace));

  const std::string output_path =
      CreateTempParquetPath("gpu_cost_no_caps.parquet");
  XProfEventsDbTableExport table{/*table_name=*/"hlo_ops",
                                 /*output_path=*/output_path.c_str(),
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/0};
  char* err = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err))
      << (err ? err : "");
  XProfEventsDbFreeString(err);

  const absl::StatusOr<ParquetFileData> parquet = ReadParquetFile(output_path);
  ASSERT_TRUE(parquet.ok()) << parquet.status();
  // Without device caps, 4-bit ops fall back to a 4x FLOP ratio (12 -> 3).
  ASSERT_NO_FATAL_FAILURE(
      ExpectGpuSampleCosts(*parquet->table, /*expected_q_sum_device_flops=*/3));
}

TEST(HloOpsGpuCostAnalysisTest, NonGpuPlanesLeaveCostColumnsUnset) {
  for (absl::string_view plane_name : {"/host:CPU", "/device:TPU:0"}) {
    SCOPED_TRACE(plane_name);
    tensorflow::profiler::XSpace xspace;
    AddDevicePlane(xspace, plane_name);
    ASSERT_NO_FATAL_FAILURE(AddHloModuleToXSpace(xspace, kSampleHloProgramId,
                                                 kSampleHloModuleText));
    const std::string tag = (plane_name == "/host:CPU") ? "cpu" : "tpu";
    const std::string input_path =
        CreateTempParquetPath(absl::StrCat("non_gpu_", tag, ".xplane.pb"));
    const std::string output_path =
        CreateTempParquetPath(absl::StrCat("non_gpu_", tag, ".parquet"));
    ASSERT_NO_FATAL_FAILURE(WriteXSpaceFile(input_path, xspace));

    XProfEventsDbTableExport table{/*table_name=*/"hlo_ops",
                                   /*output_path=*/output_path.c_str(),
                                   /*skip_if_empty=*/false,
                                   /*record_count=*/0};
    char* err = nullptr;
    ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
        input_path.c_str(), &table, /*num_tables=*/1, /*batch_size=*/0,
        /*compression_type=*/nullptr, /*compression_level=*/-1,
        /*max_record_count=*/0, &err))
        << (err ? err : "");
    XProfEventsDbFreeString(err);
    EXPECT_EQ(table.record_count, 4);

    const absl::StatusOr<ParquetFileData> parquet =
        ReadParquetFile(output_path);
    ASSERT_TRUE(parquet.ok()) << parquet.status();
    for (int64_t row = 0; row < parquet->table->num_rows(); ++row) {
      ASSERT_NO_FATAL_FAILURE(
          ExpectRowHasAllCostColumnsNull(*parquet->table, row));
    }
  }
}

TEST(HloOpsGpuCostAnalysisTest, MixedMultiHostWriterEvaluatesPerXSpace) {
  tensorflow::profiler::XSpace cpu_xspace;
  AddDevicePlane(cpu_xspace, "/host:CPU");
  ASSERT_NO_FATAL_FAILURE(
      AddHloModuleToXSpace(cpu_xspace, /*program_id=*/1, kSampleHloModuleText));
  const std::string cpu_path =
      CreateTempParquetPath("mixed_host_cpu.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(WriteXSpaceFile(cpu_path, cpu_xspace));

  tensorflow::profiler::XSpace gpu_xspace;
  tensorflow::profiler::SetDeviceCaps(
      MakeNvidiaCc90Caps(), AddDevicePlane(gpu_xspace, "/device:GPU:0"));
  ASSERT_NO_FATAL_FAILURE(
      AddHloModuleToXSpace(gpu_xspace, /*program_id=*/2, kSampleHloModuleText));
  const std::string gpu_path =
      CreateTempParquetPath("mixed_host_gpu.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(WriteXSpaceFile(gpu_path, gpu_xspace));

  const std::string output_path =
      CreateTempParquetPath("mixed_host_writer.parquet");
  char* err = nullptr;
  ScopedHloOpsWriter writer(XProfEventsDbCreateHloOpsWriter(
      output_path.c_str(), /*skip_if_empty=*/false, /*batch_size=*/0,
      /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err));
  ASSERT_NE(writer, nullptr) << (err ? err : "");
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      cpu_path.c_str(), /*tables=*/nullptr, /*num_tables=*/0, writer.get(),
      /*batch_size=*/0, /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err))
      << (err ? err : "");
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      gpu_path.c_str(), /*tables=*/nullptr, /*num_tables=*/0, writer.get(),
      /*batch_size=*/0, /*compression_type=*/nullptr, /*compression_level=*/-1,
      /*max_record_count=*/0, &err))
      << (err ? err : "");
  uint64_t count = 0;
  ASSERT_TRUE(XProfEventsDbFinalizeHloOpsWriter(writer.get(), &count, &err))
      << (err ? err : "");
  XProfEventsDbFreeString(err);
  EXPECT_EQ(count, 8);

  const absl::StatusOr<ParquetFileData> parquet = ReadParquetFile(output_path);
  ASSERT_TRUE(parquet.ok()) << parquet.status();
  const arrow::Table& table = *parquet->table;
  int cpu_rows = 0;
  int gpu_rows = 0;
  for (int64_t row = 0; row < table.num_rows(); ++row) {
    const uint64_t module_id = GetUInt64Value(table, "module_id", row);
    if (module_id == 1) {
      ++cpu_rows;
      ASSERT_NO_FATAL_FAILURE(ExpectRowHasAllCostColumnsNull(table, row));
    } else {
      ASSERT_EQ(module_id, 2);
      ++gpu_rows;
      if (GetStringValue(table, "op_name", row) == "sum") {
        EXPECT_THAT(GetOptionalUInt64Value(table, "flops", row), Optional(12));
        EXPECT_THAT(GetOptionalUInt64Value(table, "bytes_accessed", row),
                    Optional(48));
      }
      for (std::string_view col_name : kNonGpuMemoryCostColumns) {
        EXPECT_EQ(GetOptionalUInt64Value(table, std::string(col_name), row),
                  std::nullopt);
      }
    }
  }
  EXPECT_EQ(cpu_rows, 4);
  EXPECT_EQ(gpu_rows, 4);
}

TEST(HloOpsGpuCostAnalysisTest, CombinedGpuExportLeavesEventsByteIdentical) {
  tensorflow::profiler::XSpace xspace;
  tensorflow::profiler::XPlane* gpu_plane =
      AddDevicePlane(xspace, "/device:GPU:0");
  tensorflow::profiler::SetDeviceCaps(MakeNvidiaCc90Caps(), gpu_plane);
  tsl::profiler::XPlaneBuilder gpu_builder(gpu_plane);
  tsl::profiler::XLineBuilder stream = gpu_builder.GetOrCreateLine(1);
  stream.SetName("Stream #1");
  tsl::profiler::XEventBuilder kernel =
      stream.AddEvent(*gpu_builder.GetOrCreateEventMetadata("kernel_add"));
  kernel.SetOffsetPs(2000000);
  kernel.SetDurationPs(1000000);
  ASSERT_NO_FATAL_FAILURE(
      AddHloModuleToXSpace(xspace, kSampleHloProgramId, kSampleHloModuleText));

  const std::string input_path =
      CreateTempParquetPath("gpu_events_indep.xplane.pb");
  ASSERT_NO_FATAL_FAILURE(WriteXSpaceFile(input_path, xspace));

  const std::string solo_events_path =
      CreateTempParquetPath("gpu_events_solo.parquet");
  XProfEventsDbTableExport solo_events{/*table_name=*/"events",
                                       /*output_path=*/solo_events_path.c_str(),
                                       /*skip_if_empty=*/false,
                                       /*record_count=*/0};
  char* err = nullptr;
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), &solo_events, /*num_tables=*/1, /*batch_size=*/0,
      /*compression_type=*/"UNCOMPRESSED", /*compression_level=*/-1,
      /*max_record_count=*/0, &err))
      << (err ? err : "");
  XProfEventsDbFreeString(err);
  EXPECT_GT(solo_events.record_count, 0);

  const std::string combined_events_path =
      CreateTempParquetPath("gpu_events_combined.parquet");
  const std::string combined_hlo_path =
      CreateTempParquetPath("gpu_hlo_combined.parquet");
  std::array<XProfEventsDbTableExport, 2> combined = {{
      {/*table_name=*/"events", /*output_path=*/combined_events_path.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/0},
      {/*table_name=*/"hlo_ops", /*output_path=*/combined_hlo_path.c_str(),
       /*skip_if_empty=*/false, /*record_count=*/0},
  }};
  ASSERT_TRUE(XProfEventsDbXSpaceToParquetTables(
      input_path.c_str(), combined.data(),
      static_cast<uint32_t>(combined.size()), /*batch_size=*/0,
      /*compression_type=*/"UNCOMPRESSED", /*compression_level=*/-1,
      /*max_record_count=*/0, &err))
      << (err ? err : "");
  XProfEventsDbFreeString(err);

  EXPECT_EQ(combined[0].record_count, solo_events.record_count);
  EXPECT_EQ(combined[1].record_count, 4);
  EXPECT_EQ(ReadBinaryFile(combined_events_path),
            ReadBinaryFile(solo_events_path));
}

}  // namespace
