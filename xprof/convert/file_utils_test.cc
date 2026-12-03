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

#include "xprof/convert/file_utils.h"

#include <cstdint>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/file_utils_gcs.h"
#include "xprof/convert/storage_client_interface.h"
#include "xprof/convert/xprof_thread_pool_executor.h"

namespace xprof {
namespace {

using ::testing::Eq;
using ::testing::Return;
using ::xprof::internal::ParseGcsPath;
using ::xprof::internal::ReadBinaryProtoWithClient;
using ::xprof::internal::WriteBinaryProtoWithClient;

class MockStorageClient : public internal::StorageClientInterface {
 public:
  MOCK_METHOD(absl::StatusOr<std::uint64_t>, GetObjectSize,
              (absl::string_view bucket, absl::string_view object), (override));
  MOCK_METHOD(absl::StatusOr<std::string>, ReadObject,
              (absl::string_view bucket, absl::string_view object,
               std::uint64_t start, std::uint64_t end),
              (override));
  MOCK_METHOD(absl::Status, WriteObject,
              (absl::string_view bucket, absl::string_view object,
               absl::string_view contents),
              (override));
};

TEST(FileUtilsTest, ParseGcsPath_GsPrefix) {
  std::string bucket;
  std::string object;
  TF_EXPECT_OK(
      ParseGcsPath("gs://my-bucket/path/to/object.hlo", bucket, object));
  EXPECT_THAT(bucket, Eq("my-bucket"));
  EXPECT_THAT(object, Eq("path/to/object.hlo"));
}

TEST(FileUtilsTest, ParseGcsPath_BigstorePrefix) {
  std::string bucket;
  std::string object;
  TF_EXPECT_OK(
      ParseGcsPath("/bigstore/my-bucket/path/to/object.hlo", bucket, object));
  EXPECT_THAT(bucket, Eq("my-bucket"));
  EXPECT_THAT(object, Eq("path/to/object.hlo"));
}

TEST(FileUtilsTest, ParseGcsPath_Invalid) {
  std::string bucket;
  std::string object;
  EXPECT_FALSE(ParseGcsPath("s3://my-bucket/object", bucket, object).ok());
  EXPECT_FALSE(ParseGcsPath("gs://my-bucket", bucket, object).ok());
  EXPECT_FALSE(ParseGcsPath("gs:///object", bucket, object).ok());
}

TEST(FileUtilsTest, ReadBinaryProtoWithClient_Success) {
  MockStorageClient client;
  constexpr absl::string_view kContent = "XSpace content";

  EXPECT_CALL(client, GetObjectSize("bucket", "object"))
      .WillOnce(Return(kContent.size()));

  EXPECT_CALL(client, ReadObject("bucket", "object", 0, kContent.size()))
      .WillOnce(Return(std::string(kContent)));

  tensorflow::profiler::XSpace xspace;
  const absl::Status status =
      ReadBinaryProtoWithClient(client, "gs://bucket/object", &xspace);
  // Expect kDataLoss because "XSpace content" is not a valid serialized proto.
  EXPECT_THAT(status.code(), Eq(absl::StatusCode::kDataLoss));
}

TEST(FileUtilsTest, WriteBinaryProtoWithClient_Success) {
  MockStorageClient client;
  tensorflow::profiler::XSpace xspace;
  xspace.add_hostnames("test-host");

  std::string expected_contents;
  xspace.SerializeToString(&expected_contents);

  EXPECT_CALL(client, WriteObject("bucket", "object", expected_contents))
      .WillOnce(Return(absl::OkStatus()));

  TF_EXPECT_OK(
      WriteBinaryProtoWithClient(client, "gs://bucket/object", xspace));
}

TEST(FileUtilsTest, ConcurrentLocalWriteAndReadBinaryProtoAndRollback) {
  tsl::Env* env = tsl::Env::Default();
  std::string base_dir = tsl::io::JoinPath(
      testing::TempDir(),
      "file_utils_concurrent_" + std::to_string(env->NowMicros()));
  TF_ASSERT_OK(env->RecursivelyCreateDir(base_dir));

  std::string target_pb = tsl::io::JoinPath(base_dir, "cache.pb");
  constexpr int kNumThreads = 8;
  std::vector<absl::Status> statuses(kNumThreads);
  {
    tensorflow::profiler::XprofThreadPoolExecutor executor(
        "ConcurrentWriteProto", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      executor.Execute([&target_pb, &statuses, t]() {
        tensorflow::profiler::XSpace xspace;
        xspace.add_hostnames("host-" + std::to_string(t));
        statuses[t] = WriteBinaryProto(target_pb, xspace);
      });
    }
    executor.JoinAll();
  }
  for (int t = 0; t < kNumThreads; ++t) {
    TF_EXPECT_OK(statuses[t]);
  }
  tensorflow::profiler::XSpace loaded;
  TF_EXPECT_OK(ReadBinaryProto(target_pb, &loaded));
  EXPECT_EQ(loaded.hostnames_size(), 1);

  std::string dir_collision = tsl::io::JoinPath(base_dir, "dir_target.pb");
  std::string nested_file = tsl::io::JoinPath(dir_collision, "keep.txt");
  TF_ASSERT_OK(env->RecursivelyCreateDir(dir_collision));
  TF_ASSERT_OK(tsl::WriteStringToFile(env, nested_file, "occupied"));
  tensorflow::profiler::XSpace xspace;
  xspace.add_hostnames("fail-rename");
  EXPECT_FALSE(WriteBinaryProto(dir_collision, xspace).ok());

  std::vector<std::string> children;
  TF_ASSERT_OK(env->GetChildren(base_dir, &children));
  for (const std::string& child : children) {
    EXPECT_EQ(child.find(".tmp."), std::string::npos) << child;
  }
}

TEST(FileUtilsTest, IsSafeFilenameComponentValidatesSegments) {
  const std::vector<std::string> valid_names = {
      "jit_add(3326385976583000095)",
      "host-0.prod",
      "..leading_dots",
      "run_2026-11-20_09:00:00",
      "9:00:00",
      "1:jit_add",
      "::main",
  };
  for (const std::string& name : valid_names) {
    SCOPED_TRACE(name);
    EXPECT_TRUE(IsSafeFilenameComponent(name));
  }

  const std::vector<std::string> invalid_names = {
      "",   ".",  "..", "../victim", "sub/mod", "sub\\mod",
      "C:", "c:", "z:", "C:mod",     "c:mod",   std::string("mod\0evil", 8),
  };
  for (const std::string& name : invalid_names) {
    SCOPED_TRACE(name);
    EXPECT_FALSE(IsSafeFilenameComponent(name));
  }
}

TEST(FileUtilsTest, SanitizeFilesystemStatusPreservesCodeAndOmitsPaths) {
  using ::absl_testing::IsOk;
  using ::absl_testing::StatusIs;
  using ::testing::AllOf;
  using ::testing::HasSubstr;
  using ::testing::Not;

  EXPECT_THAT(
      SanitizeFilesystemStatus(absl::OkStatus(), "Not found.", "Read failed."),
      IsOk());

  EXPECT_THAT(SanitizeFilesystemStatus(
                  absl::NotFoundError("/secret/run_dir/mod.pb: No such file"),
                  "Proto file not found.", "Failed to read proto."),
              StatusIs(absl::StatusCode::kNotFound,
                       AllOf(Eq("Proto file not found."),
                             Not(HasSubstr("/secret/run_dir")))));

  EXPECT_THAT(SanitizeFilesystemStatus(
                  absl::DataLossError("Can't parse /secret/run_dir/mod.pb"),
                  "Proto file not found.", "Failed to read proto."),
              StatusIs(absl::StatusCode::kDataLoss,
                       AllOf(Eq("Failed to read proto."),
                             Not(HasSubstr("/secret/run_dir")))));

  EXPECT_THAT(
      SanitizeFilesystemStatus(
          absl::PermissionDeniedError("/secret/run_dir: permission denied"),
          "Proto file not found.", "Failed to read proto."),
      StatusIs(absl::StatusCode::kPermissionDenied,
               AllOf(Eq("Failed to read proto."),
                     Not(HasSubstr("/secret/run_dir")))));
}

TEST(FileUtilsTest, SanitizeFilesystemStatusSingleMessageOverload) {
  using ::absl_testing::IsOk;
  using ::absl_testing::StatusIs;
  using ::testing::AllOf;
  using ::testing::HasSubstr;
  using ::testing::Not;

  EXPECT_THAT(SanitizeFilesystemStatus(absl::OkStatus(), "Write failed."),
              IsOk());

  EXPECT_THAT(SanitizeFilesystemStatus(
                  absl::NotFoundError("/secret/run_dir/out.pb: No such file"),
                  "Failed to write proto."),
              StatusIs(absl::StatusCode::kNotFound,
                       AllOf(Eq("Failed to write proto."),
                             Not(HasSubstr("/secret/run_dir")))));

  EXPECT_THAT(
      SanitizeFilesystemStatus(
          absl::PermissionDeniedError("/secret/run_dir: permission denied"),
          "Failed to write proto."),
      StatusIs(absl::StatusCode::kPermissionDenied,
               AllOf(Eq("Failed to write proto."),
                     Not(HasSubstr("/secret/run_dir")))));
}

}  // namespace
}  // namespace xprof
