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

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>

#include "absl/base/no_destructor.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "tsl/platform/protobuf.h"
#include "xprof/convert/file_utils_gcs.h"
#include "xprof/convert/storage_client_interface.h"

namespace xprof {

namespace {

// Maximum size for a proto: 2 GiB - 1 bytes.
constexpr int64_t kMaxProtoSize = std::numeric_limits<int>::max();

absl::Mutex& GetProtoCacheStripeMutex(absl::string_view fname) {
  static absl::NoDestructor<std::array<absl::Mutex, 64>> stripes;
  return (*stripes)[std::hash<absl::string_view>{}(fname) % stripes->size()];
}

}  // namespace

namespace internal {

absl::Status ParseGcsPath(absl::string_view fname, std::string& bucket,
                          std::string& object) {
  absl::string_view path = fname;
  constexpr absl::string_view kGcsPrefix = "gs://";
  constexpr absl::string_view kBigstorePrefix = "/bigstore/";

  if (absl::StartsWith(path, kGcsPrefix)) {
    path = absl::StripPrefix(path, kGcsPrefix);
  } else if (absl::StartsWith(path, kBigstorePrefix)) {
    path = absl::StripPrefix(path, kBigstorePrefix);
  } else {
    return absl::InvalidArgumentError(absl::StrCat(
        "GCS path must start with 'gs://' or '/bigstore/': ", fname));
  }

  const size_t slash_pos = path.find('/');
  if (slash_pos == absl::string_view::npos || slash_pos == 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("GCS path doesn't contain a bucket name: ", fname));
  }
  bucket = std::string(path.substr(0, slash_pos));
  object = std::string(path.substr(slash_pos + 1));
  if (object.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("GCS path doesn't contain an object name: ", fname));
  }
  return absl::OkStatus();
}

absl::Status ReadBinaryProtoWithClient(StorageClientInterface& client,
                                       absl::string_view fname,
                                       tsl::protobuf::MessageLite* proto) {
  std::string bucket;
  std::string object;
  TF_RETURN_IF_ERROR(ParseGcsPath(fname, bucket, object));

  // Get object size.
  const absl::StatusOr<std::uint64_t> size =
      client.GetObjectSize(bucket, object);
  if (!size.ok()) {
    return absl::NotFoundError(
        absl::StrCat("Failed to get GCS metadata: ", size.status().message()));
  }

  const std::uint64_t total_size = *size;
  if (total_size == 0) {
    proto->Clear();
    return absl::OkStatus();
  }

  if (total_size > static_cast<std::uint64_t>(kMaxProtoSize)) {
    return absl::FailedPreconditionError(
        absl::StrCat("File too large for a proto: ", total_size));
  }

  const absl::Time start_download = absl::Now();
  TF_ASSIGN_OR_RETURN(std::string contents,
                      client.ReadObject(bucket, object, 0, total_size));
  const absl::Time end_download = absl::Now();
  VLOG(1) << "Download from GCS took: " << end_download - start_download;

  const absl::Time start_parse = absl::Now();
  if (!proto->ParseFromString(contents)) {
    return absl::DataLossError(
        absl::StrCat("Can't parse ", fname, " as binary proto"));
  }
  const absl::Time end_parse = absl::Now();
  VLOG(1) << "Protobuf parsing took: " << end_parse - start_parse;

  return absl::OkStatus();
}

absl::Status WriteBinaryProtoWithClient(
    StorageClientInterface& client, absl::string_view fname,
    const tsl::protobuf::MessageLite& proto) {
  std::string bucket;
  std::string object;
  TF_RETURN_IF_ERROR(ParseGcsPath(fname, bucket, object));

  std::string contents;
  const absl::Time start_serialize = absl::Now();
  if (!proto.SerializeToString(&contents)) {
    return absl::InternalError(
        absl::StrCat("Failed to serialize proto to string for ", fname));
  }
  const absl::Time end_serialize = absl::Now();
  LOG(INFO) << "Proto serialization took: " << end_serialize - start_serialize;

  const absl::Time start_upload = absl::Now();
  TF_RETURN_IF_ERROR(client.WriteObject(bucket, object, contents));
  const absl::Time end_upload = absl::Now();
  LOG(INFO) << "Upload to GCS took: " << end_upload - start_upload;
  return absl::OkStatus();
}

}  // namespace internal

absl::Status ReadBinaryProto(absl::string_view fname,
                             tsl::protobuf::MessageLite* proto) {
  if (absl::StartsWith(fname, "gs://") ||
      absl::StartsWith(fname, "/bigstore/")) {
    return internal::ReadBinaryProtoWithClient(internal::GetDefaultGcsClient(),
                                               fname, proto);
  }

#ifdef _WIN32
  absl::ReaderMutexLock lock(GetProtoCacheStripeMutex(fname));
#endif
  return tsl::ReadBinaryProto(tsl::Env::Default(), std::string(fname), proto);
}

absl::Status WriteBinaryProto(absl::string_view fname,
                              const tsl::protobuf::MessageLite& proto) {
  if (absl::StartsWith(fname, "gs://") ||
      absl::StartsWith(fname, "/bigstore/")) {
    std::string gcs_path = std::string(fname);
    if (absl::StartsWith(fname, "/bigstore/")) {
      gcs_path = absl::StrCat("gs://", absl::StripPrefix(fname, "/bigstore/"));
    }
    return internal::WriteBinaryProtoWithClient(internal::GetDefaultGcsClient(),
                                                gcs_path, proto);
  }

  tsl::Env* env = tsl::Env::Default();
  static const uint64_t proc_salt =
      static_cast<uint64_t>(env->NowNanos()) ^
      reinterpret_cast<uintptr_t>(&proc_salt);
  static std::atomic<uint64_t> tmp_seq{0};
  const std::string tmp_fname = absl::StrCat(
      fname, ".tmp.", env->GetProcessId(), ".", absl::Hex(proc_salt), ".",
      env->NowMicros(), ".", tmp_seq.fetch_add(1, std::memory_order_relaxed));
  absl::Status write_status = tsl::WriteBinaryProto(env, tmp_fname, proto);
  if (!write_status.ok()) {
    env->DeleteFile(tmp_fname).IgnoreError();
    return write_status;
  }
  absl::Status rename_status;
  {
    absl::WriterMutexLock lock(GetProtoCacheStripeMutex(fname));
    rename_status = env->RenameFile(tmp_fname, std::string(fname));
  }
  if (!rename_status.ok()) {
    env->DeleteFile(tmp_fname).IgnoreError();
    return rename_status;
  }
  return absl::OkStatus();
}

// Keep in sync with _is_safe_filename_component in profile_plugin.py.
bool IsSafeFilenameComponent(absl::string_view name) {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  if (name.size() >= 2 &&
      absl::ascii_isalpha(static_cast<unsigned char>(name[0])) &&
      name[1] == ':') {
    return false;
  }
  for (const char ch : name) {
    if (ch == '/' || ch == '\\' || ch == '\0') {
      return false;
    }
  }
  return true;
}

absl::Status SanitizeFilesystemStatus(const absl::Status& status,
                                      absl::string_view not_found_message,
                                      absl::string_view generic_message) {
  if (status.ok()) {
    return status;
  }
  if (absl::IsNotFound(status)) {
    VLOG(1) << not_found_message << " Detail: " << status;
    return absl::NotFoundError(not_found_message);
  }
  LOG(WARNING) << generic_message << " Detail: " << status;
  return absl::Status(status.code(), generic_message);
}

absl::Status SanitizeFilesystemStatus(const absl::Status& status,
                                      absl::string_view generic_message) {
  return SanitizeFilesystemStatus(status, generic_message, generic_message);
}

}  // namespace xprof
