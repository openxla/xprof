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

#ifndef THIRD_PARTY_XPROF_CONVERT_FILE_UTILS_H_
#define THIRD_PARTY_XPROF_CONVERT_FILE_UTILS_H_

#include "absl/strings/string_view.h"
#include "absl/status/status.h"
#include "tsl/platform/protobuf.h"

namespace xprof {

// Reads a binary proto from a file path. Supports local and GCS paths.
absl::Status ReadBinaryProto(absl::string_view fname,
                             tsl::protobuf::MessageLite* proto);

// Writes a binary proto to a file path. Supports local and GCS paths.
absl::Status WriteBinaryProto(absl::string_view fname,
                              const tsl::protobuf::MessageLite& proto);

// Returns true if `name` is a single safe filename component without path
// traversal, separators, Windows drive prefixes, or NUL bytes.
bool IsSafeFilenameComponent(absl::string_view name);

// Logs the underlying filesystem error server-side and returns a sanitized
// status that preserves `status.code()` without disclosing server directory
// paths to callers. Returns `status` unchanged if it is OK.
absl::Status SanitizeFilesystemStatus(const absl::Status& status,
                                      absl::string_view not_found_message,
                                      absl::string_view generic_message);

// Convenience overload that uses `generic_message` for all non-OK statuses.
absl::Status SanitizeFilesystemStatus(const absl::Status& status,
                                      absl::string_view generic_message);

}  // namespace xprof

#endif  // THIRD_PARTY_XPROF_CONVERT_FILE_UTILS_H_
