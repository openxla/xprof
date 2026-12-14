/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

#ifndef XPROF_PYWRAP_PROFILER_PLUGIN_IMPL_H_
#define XPROF_PYWRAP_PROFILER_PLUGIN_IMPL_H_

#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/platform/types.h"
#include "xprof/convert/tool_options.h"

namespace xprof {
namespace pywrap {

// Starts the process-wide gRPC worker server on the first call; subsequent
// calls are no-ops. When `XPROF_WORKER_LOGDIR` is unset and `logdir` is a
// valid root directory, registers `logdir` in the process-wide allowlist so
// subsequent dynamic session directories remain accessible; invalid `logdir`
// values (such as "/"), scheme-wide "gs://", or explicit `logdir` overrides
// when `XPROF_WORKER_LOGDIR` is set are enforced as the server's sole allowed
// root. `XPROF_WORKER_HOST` overrides the default `127.0.0.1` bind address.
void StartGrpcServer(int port, int max_concurrent_requests,
                     absl::string_view logdir = "");

absl::Status Monitor(const char* service_addr, int duration_ms,
                     int monitoring_level, bool display_timestamp,
                     tsl::string* result);

absl::Status StartContinuousProfiling(
    const char* service_addr,
    const tensorflow::profiler::ToolOptions& tool_options);

absl::Status StopContinuousProfiling(const char* service_addr);

absl::Status GetSnapshot(const char* service_addr, const char* logdir);

// Result of converting XSpace inputs to tool data, carrying a canonical status
// code so callers can distinguish client errors from internal failures.
//
// Callers must check `ok()` before treating `data` as a tool payload:
//   - When `ok()` is true (`status_code == kOk`), `data` holds the serialized
//     tool output.
//   - When `ok()` is false (`status_code != kOk`), `data` is not a valid tool
//     payload: it holds the converter's error message when tool conversion
//     fails, or is empty when session snapshot creation or XSpace parsing
//     fails.
struct ToolDataResult {
  std::string data;
  absl::StatusCode status_code = absl::StatusCode::kOk;

  bool ok() const { return status_code == absl::StatusCode::kOk; }
};

absl::StatusOr<std::pair<std::string, bool>> XSpaceToToolsData(
    std::vector<std::string> xspace_paths, const std::string& tool_name,
    const tensorflow::profiler::ToolOptions& tool_options);

// Converts XSpace files at `xspace_paths` into tool data for `tool_name`.
//
// Errors are reported through two distinct channels (callers must check both
// the outer `StatusOr::ok()` and `result->ok()`):
//   - Non-OK outer `absl::StatusOr`: infrastructure/setup failure such as
//     `ClearCacheFiles()` failing (translated to a C API error string and a
//     Python `ToolDataError`).
//   - OK outer `StatusOr` with non-OK `ToolDataResult::status_code`: session
//     snapshot creation failed (`data` is empty) or tool conversion failed
//     (`data` holds the converter's error message). In the C/Python wrappers
//     this maps to `success=false` while still returning `data` and
//     `status_code`.
absl::StatusOr<ToolDataResult> XSpaceToToolsDataWithStatus(
    std::vector<std::string> xspace_paths, const std::string& tool_name,
    const tensorflow::profiler::ToolOptions& tool_options);

absl::StatusOr<std::pair<std::string, bool>> XSpaceToToolsDataFromByteString(
    std::vector<std::string> xspace_strings,
    std::vector<std::string> xspace_paths, const std::string& tool_name,
    const tensorflow::profiler::ToolOptions& tool_options);

// Converts serialized XSpace byte strings into tool data for `tool_name`.
//
// Uses the same two error channels as `XSpaceToToolsDataWithStatus` (callers
// must check both outer `StatusOr::ok()` and `result->ok()`):
//   - Non-OK outer `absl::StatusOr`: infrastructure/setup failure such as
//     `ClearCacheFiles()` failing (translated to a C API error string and a
//     Python `ToolDataError`).
//   - OK outer `StatusOr` with non-OK `ToolDataResult::status_code`: XSpace
//     parsing or session snapshot creation failed (`data` is empty, with
//     `kInvalidArgument` on parse failure), or tool conversion failed (`data`
//     holds the converter's error message).
absl::StatusOr<ToolDataResult> XSpaceToToolsDataFromByteStringWithStatus(
    std::vector<std::string> xspace_strings,
    std::vector<std::string> xspace_paths, const std::string& tool_name,
    const tensorflow::profiler::ToolOptions& tool_options);

}  // namespace pywrap
}  // namespace xprof

#endif  // XPROF_PYWRAP_PROFILER_PLUGIN_IMPL_H_
