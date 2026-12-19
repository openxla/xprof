/* Copyright 2025 The OpenXLA Authors. All Rights Reserved.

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

#ifndef THIRD_PARTY_XPROF_CONVERT_PROFILE_PROCESSOR_H_
#define THIRD_PARTY_XPROF_CONVERT_PROFILE_PROCESSOR_H_

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"

namespace xprof {

class ProfileProcessor {
 public:
  using StreamWriter =
      std::function<void(absl::string_view, absl::string_view)>;

  virtual ~ProfileProcessor() = default;

  // Returns true if this processor supports progressive streaming via
  // StreamWriter when the `stream=true` option is set.
  virtual bool SupportsStreaming() const { return false; }

  // Registers an optional callback for progressively streaming partial HTTP
  // response chunks during ProcessSession().
  //
  // Contract:
  // - All or nothing: once EmitStreamingChunk() succeeds at least once
  //   (HasStreamedResponse() == true), the caller skips GetData() and uses
  //   StreamedContentType().
  // - Threading and lifetime: `writer` may block on I/O and is not
  //   thread safe. Calls to EmitStreamingChunk() must be serialized by the
  //   processor, must complete before ProcessSession() returns, and each
  //   chunk must be a complete, self delimiting frame.
  void SetStreamWriter(StreamWriter writer) {
    stream_writer_ = std::move(writer);
  }
  bool HasStreamedResponse() const { return streamed_response_; }
  const std::string& StreamedContentType() const {
    return streamed_content_type_;
  }

  // Processes a single host's XSpace data and returns the path to the output
  // file.
  // TODO(subhamsoni): Remove this overload once all processors are migrated to
  // the new Map overload.
  virtual absl::StatusOr<std::string> Map(const std::string& xspace_path) {
    return absl::UnimplementedError("Map not implemented");
  }

  // Processes a single host's XSpace data and returns the path to the output
  // file.
  virtual absl::StatusOr<std::string> Map(
      const tensorflow::profiler::SessionSnapshot& session_snapshot,
      const std::string& hostname,
      const tensorflow::profiler::XSpace& xspace) = 0;

  // Combines the results from multiple Map calls.
  virtual absl::Status Reduce(
      const tensorflow::profiler::SessionSnapshot& session_snapshot,
      const std::vector<std::string>& map_output_files) = 0;

  // Indicates whether this tool can be distributed across multiple workers.
  virtual bool ShouldUseWorkerService(
      const tensorflow::profiler::SessionSnapshot& session_snapshot,
      const tensorflow::profiler::ToolOptions& options) const {
    return false;
  }

  // Processes the entire session at once, without map/reduce.
  virtual absl::Status ProcessSession(
      const tensorflow::profiler::SessionSnapshot& session_snapshot,
      const tensorflow::profiler::ToolOptions& options) {
    return absl::UnimplementedError("ProcessSession not implemented");
  }

  // Sets the final output data and content type.
  void SetOutput(absl::string_view data, absl::string_view content_type) {
    data_ = data;
    content_type_ = content_type;
  }

  const std::string& GetData() const { return data_; }
  const std::string& GetContentType() const { return content_type_; }

 protected:
  // Emits a single non empty streaming frame via the registered StreamWriter.
  // Returns false if no StreamWriter is registered or if `data` is empty.
  // All chunks emitted during a session must use the same `content_type`.
  bool EmitStreamingChunk(absl::string_view data,
                          absl::string_view content_type) {
    if (!stream_writer_ || data.empty()) {
      return false;
    }
    if (streamed_response_) {
      DCHECK_EQ(content_type, streamed_content_type_);
    } else {
      streamed_response_ = true;
      streamed_content_type_ = std::string(content_type);
    }
    stream_writer_(data, content_type);
    return true;
  }

  std::string data_;
  std::string content_type_;

 private:
  StreamWriter stream_writer_;
  bool streamed_response_ = false;
  std::string streamed_content_type_ = "application/octet-stream";
};

}  // namespace xprof

#endif  // THIRD_PARTY_XPROF_CONVERT_PROFILE_PROCESSOR_H_
