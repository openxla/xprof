/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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
#ifndef XPROF_CONVERT_URL_UTILS_H_
#define XPROF_CONVERT_URL_UTILS_H_

#include <cstdint>
#include <string>

#include "absl/strings/string_view.h"
#include "google/protobuf/repeated_field.h"

namespace tensorflow {
namespace profiler {

// Wraps `url` and `text` in an HTML anchor tag with `rel="noopener noreferrer"`
// via `AnchorElementWithNoopener`. Returns `""` when `url` is empty so callers
// passing an unavailable trace URL (such as from `GenerateTraceViewerUrl`) emit
// a blank cell rather than plain unlinked text, whereas non-empty unsafe URLs
// degrade to HTML-escaped `text`.
std::string Linkify(absl::string_view url, absl::string_view text);

// Generates a trace viewer URL for inference profile, or `""` when no URL can
// be constructed (for example when `xprof_session_id` is empty or unsupported
// in the current build).
std::string GenerateTraceViewerUrl(
    absl::string_view xprof_session_id, int64_t main_id, int32_t host_index,
    const google::protobuf::RepeatedField<int64_t>& related_ids);

}  // namespace profiler
}  // namespace tensorflow

#endif  // XPROF_CONVERT_URL_UTILS_H_
