/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#ifndef XPROF_UTILS_HTML_UTILS_H_
#define XPROF_UTILS_HTML_UTILS_H_

#include <string>

#include "absl/strings/string_view.h"

namespace tensorflow {
namespace profiler {

// Escapes HTML metacharacters (&, ", ', <, >) for safe insertion into HTML text
// or quoted attributes.
std::string EscapeHtml(absl::string_view input);

// Returns true if `url` is a safe http://, https://, or relative URL without
// whitespace padding, control characters, or protocol-relative/backslash
// prefixes.
bool IsSafeUrl(absl::string_view url);

// Creates an HTML anchor tag linking `url` with `text` when `IsSafeUrl(url)`
// holds (taking raw, unescaped inputs and HTML-escaping both), or
// HTML-escaped `text` otherwise.
std::string AnchorElement(absl::string_view url, absl::string_view text);

// Like `AnchorElement`, and also adds `rel="noopener noreferrer"` on the anchor
// tag.
std::string AnchorElementWithNoopener(absl::string_view url,
                                      absl::string_view text);

}  // namespace profiler
}  // namespace tensorflow

#endif  // XPROF_UTILS_HTML_UTILS_H_
