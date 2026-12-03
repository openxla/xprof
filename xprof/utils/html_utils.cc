/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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
#include "xprof/utils/html_utils.h"

#include <string>

#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"

namespace tensorflow {
namespace profiler {

std::string EscapeHtml(absl::string_view input) {
  std::string escaped;
  escaped.reserve(input.size());
  for (char c : input) {
    switch (c) {
      case '&':
        escaped.append("&amp;");
        break;
      case '"':
        escaped.append("&quot;");
        break;
      case '\'':
        escaped.append("&#39;");
        break;
      case '<':
        escaped.append("&lt;");
        break;
      case '>':
        escaped.append("&gt;");
        break;
      default:
        escaped.push_back(c);
        break;
    }
  }
  return escaped;
}

bool IsSafeUrl(absl::string_view url) {
  if (url.empty()) return false;
  if (absl::ascii_isspace(static_cast<unsigned char>(url.front())) ||
      absl::ascii_isspace(static_cast<unsigned char>(url.back()))) {
    return false;
  }
  for (char c : url) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (uc <= 0x1F || uc == 0x7F) return false;
  }
  if (absl::StartsWithIgnoreCase(url, "http://") ||
      absl::StartsWithIgnoreCase(url, "https://")) {
    return true;
  }
  if (url[0] == '\\') return false;
  if (url[0] == '/' && url.size() > 1 && (url[1] == '/' || url[1] == '\\')) {
    return false;
  }
  for (char c : url) {
    if (c == '/' || c == '?' || c == '#') return true;
    if (c == ':') return false;
  }
  return true;
}

namespace {

std::string BuildAnchor(absl::string_view url, absl::string_view text,
                        absl::string_view extra_attrs) {
  if (!IsSafeUrl(url)) {
    return EscapeHtml(text);
  }
  return absl::StrCat("<a href=\"", EscapeHtml(url), "\" target=\"_blank\"",
                      extra_attrs, ">", EscapeHtml(text), "</a>");
}

}  // namespace

std::string AnchorElement(absl::string_view url, absl::string_view text) {
  return BuildAnchor(url, text, /*extra_attrs=*/"");
}

std::string AnchorElementWithNoopener(absl::string_view url,
                                      absl::string_view text) {
  return BuildAnchor(url, text,
                     /*extra_attrs=*/" rel=\"noopener noreferrer\"");
}

}  // namespace profiler
}  // namespace tensorflow
