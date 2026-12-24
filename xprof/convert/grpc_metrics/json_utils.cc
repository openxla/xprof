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

#include "xprof/convert/grpc_metrics/json_utils.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "nlohmann/json.hpp"

namespace xprof::grpc_metrics {
namespace {

bool IsJsonWhitespace(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool IsJsonTokenDelimiter(char c) {
  return IsJsonWhitespace(c) || c == ',' || c == '}' || c == ']';
}

// Fast O(N) pre-check that rejects deeply nested JSON containers before
// allocating parser state.
bool ExceedsMaxJsonDepth(absl::string_view input, int max_depth) {
  int depth = 0;
  bool in_string = false;
  bool escaped = false;
  for (const char c : input) {
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_string = false;
      }
      continue;
    }
    if (c == '"') {
      in_string = true;
    } else if (c == '{' || c == '[') {
      ++depth;
      if (depth > max_depth) return true;
    } else if (c == '}' || c == ']') {
      if (depth > 0) --depth;
    }
  }
  return false;
}

// Matches a standalone unquoted NaN/Inf/Infinity token (with optional +/- sign)
// starting at `pos` and followed by a JSON delimiter or end of input.
size_t MatchNonFiniteTokenLength(absl::string_view input, size_t pos) {
  size_t cur = pos;
  if (cur < input.size() && (input[cur] == '+' || input[cur] == '-')) {
    ++cur;
  }
  const absl::string_view rest = input.substr(cur);
  size_t word_len = 0;
  if (rest.size() >= 8 && rest.substr(0, 8) == "Infinity") {
    word_len = 8;
  } else if (rest.size() >= 3 &&
             (rest.substr(0, 3) == "NaN" || rest.substr(0, 3) == "Inf")) {
    word_len = 3;
  } else {
    return 0;
  }
  const size_t end = cur + word_len;
  if (end < input.size() && !IsJsonTokenDelimiter(input[end])) {
    return 0;
  }
  return end - pos;
}

// Replaces standalone unquoted NaN/Inf/Infinity tokens in JSON value positions
// with `null`, leaving quoted strings and all other tokens untouched. Returns
// std::nullopt when no non-finite token was replaced.
std::optional<std::string> NormalizeNonFiniteJsonTokens(
    absl::string_view input) {
  std::string out;
  out.reserve(input.size());
  bool in_string = false;
  bool escaped = false;
  bool expect_value = true;
  bool replaced = false;

  for (size_t i = 0; i < input.size();) {
    const char c = input[i];
    if (in_string) {
      out.push_back(c);
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_string = false;
        expect_value = false;
      }
      ++i;
      continue;
    }
    if (c == '"') {
      in_string = true;
      out.push_back(c);
      ++i;
      continue;
    }
    if (IsJsonWhitespace(c)) {
      out.push_back(c);
      ++i;
      continue;
    }
    if (expect_value) {
      const size_t token_len = MatchNonFiniteTokenLength(input, i);
      if (token_len > 0) {
        out.append("null");
        i += token_len;
        expect_value = false;
        replaced = true;
        continue;
      }
    }
    out.push_back(c);
    if (c == ':' || c == '[' || c == ',') {
      expect_value = true;
    } else if (c == '{' || c == '}' || c == ']') {
      expect_value = false;
    } else {
      expect_value = false;
    }
    ++i;
  }

  if (!replaced) return std::nullopt;
  return out;
}

std::optional<nlohmann::json> ParseBoundedStrict(absl::string_view input,
                                                 int max_depth,
                                                 bool* depth_exceeded) {
  *depth_exceeded = false;
  if (ExceedsMaxJsonDepth(input, max_depth)) {
    *depth_exceeded = true;
    return std::nullopt;
  }
  const nlohmann::json::parser_callback_t callback =
      [max_depth, depth_exceeded](int depth,
                                  nlohmann::json::parse_event_t event,
                                  nlohmann::json& /*parsed*/) -> bool {
    if ((event == nlohmann::json::parse_event_t::object_start ||
         event == nlohmann::json::parse_event_t::array_start) &&
        depth >= max_depth) {
      *depth_exceeded = true;
      return false;
    }
    return !(*depth_exceeded);
  };
  nlohmann::json parsed =
      nlohmann::json::parse(input.begin(), input.end(), callback,
                            /*allow_exceptions=*/false);
  if (*depth_exceeded || parsed.is_discarded()) {
    return std::nullopt;
  }
  return parsed;
}

std::string ExtractIdFromJsonValue(const nlohmann::json& val) {
  if (val.is_null() || val.is_object() || val.is_array()) return "";
  std::string out;
  if (val.is_string()) {
    out = val.get<std::string>();
  } else if (val.is_number_unsigned()) {
    // Check unsigned before integer because is_number_integer() is also true
    // for unsigned numbers in nlohmann::json.
    out = std::to_string(val.get<uint64_t>());
  } else if (val.is_number_integer()) {
    out = std::to_string(val.get<int64_t>());
  } else if (val.is_number_float()) {
    const double d = val.get<double>();
    if (!std::isfinite(d)) return "";
    out = DumpJsonSafe(val);
  } else if (val.is_boolean()) {
    out = val.get<bool>() ? "true" : "false";
  } else {
    return "";
  }
  absl::string_view view = absl::StripAsciiWhitespace(out);
  while (view.size() >= 2 && ((view.front() == '"' && view.back() == '"') ||
                              (view.front() == '\'' && view.back() == '\''))) {
    view = view.substr(1, view.size() - 2);
  }
  return std::string(view);
}

// Looks up `key` (falling back to `key_`) in a parsed JSON object DOM.
// Returns nullptr if `obj` is not an object, `key` is empty, or absent.
const nlohmann::json* FindJsonObjectField(const nlohmann::json& obj,
                                          absl::string_view key) {
  if (!obj.is_object() || key.empty()) return nullptr;
  auto it = obj.find(std::string(key));
  if (it != obj.end()) return &(*it);
  it = obj.find(absl::StrCat(key, "_"));
  if (it != obj.end()) return &(*it);
  return nullptr;
}

}  // namespace

std::string GetIdFromJsonObject(const nlohmann::json& obj,
                                absl::string_view key) {
  const nlohmann::json* val = FindJsonObjectField(obj, key);
  if (val == nullptr) return "";
  return ExtractIdFromJsonValue(*val);
}

std::optional<double> TryGetNumFromJsonObject(const nlohmann::json& obj,
                                              absl::string_view key) {
  const nlohmann::json* val = FindJsonObjectField(obj, key);
  if (val == nullptr || val->is_null()) return std::nullopt;
  if (val->is_boolean()) return val->get<bool>() ? 1.0 : 0.0;
  if (val->is_number()) {
    const double d = val->get<double>();
    return std::isfinite(d) ? std::optional<double>(d) : std::nullopt;
  }
  if (val->is_string()) {
    const std::string s = val->get<std::string>();
    if (s == "true") return 1.0;
    if (s == "false") return 0.0;
    double d = 0.0;
    if (absl::SimpleAtod(s, &d) && std::isfinite(d)) {
      return d;
    }
  }
  return std::nullopt;
}

std::optional<int64_t> TryGetInt64FromJsonObject(const nlohmann::json& obj,
                                                 absl::string_view key) {
  const nlohmann::json* val = FindJsonObjectField(obj, key);
  if (val == nullptr || val->is_null()) return std::nullopt;
  if (val->is_number_unsigned()) {
    const uint64_t u = val->get<uint64_t>();
    if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return static_cast<int64_t>(u);
    }
    return std::nullopt;
  }
  if (val->is_number_integer()) return val->get<int64_t>();
  if (val->is_string()) {
    int64_t v = 0;
    if (absl::SimpleAtoi(val->get<std::string>(), &v)) return v;
  }
  return std::nullopt;
}

std::string GetTimestampTokenFromJsonObject(const nlohmann::json& obj,
                                            absl::string_view key) {
  const nlohmann::json* val = FindJsonObjectField(obj, key);
  if (val == nullptr || val->is_null()) return "";
  if (val->is_string()) return val->get<std::string>();
  if (val->is_number_unsigned()) return std::to_string(val->get<uint64_t>());
  if (val->is_number_integer()) return std::to_string(val->get<int64_t>());
  return "";
}

std::string DumpJsonSafe(const nlohmann::json& value) {
  return value.dump(/*indent=*/-1, /*indent_char=*/' ', /*ensure_ascii=*/false,
                    nlohmann::json::error_handler_t::replace);
}

std::optional<nlohmann::json> ParseBoundedJson(absl::string_view input,
                                               int max_depth) {
  if (max_depth <= 0 || input.empty()) return std::nullopt;
  bool depth_exceeded = false;
  std::optional<nlohmann::json> parsed =
      ParseBoundedStrict(input, max_depth, &depth_exceeded);
  if (parsed.has_value() || depth_exceeded) {
    return parsed;
  }
  // Compatibility retry only for non-RFC NaN/Inf/Infinity literals emitted by
  // older telemetry producers; never retry on excess nesting depth.
  const std::optional<std::string> normalized =
      NormalizeNonFiniteJsonTokens(input);
  if (!normalized.has_value()) {
    return std::nullopt;
  }
  return ParseBoundedStrict(*normalized, max_depth, &depth_exceeded);
}

std::string ExtractJsonValue(absl::string_view json, absl::string_view key) {
  if (key.empty()) return "";
  const std::optional<nlohmann::json> parsed = ParseBoundedJson(json);
  if (!parsed.has_value() || !parsed->is_object()) return "";
  const nlohmann::json* val = FindJsonObjectField(*parsed, key);
  if (val == nullptr || val->is_null()) return "";
  if (val->is_string()) return val->get<std::string>();
  if (val->is_number_unsigned()) return std::to_string(val->get<uint64_t>());
  if (val->is_number_integer()) return std::to_string(val->get<int64_t>());
  return DumpJsonSafe(*val);
}

std::vector<std::string> ParseJsonArray(absl::string_view array_str) {
  std::vector<std::string> result;
  if (absl::StripAsciiWhitespace(array_str).empty()) return result;

  const std::optional<nlohmann::json> parsed = ParseBoundedJson(array_str);
  if (!parsed.has_value() || !parsed->is_array()) {
    return result;
  }
  result.reserve(parsed->size());
  for (const nlohmann::json& element : *parsed) {
    if (element.is_string()) {
      result.push_back(element.get<std::string>());
    } else {
      result.push_back(DumpJsonSafe(element));
    }
  }
  return result;
}

std::optional<double> TryGetNumFromJson(absl::string_view json,
                                        absl::string_view key) {
  const std::optional<nlohmann::json> parsed = ParseBoundedJson(json);
  if (!parsed.has_value()) return std::nullopt;
  return TryGetNumFromJsonObject(*parsed, key);
}

double GetNumFromJson(absl::string_view json, absl::string_view key,
                      double default_val) {
  return TryGetNumFromJson(json, key).value_or(default_val);
}

std::string GetIdFromJson(absl::string_view json, absl::string_view key) {
  const std::optional<nlohmann::json> parsed = ParseBoundedJson(json);
  if (!parsed.has_value()) return "";
  return GetIdFromJsonObject(*parsed, key);
}

}  // namespace xprof::grpc_metrics
