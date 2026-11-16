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

#ifndef XPROF_CONVERT_GRPC_METRICS_JSON_UTILS_H_
#define XPROF_CONVERT_GRPC_METRICS_JSON_UTILS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "nlohmann/json.hpp"

namespace xprof::grpc_metrics {

// Maximum container nesting depth accepted when parsing profile JSON payloads.
inline constexpr int kMaxJsonNestingDepth = 64;

// Serializes `value` as compact UTF-8 JSON, replacing invalid UTF-8 byte
// sequences instead of throwing or aborting.
std::string DumpJsonSafe(const nlohmann::json& value);

// Parses `input` with nlohmann::json while enforcing `max_depth` container
// nesting. On strict JSON syntax errors only, retries once after replacing
// standalone unquoted NaN/Inf/Infinity tokens in value positions with null.
// Returns std::nullopt on malformed JSON, invalid UTF-8, or depth overflow.
std::optional<nlohmann::json> ParseBoundedJson(
    absl::string_view input, int max_depth = kMaxJsonNestingDepth);

// Extracts `key` as a trimmed identifier string with outer quotes stripped from
// a parsed JSON object DOM. Returns "" if absent, null, or a container.
std::string GetIdFromJsonObject(const nlohmann::json& obj,
                                absl::string_view key);

// Parses `key` from a parsed JSON object DOM as a finite double (or 1.0/0.0 for
// booleans). Returns std::nullopt if absent, null, non-numeric, or non-finite.
std::optional<double> TryGetNumFromJsonObject(const nlohmann::json& obj,
                                              absl::string_view key);

// Parses `key` from a parsed JSON object DOM as a signed 64-bit integer.
// Returns std::nullopt if absent, null, non-integer, or out of int64_t range.
std::optional<int64_t> TryGetInt64FromJsonObject(const nlohmann::json& obj,
                                                 absl::string_view key);

// Extracts a string or integer timestamp token for `key` from a parsed JSON
// object DOM. Returns "" if absent, null, or neither string nor integer.
std::string GetTimestampTokenFromJsonObject(const nlohmann::json& obj,
                                            absl::string_view key);

// Extracts the decoded value for `key` (or `key_`) from a JSON object string.
// Returns an empty string if the input is invalid, not an object, or the key is
// absent or null. Strings are unescaped; containers/scalars are compact JSON.
std::string ExtractJsonValue(absl::string_view json, absl::string_view key);

// Splits a bounded JSON array string (e.g. `["a", "b"]` or `[1, 2]`) into
// decoded element strings (compact UTF-8-safe JSON for non-strings).
std::vector<std::string> ParseJsonArray(absl::string_view array_str);

// Parses the value of `key` as a finite double (or 1.0/0.0 for JSON booleans).
// Returns std::nullopt if missing, null, non-numeric, or non-finite (NaN/Inf).
std::optional<double> TryGetNumFromJson(absl::string_view json,
                                        absl::string_view key);

// Parses the value of `key` as a finite double (or 1.0/0.0 for JSON booleans).
// Returns `default_val` if missing, non-numeric, or non-finite (NaN/Inf).
double GetNumFromJson(absl::string_view json, absl::string_view key,
                      double default_val = 0.0);

// Extracts `key` as a trimmed identifier string with outer quotes stripped.
// Returns an empty string if the key is absent, null, or a container.
std::string GetIdFromJson(absl::string_view json, absl::string_view key);

}  // namespace xprof::grpc_metrics

#endif  // XPROF_CONVERT_GRPC_METRICS_JSON_UTILS_H_
