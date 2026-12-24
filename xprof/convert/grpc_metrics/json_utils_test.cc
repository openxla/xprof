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

#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "nlohmann/json.hpp"

namespace xprof::grpc_metrics {
namespace {

// This test suite verifies the bounded JSON helpers in json_utils.h used to
// parse and safely dump profile JSON fragments for gRPC metrics.

TEST(JsonUtilsTest, ExtractJsonValue) {
  // Test extracting string values.
  const absl::string_view json1 = R"({"key": "value"})";
  EXPECT_EQ(ExtractJsonValue(json1, "key"), "value");

  // Test extracting numeric values as exact strings.
  const absl::string_view json2 = R"({"key": 123})";
  EXPECT_EQ(ExtractJsonValue(json2, "key"), "123");

  // Test extracting arrays (compact JSON serialization).
  const absl::string_view json3 = R"({"key": [1, 2, 3]})";
  EXPECT_EQ(ExtractJsonValue(json3, "key"), "[1,2,3]");

  // Test missing key.
  const absl::string_view json4 = R"({"other": "value"})";
  EXPECT_EQ(ExtractJsonValue(json4, "key"), "");

  // Test key as prefix (should not match).
  const absl::string_view json5 = R"({"key_suffix": "value"})";
  EXPECT_EQ(ExtractJsonValue(json5, "key"), "");

  // Test key with underscore suffix matching, preferring exact key when both
  // exist.
  const absl::string_view json6 = R"({"key_": "value"})";
  EXPECT_EQ(ExtractJsonValue(json6, "key"), "value");
  const absl::string_view json7 = R"({"key_": "fallback", "key": "exact"})";
  EXPECT_EQ(ExtractJsonValue(json7, "key"), "exact");
}

TEST(JsonUtilsTest, ParseJsonArray) {
  // Test standard array.
  const std::vector<std::string> expected1 = {"1", "2", "3"};
  EXPECT_EQ(ParseJsonArray("[1, 2, 3]"), expected1);

  // Test single-element and nested arrays round-trip cleanly.
  EXPECT_EQ(ParseJsonArray("[42]"), std::vector<std::string>({"42"}));
  EXPECT_EQ(ParseJsonArray("[[1, 2], [3]]"),
            std::vector<std::string>({"[1,2]", "[3]"}));

  // Test string array with quotes.
  const std::vector<std::string> expected2 = {"a", "b", "c"};
  EXPECT_EQ(ParseJsonArray(R"(["a", "b", "c"])"), expected2);

  // Test array with whitespace.
  const std::vector<std::string> expected3 = {"a", "b"};
  EXPECT_EQ(ParseJsonArray(R"(  [ "a" ,  "b" ] )"), expected3);

  // Test empty array.
  EXPECT_TRUE(ParseJsonArray("[]").empty());
  EXPECT_TRUE(ParseJsonArray("").empty());
}

TEST(JsonUtilsTest, GetNumFromJson) {
  // Test valid double.
  const absl::string_view json1 = R"({"key": 123.45})";
  EXPECT_DOUBLE_EQ(GetNumFromJson(json1, "key"), 123.45);

  // Test boolean true.
  const absl::string_view json2 = R"({"key": true})";
  EXPECT_DOUBLE_EQ(GetNumFromJson(json2, "key"), 1.0);

  // Test boolean false.
  const absl::string_view json3 = R"({"key": false})";
  EXPECT_DOUBLE_EQ(GetNumFromJson(json3, "key"), 0.0);

  // Test missing key returns default.
  const absl::string_view json4 = R"({"other": 123.45})";
  EXPECT_DOUBLE_EQ(GetNumFromJson(json4, "key", 9.9), 9.9);

  // Test invalid double returns default.
  const absl::string_view json5 = R"({"key": "not_a_number"})";
  EXPECT_DOUBLE_EQ(GetNumFromJson(json5, "key", 9.9), 9.9);

  // Non-finite values (NaN, Inf, -Inf, +Infinity) must return default_val
  // while finite siblings in the same object remain accessible.
  EXPECT_DOUBLE_EQ(GetNumFromJson(R"({"key": NaN})", "key", 9.9), 9.9);
  EXPECT_DOUBLE_EQ(GetNumFromJson(R"({"key": Inf})", "key", 9.9), 9.9);
  EXPECT_DOUBLE_EQ(GetNumFromJson(R"({"key": -Inf})", "key", 9.9), 9.9);
  EXPECT_DOUBLE_EQ(GetNumFromJson(R"({"key": +Infinity})", "key", 9.9), 9.9);
  EXPECT_DOUBLE_EQ(
      GetNumFromJson(R"({"bad": NaN, "good": 42.5})", "good", 0.0), 42.5);
}

TEST(JsonUtilsTest, ExtractJsonValueMalformedAndEdgeCases) {
  // Key at position 0 without opening quote must not match.
  EXPECT_EQ(ExtractJsonValue(R"(key":1})", "key"), "");
  // Key at the very end of the buffer with no value.
  EXPECT_EQ(ExtractJsonValue(R"({"key")", "key"), "");
  EXPECT_EQ(ExtractJsonValue(R"({"key":)", "key"), "");
  // Mismatched container delimiter or trailing garbage is rejected.
  EXPECT_EQ(ExtractJsonValue(R"({"k":42]})", "k"), "");
  EXPECT_EQ(ExtractJsonValue(R"({"k":42} trailing)", "k"), "");
  // Non-object JSON is rejected for object-field helpers.
  EXPECT_EQ(ExtractJsonValue("[1, 2]", "key"), "");
  EXPECT_EQ(ExtractJsonValue("42", "key"), "");
  // Key appearing as a value before the real key.
  EXPECT_EQ(ExtractJsonValue(R"({"x":"key","key":2})", "key"), "2");
  // Unterminated string returns empty.
  EXPECT_EQ(ExtractJsonValue(R"({"key":"unterminated)", "key"), "");
  // Escaped quotes and Unicode escapes are decoded cleanly.
  EXPECT_EQ(ExtractJsonValue(R"({"key":"a\"b\u0041"})", "key"), R"(a"bA)");
  // Escaped key-value text inside an earlier string value must not shadow the
  // real top-level key.
  EXPECT_EQ(
      ExtractJsonValue(R"({"msg":"\"flow_id\":999","flow_id":1})", "flow_id"),
      "1");
  // Nested object keys must not shadow a later top-level key.
  EXPECT_EQ(ExtractJsonValue(R"({"nested":{"key":999},"key":1})", "key"), "1");
  // Quoted brackets inside arrays are preserved.
  EXPECT_EQ(ExtractJsonValue(R"({"arr":["a]b","["],"key":7})", "arr"),
            R"(["a]b","["])");
  EXPECT_EQ(ExtractJsonValue(R"({"arr":["a]b","["],"key":7})", "key"), "7");
  // Unbalanced array brackets return empty.
  EXPECT_EQ(ExtractJsonValue(R"({"key":[1, 2)", "key"), "");
  // Empty key returns empty without looping.
  EXPECT_EQ(ExtractJsonValue(R"({"key":1})", ""), "");
  // Malformed array inputs return empty rather than splitting raw tokens.
  EXPECT_TRUE(ParseJsonArray(R"(")").empty());
  EXPECT_TRUE(ParseJsonArray("[").empty());
  EXPECT_TRUE(ParseJsonArray("[1, 2").empty());
  // Quoted commas and brackets inside string elements are parsed cleanly.
  EXPECT_EQ(ParseJsonArray(R"(["a,b", "c]d", "["])"),
            std::vector<std::string>({"a,b", "c]d", "["}));
  // Unquoted numeric values stop cleanly at newlines.
  EXPECT_EQ(ExtractJsonValue("{\"key\": 42\n}", "key"), "42");
  // Prefix match without closing quote before colon must not match.
  EXPECT_EQ(ExtractJsonValue(R"({"key:1})", "key"), "");
  EXPECT_EQ(ExtractJsonValue(R"({"key:1,"key":2})", "key"), "");
  // TryGetNumFromJson distinguishes absent/null/NaN/Inf from valid 0.0.
  EXPECT_FALSE(TryGetNumFromJson(R"({"k":null})", "k").has_value());
  EXPECT_FALSE(TryGetNumFromJson(R"({"k":NaN})", "k").has_value());
  EXPECT_FALSE(TryGetNumFromJson(R"({"k":Infinity})", "k").has_value());
  EXPECT_FALSE(TryGetNumFromJson(R"({"other":1})", "k").has_value());
  ASSERT_TRUE(TryGetNumFromJson(R"({"k":0})", "k").has_value());
  EXPECT_DOUBLE_EQ(*TryGetNumFromJson(R"({"k":0})", "k"), 0.0);
}

TEST(JsonUtilsTest, GetIdFromJson) {
  // Test string ID.
  const absl::string_view json1 = R"({"key": "my_id"})";
  EXPECT_EQ(GetIdFromJson(json1, "key"), "my_id");

  // Test numeric ID including unsigned 64-bit integer above 2^63.
  EXPECT_EQ(GetIdFromJson(R"({"key": 123})", "key"), "123");
  EXPECT_EQ(GetIdFromJson(R"({"key": 9223372036854775809})", "key"),
            "9223372036854775809");

  // Test null, container, and missing IDs return empty (including when paired
  // with a non-finite sibling).
  EXPECT_EQ(GetIdFromJson(R"({"key": null, "v": NaN})", "key"), "");
  EXPECT_EQ(GetIdFromJson(R"({"key": [1, 2]})", "key"), "");
  EXPECT_EQ(GetIdFromJson(R"({"key": {"a": 1}})", "key"), "");
  EXPECT_EQ(GetIdFromJson(R"({"other": "my_id"})", "key"), "");
}

// Why: untrusted deeply nested JSON can overflow the stack in dump() or waste
// parser resources.
// What: verifies exact 64 vs 65 container nesting boundary and rejects 200,000
// nested arrays cleanly in both ParseBoundedJson and ParseJsonArray.
TEST(JsonUtilsTest, EnforcesMaxNestingDepth) {
  const auto make_nested = [](int depth) {
    return std::string(depth, '[') + "1" + std::string(depth, ']');
  };
  const std::optional<nlohmann::json> at_limit =
      ParseBoundedJson(make_nested(kMaxJsonNestingDepth));
  EXPECT_TRUE(at_limit.has_value());
  EXPECT_FALSE(
      ParseBoundedJson(make_nested(kMaxJsonNestingDepth + 1)).has_value());
  EXPECT_FALSE(ParseBoundedJson(make_nested(200000)).has_value());
  EXPECT_TRUE(ParseJsonArray(make_nested(kMaxJsonNestingDepth + 1)).empty());
  EXPECT_TRUE(ParseJsonArray(make_nested(200000)).empty());
}

// Why: upstream nlohmann::json::dump() defaults to error_handler_t::strict,
// aborting when serialized strings contain invalid UTF-8 bytes.
// What: verifies DumpJsonSafe replaces invalid UTF-8 bytes with valid UTF-8
// replacement characters so the output parses cleanly.
TEST(JsonUtilsTest, DumpJsonSafeReplacesInvalidUtf8) {
  nlohmann::json obj = {{"bad", std::string("host_\xff\xfe_end")}};
  const std::string dumped = DumpJsonSafe(obj);
  const nlohmann::json reparsed =
      nlohmann::json::parse(dumped, nullptr, /*allow_exceptions=*/false);
  ASSERT_FALSE(reparsed.is_discarded()) << dumped;
  EXPECT_TRUE(absl::StrContains(reparsed["bad"].get<std::string>(), "host_"));
  EXPECT_TRUE(absl::StrContains(reparsed["bad"].get<std::string>(), "_end"));
  EXPECT_TRUE(
      absl::StrContains(reparsed["bad"].get<std::string>(), "\xEF\xBF\xBD"));
}

}  // namespace
}  // namespace xprof::grpc_metrics
