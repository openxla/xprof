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

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include <gtest/gtest.h>
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "nlohmann/json.hpp"

namespace xprof::grpc_metrics {
namespace {

// This test suite verifies the bounded JSON helpers in json_utils.h used to
// parse and safely dump profile JSON fragments for gRPC metrics.

// Parses `input`, or returns a null value (for which all field lookups fail) if
// it is invalid.
nlohmann::json ParseOrNull(absl::string_view input) {
  return ParseBoundedJson(input).value_or(nlohmann::json());
}

// Why: profile events carry JSON written by other programs, which can be cut
// off or malformed.
// What: verifies that ParseBoundedJson returns the whole value for valid JSON
// and std::nullopt for anything else, instead of a partial result.
TEST(JsonUtilsTest, ParseBoundedJsonRejectsMalformedInput) {
  EXPECT_EQ(ParseOrNull(R"({"key": [1, 2, 3]})").dump(), R"({"key":[1,2,3]})");
  EXPECT_EQ(ParseOrNull("{\"key\": 42\n}").dump(), R"({"key":42})");

  for (const absl::string_view input :
       {R"()", R"(key":1})", R"({"key")", R"({"key":)", R"({"key":"open)",
        R"({"key":[1, 2)", R"({"k":42]})", R"({"k":42} trailing)",
        R"({"key:1})", R"({"key:1,"key":2})", R"({"k":t})"}) {
    EXPECT_FALSE(ParseBoundedJson(input).has_value()) << input;
  }
}

// Why: JSON has no token for non-finite numbers, but producers write them in
// different letter cases, and one such field must not discard the whole event.
// What: verifies that each token becomes null while its siblings stay readable,
// and that similar text in strings, keys, and longer words is left alone.
TEST(JsonUtilsTest, ParseBoundedJsonReplacesNonFiniteNumbersWithNull) {
  for (const absl::string_view token :
       {"NaN", "nan", "NAN", "-nan", "Inf", "inf", "INF", "-inf", "+Inf",
        "Infinity", "infinity", "INFINITY", "-Infinity", "+infinity"}) {
    const nlohmann::json obj =
        ParseOrNull(absl::StrCat(R"({"bad":)", token, R"(,"good":42.5})"));
    ASSERT_TRUE(obj.is_object()) << token;
    EXPECT_TRUE(obj["bad"].is_null()) << token;
    EXPECT_EQ(TryGetNumFromJsonObject(obj, "good"), 42.5) << token;
  }

  EXPECT_EQ(ParseOrNull(R"({"nan": "a, inf", "list": [nan, 1]})").dump(),
            R"({"list":[null,1],"nan":"a, inf"})");
  EXPECT_FALSE(ParseBoundedJson(R"({"key": nancy})").has_value());
  EXPECT_FALSE(ParseBoundedJson(R"({"key": in})").has_value());
}

// Why: all field readers share one lookup, and a wrong match would attach a
// value to the wrong flow.
// What: verifies that only the exact top-level key matches, that `key_` is used
// only when `key` is absent, and that non-objects and empty keys match nothing.
TEST(JsonUtilsTest, FieldLookupMatchesExactKeyOrTrailingUnderscore) {
  EXPECT_EQ(GetIdFromJsonObject(ParseOrNull(R"({"key_":"a"})"), "key"), "a");
  EXPECT_EQ(
      GetIdFromJsonObject(ParseOrNull(R"({"key_":"a","key":"b"})"), "key"),
      "b");
  EXPECT_EQ(GetIdFromJsonObject(ParseOrNull(R"({"key_suffix":"a"})"), "key"),
            "");
  EXPECT_EQ(
      GetIdFromJsonObject(ParseOrNull(R"({"in":{"key":9},"key":1})"), "key"),
      "1");
  EXPECT_EQ(GetIdFromJsonObject(ParseOrNull(R"({"x":"key","key":2})"), "key"),
            "2");
  EXPECT_EQ(
      GetIdFromJsonObject(
          ParseOrNull(R"({"msg":"\"flow_id\":999","flow_id":1})"), "flow_id"),
      "1");
  EXPECT_EQ(GetIdFromJsonObject(ParseOrNull(R"({"key":1})"), ""), "");
  EXPECT_EQ(GetIdFromJsonObject(ParseOrNull("[1, 2]"), "key"), "");
  EXPECT_EQ(GetIdFromJsonObject(ParseOrNull("42"), "key"), "");
}

// Why: flow IDs link events of the same transfer, so the same ID written as a
// number or as a string must give the same text without losing digits.
// What: verifies IDs from strings, 64-bit integers, and booleans, and that
// null, containers, and missing fields give an empty ID.
TEST(JsonUtilsTest, GetIdFromJsonObject) {
  const nlohmann::json obj = ParseOrNull(
      R"({"str":" my_id ","quoted":"\"id\"","escaped":"a\"b\u0041","int":-123,)"
      R"("big":9223372036854775809,"bool":true,"null":null,"nan":NaN,)"
      R"("list":[1,2],"obj":{"a":1}})");
  EXPECT_EQ(GetIdFromJsonObject(obj, "str"), "my_id");
  EXPECT_EQ(GetIdFromJsonObject(obj, "quoted"), "id");
  EXPECT_EQ(GetIdFromJsonObject(obj, "escaped"), R"(a"bA)");
  EXPECT_EQ(GetIdFromJsonObject(obj, "int"), "-123");
  EXPECT_EQ(GetIdFromJsonObject(obj, "big"), "9223372036854775809");
  EXPECT_EQ(GetIdFromJsonObject(obj, "bool"), "true");
  for (const absl::string_view key :
       {"null", "nan", "list", "obj", "missing"}) {
    EXPECT_EQ(GetIdFromJsonObject(obj, key), "") << key;
  }
}

// Why: a missing metric must stay distinct from a metric that is really 0.
// What: verifies numbers, numeric strings, and booleans, and that everything
// else gives std::nullopt.
TEST(JsonUtilsTest, TryGetNumFromJsonObject) {
  const nlohmann::json obj = ParseOrNull(
      R"({"num":123.45,"zero":0,"str":"1.5","true":true,"false":false,)"
      R"("true_str":"true","null":null,"inf":inf,"inf_str":"inf",)"
      R"("text":"not_a_number","list":[1]})");
  EXPECT_EQ(TryGetNumFromJsonObject(obj, "num"), 123.45);
  EXPECT_EQ(TryGetNumFromJsonObject(obj, "zero"), 0.0);
  EXPECT_EQ(TryGetNumFromJsonObject(obj, "str"), 1.5);
  EXPECT_EQ(TryGetNumFromJsonObject(obj, "true"), 1.0);
  EXPECT_EQ(TryGetNumFromJsonObject(obj, "false"), 0.0);
  EXPECT_EQ(TryGetNumFromJsonObject(obj, "true_str"), 1.0);
  for (const absl::string_view key :
       {"null", "inf", "inf_str", "text", "list", "missing"}) {
    EXPECT_EQ(TryGetNumFromJsonObject(obj, key), std::nullopt) << key;
  }
}

// Why: byte offsets above 2^53 lose digits if they are read as a double.
// What: verifies exact values up to the int64_t limits, also from strings, and
// that values out of range or with a fraction give std::nullopt.
TEST(JsonUtilsTest, TryGetInt64FromJsonObject) {
  const nlohmann::json obj = ParseOrNull(
      R"({"big":9007199254740993,"max":9223372036854775807,)"
      R"("min":-9223372036854775808,"str":"9007199254740993",)"
      R"("over":9223372036854775808,"float":1.5,"text":"1x","null":null,)"
      R"("bool":true})");
  EXPECT_EQ(TryGetInt64FromJsonObject(obj, "big"), 9007199254740993);
  EXPECT_EQ(TryGetInt64FromJsonObject(obj, "max"),
            std::numeric_limits<int64_t>::max());
  EXPECT_EQ(TryGetInt64FromJsonObject(obj, "min"),
            std::numeric_limits<int64_t>::min());
  EXPECT_EQ(TryGetInt64FromJsonObject(obj, "str"), 9007199254740993);
  for (const absl::string_view key :
       {"over", "float", "text", "null", "bool", "missing"}) {
    EXPECT_EQ(TryGetInt64FromJsonObject(obj, key), std::nullopt) << key;
  }
}

// Why: kernel timestamps arrive as RFC 3339 text or as integer nanoseconds.
// What: verifies that both forms are returned unchanged and that other types,
// which cannot hold an exact timestamp, give an empty token.
TEST(JsonUtilsTest, GetTimestampTokenFromJsonObject) {
  const nlohmann::json obj = ParseOrNull(
      R"({"text":"2026-01-02T03:04:05.000000006Z","int":1792002492620818970,)"
      R"("neg":-5,"float":1.5,"null":null,"list":[1]})");
  EXPECT_EQ(GetTimestampTokenFromJsonObject(obj, "text"),
            "2026-01-02T03:04:05.000000006Z");
  EXPECT_EQ(GetTimestampTokenFromJsonObject(obj, "int"), "1792002492620818970");
  EXPECT_EQ(GetTimestampTokenFromJsonObject(obj, "neg"), "-5");
  for (const absl::string_view key : {"float", "null", "list", "missing"}) {
    EXPECT_EQ(GetTimestampTokenFromJsonObject(obj, key), "") << key;
  }
}

// Why: untrusted deeply nested JSON can overflow the stack in dump() or waste
// parser resources.
// What: verifies exact 64 vs 65 container nesting boundary and rejects 200,000
// nested arrays cleanly.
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
